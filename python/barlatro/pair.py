"""Train the Transformer or MLP baselines on the White-to-Gold curriculum."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .checkpoint import RULES, credit_id, observation_id
from .curriculum import UPDATES
from .evaluate import aggregate, evaluate
from .policy import MODELS, WIDTHS, architecture
from .rewards import total
from .train import Settings, Trainer


def initial_state(tr):
    digest = hashlib.sha256()
    for p in tr.net.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return {
        "weights": digest.hexdigest(),
        "observation": observation_id(tr),
        "credited": credit_id(tr),
    }


def prepare_sizes(out, device, threads, resume=None, size="all", duration=None):
    """All sizes begin at the same update with identical game and optimizer settings."""
    sizes = list(WIDTHS) if size == "all" else [size]
    runs = {}
    for key in sizes:
        if resume is None:
            cfg = Settings(
                size=key,
                threads=threads,
                curriculum_updates=UPDATES if duration is None else duration,
            )
            tr = Trainer(cfg, out / key, device)
            if tr.steps or tr.optim.state or any(tr.sim.credited()):
                raise RuntimeError("Nonempty initial state")
        else:
            tr = Trainer.resume(resume / key / "resume.npz", out / key, device, threads)
            if tr.cfg.size != key or (
                duration is not None and tr.cfg.curriculum_updates != duration
            ):
                raise ValueError("Mismatched network or curriculum duration")
        runs[key] = tr
    reference = next(iter(runs.values()))
    for tr in runs.values():
        if tr.steps != reference.steps or replace(tr.cfg, size=reference.cfg.size) != reference.cfg:
            raise ValueError("Use snapshots from a matched update and curriculum")
        if resume is None and (
            observation_id(tr) != observation_id(reference)
            or tr.rng.bit_generator.state != reference.rng.bit_generator.state
        ):
            raise RuntimeError("Initial deals and streams must match")
    for tr in runs.values():
        tr.save()
        tr.record(
            "resume" if resume else "start",
            settings=asdict(tr.cfg),
            **architecture(tr.cfg.size),
            parameters=sum(p.numel() for p in tr.net.parameters()),
            rules=RULES,
            device=str(tr.device),
            pytorch=str(torch.__version__),
            simd=tr.net.use_cpu_kernel,
            **initial_state(tr),
        )
    return runs


def checkpoint(out, runs, update, final):
    """Keep milestone backups. Each file is replaced atomically by Trainer.save."""
    for tr in runs.values():
        tr.save()
    if update == 1 or update % 512 == 0 or final:
        folder = out / "snapshots" / f"u{update:05d}"
        for name, tr in runs.items():
            dest = folder / name
            dest.mkdir(parents=True, exist_ok=True)
            for f in ("latest.npz", "resume.npz"):
                os.link(tr.out / f, dest / f)
    tmp = out / "checkpoint.partial"
    tmp.write_text(str(update) + "\n")
    tmp.replace(out / "checkpoint.txt")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--size",
        choices=[*MODELS, "all"],
        type=str.lower,
        default="transformer",
        help="Default transformer. Use all for the three MLP baselines.",
    )
    p.add_argument("--out", type=Path, required=True, help="New directory for training output")
    p.add_argument("--resume", type=Path, help="Root containing size/resume.npz for each learner")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--updates", type=int, help="Additional updates per agent. Default finishes the curriculum."
    )
    p.add_argument(
        "--curriculum-updates", type=int, help=f"White-to-Gold duration. Default {UPDATES}."
    )
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--checkpoint-every", type=int, default=16)
    p.add_argument(
        "--validation-games", type=int, default=0, help="Balanced evaluation games per checkpoint"
    )
    a = p.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Use an empty output directory")
    if (
        (a.updates is not None and a.updates < 1)
        or min(a.threads, a.checkpoint_every) < 1
        or a.validation_games < 0
        or a.validation_games % 120
    ):
        p.error("Use positive counts and a multiple of 120 validation games")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(a.threads)
    runs = prepare_sizes(a.out, a.device, a.threads, a.resume, a.size, a.curriculum_updates)
    ref = next(iter(runs.values()))
    first = ref.updates
    last = first + a.updates if a.updates is not None else ref.cfg.curriculum_updates
    if last <= first:
        p.error("Curriculum complete. Specify --updates to continue on Gold.")
    print(f"Starting {list(runs)} at {first}, target {last}, device {a.device}", flush=True)
    start = time.perf_counter()
    for update in range(first + 1, last + 1):
        data = {}
        for key, tr in runs.items():
            event = tr.update()
            if (
                tr.updates != update
                or event["wins"] != event["win_events"]
                or sum(event["stake_decisions"]) != tr.cfg.envs * tr.cfg.horizon
                or event["reward"] != total(event["credited_blinds"], event["win_events"])
                or event["credited_antes"] > event["unique_antes"]
                or event["credited_antes"] > event["credited_blinds"]
                or event["credited_blinds"] > event["unique_blinds"]
            ):
                raise RuntimeError("Rollout accounting mismatch")
            data[key] = {
                k: event[k]
                for k in (
                    "decisions_per_second",
                    "batches",
                    "reward",
                    "episodes",
                    "wins",
                    "win_events",
                    "credited_blinds",
                    "credited_antes",
                    "max_unique_blinds",
                    "max_unique_antes",
                    "truncated",
                )
            }
        final = update == last or (a.out / "stop").exists()
        if update == first + 1 or update % a.checkpoint_every == 0 or final:
            checkpoint(a.out, runs, update, final)
            if a.validation_games:
                for tr in runs.values():
                    rows = evaluate(tr.net, 23000000, a.validation_games, threads=a.threads)
                    tr.record("validation", first_seed=23000000, **aggregate(rows))
        elapsed = time.perf_counter() - start
        print(
            json.dumps(
                {
                    "update": update,
                    "steps_per_agent": ref.steps,
                    "progress": event["curriculum_progress"],
                    "seconds": round(elapsed, 3),
                    "remaining_hours": round(
                        elapsed * (last - update) / (update - first) / 3600, 2
                    ),
                    "agents": data,
                },
                separators=(",", ":"),
            ),
            flush=True,
        )
        if final:
            break


if __name__ == "__main__":
    main()
