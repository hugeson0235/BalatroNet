"""Train two independent PPO policies from matched starts with equal decision counts."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .checkpoint import RULES, credit_id, observation_id
from .evaluate import aggregate, evaluate
from .train import Settings, Trainer

OBJECTIVES = ("blind", "ante")


def initial_state(tr):
    digest = hashlib.sha256()
    for p in tr.net.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return {
        "weights": digest.hexdigest(),
        "observation": observation_id(tr),
        "credited": credit_id(tr),
    }


def prepare(out, device, threads, resume=None):
    runs = {}
    for method in OBJECTIVES:
        if resume is None:
            cfg = Settings(reward=method, threads=threads)
            tr = Trainer(cfg, out / method, device)
        else:
            tr = Trainer.resume(resume / method / "resume.npz", out / method, device, threads)
        if tr.cfg.reward != method:
            raise ValueError(f"Expected a {method} snapshot")
        runs[method] = tr
    a, b = runs.values()
    if a.updates != b.updates or a.cfg != replace(b.cfg, reward="blind"):
        raise ValueError("Snapshots must have the same update and settings except for reward")
    if resume is None and (
        initial_state(a) != initial_state(b)
        or a.rng.bit_generator.state != b.rng.bit_generator.state
        or a.optim.state
        or b.optim.state
        or any(a.sim.credited())
        or any(b.sim.credited())
    ):
        raise RuntimeError("The two fresh starts do not match")
    for tr in runs.values():
        tr.save()
        tr.record(
            "resume" if resume else "start",
            settings=asdict(tr.cfg),
            rules=RULES,
            device=str(tr.device),
            pytorch=str(torch.__version__),
            simd=tr.net.use_cpu_kernel,
            **initial_state(tr),
        )
    return runs


def report(tr, event):
    keys = (
        "event",
        "update",
        "steps",
        "reward",
        "episodes",
        "wins",
        "mean_unique_blinds",
        "mean_unique_antes",
        "mean_steps",
        "truncated",
    )
    print(
        json.dumps({"objective": tr.cfg.reward, **{k: event[k] for k in keys if k in event}}),
        flush=True,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New directory for the two policies")
    p.add_argument("--resume", type=Path, help="Directory containing blind/ and ante/ snapshots")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--updates", type=int, default=32, help="Additional updates per policy")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--checkpoint-every", type=int, default=32)
    p.add_argument(
        "--validation-games", type=int, default=480, help="Multiple of 120, or 0 to disable"
    )
    a = p.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Use an empty output directory")
    if (
        min(a.updates, a.threads, a.checkpoint_every) < 1
        or a.validation_games < 0
        or a.validation_games % 120
    ):
        p.error("Expected positive counts and a non-negative multiple of 120 validation games")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    torch.set_num_threads(a.threads)
    runs = prepare(a.out, a.device, a.threads, a.resume)
    for i in range(1, a.updates + 1):
        for tr in runs.values():
            report(tr, tr.update())
        if i % a.checkpoint_every != 0 and i != a.updates:
            continue
        for tr in runs.values():
            tr.save()
        if a.validation_games:
            for tr in runs.values():
                data = evaluate(tr.net, 23000000, a.validation_games, threads=tr.cfg.threads)
                report(tr, tr.record("validation", first_seed=23000000, **aggregate(data)))


if __name__ == "__main__":
    main()
