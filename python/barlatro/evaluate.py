"""Paired, fixed-seed evaluation. One completed run per seed and policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ._native import META, Batch
from .policy import Policy, load_policy, prior, unpack


@torch.inference_mode()
def evaluate(
    model: Policy | None,
    seeds: list[int],
    *,
    threads: int = 2,
    batch: int = 128,
    max_steps: int = 2000,
) -> np.ndarray:
    """Return [seed, blinds, ante, won, length, truncated] in input order."""
    if not seeds or batch <= 0:
        raise ValueError("Supply at least one seed and positive batch size")
    device = next(model.parameters()).device if model is not None else torch.device("cpu")
    results = []
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        env = Batch(chunk, threads=threads, auto=False, max_steps=max_steps)
        frame = unpack(env.observe())
        stats = np.empty((len(chunk), 6), dtype=np.int64)
        stats[:, 0] = chunk
        live = np.ones(len(chunk), dtype=bool)
        for _ in range(max_steps):
            obs = torch.from_numpy(frame[:, META:]).to(device)
            logits = prior(obs) if model is None else model(obs)[0]
            choices = logits.argmax(-1)
            frame = unpack(env.step(choices.tolist()))
            done = frame[:, 1] > 0
            if (done & ~live).any():
                raise RuntimeError("Repeated terminal result")
            stats[done, 1:] = frame[done, 2:7]
            live &= ~done
            if not live.any():
                break
        if live.any():
            raise RuntimeError("Evaluation ended with unfinished games")
        results.append(stats)
    return np.concatenate(results)


def summarize(rows: np.ndarray) -> dict:
    blinds = rows[:, 1]
    n = len(rows)
    return {
        "episodes": n,
        "blinds": float(blinds.mean()),
        "blinds_sem": float(blinds.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        "ante": float(rows[:, 2].mean()),
        "wins": int(rows[:, 3].sum()),
        "win_rate": float(rows[:, 3].mean()),
        "length": float(rows[:, 4].mean()),
        "truncated": int(rows[:, 5].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Omit to evaluate just the rules policy")
    parser.add_argument("--start", type=int, default=10_000_000)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = list(range(args.start, args.start + args.episodes))
    models = {"rules": None}
    report = {"first_seed": args.start, "agents": {}}
    if args.model:
        model, meta = load_policy(args.model, args.device)
        models["ppo"] = model
        report["policy"] = meta
    scores = {}
    for name, model in models.items():
        rows = evaluate(model, seeds, threads=args.threads)
        report["agents"][name] = summarize(rows)
        scores[name] = rows
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            np.savetxt(
                args.out / (name + ".csv"),
                rows,
                fmt="%d",
                delimiter=",",
                header="seed,blinds,ante,won,length,truncated",
                comments="",
            )
    if args.model and len(seeds) > 1:
        delta = scores["ppo"][:, 1] - scores["rules"][:, 1]
        error = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        report["paired_blind_gain"] = {
            "mean": float(delta.mean()),
            "interval_95": [float(delta.mean() - error), float(delta.mean() + error)],
        }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        (args.out / "evaluation.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
