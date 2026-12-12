"""Paired, fixed-seed evaluation. One completed run per seed and policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    if not seeds or not 0 < batch <= 8192 or max_steps < 1:
        raise ValueError("Supply seeds, a batch of 1 to 8192 and a positive step cap")
    if min(seeds) < 0 or max(seeds) >= 2**63:
        raise ValueError("Seeds must fit in a nonnegative signed 64-bit integer")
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


def win_interval(wins: int, n: int) -> list[float]:
    """Two-sided 95% Wilson score interval for a single win proportion."""
    if n < 1 or not 0 <= wins <= n:
        raise ValueError("Invalid number of wins or games")
    z = 1.959963984540054
    p = wins / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / scale
    return [0.0 if wins == 0 else center - margin, 1.0 if wins == n else center + margin]


def paired_gain(delta: np.ndarray) -> dict:
    """Normal approximation on the per-seed differences, not independent arms."""
    error = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
    mean = float(delta.mean())
    return {
        "mean": mean,
        "interval_95": [float(mean - error), float(mean + error)],
        "improved": int((delta > 0).sum()),
        "worsened": int((delta < 0).sum()),
    }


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
        "win_rate_95": win_interval(int(rows[:, 3].sum()), n),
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
    report = {
        "first_seed": args.start,
        "deck": "Red Deck",
        "stake": "White Stake",
        "max_steps": 2000,
        "device": args.device,
        "agents": {},
    }
    if args.model:
        model, meta = load_policy(args.model, args.device)
        models["ppo"] = model
        report["policy"] = meta
        report["policy_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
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
        delta = scores["ppo"] - scores["rules"]
        report["paired_blind_gain"] = paired_gain(delta[:, 1])
        report["paired_win_rate_gain"] = paired_gain(delta[:, 3])
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        (args.out / "evaluation.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
