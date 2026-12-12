"""Rank compatible training checkpoints on the same development deals."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import torch

from .evaluate import evaluate, summarize
from .policy import load_policy


def choose(
    paths: list[Path],
    *,
    start: int,
    count: int,
    weight: float,
    device: str = "cpu",
    threads: int = 2,
    batch: int = 256,
) -> tuple[Path, dict]:
    """Compare frozen policies after migration to the current candidate generator.

    The input paths may be in different run directories. Only file names and
    hashes go into the public report. Resolve ties by input order. Evaluate
    byte-identical snapshots just once.
    """
    if not paths or count < 1 or start < 0 or start + count > 2**63:
        raise ValueError("Provide candidates and a nonempty seed interval")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Win weight must be finite and nonnegative")
    seeds = list(range(start, start + count))
    candidates = []
    seen = {}
    for path in paths:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        # A training process may replace latest.npz during this comparison.
        # Use the same immutable bytes for the checksum and the evaluation.
        agent, meta = load_policy(io.BytesIO(data), device, upgrade=True)
        summary = summarize(evaluate(agent, seeds, threads=threads, batch=batch))
        del agent
        score = summary["blinds"] + weight * summary["win_rate"]
        candidates.append(
            {
                "checkpoint": path.name,
                "sha256": digest,
                "step": meta["steps"],
                "score": score,
                **summary,
            }
        )
        if "parents" in meta:
            candidates[-1]["parents"] = meta["parents"]
        seen[digest] = path
    winner = max(candidates, key=lambda c: c["score"])
    report = {
        "first_seed": start,
        "weight": weight,
        "candidates": candidates,
        "selected": winner["checkpoint"],
        "selected_sha256": winner["sha256"],
    }
    return seen[winner["sha256"]], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--start", type=int, required=True, help="First development seed")
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--score-win-weight", type=float, default=64.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, help="Save a JSON report")
    args = parser.parse_args()
    torch.set_num_threads(1)
    winner, report = choose(
        args.policies,
        start=args.start,
        count=args.episodes,
        weight=args.score_win_weight,
        device=args.device,
        threads=args.threads,
    )
    text = json.dumps(report, allow_nan=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print("Selected", winner)


if __name__ == "__main__":
    main()
