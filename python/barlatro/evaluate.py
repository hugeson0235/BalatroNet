"""Paired, fixed-seed evaluation. One completed run per seed and policy."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ._native import ACTION_VERSION, ACTIONS, META, OPTIONS, STATE, WIDTH, Batch
from .policy import Policy, load_policy, prior, unpack


class Breakdown:
    """Count choices and blind encounters using only the revealed game state."""

    def __init__(self):
        self.actions = np.zeros(len(ACTIONS), dtype=np.int64)
        self.visits = Counter()
        self.losses = Counter()
        self.before = ACTIONS.index("SelectBlind")

    def record(self, env, frame, choices, live, current):
        options = frame[:, META + STATE :].reshape(-1, OPTIONS, WIDTH)
        kinds = options[np.arange(len(frame)), choices, 1].astype(np.int64)
        self.actions += np.bincount(kinds[live], minlength=len(ACTIONS))
        for i in np.flatnonzero((kinds == self.before) & live):
            row = env.describe(int(i), choices[i])
            current[i] = row["blind"] or "Unknown"
            self.visits[current[i]] += 1

    def finish(self, frame, current):
        for i in np.flatnonzero((frame[:, 1] > 0) & (frame[:, 4] == 0) & (frame[:, 6] == 0)):
            self.losses[current[i]] += 1

    def summary(self):
        return {
            "actions": dict(zip(ACTIONS, self.actions.tolist(), strict=True)),
            "blinds": {
                name: {
                    "encounters": n,
                    "losses": self.losses[name],
                    "loss_rate": self.losses[name] / n,
                }
                for name, n in sorted(
                    self.visits.items(), key=lambda item: (-self.losses[item[0]], item[0])
                )
            },
            "other_losses": sum(n for key, n in self.losses.items() if key not in self.visits),
        }


@torch.inference_mode()
def evaluate(
    model: Policy | None,
    seeds: list[int],
    *,
    threads: int = 2,
    batch: int = 128,
    max_steps: int = 2000,
    breakdown: Breakdown | None = None,
    actions: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Return [seed, blinds, ante, won, length, truncated] in input order.

    Optionally append the sequence of Jackdaw action table slots for each seed.
    """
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
        current = [None] * len(chunk)
        slots = []
        for _ in range(max_steps):
            obs = torch.from_numpy(frame[:, META:]).to(device)
            logits = prior(obs) if model is None else model(obs)[0]
            choices = logits.argmax(-1).tolist()
            if breakdown is not None:
                breakdown.record(env, frame, choices, live, current)
            frame = unpack(env.step(choices))
            if actions is not None:
                # The simulator reports the actual table slot, which can be
                # different from the index within the policy's shortlist.
                slots.append(frame[:, 7].astype(np.uint16))
            if breakdown is not None:
                breakdown.finish(frame, current)
            done = frame[:, 1] > 0
            if (done & ~live).any():
                raise RuntimeError("Repeated terminal result")
            stats[done, 1:] = frame[done, 2:7]
            live &= ~done
            if not live.any():
                break
        if live.any():
            raise RuntimeError("Evaluation ended with unfinished games")
        if actions is not None:
            table = np.stack(slots, axis=1)
            actions.extend(row[:n].copy() for row, n in zip(table, stats[:, 4], strict=True))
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
    parser.add_argument(
        "--breakdown", action="store_true", help="Count actions and losses by blind"
    )
    parser.add_argument(
        "--record-actions", action="store_true", help="Save the Jackdaw moves for exact replay"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.record_actions and not args.out:
        parser.error("--record-actions requires --out")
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
        source = args.model.read_bytes()
        model, meta = load_policy(io.BytesIO(source), args.device)
        models["ppo"] = model
        report["policy"] = meta
        report["policy_sha256"] = hashlib.sha256(source).hexdigest()
    scores = {}
    logs = {}
    for name, model in models.items():
        counts = Breakdown() if args.breakdown else None
        moves = [] if args.record_actions else None
        rows = evaluate(model, seeds, threads=args.threads, breakdown=counts, actions=moves)
        if moves is not None:
            logs[name] = np.concatenate(moves)
        if counts is not None:
            report.setdefault("breakdown", {})[name] = counts.summary()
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
    if logs:
        path = args.out / "actions.npz"
        np.savez_compressed(path, **logs)
        report["action_log"] = {
            "action_version": ACTION_VERSION,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        (args.out / "evaluation.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
