"""Play a single seed and print the policy's chosen actions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch

from ._native import META, Batch
from .policy import Policy, load_policy, prior, unpack


def trace(model: Policy | None, seed: int, *, max_steps: int = 2000) -> Iterator[dict]:
    """Yield public information before each decision and the resulting outcome.

    Card and entity positions are zero based. Slot is the action's index in
    Jackdaw's full table for this step. Confidence is a probability among
    retained candidates, not an estimate of the probability of winning.
    """
    device = next(model.parameters()).device if model is not None else torch.device("cpu")
    env = Batch([seed], threads=1, auto=False, max_steps=max_steps)
    frame = unpack(env.observe())
    for step in range(1, max_steps + 1):
        with torch.inference_mode():
            obs = torch.from_numpy(frame[:, META:]).to(device)
            logits = prior(obs) if model is None else model(obs)[0]
            choice = int(logits.argmax(1).item())
            probability = logits[0].softmax(-1)[choice].item()
        decision = env.describe(0, choice)
        frame = unpack(env.step([choice]))
        done = bool(frame[0, 1])
        yield dict(
            seed=seed,
            step=step,
            **decision,
            confidence=probability,
            blinds=int(frame[0, 2]),
            max_ante=int(frame[0, 3]),
            done=done,
            won=bool(frame[0, 4]),
            truncated=bool(frame[0, 6]),
        )
        if done:
            return
    raise RuntimeError("No terminal transition at the episode cap")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Omit for the untrained rules")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, help="Save the full decision trace as JSON Lines")
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_policy(args.model)[0] if args.model else None
    rows = list(trace(model, args.seed))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)
    else:
        for r in rows:
            cards = " ".join(r["hand"][i] for i in r["cards"])
            action = " ".join(filter(None, [r["action"], r["target"], cards]))
            print(f"{r['step']:4}  Ante {int(r['ante']):2}  {r['blind'] or '-':21}  {action}")
    end = rows[-1]
    outcome = "Won" if end["won"] else ("Truncated" if end["truncated"] else "Lost")
    print(f"{outcome} after {end['step']} decisions and {end['blinds']} blinds beaten")


if __name__ == "__main__":
    main()
