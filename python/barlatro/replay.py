"""Verify recorded decisions in the upstream Jackdaw Python extension.

This module only needs NumPy and Jackdaw. It does not load PyTorch, the
baRLatro native extension, the move generator or the policy weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_actions(folder: Path, report: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read a flat array of native slots per agent. CSV game lengths mark boundaries."""
    if (report["deck"], report["stake"]) != ("Red Deck", "White Stake"):
        raise ValueError("Expected Red Deck on White Stake")
    path = folder / "actions.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["action_log"]["sha256"]:
        raise ValueError("Action log checksum mismatch")
    names = set(report["agents"])
    if not names or not names.issubset({"ppo", "rules"}):
        raise ValueError("Unknown agent")
    logs = {}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != names:
            raise ValueError("Missing or unexpected action log")
        for name, stats in report["agents"].items():
            rows = np.loadtxt(
                folder / f"{name}.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2
            )
            if rows.shape != (stats["episodes"], 6) or not np.array_equal(
                rows[:, 0], report["first_seed"] + np.arange(len(rows))
            ):
                raise ValueError(f"{name} seed list mismatch")
            lengths = rows[:, 4]
            slots = data[name]
            if (
                slots.dtype != np.uint16
                or (lengths < 1).any()
                or (lengths > report["max_steps"]).any()
                or slots.shape != (lengths.sum(),)
            ):
                raise ValueError(f"{name} action log length or type mismatch")
            logs[name] = rows, slots
    return logs


def replay(core, rows: np.ndarray, slots: np.ndarray, cap: int) -> None:
    """Fail at the first illegal move, incorrect termination or different result."""
    offset = 0
    for seed, blinds, ante, win, length, cut in rows.tolist():
        game = core.GymEnv("b_red", 1, str(seed), None, seed, cap, True, "sparse", None, 10)
        game.reset("b_red", 1, str(seed), None, seed)
        cleared, maximum = 0, 1
        for step, slot in enumerate(slots[offset : offset + length].tolist(), 1):
            if not 0 <= slot < game.n_actions:
                raise ValueError(f"Game {seed}, move {step} has illegal slot {slot}")
            _, _, term, trunc, _, outcome, unsupported, refused = game.step(slot)
            if unsupported or refused:
                raise ValueError(f"Game {seed}, move {step} was rejected by Jackdaw")
            if cut:
                # A live state with no legal actions has no upstream terminal
                # tuple. Track its totals directly for interrupted games.
                prev, current, _ = game.last_transition()
                cleared += prev[0] == "selecting_hand" and current[0] == "round_eval"
                maximum = max(maximum, game.episode_ante)
            if not (term or trunc) and not game.n_actions:
                if not cut:
                    raise ValueError(f"Game {seed} has an unexpected empty table")
                outcome = maximum, cleared, game.episode_won
                trunc = True
            if bool(term or trunc) != (step == length):
                raise ValueError(f"Game {seed} ended at an unexpected move")
        if (
            outcome != (ante, blinds, bool(win))
            or trunc != bool(cut)
            or game.episode_length != length
        ):
            raise ValueError(f"Game {seed} outcome does not match the recorded result")
        offset += length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory created by evaluate --record-actions")
    args = parser.parse_args()
    from jackdaw import _core

    report = json.loads((args.folder / "evaluation.json").read_text())
    if report["action_log"]["action_version"] != _core.ACTION_VERSION:
        raise ValueError("Use Jackdaw with the recorded action version")
    for name, (rows, slots) in load_actions(args.folder, report).items():
        replay(_core, rows, slots, report["max_steps"])
        print(
            f"{name} matched {len(rows):,} games, {len(slots):,} moves and {rows[:, 3].sum():,} wins"
        )


if __name__ == "__main__":
    main()
