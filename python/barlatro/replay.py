"""Replay JSONL decisions in upstream Jackdaw, independently of PyTorch and this native module."""

import argparse
import json
from pathlib import Path

from .games import deck_key


def verify(path):
    from jackdaw import _core

    running = {}
    complete = set()
    decisions = 0
    wins = 0
    blinds = 0
    with Path(path).open() as f:
        for line_no, line in enumerate(f, 1):
            x = json.loads(line)
            seed = x["seed"]
            deck, stake = x["game"]
            if not (1 <= deck <= 15 and 1 <= stake <= 8) or seed in complete:
                raise ValueError(f"Invalid or repeated game at line {line_no}")
            if seed not in running:
                g = _core.GymEnv(
                    deck_key(deck),
                    stake,
                    str(seed),
                    None,
                    seed,
                    2**63 - 1,
                    False,
                    "blind_progress",
                    None,
                    None,
                )
                running[seed] = (g, x["game"])
            env, pair = running[seed]
            decision = x["type"], x["entity"], x["cards"]
            state = env.state()
            if (
                x["game"] != pair
                or env.episode_length + 1 != x["step"]
                or x["phase"] != state[0]
                or x["ante"] != state[4][0]
                or x["dollars"] != state[4][2]
                or not env.offers(*decision)
            ):
                raise ValueError(f"State or legality mismatch at line {line_no}")
            _, r, done, cut, available, _, unsupported, refused = env.step_factored(*decision)
            stalled = not (done or cut) and not available
            if (
                unsupported
                or refused
                or x["reward"] != max(0.0, r)
                or x["done"] != (done or cut or stalled)
                or x["won"] != env.episode_won
                or x["truncated"] != (cut or stalled)
            ):
                raise ValueError(f"Transition mismatch at line {line_no}")
            decisions += 1
            blinds += int(r > 0)
            if x["done"]:
                wins += int(env.episode_won)
                complete.add(seed)
                del running[seed]
    if running or not complete:
        raise ValueError("Incomplete trace")
    return {"games": len(complete), "decisions": decisions, "blinds": blinds, "wins": wins}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    print(json.dumps(verify(p.parse_args().trace)))


if __name__ == "__main__":
    main()
