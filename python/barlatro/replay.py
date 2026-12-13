"""Replay JSONL decisions in upstream Jackdaw, independently of PyTorch and this native module."""

import argparse
import json
from pathlib import Path

from .curriculum import OBJECTIVE
from .games import deck_key


def verify(path):
    from jackdaw import _core

    running = {}
    won = set()
    paid = 0
    paid_antes = 0
    complete = set()
    decisions = 0
    wins = 0
    blinds = 0
    unique_blinds = 0
    unique_antes = 0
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
                    True,  # end_on_win
                    "blind_progress",
                    None,
                    None,
                )
                running[seed] = (g, x["game"], x["objective"], set())
            env, pair, objective, credited = running[seed]
            decision = x["type"], x["entity"], x["cards"]
            state = env.state()
            if (
                x["game"] != pair
                or env.episode_length + 1 != x["step"]
                or x["phase"] != state[0]
                or x["slot"] != state[1]
                or x["objective"] != objective
                or objective != OBJECTIVE
                or x["ante"] != state[4][0]
                or x["dollars"] != state[4][2]
                or not env.offers(*decision)
            ):
                raise ValueError(f"State or legality mismatch at line {line_no}")
            _, _, done, cut, available, _, unsupported, refused = env.step_factored(*decision)
            stalled = not (done or cut) and not available
            # Reconstruct credit independently from the upstream state and phase transition.
            cleared = state[0] == "selecting_hand" and env.state()[0] == "round_eval"
            key = state[4][0], state[1]
            first = cleared and key not in credited
            if cleared:
                credited.add(key)
            new_ante = first and state[1] == "Boss"
            awarded = first and seed not in won
            ante_bonus = new_ante and seed not in won
            bonus = bool(env.episode_won) and seed not in won
            if bonus:
                won.add(seed)
            paid += int(awarded)
            paid_antes += int(ante_bonus)
            expected = (int(awarded) + 5 * int(ante_bonus) + 100 * int(bonus)) / 100
            if (
                unsupported
                or refused
                or x["cleared"] != cleared
                or x["first_blind"] != first
                or x["first_ante"] != new_ante
                or x["reward"] != expected
                or x["credited_blind"] != awarded
                or x["credited_ante"] != ante_bonus
                or x["first_win"] != bonus
                or x["done"] != (done or cut or stalled)
                or x["won"] != (seed in won)
                or x["truncated"] != (cut or stalled)
            ):
                raise ValueError(f"Transition mismatch at line {line_no}")
            decisions += 1
            blinds += int(cleared)
            unique_blinds += int(first)
            unique_antes += int(new_ante)
            if x["done"]:
                wins += int(seed in won)
                complete.add(seed)
                del running[seed]
    if running or not complete:
        raise ValueError("Incomplete trace")
    return {
        "games": len(complete),
        "decisions": decisions,
        "blinds": blinds,
        "wins": wins,
        "credited_blinds": paid,
        "credited_antes": paid_antes,
        "reward": (paid + 5 * paid_antes + 100 * wins) / 100,
        "unique_blinds": unique_blinds,
        "unique_antes": unique_antes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    print(json.dumps(verify(p.parse_args().trace)))


if __name__ == "__main__":
    main()
