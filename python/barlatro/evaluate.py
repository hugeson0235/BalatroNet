"""Evaluate on fixed seeds, continuing past a win until game over."""

import math
from collections import defaultdict

import numpy as np

from . import _native as n
from .curriculum import OBJECTIVE
from .games import names, schedule
from .rewards import credited_ante, total
from .sample import counter_uniforms, rows


def evaluate(
    net,
    start,
    count,
    *,
    batch=240,
    threads=2,
    deck="all",
    stake="all",
    stream=85307,
    trace=None,
    progress=None,
    reuse=True,
):
    if count < 1 or batch < 1 or start < 0:
        raise ValueError("Expected a positive game and batch count with a non-negative seed")
    objective = getattr(net, "reward", OBJECTIVE)
    outcomes = [None] * count
    if net is not None:
        from .policy import act

        net.eval()
    games = schedule(count, deck, stake)
    completed = 0
    reported = 0
    # Reuse only slots whose games are over. New games get their own seeds
    # and start at decision zero. The original order determines the report.
    for offset in range(0, count, count if reuse else batch):
        b = min(batch, count - offset)
        ids = np.arange(offset, offset + b)
        seeds = np.arange(start + offset, start + offset + b, dtype=np.uint64)
        env = n.Batch(seeds.tolist(), games[offset : offset + b], threads=threads, auto=False)
        obs = rows(env.observe())
        live = np.ones(b, bool)
        paid_antes = np.zeros(b, dtype=np.int64)
        step = np.zeros(b, dtype=np.uint64)
        next_game = offset + b
        while live.any():
            u = counter_uniforms(seeds, step, stream)
            if net is None:
                mask = obs[:, n.META : n.META + n.KINDS]
                kinds = (mask.cumsum(1) <= (u[0] * mask.sum(1))[:, None]).sum(1)
                counts, _ = env.targets(kinds.tolist())
                choices = (u[1] * counts).astype(int)
            else:
                sample = act(net, env, obs, u)
                choices = sample.choices
            if trace is not None:
                descriptions = {
                    int(i): env.describe(int(i), int(choices[i])) for i in np.flatnonzero(live)
                }
            obs = rows(env.step(choices.tolist()))
            ante_credit = credited_ante(obs).astype(bool)
            paid_antes += ante_credit
            step += 1
            if trace is not None:
                for i, item in descriptions.items():
                    trace(
                        dict(
                            seed=int(seeds[i]),
                            game=games[ids[i]],
                            step=int(step[i]),
                            **item,
                            objective=objective,
                            reward=total(
                                int(obs[i, n.CREDITED_BLIND]),
                                int(ante_credit[i]),
                                int(obs[i, n.FIRST_WIN]),
                            ),
                            credited_ante=bool(ante_credit[i]),
                            credited_blind=bool(obs[i, n.CREDITED_BLIND]),
                            first_win=bool(obs[i, n.FIRST_WIN]),
                            first_blind=bool(obs[i, n.FIRST_BLIND]),
                            first_ante=bool(obs[i, n.FIRST_ANTE]),
                            cleared=bool(obs[i, 12]),
                            won=bool(obs[i, 4]),
                            done=bool(obs[i, 1]),
                            truncated=bool(obs[i, 6]),
                        )
                    )
            ended = np.flatnonzero(obs[:, 1])
            for i in ended:
                r = obs[i]
                outcomes[ids[i]] = {
                    "seed": int(seeds[i]),
                    "game": list(games[ids[i]]),
                    "won": bool(r[4]),
                    "credited_blinds": int(r[n.PAID_COUNT]),
                    "credited_antes": int(paid_antes[i]),
                    "reward": total(int(r[n.PAID_COUNT]), int(paid_antes[i]), int(r[4])),
                    "ante": int(r[3]),
                    "blinds": int(r[2]),
                    "bosses": int(r[14]),
                    "unique_blinds": int(r[10]),
                    "unique_antes": int(r[11]),
                    "steps": int(r[5]),
                    "truncated": bool(r[6]),
                }
                live[i] = False
            if not len(ended):
                continue
            completed += len(ended)
            if progress is not None and (completed - reported >= batch or completed == count):
                progress(completed, count)
                reported = completed
            if reuse and next_game < count:
                selected = ended[: count - next_game]
                stop = next_game + len(selected)
                ids[selected] = np.arange(next_game, stop)
                seeds[selected] = np.arange(start + next_game, start + stop, dtype=np.uint64)
                step[selected] = 0
                paid_antes[selected] = 0
                live[selected] = True
                fresh = env.refill(
                    selected.tolist(), seeds[selected].tolist(), games[next_game:stop]
                )
                obs[selected] = rows(fresh)
                next_game = stop
    return outcomes


def aggregate(results):
    n = len(results)
    wins = sum(r["won"] for r in results)
    p = wins / n
    z = 1.959963984540054
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return {
        "games": n,
        "wins": wins,
        "win_rate": p,
        "win_95_wilson": [max(0.0, mid - half), min(1.0, mid + half)],
        "truncated": sum(r["truncated"] for r in results),
        "mean_blinds": sum(r["blinds"] for r in results) / n,
        "mean_unique_blinds": sum(r["unique_blinds"] for r in results) / n,
        "mean_unique_antes": sum(r["unique_antes"] for r in results) / n,
        "repeat_blinds": sum(r["blinds"] - r["unique_blinds"] for r in results),
        "repeat_antes": sum(r["bosses"] - r["unique_antes"] for r in results),
        "mean_ante": sum(r["ante"] for r in results) / n,
        "best_ante": max(r["ante"] for r in results),
        "max_unique_blinds": max(r["unique_blinds"] for r in results),
        "max_unique_antes": max(r["unique_antes"] for r in results),
        "mean_reward": math.fsum(r["reward"] for r in results) / n,
        "mean_credited_blinds": sum(r["credited_blinds"] for r in results) / n,
        "mean_credited_antes": sum(r["credited_antes"] for r in results) / n,
        "mean_steps": sum(r["steps"] for r in results) / n,
        "cleared_one": sum(r["blinds"] > 0 for r in results) / n,
    }


def summarize(results):
    if not results:
        raise ValueError("No games")
    out = aggregate(results)
    for axis, key in enumerate(("by_deck", "by_stake", "by_pair")):
        groups = defaultdict(list)
        for r in results:
            d, s = names(r["game"])
            groups[(d, s, d + " / " + s)[axis]].append(r)
        out[key] = {name: aggregate(rows) for name, rows in groups.items()}
    return out


def save_report(folder, results, **extra):
    import csv
    import json
    from pathlib import Path

    from .checkpoint import RULES

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(**summarize(results), rules=RULES, **extra)
    with (folder / "games.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seed",
                "deck",
                "stake",
                "won",
                "ante",
                "blinds",
                "bosses",
                "unique_blinds",
                "unique_antes",
                "steps",
                "truncated",
                "credited_blinds",
                "credited_antes",
                "reward",
            ]
        )
        for r in results:
            w.writerow(
                [
                    r["seed"],
                    *r["game"],
                    int(r["won"]),
                    r["ante"],
                    r["blinds"],
                    r["bosses"],
                    r["unique_blinds"],
                    r["unique_antes"],
                    r["steps"],
                    int(r["truncated"]),
                    r["credited_blinds"],
                    r["credited_antes"],
                    r["reward"],
                ]
            )
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    import argparse
    import hashlib
    import json
    from contextlib import ExitStack
    from pathlib import Path

    import torch

    from .checkpoint import load
    from .games import add_game_arguments

    p = argparse.ArgumentParser(description=__doc__)
    policy = p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--model", type=Path)
    policy.add_argument(
        "--random", action="store_true", help="Uniform legal type, then uniform legal target"
    )
    p.add_argument("--start", type=int, default=25000000)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--batch", type=int, default=240)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stream", type=int, default=85307)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", type=Path, help="Directory for the summary and per-game CSV")
    p.add_argument("--trace", type=Path, help="Save one JSON object per decision")
    add_game_arguments(p)
    a = p.parse_args(argv)
    if min(a.episodes, a.batch, a.threads) < 1 or a.start < 0:
        p.error("Invalid count or seed")
    if a.out and any((a.out / name).exists() for name in ("games.csv", "summary.json")):
        p.error("Choose a new output directory to preserve existing results")
    torch.set_num_threads(a.threads)
    if a.model:
        net = load(a.model, a.device)
        label = hashlib.sha256(a.model.read_bytes()).hexdigest()
    else:
        net = None
        label = "random"
    with ExitStack() as stack:
        trace = None
        if a.trace:
            a.trace.parent.mkdir(parents=True, exist_ok=True)
            f = stack.enter_context(a.trace.open("x"))

            def trace(record):
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

        results = evaluate(
            net,
            a.start,
            a.episodes,
            batch=a.batch,
            threads=a.threads,
            deck=a.deck,
            stake=a.stake,
            stream=a.stream,
            trace=trace,
        )
    if a.out:
        save_report(
            a.out,
            results,
            policy=label,
            objective=getattr(net, "reward", None),
            stream=a.stream,
            first_seed=a.start,
            batch=a.batch,
            threads=a.threads,
        )
    print(json.dumps(aggregate(results), indent=2))


if __name__ == "__main__":
    main()
