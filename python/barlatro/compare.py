"""Compare network sizes on identical game seeds at equal training budgets."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .evaluate import evaluate, save_report
from .games import names


def discordance_p(a, b):
    """Two-sided exact McNemar test, conditional on games won by only one policy."""
    n = a + b
    k = min(a, b)
    if abs(a - b) <= 1:
        return 1.0
    # Add consecutive binomial terms starting with the largest one in the tail.
    log_p = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
    term = math.exp(log_p)
    tail = term
    while k and term > tail * 1e-15:
        term *= k / (n - k + 1)
        k -= 1
        tail += term
    return min(1.0, 2 * tail)


def _bounds(count, n):
    # Two 97.5% Wilson intervals cover both discordance probabilities
    # simultaneously at approximately 95% by the union bound.
    z = NormalDist().inv_cdf(1 - 0.05 / 4)
    p = count / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def paired(larger, smaller):
    """Paired differences are always the larger network minus the smaller network."""
    n = len(larger)
    if not n or n != len(smaller):
        raise ValueError("Expected matched nonempty sets of games")
    seen = set()
    both = left = right = 0
    totals = {k: 0 for k in ("unique_blinds", "unique_antes", "ante", "steps")}
    for b, a in zip(larger, smaller, strict=True):
        if b["seed"] != a["seed"] or b["game"] != a["game"]:
            raise ValueError("Expected matched seeds, decks and stakes in the same order")
        if b["seed"] in seen:
            raise ValueError("Repeated evaluation seed")
        seen.add(b["seed"])
        both += int(b["won"] and a["won"])
        left += int(b["won"] and not a["won"])
        right += int(a["won"] and not b["won"])
        for key in totals:
            totals[key] += int(b[key]) - int(a[key])
    lo1, hi1 = _bounds(left, n)
    lo2, hi2 = _bounds(right, n)
    return {
        "games": n,
        "larger_wins": both + left,
        "smaller_wins": both + right,
        "both": both,
        "larger_only": left,
        "smaller_only": right,
        "neither": n - both - left - right,
        "win_difference": (left - right) / n,
        "win_difference_95": [lo1 - hi2, hi1 - lo2],
        "discordance_p": discordance_p(left, right),
        **{k + "_difference": v / n for k, v in totals.items()},
        "truncated_pairs": sum(
            bool(x["truncated"] or y["truncated"]) for x, y in zip(larger, smaller, strict=True)
        ),
    }


def save_paired(out, larger, smaller, **metadata):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"direction": "larger minus smaller", "overall": paired(larger, smaller), **metadata}
    for level, label in enumerate(("decks", "stakes", "pairs")):
        subsets = defaultdict(list)
        for i, row in enumerate(larger):
            d, s = names(row["game"])
            subsets[(d, s, d + " / " + s)[level]].append(i)
        report[label] = {
            name: paired([larger[i] for i in ix], [smaller[i] for i in ix])
            for name, ix in subsets.items()
        }
    (out / "paired.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    with (out / "paired.csv").open("w", newline="") as f:
        keys = [k for k in report["overall"] if k != "win_difference_95"]
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["level", "name", *keys, "win_difference_lo", "win_difference_hi"])
        for label in ("overall", "decks", "stakes", "pairs"):
            data = {"all": report["overall"]} if label == "overall" else report[label]
            for name, stat in data.items():
                writer.writerow([label, name, *(stat[k] for k in keys), *stat["win_difference_95"]])
    return report


def check_models(paths):
    from .checkpoint import metadata

    reference = None
    for expected in ("small", "medium", "large"):
        with np.load(paths[expected], allow_pickle=False) as data:
            info = metadata(data)
        cfg = dict(info["settings"])
        if cfg.pop("size") != expected:
            raise ValueError(f"Expected {expected} network")
        match = cfg, info["updates"], info["steps"]
        if reference is not None and match != reference:
            raise ValueError("Use equal training steps and matching settings except for size")
        reference = match
    return reference[2]


def main(argv=None):
    import torch

    from .checkpoint import load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        type=Path,
        required=True,
        help="Folder with small, medium and large models",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=25000000)
    p.add_argument("--episodes", type=int, default=1200)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=240)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--random", action="store_true", help="Evaluate random legal play on the same seeds too"
    )
    a = p.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Use an empty report directory")
    if min(a.episodes, a.threads, a.batch) < 1 or a.episodes % 120 or a.start < 0:
        p.error("Use positive counts, a multiple of 120 games and a nonnegative starting seed")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    torch.set_num_threads(a.threads)
    paths = {k: a.models / k / "latest.npz" for k in ("small", "medium", "large")}
    steps = check_models(paths)
    results = {}
    common = {"first_seed": a.start, "batch": a.batch, "threads": a.threads, "stream": 85307}
    for method in [*paths, *(["random"] if a.random else [])]:
        if method == "random":
            policy, label = None, "random"
        else:
            policy = load(paths[method], a.device)
            label = hashlib.sha256(paths[method].read_bytes()).hexdigest()
        data = evaluate(
            policy, a.start, a.episodes, batch=a.batch, threads=a.threads, stream=common["stream"]
        )
        results[method] = data
        report = save_report(
            a.out / method, data, policy=label, objective=getattr(policy, "reward", None), **common
        )
        print(method, report["wins"], "wins in", len(data), "games", flush=True)
    for x, y in (("medium", "small"), ("large", "small"), ("large", "medium")):
        report = save_paired(
            a.out / (x + "-vs-" + y),
            results[x],
            results[y],
            steps_per_policy=steps,
            larger_size=x,
            smaller_size=y,
            **common,
        )
        print(x, y, json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
