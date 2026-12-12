"""Check published weights, training totals and every row of paired evaluations."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from barlatro.evaluate import paired_gain, summarize
from barlatro.policy import load_policy

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, name):
    for key, target in expected.items():
        require(key in actual, f"{name} is missing {key}")
        if target is None:
            require(actual[key] is None, f"{name} has an unexpected {key}")
        else:
            np.testing.assert_allclose(
                actual[key], target, rtol=1e-10, atol=1e-12, err_msg=f"{name} {key}"
            )


def check_history(history, digest, meta):
    published = history["model"]
    require(published["sha256"] == digest, "Training report and weights have different digests")
    require(published["metadata"] == meta, "Model metadata mismatch")
    seen = {}
    selected = False
    counts = ("decisions", "updates", "episodes", "wins", "truncated")
    overall = dict.fromkeys(counts, 0)
    for stage in history["stages"]:
        cfg = stage["settings"]
        initial = cfg["initial_steps"]
        width = cfg["envs"] * cfg["horizon"]
        if initial:
            require(seen.get(cfg["initial_sha256"]) == initial, "Unverified warm start")
        if "transfer" in stage:
            report = stage["transfer"]
            chosen = max(report["candidates"], key=lambda row: row["score"])
            require(chosen["checkpoint"] == report["selected"], "Transfer selection mismatch")
            require(chosen["sha256"] == cfg["initial_sha256"], "Wrong transfer weights")
        computed = dict.fromkeys(counts, 0)
        for window in stage["train"]:
            for key in counts[1:]:
                computed[key] += window[key]
            require(window["update"] == computed["updates"], "Training log contains a gap")
            require(window["step"] == initial + window["update"] * width, "Incorrect step")
            require(0 <= window["wins"] <= window["episodes"], "Impossible win count")
        computed["decisions"] = computed["updates"] * width
        compare(stage["totals"], computed, stage["name"])
        for key in counts:
            overall[key] += computed[key]
        for row in stage["validation"]:
            require(row["step"] == initial + row["update"] * width, "Invalid validation step")
            require(row["episodes"] == cfg["validation"], "Invalid validation size")
            require(math.isclose(row["wins"] / row["episodes"], row["win_rate"]), "Win rate")
            score = row["blinds"] + cfg.get("score_win_weight", 8) * row["win_rate"]
            require(math.isclose(row["score"], score), "Checkpoint selection score mismatch")
            seen[row["sha256"]] = row["step"]
            if (
                row["sha256"] == digest
                and stage["name"] == published["stage"]
                and row["update"] == published["validation_update"]
            ):
                require(row["step"] == meta["steps"], "Selected model has inconsistent steps")
                selected = True
    compare(history["totals"], overall, "Training total")
    require(selected, "Missing validation record for selected policy")
    print(
        f"Verified {overall['decisions']:,} training decisions across {len(history['stages'])} stages"
    )


def check_evaluation(path, digest, meta):
    record = json.loads(path.read_text())
    require(record["policy_sha256"] == digest, f"{path} used different weights")
    require(record["policy"] == meta, "Evaluation metadata mismatch")
    rows = {}
    n = record["agents"]["ppo"]["episodes"]
    start = record["first_seed"]
    for agent in ("rules", "ppo"):
        f = path.parent / (agent + ".csv")
        with f.open() as stream:
            require(
                stream.readline().strip() == "seed,blinds,ante,won,length,truncated", "CSV header"
            )
        scores = np.loadtxt(f, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        require(scores.shape == (n, 6), f"Wrong dimensions in {f}")
        np.testing.assert_array_equal(scores[:, 0], np.arange(start, start + n))
        require((scores[:, 1:3] >= 0).all(), "Negative score")
        require(np.isin(scores[:, [3, 5]], [0, 1]).all(), "Invalid outcome")
        require(
            np.all((scores[:, 4] > 0) & (scores[:, 4] <= record["max_steps"])), "Invalid length"
        )
        compare(record["agents"][agent], summarize(scores), f"{path.parent.name}/{agent}")
        rows[agent] = scores
    delta = rows["ppo"] - rows["rules"]
    compare(record["paired_blind_gain"], paired_gain(delta[:, 1]), "Paired blinds")
    compare(record["paired_win_rate_gain"], paired_gain(delta[:, 3]), "Paired wins")
    print(f"Verified {path.parent.name} on {n:,} matching deals")


def main():
    weights = ROOT / "models" / "best.npz"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    _, meta = load_policy(weights)
    print("Policy SHA256", digest)
    check_history(json.loads((RESULTS / "history.json").read_text()), digest, meta)
    evaluations = sorted(RESULTS.glob("*/evaluation.json"))
    require(evaluations, "No paired evaluations")
    for file in evaluations:
        check_evaluation(file, digest, meta)


if __name__ == "__main__":
    main()
