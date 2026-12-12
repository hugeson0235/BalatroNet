"""Check published weights, training totals and every row of paired evaluations."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from barlatro._native import ACTION_VERSION
from barlatro.average import average
from barlatro.checkpoint import read_manifest
from barlatro.evaluate import paired_gain, summarize, win_interval
from barlatro.policy import load_policy
from barlatro.replay import load_actions
from barlatro.train import Trainer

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


def check_score(row, episodes, weight):
    require(row["episodes"] == episodes and episodes > 0, "Invalid evaluation size")
    require(0 <= row["wins"] <= episodes, "Invalid win count")
    require(math.isclose(row["wins"] / episodes, row["win_rate"]), "Incorrect win rate")
    require(0 <= row["truncated"] <= episodes - row["wins"], "Invalid truncation count")
    if "win_rate_95" in row:
        compare(row, {"win_rate_95": win_interval(row["wins"], episodes)}, "Win interval")
    score = row["blinds"] + weight * row["win_rate"]
    require(math.isclose(row["score"], score), "Checkpoint selection score mismatch")


def check_averages(report, seen):
    originals = dict(seen)
    for row in report["candidates"]:
        if "parents" not in row:
            continue
        parents = row["parents"]
        sources = {p["sha256"] for p in parents}
        require(len(sources) == len(parents) >= 2, "Invalid average")
        require(
            math.isclose(sum(p["weight"] for p in parents), 1.0),
            "Weights must sum to one",
        )
        for p in parents:
            require(p["weight"] > 0, "Nonpositive weight")
            require(originals.get(p["sha256"]) == p["step"], "Unknown parent policy")
        require(row["step"] == max(p["step"] for p in parents), "Double-counted training")
        require(row["sha256"] not in originals, "Average overwrote an existing policy")
        seen[row["sha256"]] = row["step"]


def check_blend(folder, entry, digest):
    """Recompute a published average and compare the tensors after transfer."""
    target = folder / "initial.npz"
    require(hashlib.sha256(target.read_bytes()).hexdigest() == digest, "Wrong starting policy")
    files = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p for p in folder.glob("*.npz") if p != target
    }
    parents = entry["parents"]
    require(set(files) == {p["sha256"] for p in parents}, "Wrong average parent")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "average.npz"
        average([files[p["sha256"]] for p in parents], path, [p["weight"] for p in parents])
        # The first validation writes fresh hardware and seed metadata. Compare
        # the tensor values, including the new columns initialized to zero.
        actual, _ = load_policy(path)
        expected, _ = load_policy(target, upgrade=True)
        for key, w in expected.state_dict().items():
            require(
                np.allclose(w.numpy(), actual.state_dict()[key].numpy(), rtol=2e-6, atol=1e-7),
                f"Wrong average weights in {key}",
            )
    print(f"Verified {len(parents)} parents and the averaged policy")


def check_transfer(report, seen, expected):
    entries = report["candidates"]
    require(entries, "Empty transfer report")
    chosen = max(entries, key=lambda row: row["score"])
    require(chosen["checkpoint"] == report["selected"], "Transfer selection mismatch")
    require(chosen["sha256"] == expected, "Wrong transfer weights")
    require(
        report.get("selected_sha256", expected) == expected,
        "Transfer checksum mismatch",
    )
    for row in entries:
        require(seen.get(row["sha256"]) == row["step"], "Unverified transfer candidate")
        check_score(row, chosen["episodes"], report["weight"])


def check_history(history, digest, meta):
    published = history["model"]
    require(
        published["sha256"] == digest,
        "Training report and weights have different digests",
    )
    require(published["metadata"] == meta, "Model metadata mismatch")
    seen = {}
    selected = False
    counts = ("decisions", "updates", "episodes", "wins", "truncated")
    overall = dict.fromkeys(counts, 0)
    branches = 0
    for stage in history["stages"]:
        cfg = stage["settings"]
        initial = cfg["initial_steps"]
        width = cfg["envs"] * cfg["horizon"]
        if "transfer" in stage:
            check_averages(stage["transfer"], seen)
            check_transfer(stage["transfer"], seen, cfg["initial_sha256"])
        if initial:
            require(seen.get(cfg["initial_sha256"]) == initial, "Unverified warm start")
        computed = dict.fromkeys(counts, 0)
        alternatives = 0
        for window in stage["train"]:
            for key in counts[1:]:
                computed[key] += window[key]
            # Only primary actions advance the live games and the training step.
            extra = window.get("alternatives", 0)
            limit = width * window["updates"] if cfg.get("paired_mix") else 0
            require(
                isinstance(extra, int) and 0 <= extra <= limit,
                "Invalid alternate move count",
            )
            alternatives += extra
            require(window["update"] == computed["updates"], "Training log contains a gap")
            require(window["step"] == initial + window["update"] * width, "Incorrect step")
            require(0 <= window["wins"] <= window["episodes"], "Impossible win count")
            require(window["updates"] > 0 and window["seconds"] > 0, "Empty training block")
            require(
                0 <= window["truncated"] <= window["episodes"] - window["wins"],
                "Invalid count of truncated training games",
            )
        computed["decisions"] = computed["updates"] * width
        if "interruption" in stage:
            stop = stage["interruption"]
            missing = stop["completed_updates"] - computed["updates"]
            require(
                stop["archived_updates"] == computed["updates"],
                "Wrong archive boundary",
            )
            require(
                missing >= 0 and stop["discarded_decisions"] == missing * width,
                "Incorrect discarded decision count",
            )
        if cfg.get("paired_mix") or "alternatives" in stage["totals"]:
            computed["alternatives"] = alternatives
        branches += alternatives
        compare(stage["totals"], computed, stage["name"])
        for key in counts:
            overall[key] += computed[key]
        checks = list(range(0, computed["updates"], cfg["eval_every"])) + [computed["updates"]]
        require(
            [row["update"] for row in stage["validation"]] == checks,
            "Missing or duplicated checkpoint",
        )
        best = -math.inf
        for row in stage["validation"]:
            require(
                row["step"] == initial + row["update"] * width,
                "Invalid validation step",
            )
            check_score(row, cfg["validation"], cfg.get("score_win_weight", 8))
            require((row["score"] > best) == row["best"], "Wrong best checkpoint flag")
            best = max(best, row["score"])
            seen[row["sha256"]] = row["step"]
            if (
                row["sha256"] == digest
                and stage["name"] == published["stage"]
                and row["update"] == published["validation_update"]
            ):
                require(
                    row["step"] == meta["steps"],
                    "Selected model has inconsistent steps",
                )
                selected = True
    if branches or "alternatives" in history["totals"]:
        overall["alternatives"] = branches
    compare(history["totals"], overall, "Training total")
    require(selected, "Missing validation record for selected policy")
    print(
        f"Verified {overall['decisions']:,} training decisions across {len(history['stages'])} stages"
    )
    return seen


def check_trial(folder, seen, parameter):
    trial = json.loads((folder / "trial.json").read_text())
    cfg = trial["settings"]
    digest = hashlib.sha256((folder / "initial.npz").read_bytes()).hexdigest()
    require(digest == cfg["initial_sha256"], "Wrong starting weights for trial")
    require(seen.get(digest) == cfg["initial_steps"], "Unknown starting checkpoint")
    path = folder / "wins.csv"
    require(trial.get("parameter", "win_mix") == parameter, "Wrong trial parameter")
    mixes = trial["mixes"]
    require(parameter not in cfg and mixes[0] == 0, "Missing control arm")
    require(all(0.0 <= m <= 1.0 for m in mixes), "Invalid mixture")
    columns = ["initial"] + [f"mix_{round(m * 100)}" for m in mixes]
    require(len(set(columns)) == len(columns), "Repeated or indistinguishable mix values")
    branches = dict.fromkeys(columns[1:], 0)
    previous = 0
    with path.open() as stream:
        header = stream.readline().strip().split(",")
        require(header == ["update", "seed", *columns], "Trial CSV header")
    data = np.loadtxt(path, delimiter=",", dtype=np.int64, skiprows=1, ndmin=2)
    require(data.shape[1] == len(columns) + 2, "Trial CSV columns")
    require(np.isin(data[:, 2:], [0, 1]).all(), "Invalid win indicator")
    require(len(np.unique(data[:, 1])) == len(data), "Repeated development seed")
    offset = 0
    for check in trial["checks"]:
        n = check["episodes"]
        step = check["update"]
        start = check["first_seed"]
        require(step > previous, "Trial updates must increase")
        rows = data[offset : offset + n]
        require(n > 0 and len(rows) == n and (rows[:, 0] == step).all(), "Trial update")
        require(np.array_equal(rows[:, 1], np.arange(start, start + n)), "Unmatched seeds")
        require(check["results"]["initial"]["sha256"] == digest, "Wrong initial policy")
        for i, name in enumerate(columns):
            result = check["results"][name]
            extra = 0 if i == 0 else step * cfg["envs"] * cfg["horizon"]
            require(result["step"] == cfg["initial_steps"] + extra, "Trial step")
            require(result["wins"] == rows[:, i + 2].sum(), f"Wrong win count for {name}")
            if parameter == "paired_mix" and i:
                total = result["alternatives"]
                capacity = (step - previous) * cfg["envs"] * cfg["horizon"]
                require(
                    0 <= total - branches[name] <= capacity,
                    "Incorrect alternative count",
                )
                require((total > 0) == (mixes[i - 1] > 0), "Unexpected paired moves")
                require(
                    0 < result["training_games"] <= extra,
                    "Incorrect training game count",
                )
                require(
                    0 <= result["training_truncations"] <= result["training_games"],
                    "Incorrect training truncations",
                )
                branches[name] = total
        previous = step
        offset += n
    require(offset == len(data) > 0, "Missing or extra trial games")
    for name, resume in trial.get("resumptions", {}).items():
        require(name in branches, "Unknown resumed arm")
        require(
            any(
                check["results"][name]["step"] == resume["step"]
                and check["results"][name]["sha256"] == resume["sha256"]
                for check in trial["checks"]
            ),
            "Unmatched trial resume checkpoint",
        )
    print(f"Verified the {parameter} comparison on {offset:,} matched deals")


def check_progress(folder, seen):
    models = json.loads((folder / "models.json").read_text())
    names = [m["release"] for m in models]
    require(len(set(names)) == len(names) > 0, "Missing or repeated release")
    columns = ["seed"] + [f"{name}_{p}" for name in names for p in ("rules", "ppo")]
    with (folder / "wins.csv").open() as stream:
        require(stream.readline().strip().split(",") == columns, "Unexpected progress columns")
        data = np.loadtxt(stream, delimiter=",", dtype=np.int64, ndmin=2)
    require(data.shape == (models[0]["episodes"], len(columns)), "Missing release games")
    require(np.isin(data[:, 1:], [0, 1]).all(), "Invalid win indicator")
    seeds = np.arange(21_000_000, 21_000_000 + len(data))
    require(np.array_equal(data[:, 0], seeds), "Unmatched release seeds")
    for i, model in enumerate(models):
        require(
            seen.get(model["policy_sha256"]) == model["decisions"], "Unknown release checkpoint"
        )
        require(model["episodes"] == len(seeds), "Mismatched release sample sizes")
        require(data[:, 1 + 2 * i].sum() == model["rules"], "Wrong release rules count")
        require(data[:, 2 + 2 * i].sum() == model["wins"], "Wrong release win count")
    print(f"Verified {len(names)} releases on {len(data):,} matched deals")


def check_breakdown(report, scores):
    require(sum(report["actions"].values()) == scores[:, 4].sum(), "Action tally mismatch")
    encounters = 0
    losses = report["other_losses"]
    for blind, result in report["blinds"].items():
        n, lost = result["encounters"], result["losses"]
        require(n > 0 and 0 <= lost <= n, f"Invalid loss count for {blind}")
        require(math.isclose(lost / n, result["loss_rate"]), f"Loss rate for {blind}")
        encounters += n
        losses += lost
    require(encounters == report["actions"]["SelectBlind"], "Blind encounter tally mismatch")
    require(
        losses == len(scores) - scores[:, 3].sum() - scores[:, 5].sum(),
        "Loss tally mismatch",
    )


def check_snapshot(info, digest):
    path = ROOT / info["file"]
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"],
        "Snapshot checksum",
    )
    with np.load(path, allow_pickle=False) as arrays:
        state, _, _ = read_manifest(arrays)
        require(state["current_digest"] == digest, "Snapshot does not contain this policy")
        require(state["steps"] == info["steps"], "Snapshot step mismatch")
        require(state["updates"] == info["updates"], "Snapshot update mismatch")
        require(len(state["episodes"]) == state["settings"]["envs"], "Missing active games")
    # Exercise the same replay and optimizer restore path as the Colab notebook.
    # A valid archive checksum alone cannot detect a platform-specific mismatch.
    with TemporaryDirectory() as folder:
        restored = Trainer.resume(path, Path(folder), "cpu")
        require(restored.step_count == info["steps"], "Restored step mismatch")
    print(f"Restored {len(state['episodes'])} active games at {state['steps']:,} decisions")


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
                stream.readline().strip() == "seed,blinds,ante,won,length,truncated",
                "CSV header",
            )
        scores = np.loadtxt(f, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        require(scores.shape == (n, 6), f"Wrong dimensions in {f}")
        np.testing.assert_array_equal(scores[:, 0], np.arange(start, start + n))
        require((scores[:, 1:3] >= 0).all(), "Negative score")
        require(np.isin(scores[:, [3, 5]], [0, 1]).all(), "Invalid outcome")
        require(
            np.all((scores[:, 4] > 0) & (scores[:, 4] <= record["max_steps"])),
            "Invalid length",
        )
        compare(record["agents"][agent], summarize(scores), f"{path.parent.name}/{agent}")
        if "breakdown" in record:
            check_breakdown(record["breakdown"][agent], scores)
        rows[agent] = scores
    if "action_log" in record:
        require(
            record["action_log"]["action_version"] == ACTION_VERSION,
            "Action version mismatch",
        )
        load_actions(path.parent, record)
    delta = rows["ppo"] - rows["rules"]
    compare(record["paired_blind_gain"], paired_gain(delta[:, 1]), "Paired blinds")
    compare(record["paired_win_rate_gain"], paired_gain(delta[:, 3]), "Paired wins")
    print(f"Verified {path.parent.name} on {n:,} matching deals")


def main():
    weights = ROOT / "models" / "best.npz"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    _, meta = load_policy(weights)
    print("Policy SHA256", digest)
    history = json.loads((RESULTS / "history.json").read_text())
    seen = check_history(history, digest, meta)
    check_trial(RESULTS / "objective", seen, "win_mix")
    check_trial(RESULTS / "paired", seen, "paired_mix")
    check_progress(RESULTS / "progress", seen)
    stage = next(s for s in history["stages"] if s["name"] == "E")
    transfer = stage["transfer"]
    winner = next(c for c in transfer["candidates"] if c["sha256"] == transfer["selected_sha256"])
    check_blend(RESULTS / "averaging", winner, stage["validation"][0]["sha256"])
    if "snapshot" in history:
        check_snapshot(history["snapshot"], digest)
    evaluations = sorted(RESULTS.glob("*/evaluation.json"))
    require(evaluations, "No paired evaluations")
    for file in evaluations:
        check_evaluation(file, digest, meta)


if __name__ == "__main__":
    main()
