"""Compare the three sizes after evaluating both objectives with barlatro.compare."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from barlatro.checkpoint import metadata
from barlatro.compare import paired
from barlatro.evaluate import aggregate
from barlatro.games import schedule
from barlatro.policy import WIDTHS


def difference(larger, smaller, reward, a, b):
    """Report larger minus smaller. Subtract within each deal before estimating uncertainty."""
    result = paired(a, b)
    low, high = result["win_difference_95"]
    row = {
        "reward": reward,
        "larger": larger,
        "smaller": smaller,
        "games": len(a),
        "larger_only": result["blind_only"],
        "smaller_only": result["ante_only"],
        "win_rate_difference": result["win_difference"],
        "win_rate_lo": low,
        "win_rate_hi": high,
        "discordance_p": result["discordance_p"],
    }
    for key in ("unique_blinds", "unique_antes", "steps"):
        values = np.array([x[key] - y[key] for x, y in zip(a, b, strict=True)], dtype=float)
        mean = values.mean()
        half = 1.959963984540054 * values.std(ddof=1) / np.sqrt(len(values))
        row[key + "_difference"] = mean
        row[key + "_lo"] = mean - half
        row[key + "_hi"] = mean + half
    return row


def validate(reports):
    keys = ("steps", "first_seed", "stream", "games", "rules")
    if any(item[k] != reports[0][k] for k in keys for item in reports):
        raise ValueError("Use the same training budget, seeds, stream, game count and rules")


def read_games(folder, report):
    n = report["games"]
    if n <= 0 or n % 120 or report["truncated"]:
        raise ValueError("Use a balanced set of complete games")
    rows = []
    with (folder / "games.csv").open(newline="") as f:
        for i, (row, game) in enumerate(zip(csv.DictReader(f), schedule(n), strict=True)):
            record = {k: int(v) for k, v in row.items()}
            pair = record.pop("deck"), record.pop("stake")
            if pair != game or record["seed"] != report["first_seed"] + i:
                raise ValueError("Unexpected deal order")
            rows.append(dict(game=pair, **record))
    if any(report[k] != v for k, v in aggregate(rows).items()):
        raise ValueError("Game CSV does not match summary")
    return rows


def maxima(rows):
    """Best distinct counts and the first matching deal in seed order."""
    output = {}
    for key in ("unique_blinds", "unique_antes"):
        top = max(rows, key=lambda row: row[key])
        output["max_" + key] = top[key]
        output["max_" + key + "_seed"] = top["seed"]
    return output


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(models, results):
    reports = []
    summary = []
    pairs = []
    config = None
    for reward in ("blind", "ante"):
        games = {}
        for size in WIDTHS:
            model = models / size / reward / "latest.npz"
            with np.load(model, allow_pickle=False) as file:
                info = metadata(file)
            settings = dict(info["settings"])
            if settings.pop("size") != size or settings.pop("reward") != reward:
                raise ValueError("Unexpected model size or reward")
            if config is None:
                config = settings
            if settings != config:
                raise ValueError("Training configurations differ")
            folder = results / size / reward
            report = json.loads((folder / "summary.json").read_text())
            if (
                report["objective"] != reward
                or report["rules"] != info["rules"]
                or hashlib.sha256(model.read_bytes()).hexdigest() != report["policy"]
            ):
                raise ValueError(f"Unmatched model for {size} {reward}")
            if report.get("steps", info["steps"]) != info["steps"]:
                raise ValueError("Model and report have different decision counts")
            reports.append(dict(report, steps=info["steps"]))
            validate(reports)
            games[size] = read_games(folder, report)
            low, high = report["win_95_wilson"]
            summary.append(
                dict(
                    size=size,
                    reward=reward,
                    decisions=info["steps"],
                    games=report["games"],
                    wins=report["wins"],
                    win_rate=report["win_rate"],
                    win_rate_lo=low,
                    win_rate_hi=high,
                    **maxima(games[size]),
                    **{
                        k: report[k]
                        for k in (
                            "mean_unique_blinds",
                            "mean_unique_antes",
                            "mean_steps",
                            "mean_ante",
                            "best_ante",
                            "repeat_blinds",
                            "repeat_antes",
                            "truncated",
                        )
                    },
                )
            )
        for smaller, larger in combinations(sorted(WIDTHS, key=WIDTHS.get), 2):
            pairs.append(difference(larger, smaller, reward, games[larger], games[smaller]))
    write_table(results / "summary.csv", summary)
    write_table(results / "sizes.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    compare(args.models, args.results)
