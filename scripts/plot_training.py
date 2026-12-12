"""Plot training progress for the six policies from their update logs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

COLORS = {"small": "#087F78", "medium": "#C14D16", "large": "#4E4AB5"}
WIDTHS = {"small": 128, "medium": 256, "large": 512}


def series(path):
    with path.open() as f:
        rows = [d for line in f if (d := json.loads(line))["event"] == "update"]
    updates = np.array([r["update"] for r in rows])
    if len(rows) == 0 or not np.array_equal(updates, np.arange(1, len(rows) + 1)):
        raise ValueError(f"Missing or repeated updates in {path}")
    steps = np.array([r["steps"] for r in rows])
    if not np.all(steps == updates * 30720):
        raise ValueError("Expected 30,720 decisions per update")
    values = np.array(
        [[r["unique_blinds"], r["unique_antes"], sum(r["actions"][15:21])] for r in rows],
        dtype=float,
    )
    # Actions 15 to 20 are the four swaps and two sorts in Jackdaw.
    return steps, values * np.array([1000.0, 1000.0, 1.0]) / 30720


def plot(training, out, window=None):
    info = {
        (obj, size): series(training / size / (obj + ".jsonl"))
        for obj in ("blind", "ante")
        for size in WIDTHS
    }
    steps = next(iter(info.values()))[0]
    if any(not np.array_equal(s, steps) for s, _ in info.values()):
        raise ValueError("Unequal decision counts")
    window = window or max(1, min(40, len(steps) // 25))
    if window < 1 or window > len(steps):
        raise ValueError("Invalid moving average window")
    x = steps / 1e6
    ink = "#142C42"
    faint = "#526577"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "font.size": 11,
            "xtick.color": faint,
            "ytick.color": faint,
            "axes.labelcolor": ink,
        }
    )
    fig, ax = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(12.8, 8.0))
    fig.subplots_adjust(left=0.10, right=0.972, top=0.808, bottom=0.119, hspace=0.21, wspace=0.13)
    fig.text(0.042, 0.947, "Learning across network sizes", weight="bold", size=21)
    label = "per update" if window == 1 else f"trailing {window}-update mean"
    fig.text(
        0.043,
        0.902,
        f"{steps[-1]:,} training decisions per policy  ·  {label}  ·  all 120 deck and stake pairs",
        size=11.5,
        color=faint,
    )
    titles = [
        "First blind clears\nper 1,000 actions",
        "First boss clears\nper 1,000 actions",
        "Sort or swap\nshare of actions",
    ]
    for col, (obj, title) in enumerate(
        [("blind", "+1 per distinct blind"), ("ante", "+1 per distinct ante")]
    ):
        ax[0, col].set_title(title, loc="left", size=14.5, weight="bold", color=ink, pad=12)
        for row in range(3):
            axis = ax[row, col]
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.grid(axis="y", lw=0.85, color="#DCE4EC")
            axis.tick_params(length=0, pad=6, labelsize=10)
            axis.set_axisbelow(True)
            axis.set_xlim(0, x[-1] * 1.015)
            axis.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            for size, color in COLORS.items():
                vals = info[obj, size][1][:, row]
                a = np.r_[0.0, np.cumsum(vals)]
                y = (a[1:] - a[np.maximum(0, np.arange(1, len(vals) + 1) - window)]) / np.minimum(
                    np.arange(1, len(vals) + 1), window
                )
                axis.plot(x, y, label=f"{size.title()}  {WIDTHS[size]}", color=color, linewidth=2.1)
                axis.scatter(x[-1], y[-1], s=20, color=color, zorder=4)
            if not col:
                axis.set_ylabel(titles[row], size=10.5, labelpad=10)
            if row == 2:
                axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
                axis.set_ylim(0, 1.01)
                axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            elif col:
                axis.set_ylim(0, axis.get_ylim()[1] * 1.04)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.985, 0.984),
        ncol=3,
        columnspacing=1.4,
        handlelength=1.6,
        handletextpad=0.45,
        frameon=False,
        fontsize=11,
    )
    fig.text(0.539, 0.041, "Training decisions per policy (millions)", ha="center", fontsize=11.5)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("results/training"))
    p.add_argument("--out", type=Path, default=Path("results/learning.png"))
    p.add_argument("--window", type=int)
    args = p.parse_args()
    plot(args.training, args.out, args.window)
