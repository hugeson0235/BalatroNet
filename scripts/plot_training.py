"""Plot training logs for the Transformer or MLP baselines."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(training, out):
    colors = {
        "transformer": "#2463A6",
        "small": "#087F78",
        "medium": "#C14D16",
        "large": "#4E4AB5",
    }
    available = [size for size in colors if (training / size / "events.jsonl").is_file()]
    if not available:
        raise ValueError(f"No training logs found under {training}")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    for size in available:
        with (training / size / "events.jsonl").open() as f:
            data = [
                d
                for line in f
                if line.endswith("\n") and (d := json.loads(line))["event"] == "update"
            ]
        if not data:
            raise ValueError(f"No updates for {size}")
        x = np.array([d["steps"] for d in data]) / 1e6
        counts = np.array([d["stake_decisions"] for d in data])
        n = counts.sum(1)
        values = [
            1000 * np.array([d["credited_blinds"] for d in data]) / n,
            1e6 * np.array([d["win_events"] for d in data]) / n,
            counts @ np.arange(1, 9) / n,
            1000 * np.array([d["reward"] for d in data]) / n,
        ]
        for ax, y in zip(axes.flat, values, strict=True):
            window = min(64, max(1, len(y) // 20))
            smooth = np.convolve(y, np.ones(window) / window, mode="valid")
            ax.plot(
                x[window - 1 :],
                smooth,
                color=colors[size],
                label=size.title(),
                lw=1.8,
                marker="." if len(data) < 12 else None,
            )
    for ax, title in zip(
        axes.flat,
        (
            "Paid blinds per 1,000 decisions",
            "Wins per million decisions",
            "Mean stake (White 1 to Gold 8)",
            "Reward per 1,000 decisions",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#d9e1ea")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_ylim(0.95, 8.05)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Training decisions per model (millions)")
    fig.suptitle("BalatroNet training", fontsize=16, weight="bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(args.training, args.out)
