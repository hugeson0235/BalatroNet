"""Regenerate the training chart from the checked-in stage summaries."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK = "#192B38"
GREY = "#566976"
GRID = "#DCE5EA"
BLUE = "#135BA1"
ORANGE = "#B94914"


def learning_curve(history: dict, output: Path):
    """The horizontal axis includes training beyond a chosen checkpoint."""
    with mpl.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK}):
        fig, ax = plt.subplots(figsize=(10, 4.9), layout=None)
        fig.subplots_adjust(left=0.085, right=0.975, top=0.74, bottom=0.23)
        fig.text(0.06, 0.905, "Wins during training", weight="bold", fontsize=20)
        fig.text(0.06, 0.838, "Red Deck  /  White Stake  /  Ante 8", color=GREY)
        last = 0
        marker = None
        total = history["totals"]["decisions"] / 1e6
        peak = 0
        for idx, stage in enumerate(history["stages"]):
            cfg = stage["settings"]
            delta = cfg["envs"] * cfg["horizon"] / 1e6
            sample = stage["train"]
            val = stage["validation"]
            if idx:
                ax.axvline(last, lw=1, ls=(0, (3, 3)), color=GREY, alpha=0.65)
            x = np.asarray([last + r["update"] * delta for r in sample])
            y = np.asarray([r["wins"] / max(1, r["episodes"]) for r in sample])
            xx = np.asarray([last + r["update"] * delta for r in val])
            yy = np.asarray([r["win_rate"] for r in val])
            peak = max(peak, y.max(initial=0), yy.max(initial=0))
            ax.plot(
                x,
                y,
                color=ORANGE,
                lw=1.9,
                label="Training · sampled" if not idx else None,
            )
            ax.plot(
                xx,
                yy,
                color=BLUE,
                lw=1.8,
                marker=".",
                ms=4,
                label="Validation · greedy" if not idx else None,
            )
            for vx, vy, event in zip(xx, yy, val, strict=True):
                if event["sha256"] == history["model"]["sha256"]:
                    marker = vx, vy
            width = stage["totals"]["decisions"] / 1e6
            if width > total * 0.038 or idx == len(history["stages"]) - 1:
                ax.text(
                    (last + 0.5 * width + 0.006 * total) / (total * 1.018),
                    1.028,
                    stage["name"],
                    transform=ax.transAxes,
                    fontsize=9,
                    color=GREY,
                    weight="bold",
                    ha="center",
                )
            last += width
        if marker:
            ax.scatter(
                *marker,
                s=85,
                color="white",
                edgecolors=BLUE,
                linewidths=2.5,
                zorder=5,
                label="Published policy",
            )
        ax.set(
            xlim=(-0.006 * total, total * 1.012),
            ylim=(0, min(1.01, np.ceil((peak + 0.035) * 10) / 10)),
        )
        ax.set_xlabel("Cumulative training decisions (millions)", labelpad=9)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(8, steps=(1, 2, 5, 10)))
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=7, colors=GREY)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.01, 1.275),
            ncol=3,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.6,
            fontsize=10,
            labelcolor=INK,
        )
        fig.text(
            0.06,
            0.045,
            "Letters mark training stages. Validation deals guide checkpoint selection. "
            "Separate test deals measure generalization.",
            fontsize=9.5,
            color=GREY,
        )
        fig.savefig(output, dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    learning_curve(json.loads((RESULTS / "history.json").read_text()), RESULTS / "training.png")
