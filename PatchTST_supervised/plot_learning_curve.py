"""Plot a learning curve from a PatchTST training log.

Usage:
    python plot_learning_curve.py logs/LongForecasting/96_reproduce_PatchTST_ETTm1_336.log
    python plot_learning_curve.py <log> --test          # also plot test loss
    python plot_learning_curve.py <log> -o figure.png   # choose output path
"""
import argparse
import os
import re

import matplotlib.pyplot as plt

EPOCH_LINE = re.compile(
    r"Epoch: (\d+), Steps: \d+ \| Train Loss: ([\d.]+) Vali Loss: ([\d.]+) Test Loss: ([\d.]+)"
)

# Categorical slots 1-3, in fixed order.
COLORS = {"Train": "#2a78d6", "Validation": "#eb6834", "Test": "#1baf7a"}
INK_PRIMARY = "#1f1f1e"
INK_MUTED = "#6b6a63"
GRID = "#e4e3dd"


def parse_log(path):
    epochs, train, val, test = [], [], [], []
    with open(path) as f:
        for line in f:
            m = EPOCH_LINE.search(line)
            if m:
                epochs.append(int(m.group(1)))
                train.append(float(m.group(2)))
                val.append(float(m.group(3)))
                test.append(float(m.group(4)))
    if not epochs:
        raise SystemExit(f"No epoch lines found in {path}")
    return epochs, train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("-o", "--out", help="output image path (default: next to the log, .png)")
    parser.add_argument("--test", action="store_true", help="also plot test loss")
    parser.add_argument("--title", help="figure title (default: from log file name)")
    args = parser.parse_args()

    epochs, train, val, test = parse_log(args.log)
    series = {"Train": train, "Validation": val}
    if args.test:
        series["Test"] = test

    best_i = min(range(len(val)), key=val.__getitem__)
    best_epoch = epochs[best_i]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for name, values in series.items():
        ax.plot(epochs, values, color=COLORS[name], linewidth=2, label=name)
        # Direct label at the end of each line.
        ax.annotate(
            name, (epochs[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=9, color=INK_PRIMARY,
        )

    # Mark the epoch whose checkpoint is saved (lowest validation loss).
    ax.axvline(best_epoch, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.plot(best_epoch, val[best_i], "o", markersize=8, color=COLORS["Validation"],
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.annotate(
        f"Best validation: epoch {best_epoch} ({val[best_i]:.4f})",
        (best_epoch, ax.get_ylim()[1]), xytext=(4, -4), textcoords="offset points",
        va="top", fontsize=8.5, color=INK_MUTED,
    )

    title = args.title or os.path.splitext(os.path.basename(args.log))[0]
    ax.set_title(title, loc="left", fontsize=11, color=INK_PRIMARY)
    ax.set_xlabel("Epoch", color=INK_MUTED)
    ax.set_ylabel("MSE loss (normalized)", color=INK_MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xlim(epochs[0], epochs[-1] + max(1, len(epochs) * 0.12))  # room for end labels

    fig.tight_layout()
    out = args.out or os.path.splitext(args.log)[0] + "_curve.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}  (best validation loss at epoch {best_epoch})")


if __name__ == "__main__":
    main()
