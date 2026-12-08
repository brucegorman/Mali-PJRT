"""Render the per-step CIFAR-10 loss traces from a matched phone sweep."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


STYLES = {
    ("cpu", "fp32"): ("CPU FP32", "#172554", "-"),
    ("cpu", "mixed"): ("CPU mixed", "#2563eb", "--"),
    ("mali", "fp32"): ("Mali FP32", "#9a3412", "-"),
    ("mali", "mixed"): ("Mali mixed", "#ea580c", "--"),
}
NAMES = {"tiny-vit": "Tiny ViT", "mobilenet-v2-small": "MobileNetV2-small", "resnet-8": "ResNet-8"}


def plot(data, output):
    trials = [r for r in data["trials"] if r["round"] == 1]
    if not trials:
        raise ValueError("The summary contains no first-round trials")
    models = list(dict.fromkeys(r["model"] for r in trials))
    batches = sorted({r["batch"] for r in trials})
    fig, axes = plt.subplots(len(models), len(batches), squeeze=False,
                             figsize=(3.65 * len(batches), 2.5 * len(models)))
    for row, model in enumerate(models):
        for col, batch in enumerate(batches):
            ax = axes[row, col]
            for r in trials:
                if r["model"] != model or r["batch"] != batch:
                    continue
                _, color, linestyle = STYLES[r["platform"], r["precision"]]
                losses = r["training_loss"]
                ax.plot(np.arange(1, len(losses) + 1), losses, color=color, linestyle=linestyle, linewidth=1.3)
            ax.set_title(f"{NAMES[model]}, batch {batch}", fontsize=10)
            ax.grid(axis="y", linewidth=0.4, alpha=0.35)
            if col == 0:
                ax.set_ylabel("Cross-entropy")
            if row == len(models) - 1:
                ax.set_xlabel("Optimizer update")
    handles = [plt.Line2D([], [], color=color, linestyle=linestyle, label=label)
               for label, color, linestyle in STYLES.values()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if len(models) == 1 else 0.94))
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text(encoding="utf-8")), args.output)
