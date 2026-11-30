"""Render PDFs and PNGs from the recorded results."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(Path("results", f"{name}.{extension}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def replication(data):
    fig, axis = plt.subplots(figsize=(8, 4))
    methods = ["rotation", "self", "random", "shuffle"]
    names = ["Factual rotation", "Self-swap", "Random rotation", "Shuffled pairs"]
    for index, (branch, label, colour) in enumerate([
        ("filtered", "Filtered fit", "#096f73"),
        ("unfiltered", "Unfiltered fit", "#ad592a"),
    ]):
        conditions = data[branch]["common_clean_test"]["conditions"]
        heights = np.array([conditions[key]["accuracy"] for key in methods]) * 100
        bounds = np.array([conditions[key]["ci95"] for key in methods]).T * 100
        ys = np.arange(len(methods)) + (index - 0.5) * 0.19
        axis.errorbar(heights, ys, xerr=np.abs(bounds - heights[None]),
                      fmt="o", capsize=4, c=colour, label=label)
    axis.set_yticks(range(len(methods)), names)
    axis.invert_yaxis()
    axis.set_xlabel("Held-out swaps yielding the donor’s answer (%)")
    n = data["filtered"]["common_clean_test"]["conditions"]["rotation"]["n"]
    axis.set_title(f"Qwen2.5-1.5B → Granite-3.1-2B | {n} common clean swaps")
    axis.legend(loc="best", frameon=False)
    axis.grid(axis="x", alpha=0.25)
    save(fig, "factual-transfer")


def native(data):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True,
                            layout="constrained")
    model_names = {"qwen15": "Qwen2.5-1.5B", "granite2": "Granite-3.1-2B"}
    for row, (model, label) in enumerate(model_names.items()):
        results = data["models"][model]
        for col, (concept, kind, measure) in enumerate([
            ("valence", "valence", "Positive sentiment"),
            ("selfother", "feelings", "First person in feelings answer"),
            ("selfother", "toe", "Own-pain keyword"),
        ]):
            axis = axes[row, col]
            run = results[concept]
            axis.set_title(f"{measure}\n{label}, block {run['layer']}", fontsize=10)
            for cond, result in run["results"][kind].items():
                axis.plot(data["doses"], result["means"], marker="o",
                          label=cond.replace("_", " "))
            axis.set_xticks(data["doses"])
            axis.set_ylim(-0.02, 1.02)
            axis.grid(alpha=0.22)
            if row:
                axis.set_xlabel("Dose × native direction norm")
    axes[0, 0].set_ylabel("Mean score")
    axes[1, 0].set_ylabel("Mean score")
    axes[0, 2].legend(frameon=False, loc="best")
    fig.suptitle("Exploratory native dose responses")
    save(fig, "native-dose-response")


if __name__ == "__main__":
    replication(json.loads(Path("results/replication.json").read_text()))
    native(json.loads(Path("results/native-pilot.json").read_text()))
