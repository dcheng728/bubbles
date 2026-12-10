"""Replay five completed runs and plot five snapshots of each field."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bubbles.model import FALSE_VACUUM, PERIOD, converted_sites
from bubbles.simulation import advance, new_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("writing/figures/bubble-growth.png"))
    args = parser.parse_args()

    result = json.loads(args.data.read_text())
    config = result["config"]
    completed = [run for run in result["runs"] if run["t_completion"] is not None]
    if len(completed) < 5:
        parser.error("The experiment has fewer than five completed runs to plot.")
    runs = sorted(completed, key=lambda run: run["seed"])[:5]

    percentages = (20, 40, 60, 80, 100)
    fig, axes = plt.subplots(len(runs), len(percentages), figsize=(8.4, 8.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)
    for ax, percent in zip(axes[0], percentages):
        ax.set_title(rf"{percent}% of $t_{{95}}$", fontsize=12)
    for row, run in zip(axes, runs):
        seed = run["seed"]
        sim = new_simulation(config, seed=seed)
        row[0].set_ylabel(f"Seed {seed}", fontsize=12)
        for ax, percent in zip(row, percentages):
            target = percent * run["t_completion"] / 100
            t, saved_fraction = min(run["conversion_trace"], key=lambda point: abs(point[0] - target))
            advance(sim, round(t / config["dt"]) - sim["step"])
            field = sim["field"]
            if converted_sites(config, field).mean() != saved_fraction:
                raise ValueError(f"Replay differs from the saved conversion for seed {seed} at t={t:g}.")
            displacement = np.abs((field - FALSE_VACUUM + PERIOD / 2) % PERIOD - PERIOD / 2)
            image = ax.imshow(displacement / np.pi, cmap="viridis", vmin=0, vmax=1,
                              origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

    scale = fig.colorbar(image, ax=axes, location="bottom", ticks=[0, 1], shrink=0.8, aspect=35, pad=0.02)
    scale.ax.set_xticklabels(["False vacuum", "True vacuum"])
    scale.set_label("Field displacement from the false vacuum")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    seeds = ", ".join(str(run["seed"]) for run in runs)
    print(f"Wrote {args.output} from seeds {seeds}.")


if __name__ == "__main__":
    main()
