"""Plot the saved completion times and birth correlations."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("results/experiment.json"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    try:
        result = json.loads(args.data.read_text())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if result.get("status") != "complete":
        parser.error("The experiment did not produce an ensemble to plot.")
    args.output.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(layout="constrained")
    curve = result["completion_curve"]
    config = result["config"]
    cap = config["max_steps"] * config["dt"]
    times = [0, *curve["times"], cap]
    fractions = [0, *curve["fractions"], result["completed_fraction"]]
    ax.step(times, fractions, where="post", label="Simulation")
    predicted = result["independent_t95"]
    if predicted is not None:
        ax.axvline(predicted, color="tab:orange", linestyle="--", label="Independent spawning")
    ax.set(xlabel=r"Time $t\mu$", ylabel="Fraction of runs that reached completion", ylim=(0, 1.03))
    ax.legend()
    fig.savefig(args.output / "completion.png", dpi=180)
    plt.close(fig)

    correlation = result["correlations"]
    g = np.asarray(correlation["g"], dtype=float)
    fig, ax = plt.subplots(layout="constrained")
    mesh = ax.pcolormesh(correlation["delay_edges"], correlation["distance_edges"],
                         np.ma.masked_invalid(g), shading="flat")
    if np.any(np.isfinite(g)):
        fig.colorbar(mesh, ax=ax, label=r"$g(r,\tau)$")
    else:
        ax.text(.5, .5, "No bins have reference pairs", transform=ax.transAxes, ha="center")
    ax.set(xlabel=r"Delay $\tau\mu$", ylabel=r"Separation $r\mu$")
    fig.savefig(args.output / "birth_correlations.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
