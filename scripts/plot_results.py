"""Plot saved completion times, growth diagnostics, and birth correlations."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


def plot_growth_diagnostics(result, output):
    """Plot calibration data and estimate speed over the shared early radius range."""
    scan = result["radius_scan"]
    critical = scan["critical_radius"]
    lower, upper = 2 * critical, 3 * critical
    fig, (scan_ax, wall_ax) = plt.subplots(
        1, 2, figsize=(7, 3.3), sharex=True, sharey=True, layout="constrained")
    for trial in scan["trials"]:
        radius = trial["radius"]
        if abs(radius - critical) <= result["config"]["radius_step"]:
            scan_ax.plot(trial["times"], np.sqrt(np.asarray(trial["areas"]) / np.pi),
                         label=rf"$R(0)\mu={radius:g}$")
    scan_ax.set(title="Radius scan with noise off", xlabel=r"Time $t\mu$",
                ylabel=r"Equivalent radius $R\mu$")
    scan_ax.legend()

    speeds = []
    wall_ax.axhspan(lower, upper, color="0.9", label="Exploratory fit range")
    for trial in result["wall"]["trials"]:
        times, radii = np.asarray(trial["times"]), np.asarray(trial["radii"])
        wall_ax.plot(times, radii, lw=1)
        fit = (radii >= lower) & (radii <= upper)
        if fit.sum() >= 4:
            speed = np.polyfit(times[fit], radii[fit], 1)[0]
            if 0 < speed <= 1:
                speeds.append(speed)
    wall_ax.set(title="Planted bubbles with noise", xlabel=r"Time $t\mu$")
    scan_ax.set(xlim=(0, None), ylim=(0, None))
    scan_ax.xaxis.set_major_locator(MultipleLocator(50))
    scan_ax.yaxis.set_major_locator(MultipleLocator(50))
    wall_ax.legend()
    fig.savefig(output / "bubble-calibration.png", dpi=300)
    plt.close(fig)

    return float(np.mean(speeds)) if speeds else None


def plot_conversion_history(result, speed, output):
    """Compare individual conversion traces with the independent model."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
    for i, run in enumerate(result["runs"]):
        t, converted = np.asarray(run["conversion_trace"]).T
        ax.plot(t, converted, color="tab:blue", alpha=0.22, lw=0.9,
                label="Individual simulation runs" if i == 0 else None)
    end_time = max(run["conversion_trace"][-1][0] for run in result["runs"])
    times = np.linspace(0, end_time, 500)
    radius = result["birth_radius"]
    mean = np.pi * result["rate"] * ((radius + speed * times)**3 - radius**3) / (3 * speed)
    converted = 1 - result["initial_false_fraction"] * np.exp(-mean)
    ax.plot(times, converted, color="tab:orange", lw=2.2, label="Independent model")
    threshold = result["config"]["completion_fraction"]
    ax.axhline(threshold, color="0.35", ls=":", label=f"{threshold:.0%} conversion")
    ax.set(xlabel=r"Time $t\mu$", ylabel="Converted fraction", xlim=(0, end_time), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    fig.savefig(output / "conversion-history.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("results/experiment.json"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    parser.add_argument("--completion-only", action="store_true")
    parser.add_argument("--growth-diagnostics", action="store_true")
    args = parser.parse_args()
    try:
        result = json.loads(args.data.read_text())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if result.get("status") != "complete":
        parser.error("The experiment did not produce an ensemble to plot.")
    args.output.mkdir(parents=True, exist_ok=True)
    exploratory = None
    if args.growth_diagnostics:
        from bubbles.analysis import independent_completion

        speed = plot_growth_diagnostics(result, args.output)
        exploratory = independent_completion(
            result["rate"], speed, result["config"]["completion_fraction"],
            initial_false=result["initial_false_fraction"], birth_radius=result["birth_radius"])
        if exploratory is not None and speed is not None and (result["rate"] or 0) > 0:
            plot_conversion_history(result, speed, args.output)

    fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
    curve = result["completion_curve"]
    config = result["config"]
    cap = config["max_steps"] * config["dt"]
    horizon = cap
    predicted = result["independent_t95"]
    if result["completed_fraction"] == 1 and curve["times"]:
        horizon = 1.05 * max(curve["times"][-1], predicted or 0, exploratory or 0)
    times = [0, *curve["times"], horizon]
    fractions = [0, *curve["fractions"], result["completed_fraction"]]
    ax.step(times, fractions, where="post", label="Simulation")
    if result["completed_fraction"] == 1 and curve["times"]:
        midpoint = median(run["t_completion"] for run in result["runs"])
        ax.axvline(midpoint, color="0.35", linestyle=":", label="Simulation median")
    if predicted is not None:
        ax.axvline(predicted, color="tab:orange", linestyle="--", label="Independent model")
    if exploratory is not None:
        ax.axvline(exploratory, color="tab:orange", linestyle="--",
                   label="Independent model (exploratory)")
    ax.set(xlabel=r"Time $t\mu$", ylabel="Fraction of runs completed", ylim=(0, 1.03))
    ax.legend()
    fig.savefig(args.output / "completion.png", dpi=300)
    plt.close(fig)
    if args.completion_only:
        return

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
