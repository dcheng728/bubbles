"""Draw the schematic and PBJ scalar potentials used in the paper."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bubbles.config import DEFAULT


PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 14,
    "axes.titlesize": 19,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
}
FIGURE_SIZE = (8.2, 4.6)
SAVE_DPI = 220
FONT_SIZES = {"annotation": 16, "compact_annotation": 13, "symbol": 19}
LINE_WIDTHS = {"curve": 2.2, "guide": 1.1, "boundary": 1.1, "arrow": 1.3}
COLORS = {
    "black": "black",
    "guide": "#555555",
    "curve": "#245985",
    "true": "#13856f",
    "false": "#d0781c",
    "basin_true": "#6bbf9a",
    "basin_false": "#e8a05b",
    "boundary": "#536878",
    "true_text": "#116c5c",
    "false_text": "#a85f12",
    "grid": "#d9dfe3",
}


def plot_schematic(output):
    tilt = 0.12
    roots = np.sort(np.roots([1, 0, -1, -tilt]).real)
    minima = roots[np.array([3 * x**2 - 1 for x in roots]) > 0]
    barrier = roots[np.array([3 * x**2 - 1 for x in roots]) < 0][0]
    potential = lambda phi: 0.25 * (phi**2 - 1)**2 - tilt * phi
    false, true = sorted(minima, key=potential, reverse=True)
    phi = np.linspace(-1.55, 1.65, 1000)
    energy = potential(phi)
    vf, vt = potential(false), potential(true)
    epsilon_x = 1.52

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    ax.plot(phi, energy, color=COLORS["black"], linewidth=LINE_WIDTHS["curve"], zorder=3)
    for x, y, marker in ((false, vf, "o"), (barrier, potential(barrier), "s"), (true, vt, "o")):
        ax.scatter(x, y, marker=marker, facecolors="white", edgecolors=COLORS["black"], s=52, zorder=4)
    ax.hlines([vf, vt], [false, true], [epsilon_x, epsilon_x],
              color=COLORS["guide"], linestyle="--", linewidth=LINE_WIDTHS["guide"], zorder=2)
    ax.annotate("", xy=(epsilon_x, vf), xytext=(epsilon_x, vt),
                arrowprops={"arrowstyle": "<->", "color": COLORS["black"], "linewidth": LINE_WIDTHS["arrow"]})
    ax.text(epsilon_x + 0.06, (vf + vt) / 2, r"$\epsilon$", va="center", fontsize=FONT_SIZES["symbol"])
    ax.annotate(r"False vacuum $\phi_f$", xy=(false, vf), xytext=(-1.05, -0.27),
                arrowprops={"arrowstyle": "->", "color": COLORS["black"]},
                color=COLORS["black"], ha="center", fontsize=FONT_SIZES["annotation"])
    ax.annotate("Barrier", xy=(barrier, potential(barrier)), xytext=(-0.13, 0.48),
                arrowprops={"arrowstyle": "->", "color": COLORS["black"]},
                color=COLORS["black"], ha="center", fontsize=FONT_SIZES["annotation"])
    ax.annotate(r"True vacuum $\phi_t$", xy=(true, vt), xytext=(0.98, -0.34),
                arrowprops={"arrowstyle": "->", "color": COLORS["black"]},
                color=COLORS["black"], ha="center", fontsize=FONT_SIZES["annotation"])
    ax.set(xlim=(-1.55, 1.65), ylim=(-0.38, 0.75))
    ax.set_xlabel(r"Field value $\phi$", fontsize=PLOT_STYLE["axes.labelsize"])
    ax.set_ylabel(r"Potential $V(\phi)$", fontsize=PLOT_STYLE["axes.labelsize"])
    ax.set_title("Schematic metastable potential", fontsize=PLOT_STYLE["axes.titlesize"])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"Wrote {output}")


def plot_pbj(output, lam):
    barrier = np.arccos(-1 / lam**2)
    edge = max(2 * np.pi / 3, barrier + 0.05 * np.pi)
    x = np.linspace(-edge, 2 * np.pi + edge, 1200)
    y = -np.cos(x) + 0.5 * lam**2 * np.sin(x) ** 2

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    ax.plot(x / np.pi, y, color=COLORS["curve"], linewidth=LINE_WIDTHS["curve"], zorder=3)

    true_basins = [(-barrier, barrier), (2 * np.pi - barrier, 2 * np.pi + barrier)]
    false_basins = [(-2 * np.pi + barrier, -barrier),
                    (barrier, 2 * np.pi - barrier),
                    (2 * np.pi + barrier, 4 * np.pi - barrier)]
    for left, right in true_basins:
        ax.axvspan(left / np.pi, right / np.pi, color=COLORS["basin_true"], alpha=0.22, zorder=1)
    for left, right in false_basins:
        ax.axvspan(left / np.pi, right / np.pi, color=COLORS["basin_false"], alpha=0.15, zorder=1)

    maxima = [-barrier, barrier, 2 * np.pi - barrier, 2 * np.pi + barrier]
    for boundary in maxima:
        ax.axvline(boundary / np.pi, color=COLORS["boundary"], linestyle="--",
                   linewidth=LINE_WIDTHS["boundary"], zorder=2)

    ax.scatter([0, 1, 2], [-1, 1, -1], color=[COLORS["true"], COLORS["false"], COLORS["true"]],
               s=46, zorder=4)
    ax.annotate("true-vacuum basin", xy=(0, 0.23), xytext=(0, 0.70),
                arrowprops={"arrowstyle": "->", "color": COLORS["true"]},
                color=COLORS["true_text"], ha="center", fontsize=FONT_SIZES["compact_annotation"])
    ax.text(1, 1.24, "false vacuum", color=COLORS["false_text"], ha="center",
            fontsize=FONT_SIZES["compact_annotation"])

    ax.set(xlim=(x[0] / np.pi, x[-1] / np.pi), ylim=(-1.35, 1.65),
           xlabel=r"Field value $\phi/\phi_0$", ylabel=r"Potential $V(\phi)/V_0$",
           title=rf"PBJ potential ($\lambda={lam:g}$)")
    ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5],
                  [r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$", r"$5\pi/2$"])
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"Wrote {output}")


def main():
    plt.rcParams.update(PLOT_STYLE)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("writing/figures"))
    args = parser.parse_args()
    plot_schematic(args.output_dir / "V_phi.png")
    plot_pbj(args.output_dir / "bubble-potential.png", DEFAULT["lambda_"])


if __name__ == "__main__":
    main()
