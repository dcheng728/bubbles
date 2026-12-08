"""Draw the PBJ potential and mark its true-vacuum basins."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bubbles.config import DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/bubble-potential.png"))
    args = parser.parse_args()

    lam = DEFAULT["lambda_"]
    barrier = np.arccos(-1 / lam**2)
    x = np.linspace(-2 * np.pi / 3, 8 * np.pi / 3, 1200)
    y = -np.cos(x) + 0.5 * lam**2 * np.sin(x) ** 2

    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    ax.plot(x / np.pi, y, color="#245985", linewidth=2.4, zorder=3)

    true_basins = [(-barrier, barrier), (2 * np.pi - barrier, 2 * np.pi + barrier)]
    false_basins = [(-2 * np.pi + barrier, -barrier),
                    (barrier, 2 * np.pi - barrier),
                    (2 * np.pi + barrier, 4 * np.pi - barrier)]
    for left, right in true_basins:
        ax.axvspan(left / np.pi, right / np.pi, color="#6bbf9a", alpha=0.22, zorder=1)
    for left, right in false_basins:
        ax.axvspan(left / np.pi, right / np.pi, color="#e8a05b", alpha=0.15, zorder=1)

    maxima = [-barrier, barrier, 2 * np.pi - barrier, 2 * np.pi + barrier]
    for boundary in maxima:
        ax.axvline(boundary / np.pi, color="#536878", linestyle="--", linewidth=1.1, zorder=2)

    ax.scatter([0, 1, 2], [-1, 1, -1], color=["#13856f", "#d0781c", "#13856f"], s=46, zorder=4)
    ax.annotate("true-vacuum basin", xy=(0, -0.35), xytext=(-0.30, 0.10),
                arrowprops={"arrowstyle": "->", "color": "#13856f"},
                color="#116c5c", ha="center", fontsize=11)
    ax.text(1, 1.24, "false vacuum", color="#a85f12", ha="center", fontsize=11)

    ax.set(xlim=(-2 / 3, 8 / 3), ylim=(-1.35, 1.65),
           xlabel=r"Field value $\phi/(\pi\phi_0)$", ylabel=r"Potential $V(\phi)/V_0$",
           title=rf"PBJ potential ($\lambda={lam:g}$)")
    ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5],
                  [r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$", r"$5\pi/2$"])
    ax.grid(axis="y", color="#d9dfe3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
