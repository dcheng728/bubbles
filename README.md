# Bubble Growth and the Final Stage of a Thermal Phase Transition

This repository contains the [paper](writing/main.tex), the two-dimensional lattice simulations, and an interactive lab for exploring bubble formation and growth.

## Bubbles in 1st Order Phase Transitions

[Run the simulation in your browser](https://dcheng728.github.io/bubbles/). The lab uses the same Python lattice simulator as the paper. It loads NumPy and SciPy through Pyodide on first use.

- Leave **Thermal noise** on to watch bubbles form and grow. Click the lattice or choose **Plant at center** to seed a bubble.
- To estimate the critical radius, turn off **Thermal noise**, choose a radius, plant a bubble, and press **Run**. Try smaller and larger radii to bracket the growth threshold.
- Change temperature, damping, or potential shape during a run. Choose **Paper parameters** and then **Restart** to start again with the paper's settings.

To preview the site locally, run this from the repository root and open [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

## Reproduce the paper

Use Python with NumPy, SciPy, and Matplotlib. The paper settings are in [`src/bubbles/config.py`](src/bubbles/config.py).

```sh
python -m pip install numpy scipy matplotlib
PYTHONPATH=src python -m scripts.run_experiment --output results/paper-256/experiment.json
PYTHONPATH=src python -m scripts.plot_bubble_snapshots results/paper-256/experiment.json
PYTHONPATH=src python -m scripts.plot_results results/paper-256/experiment.json \
  --output writing/figures --completion-only --growth-diagnostics
(cd writing && latexmk -pdf main.tex)
```

The batch script saves the run settings, birth events, wall trajectories, and conversion histories as JSON. It accepts `--runs`, `--seed`, and `--config` to override the defaults. To run just the critical radius scan, use `PYTHONPATH=src python -m scripts.find_critical_radius`.

The manuscript, proposal, bibliography, and figures are in [`writing/`](writing/). For Overleaf, select `writing/main.tex` as the main document.

## Publish to GitHub Pages

After pushing, open **Settings → Pages**, select **Deploy from a branch**, and choose the branch with `index.html` and the **`/ (root)`** folder. The site runs entirely in the browser and needs only static hosting.
