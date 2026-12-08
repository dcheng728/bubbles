# Bubble simulations

From the repository root, activate the project environment:

```sh
conda activate ia-cosmology
```

The simulator uses NumPy and SciPy. Plotting also uses Matplotlib.

```sh
PYTHONPATH=src python -m scripts.find_critical_radius
PYTHONPATH=src python -m scripts.run_experiment
PYTHONPATH=src python -m scripts.plot_results
PYTHONPATH=src python -m interface.server
```

Open `http://127.0.0.1:8765` for the lab. Turn off **Thermal noise**, choose a planted radius, click **Plant at center** or click the field, then press **Run**. Each trial starts from a fresh false vacuum and uses the same growth test as the command-line scan. Compare the area traces and try smaller or larger circles. **Use this radius for detection** applies the current growing trial's radius and restarts with noise on.

The default settings live in `src/bubbles/config.py`. The experiment accepts `--runs`, `--seed`, and a JSON file passed with `--config` for overrides. To replay a lab run where you did not plant a bubble manually, pass `--runs 1` and the lab seed, plus a JSON file with any changed physical parameters. The saved result includes the settings and each run's seed.

Generated files go under `results/`. Each experiment saves the radius scan, wall-speed fits, birth events, conversion traces, and the observed and reference pair counts. Missing estimates are saved as `null`. The independent prediction is unavailable when the measured rate is zero or no usable wall-speed fit is found.

The experiment uses the same true-vacuum basin criterion for bubble patches and completion. Correlation trials use the unoccupied sites from the preceding check. Observed pairs without eligible trial sites are retained in `unmatched_observed` and excluded from the correlation ratio. The independent-spawning prediction starts at the measured ensemble mean `initial_false_fraction`.
