"""Run and summarize the paper's simulation workflow."""

from math import sqrt
from statistics import mean

from .analysis import empirical_completion, independent_completion, summarize_pairs
from .calibration import find_critical_radius, measure_wall_speed
from .measurements import advance_and_measure, new_measurements
from .simulation import new_simulation, time


def run_experiment(config, *, progress=None):
    emit = progress or (lambda message: None)
    emit("Scanning critical radius")
    scan = find_critical_radius(config)
    result = {"config": config.copy(), "radius_scan": scan}
    radius = scan["critical_radius"]
    if radius is None:
        return {**result, "status": "no_growing_trial"}

    emit(f"Critical radius: {radius:g}. Measuring wall speed")
    wall = measure_wall_speed(config, radius)
    runs = []
    for i in range(config["runs"]):
        sim = new_simulation(config, seed=config["seed"] + i)
        obs = new_measurements(sim, radius)
        advance_and_measure(sim, obs, config["max_steps"])
        obs.update(seed=sim["seed"], time_observed=time(sim))
        runs.append(obs)
        emit(f"Run {i + 1}/{config['runs']}: {len(obs['births'])} births")
    births = sum(len(r["births"]) for r in runs)
    exposure = sum(r["false_exposure"] for r in runs)
    rate = births / exposure if exposure > 0 else None
    curve = empirical_completion(runs)
    initial_false = mean(1 - r["trace"][0][1] for r in runs)
    birth_radius = sqrt(2) * radius
    return {
        **result,
        "status": "complete",
        "runs": [
            {
                "seed": r["seed"],
                "t_completion": r["t_completion"],
                "time_observed": r["time_observed"],
                "false_area_time": r["false_exposure"],
                "births": r["births"],
                "conversion_trace": r["trace"],
            }
            for r in runs
        ],
        "births": births,
        "rate": rate,
        "wall": wall,
        "initial_false_fraction": initial_false,
        "birth_radius": birth_radius,
        "independent_t95": independent_completion(
            rate, wall["speed"], config["completion_fraction"],
            initial_false=initial_false, birth_radius=birth_radius),
        "completed_fraction": len(curve["times"]) / len(runs),
        "completion_curve": curve,
        "correlations": summarize_pairs(runs, config),
    }
