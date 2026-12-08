"""Seeded experiments for the detection radius and wall speed."""

import numpy as np

from .config import box_length, steps_at
from .measurements import periodic_components
from .model import in_basin
from .simulation import advance, new_simulation, plant, time


def start_growth_trial(config, radius, *, x=None, y=None, vacuum=0):
    sim = new_simulation(config, thermal_initial=False, noise=False)
    plant(sim, radius, x=x, y=y, vacuum=vacuum)
    check = steps_at(config, config["growth_check_time"])
    end = steps_at(config, config["growth_end_time"])
    schedule = sorted(set(range(0, end + 1, config["check_steps"])) | {check, end})
    return {
        "sim": sim, "vacuum": vacuum, "check": check, "schedule": schedule,
        "result": {"radius": float(radius), "times": [0.0], "areas": [seeded_area(sim, vacuum)],
                   "grows": None},
    }


def seeded_area(sim, vacuum):
    config = sim["config"]
    return float(np.count_nonzero(in_basin(config, sim["field"], vacuum)) * config["spacing"]**2)


def advance_growth_trial(trial, steps):
    sim, result, schedule = trial["sim"], trial["result"], trial["schedule"]
    stop = min(sim["step"] + steps, schedule[-1])
    for step in schedule[len(result["times"]):]:
        if step > stop:
            break
        advance(sim, step - sim["step"])
        result["times"].append(time(sim))
        result["areas"].append(seeded_area(sim, trial["vacuum"]))
    advance(sim, stop - sim["step"])
    if stop == schedule[-1]:
        areas = result["areas"]
        result["grows"] = areas[-1] > max(areas[0], areas[schedule.index(trial["check"])])


def find_critical_radius(config, *, progress=None):
    """Run the paper's deterministic growth scan, recording area versus time."""
    low, high, step = (config[key] for key in ("radius_min", "radius_max", "radius_step"))
    radii = low + step * np.arange(int(np.floor((high - low) / step + 1e-10)) + 1)
    trials = []
    critical = None
    for radius in radii:
        trial = start_growth_trial(config, radius)
        advance_growth_trial(trial, trial["schedule"][-1])
        result = trial["result"]
        trials.append(result)
        if result["grows"] and critical is None:
            critical = result["radius"]
        if progress is not None:
            progress(len(trials), len(radii), result)
    return {"critical_radius": critical, "trials": trials}


def measure_wall_speed(config, critical_radius):
    """Fit the equivalent radius of a seeded, isolated true-vacuum basin."""
    seed_radius = config["wall_seed_factor"] * critical_radius
    fit_start = config["wall_fit_start_factor"] * critical_radius
    fit_stop = config["wall_fit_stop_fraction"] * box_length(config)
    samples = []
    for i in range(config["wall_speed_runs"]):
        seed = int(np.random.SeedSequence([config["seed"], 2, i]).generate_state(1)[0])
        sim = new_simulation(config, seed=seed)
        if fit_start >= fit_stop:
            samples.append({"seed": seed, "speed": None, "times": [], "radii": []})
            continue
        plant(sim, seed_radius)
        center = (config["sites"] // 2, config["sites"] // 2)
        patch = None
        previous_other = np.zeros(sim["field"].shape, dtype=bool)
        times, radii = [], []
        crossed_fit_window = False
        for _ in range(config["max_steps"] // config["check_steps"] + 1):
            labels = periodic_components(in_basin(config, sim["field"], 0))
            if patch is None:
                planted_label = labels[center]
            else:
                overlap = np.bincount(labels[patch], minlength=int(labels.max()) + 1)
                overlap[0] = 0
                planted_label = np.argmax(overlap) if overlap.any() else 0
            if planted_label == 0:
                break
            patch = labels == planted_label
            if np.any(patch & previous_other):
                break
            radius = config["spacing"] * np.sqrt(np.count_nonzero(patch) / np.pi)
            if radius >= fit_stop:
                crossed_fit_window = True
                break
            times.append(time(sim))
            radii.append(float(radius))
            counts = np.bincount(labels.ravel())
            large_neighbors = counts * config["spacing"]**2 >= np.pi * critical_radius**2
            large_neighbors[[0, planted_label]] = False
            previous_other = large_neighbors[labels]
            if sim["step"] == config["max_steps"]:
                break
            advance(sim, config["check_steps"])
        fit = np.asarray(radii) >= fit_start
        speed = None
        if crossed_fit_window and np.count_nonzero(fit) >= 4:
            slope = float(np.polyfit(np.asarray(times)[fit], np.asarray(radii)[fit], 1)[0])
            if 0 < slope <= 1:
                speed = slope
        samples.append({"seed": seed, "times": times, "radii": radii, "speed": speed})
    usable = [s["speed"] for s in samples if s["speed"] is not None]
    return {"speed": float(np.mean(usable)) if usable else None, "trials": samples}
