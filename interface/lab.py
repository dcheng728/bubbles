"""Interactive lab controls for the browser worker and the shared simulator."""

import json

import numpy as np

from bubbles.calibration import advance_growth_trial, start_growth_trial
from bubbles.config import DEFAULT, box_length, configured
from bubbles.measurements import advance_and_measure, new_measurements, observe
from bubbles.model import converted_sites, potential
from bubbles.simulation import new_simulation, plant, time, update_bath, update_force

SETTINGS = {"temperature", "damping", "lambda_", "seed"}
MAX_BATH_PARAMETER = 50
MAX_TRACE_POINTS = 2048


def reset(lab, config, *, noise):
    if lab and config != lab["sim"]["config"]:
        lab["tried"] = {}
    sim = new_simulation(config, thermal_initial=noise, noise=noise)
    lab.update(sim=sim, noise=noise, growth=None, measurements=new_measurements(sim))


def checked_settings(settings):
    config = configured(**settings)
    if max(config["temperature"], config["damping"]) > MAX_BATH_PARAMETER:
        raise ValueError(f"Temperature and damping must be at most {MAX_BATH_PARAMETER}.")
    if config["seed"] > 2**53 - 1:
        raise ValueError("The seed is too large for the lab.")
    return config


def update_run_settings(lab, settings):
    if settings.keys() - SETTINGS:
        raise ValueError("Unrecognized lab setting.")
    sim = lab["sim"]
    old = sim["config"]
    config = checked_settings(old | settings)
    changed = {key for key in settings if old[key] != config[key]}
    sim["config"] = config
    if "seed" in changed:
        sim.update(seed=config["seed"], rng=np.random.default_rng(config["seed"]))
    if changed & {"temperature", "damping"}:
        update_bath(sim, noise=lab["noise"])
    if "lambda_" in changed:
        update_force(sim)
    if changed & {"damping", "lambda_"}:
        lab["tried"] = {}
        if lab["growth"] is not None:
            lab.update(growth=None, measurements=new_measurements(sim))
        elif "lambda_" in changed:
            observe(sim, lab["measurements"])


def snapshot(lab):
    sim, obs = lab["sim"], lab["measurements"]
    growth = lab["growth"]
    trial = growth["result"] if growth is not None else None
    return {
        "config": sim["config"], "noise": lab["noise"], "step": sim["step"], "time": time(sim),
        "trace": obs["trace"] if obs is not None else [],
        "converted": (obs["trace"][-1][1] if obs is not None else
                      float(converted_sites(sim["config"], sim["field"]).mean())),
        "t_completion": obs["t_completion"] if obs is not None else None,
        "finished": trial is not None and trial["grows"] is not None,
        "trial": trial, "tried": sorted(lab.get("tried", {}).items()),
    }


def plant_in_lab(lab, data):
    sim = lab["sim"]
    config = sim["config"]
    center = (config["sites"] // 2) / config["sites"]
    site = (float(data.get("x", center)), float(data.get("y", center)))
    if any(not 0 <= value <= 1 for value in site):
        raise ValueError("Planting coordinates must lie on the grid.")
    vacuum = data.get("vacuum", 0)
    if type(vacuum) is not int or vacuum not in {0, 1}:
        raise ValueError("Choose either neighboring true vacuum.")
    radius = float(data["radius"])
    if lab["noise"]:
        length = box_length(config)
        plant(sim, radius, x=site[0] * length, y=site[1] * length, vacuum=vacuum)
    else:
        x, y = (round(value * config["sites"]) * config["spacing"] for value in site)
        growth = start_growth_trial(config, radius, x=x, y=y, vacuum=vacuum)
        lab.update(growth=growth, sim=growth["sim"], measurements=None)


def apply_action(lab, path, data):
    sim, growth = lab["sim"], lab["growth"]
    if path == "reset":
        if data.keys() - (SETTINGS | {"noise"}):
            raise ValueError("Unrecognized lab setting.")
        noise = data.get("noise", True)
        if type(noise) is not bool:
            raise ValueError("Noise must be on or off.")
        settings = {key: data[key] for key in SETTINGS if key in data}
        config = checked_settings(sim["config"] | settings)
        reset(lab, config, noise=noise)
    elif path == "settings":
        update_run_settings(lab, data)
    elif path == "advance":
        steps = data.get("steps")
        if type(steps) is not int or not 1 <= steps <= 64:
            raise ValueError("Advance must request 1 to 64 steps.")
        if growth is None:
            obs = lab["measurements"]
            advance_and_measure(sim, obs, steps, respect_run_limits=False)
            trace = obs["trace"]
            if len(trace) > MAX_TRACE_POINTS:
                trace[:] = trace[:-1:2] + trace[-1:]
        else:
            advance_growth_trial(growth, steps)
            result = growth["result"]
            if result["grows"] is not None:
                lab.setdefault("tried", {})[result["radius"]] = result["grows"]
    elif path == "plant":
        plant_in_lab(lab, data)
    else:
        raise ValueError("Unknown lab action.")
    return snapshot(lab)


def make_lab():
    lab = {}
    reset(lab, configured(), noise=True)
    return lab


def request(lab, path, data):
    """Return the readout as JSON, with the field transferred separately."""
    try:
        if path == "state":
            result = snapshot(lab)
        elif path == "defaults":
            result = DEFAULT
        elif path == "potential":
            x = np.linspace(0, 2 * np.pi, 129)
            result = np.column_stack((x, potential(lab["sim"]["config"], x))).tolist()
        else:
            result = apply_action(lab, path, json.loads(data))
        return json.dumps(result, allow_nan=False, separators=(",", ":"))
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"error": str(error)})


def field_values(lab):
    return lab["sim"]["field"].ravel().astype(np.float32)
