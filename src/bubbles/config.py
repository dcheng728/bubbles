"""Paper defaults in units with phi0 = mu = 1."""

from math import isclose, isfinite, sqrt

DEFAULT = {
    "sites": 256,
    "spacing": 2.0,
    "dt": 0.60,
    "check_steps": 4,
    "potential_scale": 0.008,
    "lambda_": 1.3,
    "temperature": 0.5,
    "damping": 0.01,
    "runs": 32,
    "max_steps": 9600,
    "seed": 12340,
    "completion_fraction": 0.95,
    "radius_min": 4.0,
    "radius_max": 64.0,
    "radius_step": 1.0,
    "growth_check_time": 240.0,
    "growth_end_time": 300.0,
    "random_sites": 100,
    "distance_bin": 8.0,
    "delay_bin": 24.0,
    "bootstrap_samples": 1000,
    "wall_speed_runs": 8,
    "wall_seed_factor": 1.5,
    "wall_fit_start_factor": 2.0,
    "wall_fit_stop_fraction": 0.3,
}


def box_length(config):
    return config["sites"] * config["spacing"]


def steps_at(config, time):
    steps = round(time / config["dt"])
    if not isclose(steps * config["dt"], time, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Time {time:g} is not on the time grid.")
    return steps


def configured(**overrides):
    """Copy the defaults and validate any overrides."""
    unknown = overrides.keys() - DEFAULT.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    c = DEFAULT | overrides
    if any(type(value) not in (int, float) or not isfinite(value) for value in c.values()):
        raise ValueError("All settings must be finite numbers.")
    integers = ("sites", "check_steps", "runs", "max_steps", "seed",
                "random_sites", "bootstrap_samples", "wall_speed_runs")
    for name in integers:
        if type(c[name]) is not int or c[name] < (0 if name == "seed" else 1):
            raise ValueError(f"{name} must be an integer in range.")
    if c["sites"] < 4 or min(c["spacing"], c["dt"], c["potential_scale"]) <= 0:
        raise ValueError("Use at least four sites and positive spacing, time step, and potential scale.")
    if c["lambda_"] <= 1 or min(c["temperature"], c["damping"]) < 0:
        raise ValueError("Use lambda > 1 and nonnegative temperature and damping.")
    frequency2 = 8 / c["spacing"]**2 + c["potential_scale"] * (1 + c["lambda_"]**2)
    if c["dt"] * sqrt(frequency2) >= 2:
        raise ValueError("The time step is too large for the lattice frequencies.")
    if c["max_steps"] % c["check_steps"] or not 0 < c["completion_fraction"] <= 1:
        raise ValueError("Use a time cap on a bubble check and a completion fraction in (0, 1].")
    if not 0 < c["radius_min"] <= c["radius_max"] < box_length(c) / 2 or c["radius_step"] <= 0:
        raise ValueError("The radius scan must have positive radii below half the box width.")
    if not 0 < c["growth_check_time"] < c["growth_end_time"]:
        raise ValueError("The growth check must precede the end of each trial.")
    steps_at(c, c["growth_check_time"])
    steps_at(c, c["growth_end_time"])
    if min(c["distance_bin"], c["delay_bin"]) <= 0:
        raise ValueError("Correlation bin widths must be positive.")
    if not 1 < c["wall_seed_factor"] < c["wall_fit_start_factor"]:
        raise ValueError("The wall fit must start above the planted radius.")
    if not 0 < c["wall_fit_stop_fraction"] < 0.5:
        raise ValueError("The wall fit must end inside half the box width.")
    return c
