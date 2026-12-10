"""Periodic lattice and BAOAB evolution."""

import numpy as np

from .config import box_length
from .model import FALSE_VACUUM, PERIOD, potential_derivative, thermal_state


def new_simulation(config, *, seed=None, thermal_initial=True, noise=True):
    seed = config["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    shape = (config["sites"],) * 2
    if thermal_initial:
        field, momentum = thermal_state(config, rng)
    else:
        field, momentum = np.full(shape, FALSE_VACUUM), np.zeros(shape)
    sim = {
        "config": config, "field": field, "momentum": momentum, "force": np.empty_like(field),
        "seed": seed, "rng": rng, "step": 0,
    }
    update_bath(sim, noise=noise)
    update_force(sim)
    return sim


def time(sim):
    return sim["step"] * sim["config"]["dt"]


def update_bath(sim, *, noise):
    """Use the current temperature and damping for subsequent steps."""
    config = sim["config"]
    damping = config["damping"] * config["dt"]
    sim["decay"] = np.exp(-damping)
    noise_scale = np.sqrt(-np.expm1(-2 * damping) * config["temperature"]) / config["spacing"]
    sim["noise_scale"] = noise_scale if noise else 0.0


def update_force(sim):
    p, f, c = sim["field"], sim["force"], sim["config"]
    np.multiply(p, -4, out=f)
    f[1:] += p[:-1]
    f[:-1] += p[1:]
    f[0] += p[-1]
    f[-1] += p[0]
    f[:, 1:] += p[:, :-1]
    f[:, :-1] += p[:, 1:]
    f[:, 0] += p[:, -1]
    f[:, -1] += p[:, 0]
    f /= c["spacing"]**2
    f -= potential_derivative(c, p)


def advance(sim, steps):
    p, momentum = sim["field"], sim["momentum"]
    half = 0.5 * sim["config"]["dt"]
    decay, noise_scale = sim["decay"], sim["noise_scale"]
    for _ in range(steps):
        momentum += half * sim["force"]
        p += half * momentum
        momentum *= decay
        if noise_scale:
            momentum += noise_scale * sim["rng"].standard_normal(p.shape)
        p += half * momentum
        update_force(sim)
        momentum += half * sim["force"]
    sim["step"] += steps


def plant(sim, radius, *, x=None, y=None, vacuum=0):
    """Place a circle at rest, using simulation length units."""
    c = sim["config"]
    length = box_length(c)
    if not np.isfinite(radius) or not 0 < radius < length / 2:
        raise ValueError("Plant a positive radius smaller than half the box width.")
    center = (c["sites"] // 2) * c["spacing"]
    coords = np.arange(c["sites"]) * c["spacing"]
    dx = (coords - (center if x is None else x) + length / 2) % length - length / 2
    dy = (coords - (center if y is None else y) + length / 2) % length - length / 2
    patch = dy[:, None]**2 + dx[None, :]**2 <= radius**2
    sim["field"][patch] = vacuum * PERIOD
    sim["momentum"][patch] = 0
    update_force(sim)
