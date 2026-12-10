"""Measurements shared by batch experiments and the lab."""

import numpy as np
from scipy.ndimage import label

from .config import box_length
from .model import converted_sites, in_basin, nearest_vacuum
from .simulation import advance, time


def periodic_components(mask):
    """Label four-neighbor components and join them across the periodic seams."""
    labels, count = label(mask)
    parent = list(range(count + 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in ((labels[0], labels[-1]), (labels[:, 0], labels[:, -1])):
        connected = (a != 0) & (b != 0) & (a != b)
        for i, j in zip(a[connected], b[connected]):
            parent[root(i)] = root(j)
    if count:
        labels = np.asarray([root(i) for i in range(count + 1)], dtype=np.int32)[labels]
    return labels


def vacuum_components(mask, vacua):
    """Keep patches belonging to different true vacua separate."""
    patches = np.zeros(mask.shape, dtype=np.int32)
    offset = 0
    for vacuum in np.unique(vacua[mask]):
        patch = periodic_components(mask & (vacua == vacuum))
        active = patch != 0
        patches[active] = patch[active] + offset
        offset += int(patch.max())
    return patches


def axis_centroid(indices, sites):
    """Use a circular mean for an axis of the periodic box."""
    angles = indices * (2 * np.pi / sites)
    return float(np.angle(np.exp(1j * angles).mean()) % (2 * np.pi) * sites / (2 * np.pi))


def detect_births(detector, config, field, time):
    spacing = config["spacing"]
    vacua = nearest_vacuum(field)
    labels = vacuum_components(in_basin(config, field, vacua), vacua)
    areas = np.bincount(labels.ravel()) * spacing**2
    large = np.flatnonzero(areas > detector["threshold"])
    large = large[large != 0]
    counted = np.zeros(areas.size, dtype=bool)
    previous = detector.get("counted")
    births = []
    eligible = None
    if previous is None:
        counted[large] = True
    else:
        eligible = ~previous
        inherited = previous & (vacua == detector["vacua"])
        counted[labels[inherited]] = True
        counted[0] = False
        for component in large[~counted[large]]:
            y, x = np.nonzero(labels == component)
            births.append({
                "time": time,
                "x": spacing * axis_centroid(x, config["sites"]),
                "y": spacing * axis_centroid(y, config["sites"]),
                "vacuum": int(vacua[y[0], x[0]]),
            })
            counted[component] = True
    detector.update(counted=counted[labels], vacua=vacua)
    return births, eligible


def new_pair_counts(config, seed):
    distance_edges = config["distance_bin"] * np.arange(
        int(box_length(config) / np.sqrt(2) / config["distance_bin"]) + 2)
    max_time = config["max_steps"] * config["dt"]
    delay_edges = config["delay_bin"] * np.arange(int(max_time / config["delay_bin"]) + 2)
    shape = (len(distance_edges) - 1, len(delay_edges) - 1)
    return {
        "rng": np.random.default_rng(np.random.SeedSequence([seed, 1])),
        "distance_edges": distance_edges, "delay_edges": delay_edges,
        "observed": np.zeros(shape), "unmatched_observed": np.zeros(shape),
        "reference": np.zeros(shape),
    }


def histogram_pairs(pairs, length, positions, earlier, delays):
    delta = (positions[:, None] - earlier[None, :] + length / 2) % length - length / 2
    r = np.hypot(delta[..., 0], delta[..., 1])
    tau = np.broadcast_to(delays, r.shape)
    return np.histogram2d(r.ravel(), tau.ravel(), bins=(pairs["distance_edges"], pairs["delay_edges"]))[0]


def add_pairs(pairs, config, births, previous, eligible):
    if not births or not previous:
        return
    length, dt = box_length(config), config["dt"]
    earlier = np.array([(b["x"], b["y"]) for b in previous])
    delays = dt * np.rint((births[0]["time"] - np.array([b["time"] for b in previous])) / dt)
    positions = np.array([(b["x"], b["y"]) for b in births])
    counts = histogram_pairs(pairs, length, positions, earlier, delays)
    pairs["observed"] += counts
    sites = np.flatnonzero(eligible) if eligible is not None else np.empty(0, dtype=int)
    if len(sites) == 0:
        pairs["unmatched_observed"] += counts
        return
    trial_count = config["random_sites"]
    draws = pairs["rng"].choice(sites, size=len(births) * trial_count)
    y, x = np.unravel_index(draws, eligible.shape)
    trial = config["spacing"] * np.column_stack((x, y))
    pairs["reference"] += histogram_pairs(pairs, length, trial, earlier, delays) / trial_count


def new_measurements(sim, critical_radius=None):
    obs = {"births": [], "trace": [], "false_exposure": 0.0, "t_completion": None}
    if critical_radius is not None:
        obs["detector"] = {"threshold": 2 * np.pi * critical_radius**2}
        obs["pairs"] = new_pair_counts(sim["config"], sim["seed"])
    observe(sim, obs)
    return obs


def observe(sim, obs):
    c = sim["config"]
    t = time(sim)
    converted = float(converted_sites(c, sim["field"]).mean())
    if obs["trace"]:
        previous_time, previous_fraction = obs["trace"][-1]
        obs["false_exposure"] += (t - previous_time) * box_length(c)**2 * (
            1 - (previous_fraction + converted) / 2)
    obs["trace"].append((t, converted))
    if converted >= c["completion_fraction"] and obs["t_completion"] is None:
        obs["t_completion"] = t
    if "detector" in obs:
        births, eligible = detect_births(obs["detector"], c, sim["field"], t)
        add_pairs(obs["pairs"], c, births, obs["births"], eligible)
        obs["births"].extend(births)


def finished(sim, obs):
    return obs["t_completion"] is not None or sim["step"] >= sim["config"]["max_steps"]


def advance_and_measure(sim, obs, steps, *, respect_run_limits=True):
    """Advance up to the requested step budget, observing on the paper's schedule."""
    c = sim["config"]
    remaining = min(steps, c["max_steps"] - sim["step"]) if respect_run_limits else steps
    while remaining > 0 and (not respect_run_limits or not finished(sim, obs)):
        to_check = c["check_steps"] - sim["step"] % c["check_steps"]
        chunk = min(to_check, remaining)
        advance(sim, chunk)
        if chunk == to_check:
            observe(sim, obs)
        remaining -= chunk
