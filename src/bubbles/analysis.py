"""Ensemble statistics and the independent-spawning prediction."""

import numpy as np


def independent_completion(rate, speed, fraction, *, initial_false=1.0, birth_radius=0.0):
    """Return the time to reach a converted fraction from the given initial state."""
    target_false = 1 - fraction
    if initial_false <= target_false:
        return 0.0
    if rate is None or speed is None or rate <= 0 or speed <= 0 or fraction >= 1:
        return None
    growth = 3 * speed * np.log(initial_false / target_false) / (np.pi * rate)
    return float((np.cbrt(birth_radius**3 + growth) - birth_radius) / speed)


def _nullable(values):
    return np.where(np.isfinite(values), values.astype(object), None).tolist()


def summarize_pairs(runs, config):
    from warnings import catch_warnings, filterwarnings

    pairs = [r["pairs"] for r in runs]
    observed = np.stack([p["observed"] for p in pairs])
    unmatched = np.stack([p["unmatched_observed"] for p in pairs])
    matched = observed - unmatched
    reference = np.stack([p["reference"] for p in pairs])

    def ratio(num, den):
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    obs, ref = observed.sum(axis=0), reference.sum(axis=0)
    g = ratio(matched.sum(axis=0), ref)
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 3]))
    weights = rng.multinomial(len(runs), np.full(len(runs), 1 / len(runs)),
                              size=config["bootstrap_samples"])
    boot = ratio(np.einsum("br,rij->bij", weights, matched),
                 np.einsum("br,rij->bij", weights, reference))
    with catch_warnings():
        filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {
        "distance_edges": pairs[0]["distance_edges"].tolist(),
        "delay_edges": pairs[0]["delay_edges"].tolist(),
        "observed": obs.astype(int).tolist(),
        "unmatched_observed": unmatched.sum(axis=0).astype(int).tolist(),
        "reference": ref.tolist(),
        "g": _nullable(g),
        "lower": _nullable(lo),
        "upper": _nullable(hi),
        "bootstrap_defined_fraction": np.isfinite(boot).mean(axis=0).tolist(),
    }


def empirical_completion(runs):
    """Return the fraction of all runs completed by each observed time."""
    times = sorted(r["t_completion"] for r in runs if r["t_completion"] is not None)
    return {"times": times, "fractions": [(i + 1) / len(runs) for i in range(len(times))]}
