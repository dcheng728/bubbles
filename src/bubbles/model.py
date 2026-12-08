"""Bare PBJ potential, thermal initial conditions, and vacuum basins."""

import numpy as np

FALSE_VACUUM = np.pi
PERIOD = 2 * np.pi


def potential(config, field):
    return config["potential_scale"] * (
        -np.cos(field) + 0.5 * config["lambda_"]**2 * np.sin(field)**2)


def potential_derivative(config, field):
    return config["potential_scale"] * np.sin(field) * (1 + config["lambda_"]**2 * np.cos(field))


def thermal_state(config, rng):
    n, a, temperature = config["sites"], config["spacing"], config["temperature"]
    shape = (n, n)
    q = 2 * np.pi * np.fft.fftfreq(n, d=a)
    axis = (2 * np.sin(q * a / 2) / a)**2
    mass2 = config["potential_scale"] * (config["lambda_"]**2 - 1)
    omega2 = axis[:, None] + axis[None, :n // 2 + 1] + mass2
    white = rng.standard_normal(shape)
    modes = np.fft.rfft2(white) * np.sqrt(temperature / (a**2 * omega2))
    field = FALSE_VACUUM + np.fft.irfft2(modes, s=shape, axes=(0, 1))
    momentum = rng.standard_normal(shape) * np.sqrt(temperature) / a
    return field, momentum


def nearest_vacuum(field):
    return np.rint(field / PERIOD).astype(np.int64)


def in_basin(config, field, vacuum):
    barrier = np.arccos(-1 / config["lambda_"]**2)
    return np.abs(field - PERIOD * vacuum) < barrier


def converted_sites(config, field):
    return in_basin(config, field, nearest_vacuum(field))
