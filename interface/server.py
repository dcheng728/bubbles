"""Serve the local lab using the same helpers as the batch scripts."""

import argparse
import json
from pathlib import Path
from wsgiref.simple_server import make_server

import numpy as np

from bubbles.calibration import advance_growth_trial, start_growth_trial
from bubbles.config import DEFAULT, box_length, configured
from bubbles.measurements import advance_and_measure, new_measurements, observe
from bubbles.model import converted_sites, potential
from bubbles.simulation import new_simulation, plant, time, update_bath, update_force

SETTINGS = {"temperature", "damping", "lambda_", "seed"}
ACTIONS = {"/api/reset", "/api/settings", "/api/advance", "/api/plant"}
LAB_DEFAULTS = {"sites": 256, "temperature": 0.5, "damping": 0.01, "lambda_": 1.3}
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
        "field": sim["field"].round(4).ravel().tolist(),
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
    if path == "/api/reset":
        if data.keys() - (SETTINGS | {"noise"}):
            raise ValueError("Unrecognized lab setting.")
        noise = data.get("noise", True)
        if type(noise) is not bool:
            raise ValueError("Noise must be on or off.")
        settings = {key: data[key] for key in SETTINGS if key in data}
        config = checked_settings(sim["config"] | settings)
        reset(lab, config, noise=noise)
    elif path == "/api/settings":
        update_run_settings(lab, data)
    elif path == "/api/advance":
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
    elif path == "/api/plant":
        plant_in_lab(lab, data)
    return snapshot(lab)


def read_json(environ):
    if environ.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
        raise ValueError("Use a JSON request.")
    size = int(environ.get("CONTENT_LENGTH") or 0)
    if not 1 <= size <= 8192:
        raise ValueError("Invalid request size.")
    data = json.loads(environ["wsgi.input"].read(size))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def make_app():
    lab = {}
    reset(lab, configured(**LAB_DEFAULTS), noise=True)
    page = Path(__file__).with_name("bubble_lab.html").read_bytes()

    def app(environ, start_response):
        def response(body, content_type, status="200 OK"):
            start_response(status, [("Content-Type", content_type),
                                    ("Content-Length", str(len(body))), ("Cache-Control", "no-store")])
            return [body]

        def json_response(data, status="200 OK"):
            return response(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
                            "application/json", status)

        host = environ.get("HTTP_HOST", "")
        port = environ["SERVER_PORT"]
        origin = environ.get("HTTP_ORIGIN")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"} or origin not in (None, f"http://{host}"):
            return json_response({"error": "Open the lab through its local server."}, "403 Forbidden")
        path, method = environ["PATH_INFO"], environ["REQUEST_METHOD"]
        if method == "GET":
            if path in {"/", "/bubble_lab.html"}:
                return response(page, "text/html; charset=utf-8")
            if path == "/api/state":
                return json_response(snapshot(lab))
            if path == "/api/defaults":
                return json_response(DEFAULT)
            if path == "/api/potential":
                x = np.linspace(0, 2 * np.pi, 129)
                return json_response(np.column_stack((x, potential(lab["sim"]["config"], x))).tolist())
        if method == "POST" and path in ACTIONS:
            try:
                return json_response(apply_action(lab, path, read_json(environ)))
            except (KeyError, TypeError, ValueError) as error:
                return json_response({"error": str(error)}, "400 Bad Request")
        return json_response({"error": "Page not found."}, "404 Not Found")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server("127.0.0.1", args.port, make_app()) as server:
        print(f"Bubble Lab: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
