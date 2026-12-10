"""Run the ensemble and save the exact settings and measurements as JSON."""

import argparse
import json
from pathlib import Path

from bubbles.config import configured
from bubbles.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON object containing config.py overrides")
    parser.add_argument("--output", type=Path, default=Path("results/experiment.json"))
    parser.add_argument("--runs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        settings = json.loads(args.config.read_text()) if args.config else {}
        settings.update({key: value for key, value in
                         {"runs": args.runs, "seed": args.seed}.items() if value is not None})
        config = configured(**settings)
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    result = run_experiment(config, progress=print)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")
    if result["status"] != "complete":
        parser.exit(1, "No trial passed the critical-radius growth criterion.\n")


if __name__ == "__main__":
    main()
