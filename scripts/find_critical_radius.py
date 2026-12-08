"""Run the same critical-radius scan used in the lab."""

import argparse
import json
from pathlib import Path

from bubbles.calibration import find_critical_radius
from bubbles.config import configured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON object containing config.py overrides")
    parser.add_argument("--output", type=Path, default=Path("results/radius_scan.json"))
    args = parser.parse_args()
    try:
        config = configured(**(json.loads(args.config.read_text()) if args.config else {}))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    scan = find_critical_radius(config, progress=lambda i, n, t: print(
        f"{i}/{n}  R = {t['radius']:g}  {'grew' if t['grows'] else 'did not pass'}"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"config": config, **scan}) + "\n")
    print(f"Critical radius: {scan['critical_radius']}. Wrote {args.output}")


if __name__ == "__main__":
    main()
