"""Render the notebook screenshots for the final deck into `assets/nb/`.

Run: uv run python docs/presentation-final/screenshots.py [name ...]
"""

import argparse
import logging
from pathlib import Path

from nbshot import render
from shot_list import SHOTS

OUT = Path(__file__).resolve().parent / "assets" / "nb"


def main() -> None:
    """Render all shots, or only the ones named on the command line."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="shot names (default: all)")
    args = parser.parse_args()
    shots = [s for s in SHOTS if not args.names or s.name in args.names]
    unknown = set(args.names) - {s.name for s in shots}
    if unknown:
        parser.error(f"unknown shots: {sorted(unknown)}")
    problems = render(shots, OUT)
    if problems:
        raise SystemExit(f"marks not found: {problems}")


if __name__ == "__main__":
    main()
