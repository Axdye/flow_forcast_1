"""Render genuine node ECDF, daily curves and threshold curves from exported CSVs."""

import argparse
from pathlib import Path

from sbona.calibration.figures import plot_exports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="one follow-up run/segment directory")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    plot_exports(args.input, args.output)


if __name__ == "__main__":
    main()
