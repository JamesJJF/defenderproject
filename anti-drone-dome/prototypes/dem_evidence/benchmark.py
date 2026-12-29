"""Build a synthetic BLUE terrain-evidence report and real zarrscape export."""

import argparse
from pathlib import Path

from .terrain import build_placeholder_report, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_placeholder_report(args.store)
    write_report(report, args.output)
    print(f"Wrote {args.output}")
    print(f"zarrscape_valid={report['zarrscape']['valid']} problems={len(report['zarrscape']['problems'])}")
    print(f"compared_cells={report['comparison']['compared_cells']} missed={report['comparison']['missed_obstacles']} false={report['comparison']['false_obstacles']}")


if __name__ == "__main__":
    main()
