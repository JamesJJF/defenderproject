"""Emit and independently verify the standalone camera replay A/B recording."""

import argparse
import json
from pathlib import Path

from .replay import build_recording, verify_replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    recording = build_recording()
    text = json.dumps(recording, indent=2, allow_nan=False)
    verification = verify_replay(json.loads(text))
    print(json.dumps({"recording": recording, "verification": verification}, indent=2, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if verification["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
