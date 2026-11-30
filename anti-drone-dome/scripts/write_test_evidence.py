#!/usr/bin/env python3
"""Convert pytest JUnit XML into versioned, reviewable test evidence."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

SCHEMA = "aegis.test-evidence.v1"


def junit_summary(path: Path) -> dict:
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    if not suites:
        raise ValueError("JUnit document contains no testsuite")
    return {
        "tests": sum(int(float(suite.attrib.get("tests", "0"))) for suite in suites),
        "failures": sum(int(float(suite.attrib.get("failures", "0"))) for suite in suites),
        "errors": sum(int(float(suite.attrib.get("errors", "0"))) for suite in suites),
        "skipped": sum(int(float(suite.attrib.get("skipped", "0"))) for suite in suites),
        "time_s": sum(float(suite.attrib.get("time", "0.0")) for suite in suites),
    }


def evidence(junit_path: Path) -> dict:
    summary = junit_summary(junit_path)
    return {
        "schema": SCHEMA,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "source": str(junit_path),
        **summary,
        "passed": summary["failures"] == 0 and summary["errors"] == 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    record = evidence(args.junit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
