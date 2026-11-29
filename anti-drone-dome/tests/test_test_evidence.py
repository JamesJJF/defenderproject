"""Tests for machine-readable pytest evidence generation."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.write_test_evidence import evidence


def test_junit_counts_and_failure_state_are_preserved(tmp_path):
    junit = tmp_path / "pytest.xml"
    junit.write_text(
        '<testsuite tests="4" failures="1" errors="0" skipped="1" time="1.25"/>',
        encoding="utf-8",
    )
    record = evidence(junit)
    assert record["schema"] == "aegis.test-evidence.v1"
    assert record["tests"] == 4
    assert record["failures"] == 1
    assert record["errors"] == 0
    assert record["skipped"] == 1
    assert record["time_s"] == 1.25
    assert not record["passed"]


def test_nested_suites_are_summed(tmp_path):
    junit = tmp_path / "pytest.xml"
    junit.write_text(
        '<testsuites><testsuite tests="2" failures="0" errors="0" time="0.5"/>'
        '<testsuite tests="3" failures="0" errors="0" skipped="1" time="0.25"/></testsuites>',
        encoding="utf-8",
    )
    record = evidence(junit)
    assert record["tests"] == 5
    assert record["time_s"] == 0.75
    assert record["passed"]
