"""Machine-checked synthetic gates; recorded and hardware gates remain separate."""

from __future__ import annotations

import math
import operator
from typing import Any


_OPERATORS = {
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
}


def evaluate_synthetic_acceptance(report: dict[str, Any], matrix: dict[str, Any]) -> dict[str, Any]:
    """Evaluate every configured gate without treating missing metrics as passes."""
    if report.get("schema") != "aegis.sparse-lidar-replay-evidence.v1":
        raise ValueError("unexpected replay report schema")
    if matrix.get("schema") != "aegis.sparse-lidar-replay-acceptance.v1":
        raise ValueError("unexpected acceptance matrix schema")
    checks = []
    for section in ("sparse_tracking", "lidar_replay"):
        metrics = report.get(section, {})
        for gate in matrix["synthetic_exit_gates"][section]:
            actual = metrics.get(gate["metric"])
            valid = isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isfinite(actual)
            passed = valid and _OPERATORS[gate["operator"]](actual, gate["threshold"])
            checks.append({
                "section": section,
                "metric": gate["metric"],
                "operator": gate["operator"],
                "threshold": gate["threshold"],
                "actual": actual,
                "passed": bool(passed),
            })
    return {
        "disposition": "SYNTHETIC_PASS" if all(check["passed"] for check in checks) else "FAIL",
        "checks": checks,
        "recorded_campaign": "NOT_RUN",
        "orin_hitl_flight_qualification": "NOT_ESTABLISHED",
    }
