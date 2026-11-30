"""Evaluation-only multi-target tracking metrics.

Truth rows are used only here, never by ``MultiTargetRadar`` association.
"""

from __future__ import annotations

import numpy as np


def _assignment(truth: list[dict], estimated: list[dict], cutoff: float):
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        linear_sum_assignment = None

    pairs = []
    for ti, truth_row in enumerate(truth):
        for ei, estimated_row in enumerate(estimated):
            distance = float(np.linalg.norm(
                np.asarray(truth_row["position"], dtype=float)
                - np.asarray(estimated_row["position"], dtype=float)
            ))
            pairs.append((distance, ti, ei))
    if linear_sum_assignment is not None:
        import numpy as _np
        matrix = _np.full((len(truth), len(estimated)), cutoff, dtype=float)
        for distance, ti, ei in pairs:
            matrix[ti, ei] = min(distance, cutoff)
        rows, cols = linear_sum_assignment(matrix)
        return [(int(row), int(col)) for row, col in zip(rows, cols)]
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    assignments = []
    used_truth = set()
    used_estimated = set()
    for _, ti, ei in pairs:
        if ti not in used_truth and ei not in used_estimated:
            assignments.append((ti, ei))
            used_truth.add(ti)
            used_estimated.add(ei)
    return assignments


def gospa(truth: list[dict], estimated: list[dict], *, cutoff: float = 5.0, alpha: float = 2.0) -> dict:
    """Return GOSPA localization, missed/false cardinality, and total penalty.

    SciPy's optimal assignment is used when available. The deterministic greedy
    fallback is explicitly reported as approximate through `optimal: false`.
    """
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("cutoff must be finite and positive")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    if not truth or not estimated:
        return {
            "localization": 0.0,
            "cardinality": abs(len(truth) - len(estimated)) * cutoff / alpha,
            "total": abs(len(truth) - len(estimated)) * cutoff / alpha,
            "optimal": True,
        }
    pairs = _assignment(truth, estimated, cutoff)
    localization = 0.0
    for ti, ei in pairs:
        distance = float(np.linalg.norm(
            np.asarray(truth[ti]["position"], dtype=float)
            - np.asarray(estimated[ei]["position"], dtype=float)
        ))
        localization += min(distance, cutoff)
    cardinality = abs(len(truth) - len(estimated)) * cutoff / alpha
    return {
        "localization": localization,
        "cardinality": cardinality,
        "total": localization + cardinality,
        "optimal": _assignment.__module__ == __name__ and _assignment.__globals__.get("linear_sum_assignment") is not None,
    }


def id_switches(associations: list[dict[str, str | None]]) -> int:
    """Count truth-to-track identity changes across consecutive frames."""
    switches = 0
    for previous, current in zip(associations, associations[1:]):
        for truth_id, track_id in current.items():
            previous_id = previous.get(truth_id)
            if previous_id is not None and track_id is not None and previous_id != track_id:
                switches += 1
    return switches


def reacquisition_latencies(associations: list[dict[str, str | None]]) -> list[int]:
    """Frames between a truth track disappearing and its next reacquisition."""
    missing_since: dict[str, int] = {}
    latencies = []
    for frame, association in enumerate(associations):
        for truth_id, track_id in association.items():
            if track_id is None and truth_id not in missing_since:
                missing_since[truth_id] = frame
            elif track_id is not None and truth_id in missing_since:
                latencies.append(frame - missing_since.pop(truth_id))
    return latencies
