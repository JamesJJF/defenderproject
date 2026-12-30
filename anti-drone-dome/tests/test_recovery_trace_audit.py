from __future__ import annotations

from collections import deque
import json
from types import SimpleNamespace

import numpy as np
import pytest

from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator
from prototypes.imm_estimator.recovery_trace_audit import (
    RecoveryTraceCollector,
    RecoveryTraceConfig,
    finite_vector,
    measurement_trace,
    prediction_snapshot,
    summarize_episodes,
)


def test_trace_config_rejects_invalid_limits():
    for kwargs in ({"max_events": 0}, {"max_events": True}, {"post_reset_measurements": 0}):
        with pytest.raises(ValueError):
            RecoveryTraceConfig(**kwargs)


def test_collector_bounds_events_and_post_reset_updates():
    collector = RecoveryTraceCollector(RecoveryTraceConfig(max_events=2, post_reset_measurements=2))
    assert collector.start({"event": 1}) is True
    assert collector.record({"update": 1}) is True
    assert collector.record({"update": 2}) is True
    assert collector.events[0]["completion"] == "post_reset_window_complete"
    assert collector.record({"update": 3}) is False

    assert collector.start({"event": 2}) is True
    assert collector.start({"event": 3}) is False
    assert collector.observed_events == 3
    assert collector.dropped_events == 1
    assert len(collector.events) == 2
    assert collector.events[1]["completion"] == "superseded_by_recovery"
    collector.finish()


def test_measurement_trace_separates_noise_latency_and_association():
    env = SimpleNamespace(
        _sensor_history=deque([
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
        ]),
        sensor_age_s=0.1,
        dt=0.05,
        intruder_position=np.array([3.0, 0.0, 0.0]),
        track_confidence=0.75,
    )
    trace = measurement_trace(env, 0.05, [1.25, 0.0, 0.0])
    assert trace["association"]["mode"] == "single_target_delayed_measurement"
    assert trace["association"]["association_performed"] is False
    assert trace["association"]["candidate_count"] == 1
    assert trace["association"]["latency_steps"] == 2
    assert trace["scoring_only"]["capture_truth_position_m"] == [1.0, 0.0, 0.0]
    assert trace["scoring_only"]["measurement_noise_error_m"] == pytest.approx(0.25)
    assert trace["scoring_only"]["latency_motion_error_m"] == pytest.approx(2.0)
    assert trace["scoring_only"]["measurement_total_error_m"] == pytest.approx(1.75)
    json.dumps(trace, allow_nan=False)


def test_prediction_snapshot_is_non_mutating():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    before = estimator.estimate()
    snapshot = prediction_snapshot(estimator, [0.1, 0.0, 0.0], 0.05)
    assert estimator.estimate() == before
    assert snapshot["state_timestamp_s"] == pytest.approx(0.05)
    assert snapshot["reset_gate_threshold_m"] == pytest.approx(100.0)
    assert set(snapshot["model_predicted_positions_m"]) == {"cv", "ca", "ct"}
    json.dumps(snapshot, allow_nan=False)


def test_non_finite_trace_values_fail_closed():
    with pytest.raises(ValueError):
        finite_vector([np.nan, 0.0, 0.0], "bad vector")
    with pytest.raises(ValueError):
        finite_vector([np.inf, 0.0], "bad vector")
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    with pytest.raises(ValueError):
        prediction_snapshot(estimator, [np.nan, 0.0, 0.0], 0.05)


def test_empty_summary_uses_null_not_zero_error():
    summary = summarize_episodes([])
    assert summary["observed_recovery_events"] == 0
    assert summary["measurement_noise_error_rmse_m"] is None
    assert summary["post_reset_accepted_fraction"] is None
    assert summary["reset_gate_distance_max_m"] is None
    json.dumps(summary, allow_nan=False)
