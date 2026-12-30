from __future__ import annotations

import numpy as np
import pytest

from prototypes.forecasting.maneuver_wind import ProbabilisticManeuverWindForecaster, WindHypothesis
from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator, FullIMMConfig


def initialized_estimator():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    return estimator


def test_zero_wind_forecast_is_finite_and_non_mutating():
    estimator = initialized_estimator()
    before = estimator.estimate()
    forecast = ProbabilisticManeuverWindForecaster().forecast(estimator, 0.5, 0.05)
    assert forecast["valid"] is True
    assert forecast["effective_horizon_s"] == 0.5
    assert np.all(np.isfinite(forecast["position_m"]))
    assert np.all(np.isfinite(forecast["covariance"]))
    assert estimator.estimate() == before
    assert forecast["hardware_actuation_authorized"] is False


def test_known_wind_changes_position_and_velocity():
    estimator = initialized_estimator()
    wind = WindHypothesis((2.0, -1.0, 0.5), (0.0, 0.0, 0.0), 1.0)
    forecaster = ProbabilisticManeuverWindForecaster([wind])
    forecast = forecaster.forecast(estimator, 1.0, 0.05)
    assert forecast["position_m"][0] == pytest.approx(2.0)
    assert forecast["position_m"][1] == pytest.approx(-1.0)
    assert forecast["position_m"][2] == pytest.approx(0.5)
    assert forecast["velocity_mps"][:2] == pytest.approx([2.0, -1.0])


def test_wind_mixture_covariance_includes_hypothesis_spread():
    estimator = initialized_estimator()
    forecaster = ProbabilisticManeuverWindForecaster([
        WindHypothesis((-2.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5),
        WindHypothesis((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5),
    ])
    fused = forecaster.forecast(estimator, 1.0, 0.05)
    single = ProbabilisticManeuverWindForecaster().forecast(estimator, 1.0, 0.05)
    assert fused["position_m"][0] == pytest.approx(0.0)
    assert fused["covariance"][0][0] > single["covariance"][0][0]
    np.linalg.cholesky(np.asarray(fused["covariance"]))


def test_stale_estimator_fails_closed_without_output():
    estimator = initialized_estimator()
    forecast = ProbabilisticManeuverWindForecaster().forecast(estimator, 0.5, 2.0)
    assert forecast["valid"] is False
    assert forecast["position_m"] is None
    assert forecast["hardware_actuation_authorized"] is False


def test_wind_probability_normalization_and_validation():
    forecaster = ProbabilisticManeuverWindForecaster([
        WindHypothesis((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.6),
        WindHypothesis((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.3),
    ])
    assert forecaster._probabilities.tolist() == pytest.approx([2.0 / 3.0, 1.0 / 3.0])
    with pytest.raises(ValueError):
        WindHypothesis((float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError):
        WindHypothesis((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 1.0)


def test_horizon_and_configuration_bounds():
    estimator = initialized_estimator()
    forecaster = ProbabilisticManeuverWindForecaster(max_horizon_s=2.0)
    with pytest.raises(ValueError):
        forecaster.forecast(estimator, 2.1, 0.05)
    with pytest.raises(ValueError):
        ProbabilisticManeuverWindForecaster(max_horizon_s=0.0)
    with pytest.raises(ValueError):
        ProbabilisticManeuverWindForecaster(max_horizon_s=7.0)
