# Conformal residual validator

Standalone exact-index conformal calibration with bounded residual history, monotonic timestamp and age gates, and scenario/seed-blocked empirical coverage evaluation. No controller, mission, production, or hardware integration is included.

The zero-based quantile index is `ceil((n + 1) * coverage) - 1`, capped at `n - 1`. Calibration and evaluation seeds must be disjoint within each scenario. Coverage is reported per scenario and horizon; an insufficient calibration set is invalid, never a pass. Conformal coverage does not prove reachability, mission success, or flight safety.
