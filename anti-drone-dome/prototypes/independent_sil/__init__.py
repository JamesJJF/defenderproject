"""Dry-run independent-SIL planning and artifact-validation utilities."""

__all__ = ["acceptance_matrix", "build_plan", "validate_result_artifact", "write_plan"]


def __getattr__(name):
    if name in __all__:
        from . import gate_race_adapter

        return getattr(gate_race_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
