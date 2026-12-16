"""Validated records, saved-run checks, and model comparisons."""

from adhd_dlip.services.experiments.comparison import compare_runs, folds_paired
from adhd_dlip.services.experiments.compatibility import (
    find_baseline_run,
    find_nested_run,
)
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    load_nested_cv_runs,
    record_json,
    save_nested_cv_run,
)

__all__ = [
    "NestedCVFoldResult",
    "NestedCVRunResult",
    "compare_runs",
    "find_baseline_run",
    "find_nested_run",
    "folds_paired",
    "load_nested_cv_runs",
    "record_json",
    "save_nested_cv_run",
]
