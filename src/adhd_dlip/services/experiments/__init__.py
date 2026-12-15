"""Run experiments and save reusable tuning and evaluation records."""

from adhd_dlip.services.experiments.comparison import compare_runs, load_comparison_runs
from adhd_dlip.services.experiments.compatibility import compatible_tunings
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    RunResult,
    TuningResult,
    load_nested_cv_runs,
    load_runs,
    load_tuning,
    load_tunings,
    record_json,
    save_nested_cv_run,
    save_run,
    save_tuning,
)
from adhd_dlip.services.experiments.runners import (
    run_baseline_experiment,
    run_experiment,
    run_nested_baseline_experiment,
    run_nested_experiment,
    tune_experiment,
)

__all__ = [
    "NestedCVFoldResult",
    "NestedCVRunResult",
    "RunResult",
    "TuningResult",
    "compare_runs",
    "compatible_tunings",
    "load_comparison_runs",
    "load_nested_cv_runs",
    "load_runs",
    "load_tuning",
    "load_tunings",
    "record_json",
    "run_experiment",
    "run_baseline_experiment",
    "run_nested_baseline_experiment",
    "run_nested_experiment",
    "save_nested_cv_run",
    "save_run",
    "save_tuning",
    "tune_experiment",
]
