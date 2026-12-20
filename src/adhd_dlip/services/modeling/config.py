"""Run defaults shared by local modeling backends."""

import os

DEFAULT_RANDOM_STATE = 42
DEFAULT_TRIALS = 30
DEFAULT_OUTER_FOLDS = 5
DEFAULT_INNER_FOLDS = 3
DEFAULT_WORKERS = 4
DEFAULT_REFITS = 1


def effective_workers(workers: int, outer_folds: int) -> int:
    """Limit concurrent folds to the requested count and available CPUs."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Workers must be a positive integer.")
    return min(workers, outer_folds, os.cpu_count() or 1)
