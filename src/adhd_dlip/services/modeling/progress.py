"""Transient progress notifications, independent of adapters and saved results."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

type TrialState = Literal["running", "complete", "pruned"]
type TrialCallback = Callable[[int, TrialState], None]
type EpochCallback = Callable[[int, dict[str, float]], None]
type ProgressPhase = Literal[
    "fold",
    "trial",
    "inner_fold",
    "epoch",
    "trial_result",
    "refit",
    "evaluation",
    "complete",
]


@dataclass(frozen=True)
class TrainingProgress:
    """One-based current fold and completed counts; pruned trials count as finished.

    Events from different outer folds may interleave. ``completed_folds`` is
    global; ``completed_trials`` describes the event's outer fold.
    ``trial`` and ``inner_fold`` identify the fit behind epoch updates; refit
    updates carry the selected trial and no inner fold. ``parameters`` holds a
    scored candidate's searched values, and fold-complete updates carry the
    outer test ``metrics``. ``skipped_fits`` reports work removed from the run
    plan, because a candidate was pruned or finished before an interruption.
    """

    outer_fold: int
    outer_folds: int
    completed_folds: int
    trials: int
    completed_trials: int
    phase: ProgressPhase
    message: str
    epoch: int | None = None
    trial: int | None = None
    inner_fold: int | None = None
    skipped_fits: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)


type ProgressCallback = Callable[[TrainingProgress], None]
