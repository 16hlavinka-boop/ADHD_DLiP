"""Transient progress notifications, independent of adapters and saved results."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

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
    """One-based current fold and completed counts; pruned trials count as finished."""

    outer_fold: int
    outer_folds: int
    completed_folds: int
    trials: int
    completed_trials: int
    phase: ProgressPhase
    message: str
    epoch: int | None = None
    trial: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)


type ProgressCallback = Callable[[TrainingProgress], None]
