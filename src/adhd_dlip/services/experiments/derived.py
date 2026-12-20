"""Join the repeated splits of one model into one run, without training."""

import hashlib
from collections.abc import Sequence

from adhd_dlip.services.experiments.evaluation import (
    EvaluationFold,
    EvaluationRun,
)
from adhd_dlip.services.experiments.records import NestedCVRunResult


def _run_id(*identity: object) -> str:
    return hashlib.sha256(repr(identity).encode()).hexdigest()[:12]


def combine_splits(runs: Sequence[NestedCVRunResult | EvaluationRun]) -> EvaluationRun:
    """Join one model's repeated splits, keeping every outer fold as its own score."""
    if len({run.source_key for run in runs}) != 1:
        raise ValueError("Repeated splits require the same participants and labels.")
    first = runs[0]
    return EvaluationRun(
        model=first.model,
        run_id=_run_id(*(run.run_id for run in runs)),
        created_at=first.created_at,
        dataset_id=first.dataset_id,
        dataset_path=first.dataset_path,
        source_id=first.source_id,
        parameters=first.parameters,
        folds=[
            EvaluationFold(
                outer_fold=number,
                train_subjects=fold.train_subjects,
                test_subjects=fold.test_subjects,
                y_true=fold.y_true,
                y_prob=list(fold.y_prob),
                metrics=fold.metrics,
            )
            for number, fold in enumerate(
                (fold for run in runs for fold in run.folds), start=1
            )
        ],
    )
