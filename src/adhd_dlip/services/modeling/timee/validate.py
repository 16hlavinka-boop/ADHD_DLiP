"""Classify trials with TimEE, a pretrained network that learns from examples.

TimEE sees labeled trials of the training participants together with the trials of one
held-out participant, and scores these in one pass. The network itself is not trained;
its inputs and the number of examples are chosen on inner folds, as for the baselines.
"""

import hashlib
import json
from collections.abc import Callable
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.evaluation import evaluate_predictions
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    load_nested_cv_run,
    save_nested_cv_run,
)
from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    prepare_sequence_inputs,
)
from adhd_dlip.services.modeling.sklearn.tune import tune_parameters
from adhd_dlip.services.modeling.split import nested_folds
from adhd_dlip.services.modeling.timee.config import TimEEConfig
from adhd_dlip.services.modeling.timee.weights import (
    REPOSITORY,
    REVISION,
    download_weights,
)

if TYPE_CHECKING:
    from timee import TimeeClassifier

type Scorer = Callable[
    [dict[str, Any], NDArray[np.int64], NDArray[np.int64], tuple[int, ...]],
    NDArray[np.float64],
]


def _implementation_id() -> str:
    """Identify the code behind the scores, so changes are never reused silently."""
    services = Path(__file__).parents[2]
    shared = (
        "data/loading.py",
        "data/preprocessing/transforms.py",
        "modeling/keras/inputs.py",
        "modeling/sklearn/tune.py",
        "modeling/split.py",
    )
    digest = hashlib.sha256()
    for path in (
        *sorted(Path(__file__).parent.glob("*.py")),
        *(services / name for name in shared),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_timee_cv(
    input_dir: Path,
    *,
    config: TimEEConfig,
    outer_folds: int,
    inner_folds: int,
    output_dir: Path,
    weights_dir: Path,
    on_status: Callable[[str, float], None] | None = None,
) -> NestedCVRunResult:
    """Tune and evaluate TimEE, reusing a saved run that matches exactly."""
    run = NestedCVRunResult(
        model="TimEE",
        dataset_id=dataset_fingerprint(input_dir),
        dataset_path=str(input_dir.resolve()),
        parameters={
            "model_family": "timee",
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "n_trials": len(config.candidates()),
            "random_state": config.random_state,
            "draws": config.draws,
            "weights": f"{REPOSITORY}@{REVISION[:12]}",
            "feature_aggregation": "mean score of the participant's trials",
        },
        folds=[],
        versions={name: version(name) for name in ("timee-ts", "torch", "numpy")},
        source_id=read_source_id(input_dir / "trials.parquet"),
        implementation_id=_implementation_id(),
    )
    identity = [
        run.dataset_id,
        run.parameters,
        config.candidates(),
        run.versions,
        run.implementation_id,
    ]
    run.run_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:12]
    path = output_dir / "nested-cv" / f"{run.run_id}.json"
    if path.is_file():
        return load_nested_cv_run(path)

    from timee import TimeeClassifier

    report = on_status or (lambda message, share: None)
    report("Loading TimEE and the trials…", 0)
    model = TimeeClassifier.from_pretrained(download_weights(weights_dir))
    run.parameters["device"] = model.device.type
    signals, y, groups = load_sequence_data(input_dir)
    run.folds = _nested_cv(
        _scorer(model, signals, y, groups), y, groups, config, run.parameters, report
    )
    save_nested_cv_run(run, output_dir)
    return run


def _scorer(
    model: "TimeeClassifier",
    signals: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
) -> Scorer:
    """Score held-out participants, reusing what candidates have in common."""

    @cache
    def inputs(factor: int) -> NDArray[np.float32]:
        return prepare_sequence_inputs(signals, factor, include_missingness_mask=True)

    @cache
    def channel_scores(
        channel: int,
        factor: int,
        examples: int,
        train: tuple[int, ...],
        test: tuple[int, ...],
        seed: tuple[int, ...],
    ) -> NDArray[np.float64]:
        X = inputs(factor)[:, np.newaxis, :, channel]
        rng = np.random.default_rng(seed)
        rows = np.concatenate(
            [
                rng.permutation(np.flatnonzero(groups == subject))[:examples]
                for subject in train
            ]
        )
        rng.shuffle(rows)
        # One participant at a time: TimEE normalizes over all trials in a call, so
        # held-out participants would influence each other.
        return np.asarray(
            [
                model.predict(X[rows], y[rows], X[groups == subject])[1][:, 1].mean()
                for subject in test
            ],
            dtype=np.float64,
        )

    def score(
        parameters: dict[str, Any],
        train: NDArray[np.int64],
        test: NDArray[np.int64],
        seed: tuple[int, ...],
    ) -> NDArray[np.float64]:
        # TimEE scores the pupil signal and the missing samples separately.
        channels = (0, 1) if parameters["include_missingness_mask"] else (0,)
        scores: NDArray[np.float64] = np.mean(
            [
                channel_scores(
                    channel,
                    parameters["subsample_factor"],
                    parameters["examples_per_participant"],
                    tuple(train.tolist()),
                    tuple(test.tolist()),
                    seed,
                )
                for channel in channels
            ],
            axis=0,
        )
        return scores

    return score


def _nested_cv(
    score: Scorer,
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    config: TimEEConfig,
    parameters: dict[str, Any],
    report: Callable[[str, float], None],
) -> list[NestedCVFoldResult]:
    labels = dict(zip(groups.tolist(), y.tolist(), strict=True))

    def truth(subjects: NDArray[np.int64]) -> NDArray[np.int64]:
        return np.asarray([labels[subject] for subject in subjects.tolist()])

    candidates = config.candidates()
    partitions = nested_folds(
        y,
        groups,
        outer_folds=parameters["outer_folds"],
        inner_folds=parameters["inner_folds"],
        random_state=config.random_state,
    )
    folds = []
    for number, fold in enumerate(partitions, start=1):

        def inner_score(
            candidate: dict[str, Any], number: int = number, fold: Any = fold
        ) -> float:
            index = candidates.index(candidate)
            report(
                f"Outer fold {number}/{len(partitions)} · "
                f"candidate {index + 1}/{len(candidates)}",
                (number - 1 + index / len(candidates)) / len(partitions),
            )
            seed = (config.random_state, number)
            return float(
                np.mean(
                    [
                        roc_auc_score(
                            truth(validation),
                            score(candidate, train, validation, (*seed, inner)),
                        )
                        for inner, (train, validation) in enumerate(
                            fold.inner_partitions, start=1
                        )
                    ]
                )
            )

        selected, study = tune_parameters(candidates, inner_score)
        y_true = truth(fold.test_subjects)
        y_prob = np.mean(
            [
                score(
                    selected,
                    fold.train_subjects,
                    fold.test_subjects,
                    (config.random_state, number, 0, draw),
                )
                for draw in range(config.draws)
            ],
            axis=0,
        )
        metrics, confusion = evaluate_predictions(y_true, y_prob)
        folds.append(
            NestedCVFoldResult(
                outer_fold=number,
                train_subjects=fold.train_subjects.tolist(),
                test_subjects=fold.test_subjects.tolist(),
                inner_best_epochs=[],
                selected_epochs=0,
                metrics=metrics,
                confusion=confusion,
                y_true=y_true.tolist(),
                y_prob=y_prob.tolist(),
                parameters=selected,
                study=study,
            )
        )
    return folds
