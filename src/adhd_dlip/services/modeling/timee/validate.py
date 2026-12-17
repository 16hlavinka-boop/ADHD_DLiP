"""Classify trials with TimEE, a pretrained network that learns from examples.

TimEE sees labeled trials of the training participants together with the trials of one
held-out participant, and scores these in one pass. Nothing is trained or tuned here.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from adhd_dlip.services.artifacts import atomic_write
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.evaluation import (
    EvaluationFold,
    EvaluationRun,
    evaluate_predictions,
)
from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    prepare_sequence_inputs,
)
from adhd_dlip.services.modeling.split import split_subjects_cv
from adhd_dlip.services.modeling.timee.config import TimEEConfig
from adhd_dlip.services.modeling.timee.weights import (
    REPOSITORY,
    REVISION,
    download_weights,
)

if TYPE_CHECKING:
    from timee import TimeeClassifier


def _parameters(config: TimEEConfig, outer_folds: int) -> dict[str, Any]:
    return {
        "model_family": "timee",
        "outer_folds": outer_folds,
        **asdict(config),
        "weights": f"{REPOSITORY}@{REVISION[:12]}",
        "feature_aggregation": "mean score of the participant's trials",
        "versions": {name: version(name) for name in ("timee-ts", "torch", "numpy")},
    }


def _run_id(dataset_id: str, parameters: dict[str, Any]) -> str:
    """Identify the data, settings, and code, so changes are never reused silently."""
    digest = hashlib.sha256(
        json.dumps([dataset_id, parameters], sort_keys=True).encode()
    )
    services = Path(__file__).parents[2]
    shared = (
        "data/loading.py",
        "data/preprocessing/transforms.py",
        "modeling/keras/inputs.py",
        "modeling/split.py",
    )
    for path in (
        *sorted(Path(__file__).parent.glob("*.py")),
        *(services / name for name in shared),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def run_timee_cv(
    input_dir: Path,
    *,
    config: TimEEConfig,
    outer_folds: int,
    output_dir: Path,
    weights_dir: Path,
    on_status: Callable[[str, float], None] | None = None,
) -> EvaluationRun:
    """Evaluate TimEE on the outer folds, reusing a saved run that matches exactly."""
    dataset_id = dataset_fingerprint(input_dir)
    parameters = _parameters(config, outer_folds)
    run_id = _run_id(dataset_id, parameters)
    path = output_dir / "timee" / f"{run_id}.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["folds"] = [EvaluationFold(**fold) for fold in saved["folds"]]
        return EvaluationRun(**saved)

    from timee import TimeeClassifier

    report = on_status or (lambda message, share: None)
    report("Loading TimEE and the trials…", 0)
    model = TimeeClassifier.from_pretrained(download_weights(weights_dir))
    run = EvaluationRun(
        model="TimEE",
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dataset_id=dataset_id,
        dataset_path=str(input_dir),
        source_id=read_source_id(input_dir / "trials.parquet"),
        parameters={**parameters, "device": model.device.type},
        folds=_evaluate(model, input_dir, config, outer_folds, report),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(asdict(run), indent=2, allow_nan=False).encode())
    return run


def _evaluate(
    model: "TimeeClassifier",
    input_dir: Path,
    config: TimEEConfig,
    outer_folds: int,
    report: Callable[[str, float], None],
) -> list[EvaluationFold]:
    signals, y, groups = load_sequence_data(input_dir)
    inputs = prepare_sequence_inputs(
        signals,
        config.subsample_factor,
        include_missingness_mask=config.include_missingness_mask,
    )
    X = inputs.transpose(0, 2, 1)  # TimEE expects the channels before the samples
    partitions = split_subjects_cv(y, groups, outer_folds, config.random_state)
    folds = []
    for number, (train, test) in enumerate(partitions, start=1):
        report(f"Outer fold {number}/{len(partitions)}", (number - 1) / len(partitions))
        rng = np.random.default_rng(config.random_state + number)
        scores = np.zeros((config.draws, len(test)))
        for draw in range(config.draws):
            rows = np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(groups == subject),
                        config.examples_per_participant,
                        replace=False,
                    )
                    for subject in train
                ]
            )
            rng.shuffle(rows)
            for index, subject in enumerate(test):
                _, probabilities = model.predict(X[rows], y[rows], X[groups == subject])
                scores[draw, index] = probabilities[:, 1].mean()
        y_true = np.asarray([y[groups == subject][0] for subject in test])
        y_prob = scores.mean(axis=0)
        folds.append(
            EvaluationFold(
                outer_fold=number,
                train_subjects=train.tolist(),
                test_subjects=test.tolist(),
                y_true=y_true.tolist(),
                y_prob=y_prob.tolist(),
                metrics=evaluate_predictions(y_true, y_prob)[0],
            )
        )
    return folds
