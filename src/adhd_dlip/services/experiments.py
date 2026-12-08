"""Shared experiment records and evaluation for comparable model runs."""

import hashlib
import json
import math
import platform
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

_training_lock = Lock()


@dataclass
class RunResult:
    """A model-independent record; metrics and predictions are trial-level."""

    model: str
    dataset_id: str
    dataset_path: str
    parameters: dict[str, Any]
    split: dict[str, list[int]]
    metrics: dict[str, float]
    confusion: list[list[int]]
    history: dict[str, list[float]]
    y_true: list[int]
    y_prob: list[float]
    versions: dict[str, str]
    evaluation_unit: str = "trial"
    threshold: float = 0.5
    schema_version: int = 1
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def comparison_key(self) -> str:
        """Group only identical data, participant partitions, and evaluation rules."""
        split = {name: sorted(ids) for name, ids in self.split.items()}
        protocol = [self.dataset_id, split, self.evaluation_unit, self.threshold]
        return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def dataset_fingerprint(input_dir: Path) -> str:
    """Hash the actual signal and metadata files, independently of their location."""
    digest = hashlib.sha256()
    for name in ("X.npy", "trials.parquet"):
        digest.update(name.encode())
        with (input_dir / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def evaluate_predictions(
    y_true: NDArray[np.int64], y_prob: NDArray[np.floating[Any]]
) -> tuple[dict[str, float], list[list[int]]]:
    """Evaluate binary probabilities consistently across models at threshold 0.5."""
    if (
        y_prob.ndim != 1
        or y_true.shape != y_prob.shape
        or not np.array_equal(np.unique(y_true), [0, 1])
        or not np.isfinite(y_prob).all()
        or not ((y_prob >= 0) & (y_prob <= 1)).all()
    ):
        raise ValueError("Evaluation requires both classes and finite probabilities.")
    predicted = (y_prob >= 0.5).astype(int)
    metrics = {
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
    }
    matrix: list[list[int]] = confusion_matrix(
        y_true, predicted, labels=[0, 1]
    ).tolist()
    return metrics, matrix


def package_versions() -> dict[str, str]:
    """Record the runtime used for this experiment."""
    return {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("tensorflow", "keras", "numpy", "scikit-learn")
        },
    }


def save_run(result: RunResult, output_dir: Path) -> Path:
    """Save one JSON record per run without overwriting an earlier result."""
    _validate_run(result)
    payload = json.dumps(asdict(result), indent=2, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.run_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path


def _validate_run(result: RunResult) -> None:
    if (
        result.schema_version != 1
        or result.evaluation_unit != "trial"
        or result.threshold != 0.5
    ):
        raise ValueError("Unsupported result format.")
    if set(result.split) != {"train", "validation", "test"}:
        raise ValueError("Incomplete participant split.")
    partitions = [set(ids) for ids in result.split.values()]
    if any(not ids for ids in partitions) or any(
        left & right for i, left in enumerate(partitions) for right in partitions[:i]
    ):
        raise ValueError("Participant splits must be non-empty and disjoint.")
    if set(result.metrics) != {"Accuracy", "Balanced accuracy", "ROC-AUC"}:
        raise ValueError("Incomplete metrics.")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in result.metrics.values()):
        raise ValueError("Invalid metrics.")
    metrics, matrix = evaluate_predictions(
        np.asarray(result.y_true), np.asarray(result.y_prob, dtype=np.float64)
    )
    if matrix != result.confusion or any(
        not math.isclose(value, result.metrics[name], abs_tol=1e-6)
        for name, value in metrics.items()
    ):
        raise ValueError("Metrics do not match saved predictions.")


def load_runs(output_dir: Path) -> tuple[list[RunResult], list[str]]:
    """Read saved runs and report unreadable records instead of hiding them."""
    runs = []
    errors = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            result = RunResult(**json.loads(path.read_text()))
            _validate_run(result)
            runs.append(result)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    return sorted(runs, key=lambda run: run.created_at, reverse=True), errors


def run_cnn_experiment(input_dir: Path, parameters: dict[str, Any]) -> RunResult:
    """Run the CNN baseline while serializing shared Keras state."""
    from adhd_dlip.services.models.cnn import run_cnn
    from adhd_dlip.services.models.config import CNNConfig

    # Keras seeds and session state are shared across dashboard sessions.
    with _training_lock:
        _, result = run_cnn(input_dir, config=CNNConfig(**parameters))
    return result


def run_lstm_experiment(input_dir: Path, parameters: dict[str, Any]) -> RunResult:
    """Run the LSTM baseline under the same Keras lock as the CNN."""
    from adhd_dlip.services.models.config import LSTMConfig
    from adhd_dlip.services.models.lstm import run_lstm

    with _training_lock:
        _, result = run_lstm(input_dir, config=LSTMConfig(**parameters))
    return result
