"""Local API response records, separate from fitted nested-CV experiments."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import Any
from uuid import uuid4

import numpy as np

from adhd_dlip.services.experiments.evaluation import evaluate_predictions
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold
from adhd_dlip.services.modeling.api.models.gemini import (
    API_REVISION,
    MAX_OUTPUT_TOKENS,
    response_text,
)


@dataclass
class APIResponse:
    """Exact request settings and provider response; credentials are never stored."""

    request: dict[str, Any]
    response: dict[str, Any]
    run_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    y_true: list[int] = field(default_factory=list)
    """Held-out labels for local scoring only; never included in the request."""
    dataset_path: str = ""

    def to_json(self) -> str:
        """Serialize the same record for disk and dashboard downloads."""
        return json.dumps(asdict(self), indent=2, allow_nan=False)

    @property
    def text(self) -> str:
        return response_text(self.response)

    @property
    def predictions(self) -> dict[str, dict[str, Any]]:
        """Validate complete held-out coverage, IDs, labels, and uncalibrated scores."""
        if self.response.get("status") != "completed":
            return {}
        try:
            payload = json.loads(self.text)
        except json.JSONDecodeError:
            return {}
        if not isinstance(payload, dict) or not isinstance(
            payload.get("predictions"), list
        ):
            return {}
        expected = {
            image["name"]
            for image in self.request["images"]
            if image["role"] == "assessment"
        }
        parsed = {}
        for prediction in payload["predictions"]:
            if not isinstance(prediction, dict):
                return {}
            name = prediction.get("participant_id")
            if not isinstance(name, str) or name not in expected or name in parsed:
                return {}
            group, score = (
                prediction.get("predicted_group"),
                prediction.get("adhd_score"),
            )
            if not {"predicted_group", "adhd_score", "explanation"}.issubset(
                prediction
            ) or not isinstance(prediction["explanation"], str):
                return {}
            if group is None:
                if score is not None:
                    return {}
            elif (
                type(group) is not int
                or group not in (0, 1)
                or not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
                or not 0 <= score <= 1
                or group != int(score >= 0.5)
            ):
                return {}
            parsed[name] = prediction
        return parsed if set(parsed) == expected else {}

    @property
    def complete(self) -> bool:
        return bool(self.predictions)

    @property
    def request_id(self) -> str:
        return _request_id(self.request)


def _request_id(request: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _request_metadata(fold: APIFold, config: APIConfig) -> dict[str, Any]:
    first_image = fold.references[0][0]
    return {
        "schema_version": 2,
        "provider": "gemini",
        "model": config.model,
        "prompt": config.prompt,
        "api_revision": API_REVISION,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "dataset_id": first_image.dataset_id,
        "source_id": first_image.source_id,
        "outer_fold": fold.outer_fold,
        "outer_folds": config.outer_folds,
        "random_state": config.random_state,
        "references_per_group": config.references_per_group,
        "train_subjects": fold.train_subjects,
        "test_subjects": [image.subject_id for image in fold.assessments],
        "images": [
            {
                "name": name,
                "role": "assessment" if label is None else "reference",
                **({"label": label} if label is not None else {}),
                "subject_id": image.subject_id,
                "n_trials": image.n_trials,
                "representation": image.representation,
                "image_id": image.image_id,
            }
            for name, image, label in fold.named_images
        ],
    }


def find_api_response(
    fold: APIFold,
    config: APIConfig,
    output_dir: Path,
    *,
    completed_only: bool = False,
) -> tuple[APIResponse | None, list[str]]:
    """Find the latest matching response and report unreadable saved records."""
    expected = _request_metadata(fold, config)
    directory = output_dir / "api" / _request_id(expected)
    records = []
    errors = []
    for path in directory.glob("*.json"):
        try:
            record = load_api_response(path)
            if record.request != expected:
                raise ValueError("Saved request metadata does not match.")
            if record.y_true and record.y_true != fold.y_true:
                raise ValueError("Saved evaluation labels do not match this fold.")
            for name, image, _ in fold.named_images:
                if (directory / f"{name}.png").read_bytes() != image.png:
                    raise ValueError("Saved fold image does not match this request.")
            if not record.y_true:
                record.y_true = fold.y_true
                record.dataset_path = fold.dataset_path
                _atomic_write(path, record.to_json().encode("utf-8"))
            if not completed_only or record.complete:
                records.append(record)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    latest = max(
        records, key=lambda record: (record.created_at, record.run_id), default=None
    )
    return latest, errors


def load_api_response(path: Path) -> APIResponse:
    """Read a response and verify its request identity and saved PNG hashes."""
    record = APIResponse(**json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(record.response, dict) or not isinstance(record.request, dict):
        raise ValueError("Invalid saved API response.")
    response_text(record.response)
    if not isinstance(record.run_id, str) or not isinstance(record.created_at, str):
        raise ValueError("Invalid response identifier or timestamp.")
    datetime.fromisoformat(record.created_at)
    if record.request_id != path.parent.name:
        raise ValueError("Saved request identity does not match its directory.")
    counts = {"reference": 0, "assessment": 0}
    for image in record.request["images"]:
        role = image["role"]
        counts[role] += 1
        name = f"{role}_{counts[role]}"
        if image["name"] != name:
            raise ValueError("Invalid saved image name.")
        png = (path.parent / f"{name}.png").read_bytes()
        if hashlib.sha256(png).hexdigest() != image["image_id"]:
            raise ValueError("Saved image does not match its fingerprint.")
    return record


def prepare_api_response_directory(
    fold: APIFold, config: APIConfig, output_dir: Path
) -> Path:
    """Prepare the input and check record-directory writability before a request."""
    directory = output_dir / "api" / _request_id(_request_metadata(fold, config))
    directory.mkdir(parents=True, exist_ok=True)
    for name, image, _ in fold.named_images:
        image_path = directory / f"{name}.png"
        if image_path.exists():
            if image_path.read_bytes() != image.png:
                raise ValueError("Saved fold image does not match this request.")
        else:
            _atomic_write(image_path, image.png)
    with TemporaryFile(dir=directory) as stream:
        stream.write(b"\0")
        stream.flush()
    return directory


def save_api_response(
    fold: APIFold,
    config: APIConfig,
    response: dict[str, Any],
    output_dir: Path,
) -> APIResponse:
    """Save the provider envelope and exact images, including incomplete responses."""
    record = APIResponse(
        _request_metadata(fold, config),
        response,
        y_true=fold.y_true,
        dataset_path=fold.dataset_path,
    )
    directory = prepare_api_response_directory(fold, config, output_dir)
    _atomic_write(directory / f"{record.run_id}.json", record.to_json().encode("utf-8"))
    return record


def api_response_rows(records: Sequence[APIResponse]) -> list[dict[str, Any]]:
    """Return one row per held-out participant, excluding all reference predictions."""
    rows = []
    for record in records:
        predictions = record.predictions
        images = [
            image for image in record.request["images"] if image["role"] == "assessment"
        ]
        if any(
            type(label) is not int or label not in (0, 1) for label in record.y_true
        ):
            raise ValueError("Held-out evaluation requires valid local labels.")
        for image, truth in zip(images, record.y_true, strict=True):
            prediction = predictions.get(image["name"], {})
            rows.append(
                {
                    "outer_fold": record.request["outer_fold"],
                    "participant_id": image["subject_id"],
                    "true_group": truth,
                    "predicted_group": prediction.get("predicted_group"),
                    "adhd_score": prediction.get("adhd_score"),
                    "status": record.response["status"]
                    if predictions
                    else "incomplete_or_invalid",
                }
            )
    return rows


def evaluate_api_responses(
    records: Sequence[APIResponse],
) -> tuple[dict[str, float], list[list[int]]]:
    """Pool held-out results; abstentions and invalid outputs count as unanswered.

    Duplicate held-out participants are rejected to prevent scoring reruns twice.
    """
    rows = api_response_rows(records)
    if len({row["participant_id"] for row in rows}) != len(rows):
        raise ValueError("Evaluate only one response per held-out participant.")
    scores = np.asarray(
        [np.nan if row["adhd_score"] is None else row["adhd_score"] for row in rows],
        dtype=np.float64,
    )
    metrics, matrix = evaluate_predictions(
        np.asarray([row["true_group"] for row in rows], dtype=np.int64),
        scores,
        allow_abstentions=True,
    )
    return {**metrics, "Coverage": float(np.isfinite(scores).mean())}, matrix
