"""Local API response records, separate from fitted nested-CV experiments."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any
from uuid import uuid4

import numpy as np

from adhd_dlip.services.artifacts import atomic_write
from adhd_dlip.services.data.heatmaps import row_order_seeds
from adhd_dlip.services.experiments.evaluation import evaluate_predictions
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold
from adhd_dlip.services.modeling.api.models.uva import (
    API_PROTOCOL,
    response_text,
)


@dataclass
class APIResponse:
    """Exact request settings and provider responses; credentials are never stored."""

    request: dict[str, Any]
    responses: list[dict[str, Any]]
    """One per chat: the held-out fold in each trial order."""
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
        return "\n\n".join(response_text(response) for response in self.responses)

    @property
    def predictions(self) -> dict[str, dict[str, Any]]:
        """Return validated rows; invalid responses never become partial results."""
        try:
            return self._validated_predictions()
        except ValueError:
            return {}

    @property
    def validation_error(self) -> str | None:
        """Explain invalid output using the same validation used for scoring/cache."""
        try:
            self._validated_predictions()
        except ValueError as error:
            return str(error)
        return None

    def _validated_predictions(self) -> dict[str, dict[str, Any]]:
        names = [
            image["name"]
            for image in self.request["images"]
            if image["role"] == "assessment"
        ]
        half = len(names) // 2
        first, second = self.responses
        return self._chat_predictions(first, set(names[:half])) | (
            self._chat_predictions(second, set(names[half:]))
        )

    def _chat_predictions(
        self, response: dict[str, Any], expected: set[str]
    ) -> dict[str, dict[str, Any]]:
        text = response_text(response).strip()
        if response.get("model") != self.request["model"]:
            raise ValueError("Returned model does not match the requested model.")
        if response["choices"][0].get("finish_reason") != "stop":
            raise ValueError("The completion did not finish normally.")
        payload = _answer_object(text)
        if not isinstance(payload["predictions"], list):
            raise ValueError("Response must contain a predictions array.")
        parsed = {}
        for prediction in payload["predictions"]:
            if not isinstance(prediction, dict):
                raise ValueError("Each prediction must be a JSON object.")
            name = prediction.get("participant_id")
            if not isinstance(name, str) or name not in expected:
                raise ValueError(f"Unknown assessment ID: {name!r}.")
            if name in parsed:
                raise ValueError(f"Duplicate assessment ID: {name}.")
            missing = {
                "predicted_group",
                "adhd_score",
                "explanation",
            } - prediction.keys()
            if missing:
                raise ValueError(
                    f"{name}: missing fields: {', '.join(sorted(missing))}."
                )
            if not isinstance(prediction["explanation"], str):
                raise ValueError(f"{name}: explanation must be text.")
            group, score = prediction["predicted_group"], prediction["adhd_score"]
            if type(group) is not int or group not in (0, 1):
                raise ValueError(f"{name}: predicted_group must be 0 or 1.")
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not 0 <= score <= 1
                or not math.isfinite(score)
            ):
                raise ValueError(f"{name}: adhd_score must be a number from 0 to 1.")
            if group != int(score >= 0.5):
                raise ValueError(f"{name}: group disagrees with score threshold 0.5.")
            parsed[name] = prediction
        if set(parsed) != expected:
            raise ValueError(
                "Missing assessment rows: "
                + ", ".join(sorted(expected - parsed.keys()))
                + "."
            )
        return parsed

    @property
    def complete(self) -> bool:
        return bool(self.predictions)

    @property
    def request_id(self) -> str:
        return _request_id(self.request)


def _answer_object(text: str) -> dict[str, Any]:
    """The one JSON object with predictions; models often add an analysis around it."""
    decoder = json.JSONDecoder()
    answers = []
    start = text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            end = start + 1
        else:
            if "predictions" in value:
                answers.append(value)
        start = text.find("{", end)
    if len(answers) != 1:
        raise ValueError("Expected exactly one JSON object with predictions.")
    return dict(answers[0])


def _request_id(request: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _request_metadata(fold: APIFold, config: APIConfig) -> dict[str, Any]:
    orders = row_order_seeds(config.row_order_seed)[:2]
    if any(
        image.representation.get("trial_order") != "seeded_shuffle"
        or image.representation.get("row_order_seed")
        not in (orders if label is None else orders[:1])
        for _, image, label in fold.named_images
    ):
        raise ValueError("Fold images must match the configured trial row order.")
    first_image = fold.references[0][0]
    return {
        "schema_version": 3,
        "provider": "uva-proxy",
        "proxy_url": config.proxy_url,
        "model": config.model,
        "prompt": config.prompt,
        "api_protocol": API_PROTOCOL,
        "dataset_id": first_image.dataset_id,
        "source_id": first_image.source_id,
        "outer_fold": fold.outer_fold,
        "outer_folds": config.outer_folds,
        "random_state": config.random_state,
        "row_order_seed": config.row_order_seed,
        "train_subjects": fold.train_subjects,
        "test_subjects": fold.test_subjects,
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
                atomic_write(path, record.to_json().encode("utf-8"))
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
    if len(record.responses) != 2 or not isinstance(record.request, dict):
        raise ValueError("Invalid saved API response.")
    for response in record.responses:
        response_text(response)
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
            atomic_write(image_path, image.png)
    with TemporaryFile(dir=directory) as stream:
        stream.write(b"\0")
        stream.flush()
    return directory


def save_api_response(
    fold: APIFold,
    config: APIConfig,
    responses: list[dict[str, Any]],
    output_dir: Path,
) -> APIResponse:
    """Save the provider envelopes and exact images, including incomplete responses."""
    record = APIResponse(
        _request_metadata(fold, config),
        responses,
        y_true=fold.y_true,
        dataset_path=fold.dataset_path,
    )
    directory = prepare_api_response_directory(fold, config, output_dir)
    atomic_write(directory / f"{record.run_id}.json", record.to_json().encode("utf-8"))
    return record


def api_response_rows(records: Sequence[APIResponse]) -> list[dict[str, Any]]:
    """Return one row per held-out participant, averaging its two answers.

    Each participant was shown in two chats, with the trials in another order;
    ``same_group`` tells whether both answers chose the same group.
    """
    rows = []
    for record in records:
        predictions = record.predictions
        if any(
            type(label) is not int or label not in (0, 1) for label in record.y_true
        ):
            raise ValueError("Held-out evaluation requires valid local labels.")
        for subject, truth in zip(
            record.request["test_subjects"], record.y_true, strict=True
        ):
            # The image in the configured order comes first, then its shuffled copy.
            first, second = sorted(
                (
                    image
                    for image in record.request["images"]
                    if image["role"] == "assessment" and image["subject_id"] == subject
                ),
                key=lambda image: (
                    image["representation"]["row_order_seed"]
                    != record.request["row_order_seed"]
                ),
            )
            answer = predictions.get(first["name"], {})
            copy = predictions.get(second["name"], {})
            score = (
                round((answer["adhd_score"] + copy["adhd_score"]) / 2, 6)
                if predictions
                else None
            )
            rows.append(
                {
                    "outer_fold": record.request["outer_fold"],
                    "participant_id": subject,
                    "true_group": truth,
                    "predicted_group": None if score is None else int(score >= 0.5),
                    "adhd_score": score,
                    "first_score": answer.get("adhd_score"),
                    "shuffled_score": copy.get("adhd_score"),
                    "same_group": (
                        answer["predicted_group"] == copy["predicted_group"]
                        if predictions
                        else None
                    ),
                    "explanation": answer.get("explanation"),
                    "status": "completed" if predictions else "incomplete_or_invalid",
                }
            )
    return rows


def evaluate_api_responses(
    records: Sequence[APIResponse],
) -> tuple[dict[str, float], list[list[int]]]:
    """Pool held-out results; invalid outputs count as unanswered.

    Consistency is the share of participants given the same group in both orders.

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
        allow_unanswered=True,
    )
    same = [row["same_group"] for row in rows if row["same_group"] is not None]
    return {
        **metrics,
        "Coverage": float(np.isfinite(scores).mean()),
        "Consistency": float(np.mean(same)) if same else math.nan,
    }, matrix
