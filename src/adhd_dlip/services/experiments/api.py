"""Local API response records, separate from fitted nested-CV experiments."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import Any
from uuid import uuid4

from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import ParticipantImage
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

    def to_json(self) -> str:
        """Serialize the same record for disk and dashboard downloads."""
        return json.dumps(asdict(self), indent=2, allow_nan=False)

    @property
    def text(self) -> str:
        return response_text(self.response)

    @property
    def complete(self) -> bool:
        return self.response.get("status") == "completed" and bool(self.text.strip())

    @property
    def predicted_group(self) -> int | None:
        """Read an optional JSON research-group prediction; never infer a label."""
        if not self.complete:
            return None
        try:
            prediction = json.loads(self.text)
        except json.JSONDecodeError:
            return None
        if not isinstance(prediction, dict):
            return None
        group = prediction.get("predicted_group")
        return group if type(group) is int and group in (0, 1) else None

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


def _request_metadata(image: ParticipantImage, config: APIConfig) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "provider": "gemini",
        "model": config.model,
        "prompt": config.prompt,
        "api_revision": API_REVISION,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "dataset_id": image.dataset_id,
        "source_id": image.source_id,
        "subject_id": image.subject_id,
        "n_trials": image.n_trials,
        "representation": image.representation,
        "image_id": image.image_id,
    }


def find_api_response(
    image: ParticipantImage,
    config: APIConfig,
    output_dir: Path,
    *,
    completed_only: bool = False,
) -> tuple[APIResponse | None, list[str]]:
    """Find the latest matching response and report unreadable saved records."""
    expected = _request_metadata(image, config)
    directory = output_dir / "api" / _request_id(expected)
    records = []
    errors = []
    for path in directory.glob("*.json"):
        try:
            record = APIResponse(**json.loads(path.read_text(encoding="utf-8")))
            if not isinstance(record.response, dict):
                raise ValueError("Invalid saved provider response.")
            response_text(record.response)
            if record.request != expected:
                raise ValueError("Saved request metadata does not match.")
            if not isinstance(record.run_id, str) or not isinstance(
                record.created_at, str
            ):
                raise ValueError("Invalid response identifier or timestamp.")
            datetime.fromisoformat(record.created_at)
            if (directory / "input.png").read_bytes() != image.png:
                raise ValueError("Saved input image does not match this request.")
            if not completed_only or record.complete:
                records.append(record)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    latest = max(
        records, key=lambda record: (record.created_at, record.run_id), default=None
    )
    return latest, errors


def prepare_api_response_directory(
    image: ParticipantImage, config: APIConfig, output_dir: Path
) -> Path:
    """Prepare the input and check record-directory writability before a request."""
    directory = output_dir / "api" / _request_id(_request_metadata(image, config))
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / "input.png"
    if image_path.exists():
        if image_path.read_bytes() != image.png:
            raise ValueError("Saved input image does not match this request.")
    else:
        _atomic_write(image_path, image.png)
    with TemporaryFile(dir=directory) as stream:
        stream.write(b"\0")
        stream.flush()
    return directory


def save_api_response(
    image: ParticipantImage,
    config: APIConfig,
    response: dict[str, Any],
    output_dir: Path,
) -> APIResponse:
    """Save the provider envelope and exact image, including incomplete responses."""
    record = APIResponse(_request_metadata(image, config), response)
    directory = prepare_api_response_directory(image, config, output_dir)
    _atomic_write(directory / f"{record.run_id}.json", record.to_json().encode("utf-8"))
    return record


def api_response_rows(records: Sequence[APIResponse]) -> list[dict[str, Any]]:
    """Summarize research predictions with participant IDs attached locally.

    Missing/invalid predictions, abstentions, and incomplete outputs have no
    predicted group. Raw responses remain available in the original records.
    """
    return [
        {
            "participant_id": record.request["subject_id"],
            "predicted_group": record.predicted_group,
            "status": record.response["status"],
        }
        for record in records
    ]
