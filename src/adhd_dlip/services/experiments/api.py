"""Local API response records, separate from fitted nested-CV experiments."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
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
    def request_id(self) -> str:
        return hashlib.sha256(
            json.dumps(self.request, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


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
        "aggregation": "mean_at_sample_position",
        "image_id": image.image_id,
    }


def find_api_response(
    image: ParticipantImage, config: APIConfig, output_dir: Path
) -> APIResponse | None:
    """Find the latest response matching data, PNG, prompt and model."""
    expected = APIResponse(_request_metadata(image, config), {})
    directory = output_dir / "api" / expected.request_id
    records = []
    for path in directory.glob("*.json"):
        record = APIResponse(**json.loads(path.read_text(encoding="utf-8")))
        if not isinstance(record.response, dict):
            raise ValueError(f"Invalid saved provider response: {path.name}")
        if record.request != expected.request:
            raise ValueError(f"Saved request metadata does not match: {path.name}")
        if (directory / "input.png").read_bytes() != image.png:
            raise ValueError("Saved input image does not match this request.")
        records.append(record)
    return max(
        records, key=lambda record: (record.created_at, record.run_id), default=None
    )


def save_api_response(
    image: ParticipantImage,
    config: APIConfig,
    response: dict[str, Any],
    output_dir: Path,
) -> APIResponse:
    """Save the provider envelope and exact image, including incomplete responses."""
    record = APIResponse(_request_metadata(image, config), response)
    directory = output_dir / "api" / record.request_id
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / "input.png"
    if image_path.exists():
        if image_path.read_bytes() != image.png:
            raise ValueError("Saved input image does not match this request.")
    else:
        with image_path.open("xb") as stream:
            stream.write(image.png)
    with (directory / f"{record.run_id}.json").open("x", encoding="utf-8") as stream:
        stream.write(record.to_json())
    return record
