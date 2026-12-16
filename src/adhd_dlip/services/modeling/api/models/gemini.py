"""Stateless Gemini Interactions requests, without automatic retries or fallback."""

import base64
import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold

# Pin the documented response shape (model_output steps contain text content).
API_REVISION = "2026-05-20"
MAX_OUTPUT_TOKENS = 8192


def generate_response(fold: APIFold, config: APIConfig) -> dict[str, Any]:
    """Send reference labels and heatmaps, withholding all assessment labels."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY to a key from a free-tier project.")
    inputs: list[dict[str, Any]] = [{"type": "text", "text": config.prompt}]
    for name, image, label in fold.named_images:
        description = (
            f"ASSESSMENT {name}: research-group label withheld."
            if label is None
            else f"REFERENCE {name}: research group = {label} (ADHD=1, non-ADHD=0)."
        )
        inputs.extend(
            [
                {"type": "text", "text": description},
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": base64.b64encode(image.png).decode("ascii"),
                },
            ]
        )
    payload = {
        "model": config.model,
        "input": inputs,
        "store": False,
        "generation_config": {"max_output_tokens": MAX_OUTPUT_TOKENS},
    }
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
            "Api-Revision": API_REVISION,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 429:
            message = "Rate or quota limit reached; wait before trying again."
        elif error.code >= 500:
            message = (
                "Gemini is temporarily unavailable or experiencing a server error. "
                "Wait and try again; completed fold responses remain saved."
            )
        else:
            message = "Check the API key, model access, and free-tier project settings."
        raise ValueError(
            f"Gemini request failed (HTTP {error.code}). {message}"
        ) from None
    except URLError:
        raise ValueError("Cannot reach Gemini; check your connection.") from None
    if not isinstance(result, dict):
        raise ValueError("Gemini returned an invalid response.")
    response_text(result)
    return result


def response_text(response: dict[str, Any]) -> str:
    """Read visible model text, excluding thinking and non-text output."""
    steps = response.get("steps")
    if not isinstance(response.get("status"), str) or not isinstance(steps, list):
        raise ValueError("Invalid Gemini response: expected status and steps.")
    texts = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid Gemini response step.")
        if step.get("type") != "model_output":
            continue
        content = step.get("content")
        if not isinstance(content, list):
            raise ValueError("Invalid Gemini model output.")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Invalid Gemini output content.")
            if part.get("type") == "text":
                if not isinstance(part.get("text"), str):
                    raise ValueError("Invalid Gemini output text.")
                texts.append(part["text"])
    return "\n".join(texts)
