"""Coordinate one image-and-prompt request with local response reuse."""

import warnings
from pathlib import Path

from adhd_dlip.services.experiments.api import (
    APIResponse,
    find_api_response,
    prepare_api_response_directory,
    save_api_response,
)
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import ParticipantImage
from adhd_dlip.services.modeling.api.models.gemini import generate_response


def run_api_experiment(
    image: ParticipantImage,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
) -> APIResponse:
    """Send the previewed image, or reuse its matching completed local response.

    Use a free-tier Gemini project. There is no model fallback or automatic retry.
    Provider refusals and incomplete outputs are saved and are not cache hits.
    """
    if not rerun:
        saved, errors = find_api_response(
            image, config, output_dir, completed_only=True
        )
        if errors:
            warnings.warn(
                "Skipped unreadable API responses: " + "; ".join(errors), stacklevel=2
            )
        if saved is not None:
            return saved
    prepare_api_response_directory(image, config, output_dir)
    response = generate_response(image.png, config)
    return save_api_response(image, config, response, output_dir)
