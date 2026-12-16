"""Coordinate one image-and-prompt request with local response reuse."""

import warnings
from collections.abc import Iterator
from pathlib import Path

from adhd_dlip.services.data.provenance import dataset_fingerprint
from adhd_dlip.services.experiments.api import (
    APIResponse,
    find_api_response,
    prepare_api_response_directory,
    save_api_response,
)
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import (
    ParticipantImage,
    available_participants,
    prepare_participant_image,
)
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


def run_api_batch(
    input_dir: Path,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
) -> Iterator[APIResponse]:
    """Yield one saved response per participant, reusing completed matches.

    Participants are processed sequentially with one independent request each.
    The first error stops the batch; preceding responses remain saved. Running
    again resumes through completed matches unless ``rerun`` is requested.
    """
    fingerprint = dataset_fingerprint(input_dir)
    subjects = available_participants(input_dir)
    if not subjects:
        raise ValueError("The dataset contains no participants.")
    for subject_id in subjects:
        image = prepare_participant_image(input_dir, subject_id)
        if image.dataset_id != fingerprint:
            raise ValueError("Dataset changed during the batch; start again.")
        yield run_api_experiment(
            image, config=config, output_dir=output_dir, rerun=rerun
        )
