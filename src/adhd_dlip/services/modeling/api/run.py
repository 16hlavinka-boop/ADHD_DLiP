"""Coordinate held-out fold requests with labeled training references."""

import warnings
from collections.abc import Iterator
from pathlib import Path

from adhd_dlip.services.experiments.api import (
    APIResponse,
    find_api_response,
    prepare_api_response_directory,
    save_api_response,
)
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold, prepare_api_folds
from adhd_dlip.services.modeling.api.models.gemini import generate_response


def run_api_experiment(
    fold: APIFold,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
) -> APIResponse:
    """Send one fold's references and assessments, or reuse its completed response.

    Exact ordered images, reference labels and split settings must match. Invalid
    prediction sets and incomplete outputs remain saved but are not cache hits.
    """
    if not rerun:
        saved, errors = find_api_response(fold, config, output_dir, completed_only=True)
        if errors:
            warnings.warn(
                "Skipped unreadable API responses: " + "; ".join(errors), stacklevel=2
            )
        if saved is not None:
            return saved
    prepare_api_response_directory(fold, config, output_dir)
    response = generate_response(fold, config)
    return save_api_response(fold, config, response, output_dir)


def run_api_batch(
    input_dir: Path,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
) -> Iterator[APIResponse]:
    """Yield one saved response per outer fold; resume through completed matches.

    Each request includes balanced labeled training references and the entire
    held-out fold. The first error stops the batch; preceding responses remain
    saved. No prompts or reference-selection settings are tuned on test data.
    """
    for fold in prepare_api_folds(input_dir, config=config):
        yield run_api_experiment(
            fold, config=config, output_dir=output_dir, rerun=rerun
        )
