"""Coordinate held-out fold requests with labeled training references."""

import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

from adhd_dlip.services.data.heatmaps import row_order_seeds
from adhd_dlip.services.experiments.api import (
    APIResponse,
    find_api_response,
    prepare_api_response_directory,
    save_api_response,
)
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold, prepare_api_folds
from adhd_dlip.services.modeling.api.models.uva import generate_response


def run_api_experiment(
    fold: APIFold,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> APIResponse:
    """Send one fold's references and assessments, or reuse its completed response.

    Exact ordered images, reference labels and split settings must match. Invalid
    prediction sets and incomplete outputs remain saved but are not cache hits.
    """

    def report(message: str) -> None:
        if on_status is not None:
            on_status(message)

    if not rerun:
        report("Checking saved responses…")
        saved, errors = find_api_response(fold, config, output_dir, completed_only=True)
        if errors:
            warnings.warn(
                "Skipped unreadable API responses: " + "; ".join(errors), stacklevel=2
            )
        if saved is not None:
            report("Reusing saved response.")
            return saved
    report("Preparing request files…")
    prepare_api_response_directory(fold, config, output_dir)
    report("Waiting for UvA proxy…")
    response = generate_response(fold, config, on_status=report)
    report("Saving response…")
    return save_api_response(fold, config, response, output_dir)


def run_api_batch(
    input_dir: Path,
    *,
    config: APIConfig,
    output_dir: Path = Path("results"),
    rerun: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> Iterator[APIResponse]:
    """Yield one saved response per outer fold; resume through completed matches.

    Each request includes balanced labeled training references and the entire
    held-out fold. The first error stops the batch; preceding responses remain
    saved. No prompts or reference-selection settings are tuned on test data.
    """
    folds = prepare_api_folds(input_dir, config=config)
    for index in range(1, config.outer_folds + 1):

        def report(message: str, *, number: int = index) -> None:
            if on_status is not None:
                on_status(f"Fold {number}/{config.outer_folds}: {message}")

        report("Loading saved fold images…")
        fold = next(folds)
        yield run_api_experiment(
            fold,
            config=config,
            output_dir=output_dir,
            rerun=rerun,
            on_status=report,
        )


def run_api_row_order_check(
    input_dir: Path,
    *,
    config: APIConfig,
    outer_fold: int,
    output_dir: Path = Path("results"),
    rerun: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> Iterator[APIResponse]:
    """Check one held-out fold at three predeclared orders, without selecting one.

    Only the row-order seed changes; references, splits and prompt stay fixed.
    Load all variants before sending anything. Each response uses normal storage
    and caching, and an error leaves earlier responses saved for resuming.
    """
    variants = [
        replace(config, row_order_seed=seed)
        for seed in row_order_seeds(config.row_order_seed)
    ]
    folds = [
        next(prepare_api_folds(input_dir, config=variant, outer_fold=outer_fold))
        for variant in variants
    ]
    if len({fold.assessments[0].dataset_id for fold in folds}) != 1:
        raise ValueError("Dataset changed while loading row-order variants.")
    for variant, fold in zip(variants, folds, strict=True):

        def report(message: str, *, seed: int = variant.row_order_seed) -> None:
            if on_status is not None:
                on_status(f"Row seed {seed}: {message}")

        yield run_api_experiment(
            fold,
            config=variant,
            output_dir=output_dir,
            rerun=rerun,
            on_status=report,
        )
