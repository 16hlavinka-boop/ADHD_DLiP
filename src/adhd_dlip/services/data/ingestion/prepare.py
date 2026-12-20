"""Coordinate download, local conversion and array export."""

import json
import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.artifacts import atomic_directory
from adhd_dlip.services.data.ingestion.arrays import export_arrays
from adhd_dlip.services.data.ingestion.download import (
    DEFAULT_SOURCE,
    DatasetSource,
    download_dataset,
)
from adhd_dlip.services.data.ingestion.matlab import convert_dataset, file_identity

logger = logging.getLogger(__name__)


def _converted(
    directory: Path, source: DatasetSource | None, input_path: Path | None = None
) -> Path:
    """Reuse a complete conversion that matches the selected source or local file."""
    manifest = json.loads((directory / "manifest.json").read_text())
    trials = directory / "trials.parquet"
    if (
        source is not None
        and manifest.get("source_config", DEFAULT_SOURCE.identity) != source.identity
    ):
        raise ValueError("Cached conversion has another source; use a new --data-dir.")
    if input_path is not None and manifest.get("input_file") != file_identity(
        input_path
    ):
        raise ValueError("Cached conversion has another input; use a new --data-dir.")
    if (
        manifest["converted_sessions"] != manifest["source_sessions"]
        or pq.read_metadata(trials).num_rows != manifest["trials"]
    ):
        raise ValueError(f"Incomplete conversion in {directory}.")
    return trials


def _prepared(directory: Path, source: DatasetSource | None = None) -> Path:
    """Check that the filtered signals and trial metadata align."""
    signals = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)
    metadata = pq.read_table(
        directory / "trials.parquet",
        columns=["signal_row", "adhd_label", "on_medication"],
    )
    if (
        source is not None
        and (metadata.schema.metadata or {}).get(
            b"adhd_dlip.source", DEFAULT_SOURCE.key.encode()
        )
        != source.key.encode()
    ):
        raise ValueError("Prepared data has another source; use a new --data-dir.")
    rows = metadata["signal_row"].to_numpy()
    if (
        signals.ndim != 2
        or not np.array_equal(np.sort(rows), np.arange(len(signals)))
        or not all(
            label == 0 or (label == 1 and medication is False)
            for label, medication in zip(
                metadata["adhd_label"].to_pylist(),
                metadata["on_medication"].to_pylist(),
                strict=True,
            )
        )
    ):
        raise ValueError(f"Signals and trial metadata do not align in {directory}.")
    logger.info("Using prepared dataset: %s", directory)
    return directory


def prepare_dataset(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    source: DatasetSource = DEFAULT_SOURCE,
    data_dir: Path = Path("data"),
    on_progress: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Prepare NumPy signals and Parquet metadata, running only missing stages.

    Accept a MATLAB file, trial Parquet, or prepared directory/file. Without
    input, reuse cached output or download the configured source. Downloads,
    local conversion and array export are independent functions. ``on_progress``
    receives the stage ("download", "conversion" or "selection") and its done and
    total bytes, sessions or trials.
    """

    def stage(name: str) -> Callable[[int, int], None] | None:
        return None if on_progress is None else partial(on_progress, name)

    output_dir = output_dir if output_dir is not None else data_dir / "prepared"
    converted_dir = data_dir / "processed"
    remote = input_path is None

    if remote:
        if output_dir.exists():
            return _prepared(output_dir, source)
        if converted_dir.exists():
            input_path = _converted(converted_dir, source)
        else:
            input_path = download_dataset(
                data_dir / "raw", source=source, progress_callback=stage("download")
            )

    assert input_path is not None
    if input_path.is_dir():
        input_path = input_path / "trials.parquet"
    if input_path.name == "X.npy":
        return _prepared(input_path.parent)
    if input_path.suffix.lower() == ".mat":
        if converted_dir.exists():
            input_path = _converted(converted_dir, None, input_path)
        else:
            converted = atomic_directory(
                converted_dir,
                partial(
                    convert_dataset,
                    input_path,
                    source_config=source.identity if remote else None,
                    progress_callback=stage("conversion"),
                ),
            )
            input_path = converted / "trials.parquet"
    if input_path.suffix.lower() != ".parquet":
        raise ValueError("Expected a MATLAB file, trial Parquet, or prepared dataset.")

    if "signal_row" in pq.read_schema(input_path).names:
        if input_path.name != "trials.parquet":
            raise ValueError("Prepared metadata must be named trials.parquet.")
        return _prepared(input_path.parent)
    return atomic_directory(
        output_dir,
        partial(
            export_arrays,
            input_path,
            source_metadata={
                b"adhd_dlip.source": source.key.encode() if remote else b"local"
            },
            progress_callback=stage("selection"),
        ),
    )
