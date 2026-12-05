"""Coordinate download, local conversion and array export."""

import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from adhd_dlip.services.parsing.arrays import export_arrays
from adhd_dlip.services.parsing.download import (
    DEFAULT_SOURCE,
    DatasetSource,
    download_dataset,
)
from adhd_dlip.services.parsing.matlab import convert_dataset, file_identity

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
    """Check that existing signals and their trial metadata align."""
    if (
        not (directory / "X2.npy").is_file()
        or not (directory / "trials2.parquet").is_file()
    ):
        raise ValueError(
            "Prepared data is missing X2.npy or trials2.parquet; re-export the "
            "processed trials to a new output directory."
        )
    signals = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)
    metadata = pq.read_table(
        directory / "trials.parquet",
        columns=["signal_row", "subject_id", "adhd_label", "on_medication"],
    )
    signals2 = np.load(directory / "X2.npy", mmap_mode="r", allow_pickle=False)
    metadata2 = pq.read_table(
        directory / "trials2.parquet",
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
    rows2 = metadata2["signal_row"].to_numpy()
    if (
        signals.ndim != 2
        or not len(signals)
        or not np.array_equal(np.sort(rows), np.arange(len(signals)))
        or signals2.ndim != 2
        or signals2.shape[1] != signals.shape[1]
        or not np.array_equal(np.sort(rows2), np.arange(len(signals2)))
        or not all(
            label == 0 or (label == 1 and medication is False)
            for label, medication in zip(
                metadata2["adhd_label"].to_pylist(),
                metadata2["on_medication"].to_pylist(),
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
) -> Path:
    """Prepare NumPy signals and Parquet metadata, running only missing stages.

    Accept a MATLAB file, trial Parquet, or prepared directory/file. Without
    input, reuse cached output or download the configured source. Downloads,
    local conversion and array export are independent functions.
    """
    output_dir = output_dir if output_dir is not None else data_dir / "prepared"
    converted_dir = data_dir / "processed"
    remote = input_path is None

    if remote:
        if output_dir.exists():
            return _prepared(output_dir, source)
        if converted_dir.exists():
            input_path = _converted(converted_dir, source)
        else:
            input_path = download_dataset(data_dir / "raw", source=source)

    assert input_path is not None
    if input_path.is_dir():
        input_path = input_path / "trials.parquet"
    if input_path.name == "X.npy":
        return _prepared(input_path.parent)
    if input_path.suffix.lower() == ".mat":
        if converted_dir.exists():
            input_path = _converted(converted_dir, None, input_path)
        else:
            converted = convert_dataset(
                input_path,
                converted_dir,
                source_config=source.identity if remote else None,
            )
            input_path = converted / "trials.parquet"
    if input_path.suffix.lower() != ".parquet":
        raise ValueError("Expected a MATLAB file, trial Parquet, or prepared dataset.")

    if "signal_row" in pq.read_schema(input_path).names:
        if input_path.name != "trials.parquet":
            raise ValueError("Prepared metadata must be named trials.parquet.")
        return _prepared(input_path.parent)
    return export_arrays(
        input_path,
        output_dir,
        source_metadata={
            b"adhd_dlip.source": source.key.encode() if remote else b"local"
        },
    )
