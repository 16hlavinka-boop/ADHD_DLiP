"""Export pupil traces as a NumPy matrix with matching Parquet metadata."""

import logging
from collections.abc import Callable
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def export_arrays(
    input_path: Path = Path("data/processed/trials.parquet"),
    output_dir: Path = Path("data/prepared"),
    *,
    source_metadata: dict[bytes, bytes] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Write control/off-medication ADHD arrays with matching metadata.

    Preserve precision, timestamps and NaNs. ``signal_row`` maps each metadata
    row to its signal. Include controls and ADHD trials with
    ``on_medication=False``. Optional schema metadata records the selected source.
    ``progress_callback`` receives the checked and total source trials.
    """
    source = pq.ParquetFile(input_path)
    required = {"pupil_z", "subject_id", "adhd_label", "on_medication"}
    if not source.metadata.num_rows or not required <= set(source.schema_arrow.names):
        raise ValueError(
            "Input must contain pupil_z, subject_id, adhd_label, on_medication "
            "and trials."
        )
    if "signal_row" in source.schema_arrow.names:
        raise ValueError("Input already contains a signal_row mapping.")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory; {output_dir} exists.")

    trial_count = sum(
        int(_selected_trial_mask(batch).sum())
        for batch in source.iter_batches(
            columns=["adhd_label", "on_medication"], batch_size=160
        )
    )
    batches = source.iter_batches(batch_size=160)
    first = next(batches)
    first_signals = np.stack(first.column("pupil_z").to_pylist())
    if first_signals.ndim != 2:
        raise ValueError("Each trial must contain one one-dimensional pupil trace.")
    shape = (trial_count, first_signals.shape[1])
    metadata_schema = pa.schema(
        [field for field in source.schema_arrow if field.name != "pupil_z"]
        + [pa.field("signal_row", pa.int64())]
    ).with_metadata(source_metadata)
    output_dir.mkdir(parents=True)
    signals = np.lib.format.open_memmap(
        output_dir / "X.npy",
        mode="w+",
        dtype=first_signals.dtype,
        shape=shape,
    )
    start = checked = 0
    with pq.ParquetWriter(
        output_dir / "trials.parquet", metadata_schema, compression="zstd"
    ) as writer:
        for batch in chain((first,), batches):
            values = np.stack(batch.column("pupil_z").to_pylist())
            if values.ndim != 2 or values.shape[1] != first_signals.shape[1]:
                raise ValueError("All pupil traces must have the same length.")
            selected = _selected_trial_mask(batch)
            if selected.any():
                stop = start + int(selected.sum())
                signals[start:stop] = values[selected]
                metadata = pa.Table.from_batches([batch]).filter(pa.array(selected))
                metadata = metadata.drop_columns(["pupil_z"]).append_column(
                    "signal_row",
                    pa.array(np.arange(start, stop, dtype=np.int64)),
                )
                writer.write_table(metadata)
                start = stop
            checked += batch.num_rows
            if progress_callback is not None:
                progress_callback(checked, source.metadata.num_rows)
    signals.flush()
    del signals
    logger.info(
        "Prepared %d control/off-medication ADHD trials x %d samples in %s",
        trial_count,
        shape[1],
        output_dir,
    )
    return output_dir


def _selected_trial_mask(batch: pa.RecordBatch) -> np.ndarray:
    """Select controls and ADHD trials whose medication state is explicitly off."""
    return np.fromiter(
        (
            bool(label == 0 or (label == 1 and medication is False))
            for label, medication in zip(
                batch.column("adhd_label").to_pylist(),
                batch.column("on_medication").to_pylist(),
                strict=True,
            )
        ),
        dtype=bool,
        count=batch.num_rows,
    )
