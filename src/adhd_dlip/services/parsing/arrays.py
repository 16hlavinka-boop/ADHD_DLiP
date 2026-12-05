"""Export pupil traces as a NumPy matrix with matching Parquet metadata."""

import logging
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
) -> Path:
    """Write X.npy and matching trial metadata to a new directory, in batches.

    Preserve precision, timestamps and NaNs. ``signal_row`` maps each metadata
    row to its signal. Optional schema metadata records the selected source.
    """
    source = pq.ParquetFile(input_path)
    required = {"pupil_z", "subject_id", "adhd_label"}
    if not source.metadata.num_rows or not required <= set(source.schema_arrow.names):
        raise ValueError(
            "Input must contain pupil_z, subject_id, adhd_label and trials."
        )
    if "signal_row" in source.schema_arrow.names:
        raise ValueError("Input already contains a signal_row mapping.")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory; {output_dir} exists.")

    batches = source.iter_batches(batch_size=160)
    first = next(batches)
    first_signals = np.stack(first.column("pupil_z").to_pylist())
    if first_signals.ndim != 2:
        raise ValueError("Each trial must contain one one-dimensional pupil trace.")
    shape = (source.metadata.num_rows, first_signals.shape[1])
    metadata_schema = pa.schema(
        [field for field in source.schema_arrow if field.name != "pupil_z"]
        + [pa.field("signal_row", pa.int64())]
    ).with_metadata(source_metadata)
    output_dir.mkdir(parents=True)
    signals = np.lib.format.open_memmap(
        output_dir / "X.npy", mode="w+", dtype=first_signals.dtype, shape=shape
    )
    start = 0
    with pq.ParquetWriter(
        output_dir / "trials.parquet", metadata_schema, compression="zstd"
    ) as writer:
        for batch in chain((first,), batches):
            values = np.stack(batch.column("pupil_z").to_pylist())
            if values.ndim != 2 or values.shape[1] != shape[1]:
                raise ValueError("All pupil traces must have the same length.")
            stop = start + batch.num_rows
            signals[start:stop] = values
            metadata = pa.Table.from_batches([batch]).drop_columns(["pupil_z"])
            metadata = metadata.append_column(
                "signal_row", pa.array(np.arange(start, stop, dtype=np.int64))
            )
            writer.write_table(metadata)
            start = stop
    signals.flush()
    del signals
    logger.info("Prepared %d trials x %d samples in %s", *shape, output_dir)
    return output_dir
