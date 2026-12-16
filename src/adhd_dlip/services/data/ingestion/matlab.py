"""Convert the Figshare MATLAB dataset into ordinary Parquet tables."""

import json
import logging
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class _MatlabReader:
    """Decode the table and categorical objects in this dataset's MCOS v2 heap.

    Property locations come from MCOS metadata rather than a fixed table stride:
    categorical objects are interleaved with tables in the source file.
    """

    def __init__(self, source: Any) -> None:
        self.source = source
        self.heap = source["#subsystem#/MCOS"][()].ravel()
        blob = source[self.heap[0]][()].tobytes()
        if int(np.frombuffer(blob, "<u4", count=1)[0]) != 2:
            raise ValueError("Unsupported MATLAB object metadata version.")
        offsets = np.frombuffer(blob, "<u4", count=8, offset=8).astype(int)
        self.names = [
            name.decode("ascii") for name in blob[40 : offsets[0]].split(b"\0") if name
        ]
        self.objects = np.frombuffer(blob[offsets[2] : offsets[3]], "<u4").reshape(
            -1, 6
        )
        self.regions = [
            np.frombuffer(blob[offsets[1] : offsets[2]], "<u4"),
            np.frombuffer(blob[offsets[3] : offsets[4]], "<u4"),
        ]
        self.positions = [
            [int(region[0])] if region.size else [] for region in self.regions
        ]

    def _properties(self, node: Any) -> dict[str, Any]:
        header = node[()].ravel()
        if header.size != 6 or int(header[0]) != 0xDD000000:
            raise ValueError("Expected a scalar MATLAB object.")
        object_id = int(header[4])
        record = self.objects[object_id]
        saved = int(record[3])
        region_index, record_id = (0, saved) if saved else (1, int(record[4]))
        region = self.regions[region_index]
        positions = self.positions[region_index]
        while len(positions) <= record_id:
            position = positions[-1]
            end = position + 1 + 3 * int(region[position])
            positions.append(end + end % 2)
        position = positions[record_id]
        triples = region[
            position + 1 : position + 1 + 3 * int(region[position])
        ].reshape(-1, 3)
        properties: dict[str, Any] = {}
        for name, kind, value in triples:
            if kind == 1:
                result = self.source[self.heap[int(value) + 2]]
            elif kind == 0:
                result = int(value)
            else:
                raise ValueError(f"Unsupported MATLAB property kind: {kind}")
            properties[self.names[int(name) - 1]] = result
        return properties

    def value(self, node: Any) -> Any:
        """Read an array in MATLAB row order, including cell and category values."""
        if isinstance(node, int):
            return node
        if node.attrs.get("MATLAB_empty", 0):
            return np.empty((0, 0))
        values = node[()]
        if node.attrs.get("MATLAB_class") == b"char":
            return values.astype("<u2").tobytes().decode("utf-16-le")
        if (
            values.dtype == np.dtype("uint32")
            and values.size == 6
            and int(values.ravel()[0]) == 0xDD000000
        ):
            properties = self._properties(node)
            if not {"categoryNames", "codes"} <= properties.keys():
                raise ValueError("Unsupported MATLAB object in a data column.")
            categories = self.value(properties["categoryNames"]).ravel()
            codes = self.value(properties["codes"])
            decoded = np.empty(codes.shape, dtype=object)
            for index in np.ndindex(codes.shape):
                code = int(codes[index])
                decoded[index] = str(categories[code - 1]) if code else None
            return decoded
        if h5py.check_dtype(ref=values.dtype):
            references = values.T
            decoded = np.empty(references.shape, dtype=object)
            for index in np.ndindex(references.shape):
                decoded[index] = self.value(self.source[references[index]])
            return decoded
        return values.T

    def table(self, node: Any) -> tuple[int, dict[str, Any]]:
        """Read a MATLAB table's columns without loading the other sessions."""
        properties = self._properties(node)
        nrows = int(self.value(properties["nrows"]).item())
        if not nrows:
            return 0, {}
        names = self.value(properties["varnames"]).ravel()
        columns = self.value(properties["data"]).ravel()
        return nrows, dict(zip(map(str, names), columns, strict=True))


def _column(values: Any, nrows: int) -> Any:
    """Represent scalar or multi-valued MATLAB columns as Arrow arrays."""
    if values.shape[0] != nrows:
        raise ValueError("MATLAB column length does not match the table row count.")
    if values.ndim == 1 or values.shape[1] == 1:
        flattened = values.ravel()
        if flattened.dtype == object:
            return pa.array(flattened.tolist(), type=pa.string())
        return pa.array(flattened)
    width = values.shape[1]
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), width)


def _trace_column(traces: list[Any]) -> Any:
    lengths = [trace.size for trace in traces]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    return pa.ListArray.from_arrays(offsets, pa.array(np.concatenate(traces)))


def _table(session: dict[str, Any], nrows: int, columns: dict[str, Any]) -> Any:
    """Build an Arrow table with the same session identifiers on every row."""
    types = {
        "session_id": pa.int64(),
        "subject_id": pa.int64(),
        "group": pa.string(),
        "adhd_label": pa.int8(),
        "on_medication": pa.bool_(),
    }
    return pa.table(
        {
            **{
                key: pa.array([session[key]] * nrows, type=kind)
                for key, kind in types.items()
            },
            **{key: _column(value, nrows) for key, value in columns.items()},
        }
    )


def file_identity(path: Path) -> dict[str, str | int]:
    """Identify a local input for cache reuse without hashing its contents."""
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime": stat.st_mtime_ns,
    }


def convert_dataset(
    input_path: Path,
    output_dir: Path = Path("data/processed"),
    max_sessions: int | None = None,
    *,
    source_config: dict[str, str | int] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Convert a local MATLAB file to a new Parquet directory, session by session.

    Preserve precision, NaNs and sampling. ``max_sessions`` optionally limits
    the conversion. ``source_config`` records the source selected by preparation;
    it is optional and never triggers a network request. ``progress_callback``
    receives the converted and total sessions.
    """
    if max_sessions is not None and max_sessions < 1:
        raise ValueError("max_sessions must be positive.")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory; {output_dir} exists.")
    input_file = file_identity(input_path)

    sessions: list[dict[str, Any]] = []
    trials_writer = None
    wisc_writer = None
    trial_count = raw_count = wisc_count = 0
    with ExitStack() as writers, h5py.File(input_path, "r") as matlab:
        reader = _MatlabReader(matlab)
        records = matlab["Pupil_data"]
        total_sessions = records["Subject"].size
        count = min(max_sessions or total_sessions, total_sessions)
        (output_dir / "raw").mkdir(parents=True)
        for index in range(count):

            def field(name: str, session_index: int = index) -> Any:
                return matlab[records[name][session_index, 0]]

            group = str(reader.value(field("Group")))
            if group not in {"Ctrl", "off-ADHD", "on-ADHD"}:
                raise ValueError(f"Unknown source group: {group}")
            session = {
                "session_id": index + 1,
                "subject_id": int(reader.value(field("Subject")).item()),
                "age_years": float(reader.value(field("Age")).item()),
                "group": group,
                "adhd_label": int(group != "Ctrl"),
                "on_medication": None if group == "Ctrl" else group == "on-ADHD",
            }
            sessions.append(session)
            nrows, columns = reader.table(field("Task_epocs"))
            pupils = columns.pop("Pupil")
            if pupils.shape != (nrows, 2):
                raise ValueError("Expected paired time/pupil arrays for every trial.")
            # The actual version-3 file stores signal first, time second.
            traces = [trace.ravel() for trace in pupils[:, 0]]
            times = [trace.ravel() for trace in pupils[:, 1]]
            if any(t.size != p.size for t, p in zip(times, traces, strict=True)):
                raise ValueError("A trial has mismatched time/pupil lengths.")
            trial_table = (
                _table(session, nrows, columns)
                .append_column("time_ms", _trace_column(times))
                .append_column("pupil_z", _trace_column(traces))
            )
            if trials_writer is None:
                trials_writer = writers.enter_context(
                    pq.ParquetWriter(
                        output_dir / "trials.parquet",
                        trial_table.schema,
                        compression="zstd",
                    )
                )
            trials_writer.write_table(trial_table)
            trial_count += nrows

            nrows, columns = reader.table(field("Task_data"))
            pq.write_table(
                _table(session, nrows, columns),
                output_dir / "raw" / f"session-{index + 1:03d}.parquet",
                compression="zstd",
                row_group_size=100_000,
            )
            raw_count += nrows

            nrows, columns = reader.table(field("Wisc"))
            if nrows:
                wisc_table = _table(session, nrows, columns)
                if wisc_writer is None:
                    wisc_writer = writers.enter_context(
                        pq.ParquetWriter(
                            output_dir / "wisc.parquet",
                            wisc_table.schema,
                            compression="zstd",
                        )
                    )
                wisc_writer.write_table(wisc_table)
                wisc_count += nrows
            logger.info(
                "Converted session %d/%d: subject %d, %s",
                index + 1,
                count,
                session["subject_id"],
                group,
            )
            if progress_callback is not None:
                progress_callback(index + 1, count)

    session_table = pa.Table.from_pylist(sessions)
    pq.write_table(session_table, output_dir / "sessions.parquet", compression="zstd")
    manifest = {
        "input_file": input_file,
        "source_config": source_config,
        "format_version": 1,
        "source_sessions": total_sessions,
        "converted_sessions": len(sessions),
        "subjects": len({s["subject_id"] for s in sessions}),
        "groups": dict(Counter(s["group"] for s in sessions)),
        "trials": trial_count,
        "raw_samples": raw_count,
        "wisc_rows": wisc_count,
        "source_trial_field": "Task_epocs",
        "source_pupil_columns": ["pupil_z", "time_ms"],
        "preprocessing": "None; preserves source values and existing trial processing.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Conversion complete: %s", output_dir)
    return output_dir
