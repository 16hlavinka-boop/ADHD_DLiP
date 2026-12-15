"""Content fingerprints for source data and derived artifacts."""

import hashlib
from pathlib import Path

import pyarrow.parquet as pq

SOURCE_ID_KEY = b"adhd_dlip.source_id"


def read_source_id(metadata_path: Path) -> str | None:
    """Read the prepared-data fingerprint carried by a derived dataset."""
    value = (pq.read_schema(metadata_path).metadata or {}).get(SOURCE_ID_KEY)
    return value.decode() if value else None


def dataset_fingerprint(input_dir: Path) -> str:
    """Hash the actual signal and metadata files, independently of their location."""
    return _fingerprint_files(input_dir, ("X.npy", "trials.parquet"))


def feature_dataset_fingerprint(input_dir: Path) -> str:
    """Hash the saved hand-engineered feature table."""
    return _fingerprint_files(input_dir, ("features.parquet",))


def _fingerprint_files(input_dir: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        with (input_dir / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()
