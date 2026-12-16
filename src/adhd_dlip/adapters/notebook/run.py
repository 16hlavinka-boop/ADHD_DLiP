"""Load the data of the notebook."""

from pathlib import Path

from adhd_dlip.services.data import clean_dataset, prepare_dataset
from adhd_dlip.services.features import FEATURE_DATA_FILENAME, prepare_feature_dataset


def load_data(data_dir: Path) -> tuple[Path, Path, Path]:
    """Prepared, cleaned, and feature datasets, creating only the missing ones."""
    prepared = prepare_dataset(data_dir=data_dir)
    cleaned, features = data_dir / "cleaned", data_dir / "feature_engineered"
    if not cleaned.exists():
        clean_dataset(prepared, cleaned)
    if not (features / FEATURE_DATA_FILENAME).is_file():
        prepare_feature_dataset(prepared, features)
    return prepared, cleaned, features
