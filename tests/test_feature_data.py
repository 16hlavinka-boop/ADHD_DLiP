from collections.abc import Callable
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import pytest

from adhd_dlip.services.models import feature_data
from adhd_dlip.services.models.feature_data import (
    FEATURE_DATA_FILENAME,
    load_feature_dataset,
    prepare_feature_dataset,
)


def test_prepare_feature_dataset_saves_and_loads_separate_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_dir = tmp_path / "prepared"
    signal_dir.mkdir()
    output_dir = tmp_path / "feature_engineered"
    expected = pd.DataFrame(
        {
            "subject_id": [1, 2],
            "adhd_label": [0, 1],
            "mean": [0.2, 0.8],
        }
    )
    extracted_from: list[Path] = []
    progress: list[tuple[int, int]] = []

    def extract(
        input_dir: Path,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> pd.DataFrame:
        extracted_from.append(input_dir)
        if progress_callback is not None:
            progress_callback(1, 1)
        return expected

    monkeypatch.setattr(feature_data, "extract_feature_dataset", extract)

    output_path = prepare_feature_dataset(
        signal_dir,
        output_dir,
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert output_path == output_dir / FEATURE_DATA_FILENAME
    assert extracted_from == [signal_dir]
    assert progress == [(1, 1)]
    pd.testing.assert_frame_equal(load_feature_dataset(output_dir), expected)
    assert not (signal_dir / FEATURE_DATA_FILENAME).exists()


def test_load_feature_dataset_explains_how_to_prepare_missing_data(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="adhd-dlip features"):
        load_feature_dataset(tmp_path)
