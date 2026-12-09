"""Extract hand-engineered pupillometric features."""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew  # type: ignore[import-untyped]


def extract_basic_features(
    trial: NDArray[np.float64],
    time_ms: NDArray[np.float64],
) -> dict[str, float]:
    """Extract statistical and time-window features from one trial."""

    # Convert timestamps to time relative to trial onset
    time_ms = time_ms - time_ms[0]

    # Define experimental time windows
    before_probe = time_ms < 5000
    after_probe = (time_ms >= 5000) & (time_ms < 7000)
    late_trial = (time_ms >= 6500) & (time_ms < 8000)
    dilation_window = (time_ms >= 5500) & (time_ms < 7000)

    return {
        # From Article, Pg 5, Table
        # Features 1–4: time-window statistics
        # 1. Local maxima during P500-700
        # 2. Local maxima during P1-500
        # 3. Local minima during P6500-8000
        # 4. Mean pupil size during P5500-700
        "max_5000_7000": float(np.nanmax(trial[after_probe])),
        "max_0_5000": float(np.nanmax(trial[before_probe])),
        "min_6500_8000": float(np.nanmin(trial[late_trial])),
        "mean_5500_7000": float(np.nanmean(trial[dilation_window])),
        # Features 5–9: overall statistical properties
        # 5. Pupil size SD
        # 6. Pupil size kurtosis
        # 7. Pupil size skew
        # 8. Median pupil size
        # 9. Median pupil size
        "std": float(np.nanstd(trial)),
        "kurtosis": float(kurtosis(trial, nan_policy="omit")),
        "skewness": float(skew(trial, nan_policy="omit")),
        "median": float(np.nanmedian(trial)),
        "mean": float(np.nanmean(trial)),
    }
