"""Extract hand-engineered pupillometric features."""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch  # type: ignore[import-untyped]
from scipy.stats import kurtosis, linregress, skew  # type: ignore[import-untyped]


def safe_max(values: NDArray[np.float64]) -> float:
    """Return the maximum of available observations."""
    valid = values[np.isfinite(values)]
    return float(np.max(valid)) if valid.size else float("nan")


def safe_min(values: NDArray[np.float64]) -> float:
    """Return the minimum of available observations."""
    valid = values[np.isfinite(values)]
    return float(np.min(valid)) if valid.size else float("nan")


def safe_mean(values: NDArray[np.float64]) -> float:
    """Return the mean of available observations."""
    valid = values[np.isfinite(values)]
    return float(np.mean(valid)) if valid.size else float("nan")


# Helper function for calculating velocity: Feature 10-13
def calculate_velocity(
    trial: NDArray[np.float64],
    time_ms: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate pupil dilation velocity relative to a starting point."""

    velocity = np.full(trial.shape, np.nan, dtype=np.float64)

    # Find the first valid pupil measurement
    valid = np.flatnonzero(np.isfinite(trial))

    if len(valid) < 2:
        return velocity

    start = valid[0]

    # Calculate changes relative to the starting measurement
    delta_pupil = trial - trial[start]
    delta_time = time_ms - time_ms[start]

    # Avoid division by zero
    np.divide(
        delta_pupil,
        delta_time,
        out=velocity,
        where=delta_time > 0,
    )

    return velocity


def extract_distribution_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table quantile, energy, variance, and complexity features."""
    values = trial[np.isfinite(trial)]
    if not values.size:
        return {}

    differences = np.diff(trial)
    complexity = float(np.sqrt(np.sum(differences[np.isfinite(differences)] ** 2)))
    standard_deviation = float(np.std(values))
    features = {
        f"quantile_{quantile:.1f}": float(np.quantile(values, quantile))
        for quantile in (0.1, 0.2, 0.3, 0.9)
    }
    features.update(
        {
            "abs_energy": float(np.sum(values**2)),
            "maximum": float(np.max(values)),
            "minimum": float(np.min(values)),
            "variance": float(np.var(values)),
            "cid_ce": complexity,
            "cid_ce_normalized": (
                complexity / standard_deviation
                if standard_deviation > 0
                else float("nan")
            ),
        }
    )
    return features


def extract_peak_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table peak, threshold-crossing, and maximum-location features."""
    values = trial
    valid = np.isfinite(values)
    if not valid.any():
        return {}

    features: dict[str, float] = {}
    for window in (1, 3, 5, 10, 50):
        peaks = sum(
            valid[i - window : i + window + 1].all()
            and values[i] > np.max(values[i - window : i])
            and values[i] > np.max(values[i + 1 : i + window + 1])
            for i in range(window, len(values) - window)
        )
        features[f"number_peaks_{window}"] = float(peaks)

    features["range_count_-1_1"] = float(
        np.count_nonzero((values >= -1) & (values <= 1))
    )
    for threshold in (-1, 1):
        features[f"number_crossing_{threshold}"] = float(
            np.count_nonzero(np.diff(values < threshold) & valid[:-1] & valid[1:])
        )

    max_indices = np.flatnonzero(values == np.max(values[valid]))
    features["first_location_of_maximum"] = float(max_indices[0] / len(values))
    features["last_location_of_maximum"] = float((max_indices[-1] + 1) / len(values))
    mass = np.abs(values)
    total = float(np.sum(mass))
    cumulative = np.cumsum(mass)
    features["index_mass_quantile_0.4"] = (
        float((np.searchsorted(cumulative / total, 0.4) + 1) / len(values))
        if valid.all() and total > 0
        else float("nan")
    )
    return features


def _observed_span(trial: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trim missing edges, preserving internal gaps and the sampling interval."""
    valid = np.flatnonzero(np.isfinite(trial))
    return trial[valid[0] : valid[-1] + 1] if valid.size else trial[:0]


def extract_spectral_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table FFT coefficients, FFT summaries, and Welch density features."""
    values = _observed_span(trial)
    if not values.size:
        return {}

    coefficient_indices = {
        "abs": (
            0,
            1,
            2,
            3,
            4,
            9,
            11,
            13,
            18,
            20,
            25,
            26,
            27,
            28,
            29,
            30,
            33,
            34,
            35,
            41,
            42,
            63,
            64,
            68,
            71,
            72,
            73,
            78,
            79,
            81,
            90,
            92,
            93,
            95,
            96,
            97,
        ),
        "angle": (1, 3, 9, 15, 23, 24, 42, 52, 53, 55, 56, 72, 73, 84, 86, 94),
        "imag": (1, 3, 4, 11, 18, 19, 20, 31, 55, 68),
        "real": (1, 2, 4, 15, 20, 21, 23, 51, 52, 70, 72, 78, 79, 95),
    }
    complete = np.isfinite(values).all()
    fft = (
        np.fft.rfft(values)
        if complete
        else np.full(len(values) // 2 + 1, complex(np.nan, np.nan))
    )
    features: dict[str, float] = {}
    for attribute, indices in coefficient_indices.items():
        for coefficient in indices:
            key = f"fft_{attribute}_{coefficient}"
            if coefficient >= fft.size:
                features[key] = float("nan")
                continue
            value = fft[coefficient]
            if attribute == "abs":
                result = abs(value)
            elif attribute == "angle":
                result = np.angle(value, deg=True)
            elif attribute == "imag":
                result = value.imag
            else:
                result = value.real
            features[key] = float(result)

    magnitude = np.abs(fft)
    frequencies = np.arange(magnitude.size, dtype=np.float64)
    magnitude_sum = float(np.sum(magnitude))
    weights = (
        magnitude / magnitude_sum
        if magnitude_sum > 0
        else np.full(magnitude.shape, np.nan)
    )
    centroid = float(np.sum(frequencies * weights))
    centered = frequencies - centroid
    variance = float(np.sum(centered**2 * weights))
    features["fft_aggregated_centroid"] = centroid
    features["fft_aggregated_variance"] = variance
    # Match tsfresh's minimum spectral variance for stable higher moments.
    features["fft_aggregated_skew"] = (
        float(np.sum(centered**3 * weights) / variance**1.5)
        if variance >= 0.5
        else float("nan")
    )
    features["fft_aggregated_kurtosis"] = (
        float(np.sum(centered**4 * weights) / variance**2)
        if variance >= 0.5
        else float("nan")
    )

    if complete and len(values) > 1:
        _, density = welch(values, nperseg=min(256, len(values)))
    else:
        density = np.array([], dtype=np.float64)
    for coefficient in (2, 5, 8):
        features[f"welch_density_{coefficient}"] = (
            float(density[coefficient]) if coefficient < len(density) else float("nan")
        )
    return features


def extract_chunk_energy_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate the table's selected energy ratios across ten trial segments."""
    values = trial[np.isfinite(trial)]
    if not values.size:
        return {}

    chunks = np.array_split(trial, 10)
    energy = float(np.sum(values**2))
    features: dict[str, float] = {}
    for segment in (3, 5, 7):
        chunk = chunks[segment]
        observed = chunk[np.isfinite(chunk)]
        features[f"energy_ratio_by_chunks_10_{segment}"] = (
            float(np.sum(observed**2) / energy)
            if observed.size and energy > 0
            else float("nan")
        )
    return features


def extract_autoregressive_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table third-order correlation and autoregressive coefficients."""
    values = _observed_span(trial)
    if not values.size:
        return {}

    complete = np.isfinite(values).all()
    features: dict[str, float] = {}
    for lag in (1, 2, 3):
        features[f"c3_{lag}"] = (
            float(np.mean(values[: -2 * lag] * values[lag:-lag] * values[2 * lag :]))
            if complete and len(values) > 2 * lag
            else float("nan")
        )

    order = 10
    coefficients = (1, 4, 7, 8, 10)
    if complete and len(values) > order:
        targets = values[order:]
        lagged = np.column_stack(
            [values[order - lag : len(values) - lag] for lag in range(1, order + 1)]
        )
        design = np.column_stack((np.ones(len(targets)), lagged))
        fitted = np.linalg.lstsq(design, targets, rcond=None)[0]
        for coefficient in coefficients:
            features[f"ar_coefficient_{coefficient}_k_10"] = float(fitted[coefficient])
    else:
        for coefficient in coefficients:
            features[f"ar_coefficient_{coefficient}_k_10"] = float("nan")
    return features


def extract_trend_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table linear-trend and aggregated chunk-trend features."""
    positions = np.flatnonzero(np.isfinite(trial))
    values = trial[positions]
    if not values.size:
        return {}

    features: dict[str, float] = {}
    specifications = (
        ("stderr", 10, "max"),
        ("stderr", 10, "mean"),
        ("stderr", 10, "min"),
        ("stderr", 5, "max"),
        ("stderr", 5, "mean"),
        ("stderr", 5, "min"),
        ("stderr", 5, "var"),
        ("stderr", 50, "max"),
        ("stderr", 50, "mean"),
        ("stderr", 50, "min"),
        ("stderr", 50, "var"),
        ("slope", 50, "var"),
        ("rvalue", 5, "var"),
    )
    for attribute, chunk_len, aggregation in specifications:
        if chunk_len >= len(trial):
            result = float("nan")
        else:
            aggregate = getattr(np, aggregation)
            chunks = []
            for start in range(0, len(trial), chunk_len):
                chunk = trial[start : start + chunk_len]
                observed = chunk[np.isfinite(chunk)]
                chunks.append(aggregate(observed) if observed.size else float("nan"))
            chunk_values = np.asarray(chunks)
            available = np.isfinite(chunk_values)
            if available.sum() >= 2:
                trend = linregress(np.flatnonzero(available), chunk_values[available])
                result = float(getattr(trend, attribute))
            else:
                result = float("nan")
        features[f"agg_linear_trend_{attribute}_{chunk_len}_{aggregation}"] = result

    trend = linregress(positions, values) if len(values) > 1 else None
    features["linear_trend_stderr"] = (
        float(trend.stderr)
        if trend is not None and trend.stderr is not None
        else float("nan")
    )
    return features


def extract_change_quantile_features(trial: NDArray[np.float64]) -> dict[str, float]:
    """Calculate table variances of changes within selected quantile ranges."""
    values = trial
    observed = values[np.isfinite(values)]
    if not observed.size:
        return {}

    specifications = (
        (False, 0.6, 0.2),
        (False, 0.6, 0.4),
        (False, 0.8, 0.0),
        (False, 0.8, 0.2),
        (False, 0.8, 0.4),
        (False, 0.8, 0.6),
        (False, 1.0, 0.0),
        (False, 1.0, 0.2),
        (False, 1.0, 0.4),
        (True, 0.4, 0.2),
        (True, 0.6, 0.2),
        (True, 0.6, 0.4),
        (True, 0.8, 0.0),
        (True, 0.8, 0.2),
        (True, 0.8, 0.4),
        (True, 0.8, 0.6),
        (True, 1.0, 0.0),
        (True, 1.0, 0.2),
        (True, 1.0, 0.4),
        (True, 1.0, 0.6),
        (True, 1.0, 0.8),
    )
    features: dict[str, float] = {}
    differences = np.diff(values)
    for is_absolute, high, low in specifications:
        lower, upper = np.quantile(observed, (low, high))
        inside = (values >= lower) & (values <= upper)
        changes = differences[inside[:-1] & inside[1:]]
        if is_absolute:
            changes = np.abs(changes)
        key = f"change_quantiles_var_abs_{is_absolute}_qh_{high}_ql_{low}"
        features[key] = float(np.var(changes)) if changes.size else 0.0
    return features


def extract_basic_features(
    trial: NDArray[np.float64],
    time_ms: NDArray[np.float64],
) -> dict[str, float]:
    """Extract statistical and time-window features from one trial."""

    # Define experimental time windows
    before_probe = time_ms < 5000
    after_probe = (time_ms >= 5000) & (time_ms < 7000)
    late_trial = (time_ms >= 6500) & (time_ms < 8000)
    dilation_window = (time_ms >= 5500) & (time_ms < 7000)

    # Calculate pupil dilation velocity
    velocity = calculate_velocity(trial, time_ms)

    # Separate velocities before and after probe presentation
    velocity_before = velocity[time_ms < 5000]
    velocity_after = velocity[time_ms >= 5000]

    # Calculate accumulated pupil dilation velocity
    accumulated_velocity = np.nancumsum(velocity)

    # Preserve missing observations
    accumulated_velocity[~np.isfinite(velocity)] = np.nan

    # Separate accumulated velocity before and after the probe
    accumulated_before = accumulated_velocity[time_ms < 5000]
    accumulated_after = accumulated_velocity[time_ms >= 5000]

    # Calculate maximum accumulated velocities
    max_accumulated_before = float(safe_max(accumulated_before))
    max_accumulated_after = float(safe_max(accumulated_after))

    def calculate_acceleration(
        velocity: NDArray[np.float64],
        time_ms: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Calculate pupil dilation acceleration relative to initial velocity."""

        acceleration = np.full(velocity.shape, np.nan, dtype=np.float64)

        # Find the first valid velocity measurement
        valid = np.flatnonzero(np.isfinite(velocity))

        if len(valid) < 2:
            return acceleration

        start = valid[0]

        # Calculate changes in velocity and time
        delta_velocity = velocity - velocity[start]
        delta_time = time_ms - time_ms[start]

        # Avoid division by zero
        np.divide(
            delta_velocity,
            delta_time,
            out=acceleration,
            where=delta_time > 0,
        )

        return acceleration

    # Calculate pupil dilation acceleration
    acceleration = calculate_acceleration(velocity, time_ms)

    # Select acceleration between 5000 and 7000 ms
    acceleration_window = acceleration[after_probe]

    return {
        # Table: distribution and complexity features (quantiles, energy, CID-CE).
        **extract_distribution_features(trial),
        # Table: local peaks, threshold crossings, and maximum locations.
        **extract_peak_features(trial),
        # Table: FFT coefficients, FFT summaries, and Welch spectral density.
        **extract_spectral_features(trial),
        # Table: energy ratios for selected ten-segment trial chunks.
        **extract_chunk_energy_features(trial),
        # Table: third-order correlation and autoregressive coefficients.
        **extract_autoregressive_features(trial),
        # Table: linear trend and aggregated chunk-trend statistics.
        **extract_trend_features(trial),
        # Table: variance of changes in the selected quantile ranges.
        **extract_change_quantile_features(trial),
        # Custom features from Das and Khanna (2021), Table 1.
        # Features 1-4: time-window statistics
        # 1. Maximum pupil size from 5000 to 7000 ms
        # 2. Maximum pupil size before 5000 ms
        # 3. Minimum pupil size from 6500 to 8000 ms
        # 4. Mean pupil size from 5500 to 7000 ms
        "max_5000_7000": float(safe_max(trial[after_probe])),
        "max_0_5000": float(safe_max(trial[before_probe])),
        "min_6500_8000": float(safe_min(trial[late_trial])),
        "mean_5500_7000": float(safe_mean(trial[dilation_window])),
        # Features 5-9: overall statistical properties
        # 5. Pupil size SD
        # 6. Pupil size kurtosis
        # 7. Pupil size skew
        # 8. Median pupil size
        # 9. Mean pupil size
        "std": float(np.nanstd(trial)),
        "kurtosis": float(kurtosis(trial, nan_policy="omit")),
        "skewness": float(skew(trial, nan_policy="omit")),
        "median": float(np.nanmedian(trial)),
        "mean": float(safe_mean(trial)),
        # Features 10-13: pupil dilation velocity
        # 10. Mean pupil size dilation velocity before PS
        # 11. Mean pupil size dilation velocity after PS
        # 12. Max pupil size dilation velocity (MaxPSDV) before PS
        # 13. MaxPSDV after PS
        "mean_velocity_before": float(safe_mean(velocity_before)),
        "mean_velocity_after": float(safe_mean(velocity_after)),
        "max_velocity_before": float(safe_max(velocity_before)),
        "max_velocity_after": float(safe_max(velocity_after)),
        # Features 14-16: accumulated pupil dilation velocity
        # 14. Max accumulated pupil size dilation velocity (MaxAPSDV) before PS
        # 15. MaxAPSDV after PS
        # 16. MaxAPSDV after PS - MaxAPSDV before PS
        "max_accumulated_velocity_before": max_accumulated_before,
        "max_accumulated_velocity_after": max_accumulated_after,
        "max_accumulated_velocity_difference": (
            max_accumulated_after - max_accumulated_before
        ),
        # Features 17-19: velocity contrasts
        # 17. MaxPSDV after PS - MaxAPSDV before PS
        # 18. Mean velocity after PS - MaxAPSDV before PS
        # 19. MaxPSDV after PS - MaxPSDV before PS
        "max_velocity_accumulated_difference": (
            float(safe_max(velocity_after)) - max_accumulated_before
        ),
        "mean_velocity_accumulated_difference": (
            float(safe_mean(velocity_after)) - max_accumulated_before
        ),
        "max_velocity_difference": (
            float(safe_max(velocity_after)) - float(safe_max(velocity_before))
        ),
        # Features 20-22: pupil dilation acceleration
        # 20. Maximum pupil size acceleration from 5000 to 7000 ms
        # 21. Minimum pupil size acceleration from 5000 to 7000 ms
        # 22. Mean pupil size acceleration from 5000 to 7000 ms
        "max_acceleration_5000_7000": float(safe_max(acceleration_window)),
        "min_acceleration_5000_7000": float(safe_min(acceleration_window)),
        "mean_acceleration_5000_7000": float(safe_mean(acceleration_window)),
    }
