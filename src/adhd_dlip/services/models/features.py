"""Extract hand-engineered pupillometric features."""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew  # type: ignore[import-untyped]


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
        # From Article, Pg 5, Table
        # Features 1Ã¢â‚¬â€œ4: time-window statistics
        # 1. Local maxima during P500-700
        # 2. Local maxima during P1-500
        # 3. Local minima during P6500-8000
        # 4. Mean pupil size during P5500-700
        "max_5000_7000": float(safe_max(trial[after_probe])),
        "max_0_5000": float(safe_max(trial[before_probe])),
        "min_6500_8000": float(safe_min(trial[late_trial])),
        "mean_5500_7000": float(safe_mean(trial[dilation_window])),
        # Features 5Ã¢â‚¬â€œ9: overall statistical properties
        # 5. Pupil size SD
        # 6. Pupil size kurtosis
        # 7. Pupil size skew
        # 8. Median pupil size
        # 9. Median pupil size
        "std": float(np.nanstd(trial)),
        "kurtosis": float(kurtosis(trial, nan_policy="omit")),
        "skewness": float(skew(trial, nan_policy="omit")),
        "median": float(np.nanmedian(trial)),
        "mean": float(safe_mean(trial)),
        # Features 10Ã¢â‚¬â€œ13: pupil dilation velocity
        # 10. Mean pupil size dilation velocity before PS
        # 11. Mean pupil size dilation velocity after PS
        # 12. Max pupil size dilation velocity (MaxPSDV) before PS
        # 13. MaxPSDV after PS
        "mean_velocity_before": float(safe_mean(velocity_before)),
        "mean_velocity_after": float(safe_mean(velocity_after)),
        "max_velocity_before": float(safe_max(velocity_before)),
        "max_velocity_after": float(safe_max(velocity_after)),
        # Features 14Ã¢â‚¬â€œ16: accumulated pupil dilation velocity
        # 14. Max accumulated pupil size dilation velocity (MaxAPSDV) before PS
        # 15. MaxAPSDV after PS
        # 16. MaxAPSDV after PS Ã¢Ë†â€™ MaxAPSDV before PS
        "max_accumulated_velocity_before": max_accumulated_before,
        "max_accumulated_velocity_after": max_accumulated_after,
        "max_accumulated_velocity_difference": (
            max_accumulated_after - max_accumulated_before
        ),
        # Features 17Ã¢â‚¬â€œ19: velocity contrasts
        # 17. MaxPSDV after PS Ã¢Ë†â€™ MaxAPSDV before PS
        # 18. Mean pupil size dilation PS Ã¢Ë†â€™ MaxAPSDV before PS
        # 19. MaxPSDV after PS Ã¢Ë†â€™ MaxASPDV before PS
        "max_velocity_accumulated_difference": (
            float(safe_max(velocity_after)) - max_accumulated_before
        ),
        "mean_velocity_accumulated_difference": (
            float(safe_mean(velocity_after)) - max_accumulated_before
        ),
        "max_velocity_difference": (
            float(safe_max(velocity_after)) - float(safe_max(velocity_before))
        ),
        # Features 20Ã¢â‚¬â€œ22: pupil dilation acceleration
        # 20. Max pupil size acceleration during P5000Ã¢Ë†â€™7000
        # 21. Min pupil size acceleration during P5000Ã¢Ë†â€™7000
        # 22. Mean pupil size acceleration during P5000Ã¢Ë†â€™7000
        "max_acceleration_5000_7000": float(safe_max(acceleration_window)),
        "min_acceleration_5000_7000": float(safe_min(acceleration_window)),
        "mean_acceleration_5000_7000": float(safe_mean(acceleration_window)),
    }
