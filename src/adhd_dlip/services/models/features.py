"""Extract hand-engineered pupillometric features."""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew  # type: ignore[import-untyped]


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

    # Convert timestamps to time relative to trial onset
    time_ms = time_ms - time_ms[0]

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
    max_accumulated_before = float(np.nanmax(accumulated_before))
    max_accumulated_after = float(np.nanmax(accumulated_after))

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
        # Features 10–13: pupil dilation velocity
        # 10. Mean pupil size dilation velocity before PS
        # 11. Mean pupil size dilation velocity after PS
        # 12. Max pupil size dilation velocity (MaxPSDV) before PS
        # 13. MaxPSDV after PS
        "mean_velocity_before": float(np.nanmean(velocity_before)),
        "mean_velocity_after": float(np.nanmean(velocity_after)),
        "max_velocity_before": float(np.nanmax(velocity_before)),
        "max_velocity_after": float(np.nanmax(velocity_after)),
        # Features 14–16: accumulated pupil dilation velocity
        # 14. Max accumulated pupil size dilation velocity (MaxAPSDV) before PS
        # 15. MaxAPSDV after PS
        # 16. MaxAPSDV after PS − MaxAPSDV before PS
        "max_accumulated_velocity_before": max_accumulated_before,
        "max_accumulated_velocity_after": max_accumulated_after,
        "max_accumulated_velocity_difference": (
            max_accumulated_after - max_accumulated_before
        ),
        # Features 17–19: velocity contrasts
        # 17. MaxPSDV after PS − MaxAPSDV before PS
        # 18. Mean pupil size dilation PS − MaxAPSDV before PS
        # 19. MaxPSDV after PS − MaxASPDV before PS
        "max_velocity_accumulated_difference": (
            float(np.nanmax(velocity_after)) - max_accumulated_before
        ),
        "mean_velocity_accumulated_difference": (
            float(np.nanmean(velocity_after)) - max_accumulated_before
        ),
        "max_velocity_difference": (
            float(np.nanmax(velocity_after)) - float(np.nanmax(velocity_before))
        ),
        # Features 20–22: pupil dilation acceleration
        # 20. Max pupil size acceleration during P5000−7000
        # 21. Min pupil size acceleration during P5000−7000
        # 22. Mean pupil size acceleration during P5000−7000
        "max_acceleration_5000_7000": float(np.nanmax(acceleration_window)),
        "min_acceleration_5000_7000": float(np.nanmin(acceleration_window)),
        "mean_acceleration_5000_7000": float(np.nanmean(acceleration_window)),
    }
