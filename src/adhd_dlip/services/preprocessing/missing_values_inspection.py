"""Inspect missing pupil data and normalization; plotting is optional."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy import stats  # type: ignore[import-untyped]


@dataclass(frozen=True)
class InspectionReport:
    """Summary counts, trial/subject statistics, comparisons and gap lengths."""

    summary: dict[str, int | float]
    trials: pd.DataFrame
    subjects: pd.DataFrame
    comparisons: pd.DataFrame
    gaps: NDArray[np.int64]


def _gap_lengths(missing: NDArray[np.bool_]) -> NDArray[np.int64]:
    edges = np.diff(np.r_[False, missing, False].astype(np.int8))
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).astype(np.int64)


def inspect_dataset(
    input_dir: Path = Path("data/prepared"), *, max_gap: int = 500
) -> InspectionReport:
    """Inspect prepared signals without modifying them or creating plots.

    Follow the metadata's signal_row mapping and read one trace at a time.
    max_gap separates short and long missing runs, measured in samples.
    Subject comparisons exclude fully missing trials from average gap metrics.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative.")
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    metadata = pq.read_table(
        input_dir / "trials.parquet",
        columns=["signal_row", "subject_id", "adhd_label"],
    ).to_pandas()
    if signals.ndim != 2 or not signals.shape[1] or metadata.empty:
        raise ValueError("Inspection requires non-empty 2D signals and trial metadata.")
    if signals.dtype.kind not in "fiu" or metadata.isna().any().any():
        raise ValueError(
            "Signals must be numeric and trial identifiers cannot be null."
        )
    rows = metadata["signal_row"].to_numpy()
    if (
        rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= len(signals)
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("signal_row must uniquely identify existing signal rows.")
    if not metadata["adhd_label"].isin([0, 1]).all():
        raise ValueError("ADHD labels must be 0 (control) or 1 (ADHD).")
    if (metadata.groupby("subject_id")["adhd_label"].nunique() != 1).any():
        raise ValueError("Each subject must have one ADHD label.")

    records = []
    all_gaps = []
    zero_samples = negative_samples = 0
    n_samples = signals.shape[1]
    for row in rows:
        trace = signals[row]
        if np.isinf(trace).any():
            raise ValueError("Signals contain infinite values.")
        missing = np.isnan(trace)
        gaps = _gap_lengths(missing)
        valid = trace[~missing]
        all_gaps.append(gaps)
        zero_samples += int(np.count_nonzero(trace == 0))
        negative_samples += int(np.count_nonzero(trace < 0))
        records.append(
            {
                "missing_fraction": float(missing.mean()),
                "fully_missing": not len(valid),
                "short_gap_fraction": float(gaps[gaps <= max_gap].sum() / n_samples),
                "long_gap_fraction": float(gaps[gaps > max_gap].sum() / n_samples),
                "gaps_per_trial": len(gaps),
                "mean": float(valid.mean()) if len(valid) else np.nan,
                "std": float(valid.std()) if len(valid) else np.nan,
            }
        )
    trials = pd.concat([metadata, pd.DataFrame(records)], axis=1)
    metrics = [
        "missing_fraction",
        "short_gap_fraction",
        "long_gap_fraction",
        "gaps_per_trial",
    ]
    subjects = trials.groupby("subject_id").agg(
        label=("adhd_label", "first"),
        n_trials=("signal_row", "size"),
        fully_missing_fraction=("fully_missing", "mean"),
    )
    subjects = subjects.join(
        trials.loc[~trials["fully_missing"]].groupby("subject_id")[metrics].mean()
    )
    comparisons = []
    for metric in [*metrics, "fully_missing_fraction"]:
        adhd = subjects.loc[subjects["label"] == 1, metric].dropna()
        control = subjects.loc[subjects["label"] == 0, metric].dropna()
        u, p = (
            stats.mannwhitneyu(adhd, control)
            if len(adhd) and len(control)
            else (np.nan, np.nan)
        )
        comparisons.append(
            {
                "metric": metric,
                "adhd_median": adhd.median() if len(adhd) else np.nan,
                "control_median": control.median() if len(control) else np.nan,
                "p_value": p,
                "auc": (
                    u / (len(adhd) * len(control))
                    if len(adhd) and len(control)
                    else np.nan
                ),
            }
        )
    gaps = np.concatenate(all_gaps)
    summary = {
        "trials": len(trials),
        "subjects": len(subjects),
        "samples_per_trial": n_samples,
        "fully_missing_trials": int(trials["fully_missing"].sum()),
        "missing_fraction": float(trials["missing_fraction"].mean()),
        "zero_fraction": zero_samples / (len(trials) * n_samples),
        "negative_fraction": negative_samples / (len(trials) * n_samples),
        "median_gap_samples": float(np.median(gaps)) if len(gaps) else 0.0,
    }
    return InspectionReport(summary, trials, subjects, pd.DataFrame(comparisons), gaps)


def plot_inspection(report: InspectionReport, output_dir: Path) -> tuple[Path, Path]:
    """Save quality and group-comparison plots without opening GUI windows."""
    from matplotlib.figure import Figure

    output_dir.mkdir(parents=True, exist_ok=True)
    quality = Figure(figsize=(15, 4), layout="constrained")
    axes = quality.subplots(1, 3)
    axes[0].hist(report.trials["missing_fraction"], bins=50)
    axes[0].set(
        title="Missing fraction per trial", xlabel="Fraction NaN", ylabel="Trials"
    )
    if len(report.gaps):
        axes[1].hist(
            report.gaps,
            bins=np.geomspace(1, max(report.summary["samples_per_trial"], 2), 50),
        )
        axes[1].set(xscale="log", yscale="log")
    else:
        axes[1].text(
            0.5, 0.5, "No missing gaps", ha="center", transform=axes[1].transAxes
        )
    axes[1].set(title="Gap lengths", xlabel="Samples", ylabel="Gaps")
    axes[2].scatter(report.trials["mean"], report.trials["std"], s=3, alpha=0.3)
    axes[2].set(title="Trial normalization", xlabel="Mean", ylabel="Standard deviation")
    quality_path = output_dir / "quality.png"
    quality.savefig(quality_path)

    groups = Figure(figsize=(13, 4), layout="constrained")
    axes = groups.subplots(1, 3)
    for axis, metric in zip(
        axes,
        ["missing_fraction", "short_gap_fraction", "long_gap_fraction"],
        strict=True,
    ):
        cohorts = [
            report.subjects.loc[report.subjects["label"] == label, metric]
            .dropna()
            .to_numpy()
            for label in (0, 1)
        ]
        if any(len(values) for values in cohorts):
            axis.boxplot(
                cohorts,
                tick_labels=["Control", "ADHD"],
                showfliers=False,
                orientation="vertical",
            )
            for position, values in enumerate(cohorts, start=1):
                axis.scatter(np.full(len(values), position), values, s=12, alpha=0.6)
        else:
            axis.text(
                0.5, 0.5, "No valid trials", ha="center", transform=axis.transAxes
            )
        axis.set(title=metric.replace("_", " "), xlabel="Group")
    groups_path = output_dir / "groups.png"
    groups.savefig(groups_path)
    return quality_path, groups_path
