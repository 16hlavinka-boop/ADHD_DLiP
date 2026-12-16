"""Inspect missing pupil data and normalization; plotting is optional."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy import stats  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from plotly.graph_objects import Figure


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
    input_dir: Path = Path("data/prepared"), *, max_gap: float | None = None
) -> InspectionReport:
    """Inspect prepared signals without modifying them or creating plots.

    Follow the metadata's signal_row mapping and read one trace at a time.
    max_gap separates short and long missing runs, measured in current samples.
    By default, use the saved cleaning threshold, or 500 samples for prepared data.
    Subject comparisons exclude fully missing trials from average gap metrics.
    """
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    table = pq.read_table(
        input_dir / "trials.parquet",
        columns=["signal_row", "subject_id", "adhd_label"],
    )
    if max_gap is None:
        settings = json.loads(
            (table.schema.metadata or {}).get(b"adhd_dlip.preprocessing", b"{}")
        )
        max_gap = settings.get("max_gap", 500)
    if not np.isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be finite and non-negative.")
    metadata = table.to_pandas()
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
        "max_gap_samples": max_gap,
        "fully_missing_trials": int(trials["fully_missing"].sum()),
        "missing_fraction": float(trials["missing_fraction"].mean()),
        "zero_fraction": zero_samples / (len(trials) * n_samples),
        "negative_fraction": negative_samples / (len(trials) * n_samples),
        "median_gap_samples": float(np.median(gaps)) if len(gaps) else 0.0,
    }
    return InspectionReport(summary, trials, subjects, pd.DataFrame(comparisons), gaps)


def summary_table(report: InspectionReport) -> dict[str, str]:
    """Headline dataset counts as readable text."""
    counts = report.subjects["label"].value_counts()
    return {
        "Trials": f"{report.summary['trials']:,}",
        "Participants": str(report.summary["subjects"]),
        "Control / ADHD participants": f"{counts.get(0, 0)} / {counts.get(1, 0)}",
        "Samples / trial": f"{report.summary['samples_per_trial']:,}",
        "Fully missing trials": str(report.summary["fully_missing_trials"]),
        "Missing samples": f"{report.summary['missing_fraction']:.1%}",
    }


def plot_inspection(report: InspectionReport) -> tuple[Figure, Figure]:
    """Build two styled Plotly figures for the quality report and group comparison."""
    import plotly.express as px
    import plotly.graph_objects as go
    import plotstyles
    from plotly.subplots import make_subplots

    metrics = {
        "missing_fraction": "Missing fraction",
        "short_gap_fraction": "Short gap fraction",
        "long_gap_fraction": "Long gap fraction",
    }
    with plotstyles.using():
        colors = plotstyles.palette(2, tier="strong")
        titles = ("Missing fraction per trial", "Gap lengths", "Trial normalization")
        quality = make_subplots(rows=1, cols=3, subplot_titles=titles)
        trials = report.trials
        edges = np.geomspace(1, max(report.summary["samples_per_trial"], 2), 50)
        counts, edges = np.histogram(report.gaps, bins=edges)
        nonempty = counts > 0
        quality.add_traces(
            [
                go.Histogram(
                    x=trials["missing_fraction"],
                    nbinsx=50,
                ),
                go.Bar(
                    x=((edges[:-1] + edges[1:]) / 2)[nonempty],
                    y=counts[nonempty],
                    width=np.diff(edges)[nonempty],
                ),
                go.Scatter(
                    x=trials["mean"],
                    y=trials["std"],
                    mode="markers",
                    marker={"size": 4, "opacity": 0.35},
                ),
            ],
            rows=[1, 1, 1],
            cols=[1, 2, 3],
        )
        for column, x_label, y_label in (
            (1, "Fraction NaN", "Trials"),
            (2, "Samples", "Gaps"),
            (3, "Mean", "Standard deviation"),
        ):
            quality.update_xaxes(title_text=x_label, row=1, col=column)
            quality.update_yaxes(title_text=y_label, row=1, col=column)
        quality.update_xaxes(tickformat=".0%", row=1, col=1)
        quality.update_traces(marker_color=colors[0])
        quality.update_layout(title_text="Pupil data quality", showlegend=False)
        if len(report.gaps):
            quality.update_xaxes(type="log", row=1, col=2)
            quality.update_yaxes(type="log", row=1, col=2)
        else:
            quality.add_annotation(
                text="No missing gaps",
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
            )

        subjects = report.subjects.rename(columns=metrics).assign(
            group=report.subjects["label"].map({0: "Control", 1: "ADHD"})
        )
        values = subjects.melt(
            id_vars="group",
            value_vars=list(metrics.values()),
            var_name="metric",
            value_name="fraction",
        )
        groups = px.box(
            values,
            x="group",
            y="fraction",
            color="group",
            facet_col="metric",
            points="all",
            color_discrete_sequence=colors,
            category_orders={
                "group": ["Control", "ADHD"],
                "metric": list(metrics.values()),
            },
        ).update_traces(jitter=0.25)
        for annotation in groups.layout.annotations:
            annotation.text = annotation.text.split("=", 1)[-1]
        if values["fraction"].isna().all():
            groups.add_annotation(
                text="No valid trials",
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
            )
        groups.update_xaxes(title_text=None)
        groups.update_yaxes(
            matches=None, tickformat=".0%", showticklabels=True, title_text=None
        )
        groups.update_layout(title_text="Missingness by group", legend_title_text=None)
        _, height = plotstyles.figsize_px("wide", cols=3)
        for figure in (quality, groups):
            figure.update_layout(height=max(height, 420), autosize=True)
            figure.update_annotations(
                font=figure.layout.template.layout.annotationdefaults.font
            )
            plotstyles.finish(figure)
        return quality, groups
