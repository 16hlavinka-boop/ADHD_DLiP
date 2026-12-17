"""Inspect missing pupil data and normalization; plotting is optional."""

from __future__ import annotations

import json
from collections.abc import Mapping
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


def plot_inspections(reports: Mapping[str, InspectionReport]) -> Figure:
    """Compare datasets, such as before and after cleaning, in one Plotly figure.

    The upper row compares their trials and gaps; the lower row compares the groups'
    participants on one shared scale, whose square root keeps small fractions readable.
    """
    import plotly.graph_objects as go
    import plotstyles
    from plotly.subplots import make_subplots

    metrics = {
        "missing_fraction": "Missing fraction",
        "short_gap_fraction": "Short gap fraction",
        "long_gap_fraction": "Long gap fraction",
    }
    ticks = np.array([0, 0.002, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 1])
    upper, lower = 12 // (2 + len(reports)), 12 // len(metrics)
    samples = max(report.summary["samples_per_trial"] for report in reports.values())
    fractions = np.linspace(0, 1, 41)
    lengths = np.geomspace(1, max(samples, 2), 41)
    with plotstyles.using():
        colors = plotstyles.palette(2, tier="strong")
        _, _, lavender, *_, indigo, amber, _, _ = plotstyles.palette()
        shades = (lavender, indigo, amber)
        figure = make_subplots(
            rows=2,
            cols=12,
            specs=[
                [
                    {"colspan": width} if not column % width else None
                    for column in range(12)
                ]
                for width in (upper, lower)
            ],
            subplot_titles=(
                "Missing fraction per trial",
                "Gap lengths",
                *(f"Trial normalization {name.lower()}" for name in reports),
                *metrics.values(),
            ),
            row_heights=[0.37, 0.63],
            horizontal_spacing=0.05,
            vertical_spacing=0.15,
        )
        for index, ((name, report), shade) in enumerate(
            zip(reports.items(), shades, strict=False)
        ):
            trials = report.trials
            for column, values, edges, centers in (
                (
                    1,
                    trials["missing_fraction"],
                    fractions,
                    (fractions[:-1] + fractions[1:]) / 2,
                ),
                (1 + upper, report.gaps, lengths, np.sqrt(lengths[:-1] * lengths[1:])),
            ):
                figure.add_scatter(
                    x=centers,
                    y=np.histogram(values, bins=edges)[0],
                    mode="lines",
                    line={"shape": "hvh", "color": shade, "width": 1.5},
                    fill="tozeroy",
                    fillcolor=plotstyles.rgba(shade, 0.25),
                    name=name,
                    legendgroup=name,
                    showlegend=column == 1,
                    row=1,
                    col=column,
                )
            figure.add_scatter(
                x=trials["mean"],
                y=trials["std"],
                mode="markers",
                marker={"size": 3, "opacity": 0.4, "color": shade},
                name=name,
                legendgroup=name,
                showlegend=False,
                row=1,
                col=1 + (2 + index) * upper,
            )
            figure.update_xaxes(
                title_text="Mean", matches="x3", row=1, col=1 + (2 + index) * upper
            )
            figure.update_yaxes(
                title_text="SD", matches="y3", row=1, col=1 + (2 + index) * upper
            )
        for column, metric in zip(range(1, 13, lower), metrics, strict=True):
            for label, (group, color) in enumerate(
                zip(("Control", "ADHD"), colors, strict=True)
            ):
                values = pd.concat(
                    {
                        name: report.subjects.loc[
                            report.subjects["label"] == label, metric
                        ]
                        for name, report in reports.items()
                    }
                )
                figure.add_trace(
                    go.Box(
                        x=values.index.get_level_values(0),
                        y=np.sqrt(values),
                        text=[
                            f"Participant {subject}: {value:.2%}"
                            for (_, subject), value in values.items()
                        ],
                        hoveron="points",
                        hoverinfo="text",
                        name=group,
                        legendgroup=group,
                        legend="legend2",
                        showlegend=column == 1,
                        offsetgroup=group,
                        boxpoints="all",
                        pointpos=0,
                        jitter=0.5,
                        fillcolor=plotstyles.rgba(color, 0.25),
                        marker={"color": color, "size": 4},
                        line={"color": color, "width": 1.5},
                    ),
                    row=2,
                    col=column,
                )
        figure.update_xaxes(
            title_text="Fraction NaN", tickformat=".0%", dtick=0.25, row=1, col=1
        )
        figure.update_yaxes(title_text="Trials", row=1, col=1)
        figure.update_xaxes(
            title_text="Samples", type="log", dtick=1, row=1, col=1 + upper
        )
        figure.update_yaxes(title_text="Gaps", row=1, col=1 + upper)
        largest = max(
            report.subjects[list(metrics)].max().max() for report in reports.values()
        )
        figure.update_yaxes(
            range=[-0.01, np.sqrt(largest) + 0.015],
            tickvals=np.sqrt(ticks),
            ticktext=[f"{100 * tick:g}%" for tick in ticks],
            row=2,
        )
        figure.update_yaxes(title_text="Participant mean (√ scale)", row=2, col=1)
        plotstyles.finish(figure)
        figure.update_layout(
            height=560,
            autosize=True,
            boxmode="group",
            margin={"l": 55, "r": 140, "t": 25, "b": 25, "autoexpand": False},
            font_size=11,
            legend={"x": 1.01, "y": 1},
            legend2={"x": 1.01, "y": 0.53},
        )
        figure.update_annotations(font_size=12)
        figure.update_xaxes(title_font_size=11, title_standoff=4)
        figure.update_yaxes(title_font_size=11, title_standoff=4)
    return figure
