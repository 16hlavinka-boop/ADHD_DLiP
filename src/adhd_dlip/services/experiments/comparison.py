"""Shared comparison tables and ROC curves for evaluated runs."""

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

from adhd_dlip.services.experiments.records import (
    NestedCVRunResult,
    RunResult,
    load_nested_cv_runs,
    load_runs,
)


def load_comparison_runs(
    output_dir: Path,
) -> tuple[list[RunResult | NestedCVRunResult], list[str]]:
    """List both protocols without combining their comparison groups."""
    single, single_errors = load_runs(output_dir)
    nested, nested_errors = load_nested_cv_runs(output_dir)
    runs: list[RunResult | NestedCVRunResult] = [*single, *nested]
    return sorted(runs, key=lambda run: run.created_at, reverse=True), [
        *single_errors,
        *nested_errors,
    ]


def compare_runs(
    runs: list[RunResult | NestedCVRunResult],
) -> tuple[pd.DataFrame, go.Figure]:
    """Compare runs on the same source, participant partitions, and protocol."""
    if len(runs) < 2 or len({run.run_id for run in runs}) != len(runs):
        raise ValueError("Select at least two distinct saved runs.")
    if len({isinstance(run, NestedCVRunResult) for run in runs}) != 1:
        raise ValueError("Comparisons require the same validation protocol.")
    if len({run.comparison_key for run in runs}) != 1:
        raise ValueError("Comparisons require the same source and participant splits.")
    rows = []
    figure = go.Figure()
    for run in runs:
        row: dict[str, object] = {
            "Model": run.model,
            "Run": run.run_id,
            "Evaluation unit": run.evaluation_unit,
            "Missingness mask": run.parameters.get("include_missingness_mask"),
        }
        if isinstance(run, NestedCVRunResult):
            row.update(
                {
                    "Validation": "Nested CV",
                    "Aggregation": run.parameters.get("feature_aggregation")
                    or f"{run.parameters.get('pooling', 'unknown')}_pooling",
                    **{
                        name: average
                        for name, (average, _) in run.metrics_summary.items()
                    },
                    **{
                        f"{name} SD": spread
                        for name, (_, spread) in run.metrics_summary.items()
                    },
                }
            )
            folds = sorted(run.folds, key=lambda fold: fold.outer_fold)
            y_true = [value for fold in folds for value in fold.y_true]
            y_prob = [value for fold in folds for value in fold.y_prob]
        else:
            row.update(
                {
                    "Validation": "Single split",
                    "Aggregation": run.aggregation_method or "none",
                    "Epochs": len(run.history.get("loss", [])),
                    "Best validation loss": min(run.history["val_loss"])
                    if run.history.get("val_loss")
                    else None,
                    **run.metrics,
                }
            )
            y_true, y_prob = run.y_true, run.y_prob
        rows.append(row)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        figure.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f"{run.model} · {run.run_id}", mode="lines")
        )
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dash"})
    )
    figure.update_layout(
        title="Out-of-fold ROC curves"
        if isinstance(runs[0], NestedCVRunResult)
        else "Test ROC curves",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        template="plotly_white",
    )
    return pd.DataFrame(rows), figure
