"""Shared comparison tables and ROC curves for evaluated runs."""

import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

from adhd_dlip.services.experiments import RunResult


def compare_runs(runs: list[RunResult]) -> tuple[pd.DataFrame, go.Figure]:
    """Compare distinct runs only on identical data, splits, and scoring rules."""
    if len(runs) < 2 or len({run.run_id for run in runs}) != len(runs):
        raise ValueError("Select at least two distinct saved runs.")
    if len({run.comparison_key for run in runs}) != 1:
        raise ValueError("Comparisons require identical data and participant splits.")
    table = pd.DataFrame(
        [
            {
                "Model": run.model,
                "Run": run.run_id,
                "Evaluation unit": run.evaluation_unit,
                "Aggregation": run.aggregation_method or "none",
                "Missingness mask": run.parameters.get("include_missingness_mask"),
                "Epochs": len(run.history.get("loss", [])),
                "Best validation loss": min(run.history["val_loss"])
                if run.history.get("val_loss")
                else None,
                **run.metrics,
            }
            for run in runs
        ]
    )
    figure = go.Figure()
    for run in runs:
        fpr, tpr, _ = roc_curve(run.y_true, run.y_prob)
        figure.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f"{run.model} · {run.run_id}", mode="lines")
        )
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dash"})
    )
    figure.update_layout(
        title="Test ROC curves",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        template="plotly_white",
    )
    return table, figure
