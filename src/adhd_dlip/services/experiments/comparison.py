"""Compare outer-fold scores and participant out-of-fold ROC curves."""

from collections.abc import Sequence

import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

from adhd_dlip.services.experiments.evaluation import EvaluationRun
from adhd_dlip.services.experiments.records import NestedCVRunResult

ComparisonRun = NestedCVRunResult | EvaluationRun


def prediction_coverage(run: ComparisonRun) -> float:
    """Fraction of held-out participants with a valid score, including abstentions."""
    scores = [score for fold in run.folds for score in fold.y_prob]
    return sum(score is not None for score in scores) / len(scores)


def compare_runs(runs: Sequence[ComparisonRun]) -> tuple[pd.DataFrame, go.Figure]:
    """Compare runs on the same source data, participants, labels, and scoring.

    Outer folds may differ; ``folds_paired`` tells whether scores are paired.
    """
    if len(runs) < 2 or len({run.run_id for run in runs}) != len(runs):
        raise ValueError("Select at least two distinct saved runs.")
    if len({run.source_key for run in runs}) != 1:
        raise ValueError(
            "Comparisons require the same source data, participants, and labels."
        )
    rows = []
    figure = go.Figure()
    for run in runs:
        rows.append(
            {
                "Model": run.model,
                "Run": run.run_id,
                "Evaluation unit": run.evaluation_unit,
                "Missingness mask": run.parameters.get("include_missingness_mask"),
                "Aggregation": run.parameters.get("feature_aggregation")
                or run.parameters.get("input_representation")
                or (
                    "labeled references"
                    if run.parameters.get("model_family") == "api"
                    else f"{run.parameters.get('pooling', 'unknown')}_pooling"
                ),
                "Outer folds": len(run.folds),
                "Inner folds": run.parameters.get("inner_folds"),
                "Trials per fold": run.parameters.get("n_trials"),
                "Coverage": prediction_coverage(run),
                **{
                    column: value
                    for name, (average, spread) in run.metrics_summary.items()
                    for column, value in ((name, average), (f"{name} SD", spread))
                },
            }
        )
        y_true = [value for fold in run.folds for value in fold.y_true]
        y_prob = [value for fold in run.folds for value in fold.y_prob]
        if any(value is None for value in y_prob):
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        figure.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f"{run.model} · {run.run_id}", mode="lines")
        )
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dash"})
    )
    figure.update_layout(
        title="Out-of-fold ROC curves",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        template="plotly_white",
    )
    return pd.DataFrame(rows), figure


def folds_paired(runs: Sequence[ComparisonRun]) -> bool:
    """True when every run used the same outer participant folds."""
    return len({run.comparison_key for run in runs}) == 1
