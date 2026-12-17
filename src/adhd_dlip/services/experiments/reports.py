"""Tables and chart specifications for nested-CV runs, usable outside Streamlit.

Tables are pandas DataFrames. Charts are Vega-Lite specifications without data:
combine one with its rows using ``with_data`` and display it with any Vega-Lite
renderer, for example ``altair.Chart.from_dict(with_data(spec, rows))`` in a
notebook. The dashboard renders the same tables and specifications.
"""

from collections.abc import Mapping, Sequence
from itertools import cycle
from pathlib import Path
from textwrap import wrap
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.metrics import roc_curve

from adhd_dlip.services.experiments.derived import combine_splits
from adhd_dlip.services.experiments.evaluation import (
    EvaluationRun,
    evaluate_predictions,
)
from adhd_dlip.services.experiments.records import NestedCVRunResult

LOSS_TITLE = "Binary cross-entropy"
_LABELS = {
    "n_layers": "Layers",
    "include_missingness_mask": "Missingness mask",
}


def confusion_figure(matrix: list[list[int]]) -> go.Figure:
    """Counts and row percentages; optionally include an unanswered column."""
    import plotstyles

    labels = ["Non-ADHD (0)", "ADHD (1)", "Unanswered"]
    text = [
        [
            f"{count}<br>{count / sum(row):.1%}" if sum(row) else "0<br>—"
            for count in row
        ]
        for row in matrix
    ]
    with plotstyles.using():
        template = pio.templates[pio.templates.default]
        colorscale = plotstyles.ramp(count=9)
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=labels[: len(matrix[0])],
            y=labels[:2],
            text=text,
            texttemplate="%{text}",
            colorscale=colorscale,
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis_title="Predicted group",
        yaxis_title="Actual group",
        width=120 + 95 * len(matrix[0]),
        height=210,
        margin={"l": 105, "r": 15, "t": 10, "b": 50},
        template=template,
        font={"size": 11},
    )
    figure.update_yaxes(autorange="reversed")
    return figure


def pooled_confusion(run: NestedCVRunResult | EvaluationRun) -> list[list[int]]:
    """Actual by predicted groups of all held-out participants of one run."""
    return evaluate_predictions(
        np.asarray([value for fold in run.folds for value in fold.y_true], np.int64),
        np.asarray([p for fold in run.folds for p in fold.y_prob], dtype=np.float64),
        allow_unanswered=True,
    )[1]


def participant_scores(run: NestedCVRunResult | EvaluationRun) -> pd.DataFrame:
    """Every participant's group and mean held-out score, over repeated splits."""
    rows = [
        (subject, "ADHD" if label else "Control", score)
        for fold in run.folds
        for subject, label, score in zip(
            fold.test_subjects, fold.y_true, fold.y_prob, strict=True
        )
    ]
    table = pd.DataFrame(rows, columns=["Participant", "Group", "Score"])
    return table.groupby(["Participant", "Group"], as_index=False)["Score"].mean()


def score_figure(runs: Mapping[str, NestedCVRunResult | EvaluationRun]) -> go.Figure:
    """Distribution of the participants' scores per model: control left, ADHD right."""
    import plotstyles

    with plotstyles.using():
        figure = go.Figure()
        colors = plotstyles.palette(2, tier="strong")
        for name, run in runs.items():
            scores = participant_scores(run)
            for group, side, color in zip(
                ("Control", "ADHD"), ("negative", "positive"), colors, strict=True
            ):
                values = scores.loc[scores["Group"] == group, "Score"]
                figure.add_violin(
                    x=["<br>".join(wrap(name, 15))] * len(values),
                    y=values,
                    name=group,
                    legendgroup=group,
                    showlegend=name == next(iter(runs)),
                    side=side,
                    width=0.95,
                    spanmode="manual",
                    span=[0, 1],
                    points=False,
                    meanline={"visible": True},
                    fillcolor=plotstyles.rgba(color, 0.35),
                    line={"color": color, "width": 1.5},
                    hoverinfo="skip",
                )
        neutral = plotstyles.theme().color.semantic.neutral
        figure.add_hline(y=0.5, line={"dash": "dot", "color": neutral, "width": 1})
        plotstyles.finish(figure)
        figure.update_layout(
            height=270,
            autosize=True,
            violinmode="overlay",
            margin={"l": 45, "r": 100, "t": 10, "b": 45, "autoexpand": False},
            font_size=11,
            legend={"x": 1.01, "y": 1},
        )
        figure.update_yaxes(
            title_text="ADHD score",
            title_font_size=11,
            title_standoff=4,
            range=[-0.02, 1.02],
        )
    return figure


def split_figure(
    runs: Sequence[NestedCVRunResult | EvaluationRun],
    importance: pd.DataFrame | None = None,
) -> go.Figure:
    """One model over its splits: ROC curves, participant scores, and confusion.

    Confusion cells show the mean share of the actual group ± sample SD over splits.
    ``importance`` adds a panel with the drop in ROC-AUC per feature group.
    """
    import plotstyles
    from plotly.subplots import make_subplots

    combined = combine_splits(runs)
    scores = participant_scores(combined)
    counts = np.asarray([pooled_confusion(run) for run in runs], dtype=np.float64)
    shares = counts / counts.sum(axis=2, keepdims=True)
    spread = shares.std(axis=0, ddof=1) if len(runs) > 1 else None
    cells = [
        [
            f"{shares.mean(axis=0)[row, column]:.0%}"
            + ("" if spread is None else f" ± {spread[row, column]:.0%}")
            for column in range(shares.shape[2])
        ]
        for row in range(2)
    ]
    with plotstyles.using():
        colors = plotstyles.palette(2, tier="strong")
        _, _, _, butter, orchid, mint, indigo, amber, wine, blush = plotstyles.palette()
        shades = cycle((amber, orchid, mint, butter, wine, blush))
        splits = {number: next(shades) for number in range(1, len(runs) + 1)}
        titles = ["ROC curve", "Score per participant", "Confusion matrix"]
        panels: list[dict[str, Any] | None] = [{}, {}, {}]
        widths = [1.0, 1.0, 1.0]
        if importance is not None:
            # The empty column leaves room for the names of the feature groups.
            titles.append("Feature importance")
            panels += [None, {}]
            widths += [0.5, 1.5]
        figure = make_subplots(
            rows=1,
            cols=len(panels),
            specs=[panels],
            column_widths=widths,
            subplot_titles=titles,
            horizontal_spacing=0.06,
        )
        for name, run, line in (
            *(
                (f"Split {number}", run, {"color": splits[number], "width": 1.5})
                for number, run in enumerate(runs, 1)
            ),
            ("All splits", combined, {"color": indigo, "width": 2.5}),
        ):
            answered = [
                (label, score)
                for fold in run.folds
                for label, score in zip(fold.y_true, fold.y_prob, strict=True)
                if score is not None
            ]
            fpr, tpr, _ = roc_curve(*zip(*answered, strict=True))
            figure.add_scatter(
                x=fpr, y=tpr, name=name, mode="lines", line=line, row=1, col=1
            )
        neutral = plotstyles.theme().color.semantic.neutral
        chance = {"dash": "dot", "color": neutral, "width": 1}
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=chance, row=1, col=1)
        figure.add_hline(y=0.5, line=chance, row=1, col=2)
        for group, color in zip(("Control", "ADHD"), colors, strict=True):
            members = scores[scores["Group"] == group]
            figure.add_trace(
                go.Box(
                    y=members["Score"],
                    text=[
                        f"Participant {subject}" for subject in members["Participant"]
                    ],
                    name=group,
                    showlegend=False,
                    boxpoints="all",
                    pointpos=0,
                    jitter=0.5,
                    fillcolor=plotstyles.rgba(color, 0.25),
                    marker={"color": color, "size": 5},
                    line={"color": color, "width": 1.5},
                ),
                row=1,
                col=2,
            )
        figure.add_heatmap(
            z=shares.mean(axis=0),
            x=["Control", "ADHD", "Unanswered"][: shares.shape[2]],
            y=["Control", "ADHD"],
            text=cells,
            texttemplate="%{text}",
            colorscale=plotstyles.ramp(count=9),
            zmin=0,
            zmax=1,
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>",
            row=1,
            col=3,
        )
        if importance is not None:
            table = importance.assign(
                Label=importance["Group"]
                + " ("
                + importance["Features"].astype(str)
                + ")"
            )
            means = table.groupby("Label")["Drop"].mean().sort_values()
            figure.add_bar(
                x=means,
                y=means.index,
                orientation="h",
                showlegend=False,
                marker_color=plotstyles.rgba(indigo, 0.35),
                hovertemplate="%{y}<br>All splits: %{x:.3f}<extra></extra>",
                row=1,
                col=5,
            )
            for number, color in splits.items():
                drops = table[table["Split"] == number].groupby("Label")["Drop"].mean()
                figure.add_scatter(
                    x=drops,
                    y=drops.index,
                    mode="markers",
                    showlegend=False,
                    marker={"color": color, "size": 6},
                    hovertemplate=f"Split {number}: %{{x:.3f}}<extra></extra>",
                    row=1,
                    col=5,
                )
        plotstyles.finish(figure)
        figure.update_layout(
            height=240,
            autosize=True,
            legend={
                "x": figure.layout.xaxis.domain[1],
                "y": 0.02,
                "xanchor": "right",
                "yanchor": "bottom",
                "bgcolor": "rgba(255, 255, 255, 0.7)",
                "font_size": 10,
                "title_text": "",
            },
            margin={"l": 45, "r": 10, "t": 25, "b": 35, "autoexpand": False},
            font_size=11,
        )
        figure.update_annotations(font_size=12)
        axis = {"range": [-0.02, 1.02], "title_font_size": 11, "title_standoff": 4}
        figure.update_xaxes(title_text="False positive rate", **axis, row=1, col=1)
        figure.update_yaxes(title_text="True positive rate", **axis, row=1, col=1)
        figure.update_yaxes(title_text="ADHD score", **axis, row=1, col=2)
        title = {"title_font_size": 11, "title_standoff": 4}
        figure.update_xaxes(title_text="Predicted", **title, row=1, col=3)
        figure.update_yaxes(
            title_text="Actual",
            **title,
            autorange="reversed",
            tickangle=-90,
            row=1,
            col=3,
        )
        if importance is not None:
            figure.update_xaxes(
                title_text="Drop in ROC-AUC", **title, showgrid=True, row=1, col=5
            )
            figure.update_yaxes(tickfont_size=10, showgrid=False, row=1, col=5)
    return figure


def parameter_label(name: str) -> str:
    """Readable parameter name for editors, tables, and reports."""
    return _LABELS.get(name, name.replace("_", " ").capitalize())


def format_cell(value: Any) -> Any:
    """Keep table columns Arrow-friendly: profiles and enums become text."""
    if isinstance(value, (list, tuple)):
        return str(list(value))
    return value if isinstance(value, (bool, int, float)) else str(value)


def searched_values(values: dict[str, Any], n_layers: Any) -> dict[str, Any]:
    """Label parameter values; CNN profiles show only the layers that are built."""
    cells = {}
    for name, value in values.items():
        if name in {"filters", "kernel_sizes"} and isinstance(value, (list, tuple)):
            value = value[: values.get("n_layers", n_layers)]
        cells[parameter_label(name)] = format_cell(value)
    return cells


def candidate_unit(run: NestedCVRunResult) -> str:
    """Trials for a search; a single configuration when every value is fixed."""
    return "Trial" if run.parameters["search_space"] else "Configuration"


def fold_table(run: NestedCVRunResult) -> pd.DataFrame:
    """Outer-fold scores with the inner-fold selection summary."""
    if run.grid_search:
        rows = [
            {
                "Outer fold": fold.outer_fold,
                "Test participants": len(fold.test_subjects),
                "Best inner ROC-AUC": fold.study["best_validation_score"],
                **fold.metrics,
            }
            for fold in run.folds
        ]
    else:
        rows = [
            {
                "Outer fold": fold.outer_fold,
                "Test participants": len(fold.test_subjects),
                "Selected epochs": fold.selected_epochs,
                "Inner best epochs": fold.inner_best_epochs,
                "Inner validation loss": fold.study["best_validation_loss"],
                **fold.metrics,
            }
            for fold in run.folds
        ]
    return pd.DataFrame(rows)


def candidate_table(run: NestedCVRunResult) -> pd.DataFrame:
    """Every evaluated candidate with its searched values and inner score."""
    if run.grid_search:
        return pd.DataFrame(
            [
                {"Outer fold": fold.outer_fold, "Candidate": trial["trial"] + 1}
                | {
                    name: format_cell(value)
                    for name, value in trial["parameters"].items()
                }
                | {
                    "Mean inner ROC-AUC": trial["validation_score"],
                    "Selected": "✓"
                    if trial["trial"] == fold.study["best_trial"]
                    else "",
                }
                for fold in run.folds
                for trial in fold.study["trials"]
            ]
        )
    searched = run.parameters["search_space"]
    unit = candidate_unit(run)
    rows = []
    for fold in run.folds:
        for trial in fold.study["trials"]:
            selected = trial["trial"] == fold.study["best_trial"]
            rows.append(
                {
                    "Outer fold": fold.outer_fold,
                    unit: trial["trial"] + 1,
                    "State": trial["state"].capitalize(),
                    **searched_values(
                        {name: trial.get(name) for name in searched},
                        run.parameters["n_layers"],
                    ),
                    "Mean inner validation loss": trial["validation_loss"],
                    "Inner best epochs": format_cell(
                        trial.get("inner_best_epochs", "")
                    ),
                    "Selected": "✓" if selected else "",
                    **{
                        f"Outer test {name}": value if selected else None
                        for name, value in fold.metrics.items()
                    },
                }
            )
    return pd.DataFrame(rows)


def selected_parameter_table(run: NestedCVRunResult) -> pd.DataFrame:
    """Values each outer fold selected: tuned settings, or the baseline grid."""
    if run.grid_search:
        return pd.DataFrame(
            [
                {"Outer fold": fold.outer_fold}
                | {name: format_cell(value) for name, value in fold.parameters.items()}
                for fold in run.folds
            ]
        )
    names = [
        "filters" if name == "base_filters" else name
        for name in run.parameters["search_space"]
    ]
    return pd.DataFrame(
        [
            {"Outer fold": fold.outer_fold}
            | searched_values(
                {name: fold.parameters[name] for name in names},
                fold.parameters["n_layers"],
            )
            | {"Epochs": fold.selected_epochs}
            for fold in run.folds
        ]
    )


_PROTOCOL = {
    "outer_folds",
    "inner_folds",
    "n_trials",
    "search_space",
    "epoch_selection",
    "refits",
    "input_length",
    "input_height",
    "input_channels",
    "random_state",
    "model_family",
    "classifier",
    "feature_aggregation",
    "workers",
    "threads_per_worker",
}


def _search_summary(spec: dict[str, Any]) -> str:
    if spec["type"] == "categorical":
        return "tuned: " + ", ".join(str(format_cell(c)) for c in spec["choices"])
    summary = f"tuned: {spec['low']}–{spec['high']}"
    if spec.get("log"):
        summary += " (log)"
    if spec.get("step") is not None:
        summary += f" step {spec['step']}"
    return summary


def run_settings(run: NestedCVRunResult | EvaluationRun) -> dict[str, str]:
    """Protocol, model values, and runtime of a run, as readable text."""
    parameters = run.parameters
    if isinstance(run, EvaluationRun):
        return {
            "Model": run.model,
            "Input dataset": Path(run.dataset_path).name,
            "Outer folds": str(parameters["outer_folds"]),
            "Random seed": str(parameters["random_state"]),
            "Row-order seed": str(parameters["row_order_seed"]),
            "Outer fold split": run.comparison_key[:8],
            "Prompt": parameters["prompt"],
            "Image encoding": str(parameters["image_encoding"]),
            "Proxy URL": parameters["proxy_url"],
            "API protocol": parameters["api_protocol"],
        }
    settings: dict[str, Any] = {
        "Model": run.model,
        "Input dataset": Path(run.dataset_path).name,
        "Outer folds": parameters["outer_folds"],
        "Inner folds": parameters["inner_folds"],
        "Random seed": parameters.get("random_state"),
        "Outer fold split": run.comparison_key[:8],
        "Candidates per fold": parameters["n_trials"],
        "Aggregation": parameters.get("feature_aggregation")
        or parameters.get("input_representation", "participant trial bag"),
    }
    if "refits" in parameters:
        settings["Refits averaged"] = parameters["refits"]
    if "workers" in parameters:
        settings["Outer-fold workers"] = parameters["workers"]
        settings["TF threads per worker"] = (
            parameters["threads_per_worker"] or "caller settings"
        )
    if "input_height" in parameters:
        settings["Input trial height"] = parameters["input_height"]
    if run.grid_search:
        grid: dict[str, list[Any]] = {}
        for trial in run.folds[0].study["trials"]:
            for name, value in trial["parameters"].items():
                if value not in grid.setdefault(name, []):
                    grid[name].append(value)
        for name, values in grid.items():
            settings[parameter_label(name)] = "grid: " + ", ".join(map(str, values))
        for name in sorted(set(parameters) - _PROTOCOL):
            settings[parameter_label(name)] = format_cell(parameters[name])
    else:
        space = parameters["search_space"]
        # Fixed profiles show the layers built; a tuned depth keeps them whole.
        layers = None if "n_layers" in space else parameters.get("n_layers")
        for name in sorted(set(space) | set(parameters) - _PROTOCOL):
            value = parameters.get(name)
            if name in {"filters", "kernel_sizes"} and isinstance(value, list):
                value = value[:layers]
            settings[parameter_label(name)] = (
                _search_summary(space[name]) if name in space else format_cell(value)
            )
    settings["Code version"] = (run.implementation_id or "—")[:12]
    for package, version in run.versions.items():
        settings[f"Version: {package}"] = version
    return {name: str(value) for name, value in settings.items()}


def differences_table(
    runs: Sequence[NestedCVRunResult | EvaluationRun],
) -> pd.DataFrame:
    """Settings that differ between runs: one row per setting, one column per run."""
    settings = [run_settings(run) for run in runs]
    names = list(dict.fromkeys(name for values in settings for name in values))
    rows = [
        {"Setting": name}
        | {
            f"{run.model} · {run.run_id}": values.get(name, "—")
            for run, values in zip(runs, settings, strict=True)
        }
        for name in names
        if len({values.get(name, "—") for values in settings}) > 1
    ]
    return pd.DataFrame(rows)


def loss_points(
    trial: int | None,
    inner_fold: int | None,
    epoch: int | None,
    metrics: dict[str, float],
    *,
    unit: str,
) -> list[dict[str, Any]]:
    """Long-format loss rows for ``loss_chart``; a refit has no inner fold."""
    refit = inner_fold is None
    if refit:
        line, fit, order = "Refit", "Refit", 10_000
    elif unit == "Trial":
        line = f"{unit} {trial}"
        fit, order = f"{line} · inner fold {inner_fold}", trial or 0
    else:
        line = fit = f"Inner fold {inner_fold}"
        order = inner_fold or 0
    return [
        {
            "Epoch": epoch,
            "Loss": metrics[series],
            "Curve": curve,
            "Line": line,
            "Order": order,
            "Fit": fit,
            "Kind": "Refit" if refit else "Inner fit",
        }
        for series, curve in (("val_loss", "validation"), ("loss", "training"))
        if series in metrics
    ]


def learning_curves(run: NestedCVRunResult, outer_fold: int) -> pd.DataFrame:
    """Saved per-epoch losses of one outer fold's inner fits and refit."""
    folds = {fold.outer_fold: fold for fold in run.folds}
    if outer_fold not in folds:
        raise ValueError(
            f"Outer fold {outer_fold} not in run; choose from {sorted(folds)}."
        )
    fold = folds[outer_fold]
    unit = candidate_unit(run)
    rows = [
        row
        for history in fold.histories
        for epoch, loss in enumerate(history["loss"], start=1)
        for row in loss_points(
            history["trial"],
            history["inner_fold"],
            epoch,
            {"loss": loss}
            | (
                {"val_loss": history["val_loss"][epoch - 1]}
                if epoch <= len(history["val_loss"])
                else {}
            ),
            unit=unit,
        )
    ]
    return pd.DataFrame(rows)


def search_points(
    outer_fold: int, candidate: int, loss: float, best: float, *, unit: str
) -> list[dict[str, Any]]:
    """Rows for ``search_chart``: a candidate's loss and the best so far."""
    return [
        {
            unit: candidate,
            "Loss": value,
            "Series": series,
            "Outer fold": f"Outer fold {outer_fold}",
            "Order": outer_fold,
        }
        for series, value in (("candidate", loss), ("best so far", best))
    ]


def search_progress(run: NestedCVRunResult) -> pd.DataFrame:
    """Mean inner validation loss per scored candidate, for every outer fold."""
    unit = candidate_unit(run)
    rows = []
    for fold in run.folds:
        best = float("inf")
        for trial in fold.study["trials"]:
            if trial["state"] != "COMPLETE":
                continue
            best = min(best, trial["validation_loss"])
            rows += search_points(
                fold.outer_fold,
                trial["trial"] + 1,
                trial["validation_loss"],
                best,
                unit=unit,
            )
    return pd.DataFrame(rows)


def chart_colors() -> list[str]:
    """The project palette, shared by every chart."""
    import plotstyles

    with plotstyles.using():
        return list(plotstyles.palette())


def trained_color() -> str:
    """A pale fill for the parts of a network that are trained."""
    import plotstyles

    with plotstyles.using():
        return str(plotstyles.tint("lavender"))


def _ink() -> str:
    """The project's secondary text color."""
    import plotstyles

    with plotstyles.using():
        return str(plotstyles.theme().color.ink_subtle)


def _vega_style() -> dict[str, Any]:
    """The project's fonts, inks, and grid as a Vega-Lite configuration."""
    import plotstyles

    with plotstyles.using():
        theme = plotstyles.theme()
    inks = theme.color
    text = {
        "labelColor": inks.ink_muted,
        "titleColor": inks.ink,
        "titleFontWeight": "normal",
    }
    return {
        "font": ", ".join([*theme.typography.family, "sans-serif"]),
        "background": inks.background,
        "view": {"stroke": None},
        "axis": text
        | {"gridColor": inks.rule, "domainColor": inks.rule, "tickColor": inks.rule},
        "legend": text,
    }


def loss_chart(colors: list[str] | None = None) -> dict[str, Any]:
    """Loss per epoch: one line per fit, one color per trial, dotted training."""
    return {
        # Make room for the legend again whenever the number of trials changes.
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "mark": {"type": "line", "point": {"size": 16}},
        "encoding": {
            "x": {
                "field": "Epoch",
                "type": "quantitative",
                "axis": {"tickMinStep": 1, "format": "d"},
            },
            "y": {
                "field": "Loss",
                "type": "quantitative",
                "title": LOSS_TITLE,
                "scale": {"zero": False},
            },
            "color": {
                "field": "Line",
                "type": "nominal",
                "title": None,
                "sort": {"field": "Order", "op": "min"},
                # List every trial: the default legend stops after 30 entries.
                "legend": {"orient": "bottom", "columns": 10, "symbolLimit": 0},
                "scale": {"range": colors or chart_colors()},
            },
            "strokeDash": {
                "field": "Curve",
                "type": "nominal",
                "title": "Loss",
                "legend": {
                    "symbolType": "stroke",
                    "symbolStrokeColor": _ink(),
                    "symbolSize": 400,
                    "symbolStrokeWidth": 2,
                    "symbolFillColor": "transparent",
                },
                "scale": {
                    "domain": ["validation", "training"],
                    "range": [[1, 0], [2, 3]],
                },
            },
            "strokeWidth": {
                "field": "Kind",
                "type": "nominal",
                "scale": {"domain": ["Inner fit", "Refit"], "range": [1.5, 3.5]},
                "legend": None,
            },
            "detail": {"field": "Fit", "type": "nominal"},
            "tooltip": [
                {"field": "Fit", "type": "nominal"},
                {"field": "Curve", "type": "nominal"},
                {"field": "Epoch", "type": "quantitative"},
                {"field": "Loss", "type": "quantitative", "format": ".4f"},
            ],
        },
        "height": 380,
    }


def search_chart(unit: str, colors: list[str] | None = None) -> dict[str, Any]:
    """Candidate loss per outer fold, with a dashed best-so-far line."""
    return {
        "mark": {"type": "line", "point": {"size": 30}},
        "encoding": {
            "x": {
                "field": unit,
                "type": "quantitative",
                "axis": {"tickMinStep": 1, "format": "d"},
            },
            "y": {
                "field": "Loss",
                "type": "quantitative",
                "title": LOSS_TITLE,
                "scale": {"zero": False},
            },
            "color": {
                "field": "Outer fold",
                "type": "nominal",
                "sort": {"field": "Order", "op": "min"},
                "scale": {"range": colors or chart_colors()},
            },
            "strokeDash": {
                "field": "Series",
                "type": "nominal",
                "title": None,
                "legend": {
                    "symbolType": "stroke",
                    "symbolStrokeColor": _ink(),
                    "symbolSize": 400,
                    "symbolStrokeWidth": 2,
                    "symbolFillColor": "transparent",
                },
                "scale": {
                    "domain": ["candidate", "best so far"],
                    "range": [[1, 0], [4, 3]],
                },
            },
            "tooltip": [
                {"field": "Outer fold", "type": "nominal"},
                {"field": unit, "type": "quantitative"},
                {"field": "Series", "type": "nominal"},
                {"field": "Loss", "type": "quantitative", "format": ".4f"},
            ],
        },
        "height": 340,
    }


def metric_ranking(
    runs: Sequence[NestedCVRunResult | EvaluationRun], metric: str
) -> pd.DataFrame:
    """Runs ranked by a metric's outer-fold mean, with its sample SD."""
    rows = []
    for run in runs:
        mean, spread = run.metrics_summary[metric]
        rows.append(
            {
                "Run": f"{run.model} · {run.run_id}",
                "Mean": mean,
                "SD": spread,
                "Low": mean - spread,
                "High": mean + spread,
                "Outer folds": len(run.folds),
            }
        )
    table = (
        pd.DataFrame(rows).dropna(subset=["Mean"]).sort_values("Mean", ascending=False)
    )
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table.reset_index(drop=True)


def ranking_chart(
    metric: str, colors: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Mean ± 1 SD per run as a dot with an error bar, best first.

    ``colors`` gives every run its own color, for example as in another chart.
    """
    color: dict[str, Any] = (
        {
            "field": "Run",
            "type": "nominal",
            "legend": None,
            "scale": {"domain": list(colors), "range": list(colors.values())},
        }
        if colors
        else {"value": chart_colors()[0]}
    )
    y = {
        "field": "Run",
        "type": "nominal",
        "title": None,
        "sort": {"field": "Mean", "order": "descending"},
    }
    tooltip = [
        {"field": "Rank", "type": "quantitative"},
        {"field": "Run", "type": "nominal"},
        {"field": "Mean", "type": "quantitative", "format": ".3f"},
        {"field": "SD", "type": "quantitative", "format": ".3f"},
        {"field": "Outer folds", "type": "quantitative"},
    ]
    return {
        "layer": [
            {
                "mark": {"type": "rule", "strokeWidth": 2},
                "encoding": {
                    "color": color,
                    "y": y,
                    "x": {
                        "field": "Low",
                        "type": "quantitative",
                        "title": f"{metric} · mean ± 1 SD across outer folds",
                        "scale": {"zero": False},
                    },
                    "x2": {"field": "High"},
                    "tooltip": tooltip,
                },
            },
            {
                "mark": {"type": "point", "filled": True, "size": 110, "opacity": 1},
                "encoding": {
                    "color": color,
                    "y": y,
                    "x": {"field": "Mean", "type": "quantitative"},
                    "tooltip": tooltip,
                },
            },
        ],
        "height": {"step": 34},
    }


def with_data(spec: dict[str, Any], rows: pd.DataFrame) -> dict[str, Any]:
    """A complete Vega-Lite specification with the rows inlined."""
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "config": _vega_style(),
        **spec,
        "data": {"values": rows.to_dict("records")},
    }
