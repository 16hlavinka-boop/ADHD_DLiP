"""Tables and chart specifications for nested-CV runs, usable outside Streamlit.

Tables are pandas DataFrames. Charts are Vega-Lite specifications without data:
combine one with its rows using ``with_data`` and display it with any Vega-Lite
renderer, for example ``altair.Chart.from_dict(with_data(spec, rows))`` in a
notebook. The dashboard renders the same tables and specifications.
"""

from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from adhd_dlip.services.experiments.records import NestedCVRunResult

LOSS_TITLE = "Binary cross-entropy"
_LABELS = {
    "n_layers": "Layers",
    "include_missingness_mask": "Missingness mask",
}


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
    if run.parameters.get("model_family") == "baseline":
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
    """Every evaluated CNN or LSTM candidate with its searched values and loss."""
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
    if run.parameters.get("model_family") == "baseline":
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
    fold = next(fold for fold in run.folds if fold.outer_fold == outer_fold)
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


def loss_chart(colors: list[str] | None = None) -> dict[str, Any]:
    """Loss per epoch: one line per fit, one color per trial, dotted training."""
    return {
        "mark": {"type": "line", "point": {"size": 16}},
        "encoding": {
            "x": {"field": "Epoch", "type": "quantitative"},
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
                "scale": {"range": colors or chart_colors()},
            },
            "strokeDash": {
                "field": "Curve",
                "type": "nominal",
                "title": "Loss",
                "legend": {"symbolType": "stroke"},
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
                "legend": {"symbolType": "stroke"},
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


def with_data(spec: dict[str, Any], rows: pd.DataFrame) -> dict[str, Any]:
    """A complete Vega-Lite specification with the rows inlined."""
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        **spec,
        "data": {"values": rows.to_dict("records")},
    }
