"""What tuned parameters change, over all splits of a model."""

import math
from collections.abc import Sequence
from statistics import median
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go

from adhd_dlip.services.experiments.records import NestedCVRunResult
from adhd_dlip.services.experiments.reports import parameter_label

_BINS = 4
"""Parts of a continuous range, such as the learning rate, that are compared."""


def parameter_effects(runs: Sequence[NestedCVRunResult]) -> pd.DataFrame:
    """Inner-fold result of every setting tried, against its outer fold's median.

    Positive values are better: a higher ROC-AUC for grids, a lower validation loss for
    networks. Comparing within outer folds removes that some folds are just harder.
    """
    rows = []
    for split, run in enumerate(runs, start=1):
        space = {} if run.grid_search else run.parameters["search_space"]
        for fold in run.folds:
            trials = [
                trial
                for trial in fold.study["trials"]
                if trial.get("state", "COMPLETE") == "COMPLETE"
            ]
            name = "validation_score" if run.grid_search else "validation_loss"
            sign = 1 if run.grid_search else -1
            center = median(trial[name] for trial in trials)
            for trial in trials:
                values = trial["parameters"] if run.grid_search else trial
                for parameter in space or values:
                    order, label = _level(values[parameter], space.get(parameter))
                    rows.append(
                        {
                            "Parameter": parameter,
                            "Order": order,
                            "Value": label,
                            "Better": sign * (trial[name] - center),
                            "Chosen": trial["trial"] == fold.study["best_trial"],
                            "Fold": f"Split {split}, outer fold {fold.outer_fold}",
                        }
                    )
    table = pd.DataFrame(rows)
    varied = table.groupby("Parameter")["Value"].transform("nunique") > 1
    return table[varied].reset_index(drop=True)


def _level(value: Any, specification: dict[str, Any] | None) -> tuple[float, str]:
    """Position and short name of a value; continuous ranges are cut into parts."""
    if specification is not None and specification.get("log"):
        low, high = math.log10(specification["low"]), math.log10(specification["high"])
        share = (math.log10(value) - low) / (high - low)
        part = min(int(share * _BINS), _BINS - 1)
        edges = [10 ** (low + (high - low) * (part + step) / _BINS) for step in (0, 1)]
        return part, f"{_number(edges[0])}<br>–{_number(edges[1])}"
    if isinstance(value, bool):
        return float(not value), "yes" if value else "no"
    if isinstance(value, (int, float)):
        return float(value), _number(value)
    if isinstance(value, (list, tuple)):
        return float(value[0]), f"{value[0]}…"
    return -1.0, str(value).lower()


def _number(value: float) -> str:
    """Short enough for a narrow axis: 0.0001 is 1e-4."""
    if 0 < value < 0.01 or value >= 1000:
        digits, exponent = f"{value:.0e}".split("e")
        return f"{digits}e{int(exponent)}"
    return f"{value:.3g}"


def effects_figure(effects: pd.DataFrame, columns: int = 6) -> go.Figure:
    """One panel per parameter, the one with the largest differences first."""
    import plotstyles
    from plotly.subplots import make_subplots

    typical = effects.groupby(["Parameter", "Value"])["Better"].median()
    influence = typical.groupby("Parameter").agg(lambda values: np.ptp(values))
    names = list(influence.sort_values(ascending=False).index)
    rows = math.ceil(len(names) / columns)
    columns = math.ceil(len(names) / rows)
    levels = [
        effects[effects["Parameter"] == name]
        .drop_duplicates("Value")
        .sort_values(["Order", "Value"])["Value"]
        .tolist()
        for name in names
    ]
    with plotstyles.using():
        _, _, lavender, *_, indigo, _, _, _ = plotstyles.palette()
        figure = make_subplots(
            rows=rows,
            cols=columns,
            shared_yaxes=True,
            subplot_titles=[parameter_label(name) for name in names],
            horizontal_spacing=0.02,
            vertical_spacing=0.24,
            column_widths=[max(3, len(values)) for values in levels]
            if rows == 1
            else None,
        )
        for index, (name, values) in enumerate(zip(names, levels, strict=True)):
            place = {"row": index // columns + 1, "col": index % columns + 1}
            shown = effects[effects["Parameter"] == name]
            chosen = shown[shown["Chosen"]]
            figure.add_trace(
                go.Box(
                    x=shown["Value"],
                    y=shown["Better"],
                    name="All settings tried",
                    legendgroup="tried",
                    showlegend=index == 0,
                    boxpoints=False,
                    fillcolor=plotstyles.rgba(lavender, 0.4),
                    line={"color": lavender, "width": 1.5},
                    hoverinfo="skip",
                ),
                **place,
            )
            figure.add_trace(
                go.Box(
                    x=chosen["Value"],
                    y=chosen["Better"],
                    text=chosen["Fold"],
                    name="Chosen in an outer fold",
                    legendgroup="chosen",
                    showlegend=index == 0,
                    boxpoints="all",
                    pointpos=0,
                    jitter=0.6,
                    fillcolor="rgba(0,0,0,0)",
                    line={"color": "rgba(0,0,0,0)"},
                    marker={"color": indigo, "size": 4},
                    hoveron="points",
                ),
                **place,
            )
            figure.update_xaxes(
                type="category",
                categoryorder="array",
                categoryarray=values,
                tickangle=0,
                tickfont_size=10,
                **place,
            )
        plotstyles.finish(figure)
        low, high = effects["Better"].quantile([0.1, 1])
        figure.update_yaxes(range=[low * 1.1, high * 1.1], zeroline=True)
        figure.update_yaxes(
            title_text="Better than median", title_font_size=11, title_standoff=4, col=1
        )
        figure.update_layout(
            height=70 + 180 * rows,
            autosize=True,
            boxmode="overlay",
            margin={"l": 50, "r": 10, "t": 45, "b": 35, "autoexpand": False},
            font_size=11,
            legend={
                "orientation": "h",
                "x": 1,
                "xanchor": "right",
                "y": 1,
                "yref": "container",
                "yanchor": "top",
            },
        )
        figure.update_annotations(font_size=12)
    return figure
