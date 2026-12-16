"""Live nested-CV progress: accumulating loss charts and a candidate summary."""

from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import plotstyles
import streamlit as st

from adhd_dlip.services.modeling.progress import TrainingProgress

_LOSS = "Binary cross-entropy"


def _cell(value: Any) -> Any:
    """Keep table columns Arrow-friendly: profiles and enums become text."""
    if isinstance(value, (list, tuple)):
        return str(list(value))
    return value if isinstance(value, (bool, int, float)) else str(value)


def _searched_cells(values: dict[str, Any], n_layers: Any) -> dict[str, Any]:
    """Label searched values; CNN profiles show only the layers that are built."""
    cells = {}
    for name, value in values.items():
        if name in {"filters", "kernel_sizes"} and isinstance(value, (list, tuple)):
            value = value[: values.get("n_layers", n_layers)]
        cells[name.replace("_", " ").capitalize()] = _cell(value)
    return cells


class TrainingMonitor:
    """Render progress events; charts gain lines instead of starting over."""

    def __init__(self, *, tuned: bool, n_layers: int) -> None:
        self.tuned = tuned
        self.n_layers = n_layers
        self.unit = "Trial" if tuned else "Configuration"
        self.placeholder = st.empty()
        with self.placeholder.container():
            self.fold_bar = st.progress(0.0, text="Preparing run…")
            self.trial_bar = st.progress(0.0, text="Waiting for parameter evaluation…")
            self.fit_caption = st.empty()
            self.fit_chart = st.empty()
            self.search_caption = st.empty()
            self.search_chart = st.empty()
            self.table_caption = st.empty()
            self.table = st.empty()
        self.fit_rows: list[dict[str, Any]] = []
        self.search_rows: list[dict[str, Any]] = []
        self.best: dict[int, float] = {}
        self.rows: list[dict[str, Any]] = []
        self.renders = 0
        with plotstyles.using():
            self.colors = plotstyles.palette()

    def clear(self) -> None:
        """Remove the live view, for example after a failed run."""
        self.placeholder.empty()

    def __call__(self, event: TrainingProgress) -> None:
        self.fold_bar.progress(
            event.completed_folds / event.outer_folds,
            text=(
                f"Outer fold {event.outer_fold}/{event.outer_folds} · {event.message}"
                + (f" · Epoch {event.epoch}" if event.epoch is not None else "")
            ),
        )
        self.trial_bar.progress(
            event.completed_trials / event.trials,
            text=f"{self.unit}s finished: {event.completed_trials}/{event.trials}",
        )
        if event.phase == "fold" and event.completed_folds < event.outer_fold:
            self.fit_rows.clear()
            self.fit_chart.empty()
            self.fit_caption.empty()
        elif event.phase == "epoch" and event.epoch is not None:
            self._add_epoch(event)
        elif event.phase == "trial_result" and event.trial is not None:
            loss = event.metrics["validation_loss"]
            best = min(loss, self.best.get(event.outer_fold, loss))
            self.best[event.outer_fold] = best
            for series, value in (("candidate", loss), ("best so far", best)):
                self.search_rows.append(
                    {
                        self.unit: event.trial,
                        "Loss": value,
                        "Series": series,
                        "Outer fold": f"Outer fold {event.outer_fold}",
                        "Order": event.outer_fold,
                    }
                )
            self.rows.append(
                {
                    "Outer fold": event.outer_fold,
                    self.unit: event.trial,
                    **_searched_cells(event.parameters, self.n_layers),
                    "Mean inner validation loss": loss,
                    "Selected": "",
                }
            )
            self._render_search()
            self._render_table()
        elif event.phase == "refit" and event.trial is not None:
            for row in self._fold_rows(event.outer_fold):
                row["Selected"] = "✓" if row[self.unit] == event.trial else ""
            self._render_table()
        elif event.phase == "fold" and event.metrics:
            for row in self._fold_rows(event.outer_fold):
                if row["Selected"]:
                    row.update(
                        {f"Outer test {name}": v for name, v in event.metrics.items()}
                    )
            self._render_table()

    def _fold_rows(self, outer_fold: int) -> list[dict[str, Any]]:
        return [row for row in self.rows if row["Outer fold"] == outer_fold]

    def _key(self, name: str) -> str:
        self.renders += 1
        return f"monitor-{name}-{self.renders}"

    def _add_epoch(self, event: TrainingProgress) -> None:
        refit = event.inner_fold is None
        line = "Refit" if refit else f"{self.unit} {event.trial}"
        order = event.trial if self.tuned or refit else event.inner_fold
        if not self.tuned and not refit:
            line = f"Inner fold {event.inner_fold}"
        fit = (
            line
            if refit or not self.tuned
            else f"{line} · inner fold {event.inner_fold}"
        )
        for series, curve in (("val_loss", "validation"), ("loss", "training")):
            if series in event.metrics:
                self.fit_rows.append(
                    {
                        "Epoch": event.epoch,
                        "Loss": event.metrics[series],
                        "Curve": curve,
                        "Line": line,
                        "Order": (order or 0) + (10_000 if refit else 0),
                        "Fit": fit,
                        "Kind": "Refit" if refit else "Inner fit",
                    }
                )
        self.fit_caption.caption(
            f"Outer fold {event.outer_fold} · Loss per epoch for each inner-fold fit "
            "and the refit. Solid: validation; dotted: training. "
            "Lines reset at the next outer fold."
        )
        # A fixed spec lets the frontend append rows instead of redrawing.
        self.fit_chart.vega_lite_chart(
            pd.DataFrame(self.fit_rows),
            {
                "mark": {"type": "line", "point": {"size": 16}},
                "encoding": {
                    "x": {"field": "Epoch", "type": "quantitative"},
                    "y": {
                        "field": "Loss",
                        "type": "quantitative",
                        "title": _LOSS,
                        "scale": {"zero": False},
                    },
                    "color": {
                        "field": "Line",
                        "type": "nominal",
                        "title": None,
                        "sort": {"field": "Order", "op": "min"},
                        "scale": {"range": self.colors},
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
                        "scale": {
                            "domain": ["Inner fit", "Refit"],
                            "range": [1.5, 3.5],
                        },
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
            },
        )

    def _render_search(self) -> None:
        self.search_caption.caption(
            "Mean inner validation loss per candidate, one line per outer fold "
            "(lower is better); dashed: best so far. Pruned candidates have no score."
        )
        self.search_chart.vega_lite_chart(
            pd.DataFrame(self.search_rows),
            {
                "mark": {"type": "line", "point": {"size": 30}},
                "encoding": {
                    "x": {
                        "field": self.unit,
                        "type": "quantitative",
                        "axis": {"tickMinStep": 1, "format": "d"},
                    },
                    "y": {
                        "field": "Loss",
                        "type": "quantitative",
                        "title": _LOSS,
                        "scale": {"zero": False},
                    },
                    "color": {
                        "field": "Outer fold",
                        "type": "nominal",
                        "sort": {"field": "Order", "op": "min"},
                        "scale": {"range": self.colors},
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
                        {"field": self.unit, "type": "quantitative"},
                        {"field": "Series", "type": "nominal"},
                        {"field": "Loss", "type": "quantitative", "format": ".4f"},
                    ],
                },
                "height": 340,
            },
        )

    def _render_table(self) -> None:
        self.table_caption.caption(
            "Scored candidates. ✓ marks each outer fold's selected configuration; "
            "its outer test scores appear after refitting and evaluation."
        )
        self.table.dataframe(
            pd.DataFrame(self.rows), hide_index=True, key=self._key("table")
        )
