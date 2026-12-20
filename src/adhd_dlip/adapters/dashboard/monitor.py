"""Live nested-CV progress: accumulating loss charts and a candidate summary."""

import time
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.services.experiments.reports import (
    chart_colors,
    loss_chart,
    loss_points,
    search_chart,
    search_points,
    searched_values,
)
from adhd_dlip.services.modeling.progress import TrainingProgress


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if seconds < 60:
        return f"{seconds:.0f} s"
    return (
        f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
    )


class TrainingMonitor:
    """Render progress events; charts gain lines instead of starting over."""

    def __init__(self, *, tuned: bool, n_layers: int, fits: int) -> None:
        self.tuned = tuned
        self.n_layers = n_layers
        self.fits = fits
        self.finished_fits = 0
        self.active_fits: set[int] = set()
        self.completed_trials: dict[int, int] = {}
        self.last_fit_render = 0.0
        self.start = time.monotonic()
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
        self.colors = chart_colors()

    def clear(self) -> None:
        """Remove the live view, for example after a failed run."""
        self.placeholder.empty()

    def _timing(self) -> str:
        elapsed = time.monotonic() - self.start
        text = f"{_duration(elapsed)} elapsed"
        done = self.finished_fits
        if done > 0:
            remaining = elapsed / done * max(self.fits - done, 0)
            text += f" · ~{_duration(remaining)} left"
        return text

    def __call__(self, event: TrainingProgress) -> None:
        self.fits -= event.skipped_fits
        if event.phase in {"inner_fold", "refit", "trial_result", "evaluation"}:
            if event.outer_fold in self.active_fits:
                self.finished_fits += 1
                self.active_fits.remove(event.outer_fold)
            if event.phase in {"inner_fold", "refit"}:
                self.active_fits.add(event.outer_fold)
        if event.phase == "complete":
            self.fits = self.finished_fits
        self.completed_trials[event.outer_fold] = max(
            self.completed_trials.get(event.outer_fold, 0), event.completed_trials
        )
        self.fold_bar.progress(
            event.completed_folds / event.outer_folds,
            text=(
                f"Outer folds finished: {event.completed_folds}/{event.outer_folds} · "
                f"Fold {event.outer_fold}: {event.message}"
                + (f" · Epoch {event.epoch}" if event.epoch is not None else "")
                + f" · {self._timing()}"
            ),
        )
        self.trial_bar.progress(
            sum(self.completed_trials.values()) / (event.trials * event.outer_folds),
            text=(
                f"{self.unit}s finished: {sum(self.completed_trials.values())}/"
                f"{event.trials * event.outer_folds} across all outer folds"
            ),
        )
        if event.phase == "epoch" and event.epoch is not None:
            self._add_epoch(event)
        elif event.phase == "trial_result" and event.trial is not None:
            loss = event.metrics["validation_loss"]
            best = min(loss, self.best.get(event.outer_fold, loss))
            self.best[event.outer_fold] = best
            self.search_rows += search_points(
                event.outer_fold, event.trial, loss, best, unit=self.unit
            )
            self.rows.append(
                {
                    "Outer fold": event.outer_fold,
                    self.unit: event.trial,
                    **searched_values(event.parameters, self.n_layers),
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
            self._render_fit()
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
        for row in loss_points(
            event.trial, event.inner_fold, event.epoch, event.metrics, unit=self.unit
        ):
            row["Fit"] = f"Outer fold {event.outer_fold} · {row['Fit']}"
            row["Line"] = f"Outer fold {event.outer_fold}"
            row["Order"] = event.outer_fold
            self.fit_rows.append(row)
        # Avoid repeatedly sending the whole chart for simultaneous epoch events.
        if time.monotonic() - self.last_fit_render >= 0.5:
            self._render_fit()

    def _render_fit(self) -> None:
        self.last_fit_render = time.monotonic()
        self.fit_caption.caption(
            "Loss per epoch across outer folds; one color per outer fold. "
            "Solid: validation; dotted: training; thicker lines: refits. "
            "Hover a curve for its trial and inner fold."
        )
        self.fit_chart.vega_lite_chart(
            pd.DataFrame(self.fit_rows), loss_chart(self.colors)
        )

    def _render_search(self) -> None:
        self.search_caption.caption(
            "Mean inner validation loss per candidate, one line per outer fold "
            "(lower is better); dashed: best so far. Pruned candidates have no score."
        )
        self.search_chart.vega_lite_chart(
            pd.DataFrame(self.search_rows), search_chart(self.unit, self.colors)
        )

    def _render_table(self) -> None:
        self.table_caption.caption(
            "Scored candidates. ✓ marks each outer fold's selected configuration; "
            "its outer test scores appear after refitting and evaluation."
        )
        self.table.dataframe(
            pd.DataFrame(self.rows), hide_index=True, key=self._key("table")
        )
