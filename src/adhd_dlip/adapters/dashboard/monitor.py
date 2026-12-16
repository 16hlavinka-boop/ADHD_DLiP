"""Live nested-CV progress: accumulating loss charts and a candidate summary."""

import time

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.adapters.progress import (
    LOSS_CAPTION,
    SEARCH_CAPTION,
    TABLE_CAPTION,
    ProgressTracker,
)
from adhd_dlip.services.experiments.reports import (
    chart_colors,
    loss_chart,
    search_chart,
)
from adhd_dlip.services.modeling.progress import TrainingProgress


class TrainingMonitor:
    """Render progress events; charts gain lines instead of starting over."""

    def __init__(self, *, tuned: bool, n_layers: int, fits: int) -> None:
        self.tracker = ProgressTracker(tuned=tuned, n_layers=n_layers, fits=fits)
        self.last_fit_render = 0.0
        self.placeholder = st.empty()
        with self.placeholder.container():
            self.fold_bar = st.progress(0.0, text=self.tracker.fold_text)
            self.trial_bar = st.progress(0.0, text=self.tracker.trial_text)
            self.fit_caption = st.empty()
            self.fit_chart = st.empty()
            self.search_caption = st.empty()
            self.search_chart = st.empty()
            self.table_caption = st.empty()
            self.table = st.empty()
        self.renders = 0
        self.colors = chart_colors()

    def clear(self) -> None:
        """Remove the live view, for example after a failed run."""
        self.placeholder.empty()

    def __call__(self, event: TrainingProgress) -> None:
        tracker = self.tracker
        tracker.update(event)
        self.fold_bar.progress(tracker.fold_share, text=tracker.fold_text)
        self.trial_bar.progress(tracker.trial_share, text=tracker.trial_text)
        fold_finished = event.phase == "fold" and bool(event.metrics)
        # Avoid repeatedly sending the whole chart for simultaneous epoch events.
        if fold_finished or (
            event.phase == "epoch" and time.monotonic() - self.last_fit_render >= 0.5
        ):
            self._render_fit()
        if event.phase == "trial_result":
            self._render_search()
        if fold_finished or event.phase in {"trial_result", "refit"}:
            self._render_table()

    def _key(self, name: str) -> str:
        self.renders += 1
        return f"monitor-{name}-{self.renders}"

    def _render_fit(self) -> None:
        self.last_fit_render = time.monotonic()
        self.fit_caption.caption(
            f"{LOSS_CAPTION} Hover a curve for its trial and inner fold."
        )
        self.fit_chart.vega_lite_chart(
            pd.DataFrame(self.tracker.loss_rows), loss_chart(self.colors)
        )

    def _render_search(self) -> None:
        self.search_caption.caption(SEARCH_CAPTION)
        self.search_chart.vega_lite_chart(
            pd.DataFrame(self.tracker.search_rows),
            search_chart(self.tracker.unit, self.colors),
        )

    def _render_table(self) -> None:
        self.table_caption.caption(TABLE_CAPTION)
        self.table.dataframe(
            pd.DataFrame(self.tracker.table_rows),
            hide_index=True,
            key=self._key("table"),
        )
