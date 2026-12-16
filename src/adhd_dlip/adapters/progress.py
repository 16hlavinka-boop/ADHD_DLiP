"""Progress bookkeeping behind the live views of the dashboard and the notebook."""

import time
from typing import Any

from adhd_dlip.services.experiments.reports import (
    loss_points,
    search_points,
    searched_values,
)
from adhd_dlip.services.modeling.progress import TrainingProgress

LOSS_CAPTION = (
    "Loss per epoch across outer folds; one color per outer fold. "
    "Solid: validation; dotted: training; thicker lines: refits."
)
SEARCH_CAPTION = (
    "Mean inner validation loss per candidate, one line per outer fold "
    "(lower is better); dashed: best so far. Pruned candidates have no score."
)
TABLE_CAPTION = (
    "Scored candidates. ✓ marks each outer fold's selected configuration; "
    "its outer test scores appear after refitting and evaluation."
)


def duration(seconds: float) -> str:
    """Seconds as a short, readable time."""
    minutes = round(seconds / 60)
    if seconds < 60:
        return f"{seconds:.0f} s"
    return (
        f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
    )


class ProgressTracker:
    """Collect one run's progress events into status lines and chart rows."""

    def __init__(self, *, tuned: bool, n_layers: int, fits: int) -> None:
        self.n_layers = n_layers
        self.fits = fits
        self.unit = "Trial" if tuned else "Configuration"
        self.start = time.monotonic()
        self.finished_fits = 0
        self.active_fits: set[int] = set()
        self.completed_trials: dict[int, int] = {}
        self.best: dict[int, float] = {}
        self.fold_share = self.trial_share = 0.0
        self.fold_text = "Preparing run…"
        self.trial_text = "Waiting for parameter evaluation…"
        self.loss_rows: list[dict[str, Any]] = []
        self.search_rows: list[dict[str, Any]] = []
        self.table_rows: list[dict[str, Any]] = []

    def _timing(self) -> str:
        elapsed = time.monotonic() - self.start
        text = f"{duration(elapsed)} elapsed"
        done = self.finished_fits
        if done > 0:
            remaining = elapsed / done * max(self.fits - done, 0)
            text += f" · ~{duration(remaining)} left"
        return text

    def update(self, event: TrainingProgress) -> None:
        """Add one event; events of different outer folds may interleave."""
        self.fits -= event.skipped_fits
        if event.phase in {"inner_fold", "refit", "trial_result", "evaluation"}:
            if event.outer_fold in self.active_fits:
                self.finished_fits += 1
                self.active_fits.remove(event.outer_fold)
            if event.phase in {"inner_fold", "refit"} and not event.skipped_fits:
                self.active_fits.add(event.outer_fold)
        if event.phase == "complete":
            self.fits = self.finished_fits
        self.completed_trials[event.outer_fold] = max(
            self.completed_trials.get(event.outer_fold, 0), event.completed_trials
        )
        self.fold_share = event.completed_folds / event.outer_folds
        self.fold_text = (
            f"Outer folds finished: {event.completed_folds}/{event.outer_folds} · "
            f"Fold {event.outer_fold}: {event.message}"
            + (f" · Epoch {event.epoch}" if event.epoch is not None else "")
            + f" · {self._timing()}"
        )
        finished, total = (
            sum(self.completed_trials.values()),
            event.trials * event.outer_folds,
        )
        self.trial_share = finished / total
        self.trial_text = (
            f"{self.unit}s finished: {finished}/{total} across all outer folds"
        )
        if event.phase == "epoch":
            self._add_epoch(event)
        elif event.phase == "trial_result" and event.trial is not None:
            self._add_candidate(event.trial, event)
        elif event.phase == "refit" and event.trial is not None:
            for row in self._fold_rows(event.outer_fold):
                row["Selected"] = "✓" if row[self.unit] == event.trial else ""
        elif event.phase == "fold" and event.metrics:
            for row in self._fold_rows(event.outer_fold):
                if row["Selected"]:
                    row.update(
                        {f"Outer test {name}": v for name, v in event.metrics.items()}
                    )

    def _fold_rows(self, outer_fold: int) -> list[dict[str, Any]]:
        return [row for row in self.table_rows if row["Outer fold"] == outer_fold]

    def _add_epoch(self, event: TrainingProgress) -> None:
        for row in loss_points(
            event.trial, event.inner_fold, event.epoch, event.metrics, unit=self.unit
        ):
            row["Fit"] = f"Outer fold {event.outer_fold} · {row['Fit']}"
            row["Line"] = f"Outer fold {event.outer_fold}"
            row["Order"] = event.outer_fold
            self.loss_rows.append(row)

    def _add_candidate(self, trial: int, event: TrainingProgress) -> None:
        loss = event.metrics["validation_loss"]
        best = min(loss, self.best.get(event.outer_fold, loss))
        self.best[event.outer_fold] = best
        self.search_rows += search_points(
            event.outer_fold, trial, loss, best, unit=self.unit
        )
        self.table_rows.append(
            {
                "Outer fold": event.outer_fold,
                self.unit: trial,
                **searched_values(event.parameters, self.n_layers),
                "Mean inner validation loss": loss,
                "Selected": "",
            }
        )
