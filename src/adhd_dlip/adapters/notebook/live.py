"""Progress shown below a running notebook cell, updated in place."""

import time
from collections.abc import Sequence
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
from IPython.display import HTML, display

from adhd_dlip.adapters.notebook import html
from adhd_dlip.adapters.progress import (
    LOSS_CAPTION,
    SEARCH_CAPTION,
    TABLE_CAPTION,
    ProgressTracker,
    duration,
)
from adhd_dlip.services.experiments import reports
from adhd_dlip.services.modeling.progress import TrainingProgress


class _LiveOutput:
    """Named parts of the output, each replaced on its own."""

    def __init__(self) -> None:
        self.outputs: dict[str, Any] = {}

    def show(self, part: str, content: str) -> None:
        page = HTML(html.page(content) if content else "")  # type: ignore[no-untyped-call]
        if part in self.outputs:
            self.outputs[part].update(page)
        else:
            self.outputs[part] = display(page, display_id=True)  # type: ignore[no-untyped-call]

    def clear(self) -> None:
        """Leave no trace in the finished report."""
        for part in self.outputs:
            self.show(part, "")


class LoadingView(_LiveOutput):
    """Progress of the data steps that still have to be done."""

    STEPS = {
        "download": ("Downloading the data", "MB"),
        "conversion": ("Converting the recordings", "sessions"),
        "selection": ("Selecting the trials", "trials"),
        "cleaning": ("Cleaning the signals", ""),
        "features": ("Extracting the features", "trials"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.step = ""

    def update(self, step: str, done: int = 0, total: int = 0) -> None:
        now = time.monotonic()
        if step != self.step:
            self.step, self.start, self.first, self.next = step, now, done, 0.0
        if now < self.next and done < total:
            return
        self.next = now + 0.5
        title, unit = self.STEPS[step]
        parts = [f"Step {list(self.STEPS).index(step) + 1}/{len(self.STEPS)}: {title}"]
        if total:
            scale = 1_000_000 if unit == "MB" else 1
            parts.append(f"{done // scale:,} of {total // scale:,} {unit}")
            elapsed = now - self.start
            if elapsed > 3 and self.first < done < total:
                left = elapsed / (done - self.first) * (total - done)
                parts.append(f"{duration(left)} left")
        self.show("status", html.bar(" · ".join(parts), done / total if total else 0))


class LiveView(_LiveOutput):
    """A table of all runs, and the charts of the one that is training."""

    def __init__(self, models: Sequence[str], splits: Sequence[int]) -> None:
        super().__init__()
        self.start = time.monotonic()
        self.columns = {split: f"Split {i}" for i, split in enumerate(splits, start=1)}
        self.table = pd.DataFrame("–", index=models, columns=[*self.columns.values()])
        self.table.index.name = "Model"
        self.problems: dict[str, str] = {}

    def begin_run(self, model: str, split: int) -> None:
        """Start following a run; the previous run's charts disappear."""
        self.title = f"{model} · {self.columns[split]}"
        self.table.loc[model, self.columns[split]] = "Running…"
        self.tracker: ProgressTracker | None = None
        self.bars: list[tuple[str, float]] = []
        self.next_status = self.next_losses = 0.0
        self._show_status()
        for part in ("losses", "search", "candidates"):
            self.show(part, "")

    def finish_run(self, model: str, split: int, score: float) -> None:
        self.table.loc[model, self.columns[split]] = f"✓ {score:.3f}"
        self.problems.pop(self.title, None)
        self._show_status()

    def fail_run(self, model: str, split: int, problem: str) -> None:
        """Note a run that will be tried again after the others."""
        self.table.loc[model, self.columns[split]] = "Stopped"
        self.problems[self.title] = problem
        self._show_status()

    def report(self, message: str, share: float) -> None:
        """Show the progress of a run that does not train anything."""
        self.bars = [(message, share)]
        self._show_status(wait=True)

    def update(self, event: TrainingProgress) -> None:
        """Show one event; a drawing problem must never stop the training."""
        if self.tracker is None:
            return
        try:
            self.tracker.update(event)
            self._draw(event, self.tracker)
        except Exception as error:
            self.tracker = None
            print(f"Live progress stopped, training continues: {error!r}")

    def _draw(self, event: TrainingProgress, tracker: ProgressTracker) -> None:
        fold_finished = event.phase == "fold" and bool(event.metrics)
        self.bars = [
            (tracker.fold_text, tracker.fold_share),
            (tracker.trial_text, tracker.trial_share),
        ]
        self._show_status(wait=not fold_finished)
        started = time.monotonic()
        if tracker.loss_rows and (fold_finished or started >= self.next_losses):
            chart = reports.loss_chart() | {"mark": "line"}
            self.show(
                "losses",
                html.image(chart, tracker.loss_rows) + html.caption(LOSS_CAPTION),
            )
            # The chart takes longer to draw as it fills up, so draw it less often.
            now = time.monotonic()
            self.next_losses = now + max(5, 20 * (now - started))
        if event.phase == "trial_result":
            chart = reports.search_chart(tracker.unit)
            self.show(
                "search",
                html.image(chart, tracker.search_rows) + html.caption(SEARCH_CAPTION),
            )
        if fold_finished or event.phase in {"trial_result", "refit"}:
            newest_first = pd.DataFrame(tracker.table_rows).iloc[::-1]
            self.show(
                "candidates", html.table(newest_first) + html.caption(TABLE_CAPTION)
            )

    def _show_status(self, *, wait: bool = False) -> None:
        """``wait`` limits how often the status is drawn again."""
        now = time.monotonic()
        if wait and now < self.next_status:
            return
        self.next_status = now + 1
        finished = int(self.table.apply(lambda c: c.str.startswith("✓")).sum().sum())
        parts = [
            html.table(self.table.reset_index()),
            html.caption(
                f"{finished} of {self.table.size} runs finished · "
                f"{duration(now - self.start)} elapsed. "
                "✓ shows a finished run's mean ROC-AUC."
            ),
            *(
                html.note(f"{run}: {problem} It is tried again after the other runs.")
                for run, problem in self.problems.items()
            ),
            html.heading(self.title),
            *(html.bar(text, share) for text, share in self.bars),
        ]
        self.show("status", "".join(parts))
