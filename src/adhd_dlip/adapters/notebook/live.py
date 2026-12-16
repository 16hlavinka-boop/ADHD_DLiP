"""Progress shown below a running notebook cell, updated in place."""

import time
from collections.abc import Sequence
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
from IPython.display import HTML, display

from adhd_dlip.adapters.notebook import html
from adhd_dlip.adapters.progress import duration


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


class LiveView(_LiveOutput):
    """A table of all runs."""

    def __init__(self, models: Sequence[str], splits: Sequence[int]) -> None:
        super().__init__()
        self.start = time.monotonic()
        self.columns = {split: f"Split {i}" for i, split in enumerate(splits, start=1)}
        self.table = pd.DataFrame("–", index=models, columns=[*self.columns.values()])
        self.table.index.name = "Model"

    def begin_run(self, model: str, split: int) -> None:
        """Show which run is going on."""
        self.title = f"{model} · {self.columns[split]}"
        self.table.loc[model, self.columns[split]] = "Running…"
        self._show_status()

    def finish_run(self, model: str, split: int, score: float) -> None:
        self.table.loc[model, self.columns[split]] = f"✓ {score:.3f}"
        self._show_status()

    def _show_status(self) -> None:
        finished = int(self.table.apply(lambda c: c.str.startswith("✓")).sum().sum())
        parts = [
            html.table(self.table.reset_index()),
            html.caption(
                f"{finished} of {self.table.size} runs finished · "
                f"{duration(time.monotonic() - self.start)} elapsed. "
                "✓ shows a finished run's mean ROC-AUC."
            ),
            html.heading(self.title),
        ]
        self.show("status", "".join(parts))
