"""The finished report: the data, each model, and the comparison."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from adhd_dlip.adapters.notebook import html
from adhd_dlip.services.data.inspection import (
    InspectionReport,
    inspect_dataset,
    summary_table,
)
from adhd_dlip.services.experiments import NestedCVRunResult, reports
from adhd_dlip.services.features import summarize_feature_dataset


def show_data(prepared: Path, cleaned: Path, features: Path) -> None:
    """The Data tab: one summary of all datasets."""
    inspections: dict[str, InspectionReport] = {
        "Before cleaning": inspect_dataset(prepared),
        "After cleaning": inspect_dataset(cleaned),
    }
    summary = pd.DataFrame(
        {label: summary_table(report) for label, report in inspections.items()}
    )
    for name, value in summarize_feature_dataset(features).items():
        if name.startswith("Features"):
            summary.loc[name] = ["", value]
    html.show(html.table(summary.T, index=True, wrap=True))


def _confusion(run: NestedCVRunResult) -> str:
    figure = reports.confusion_figure(reports.pooled_confusion(run))
    return html.plotly(figure) + html.caption(
        "Held-out participants pooled over outer folds."
    )


def _run_details(run: NestedCVRunResult) -> str:
    settings = pd.DataFrame(
        reports.run_settings(run).items(), columns=["Setting", "Value"]
    )
    return html.section("Run details", html.table(settings, wrap=True))


def _nested_view(run: NestedCVRunResult) -> str:
    """One run as in the dashboard: scores, parameters, and candidates."""
    return "".join(
        [
            html.columns(
                html.table(reports.fold_table(run), wrap=True), _confusion(run), "folds"
            ),
            html.section(
                "Selected parameters per fold",
                html.table(reports.selected_parameter_table(run)),
            ),
            html.section(
                "Candidates per fold",
                html.table(reports.candidate_table(run)),
                html.caption(
                    "✓ marks the configuration each outer fold refitted and tested."
                ),
            ),
            _run_details(run),
        ]
    )


def show_model(splits: Sequence[NestedCVRunResult]) -> None:
    """One model, with each split's details folded away."""
    parts = []
    for number, run in enumerate(splits, start=1):
        view = _nested_view(run)
        parts.append(
            f'<div class="split">{html.section(f"Split {number}", view)}</div>'
        )
    html.show("".join(parts))
