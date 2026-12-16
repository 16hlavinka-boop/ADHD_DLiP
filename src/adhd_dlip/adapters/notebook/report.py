"""The finished report: the data, each model, and the comparison."""

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from adhd_dlip.adapters.notebook import html
from adhd_dlip.services.data.inspection import (
    InspectionReport,
    inspect_dataset,
    summary_table,
)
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
