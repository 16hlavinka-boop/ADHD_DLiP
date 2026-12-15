"""Comparison views for the research dashboard."""

from pathlib import Path

import streamlit as st

from adhd_dlip.services.experiments import (
    NestedCVRunResult,
)
from adhd_dlip.services.experiments.comparison import compare_runs, load_comparison_runs


def render_comparison() -> None:
    output_dir = Path(
        st.text_input("Run records directory", "results", key="compare_output")
    ).expanduser()
    runs, errors = load_comparison_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable run: {error}")
    if not runs:
        st.info("Save model experiments to compare them here.")
        return
    groups = {run.comparison_key: run for run in runs}

    def group_label(key: str) -> str:
        run = groups[key]
        protocol = "Nested CV" if isinstance(run, NestedCVRunResult) else "Single split"
        return (
            f"{protocol} · {Path(run.dataset_path).name} · "
            f"seed {run.parameters.get('random_state', '—')} · {key[:8]}"
        )

    group = st.selectbox(
        "Source dataset and participant partitions",
        list(groups),
        format_func=group_label,
        key="compare_group",
    )
    compatible = {run.run_id: run for run in runs if run.comparison_key == group}
    latest_by_model: dict[str, str] = {}
    for run in compatible.values():
        latest_by_model.setdefault(run.model, run.run_id)
    available = (group, tuple(compatible))
    if st.session_state.get("compare_available") != available:
        st.session_state["compare_runs"] = list(latest_by_model.values())
        st.session_state["compare_available"] = available
    selected = st.multiselect(
        "Runs to compare",
        list(compatible),
        format_func=lambda key: f"{compatible[key].model} · {key}",
        key="compare_runs",
    )
    evaluation_run = next(iter(compatible.values()))
    if isinstance(evaluation_run, NestedCVRunResult):
        st.caption(
            "Same source data and outer participant folds. Scores are fold means; "
            "SD columns show sample standard deviations. ROC curves pool "
            "out-of-fold predictions."
        )
    else:
        st.caption(
            "Same source data and participant splits. "
            f"Scores are per {evaluation_run.evaluation_unit}; "
            "aggregation is shown per run."
        )
    if len(selected) < 2:
        st.info("Select at least two compatible saved runs.")
        return
    table, figure = compare_runs([compatible[key] for key in selected])
    st.dataframe(
        table.style.format(
            {
                "Accuracy": "{:.1%}",
                "Balanced accuracy": "{:.1%}",
                "ROC-AUC": "{:.3f}",
                "Best validation loss": "{:.3f}",
                "Accuracy SD": "{:.1%}",
                "Balanced accuracy SD": "{:.1%}",
                "ROC-AUC SD": "{:.3f}",
            },
            na_rep="—",
        ),
        hide_index=True,
    )
    st.download_button(
        "Download comparison", table.to_csv(index=False), "comparison.csv", "text/csv"
    )
    st.plotly_chart(figure)
