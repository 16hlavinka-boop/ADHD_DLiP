"""Results views for the research dashboard."""

from pathlib import Path

import streamlit as st

from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    record_json,
)
from adhd_dlip.services.experiments.reports import (
    candidate_table,
    fold_table,
    learning_curves,
    loss_chart,
    selected_parameter_table,
)


def _show_learning_curves(run: NestedCVRunResult, *, key: str) -> None:
    outer_fold = st.selectbox(
        "Outer fold",
        [fold.outer_fold for fold in run.folds],
        format_func=lambda number: f"Outer fold {number}",
        key=f"{key}-{run.run_id}-curves",
    )
    st.vega_lite_chart(learning_curves(run, outer_fold), loss_chart())
    st.caption("Solid: validation; dotted: training; thick: refit on all training.")


def _show_nested_cv_result(run: NestedCVRunResult, *, key: str) -> None:
    st.subheader("Nested-CV outer-fold results")
    st.caption(f"{run.model} · {run.created_at} · run {run.run_id}")
    columns = st.columns(3)
    for column, (name, (average, spread)) in zip(
        columns, run.metrics_summary.items(), strict=True
    ):
        value = (
            f"{average:.3f} ± {spread:.3f}"
            if name == "ROC-AUC"
            else (f"{average:.1%} ± {spread:.1%}")
        )
        column.metric(name, value)
    st.dataframe(fold_table(run), hide_index=True)
    st.caption(
        "Mean ± sample standard deviation across outer folds. "
        "Metrics are participant-level; each participant is held out once."
    )
    if run.parameters.get("model_family") != "baseline":
        with st.expander("Candidates per fold"):
            st.dataframe(candidate_table(run), hide_index=True)
            st.caption(
                "✓ marks the configuration each outer fold refitted and tested. "
                "Pruned candidates were invalid combinations and were not fitted."
            )
    with st.expander("Selected parameters per fold"):
        st.dataframe(selected_parameter_table(run), hide_index=True)
        st.caption("Tuned values per outer fold; Run details lists all settings.")
    if any(fold.histories for fold in run.folds):
        with st.expander("Learning curves"):
            _show_learning_curves(run, key=key)
    with st.expander("Run details"):
        st.json({"parameters": run.parameters, "versions": run.versions})
        st.caption(f"Dataset: {run.dataset_path} · SHA-256: {run.dataset_id}")
        st.download_button(
            "Download nested-CV record",
            data=record_json(run),
            file_name=f"{run.run_id}.json",
            mime="application/json",
            key=f"{key}-{run.run_id}",
        )


def _run_storage(*, key: str) -> Path:
    with st.expander("Run storage"):
        output_dir = Path(
            st.text_input("Run records directory", "results", key=f"{key}_output")
        ).expanduser()
        st.caption("Run records are saved locally.")
    return output_dir
