"""Results views for the research dashboard."""

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    load_nested_cv_runs,
    record_json,
)
from adhd_dlip.services.modeling.sklearn.config import BASELINE_CLASSIFIERS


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
    if run.parameters.get("model_family") == "baseline":
        rows = [
            {
                "Outer fold": fold.outer_fold,
                "Test participants": len(fold.test_subjects),
                "Best inner ROC-AUC": fold.study["best_validation_score"],
                **fold.metrics,
            }
            for fold in run.folds
        ]
    else:
        rows = [
            {
                "Outer fold": fold.outer_fold,
                "Test participants": len(fold.test_subjects),
                "Selected epochs": fold.selected_epochs,
                "Inner best epochs": fold.inner_best_epochs,
                "Inner validation loss": fold.study["best_validation_loss"],
                **fold.metrics,
            }
            for fold in run.folds
        ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Mean ± sample standard deviation across outer folds. "
        "Metrics are participant-level; each participant is held out once."
    )
    with st.expander("Selected parameters per fold"):
        for fold in run.folds:
            st.markdown(f"**Outer fold {fold.outer_fold}**")
            st.json(fold.parameters)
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


def _show_latest_nested_cv_run(
    output_dir: Path,
    fingerprint: str,
    *,
    key: str,
    models: tuple[str, ...] | None = None,
) -> None:
    runs, errors = load_nested_cv_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable nested-CV run: {error}")
    if models is None:
        models = ("1D CNN",) if key == "cnn" else ("LSTM",)
    baseline_keys = {
        name: classifier for classifier, name in BASELINE_CLASSIFIERS.items()
    }
    for model in models:
        session_key = (
            f"latest_baseline_{baseline_keys[model]}_nested_run"
            if key == "baseline"
            else f"latest_{key}_nested_run"
        )
        latest = _latest_matching_run(
            runs, fingerprint, model=model, session_key=session_key
        )
        if latest is not None:
            _show_nested_cv_result(latest, key=f"{key}-nested-{model}")


def _latest_matching_run(
    runs: list[NestedCVRunResult],
    fingerprint: str,
    *,
    model: str,
    session_key: str,
) -> NestedCVRunResult | None:
    """Restore the session selection or the newest run for this model and data."""
    matching = [
        run for run in runs if run.model == model and run.dataset_id == fingerprint
    ]
    selected_id = st.session_state.get(session_key)
    return next(
        (run for run in matching if run.run_id == selected_id),
        matching[0] if matching else None,
    )
