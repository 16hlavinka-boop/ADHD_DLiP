"""Results views for the research dashboard."""

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.adapters.dashboard.monitor import _cell, _searched_cells
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    load_nested_cv_runs,
    record_json,
)
from adhd_dlip.services.modeling.sklearn.config import BASELINE_CLASSIFIERS


def _candidate_rows(run: NestedCVRunResult) -> list[dict[str, object]]:
    """Every evaluated candidate with its searched values, matching the live table."""
    searched = run.parameters["search_space"]
    unit = "Trial" if searched else "Configuration"
    rows = []
    for fold in run.folds:
        for trial in fold.study["trials"]:
            selected = trial["trial"] == fold.study["best_trial"]
            rows.append(
                {
                    "Outer fold": fold.outer_fold,
                    unit: trial["trial"] + 1,
                    "State": trial["state"].capitalize(),
                    **_searched_cells(
                        {name: trial.get(name) for name in searched},
                        run.parameters["n_layers"],
                    ),
                    "Mean inner validation loss": trial["validation_loss"],
                    "Inner best epochs": _cell(trial.get("inner_best_epochs", "")),
                    "Selected": "✓" if selected else "",
                    **{
                        f"Outer test {name}": value if selected else None
                        for name, value in fold.metrics.items()
                    },
                }
            )
    return rows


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
    if run.parameters.get("model_family") != "baseline":
        with st.expander("Candidates per fold"):
            st.dataframe(pd.DataFrame(_candidate_rows(run)), hide_index=True)
            st.caption(
                "✓ marks the configuration each outer fold refitted and tested. "
                "Pruned candidates were invalid combinations and were not fitted."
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


def _show_latest_baseline_runs(
    output_dir: Path,
    fingerprint: str,
    classifiers: tuple[str, ...],
) -> None:
    runs, errors = load_nested_cv_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable nested-CV run: {error}")
    for classifier in classifiers:
        model = BASELINE_CLASSIFIERS[classifier]
        latest = _latest_matching_run(
            runs,
            fingerprint,
            model=model,
            session_key=f"latest_baseline_{classifier}_nested_run",
        )
        if latest is not None:
            _show_nested_cv_result(latest, key=f"baseline-nested-{model}")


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
