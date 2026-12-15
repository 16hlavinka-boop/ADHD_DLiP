"""Results views for the research dashboard."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.models.baseline import BASELINE_CLASSIFIERS
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    RunResult,
    TuningResult,
    load_nested_cv_runs,
    load_runs,
)


def _show_result(run: RunResult, *, key: str) -> None:
    st.subheader("Run results")
    st.caption(f"{run.model} · {run.created_at} · run {run.run_id}")
    if run.evaluation_unit == "participant":
        st.caption(
            f"Test scores are {_evaluation_description(run)}; "
            f"{len(run.evaluation_ids or [])} held-out participants scored."
        )
    else:
        st.caption("Test scores are per trial.")
    if run.tuning_id is not None:
        st.caption(f"Parameters from tuning: {run.tuning_id}")
    columns = st.columns(3)
    for column, (name, value) in zip(columns, run.metrics.items(), strict=True):
        column.metric(name, f"{value:.3f}" if name == "ROC-AUC" else f"{value:.1%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Training history**")
        losses = {
            name: values
            for name, values in run.history.items()
            if name in {"loss", "val_loss"}
        }
        if losses:
            length = len(next(iter(losses.values())))
            frame = pd.DataFrame(losses, index=range(1, length + 1))
            frame.index.name = "Epoch"
            if length == 1:
                st.dataframe(frame)
            else:
                st.line_chart(frame, x_label="Epoch", y_label="Binary cross-entropy")
        else:
            st.info("This model did not record an epoch history.")
    with right:
        st.markdown("**Test confusion matrix**")
        cells = []
        for row in run.confusion:
            total = sum(row)
            cells.append(
                [
                    f"{count} ({count / total:.1%})" if total else f"{count} (—)"
                    for count in row
                ]
            )
        st.dataframe(
            pd.DataFrame(
                cells,
                index=["Actual control", "Actual ADHD"],
                columns=["Predicted control", "Predicted ADHD"],
            )
        )
        st.caption("Counts and percentages within each actual class.")
    with st.expander("Run details"):
        st.write(
            "Participants per split", {key: len(ids) for key, ids in run.split.items()}
        )
        st.json({"parameters": run.parameters, "versions": run.versions})
        st.caption(f"Dataset: {run.dataset_path} · SHA-256: {run.dataset_id}")
        st.download_button(
            "Download run record",
            data=_record_json(run),
            file_name=f"{run.run_id}.json",
            mime="application/json",
            key=f"{key}-{run.run_id}",
        )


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
            data=_record_json(run),
            file_name=f"{run.run_id}.json",
            mime="application/json",
            key=f"{key}-{run.run_id}",
        )


def _record_json(run: RunResult | TuningResult | NestedCVRunResult) -> str:
    import json

    return json.dumps(asdict(run), indent=2, allow_nan=False)


def _evaluation_description(run: RunResult) -> str:
    methods = {
        "attention_pooling": "learned attention pooling over trial features",
        "mean_pooling": "mean pooling over trial features",
        "mean_probability": "mean trial probability",
    }
    aggregation_method = run.aggregation_method or "unknown"
    method = methods.get(aggregation_method, aggregation_method)
    if run.evaluation_unit == "participant":
        return f"per participant using {method}"
    return "per trial"


def _run_storage(*, key: str) -> Path:
    with st.expander("Run storage"):
        output_dir = Path(
            st.text_input("Run records directory", "results", key=f"{key}_output")
        ).expanduser()
        st.caption("Run records are saved locally.")
    return output_dir


def _show_latest_run(output_dir: Path, fingerprint: str, *, key: str) -> None:
    runs, errors = load_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable run: {error}")
    latest = next(
        (
            run
            for run in runs
            if run.run_id == st.session_state.get(f"latest_{key}_run")
            and run.dataset_id == fingerprint
        ),
        None,
    )
    if latest is not None:
        _show_result(latest, key=f"{key}-latest")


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
        matching = [
            run for run in runs if run.model == model and run.dataset_id == fingerprint
        ]
        session_key = (
            f"latest_baseline_{baseline_keys[model]}_nested_run"
            if key == "baseline"
            else f"latest_{key}_nested_run"
        )
        latest = next(
            (
                run
                for run in matching
                if run.run_id == st.session_state.get(session_key)
            ),
            matching[0] if matching else None,
        )
        if latest is not None:
            _show_nested_cv_result(latest, key=f"{key}-nested-{model}")


def _show_latest_baseline_runs(
    output_dir: Path,
    fingerprint: str,
    classifiers: tuple[str, ...],
) -> None:
    runs, errors = load_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable run: {error}")
    for classifier in classifiers:
        model = BASELINE_CLASSIFIERS[classifier]
        matching = [
            run for run in runs if run.model == model and run.dataset_id == fingerprint
        ]
        latest_id = st.session_state.get(f"latest_baseline_{classifier}_run")
        latest = next(
            (run for run in matching if run.run_id == latest_id),
            matching[0] if matching else None,
        )
        if latest is not None:
            _show_result(latest, key=f"baseline-{classifier}")
