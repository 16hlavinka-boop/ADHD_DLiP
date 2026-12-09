"""A small research dashboard; training and experiment records live in services."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    RunResult,
    dataset_fingerprint,
    load_nested_cv_runs,
    load_runs,
    run_cnn_experiment,
    run_lstm_experiment,
    run_nested_cnn_experiment,
    save_nested_cv_run,
    save_run,
)
from adhd_dlip.services.models.config import CNNConfig, LSTMConfig
from adhd_dlip.services.parsing import prepare_dataset
from adhd_dlip.services.preprocessing import (
    InspectionReport,
    clean_dataset,
    inspect_dataset,
)


@st.cache_data(show_spinner=False)
def _inspect(directory: str, fingerprint: str) -> InspectionReport:
    """The content fingerprint invalidates cached inspection when files change."""
    return inspect_dataset(Path(directory))


def _show_result(run: RunResult, *, key: str) -> None:
    st.subheader("Run results")
    st.caption(f"{run.model} · {run.created_at} · run {run.run_id}")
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
            data=_run_json(run),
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
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Outer fold": fold.outer_fold,
                    "Test participants": len(fold.test_subjects),
                    "Selected epochs": fold.selected_epochs,
                    "Inner best epochs": fold.inner_best_epochs,
                    **fold.metrics,
                }
                for fold in run.folds
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Mean ± sample standard deviation across outer folds. "
        "Metrics are trial-level; each participant is held out once."
    )
    with st.expander("Run details"):
        st.json({"parameters": run.parameters, "versions": run.versions})
        st.caption(f"Dataset: {run.dataset_path} · SHA-256: {run.dataset_id}")
        st.download_button(
            "Download nested-CV record",
            data=_run_json(run),
            file_name=f"{run.run_id}.json",
            mime="application/json",
            key=f"{key}-{run.run_id}",
        )


def _run_json(run: RunResult | NestedCVRunResult) -> str:
    import json

    return json.dumps(asdict(run), indent=2, allow_nan=False)


def _dataset_summary(report: InspectionReport) -> dict[str, str]:
    counts = report.subjects["label"].value_counts()
    return {
        "Trials": f"{report.summary['trials']:,}",
        "Participants": str(report.summary["subjects"]),
        "Control / ADHD participants": f"{counts.get(0, 0)} / {counts.get(1, 0)}",
        "Samples / trial": f"{report.summary['samples_per_trial']:,}",
        "Fully missing trials": str(report.summary["fully_missing_trials"]),
        "Missing samples": f"{report.summary['missing_fraction']:.1%}",
    }


def _data() -> Path:
    prepare_panel, clean_panel = st.columns(2)
    with prepare_panel, st.container(border=True):
        st.subheader("Prepare")
        data_dir = st.text_input("Data folder", "data", key="data_dir")
        directory = Path(data_dir).expanduser()
        prepared_dir = directory / "prepared"
        st.caption(
            f"Downloads: `{directory / 'raw'}` · Prepared data: `{prepared_dir}`"
        )
        prepare = st.button(
            "Prepare data",
            key="prepare_data",
            disabled=not data_dir.strip(),
            help="Reuses existing data. Downloads only if needed (~1.26 GB).",
        )
        if prepare:
            try:
                with st.spinner("Preparing data…"):
                    prepared_dir = prepare_dataset(data_dir=directory)
                st.session_state["clean_input"] = str(prepared_dir)
                st.success(f"Prepared data: {prepared_dir}")
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Preparation failed: {error}")

    with clean_panel, st.container(border=True):
        st.subheader("Clean")
        input_path = st.text_input(
            "Prepared dataset",
            str(prepared_dir),
            key="clean_input",
            help="Folder containing X.npy and trials.parquet.",
        )
        clean_input = Path(input_path).expanduser()
        output_path = st.text_input(
            "Save cleaned data to", "data/cleaned", key="clean_output"
        )
        cleaned_dir = Path(output_path).expanduser()
        prepared_ready = bool(input_path.strip()) and all(
            (clean_input / name).is_file() for name in ("X.npy", "trials.parquet")
        )
        cleaned_ready = bool(output_path.strip()) and all(
            (cleaned_dir / name).is_file() for name in ("X.npy", "trials.parquet")
        )
        with st.expander("Cleaning settings"):
            st.caption(
                "Drop fully missing trials, interpolate gaps, subsample, "
                "and standardize each trial."
            )
            factor = st.number_input("Subsample factor", min_value=1, value=5)
            max_gap = st.number_input(
                "Maximum gap (input samples)", min_value=0, value=500
            )
        if st.button(
            "Clean data",
            key="clean_data",
            disabled=not prepared_ready
            or not output_path.strip()
            or cleaned_dir.exists(),
            help="Saves a new dataset; choose an unused output folder.",
        ):
            try:
                with st.spinner("Cleaning data…"):
                    clean_dataset(
                        clean_input,
                        cleaned_dir,
                        subsample_factor=int(factor),
                        max_gap=int(max_gap),
                    )
                st.session_state["cnn_dataset"] = str(cleaned_dir)
                st.session_state["lstm_dataset"] = str(cleaned_dir)
                st.rerun()
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Cleaning failed: {error}")
        if cleaned_ready:
            st.success("Ready for experiments.")
        elif output_path.strip() and cleaned_dir.exists():
            st.warning("Output folder exists. Choose a new folder above.")
        elif not prepared_ready:
            st.caption("Prepare data or select an existing prepared dataset.")

    stages = [
        ("Before cleaning", clean_input, prepared_ready),
        ("After cleaning", cleaned_dir, cleaned_ready),
    ]
    summaries = {}
    for label, path, available in stages:
        if not available:
            continue
        try:
            with st.spinner(f"Inspecting {path}…"):
                report = _inspect(str(path.resolve()), dataset_fingerprint(path))
            summaries[label] = _dataset_summary(report)
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot inspect {path}: {error}")
    if summaries:
        st.subheader("Data summary")
        st.table(pd.DataFrame(summaries))
        st.caption(
            " · ".join(
                f"{label}: `{path}`" for label, path, _ in stages if label in summaries
            )
        )
    return cleaned_dir


def _experiment_dataset(input_dir: Path, *, key: str) -> tuple[Path, str]:
    """Select and validate a sequence dataset without repeating data statistics."""
    st.subheader("Dataset")
    input_dir = Path(
        st.text_input("Cleaned dataset", str(input_dir), key=f"{key}_dataset")
    ).expanduser()
    if not all((input_dir / name).is_file() for name in ("X.npy", "trials.parquet")):
        st.info(
            "Choose a cleaned dataset, or use the Data tab to prepare and clean it."
        )
    else:
        try:
            fingerprint = dataset_fingerprint(input_dir)
            _inspect(str(input_dir.resolve()), fingerprint)
            st.caption("Remaining missing samples are zero-filled for this baseline.")
            return input_dir, fingerprint
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot inspect this dataset: {error}")
    return input_dir, ""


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


def _show_latest_nested_cv_run(output_dir: Path, fingerprint: str) -> None:
    runs, errors = load_nested_cv_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable nested-CV run: {error}")
    latest = next(
        (
            run
            for run in runs
            if run.run_id == st.session_state.get("latest_cnn_nested_run")
            and run.dataset_id == fingerprint
        ),
        None,
    )
    if latest is not None:
        _show_nested_cv_result(latest, key="cnn-nested-latest")


def _cnn_experiment(input_dir: Path) -> None:
    """Inputs and training controls for the CNN baseline experiment."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key="cnn")

    st.subheader("New experiment")
    st.caption(
        "60/20/20 participant split, stratified by diagnosis. "
        "Metrics are calculated per trial on held-out participants."
    )
    output_dir = _run_storage(key="cnn")
    with st.form("cnn_training"):
        controls = st.columns(3)
        epochs = controls[0].number_input(
            "Maximum epochs", min_value=1, value=CNNConfig.epochs, key="cnn_epochs"
        )
        batch_size = controls[1].number_input(
            "Batch size", min_value=1, value=CNNConfig.batch_size, key="cnn_batch_size"
        )
        seed = controls[2].number_input(
            "Split and training seed",
            min_value=0,
            max_value=2**32 - 1,
            value=CNNConfig.random_state,
            key="cnn_seed",
        )
        submitted = st.form_submit_button(
            "Run experiment", disabled=not fingerprint, key="run_cnn"
        )
    if submitted:
        try:
            with st.spinner("Training and evaluating on held-out participants…"):
                run = run_cnn_experiment(
                    input_dir,
                    {
                        "epochs": int(epochs),
                        "batch_size": int(batch_size),
                        "random_state": int(seed),
                    },
                )
                save_run(run, output_dir)
            st.session_state["latest_cnn_run"] = run.run_id
            st.success("Experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Experiment failed: {error}")

    _show_latest_run(output_dir, fingerprint, key="cnn")


def _nested_cnn_experiment(input_dir: Path) -> None:
    """Controls and results for participant-level nested CNN cross-validation."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key="cnn_nested")
    st.subheader("Nested cross-validation")
    st.caption(
        "Inner folds select the stopping epoch; outer participant folds estimate "
        "performance. The existing single-split CNN experiment remains available."
    )
    output_dir = _run_storage(key="cnn_nested")
    with st.form("cnn_nested_training"):
        fold_controls = st.columns(2)
        outer_folds = fold_controls[0].number_input(
            "Outer folds", min_value=2, value=5, key="cnn_nested_outer_folds"
        )
        inner_folds = fold_controls[1].number_input(
            "Inner folds", min_value=2, value=3, key="cnn_nested_inner_folds"
        )
        controls = st.columns(3)
        epochs = controls[0].number_input(
            "Maximum epochs",
            min_value=1,
            value=CNNConfig.epochs,
            key="cnn_nested_epochs",
        )
        batch_size = controls[1].number_input(
            "Batch size",
            min_value=1,
            value=CNNConfig.batch_size,
            key="cnn_nested_batch_size",
        )
        seed = controls[2].number_input(
            "Split and training seed",
            min_value=0,
            max_value=2**32 - 1,
            value=CNNConfig.random_state,
            key="cnn_nested_seed",
        )
        submitted = st.form_submit_button(
            "Run nested-CV experiment",
            disabled=not fingerprint,
            key="run_cnn_nested",
        )
    if submitted:
        try:
            with st.spinner("Training inner folds and evaluating outer folds…"):
                run = run_nested_cnn_experiment(
                    input_dir,
                    {
                        "epochs": int(epochs),
                        "batch_size": int(batch_size),
                        "random_state": int(seed),
                        "outer_folds": int(outer_folds),
                        "inner_folds": int(inner_folds),
                    },
                )
                save_nested_cv_run(run, output_dir)
            st.session_state["latest_cnn_nested_run"] = run.run_id
            st.success("Nested-CV experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Nested-CV experiment failed: {error}")

    _show_latest_nested_cv_run(output_dir, fingerprint)


def _lstm_experiment(input_dir: Path) -> None:
    """Independent controls for a single-layer LSTM experiment."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key="lstm")
    st.subheader("New experiment")
    st.caption(
        "32 LSTM units, dropout 0.3, sigmoid output. "
        "Same 60/20/20 participant split and trial-level metrics as the CNN."
    )
    output_dir = _run_storage(key="lstm")
    with st.form("lstm_training"):
        controls = st.columns(3)
        epochs = controls[0].number_input(
            "Maximum epochs", min_value=1, value=LSTMConfig.epochs, key="lstm_epochs"
        )
        batch_size = controls[1].number_input(
            "Batch size",
            min_value=1,
            value=LSTMConfig.batch_size,
            key="lstm_batch_size",
        )
        seed = controls[2].number_input(
            "Split and training seed",
            min_value=0,
            max_value=2**32 - 1,
            value=LSTMConfig.random_state,
            key="lstm_seed",
        )
        submitted = st.form_submit_button(
            "Run experiment", disabled=not fingerprint, key="run_lstm"
        )
    if submitted:
        try:
            with st.spinner("Training and evaluating on held-out participants…"):
                run = run_lstm_experiment(
                    input_dir,
                    {
                        "epochs": int(epochs),
                        "batch_size": int(batch_size),
                        "random_state": int(seed),
                    },
                )
                save_run(run, output_dir)
            st.session_state["latest_lstm_run"] = run.run_id
            st.success("Experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Experiment failed: {error}")
    _show_latest_run(output_dir, fingerprint, key="lstm")


def _compare() -> None:
    output_dir = Path(
        st.text_input("Run records directory", "results", key="compare_output")
    ).expanduser()
    runs, errors = load_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable run: {error}")
    if not runs:
        st.info("Save CNN and LSTM experiments to compare them here.")
        return
    groups = {run.comparison_key: run for run in runs}
    group = st.selectbox(
        "Dataset and participant split",
        list(groups),
        format_func=lambda key: (
            f"{Path(groups[key].dataset_path).name} · "
            f"seed {groups[key].parameters.get('random_state', '—')} · {key[:8]}"
        ),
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
    st.caption(
        "Identical dataset contents and participant splits only. "
        "Single-split, trial-level scores; use validation loss for tuning."
    )
    if len(selected) < 2:
        st.info("Select at least two compatible saved runs.")
        return
    table = pd.DataFrame(
        [
            {
                "Model": compatible[key].model,
                "Run": key,
                "Epochs": len(compatible[key].history.get("loss", [])),
                "Best validation loss": min(compatible[key].history["val_loss"])
                if compatible[key].history.get("val_loss")
                else None,
                **compatible[key].metrics,
            }
            for key in selected
        ]
    )
    st.dataframe(
        table.style.format(
            {
                "Accuracy": "{:.1%}",
                "Balanced accuracy": "{:.1%}",
                "ROC-AUC": "{:.3f}",
                "Best validation loss": "{:.3f}",
            },
            na_rep="—",
        ),
        hide_index=True,
    )
    st.download_button(
        "Download comparison", table.to_csv(index=False), "comparison.csv", "text/csv"
    )
    figure = go.Figure()
    for key in selected:
        run = compatible[key]
        fpr, tpr, _ = roc_curve(run.y_true, run.y_prob)
        figure.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f"{run.model} · {key}", mode="lines")
        )
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dash"})
    )
    figure.update_layout(
        title="Test ROC curves",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
        template="plotly_white",
    )
    st.plotly_chart(figure)


def main() -> None:
    """Render the local model workbench without training on widget reruns."""
    st.set_page_config(page_title="ADHD_DLiP · Model lab", layout="wide")
    st.title("Model lab")
    st.caption("ADHD_DLiP · Pupil-response classification experiments")
    data, cnn, cnn_nested, lstm, compare = st.tabs(
        ["Data", "Exp: CNN", "CNN nested CV", "Exp: LSTM", "Compare"]
    )
    with data:
        input_dir = _data()
    with cnn:
        _cnn_experiment(input_dir)
    with cnn_nested:
        _nested_cnn_experiment(input_dir)
    with lstm:
        _lstm_experiment(input_dir)
    with compare:
        _compare()
