"""Research dashboard backed by the reusable ADHD_DLiP library."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.models.config import CNNConfig, LSTMConfig, TrialPooling
from adhd_dlip.services.data import (
    InspectionReport,
    clean_dataset,
    inspect_dataset,
    prepare_dataset,
)
from adhd_dlip.services.data.inputs import validate_cleaned_data
from adhd_dlip.services.data.provenance import (
    dataset_fingerprint,
    feature_dataset_fingerprint,
)
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    RunResult,
    TuningResult,
    load_nested_cv_runs,
    load_runs,
    load_tunings,
    run_experiment,
    run_nested_experiment,
    save_nested_cv_run,
    save_run,
    save_tuning,
    tune_experiment,
)
from adhd_dlip.services.experiments.comparison import compare_runs, load_comparison_runs
from adhd_dlip.services.experiments.records import package_versions
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    FEATURE_DATA_FILENAME,
    prepare_feature_dataset,
)
from adhd_dlip.services.training.baseline import (
    BASELINE_CLASSIFIERS,
    BaselineResult,
    run_baseline_models,
    run_nested_baseline_models,
)


@st.cache_data(show_spinner=False)
def _inspect(directory: str, fingerprint: str) -> InspectionReport:
    """The content fingerprint invalidates cached inspection when files change."""
    return inspect_dataset(Path(directory))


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
                "Drop fully missing trials and interpolate gaps. "
                "Keep full resolution; experiments handle averaging "
                "and standardization."
            )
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

    with st.expander("Prepare baseline features"):
        feature_input = Path(
            st.text_input("Pupil dataset", str(clean_input), key="feature_input")
        ).expanduser()
        feature_output = Path(
            st.text_input(
                "Save features to",
                str(DEFAULT_FEATURE_DATASET_DIR),
                key="feature_output",
            )
        ).expanduser()
        feature_ready = (feature_output / FEATURE_DATA_FILENAME).is_file()
        st.caption("Extracts trial features for the baseline classifiers.")
        if st.button(
            "Extract features",
            key="prepare_features",
            disabled=feature_ready
            or not all(
                (feature_input / name).is_file() for name in ("X.npy", "trials.parquet")
            ),
        ):
            try:
                progress = st.progress(0.0, text="Extracting trial features…")

                def update_progress(done: int, total: int) -> None:
                    progress.progress(done / total)

                prepare_feature_dataset(
                    feature_input,
                    feature_output,
                    progress_callback=update_progress,
                )
                st.session_state["baseline_dataset"] = str(feature_output)
                feature_ready = True
                progress.empty()
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Feature extraction failed: {error}")
        if feature_ready:
            st.success(f"Features ready: {feature_output / FEATURE_DATA_FILENAME}")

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
            validate_cleaned_data(input_dir)
            _inspect(str(input_dir.resolve()), fingerprint)
            st.caption("Inputs are averaged, standardized per trial, then zero-filled.")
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


def _experiment_settings(*, key: str) -> dict[str, Any]:
    controls = st.columns(2)
    pooling = controls[0].selectbox(
        "Trial pooling",
        list(TrialPooling),
        format_func=lambda value: value.value.capitalize(),
        key=f"{key}_pooling",
        help="Attention learns weights; mean weights all valid trials equally.",
    )
    include_mask = controls[1].checkbox(
        "Include missingness mask",
        value=True,
        key=f"{key}_missingness_mask",
        help="Add a channel identifying averaging windows with no observed samples.",
    )
    st.caption("Pooling and missingness settings stay fixed during tuning.")
    return {"pooling": pooling, "include_missingness_mask": include_mask}


def _parameter_tuning(
    input_dir: Path,
    fingerprint: str,
    *,
    key: str,
    model: str,
    settings: dict[str, Any],
) -> TuningResult | None:
    directory = Path("tuning")
    with st.expander("Tune and save parameters"):
        st.caption("Tuning files: `tuning/`.")
        with st.form(f"{key}_tuning"):
            controls = st.columns(3)
            epochs = controls[0].number_input(
                "Maximum epochs per trial",
                min_value=1,
                value=50,
                key=f"{key}_tune_epochs",
            )
            seed = controls[1].number_input(
                "Split and training seed",
                min_value=0,
                max_value=2**32 - 1,
                value=42,
                key=f"{key}_tune_seed",
            )
            trials = controls[2].number_input(
                "Optuna trials", min_value=1, value=10, key=f"{key}_trials"
            )
            st.caption(
                "Search subsampling factors 5/16/20 and model parameters "
                "on validation. "
                "Run the experiment separately."
            )
            submitted = st.form_submit_button(
                "Tune and save", disabled=not fingerprint, key=f"tune_{key}"
            )
        if submitted:
            try:
                config_type = CNNConfig if key == "cnn" else LSTMConfig
                with st.spinner("Searching parameters on validation participants…"):
                    result = tune_experiment(
                        input_dir,
                        config=config_type(
                            **{
                                **settings,
                                "epochs": int(epochs),
                                "random_state": int(seed),
                            }
                        ),
                        n_trials=int(trials),
                    )
                    save_tuning(result, directory)
                st.session_state[f"{key}_parameters"] = result.tuning_id
                st.success(f"Tuning saved: {result.tuning_id}")
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Tuning failed: {error}")
    results, errors = load_tunings(directory)
    for issue in errors:
        st.warning(f"Skipped unreadable tuning result: {issue}")
    matching = {
        result.tuning_id: result
        for result in results
        if result.model == model
        and result.dataset_id == fingerprint
        and all(result.parameters[name] == value for name, value in settings.items())
    }
    options = ["Manual parameters", *matching]
    if st.session_state.get(f"{key}_parameters") not in options:
        st.session_state[f"{key}_parameters"] = options[0]
    selected = st.selectbox(
        "Parameters",
        options,
        key=f"{key}_parameters",
        format_func=lambda value: (
            f"Saved · {value} · {matching[value].study['n_trials']} trials"
            if value in matching
            else value
        ),
        help="Checks data, split, model code, and runtime before reusing parameters.",
    )
    selected_result = matching.get(selected)
    if selected_result is not None:
        parameters = selected_result.parameters
        chosen = {
            "Learning rate": f"{parameters['learning_rate']:.6g}",
            "Dropout": f"{parameters['dropout']:.0%}",
            "Participants per batch": str(parameters["batch_size"]),
            "Subsample factor": str(parameters["subsample_factor"]),
        }
        if model == "1D CNN":
            chosen["Conv layers"] = str(parameters["n_layers"])
            chosen["Filters"] = ", ".join(
                str(value) for value in parameters["filters"][: parameters["n_layers"]]
            )
        else:
            chosen["LSTM layers"] = str(parameters["n_layers"])
            chosen["LSTM units"] = str(parameters["units"])
        st.markdown("**Best Optuna parameters**")
        st.caption(
            f"Trial {selected_result.study['best_trial']} · validation loss "
            f"{selected_result.study['best_validation_loss']:.4f} · "
            f"{parameters['input_length']} samples per trial"
        )
        st.dataframe(pd.DataFrame([chosen]), hide_index=True)
        with st.expander("Saved tuning details"):
            st.caption(
                f"{selected_result.created_at} · best validation loss "
                f"{selected_result.study['best_validation_loss']:.3f}"
            )
            st.dataframe(pd.DataFrame(selected_result.study["trials"]), hide_index=True)
            st.json(
                {
                    "parameters": selected_result.parameters,
                    "conditions": selected_result.conditions,
                }
            )
            st.download_button(
                "Download tuning result",
                _record_json(selected_result),
                f"{selected_result.tuning_id}.json",
                "application/json",
                key=f"{key}_download_tuning",
            )
    return selected_result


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


def _cnn_experiment(input_dir: Path) -> None:
    """Inputs and training controls for the CNN baseline experiment."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key="cnn")
    validation = st.radio(
        "Validation",
        ["Single split", "Nested CV"],
        horizontal=True,
        key="cnn_validation",
    )
    settings = _experiment_settings(key="cnn")
    if validation == "Nested CV":
        _nested_experiment(input_dir, fingerprint, key="cnn", settings=settings)
        return

    st.subheader("New experiment")
    st.caption(
        "60/20/20 participant split, stratified by diagnosis. "
        "Each participant's trials form one bag; trial features are pooled "
        "for one participant-level prediction."
    )
    output_dir = _run_storage(key="cnn")
    tuning = _parameter_tuning(
        input_dir, fingerprint, key="cnn", model="1D CNN", settings=settings
    )
    with st.form("cnn_training"):
        if tuning is None:
            controls = st.columns(4)
            epochs = controls[0].number_input(
                "Maximum epochs",
                min_value=1,
                value=CNNConfig.epochs,
                key="cnn_epochs",
            )
            batch_size = controls[1].number_input(
                "Participants per batch",
                min_value=1,
                value=CNNConfig.batch_size,
                key="cnn_batch_size",
            )
            seed = controls[2].number_input(
                "Split and training seed",
                min_value=0,
                max_value=2**32 - 1,
                value=CNNConfig.random_state,
                key="cnn_seed",
            )
            factor = controls[3].number_input(
                "Subsample factor",
                min_value=1,
                value=CNNConfig.subsample_factor,
                key="cnn_subsample_factor",
                help="Average this many consecutive samples; 1 keeps full resolution.",
            )
            parameters = {
                **settings,
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "random_state": int(seed),
                "subsample_factor": int(factor),
            }
        else:
            parameters = dict(tuning.parameters)
            st.caption(
                f"Saved parameters · max epochs {parameters['epochs']} · "
                f"participants per batch {parameters['batch_size']} · "
                f"seed {parameters['random_state']}"
            )
        submitted = st.form_submit_button(
            "Run experiment", disabled=not fingerprint, key="run_cnn"
        )
    if submitted:
        try:
            with st.spinner("Training and evaluating on held-out participants…"):
                run = run_experiment(
                    input_dir,
                    config=CNNConfig(**parameters),
                    tuning=tuning,
                )
                save_run(run, output_dir)
            st.session_state["latest_cnn_run"] = run.run_id
            st.success("Experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Experiment failed: {error}")

    _show_latest_run(output_dir, fingerprint, key="cnn")


def _nested_experiment(
    input_dir: Path, fingerprint: str, *, key: str, settings: dict[str, Any]
) -> None:
    """Shared controls for CNN and LSTM nested participant validation."""
    prefix = f"{key}_nested"
    defaults = CNNConfig if key == "cnn" else LSTMConfig
    st.subheader("Nested cross-validation")
    st.caption(
        "Inner folds select parameters and stopping epochs with Optuna; "
        "outer participant folds estimate performance."
    )
    output_dir = _run_storage(key=prefix)
    with st.form(f"{prefix}_training"):
        fold_controls = st.columns(2)
        outer_folds = fold_controls[0].number_input(
            "Outer folds", min_value=2, value=5, key=f"{prefix}_outer_folds"
        )
        inner_folds = fold_controls[1].number_input(
            "Inner folds", min_value=2, value=3, key=f"{prefix}_inner_folds"
        )
        controls = st.columns(3)
        epochs = controls[0].number_input(
            "Maximum epochs",
            min_value=1,
            value=defaults.epochs,
            key=f"{prefix}_epochs",
        )
        trials = controls[1].number_input(
            "Optuna trials per outer fold",
            min_value=1,
            value=10,
            key=f"{prefix}_trials",
            help="Each candidate is trained and validated across all inner folds.",
        )
        seed = controls[2].number_input(
            "Split and training seed",
            min_value=0,
            max_value=2**32 - 1,
            value=defaults.random_state,
            key=f"{prefix}_seed",
        )
        submitted = st.form_submit_button(
            "Run nested-CV experiment",
            disabled=not fingerprint,
            key=f"run_{prefix}",
        )
    if submitted:
        try:
            with st.spinner("Tuning inner folds and evaluating outer folds…"):
                run = run_nested_experiment(
                    input_dir,
                    config=defaults(
                        **{**settings, "epochs": int(epochs), "random_state": int(seed)}
                    ),
                    outer_folds=int(outer_folds),
                    inner_folds=int(inner_folds),
                    n_trials=int(trials),
                )
                save_nested_cv_run(run, output_dir)
            st.session_state[f"latest_{key}_nested_run"] = run.run_id
            st.success("Nested-CV experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Nested-CV experiment failed: {error}")

    _show_latest_nested_cv_run(output_dir, fingerprint, key=key)


def _lstm_experiment(input_dir: Path) -> None:
    """Independent controls for an LSTM experiment."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key="lstm")
    validation = st.radio(
        "Validation",
        ["Single split", "Nested CV"],
        horizontal=True,
        key="lstm_validation",
    )
    settings = _experiment_settings(key="lstm")
    if validation == "Nested CV":
        _nested_experiment(input_dir, fingerprint, key="lstm", settings=settings)
        return
    st.subheader("New experiment")
    st.caption(
        "LSTM layers with dropout and sigmoid output. "
        "Like the CNN, it pools trial features for one prediction per participant."
    )
    output_dir = _run_storage(key="lstm")
    tuning = _parameter_tuning(
        input_dir, fingerprint, key="lstm", model="LSTM", settings=settings
    )
    with st.form("lstm_training"):
        if tuning is None:
            controls = st.columns(4)
            epochs = controls[0].number_input(
                "Maximum epochs",
                min_value=1,
                value=LSTMConfig.epochs,
                key="lstm_epochs",
            )
            batch_size = controls[1].number_input(
                "Participants per batch",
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
            factor = controls[3].number_input(
                "Subsample factor",
                min_value=1,
                value=LSTMConfig.subsample_factor,
                key="lstm_subsample_factor",
                help="Average this many consecutive samples; 1 keeps full resolution.",
            )
            parameters = {
                **settings,
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "random_state": int(seed),
                "subsample_factor": int(factor),
            }
        else:
            parameters = dict(tuning.parameters)
            st.caption(
                f"Saved parameters · max epochs {parameters['epochs']} · "
                f"participants per batch {parameters['batch_size']} · "
                f"seed {parameters['random_state']}"
            )
        submitted = st.form_submit_button(
            "Run experiment", disabled=not fingerprint, key="run_lstm"
        )
    if submitted:
        try:
            with st.spinner("Training and evaluating on held-out participants…"):
                run = run_experiment(
                    input_dir,
                    config=LSTMConfig(**parameters),
                    tuning=tuning,
                )
                save_run(run, output_dir)
            st.session_state["latest_lstm_run"] = run.run_id
            st.success("Experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Experiment failed: {error}")
    _show_latest_run(output_dir, fingerprint, key="lstm")


def _baseline_dataset() -> tuple[Path, str]:
    st.subheader("Hand-engineered feature dataset")
    input_dir = Path(
        st.text_input(
            "Feature dataset directory",
            str(DEFAULT_FEATURE_DATASET_DIR),
            key="baseline_dataset",
        )
    ).expanduser()
    if not (input_dir / FEATURE_DATA_FILENAME).is_file():
        st.info(
            "Prepare features in the Data tab first. "
            f"The directory must contain {FEATURE_DATA_FILENAME}."
        )
        return input_dir, ""
    try:
        fingerprint = feature_dataset_fingerprint(input_dir)
        st.caption("Classifiers load the saved feature table, not CNN signal inputs.")
        return input_dir, fingerprint
    except OSError as error:
        st.error(f"Cannot read this dataset: {error}")
        return input_dir, ""


def _baseline_run_record(
    result: BaselineResult,
    *,
    classifier: str,
    input_dir: Path,
    fingerprint: str,
    random_state: int,
) -> RunResult:
    return RunResult(
        model=result.model,
        dataset_id=fingerprint,
        dataset_path=str(input_dir.resolve()),
        source_id=result.source_id,
        parameters={
            "classifier": classifier,
            "random_state": random_state,
            "feature_aggregation": "mean_of_trial_features",
        },
        split=result.split,
        metrics=result.metrics,
        confusion=result.confusion,
        history={},
        y_true=result.y_true,
        y_prob=result.y_prob,
        versions=package_versions(),
        evaluation_unit="participant",
        aggregation_method="mean_pooling",
        evaluation_ids=result.evaluation_ids,
    )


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


def _baseline_experiment() -> None:
    """Render single-split and nested-CV controls for hand-engineered baselines."""
    input_dir, fingerprint = _baseline_dataset()
    selected = tuple(
        st.multiselect(
            "Classifiers",
            options=list(BASELINE_CLASSIFIERS),
            default=list(BASELINE_CLASSIFIERS),
            format_func=lambda classifier: BASELINE_CLASSIFIERS[classifier],
            key="baseline_classifiers",
        )
    )
    validation = st.radio(
        "Validation",
        ["Single split", "Nested CV"],
        horizontal=True,
        key="baseline_validation",
    )
    if not selected:
        st.warning("Select at least one classifier.")
        return
    if validation == "Nested CV":
        _nested_baseline_experiment(input_dir, fingerprint, selected)
        return

    st.caption(
        "The 60/20/20 participant split is stratified by diagnosis. "
        "Train and validation participants are combined for fitting."
    )
    output_dir = _run_storage(key="baseline")
    with st.form("baseline_training"):
        random_state = st.number_input(
            "Split seed",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            key="baseline_seed",
        )
        submitted = st.form_submit_button(
            "Fit selected classifiers",
            disabled=not fingerprint,
            key="run_baseline",
        )
    if submitted:
        try:
            with st.spinner("Loading saved features and fitting selected classifiers…"):
                results = run_baseline_models(
                    input_dir,
                    classifiers=selected,
                    random_state=int(random_state),
                )
                if feature_dataset_fingerprint(input_dir) != fingerprint:
                    raise ValueError(
                        "Dataset files changed during training; run again."
                    )
                for classifier, result in results.items():
                    run = _baseline_run_record(
                        result,
                        classifier=classifier,
                        input_dir=input_dir,
                        fingerprint=fingerprint,
                        random_state=int(random_state),
                    )
                    save_run(run, output_dir)
                    st.session_state[f"latest_baseline_{classifier}_run"] = run.run_id
            st.success("Baseline experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Baseline experiment failed: {error}")

    _show_latest_baseline_runs(output_dir, fingerprint, selected)


def _nested_baseline_experiment(
    input_dir: Path,
    fingerprint: str,
    classifiers: tuple[str, ...],
) -> None:
    st.subheader("Nested cross-validation")
    st.caption(
        "Inner folds select classifier hyperparameters by ROC-AUC; outer "
        "participant folds estimate performance."
    )
    output_dir = _run_storage(key="baseline_nested")
    with st.form("baseline_nested_training"):
        fold_controls = st.columns(2)
        outer_folds = fold_controls[0].number_input(
            "Outer folds", min_value=2, value=5, key="baseline_nested_outer"
        )
        inner_folds = fold_controls[1].number_input(
            "Inner folds", min_value=2, value=3, key="baseline_nested_inner"
        )
        random_state = st.number_input(
            "Split seed",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            key="baseline_nested_seed",
        )
        submitted = st.form_submit_button(
            "Run nested-CV experiment",
            disabled=not fingerprint,
            key="run_baseline_nested",
        )
    if submitted:
        try:
            with st.spinner("Tuning on saved features and evaluating outer folds…"):
                results = run_nested_baseline_models(
                    input_dir,
                    classifiers=classifiers,
                    outer_folds=int(outer_folds),
                    inner_folds=int(inner_folds),
                    random_state=int(random_state),
                )
                for classifier, run in results.items():
                    save_nested_cv_run(run, output_dir)
                    st.session_state[f"latest_baseline_{classifier}_nested_run"] = (
                        run.run_id
                    )
            st.success("Nested-CV experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Nested-CV experiment failed: {error}")

    _show_latest_nested_cv_run(
        output_dir,
        fingerprint,
        key="baseline",
        models=tuple(BASELINE_CLASSIFIERS[key] for key in classifiers),
    )


def _compare() -> None:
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


def main() -> None:
    """Render the local model workbench without training on widget reruns."""
    st.set_page_config(page_title="ADHD_DLiP · Model lab", layout="wide")
    st.title("Model lab")
    st.caption("ADHD_DLiP · Pupil-response classification experiments")
    data, cnn, lstm, baseline, compare = st.tabs(
        ["Data", "Exp: CNN", "Exp: LSTM", "Exp: Baseline", "Compare"]
    )
    with data:
        input_dir = _data()
    with cnn:
        _cnn_experiment(input_dir)
    with lstm:
        _lstm_experiment(input_dir)
    with baseline:
        _baseline_experiment()
    with compare:
        _compare()
