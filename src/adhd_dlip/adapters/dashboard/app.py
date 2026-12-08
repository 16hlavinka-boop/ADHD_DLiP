"""A small research dashboard; training and experiment records live in services."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.services.experiments import (
    RunResult,
    dataset_fingerprint,
    load_runs,
    run_cnn_experiment,
    save_run,
)
from adhd_dlip.services.models.config import CNNConfig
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


def _run_json(run: RunResult) -> str:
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


def _cnn_experiment(input_dir: Path) -> None:
    """Inputs and training controls for the CNN baseline experiment."""
    st.subheader("Dataset")
    input_dir = Path(
        st.text_input("Cleaned dataset", str(input_dir), key="cnn_dataset")
    ).expanduser()
    ready = False
    fingerprint = ""
    if not all((input_dir / name).is_file() for name in ("X.npy", "trials.parquet")):
        st.info(
            "Choose a cleaned dataset, or use the Data tab to prepare and clean it."
        )
    else:
        try:
            fingerprint = dataset_fingerprint(input_dir)
            _inspect(str(input_dir.resolve()), fingerprint)
            st.caption(
                "Remaining missing samples are zero-filled for the CNN baseline."
            )
            ready = True
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot inspect this dataset: {error}")

    st.subheader("New experiment")
    st.caption(
        "60/20/20 participant split, stratified by diagnosis. "
        "Metrics are calculated per trial on held-out participants."
    )
    with st.expander("Run storage"):
        output_dir = Path(
            st.text_input("Run records directory", "results")
        ).expanduser()
        st.caption("Run records are saved locally.")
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
            "Run experiment", disabled=not ready, key="run_cnn"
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

    runs, _ = load_runs(output_dir)
    latest = next(
        (
            run
            for run in runs
            if run.run_id == st.session_state.get("latest_cnn_run")
            and run.dataset_id == fingerprint
        ),
        None,
    )
    if latest is not None:
        _show_result(latest, key="cnn-latest")


def main() -> None:
    """Render the local model workbench without training on widget reruns."""
    st.set_page_config(page_title="ADHD_DLiP · Model lab", layout="wide")
    st.title("Model lab")
    st.caption("ADHD_DLiP · Pupil-response classification experiments")
    data, cnn = st.tabs(["Data", "Exp: CNN"])
    with data:
        input_dir = _data()
    with cnn:
        _cnn_experiment(input_dir)
