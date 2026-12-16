"""Data views for the research dashboard."""

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.services.data import (
    InspectionReport,
    clean_dataset,
    inspect_dataset,
    prepare_dataset,
    prepare_image_dataset,
)
from adhd_dlip.services.data.heatmaps import HEATMAP_ROW_SEED, row_order_seeds
from adhd_dlip.services.data.images import IMAGE_MANIFEST, image_directory
from adhd_dlip.services.data.provenance import (
    dataset_fingerprint,
    feature_dataset_fingerprint,
)
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    FEATURE_DATA_FILENAME,
    prepare_feature_dataset,
    summarize_feature_dataset,
)


@st.cache_data(show_spinner=False)
def _feature_summary(directory: str, fingerprint: str) -> dict[str, int]:
    """The content fingerprint invalidates the cached summary when files change."""
    return summarize_feature_dataset(Path(directory))


@st.cache_data(show_spinner=False)
def _inspect(directory: str, fingerprint: str) -> InspectionReport:
    """The content fingerprint invalidates cached inspection when files change."""
    return inspect_dataset(Path(directory))


@st.cache_data(show_spinner=False)
def _cached_fingerprint(
    directory: str, file_state: tuple[tuple[int, int, int], ...]
) -> str:
    """Share content hashing across tabs until file sizes or timestamps change."""
    return dataset_fingerprint(Path(directory))


def _fingerprint(directory: Path) -> str:
    stats = [(directory / name).stat() for name in ("X.npy", "trials.parquet")]
    state = tuple((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) for stat in stats)
    return _cached_fingerprint(str(directory.resolve()), state)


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


def render_data() -> Path:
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
                st.session_state["image_input"] = str(cleaned_dir)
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
            try:
                summary = _feature_summary(
                    str(feature_output.resolve()),
                    feature_dataset_fingerprint(feature_output),
                )
                st.table(pd.Series(summary, name="Feature dataset"))
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Cannot summarize {feature_output}: {error}")

    with st.expander("Prepare LLM images"):
        image_input = Path(
            st.text_input(
                "Pupil dataset",
                str(cleaned_dir),
                key="image_input",
            )
        ).expanduser()
        row_seed = int(
            st.number_input(
                "Row-order seed",
                min_value=0,
                max_value=2**32 - 1,
                value=HEATMAP_ROW_SEED,
                key="image_row_seed",
                help=(
                    "Shuffle independent trial rows per participant; "
                    "preserve samples within trials."
                ),
            )
        )
        check_orders = st.checkbox(
            "Prepare three row orders for a sensitivity check", key="image_check_orders"
        )
        seeds = row_order_seeds(row_seed) if check_orders else (row_seed,)
        directory = image_directory(image_input, row_order_seed=row_seed)
        st.caption(
            f"Saves annotation-free heatmaps and metadata to `{directory}`. "
            f"Row-order seeds: {', '.join(map(str, seeds))}. "
            "Matching images are reused."
        )
        if st.button(
            "Prepare images",
            key="prepare_images",
            disabled=not all(
                (image_input / name).is_file() for name in ("X.npy", "trials.parquet")
            ),
        ):
            try:
                progress = st.progress(0.0, text="Preparing participant images…")

                for seed in seeds:

                    def image_progress(
                        done: int, total: int, *, number: int = seed
                    ) -> None:
                        progress.progress(
                            done / total,
                            text=f"Row seed {number}: prepared {done}/{total} images",
                        )

                    prepare_image_dataset(
                        image_input,
                        row_order_seed=seed,
                        progress_callback=image_progress,
                    )
                st.session_state["api_dataset"] = str(image_input)
                st.session_state["api_row_seed"] = row_seed
                st.success("Images saved. Preview and run folds in Exp: LLM.")
            except ModuleNotFoundError:
                st.error("Install image dependencies with uv sync --all-extras.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                st.error(f"Image preparation failed: {error}")
        if (directory / IMAGE_MANIFEST).is_file():
            st.caption(f"Saved images: `{directory}`")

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
                report = _inspect(str(path.resolve()), _fingerprint(path))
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
