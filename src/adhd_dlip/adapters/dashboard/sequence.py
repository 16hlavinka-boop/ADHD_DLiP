"""Sequence views for the research dashboard."""

from pathlib import Path
from typing import Any

import streamlit as st

from adhd_dlip.adapters.dashboard.results import (
    _run_storage,
    _show_latest_nested_cv_run,
)
from adhd_dlip.services.data.provenance import (
    dataset_fingerprint,
)
from adhd_dlip.services.experiments import save_nested_cv_run
from adhd_dlip.services.modeling import run_nested_experiment
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_TRIALS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    LSTMConfig,
    TrialPooling,
)
from adhd_dlip.services.modeling.keras.inputs import validate_cleaned_data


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
            st.caption("Inputs are averaged, standardized per trial, then zero-filled.")
            return input_dir, fingerprint
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot use this dataset: {error}")
    return input_dir, ""


def _experiment_settings(*, key: str) -> dict[str, Any]:
    defaults = CNNConfig if key == "cnn" else LSTMConfig
    controls = st.columns(2)
    pooling = controls[0].selectbox(
        "Trial pooling",
        list(TrialPooling),
        index=list(TrialPooling).index(defaults.pooling),
        format_func=lambda value: value.value.capitalize(),
        key=f"{key}_pooling",
        help="Attention learns weights; mean weights all valid trials equally.",
    )
    include_mask = controls[1].checkbox(
        "Include missingness mask",
        value=defaults.include_missingness_mask,
        key=f"{key}_missingness_mask",
        help="Add a channel identifying averaging windows with no observed samples.",
    )
    st.caption("Pooling and missingness settings stay fixed during tuning.")
    return {"pooling": pooling, "include_missingness_mask": include_mask}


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
            "Outer folds",
            min_value=2,
            value=DEFAULT_OUTER_FOLDS,
            key=f"{prefix}_outer_folds",
        )
        inner_folds = fold_controls[1].number_input(
            "Inner folds",
            min_value=2,
            value=DEFAULT_INNER_FOLDS,
            key=f"{prefix}_inner_folds",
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
            value=DEFAULT_TRIALS,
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


def render_sequence_experiment(input_dir: Path, *, key: str) -> None:
    """Shared controls for the CNN and LSTM participant-bag experiments."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key=key)
    settings = _experiment_settings(key=key)
    _nested_experiment(input_dir, fingerprint, key=key, settings=settings)
