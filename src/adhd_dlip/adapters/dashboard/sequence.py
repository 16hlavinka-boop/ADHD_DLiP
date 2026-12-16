"""Sequence views for the research dashboard."""

from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.adapters.dashboard.results import (
    _run_storage,
    _show_latest_nested_cv_run,
    _show_latest_run,
)
from adhd_dlip.services.data.provenance import (
    dataset_fingerprint,
)
from adhd_dlip.services.experiments import (
    TuningResult,
    compatible_tunings,
    load_tunings,
    record_json,
    save_nested_cv_run,
    save_run,
    save_tuning,
)
from adhd_dlip.services.modeling import (
    run_experiment,
    run_nested_experiment,
    tune_experiment,
)
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_TRIALS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    CNNSearchSpace,
    LSTMConfig,
    LSTMSearchSpace,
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


def _parameter_tuning(
    input_dir: Path,
    fingerprint: str,
    *,
    key: str,
    model: str,
    settings: dict[str, Any],
) -> TuningResult | None:
    defaults = CNNConfig if key == "cnn" else LSTMConfig
    space = CNNSearchSpace() if key == "cnn" else LSTMSearchSpace()
    directory = Path("tuning")
    with st.expander("Tune and save parameters"):
        st.caption("Tuning files: `tuning/`.")
        with st.form(f"{key}_tuning"):
            controls = st.columns(3)
            epochs = controls[0].number_input(
                "Maximum epochs per trial",
                min_value=1,
                value=defaults.epochs,
                key=f"{key}_tune_epochs",
            )
            seed = controls[1].number_input(
                "Split and training seed",
                min_value=0,
                max_value=2**32 - 1,
                value=defaults.random_state,
                key=f"{key}_tune_seed",
            )
            trials = controls[2].number_input(
                "Optuna trials", min_value=1, value=DEFAULT_TRIALS, key=f"{key}_trials"
            )
            factors = "/".join(map(str, space.subsample_factor))
            st.caption(
                f"Search subsampling factors {factors} and model parameters "
                "on validation. "
                "Run the experiment separately."
            )
            submitted = st.form_submit_button(
                "Tune and save", disabled=not fingerprint, key=f"tune_{key}"
            )
        if submitted:
            try:
                with st.spinner("Searching parameters on validation participants…"):
                    result = tune_experiment(
                        input_dir,
                        config=defaults(
                            **{
                                **settings,
                                "epochs": int(epochs),
                                "random_state": int(seed),
                            }
                        ),
                        n_trials=int(trials),
                        search_space=space,
                    )
                    save_tuning(result, directory)
                st.session_state[f"{key}_parameters"] = result.tuning_id
                st.success(f"Tuning saved: {result.tuning_id}")
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Tuning failed: {error}")
    results, errors = load_tunings(directory)
    for issue in errors:
        st.warning(f"Skipped unreadable tuning result: {issue}")
    matching: dict[str, TuningResult] = {}
    rejected: dict[str, list[str]] = {}
    if fingerprint:
        try:
            matching, rejected = compatible_tunings(
                results,
                input_dir,
                model=model,
                dataset_id=fingerprint,
                settings=settings,
            )
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"Cannot check saved parameters: {error}")
    if rejected:
        with st.expander("Unavailable saved parameters"):
            for tuning_id, reasons in rejected.items():
                st.write(f"{tuning_id}: {' '.join(reasons)}")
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
                record_json(selected_result),
                f"{selected_result.tuning_id}.json",
                "application/json",
                key=f"{key}_download_tuning",
            )
    return selected_result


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
    defaults = CNNConfig if key == "cnn" else LSTMConfig
    model = "1D CNN" if key == "cnn" else "LSTM"
    input_dir, fingerprint = _experiment_dataset(input_dir, key=key)
    validation = st.radio(
        "Validation",
        ["Single split", "Nested CV"],
        horizontal=True,
        key=f"{key}_validation",
    )
    settings = _experiment_settings(key=key)
    if validation == "Nested CV":
        _nested_experiment(input_dir, fingerprint, key=key, settings=settings)
        return

    st.subheader("New experiment")
    st.caption(
        "60/20/20 participant split, stratified by diagnosis. "
        "Each participant's trials form one bag; trial features are pooled "
        "for one participant-level prediction."
    )
    output_dir = _run_storage(key=key)
    tuning = _parameter_tuning(
        input_dir, fingerprint, key=key, model=model, settings=settings
    )
    with st.form(f"{key}_training"):
        if tuning is None:
            controls = st.columns(4)
            epochs = controls[0].number_input(
                "Maximum epochs",
                min_value=1,
                value=defaults.epochs,
                key=f"{key}_epochs",
            )
            batch_size = controls[1].number_input(
                "Participants per batch",
                min_value=1,
                value=defaults.batch_size,
                key=f"{key}_batch_size",
            )
            seed = controls[2].number_input(
                "Split and training seed",
                min_value=0,
                max_value=2**32 - 1,
                value=defaults.random_state,
                key=f"{key}_seed",
            )
            factor = controls[3].number_input(
                "Subsample factor",
                min_value=1,
                value=defaults.subsample_factor,
                key=f"{key}_subsample_factor",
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
            "Run experiment", disabled=not fingerprint, key=f"run_{key}"
        )
    if submitted:
        try:
            with st.spinner("Training and evaluating on held-out participants…"):
                run = run_experiment(
                    input_dir,
                    config=defaults(**parameters),
                    tuning=tuning,
                )
                save_run(run, output_dir)
            st.session_state[f"latest_{key}_run"] = run.run_id
            st.success("Experiment completed and saved.")
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Experiment failed: {error}")

    _show_latest_run(output_dir, fingerprint, key=key)
