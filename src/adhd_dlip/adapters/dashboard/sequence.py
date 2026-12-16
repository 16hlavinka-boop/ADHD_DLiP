"""Sequence views for the research dashboard."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from adhd_dlip.adapters.dashboard.data import _fingerprint
from adhd_dlip.adapters.dashboard.parameters import (
    parameter_controls,
    selected_parameters,
)
from adhd_dlip.adapters.dashboard.results import (
    _run_storage,
    _show_nested_cv_result,
)
from adhd_dlip.services.experiments import (
    find_nested_run,
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.modeling import run_nested_experiment
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_TRIALS,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    LSTMConfig,
    SearchSpace,
    resolve_search_space,
)
from adhd_dlip.services.modeling.keras.inputs import validate_cleaned_data
from adhd_dlip.services.modeling.progress import TrainingProgress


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
            fingerprint = _fingerprint(input_dir)
            validate_cleaned_data(input_dir)
            st.caption("Inputs are averaged, standardized per trial, then zero-filled.")
            return input_dir, fingerprint
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot use this dataset: {error}")
    return input_dir, ""


def _configuration(
    input_dir: Path, fingerprint: str, *, key: str, prefix: str
) -> tuple[CNNConfig | LSTMConfig, SearchSpace, int] | None:
    """One reactive configuration drives record lookup and the next action."""
    defaults = CNNConfig if key == "cnn" else LSTMConfig
    choices = parameter_controls(input_dir if fingerprint else None, key=key)
    controls = st.expander("Run settings").columns(3)
    epochs = controls[0].number_input(
        "Maximum epochs", min_value=1, value=defaults.epochs, key=f"{prefix}_epochs"
    )
    seed = controls[1].number_input(
        "Random seed",
        help="Used for participant splits, parameter search, and training.",
        min_value=0,
        max_value=2**32 - 1,
        value=defaults.random_state,
        key=f"{prefix}_seed",
    )
    try:
        parameters, space = selected_parameters(choices)
        config = defaults(**parameters, epochs=int(epochs), random_state=int(seed))
        if fingerprint:
            config = replace(
                config,
                input_length=np.load(input_dir / "X.npy", mmap_mode="r").shape[1],
            )
        space = resolve_search_space(config, space)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Invalid configuration: {error}")
        return None
    trials = (
        int(
            controls[2].number_input(
                "Optuna trials per outer fold",
                min_value=1,
                value=DEFAULT_TRIALS,
                key=f"{prefix}_trials",
            )
        )
        if space
        else 1
    )
    return config, space, trials


def _nested_experiment(input_dir: Path, fingerprint: str, *, key: str) -> None:
    """Reuse a matching whole protocol; tune only inside its outer training folds."""
    prefix = f"{key}_nested"
    model = "1D CNN" if key == "cnn" else "LSTM"
    st.subheader("Experiment setup")
    output_dir = _run_storage(key=prefix)
    with st.expander("Validation"):
        st.caption(
            "Inner folds select parameters and stopping epochs; "
            "outer participant folds estimate performance."
        )
        controls = st.columns(2)
        outer_folds = int(
            controls[0].number_input(
                "Outer folds",
                min_value=2,
                value=DEFAULT_OUTER_FOLDS,
                key=f"{prefix}_outer_folds",
            )
        )
        inner_folds = int(
            controls[1].number_input(
                "Inner folds",
                min_value=2,
                value=DEFAULT_INNER_FOLDS,
                key=f"{prefix}_inner_folds",
            )
        )
    selected = _configuration(input_dir, fingerprint, key=key, prefix=prefix)
    if selected is None or not fingerprint:
        return
    config, space, trials = selected
    runs, errors = load_nested_cv_runs(output_dir)
    for error in errors:
        st.warning(f"Skipped unreadable nested-CV run: {error}")
    runs.sort(
        key=lambda run: run.run_id == st.session_state.get(f"latest_{key}_nested_run"),
        reverse=True,
    )
    existing = find_nested_run(
        runs,
        config=config,
        search_space=space,
        model=model,
        dataset_id=fingerprint,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        n_trials=trials,
    )
    if existing is not None:
        st.info("Showing the saved nested-CV run for this configuration.")
        _show_nested_cv_result(existing, key=f"{key}-nested-selected")
        label = "Tune and run nested CV again" if space else "Run nested CV again"
    else:
        st.info("No saved nested-CV run matches this configuration.")
        label = "Tune and run nested CV" if space else "Run nested CV"
    if st.button(label, key=f"run_{prefix}"):
        progress = st.empty()
        with progress.container():
            fold_bar = st.progress(0.0, text="Preparing run…")
            trial_bar = st.progress(0.0, text="Waiting for parameter evaluation…")
            fit_caption = st.empty()
            fit_chart = st.empty()
            search_caption = st.empty()
            search_chart = st.empty()
        fit_losses: list[dict[str, float]] = []
        trial_losses: list[dict[str, float]] = []

        def show_progress(event: TrainingProgress) -> None:
            fold_bar.progress(
                event.completed_folds / event.outer_folds,
                text=(
                    f"Outer fold {event.outer_fold}/{event.outer_folds} · "
                    f"{event.message}"
                    + (f" · Epoch {event.epoch}" if event.epoch is not None else "")
                ),
            )
            unit = "Trials" if space else "Configurations"
            trial_bar.progress(
                event.completed_trials / event.trials,
                text=f"{unit} finished: {event.completed_trials}/{event.trials}",
            )
            if event.phase == "fold" and event.completed_folds < event.outer_fold:
                fit_losses.clear()
                fit_chart.empty()
                fit_caption.empty()
                trial_losses.clear()
                search_chart.empty()
                search_caption.empty()
            if event.phase in {"inner_fold", "refit"}:
                fit_losses.clear()
                fit_chart.empty()
                fit_caption.caption(
                    f"Outer fold {event.outer_fold} · {event.message} · Loss per epoch"
                )
            if event.phase == "epoch" and event.epoch is not None:
                fit_losses.append(
                    {
                        "Epoch": event.epoch,
                        "Training loss": event.metrics["loss"],
                        **(
                            {"Validation loss": event.metrics["val_loss"]}
                            if "val_loss" in event.metrics
                            else {}
                        ),
                    }
                )
                chart = (
                    fit_chart.scatter_chart
                    if len(fit_losses) == 1
                    else fit_chart.line_chart
                )
                chart(
                    pd.DataFrame(fit_losses), x="Epoch", y_label="Binary cross-entropy"
                )
            if event.phase == "trial_result" and event.trial is not None:
                loss = event.metrics["validation_loss"]
                candidate_axis = "Trial" if space else "Configuration"
                trial_losses.append(
                    {
                        candidate_axis: event.trial,
                        "Validation loss": loss,
                        "Best so far": min(loss, trial_losses[-1]["Best so far"])
                        if trial_losses
                        else loss,
                    }
                )
                search_caption.caption(
                    f"Outer fold {event.outer_fold} · Mean inner validation loss "
                    "per candidate (lower is better). Pruned candidates have no score."
                )
                chart = (
                    search_chart.scatter_chart
                    if len(trial_losses) == 1
                    else search_chart.line_chart
                )
                chart(
                    pd.DataFrame(trial_losses),
                    x=candidate_axis,
                    y_label="Binary cross-entropy",
                )

        try:
            with st.spinner("Running nested cross-validation…"):
                run = run_nested_experiment(
                    input_dir,
                    config=config,
                    outer_folds=outer_folds,
                    inner_folds=inner_folds,
                    n_trials=trials,
                    search_space=space,
                    on_progress=show_progress,
                )
                save_nested_cv_run(run, output_dir)
            st.session_state[f"latest_{key}_nested_run"] = run.run_id
            st.rerun()
        except (OSError, ValueError, TypeError, KeyError) as error:
            progress.empty()
            st.error(f"Nested-CV experiment failed: {error}")


def render_sequence_experiment(input_dir: Path, *, key: str) -> None:
    """Shared controls for the CNN and LSTM participant-bag experiments."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key=key)
    _nested_experiment(input_dir, fingerprint, key=key)
