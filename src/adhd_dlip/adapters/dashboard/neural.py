"""Shared Keras experiment controls for the research dashboard."""

from pathlib import Path

import streamlit as st

from adhd_dlip.adapters.dashboard.data import _fingerprint
from adhd_dlip.adapters.dashboard.monitor import TrainingMonitor
from adhd_dlip.adapters.dashboard.parameters import (
    CONFIG_TYPES,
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
from adhd_dlip.services.experiments.reports import parameter_label
from adhd_dlip.services.modeling import run_nested_experiment
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_TRIALS,
    DEFAULT_WORKERS,
    effective_workers,
)
from adhd_dlip.services.modeling.keras.config import (
    KerasConfig,
    SearchSpace,
    model_name,
    resolve_search_space,
)
from adhd_dlip.services.modeling.keras.inputs import (
    configure_input_shape,
    validate_cleaned_data,
)


def _experiment_dataset(input_dir: Path, *, key: str) -> tuple[Path, str]:
    """Select and validate cleaned trial data without repeating its statistics."""
    st.subheader("Dataset")
    input_dir = Path(
        st.text_input(
            "Cleaned dataset",
            str(input_dir),
            key=f"{key}_dataset",
        )
    ).expanduser()
    if not all((input_dir / name).is_file() for name in ("X.npy", "trials.parquet")):
        st.info(
            "Choose a cleaned dataset, or use the Data tab to prepare and clean it."
        )
    else:
        try:
            fingerprint = _fingerprint(input_dir)
            validate_cleaned_data(input_dir)
            st.caption(
                "Numeric trial × sample heatmaps, fixed −4 to +4 scale, "
                "and a missingness channel; padded trial rows are marked missing."
                if key == "image_cnn"
                else "Inputs are averaged, standardized per trial, then zero-filled."
            )
            return input_dir, fingerprint
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Cannot use this dataset: {error}")
    return input_dir, ""


def _configuration(
    input_dir: Path, fingerprint: str, *, key: str, prefix: str
) -> tuple[KerasConfig, SearchSpace, int, int] | None:
    """One reactive configuration drives record lookup and the next action."""
    defaults = CONFIG_TYPES[key]
    choices = parameter_controls(input_dir if fingerprint else None, key=key)
    controls = st.expander("Run settings").columns(
        4 if any(row["Tune"] for row in choices) else 3
    )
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
    workers = controls[-1].number_input(
        "Outer-fold workers",
        min_value=1,
        value=DEFAULT_WORKERS,
        key=f"{prefix}_workers",
        help=(
            "Separate processes for independent outer folds, capped by folds and CPUs. "
            "Use 1 for sequential execution. Matching saved runs can still be reused."
        ),
    )
    try:
        parameters, space = selected_parameters(choices)
        config = defaults(**parameters, epochs=int(epochs), random_state=int(seed))
        if fingerprint:
            config = configure_input_shape(input_dir, config)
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
    return config, space, trials, int(workers)


def _nested_experiment(input_dir: Path, fingerprint: str, *, key: str) -> None:
    """Reuse a matching whole protocol; tune only inside its outer training folds."""
    prefix = f"{key}_nested"
    model = model_name(CONFIG_TYPES[key]())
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
    config, space, trials, workers = selected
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
    fits = outer_folds * (trials * inner_folds + 1)
    tuned = ", ".join(parameter_label(name).lower() for name in space)
    candidates = f"{trials} trials" if space else "1 configuration"
    st.markdown(
        f"**Run plan:** {f'tunes {tuned}' if space else 'all parameters fixed'} · "
        f"{outer_folds} outer folds × {candidates} × {inner_folds} inner folds, "
        f"plus one refit per outer fold = {fits} model fits · "
        f"up to {effective_workers(workers, outer_folds)} outer folds at once."
    )
    if st.button(label, key=f"run_{prefix}"):
        monitor = TrainingMonitor(
            tuned=bool(space), n_layers=config.n_layers, fits=fits
        )
        try:
            with st.spinner("Running nested cross-validation…"):
                run = run_nested_experiment(
                    input_dir,
                    config=config,
                    outer_folds=outer_folds,
                    inner_folds=inner_folds,
                    n_trials=trials,
                    workers=workers,
                    search_space=space,
                    on_progress=monitor,
                )
                save_nested_cv_run(run, output_dir)
            st.session_state[f"latest_{key}_nested_run"] = run.run_id
            st.rerun()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            monitor.clear()
            st.error(f"Nested-CV experiment failed: {error}")


def render_neural_experiment(input_dir: Path, *, key: str) -> None:
    """Shared nested-CV controls for Keras participant classifiers."""
    input_dir, fingerprint = _experiment_dataset(input_dir, key=key)
    _nested_experiment(input_dir, fingerprint, key=key)
