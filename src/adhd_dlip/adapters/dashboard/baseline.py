"""Baseline views for the research dashboard."""

from pathlib import Path

import streamlit as st

from adhd_dlip.adapters.dashboard.results import (
    _run_storage,
    _show_latest_baseline_runs,
    _show_latest_nested_cv_run,
)
from adhd_dlip.services.data.provenance import (
    feature_dataset_fingerprint,
)
from adhd_dlip.services.experiments import save_nested_cv_run, save_run
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    FEATURE_DATA_FILENAME,
)
from adhd_dlip.services.modeling import (
    run_baseline_experiment,
    run_nested_baseline_experiment,
)
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
)
from adhd_dlip.services.modeling.sklearn.config import BASELINE_CLASSIFIERS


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


def render_baseline_experiment() -> None:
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
            value=DEFAULT_RANDOM_STATE,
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
                results = run_baseline_experiment(
                    input_dir,
                    classifiers=selected,
                    random_state=int(random_state),
                )
                for classifier, run in results.items():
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
            "Outer folds",
            min_value=2,
            value=DEFAULT_OUTER_FOLDS,
            key="baseline_nested_outer",
        )
        inner_folds = fold_controls[1].number_input(
            "Inner folds",
            min_value=2,
            value=DEFAULT_INNER_FOLDS,
            key="baseline_nested_inner",
        )
        random_state = st.number_input(
            "Split seed",
            min_value=0,
            max_value=2**32 - 1,
            value=DEFAULT_RANDOM_STATE,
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
                results = run_nested_baseline_experiment(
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
