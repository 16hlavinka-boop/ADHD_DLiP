"""Baseline views for the research dashboard."""

import json
from pathlib import Path
from typing import Any

import streamlit as st

from adhd_dlip.adapters.dashboard.results import (
    _run_storage,
    _show_nested_cv_result,
)
from adhd_dlip.services.data.provenance import (
    feature_dataset_fingerprint,
)
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    compare_runs,
    find_baseline_run,
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    FEATURE_DATA_FILENAME,
)
from adhd_dlip.services.modeling import run_nested_baseline_experiment
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
)
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    DEFAULT_BASELINE_GRIDS,
    BaselineGrid,
)
from adhd_dlip.services.modeling.sklearn.tune import baseline_search_space


def _baseline_dataset() -> tuple[Path, str]:
    st.subheader("Dataset")
    input_dir = Path(
        st.text_input(
            "Feature dataset",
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


def _parse_value(text: str) -> Any:
    """Numbers and booleans as JSON; anything else stays text, e.g. scale."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _grid_controls(classifiers: tuple[str, ...]) -> dict[str, BaselineGrid]:
    """Edit candidate values per hyperparameter; every combination is tried."""
    grids: dict[str, BaselineGrid] = {}
    with st.expander("Hyperparameter grids"):
        st.caption("Comma-separated candidate values; every combination is tried.")
        for classifier in classifiers:
            st.markdown(f"**{BASELINE_CLASSIFIERS[classifier]}**")
            grid = DEFAULT_BASELINE_GRIDS[classifier]
            columns = st.columns(len(grid))
            grids[classifier] = {}
            for column, (name, values) in zip(columns, grid.items(), strict=True):
                text = column.text_input(
                    name,
                    ", ".join(map(str, values)),
                    key=f"baseline_grid_{classifier}_{name}",
                )
                parsed = [
                    _parse_value(part.strip())
                    for part in text.split(",")
                    if part.strip()
                ]
                if not parsed:
                    raise ValueError(f"Provide at least one value for {name}.")
                grids[classifier][name] = parsed
    return grids


def render_baseline_experiment() -> None:
    """Render nested-CV controls for hand-engineered baselines."""
    input_dir, fingerprint = _baseline_dataset()
    _nested_baseline_experiment(input_dir, fingerprint)


def _nested_baseline_experiment(input_dir: Path, fingerprint: str) -> None:
    """Reuse matching protocols; tune each classifier inside outer training folds."""
    st.subheader("Experiment setup")
    output_dir = _run_storage(key="baseline_nested")
    with st.expander("Validation"):
        st.caption(
            "Inner folds select classifier hyperparameters by ROC-AUC; outer "
            "participant folds estimate performance."
        )
        controls = st.columns(2)
        outer_folds = int(
            controls[0].number_input(
                "Outer folds",
                min_value=2,
                value=DEFAULT_OUTER_FOLDS,
                key="baseline_nested_outer",
            )
        )
        inner_folds = int(
            controls[1].number_input(
                "Inner folds",
                min_value=2,
                value=DEFAULT_INNER_FOLDS,
                key="baseline_nested_inner",
            )
        )
    classifiers = tuple(
        st.multiselect(
            "Classifiers",
            options=list(BASELINE_CLASSIFIERS),
            default=list(BASELINE_CLASSIFIERS),
            format_func=lambda classifier: BASELINE_CLASSIFIERS[classifier],
            key="baseline_classifiers",
        )
    )
    with st.expander("Run settings"):
        random_state = int(
            st.number_input(
                "Random seed",
                help="Used for participant splits and classifier fitting.",
                min_value=0,
                max_value=2**32 - 1,
                value=DEFAULT_RANDOM_STATE,
                key="baseline_nested_seed",
            )
        )
    if not classifiers:
        st.warning("Select at least one classifier.")
        return
    try:
        grids = _grid_controls(classifiers)
    except ValueError as error:
        st.error(f"Invalid grid: {error}")
        return
    if not fingerprint:
        return
    runs, errors = load_nested_cv_runs(output_dir)
    for problem in errors:
        st.warning(f"Skipped unreadable nested-CV run: {problem}")
    matches = {
        classifier: find_baseline_run(
            runs,
            classifier=classifier,
            dataset_id=fingerprint,
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            random_state=random_state,
            grid=grids[classifier],
        )
        for classifier in classifiers
    }
    missing = [BASELINE_CLASSIFIERS[c] for c, run in matches.items() if run is None]
    if missing:
        st.info(f"No saved nested-CV run matches this setup for: {', '.join(missing)}.")
    else:
        st.info("Showing the saved nested-CV runs for this setup.")
    candidates = {
        classifier: len(baseline_search_space(classifier, grid=grids[classifier]))
        for classifier in classifiers
    }
    fits = sum(outer_folds * (count * inner_folds + 1) for count in candidates.values())
    st.markdown(
        f"**Run plan:** {len(classifiers)} classifier(s) · {outer_folds} outer folds "
        f"× {'/'.join(map(str, candidates.values()))} grid candidates × "
        f"{inner_folds} inner folds, plus one refit per outer fold = {fits} fits."
    )
    label = "Run nested CV" if missing else "Run nested CV again"
    if st.button(label, key="run_baseline_nested"):
        progress = st.progress(0.0, text="Preparing run…")
        try:
            # One classifier at a time: progress per classifier, saved as it ends.
            for index, classifier in enumerate(classifiers):
                progress.progress(
                    index / len(classifiers),
                    text=f"{BASELINE_CLASSIFIERS[classifier]} · "
                    f"{index + 1}/{len(classifiers)}",
                )
                results = run_nested_baseline_experiment(
                    input_dir,
                    classifiers=(classifier,),
                    outer_folds=outer_folds,
                    inner_folds=inner_folds,
                    random_state=random_state,
                    parameter_grids={classifier: grids[classifier]},
                )
                save_nested_cv_run(results[classifier], output_dir)
            st.rerun()
        except (OSError, ValueError, KeyError) as error:
            progress.empty()
            st.error(f"Nested-CV experiment failed: {error}")
    _show_baseline_results([run for run in matches.values() if run is not None])


def _show_baseline_results(runs: list[NestedCVRunResult]) -> None:
    """Compare classifiers at a glance, with each one's details in its own tab."""
    if not runs:
        return
    if len(runs) >= 2:
        st.subheader("Classifier comparison")
        table, roc = compare_runs(runs)
        metrics = [name for name in runs[0].metrics_summary]
        columns = ["Model", "Trials per fold"] + [
            column for name in metrics for column in (name, f"{name} SD")
        ]
        st.dataframe(table[columns], hide_index=True)
        st.caption(
            "Outer-fold means and sample standard deviations; ROC curves pool "
            "out-of-fold predictions. Trials per fold is the grid size."
        )
        st.plotly_chart(roc)
    if len(runs) == 1:
        _show_nested_cv_result(runs[0], key=f"baseline-nested-{runs[0].model}")
        return
    for tab, run in zip(st.tabs([run.model for run in runs]), runs, strict=True):
        with tab:
            _show_nested_cv_result(run, key=f"baseline-nested-{run.model}")
