"""Comparison views for the research dashboard."""

from pathlib import Path

import streamlit as st

from adhd_dlip.services.experiments import (
    compare_runs,
    folds_paired,
    load_nested_cv_runs,
)
from adhd_dlip.services.experiments.api_evaluation import load_api_runs
from adhd_dlip.services.experiments.comparison import ComparisonRun, prediction_coverage
from adhd_dlip.services.experiments.reports import (
    differences_table,
    metric_ranking,
    ranking_chart,
)


def render_comparison() -> None:
    output_dir = Path(
        st.text_input("Run records directory", "results", key="compare_output")
    ).expanduser()
    nested_runs, errors = load_nested_cv_runs(output_dir)
    api_runs, api_errors = load_api_runs(output_dir)
    runs: list[ComparisonRun] = sorted(
        [*nested_runs, *api_runs], key=lambda run: run.created_at, reverse=True
    )
    errors.extend(api_errors)
    for error in errors:
        st.warning(f"Skipped unreadable run: {error}")
    if not runs:
        st.info("Save complete outer-fold experiments to compare them here.")
        return
    groups: dict[str, list[str]] = {}
    for run in runs:
        groups.setdefault(run.source_key, []).append(Path(run.dataset_path).name)

    def group_label(key: str) -> str:
        names = ", ".join(sorted(set(groups[key])))
        return f"{names} · {len(groups[key])} runs · {key[:8]}"

    group = st.selectbox(
        "Source data",
        list(groups),
        format_func=group_label,
        key="compare_group",
    )
    compatible = {run.run_id: run for run in runs if run.source_key == group}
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
        "Runs on the same source data, participants, and labels. Scores are fold "
        "means; SD columns show sample standard deviations. ROC curves pool "
        "out-of-fold predictions."
    )
    st.caption(
        "LLM runs use the latest valid response per fold with matching settings. "
        "All outer folds must be available; references are never scored."
    )
    if len(selected) < 2:
        st.info("Select at least two saved runs.")
        return
    chosen = [compatible[key] for key in selected]
    if any(prediction_coverage(run) < 1 for run in chosen):
        st.warning(
            "Some LLM predictions are unanswered. Accuracy and balanced accuracy "
            "count them as failures. ROC-AUC and ROC curves require full coverage; "
            "rankings omit unavailable metrics."
        )
    if not folds_paired(chosen):
        st.warning(
            "Outer folds differ between runs, so scores are not paired per fold; "
            "small differences may come from the splits."
        )
    table, figure = compare_runs(chosen)
    st.dataframe(
        table.style.format(
            {
                "Accuracy": "{:.1%}",
                "Balanced accuracy": "{:.1%}",
                "ROC-AUC": "{:.3f}",
                "Accuracy SD": "{:.1%}",
                "Balanced accuracy SD": "{:.1%}",
                "ROC-AUC SD": "{:.3f}",
                "Coverage": "{:.1%}",
            },
            na_rep="—",
        ),
        hide_index=True,
    )
    st.download_button(
        "Download comparison", table.to_csv(index=False), "comparison.csv", "text/csv"
    )
    st.subheader("Ranking")
    metric = st.radio(
        "Metric",
        list(chosen[0].metrics_summary),
        index=list(chosen[0].metrics_summary).index("ROC-AUC"),
        horizontal=True,
        key="compare_ranking_metric",
    )
    st.vega_lite_chart(metric_ranking(chosen, metric), ranking_chart(metric))
    st.caption(
        "Runs ranked by outer-fold mean; bars span ± 1 sample SD. Heavily "
        "overlapping bars mean the ranking may not hold on other splits."
    )
    st.plotly_chart(figure)
    st.subheader("Differences")
    differences = differences_table(chosen)
    if differences.empty:
        st.caption("All recorded settings match.")
    else:
        st.dataframe(differences, hide_index=True)
        st.caption("Settings that differ between the selected runs.")
