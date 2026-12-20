"""The finished report: the data, each model, and the comparison."""

import base64
from collections.abc import Mapping, Sequence
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import mean
from textwrap import shorten
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.parquet as pq

from adhd_dlip.adapters.notebook import html
from adhd_dlip.services.data.images import image_directory
from adhd_dlip.services.data.inspection import (
    InspectionReport,
    inspect_dataset,
    plot_inspections,
    summary_table,
)
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    compare_runs,
    effects,
    reports,
)
from adhd_dlip.services.experiments.api import api_response_rows
from adhd_dlip.services.experiments.api_evaluation import APIRun
from adhd_dlip.services.experiments.architecture import architecture_blocks
from adhd_dlip.services.experiments.derived import combine_splits
from adhd_dlip.services.experiments.evaluation import (
    EvaluationRun,
    evaluate_predictions,
)
from adhd_dlip.services.features import (
    summarize_feature_dataset,
)
from adhd_dlip.services.modeling.sklearn.importance import feature_importance

type Run = NestedCVRunResult | EvaluationRun

HEATMAP_CAPTION = (
    "One row per trial, shuffled; time runs left to right. Yellow is a large pupil "
    "and purple a small one (-4 to +4); gray is missing."
)


def show_data(prepared: Path, cleaned: Path, features: Path) -> None:
    """The Data tab: one summary of all datasets and the missingness plots."""
    inspections: dict[str, InspectionReport] = {
        "Before cleaning": inspect_dataset(prepared),
        "After cleaning": inspect_dataset(cleaned),
    }
    summary = pd.DataFrame(
        {label: summary_table(report) for label, report in inspections.items()}
    )
    for name, value in summarize_feature_dataset(features).items():
        if name.startswith("Features"):
            summary.loc[name] = ["", value]
    html.show(
        html.table(summary.T, index=True, wrap=True)
        + html.plotly(plot_inspections(inspections))
    )


def _heatmap(folder: Path, subject_id: int, css_class: str = "") -> str:
    """A participant's saved PNG: the exact image the LLMs receive."""
    data = base64.b64encode((folder / f"{subject_id}.png").read_bytes()).decode()
    return f'<img class="{css_class}" src="data:image/png;base64,{data}">'


def show_heatmaps(cleaned: Path) -> None:
    """The first ADHD and the first non-ADHD participant's heatmaps side by side."""
    trials = pq.read_table(
        cleaned / "trials.parquet", columns=["subject_id", "adhd_label"]
    ).to_pandas()
    first = trials.groupby("adhd_label")["subject_id"].min()
    folder = image_directory(cleaned)
    html.show(
        html.columns(
            *(
                _heatmap(folder, first[label], "heatmap")
                + html.caption(f"Participant {first[label]} ({group})")
                for label, group in ((1, "ADHD"), (0, "Non-ADHD"))
            )
        )
        + html.caption(HEATMAP_CAPTION)
    )


def _learning_curves(run: NestedCVRunResult) -> str:
    """The dashboard's learning curves with its outer-fold selector.

    A search opens on the selected trial; every trial remains one click away.
    """
    unit = reports.candidate_unit(run)
    rows = pd.concat(
        [
            reports.learning_curves(run, fold.outer_fold).assign(
                **{
                    "Outer fold": fold.outer_fold,
                    "Selected": lambda curves, best=fold.study["best_trial"] + 1: (
                        curves["Line"].isin([f"Trial {best}", "Refit"])
                    ),
                }
            )
            for fold in run.folds
        ]
    )
    folds = [fold.outer_fold for fold in run.folds]
    params: list[dict[str, Any]] = [
        {
            "name": "fold",
            "value": folds[0],
            "bind": {"input": "select", "options": folds, "name": "Outer fold"},
        }
    ]
    transforms: list[dict[str, Any]] = [{"filter": "datum['Outer fold'] == fold"}]
    refits = run.parameters["refits"]
    caption = "Solid: validation; dotted: training; thick: refit on all training"
    caption += f" (first of {refits})." if refits > 1 else "."
    spec = reports.loss_chart()
    limit = rows["Loss"].quantile(0.99)
    if unit == "Trial":
        shown = ["Selected trial", "All trials"]
        params.append(
            {
                "name": "shown",
                "value": shown[0],
                "bind": {"input": "radio", "options": shown, "name": "Show"},
            }
        )
        transforms.append({"filter": "shown == 'All trials' || datum.Selected"})
        limit = max(limit, rows.loc[rows["Selected"], "Loss"].max())
    if limit < rows["Loss"].max():
        spec["mark"] = {**spec["mark"], "clip": True}
        spec["encoding"]["y"]["scale"] = {"zero": False, "domainMax": limit}
        caption += f" Losses above {limit:.2f} are cropped."
    # One row per curve; repeating its labels for every epoch bloats the page.
    points = ["Epoch", "Loss"]
    labels = [column for column in rows if column not in points]
    curves = (
        rows.round({"Loss": 4})
        .groupby(labels, sort=False)[points]
        .agg(list)
        .reset_index()
    )
    transforms.append({"flatten": points})
    return html.vega(
        spec | {"params": params, "transform": transforms}, curves
    ) + html.caption(caption)


def _confusion(run: Run) -> str:
    figure = reports.confusion_figure(reports.pooled_confusion(run))
    return html.plotly(figure) + html.caption(
        "Held-out participants pooled over outer folds."
    )


def _run_details(run: Run) -> str:
    settings = pd.DataFrame(
        reports.run_settings(run).items(), columns=["Setting", "Value"]
    )
    return html.section("Run details", html.table(settings, wrap=True))


def _answers(run: APIRun) -> str:
    """What the LLM saw and what it answered for every held-out participant."""
    references = [
        image
        for image in run.responses[0].request["images"]
        if image["role"] == "reference"
    ]
    folder = image_directory(
        Path(run.dataset_path), row_order_seed=run.parameters["row_order_seed"]
    )
    images = []
    for label, group in ((1, "ADHD"), (0, "Non-ADHD")):
        for image in [image for image in references if image["label"] == label][:2]:
            images.append(
                f"<div>{_heatmap(folder, image['subject_id'])}"
                f"{html.caption(group)}</div>"
            )
    answers = pd.DataFrame(api_response_rows(run.responses)).drop(columns="status")
    answers.columns = [name.replace("_", " ").capitalize() for name in answers]
    return "".join(
        [
            html.section(
                "Example reference images",
                f'<div class="columns">{"".join(images)}</div>',
                html.caption(HEATMAP_CAPTION),
            ),
            html.section(
                "Answers",
                html.table(
                    answers.rename(columns={"Adhd score": "ADHD score"}), wrap=True
                ),
                html.caption(
                    "Groups: ADHD = 1, non-ADHD = 0. Scores are uncalibrated."
                ),
            ),
        ]
    )


def _evaluation_view(run: EvaluationRun) -> str:
    """A run without its own search: scores, confusion, and settings."""
    folds = pd.DataFrame(
        [
            {
                "Outer fold": fold.outer_fold,
                "Test participants": len(fold.test_subjects),
                **fold.metrics,
            }
            for fold in run.folds
        ]
    )
    return "".join(
        [
            html.columns(
                html.table(folds, _score_formats(folds)), _confusion(run), "folds"
            ),
            _answers(run) if isinstance(run, APIRun) else "",
            _run_details(run),
        ]
    )


def _refit_caption(run: NestedCVRunResult) -> str:
    """How far the averaged predictions are from a single training."""
    scores = [
        evaluate_predictions(
            np.asarray(fold.y_true), np.asarray(probabilities, dtype=np.float64)
        )[0]["ROC-AUC"]
        for fold in run.folds
        for probabilities in fold.refit_probs
    ]
    return html.caption(
        f"Predictions average {run.parameters['refits']} refits that differ only in "
        f"their random seed; a single refit scores {mean(scores):.3f} ROC-AUC on "
        "average."
    )


def _nested_view(run: NestedCVRunResult) -> str:
    """One run as in the dashboard: scores, search, parameters, and curves."""
    parts = [
        html.columns(
            html.table(reports.fold_table(run), wrap=True), _confusion(run), "folds"
        ),
        "" if run.grid_search else _refit_caption(run),
        html.section(
            "Selected parameters per fold",
            html.table(reports.selected_parameter_table(run)),
        ),
        html.section(
            "Candidates per fold",
            html.table(reports.candidate_table(run)),
            html.caption(
                "✓ marks the configuration each outer fold refitted and tested."
                + (
                    ""
                    if run.grid_search
                    else " Pruned candidates were invalid combinations and were "
                    "not fitted."
                )
            ),
        ),
    ]
    if not run.grid_search:
        if run.parameters["search_space"]:
            parts.append(
                html.section(
                    "Search progress",
                    html.vega(
                        reports.search_chart(reports.candidate_unit(run)),
                        reports.search_progress(run),
                    ),
                )
            )
        parts.append(html.section("Learning curves", _learning_curves(run)))
    return "".join([*parts, _run_details(run)])


def _score_formats(table: pd.DataFrame) -> dict[str, str]:
    percent = ("Accuracy", "Balanced accuracy", "Consistency", "Coverage")
    return {
        column: "{:.1%}" if column.startswith(percent) else "{:.3f}"
        for column in table
        if column.startswith((*percent, "ROC-AUC", "Split "))
    }


def _score_row(run: Run) -> dict[str, str]:
    """Outer-fold mean ± sample SD of every metric, as text."""
    row = {
        name: f"{average:.3f} ± {spread:.3f}"
        if name == "ROC-AUC"
        else f"{average:.1%} ± {spread:.1%}"
        for name, (average, spread) in run.metrics_summary.items()
    }
    if "Consistency" in run.folds[0].metrics:
        # How often an LLM gave both images of a participant the same group.
        row["Consistency"] = (
            f"{mean(fold.metrics['Consistency'] for fold in run.folds):.1%}"
        )
    return row


def _architecture(runs: Sequence[NestedCVRunResult]) -> str:
    """The network as a row of blocks; a dashed frame holds what every trial passes."""
    blocks = architecture_blocks(runs)
    trained = f'style="background:{reports.trained_color()}"'
    steps = []
    for shared, group in groupby(blocks, key=lambda block: block.per_trial):
        row = "<span>→</span>".join(
            f'<div class="step" {trained if block.trained else ""}>'
            f"<b>{html.link(block.title, block.url)}</b>"
            f"{'<br>'.join(map(escape, block.details))}"
            "</div>"
            for block in group
        )
        steps.append(f'<div class="shared">{row}</div>' if shared else row)
    caption = (
        "Purple steps have weights that are trained here; white steps have none. "
        if any(block.trained for block in blocks)
        else "The network is pretrained and not trained further. "
    )
    if any(block.per_trial for block in blocks):
        caption += "The dashed frame is repeated for every trial. "
    folds = sum(len(run.folds) for run in runs)
    return (
        "<h3>Architecture</h3>"
        f'<div class="network">{"<span>→</span>".join(steps)}</div>'
        + html.caption(
            f"{caption}Values are those chosen in the {folds} outer folds; "
            "× counts folds."
        )
    )


def _parameters(runs: Sequence[NestedCVRunResult]) -> str:
    """What each tuned parameter changes."""
    score = "higher the ROC-AUC" if runs[0].grid_search else "lower the validation loss"
    return html.section(
        "Parameters",
        html.plotly(effects.effects_figure(effects.parameter_effects(runs))),
        html.caption(
            f"How much {score} on the inner folds is than for the median setting of "
            "the same outer fold. Parameters that change most come first."
        ),
    )


def _prompt(run: Run) -> str:
    """The text an LLM got with the images."""
    proxy = html.link("UvA AI proxy", "https://github.com/immischein/UvA-AI-proxy")
    return (
        f'<h3>Prompt</h3><div class="prompt">{escape(run.parameters["prompt"])}</div>'
        + html.caption(
            "Sent with the images of 40 labeled training participants and of the "
            f"held-out participants, through the {proxy}."
        )
    )


def show_model(splits: Sequence[Run]) -> None:
    """One model: its scores over all splits, with each split's details folded away."""
    rows = {str(number): run for number, run in enumerate(splits, start=1)}
    rows["All"] = combine_splits(splits)
    table = pd.DataFrame(
        [{"Split": split} | _score_row(run) for split, run in rows.items()]
    )
    caption = "Mean ± sample standard deviation across outer folds."
    plots = "Confusion matrix: share of the actual group, mean ± SD across splits."
    tuned = [run for run in splits if isinstance(run, NestedCVRunResult)]
    importance = None
    about = ""
    if not tuned:
        about = _prompt(splits[0])
        caption += (
            " Consistency: participants given the same group in both chats, with the "
            "trials in another order."
        )
    elif tuned[0].parameters.get("model_family") == "baseline":
        importance = feature_importance(tuned)
        plots += (
            " Feature importance: drop on held-out participants when a group of "
            "features (group size in brackets) is shuffled between them; near 0, "
            "other features make up for it."
        )
    else:
        about = _architecture(tuned)
    total = f'<div class="total">{html.table(table, wrap=True)}</div>'
    scores = total + html.caption(caption)
    parts = [
        html.columns(scores, about, "summary") if about else scores,
        html.plotly(reports.split_figure(splits, importance)),
        html.caption(plots),
        f'<div class="split">{_parameters(tuned)}</div>' if tuned else "",
        f"<script>setTimeout(() => {html.RESIZE});</script>",
    ]
    for number, run in enumerate(splits, start=1):
        view = (
            _evaluation_view(run)
            if isinstance(run, EvaluationRun)
            else _nested_view(run)
        )
        parts.append(
            f'<div class="split">{html.section(f"Split {number}", view)}</div>'
        )
    html.show("".join(parts))


def show_fit(models: Mapping[str, Sequence[NestedCVRunResult]]) -> None:
    """Training against validation loss of the chosen settings on the inner folds."""
    rows = []
    for name, splits in models.items():
        curves = [
            (np.array(history["loss"]), np.array(history["val_loss"]))
            for run in splits
            for fold in run.folds
            for history in fold.histories
            if history["trial"] == fold.study["best_trial"]
            and history["inner_fold"] is not None
        ]
        best = [int(np.argmin(validation)) for _, validation in curves]
        pairs = list(zip(curves, best, strict=True))
        rows.append(
            {
                "Model": name,
                "Training loss": np.median([loss[b] for (loss, _), b in pairs]),
                "Validation loss": np.median([val[b] for (_, val), b in pairs]),
                "Best epoch": np.median(best) + 1,
                "Validation loss rise after it": np.median(
                    [val[-1] - val[b] for (_, val), b in pairs]
                ),
            }
        )
    table = pd.DataFrame(rows)
    formats = {column: "{:.2f}" for column in table.columns[1:]}
    html.show(
        html.table(table, formats | {"Best epoch": "{:.0f}"})
        + html.caption(
            "Medians over the inner folds of each outer fold's chosen settings, at "
            "the epoch with the lowest validation loss. Guessing gives a loss of 0.69."
        )
    )


def _ranking(runs: Mapping[str, Run]) -> str:
    """The dashboard's ranking chart with its metric selector."""
    names = {run.run_id: name for name, run in runs.items()}
    metrics = list(next(iter(runs.values())).metrics_summary)
    rows = pd.concat(
        [
            reports.metric_ranking(list(runs.values()), metric).assign(Metric=metric)
            for metric in metrics
        ]
    )
    rows["Run"] = [names[label.rsplit(" · ", 1)[1]] for label in rows["Run"]]
    colors = dict(zip(runs, reports.chart_colors(), strict=False))
    spec = reports.ranking_chart("Score", colors) | {
        "params": [
            {
                "name": "metric",
                "value": "ROC-AUC",
                "bind": {"input": "radio", "options": metrics, "name": "Metric"},
            }
        ],
        "transform": [{"filter": "datum.Metric == metric"}],
    }
    return html.vega(spec, rows)


def show_comparison(models: Mapping[str, Sequence[Run]]) -> None:
    """The Compare tab over all splits: scores, ranking, ROC curves, and settings."""
    runs = {name: combine_splits(splits) for name, splits in models.items()}
    _, figure = compare_runs(list(runs.values()))
    table = pd.DataFrame(
        [
            {"Model": name}
            | {
                column: value
                for metric, (average, spread) in run.metrics_summary.items()
                for column, value in ((metric, average), (f"{metric} SD", spread))
            }
            | {
                f"Split {number}": split.metrics_summary["ROC-AUC"][0]
                for number, split in enumerate(models[name], start=1)
            }
            for name, run in runs.items()
        ]
    )
    names = {run.run_id: name for name, run in runs.items()}
    figure.for_each_trace(
        lambda trace: trace.update(
            name=names.get(trace.name.rsplit(" · ", 1)[-1], trace.name)
        )
    )
    figure.update_layout(
        title=None,
        height=380,
        margin={"l": 50, "r": 10, "t": 10, "b": 45},
        font_size=11,
        legend={
            "x": 1,
            "y": 0.02,
            "xanchor": "right",
            "yanchor": "bottom",
            "bgcolor": "rgba(255, 255, 255, 0.7)",
        },
    )
    differences = reports.differences_table([splits[0] for splits in models.values()])
    differences.columns = ["Setting", *models]
    differences = differences[differences["Setting"] != "Model"].map(
        # The invisible spaces let long names break after an underscore.
        lambda value: shorten(value, 90, placeholder=" …").replace("_", "_\u200b")
    )
    html.show(
        "".join(
            [
                html.table(table, _score_formats(table)),
                html.caption(
                    "All models use the same participants and the same folds within "
                    "each split. Scores are means over all outer folds; SD columns "
                    "show sample standard deviations, and split columns each split's "
                    "ROC-AUC."
                ),
                html.columns(
                    "<h3>Ranking</h3>"
                    + _ranking(runs)
                    + html.caption(
                        "Models ranked by outer-fold mean; bars span ± 1 sample SD. "
                        "Heavily overlapping bars mean the ranking is uncertain."
                    ),
                    "<h3>Out-of-fold ROC curves</h3>"
                    + html.plotly(figure)
                    + html.caption(
                        "Predictions pooled over splits, so each participant counts "
                        "once per split."
                    ),
                ),
                "<h3>Score per participant</h3>",
                html.plotly(reports.score_figure(runs)),
                html.caption(
                    "Distribution of the participants' mean scores over the splits; "
                    "the dashed line is the group's mean, the dotted line the cutoff."
                ),
                html.section(
                    "Differences",
                    f'<div class="fixed">{html.table(differences)}</div>',
                    html.caption(
                        "Settings that differ between the models. Long values are "
                        "shortened; each split's run details show them in full."
                    ),
                ),
            ]
        )
    )
