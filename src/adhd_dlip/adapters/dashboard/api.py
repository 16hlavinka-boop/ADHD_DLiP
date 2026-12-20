"""Held-out fold controls, reference previews, and saved UvA proxy results."""

import math
from pathlib import Path

import streamlit as st

from adhd_dlip.adapters.dashboard.data import _fingerprint
from adhd_dlip.adapters.dashboard.results import _run_storage
from adhd_dlip.services.data.heatmaps import row_order_seeds
from adhd_dlip.services.data.images import IMAGE_MANIFEST, image_directory
from adhd_dlip.services.experiments.api import (
    APIResponse,
    api_response_rows,
    evaluate_api_responses,
    find_api_response,
)
from adhd_dlip.services.experiments.api_evaluation import row_order_stability
from adhd_dlip.services.experiments.reports import confusion_figure
from adhd_dlip.services.modeling import (
    APIConfig,
    prepare_api_folds,
    run_api_batch,
    run_api_experiment,
    run_api_row_order_check,
)
from adhd_dlip.services.modeling.api.config import default_proxy_url


def _show_results(records: list[APIResponse]) -> None:
    """Show only held-out predictions, retaining raw outputs for inspection."""
    st.subheader("Held-out participant results")
    metrics, matrix = evaluate_api_responses(records)
    columns = st.columns(3)
    columns[0].metric("Held-out accuracy", f"{metrics['Accuracy']:.1%}")
    columns[1].metric("Prediction coverage", f"{metrics['Coverage']:.1%}")
    if not math.isnan(metrics["Consistency"]):
        columns[2].metric("Consistency", f"{metrics['Consistency']:.1%}")
    st.caption(
        "Accuracy includes all participants in the displayed folds; unanswered "
        "predictions count as failures. Coverage is the fraction with valid scores. "
        "Every participant is shown twice with the trials in another order: the score "
        "is the average, and consistency the share given the same group both times."
    )
    st.subheader("Held-out confusion matrix")
    st.plotly_chart(confusion_figure(matrix))
    st.caption("Counts and percentages within each actual research group.")
    st.dataframe(
        api_response_rows(records),
        hide_index=True,
        column_config={"predicted_group": st.column_config.NumberColumn(format="%d")},
    )
    st.caption(
        "Research groups: ADHD = 1, non-ADHD = 0. Blank predictions mean an "
        "incomplete or invalid response. Scores are uncalibrated, not diagnoses."
    )
    with st.expander("Inspect a fold response"):
        selected = st.selectbox(
            "Outer fold",
            [record.request["outer_fold"] for record in records],
            key="api_result_fold",
        )
        record = next(
            record for record in records if record.request["outer_fold"] == selected
        )
        st.caption(f"Saved {record.created_at} · {record.request['model']}")
        st.text(record.text or "No text returned.")
        if not record.complete:
            st.warning(record.validation_error or "No valid assessment predictions.")
        st.json({"request": record.request, "response": record.response})
        st.download_button(
            "Download fold record",
            record.to_json(),
            file_name=f"{record.run_id}.json",
            mime="application/json",
            key="api_download_response",
        )


def _batch_experiment(
    input_dir: Path, config: APIConfig, output_dir: Path, fingerprint: str
) -> None:
    rerun = st.checkbox("Rerun completed folds", key="api_rerun_all")
    st.caption(
        f"{config.outer_folds} folds; one request per fold. Completed matching "
        "responses are reused unless rerunning. The first error stops the batch; "
        "saved responses allow resuming."
    )
    context = (fingerprint, config, str(output_dir.resolve()))
    previous = st.session_state.get("api_fold_batch")
    records = previous[1] if previous is not None and previous[0] == context else []
    if st.button("Run all folds", key="api_run_all"):
        records = []
        st.session_state["api_fold_batch"] = (context, records)
        progress = st.progress(0.0, text="Loading saved fold images…")

        def show_status(message: str) -> None:
            progress.progress(len(records) / config.outer_folds, text=message)

        try:
            for record in run_api_batch(
                input_dir,
                config=config,
                output_dir=output_dir,
                rerun=rerun,
                on_status=show_status,
            ):
                records.append(record)
                progress.progress(
                    len(records) / config.outer_folds,
                    text=(
                        f"Processed {len(records)}/{config.outer_folds} folds "
                        "(including reused responses)"
                    ),
                )
            st.success("All fold responses are saved.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            progress.progress(
                len(records) / config.outer_folds,
                text=f"Stopped after {len(records)}/{config.outer_folds} folds.",
            )
            st.error(
                f"Batch stopped after {len(records)}/{config.outer_folds} folds: "
                f"{error}"
            )
    if records:
        _show_results(records)


def _row_order_check(
    input_dir: Path, config: APIConfig, number: int, output_dir: Path, fingerprint: str
) -> None:
    with st.expander("Row-order check"):
        seeds = row_order_seeds(config.row_order_seed)
        st.caption(
            f"Check fold {number} at row seeds {', '.join(map(str, seeds))}: "
            "one request per seed, with the same references and prompt. "
            "This reports stability, not a best seed; model variability can "
            "also affect agreement. Completed matching responses are reused."
        )
        ready = all(
            (image_directory(input_dir, row_order_seed=seed) / IMAGE_MANIFEST).is_file()
            for seed in seeds
        )
        if not ready:
            st.info("Prepare three row orders for this seed in the Data tab first.")
        rerun = st.checkbox("Rerun all three orders", key="api_row_check_rerun")
        context = (fingerprint, config, number, str(output_dir.resolve()))
        previous = st.session_state.get("api_row_check")
        records = previous[1] if previous is not None and previous[0] == context else []
        if st.button("Check row orders", disabled=not ready, key="api_check_rows"):
            records = []
            st.session_state["api_row_check"] = (context, records)
            progress = st.progress(0.0, text="Loading prepared row orders…")

            def show_status(message: str) -> None:
                progress.progress(len(records) / len(seeds), text=message)

            try:
                for record in run_api_row_order_check(
                    input_dir,
                    config=config,
                    outer_fold=number,
                    output_dir=output_dir,
                    rerun=rerun,
                    on_status=show_status,
                ):
                    records.append(record)
                    progress.progress(
                        len(records) / len(seeds),
                        text=f"Processed {len(records)}/{len(seeds)} row orders",
                    )
            except (OSError, ValueError, TypeError, KeyError) as error:
                st.error(f"Row-order check stopped after {len(records)}/3: {error}")
        if records:
            st.dataframe(
                row_order_stability(records, base_seed=config.row_order_seed),
                hide_index=True,
            )
            st.caption(
                "Group 1 = ADHD, group 0 = non-ADHD; "
                "incomplete checks cannot establish agreement. "
                "Responses are saved with their seed in the usual results folder."
            )


def render_api_experiment(input_dir: Path) -> None:
    """Preview fold images and explicitly send references plus held-out assessments."""
    input_dir = Path(
        st.text_input("Pupil dataset", str(input_dir), key="api_dataset")
    ).expanduser()
    connection = st.columns(2)
    proxy_url = connection[0].text_input(
        "Proxy URL",
        default_proxy_url(),
        key="api_proxy_url",
        help="Root URL of the running UvA AI proxy, without /v1.",
    )
    model = connection[1].text_input(
        "Model",
        APIConfig.model,
        key="api_model",
        help="Use a full image-capable model ID from the proxy's /v1/models endpoint.",
    )
    prompt = st.text_area("Prompt", APIConfig.prompt, height=180, key="api_prompt")
    with st.expander("Validation"):
        columns = st.columns(3)
        outer_folds = columns[0].number_input(
            "Outer folds",
            min_value=2,
            value=APIConfig.outer_folds,
            key="api_outer_folds",
        )
        seed = columns[1].number_input(
            "Random seed",
            min_value=0,
            max_value=2**32 - 1,
            value=APIConfig.random_state,
            key="api_seed",
        )
        references = columns[2].number_input(
            "References per group",
            min_value=1,
            value=APIConfig.references_per_group,
            help=(
                "Balanced, seeded selection from outer training participants; "
                "capped at the smaller available training class."
            ),
            key="api_references",
        )
    row_seed = st.number_input(
        "Row-order seed",
        min_value=0,
        max_value=2**32 - 1,
        value=APIConfig.row_order_seed,
        key="api_row_seed",
        help=(
            "Use the seed prepared in Data. "
            "This does not change validation folds or references."
        ),
    )
    output_dir = _run_storage(key="api")
    st.caption(
        "Each request contains labeled training references and one held-out fold. "
        "Start the UvA AI proxy with your UvA session first. "
        "No API key is needed here; requests stop on quota errors."
    )
    try:
        config = APIConfig(
            model=model,
            proxy_url=proxy_url,
            prompt=prompt,
            outer_folds=int(outer_folds),
            random_state=int(seed),
            references_per_group=int(references),
            row_order_seed=int(row_seed),
        )
        if not all(
            (input_dir / name).is_file() for name in ("X.npy", "trials.parquet")
        ):
            st.info("Choose a pupil dataset, or prepare one in the Data tab.")
            return
        if not (
            image_directory(input_dir, row_order_seed=config.row_order_seed)
            / IMAGE_MANIFEST
        ).is_file():
            st.info("Prepare participant images for this dataset in the Data tab.")
            return
        scope = st.radio(
            "Run for", ["Selected fold", "All folds"], horizontal=True, key="api_scope"
        )
        number = st.selectbox(
            "Preview outer fold", list(range(1, config.outer_folds + 1)), key="api_fold"
        )
        fingerprint = _fingerprint(input_dir)
        context = (
            str(input_dir.resolve()),
            fingerprint,
            number,
            config.outer_folds,
            config.random_state,
            config.references_per_group,
            config.row_order_seed,
        )
        if st.button("Preview fold", key="api_preview_button"):
            with st.spinner("Loading fold images…"):
                fold = next(
                    prepare_api_folds(input_dir, config=config, outer_fold=number)
                )
                st.session_state["api_fold_preview"] = (context, fold)
        preview = st.session_state.get("api_fold_preview")
        if preview is None or preview[0] != context:
            st.info("Preview a fold before sending requests.")
            return
        fold = preview[1]
        st.caption(
            f"{len(fold.references)} labeled training references · "
            f"{len(fold.test_subjects)} held-out participants, each shown twice. "
            "Assessment labels are never sent."
        )
        images = fold.named_images
        image_index = st.selectbox(
            "Preview image",
            list(range(len(images))),
            format_func=lambda index: images[index][0],
            key="api_preview_image",
        )
        name, image, label = images[image_index]
        st.image(image.png)
        st.caption(
            f"{name} · local participant {image.subject_id} · "
            + ("label withheld" if label is None else f"reference group {label}")
        )
        _row_order_check(input_dir, config, number, output_dir, fingerprint)
        if scope == "All folds":
            _batch_experiment(input_dir, config, output_dir, fingerprint)
            return
        record, errors = find_api_response(fold, config, output_dir)
        for error in errors:
            st.warning(f"Skipped unreadable API response: {error}")
        if st.button(
            "Run fold again" if record is not None else "Run fold", key="api_run"
        ):
            status = st.empty()

            def show_status(message: str) -> None:
                status.caption(message)

            try:
                with st.spinner("Running fold…"):
                    record = run_api_experiment(
                        fold,
                        config=config,
                        output_dir=output_dir,
                        rerun=record is not None,
                        on_status=show_status,
                    )
            finally:
                status.empty()
            st.success("Fold response saved.")
        if record is not None:
            _show_results([record])
    except ModuleNotFoundError:
        st.error("Install API image dependencies with uv sync --all-extras.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"API experiment failed: {error}")
