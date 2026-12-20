"""Build comparable outer-fold evaluations from saved API responses."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adhd_dlip.services.data.heatmaps import HEATMAP_ROW_SEED, row_order_seeds
from adhd_dlip.services.experiments.api import (
    APIResponse,
    api_response_rows,
    evaluate_api_responses,
    load_api_response,
)
from adhd_dlip.services.experiments.evaluation import EvaluationFold, EvaluationRun
from adhd_dlip.services.modeling.api.models.uva import API_PROTOCOL


@dataclass
class APIRun(EvaluationRun):
    """An API evaluation with the saved answers it was built from."""

    responses: list[APIResponse] = field(default_factory=list)


def _settings(record: APIResponse) -> dict[str, Any]:
    settings = {
        key: record.request[key]
        for key in (
            "schema_version",
            "provider",
            "proxy_url",
            "model",
            "prompt",
            "dataset_id",
            "source_id",
            "outer_folds",
            "random_state",
            "row_order_seed",
            "references_per_group",
            "api_protocol",
        )
    }
    encodings = [
        {
            key: value
            for key, value in image["representation"].items()
            if key not in {"size", "saturation_fraction"}
        }
        for image in record.request["images"]
    ]
    if not encodings or any(encoding != encodings[0] for encoding in encodings):
        raise ValueError("All API images must use the same encoding.")
    return {**settings, "image_encoding": encodings[0]}


def row_order_stability(
    records: Sequence[APIResponse], *, base_seed: int = HEATMAP_ROW_SEED
) -> list[dict[str, Any]]:
    """Compare group assignments/abstentions, keeping missing variants explicit.

    This is a sensitivity diagnostic, not validation or seed selection. Provider
    variability can also affect agreement. No held-out scores rank the seeds.
    """
    seeds = row_order_seeds(base_seed)
    by_seed: dict[int, dict[int, str]] = {}
    expected = None
    for record in records:
        seed = record.request["row_order_seed"]
        settings = _settings(record)
        if (
            seed not in seeds
            or seed in by_seed
            or settings["image_encoding"].get("row_order_seed") != seed
        ):
            raise ValueError("Use one response per predeclared row-order seed.")
        # Compare exact inputs apart from the row permutation and its PNG hash.
        request = json.loads(json.dumps(record.request))
        del request["row_order_seed"]
        for image in request["images"]:
            del image["image_id"]
            del image["representation"]["row_order_seed"]
        signature = (request, record.y_true)
        if expected is not None and signature != expected:
            raise ValueError("Row-order checks must use the same fold and references.")
        expected = signature
        by_seed[seed] = {
            row["participant_id"]: (
                "Invalid"
                if not record.complete
                else "Abstained"
                if row["predicted_group"] is None
                else f"Group {row['predicted_group']}"
            )
            for row in api_response_rows([record])
        }
    rows = []
    subjects = sorted({subject for values in by_seed.values() for subject in values})
    for subject in subjects:
        predictions = [by_seed.get(seed, {}).get(subject, "Pending") for seed in seeds]
        status = (
            "Incomplete"
            if {"Pending", "Invalid"}.intersection(predictions)
            else "Disagreement"
            if len(set(predictions)) > 1
            else "Consistent abstention"
            if predictions[0] == "Abstained"
            else "Consistent group"
        )
        rows.append(
            {
                "participant_id": subject,
                **{
                    f"Seed {seed}": value
                    for seed, value in zip(seeds, predictions, strict=True)
                },
                "Status": status,
            }
        )
    return rows


def api_evaluation(records: Sequence[APIResponse]) -> APIRun:
    """Require a consistent complete fold set, including explicit abstentions."""
    if not records:
        raise ValueError("API evaluation requires saved fold responses.")
    ordered = sorted(records, key=lambda record: record.request["outer_fold"])
    settings = _settings(ordered[0])
    count = settings["outer_folds"]
    if (
        type(count) is not int
        or count < 2
        or [record.request["outer_fold"] for record in ordered]
        != list(range(1, count + 1))
        or any(
            _settings(record) != settings or not record.complete for record in ordered
        )
    ):
        raise ValueError("Compare only complete API fold sets with matching settings.")
    rows = api_response_rows(ordered)
    truth = {row["participant_id"]: row["true_group"] for row in rows}
    if len(truth) != len(rows):
        raise ValueError("API outer folds must assess each participant once.")
    image_ids: dict[int, str] = {}
    folds = []
    for record in ordered:
        request = record.request
        train, test = request["train_subjects"], request["test_subjects"]
        assessments = [
            image["subject_id"]
            for image in request["images"]
            if image["role"] == "assessment"
        ]
        if (
            not train
            or assessments != test
            or set(train) & set(test)
            or set(train) | set(test) != set(truth)
            or len(set(train)) != len(train)
        ):
            raise ValueError("Invalid API outer participant partitions.")
        for image in request["images"]:
            subject = image["subject_id"]
            if image_ids.setdefault(subject, image["image_id"]) != image["image_id"]:
                raise ValueError("Participant images differ between API folds.")
            if image["role"] == "reference" and (
                subject not in train or image["label"] != truth[subject]
            ):
                raise ValueError("API references must carry training-only labels.")
        metrics, _ = evaluate_api_responses([record])
        folds.append(
            EvaluationFold(
                outer_fold=request["outer_fold"],
                train_subjects=train,
                test_subjects=test,
                y_true=record.y_true,
                y_prob=[row["adhd_score"] for row in api_response_rows([record])],
                metrics=metrics,
            )
        )
    response_ids = [record.run_id for record in ordered]
    return APIRun(
        model=f"LLM: {settings['model']}",
        run_id=hashlib.sha256(json.dumps(response_ids).encode()).hexdigest()[:12],
        created_at=max(record.created_at for record in ordered),
        dataset_id=settings["dataset_id"],
        dataset_path=ordered[0].dataset_path,
        source_id=settings["source_id"],
        parameters={**settings, "model_family": "api", "response_ids": response_ids},
        folds=folds,
        responses=ordered,
    )


def load_api_runs(output_dir: Path) -> tuple[list[APIRun], list[str]]:
    """Group the latest valid response per fold, keeping distinct settings separate.

    Partial fold sets are not comparative runs. Unreadable records and inconsistent
    complete sets are reported; incomplete/invalid provider outputs are skipped.
    """
    groups: dict[str, dict[int, APIResponse]] = {}
    errors = []
    for path in sorted((output_dir / "api").glob("*/*.json")):
        try:
            record = load_api_response(path)
            # Older protocols only gave the models text descriptions of the images.
            current = record.request["api_protocol"] == API_PROTOCOL
            if not current or not record.complete:
                continue
            evaluate_api_responses([record])
            key = json.dumps(_settings(record), sort_keys=True, allow_nan=False)
            folds = groups.setdefault(key, {})
            number = record.request["outer_fold"]
            previous = folds.get(number)
            if previous is None or (record.created_at, record.run_id) > (
                previous.created_at,
                previous.run_id,
            ):
                folds[number] = record
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.parent.name}/{path.name}: {error}")
    runs = []
    for folds in groups.values():
        records = list(folds.values())
        try:
            count = records[0].request["outer_folds"]
            if type(count) is not int or count < 2:
                raise ValueError("Invalid API outer fold count.")
            if len(records) < count:
                continue
            runs.append(api_evaluation(records))
        except (ValueError, TypeError, KeyError) as error:
            errors.append(f"{records[0].run_id}: {error}")
    return sorted(runs, key=lambda run: run.created_at, reverse=True), errors
