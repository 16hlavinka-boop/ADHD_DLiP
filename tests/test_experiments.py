import json

import numpy as np

from adhd_dlip.services.experiments.records import (
    RunResult,
    evaluate_predictions,
    load_runs,
    save_run,
)


def test_run_records_round_trip_for_participant_and_legacy_trial_metrics(tmp_path):
    split = {"train": [1, 2], "validation": [3, 4], "test": [10, 20]}
    participant_y = np.array([0, 1], dtype=np.int64)
    participant_prob = np.array([0.2, 0.8], dtype=np.float64)
    metrics, confusion = evaluate_predictions(participant_y, participant_prob)
    participant_run = RunResult(
        model="1D CNN",
        dataset_id="dataset",
        dataset_path=str(tmp_path),
        parameters={},
        split=split,
        metrics=metrics,
        confusion=confusion,
        history={},
        y_true=participant_y.tolist(),
        y_prob=participant_prob.tolist(),
        versions={},
        evaluation_unit="participant",
        aggregation_method="attention_pooling",
        evaluation_ids=[10, 20],
    )

    trial_y = np.array([0, 1, 0], dtype=np.int64)
    trial_prob = np.array([0.1, 0.9, 0.4], dtype=np.float64)
    trial_metrics, trial_confusion = evaluate_predictions(trial_y, trial_prob)
    legacy_trial_run = RunResult(
        model="LSTM",
        dataset_id="dataset",
        dataset_path=str(tmp_path),
        parameters={},
        split=split,
        metrics=trial_metrics,
        confusion=trial_confusion,
        history={},
        y_true=trial_y.tolist(),
        y_prob=trial_prob.tolist(),
        versions={},
    )

    save_run(participant_run, tmp_path)
    legacy_path = save_run(legacy_trial_run, tmp_path)
    legacy_record = json.loads(legacy_path.read_text())
    legacy_record.pop("aggregation_method")
    legacy_record.pop("evaluation_ids")
    legacy_path.write_text(json.dumps(legacy_record))
    runs, errors = load_runs(tmp_path)

    assert not errors
    assert {run.evaluation_unit for run in runs} == {"participant", "trial"}
    loaded_participant = next(
        run for run in runs if run.evaluation_unit == "participant"
    )
    assert loaded_participant.evaluation_ids == [10, 20]
    assert loaded_participant.aggregation_method == "attention_pooling"
    assert participant_run.comparison_key != legacy_trial_run.comparison_key
