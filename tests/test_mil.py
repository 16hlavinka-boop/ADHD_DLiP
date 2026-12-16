import numpy as np
import pytest

pytest.importorskip("tensorflow")

from adhd_dlip.services.modeling.keras.config import CNNConfig, LSTMConfig
from adhd_dlip.services.modeling.keras.models.cnn import build_cnn
from adhd_dlip.services.modeling.keras.models.lstm import build_lstm
from adhd_dlip.services.modeling.keras.models.pooling import AttentionPooling


def test_attention_pooling_ignores_padded_trial_embeddings():
    pooling = AttentionPooling(attention_units=2)
    trial_embeddings = np.array(
        [[[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]]], dtype=np.float32
    )
    trial_mask = np.array([[True, True, False]])
    first = pooling((trial_embeddings, trial_mask)).numpy()

    trial_embeddings[0, 2] = [-1000.0, 1000.0]
    second = pooling((trial_embeddings, trial_mask)).numpy()

    np.testing.assert_allclose(first, second)


@pytest.mark.parametrize(
    ("builder", "config", "channels"),
    [
        (
            build_cnn,
            CNNConfig(
                input_length=8,
                input_channels=2,
                n_layers=1,
                filters=(2,),
                kernel_sizes=(3,),
                dropout=0,
            ),
            2,
        ),
        (
            build_lstm,
            LSTMConfig(input_length=8, units=2, dropout=0),
            2,
        ),
    ],
)
def test_cnn_and_lstm_fit_one_label_for_each_trial_bag(builder, config, channels):
    model = builder(config)
    bags = np.random.default_rng(42).normal(size=(2, 3, 8, channels)).astype(np.float32)
    masks = np.array([[True, True, False], [True, True, True]])
    labels = np.array([0, 1], dtype=np.float32)

    probabilities = model((bags, masks), training=False).numpy()
    loss = model.train_on_batch((bags, masks), labels)

    assert probabilities.shape == (2, 1)
    assert np.isfinite(np.asarray(loss)).all()


@pytest.mark.parametrize("model_name", ["1D CNN", "LSTM"])
def test_tuned_training_scores_one_prediction_for_each_held_out_person(
    tmp_path, model_name
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from adhd_dlip.services.experiments import load_tuning, save_tuning
    from adhd_dlip.services.modeling import run_experiment, tune_experiment

    rng = np.random.default_rng(7)
    subjects = np.repeat(np.arange(100, 110, dtype=np.int64), 2)
    labels = np.repeat(np.array([0] * 5 + [1] * 5, dtype=np.int64), 2)
    signals = rng.normal(size=(len(subjects), 8)).astype(np.float32)
    signals[:, -3:] = np.nan
    np.save(tmp_path / "X.npy", signals)
    pq.write_table(
        pa.table(
            {
                "signal_row": np.arange(len(subjects)),
                "adhd_label": labels,
                "subject_id": subjects,
            }
        ),
        tmp_path / "trials.parquet",
    )

    parameters = {"dropout": 0, "batch_size": 2, "epochs": 1}
    if model_name == "1D CNN":
        parameters.update(n_layers=1, filters=(2,), kernel_sizes=(3,))
        config = CNNConfig(**parameters)
    else:
        parameters.update(n_layers=1, units=2)
        config = LSTMConfig(**parameters)
    tuning = tune_experiment(tmp_path, config=config, n_trials=1)
    tuning = load_tuning(save_tuning(tuning, tmp_path / "tuning"))
    result = run_experiment(tmp_path, config=config, tuning=tuning)

    assert result.tuning_id == tuning.tuning_id
    assert (
        result.parameters["subsample_factor"] == tuning.parameters["subsample_factor"]
    )
    assert result.parameters["input_length"] == 2
    assert result.evaluation_unit == "participant"
    assert result.aggregation_method == "attention_pooling"
    assert result.parameters["input_channels"] == 2
    assert result.evaluation_ids == result.split["test"]
    assert len(result.y_true) == len(result.split["test"])
    assert len(result.y_prob) == len(result.split["test"])
