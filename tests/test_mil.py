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
