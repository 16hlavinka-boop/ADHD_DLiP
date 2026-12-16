"""Shared multiple-instance learning encoders and masked trial pooling."""

from typing import Any

import keras
from keras import layers

from adhd_dlip.services.modeling.keras.config import TrialPooling


@keras.saving.register_keras_serializable(package="adhd_dlip")
class TrialBagEncoder(layers.Layer):  # type: ignore[misc]
    """Encode all trials in a participant batch with one shared model call."""

    def __init__(self, encoder: keras.Model, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.encoder = encoder

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        if not self.encoder.built:
            self.encoder.build((None, *input_shape[2:]))
        super().build(input_shape)

    def call(
        self, inputs: keras.KerasTensor, training: bool | None = None
    ) -> keras.KerasTensor:
        shape = keras.ops.shape(inputs)
        trials = keras.ops.reshape(inputs, (-1, shape[2], shape[3]))
        embeddings = self.encoder(trials, training=training)
        return keras.ops.reshape(embeddings, (shape[0], shape[1], embeddings.shape[-1]))

    def get_config(self) -> dict[str, object]:
        return {
            **super().get_config(),
            "encoder": keras.saving.serialize_keras_object(self.encoder),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TrialBagEncoder":
        encoder = keras.saving.deserialize_keras_object(config.pop("encoder"))
        return cls(encoder, **config)


@keras.saving.register_keras_serializable(package="adhd_dlip")
class AttentionPooling(layers.Layer):  # type: ignore[misc]
    """Learn a weighted participant representation from trial embeddings."""

    def __init__(self, attention_units: int = 32, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attention_units = attention_units
        self.projection = layers.Dense(attention_units, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

    def build(self, input_shape: tuple[tuple[int | None, ...], ...]) -> None:
        embedding_shape = input_shape[0]
        self.projection.build(embedding_shape)
        self.score.build(self.projection.compute_output_shape(embedding_shape))
        super().build(input_shape)

    def call(
        self, inputs: tuple[keras.KerasTensor, keras.KerasTensor]
    ) -> keras.KerasTensor:
        embeddings, trial_mask = inputs
        scores = keras.ops.squeeze(self.score(self.projection(embeddings)), axis=-1)
        scores = keras.ops.where(trial_mask, scores, keras.ops.full_like(scores, -1e9))
        weights = keras.ops.softmax(scores, axis=1)
        return keras.ops.sum(
            embeddings * keras.ops.expand_dims(weights, axis=-1), axis=1
        )

    def get_config(self) -> dict[str, object]:
        return {
            **super().get_config(),
            "attention_units": self.attention_units,
        }


@keras.saving.register_keras_serializable(package="adhd_dlip")
class MeanPooling(layers.Layer):  # type: ignore[misc]
    """Average trial embeddings while excluding padded trials."""

    def call(
        self, inputs: tuple[keras.KerasTensor, keras.KerasTensor]
    ) -> keras.KerasTensor:
        embeddings, trial_mask = inputs
        weights = keras.ops.expand_dims(
            keras.ops.cast(trial_mask, embeddings.dtype), axis=-1
        )
        return keras.ops.sum(embeddings * weights, axis=1) / keras.ops.sum(
            weights, axis=1
        )


def build_mil_classifier(
    trial_encoder: keras.Model,
    *,
    input_length: int,
    input_channels: int,
    pooling: TrialPooling,
    dropout: float,
    learning_rate: float,
    name: str,
) -> keras.Model:
    """Classify a participant from a masked bag of shared trial embeddings."""
    trial_bag = keras.Input(
        shape=(None, input_length, input_channels), name="trial_bag"
    )
    trial_mask = keras.Input(shape=(None,), dtype="bool", name="trial_mask")
    trial_embeddings = TrialBagEncoder(trial_encoder, name="shared_trial_encoder")(
        trial_bag
    )
    if pooling == TrialPooling.attention:
        pooling_layer = AttentionPooling(name="attention_pooling")
    elif pooling == TrialPooling.mean:
        pooling_layer = MeanPooling(name="mean_pooling")
    else:
        raise ValueError(f"Unknown trial pooling method: {pooling}")
    participant_embedding = pooling_layer((trial_embeddings, trial_mask))
    participant_embedding = layers.Dropout(dropout)(participant_embedding)
    probability = layers.Dense(1, activation="sigmoid", name="participant_probability")(
        participant_embedding
    )
    model = keras.Model(inputs=(trial_bag, trial_mask), outputs=probability, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model
