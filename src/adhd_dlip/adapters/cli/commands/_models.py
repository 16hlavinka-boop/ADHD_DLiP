"""Model names accepted by experiment CLI commands."""

from enum import StrEnum


class Model(StrEnum):
    cnn = "cnn"
    lstm = "lstm"
