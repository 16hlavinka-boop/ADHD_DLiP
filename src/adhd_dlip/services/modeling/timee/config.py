"""Settings of the TimEE evaluation."""

from dataclasses import dataclass

from adhd_dlip.services.modeling.config import DEFAULT_RANDOM_STATE
from adhd_dlip.services.modeling.keras.config import SequenceConfig


@dataclass
class TimEEConfig:
    """The trained networks' default trial inputs, and the examples TimEE is shown."""

    subsample_factor: int = SequenceConfig.subsample_factor
    include_missingness_mask: bool = SequenceConfig.include_missingness_mask
    examples_per_participant: int = 16
    draws: int = 3
    """Scores are averaged over this many random choices of examples."""
    random_state: int = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        if min(self.subsample_factor, self.examples_per_participant, self.draws) < 1:
            raise ValueError("TimEE settings must be positive.")
