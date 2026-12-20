"""Settings of the TimEE evaluation."""

from dataclasses import dataclass
from itertools import product
from typing import Any

from adhd_dlip.services.modeling.config import DEFAULT_RANDOM_STATE


@dataclass
class TimEEConfig:
    """The options compared on the inner folds; a single option is simply used.

    Trials are prepared as for the trained networks.
    """

    subsample_factor: tuple[int, ...] = (20, 40, 80)
    include_missingness_mask: tuple[bool, ...] = (True, False)
    examples_per_participant: tuple[int, ...] = (8, 16, 32)
    draws: int = 3
    """The held-out scores average this many random choices of examples."""
    random_state: int = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        sizes = (*self.subsample_factor, *self.examples_per_participant, self.draws)
        if min(sizes) < 1 or not self.candidates():
            raise ValueError("TimEE settings must be positive and have options.")

    def candidates(self) -> list[dict[str, Any]]:
        """Every combination of the options."""
        options = {
            "subsample_factor": self.subsample_factor,
            "include_missingness_mask": self.include_missingness_mask,
            "examples_per_participant": self.examples_per_participant,
        }
        return [
            dict(zip(options, values, strict=True))
            for values in product(*options.values())
        ]
