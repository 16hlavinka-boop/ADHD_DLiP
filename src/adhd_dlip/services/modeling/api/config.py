"""Settings for image-and-prompt API experiments."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from adhd_dlip.services.data.heatmaps import (
    HEATMAP_BIN_SIZE,
    HEATMAP_RANGE,
    HEATMAP_ROW_SEED,
)
from adhd_dlip.services.data.images import HEATMAP_ROW_HEIGHT
from adhd_dlip.services.modeling.config import DEFAULT_OUTER_FOLDS, DEFAULT_RANDOM_STATE


def default_proxy_url() -> str:
    """Read configuration without requiring a session or making a request."""
    return os.environ.get("UVA_PROXY_URL", "http://127.0.0.1:8000")


@dataclass(frozen=True)
class APIConfig:
    """Model, fold/reference settings, and the exact prompt sent with fold images."""

    model: str = "claude-sonnet-4.6"
    proxy_url: str = field(default_factory=default_proxy_url)
    outer_folds: int = DEFAULT_OUTER_FOLDS
    random_state: int = DEFAULT_RANDOM_STATE
    references_per_group: int = 3
    row_order_seed: int = HEATMAP_ROW_SEED
    prompt: str = (
        "You are assisting with an exploratory research analysis of pupillometry "
        "data. This is not a clinical assessment and must not be used to diagnose "
        "individuals. The research groups are ADHD (1) and non-ADHD (0).\n\n"
        "INPUT\n"
        "You receive REFERENCE heatmaps from training participants with known "
        "research-group labels, followed by ASSESSMENT heatmaps for every "
        "participant in one held-out fold. Assessment labels are withheld. "
        "The attachment list gives each PNG filename, role and request-local "
        "name, such as reference_1.png or assessment_1.png. Match images by "
        "filename and return participant_id without the .png extension. "
        "These names are not personal "
        "identifiers. Use the labeled references to identify visual patterns "
        "that may distinguish the groups, then assess each held-out image.\n\n"
        "IMAGE ENCODING\n"
        "Each horizontal strip is a separate, independent trial, repeated "
        f"{HEATMAP_ROW_HEIGHT} pixels high for visibility. Trial rows are shuffled "
        "reproducibly per participant. Their vertical order and adjacency are "
        "arbitrary: do not infer temporal progression or relationships between "
        "neighboring rows. Assess patterns across the unordered collection of "
        "trials. "
        f"Each column spans up to {HEATMAP_BIN_SIZE} consecutive samples within "
        "a trial, averaging only observed values, ordered left to right. "
        "Trials are never averaged "
        "together. Columns represent sample bins, not verified elapsed time. "
        "Values are the dataset's supplied pupil z-scores, not absolute pupil "
        "diameters. "
        f"Viridis maps {HEATMAP_RANGE[0]:g} to purple and {HEATMAP_RANGE[1]:g} "
        "to yellow using the same fixed scale for every participant. Values "
        "outside that range saturate at the endpoint colors. Gray marks bins "
        "with no observed samples. Partially missing bins average their observed "
        "samples, so short gaps may be hidden.\n\n"
        "ASSESSMENT RULES\n"
        "Use only patterns visible in the heatmaps and supported by the labeled "
        "references. Distinguish visible "
        "observations from tentative interpretations. Do not invent reference "
        "examples, numerical measurements, statistical significance, or precise "
        "event timings. Do not infer eye movements or gaze direction from "
        "pupil-size fluctuations. Do not treat tiny visual differences, missing "
        "data, trial count, or display artifacts alone as evidence of ADHD. "
        "Do not assert that a visual feature distinguishes these groups unless "
        "the reference participants support that interpretation. Any group "
        "assignment is only an exploratory research hypothesis, not a diagnosis. "
        "If the references and assessment image provide insufficient support, "
        "abstain rather than guess.\n\n"
        "OUTPUT\n"
        "Return exactly one JSON object with a predictions array, without "
        "Markdown fences or extra text. Include exactly one entry for every "
        "ASSESSMENT image, using its request-local name as participant_id. "
        "Do not return predictions for reference images or invent identifiers. "
        "Each entry must have participant_id, predicted_group (integer 0 or 1, "
        "or null when abstaining), adhd_score (an uncalibrated research score "
        "from 0 to 1, or null when abstaining), and explanation (a brief string "
        "describing reference-supported visible evidence, uncertainty, and "
        "limitations). When providing a score, use group 1 for scores at least "
        "0.5 and group 0 otherwise."
    )

    def __post_init__(self) -> None:
        url = urlsplit(self.proxy_url.strip())
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Use a proxy root URL without credentials or query parameters."
            )
        object.__setattr__(self, "proxy_url", self.proxy_url.strip().rstrip("/"))
        if not self.model.strip() or not self.prompt.strip():
            raise ValueError("Model and prompt must not be empty.")
        if self.outer_folds < 2 or self.references_per_group < 1:
            raise ValueError("Use at least two folds and one reference per group.")
        if not 0 <= self.random_state < 2**32:
            raise ValueError("Random state must be between 0 and 2**32 - 1.")
        if type(self.row_order_seed) is not int or not 0 <= self.row_order_seed < 2**32:
            raise ValueError("Row-order seed must be between 0 and 2**32 - 1.")
