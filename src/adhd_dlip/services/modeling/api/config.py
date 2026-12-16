"""Settings for image-and-prompt API experiments."""

from dataclasses import dataclass

from adhd_dlip.services.modeling.config import DEFAULT_OUTER_FOLDS, DEFAULT_RANDOM_STATE

HEATMAP_RANGE = (-4.0, 4.0)
HEATMAP_BIN_SIZE = 8
HEATMAP_ROW_HEIGHT = 4


@dataclass(frozen=True)
class APIConfig:
    """The selected model and the exact prompt sent with the participant image."""

    model: str = "gemini-4-hydrogen"
    outer_folds: int = DEFAULT_OUTER_FOLDS
    random_state: int = DEFAULT_RANDOM_STATE
    references_per_group: int = 3
    prompt: str = (
        "You are assisting with an exploratory research analysis of pupillometry "
        "data. This is not a clinical assessment and must not be used to diagnose "
        "individuals. The research groups are ADHD (1) and non-ADHD (0).\n\n"
        "INPUT\n"
        "You receive exactly one unannotated heatmap for one participant, with no "
        "group label or participant identifier. No labeled reference participants "
        "are included. This is a zero-shot experiment: do not claim to have "
        "learned group differences from reference participants or this dataset.\n\n"
        "IMAGE ENCODING\n"
        "Each horizontal strip is a separate trial in dataset order from top "
        f"to bottom, repeated {HEATMAP_ROW_HEIGHT} pixels high for visibility. "
        f"Each column averages up to {HEATMAP_BIN_SIZE} consecutive observed "
        "samples within a trial, ordered left to right. Trials are never averaged "
        "together. Columns represent sample bins, not verified elapsed time. "
        "Values are the dataset's supplied pupil z-scores, not absolute pupil "
        "diameters. "
        f"Viridis maps {HEATMAP_RANGE[0]:g} to purple and {HEATMAP_RANGE[1]:g} "
        "to yellow using the same fixed scale for every participant. Values "
        "outside that range saturate at the endpoint colors. Gray marks bins "
        "with no observed samples. Partially missing bins average their observed "
        "samples, so short gaps may be hidden.\n\n"
        "ASSESSMENT RULES\n"
        "Use only patterns visible in this heatmap. Distinguish visible "
        "observations from tentative interpretations. Do not invent reference "
        "examples, numerical measurements, statistical significance, or precise "
        "event timings. Do not infer eye movements or gaze direction from "
        "pupil-size fluctuations. Do not treat tiny visual differences, missing "
        "data, trial count, or display artifacts alone as evidence of ADHD. "
        "Do not assert that a visual feature distinguishes these groups without "
        "supporting evidence. Any group assignment is only an exploratory "
        "zero-shot hypothesis, not a diagnosis. If the image provides "
        "insufficient support for an assignment, abstain rather than guess.\n\n"
        "OUTPUT\n"
        "Return exactly one JSON object, without Markdown fences or extra text, "
        "with these fields: predicted_group (integer 0 or 1, or null when "
        "abstaining), adhd_score (an uncalibrated research score from 0 to 1, "
        "or null when abstaining), and explanation (a brief string describing "
        "visible evidence, uncertainty, and limitations). When providing a "
        "score, use group 1 for scores at least 0.5 and group 0 otherwise. "
        "Do not invent a participant_id; the application attaches it locally."
    )

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.prompt.strip():
            raise ValueError("Model and prompt must not be empty.")
        if self.outer_folds < 2 or self.references_per_group < 1:
            raise ValueError("Use at least two folds and one reference per group.")
        if not 0 <= self.random_state < 2**32:
            raise ValueError("Random state must be between 0 and 2**32 - 1.")
