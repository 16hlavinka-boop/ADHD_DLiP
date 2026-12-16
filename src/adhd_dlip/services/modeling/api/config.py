"""Settings for image-and-prompt API experiments."""

from dataclasses import dataclass

HEATMAP_RANGE = (-4.0, 4.0)


@dataclass(frozen=True)
class APIConfig:
    """The selected model and the exact prompt sent with the participant image."""

    model: str = "gemini-4-hydrogen"
    prompt: str = (
        "This is a research classification experiment using pupil responses. "
        "The image is an unannotated heatmap of one participant's pupil responses. "
        "Each row is a separate trial in dataset order from top to bottom; "
        "columns are sample positions from left to right, not elapsed time. "
        "Values are the dataset's supplied pupil z-scores. "
        f"Purple corresponds to {HEATMAP_RANGE[0]:g} and yellow to "
        f"{HEATMAP_RANGE[1]:g}, using the same fixed scale for every participant. "
        "Values outside that range saturate at the endpoint colors. "
        "Gray marks missing values. "
        "Trials have not been averaged. Assess the patterns across trials and "
        "give an ADHD score from 0 to 1, followed by a brief "
        "explanation and any limitations visible in the image. "
        "Treat the score as an uncalibrated model assessment."
    )

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.prompt.strip():
            raise ValueError("Model and prompt must not be empty.")
