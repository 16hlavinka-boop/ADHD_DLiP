"""Settings for image-and-prompt API experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class APIConfig:
    """The selected model and the exact prompt sent with the participant image."""

    model: str = "gemini-4-hydrogen"
    prompt: str = (
        "This is a research classification experiment using pupil responses. "
        "The image is an unannotated heatmap of one participant's pupil responses. "
        "Each row is a separate trial in dataset order from top to bottom; "
        "columns are sample positions from left to right, not elapsed time. "
        "Purple indicates low values and yellow high values, scaled to this "
        "participant's observed minimum and maximum. Gray marks missing values. "
        "Trials have not been averaged. Assess the patterns across trials and "
        "give an ADHD score from 0 to 1, followed by a brief "
        "explanation and any limitations visible in the image. "
        "Treat the score as an uncalibrated model assessment."
    )

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.prompt.strip():
            raise ValueError("Model and prompt must not be empty.")
