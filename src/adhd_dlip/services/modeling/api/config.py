"""Settings for image-and-prompt API experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class APIConfig:
    """The selected model and the exact prompt sent with the participant image."""

    model: str = "gemini-4-hydrogen"
    prompt: str = (
        "This is a research classification experiment using pupil responses. "
        "The image shows one participant's mean pupil diameter across trials, "
        "aligned by sample position. Gaps indicate missing observations. "
        "Assess the trace and give an ADHD score from 0 to 1, followed by a brief "
        "explanation and any limitations visible in the image. "
        "Treat the score as an uncalibrated model assessment."
    )

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.prompt.strip():
            raise ValueError("Model and prompt must not be empty.")
