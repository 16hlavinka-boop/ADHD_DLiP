"""Finished trials and refits of a run, so an interrupted run can continue."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adhd_dlip.services.artifacts import atomic_write


@dataclass(frozen=True)
class Checkpoint:
    """One small file per finished step, with the inputs that produced it."""

    directory: Path

    @classmethod
    def open(cls, parent: Path, *identity: Any) -> "Checkpoint":
        """Use a folder of its own for everything the steps have in common."""
        text = json.dumps(identity, sort_keys=True, allow_nan=False)
        directory = parent / hashlib.sha256(text.encode()).hexdigest()[:12]
        directory.mkdir(parents=True, exist_ok=True)
        return cls(directory)

    def load(self, step: str, inputs: dict[str, Any]) -> Any:
        """Saved results of this step, or None if it has to be computed."""
        try:
            saved = json.loads((self.directory / f"{step}.json").read_text())
        except (OSError, ValueError):
            return None
        # Compare as JSON, which has no tuples.
        same = saved["inputs"] == json.loads(json.dumps(inputs))
        return saved["results"] if same else None

    def save(self, step: str, inputs: dict[str, Any], results: Any) -> None:
        content = json.dumps({"inputs": inputs, "results": results}, allow_nan=False)
        atomic_write(self.directory / f"{step}.json", content.encode())
