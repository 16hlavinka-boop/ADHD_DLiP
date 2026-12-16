"""Runtime identity and fixed-setting checks for saved experiment records."""

import json
import platform
from importlib.metadata import version
from typing import Any

from adhd_dlip.services.modeling.keras.config import SHARED_TUNED_PARAMETERS


def package_versions() -> dict[str, str]:
    """Record the runtime used for this experiment."""
    return {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("tensorflow", "keras", "numpy", "scikit-learn", "optuna")
        },
    }


def _fixed_parameters(parameters: dict[str, Any], model: str) -> dict[str, Any]:
    searched = {*SHARED_TUNED_PARAMETERS, "input_length"}
    searched.add("filters" if model == "1D CNN" else "units")
    return {key: value for key, value in parameters.items() if key not in searched}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)
