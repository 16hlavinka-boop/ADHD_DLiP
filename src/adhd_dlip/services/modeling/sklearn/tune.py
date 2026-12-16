"""Grid selection; callers supply participant validation scores."""

from collections.abc import Callable
from typing import Any

from sklearn.model_selection import ParameterGrid

from adhd_dlip.services.modeling.sklearn.config import (
    DEFAULT_BASELINE_GRIDS,
    BaselineGrid,
)


def baseline_search_space(
    classifier: str, *, grid: BaselineGrid | None = None
) -> list[dict[str, Any]]:
    """Expand a classifier's default grid or an explicit library override."""
    if classifier not in DEFAULT_BASELINE_GRIDS:
        raise ValueError(f"Unknown baseline classifier: {classifier}")
    return list(
        ParameterGrid(DEFAULT_BASELINE_GRIDS[classifier] if grid is None else grid)
    )


def tune_parameters(
    candidates: list[dict[str, Any]], score: Callable[[dict[str, Any]], float]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the grid candidate with the highest mean inner ROC-AUC."""
    trials: list[dict[str, Any]] = [
        {
            "trial": index,
            "validation_score": float(score(parameters)),
            "parameters": parameters,
        }
        for index, parameters in enumerate(candidates)
    ]
    best = max(trials, key=lambda trial: trial["validation_score"])
    return best["parameters"], {
        "method": "grid_search",
        "direction": "maximize",
        "objective": "mean_inner_roc_auc",
        "n_trials": len(trials),
        "best_trial": best["trial"],
        "best_validation_score": best["validation_score"],
        "trials": trials,
    }
