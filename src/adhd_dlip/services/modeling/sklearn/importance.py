"""How much each baseline relies on its features, measured on held-out participants."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from adhd_dlip.services.data.provenance import feature_dataset_fingerprint
from adhd_dlip.services.experiments.records import NestedCVRunResult
from adhd_dlip.services.features import load_feature_dataset
from adhd_dlip.services.modeling.sklearn.fit import positive_class_probabilities
from adhd_dlip.services.modeling.sklearn.inputs import aggregate_feature_data
from adhd_dlip.services.modeling.sklearn.models.estimators import build_baseline

# The first group with a matching beginning; everything else describes the pupil level.
FEATURE_GROUPS = {
    "Frequency strength": ("fft_abs", "fft_aggregated", "welch_"),
    "Frequency phase": ("fft_angle", "fft_real", "fft_imag"),
    "Size of changes": ("change_quantiles", "cid_ce"),
    "Linear trends": ("agg_linear_trend", "linear_trend"),
    "Velocity and acceleration": (
        "mean_velocity",
        "max_velocity",
        "max_accumulated_velocity",
        "max_acceleration",
        "min_acceleration",
        "mean_acceleration",
    ),
    "Dependence over time": ("c3_", "ar_coefficient"),
    "Peaks and timing": (
        "number_",
        "first_location",
        "last_location",
        "index_mass",
        "energy_ratio",
    ),
    "Spread and shape": ("variance", "std", "kurtosis", "skewness", "range_count"),
}


def feature_group(name: str) -> str:
    """The kind of signal property a feature describes."""
    for group, beginnings in FEATURE_GROUPS.items():
        if name.startswith(beginnings):
            return group
    return "Pupil level"


def feature_importance(
    runs: Sequence[NestedCVRunResult], *, repeats: int = 50
) -> pd.DataFrame:
    """Drop in held-out ROC-AUC when a group of features is shuffled.

    Every outer fold is fitted again with its selected parameters. Shuffling a whole
    group between the held-out participants removes its information; shuffling single
    features would not, because many of them are nearly copies of each other.
    """
    rows = []
    for split, run in enumerate(runs, start=1):
        input_dir = Path(run.dataset_path)
        if feature_dataset_fingerprint(input_dir) != run.dataset_id:
            raise ValueError("The features changed since the baselines were evaluated.")
        data = load_feature_dataset(input_dir)
        X, y, groups = aggregate_feature_data(data)
        names = data.columns.drop(["subject_id", "adhd_label", "signal_row"])
        labels = np.asarray([feature_group(name) for name in names])
        columns = {name: np.flatnonzero(labels == name) for name in np.unique(labels)}
        seed = run.parameters["random_state"]
        for fold in run.folds:
            train = np.isin(groups, fold.train_subjects)
            test = np.isin(groups, fold.test_subjects)
            model = build_baseline(
                run.parameters["classifier"], fold.parameters, seed, y[train]
            ).fit(X[train], y[train])
            base = roc_auc_score(y[test], positive_class_probabilities(model, X[test]))
            rng = np.random.default_rng((seed, fold.outer_fold))
            orders = rng.permuted(np.tile(np.arange(test.sum()), (repeats, 1)), axis=1)
            for name, indices in columns.items():
                shuffled = np.tile(X[test], (repeats, 1))
                shuffled[:, indices] = X[test][orders.ravel()][:, indices]
                scores: NDArray[np.float64] = positive_class_probabilities(
                    model, shuffled
                ).reshape(repeats, -1)
                drop = base - np.mean([roc_auc_score(y[test], s) for s in scores])
                rows.append(
                    {
                        "Split": split,
                        "Outer fold": fold.outer_fold,
                        "Group": name,
                        "Features": len(indices),
                        "Drop": float(drop),
                    }
                )
    return pd.DataFrame(rows)
