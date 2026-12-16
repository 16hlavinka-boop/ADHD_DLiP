"""Load the data and run every experiment of the notebook."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from functools import partial
from pathlib import Path

from adhd_dlip.adapters.notebook.live import LiveView, LoadingView
from adhd_dlip.services.artifacts import atomic_directory
from adhd_dlip.services.data import clean_dataset, prepare_dataset
from adhd_dlip.services.data.provenance import feature_dataset_fingerprint
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    find_baseline_run,
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.features import FEATURE_DATA_FILENAME, prepare_feature_dataset
from adhd_dlip.services.modeling import run_nested_baseline_experiment
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    BaselineGrid,
)


def load_data(data_dir: Path) -> tuple[Path, Path, Path]:
    """Prepared, cleaned, and feature datasets, creating only the missing ones."""
    view = LoadingView()
    prepared = prepare_dataset(data_dir=data_dir, on_progress=view.update)
    cleaned, features = data_dir / "cleaned", data_dir / "feature_engineered"
    if not cleaned.exists():
        view.update("cleaning")
        atomic_directory(cleaned, partial(clean_dataset, prepared))
    if not (features / FEATURE_DATA_FILENAME).is_file():
        prepare_feature_dataset(
            prepared, features, progress_callback=partial(view.update, "features")
        )
    view.clear()
    return prepared, cleaned, features


@dataclass
class Experiments:
    """Every model of the notebook, run once per split.

    A split is a seed that assigns participants to folds; tuning starts over on every
    split. Saved runs in ``output_dir`` that match are reused, and each new run is saved
    as soon as it finishes.
    """

    features: Path
    _: KW_ONLY
    baseline_grids: Mapping[str, BaselineGrid]
    splits: Sequence[int]
    outer_folds: int
    inner_folds: int
    output_dir: Path

    def __post_init__(self) -> None:
        self.feature_id = feature_dataset_fingerprint(self.features)
        self.saved, errors = load_nested_cv_runs(self.output_dir)
        for error in errors:
            print(f"Skipped unreadable nested-CV run: {error}")

    def run(self) -> dict[str, list[NestedCVRunResult]]:
        """Run everything, with live progress below the notebook cell."""
        models: dict[str, Callable[[int], NestedCVRunResult]] = {
            BASELINE_CLASSIFIERS[classifier]: partial(self._baseline, classifier, grid)
            for classifier, grid in self.baseline_grids.items()
        }
        self.view = LiveView(list(models), self.splits)
        runs: dict[str, list[NestedCVRunResult]] = {name: [] for name in models}
        for split in self.splits:
            for name, model in models.items():
                self.view.begin_run(name, split)
                run = model(split)
                runs[name].append(run)
                self.view.finish_run(name, split, run.metrics_summary["ROC-AUC"][0])
        self.view.clear()
        return runs

    def _baseline(
        self, classifier: str, grid: BaselineGrid, split: int
    ) -> NestedCVRunResult:
        matches = partial(
            find_baseline_run,
            classifier=classifier,
            dataset_id=self.feature_id,
            outer_folds=self.outer_folds,
            inner_folds=self.inner_folds,
            random_state=split,
            grid=grid,
        )
        run = matches(self.saved)
        if run is None:
            run = run_nested_baseline_experiment(
                self.features,
                classifiers=(classifier,),
                outer_folds=self.outer_folds,
                inner_folds=self.inner_folds,
                random_state=split,
                parameter_grids={classifier: grid},
            )[classifier]
            save_nested_cv_run(run, self.output_dir)
        return run
