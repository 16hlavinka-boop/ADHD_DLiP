"""Load the data and run every experiment of the notebook."""

import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from functools import partial
from pathlib import Path

from adhd_dlip.adapters.notebook.live import LiveView, LoadingView
from adhd_dlip.adapters.progress import ProgressTracker
from adhd_dlip.services.artifacts import atomic_directory
from adhd_dlip.services.data import clean_dataset, prepare_dataset
from adhd_dlip.services.data.images import prepare_image_dataset
from adhd_dlip.services.data.provenance import (
    dataset_fingerprint,
    feature_dataset_fingerprint,
)
from adhd_dlip.services.experiments import (
    NestedCVRunResult,
    find_baseline_run,
    find_nested_run,
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.experiments.api import APIResponse
from adhd_dlip.services.experiments.api_evaluation import api_evaluation
from adhd_dlip.services.experiments.evaluation import EvaluationRun
from adhd_dlip.services.experiments.published import PublishedResults
from adhd_dlip.services.features import FEATURE_DATA_FILENAME, prepare_feature_dataset
from adhd_dlip.services.modeling import (
    APIConfig,
    SearchSpace,
    TimEEConfig,
    run_api_batch,
    run_nested_baseline_experiment,
    run_nested_experiment,
    run_timee_experiment,
)
from adhd_dlip.services.modeling.config import DEFAULT_WORKERS
from adhd_dlip.services.modeling.keras.config import (
    KerasConfig,
    model_name,
    resolve_search_space,
)
from adhd_dlip.services.modeling.keras.inputs import configure_input_shape
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    BaselineGrid,
)

LLM_ATTEMPTS = 3
"""How often an answer that breaks the requested format is asked for again."""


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
    split. Runs in ``published_dir`` or ``output_dir`` that match are reused. Each new
    run is saved as soon as it finishes, and an interrupted network continues after its
    last finished trials.
    """

    prepared: Path
    cleaned: Path
    features: Path
    _: KW_ONLY
    baseline_grids: Mapping[str, BaselineGrid]
    llm_experiments: Mapping[str, APIConfig]
    timee_experiments: Mapping[str, TimEEConfig]
    network_experiments: Mapping[str, tuple[KerasConfig, SearchSpace]]
    splits: Sequence[int]
    outer_folds: int
    inner_folds: int
    n_trials: int
    refits: int
    output_dir: Path
    workers: int = DEFAULT_WORKERS
    published_dir: Path | None = None

    def __post_init__(self) -> None:
        self.feature_id = feature_dataset_fingerprint(self.features)
        self.dataset_id = dataset_fingerprint(self.cleaned)
        self.published = PublishedResults()
        if self.published_dir:
            self.published = PublishedResults.load(self.published_dir, self.prepared)
        self.saved, errors = load_nested_cv_runs(self.output_dir)
        for error in errors:
            print(f"Skipped unreadable nested-CV run: {error}")

    def run(self) -> dict[str, list[NestedCVRunResult | EvaluationRun]]:
        """Run everything, with live progress below the notebook cell.

        LLMs come first, while the proxy's sign-in is fresh. One that fails does not
        hold up the training: it is tried again at the end, and only then raises an
        error.
        """
        llms: dict[str, Callable[[int], EvaluationRun]] = {
            name: partial(self._llm, config)
            for name, config in self.llm_experiments.items()
        }
        trained: dict[str, Callable[[int], NestedCVRunResult]] = {
            **{
                BASELINE_CLASSIFIERS[classifier]: partial(
                    self._baseline, classifier, grid
                )
                for classifier, grid in self.baseline_grids.items()
            },
            **{
                name: partial(self._timee, config)
                for name, config in self.timee_experiments.items()
            },
            **{
                name: partial(self._network, name, config, space)
                for name, (config, space) in self.network_experiments.items()
            },
        }
        models: Mapping[str, Callable[[int], NestedCVRunResult | EvaluationRun]] = {
            **trained,
            **llms,
        }
        jobs = [(name, split) for name in llms for split in self.splits]
        jobs += [(name, split) for split in self.splits for name in trained]
        self.view = LiveView(list(models), self.splits)
        runs = {}
        for name, split in jobs:
            self.view.begin_run(name, split)
            try:
                run = models[name](split)
            except (OSError, ValueError) as error:
                if name not in llms:
                    raise
                self.view.fail_run(name, split, str(error))
                if jobs.count((name, split)) == 1:
                    jobs.append((name, split))
            else:
                runs[name, split] = run
                self.view.finish_run(name, split, run.metrics_summary["ROC-AUC"][0])
        if self.view.problems:
            raise RuntimeError(
                "The LLM runs are not finished; everything else is saved. Fix the "
                f"problem and run this again: {self.view.problems}"
            )
        self.view.clear()
        return {name: [runs[name, split] for split in self.splits] for name in models}

    def _find(
        self,
        matches: Callable[[list[NestedCVRunResult]], NestedCVRunResult | None],
        metadata: Path,
        dataset_id: str,
    ) -> NestedCVRunResult | None:
        return self.published.find(matches, metadata, dataset_id) or matches(self.saved)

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
        metadata = self.features / FEATURE_DATA_FILENAME
        run = self._find(matches, metadata, self.feature_id)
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

    def _timee(self, config: TimEEConfig, split: int) -> NestedCVRunResult:
        config = replace(config, random_state=split)
        return self.published.find_timee(
            self.cleaned,
            config,
            outer_folds=self.outer_folds,
            inner_folds=self.inner_folds,
        ) or run_timee_experiment(
            self.cleaned,
            config=config,
            outer_folds=self.outer_folds,
            inner_folds=self.inner_folds,
            output_dir=self.output_dir,
            weights_dir=self.cleaned.parent / "timee",
            on_status=self.view.report,
        )

    def _network(
        self, name: str, config: KerasConfig, space: SearchSpace, split: int
    ) -> NestedCVRunResult:
        config = configure_input_shape(
            self.cleaned, replace(config, random_state=split)
        )
        matches = partial(
            find_nested_run,
            config=config,
            search_space=resolve_search_space(config, space),
            model=model_name(config),
            dataset_id=self.dataset_id,
            outer_folds=self.outer_folds,
            inner_folds=self.inner_folds,
            n_trials=self.n_trials,
            refits=self.refits,
        )
        run = self._find(matches, self.cleaned / "trials.parquet", self.dataset_id)
        if run is None:
            fits = (self.n_trials if space else 1) * self.inner_folds + self.refits
            self.view.tracker = ProgressTracker(
                tuned=bool(space),
                n_layers=config.n_layers,
                fits=self.outer_folds * fits,
            )
            unfinished = self.output_dir / "unfinished" / f"{name} split {split}"
            run = run_nested_experiment(
                self.cleaned,
                config=config,
                outer_folds=self.outer_folds,
                inner_folds=self.inner_folds,
                n_trials=self.n_trials,
                refits=self.refits,
                workers=self.workers,
                search_space=space,
                checkpoint_dir=unfinished,
                on_progress=self.view.update,
            )
            save_nested_cv_run(run, self.output_dir)
            shutil.rmtree(unfinished, ignore_errors=True)
        return run

    def _llm(self, config: APIConfig, split: int) -> EvaluationRun:
        """Two chats per outer fold; saved answers to the same request are reused."""
        config = replace(config, random_state=split, outer_folds=self.outer_folds)
        self.view.report("Preparing the participants' heatmaps…", 0)
        prepare_image_dataset(self.cleaned, row_order_seed=config.row_order_seed)
        published = self.published.find_llm(self.cleaned, config)
        if published:
            return published
        for _ in range(LLM_ATTEMPTS):
            answers: list[APIResponse] = []
            for answer in run_api_batch(
                self.cleaned,
                config=config,
                output_dir=self.output_dir,
                on_status=lambda message, done=answers: self.view.report(  # type: ignore[misc]
                    message, len(done) / self.outer_folds
                ),
            ):
                answers.append(answer)
            if all(answer.complete for answer in answers):
                return api_evaluation(answers)
        problems = {
            answer.validation_error for answer in answers if not answer.complete
        }
        raise ValueError(f"No valid answer after {LLM_ATTEMPTS} requests: {problems}")
