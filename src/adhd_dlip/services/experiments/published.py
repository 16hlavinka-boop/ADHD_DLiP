"""Our published results, reused on other computers.

A saved run of your own must match exactly, down to the package versions and the
prepared files. Published runs come from another computer, where these can differ, so
they are matched on the values of the data, the settings, and the model code.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pyarrow.parquet as pq

from adhd_dlip.services.artifacts import atomic_write
from adhd_dlip.services.data.images import IMAGE_SETTINGS
from adhd_dlip.services.data.provenance import dataset_fingerprint, read_source_id
from adhd_dlip.services.experiments.api import APIResponse
from adhd_dlip.services.experiments.api_evaluation import (
    APIRun,
    api_evaluation,
    load_api_runs,
)
from adhd_dlip.services.experiments.compatibility import package_versions
from adhd_dlip.services.experiments.records import (
    NestedCVRunResult,
    load_nested_cv_runs,
    record_json,
)
from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.models.uva import API_PROTOCOL
from adhd_dlip.services.modeling.timee.config import TimEEConfig
from adhd_dlip.services.modeling.timee.validate import _implementation_id
from adhd_dlip.services.modeling.timee.weights import REPOSITORY, REVISION

DATA_FILE = "data.sha256"


@dataclass
class PublishedResults:
    """The runs of one release, found again for a dataset prepared here."""

    runs: list[NestedCVRunResult] = field(default_factory=list)
    answers: list[APIResponse] = field(default_factory=list)

    @classmethod
    def load(cls, directory: Path, prepared: Path) -> "PublishedResults":
        """Read the unpacked results if they belong to the data in ``prepared``."""
        if not directory.is_dir():
            return cls()
        if (directory / DATA_FILE).read_text() != _data_values(prepared):
            print("The published results belong to other data and are not used.")
            return cls()
        runs, errors = load_nested_cv_runs(directory)
        if errors:
            raise ValueError(f"Cannot read the published results: {errors}")
        answers = [
            APIResponse(**json.loads(path.read_text(encoding="utf-8")))
            for path in sorted((directory / "api").glob("*.json"))
        ]
        return cls(runs, answers)

    def _local_runs(self, metadata: Path, dataset_id: str) -> list[NestedCVRunResult]:
        """The runs, pointed at the dataset prepared here."""
        return [
            replace(
                run,
                dataset_id=dataset_id,
                dataset_path=str(metadata.parent.resolve()),
                source_id=read_source_id(metadata),
            )
            for run in self.runs
        ]

    def find(
        self,
        matches: Callable[[list[NestedCVRunResult]], NestedCVRunResult | None],
        metadata: Path,
        dataset_id: str,
    ) -> NestedCVRunResult | None:
        """Apply the check for saved runs, whatever package versions were used.

        ``metadata`` is the Parquet file of the dataset the model gets.
        """
        for run in self._local_runs(metadata, dataset_id):
            if matches([replace(run, versions=package_versions())]):
                return run
        return None

    def find_timee(
        self, cleaned: Path, config: TimEEConfig, *, outer_folds: int, inner_folds: int
    ) -> NestedCVRunResult | None:
        settings = {
            "model_family": "timee",
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "random_state": config.random_state,
            "draws": config.draws,
            "weights": f"{REPOSITORY}@{REVISION[:12]}",
        }
        candidates = json.dumps(config.candidates(), sort_keys=True)
        for run in self._local_runs(
            cleaned / "trials.parquet", dataset_fingerprint(cleaned)
        ):
            if (
                {name: run.parameters.get(name) for name in settings} == settings
                and run.implementation_id == _implementation_id()
                and all(
                    json.dumps(
                        [trial["parameters"] for trial in fold.study["trials"]],
                        sort_keys=True,
                    )
                    == candidates
                    for fold in run.folds
                )
            ):
                return run
        return None

    def find_llm(self, cleaned: Path, config: APIConfig) -> APIRun | None:
        settings = {
            "model": config.model,
            "prompt": config.prompt,
            "outer_folds": config.outer_folds,
            "random_state": config.random_state,
            "row_order_seed": config.row_order_seed,
            "api_protocol": API_PROTOCOL,
        }
        source_id = read_source_id(cleaned / "trials.parquet")
        answers = [
            replace(
                answer,
                dataset_path=str(cleaned.resolve()),
                request=answer.request | {"source_id": source_id},
            )
            for answer in self.answers
            if {name: answer.request[name] for name in settings} == settings
            and all(
                image["representation"][name] == value
                for image in answer.request["images"]
                for name, value in IMAGE_SETTINGS.items()
            )
        ]
        return api_evaluation(answers) if answers else None


def _data_values(prepared: Path) -> str:
    """Hash the prepared values; the files also depend on the package versions."""
    with (prepared / "X.npy").open("rb") as signals:
        digest = hashlib.file_digest(signals, "sha256")
    trials = pq.read_table(prepared / "trials.parquet").to_pylist()
    digest.update(json.dumps(trials, default=str).encode())
    return digest.hexdigest()


def pack_results(results_dir: Path, prepared: Path, archive: Path) -> str:
    """Write the file for a release and return its checksum.

    Folder names, the proxy's chat numbers, and the images, which are prepared again
    from the data, are left out.
    """
    runs, errors = load_nested_cv_runs(results_dir)
    llm_runs, llm_errors = load_api_runs(results_dir)
    if errors or llm_errors:
        raise ValueError(f"Unreadable results: {errors + llm_errors}")
    if {run.source_id for run in runs} != {dataset_fingerprint(prepared)}:
        raise ValueError("The results belong to other data.")
    files = {DATA_FILE: _data_values(prepared)} | {
        f"nested-cv/{run.run_id}.json": record_json(
            replace(run, dataset_path=Path(run.dataset_path).name)
        )
        for run in runs
    }
    for answer in (answer for run in llm_runs for answer in run.responses):
        content = asdict(answer) | {"dataset_path": Path(answer.dataset_path).name}
        for response in content["responses"]:
            response.pop("proxy_thread_id", None)
        files[f"api/{answer.run_id}.json"] = json.dumps(content, allow_nan=False)
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=9) as output:
        for name in sorted(files):
            output.writestr(ZipInfo(name), files[name], ZIP_DEFLATED)
    atomic_write(archive, buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()
