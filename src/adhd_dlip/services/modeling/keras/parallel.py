"""Spawn independent outer folds and relay their progress to the calling process."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from queue import Empty
from threading import Thread
from typing import TYPE_CHECKING

from adhd_dlip.services.experiments.records import NestedCVFoldResult
from adhd_dlip.services.modeling.keras.checkpoint import Checkpoint
from adhd_dlip.services.modeling.keras.config import KerasConfig, SearchSpace
from adhd_dlip.services.modeling.keras.inputs import load_sequence_data
from adhd_dlip.services.modeling.keras.validate import _run_outer_fold
from adhd_dlip.services.modeling.progress import ProgressCallback, TrainingProgress
from adhd_dlip.services.modeling.split import NestedFold

if TYPE_CHECKING:
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Event

    import keras

_events: Queue[TrainingProgress] | None = None
_cancelled: Event | None = None


def _exit_with_parent() -> None:
    """Stop training if the calling process was killed and could not clean up."""
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _initialize_worker(
    events: Queue[TrainingProgress], cancelled: Event, threads: int, quiet: bool
) -> None:
    """Limit threads and fix the operation order, so reruns give the same models."""
    import optuna
    import tensorflow as tf  # type: ignore[import-untyped]

    global _events, _cancelled
    _events, _cancelled = events, cancelled
    Thread(target=_exit_with_parent, daemon=True).start()
    # On failure the parent can stop consuming events without blocking worker exit.
    events.cancel_join_thread()
    if quiet:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tf.get_logger().setLevel("ERROR")
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()


def _report(event: TrainingProgress) -> None:
    assert _events is not None and _cancelled is not None
    if _cancelled.is_set():
        raise RuntimeError("Outer-fold training was cancelled.")
    _events.put(event)


def _kill_workers(executor: ProcessPoolExecutor) -> None:
    # Python 3.12/3.13 lack kill_workers(); keep this access local to cleanup.
    processes = executor._processes
    if processes is not None:
        for process in list(processes.values()):
            with suppress(ProcessLookupError):
                process.kill()
    # The executor context joins the workers and releases its queues.


def _run_fold[Config: KerasConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Model],
    partition: NestedFold,
    outer_index: int,
    outer_folds: int,
    inner_folds: int,
    n_trials: int,
    refits: int,
    space: SearchSpace,
    checkpoint: Checkpoint | None,
) -> NestedCVFoldResult:
    assert _cancelled is not None
    if _cancelled.is_set():
        raise RuntimeError("Outer-fold training was cancelled.")
    # Pass paths/partitions, not copies of the full signal array, through IPC.
    X, y, groups = load_sequence_data(input_dir)
    return _run_outer_fold(
        X,
        y,
        groups,
        config=config,
        build_model=build_model,
        partition=partition,
        outer_index=outer_index,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        n_trials=n_trials,
        refits=refits,
        space=space,
        checkpoint=checkpoint,
        on_progress=_report,
    )


def run_parallel_folds[Config: KerasConfig](
    input_dir: Path,
    *,
    config: Config,
    build_model: Callable[[Config], keras.Model],
    partitions: list[NestedFold],
    inner_folds: int,
    n_trials: int,
    refits: int,
    space: SearchSpace,
    workers: int,
    threads: int,
    checkpoint: Checkpoint | None,
    on_progress: ProgressCallback | None,
) -> list[NestedCVFoldResult]:
    """Keep studies isolated; only the parent calls application callbacks."""
    try:
        pickle.dumps(build_model)
    except (pickle.PicklingError, AttributeError, TypeError):
        raise ValueError(
            "Multiprocessing requires an importable model builder; "
            "use workers=1 for local callables."
        ) from None
    context = mp.get_context("spawn")
    events: Queue[TrainingProgress] = context.Queue()
    cancelled = context.Event()
    completed: set[int] = set()
    results = []
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize_worker,
            # Progress events already say what the logs would repeat.
            initargs=(events, cancelled, threads, on_progress is not None),
        ) as executor:
            pending = set()
            try:
                for index, partition in enumerate(partitions):
                    pending.add(
                        executor.submit(
                            _run_fold,
                            input_dir,
                            config=config,
                            build_model=build_model,
                            partition=partition,
                            outer_index=index,
                            outer_folds=len(partitions),
                            inner_folds=inner_folds,
                            n_trials=n_trials,
                            refits=refits,
                            space=space,
                            checkpoint=checkpoint,
                        )
                    )
                # Consume the final event from each fold before shutting down:
                # result futures and the progress queue use independent pipes.
                while pending or len(completed) < len(partitions):
                    try:
                        event = events.get(timeout=0.1)
                    except Empty:
                        pass
                    else:
                        if event.phase == "fold" and event.metrics:
                            completed.add(event.outer_fold)
                        if on_progress is not None:
                            on_progress(replace(event, completed_folds=len(completed)))
                    done, pending = wait(
                        pending, timeout=0, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        results.append(future.result())
            except BaseException:
                cancelled.set()
                for future in pending:
                    future.cancel()
                _kill_workers(executor)
                raise
    finally:
        events.close()
    return sorted(results, key=lambda fold: fold.outer_fold)
