"""The steps of each network, with the values its outer folds chose."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from adhd_dlip.services.experiments.records import NestedCVRunResult


@dataclass
class Block:
    """One step of a network; trained steps have weights that are fitted here."""

    title: str
    details: tuple[str, ...] = ()
    trained: bool = False
    per_trial: bool = False
    url: str = ""


def architecture_blocks(runs: Sequence[NestedCVRunResult]) -> list[Block]:
    """Steps from input to score, summarized over all outer folds of a model."""
    folds = [fold.parameters for run in runs for fold in run.folds]

    def chosen(name: str) -> list[Any]:
        return [parameters[name] for parameters in folds]

    if runs[0].parameters.get("model_family") == "timee":
        return _timee_blocks(chosen, runs[0].parameters["draws"])
    points = f"{_span(chosen('input_length'))} time points"
    end = [
        Block(
            "ADHD score",
            (f"dropout {_span(chosen('dropout'))}", "sigmoid"),
            trained=True,
        )
    ]
    if "units" in folds[0]:
        encoder = [
            Block(
                "LSTM",
                (
                    f"{_span(chosen('n_layers'))} layers",
                    f"{_span(chosen('units'))} units",
                    "last time step",
                ),
                trained=True,
                per_trial=True,
            )
        ]
    else:
        layers = [
            (parameters["filters"][:depth], parameters["kernel_sizes"][:depth])
            for parameters, depth in zip(folds, chosen("n_layers"), strict=True)
        ]
        kernels = _span(size for _, sizes in layers for size in sizes)
        convolution = (
            f"{_span(chosen('n_layers'))} layers",
            f"kernels {kernels}"
            + (", along time" if "input_height" in folds[0] else ""),
            f"{_span(width for widths, _ in layers for width in widths)} filters",
            *_counts(chosen("activation"), {"elu": "ELU", "relu": "ReLU"}.__getitem__),
            f"max pool {_span(chosen('pool_size'))}",
        )
        if "input_height" in folds[0]:
            return [
                Block(
                    "Participant map",
                    (
                        f"{_span(chosen('input_height'))} trial rows",
                        points,
                        "pupil + mask",
                    ),
                ),
                Block("2D convolutions", convolution, trained=True),
                Block("Average", ("over trials and time",)),
                *end,
            ]
        encoder = [
            Block("1D convolutions", convolution, trained=True, per_trial=True),
            Block("Average", ("over time",), per_trial=True),
        ]
    mask = _counts(
        chosen("include_missingness_mask"),
        lambda used: "pupil + mask" if used else "pupil only",
    )
    return [
        Block("Trial", (points, *mask), per_trial=True),
        *encoder,
        Block(
            "Pool trials",
            _counts(chosen("pooling"), str),
            trained="attention" in chosen("pooling"),
        ),
        *end,
    ]


def _timee_blocks(chosen: Any, draws: int) -> list[Block]:
    factors = chosen("subsample_factor")
    mask = _counts(
        chosen("include_missingness_mask"),
        lambda used: "pupil + mask" if used else "pupil only",
    )
    return [
        Block(
            "Example trials",
            (
                f"{_span(chosen('examples_per_participant'))} per participant",
                "with labels",
            ),
        ),
        Block(
            "Trial",
            (f"subsampled by {_span(factors)}", *mask),
            per_trial=True,
        ),
        Block(
            "TimEE",
            ("pretrained", "compares the trial", "with the examples"),
            per_trial=True,
            url="https://github.com/automl/timee",
        ),
        Block("Average", ("over trials", f"and {draws} draws")),
        Block("ADHD score"),
    ]


def _span(values: Iterable[float]) -> str:
    """The chosen values: a single one, two, or the lowest to the highest."""
    unique = sorted(set(values))
    if len(unique) == 2:
        return f"{unique[0]:g} or {unique[1]:g}"
    return "–".join(f"{value:g}" for value in dict.fromkeys((unique[0], unique[-1])))


def _counts(values: Sequence[Any], label: Any) -> tuple[str, ...]:
    """The chosen options, most common first, with how many folds chose each."""
    counts = Counter(map(label, values)).most_common()
    if len(counts) == 1:
        return (str(counts[0][0]),)
    return tuple(f"{name} ({count}×)" for name, count in counts)
