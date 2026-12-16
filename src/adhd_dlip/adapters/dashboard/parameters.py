"""Compact fixed-value and search-space controls for both sequence models."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st

from adhd_dlip.services.experiments.reports import parameter_label
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    ImageCNNConfig,
    KerasConfig,
    LSTMConfig,
    SearchSpace,
    TrialPooling,
    default_search_space,
)
from adhd_dlip.services.modeling.keras.inputs import configure_input_shape

CONFIG_TYPES: dict[str, type[KerasConfig]] = {
    "cnn": CNNConfig,
    "lstm": LSTMConfig,
    "image_cnn": ImageCNNConfig,
}

PARAMETER_HELP = {
    "subsample_factor": "Averages every n samples into one, shortening each trial.",
    "include_missingness_mask": "Adds an input channel marking missing samples.",
    "pooling": "Combines a participant's trials by learned attention or the mean.",
    "dropout": "Fraction of units dropped during training to limit overfitting.",
    "learning_rate": "Optimizer step size.",
    "batch_size": "Participants per training step.",
    "patience": "Epochs without validation improvement before stopping early.",
    "n_layers": "Number of convolution blocks (CNN) or recurrent layers (LSTM).",
    "filters": "Filters per convolution block; only the first Layers are used.",
    "kernel_sizes": "Kernel size per convolution block; only the first Layers "
    "are used.",
    "activation": "Activation function of the convolution blocks.",
    "pool_size": "Downsampling after each convolution block.",
    "units": "Hidden units per recurrent layer.",
}


def _fixed_control(name: str, value: Any, *, key: str, disabled: bool) -> Any:
    """Use native scalar controls; complete profiles remain JSON arrays."""
    options: dict[str, Any] = {
        "key": key,
        "disabled": disabled,
        "label_visibility": "collapsed",
    }
    label = f"Fixed {name.replace('_', ' ')}"
    if isinstance(value, bool):
        return st.checkbox(label, value=value, **options)
    if name == "pooling":
        choices = [member.value for member in TrialPooling]
        return st.selectbox(label, choices, index=choices.index(value), **options)
    if type(value) is int:
        return st.number_input(label, min_value=1, value=value, step=1, **options)
    if type(value) is float:
        return st.number_input(
            label,
            min_value=0.0,
            max_value=1.0 if name == "dropout" else None,
            value=value,
            step=0.1 if name == "dropout" else 0.0001,
            format="%.6g",
            **options,
        )
    if isinstance(value, (tuple, list)):
        return st.text_input(
            label,
            json.dumps(value),
            help="Profile as a JSON array, e.g. [16, 32, 64].",
            **options,
        )
    return st.text_input(label, str(value), **options)


def _range_control(
    name: str, value: Any, specification: dict[str, Any], *, key: str, disabled: bool
) -> dict[str, Any]:
    """Edit bounds and spacing while retaining the backend distribution format."""
    integer = type(value) is int
    numeric = int if integer else float
    choices = specification.get("choices", [value])
    increment = 1 if integer else 0.1 if name == "dropout" else 0.0001
    bounds = st.columns(2)
    limits = {}
    for column, bound, label, default in (
        (bounds[0], "low", "Minimum", min(choices)),
        (bounds[1], "high", "Maximum", max(choices)),
    ):
        limits[bound] = column.number_input(
            label,
            min_value=1 if integer else 0.0,
            max_value=1.0 if name == "dropout" else None,
            value=numeric(specification.get(bound, default)),
            step=increment,
            format="%d" if integer else "%.6g",
            key=f"{key}_{bound}",
            disabled=disabled,
            persist_state="session",
        )
    modes = ["Linear", "Log"] if integer else ["Continuous", "Stepped", "Log"]
    default_mode = "Linear" if integer else "Continuous"
    if specification.get("log"):
        default_mode = "Log"
    elif specification.get("step") is not None and not integer:
        default_mode = "Stepped"
    spacing = st.selectbox(
        "Spacing",
        modes,
        index=modes.index(default_mode),
        key=f"{key}_spacing",
        disabled=disabled,
        persist_state="session",
    )
    step = st.number_input(
        "Step",
        min_value=1 if integer else 0.0,
        value=numeric(specification.get("step", 1 if integer else 0.0001)),
        step=increment,
        format="%d" if integer else "%.6g",
        key=f"{key}_step",
        disabled=disabled or spacing == "Log" or spacing == "Continuous",
        persist_state="session",
    )
    result = {"type": "int" if integer else "float", **limits}
    if spacing == "Log":
        result["log"] = True
    elif spacing == "Stepped" or (integer and step != 1):
        result["step"] = step
    return result


def _search_control(
    name: str, value: Any, specification: dict[str, Any], *, key: str, disabled: bool
) -> dict[str, Any] | str:
    if isinstance(value, (tuple, list)):
        return st.text_area(
            "Profile search (JSON)",
            json.dumps(specification),
            key=f"{key}_search_json",
            disabled=disabled,
            help="Categorical choices contain complete filter or kernel profiles.",
        )
    if type(value) in (int, float):
        kinds = ["Range", "Choices"]
        kind = st.selectbox(
            "Search type",
            kinds,
            index=0 if specification["type"] in {"int", "float"} else 1,
            key=f"{key}_search_kind",
            disabled=disabled,
        )
        if kind == "Range":
            return _range_control(
                name, value, specification, key=key, disabled=disabled
            )
    choices = specification.get("choices", [value])
    selected = st.multiselect(
        "Choices",
        choices,
        default=choices,
        accept_new_options=name not in {"pooling", "include_missingness_mask"},
        format_func=lambda choice: (
            ("Yes" if choice else "No") if isinstance(choice, bool) else str(choice)
        ),
        key=f"{key}_choices",
        disabled=disabled,
        persist_state="session",
        help="Select values; type a new value and press Enter to add it.",
    )
    return {"type": "categorical", "choices": selected}


def parameter_controls(input_dir: Path | None, *, key: str) -> list[dict[str, Any]]:
    """Edit fixed values and searchable ranges without changing training controls."""
    config = CONFIG_TYPES[key]()
    if input_dir is not None:
        config = configure_input_shape(input_dir, config)
    try:
        space = default_search_space(config)
    except ValueError:
        space = {}
    alternatives = {
        "pooling": [member.value for member in TrialPooling],
        "include_missingness_mask": [True, False],
    }
    st.caption(
        "Check Tune to search a parameter. Unused controls are disabled and ignored. "
        "Uncheck all to use fixed values. Profiles use JSON arrays."
    )
    widths = (2, 0.7, 2, 2)
    parameters = {
        name: value
        for name, value in asdict(config).items()
        if name
        not in {
            "input_length",
            "input_height",
            "input_channels",
            "epochs",
            "random_state",
        }
    }
    inputs = {
        "subsample_factor",
        "include_missingness_mask",
    }
    optimization = {"learning_rate", "batch_size", "patience"}
    groups = (
        ("Input preparation", inputs),
        ("Model hyperparameters", parameters.keys() - inputs - optimization),
        ("Optimization hyperparameters", parameters.keys() & optimization),
    )
    rows = []
    for title, names in groups:
        with st.expander(title):
            if isinstance(config, ImageCNNConfig) and title == "Input preparation":
                capacity = st.number_input(
                    "Trial capacity",
                    min_value=1,
                    value=config.input_height,
                    key=f"{key}_input_height_fixed",
                    help=(
                        "Fixed before cross-validation. Participants exceeding "
                        "this limit are rejected; trials are never cropped."
                    ),
                )
                rows.append(
                    {
                        "Name": "input_height",
                        "Tune": False,
                        "Fixed value": capacity,
                        "Profile": False,
                    }
                )
            for column, column_title in zip(
                st.columns(widths),
                ("Parameter", "Tune", "Fixed value", "Search settings"),
                strict=True,
            ):
                column.markdown(f"**{column_title}**")
            for name, value in parameters.items():
                if name not in names:
                    continue
                label = parameter_label(name)
                prefix = f"{key}_{name}"
                columns = st.columns(widths)
                columns[0].markdown(label, help=PARAMETER_HELP.get(name))
                tune = columns[1].checkbox(
                    f"Tune {label}",
                    value=name in space,
                    key=f"{prefix}_tune",
                    label_visibility="collapsed",
                )
                with columns[2]:
                    fixed = _fixed_control(
                        name, value, key=f"{prefix}_fixed", disabled=tune
                    )
                specification = space.get(
                    name,
                    {"type": "categorical", "choices": alternatives.get(name, [value])},
                )
                with columns[3].popover(
                    "Edit search", disabled=not tune, key=f"{prefix}_search_editor"
                ):
                    search = _search_control(
                        name, value, specification, key=prefix, disabled=not tune
                    )
                rows.append(
                    {
                        "Name": name,
                        "Parameter": label,
                        "Tune": tune,
                        "Fixed value": fixed,
                        "Search space": search,
                        "Profile": isinstance(value, (tuple, list)),
                        "Value type": type(value),
                    }
                )
    return rows


def selected_parameters(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], SearchSpace]:
    """Parse only active settings; disabled values can remain unfinished."""
    fixed: dict[str, Any] = {}
    search: SearchSpace = {}
    for row in rows:
        name = row["Name"]
        if row["Tune"]:
            raw = row["Search space"]
            value = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if not isinstance(value, dict):
                raise ValueError(f"Provide a search-space object for {name}.")
            if value.get("type") == "categorical" and row["Value type"] in (int, float):
                try:
                    value["choices"] = list(
                        dict.fromkeys(
                            row["Value type"](choice) for choice in value["choices"]
                        )
                    )
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"Choices for {name} must be numeric values."
                    ) from error
            search[name] = value
        else:
            fixed[name] = (
                json.loads(row["Fixed value"]) if row["Profile"] else row["Fixed value"]
            )
    return fixed, search
