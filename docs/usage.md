# Usage

## Installation

Install from a source checkout:

```bash
uv sync --all-extras
```

## Available commands

From the repository root, list the available commands and options:

```bash
uv run adhd-dlip --help
```

See the [generated CLI reference](cli.md) for
available commands, arguments and defaults, or the [dataset guide](data.md) for
a worked example.

For help with a specific command, use `uv run adhd-dlip <command> --help`,
for example `uv run adhd-dlip data --help`.

## Dashboard

```bash
uv run adhd-dlip dashboard
```

Use the Data tab to prepare, inspect, and clean data, then run experiments in
Exp: CNN or Exp: LSTM. CNN nested CV runs inner folds to select the stopping
epoch (the median best epoch across inner folds) and outer participant folds to
estimate performance; the existing single 60/20/20 CNN run remains available.
Compare saved single-split runs in Compare; only identical datasets and
participant splits are grouped. Run records are stored locally in `results/`,
with nested-CV records under `results/nested-cv/`. Scores are trial-level.
Use `--port` and `--headless` to control the local server.
