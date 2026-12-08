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
Exp: CNN or Exp: LSTM. Compare saved runs in Compare; only identical datasets
and participant splits are grouped. Use validation loss for tuning and test
metrics for final comparison. Run records are stored locally in `results/`;
scores are trial-level from a single participant split.
Use `--port` and `--headless` to control the local server.
