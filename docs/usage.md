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

## Model experiments

```bash
uv run adhd-dlip tune --model cnn --trials 10
uv run adhd-dlip tune --model lstm --trials 10
uv run adhd-dlip train --tuning tuning/<tuning-id>.json
uv run adhd-dlip train --model lstm --epochs 50
uv run adhd-dlip train --model lstm --subsample-factor 20
uv run adhd-dlip compare
uv run adhd-dlip compare <cnn-run-id> <lstm-run-id> \
  --output results/comparison.csv --roc-output results/roc.html
```

`tune` saves validation-only searches to `tuning/`. `train` defaults to CNN,
infers the model and settings from `--tuning` when supplied, and saves evaluated
runs to `results/`. Saved parameters receive the same compatibility checks as
the dashboard; explicit overrides must remain compatible. `compare` lists runs
when no IDs are supplied and compares only matching datasets and participant
splits. ROC exports are self-contained HTML. Use `--help` for paths and budgets.

## Dashboard

```bash
uv run adhd-dlip dashboard
```

Use the Data tab to prepare, inspect, and clean data, then run experiments in
Exp: CNN or Exp: LSTM. Compare saved runs in Compare; only identical datasets
and participant splits are grouped. Use validation loss for tuning and test
metrics for final comparison. Run records are stored locally in `results/`;
each participant's trials are trained jointly as a bag. Learned attention
weights pool trial features before a single participant-level prediction. The
participant split is unchanged, so all of one participant's trials remain
together.
Use **Tune and save parameters** in either experiment tab to search learning
rate (0.0001–0.01), dropout (0.1–0.5), participant batch size (1/2/4), and
model size (CNN base filters: 8/16/32; LSTM units: 16/32/64). Layer count is also
searched:
1–10 convolution/pooling blocks for CNN, and 1–5 recurrent layers for LSTM.
Optuna also selects the subsampling factor from 5/16/20, giving 1600/500/400
samples for the full-resolution 8000-sample trials. Inputs are averaged while
ignoring NaNs, standardized per trial, then zero-filled. Training reuses the
saved factor automatically; manual runs default to 5 (`1` keeps all samples).
CNN depth is capped when needed to keep at least one sample after pooling.
Filters double per block up to a cap of 128. Depth ranges are informed by
[McFly's search defaults](https://mcfly.readthedocs.io/en/latest/technical_doc.html),
whose architectures differ from ours; validation must establish suitable depths.
The parameter-search budget defaults to 10 candidate trials for a quick
exploratory run; a thorough search needs a larger budget. Maximum epochs applies
to each candidate. Selection uses validation loss only.
Small JSON artifacts in `tuning/` contain selected parameters, candidate scores, and
compatibility metadata and can be committed. Select saved parameters under
**Parameters**, then **Run experiment** separately to train and evaluate on test
participants. Reuse requires matching data, participant splits, fixed training
settings, model code, validation strategy, and runtime versions. Evaluated runs
reference the tuning artifact by ID; they remain in `results/`.
Use `--port` and `--headless` to control the local server.
