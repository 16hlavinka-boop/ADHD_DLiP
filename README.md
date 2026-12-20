# ADHD_DLiP

[![CI](https://github.com/16hlavinka-boop/ADHD_DLiP/actions/workflows/tests.yml/badge.svg)](https://github.com/16hlavinka-boop/ADHD_DLiP/actions/workflows/tests.yml)
[![Documentation](https://img.shields.io/badge/docs-online-blue?labelColor=gray)](https://16hlavinka-boop.github.io/adhd_dlip)
[![License](https://img.shields.io/badge/license-view-blue?labelColor=gray)](https://github.com/16hlavinka-boop/ADHD_DLiP/blob/HEAD/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/16hlavinka-boop/ADHD_DLiP/blob/main/notebooks/experiments.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/16hlavinka-boop/ADHD_DLiP/blob/main/notebooks/experiments.ipynb)
![Tool Type](https://img.shields.io/badge/tool%20type-Python%20library-blue?labelColor=gray)

A research prototype comparing neural networks and an LLM on ADHD classification from children's pupil responses.

Homepage: https://16hlavinka-boop.github.io/adhd_dlip

## Purpose

This project investigates whether learned features from pupil-diameter time series can distinguish children with ADHD from controls and how these predictions compare with a hand-engineered-feature baseline and a general-purpose LLM. The proposal specifies a 1D CNN, with an LSTM variant, using the public ADHD Pupil Size Dataset. Balanced accuracy, ROC-AUC, cross-validation, and bootstrap confidence intervals are planned for evaluation. Medication-state classification and an autoencoder trained on control trials are optional extensions.

Explore when deep learning is useful on a small biomedical dataset and compare neural networks, a general-purpose LLM, and a feature-based baseline.

## Research Topics

- [Machine learning](http://edamontology.org/topic_3474)
- [Neurobiology](http://edamontology.org/topic_3304)
- [Statistics and probability](http://edamontology.org/topic_2269)

## Installation

Install from a source checkout:

```bash
uv sync --all-extras
```

## Usage

Start the dashboard from the repository root:

```bash
uv run adhd-dlip-dashboard
```

The **Exp: LLM** tab previews unannotated trial heatmaps and sends them with an editable
prompt through a running [UvA AI proxy](https://github.com/immischein/UvA-AI-proxy)
(default model: `claude-sonnet-4.6`). Start the proxy with your UvA session, then launch the
dashboard. Its **Proxy URL** defaults to `http://127.0.0.1:8000`; an optional
`.env` can set `UVA_PROXY_URL`. No API key is needed in this project.
Responses are saved locally;
see the [usage guide](docs/usage.md).

Data preparation, feature extraction, training, and comparison are also available
as a Python library for notebooks and reports. See the [usage guide](docs/usage.md)
and [Python API reference](docs/api.md).

## Functions

<details>
<summary>Standardisation and normalisation</summary>

```yaml
# biotools-function
operation:
- term: "Standardisation and normalisation"
  uri: "http://edamontology.org/operation_3435"
note: "Standardise each pupil-diameter trial using z-score normalisation after missing-value cleaning and sample averaging."
```

</details>

<details>
<summary>Statistical modelling</summary>

```yaml
# biotools-function
operation:
- term: "Statistical modelling"
  uri: "http://edamontology.org/operation_3664"
note: "Planned: fit and compare 1D CNN and LSTM classification models using pupil responses. An autoencoder trained on control trials is an optional extension for comparing reconstruction errors."
```

</details>

<details>
<summary>Classification</summary>

```yaml
# biotools-function
operation:
- term: "Classification"
  uri: "http://edamontology.org/operation_2990"
note: "Planned primary task: assign participant pupil responses to ADHD or control using trained neural networks and compare their predictions with an LLM given unannotated heatmaps of individual trials. On-medication versus off-medication classification is an optional extension."
```

</details>

<details>
<summary>Statistical calculation, Statistical inference</summary>

```yaml
# biotools-function
operation:
- term: "Statistical calculation"
  uri: "http://edamontology.org/operation_2238"
- term: "Statistical inference"
  uri: "http://edamontology.org/operation_3658"
note: "Planned: compare predictive performance using balanced accuracy and ROC-AUC, with cross-validation and bootstrap confidence intervals to quantify uncertainty."
```

</details>

## Documentation

Read the [project documentation](https://16hlavinka-boop.github.io/adhd_dlip).

- User guide: installation, configuration, usage, and examples
- Developer guide: development, tests, contribution, and reference

## Development

Set up the development environment with:

```bash
uv sync --all-extras
uv run pre-commit install
```
Run the configured checks:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contribution and code-review policy.

## Citation

If you use this software, cite it using [`CITATION.cff`](CITATION.cff).

Associated reference publication: [A Robust Machine Learning Based Framework for the Automated Detection of ADHD Using Pupillometric Biomarkers and Time Series Analysis](https://doi.org/10.1038/s41598-021-95673-5)

## Legal and Licensing

This project is licensed under `https://spdx.org/licenses/Apache-2.0.html`. See `LICENSE` for the full license text.

<!-- rs-files-templates:README:end -->
<!-- Add project-specific README content below this line; it is preserved when the generated README is refreshed. -->
