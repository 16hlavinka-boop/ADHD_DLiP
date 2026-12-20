"""What ``notebooks/experiments.ipynb`` uses: data, experiments, and the report."""

from adhd_dlip.adapters.notebook.html import setup
from adhd_dlip.adapters.notebook.report import (
    show_comparison,
    show_data,
    show_fit,
    show_heatmaps,
    show_model,
)
from adhd_dlip.adapters.notebook.run import Experiments, load_data

__all__ = [
    "Experiments",
    "load_data",
    "setup",
    "show_comparison",
    "show_data",
    "show_fit",
    "show_heatmaps",
    "show_model",
]
