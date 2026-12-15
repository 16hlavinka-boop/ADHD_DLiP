"""Download, prepare, inspect, clean, and load pupil datasets."""

from adhd_dlip.services.data.cleaning import clean_dataset, clean_trials
from adhd_dlip.services.data.download import DatasetSource, download_dataset
from adhd_dlip.services.data.inspection import (
    InspectionReport,
    inspect_dataset,
    plot_inspection,
)
from adhd_dlip.services.data.loading import load_trial_data
from adhd_dlip.services.data.matlab import convert_dataset
from adhd_dlip.services.data.prepare import prepare_dataset

__all__ = [
    "DatasetSource",
    "InspectionReport",
    "clean_dataset",
    "clean_trials",
    "convert_dataset",
    "download_dataset",
    "inspect_dataset",
    "load_trial_data",
    "plot_inspection",
    "prepare_dataset",
]
