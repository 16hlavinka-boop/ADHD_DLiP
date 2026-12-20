"""Download, prepare, inspect, clean, and load pupil datasets."""

from adhd_dlip.services.data.heatmaps import PupilHeatmap, prepare_pupil_heatmap
from adhd_dlip.services.data.images import load_image_dataset, prepare_image_dataset
from adhd_dlip.services.data.ingestion.download import DatasetSource, download_dataset
from adhd_dlip.services.data.ingestion.matlab import convert_dataset
from adhd_dlip.services.data.ingestion.prepare import prepare_dataset
from adhd_dlip.services.data.inspection import (
    InspectionReport,
    inspect_dataset,
    plot_inspections,
)
from adhd_dlip.services.data.loading import load_trial_data
from adhd_dlip.services.data.preprocessing.cleaning import clean_dataset, clean_trials

__all__ = [
    "DatasetSource",
    "InspectionReport",
    "PupilHeatmap",
    "clean_dataset",
    "clean_trials",
    "convert_dataset",
    "download_dataset",
    "inspect_dataset",
    "load_image_dataset",
    "load_trial_data",
    "plot_inspections",
    "prepare_dataset",
    "prepare_image_dataset",
    "prepare_pupil_heatmap",
]
