"""Compose dashboard tabs; application logic belongs to services."""

import streamlit as st

from adhd_dlip.adapters.dashboard.api import render_api_experiment
from adhd_dlip.adapters.dashboard.baseline import render_baseline_experiment
from adhd_dlip.adapters.dashboard.comparison import render_comparison
from adhd_dlip.adapters.dashboard.data import render_data
from adhd_dlip.adapters.dashboard.neural import render_neural_experiment


def main() -> None:
    """Render the local model workbench without training on widget reruns."""
    st.set_page_config(page_title="ADHD_DLiP · Model lab", layout="wide")
    st.title("Model lab")
    st.caption("ADHD_DLiP · Pupil-response classification experiments")
    data, cnn, image_cnn, lstm, baseline, api, compare = st.tabs(
        [
            "Data",
            "Exp: CNN",
            "Exp: Image CNN",
            "Exp: LSTM",
            "Exp: Baseline",
            "Exp: LLM",
            "Compare",
        ]
    )
    with data:
        input_dir = render_data()
    with cnn:
        render_neural_experiment(input_dir, key="cnn")
    with image_cnn:
        render_neural_experiment(input_dir, key="image_cnn")
    with lstm:
        render_neural_experiment(input_dir, key="lstm")
    with baseline:
        render_baseline_experiment()
    with api:
        render_api_experiment(input_dir)
    with compare:
        render_comparison()
