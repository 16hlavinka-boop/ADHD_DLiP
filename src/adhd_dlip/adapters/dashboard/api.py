"""Image preview and explicit Gemini execution controls."""

import os
from pathlib import Path

import streamlit as st

from adhd_dlip.adapters.dashboard.data import _fingerprint
from adhd_dlip.adapters.dashboard.results import _run_storage
from adhd_dlip.services.experiments.api import find_api_response
from adhd_dlip.services.modeling import (
    APIConfig,
    prepare_participant_image,
    run_api_experiment,
)
from adhd_dlip.services.modeling.api.inputs import available_participants


def render_api_experiment(input_dir: Path) -> None:
    """Preview the exact input and reuse matching saved responses on reruns."""
    input_dir = Path(
        st.text_input("Pupil dataset", str(input_dir), key="api_dataset")
    ).expanduser()
    model = st.text_input("Model", APIConfig.model, key="api_model")
    prompt = st.text_area("Prompt", APIConfig.prompt, height=180, key="api_prompt")
    output_dir = _run_storage(key="api")
    st.caption(
        "Use a Gemini API key from a free-tier project. "
        "Requests stop on quota errors, without automatic retries or model changes."
    )
    try:
        config = APIConfig(model=model, prompt=prompt)
        if not all(
            (input_dir / name).is_file() for name in ("X.npy", "trials.parquet")
        ):
            st.info("Choose a pupil dataset, or prepare one in the Data tab.")
            return
        participants = available_participants(input_dir)
        if not participants:
            st.info("This dataset contains no participants.")
            return
        subject = st.selectbox("Participant", participants, key="api_subject")
        context = (str(input_dir.resolve()), _fingerprint(input_dir), subject)
        if st.button("Preview image", key="api_preview_button"):
            with st.spinner("Preparing participant image…"):
                image = prepare_participant_image(input_dir, subject)
                st.session_state["api_preview"] = (context, image)
        preview = st.session_state.get("api_preview")
        if preview is None or preview[0] != context:
            st.info("Preview the image before sending a request.")
            return
        image = preview[1]
        st.image(image.png)
        st.caption(
            f"{image.n_trials} trials, one per horizontal strip. "
            "Gray marks missing bins. "
            "Only this PNG and the prompt are sent, without participant IDs or labels."
        )
        record, errors = find_api_response(image, config, output_dir)
        for error in errors:
            st.warning(f"Skipped unreadable API response: {error}")
        has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        if not has_key:
            st.info(
                "Set GEMINI_API_KEY in .env or your environment, "
                "then restart the dashboard."
            )
        if st.button(
            "Run again" if record is not None else "Send to Gemini",
            key="api_run",
            disabled=not has_key,
        ):
            with st.spinner("Waiting for Gemini…"):
                record = run_api_experiment(
                    image, config=config, output_dir=output_dir, rerun=True
                )
            st.success("Response saved.")
        if record is not None:
            st.subheader("Response")
            st.caption(f"Saved {record.created_at} · {record.request['model']}")
            st.text(record.text or "No text returned.")
            if not record.complete:
                st.warning(
                    "The response is incomplete. See the saved provider details."
                )
            with st.expander("Response details"):
                st.json(record.response)
            st.download_button(
                "Download response record",
                record.to_json(),
                file_name=f"{record.run_id}.json",
                mime="application/json",
                key="api_download_response",
            )
    except ModuleNotFoundError:
        st.error("Install API image dependencies with uv sync --all-extras.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"API experiment failed: {error}")
