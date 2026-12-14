"""
detection.py
------------
The core Disease Detection page: upload -> preview -> analyze ->
result. No prediction is ever fabricated here — the actual call goes
through api_client.predict_disease(), which only talks to the future
Flask backend and clearly reports when that backend isn't available.
"""

import streamlit as st

from api_client import predict_disease
from components.navbar import render_page_title
from components.prediction_result import render_prediction_result
from config import ALLOWED_IMAGE_TYPES, MAX_IMAGE_SIZE_MB


def detection_page() -> None:
    render_page_title(
        "Disease Detection",
        "Upload a clear photo of a plant leaf to analyze it for signs of disease.",
    )

    st.markdown(
        f"""
        **Instructions:** Use a well-lit, in-focus photo of a single
        leaf against a plain background for the best results.
        Supported formats: JPG, JPEG, PNG (max {MAX_IMAGE_SIZE_MB} MB).
        """
    )

    uploaded_file = st.file_uploader(
        "Drag and drop a leaf image, or click to browse",
        type=ALLOWED_IMAGE_TYPES,
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        if uploaded_file.size > MAX_IMAGE_SIZE_MB * 1024 * 1024:
            st.error(f"Image is larger than {MAX_IMAGE_SIZE_MB} MB. Please upload a smaller file.")
        else:
            st.session_state.uploaded_image = uploaded_file

    image_to_show = st.session_state.get("uploaded_image")

    if image_to_show is not None:
        col_preview, col_actions = st.columns([1, 1])
        with col_preview:
            st.markdown('<div class="av-section-label">Image Preview</div>', unsafe_allow_html=True)
            st.image(image_to_show, use_container_width=True)

        with col_actions:
            st.markdown('<div class="av-section-label">Actions</div>', unsafe_allow_html=True)
            analyze_clicked = st.button("🔍 Analyze Leaf", type="primary", use_container_width=True)
            clear_clicked = st.button("🗑️ Clear / Reset", use_container_width=True)

            if clear_clicked:
                st.session_state.uploaded_image = None
                st.session_state.prediction_result = None
                st.rerun()

            if analyze_clicked:
                if not _is_valid_image(image_to_show):
                    st.error("Please upload a valid JPG, JPEG, or PNG image.")
                else:
                    with st.spinner("Analyzing leaf image... this may take a few seconds."):
                        image_to_show.seek(0)
                        result = predict_disease(
                            image_bytes=image_to_show.read(),
                            filename=image_to_show.name,
                            lang="en",
                        )
                    st.session_state.prediction_result = result
                    st.rerun()
    else:
        st.info("Upload a leaf image above to get started.")

    st.markdown("---")
    render_prediction_result(st.session_state.get("prediction_result"))


def _is_valid_image(uploaded_file) -> bool:
    if uploaded_file is None:
        return False
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else ""
    return ext in ALLOWED_IMAGE_TYPES
