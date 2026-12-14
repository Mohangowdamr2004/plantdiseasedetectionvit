"""
prediction_result.py
---------------------
Renders the result of a disease-detection request.

This component NEVER invents a prediction. It only displays:
  - a placeholder, if no request has been made yet
  - a friendly error, if the backend call failed in some way
  - the real result, if the backend returned one

Fields (label, confidence, description, cause, treatment, prevention)
mirror the real backend's /detect response — see api_client.py.
There is no "top predictions" list or "crop management" field in the
real backend response, so those sections show an honest placeholder
rather than inventing data.
"""

import base64

import streamlit as st

from api_client import PredictionResponse
from components.cards import placeholder_box


def render_prediction_result(result: PredictionResponse | None) -> None:
    if result is None:
        placeholder_box(
            "AI prediction results will appear here after you upload a "
            "leaf image and click **Analyze Leaf**."
        )
        return

    if result.status == "empty":
        st.info(result.message)
        return

    if not result.success:
        st.warning(result.message)
        return

    # ---- PREDICTION ----
    st.markdown('<div class="av-section-label">Prediction</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            f"""<div class="av-result-box">
                    <div style="font-size:1.15rem;font-weight:700;color:var(--av-green-900);">
                        {result.label or "—"}
                    </div>
                    <div style="color:var(--av-neutral-600);font-size:0.85rem;margin-top:2px;">
                        Predicted Disease
                    </div>
                </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="av-result-box" style="text-align:center;">
                    <span class="av-confidence-badge">{result.confidence or "—"}</span>
                    <div style="color:var(--av-neutral-600);font-size:0.85rem;margin-top:6px;">
                        Confidence Score
                    </div>
                </div>""",
            unsafe_allow_html=True,
        )

    # ---- ViT ATTENTION HEATMAP ----
    # Real attention-rollout output from the backend (see
    # model_inference.py / vit_explainability.py) -- base64-decoded and
    # shown as-is, never generated or modified here. heatmap_base64 is
    # None whenever the backend's explainability step failed for this
    # image (a failure there never blocks the prediction above), so
    # this section is skipped rather than showing a broken image.
    if result.heatmap_base64:
        st.markdown('<div class="av-section-label">ViT Attention Heatmap</div>', unsafe_allow_html=True)
        try:
            heatmap_bytes = base64.b64decode(result.heatmap_base64)
            st.image(heatmap_bytes, use_container_width=True)
        except (ValueError, base64.binascii.Error):
            placeholder_box("Attention heatmap could not be displayed for this image.")

    # ---- DESCRIPTION ----
    st.markdown('<div class="av-section-label">Description</div>', unsafe_allow_html=True)
    _text_box(result.description, "No description available for this disease.")

    # ---- CAUSE ----
    st.markdown('<div class="av-section-label">Cause</div>', unsafe_allow_html=True)
    _text_box(result.cause, "No cause information available.")

    # ---- TREATMENT ----
    st.markdown('<div class="av-section-label">Treatment</div>', unsafe_allow_html=True)
    _text_box(result.treatment, "No treatment information available.")

    # ---- PREVENTION ----
    st.markdown('<div class="av-section-label">Prevention</div>', unsafe_allow_html=True)
    _text_box(result.prevention, "No prevention information available.")

    # ---- CROP MANAGEMENT ----
    # Not part of the real backend's response yet — shown as an honest
    # placeholder rather than invented content.
    st.markdown('<div class="av-section-label">Crop Management</div>', unsafe_allow_html=True)
    placeholder_box(
        "Crop management guidance is not yet part of the backend response "
        "and will appear here once added."
    )


def _text_box(content: str | None, empty_message: str) -> None:
    if content:
        st.markdown(f'<div class="av-result-box">{content}</div>', unsafe_allow_html=True)
    else:
        placeholder_box(empty_message)
