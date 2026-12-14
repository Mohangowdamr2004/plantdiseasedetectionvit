"""
how_it_works.py
-----------------
Visual, plain-language explanation of the end-to-end system
architecture (frontend + future ViT/Flask backend).
"""

import streamlit as st

from components.navbar import render_page_title

STEPS = [
    (
        "1",
        "Upload Leaf Image",
        "The user selects or drags in a photo of a plant leaf (JPG, JPEG, or PNG) "
        "through the Disease Detection page.",
    ),
    (
        "2",
        "Image Preprocessing",
        "Before analysis, the image is resized and normalized so it matches the "
        "input format expected by the Vision Transformer model.",
    ),
    (
        "3",
        "Vision Transformer Analysis",
        "The preprocessed image is sent to the trained ViT model (served by the "
        "Flask backend), which analyzes visual patterns across the leaf.",
    ),
    (
        "4",
        "Disease Prediction + Confidence",
        "The model returns the most likely disease class, a confidence score, "
        "and the next most likely alternatives (top predictions).",
    ),
    (
        "5",
        "Treatment & Prevention Guidance",
        "Based on the predicted disease, the system presents relevant treatment, "
        "prevention, and crop-management guidance to the user.",
    ),
]


def how_it_works_page() -> None:
    render_page_title(
        "How AgriVision AI Works",
        "An overview of the full detection pipeline, from photo to guidance.",
    )

    for i, (number, title, description) in enumerate(STEPS):
        st.markdown(
            f"""
            <div class="av-step-card">
                <div class="av-step-number">{number}</div>
                <div style="font-weight:700;color:var(--av-green-900);font-size:1.05rem;">{title}</div>
                <div style="color:var(--av-neutral-600);font-size:0.9rem;margin-top:4px;">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if i < len(STEPS) - 1:
            st.markdown('<div class="av-step-arrow">↓</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        """
        **Current status of this project:** the frontend shown here is fully
        functional and ready to connect to a backend. The Vision Transformer
        model and the Flask `/predict` API are developed and integrated
        separately, and are not part of this frontend build.
        """
    )
