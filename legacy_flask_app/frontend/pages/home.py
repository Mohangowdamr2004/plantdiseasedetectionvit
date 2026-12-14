"""
home.py
-------
Home / Dashboard page. Introduces the project, links to the two main
actions, and shows the feature-card overview. Deliberately shows NO
fake model accuracy or performance numbers.
"""

import streamlit as st

from components.cards import feature_card, placeholder_box
from components.crop_section import render_supported_crops
from components.navbar import render_page_title
from config import PAGE_DETECTION, PAGE_HOW_IT_WORKS

FEATURES = [
    ("🌿", "AI Disease Detection", "Upload a leaf image and let the system identify potential disease patterns."),
    ("🧠", "Vision Transformer", "Powered by a ViT-based deep learning architecture trained for leaf classification."),
    ("📊", "Confidence Analysis", "Every prediction is paired with a confidence score and top alternative matches."),
    ("💊", "Treatment Guidance", "Get actionable treatment suggestions tailored to the detected disease."),
    ("🛡️", "Prevention Tips", "Learn preventive practices to reduce the risk of recurrence."),
    ("🌱", "Crop Management", "Guidance on broader crop-management practices linked to the detected condition."),
]


def home_page() -> None:
    user_email = st.session_state.get("user_email", "")
    display_name = user_email.split("@")[0] if user_email else "there"

    render_page_title(
        f"Welcome back, {display_name} 👋",
        "Here's a quick overview of what AgriVision AI can do for you.",
    )

    st.markdown(
        """
        AgriVision AI is a college major project that applies a
        Vision Transformer (ViT) deep learning model to identify plant
        leaf diseases from photographs, and pairs each detection with
        practical treatment, prevention, and crop-management guidance.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔬 Detect Plant Disease", type="primary", use_container_width=True):
            st.session_state.current_page = PAGE_DETECTION
            st.rerun()
    with col2:
        if st.button("⚙️ How It Works", use_container_width=True):
            st.session_state.current_page = PAGE_HOW_IT_WORKS
            st.rerun()

    st.markdown("---")

    # ---- Recent prediction ----
    st.markdown('<div class="av-section-label">Recent Prediction</div>', unsafe_allow_html=True)
    last_result = st.session_state.get("prediction_result")
    if last_result and getattr(last_result, "success", False):
        st.markdown(
            f"""<div class="av-result-box">
                    Last detected: <strong>{last_result.label}</strong>
                </div>""",
            unsafe_allow_html=True,
        )
    else:
        placeholder_box("No predictions yet. Run a detection to see it summarized here.")

    st.markdown("---")

    # ---- Supported crops ----
    render_supported_crops(crops=None)

    st.markdown("---")

    # ---- Model performance note (explicitly no fake stats) ----
    placeholder_box(
        "Model performance metrics (accuracy, precision, recall) will be "
        "displayed here once the trained Vision Transformer model is "
        "connected. No performance statistics are shown until then."
    )

    st.markdown("---")

    # ---- Feature cards ----
    st.markdown('<div class="av-section-label">What This System Offers</div>', unsafe_allow_html=True)
    for row_start in range(0, len(FEATURES), 3):
        row = FEATURES[row_start : row_start + 3]
        cols = st.columns(3)
        for col, (icon, title, desc) in zip(cols, row):
            with col:
                feature_card(icon, title, desc)
