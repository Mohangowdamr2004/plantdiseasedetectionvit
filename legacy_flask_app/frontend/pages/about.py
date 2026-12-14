"""
about.py
--------
About Us page: project purpose, objectives, and team/guide info.
"""

import streamlit as st

from components.navbar import render_page_title
from config import (
    DEPARTMENT_NAME,
    INSTITUTION_CITY,
    INSTITUTION_NAME,
    PROJECT_GUIDE_DEPARTMENT,
    PROJECT_GUIDE_DESIGNATION,
    PROJECT_GUIDE_NAME,
    PROJECT_TEAM,
    PROJECT_TITLE,
)

OBJECTIVES = [
    "Enable early identification of plant leaf diseases from photographs.",
    "Reduce dependence on manual, expert-only visual inspection.",
    "Provide clear, structured treatment guidance for detected diseases.",
    "Provide preventive measures to reduce future disease incidence.",
    "Support informed crop-management decisions for growers and students.",
]


def about_page() -> None:
    render_page_title("About Us", "Who built AgriVision AI, and why.")

    st.markdown(
        f"""
        **{PROJECT_TITLE}**

        AgriVision AI is a college major project focused on automated
        plant disease classification using deep learning and Vision
        Transformer (ViT) technology. It is developed by undergraduate
        students of {DEPARTMENT_NAME}, {INSTITUTION_NAME}, {INSTITUTION_CITY},
        as part of their final-year academic requirements.
        """
    )

    st.markdown('<div class="av-section-label">Project Objectives</div>', unsafe_allow_html=True)
    for obj in OBJECTIVES:
        st.markdown(f"- {obj}")

    st.markdown(
        """
        <div class="av-disclaimer">
            ⚠️ AgriVision AI is an academic project. It does not hold any
            agricultural certification and is not a substitute for
            professional agronomic or plant-pathology advice.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="av-section-label">Project Team</div>', unsafe_allow_html=True)
        team_html = "".join(f"<li>{member}</li>" for member in PROJECT_TEAM)
        st.markdown(
            f"""<div class="av-result-box"><ul style="margin:0;padding-left:1.1rem;">{team_html}</ul></div>""",
            unsafe_allow_html=True,
        )
        st.caption(DEPARTMENT_NAME)

    with col2:
        st.markdown('<div class="av-section-label">Project Guide</div>', unsafe_allow_html=True)
        st.markdown(
            f"""<div class="av-result-box">
                    <strong>{PROJECT_GUIDE_NAME}</strong><br/>
                    {PROJECT_GUIDE_DESIGNATION}<br/>
                    {PROJECT_GUIDE_DEPARTMENT}
                </div>""",
            unsafe_allow_html=True,
        )
