"""
contact.py
----------
Project-information page. Only real, provided institutional details
are shown — no invented phone numbers, emails, or social accounts.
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


def contact_page() -> None:
    render_page_title("Contact / Project Information", "Institutional and project details.")

    st.markdown('<div class="av-section-label">Institution</div>', unsafe_allow_html=True)
    st.markdown(
        f"""<div class="av-result-box">
                {INSTITUTION_NAME}<br/>{INSTITUTION_CITY}
            </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="av-section-label">Department</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="av-result-box">{DEPARTMENT_NAME}</div>', unsafe_allow_html=True)

    st.markdown('<div class="av-section-label">Project Title</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="av-result-box">{PROJECT_TITLE}</div>', unsafe_allow_html=True)

    st.markdown('<div class="av-section-label">Project Team</div>', unsafe_allow_html=True)
    team_html = "".join(f"<li>{member}</li>" for member in PROJECT_TEAM)
    st.markdown(
        f'<div class="av-result-box"><ul style="margin:0;padding-left:1.1rem;">{team_html}</ul></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="av-section-label">Project Guide</div>', unsafe_allow_html=True)
    st.markdown(
        f"""<div class="av-result-box">
                <strong>{PROJECT_GUIDE_NAME}</strong><br/>
                {PROJECT_GUIDE_DESIGNATION}<br/>
                {PROJECT_GUIDE_DEPARTMENT}
            </div>""",
        unsafe_allow_html=True,
    )

    st.caption(
        "No phone numbers, email addresses, or social media accounts are "
        "listed here, as none were provided for this project."
    )
