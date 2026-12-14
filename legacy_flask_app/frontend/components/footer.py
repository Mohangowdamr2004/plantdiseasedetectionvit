"""
footer.py
---------
Small consistent footer shown at the bottom of every page.
"""

import streamlit as st

from config import APP_NAME, DEPARTMENT_NAME, INSTITUTION_NAME


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="av-footer">
            {APP_NAME} — College Major Project · {DEPARTMENT_NAME} ·
            {INSTITUTION_NAME}
        </div>
        """,
        unsafe_allow_html=True,
    )
