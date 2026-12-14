"""
app.py
------
Entry point for the AgriVision AI Streamlit frontend.

Run with:
    streamlit run app.py

This file is intentionally thin: it only handles page config, global
CSS loading, session-state initialization, and routing between pages.
All real page content lives in pages/, and all reusable UI pieces
live in components/.
"""

from pathlib import Path

import streamlit as st

from components.footer import render_footer
from components.sidebar import render_sidebar
from config import (
    APP_ICON,
    APP_NAME,
    PAGE_ABOUT,
    PAGE_CONTACT,
    PAGE_DETECTION,
    PAGE_HISTORY,
    PAGE_HOME,
    PAGE_HOW_IT_WORKS,
    PAGE_LOGIN,
)
from pages.about import about_page
from pages.contact import contact_page
from pages.detection import detection_page
from pages.history import history_page
from pages.home import home_page
from pages.how_it_works import how_it_works_page
from pages.login import login_page

# ------------------------------------------------------------------
# Page configuration (must be the first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = Path(__file__).parent / "styles" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults = {
        "logged_in": False,
        "user_email": "",
        "remember_me": False,
        "current_page": PAGE_LOGIN,
        "uploaded_image": None,
        "prediction_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_PAGE_ROUTES = {
    PAGE_HOME: home_page,
    PAGE_DETECTION: detection_page,
    PAGE_HISTORY: history_page,
    PAGE_HOW_IT_WORKS: how_it_works_page,
    PAGE_ABOUT: about_page,
    PAGE_CONTACT: contact_page,
}


def main() -> None:
    _load_css()
    _init_session_state()

    if not st.session_state.logged_in:
        login_page()
        return

    render_sidebar()

    page_key = st.session_state.get("current_page", PAGE_HOME)
    page_fn = _PAGE_ROUTES.get(page_key, home_page)
    page_fn()

    render_footer()


if __name__ == "__main__":
    main()
