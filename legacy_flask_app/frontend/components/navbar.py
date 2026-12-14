"""
navbar.py
---------
Top brand header shown above the page content, and a small helper to
render a page's title + subtitle in a consistent way.
"""

import streamlit as st

from config import APP_ICON, APP_NAME, APP_TAGLINE


def render_brand_header() -> None:
    """Render the AgriVision AI brand mark (icon + name + tagline)."""
    st.markdown(
        f"""
        <div class="av-brand-row">
            <span class="av-brand-icon">{APP_ICON}</span>
            <p class="av-brand-name">{APP_NAME}</p>
        </div>
        <p class="av-brand-tagline">{APP_TAGLINE}</p>
        """,
        unsafe_allow_html=True,
    )


def render_page_title(title: str, subtitle: str = "") -> None:
    """Render a consistent page title block used at the top of every page."""
    subtitle_html = f'<div class="av-page-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="av-page-title">{title}</div>
        {subtitle_html}
        """,
        unsafe_allow_html=True,
    )
