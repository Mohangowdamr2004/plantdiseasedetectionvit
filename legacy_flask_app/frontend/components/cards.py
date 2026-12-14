"""
cards.py
--------
Small, reusable presentational components: feature cards and
generic placeholder boxes used across several pages.
"""

import streamlit as st


def feature_card(icon: str, title: str, description: str) -> None:
    """Render a single feature card. Meant to be called inside a
    st.columns() cell."""
    st.markdown(
        f"""
        <div class="av-card">
            <span class="av-card-icon">{icon}</span>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def placeholder_box(message: str) -> None:
    """Render a clearly-labelled placeholder box — used anywhere the
    real data will only exist once the trained model / backend is
    connected."""
    st.markdown(f'<div class="av-placeholder">ℹ️ {message}</div>', unsafe_allow_html=True)
