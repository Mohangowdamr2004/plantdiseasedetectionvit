"""
sidebar.py
----------
Left-hand navigation shown once a user is logged in. Reads/writes
`st.session_state.current_page` so `app.py` knows what to render.
"""

import streamlit as st

from api_client import logout as api_logout
from config import APP_ICON, APP_NAME, NAV_ITEMS


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="av-brand-row">
                <span class="av-brand-icon">{APP_ICON}</span>
                <p class="av-brand-name">{APP_NAME}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        user_email = st.session_state.get("user_email", "")
        if user_email:
            st.caption(f"Signed in as **{user_email}**")

        st.markdown("---")

        for page_key, label in NAV_ITEMS:
            is_active = st.session_state.current_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.current_page = page_key
                st.rerun()

        st.markdown("---")

        if st.button("🚪  Logout", key="nav_logout", use_container_width=True):
            _logout()
            st.rerun()


def _logout() -> None:
    # Clears the real Flask session cookie via /api/logout (see
    # api_client.logout()), not just local Streamlit state.
    api_logout()
    st.session_state.logged_in = False
    st.session_state.user_email = ""
    st.session_state.current_page = "login"
    st.session_state.uploaded_image = None
    st.session_state.prediction_result = None
    st.session_state.history_records = None
