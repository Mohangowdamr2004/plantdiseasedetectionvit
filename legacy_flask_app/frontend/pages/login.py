"""
login.py
--------
Real login/signup, backed by the Flask backend's user store
(app.py's /api/signin and /api/signup routes -> the User table).
No credentials are accepted locally without the backend confirming
them; if the backend is unreachable, that is shown honestly instead
of letting the user in anyway.
"""

import streamlit as st

from api_client import signin, signup
from config import APP_ICON, APP_NAME, APP_TAGLINE, PAGE_HOME


def login_page() -> None:
    st.markdown('<div class="av-login-wrapper">', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div style="text-align:center;margin-bottom:1.5rem;">
            <div style="font-size:2.6rem;">{APP_ICON}</div>
            <div style="font-size:1.5rem;font-weight:700;color:var(--av-green-900);">{APP_NAME}</div>
            <div style="color:var(--av-neutral-600);font-size:0.95rem;">{APP_TAGLINE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Sign in")

        email = st.text_input("Email", placeholder="you@example.com", key="signin_email")
        password = st.text_input("Password", type="password", placeholder="••••••••", key="signin_password")

        login_clicked = st.button("Login", type="primary", use_container_width=True)

        if login_clicked:
            if not email or not password:
                st.error("Please enter both an email and a password.")
            else:
                with st.spinner("Signing in..."):
                    result = signin(email, password)
                if result.success:
                    st.session_state.logged_in = True
                    st.session_state.user_email = result.email or email
                    st.session_state.current_page = PAGE_HOME
                    st.rerun()
                else:
                    st.error(result.message or "Login failed.")

        with st.expander("Create Account"):
            new_email = st.text_input("Email", key="signup_email")
            new_password = st.text_input("Password", type="password", key="signup_password")
            signup_clicked = st.button("Create Account", key="signup_btn", use_container_width=True)

            if signup_clicked:
                if not new_email or not new_password:
                    st.error("Please enter both an email and a password.")
                else:
                    with st.spinner("Creating your account..."):
                        result = signup(new_email, new_password)
                    if result.success:
                        st.session_state.logged_in = True
                        st.session_state.user_email = result.email or new_email
                        st.session_state.current_page = PAGE_HOME
                        st.rerun()
                    else:
                        st.error(result.message or "Could not create account.")

        st.markdown(
            """
            <div class="av-disclaimer">
                🔒 Signing in creates or checks your account against the
                AgriVision AI backend. Make sure the Flask server
                (app.py) is running and reachable at the configured
                API_BASE_URL in config.py.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)
