"""
history.py
----------
Shows the logged-in user's saved detection history, pulled live from
the Flask backend's /get-history route (and cleared via
/clear-history). No history is fabricated or cached locally beyond
what the backend returns for this request.
"""

import streamlit as st

from api_client import clear_history, fetch_history
from components.cards import placeholder_box
from components.navbar import render_page_title


def history_page() -> None:
    render_page_title(
        "Detection History",
        "Past leaf analyses saved to your account.",
    )

    col_refresh, col_clear = st.columns([1, 1])
    with col_refresh:
        refresh_clicked = st.button("🔄 Refresh", use_container_width=True)
    with col_clear:
        clear_clicked = st.button("🗑️ Clear History", use_container_width=True)

    if clear_clicked:
        with st.spinner("Clearing history..."):
            ok = clear_history()
        if ok:
            st.success("History cleared.")
        else:
            st.error("Could not clear history. Is the backend running?")

    if refresh_clicked or "history_records" not in st.session_state:
        with st.spinner("Loading history..."):
            result = fetch_history()
        st.session_state.history_records = result

    result = st.session_state.get("history_records")

    if result is None:
        placeholder_box("Click Refresh to load your detection history.")
        return

    if not result.success:
        st.warning(result.message or "Could not load detection history.")
        return

    if not result.records:
        placeholder_box(
            "No detection history yet. Results are saved here automatically "
            "each time you run a detection while signed in."
        )
        return

    for record in result.records:
        with st.container(border=True):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"**{record.get('label', '—')}**")
                st.caption(record.get("timestamp", ""))
            with col2:
                st.markdown(
                    f'<span class="av-confidence-badge">{record.get("confidence", "—")}</span>',
                    unsafe_allow_html=True,
                )

            with st.expander("Details"):
                st.markdown(f"**Description:** {record.get('description') or '—'}")
                st.markdown(f"**Cause:** {record.get('cause') or '—'}")
                st.markdown(f"**Treatment:** {record.get('treatment') or '—'}")
                st.markdown(f"**Prevention:** {record.get('prevention') or '—'}")
