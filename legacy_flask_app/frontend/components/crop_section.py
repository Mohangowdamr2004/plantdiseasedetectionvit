"""
crop_section.py
-----------------
Reusable "Supported Crops" component.

The real list of supported crops/classes must eventually come from
the trained model's class_mapping.json (served by the future Flask
backend). This component never invents crop or disease-class names —
until that data is available it shows an explicit, honest placeholder,
but is structured so swapping in the real list later is a one-line
change wherever it's called.
"""

from typing import Optional

import streamlit as st

from components.cards import placeholder_box


def render_supported_crops(crops: Optional[list] = None) -> None:
    st.markdown('<div class="av-section-label">Supported Crops</div>', unsafe_allow_html=True)

    if not crops:
        placeholder_box("Supported crops will be loaded from the trained model.")
        return

    # Once `crops` is populated (e.g. from api_client.fetch_supported_crops()),
    # render it as a simple tag grid.
    cols = st.columns(4)
    for i, crop in enumerate(crops):
        with cols[i % 4]:
            st.markdown(
                f'<div class="av-result-box" style="text-align:center;">{crop}</div>',
                unsafe_allow_html=True,
            )
