# Assets

This folder is reserved for static assets (e.g. a real logo image file
`logo.png`) if you want to replace the emoji-based brand mark used
throughout the app (`config.APP_ICON`).

Currently no binary assets are required — the UI uses an emoji icon
(🌿) and CSS only, so the app has zero external asset dependencies
and will always start cleanly.

To add a real logo later:
1. Place `logo.png` in this folder.
2. In `components/navbar.py` and `pages/login.py`, replace the
   `st.markdown(... APP_ICON ...)` brand block with
   `st.image("assets/logo.png", width=64)`.
