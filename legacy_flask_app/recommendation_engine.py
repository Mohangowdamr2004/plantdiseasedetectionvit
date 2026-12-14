"""
recommendation_engine.py
-------------------------
Maps a predicted disease label to remedy/cause/prevention text by
reading disease_description.json. This mapping is intentionally kept
in an external JSON file (never hardcoded in Python) so an evaluator,
or a teammate updating the disease list, can edit it directly and see
exactly what the app knows without reading code.
"""

import json
import logging

logger = logging.getLogger(__name__)

DISEASE_DESCRIPTION_FILE = "disease_description.json"

with open(DISEASE_DESCRIPTION_FILE, "r", encoding="utf-8-sig") as f:
    _disease_descriptions = json.load(f)
logger.info(f"Loaded {len(_disease_descriptions)} disease entries from {DISEASE_DESCRIPTION_FILE}.")


def normalize_label(label: str) -> str:
    """
    Turn a raw model label like 'Apple___Apple_scab' into the
    human-readable 'Apple Apple Scab' form used for on-screen display,
    and as a fallback lookup key (the JSON file mixes both key styles).
    """
    return label.replace("_", " ").title()


def get_recommendation(label: str, lang: str = "en") -> dict:
    """
    Look up description / cause / treatment / prevention text for a
    raw model label. Tries the exact label first, then the normalized
    title-case form, and falls back to a generic "not found" message
    so the app never crashes on an unmapped label.
    """
    data = _disease_descriptions.get(label) or _disease_descriptions.get(normalize_label(label))

    if not data:
        logger.warning(f"No recommendation entry found for label '{label}'.")
        return {
            "description": "No description available for this disease.",
            "cause": "N/A",
            "treatment": "N/A",
            "prevention": "N/A",
        }

    return {
        "description": data.get(f"Description_{lang}", data.get("Description", "No description available.")),
        "cause": data.get(f"Cause_{lang}", data.get("Cause", "No cause information available.")),
        "treatment": data.get(f"Treatment_{lang}", data.get("Treatment", "No treatment information available.")),
        "prevention": data.get(f"Prevention_{lang}", data.get("Prevention", "No prevention information available.")),
    }
