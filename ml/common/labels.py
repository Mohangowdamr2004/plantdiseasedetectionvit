"""
labels.py
---------
Turns raw PlantVillage class names ("Tomato___Late_blight",
"Pepper,_bell___healthy") into display fields. Shared by every model and by the
backend so naming is consistent everywhere.
"""


def parse_label(raw: str) -> dict:
    plant_raw, _, disease_raw = raw.partition("___")
    plant = plant_raw.replace("_", " ").replace(",", "").strip()
    plant = " ".join(plant.split())
    disease = disease_raw.replace("_", " ").strip()
    healthy = disease.lower() == "healthy"
    return {
        "raw": raw,
        "plant": plant,
        "disease": "Healthy" if healthy else disease,
        "is_healthy": healthy,
    }


def crop_key(raw_crop: str) -> str:
    """Stable URL-safe key for a raw crop prefix: 'Corn_(maize)' -> 'corn_maize', 'Pepper,_bell' -> 'pepper_bell'."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", raw_crop.lower()).strip("_")


def crop_of(raw_label: str) -> str:
    """Raw crop prefix of a raw class label: 'Tomato___Late_blight' -> 'Tomato'."""
    return raw_label.partition("___")[0]
