"""
quality_service.py -- user-facing image-quality advice (V6).

Three levels, kept apart on purpose:
  blocking  the EXISTING validated checks (resolution, blur, darkness thresholds of backend/validation_artifacts/validation_config.json). An image failing one of them is declined by
            the prediction pipeline (LOW_QUALITY_IMAGE); the advice here only explains WHAT is wrong and HOW to take a better photograph.
  warning   a signal whose link to classification errors was MEASURED (ml/realworld/v6/quality_validation.py -> quality_advisory_v6.json): the message quotes the measured accuracy gap.
  tip       a general photography tip for a signal that was measured and shown NOT to predict errors (or that could not be validated). Tips never block anything and claim no effect.
No advice here ever changes a prediction. Plant presence (CLIP) is part of the prediction pipeline, not of this fast pre-check.
"""
import json
from pathlib import Path

from ml.ood.quality import brightness, min_side, sharpness
from ml.ood.quality_v6 import measure

BLOCKING = {
    "low_resolution": ("The photo is too small ({value:.0f} px on the short side; at least {threshold:.0f} px are needed).",
                       "Use the camera's normal photo mode (not a thumbnail or a screenshot) and move closer instead of cropping later."),
    "blurry": ("The photo looks out of focus or blurred.",
               "Hold the phone steady with both hands, tap the leaf on the screen to focus, and take the photo again in good light."),
    "too_dark": ("The photo is very dark (average brightness {value:.0f} of 255).",
                 "Move into daylight or shade next to a bright area and avoid taking the photo against the light; do not rely on the flash."),
}
TIPS = {
    "overexposed_fraction_hi": ("Large parts of the photo are washed-out white (glare).", "Tilt the leaf or stand so that the sun is behind you; shade the leaf with your hand to remove reflections."),
    "n_subjects_hi": ("Several separate objects or leaves seem to be in view.", "Photograph one leaf and let it fill most of the frame; Plantify analyses the whole picture, not a selected leaf."),
    "background_clutter_hi": ("The background is busy.", "A plain background (a sheet of paper or your hand) makes the leaf easier to analyse. This is a general tip."),
    "foreground_fraction_lo": ("The leaf may fill only a small part of the photo.", "Move closer so that the leaf fills most of the frame."),
}
WARNINGS = {
    "sharpness_hi": ("The photo looks unusually grainy or over-sharpened (heavy compression, noise or digital sharpening).",
                     "Turn off beauty / HDR / sharpening modes and use the normal camera mode."),
}


class QualityAdvisor:
    def __init__(self, validation_config, advisory_file, blocking_file=None):
        self.q = (validation_config or {}).get("quality") or {}
        self.min_brightness = ((validation_config or {}).get("quality_dark") or {}).get("min_brightness")
        self.adv = {}
        self.block_evidence = {}      # V7: measured behaviour of the three blocking checks, quoted next to the advice (backend/validation_artifacts/quality_blocking_v7.json)
        bf = Path(blocking_file) if blocking_file else (Path(advisory_file).with_name("quality_blocking_v7.json") if advisory_file else None)
        if bf and bf.is_file():
            try:
                self.block_evidence = {k: v.get("evidence") for k, v in json.load(open(bf, encoding="utf-8")).items() if isinstance(v, dict)}
            except (OSError, ValueError):
                self.block_evidence = {}
        p = Path(advisory_file) if advisory_file else None
        if p and p.is_file():
            try:
                self.adv = json.load(open(p, encoding="utf-8"))
            except (OSError, ValueError):
                self.adv = {}

    def analyse(self, image):
        m = {"min_side_px": min_side(image), "sharpness": sharpness(image), "brightness": brightness(image), **measure(image)}
        blocking, warnings, tips = [], [], []
        if self.q.get("min_side") is not None and m["min_side_px"] < self.q["min_side"]:
            blocking.append(self._item("low_resolution", "blocking", *BLOCKING["low_resolution"], value=m["min_side_px"], threshold=self.q["min_side"], evidence=self.block_evidence.get("low_resolution")))
        if self.q.get("min_sharpness") is not None and m["sharpness"] < self.q["min_sharpness"]:
            blocking.append(self._item("blurry", "blocking", *BLOCKING["blurry"], value=m["sharpness"], threshold=self.q["min_sharpness"], evidence=self.block_evidence.get("blurry")))
        if self.min_brightness is not None and m["brightness"] < self.min_brightness:
            blocking.append(self._item("too_dark", "blocking", *BLOCKING["too_dark"], value=m["brightness"], threshold=self.min_brightness, evidence=self.block_evidence.get("too_dark")))
        validated = (self.adv.get("validated_signals") or {})
        cand = self.adv.get("all_candidates") or {}
        for key, (what, how) in WARNINGS.items():
            v = validated.get(key)
            if v and self._flag(m, key, v["threshold_fitted_on_val_policy"]):
                d = v["dev_test"]
                warnings.append(self._item(key, "warning", what, how, value=m[v["signal"]], threshold=v["threshold_fitted_on_val_policy"],
                                           evidence=f"In development testing, photos like this were right {100 * d['accuracy_flagged']:.0f}% of the time versus {100 * d['accuracy_unflagged']:.0f}% for other photos "
                                                    f"({100 * d['flagged_share']:.0f}% of photos were flagged). Development data, not an independent test."))
        for key, (what, how) in TIPS.items():
            c = cand.get(key)
            if c and key not in validated and self._flag(m, key, c["threshold_fitted_on_val_policy"]):
                tips.append(self._item(key, "tip", what, how, value=m[key.rsplit("_", 1)[0]], threshold=c["threshold_fitted_on_val_policy"],
                                       evidence="General photography tip. In development testing this signal was NOT found to reduce accuracy, so it does not block or lower any result."))
        summary = ("This photo cannot be analysed reliably as it is." if blocking else
                   "The photo passes the basic checks; one thing could still be improved." if warnings else
                   "The photo passes the basic checks." + (" A few general tips are listed." if tips else ""))
        return {"metrics": {k: round(float(v), 3) for k, v in m.items()}, "blocking": blocking, "warnings": warnings, "tips": tips, "ok_to_predict": not blocking, "summary": summary,
                "limits": "These checks measure the photograph, not the plant. The plant-presence and supported-crop checks run together with the analysis."}

    @staticmethod
    def _flag(m, key, thr):
        name, direction = key.rsplit("_", 1)
        name = {"overexposed_fraction": "overexposed_fraction", "n_subjects": "n_subjects", "background_clutter": "background_clutter", "foreground_fraction": "foreground_fraction",
                "sharpness": "sharpness"}.get(name, name)
        v = m.get(name)
        return v is not None and ((v < thr) if direction == "lo" else (v > thr))

    @staticmethod
    def _item(code, level, what, how, value=None, threshold=None, evidence=None):
        return {"code": code, "level": level, "what": what.format(value=value if value is not None else 0, threshold=threshold if threshold is not None else 0), "how": how,
                "value": None if value is None else round(float(value), 3), "threshold": None if threshold is None else round(float(threshold), 3), "evidence": evidence}
