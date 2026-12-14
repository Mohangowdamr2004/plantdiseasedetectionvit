"""One-off patch 2 (see _patch_analysis_service.py): the remaining profile-dependent spots of backend/services/analysis_service.py."""
from pathlib import Path

p = Path("backend/services/analysis_service.py")
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) >= 1, old[:70]
    s = s.replace(old, new, 1)


rep('"prediction_confidence": float(per[primary]["raw"][cand]), "calibrated_confidence": float(per[primary]["cal"][cand]), "model": primary,',
    '"prediction_confidence": conf_raw, "calibrated_confidence": conf_cal, "model": ("ensemble" if rw else primary), "decision_basis": ("ensemble of the three calibrated models" if rw else primary),\n                            "confirmation_score": score,')
rep('n_agree == len(OWN_MODELS) and share.get(cand_label, 0)', 'n_agree == len(self.own) and share.get(cand_label, 0)')
rep('"n_agree": n_agree, "of": len(OWN_MODELS)}', '"n_agree": n_agree, "of": len(self.own)}')
rep('"calibrated_confidence": {"value": float(per[primary]["cal"][cand]), "temperature": cfg["temperatures"][primary]},',
    '"calibrated_confidence": {"value": conf_cal, "temperature": cfg["temperatures"][primary]},')
rep('out["accuracy_context"] = self._accuracy_context(per[primary]["raw"][cand])', 'out["accuracy_context"] = self._accuracy_context(conf_raw)')
rep('for k in OWN_MODELS],', 'for k in self.own],')
rep('"tier": "laboratory-style photograph" if lab_sim >= cfg["lab_like"]["threshold"] else "real-world photograph"},',
    '"tier": "laboratory-style photograph" if lab_sim >= cfg["lab_like"]["threshold"] else "real-world photograph",\n                       "confirmation_score": score},')
# summary text: the laboratory wording is only true for the laboratory tier
rep('''            return (f"Confirmed: {ci['plant']} — {ci['disease']}. The photograph resembles the laboratory reference photographs, {n_agree} of 3 trained models agree and the nearest "
                    "reference photographs carry the same label. This is decision support, not a certainty, and it says nothing about severity.")''',
    '''            if self.profile == "rw_v2":
                return (f"Confirmed: {ci['plant']} — {ci['disease']}. {n_agree} of {len(self.own)} trained models agree, the calibrated ensemble confidence is high and the combined evidence score "
                        "(models, similar reference photographs) passed the confirmation threshold that was chosen on separate validation photographs. This is decision support, "
                        "not a certainty, and it says nothing about severity.")
            return (f"Confirmed: {ci['plant']} — {ci['disease']}. The photograph resembles the laboratory reference photographs, {n_agree} of 3 trained models agree and the nearest "
                    "reference photographs carry the same label. This is decision support, not a certainty, and it says nothing about severity.")''')
p.write_text(s, encoding="utf-8")
print("patched 2")
