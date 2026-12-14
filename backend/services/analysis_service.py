"""
analysis_service.py
-------------------
The image-aware, evidence-grounded analysis pipeline behind POST /api/disease/analyze.

  image -> quality (resolution / sharpness / brightness) -> CLIP (plant presence + image embedding)
        -> ViT-B/16, MobileNetV2 and the custom CNN (existing checkpoints, per-class scores, model version and checkpoint SHA-256 recorded)
        -> visual retrieval: nearest dataset-labelled reference photographs in the LOCAL vector database (Qdrant embedded; combined CLIP+ViT embedding)
        -> ml.field.analysis_core.decide_state  (the same function the offline evaluation used; thresholds from backend/analysis_config.json, tuned on development data)
        -> knowledge-base retrieval (local bge-small text embeddings, same vector database) of VERBATIM, cited evidence for the candidate.

What this is NOT: RAG does not classify the image and does not change any model weight. The candidate is the primary model's own prediction; retrieved
references and documents only VERIFY it (CONFIRMED / UNCERTAIN) or are shown next to it. A retrieved label never replaces a model's prediction, and a disease or
treatment that is not in the knowledge base is never produced. A field-photograph diagnosis is never "confirmed" because no verification rule reached its
precision target on development data (docs/VALIDATION_RESULTS.md, docs/FIELD_EVALUATION.md).
"""

import atexit
import hashlib
import json
import re
import logging
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from backend.services.explainability_service import explain as explain_image
from backend.services.model_registry import run_with_gpu_recovery
from ml.common.labels import crop_of, parse_label
from ml.field import analysis_core as AC
from ml.realworld import policy as RWP
from ml.ood.embedding import FeatureTap
from ml.ood.quality import brightness, min_side, sharpness

logger = logging.getLogger(__name__)
OWN_MODELS = ("vit", "mobilenetv2", "cnn")
KB_PREFIX = "legacy_flask_app/knowledge_base/"
ASPECTS = (("symptoms", "Symptoms"), ("causes", "Causes"), ("treatment", "Treatment"), ("prevention", "Prevention"),
           ("management", "Crop Management"), ("monitoring", "Warning Signs"), ("immediate_action", "Immediate Action"),
           ("consult_expert", "When To Consult An Expert"))
UNCONFIRMED_ASPECTS = ("symptoms", "causes", "monitoring", "consult_expert")     # no treatment / prevention / management text for an unconfirmed candidate
REASON_TEXT = {
    "model_disagreement": "The trained models do not agree on the same disease.",
    "visual_references_do_not_support": "The most similar reference photographs do not carry the same label as the model's prediction.",
    "low_calibrated_confidence": "The model's calibrated score for its prediction is low.",
    "crop_not_supported_by_clip": "An independent image-text check does not recognise the crop the model predicted, so the result is not confirmed.",
    "unlike_training_images_of_predicted_class": "The photograph is unlike the training photographs of the predicted condition, so the result is not confirmed.",
    "safety_gate_unavailable": "The extra safety checks could not be loaded, so no result is confirmed.",
    "class_not_confirmable_from_real_world_photographs": ("This condition has too few real-world training photographs for its reliability on real-world photographs to be "
                                                         "measured, so it is never confirmed from a real-world photograph."),
    "verification_score_below_threshold": "The combined evidence score (model agreement, calibrated confidence and similar reference photographs) is below the confirmation threshold.",
    "field_photographs_not_verifiable": ("This looks like a real-world (non-laboratory) photograph. For such photographs no verification rule reached its precision target on "
                                         "development data, so Plantify does not confirm a diagnosis from them."),
}
SAFE_CARE = [
    "Do not choose or apply any chemical product on the basis of this unconfirmed result. Product choice, rate and timing must follow the product label and local extension advice.",
    "Take several clear, close-up photographs in daylight: the upper and lower surface of one or two affected leaves, each filling most of the frame, plus one photograph of the whole plant.",
    "If the plant is clearly getting worse, or the problem is spreading, ask a local agricultural extension service or agronomist to examine it in person.",
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AnalysisUnavailable(RuntimeError):
    pass


class AnalysisService:
    def __init__(self, registry, predictor, validator, kb, guidance, recommender, project_root, store_dir, config_file, text_device="cpu"):
        self.registry, self.predictor, self.validator, self.kb = registry, predictor, validator, kb
        self.guidance, self.recommender = guidance, recommender
        self.root, self.store_dir, self.text_device = Path(project_root), Path(store_dir), text_device
        self.cfg = json.load(open(config_file, encoding="utf-8")) if Path(config_file).is_file() else None
        # registry keys of the three models of the active profile: the original trio, or the real-world fine-tuned trio of backend/analysis_config_rw_v2.json
        self.own = list((self.cfg or {}).get("models") or OWN_MODELS)
        self.feature_model = (self.cfg or {}).get("feature_model", self.own[0])
        fu = (self.cfg or {}).get("fusion")
        self.fusion = fu if (fu and fu.get("enabled") and set(fu["weights"]) <= set(self.own)) else None
        self.profile = (self.cfg or {}).get("profile", "v1")
        self.classes = list(registry.reference_classes)
        self.crops = sorted({crop_of(c) for c in self.classes})
        self.cls_crop = np.array([self.crops.index(crop_of(c)) for c in self.classes])
        self.gates = None      # optional unsupported-image gates of the v3 profile (backend/services/domain_gates.py); absent -> the plain v3 rule
        g = ((self.cfg or {}).get("v3_policy") or {}).get("gates")
        if g and self.profile == "v3":
            try:
                from backend.services.domain_gates import V3Gates
                ap = Path(config_file).parent / g["assets"]
                if _sha256(ap) != g["assets_sha256"]:
                    raise ValueError("gate assets do not match the hash recorded in the configuration")
                self.gates = V3Gates(ap, g["delta_a_crop_agreement"], g["delta_b_class_similarity"], self.cls_crop, g.get("k", 5))
            except Exception as exc:  # noqa: BLE001  -- a broken gate asset must not silently weaken the policy: fail loudly in the log and refuse to confirm
                logger.error("v3 gates could not be loaded (%s): CONFIRMED verdicts are disabled until fixed", exc)
                self.gates = False
        self._store = self._text = None
        self._lock = threading.Lock()
        self._model_info, self._snap = {}, OrderedDict()
        self._kb_cache = {}          # class label -> (document rank, retrieved evidence passages); see the evidence block of analyze()
        self._eval_cache = None

    # ------------------------------------------------------------------ availability / lazy resources
    def available(self):
        return bool(self.cfg and (self.store_dir / "meta.json").is_file() and all(self.registry.is_available(k) for k in self.own)
                    and self.validator.config.get("clip") and self.validator.enabled)

    def _resources(self):
        with self._lock:
            if self._store is None:
                from ml.rag.kb_index import TextRetriever
                from ml.rag.text_embedder import TextEmbedder
                from ml.rag.vector_store import VectorStore
                self._store = VectorStore(self.store_dir)
                atexit.register(self.close)
                self._text = TextRetriever(self._store, TextEmbedder(self.text_device))
        return self._store, self._text

    def model_info(self, key):
        if key not in self._model_info:
            spec = self.registry.specs[key]
            path = self.registry.checkpoint_path(key)
            f = path / "model.safetensors" if path.is_dir() else path
            acc = None
            rw_acc = ((self.cfg or {}).get("model_accuracy") or {}).get(key)
            try:
                rep = json.load(open(self.root / "ml/reports/model_comparison.json", encoding="utf-8"))
                acc = next((m for m in rep["models"] if m.get("eval_name") == spec.get("eval_name")), None)
            except (OSError, json.JSONDecodeError):
                pass
            self._model_info[key] = {
                "key": key, "label": spec["label"], "role": spec["role"], "kind": spec["kind"], "version": spec.get("eval_name"),
                "checkpoint": spec["path"], "checkpoint_sha256": _sha256(f),
                "held_out_test_accuracy": (rw_acc or ({"value": acc["accuracy"], "n_images": acc["n_test_images"], "split": "PlantVillage held-out test split",
                                                       "meaning": "accuracy of this model on the laboratory-photograph test set, NOT the accuracy for this image"} if acc else None))}
        return self._model_info[key]

    def external_summary(self):
        if self._eval_cache is None and (self.cfg or {}).get("external_summary_file"):
            try:   # real-world profile: a compact summary written by ml/realworld/finalize.py from the measured reports
                self._eval_cache = json.load(open(self.root / self.cfg["external_summary_file"], encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._eval_cache = {"available": False}
        if self._eval_cache is not None and self.fusion and not self._eval_cache.get("_v7_headline"):
            # V7: the stored headline describes the ViT-only rule of the first pass; state the SERVED rule (fusion with crop views) with its measured development numbers, keep the sealed-set sentence
            md = self.fusion.get("measured_development") or {}
            old = self._eval_cache.get("headline") or ""
            locked = re.search(r"On the sealed locked test.*?could not be evaluated\.", old)
            if md.get("accuracy_fusion") and locked:
                self._eval_cache = {**self._eval_cache, "_v7_headline": True,
                                    "headline": (f"Served rule (ViT-B/16 + MobileNetV2 fusion with centre-crop views): on 2,263 real-world development photographs {100 * md['accuracy_fusion']:.2f}% correct "
                                                 f"(ViT-B/16 alone {100 * md['accuracy_vit_alone']:.1f}%); this set influenced development and is not independent. {locked.group(0)} "
                                                 f"{100 * md['confirmed_coverage_with_gates']:.1f}% of development photographs reach CONFIRMED; {100 * md['accuracy_among_confirmed_with_gates']:.1f}% of those were correct.")}
        if self._eval_cache is None:
            try:
                r = json.load(open(self.root / "ml/reports/field/external_eval.json", encoding="utf-8"))
                P = r["pooled_field_test"]
                self._eval_cache = {
                    "available": True, "n_supported_field_images": P["n_supported_labelled"], "primary_model_accuracy": P["accuracy_overall_primary_model"],
                    "macro_f1": P["macro_precision_recall_f1"]["f1"], "target_95_percent_reached": P["target_95_percent_reached"],
                    "confirmed_coverage": P["confirmed_coverage"], "provisional_agreement": P.get("provisional_agreement"),
                    "datasets": {k: {"accuracy": v.get("accuracy_overall_primary_model"), "crop_accuracy": v.get("crop_level_accuracy_primary_model")} for k, v in r["datasets"].items()},
                    "meaning": "accuracy on independent real-world photographs (PlantDoc test, PlantWild, Plant Pathology 2021, DigiGreen); see docs/FIELD_EVALUATION.md"}
            except (OSError, KeyError, json.JSONDecodeError):
                self._eval_cache = {"available": False}
        return self._eval_cache

    # ------------------------------------------------------------------ the analysis
    def analyze(self, image, explain=False, filename=None):
        """Serialised GPU inference with one automatic recovery from CUDA out-of-memory (see model_registry.run_with_gpu_recovery)."""
        return run_with_gpu_recovery(self.registry, self._analyze, image, explain, filename)

    def _analyze(self, image, explain=False, filename=None):
        if not self.available():
            raise AnalysisUnavailable("the image-aware analysis is not available (missing models, reference index or configuration)")
        t0 = time.perf_counter()
        cfg, vcfg = self.cfg, self.validator.config
        store, text = self._resources()
        det = self.validator._plant_detector()
        if not det:
            raise AnalysisUnavailable("the plant-presence / image-embedding model could not be loaded")

        # ---- image quality ----
        q_th, dark = vcfg["quality"], (vcfg.get("quality_dark") or {}).get("min_brightness")
        side, sharp, bright = min_side(image), sharpness(image), brightness(image)
        qf = [n for n, bad in (("low_resolution", side < q_th["min_side"]), ("blurry", sharp < q_th["min_sharpness"]),
                               ("too_dark", dark is not None and bright < dark)) if bad]
        # ---- CLIP: plant presence + image embedding ----
        with self.validator._lock:
            clip_emb, clip_probs = det.embed_and_probs([image])
        clip_emb, clip_probs = clip_emb[0], clip_probs[0]
        plant, leaf = float(clip_probs[:12].sum()), float(clip_probs[:5].sum())
        # ---- the three trained models (one forward pass each; the real-world profile also averages the logits of the horizontally flipped image) ----
        rw = self.profile == "rw_v2"
        per = {}
        vit_feat = None
        for key in self.own:
            lm = self.registry.get(key)
            x = self.predictor._transform(lm)(image).unsqueeze(0).to(lm.device)
            with torch.no_grad(), FeatureTap(lm.model) as tap:
                logits = lm.logits(x).float()
            lg = logits[0].cpu().numpy()
            if key == self.feature_model:
                vit_feat = tap.feat[0].cpu().numpy()
            if (rw or self.profile == "v3") and (cfg.get("view") == "tta_flip" or (self.fusion and self.fusion.get("view") == "tta_flip")):
                with torch.no_grad():
                    lg = (lg + lm.logits(torch.flip(x, dims=[3])).float()[0].cpu().numpy()) / 2
            cviews = (self.fusion or {}).get("crop_views") or []
            if cviews and key in self.fusion["weights"]:
                # V7: centre-crop views (the leaf is often small or off-centre in a real photograph). Each view is scored like the full view (image + mirror image averaged) and the
                # logits of all views are averaged; identical to ml/realworld/v7/tta_views.py + analyze_tta.py (tests/test_v7_crop_views.py).
                zs = [lg]
                w_, h_ = image.size
                for frac in cviews:
                    cw, ch = int(w_ * frac), int(h_ * frac)
                    left, top = (w_ - cw) // 2, (h_ - ch) // 2
                    xc = self.predictor._transform(lm)(image.crop((left, top, left + cw, top + ch))).unsqueeze(0).to(lm.device)
                    with torch.no_grad():
                        zs.append((lm.logits(xc).float()[0].cpu().numpy() + lm.logits(torch.flip(xc, dims=[3])).float()[0].cpu().numpy()) / 2)
                lg = np.mean(zs, axis=0)
            per[key] = {"lm": lm, "x": x, "logits": lg, "raw": softmax(lg), "cal": softmax(lg / cfg["temperatures"][key])}
        primary = cfg["primary_model"]
        if rw:   # the candidate is the soft vote of the three temperature-scaled models (decoding chosen on validation data)
            Pm, ens = RWP.ensemble([per[k]["logits"][None, :] for k in self.own], [cfg["temperatures"][k] for k in self.own], cfg.get("ensemble_weights"))
            cand = int(RWP.decode(ens, self.cls_crop, cfg.get("decoding", "flat"))[0])
            conf_cal = conf_raw = float(ens[0][cand])
        elif self.fusion:     # V6: validated log-linear fusion of the two calibrated models (weights / tau fitted on development data only; see the 'fusion' block of the config)
            fs = sum(w * np.log(np.clip(per[k]["cal"], 1e-12, 1.0)) for k, w in self.fusion["weights"].items())
            fp = softmax(fs)
            cand = int(fp.argmax())
            conf_cal = conf_raw = float(fp[cand])
            fused_p = fp
        else:
            cand = int(per[primary]["cal"].argmax())
            conf_cal, conf_raw = float(per[primary]["cal"][cand]), float(per[primary]["raw"][cand])
        top1 = np.array([int(per[k]["cal"].argmax()) for k in self.own])
        # V7 insights: the class distribution the decision was made from (read-only view of values computed above; nothing here feeds back into the decision)
        decision_p = fused_p if self.fusion else (ens[0] if rw else per[primary]["cal"])
        n_agree = int((top1 == cand).sum())
        # ---- visual retrieval in the local vector database ----
        # The reference index of the original profile lives in the embedding space of the ORIGINAL ViT; a profile whose classifiers have different weights (v3) sets
        # "visual_index": false rather than searching a mismatched space (the evidence would be meaningless).
        use_index = cfg.get("visual_index", True)
        if use_index:
            v = np.concatenate([clip_emb, vit_feat / max(float(np.linalg.norm(vit_feat)), 1e-9)])
            v = (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)
            hits = store.search("ref_images", v, limit=cfg["knn_k"])
            lab_hits = store.search("ref_images", v, limit=cfg["lab_like"]["top_n"], where={"source": "lab"})
        else:
            hits, lab_hits = [], []
        weights = {}
        for h in hits:
            weights[h["payload"]["raw_label"]] = weights.get(h["payload"]["raw_label"], 0.0) + max(h["score"], 0.0)
        tot = sum(weights.values()) or 1.0
        share = {k: w / tot for k, w in weights.items()}
        vis_top = max(share, key=share.get) if share else None
        dom = float(np.mean([h["score"] for h in hits[:cfg["domain"]["top_n"]]])) if hits else 0.0
        lab_sim = float(np.mean([h["score"] for h in lab_hits])) if lab_hits else 0.0
        cand_label = self.classes[cand]
        score = None
        gate_info = None
        gate_ok, gate_reasons = True, []
        if rw:
            kl = np.array([self.classes.index(h["payload"]["raw_label"]) for h in hits])[None, :]
            ks = np.array([h["score"] for h in hits])[None, :]
            fx = RWP.stack_features(Pm, ens, np.array([cand]), kl, ks, self.cls_crop, np.array([[side, sharp, bright]]), np.array([plant]))[0]
            status, state, reasons, score = RWP.decide_rw(quality=(side, sharp, bright), plant_prob=plant, domain_sim=dom, lab_sim=lab_sim, n_agree=n_agree, n_models=len(self.own),
                                                          ens_conf=conf_cal, vis_share=share.get(cand_label, 0.0), stack_x=fx, cand_label=cand_label, cfg=cfg["rw_policy"])
        elif self.profile == "v3":
            # v3 profile: exactly the rule measured by ml/realworld/v3/evaluate_v3.py -- quality gate, plant-presence gate, then calibrated confidence of the primary model >= tau.
            # (The classifier-embedding domain detectors of the original profile are NOT part of this rule; the false-acceptance rates of the rule are in docs/REALWORLD_V3_RESULTS.md.)
            pol = cfg["v3_policy"]
            gate_ok, gate_reasons = True, []
            if self.gates:        # values are reported for every image (transparency); they can only veto a CONFIRMED verdict below
                gate_ok, gate_info, gate_reasons = self.gates.check(clip_emb, vit_feat, cand)
            if qf:
                status, state, reasons = AC.REJECTED, "LOW_QUALITY_IMAGE", ["quality:" + ",".join(qf)]
            elif plant < pol["plant_prob_threshold"]:
                status, state, reasons = AC.REJECTED, "NON_PLANT_IMAGE", ["plant_score_below_threshold"]
            elif conf_cal >= (self.fusion["tau"] if self.fusion else pol["tau"]):
                status, state, reasons = AC.CONFIRMED, ("HEALTHY_PREDICTION" if cand_label.endswith("___healthy") else "SUPPORTED_PREDICTION"), []
                if self.gates is False:
                    status, state, reasons = AC.UNCERTAIN, "UNCERTAIN_PREDICTION", ["safety_gate_unavailable"]
                elif self.gates is not None and not gate_ok:      # the gates only ever downgrade CONFIRMED -> UNCERTAIN
                    status, state, reasons = AC.UNCERTAIN, "UNCERTAIN_PREDICTION", gate_reasons
            else:
                status, state, reasons = AC.UNCERTAIN, "UNCERTAIN_PREDICTION", ["low_calibrated_confidence"]
        else:
            status, state, reasons = AC.decide_state(
                quality_failures=qf, plant_prob=plant, leaf_prob=leaf, domain_score=dom, lab_sim=lab_sim, n_agree=n_agree, visual_share=share.get(cand_label, 0.0),
                calibrated_conf=conf_cal, predicted_healthy=cand_label.endswith("___healthy"), cfg=cfg,
                plant_threshold=vcfg["clip"]["thresholds"]["plant_prob"], leaf_threshold=vcfg["clip"]["thresholds"]["leaf_prob"])
            if status == AC.UNCERTAIN:
                # the tier rule may stop at "field photographs are not verifiable"; still tell the user which evidence channels fall short (informational: it never changes the state)
                _, shortfalls = AC.verify(n_agree=n_agree, visual_share=share.get(cand_label, 0.0), calibrated_conf=conf_cal, thresholds=cfg["verify_lab"])
                reasons = reasons + [r for r in shortfalls if r not in reasons]

        analysis_id = uuid.uuid4().hex
        out = {"analysis_id": analysis_id, "status": status, "state": state, "primary_model": primary,
               "image_analysis": {"min_side_px": side, "sharpness": sharp, "brightness": bright, "quality_failures": qf, "plant_score": plant, "leaf_score": leaf,
                                  "safety_gates": gate_info,
                                  "domain_similarity": dom, "lab_photograph_similarity": lab_sim, "looks_like_laboratory_photograph": lab_sim >= cfg["lab_like"]["threshold"],
                                  "thresholds": {"min_side": q_th["min_side"], "min_sharpness": q_th["min_sharpness"], "min_brightness": dark,
                                                 "plant": vcfg["clip"]["thresholds"]["plant_prob"], "domain": cfg["domain"]["threshold"], "lab_like": cfg["lab_like"]["threshold"]},
                               "how": "quality metrics + zero-shot CLIP (plant presence) + similarity to the reference photographs; none of these identifies the disease"}}
        if status == AC.REJECTED:
            out["models"], out["candidate"], out["visual_references"] = [], None, []
            out["tier"] = self._tier(status, state, conf_cal, False, gate_ok)
            out["verification"] = {"status": status, "rag_verification_status": "not_applicable", "reasons": reasons,
                                   "summary": "The image was rejected before any diagnosis: " + self.guidance.for_state(state, None)["why"]}
            out["guidance"] = self.guidance.for_state(state, {"checks": {"quality": {"failures": qf, "min_side": side, "min_side_threshold": q_th["min_side"]}}, "limitations": []})
            out["accuracy_context"] = self._accuracy_context(None)
            return self._finish(out, t0, filename, snapshot=None)

        # ---- per-model results (always shown for a CONFIRMED / UNCERTAIN image) ----
        vmodels = (vcfg.get("models") or {})

        def own_rule(key, cal_conf):      # informational: would THIS model's own measured confidence threshold (single-model endpoint) be met? The gates are not evaluated per model here.
            t = ((vmodels.get(key) or {}).get("thresholds") or {}).get("confidence")
            return None if t is None else {"threshold": float(t), "met": bool(cal_conf >= float(t)), "note": "the model's own single-model confidence rule; the decision of this analysis is the fused rule"}
        models = []
        for key in self.own:
            info = self.model_info(key)
            cal, raw = per[key]["cal"], per[key]["raw"]
            ti = np.argsort(-cal)[:3]
            li = parse_label(self.classes[int(cal.argmax())])
            crop_p = np.zeros(len(self.crops))
            np.add.at(crop_p, self.cls_crop, cal)
            models.append({**info, "predicted_label": self.classes[int(cal.argmax())], "predicted_crop": li["plant"], "predicted_disease": li["disease"],
                           "predicted_crop_by_summed_scores": self.crops[int(crop_p.argmax())],
                           "confidence": float(raw.max()), "calibrated_confidence": float(cal.max()), "agrees_with_primary": bool(int(cal.argmax()) == cand),
                           "agrees_with_decision": bool(int(cal.argmax()) == cand),
                           "own_confidence_rule": own_rule(key, float(cal.max())),
                           "top3": [{"raw_label": self.classes[int(i)], "plant": parse_label(self.classes[int(i)])["plant"], "disease": parse_label(self.classes[int(i)])["disease"],
                                     "score": float(raw[int(i)]), "calibrated_score": float(cal[int(i)])} for i in ti],
                           "per_class_scores": {self.classes[i]: round(float(raw[i]), 5) for i in range(len(self.classes))},
                           "score_meaning": "softmax output of the model for each class (not accuracy, not severity, not a calibrated probability)"})
        out["models"] = models
        out["tier"] = self._tier(status, state, conf_cal, all(m["agrees_with_decision"] for m in models), gate_ok)
        if self.fusion:
            pl = {m["key"]: m["predicted_label"] for m in models}
            out["fusion"] = {"enabled": True, "weights": self.fusion["weights"], "crop_views": self.fusion.get("crop_views") or [], "fused_confidence": conf_cal, "threshold": self.fusion["tau"], "candidate": cand_label,
                             "individual_predictions": pl, "models_disagree": len(set(pl.values())) > 1, "measured_development": self.fusion.get("measured_development"),
                             "note": "log-linear fusion of the two calibrated models, weights and threshold fitted on development data only; development evidence, not an independent test"}
        ci = parse_label(cand_label)
        crop_p = np.zeros(len(self.crops))
        np.add.at(crop_p, self.cls_crop, per[primary]["cal"])
        out["candidate"] = {"raw_label": cand_label, "crop": ci["plant"], "disease": ci["disease"], "is_healthy": ci["is_healthy"], "detected_crop_by_summed_scores": self.crops[int(crop_p.argmax())],
                            "prediction_confidence": conf_raw, "calibrated_confidence": conf_cal, "model": ("fusion" if self.fusion else "ensemble" if rw else primary),
                            "decision_basis": ("validated log-linear fusion of the two calibrated models (ViT-B/16 %.1f, MobileNetV2 %.1f)" % tuple(self.fusion["weights"].values()) if self.fusion else "ensemble of the three calibrated models" if rw else primary),
                            "confirmation_score": score,
                            "confirmed": status == AC.CONFIRMED}
        out["probabilities"] = self._probabilities(decision_p, "fused" if self.fusion else "ensemble" if rw else primary)
        out["visual_references"] = [{"ref_id": h["payload"]["ref_id"], "thumbnail_url": f"/api/rag/reference/{h['payload']['ref_id']}", "raw_label": h["payload"]["raw_label"],
                                     "plant": h["payload"]["plant"], "disease": h["payload"]["disease"], "similarity": h["score"], "source": h["payload"]["source"],
                                     "dataset": h["payload"]["dataset"], "license": h["payload"]["license"],
                                     "matches_candidate": h["payload"]["raw_label"] == cand_label} for h in hits]
        # ---- text evidence from the knowledge base (local embeddings + vector DB), cited ----
        # V7 master pass (performance, output unchanged): the retrieval for a class depends only on the class (the knowledge base and the vector index are read-only at run time), so it is
        # computed once per class and kept in memory, and its eight aspect queries are embedded in ONE batch instead of eight calls (measured: 188 ms -> 89 ms on a cold class, ~0 ms repeated;
        # identical passages and similarities, tests/test_v7_master_perf.py).
        cached = self._kb_cache.get(cand_label)
        if cached is None:
            rank_ = [h["payload"]["raw_label"] for h in text.search(f"{ci['plant']} {ci['disease']}", limit=3)]
            qvecs = text.embedder.embed_queries([f"{ci['plant']} {ci['disease']} {name.replace('_', ' ')}" for name, _ in ASPECTS])
            ev_ = []
            for (name, section), qv in zip(ASPECTS, qvecs):
                r = store.search("kb_text", qv, limit=1, where={"raw_label": cand_label, "section": section})
                if r:
                    p = r[0]["payload"]
                    ev_.append({"aspect": name, "section": section, "document": p["document"], "text": p["text"], "similarity": r[0]["score"]})
            cached = self._kb_cache[cand_label] = (rank_, ev_)
        rank, evidence = cached[0], [dict(e) for e in cached[1]]
        if status != AC.CONFIRMED:
            # an unconfirmed candidate must not be turned into a treatment plan: only identification-oriented passages are shown
            evidence = [e for e in evidence if e["aspect"] in UNCONFIRMED_ASPECTS]
        agree_models = [m["key"] for m in models if m["agrees_with_primary"]]
        disagree = [{"key": m["key"], "label": m["label"], "predicted_label": m["predicted_label"], "predicted_crop": m["predicted_crop"],
                     "predicted_disease": m["predicted_disease"]} for m in models if not m["agrees_with_primary"]]
        if not use_index:
            rag_status = "not_applicable"      # no visual-reference evidence exists for this profile: the UI hides the evidence-verification panel instead of showing a status
        elif status == AC.CONFIRMED:
            rag_status = "verified"
        elif vis_top is not None and vis_top != cand_label:
            rag_status = "evidence_disagrees"
        elif "field_photographs_not_verifiable" in reasons and n_agree == len(self.own) and share.get(cand_label, 0) >= cfg["verify_field"]["min_visual_share"]:
            rag_status = "partially_verified"
        else:
            rag_status = "insufficient_evidence"
        out["verification"] = {
            "status": status, "rag_verification_status": rag_status, "reasons": reasons, "reason_text": [REASON_TEXT.get(r, r) for r in reasons],
            "checks": {"model_agreement": {"agreeing_models": agree_models, "disagreeing_models": disagree, "n_agree": n_agree, "of": len(self.own)},
                       "visual_references": {"share_for_candidate": share.get(cand_label, 0.0), "leading_reference_label": vis_top, "leading_reference_share": share.get(vis_top, 0.0) if vis_top else 0.0,
                                             "k": cfg["knn_k"], "reference_index_size": store.count("ref_images")},
                       "knowledge_base": {"evidence_available": bool(evidence), "candidate_document_rank_for_name_query": (rank.index(cand_label) + 1) if cand_label in rank else None},
                       "calibrated_confidence": {"value": conf_cal, "temperature": cfg["temperatures"][primary]},
                       "tier": "laboratory-style photograph" if lab_sim >= cfg["lab_like"]["threshold"] else "real-world photograph",
                       "confirmation_score": score},
            "summary": self._summary(status, rag_status, n_agree, cand_label, vis_top, reasons)}
        out["evidence"] = {"retrieved_by": "local text embeddings (BAAI/bge-small-en-v1.5) over the knowledge base in the local vector database", "passages": evidence,
                           "sources": sorted({e["document"] for e in evidence}), "note": "verbatim knowledge-base text; the knowledge base itself is project-authored without literature citations",
                           "reference_sources": self._reference_sources(cand_label)}
        out["accuracy_context"] = self._accuracy_context(conf_raw)
        if status == AC.CONFIRMED:
            out["recommendations"] = self.recommender.structured(cand_label)
        else:
            out["uncertain"] = self._uncertain(cand_label, vis_top, reasons, disagree, share, qf)
        if explain:
            out["explanation"] = explain_image(per[primary]["lm"], image, per[primary]["x"], cand)
            # V6: one map PER MAIN MODEL for the decided class (ViT attention rollout, MobileNetV2 Grad-CAM); each model's own method, never fused or averaged
            out["explanations"] = {primary: out["explanation"]}
            for k in self.own:
                if k != primary:
                    try:
                        out["explanations"][k] = explain_image(per[k]["lm"], image, per[k]["x"], cand)
                    except Exception as exc:  # noqa: BLE001 - a missing second map must never break the analysis
                        out["explanations"][k] = {"available": False, "reason": f"could not be computed ({type(exc).__name__})"}
        return self._finish(out, t0, filename, snapshot={"primary_label": cand_label, "models": {m["key"]: m["predicted_label"] for m in models}, "status": status, "state": state})

    def _probabilities(self, p, basis, k=5):
        """The k most probable classes of the distribution the decision was made from, with their real probabilities, and the remaining mass. Pure read-out: no value is recomputed."""
        order = np.argsort(-p)[:k]
        items = [{"raw_label": self.classes[int(i)], "crop": parse_label(self.classes[int(i)])["plant"], "disease": parse_label(self.classes[int(i)])["disease"],
                  "is_healthy": parse_label(self.classes[int(i)])["is_healthy"], "probability": float(p[int(i)])} for i in order]
        return {"basis": basis, "n_classes": len(self.classes), "items": items, "other_probability": float(max(0.0, 1.0 - sum(i["probability"] for i in items))),
                "meaning": "softmax probabilities of the distribution the decision was made from (the two calibrated models fused); they sum to 1 over all classes, are not accuracy and not severity"}

    # ------------------------------------------------------------------ V7: five user-facing tiers
    def _tier(self, status, state, conf, models_agree, gate_ok):
        """Presentation tier (V7). It NEVER changes status / state / the confirmation threshold; it only explains an existing verdict in plain language.
        CONFIRMED | PROBABLE | UNCERTAIN | UNSUPPORTED | UNSUITABLE.  Rule and measured development numbers: the 'tiers' block of the profile config (ml/realworld/v7/tiers.py)."""
        tc = (self.cfg or {}).get("tiers") or {}
        md = tc.get("measured_development") or {}
        acc, share = md.get("accuracy") or {}, md.get("share") or {}
        pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"  # noqa: E731
        tau = (self.fusion["tau"] if self.fusion else (self.cfg.get("v3_policy") or {}).get("tau")) if self.cfg else None
        p_lo = tc.get("probable_min_confidence")
        gates_usable = self.gates is not False
        if status == AC.REJECTED:
            key = "UNSUITABLE"
        elif status == AC.CONFIRMED:
            key = "CONFIRMED"
        elif tau is not None and conf >= tau and not gate_ok and gates_usable:
            key = "UNSUPPORTED"
        elif tc.get("enabled") and p_lo is not None and tau is not None and p_lo <= conf < tau and models_agree and gate_ok and gates_usable:
            key = "PROBABLE"
        else:
            key = "UNCERTAIN"
        ev = "Development evidence (not an independent test): "
        T = {
            "CONFIRMED": ("Confirmed", "ok", "Plantify confirms this result.",
                          "The fused confidence of the two models passed the confirmation threshold and the safety checks. " + (f"{ev}confirmed results were correct {pct(acc.get('CONFIRMED'))} of the time and {pct(share.get('CONFIRMED'))} of photographs reach this level." if acc else "")),
            "PROBABLE": ("Probable — not confirmed", "info", "This is a likely answer, not a confirmed diagnosis.",
                         f"Both models name the same class and the fused confidence is at least {pct(p_lo)}, but it is below the confirmation threshold ({pct(tau)}). "
                         + (f"{ev}'probable' results were right {pct(acc.get('PROBABLE'))} of the time ({pct(share.get('PROBABLE'))} of photographs), and the accuracy differs between crops. " if acc else "")
                         + "Use it as a lead and check the symptoms below; no treatment plan is shown for an unconfirmed result."),
            "UNCERTAIN": ("Uncertain", "warn", "Plantify cannot say which condition this is.",
                          "The models disagree, or the fused confidence is too low. " + (f"{ev}the correct class was among the top three candidates {pct(md.get('top3_accuracy_among_uncertain'))} of the time for such photographs. " if md else "")
                          + "A clearer photograph of one leaf usually helps."),
            "UNSUPPORTED": ("Possibly unsupported crop or photo style", "warn", "A safety check withheld the confirmation.",
                            "The confidence reached the confirmation level, but an independent check found the photograph unlike Plantify's training photographs of the predicted class, or its crop not recognised. "
                            "This can mean the plant is not one of the 14 supported crops. It is a caution, not a finding: " + (f"{ev}this check withheld {pct(share.get('UNSUPPORTED'))} of in-scope photographs, {pct(acc.get('UNSUPPORTED'))} of which had in fact been predicted correctly, "
                                                                                                                      f"and Plantify cannot reliably tell an unsupported plant from a hard photograph of a supported one (AUC {md.get('unsupported_crop_detector_auc')})." if md else "")),
            "UNSUITABLE": ("Unsuitable image", "err", "No diagnosis can be made from this image.",
                           "The photograph failed the image-quality or plant-presence check, so no model result is shown. Take a sharper, brighter photograph of one leaf and try again."),
        }[key]
        return {"key": key, "label": T[0], "kind": T[1], "headline": T[2], "meaning": T[3].strip(), "order": ["CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"],
                "fused_confidence": None if state in ("LOW_QUALITY_IMAGE", "NON_PLANT_IMAGE") else float(conf), "confirmation_threshold": tau, "probable_threshold": p_lo,
                "measured_development": md or None, "note": "A tier explains the verdict; it does not change it. Confidence is a model score, not a guarantee of correctness."}

    # ------------------------------------------------------------------ helpers
    def _reference_sources(self, label):
        """External authoritative sources for the predicted class (backend/kb_sources.json), with the notes where they differ from the knowledge base. Empty when none was found."""
        if getattr(self, "_kb_sources", None) is None:
            try:
                self._kb_sources = json.load(open(self.root / "backend" / "kb_sources.json", encoding="utf-8"))["by_label"]
            except (OSError, KeyError, json.JSONDecodeError):
                self._kb_sources = {}
        e = self._kb_sources.get(label)
        if not e:
            return {"available": False, "message": "No external authoritative source was located for this class; the passages above are project-authored text only."}
        return {"available": bool(e["sources"]), "sources": e["sources"], "source_notes": e.get("source_notes"),
                "verification": "located by web search 2026-11-15; support statements come from search-result summaries, full text not read; not an expert review"}

    def _summary(self, status, rag_status, n_agree, cand_label, vis_top, reasons):
        ci = parse_label(cand_label)
        if status == AC.CONFIRMED:
            if self.profile == "v3":
                return (f"Confirmed: {ci['plant']} — {ci['disease']}. {'The fused calibrated confidence of the two models' if self.fusion else 'The primary model' + chr(39) + 's calibrated confidence'} is above the threshold that was fixed on separate validation photographs "
                        "(see the measured reliability below). This is decision support, not a certainty, and it says nothing about severity.")
            if self.profile == "rw_v2":
                return (f"Confirmed: {ci['plant']} — {ci['disease']}. {n_agree} of {len(self.own)} trained models agree, the calibrated ensemble confidence is high and the combined evidence score "
                        "(models, similar reference photographs) passed the confirmation threshold that was chosen on separate validation photographs. This is decision support, "
                        "not a certainty, and it says nothing about severity.")
            return (f"Confirmed: {ci['plant']} — {ci['disease']}. The photograph resembles the laboratory reference photographs, {n_agree} of 3 trained models agree and the nearest "
                    "reference photographs carry the same label. This is decision support, not a certainty, and it says nothing about severity.")
        if rag_status == "evidence_disagrees":
            vt = parse_label(vis_top)
            return (f"Not confirmed. The primary model suggests {ci['plant']} — {ci['disease']}, but the most similar reference photographs are labelled {vt['plant']} — {vt['disease']}. "
                    "Neither is confirmed.")
        if rag_status == "partially_verified":
            return (f"Not confirmed. All three models and the most similar reference photographs point to {ci['plant']} — {ci['disease']}; for real-world photographs this "
                    "agreement is shown as provisional evidence only (see the measured reliability below).")
        return f"Not confirmed. {' '.join(REASON_TEXT.get(r, r) for r in reasons)}"

    def _uncertain(self, cand_label, vis_top, reasons, disagree, share, qf):
        ci = parse_label(cand_label)
        ext = self.external_summary()
        prov = (ext.get("provisional_agreement") or {}) if ext.get("available") else {}
        alt = [cand_label] + ([vis_top] if vis_top and vis_top != cand_label else [])
        comparison = []
        for lab in alt:
            doc = self.kb.doc_for_label(lab)
            if not doc:
                continue
            info = parse_label(lab)
            blk = lambda sec: ({"text": self.kb.section(doc, sec), "source": {"document": KB_PREFIX + doc, "section": sec}} if self.kb.section(doc, sec) else None)  # noqa: E731
            comparison.append({"raw_label": lab, "plant": info["plant"], "disease": info["disease"], "confirmed": False,
                               "role": "primary model's prediction" if lab == cand_label else "label of the most similar reference photographs",
                               "visual_reference_share": share.get(lab, 0.0), "symptoms": blk("Symptoms"), "distinguishing_features": blk("Distinguishing Features"),
                               "warning_signs": blk("Warning Signs"), "when_to_consult_an_expert": blk("When To Consult An Expert")})
        return {"why": [REASON_TEXT.get(r, r) for r in reasons], "models_that_disagree": disagree, "candidate_comparison": comparison,
                "additional_photographs_needed": self.guidance.capture_guidance()["sections"], "safe_plant_care": SAFE_CARE,
                "measured_reliability_of_agreement": ({"statement": ("On independent real-world photographs, results in which all three models and the visual references agreed were correct "
                                                                     f"{prov['precision']['rate'] * 100:.0f}% of the time ({prov['precision']['k']} of {prov['precision']['n']}; 95% CI "
                                                                     f"{prov['precision']['ci95'][0] * 100:.0f}–{prov['precision']['ci95'][1] * 100:.0f}%). That is not a confirmation."),
                                                       **prov} if prov and prov.get("precision", {}).get("n") else None),
                "no_diagnosis_confirmed": True}

    def _accuracy_context(self, image_confidence):
        return {"model_evaluation_accuracy": [self.model_info(k)["held_out_test_accuracy"] and {"model": self.model_info(k)["label"], **self.model_info(k)["held_out_test_accuracy"]} for k in self.own],
                "external_field_evaluation": self.external_summary(),
                "this_image": {"prediction_confidence": None if image_confidence is None else float(image_confidence),
                               "meaning": ("the fused two-model score for the predicted class for THIS image" if self.fusion else "the primary model's score for its predicted class for THIS image")},
                "distinguish": ["Model evaluation accuracy: how often the model was right on its evaluation set (a held-out laboratory test split for the laboratory models; a real-world DEVELOPMENT set, not independent, for the real-world models); not about this image.",
                                "Prediction confidence: the model's score for its predicted class on this image (not accuracy, not calibrated, not severity).",
                                "RAG / evidence verification: whether the models, the reference photographs and the knowledge base support the prediction."]}

    def _finish(self, out, t0, filename, snapshot):
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if snapshot is not None:
            self._snap[out["analysis_id"]] = {**snapshot, "filename": filename, "created": time.time()}
            while len(self._snap) > 500:
                self._snap.popitem(last=False)
        return out

    def close(self):
        """Release the embedded vector database (its directory is locked while open)."""
        with self._lock:
            if self._store is not None:
                try:
                    self._store.close()
                except Exception:  # noqa: BLE001 - interpreter shutdown
                    pass
                self._store = self._text = None

    def snapshot(self, analysis_id):
        return self._snap.get(analysis_id)

    def reference_thumbnail(self, ref_id):
        p = self.store_dir / "thumbs" / f"{int(ref_id)}.jpg"
        return p if p.is_file() else None
