"""One-off patch (kept for provenance): adds the real-world profile ("rw_v2") to backend/services/analysis_service.py. The original v1 behaviour is unchanged when
analysis_config.json has no `profile` key. The pre-patch file is saved as ml/realworld/_analysis_service_v1_backup.py.txt."""
import shutil
from pathlib import Path

p = Path("backend/services/analysis_service.py")
shutil.copy(p, "ml/realworld/_analysis_service_v1_backup.py.txt")
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) >= 1, old[:70]
    s = s.replace(old, new, 1)


rep("from ml.field import analysis_core as AC\n", "from ml.field import analysis_core as AC\nfrom ml.realworld import policy as RWP\n")
rep('    "field_photographs_not_verifiable": (', '''    "class_not_confirmable_from_real_world_photographs": ("This condition has too few real-world training photographs for its reliability on real-world photographs to be "
                                                         "measured, so it is never confirmed from a real-world photograph."),
    "verification_score_below_threshold": "The combined evidence score (model agreement, calibrated confidence and similar reference photographs) is below the confirmation threshold.",
    "field_photographs_not_verifiable": (''')
rep('''        self.cfg = json.load(open(config_file, encoding="utf-8")) if Path(config_file).is_file() else None
''', '''        self.cfg = json.load(open(config_file, encoding="utf-8")) if Path(config_file).is_file() else None
        # registry keys of the three models of the active profile: the original trio, or the real-world fine-tuned trio of backend/analysis_config_rw_v2.json
        self.own = list((self.cfg or {}).get("models") or OWN_MODELS)
        self.feature_model = (self.cfg or {}).get("feature_model", self.own[0])
        self.profile = (self.cfg or {}).get("profile", "v1")
''')
rep("all(self.registry.is_available(k) for k in OWN_MODELS)", "all(self.registry.is_available(k) for k in self.own)")
rep('''            acc = None
            try:''', '''            acc = None
            rw_acc = ((self.cfg or {}).get("model_accuracy") or {}).get(key)
            try:''')
rep('''                "held_out_test_accuracy": ({"value": acc["accuracy"], "n_images": acc["n_test_images"], "split": "PlantVillage held-out test split",
                                            "meaning": "accuracy of this model on the laboratory-photograph test set, NOT the accuracy for this image"} if acc else None)}''',
    '''                "held_out_test_accuracy": (rw_acc or ({"value": acc["accuracy"], "n_images": acc["n_test_images"], "split": "PlantVillage held-out test split",
                                                       "meaning": "accuracy of this model on the laboratory-photograph test set, NOT the accuracy for this image"} if acc else None))}''')
rep('''        if self._eval_cache is None:
            try:
                r = json.load(open(self.root / "ml/reports/field/external_eval.json", encoding="utf-8"))''', '''        if self._eval_cache is None and (self.cfg or {}).get("external_summary_file"):
            try:   # real-world profile: a compact summary written by ml/realworld/finalize.py from the measured reports
                self._eval_cache = json.load(open(self.root / self.cfg["external_summary_file"], encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._eval_cache = {"available": False}
        if self._eval_cache is None:
            try:
                r = json.load(open(self.root / "ml/reports/field/external_eval.json", encoding="utf-8"))''')
a = s.index("        # ---- the three trained models (one forward pass each) ----")
b = s.index("        analysis_id = uuid.uuid4().hex")
new = '''        # ---- the three trained models (one forward pass each; the real-world profile also averages the logits of the horizontally flipped image) ----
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
            if rw and cfg.get("view") == "tta_flip":
                with torch.no_grad():
                    lg = (lg + lm.logits(torch.flip(x, dims=[3])).float()[0].cpu().numpy()) / 2
            per[key] = {"lm": lm, "x": x, "logits": lg, "raw": softmax(lg), "cal": softmax(lg / cfg["temperatures"][key])}
        primary = cfg["primary_model"]
        if rw:   # the candidate is the soft vote of the three temperature-scaled models (decoding chosen on validation data)
            Pm, ens = RWP.ensemble([per[k]["logits"][None, :] for k in self.own], [cfg["temperatures"][k] for k in self.own], cfg.get("ensemble_weights"))
            cand = int(RWP.decode(ens, self.cls_crop, cfg.get("decoding", "flat"))[0])
            conf_cal = conf_raw = float(ens[0][cand])
        else:
            cand = int(per[primary]["cal"].argmax())
            conf_cal, conf_raw = float(per[primary]["cal"][cand]), float(per[primary]["raw"][cand])
        top1 = np.array([int(per[k]["cal"].argmax()) for k in self.own])
        n_agree = int((top1 == cand).sum())
        # ---- visual retrieval in the local vector database ----
        v = np.concatenate([clip_emb, vit_feat / max(float(np.linalg.norm(vit_feat)), 1e-9)])
        v = (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)
        hits = store.search("ref_images", v, limit=cfg["knn_k"])
        lab_hits = store.search("ref_images", v, limit=cfg["lab_like"]["top_n"], where={"source": "lab"})
        weights = {}
        for h in hits:
            weights[h["payload"]["raw_label"]] = weights.get(h["payload"]["raw_label"], 0.0) + max(h["score"], 0.0)
        tot = sum(weights.values()) or 1.0
        share = {k: w / tot for k, w in weights.items()}
        vis_top = max(share, key=share.get) if share else None
        dom = float(np.mean([h["score"] for h in hits[:cfg["domain"]["top_n"]]]))
        lab_sim = float(np.mean([h["score"] for h in lab_hits]))
        cand_label = self.classes[cand]
        score = None
        if rw:
            kl = np.array([self.classes.index(h["payload"]["raw_label"]) for h in hits])[None, :]
            ks = np.array([h["score"] for h in hits])[None, :]
            fx = RWP.stack_features(Pm, ens, np.array([cand]), kl, ks, self.cls_crop, np.array([[side, sharp, bright]]), np.array([plant]))[0]
            status, state, reasons, score = RWP.decide_rw(quality=(side, sharp, bright), plant_prob=plant, domain_sim=dom, lab_sim=lab_sim, n_agree=n_agree, n_models=len(self.own),
                                                          ens_conf=conf_cal, vis_share=share.get(cand_label, 0.0), stack_x=fx, cand_label=cand_label, cfg=cfg["rw_policy"])
        else:
            status, state, reasons = AC.decide_state(
                quality_failures=qf, plant_prob=plant, leaf_prob=leaf, domain_score=dom, lab_sim=lab_sim, n_agree=n_agree, visual_share=share.get(cand_label, 0.0),
                calibrated_conf=conf_cal, predicted_healthy=cand_label.endswith("___healthy"), cfg=cfg,
                plant_threshold=vcfg["clip"]["thresholds"]["plant_prob"], leaf_threshold=vcfg["clip"]["thresholds"]["leaf_prob"])
            if status == AC.UNCERTAIN:
                # the tier rule may stop at "field photographs are not verifiable"; still tell the user which evidence channels fall short (informational: it never changes the state)
                _, shortfalls = AC.verify(n_agree=n_agree, visual_share=share.get(cand_label, 0.0), calibrated_conf=conf_cal, thresholds=cfg["verify_lab"])
                reasons = reasons + [r for r in shortfalls if r not in reasons]

'''
s = s[:a] + new + s[b:]
rep("for key in OWN_MODELS:\n            info = self.model_info(key)", "for key in self.own:\n            info = self.model_info(key)")
p.write_text(s, encoding="utf-8")
print("patched")
