"""
domain_gates.py -- two extra safety checks of the v3 profile that can only turn a CONFIRMED verdict into UNCERTAIN (never the reverse, never a lower threshold):

  crop agreement    zero-shot CLIP: probability, over a fixed vocabulary of the 14 supported crops and ~60 other plants, that the photograph shows the crop of the model's prediction.
  class similarity  mean cosine similarity of the classifier's own embedding of the photograph to its 5 nearest TRAINING embeddings of the predicted class.

The arithmetic is identical to ml/realworld/v4/fit_gates.py (tests/test_domain_gates.py compares both on real cached features). Thresholds come from the profile configuration.
"""
import numpy as np


class V3Gates:
    def __init__(self, assets_path, delta_a, delta_b, cls_crop, k=5):
        d = np.load(assets_path)
        self.names, self.group, self.text, self.scale = d["names"], d["group"], d["text"].astype(np.float32), float(d["scale"])
        self.ncrop = len(d["crops"])
        self.train_feat, self.train_y = d["train_feat"].astype(np.float32), d["train_y"]
        self.delta_a, self.delta_b, self.k, self.cls_crop = float(delta_a), float(delta_b), int(k), np.asarray(cls_crop)
        self._by_class = {int(c): self.train_feat[self.train_y == c] for c in np.unique(self.train_y)}

    def crop_agreement(self, clip_emb, cand):
        z = self.scale * (np.asarray(clip_emb, dtype=np.float32) @ self.text.T)
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        return float(p[self.group == int(self.cls_crop[cand])].sum())

    def class_similarity(self, feat, cand):
        ref = self._by_class.get(int(cand))
        if ref is None or len(ref) == 0:
            return 0.0
        f = np.asarray(feat, dtype=np.float32)
        f = f / max(float(np.linalg.norm(f)), 1e-12)
        s = np.sort(ref @ f)[-min(self.k, len(ref)):]
        return float(s.mean())

    def check(self, clip_emb, feat, cand):
        """-> (passed, {values + thresholds}, [reasons])"""
        a, b = self.crop_agreement(clip_emb, cand), self.class_similarity(feat, cand)
        reasons = []
        if a < self.delta_a:
            reasons.append("crop_not_supported_by_clip")
        if b < self.delta_b:
            reasons.append("unlike_training_images_of_predicted_class")
        return not reasons, {"crop_agreement": a, "class_similarity": b, "threshold_crop_agreement": self.delta_a, "threshold_class_similarity": self.delta_b}, reasons
