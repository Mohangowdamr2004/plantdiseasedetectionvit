"""
scores.py
---------
Out-of-distribution (OOD) scores, calibration and operating-point utilities. Pure NumPy/SciPy/scikit-learn; used identically by
the offline evaluation (ml/ood/evaluate_ood.py) and by the backend at inference time.

Convention for every OOD score: HIGHER = MORE LIKELY IN-DISTRIBUTION (a supported PlantVillage-style leaf photograph).

Methods
  msp         maximum softmax probability (the "confidence" baseline -- kept only to demonstrate its limits)
  max_logit   maximum raw logit
  energy      logsumexp(logits)  (negative free energy; Liu et al., 2020)
  maha        negative minimum class-conditional Mahalanobis distance in the penultimate embedding (tied covariance with ridge
              shrinkage; Lee et al., 2018)  -- "feature embedding distance"
  cosine      maximum cosine similarity between the embedding and the class mean embeddings  -- "class prototype similarity"
Calibration: temperature scaling (Guo et al., 2017) fitted on the VALIDATION split; reported with ECE and NLL.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score


# ------------------------------------------------------------------------------------------- calibration
def nll(logits, labels, T=1.0):
    z = logits / T
    return float(-(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1)).mean())


def fit_temperature(logits, labels):
    """Temperature T > 0 minimising the validation NLL of softmax(logits / T)."""
    res = minimize_scalar(lambda t: nll(logits, labels, float(np.exp(t))), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def ece(conf, correct, bins=15):
    """Expected calibration error (equal-width bins) of top-1 confidences."""
    edges = np.linspace(0, 1, bins + 1)
    total, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)


# ------------------------------------------------------------------------------------------- OOD scores
def msp(logits):
    return softmax(logits, axis=1).max(1)


def max_logit(logits):
    return logits.max(1)


def energy(logits, T=1.0):
    return T * logsumexp(logits / T, axis=1)


class Mahalanobis:
    """Class means + one shared (tied) covariance with ridge shrinkage lambda toward a scaled identity."""

    def __init__(self, shrinkage=0.01):
        self.shrinkage = shrinkage

    def fit(self, features, labels, num_classes):
        x = features.astype(np.float64)
        self.means = np.stack([x[labels == c].mean(0) for c in range(num_classes)])
        centred = x - self.means[labels]
        cov = centred.T @ centred / len(x)
        d = cov.shape[0]
        cov = (1 - self.shrinkage) * cov + self.shrinkage * (np.trace(cov) / d) * np.eye(d)
        self.precision = np.linalg.inv(cov)
        self._pm = self.means @ self.precision                       # (C, D)
        self._mpm = (self._pm * self.means).sum(1)                   # (C,)
        return self

    def distances(self, features):
        x = features.astype(np.float64)
        xpx = ((x @ self.precision) * x).sum(1, keepdims=True)       # (N, 1)
        return xpx - 2 * x @ self._pm.T + self._mpm[None, :]         # (N, C) squared Mahalanobis distances

    def score(self, features):
        return -self.distances(features).min(1)

    def state(self):
        return {"means": self.means.astype(np.float32), "precision": self.precision.astype(np.float32), "shrinkage": np.float32(self.shrinkage)}

    @classmethod
    def from_state(cls, state):
        m = cls(float(state["shrinkage"]))
        m.means, m.precision = state["means"].astype(np.float64), state["precision"].astype(np.float64)
        m._pm = m.means @ m.precision
        m._mpm = (m._pm * m.means).sum(1)
        return m


class CosinePrototype:
    def fit(self, features, labels, num_classes):
        means = np.stack([features[labels == c].mean(0) for c in range(num_classes)]).astype(np.float64)
        self.means = means
        self._unit = means / np.linalg.norm(means, axis=1, keepdims=True)
        return self

    def score(self, features):
        x = features.astype(np.float64)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return (x @ self._unit.T).max(1)

    def state(self):
        return {"means": self.means.astype(np.float32)}

    @classmethod
    def from_state(cls, state):
        c = cls()
        c.means = state["means"].astype(np.float64)
        c._unit = c.means / np.linalg.norm(c.means, axis=1, keepdims=True)
        return c


# ------------------------------------------------------------------------------------------- detection metrics
def auroc(id_scores, ood_scores):
    """AUROC for separating in-distribution (positive, high score) from OOD."""
    y = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    return float(roc_auc_score(y, np.r_[id_scores, ood_scores]))


def threshold_for_retention(id_scores, retention):
    """Threshold such that `retention` of the in-distribution scores are >= threshold (accepted)."""
    return float(np.quantile(id_scores, 1.0 - retention))


def accept_rate(scores, threshold):
    return float((np.asarray(scores) >= threshold).mean())
