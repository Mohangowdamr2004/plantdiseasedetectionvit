"""metrics.py -- small, dependency-light metric helpers shared by the real-world study (Wilson intervals, calibration, per-class tables)."""
import numpy as np
from scipy.special import softmax


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion k/n -> (rate, lo, hi); (nan, nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    r, lo, hi = wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": r, "ci95": [lo, hi]}


def fmt(r, digits=1):
    if r["n"] == 0:
        return "n/a (n=0)"
    return f"{100 * r['rate']:.{digits}f}% ({r['k']}/{r['n']}; 95% CI {100 * r['ci95'][0]:.{digits}f}-{100 * r['ci95'][1]:.{digits}f}%)"


def nll(logits, y, T=1.0):
    p = softmax(logits / T, axis=1)
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())


def fit_temperature(logits, y):
    """Temperature minimising the NLL (golden-section on log T); logits [N, C], y [N]."""
    lo, hi = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = nll(logits, y, np.exp(a)), nll(logits, y, np.exp(b))
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = nll(logits, y, np.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = nll(logits, y, np.exp(b))
    return float(np.exp((lo + hi) / 2))


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e, n = 0.0, len(conf)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability_bins(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        out.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
                    "mean_confidence": float(conf[m].mean()) if m.any() else None, "accuracy": float(correct[m].mean()) if m.any() else None})
    return out


def prf(y, p, n_classes):
    """macro precision / recall / F1 over the classes PRESENT in y (support > 0) plus per-class arrays."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1)
    pred = cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(n_classes), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(n_classes), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n_classes), where=(prec + rec) > 0)
    present = sup > 0
    return {"macro_precision": float(prec[present].mean()), "macro_recall": float(rec[present].mean()), "macro_f1": float(f1[present].mean()),
            "per_class": {"precision": prec, "recall": rec, "f1": f1, "support": sup}, "cm": cm, "n_classes_present": int(present.sum())}
