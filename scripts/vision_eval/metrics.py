"""
Pure-Python metrics for comparing the ML result and the AI visual assessment against independently verified ground truth. No numpy, no I/O: every function takes lists of dicts.

A "row" is {"truth": class or OUT_OF_SCOPE, "pred": class or None (None = the system abstained), "tags": {...}}.

Conventions (stated in every report):
  * ABSTAINING counts as NOT correct for an in-scope photograph ("accuracy, abstain = wrong"), and as correct for an OUT_OF_SCOPE photograph (the right behaviour is to decline).
    "coverage" and "selective accuracy" (accuracy among answered photographs) are reported next to it so a system cannot hide behind abstaining.
  * Precision / recall / F1 are per class. TP: predicted c and truth c.  FP: predicted c, truth is something else (including OUT_OF_SCOPE).  FN: truth c and the system said anything else or abstained.
    Macro averages are over the classes that occur in the ground truth (support > 0).
  * Confidence intervals: Wilson 95 % for proportions; paired bootstrap (fixed seed) for differences between the two systems on the SAME photographs.
"""

import math
import random

OUT_OF_SCOPE = "OUT_OF_SCOPE"
MIN_N_FOR_CLAIM = 200         # fewer held-out photographs than this and no improvement is ever claimed
MIN_N_PER_STRATUM = 30        # a stratum (e.g. "blurry") with fewer photographs is shown but marked "too few to interpret"


def crop_of(label):
    return None if label in (None, OUT_OF_SCOPE) else str(label).split("___")[0]


def is_healthy(label):
    return bool(label) and label != OUT_OF_SCOPE and str(label).endswith("___healthy")


def correct(row):
    if row["truth"] == OUT_OF_SCOPE:
        return row["pred"] is None
    return row["pred"] == row["truth"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def proportion(k, n):
    return {"k": k, "n": n, "value": (k / n) if n else None, "ci95": wilson(k, n)}


def overall(rows):
    n = len(rows)
    answered = [r for r in rows if r["pred"] is not None]
    k = sum(1 for r in rows if correct(r))
    in_scope = [r for r in rows if r["truth"] != OUT_OF_SCOPE]
    ans_in = [r for r in in_scope if r["pred"] is not None]
    return {"n": n, "accuracy_abstain_is_wrong": proportion(k, n), "coverage": proportion(len(answered), n),
            "selective_accuracy": proportion(sum(1 for r in ans_in if r["pred"] == r["truth"]), len(ans_in)),
            "abstention_rate": proportion(n - len(answered), n),
            "out_of_scope": {"n": n - len(in_scope), "correctly_declined": proportion(sum(1 for r in rows if r["truth"] == OUT_OF_SCOPE and r["pred"] is None), n - len(in_scope))}}


def per_class(rows):
    classes = sorted({r["truth"] for r in rows if r["truth"] != OUT_OF_SCOPE})
    out = {}
    for c in classes:
        tp = sum(1 for r in rows if r["truth"] == c and r["pred"] == c)
        fp = sum(1 for r in rows if r["truth"] != c and r["pred"] == c)
        fn = sum(1 for r in rows if r["truth"] == c and r["pred"] != c)
        p = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = (2 * p * rc / (p + rc)) if p is not None and rc is not None and p + rc > 0 else (0.0 if (p is not None or rc is not None) and tp == 0 else None)
        out[c] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f1}
    return out


def macro(pc):
    def avg(key):
        v = [x[key] for x in pc.values() if x[key] is not None]
        return sum(v) / len(v) if v else None
    tot = sum(x["support"] for x in pc.values())
    f1s = [(x["f1"] if x["f1"] is not None else 0.0, x["support"]) for x in pc.values()]
    return {"precision": avg("precision"), "recall": avg("recall"), "f1": avg("f1"), "weighted_f1": (sum(f * s for f, s in f1s) / tot) if tot else None, "classes": len(pc)}


def confusion(rows):
    """{truth: {predicted or 'ABSTAIN': count}} plus the label order."""
    labels = sorted({r["truth"] for r in rows if r["truth"] != OUT_OF_SCOPE} | {r["pred"] for r in rows if r["pred"] is not None})
    cols = labels + ["ABSTAIN"]
    rowsl = labels + ([OUT_OF_SCOPE] if any(r["truth"] == OUT_OF_SCOPE for r in rows) else [])
    m = {t: {c: 0 for c in cols} for t in rowsl}
    for r in rows:
        t = r["truth"] if r["truth"] in m else None
        if t is None:
            continue
        m[t][r["pred"] if r["pred"] is not None else "ABSTAIN"] += 1
    return {"rows": rowsl, "columns": cols, "matrix": m}


def per_crop(rows):
    out = {}
    for crop in sorted({crop_of(r["truth"]) for r in rows} - {None}):
        sub = [r for r in rows if crop_of(r["truth"]) == crop]
        out[crop] = {"n": len(sub), "class_accuracy": proportion(sum(1 for r in sub if r["pred"] == r["truth"]), len(sub)),
                     "crop_identified": proportion(sum(1 for r in sub if crop_of(r["pred"]) == crop), len(sub)),
                     "abstained": proportion(sum(1 for r in sub if r["pred"] is None), len(sub))}
    return out


def healthy_vs_diseased(rows):
    """Binary view on in-scope photographs the system answered: is 'diseased' detected? (positive class = diseased)."""
    sub = [r for r in rows if r["truth"] != OUT_OF_SCOPE]
    ans = [r for r in sub if r["pred"] is not None]
    tp = sum(1 for r in ans if not is_healthy(r["truth"]) and not is_healthy(r["pred"]))
    fn = sum(1 for r in ans if not is_healthy(r["truth"]) and is_healthy(r["pred"]))
    fp = sum(1 for r in ans if is_healthy(r["truth"]) and not is_healthy(r["pred"]))
    tn = sum(1 for r in ans if is_healthy(r["truth"]) and is_healthy(r["pred"]))
    return {"answered": len(ans), "tp": tp, "fn": fn, "fp": fp, "tn": tn, "sensitivity": proportion(tp, tp + fn), "specificity": proportion(tn, tn + fp),
            "missed_in_abstentions": sum(1 for r in sub if r["pred"] is None and not is_healthy(r["truth"]))}


def stratified(rows, tag):
    """Accuracy (abstain = wrong) and coverage per value of one condition tag (lighting, quality, background, orientation, multi_leaf, stage)."""
    out = {}
    for v in sorted({str(r["tags"].get(tag) or "unknown") for r in rows}):
        sub = [r for r in rows if str(r["tags"].get(tag) or "unknown") == v]
        out[v] = {"n": len(sub), "accuracy": proportion(sum(1 for r in sub if correct(r)), len(sub)), "coverage": proportion(sum(1 for r in sub if r["pred"] is not None), len(sub)),
                  "too_few_to_interpret": len(sub) < MIN_N_PER_STRATUM}
    return out


def agreement(ml_rows, ai_rows):
    """Both systems on the same photographs (rows are aligned by index)."""
    n = len(ml_rows)
    both_ans = [(m, a) for m, a in zip(ml_rows, ai_rows) if m["pred"] is not None and a["pred"] is not None]
    agree = [(m, a) for m, a in both_ans if m["pred"] == a["pred"]]
    dis = [(m, a) for m, a in both_ans if m["pred"] != a["pred"]]
    ok_m, ok_a = [correct(m) for m in ml_rows], [correct(a) for a in ai_rows]
    return {"n": n, "both_answered": len(both_ans), "agree_rate_among_both_answered": proportion(len(agree), len(both_ans)),
            "accuracy_when_they_agree": proportion(sum(1 for m, _ in agree if correct(m)), len(agree)),
            "when_they_disagree": {"n": len(dis), "ml_right": sum(1 for m, a in dis if correct(m)), "ai_right": sum(1 for m, a in dis if correct(a)), "neither_right": sum(1 for m, a in dis if not correct(m) and not correct(a))},
            "all_photographs": {"both_correct": sum(1 for x, y in zip(ok_m, ok_a) if x and y), "only_ml_correct": sum(1 for x, y in zip(ok_m, ok_a) if x and not y),
                                "only_ai_correct": sum(1 for x, y in zip(ok_m, ok_a) if y and not x), "neither_correct": sum(1 for x, y in zip(ok_m, ok_a) if not x and not y)}}


def mcnemar_exact_p(b, c):
    """Two-sided exact binomial p-value for the discordant pairs b (only A right) and c (only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_difference(ml_rows, ai_rows, resamples=2000, seed=20261119):
    """Accuracy(AI) - accuracy(ML) on the same photographs with a paired bootstrap 95 % interval, plus the exact McNemar p-value."""
    n = len(ml_rows)
    d = [(1 if correct(a) else 0) - (1 if correct(m) else 0) for m, a in zip(ml_rows, ai_rows)]
    if n == 0:
        return {"n": 0, "difference": None, "ci95": None, "mcnemar_p": None}
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    b, c = sum(1 for x in d if x == 1), sum(1 for x in d if x == -1)
    return {"n": n, "difference": sum(d) / n, "ci95": [means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]], "ai_only_correct": b, "ml_only_correct": c, "mcnemar_p": mcnemar_exact_p(b, c)}


def claim(diff, n_heldout, all_independent):
    """The ONLY place an improvement may be claimed, and only when every condition holds."""
    if not all_independent:
        return {"improvement_claimed": False, "reason": "not every photograph is an independently labelled, held-out photograph"}
    if n_heldout < MIN_N_FOR_CLAIM:
        return {"improvement_claimed": False, "reason": f"only {n_heldout} held-out photographs (at least {MIN_N_FOR_CLAIM} are needed before any comparison is interpreted)"}
    lo, hi = diff["ci95"]
    if lo > 0:
        return {"improvement_claimed": True, "direction": "AI better than ML", "reason": "the paired 95 % interval of the accuracy difference is entirely above zero"}
    if hi < 0:
        return {"improvement_claimed": False, "direction": "ML better than AI", "reason": "the paired 95 % interval of the accuracy difference is entirely below zero"}
    return {"improvement_claimed": False, "reason": "the paired 95 % interval of the accuracy difference includes zero: no difference can be claimed"}


def evaluate_system(rows, tags=("lighting", "quality", "background", "orientation", "multi_leaf", "stage")):
    pc = per_class(rows)
    return {"overall": overall(rows), "macro": macro(pc), "per_class": pc, "confusion": confusion(rows), "per_crop": per_crop(rows), "healthy_vs_diseased": healthy_vs_diseased(rows),
            "by_condition": {t: stratified(rows, t) for t in tags}}
