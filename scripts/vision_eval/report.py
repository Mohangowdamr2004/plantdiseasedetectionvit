"""Markdown + JSON report of one evaluation run."""

import json
from datetime import datetime

from scripts.vision_eval import metrics as M


def pc(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %"


def prop(p):
    if not p or p["value"] is None:
        return "—"
    lo, hi = p["ci95"]
    return f"{100 * p['value']:.1f} % ({p['k']}/{p['n']}; 95 % CI {100 * lo:.1f}–{100 * hi:.1f})"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def system_section(title, ev):
    o, m = ev["overall"], ev["macro"]
    s = [f"### {title}", "",
         table(["Measure", "Value"], [["Photographs", o["n"]], ["Accuracy (abstaining counts as wrong)", prop(o["accuracy_abstain_is_wrong"])], ["Coverage (answered)", prop(o["coverage"])],
                                       ["Accuracy among answered", prop(o["selective_accuracy"])], ["Abstention / uncertain rate", prop(o["abstention_rate"])],
                                       ["Out-of-scope photographs correctly declined", prop(o["out_of_scope"]["correctly_declined"])],
                                       ["Macro precision / recall / F1", f"{pc(m['precision'])} / {pc(m['recall'])} / {pc(m['f1'])} over {m['classes']} classes"], ["Weighted F1", pc(m["weighted_f1"])]]), ""]
    hv = ev["healthy_vs_diseased"]
    s += ["Healthy vs diseased (answered photographs only): sensitivity " + prop(hv["sensitivity"]) + "; specificity " + prop(hv["specificity"]) + f"; diseased photographs the system declined to judge: {hv['missed_in_abstentions']}.", ""]
    s += ["**Per disease / class**", "", table(["Class", "Support", "Precision", "Recall", "F1", "TP", "FP", "FN"],
                                              [[c, v["support"], pc(v["precision"]), pc(v["recall"]), pc(v["f1"]), v["tp"], v["fp"], v["fn"]] for c, v in ev["per_class"].items()]), ""]
    s += ["**Per crop**", "", table(["Crop", "n", "Exact class correct", "Crop identified", "Abstained"],
                                   [[c, v["n"], prop(v["class_accuracy"]), prop(v["crop_identified"]), prop(v["abstained"])] for c, v in ev["per_crop"].items()]), ""]
    for tag, strata in ev["by_condition"].items():
        if len(strata) == 1 and "unknown" in strata:
            continue
        s += [f"**By {tag}**", "", table([tag, "n", "Accuracy (abstain = wrong)", "Coverage", "Note"],
                                         [[v_, d["n"], prop(d["accuracy"]), prop(d["coverage"]), "too few photographs to interpret" if d["too_few_to_interpret"] else ""] for v_, d in strata.items()]), ""]
    cf = ev["confusion"]
    s += ["**Confusion matrix** (rows = verified truth, columns = system answer; full matrix in the JSON file)", ""]
    if len(cf["columns"]) <= 14:
        s += [table(["truth \\ predicted"] + cf["columns"], [[t] + [cf["matrix"][t][c] for c in cf["columns"]] for t in cf["rows"]]), ""]
    else:
        wrong = sorted(((cf["matrix"][t][c], t, c) for t in cf["rows"] for c in cf["columns"] if c != t and cf["matrix"][t][c]), reverse=True)[:12]
        s += [f"{len(cf['rows'])} x {len(cf['columns'])} matrix; the 12 most frequent errors:", "", table(["Count", "Truth", "Answer"], [list(w) for w in wrong]), ""]
    return "\n".join(s)


def render(res):
    meta = res["meta"]
    lines = [f"# Real-world validation report — {meta['finished']}", ""]
    if not meta["claim_grade"]:
        lines += ["> **NOT A CLAIM.** " + meta["claim_grade_reason"], ""]
    lines += ["## What was measured", "", f"- Manifest: `{meta['manifest']}` — {meta['n_rows']} photographs, {meta['n_eligible']} eligible (independent label, held-out, never used in development).",
              f"- AI model: `{meta['ai_model']}`, mode(s): {', '.join(meta['modes'])}. ML: the served ViT-B/16 + MobileNetV2 fusion (read-only; the ML files were not modified).",
              f"- Ground truth: only labels verified by an independent source (`label_source`), never a model's output.",
              f"- Provider calls made: {meta['calls_made']} (cache hits: {meta['cache_hits']}). Tokens measured: {meta['input_tokens']} in / {meta['output_tokens']} out; estimated cost at the configured prices: **${meta['estimated_cost_usd']:.4f}**.", ""]
    if res["problems"]:
        lines += ["Problems found in the manifest:", ""] + [f"- {p}" for p in res["problems"]] + [""]
    if res["ineligible"]:
        lines += [f"{len(res['ineligible'])} photographs were INELIGIBLE and excluded from every figure below:", ""] + [f"- `{i['image']}`: {'; '.join(i['why_not'])}" for i in res["ineligible"][:40]] + [""]
    lines += ["## Results", "", "Conventions: abstaining counts as wrong for an in-scope photograph and as right for an out-of-scope one; coverage and accuracy-among-answered are shown next to it. Intervals are Wilson 95 %.", ""]
    for key, title in res["titles"].items():
        lines += [system_section(title, res["systems"][key])]
    if res.get("agreement"):
        for k, a in res["agreement"].items():
            w = a["when_they_disagree"]
            lines += [f"## Agreement: {k}", "", f"- Both answered on {a['both_answered']} of {a['n']} photographs; they named the same class on {prop(a['agree_rate_among_both_answered'])}.",
                      f"- Accuracy when they agree: {prop(a['accuracy_when_they_agree'])}. When they disagree ({w['n']}): ML right {w['ml_right']}, AI right {w['ai_right']}, neither {w['neither_right']}.",
                      f"- All photographs: both correct {a['all_photographs']['both_correct']}, only ML {a['all_photographs']['only_ml_correct']}, only AI {a['all_photographs']['only_ai_correct']}, neither {a['all_photographs']['neither_correct']}.", ""]
    if res.get("paired"):
        lines += ["## Is the AI better than the ML? (paired, same photographs)", ""]
        for k, p in res["paired"].items():
            cl = p["claim"]
            d = p["difference"]
            lines += [f"- **{k}**: accuracy difference (AI − ML) " + ("—" if d["difference"] is None else f"{100 * d['difference']:+.1f} points (paired bootstrap 95 % CI {100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f}; exact McNemar p = {d['mcnemar_p']:.3g}; AI-only correct {d['ai_only_correct']}, ML-only correct {d['ml_only_correct']})")
                      + f". **Improvement claimed: {'YES' if cl['improvement_claimed'] else 'NO'}** — {cl['reason']}."]
        lines += [""]
    lines += ["## Limits of this report", "", "- A measured accuracy describes THIS held-out set only. It is an estimate for other photographs only to the extent that the set resembles them (crops, regions, cameras, seasons).",
              "- The AI result depends on the provider's model version; re-run the evaluation when it changes.", "- No figure here was used to change the ML pipeline, its thresholds or the AI prompt after seeing the results.", ""]
    return "\n".join(lines)


def write(res, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(render(res), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return out_dir / "report.md"


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


assert M  # (imported for its constants by callers)
