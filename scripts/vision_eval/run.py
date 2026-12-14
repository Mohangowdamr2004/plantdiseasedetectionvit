"""
Real-world validation of the ML result and the AI visual assessment against INDEPENDENTLY verified ground truth.

    # 1. see what would happen and what it would cost (no provider call, no ML run):
    .venv-1\\Scripts\\python.exe -m scripts.vision_eval.run --manifest eval\\manifest.csv --out eval\\run1 --ml-live
    # 2. run it for real (bills the provider account in backend/.env; needs --yes):
    .venv-1\\Scripts\\python.exe -m scripts.vision_eval.run --manifest eval\\manifest.csv --out eval\\run1 --ml-live --modes blind context --yes --max-calls 400

  --ml-live          run the served ML pipeline (ViT-B/16 + MobileNetV2 fusion) on each photograph, read-only (heavy: loads the models; one run at a time on this machine)
  --ml-file F.jsonl  or reuse earlier ML results ({"sha256": ..., "ml": {...}} per line)
  --modes            blind   = the AI sees only the photograph (an independent second opinion; the fair measure of the AI's own skill)
                     context = the AI also sees the ML class names (what the product does on the result page)
Nothing is tuned from the results: the script only measures. Ineligible photographs (see manifest.py) are excluded unless --include-ineligible, and then the report says NOT A CLAIM.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from scripts.vision_eval import manifest as MF
from scripts.vision_eval import metrics as M
from scripts.vision_eval import report as R

EST_INPUT_TOKENS, EST_OUTPUT_TOKENS = 2600, 700        # per call: system prompt + one image + the JSON answer (a planning figure; the report states the MEASURED tokens)


def prompt_hash():
    from backend.services.vision_service import SYSTEM_PROMPT
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:10]


def read_jsonl(path):
    out = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["key"]] = d
    return out


def append_jsonl(path, d):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(d) + "\n")


# ------------------------------------------------------------------------------------------------ collecting the two systems' answers
def collect_ml(rows, ml_file=None, ml_live=False, out_dir=None):
    """-> {sha256: ml summary or None}. Live results are written to <out>/ml_predictions.jsonl so they are computed once."""
    found = {}
    for src in [p for p in (ml_file, (Path(out_dir) / "ml_predictions.jsonl") if out_dir else None) if p]:
        if Path(src).is_file():
            for d in (json.loads(l) for l in Path(src).read_text(encoding="utf-8").splitlines() if l.strip()):
                found[d["sha256"]] = d["ml"]
    missing = [r for r in rows if r["sha256"] not in found]
    if missing and ml_live:
        from PIL import Image, ImageOps
        from backend.app import create_app
        from backend.services.vision_service import ml_summary
        analysis = create_app({"TESTING": True})  .extensions["plantify"]["analysis"]
        for r in missing:
            with Image.open(r["path"]) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
            ml = ml_summary(analysis.analyze(img, explain=False, filename=None))
            found[r["sha256"]] = ml
            if out_dir:
                append_jsonl(Path(out_dir) / "ml_predictions.jsonl", {"sha256": r["sha256"], "ml": ml})
    return {r["sha256"]: found.get(r["sha256"]) for r in rows}


def make_ai_fn():
    """The real provider call, built exactly like the product's (same prompt, same image preparation), with the per-user caps lifted because the operator is paying on purpose."""
    from PIL import Image, ImageOps
    from backend.services.llm_service import LLMSettings
    from backend.services.vision_service import VisionService, prepare_image
    env = dict(os.environ, PLANTIFY_VISION_ENABLED="1", PLANTIFY_VISION_DAILY_PER_USER="1000000", PLANTIFY_VISION_DAILY_TOTAL="1000000", PLANTIFY_VISION_REQUESTS_PER_MINUTE="60")
    svc = VisionService.from_env(env, LLMSettings.from_env(os.environ))
    if not svc.enabled:
        raise SystemExit("AI image analysis is not configured: " + (svc.settings.problem or "set PLANTIFY_VISION_MODEL (and the provider key) in backend/.env"))

    def ai_fn(path, ml):
        with Image.open(path) as im:
            jpeg, _, _ = prepare_image(ImageOps.exif_transpose(im).convert("RGB"), svc.settings.max_edge, svc.settings.jpeg_quality)
        return svc.analyse("eval", jpeg, ml=ml)
    return ai_fn, svc


def collect_ai(rows, ml, mode, ai_fn, model, cache_path, max_calls=None):
    """-> {sha256: {"assessment": ..., "usage": ...} or {"error": kind}}, counters. Cached on (photograph, mode, model, prompt)."""
    cache = read_jsonl(cache_path)
    out, calls, hits = {}, 0, 0
    todo = [r for r in rows if f"{r['sha256']}|{mode}|{model}|{prompt_hash()}" not in cache]
    if max_calls is not None and len(todo) > max_calls:
        raise SystemExit(f"{len(todo)} provider calls are needed for mode '{mode}' but --max-calls is {max_calls}: nothing was sent.")
    for r in rows:
        key = f"{r['sha256']}|{mode}|{model}|{prompt_hash()}"
        if key in cache:
            out[r["sha256"]], hits = cache[key]["value"], hits + 1
            continue
        try:
            res = ai_fn(r["path"], ml.get(r["sha256"]) if mode == "context" else None)
            value = {"assessment": res["assessment"], "usage": res["usage"]}
        except Exception as e:  # noqa: BLE001 - one failed photograph must not abort a paid run; it is counted and reported
            value = {"error": getattr(e, "kind", type(e).__name__)}
        calls += 1
        out[r["sha256"]] = value
        append_jsonl(cache_path, {"key": key, "value": value})
    return out, calls, hits


# ------------------------------------------------------------------------------------------------ assembling the report data
def system_rows(rows, pred_fn):
    return [{"truth": r["truth"], "pred": pred_fn(r), "tags": r["tags"], "image": r["image"]} for r in rows]


def assemble(rows, ineligible, problems, ml, ai_by_mode, meta, price_in, price_out):
    systems, titles = {}, {}
    ml_conf = system_rows(rows, lambda r: (ml.get(r["sha256"]) or {}).get("raw_label") if (ml.get(r["sha256"]) or {}).get("available") and (ml.get(r["sha256"]) or {}).get("tier_key") == "CONFIRMED" else None)
    ml_any = system_rows(rows, lambda r: (ml.get(r["sha256"]) or {}).get("raw_label") if (ml.get(r["sha256"]) or {}).get("available") else None)
    systems["ml_confirmed"], titles["ml_confirmed"] = M.evaluate_system(ml_conf), "ML result — answers only when the tier is CONFIRMED"
    systems["ml_any"], titles["ml_any"] = M.evaluate_system(ml_any), "ML result — any class it names (confirmed or not)"
    ai_rows, in_tok, out_tok, errors = {}, 0, 0, {}
    for mode, by in ai_by_mode.items():
        def pred(r, by=by):
            v = by.get(r["sha256"]) or {}
            return (v.get("assessment") or {}).get("closest_plantify_class")
        ai_rows[mode] = system_rows(rows, pred)
        systems[f"ai_{mode}"], titles[f"ai_{mode}"] = M.evaluate_system(ai_rows[mode]), f"AI visual assessment — {mode} mode (answers only when it names a supported class)"
        for v in by.values():
            if "usage" in v:
                in_tok += v["usage"]["input_tokens"]
                out_tok += v["usage"]["output_tokens"]
            elif "error" in v:
                errors[v["error"]] = errors.get(v["error"], 0) + 1
    for mode, rws in ai_rows.items():       # the COMBINED workflow, reported on its own: answer only when the ML lead and the AI name the same class, otherwise abstain (a measurement of "agreement", not a product rule)
        both = [{**m, "pred": m["pred"] if (m["pred"] is not None and m["pred"] == a["pred"]) else None} for m, a in zip(ml_any, rws)]
        systems[f"combined_{mode}"], titles[f"combined_{mode}"] = M.evaluate_system(both), f"Combined workflow — ML lead and AI ({mode}) must name the same class, otherwise abstain"
    agreement, paired = {}, {}
    all_indep = bool(rows) and all(r["eligible"] for r in rows)
    for mode, rws in ai_rows.items():
        for mlname, mlrows in (("ml_confirmed", ml_conf), ("ml_any", ml_any)):
            agreement[f"{mlname} vs ai_{mode}"] = M.agreement(mlrows, rws)
            d = M.paired_difference(mlrows, rws)
            paired[f"ai_{mode} − {mlname}"] = {"difference": d, "claim": M.claim(d, len(rows), all_indep)}
    claim_grade = all_indep and len(rows) >= M.MIN_N_FOR_CLAIM
    reason = "" if claim_grade else ("Only independent, held-out photographs may support a claim" if not all_indep else f"Only {len(rows)} photographs (fewer than {M.MIN_N_FOR_CLAIM}); treat every figure as a pilot, not as an estimate of real-world accuracy.")
    meta = dict(meta, n_eligible=sum(1 for r in rows if r["eligible"]), n_rows=len(rows) + len(ineligible), claim_grade=claim_grade, claim_grade_reason=reason, input_tokens=in_tok, output_tokens=out_tok,
                estimated_cost_usd=(in_tok * price_in + out_tok * price_out) / 1e6, ai_errors=errors)
    return {"meta": meta, "problems": problems, "ineligible": [{"image": r["image"], "why_not": r["why_not"]} for r in ineligible], "systems": systems, "titles": titles, "agreement": agreement, "paired": paired}


# ------------------------------------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ml-live", action="store_true")
    ap.add_argument("--ml-file")
    ap.add_argument("--modes", nargs="+", default=["blind"], choices=["blind", "context"])
    ap.add_argument("--yes", action="store_true", help="actually call the provider (bills the configured account)")
    ap.add_argument("--max-calls", type=int, default=200)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--include-ineligible", action="store_true")
    a = ap.parse_args(argv)
    rows_all, problems = MF.load(a.manifest)
    elig = [r for r in rows_all if r["eligible"]]
    inel = [r for r in rows_all if not r["eligible"]]
    rows = rows_all if a.include_ineligible else elig
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from backend.services.vision_service import VisionSettings
    from backend.services.llm_service import LLMSettings
    vs = VisionSettings.from_env(dict(os.environ, PLANTIFY_VISION_ENABLED="1"), LLMSettings.from_env(os.environ))
    n_calls = len(rows) * len(a.modes)
    est = (n_calls * EST_INPUT_TOKENS * vs.price_in_per_m + n_calls * EST_OUTPUT_TOKENS * vs.price_out_per_m) / 1e6
    print(f"{len(rows_all)} photographs in the manifest: {len(elig)} eligible, {len(inel)} ineligible, {len(problems)} problems. Evaluating {len(rows)}.")
    print(f"AI calls needed: {n_calls} (modes {a.modes}); planning estimate ${est:.2f} at ${vs.price_in_per_m}/M input and ${vs.price_out_per_m}/M output tokens, assuming ~{EST_INPUT_TOKENS} in / {EST_OUTPUT_TOKENS} out tokens per call.")
    if not a.yes:
        print("Dry run: nothing was sent and no model was run. Add --yes to run for real.")
        for p in problems[:20]:
            print("  problem:", p)
        return 0
    if not rows:
        print("Nothing to evaluate.")
        return 1
    ml = collect_ml(rows, a.ml_file, a.ml_live, out)
    if not any(ml.values()):
        print("No ML results available: give --ml-live or --ml-file.")
        return 1
    ai_fn, svc = make_ai_fn()
    ai_by_mode, calls, hits = {}, 0, 0
    for mode in a.modes:
        by, c, h = collect_ai(rows, ml, mode, ai_fn, svc.settings.model, out / "ai_cache.jsonl", a.max_calls)
        ai_by_mode[mode], calls, hits = by, calls + c, hits + h
    meta = {"manifest": str(a.manifest), "finished": R.stamp(), "ai_model": svc.settings.model, "modes": a.modes, "calls_made": calls, "cache_hits": hits}
    res = assemble(rows, [] if a.include_ineligible else inel, problems, ml, ai_by_mode, meta, vs.price_in_per_m, vs.price_out_per_m)
    if a.include_ineligible:
        res["meta"]["claim_grade"], res["meta"]["claim_grade_reason"] = False, "Ineligible photographs were included on request: nothing here can be a claim."
    print("report:", R.write(res, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
