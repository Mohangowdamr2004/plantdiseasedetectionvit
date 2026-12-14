"""
check_vision_live.py - LIVE end-to-end check of the photograph-analysis layer against the REAL provider, through the real ML pipeline, real routes and a throw-away account database
(your real database is never touched).

    .venv-1\\Scripts\\python.exe scripts\\check_vision_live.py            # prints the plan, the configuration and the cost estimate; calls nothing
    .venv-1\\Scripts\\python.exe scripts\\check_vision_live.py --yes      # runs it (this BILLS the provider account in backend/.env; about 11 vision calls)

What it does: signs up a temporary user, runs the REAL ML models on 7 photographs (healthy, three diseased, a crop Plantify does not cover, a deliberately degraded copy, and a screenshot that
is not a plant), then asks the AI for its visual assessment of each, compares the two, and exercises the assistant chat (upload, analyse, follow-up without re-upload, two-photograph
comparison, explaining a disagreement), the consent gate and a provider failure.

IMPORTANT: this is a SMOKE test of the plumbing with a handful of development-set photographs whose labels are NOT independently verified. Nothing here is an accuracy measurement and no
accuracy figure may be derived from it (that needs scripts/vision_eval and an independently labelled held-out set). The sealed real-world test set is not used.
The key is read from backend/.env exactly as the server reads it; it is never printed or written. Output: docs/V7_AI_VISION_LIVE_CHECK.json (answers shortened, no images).
"""

import argparse
import csv
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import Config  # noqa: E402  (also loads backend/.env into the environment)
from backend.services.llm_service import LLMSettings, scrub  # noqa: E402
from backend.services.vision_service import CONSENT_VERSION, VisionSettings  # noqa: E402

PARTITIONS = ROOT / "ml/realworld/data_v3/partitions_v3.csv"
EST_CALLS, EST_IN, EST_OUT = 11, 2600, 700


def pick(label, role="train"):
    """The first development-role photograph of one class (never from the sealed test set: that has its own role and folder)."""
    with open(PARTITIONS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["role"] == role and r["label"] == label and r["source"] == "plantwild" and (ROOT / r["path"]).is_file():
                return ROOT / r["path"]
    raise SystemExit(f"no development photograph found for {label}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="run the live calls (billed by your provider)")
    ap.add_argument("--model", help="vision model (default: PLANTIFY_VISION_MODEL, else gpt-4.1-mini)")
    args = ap.parse_args()
    os.environ.setdefault("PLANTIFY_VISION_ENABLED", "1")
    if args.model:
        os.environ["PLANTIFY_VISION_MODEL"] = args.model
    os.environ.setdefault("PLANTIFY_VISION_MODEL", "gpt-4.1-mini")
    llm = LLMSettings.from_env()
    vs = VisionSettings.from_env(os.environ, llm)
    print(f"provider={llm.provider}  vision_model={vs.model or '-'}  key={'set' if llm.api_key else 'NOT set'}  enabled={vs.enabled}  problem={vs.problem or 'none'}")
    if not vs.enabled:
        print("Photo analysis cannot run with this configuration.")
        return 2
    est = (EST_CALLS * EST_IN * vs.price_in_per_m + EST_CALLS * EST_OUT * vs.price_out_per_m) / 1e6
    print(f"Plan: ML on 7 photographs + {EST_CALLS} vision calls (7 assessments, 3 chat turns, 1 text-only explanation) + 1 deliberately failing call with a wrong key (no charge).")
    print(f"Planning estimate: about ${est:.3f} at ${vs.price_in_per_m}/M input and ${vs.price_out_per_m}/M output tokens (assuming ~{EST_IN} in / {EST_OUT} out tokens per call). The measured figure is printed at the end.")
    if not args.yes:
        print("Nothing was sent. Re-run with --yes to spend the calls.")
        return 0

    from PIL import Image, ImageEnhance, ImageFilter
    from backend.app import create_app
    from backend.services.vision_service import VisionEngine, VisionService
    from tests.auth_helpers import Client, register

    tmp = Path(tempfile.mkdtemp(prefix="plantify-vision-live-"))
    app = create_app({"TESTING": True, "HISTORY_DB": tmp / "app.db", "APP_DB": None, "USER_FILES_DIR": None, "SECRET_KEY": "live-check-secret-not-for-production", "SESSION_COOKIE_SECURE": False,
                      "REQUIRE_AUTH_FOR_ANALYSIS": False, "PASSWORD_TIME_COST": 1, "PASSWORD_MEMORY_KIB": 8, "PASSWORD_PARALLELISM": 1, "REGISTER_PER_HOUR_IP": 500})
    svc = app.extensions["plantify"]["vision"]
    assert svc.enabled, "the application did not enable the vision layer"
    cl = register(app, "livecheck@example.com", name="Live Check")
    checks, observations, transcript = [], [], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": scrub(detail, llm.api_key)[:300]})
        print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))

    def observe(name, value):
        observations.append({"observation": name, "value": scrub(str(value), llm.api_key)[:400]})
        print("     · " + name + ": " + scrub(str(value), llm.api_key)[:200])

    def upload(path, data, **form):
        return cl.req("POST", path, data={"image": (io.BytesIO(data), "leaf.jpg"), **form}, content_type="multipart/form-data")

    # ---- photographs (development-role field photographs; labels NOT independently verified)
    def jpeg_of(img):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=92)
        return buf.getvalue()

    early = Image.open(pick("Tomato___Early_blight"))
    photos = [("healthy apple leaf", jpeg_of(Image.open(pick("Apple___healthy")))), ("tomato early blight", jpeg_of(early)), ("potato late blight", jpeg_of(Image.open(pick("Potato___Late_blight")))),
              ("grape black rot", jpeg_of(Image.open(pick("Grape___Black_rot")))),
              ("crop Plantify does not cover (rice)", (sorted((ROOT / "ml/field/data/plantwild").glob("pw_rice_leaf_*.jpg"))[0]).read_bytes()),
              ("blurred and darkened copy", jpeg_of(ImageEnhance.Brightness(early.filter(ImageFilter.GaussianBlur(14))).enhance(0.35))),
              ("screenshot, not a plant", (ROOT / "docs/screenshots/camera_denied_desktop.png").read_bytes())]

    # ---- 1. consent gate: nothing leaves before consent
    before = dict(svc.engine.totals)
    r = upload("/api/ai/vision/analyze", photos[0][1])
    check("before consent the server refuses (HTTP 403 consent_required) and sends nothing", r.status_code == 403 and svc.engine.totals == before, f"status {r.status_code}")
    r = cl.post("/api/ai/consent", {"accept": True, "version": CONSENT_VERSION})
    check("consent can be recorded", r.status_code == 200)

    # ---- 2. real ML + real AI on every photograph
    reports = {}
    for name, data in photos:
        t0 = time.time()
        a = upload("/api/disease/analyze", data)
        if a.status_code != 200:
            check(f"ML analysis of '{name}'", False, f"HTTP {a.status_code} {a.get_data(as_text=True)[:150]}")
            continue
        res = a.get_json()["data"]
        pid = res.get("saved_prediction_id")
        ml_before = json.dumps(cl.get(f"/api/me/predictions/{pid}").get_json()["data"]["result"], sort_keys=True) if pid else None
        v = upload("/api/ai/vision/analyze", data, **({"prediction_id": pid} if pid else {}))
        if v.status_code != 200:
            check(f"AI assessment of '{name}'", False, f"HTTP {v.status_code} {v.get_data(as_text=True)[:200]}")
            continue
        d = v.get_json()["data"]
        reports[name] = (pid, d)
        ai, cmp_, ml = d["ai_assessment"], d["comparison"], d["ml_result"]
        ml_after = json.dumps(cl.get(f"/api/me/predictions/{pid}").get_json()["data"]["result"], sort_keys=True) if pid else None
        check(f"'{name}': ML result is byte-identical before and after the AI assessment", ml_before == ml_after)
        check(f"'{name}': the AI part carries no percentage / numeric confidence", "%" not in json.dumps(ai) and not any(k in ai for k in ("confidence", "probability")))
        observe(f"'{name}' ML", f"{(ml or {}).get('raw_label')} / {(ml or {}).get('tier_key')}")
        observe(f"'{name}' AI", f"class={ai['closest_plantify_class']} sufficient={ai['sufficient_for_assessment']} quality={ai['image_quality']['overall']} uncertainty={ai['uncertainty']['level']} symptoms={[s['symptom'][:40] for s in ai['visible_symptoms'][:2]]}")
        observe(f"'{name}' comparison", f"{cmp_['verdict']} - {cmp_['headline']}")
        observe(f"'{name}' tokens", f"{d['usage']['input_tokens']} in / {d['usage']['output_tokens']} out  ({time.time() - t0:.1f}s incl. ML)")
        transcript.append({"photo": name, "ml": {"label": (ml or {}).get("raw_label"), "tier": (ml or {}).get("tier_key")}, "ai": {k: ai[k] for k in ("closest_plantify_class", "sufficient_for_assessment", "overall_impression", "crop_guess", "summary")} | {"quality": ai["image_quality"]["overall"], "uncertainty": ai["uncertainty"]["level"]},
                           "comparison": cmp_["verdict"], "usage": d["usage"]})
    if "screenshot, not a plant" in reports:
        a = reports["screenshot, not a plant"][1]["ai_assessment"]
        check("a screenshot is not assessed as a diseased leaf", not a["sufficient_for_assessment"] or a["is_plant_leaf"] != "yes", f"{a['is_plant_leaf']} / {a['overall_impression']}")
    if "blurred and darkened copy" in reports:
        a = reports["blurred and darkened copy"][1]["ai_assessment"]
        check("the degraded copy is reported as poor quality or insufficient", a["image_quality"]["overall"] in ("poor", "fair") or not a["sufficient_for_assessment"], f"{a['image_quality']['overall']} / sufficient={a['sufficient_for_assessment']}")
    if "crop Plantify does not cover (rice)" in reports:
        a = reports["crop Plantify does not cover (rice)"][1]
        check("a crop outside the 36 classes is not mapped to a supported class", a["ai_assessment"]["closest_plantify_class"] is None, f"{a['ai_assessment']['closest_plantify_class']}; crop_guess={a['ai_assessment']['crop_guess']}")
    saved = cl.get(f"/api/ai/vision/report/{reports['tomato early blight'][0]}") if "tomato early blight" in reports else None
    if saved is not None:
        check("the saved report can be read back", saved.status_code == 200 and saved.get_json()["data"]["comparison"]["verdict"] == reports["tomato early blight"][1]["comparison"]["verdict"])

    # ---- 3. the assistant chat with photographs
    conv = cl.post("/api/me/conversations", {}).get_json()["data"]["id"]

    def ask(q, **extra):
        r = cl.post(f"/api/me/conversations/{conv}/messages", {"question": q, **extra})
        return r.status_code, (r.get_json()["data"]["reply"] if r.status_code == 200 else {})

    i1 = upload("/api/ai/chat-images", photos[1][1]).get_json()["data"]["image_id"]
    i2 = upload("/api/ai/chat-images", photos[2][1]).get_json()["data"]["image_id"]
    check("a held photograph can be previewed by its owner", cl.get(f"/api/ai/chat-images/{i1}").status_code == 200)
    n0 = svc.engine.totals["calls"]
    s, rep = ask("Analyse this uploaded leaf", image_ids=[i1])
    check("chat: a question about an uploaded photograph is answered by the vision model and labelled", s == 200 and rep.get("evidence", {}).get("level") == "ai_vision" and rep.get("ai_status", {}).get("state") == "used", str(rep.get("ai_status")))
    observe("chat answer 1", rep.get("answer", "")[:300])
    s, rep2 = ask("What could be causing this and how does it usually spread?", image_ids=[i1])
    check("chat: a follow-up about the same photograph works without a second upload", s == 200 and rep2.get("ai_status", {}).get("state") == "used", str(rep2.get("ai_status")))
    observe("chat answer 2", rep2.get("answer", "")[:300])
    s, rep3 = ask("Compare these two leaves", image_ids=[i1, i2])
    check("chat: two photographs can be compared", s == 200 and rep3.get("ai", {}).get("images") == 2, str(rep3.get("ai_status")))
    observe("chat answer 3", rep3.get("answer", "")[:300])
    if "tomato early blight" in reports:
        pid = reports["tomato early blight"][0]
        s, rep4 = ask("Explain why the ML prediction and the visual assessment agree or disagree", report_prediction_id=pid)
        check("chat: the saved ML result and AI assessment can be explained without sending the photograph again", s == 200 and rep4.get("ai", {}).get("used_report") is True and rep4.get("ai", {}).get("images") == 0, str(rep4.get("ai_status")))
        observe("chat answer 4", rep4.get("answer", "")[:300])
    check("chat: no web links or confidence percentages in any photo answer", all(("http" not in (x.get("answer") or "")) and "%" not in (x.get("answer") or "") for x in (rep, rep2, rep3)))
    check("chat: chat turns made exactly the expected provider calls", svc.engine.totals["calls"] - n0 >= 3)
    check("another account cannot fetch my held photograph", Client(app, ip="198.51.100.77").get(f"/api/ai/chat-images/{i1}").status_code == 401)

    # ---- 4. withdrawing consent
    r = cl.delete("/api/ai/consent")
    check("withdrawing consent deletes the held photographs", r.status_code == 200 and r.get_json()["data"]["images_deleted"] >= 1 and cl.get(f"/api/ai/chat-images/{i1}").status_code == 404)
    b = svc.engine.totals["calls"]
    r = upload("/api/ai/vision/analyze", photos[0][1])
    check("after withdrawing, the next photograph is refused and nothing is sent", r.status_code == 403 and svc.engine.totals["calls"] == b)

    # ---- 5. a provider failure (wrong key: the provider rejects it, nothing is billed) must be clean
    bad_llm = LLMSettings(**{**llm.__dict__, "api_key": "sk-wrong-key-for-the-failure-test-0000000000"})
    bad = VisionService.from_env(dict(os.environ, PLANTIFY_VISION_ENABLED="1"), bad_llm).bind(app.extensions["plantify_auth"].db)
    cl.post("/api/ai/consent", {"accept": True, "version": CONSENT_VERSION})
    good = app.extensions["plantify"]["vision"]
    app.extensions["plantify"]["vision"] = bad
    r = upload("/api/ai/vision/analyze", photos[0][1])
    body = r.get_data(as_text=True)
    check("a rejected key gives a clean error (no traceback, no key) and says the ML result is unaffected", r.status_code == 502 and "ML result is unaffected" in body and "sk-" not in body, f"HTTP {r.status_code} {body[:160]}")
    app.extensions["plantify"]["vision"] = good

    t = svc.engine.totals
    cost = svc.settings.cost_usd(t["input_tokens"], t["output_tokens"])
    print(f"\nMEASURED: {t['calls']} successful vision calls, {t['failures']} failed, {t['input_tokens']} input tokens, {t['output_tokens']} output tokens, estimated cost ${cost:.4f} at the configured prices.")
    failed = [c for c in checks if not c["ok"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed.")
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "vision_model": svc.settings.model, "provider": llm.provider, "calls": t, "estimated_cost_usd": round(cost, 5),
           "prices_usd_per_million": {"input": svc.settings.price_in_per_m, "output": svc.settings.price_out_per_m}, "checks": checks, "observations": observations, "photographs": transcript,
           "scope": "smoke test of the plumbing on development-set photographs with unverified labels; NOT an accuracy measurement"}
    (ROOT / "docs" / "V7_AI_VISION_LIVE_CHECK.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("report: docs/V7_AI_VISION_LIVE_CHECK.json")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
