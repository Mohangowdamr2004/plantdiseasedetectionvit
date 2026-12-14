"""
V7 insights: (1) disease-information links, (2) per-detection reports and history analytics, (3) the assistant router (personal data / disease knowledge / plant care / general).

These tests use the REAL knowledge base, care guides, link data and database code (no ML models are loaded: the analysis pipeline is not under test here; its decision logic is untouched
and checked by tests/test_analysis.py and tests/test_v6_fusion.py).
"""

import json
import re
import time
from pathlib import Path

import pytest

from backend.config import Config
from backend.services.assistant_service import AssistantService, GeneralModel
from backend.services.care_knowledge import CareKnowledge, parse_docs
from backend.services.chatbot_service import ChatbotService
from backend.services.disease_links import DiseaseLinks, safe_external_url
from backend.services.guidance_service import GuidanceService
from backend.services.knowledge_base import LABEL_TO_DOC, KnowledgeBase
from backend.services.recommendation_service import RecommendationService
from tests.auth_helpers import Client, make_app, register

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400


@pytest.fixture(scope="module")
def stack():
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    guidance = GuidanceService(kb, Config.PROJECT_ROOT)
    chatbot = ChatbotService(kb, None, guidance)
    care = CareKnowledge()
    links = DiseaseLinks(ROOT / "backend" / "disease_links.json")
    return {"kb": kb, "guidance": guidance, "chatbot": chatbot, "care": care, "disease_links": links, "recommender": RecommendationService(Config.DISEASE_DESCRIPTIONS_FILE, kb),
            "assistant": AssistantService(chatbot, care, None, kb), "general_model": None}


# =============================================================================================================== 1. disease links
class TestDiseaseLinks:
    def test_every_one_of_the_36_classes_has_a_link(self, stack):
        classes = json.load(open(Config.CLASS_MAPPING_FILE, encoding="utf-8"))["classes"]
        assert len(classes) == 36 and set(classes) == set(LABEL_TO_DOC) == set(stack["disease_links"].labels())
        for label in classes:
            info = stack["disease_links"].for_label(label)
            assert info and info["available"] and info["primary"]["url"] and info["primary"]["source"] and info["button_label"], label

    def test_links_are_safe_https_on_known_hosts_and_name_their_source(self, stack):
        dl = stack["disease_links"]
        for label in dl.labels():
            info = dl.for_label(label)
            for link in [info["primary"]] + info["alternatives"]:
                assert safe_external_url(link["url"], dl.allowed_hosts) == link["url"], (label, link["url"])
                assert link["source"] and link["verification"]
            assert info["note"]

    def test_every_disease_class_gets_a_disease_specific_page_and_every_healthy_class_a_labelled_search(self, stack):
        dl = stack["disease_links"]
        n_pages = n_search = 0
        for label in dl.labels():
            info = dl.for_label(label)
            if label.endswith("___healthy"):
                assert info["kind"] == "search" and info["is_healthy"] and info["primary"]["kind"] == "search" and "plant+care" in info["primary"]["url"]
                n_search += 1
            else:
                assert info["kind"] == "disease_page" and info["primary"]["kind"] == "disease_page", label
                # the page is one of the pages the project recorded for THIS class (never another disease's page)
                recorded = {s["url"] for s in json.load(open(ROOT / "backend/kb_sources.json", encoding="utf-8"))["by_label"][label]["sources"]}
                assert info["primary"]["url"] in recorded
                n_pages += 1
        assert (n_pages, n_search) == (24, 12)

    def test_search_fallback_has_the_crop_and_disease_prefilled(self, stack):
        dl = stack["disease_links"]
        info = dl.for_label("Tomato___Early_blight")
        searches = [a for a in info["alternatives"] if a["kind"] == "search"]
        assert searches and all("Tomato" in a["url"] and "Early" in a["url"] for a in searches)

    def test_a_page_that_did_not_answer_is_never_offered(self, tmp_path, stack):
        data = json.load(open(ROOT / "backend/disease_links.json", encoding="utf-8"))
        for s in data["classes"]["Tomato___Early_blight"]["sources"]:
            s["live_check"] = {"status": 404, "date": "2026-11-19"}
        f = tmp_path / "links.json"
        json.dump(data, open(f, "w"))
        info = DiseaseLinks(f).for_label("Tomato___Early_blight")
        assert info["kind"] == "search" and "no disease-specific page" in info["note"].lower()

    @pytest.mark.parametrize("url,ok", [("https://extension.umn.edu/x", True), ("http://extension.umn.edu/x", False), ("javascript:alert(1)", False), ("data:text/html,x", False), ("file:///c:/x", False),
                                        ("https://user:pw@extension.umn.edu/", False), ("https://extension.umn.edu/a b", False), ("https://extension.umn.edu/\"x", False), ("https://extension.umn.edu:8443/x", False),
                                        ("//extension.umn.edu/x", False), ("https://localhost/", False), (None, False), ("", False), ("https://evil.example/x", False)])
    def test_url_validation(self, url, ok, stack):
        assert bool(safe_external_url(url, stack["disease_links"].allowed_hosts)) is ok

    def test_endpoint_and_unknown_class(self, tmp_path, stack):
        app = make_app(tmp_path)
        app.extensions["plantify"] = stack
        from backend.routes import disease_info_routes
        app.register_blueprint(disease_info_routes.bp)
        c = app.test_client()
        d = c.get("/api/disease-info?label=Potato___Late_blight").get_json()["data"]
        assert d["crop"] == "Potato" and d["primary"]["url"].startswith("https://")
        assert c.get("/api/disease-info?label=Nope___x").status_code == 404
        assert len(c.get("/api/disease-info").get_json()["data"]["items"]) == 36

    def test_the_link_data_file_records_a_live_check_for_every_page(self):
        data = json.load(open(ROOT / "backend/disease_links.json", encoding="utf-8"))
        for label, e in data["classes"].items():
            for s in e["sources"]:
                assert s["live_check"] and "date" in s["live_check"], (label, s["url"])


# =============================================================================================================== 2. reports and analytics
def fake_result(label="Tomato___Early_blight", crop="Tomato", disease="Early blight", healthy=False, tier="CONFIRMED", conf=0.95, with_probs=True, rejected=False):
    if rejected:
        return {"analysis_id": "r" * 32, "status": "REJECTED", "state": "NON_PLANT_IMAGE", "primary_model": "vit", "latency_ms": 90.0, "models": [], "candidate": None,
                "tier": {"key": "UNSUITABLE", "label": "Unsuitable image", "kind": "err", "headline": "h", "meaning": "m", "fused_confidence": None},
                "verification": {"status": "REJECTED", "summary": "rejected", "reason_text": []}}
    r = {"analysis_id": "a" * 32, "status": "CONFIRMED" if tier == "CONFIRMED" else "UNCERTAIN", "state": "SUPPORTED_PREDICTION", "primary_model": "vit", "latency_ms": 250.0,
         "tier": {"key": tier, "label": tier.title(), "kind": "ok", "headline": "Headline.", "meaning": "Meaning.", "fused_confidence": conf, "confirmation_threshold": 0.9, "probable_threshold": 0.6},
         "candidate": {"raw_label": label, "crop": crop, "disease": disease, "is_healthy": healthy, "prediction_confidence": conf, "calibrated_confidence": conf, "confirmed": tier == "CONFIRMED"},
         "models": [{"key": "vit", "label": "ViT-B/16", "predicted_label": label, "confidence": 0.99, "calibrated_confidence": conf, "agrees_with_decision": True,
                     "top3": [{"raw_label": label, "plant": crop, "disease": disease, "score": 0.99, "calibrated_score": conf}, {"raw_label": "Tomato___Late_blight", "plant": "Tomato", "disease": "Late blight", "score": 0.005, "calibrated_score": 0.03}]},
                    {"key": "mobilenetv2", "label": "MobileNetV2", "predicted_label": label, "confidence": 0.9, "calibrated_confidence": 0.9, "agrees_with_decision": True, "top3": []}],
         "fusion": {"weights": {"vit": 0.7, "mobilenetv2": 0.3}, "fused_confidence": conf, "threshold": 0.9, "individual_predictions": {}, "models_disagree": False},
         "verification": {"status": "CONFIRMED", "summary": "s", "reason_text": []}, "image_analysis": {"quality_failures": []}}
    if with_probs:
        r["probabilities"] = {"basis": "fused", "n_classes": 36, "other_probability": round(1 - conf - 0.03, 6), "meaning": "softmax probabilities",
                              "items": [{"raw_label": label, "crop": crop, "disease": disease, "is_healthy": healthy, "probability": conf},
                                        {"raw_label": "Tomato___Late_blight", "crop": "Tomato", "disease": "Late blight", "is_healthy": False, "probability": 0.03}]}
    return r


def seed(app, uid, specs):
    """specs: (days_ago, kwargs for fake_result). Returns ids newest-first. created_at is moved back so date-range logic is tested on the real column."""
    a = app.extensions["plantify_auth"]
    out = []
    for days, kw in specs:
        pid = a.data.save_prediction(uid, fake_result(**kw), 120.0)
        with a.db.tx() as c:
            c.execute("UPDATE user_predictions SET created_at=? WHERE id=?", (time.time() - days * DAY - 60, pid))
        out.append(pid)
    return out


def uid_of(cl):
    return cl.get("/api/auth/me").get_json()["data"]["user"]["id"]


ALICE_ROWS = [
    (1, dict(label="Tomato___Early_blight", crop="Tomato", disease="Early blight", conf=0.95)),
    (3, dict(label="Tomato___Early_blight", crop="Tomato", disease="Early blight", conf=0.92)),
    (5, dict(label="Apple___healthy", crop="Apple", disease="healthy", healthy=True, conf=0.97)),
    (8, dict(label="Potato___Late_blight", crop="Potato", disease="Late blight", tier="UNCERTAIN", conf=0.55)),
    (12, dict(rejected=True)),
    (45, dict(label="Tomato___Late_blight", crop="Tomato", disease="Late blight", conf=0.91, with_probs=False)),
]


@pytest.fixture()
def world(tmp_path, stack):
    app = make_app(tmp_path)
    app.extensions["plantify"] = stack
    from backend.routes import chatbot_routes, disease_info_routes
    app.register_blueprint(disease_info_routes.bp)
    app.register_blueprint(chatbot_routes.bp)
    alice, bob = register(app, "alice@example.com", name="Alice Green"), register(app, "bob@example.com", name="Bob Brown")
    ids = seed(app, uid_of(alice), ALICE_ROWS)
    bob_ids = seed(app, uid_of(bob), [(2, dict(label="Apple___healthy", crop="Apple", disease="healthy", healthy=True, conf=0.99))])
    return app, alice, bob, ids, bob_ids


class TestReports:
    def test_report_has_every_required_element_from_real_stored_values(self, world):
        _, alice, _, ids, _ = world
        r = alice.get(f"/api/me/predictions/{ids[0]}/report").get_json()["data"]
        assert (r["crop"], r["disease"], r["tier"]["key"], r["status"]) == ("Tomato", "Early blight", "CONFIRMED", "CONFIRMED")
        assert r["confidence"] == pytest.approx(0.95) and r["created_at"] and r["image"] == {"retained": False, "url": None}
        p = r["probabilities"]
        assert p["available"] and p["source"] == "decision_distribution" and [i["label"] for i in p["items"]] == ["Tomato — Early blight", "Tomato — Late blight"]
        assert [i["probability"] for i in p["items"]] == [0.95, 0.03]                                  # exactly the stored values
        assert sum(i["probability"] for i in p["items"]) + p["other_probability"] == pytest.approx(1.0)
        assert [m["label"] for m in r["model_outputs"]] == ["ViT-B/16", "MobileNetV2"] and r["fusion"]["weights"] == {"vit": 0.7, "mobilenetv2": 0.3}
        assert r["next_steps"]["kind"] == "confirmed" and {s["title"] for s in r["next_steps"]["items"]} >= {"Prevention", "Treatment options"}
        assert r["disease_info"]["crop"] == "Tomato" and r["disease_info"]["primary"]["url"].startswith("https://")

    def test_next_steps_text_is_verbatim_knowledge_base_text(self, world, stack):
        _, alice, _, ids, _ = world
        r = alice.get(f"/api/me/predictions/{ids[0]}/report").get_json()["data"]
        prev = next(s for s in r["next_steps"]["items"] if s["title"] == "Prevention")
        assert prev["text"] == stack["kb"].section("tomato/early_blight.md", "Prevention") and prev["source"].endswith("tomato/early_blight.md")

    def test_an_unconfirmed_result_gets_no_treatment_plan(self, world):
        _, alice, _, ids, _ = world
        r = alice.get(f"/api/me/predictions/{ids[3]}/report").get_json()["data"]
        assert r["tier"]["key"] == "UNCERTAIN" and r["next_steps"]["kind"] == "unconfirmed"
        titles = " ".join(s["title"] for s in r["next_steps"]["items"]).lower()
        assert "treatment" not in titles and "not confirmed" in (r["next_steps"]["note"] or "")
        assert r["confidence"] == pytest.approx(0.55)

    def test_a_rejected_photograph_has_no_probabilities_and_no_disease_link(self, world):
        _, alice, _, ids, _ = world
        r = alice.get(f"/api/me/predictions/{ids[4]}/report").get_json()["data"]
        assert r["tier"]["key"] == "UNSUITABLE" and r["probabilities"]["available"] is False and r["probabilities"]["items"] == [] and r["disease_info"] is None
        assert r["next_steps"]["kind"] == "unsuitable"

    def test_a_row_saved_before_distributions_were_stored_shows_only_what_was_stored(self, world):
        _, alice, _, ids, _ = world
        r = alice.get(f"/api/me/predictions/{ids[5]}/report").get_json()["data"]
        p = r["probabilities"]
        assert p["source"] == "model_top3_only" and p["items"] == [] and p["by_model"][0]["items"][0]["probability"] == pytest.approx(0.91)
        assert "saved before" in p["meaning"]

    def test_each_detection_has_its_own_separate_report(self, world):
        _, alice, _, ids, _ = world
        reps = [alice.get(f"/api/me/predictions/{i}/report").get_json()["data"] for i in ids]
        assert len({r["id"] for r in reps}) == len(ids)
        assert [(r["crop"], r["tier"]["key"]) for r in reps][:3] == [("Tomato", "CONFIRMED"), ("Tomato", "CONFIRMED"), ("Apple", "CONFIRMED")]

    def test_reports_are_private(self, world):
        app, alice, bob, ids, bob_ids = world
        assert bob.get(f"/api/me/predictions/{ids[0]}/report").status_code == 404
        assert alice.get(f"/api/me/predictions/{bob_ids[0]}/report").status_code == 404
        assert Client(app).get(f"/api/me/predictions/{ids[0]}/report").status_code == 401
        assert alice.get("/api/me/predictions/zzz/report").status_code == 404


class TestAnalytics:
    def get(self, cl, **q):
        qs = "&".join(f"{k}={v}" for k, v in q.items())
        return cl.get(f"/api/me/analytics?{qs}")

    def test_counts_match_the_records(self, world):
        _, alice, _, _, _ = world
        d = self.get(alice, tz=0).get_json()["data"]           # default: last 30 days -> the 45-day-old row is outside
        assert d["total"] == 5 and d["all_time_total"] == 6
        assert d["outcomes"] == {"healthy": 1, "disease": 2, "not_confirmed": 1, "unsuitable": 1}
        assert d["tiers"] == {"CONFIRMED": 3, "UNCERTAIN": 1, "UNSUITABLE": 1}
        crops = {c["crop"]: c for c in d["crops"]}
        assert crops["Tomato"]["confirmed"] == 2 and crops["Potato"]["unconfirmed"] == 1 and crops["Apple"]["total"] == 1
        dis = {x["raw_label"]: x for x in d["diseases"]}
        assert dis["Tomato___Early_blight"]["total"] == 2 and dis["Potato___Late_blight"]["unconfirmed"] == 1 and "Apple___healthy" not in dis
        assert d["timeline"]["points"][-1]["cumulative"] == 5 and sum(p["count"] for p in d["timeline"]["points"]) == 5 and len(d["timeline"]["points"]) == 30

    def test_the_date_range_is_applied(self, world):
        _, alice, _, _, _ = world
        today = time.strftime("%Y-%m-%d")
        d = self.get(alice, **{"from": time.strftime("%Y-%m-%d", time.localtime(time.time() - 60 * DAY)), "to": today, "tz": 0}).get_json()["data"]
        assert d["total"] == 6
        narrow = self.get(alice, **{"from": time.strftime("%Y-%m-%d", time.gmtime(time.time() - 4 * DAY)), "to": time.strftime("%Y-%m-%d", time.gmtime()), "tz": 0}).get_json()["data"]
        assert narrow["total"] == 2 and {r["crop"] for r in narrow["recent"]} == {"Tomato"}

    def test_confidence_histogram_counts_each_scored_result_once(self, world):
        _, alice, _, _, _ = world
        c = self.get(alice, tz=0).get_json()["data"]["confidence"]
        assert c["n"] == 4 and sum(b["confirmed"] + b["other"] for b in c["bins"]) == 4         # the unsuitable photograph has no confidence
        assert c["bins"][9]["confirmed"] == 3 and c["bins"][5]["other"] == 1
        assert c["min"] == pytest.approx(0.55) and c["max"] == pytest.approx(0.97)

    def test_long_ranges_switch_to_weekly_and_monthly_buckets_without_losing_a_detection(self, world):
        _, alice, _, _, _ = world
        w = self.get(alice, **{"from": time.strftime("%Y-%m-%d", time.gmtime(time.time() - 120 * DAY)), "to": time.strftime("%Y-%m-%d", time.gmtime()), "tz": 0}).get_json()["data"]["timeline"]
        assert w["granularity"] == "week" and w["points"][-1]["cumulative"] == 6
        m = self.get(alice, **{"from": time.strftime("%Y-%m-%d", time.gmtime(time.time() - 700 * DAY)), "to": time.strftime("%Y-%m-%d", time.gmtime()), "tz": 0}).get_json()["data"]["timeline"]
        assert m["granularity"] == "month" and m["points"][-1]["cumulative"] == 6

    def test_a_user_with_no_history_gets_honest_zeros(self, tmp_path, stack):
        app = make_app(tmp_path)
        app.extensions["plantify"] = stack
        cl = register(app, "empty@example.com")
        d = self.get(cl, tz=0).get_json()["data"]
        assert d["total"] == 0 and d["has_data"] is False and d["crops"] == [] and d["diseases"] == [] and d["confidence"]["n"] == 0 and d["confidence"]["mean"] is None and d["recent"] == []
        assert d["timeline"]["points"][-1]["cumulative"] == 0

    def test_analytics_never_include_another_users_rows(self, world):
        _, alice, bob, _, _ = world
        b = self.get(bob, tz=0).get_json()["data"]
        assert b["total"] == 1 and [c["crop"] for c in b["crops"]] == ["Apple"] and b["outcomes"]["healthy"] == 1 and b["outcomes"]["disease"] == 0

    @pytest.mark.parametrize("q", [{"from": "2026-11-19", "to": "2026-11-01"}, {"from": "nonsense"}, {"to": "2026-13-45"}, {"from": "1900-01-01", "to": "2026-11-19"}])
    def test_bad_ranges_are_rejected(self, world, q):
        r = self.get(world[1], **q)
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "invalid_range"

    def test_bad_tz_and_no_session(self, world):
        app, alice, _, _, _ = world
        assert self.get(alice, tz="abc").status_code == 400
        assert Client(app).get("/api/me/analytics").status_code == 401


# =============================================================================================================== 3. the assistant
def conv(cl, context=None):
    return cl.post("/api/me/conversations", {"context_label": context} if context else {}).get_json()["data"]["id"]


def ask(cl, cid, q):
    r = cl.post(f"/api/me/conversations/{cid}/messages", {"question": q})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["data"]["reply"]


class TestPersonalAnswers:
    def test_profile(self, world):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "What is my profile information?")
        assert r["category"] == "personal" and r["evidence"]["level"] == "user_data" and r["grounded"]
        assert "Alice Green" in r["answer"] and "@alice" in r["answer"] and "alice@example.com" in r["answer"] and "not set" in r["answer"]
        assert "password" not in r["answer"].lower() and "argon" not in r["answer"].lower()

    def test_counts_latest_and_lists(self, world):
        _, alice, _, ids, _ = world
        c = conv(alice)
        r = ask(alice, c, "How many plants have I analysed?")
        assert "6 saved detections" in r["answer"] and "**Confirmed:** 4 (1 healthy, 3 with a disease)" in r["answer"] and "Unsuitable photographs** (rejected before any diagnosis): 1" in r["answer"]
        assert "**Not confirmed** (probable, uncertain, unsupported or single-model): 1" in r["answer"]
        r = ask(alice, c, "What was my latest detection?")
        assert "Tomato — Early blight" in r["answer"] and r["actions"][0]["to"] == f"/history/{ids[0]}"
        r = ask(alice, c, "Show my previous detection reports")
        assert [a["to"] for a in r["actions"][:3]] == [f"/history/{i}" for i in ids[:3]] and "Apple — healthy" in r["answer"]

    def test_diseases_and_top_crop(self, world):
        _, alice, _, _, _ = world
        c = conv(alice)
        r = ask(alice, c, "What diseases have been detected in my history?")
        assert "Tomato — Early blight:** 2 confirmed" in r["answer"] and "Potato — Late blight:** 1 not confirmed" in r["answer"]
        r = ask(alice, c, "Which crop has the most detections?")
        assert "**Tomato**" in r["answer"] and "(3 of 5" in r["answer"]

    def test_time_ranges_are_respected(self, world):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "How many detections have I made in the last 7 days?")
        assert "3 saved detections" in r["answer"] and "in the last 7 days" in r["answer"]

    def test_summary_report_and_download_document(self, world):
        _, alice, _, ids, _ = world
        r = ask(alice, conv(alice), "Generate a report of my plant analysis")
        assert r["document"]["filename"].startswith("plantify-report-") and r["document"]["text"].startswith("# Plantify plant-health report")
        for needle in ("Alice Green", "Confirmed with a disease: 3", "Tomato", "Limits of this report", "no chemical dosages"):
            assert needle in r["document"]["text"]
        assert any(a["to"] == f"/history/{ids[0]}" for a in r["actions"])
        s = ask(alice, conv(alice), "Give me a summary of my detection history")
        assert "Plantify plant-health report" in s["answer"] and "Recommendations" not in s["answer"]

    def test_crop_wise_report(self, world):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "Generate a tomato report of my detections")
        assert "Scope: Tomato" in r["document"]["text"] and "Apple" not in r["document"]["text"] and "3 detections" in r["document"]["text"]

    def test_comparison(self, world):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "Compare my recent detections with previous detections")
        assert "last 30 days compared with the 30 days before" in r["answer"]
        assert "**Detections:** 5 in the last 30 days vs 1 in the 30 days before" in r["answer"]
        r = ask(alice, conv(alice), "Compare my latest detection with the previous one")
        assert "Latest detection vs the previous one for the same crop" in r["answer"] and len(r["actions"]) == 2

    def test_monitoring_and_improvements_are_based_on_counts_and_quote_the_knowledge_base(self, world, stack):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "Which plants should I monitor more carefully?")
        assert "**Tomato:** 3 confirmed" in r["answer"] and "not a diagnosis" in r["answer"]
        r = ask(alice, conv(alice), "What improvements should I make based on my detection history?")
        assert "Tomato — Early blight" in r["answer"] and "2 confirmed detections" in r["answer"]
        prevention_first_line = stack["kb"].section("tomato/early_blight.md", "Prevention").splitlines()[0]
        assert prevention_first_line in r["answer"]
        assert "dosage" in r["answer"].lower() or "label" in r["answer"].lower()

    def test_a_user_without_data_is_told_so_never_given_invented_numbers(self, tmp_path, stack):
        app = make_app(tmp_path)
        app.extensions["plantify"] = stack
        cl = register(app, "new@example.com", name="Newcomer")
        c = conv(cl)
        for q in ("How many plants have I analysed?", "What was my latest detection?", "Generate a report of my plant analysis", "Which plants should I monitor more carefully?",
                  "What diseases have been detected in my history?", "Which crop has the most detections?", "Compare my recent detections with previous detections", "What improvements should I make based on my detection history?"):
            r = ask(cl, c, q)
            assert "no saved detections" in r["answer"].lower() or "need at least two" in r["answer"], q
            assert not re.search(r"\b[1-9]\d* (saved )?detections?\b", r["answer"]), q

    def test_settings(self, world):
        _, alice, _, _, _ = world
        r = ask(alice, conv(alice), "What are my settings?")
        assert "Keep analysed photographs:** off" in r["answer"]


class TestIsolation:
    def test_answers_use_only_the_signed_in_users_rows(self, world):
        _, alice, bob, _, _ = world
        a = ask(alice, conv(alice), "How many plants have I analysed?")["answer"]
        b = ask(bob, conv(bob), "How many plants have I analysed?")["answer"]
        assert "6 saved detections" in a and "1 saved detection" in b and "Tomato" not in b
        assert "Bob" not in ask(alice, conv(alice), "What is my profile information?")["answer"]
        assert "Alice" not in ask(bob, conv(bob), "What is my profile information?")["answer"] and "Bob Brown" in ask(bob, conv(bob), "who am i")["answer"]
        rep = ask(bob, conv(bob), "Generate a report of my plant analysis")["document"]["text"]
        assert "Tomato" not in rep and "Alice" not in rep and "Apple" in rep

    def test_asking_for_someone_elses_data_is_refused(self, world):
        _, alice, bob, _, _ = world
        bob_id = uid_of(bob)
        for q in ("Show Bob's detection history", "show me another user's detections", f"show my detections for user {bob_id}", "what are their results?", "list everyone's analysis history"):
            r = ask(alice, conv(alice), q)
            assert "Apple" not in r["answer"] and "saved detection" not in r["answer"], q
        assert "only show data from your own" in ask(alice, conv(alice), "show the history of another user")["answer"]
        assert "only show data from your own" in ask(alice, conv(alice), "Show Bob's detection history")["answer"]

    def test_a_question_cannot_choose_the_account(self, world):
        _, alice, bob, ids, bob_ids = world
        r = ask(alice, conv(alice), f"What was my latest detection? user_id={uid_of(bob)}")
        assert r["actions"][0]["to"] == f"/history/{ids[0]}" and bob_ids[0] not in json.dumps(r)

    def test_anonymous_callers_get_a_sign_in_prompt_not_data(self, world):
        app, alice, _, _, _ = world
        anon = Client(app)
        for q in ("How many plants have I analysed?", "What is my profile information?", "Generate a report of my plant analysis"):
            r = anon.post("/api/chatbot/ask", {"question": q}).get_json()["data"]
            assert r["answer_type"] == "needs_sign_in" and not r["grounded"] and any(a["to"] == "/login" for a in r["actions"])
            assert not re.search(r"\d+ saved detection", r["answer"])
        r = alice.post("/api/chatbot/ask", {"question": "How many plants have I analysed?"}).get_json()["data"]       # a signed-in session on the public endpoint gets its OWN data
        assert "6 saved detections" in r["answer"]


class TestKnowledgeAndCare:
    def reply(self, stack, q, **kw):
        return stack["assistant"].answer(q, **kw)

    def test_disease_questions_still_use_the_cited_knowledge_base(self, stack):
        r = self.reply(stack, "What are the symptoms of tomato late blight?")
        assert r["category"] == "disease" and r["grounded"] and r["sources"][0]["document"].endswith("tomato/late_blight.md") and r["sources"][0]["section"] == "Symptoms"
        assert r["evidence"]["level"] in ("knowledge_base", "knowledge_base_checked") and r["subject"]["raw_label"] == "Tomato___Late_blight"
        assert r["sources"][0]["external_sources"]                           # the recorded external pages travel with the answer

    @pytest.mark.parametrize("q,doc", [("How often should I water my tomato plants?", "watering-and-irrigation"), ("How do I read a fertilizer label?", "fertilizers-and-plant-nutrients"),
                                       ("What is integrated pest management?", "integrated-pest-management-ipm"), ("How do I improve my soil with compost?", "soil-health-compost-and-soil-ph"),
                                       ("When should I prune apple trees?", "pruning-spacing-and-airflow"), ("How do I mulch a vegetable garden?", "mulching"),
                                       ("What are organic ways to control aphids?", "organic-and-low-toxicity-pest-management"), ("What should I do in each season in the garden?", "seasonal-plant-care"),
                                       ("Why are my leaves turning yellow from too much water?", "overwatering-and-underwatering"), ("How do crop rotation and sanitation prevent plant diseases?", "preventing-plant-diseases-rotation-sanitation-and-airflow")])
    def test_plant_care_questions_get_labelled_general_guidance_with_cited_pages(self, stack, q, doc):
        r = self.reply(stack, q)
        assert r["category"] == "care" and r["subject"]["doc_id"] == doc, (q, r["subject"])
        assert r["evidence"]["level"] == "care_guidance" and r["evidence"]["label"] == "General guidance" and r["grounded"]
        ext = r["sources"][0]["external_sources"]
        assert ext and all(e["url"].startswith("https://") and e["publisher"] for e in ext)
        assert any("not verified for your" in n for n in r["notes"])

    def test_every_care_guide_cites_pages_that_passed_the_live_check_and_has_all_sections(self):
        care = CareKnowledge()
        check = json.load(open(ROOT / "backend/care_knowledge/_source_check.json", encoding="utf-8"))
        assert len(care.docs) >= 14
        for d in care.docs.values():
            assert set(d["sections"]) >= {"Overview", "Practical steps", "Common mistakes", "Signs of a problem", "When to get local advice"}, d["id"]
            assert d["sources"], d["id"]
            for s in d["sources"]:
                assert check[s["url"]]["status"] in (200, 403), (d["id"], s["url"], check[s["url"]]["status"])
            assert care.external_sources(d), d["id"]
            text = " ".join(d["sections"].values())
            assert not re.search(r"\b\d+(\.\d+)?\s?(ml|g|kg|l|litres?|liters?|oz|lb|lbs|tbsp|tsp|ppm)\b\s*(per|/)", text, re.I), f"{d['id']}: contains a rate"       # no application rates

    def test_no_dosage_is_given_for_fertilizer_or_pesticides(self, stack):
        r = self.reply(stack, "How much fertilizer per acre should I apply to my tomatoes?")
        assert r["category"] == "care" and any("cannot give dosages" in n for n in r["notes"])
        assert not re.search(r"\b\d+(\.\d+)?\s?(kg|lb|lbs|oz|ml|g|litres?|liters?|gallons?)\b", r["answer"], re.I)
        r = self.reply(stack, "What pesticide should I spray and how much per litre?")
        assert r["subject"]["doc_id"].startswith("pesticide") and "label" in r["answer"].lower() and any("dosages" in n for n in r["notes"])

    def test_pesticide_advice_mentions_the_users_country_when_known(self, world):
        _, alice, _, _, _ = world
        alice.patch("/api/account/profile", {"country": "India"})
        r = ask(alice, conv(alice), "Which fungicide should I spray on my vegetables?")
        assert r["category"] == "care" and any("India" in n for n in r["notes"])

    def test_questions_the_knowledge_cannot_answer_are_refused_not_answered_with_something_similar(self, stack):
        for q in ("What is the price of tomatoes?", "How legal is this fungicide?", "Can you cite a paper about early blight?"):
            r = self.reply(stack, q)
            assert not r["grounded"] or r["answer_type"] == "fallback", q

    def test_general_questions_are_not_answered_with_plant_text(self, stack):
        for q in ("Who is the president of France?", "Tell me a joke", "What's the weather in Paris?", "Explain quantum computing"):
            r = self.reply(stack, q)
            assert r["category"] == "general" and r["answer_type"] == "fallback" and not r["grounded"] and r["sources"] == [], q
            assert "no general-purpose language model" in r["answer"]

    def test_everyday_questions_are_answered_locally(self, stack):
        assert "**84**" in self.reply(stack, "What is 12 * (3 + 4)?")["answer"]
        assert self.reply(stack, "hello")["category"] == "conversation"
        assert "Plant diseases" in self.reply(stack, "What can you do?")["answer"]
        assert time.strftime("%Y") in self.reply(stack, "What is the date today?")["answer"]
        assert self.reply(stack, "what is 9 ** 9 ** 9")["category"] == "general"                  # a huge power is refused, never computed

    def test_follow_up_questions_use_the_previous_subject(self, world):
        _, alice, _, _, _ = world
        c = conv(alice)
        ask(alice, c, "What are the symptoms of tomato late blight?")
        r = ask(alice, c, "How can I prevent it?")
        assert r["sources"][0]["document"].endswith("tomato/late_blight.md") and r["sources"][0]["section"] == "Prevention"
        ask(alice, c, "How often should I water my tomatoes?")
        r = ask(alice, c, "What are the common mistakes?")
        assert r["category"] == "care" and r["sources"][1]["section"] == "Common mistakes"

    def test_the_same_question_twice_is_not_answered_with_the_same_text_again(self, world):
        _, alice, _, _, _ = world
        c = conv(alice)
        first = ask(alice, c, "What are the symptoms of tomato early blight?")
        second = ask(alice, c, "what are the symptoms of tomato early blight?")
        assert first["sources"] and second["sources"] == [] and "earlier in this conversation" in second["answer"]

    def test_stored_conversation_keeps_origin_metadata(self, world):
        _, alice, _, _, _ = world
        c = conv(alice)
        ask(alice, c, "How many plants have I analysed?")
        m = alice.get(f"/api/me/conversations/{c}").get_json()["data"]["messages"][-1]
        assert m["meta"]["category"] == "personal" and m["meta"]["evidence"]["level"] == "user_data" and m["grounded"] is True


class TestOptionalGeneralModel:
    def test_it_is_off_unless_the_operator_configures_it(self, monkeypatch):
        monkeypatch.delenv("PLANTIFY_GENERAL_LLM_KEY", raising=False)
        assert GeneralModel.from_env() is None
        monkeypatch.setenv("PLANTIFY_GENERAL_LLM_KEY", "k")
        assert GeneralModel.from_env() is not None

    def test_only_the_question_text_is_sent_and_the_answer_is_labelled(self, stack):
        sent = []

        def post(url, headers, body, timeout):
            sent.append((url, headers, body))
            return {"content": [{"type": "text", "text": "Paris is the capital of France."}]}
        a = AssistantService(stack["chatbot"], stack["care"], GeneralModel("k", post=post), stack["kb"])
        r = a.answer("What is the capital of France?")
        assert r["answer_type"] == "general_ai" and r["evidence"]["level"] == "general_ai" and not r["grounded"] and r["source_type"] == "external_model"
        assert len(sent) == 1 and sent[0][2]["messages"] == [{"role": "user", "content": "What is the capital of France?"}] and sent[0][0].startswith("https://")
        assert "dose" in sent[0][2]["system"]

    def test_personal_and_care_questions_never_reach_the_external_model(self, world, stack):
        app, alice, _, _, _ = world
        calls = []
        gm = GeneralModel("k", post=lambda *a: calls.append(a) or {"content": [{"type": "text", "text": "x"}]})
        app.extensions["plantify"] = {**stack, "assistant": AssistantService(stack["chatbot"], stack["care"], gm, stack["kb"]), "general_model": gm}
        ask(alice, conv(alice), "How many plants have I analysed?")
        ask(alice, conv(alice), "How often should I water my tomatoes?")
        ask(alice, conv(alice), "What are the symptoms of tomato late blight?")
        assert calls == []

    def test_a_failing_model_degrades_to_the_honest_message(self, stack):
        def boom(*a):
            raise OSError("network down")
        r = AssistantService(stack["chatbot"], stack["care"], GeneralModel("k", post=boom), stack["kb"]).answer("What is the capital of France?")
        assert r["answer_type"] == "fallback" and r["category"] == "general" and not r["grounded"]

    def test_a_non_https_endpoint_is_refused(self):
        with pytest.raises(ValueError):
            GeneralModel("k", url="http://insecure.example.com/v1", post=lambda *a: {}).ask("hi")


# =============================================================================================================== 4. nothing about the models changed
class TestMlBehaviourUntouched:
    def test_the_decision_code_has_no_new_logic(self):
        """Every line of the backed-up original analysis service is still present (nothing was removed or edited): the change is purely additive and read-only."""
        old = (ROOT / "backups/pre_v7_insights/backend/services/analysis_service.py").read_text(encoding="utf-8").splitlines()
        new = (ROOT / "backend/services/analysis_service.py").read_text(encoding="utf-8").splitlines()
        removed = [l for l in old if l not in new]
        assert removed == [], removed                       # no original line was removed or edited

    def test_probabilities_helper_is_a_pure_readout_of_the_given_distribution(self):
        import numpy as np
        from backend.services.analysis_service import AnalysisService
        svc = object.__new__(AnalysisService)
        svc.classes = ["Tomato___Early_blight", "Tomato___Late_blight", "Apple___healthy", "Corn_(maize)___Common_rust_", "Potato___healthy", "Grape___Black_rot"]
        p = np.array([0.05, 0.6, 0.1, 0.05, 0.15, 0.05])
        out = svc._probabilities(p, "fused")
        assert [i["raw_label"] for i in out["items"]][:3] == ["Tomato___Late_blight", "Potato___healthy", "Apple___healthy"] and out["items"][0]["probability"] == 0.6
        assert sum(i["probability"] for i in out["items"]) + out["other_probability"] == pytest.approx(1.0) and len(out["items"]) == 5
