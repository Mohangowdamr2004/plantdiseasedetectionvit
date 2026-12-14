"""
Image-aware, evidence-grounded analysis (ml/field/analysis_core.py, backend/services/analysis_service.py, /api/disease/analyze, the retrieval layer and the
verified-incorrect-prediction feedback workflow).

Sections
  1. analysis_core            pure decision functions (no models)
  2. feedback workflow        FeedbackService, the review CLI, the retraining-manifest export, the API endpoints (no heavy models)
  3. REAL pipeline            the three trained checkpoints + CLIP + the local vector database (a COPY of backend/rag_store, because the embedded Qdrant
                              directory is locked by one process), CPU. Skipped automatically if checkpoints / index / field images are missing.

Sections 1-2 test software behaviour. Section 3 uses a handful of real photographs to test the BEHAVIOUR of the pipeline (states, agreement, refusal to confirm);
it does not measure accuracy -- accuracy on independent photographs is measured by ml/field/evaluate_field.py and reported in docs/FIELD_EVALUATION.md.
"""

import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from backend.config import Config
from backend.services.feedback_service import MAX_PENDING_PER_CLIENT, FeedbackError, FeedbackService
from ml.field import analysis_core as AC
from tests.conftest import make_image_bytes

ROOT = Config.PROJECT_ROOT
CID = {"X-Client-Id": "analysis-test-client"}


# ======================================================================================================================
# 1. analysis_core
# ======================================================================================================================
class TestAnalysisCore:
    CFG = {"domain": {"threshold": 0.7}, "lab_like": {"threshold": 0.9},
           "verify_lab": {"min_agree": 3, "min_visual_share": 0.9, "min_confidence": 0.99},
           "verify_field": {"min_agree": 3, "min_visual_share": 0.8, "min_confidence": 0.0, "enabled": False}}
    BASE = dict(quality_failures=[], plant_prob=0.99, leaf_prob=0.9, domain_score=0.95, lab_sim=0.95, n_agree=3, visual_share=1.0, calibrated_conf=0.999,
                predicted_healthy=False, cfg=CFG, plant_threshold=0.5, leaf_threshold=0.3)

    def test_knn_votes_are_similarity_weighted_shares(self):
        ref = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=float)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        q = np.array([[1.0, 0.0]])
        votes, sims, idx = AC.knn_votes(q, ref, np.array([0, 0, 1]), 2, k=3)
        assert votes.shape == (1, 2) and votes.sum() == pytest.approx(1.0)
        assert votes[0, 0] > votes[0, 1]                      # the two near neighbours carry class 0
        assert sims[0, 0] >= sims[0, 1] >= sims[0, 2]         # sorted by similarity

    def test_agreement_counts_models_that_match_the_candidate(self):
        n, matrix = AC.agreement(np.array([[3, 1], [3, 2], [4, 1]]), np.array([3, 1]))
        assert n.tolist() == [2, 2] and matrix.shape == (3, 2)

    def test_verify_requires_all_channels_and_names_each_failure(self):
        th = self.CFG["verify_lab"]
        assert AC.verify(n_agree=3, visual_share=0.95, calibrated_conf=0.995, thresholds=th) == (True, [])
        ok, why = AC.verify(n_agree=2, visual_share=0.5, calibrated_conf=0.5, thresholds=th)
        assert not ok and set(why) == {"model_disagreement", "visual_references_do_not_support", "low_calibrated_confidence"}

    def test_field_tier_is_disabled_so_real_world_photographs_cannot_be_confirmed(self):
        ok, why = AC.verify_tiered(lab_like=False, n_agree=3, visual_share=1.0, calibrated_conf=1.0, cfg=self.CFG)
        assert not ok and why == ["field_photographs_not_verifiable"]
        ok, _ = AC.verify_tiered(lab_like=True, n_agree=3, visual_share=1.0, calibrated_conf=1.0, cfg=self.CFG)
        assert ok

    def test_state_precedence_first_failure_wins(self):
        assert AC.decide_state(**self.BASE)[:2] == (AC.CONFIRMED, "SUPPORTED_PREDICTION")
        assert AC.decide_state(**{**self.BASE, "predicted_healthy": True})[1] == "HEALTHY_PREDICTION"
        assert AC.decide_state(**{**self.BASE, "quality_failures": ["blurry"], "plant_prob": 0.0})[1] == "LOW_QUALITY_IMAGE"
        assert AC.decide_state(**{**self.BASE, "plant_prob": 0.1, "domain_score": 0.1})[1] == "NON_PLANT_IMAGE"
        assert AC.decide_state(**{**self.BASE, "domain_score": 0.1, "leaf_prob": 0.9})[1] == "UNSUPPORTED_CROP"
        assert AC.decide_state(**{**self.BASE, "domain_score": 0.1, "leaf_prob": 0.0})[1] == "OUT_OF_DISTRIBUTION"
        status, state, why = AC.decide_state(**{**self.BASE, "n_agree": 1})
        assert (status, state, why) == (AC.UNCERTAIN, "UNCERTAIN_PREDICTION", ["model_disagreement"])

    def test_rejected_states_never_carry_a_diagnosis_status(self):
        for kw in ({"quality_failures": ["too_dark"]}, {"plant_prob": 0.0}, {"domain_score": 0.0}):
            assert AC.decide_state(**{**self.BASE, **kw})[0] == AC.REJECTED


# ======================================================================================================================
# 2. feedback workflow
# ======================================================================================================================
@pytest.fixture()
def fb(tmp_path, classes):
    return FeedbackService(tmp_path / "fb.db", tmp_path / "imgs", classes)


SNAP = {"analysis_id": "a" * 32, "primary_label": "Tomato___Early_blight", "status": "UNCERTAIN", "state": "UNCERTAIN_PREDICTION",
        "models": {"vit": "Tomato___Early_blight", "mobilenetv2": "Tomato___Late_blight", "cnn": "Tomato___healthy"}}


class TestFeedbackService:
    def test_submission_is_pending_never_verified(self, fb):
        fid = fb.submit("c" * 10, SNAP, "Tomato___Late_blight", "looks like late blight")
        row = fb.get(fid)
        assert row["status"] == "pending" and row["verified_label"] is None and row["reviewer"] is None
        assert [e["action"] for e in fb.audit_log(fid)] == ["submitted"]

    @pytest.mark.parametrize("claimed,code", [("Not_A_Class", "invalid_label"), ("Tomato___Early_blight", "not_a_correction")])
    def test_invalid_submissions_are_refused(self, fb, claimed, code):
        with pytest.raises(FeedbackError) as e:
            fb.submit("c" * 10, SNAP, claimed)
        assert e.value.code == code

    def test_unknown_analysis_is_refused(self, fb):
        with pytest.raises(FeedbackError) as e:
            fb.submit("c" * 10, None, "Tomato___Late_blight")
        assert e.value.code == "unknown_analysis"

    def test_image_stored_only_with_consent_and_is_reencoded(self, fb):
        img = Image.new("RGB", (300, 200), (10, 120, 30))
        exif = Image.Exif()
        exif[0x010F] = "SecretCameraMaker"
        buf = io.BytesIO()
        img.save(buf, "JPEG", exif=exif)
        photo = Image.open(io.BytesIO(buf.getvalue()))
        no = fb.get(fb.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=False, image=photo))
        assert no["image_file"] is None and no["consent_store_image"] == 0 and not fb.images_dir.exists()
        yes = fb.get(fb.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=True, image=photo))
        stored = fb.images_dir / yes["image_file"]
        data = stored.read_bytes()
        assert hashlib.sha256(data).hexdigest() == yes["image_sha256"] == yes["image_file"][:-4]
        assert not Image.open(io.BytesIO(data)).getexif()                      # metadata removed

    def test_only_a_reviewer_can_verify_and_the_label_must_differ_from_the_prediction(self, fb):
        fid = fb.submit("c" * 10, SNAP, "Tomato___Late_blight")
        with pytest.raises(FeedbackError) as e:
            fb.review(fid, "Reviewer One", "verified_incorrect", "Tomato___Early_blight")
        assert e.value.code == "not_incorrect"
        with pytest.raises(FeedbackError):
            fb.review(fid, "x", "verified_incorrect", "Tomato___Late_blight")              # reviewer name too short
        with pytest.raises(FeedbackError):
            fb.review(fid, "Reviewer One", "verified_incorrect", "bogus")
        assert fb.get(fid)["status"] == "pending"
        fb.review(fid, "Reviewer One", "verified_incorrect", "Tomato___Late_blight", "checked the photograph")
        row = fb.get(fid)
        assert row["status"] == "verified_incorrect" and row["verified_label"] == "Tomato___Late_blight"
        log = fb.audit_log(fid)
        assert [e["action"] for e in log] == ["submitted", "verified_incorrect"] and log[-1]["actor"] == "reviewer:Reviewer One"

    def test_rejected_and_needs_info_carry_no_verified_label(self, fb):
        a, b = (fb.submit("c" * 10, SNAP, "Tomato___Late_blight") for _ in range(2))
        fb.review(a, "Reviewer One", "rejected", "Tomato___Late_blight")
        fb.review(b, "Reviewer One", "needs_info")
        assert fb.get(a)["verified_label"] is None and fb.get(a)["status"] == "rejected" and fb.get(b)["status"] == "needs_info"

    def test_pending_limit_per_client(self, fb):
        for _ in range(MAX_PENDING_PER_CLIENT):
            fb.submit("flood-client", SNAP, "Tomato___Late_blight")
        with pytest.raises(FeedbackError) as e:
            fb.submit("flood-client", SNAP, "Tomato___Late_blight")
        assert e.value.code == "too_many_pending"
        fb.submit("other-client", SNAP, "Tomato___Late_blight")

    def test_clients_only_see_their_own_submissions(self, fb):
        fb.submit("client-aaaa", SNAP, "Tomato___Late_blight")
        assert len(fb.list_for_client("client-aaaa")) == 1 and fb.list_for_client("client-bbbb") == []


class TestReviewCliAndExport:
    @pytest.fixture()
    def wired(self, tmp_path, monkeypatch, classes):
        monkeypatch.setattr(Config, "FEEDBACK_DB", tmp_path / "fb.db")
        monkeypatch.setattr(Config, "FEEDBACK_IMAGES_DIR", tmp_path / "imgs")
        return FeedbackService(tmp_path / "fb.db", tmp_path / "imgs", classes)

    def test_export_contains_only_verified_consented_unmodified_images(self, wired, tmp_path, capsys):
        from ml.feedback import export_retraining_manifest as ex
        from ml.feedback import review
        photo = Image.new("RGB", (64, 64), (0, 100, 0))
        ids = {
            "verified_consent": wired.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=True, image=photo),
            "pending": wired.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=True, image=photo),
            "verified_no_consent": wired.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=False, image=photo),
            "rejected": wired.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=True, image=photo),
        }
        assert review.main(["verify", str(ids["verified_consent"]), "--reviewer", "Reviewer One", "--label", "Tomato___Late_blight"]) == 0
        assert review.main(["verify", str(ids["verified_no_consent"]), "--reviewer", "Reviewer One", "--label", "Tomato___Late_blight"]) == 0
        assert review.main(["reject", str(ids["rejected"]), "--reviewer", "Reviewer One"]) == 0
        assert review.main(["verify", str(ids["pending"]), "--reviewer", "Reviewer One", "--label", "Tomato___Early_blight"]) == 1   # == prediction: refused
        capsys.readouterr()
        monkeypatch_argv = ["export", "--out-dir", str(tmp_path / "out")]
        import sys
        old, sys.argv = sys.argv, monkeypatch_argv
        try:
            out = ex.main()
        finally:
            sys.argv = old
        rows = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
        assert [int(r["feedback_id"]) for r in rows] == [ids["verified_consent"]]
        assert rows[0]["verified_label"] == "Tomato___Late_blight" and rows[0]["reviewer"] == "Reviewer One"
        text = (out / "EXPORT_README.txt").read_text(encoding="utf-8")
        assert "Nothing has been retrained" in text and "never overwritten" in text and "held-out PlantVillage test split" in text
        assert (out / "manifest.sha256").read_text().split()[0] == hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()

    def test_tampered_image_is_excluded_from_the_export(self, wired, tmp_path):
        from ml.feedback import export_retraining_manifest as ex
        from ml.feedback import review
        fid = wired.submit("c" * 10, SNAP, "Tomato___Late_blight", consent=True, image=Image.new("RGB", (64, 64), (0, 100, 0)))
        review.main(["verify", str(fid), "--reviewer", "Reviewer One", "--label", "Tomato___Late_blight"])
        (wired.images_dir / wired.get(fid)["image_file"]).write_bytes(b"not the original")
        import sys
        old, sys.argv = sys.argv, ["export", "--out-dir", str(tmp_path / "out")]
        try:
            out = ex.main()
        finally:
            sys.argv = old
        assert list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8"))) == []


class TestFeedbackApi:
    def test_unknown_analysis_and_missing_client_id(self, client):
        assert client.post("/api/feedback", data={"analysis_id": "nope", "claimed_label": "Tomato___Late_blight"}).status_code == 400
        r = client.post("/api/feedback", data={"analysis_id": "nope", "claimed_label": "Tomato___Late_blight"}, headers=CID)
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "unknown_analysis"
        assert client.get("/api/feedback", headers=CID).get_json()["data"]["items"] == []

    def test_there_is_no_review_or_admin_endpoint(self, client):
        for path in ("/api/feedback/review", "/api/feedback/1/verify", "/api/feedback/verify", "/api/admin/feedback"):
            assert client.post(path, json={"status": "verified_incorrect"}, headers=CID).status_code in (404, 405)


# ======================================================================================================================
# 3. REAL pipeline (three trained checkpoints, CLIP, local vector DB copy)
# ======================================================================================================================
REAL_FILES = ["ml/vit/runs/vit_b16_v1/best/model.safetensors", "ml/mobilenet/runs/mnv2_v1/best.pt", "ml/cnn/runs/cnn_v1/best.pt",
              "backend/rag_store/meta.json", "backend/analysis_config.json", "ml/reports/field/external_eval.json"]
LAB = {"confirmed_disease": "MP_dataset/Tomato___Early_blight/aafda29f-64e8-4f9a-8b71-d32b5ee27fef___RS_Erly.B 9431_180deg.JPG",
       "confirmed_healthy": "MP_dataset/Apple___healthy/30fb851f-052b-4b63-bc29-6d824a764fd5___RS_HL 5916.JPG",
       "lab_uncertain": "MP_dataset/Tomato___Bacterial_spot/aaa27c3b-ff24-4d91-9c0c-fe68862ab77e___GCREC_Bact.Sp 3616.JPG"}
FIELD = {"models_disagree": "ml/field/data/plantwild/pw_cherry_powdery_mildew_0089.jpg",
         "evidence_disagrees": "ml/field/data/plantwild/pw_cherry_powdery_mildew_0058.jpg",
         "all_agree_but_wrong": "ml/field/data/plantwild/pw_tomato_leaf_mold_0060.jpg",
         "all_agree_correct_field": "ml/field/data/plantwild/pw_strawberry_leaf_scorch_0004.jpg",
         "unsupported_crop": "ml/field/data/plantwild/pw_blueberry_rust_0015.jpg",
         "non_plant": "ml/field/data/digigreen/00692.jpg",
         "out_of_distribution": "ml/field/data/plantwild/pw_garlic_leaf_0012.jpg"}
needs_real = pytest.mark.skipif(not all((ROOT / p).is_file() for p in REAL_FILES + list(LAB.values()) + list(FIELD.values())),
                                reason="trained checkpoints / reference index / field images not present")


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("real")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")            # the embedded Qdrant directory is locked per process
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi",
                      "RAG_STORE_DIR": tmp / "rag_store", "ANALYSIS_CONFIG_FILE": ROOT / "backend" / "analysis_config.json"})   # pinned to the ORIGINAL (v1) profile; v3 is tested in tests/test_v3_profile.py
    yield app, app.test_client()
    app.extensions["plantify"]["analysis"].close()


def analyze(client, path_or_bytes, filename="x.jpg", extra=None, headers=None):
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else (ROOT / path_or_bytes).read_bytes()
    r = client.post("/api/disease/analyze", data={"image": (io.BytesIO(data), filename), **(extra or {})}, content_type="multipart/form-data", headers=headers or CID)
    return r


@pytest.fixture(scope="module")
def results(real):
    """One analysis per pinned photograph (shared by the tests below)."""
    _, c = real
    out = {}
    for name, p in {**{"lab_" + k: v for k, v in LAB.items()}, **{"field_" + k: v for k, v in FIELD.items()}}.items():
        r = analyze(c, p)
        assert r.status_code == 200, (name, r.get_json())
        out[name] = r.get_json()["data"]
    return out


@needs_real
class TestRealPipeline:
    # ---------------------------------------------------------------- image recognition / three models / provenance
    def test_laboratory_photograph_is_confirmed_with_all_three_models(self, results):
        a = results["lab_confirmed_disease"]
        assert a["status"] == "CONFIRMED" and a["state"] == "SUPPORTED_PREDICTION"
        c = a["candidate"]
        assert (c["crop"], c["disease"], c["confirmed"]) == ("Tomato", "Early blight", True) or c["raw_label"] == "Tomato___Early_blight"
        assert [m["key"] for m in a["models"]] == ["vit", "mobilenetv2", "cnn"]
        assert all(m["agrees_with_primary"] for m in a["models"]) and a["verification"]["checks"]["model_agreement"]["n_agree"] == 3
        assert a["verification"]["rag_verification_status"] == "verified"
        h = results["lab_confirmed_healthy"]
        assert h["status"] == "CONFIRMED" and h["state"] == "HEALTHY_PREDICTION" and h["candidate"]["is_healthy"]

    def test_every_model_record_has_the_required_provenance(self, results, classes):
        audit = {m["eval_name"]: m for m in json.load(open(ROOT / "ml/reports/model_comparison.json", encoding="utf-8"))["models"]}
        for m in results["lab_confirmed_disease"]["models"]:
            assert len(m["per_class_scores"]) == 36 and set(m["per_class_scores"]) == set(classes)
            assert sum(m["per_class_scores"].values()) == pytest.approx(1.0, abs=0.01)
            assert m["predicted_crop"] and m["predicted_disease"] and 0 <= m["confidence"] <= 1 and 0 <= m["calibrated_confidence"] <= 1
            assert m["version"] in audit and m["checkpoint_sha256"] == audit[m["version"]]["checkpoint_sha256"]       # the preserved checkpoints
            ho = m["held_out_test_accuracy"]
            assert ho["value"] == audit[m["version"]]["accuracy"] and "NOT the accuracy for this image" in ho["meaning"]
            assert "not accuracy" in m["score_meaning"]

    def test_runtime_prediction_matches_the_existing_single_model_endpoint(self, real, results):
        _, c = real
        r = c.post("/api/disease/predict", data={"image": (io.BytesIO((ROOT / LAB["confirmed_disease"]).read_bytes()), "x.jpg"), "model": "vit"},
                   content_type="multipart/form-data", headers=CID)
        assert r.status_code == 200
        vit = next(m for m in results["lab_confirmed_disease"]["models"] if m["key"] == "vit")
        assert r.get_json()["data"]["prediction"]["raw_label"] == vit["predicted_label"]

    # ---------------------------------------------------------------- visual retrieval / evidence
    def test_visual_references_are_retrieved_for_the_image_and_have_thumbnails(self, real, results):
        _, c = real
        refs = results["lab_confirmed_disease"]["visual_references"]
        assert len(refs) == 5 and all(r["similarity"] > 0.5 for r in refs)
        assert [r["similarity"] for r in refs] == sorted((r["similarity"] for r in refs), reverse=True)
        assert sum(r["matches_candidate"] for r in refs) >= 4                         # retrieval depends on THIS image
        assert all(r["license"] and r["dataset"] for r in refs)
        t = c.get(refs[0]["thumbnail_url"])
        assert t.status_code == 200 and t.mimetype == "image/jpeg"
        assert c.get("/api/rag/reference/99999999").status_code == 404

    def test_retrieval_changes_with_the_image(self, results):
        a = {r["raw_label"] for r in results["lab_confirmed_disease"]["visual_references"]}
        b = {r["raw_label"] for r in results["lab_confirmed_healthy"]["visual_references"]}
        assert "Tomato___Early_blight" in a and "Apple___healthy" in b and not (a & b)

    def test_evidence_passages_are_verbatim_knowledge_base_text_with_existing_sources(self, results):
        a = results["lab_confirmed_disease"]
        passages = a["evidence"]["passages"]
        assert {p["aspect"] for p in passages} >= {"symptoms", "treatment", "prevention"}
        for p in passages:
            src = ROOT / p["document"]
            assert src.is_file(), p["document"]
            doc = " ".join(src.read_text(encoding="utf-8").split())
            assert " ".join(p["text"].split()) in doc                                   # nothing generated, nothing rewritten
            assert "early_blight" in p["document"].lower()                              # evidence is about the model-predicted disease
        assert set(a["evidence"]["sources"]) == {p["document"] for p in passages}

    def test_text_retrieval_finds_the_right_disease_document(self, real):
        app, _ = real
        svc = app.extensions["plantify"]["analysis"]
        _, text = svc._resources()
        top = text.search("brown concentric ring lesions on lower tomato leaves with yellow halo", limit=3)
        assert "Tomato___Early_blight" in {h["payload"]["raw_label"] for h in top}          # similar tomato diseases (target spot) legitimately rank beside it
        assert all(h["payload"]["crop"] == top[0]["payload"]["crop"] for h in top)
        assert text.search("white powdery coating on cherry leaves", limit=1)[0]["payload"]["raw_label"] == "Cherry_(including_sour)___Powdery_mildew"
        assert all(h["payload"]["raw_label"] == "Apple___healthy" for h in text.search("anything", limit=3, raw_label="Apple___healthy"))

    def test_confirmed_recommendations_are_the_structured_knowledge_base_guidance(self, results):
        rec = results["lab_confirmed_disease"]["recommendations"]
        assert rec and rec.get("sources")
        blob = json.dumps(rec)
        assert "Early blight" in blob or "early blight" in blob.lower()

    # ---------------------------------------------------------------- uncertain / disagreement / incorrect predictions
    def test_real_world_photographs_are_never_confirmed(self, results):
        for name, a in results.items():
            if name.startswith("field_"):
                assert a["status"] != "CONFIRMED", name

    def test_model_disagreement_is_flagged_and_not_confirmed(self, results):
        a = results["field_models_disagree"]
        assert a["status"] == "UNCERTAIN" and "model_disagreement" in a["verification"]["reasons"]
        chk = a["verification"]["checks"]["model_agreement"]
        assert chk["n_agree"] < 3 and chk["disagreeing_models"]
        u = a["uncertain"]
        assert {m["key"] for m in u["models_that_disagree"]} == {m["key"] for m in chk["disagreeing_models"]}
        assert u["no_diagnosis_confirmed"] is True and "recommendations" not in a
        assert a["candidate"]["confirmed"] is False

    def test_retrieved_evidence_disagreeing_with_the_model_is_not_used_to_replace_the_label(self, results):
        a = results["field_evidence_disagrees"]
        assert a["status"] == "UNCERTAIN" and a["verification"]["rag_verification_status"] == "evidence_disagrees"
        v = a["verification"]["checks"]["visual_references"]
        assert v["leading_reference_label"] != a["candidate"]["raw_label"]            # retrieval disagrees ...
        vit = next(m for m in a["models"] if m["key"] == "vit")
        assert a["candidate"]["raw_label"] == vit["predicted_label"]                  # ... and the candidate is still the model's own prediction
        labels = {c["raw_label"] for c in a["uncertain"]["candidate_comparison"]}
        assert {a["candidate"]["raw_label"], v["leading_reference_label"]} <= labels   # both are shown, neither confirmed
        assert all(c["confirmed"] is False for c in a["uncertain"]["candidate_comparison"])

    def test_an_incorrect_prediction_that_all_models_share_is_still_not_confirmed(self, results):
        a = results["field_all_agree_but_wrong"]                  # true label Tomato leaf mold; all three models say late blight
        assert {m["predicted_label"] for m in a["models"]} == {"Tomato___Late_blight"}
        assert a["status"] == "UNCERTAIN" and a["candidate"]["confirmed"] is False
        assert "field_photographs_not_verifiable" in a["verification"]["reasons"]

    def test_unanimous_models_on_a_field_photograph_give_provisional_evidence_only(self, results):
        a = results["field_all_agree_correct_field"]
        assert a["status"] == "UNCERTAIN" and a["verification"]["rag_verification_status"] == "partially_verified"
        assert a["verification"]["checks"]["model_agreement"]["n_agree"] == 3
        stmt = a["uncertain"]["measured_reliability_of_agreement"]["statement"]
        ext = json.load(open(ROOT / "ml/reports/field/external_eval.json", encoding="utf-8"))["pooled_field_test"]["provisional_agreement"]["precision"]
        assert f"{ext['k']} of {ext['n']}" in stmt and "not a confirmation" in stmt

    def test_unconfirmed_results_never_expose_treatment_text_for_the_unconfirmed_candidate(self, results):
        for name, a in results.items():
            if a["status"] == "UNCERTAIN":
                assert {p["aspect"] for p in a["evidence"]["passages"]} <= {"symptoms", "causes", "monitoring", "consult_expert"}, name
                assert not any(p["section"] in ("Treatment", "Prevention", "Crop Management", "Immediate Action") for p in a["evidence"]["passages"]), name
                assert "recommendations" not in a, name
                for c in a["uncertain"]["candidate_comparison"]:
                    assert "treatment" not in c and c["confirmed"] is False

    def test_uncertain_result_explains_why_and_what_to_do_without_a_diagnosis(self, results):
        u = results["field_models_disagree"]["uncertain"]
        assert u["why"] and u["additional_photographs_needed"] and len(u["safe_plant_care"]) >= 3
        assert any("chemical" in s.lower() for s in u["safe_plant_care"])
        assert not any(w in " ".join(u["safe_plant_care"]).lower() for w in (" ml", " ppm", "per acre", "spray with"))

    # ---------------------------------------------------------------- rejected / unsupported
    @pytest.mark.parametrize("key,state", [("field_unsupported_crop", {"UNSUPPORTED_CROP", "OUT_OF_DISTRIBUTION"}), ("field_non_plant", {"NON_PLANT_IMAGE"}),
                                           ("field_out_of_distribution", {"OUT_OF_DISTRIBUTION", "UNSUPPORTED_CROP"})])
    def test_unsupported_and_irrelevant_images_are_rejected_without_a_diagnosis(self, results, key, state):
        a = results[key]
        assert a["status"] == "REJECTED" and a["state"] in state
        assert a["candidate"] is None and a["models"] == [] and a["visual_references"] == []
        assert a["verification"]["rag_verification_status"] == "not_applicable"
        assert "recommendations" not in a and "evidence" not in a and a["guidance"]

    def test_poor_quality_photographs_are_rejected(self, real):
        _, c = real
        base = Image.open(ROOT / LAB["confirmed_disease"]).convert("RGB")
        cases = {"blurred": base.filter(ImageFilter.GaussianBlur(25)), "dark": ImageEnhance.Brightness(base).enhance(0.03), "tiny": base.resize((80, 80))}          # >= 64 px passes upload validation, < 96 px fails the quality gate
        for name, img in cases.items():
            buf = io.BytesIO()
            img.save(buf, "JPEG")
            r = analyze(c, buf.getvalue())
            a = r.get_json()["data"]
            assert r.status_code == 200 and a["status"] == "REJECTED" and a["state"] == "LOW_QUALITY_IMAGE", name
            assert a["candidate"] is None and a["models"] == []

    def test_blank_and_non_image_uploads_are_refused(self, real):
        _, c = real
        r = analyze(c, b"not an image at all", filename="x.jpg")
        assert r.status_code == 400 and r.get_json()["success"] is False
        r = c.post("/api/disease/analyze", data={}, content_type="multipart/form-data", headers=CID)
        assert r.status_code == 400
        a = analyze(c, make_image_bytes((400, 400), (255, 255, 255)).read()).get_json()["data"]
        assert a["status"] == "REJECTED" and a["candidate"] is None

    # ---------------------------------------------------------------- the three notions of accuracy / honesty
    def test_accuracy_notions_are_kept_separate(self, results):
        ctx = results["lab_confirmed_disease"]["accuracy_context"]
        assert {"model_evaluation_accuracy", "external_field_evaluation", "this_image", "distinguish"} <= set(ctx)
        assert all(m["value"] > 0.99 and "PlantVillage" in m["split"] for m in ctx["model_evaluation_accuracy"])
        ext = ctx["external_field_evaluation"]
        assert ext["available"] and ext["primary_model_accuracy"]["rate"] < 0.95 and ext["target_95_percent_reached"] is False
        assert "prediction_confidence" in ctx["this_image"] and "accuracy" not in ctx["this_image"] and "predicted class" in ctx["this_image"]["meaning"]
        assert len(ctx["distinguish"]) == 3
        blob = json.dumps(results["lab_confirmed_disease"]["verification"]).lower()
        assert "weights" not in blob and "retrain" not in blob

    def test_external_evaluation_endpoint_reports_the_measured_numbers(self, real):
        _, c = real
        d = c.get("/api/model/external-evaluation").get_json()["data"]
        disk = json.load(open(ROOT / "ml/reports/field/external_eval.json", encoding="utf-8"))
        assert d["available"] and d["pooled_field_test"]["accuracy_overall_primary_model"] == disk["pooled_field_test"]["accuracy_overall_primary_model"]
        assert "confusion_matrix" not in d["pooled_field_test"] and "per_class" not in d["pooled_field_test"]
        full = c.get("/api/model/external-evaluation?detail=1").get_json()["data"]
        assert "confusion_matrix" in full["pooled_field_test"] and "per_class" in full["pooled_field_test"]

    def test_history_is_saved_only_for_confirmed_results(self, real):
        _, c = real
        hid = {"X-Client-Id": "analysis-history-client"}
        analyze(c, FIELD["models_disagree"], headers=hid)
        assert c.get("/api/history", headers=hid).get_json()["data"]["items"] == []
        r = analyze(c, LAB["confirmed_disease"], headers=hid).get_json()["data"]
        assert r["history_saved"] is True
        items = c.get("/api/history", headers=hid).get_json()["data"]["items"]
        assert len(items) == 1 and items[0]["raw_label"] == "Tomato___Early_blight"

    def test_explanation_heatmap_is_optional(self, real):
        _, c = real
        a = analyze(c, LAB["confirmed_disease"], extra={"explain": "true"}).get_json()["data"]
        assert "explanation" in a

    # ---------------------------------------------------------------- feedback integration
    def test_feedback_for_an_uncertain_analysis_is_stored_pending_and_changes_nothing(self, real, results):
        app, c = real
        hashes = {k: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for k, p in
                  (("cnn", "ml/cnn/runs/cnn_v1/best.pt"), ("mnv2", "ml/mobilenet/runs/mnv2_v1/best.pt"))}
        a = results["field_all_agree_but_wrong"]
        r = c.post("/api/feedback", data={"analysis_id": a["analysis_id"], "claimed_label": "Tomato___Leaf_Mold", "note": "it is leaf mold", "consent_store_image": "true",
                                          "image": (io.BytesIO((ROOT / FIELD["all_agree_but_wrong"]).read_bytes()), "x.jpg")},
                   content_type="multipart/form-data", headers=CID)
        assert r.status_code == 201, r.get_json()
        d = r.get_json()["data"]
        assert d["status"] == "pending" and d["image_stored"] is True and "does not change any model" in d["message"]
        row = app.extensions["plantify"]["feedback"].get(d["id"])
        assert row["predicted_label"] == "Tomato___Late_blight" and row["status"] == "pending" and row["verified_label"] is None
        assert json.loads(row["model_predictions_json"])["vit"] == "Tomato___Late_blight"
        assert c.get("/api/feedback", headers=CID).get_json()["data"]["items"][0]["status"] == "pending"
        again = c.post("/api/feedback", data={"analysis_id": a["analysis_id"], "claimed_label": "Tomato___Late_blight"}, headers=CID)
        assert again.status_code == 400 and again.get_json()["error"]["code"] == "not_a_correction"
        assert {k: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for k, p in
                (("cnn", "ml/cnn/runs/cnn_v1/best.pt"), ("mnv2", "ml/mobilenet/runs/mnv2_v1/best.pt"))} == hashes

    def test_rejected_analyses_cannot_be_disputed_because_no_diagnosis_was_made(self, real, results):
        _, c = real
        r = c.post("/api/feedback", data={"analysis_id": results["field_non_plant"]["analysis_id"], "claimed_label": "Tomato___Late_blight"}, headers=CID)
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "unknown_analysis"

    def test_health_reports_the_image_aware_analysis(self, real):
        _, c = real
        h = c.get("/api/health").get_json()["data"]["image_aware_analysis"]
        assert h["available"] is True and h["needs_external_api_key"] is False and h["primary_model"] == "vit" and "Qdrant" in h["vector_database"]
