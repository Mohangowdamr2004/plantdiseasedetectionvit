"""
The multimodal AI layer: photograph analysis (backend/services/vision_service.py), the vision chat (vision_chat.py) and the /api/ai/* routes.

NO REAL PROVIDER IS CALLED HERE. Every model reply is scripted by FakeVision, so these tests prove the plumbing, privacy, consent, limits, labelling, comparison logic and the
protection of the ML result. They say NOTHING about how well a real model reads leaves; that is measured separately (scripts/check_vision_live.py, scripts/vision_eval).
"""

import io
import json
import logging

import pytest
from PIL import Image

from backend.routes import ai_routes, chatbot_routes
from backend.services.assistant_service import AssistantService
from backend.services.disease_links import DiseaseLinks
from backend.services.llm_service import AnthropicProvider, LLMError, LLMResult, LLMSettings, OpenAICompatibleProvider
from backend.services.vision_chat import VisionChat
from backend.services.vision_service import (CONSENT_VERSION, ChatImageStore, VisionEngine, VisionService, VisionSettings, compare, match_label, ml_summary, normalise_assessment,
                                             parse_json_object, prepare_image)
from tests.auth_helpers import make_app, register
from tests.test_v7_insights import ROOT, fake_result, stack, uid_of  # noqa: F401  (stack is a fixture)

SECRET = "sk-test-VISIONSECRET-0123456789abcdef"
ENV_ON = {"PLANTIFY_VISION_ENABLED": "1", "PLANTIFY_VISION_MODEL": "gpt-4.1-mini"}
LLM = LLMSettings(provider="openai_compatible", api_key=SECRET, model="gpt-4.1-mini", base_url="https://api.openai.com/v1")


def good_json(**over):
    d = {"is_plant_leaf": "yes", "crop_guess": "Tomato",
         "image_quality": {"overall": "good", "lighting": "good", "focus": "sharp", "background": "plain", "leaf_clearly_visible": True, "multiple_leaves": False, "issues": []},
         "overall_impression": "signs_of_disease",
         "visible_symptoms": [{"symptom": "dark brown spots with concentric rings", "location": "lower leaf", "severity": "moderate"}],
         "possible_conditions": [{"name": "Early blight", "category": "fungal", "visual_evidence": "concentric target rings with a yellow halo", "plantify_class": "Tomato___Early_blight"}],
         "closest_plantify_class": "Tomato___Early_blight", "alternative_explanations": ["Septoria leaf spot"], "sufficient_for_assessment": True,
         "uncertainty": {"level": "moderate", "explanation": "Several spot diseases look alike."}, "additional_information_needed": ["A photo of the leaf underside"],
         "summary": "Brown ringed spots on a lower tomato leaf."}
    d.update(over)
    return d


class FakeVision:
    name, model = "openai_compatible", "gpt-4.1-mini"

    def __init__(self, reply=None):
        self.reply, self.calls = reply if reply is not None else json.dumps(good_json()), []

    def complete(self, system, messages, max_tokens, json_mode=False):
        self.calls.append({"system": system, "messages": messages, "max_tokens": max_tokens, "json_mode": json_mode})
        r = self.reply(self.calls[-1]) if callable(self.reply) else self.reply
        if isinstance(r, Exception):
            raise r
        return LLMResult(r if isinstance(r, str) else json.dumps(r), self.model, 1500, 400)


def jpeg(size=(400, 300), exif=False, color=(40, 140, 60)):
    im = Image.new("RGB", size, color)
    for x in range(0, size[0], 20):                       # some structure so the encoder has something to do
        for y in range(0, size[1], 20):
            im.putpixel((x, y), (200, 30, 30))
    buf = io.BytesIO()
    kw = {}
    if exif:
        e = Image.Exif()
        e[0x010F] = "SecretCamMaker"
        e[0x0110] = "SecretCamModel"
        kw["exif"] = e
    im.save(buf, "JPEG", quality=90, **kw)
    return buf.getvalue()


def upload(cl, path, data=None, **form):
    f = {"image": (io.BytesIO(data or jpeg()), "leaf.jpg")}
    f.update(form)
    return cl.req("POST", path, data=f, content_type="multipart/form-data")


def images_in(call):
    out = []
    for m in call["messages"]:
        if isinstance(m["content"], list):
            out += [p for p in m["content"] if p.get("type") == "image"]
    return out


def user_text(call):
    """Only what the USER side of the request carries (the fixed system prompt names the tags itself)."""
    return all_text({"system": "", "messages": call["messages"]})


def all_text(call):
    parts = [call["system"]]
    for m in call["messages"]:
        if isinstance(m["content"], str):
            parts.append(m["content"])
        else:
            parts += [p.get("text", "") for p in m["content"] if p.get("type") == "text"]
    return "\n".join(parts)


def build(tmp_path, stack, reply=None, share=False, env=None, clock=None):
    app = make_app(tmp_path)
    provider = FakeVision(reply)
    settings = VisionSettings.from_env({**ENV_ON, "PLANTIFY_VISION_REQUESTS_PER_MINUTE": "100", **(env or {})}, LLM)
    assert settings.enabled, settings.problem
    svc = VisionService(settings, VisionEngine(settings, provider))
    if clock:
        svc.images = ChatImageStore(settings.retention_minutes * 60, settings.max_stored_per_user, clock=clock)
    svc.bind(app.extensions["plantify_auth"].db)
    assistant = AssistantService(stack["chatbot"], stack["care"], None, stack["kb"], None)
    app.extensions["plantify"] = {**stack, "assistant": assistant, "general_model": None, "llm_assistant": None, "vision": svc, "vision_chat": VisionChat(svc, LLM, share)}
    app.register_blueprint(ai_routes.bp)
    app.register_blueprint(chatbot_routes.bp)
    alice, bob = register(app, "alice@example.com", name="Alice Green"), register(app, "bob@example.com", name="Bob Brown")
    return app, alice, bob, provider, svc


def consent(cl):
    r = cl.post("/api/ai/consent", {"accept": True, "version": CONSENT_VERSION})
    assert r.status_code == 200, r.get_json()


def save_pred(app, cl, **kw):
    return app.extensions["plantify_auth"].data.save_prediction(uid_of(cl), fake_result(**kw), 100.0)


def pred_row(app, pid):
    db = app.extensions["plantify_auth"].db
    r = db.one("SELECT * FROM user_predictions WHERE id=?", (pid,))
    return dict(r)


# =============================================================================================================== 1. configuration: separate switches, nothing assumed
class TestConfiguration:
    def test_off_by_default_even_with_a_provider_configured(self):
        s = VisionSettings.from_env({}, LLM)
        assert s.enabled is False and s.problem == ""
        assert VisionSettings.from_env({"PLANTIFY_VISION_MODEL": "gpt-4.1-mini"}, LLM).enabled is False            # a model name alone does not switch it on

    def test_needs_a_provider_and_an_explicit_vision_model(self):
        assert "no provider" in VisionSettings.from_env({"PLANTIFY_VISION_ENABLED": "1"}, LLMSettings()).problem
        s = VisionSettings.from_env({"PLANTIFY_VISION_ENABLED": "1"}, LLM)
        assert not s.enabled and "never assumed to accept images" in s.problem               # the text model (gpt-4.1-mini) is NOT reused implicitly

    @pytest.mark.parametrize("model,ok", [("gpt-4.1-mini", True), ("gpt-4o", True), ("gpt-4o-mini", True), ("gpt-5-mini", True), ("claude-sonnet-5-5", True), ("o3", True),
                                          ("gpt-3.5-turbo", False), ("o1-mini", False), ("text-embedding-3-small", False), ("llama3", False)])
    def test_only_known_image_capable_models_switch_it_on(self, model, ok):
        s = VisionSettings.from_env({"PLANTIFY_VISION_ENABLED": "1", "PLANTIFY_VISION_MODEL": model}, LLM)
        assert s.enabled is ok and (ok or "not on the known image-capable list" in s.problem)

    def test_a_local_server_may_override_the_list_but_a_remote_one_may_not(self):
        local = LLMSettings(provider="openai_compatible", model="m", base_url="http://localhost:11434/v1")
        env = {"PLANTIFY_VISION_ENABLED": "1", "PLANTIFY_VISION_MODEL": "llava", "PLANTIFY_VISION_ASSUME_CAPABLE": "1"}
        assert VisionSettings.from_env(env, local).enabled and not VisionSettings.from_env(env, LLM).enabled

    def test_limits_have_documented_defaults_and_come_from_the_environment(self):
        s = VisionSettings.from_env(ENV_ON, LLM)
        assert (s.max_edge, s.rpm_per_user, s.daily_per_user, s.daily_total, s.max_images_per_message, s.detail) == (1024, 6, 15, 150, 2, "auto")
        s = VisionSettings.from_env({**ENV_ON, "PLANTIFY_VISION_MAX_EDGE": "640", "PLANTIFY_VISION_DAILY_PER_USER": "3", "PLANTIFY_VISION_DETAIL": "low", "PLANTIFY_VISION_DAILY_TOTAL": "7"}, LLM)
        assert (s.max_edge, s.daily_per_user, s.detail, s.daily_total) == (640, 3, "low", 7)
        assert VisionSettings.from_env({**ENV_ON, "PLANTIFY_VISION_DETAIL": "ultra"}, LLM).detail == "auto"

    def test_the_text_chatbot_ai_has_its_own_switch(self):
        from backend.services.llm_service import LLMEngine
        env = {"PLANTIFY_LLM_PROVIDER": "openai_compatible", "PLANTIFY_LLM_API_KEY": SECRET, "PLANTIFY_LLM_MODEL": "gpt-4.1-mini", "PLANTIFY_LLM_TEXT_ENABLED": "0"}
        s = LLMSettings.from_env(env)
        assert s.enabled and not s.text_on and LLMEngine.from_settings(s) is None and s.public()["enabled"] is False
        assert VisionSettings.from_env({**ENV_ON}, s).enabled                                   # the image analysis still works with the text AI off
        assert LLMEngine.from_settings(LLMSettings.from_env({**env, "PLANTIFY_LLM_TEXT_ENABLED": "1"})) is not None

    def test_history_sharing_is_a_third_independent_switch_that_is_off_by_default(self):
        assert LLMSettings.from_env({"PLANTIFY_LLM_API_KEY": SECRET}).share_user_data is False

    def test_settings_never_print_the_key(self):
        s = VisionSettings.from_env(ENV_ON, LLM)
        assert SECRET not in repr(s) and SECRET not in str(s) and SECRET not in repr(s.llm)


# =============================================================================================================== 2. providers: how the photograph travels
class TestProviders:
    def test_openai_body_carries_a_data_uri_image_and_json_mode(self):
        seen = {}

        def post(url, headers, body, timeout):
            seen.update(url=url, headers=headers, body=body)
            return 200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1200, "completion_tokens": 80}, "model": "gpt-4.1-mini-2025-04-14"}

        p = OpenAICompatibleProvider(LLM, post=post)
        res = p.complete("sys", [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "media_type": "image/jpeg", "data": "QUJD", "detail": "low"}]}], 500, json_mode=True)
        parts = seen["body"]["messages"][1]["content"]
        assert parts[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD", "detail": "low"}}
        assert seen["body"]["response_format"] == {"type": "json_object"} and seen["url"] == "https://api.openai.com/v1/chat/completions"
        assert res.input_tokens == 1200 and res.output_tokens == 80

    def test_text_only_messages_are_sent_unchanged(self):
        seen = {}
        p = OpenAICompatibleProvider(LLM, post=lambda u, h, b, t: (seen.update(b=b) or (200, {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})))
        p.complete("sys", [{"role": "user", "content": "plain"}], 100)
        assert seen["b"]["messages"][1] == {"role": "user", "content": "plain"} and "response_format" not in seen["b"]

    def test_a_server_that_rejects_response_format_is_asked_again_without_it(self):
        bodies = []

        def post(u, h, b, t):
            bodies.append(dict(b))
            return (400, {}) if "response_format" in b else (200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})

        OpenAICompatibleProvider(LLM, post=post).complete("s", [{"role": "user", "content": "x"}], 50, json_mode=True)
        assert len(bodies) == 2 and "response_format" not in bodies[1]

    def test_anthropic_gets_base64_image_blocks(self):
        class C:
            class messages:                                   # noqa: N801
                @staticmethod
                def create(**kw):
                    C.kw = kw
                    from types import SimpleNamespace as N
                    return N(content=[N(type="text", text="{}")], usage=N(input_tokens=5, output_tokens=2), stop_reason="end_turn", model="claude-sonnet-5-5")

        p = AnthropicProvider(LLMSettings(provider="anthropic", api_key=SECRET, model="claude-sonnet-5-5"), client=C)
        p.complete("s", [{"role": "user", "content": [{"type": "text", "text": "t"}, {"type": "image", "media_type": "image/jpeg", "data": "QUJD"}]}], 100, json_mode=True)
        blocks = C.kw["messages"][0]["content"]
        assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}

    @pytest.mark.parametrize("status,kind", [(401, "auth"), (404, "model"), (429, "rate_limit"), (500, "provider"), (400, "invalid")])
    def test_provider_errors_become_fixed_kinds(self, status, kind):
        with pytest.raises(LLMError) as e:
            OpenAICompatibleProvider(LLM, post=lambda *a: (status, {"error": {"message": "secret " + SECRET}})).complete("s", [{"role": "user", "content": "x"}], 10)
        assert e.value.kind == kind and SECRET not in str(e.value) and SECRET not in e.value.reason

    def test_a_timeout_is_unreachable(self):
        def boom(*a):
            raise TimeoutError(SECRET)
        with pytest.raises(LLMError) as e:
            OpenAICompatibleProvider(LLM, post=boom).complete("s", [{"role": "user", "content": "x"}], 10)
        assert e.value.kind == "unreachable" and SECRET not in repr(e.value)


# =============================================================================================================== 3. image preparation + retention
class TestImages:
    def test_reencoding_removes_exif_and_limits_the_long_edge(self):
        src = Image.open(io.BytesIO(jpeg((1600, 1200), exif=True)))
        assert b"SecretCam" in jpeg((1600, 1200), exif=True)
        data, w, h = prepare_image(src, 1024, 85)
        assert max(w, h) == 1024 and (w, h) == (1024, 768) and b"SecretCam" not in data and b"Exif" not in data[:200]

    def test_a_small_image_is_not_enlarged(self):
        assert prepare_image(Image.new("RGB", (300, 200)), 1024, 85)[1:] == (300, 200)

    def test_store_is_owner_bound_expiring_and_bounded(self):
        t = [1000.0]
        st = ChatImageStore(ttl_seconds=60, max_per_user=2, clock=lambda: t[0])
        a1 = st.put("alice", b"1", 1, 1)
        assert st.get("alice", a1)["data"] == b"1" and st.get("bob", a1) is None
        a2, a3 = st.put("alice", b"2", 1, 1), st.put("alice", b"3", 1, 1)
        assert st.get("alice", a1) is None and st.count("alice") == 2                         # the oldest made room
        t[0] += 61
        assert st.get("alice", a2) is None and st.count() == 0                               # expired
        x = st.put("alice", b"x", 1, 1)
        assert st.delete("bob", x) is False and st.delete("alice", x) is True
        st.put("alice", b"y", 1, 1)
        assert st.purge_user("alice") == 1 and st.count() == 0


# =============================================================================================================== 4. normalising what the model says
class TestNormalise:
    def test_a_clean_answer_is_kept(self):
        a = normalise_assessment(good_json())
        assert a["closest_plantify_class"] == "Tomato___Early_blight" and a["sufficient_for_assessment"] and a["uncertainty"]["level"] == "moderate"

    def test_an_unknown_class_name_is_not_guessed(self):
        assert match_label("Tomato blight") is None and match_label("Tomato early blight") == "Tomato___Early_blight" and match_label("Tomato___Early_blight") == "Tomato___Early_blight" and match_label("none") is None
        a = normalise_assessment(good_json(closest_plantify_class="Tomato___Blossom_end_rot"))
        assert a["closest_plantify_class"] is None

    def test_an_insufficient_photo_never_carries_a_class(self):
        a = normalise_assessment(good_json(sufficient_for_assessment=False))
        assert a["closest_plantify_class"] is None and a["uncertainty"]["level"] != "low"
        assert normalise_assessment(good_json(is_plant_leaf="no"))["sufficient_for_assessment"] is False

    def test_confidence_percentages_links_and_markdown_are_removed(self):
        a = normalise_assessment(good_json(summary="I am 92% confident this is early blight. See https://x.example/a for **details**.",
                                           uncertainty={"level": "low", "explanation": "probability 85% of fungal cause"}))
        assert "92" not in a["summary"] and "http" not in a["summary"] and "**" not in a["summary"] and "85" not in a["uncertainty"]["explanation"]

    def test_the_schema_has_no_numeric_confidence_field(self):
        a = normalise_assessment(good_json(confidence=0.97, probability=0.9))
        assert not any("confidence" in k or "probab" in k for k in a)

    def test_dosages_are_withheld(self):
        a = normalise_assessment(good_json(summary="Spray fungicide at 5 ml per litre weekly."))
        assert a["summary"] == "" and a["withheld_dosage_text"]

    def test_garbage_fields_are_clipped_and_typed(self):
        a = normalise_assessment({"possible_conditions": "no", "visible_symptoms": [1, {"symptom": "x" * 900}], "image_quality": 5, "overall_impression": "weird", "uncertainty": "high"})
        assert a["overall_impression"] == "unclear" and a["possible_conditions"] == [] and len(a["visible_symptoms"][0]["symptom"]) <= 120 and a["sufficient_for_assessment"] is False

    def test_parse_accepts_fenced_json_and_rejects_prose(self):
        assert parse_json_object("```json\n{\"a\": 1}\n```") == {"a": 1} and parse_json_object("Sure! {\"a\": 2} Hope it helps")["a"] == 2
        with pytest.raises(LLMError) as e:
            parse_json_object("I cannot see the image.")
        assert e.value.kind == "malformed"


# =============================================================================================================== 5. the comparison is computed by code
def ml_of(label="Tomato___Early_blight", tier="CONFIRMED", **kw):
    crop, _, dis = label.partition("___")
    return ml_summary(fake_result(label=label, crop=crop, disease=dis.replace("_", " "), healthy=dis == "healthy", tier=tier, **kw))


def ai_of(**over):
    return normalise_assessment(good_json(**over))


class TestComparison:
    def test_same_class_agrees_but_is_not_called_a_confirmation(self):
        c = compare(ml_of(), ai_of())
        assert c["verdict"] == "agree" and c["agrees"] is True and "not a confirmation" in " ".join(c["explanation"]).lower()

    def test_same_crop_other_disease_is_partial(self):
        c = compare(ml_of("Tomato___Late_blight"), ai_of())
        assert c["verdict"] == "partial" and c["agrees"] is False and c["next_steps"]

    def test_healthy_versus_diseased_is_a_disagreement(self):
        c = compare(ml_of("Tomato___healthy"), ai_of())
        assert c["verdict"] == "disagree" and "healthy" in c["headline"]

    def test_different_crops_disagree(self):
        assert compare(ml_of("Potato___Early_blight"), ai_of())["verdict"] == "disagree"

    def test_an_insufficient_photo_is_reported_as_such(self):
        c = compare(ml_of(), ai_of(sufficient_for_assessment=False, additional_information_needed=["a sharper photo"]))
        assert c["verdict"] == "insufficient" and c["agrees"] is None and any("sharp" in s for s in c["next_steps"])

    def test_a_plant_outside_the_supported_crops(self):
        c = compare(ml_of(), ai_of(crop_guess="Rose", closest_plantify_class="none"))
        assert c["verdict"] == "ai_outside_scope" and "36 classes" in " ".join(c["explanation"])

    def test_no_ml_class_is_not_a_disagreement(self):
        r = fake_result(rejected=True)
        c = compare(ml_summary(r), ai_of())
        assert c["verdict"] == "ml_no_result" and c["agrees"] is None
        assert compare(None, ai_of())["verdict"] == "ml_no_result"

    def test_an_unconfirmed_ml_tier_is_mentioned(self):
        assert any("not confirmed" in e for e in compare(ml_of(tier="UNCERTAIN"), ai_of())["explanation"])

    def test_no_numeric_score_is_produced(self):
        c = compare(ml_of(), ai_of())
        assert not any(isinstance(v, float) for v in c.values()) and "%" not in json.dumps(c)

    def test_the_ml_summary_is_a_pure_read(self):
        r = fake_result()
        before = json.dumps(r, sort_keys=True)
        ml_summary(r)
        compare(ml_summary(r), ai_of())
        assert json.dumps(r, sort_keys=True) == before


# =============================================================================================================== 6. /api/ai/status + consent
class TestConsentAndStatus:
    def test_status_names_the_model_but_never_the_key_or_endpoint(self, tmp_path, stack):
        app, alice, _, _, _ = build(tmp_path, stack)
        body = alice.get("/api/ai/status").get_data(as_text=True)
        d = json.loads(body)["data"]
        assert d["image"]["enabled"] and d["image"]["model"] == "gpt-4.1-mini" and d["image"]["consent"]["granted"] is False
        assert d["history_sharing"]["enabled"] is False and "api.openai.com" not in body and SECRET not in body and d["image"]["consent_notice"]["version"] == CONSENT_VERSION

    def test_anonymous_visitors_see_status_without_personal_fields(self, tmp_path, stack):
        app, *_ = build(tmp_path, stack)
        d = app.test_client().get("/api/ai/status").get_json()["data"]
        assert d["signed_in"] is False and "consent" not in d["image"]

    def test_no_photograph_is_sent_without_consent(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack)
        r = upload(alice, "/api/ai/vision/analyze")
        assert r.status_code == 403 and r.get_json()["error"]["code"] == "consent_required" and provider.calls == []
        assert upload(alice, "/api/ai/chat-images").status_code == 403 and provider.calls == []

    def test_consent_must_be_explicit_and_for_the_current_text(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        assert alice.post("/api/ai/consent", {"accept": True}).status_code == 400
        assert alice.post("/api/ai/consent", {"accept": True, "version": "old"}).status_code == 400
        assert alice.post("/api/ai/consent", {"accept": "yes", "version": CONSENT_VERSION}).status_code == 400
        assert alice.get("/api/ai/consent").get_json()["data"]["consent"]["granted"] is False

    def test_consent_is_per_user(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack)
        consent(alice)
        assert upload(alice, "/api/ai/vision/analyze").status_code == 200
        assert upload(bob, "/api/ai/vision/analyze").status_code == 403 and len(provider.calls) == 1

    def test_withdrawing_consent_stops_the_next_call_and_deletes_held_photographs(self, tmp_path, stack):
        app, alice, _, provider, svc = build(tmp_path, stack)
        consent(alice)
        iid = upload(alice, "/api/ai/chat-images").get_json()["data"]["image_id"]
        assert svc.images.count() == 1
        d = alice.delete("/api/ai/consent").get_json()["data"]
        assert d["images_deleted"] == 1 and svc.images.count() == 0
        assert upload(alice, "/api/ai/vision/analyze").status_code == 403 and alice.get(f"/api/ai/chat-images/{iid}").status_code == 404 and provider.calls == []

    def test_a_newer_consent_text_invalidates_an_older_consent(self, tmp_path, stack):
        app, alice, _, _, svc = build(tmp_path, stack)
        consent(alice)
        db = app.extensions["plantify_auth"].db
        with db.tx() as c:
            c.execute("UPDATE ai_consents SET version='older'")
        assert svc.consent.status(uid_of(alice)) == {"granted": False, "version": CONSENT_VERSION, "granted_at": None, "needs_renewal": True}

    def test_disabled_vision_answers_503_and_calls_nothing(self, tmp_path, stack):
        app, alice, _, provider, svc = build(tmp_path, stack)
        object.__setattr__(svc.settings, "enabled", False) if False else None
        app.extensions["plantify"]["vision"] = VisionService.from_env({}, LLM).bind(app.extensions["plantify_auth"].db)
        assert upload(alice, "/api/ai/vision/analyze").status_code == 503 and provider.calls == []
        assert alice.get("/api/ai/status").get_json()["data"]["image"]["enabled"] is False


# =============================================================================================================== 7. the photograph analysis end to end
class TestAnalyze:
    def test_three_separate_sections_and_the_ml_row_is_untouched(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        before = pred_row(app, pid)
        d = upload(alice, "/api/ai/vision/analyze", prediction_id=pid).get_json()["data"]
        assert pred_row(app, pid) == before                                             # the original ML prediction is byte-for-byte what it was
        assert d["ml_result"]["raw_label"] == "Tomato___Early_blight" and d["ml_result"]["tier_key"] == "CONFIRMED"
        assert d["ai_assessment"]["closest_plantify_class"] == "Tomato___Early_blight" and d["comparison"]["verdict"] == "agree"
        assert set(d["provenance"]) == {"ml_result", "ai_assessment", "knowledge"} and "opinion" in d["provenance"]["ai_assessment"]
        assert d["knowledge"]["ml_class"]["document"] and d["knowledge"]["ml_class"]["sections"] and d["knowledge"]["ai_class"] is None
        assert "confidence" not in json.dumps(d["ai_assessment"]).lower().replace("no confidence", "")
        assert d["usage"]["input_tokens"] == 1500 and d["usage"]["estimated_cost_usd"] > 0

    def test_the_model_sees_class_names_but_no_scores_and_nothing_about_the_user(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", data=jpeg(exif=True), prediction_id=pid)
        call = provider.calls[0]
        text = all_text(call)
        assert "<ml_context>" in text and "Tomato — Early blight" in text and "ViT-B/16" in text
        for private in ("Alice", "Green", "alice@example.com", "alice", uid_of(alice), pid, "leaf.jpg", SECRET, "0.95", "95"):
            assert private not in text, private
        img = images_in(call)[0]
        import base64
        raw = base64.b64decode(img["data"])
        assert raw[:2] == b"\xff\xd8" and b"SecretCam" not in raw                         # re-encoded JPEG without metadata
        assert call["json_mode"] is True and call["max_tokens"] == 1100

    def test_a_blind_assessment_can_be_requested(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice, label="Tomato___Late_blight", crop="Tomato", disease="Late blight")
        d = upload(alice, "/api/ai/vision/analyze", prediction_id=pid, use_ml_context="false").get_json()["data"]
        assert "<ml_context>" not in user_text(provider.calls[0]) and d["with_ml_context"] is False
        assert d["comparison"]["verdict"] == "partial" and d["ml_result"]["raw_label"] == "Tomato___Late_blight"

    def test_disagreement_is_reported_not_resolved(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, reply=json.dumps(good_json(closest_plantify_class="Tomato___Septoria_leaf_spot")))
        consent(alice)
        pid = save_pred(app, alice)
        d = upload(alice, "/api/ai/vision/analyze", prediction_id=pid).get_json()["data"]
        assert d["comparison"]["verdict"] == "partial" and d["ml_result"]["raw_label"] == "Tomato___Early_blight"
        assert d["knowledge"]["ai_class"]["label"] == "Tomato___Septoria_leaf_spot"          # verified text for BOTH classes is offered

    def test_an_insufficient_photo_is_an_allowed_answer(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, reply=json.dumps(good_json(sufficient_for_assessment=False, overall_impression="unclear", possible_conditions=[])))
        consent(alice)
        d = upload(alice, "/api/ai/vision/analyze", prediction_id=save_pred(app, alice)).get_json()["data"]
        assert d["comparison"]["verdict"] == "insufficient" and d["ai_assessment"]["closest_plantify_class"] is None

    def test_a_photo_outside_the_supported_crops(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, reply=json.dumps(good_json(crop_guess="Rose", closest_plantify_class="none", possible_conditions=[])))
        consent(alice)
        d = upload(alice, "/api/ai/vision/analyze", prediction_id=save_pred(app, alice)).get_json()["data"]
        assert d["comparison"]["verdict"] == "ai_outside_scope"

    def test_without_a_saved_detection_there_is_no_ml_result_to_compare(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        consent(alice)
        d = upload(alice, "/api/ai/vision/analyze").get_json()["data"]
        assert d["ml_result"] is None and d["comparison"]["verdict"] == "ml_no_result" and "report_id" not in d

    def test_another_users_detection_is_not_found_and_nothing_is_sent(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack)
        consent(bob)
        pid = save_pred(app, alice)
        r = upload(bob, "/api/ai/vision/analyze", prediction_id=pid)
        assert r.status_code == 404 and provider.calls == []

    def test_bad_uploads_are_rejected_before_any_call(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        assert upload(alice, "/api/ai/vision/analyze", data=b"not an image").status_code == 400
        assert alice.req("POST", "/api/ai/vision/analyze", data={}, content_type="multipart/form-data").status_code == 400
        assert upload(alice, "/api/ai/vision/analyze", data=jpeg((20, 20))).status_code == 400
        assert provider.calls == []

    def test_signed_out_callers_get_401(self, tmp_path, stack):
        app, *_, provider, _ = build(tmp_path, stack)
        r = app.test_client().post("/api/ai/vision/analyze")
        assert r.status_code == 401 and provider.calls == []

    def test_the_report_is_saved_and_only_its_owner_can_read_it(self, tmp_path, stack):
        app, alice, bob, _, _ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        rid = upload(alice, "/api/ai/vision/analyze", prediction_id=pid).get_json()["data"]["report_id"]
        saved = alice.get(f"/api/ai/vision/report/{pid}").get_json()["data"]
        assert saved["report_id"] == rid and saved["comparison"]["verdict"] == "agree" and saved["ml_result"]["raw_label"] == "Tomato___Early_blight"
        assert bob.get(f"/api/ai/vision/report/{pid}").status_code == 404
        assert alice.get("/api/ai/vision/report/nope").status_code == 404

    def test_a_second_analysis_replaces_the_first_and_deleting_the_detection_deletes_the_report(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        db = app.extensions["plantify_auth"].db
        assert db.one("SELECT COUNT(*) AS n FROM ai_vision_reports")["n"] == 1
        assert alice.delete(f"/api/me/predictions/{pid}").status_code == 200
        assert db.one("SELECT COUNT(*) AS n FROM ai_vision_reports")["n"] == 0

    def test_the_account_export_lists_consent_and_assessments_but_no_photograph_and_only_for_the_owner(self, tmp_path, stack):
        app, alice, bob, _, _ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", data=jpeg(exif=True), prediction_id=pid)
        mine = alice.get("/api/account/export").get_data(as_text=True)
        d = json.loads(mine)
        assert d["ai_consent"][0]["scope"] == "image_analysis" and d["ai_visual_assessments"][0]["detection_id"] == pid and d["ai_visual_assessments"][0]["comparison"]["verdict"] == "agree"
        assert "base64" not in mine and "SecretCam" not in mine
        other = json.loads(bob.get("/api/account/export").get_data(as_text=True))
        assert other["ai_consent"] == [] and other["ai_visual_assessments"] == []

    def test_no_photograph_is_stored_with_the_report(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        consent(alice)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        db = app.extensions["plantify_auth"].db
        with db.read() as c:
            cols = [r[1] for r in c.execute("PRAGMA table_info(ai_vision_reports)")]
        assert not any("image" in c or "photo" in c or "blob" in c for c in cols)


# =============================================================================================================== 8. failures, limits, fallback
class TestFailuresAndLimits:
    @pytest.mark.parametrize("kind,status", [("rate_limit", 429), ("auth", 502), ("unreachable", 502), ("provider", 502), ("model", 502)])
    def test_provider_failures_are_clean_and_leave_the_ml_result_alone(self, tmp_path, stack, kind, status):
        app, alice, *_ = build(tmp_path, stack, reply=LLMError(kind))
        consent(alice)
        pid = save_pred(app, alice)
        before = pred_row(app, pid)
        r = upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        body = r.get_data(as_text=True)
        assert r.status_code == status and "ML result is unaffected" in body and SECRET not in body and pred_row(app, pid) == before
        assert alice.get(f"/api/ai/vision/report/{pid}").status_code == 404

    def test_an_unreadable_answer_is_a_clean_error(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, reply="I'm sorry, I can't help with that.")
        consent(alice)
        r = upload(alice, "/api/ai/vision/analyze")
        assert r.status_code == 502 and r.get_json()["error"]["code"] == "ai_malformed"

    def test_an_unexpected_exception_in_a_provider_is_contained(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, reply=RuntimeError("boom " + SECRET))
        consent(alice)
        r = upload(alice, "/api/ai/vision/analyze")
        assert r.status_code == 502 and SECRET not in r.get_data(as_text=True) and "boom" not in r.get_data(as_text=True)

    def test_the_daily_per_user_limit(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack, env={"PLANTIFY_VISION_DAILY_PER_USER": "2"})
        consent(alice), consent(bob)
        assert [upload(alice, "/api/ai/vision/analyze").status_code for _ in range(3)] == [200, 200, 429]
        assert upload(bob, "/api/ai/vision/analyze").status_code == 200 and len(provider.calls) == 3

    def test_the_daily_total_limit(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack, env={"PLANTIFY_VISION_DAILY_TOTAL": "1"})
        consent(alice), consent(bob)
        assert upload(alice, "/api/ai/vision/analyze").status_code == 200
        r = upload(bob, "/api/ai/vision/analyze")
        assert r.status_code == 429 and r.get_json()["error"]["details"]["kind"] == "limit_total" and len(provider.calls) == 1

    def test_the_per_minute_limit(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, env={"PLANTIFY_VISION_REQUESTS_PER_MINUTE": "2"})
        consent(alice)
        codes = [upload(alice, "/api/ai/vision/analyze").status_code for _ in range(3)]
        assert codes == [200, 200, 429] and len(provider.calls) == 2

    def test_a_refused_call_does_not_use_up_the_allowance_twice(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack, env={"PLANTIFY_VISION_DAILY_PER_USER": "1"})
        consent(alice)
        assert upload(alice, "/api/ai/vision/analyze").status_code == 200
        assert upload(alice, "/api/ai/vision/analyze").status_code == 429
        assert alice.get("/api/ai/status").get_json()["data"]["image"]["usage_today"]["user"] == 1

    def test_the_key_never_reaches_the_logs(self, tmp_path, stack, caplog):
        app, alice, *_ = build(tmp_path, stack, reply=LLMError("auth"))
        consent(alice)
        with caplog.at_level(logging.DEBUG):
            upload(alice, "/api/ai/vision/analyze")
        assert SECRET not in caplog.text

    def test_the_operator_usage_endpoint_is_admin_only(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        assert alice.get("/api/ai/usage").status_code == 403


# =============================================================================================================== 9. chat photographs: upload, preview, follow-ups, comparisons
def chat(cl):
    return cl.post("/api/me/conversations", {}).get_json()["data"]["id"]


def ask(cl, cid, q, **extra):
    r = cl.post(f"/api/me/conversations/{cid}/messages", {"question": q, **extra})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["data"]["reply"]


def upload_chat(cl):
    r = upload(cl, "/api/ai/chat-images")
    assert r.status_code == 201, r.get_json()
    return r.get_json()["data"]["image_id"]


class TestVisionChat:
    def test_upload_preview_and_owner_only_access(self, tmp_path, stack):
        app, alice, bob, _, _ = build(tmp_path, stack)
        consent(alice)
        iid = upload_chat(alice)
        r = alice.get(f"/api/ai/chat-images/{iid}")
        assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.data[:2] == b"\xff\xd8" and "no-store" in r.headers["Cache-Control"]
        assert bob.get(f"/api/ai/chat-images/{iid}").status_code == 404 and app.test_client().get(f"/api/ai/chat-images/{iid}").status_code == 401
        assert bob.delete(f"/api/ai/chat-images/{iid}").get_json()["data"]["deleted"] is False
        assert alice.delete(f"/api/ai/chat-images/{iid}").get_json()["data"]["deleted"] is True and alice.get(f"/api/ai/chat-images/{iid}").status_code == 404

    def test_a_question_with_a_photograph_goes_to_the_vision_model_and_is_labelled(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply="From the photo: brown ringed spots on the lower leaf. They could fit several fungal problems, so a second photo of the underside would help.")
        consent(alice)
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "Analyse this uploaded leaf", image_ids=[iid])
        assert reply["evidence"]["level"] == "ai_vision" and reply["ai"]["mode"] == "vision" and reply["ai"]["images"] == 1 and reply["ai_status"]["state"] == "used"
        assert "AI visual interpretation" in reply["evidence"]["label"] and any("not a confirmed diagnosis" in n for n in reply["notes"])
        assert len(images_in(provider.calls[0])) == 1 and provider.calls[0]["json_mode"] is False

    def test_follow_up_questions_reuse_the_held_photograph_and_the_conversation(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply="Brown spots.")
        consent(alice)
        iid, cid = upload_chat(alice), chat(alice)
        ask(alice, cid, "What do you see on this leaf?", image_ids=[iid])
        ask(alice, cid, "Why is this happening?", image_ids=[iid])
        second = provider.calls[1]
        assert len(images_in(second)) == 1                                              # no second upload was needed
        texts = [m["content"] for m in second["messages"] if isinstance(m["content"], str)]
        assert any("What do you see on this leaf?" in t for t in texts)                 # the conversation so far is context

    def test_two_photographs_can_be_compared(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply="Image 1 shows rings, Image 2 shows yellowing only.")
        consent(alice)
        a, b = upload_chat(alice), upload_chat(alice)
        reply = ask(alice, chat(alice), "Compare these two leaves", image_ids=[a, b])
        assert reply["ai"]["images"] == 2 and len(images_in(provider.calls[0])) == 2
        labels = [p["text"] for p in provider.calls[0]["messages"][-1]["content"] if p.get("type") == "text"]
        assert "Image 1:" in labels and "Image 2:" in labels

    def test_more_than_the_allowed_number_of_photographs_is_trimmed(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, env={"PLANTIFY_VISION_MAX_IMAGES": "1", "PLANTIFY_VISION_MAX_STORED_IMAGES": "4"})
        consent(alice)
        ids = [upload_chat(alice), upload_chat(alice)]
        ask(alice, chat(alice), "Compare", image_ids=ids)
        assert len(images_in(provider.calls[0])) == 1

    def test_someone_elses_image_id_is_indistinguishable_from_an_expired_one(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack)
        consent(alice), consent(bob)
        iid = upload_chat(alice)
        reply = ask(bob, chat(bob), "What is on this leaf?", image_ids=[iid])
        assert reply["ai_status"]["state"] == "image_expired" and provider.calls == []

    def test_an_expired_photograph_asks_for_a_new_upload(self, tmp_path, stack):
        t = [0.0]
        app, alice, _, provider, _ = build(tmp_path, stack, clock=lambda: t[0])
        consent(alice)
        iid = upload_chat(alice)
        t[0] += 31 * 60
        reply = ask(alice, chat(alice), "And now?", image_ids=[iid])
        assert reply["ai_status"]["state"] == "image_expired" and "upload it again" in reply["ai_status"]["message"] and provider.calls == []

    def test_withdrawn_consent_blocks_a_follow_up_even_with_a_held_id(self, tmp_path, stack):
        app, alice, _, provider, svc = build(tmp_path, stack)
        consent(alice)
        iid = upload_chat(alice)
        svc.consent.revoke(uid_of(alice))
        reply = ask(alice, chat(alice), "What is this?", image_ids=[iid])
        assert reply["ai_status"]["state"] == "needs_consent" and provider.calls == []

    def test_the_chat_never_carries_identity_and_records_stay_home_by_default(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, share=False)
        consent(alice)
        save_pred(app, alice)
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "Compare this photo with my previous detection", image_ids=[iid])
        text = all_text(provider.calls[0])
        assert "<records>" not in user_text(provider.calls[0]) and "Alice" not in text and "alice@example.com" not in text and uid_of(alice) not in text and reply["ai"]["used_records"] is False

    def test_with_history_sharing_the_summary_is_de_identified_and_only_for_personal_questions(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack, share=True)
        consent(alice)
        save_pred(app, alice)
        save_pred(app, bob, label="Grape___Black_rot", crop="Grape", disease="Black rot")
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "Compare this photo with my previous detection", image_ids=[iid])
        text = all_text(provider.calls[0])
        assert "<records>" in user_text(provider.calls[0]) and "Early blight" in text and reply["ai"]["used_records"] is True
        for private in ("Alice", "Green", "alice@example.com", uid_of(alice), "Grape", "Black rot"):
            assert private not in text, private
        ask(alice, chat(alice), "What is on this leaf?", image_ids=[iid])
        assert "<records>" not in user_text(provider.calls[1])                           # a question that is not about the user's history sends no history

    def test_explaining_a_disagreement_uses_the_saved_report_and_sends_no_photograph(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply=lambda call: json.dumps(good_json(closest_plantify_class="Tomato___Late_blight")) if call["json_mode"] else
                                           "The ML models and the AI differ because early and late blight can both cause brown spots; the rings favour early blight [S1].")
        consent(alice)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        reply = ask(alice, chat(alice), "Explain why the ML prediction and the visual assessment disagree", report_prediction_id=pid)
        call = provider.calls[1]
        text = all_text(call)
        assert images_in(call) == [] and "<vision_report>" in text and "Tomato — Early blight" in text and "Tomato — Late blight" in text
        assert reply["evidence"]["level"] == "ai_vision_sources" and reply["ai"]["used_report"] is True and reply["sources"] and reply["sources"][0]["evidence_id"]

    def test_a_report_of_another_user_cannot_be_used(self, tmp_path, stack):
        app, alice, bob, provider, _ = build(tmp_path, stack)
        consent(alice), consent(bob)
        pid = save_pred(app, alice)
        upload(alice, "/api/ai/vision/analyze", prediction_id=pid)
        n = len(provider.calls)
        reply = ask(bob, chat(bob), "Explain this", report_prediction_id=pid)
        assert reply["ai_status"]["state"] == "unavailable" and len(provider.calls) == n

    def test_dosages_links_and_confidence_claims_in_the_chat_answer_are_removed_or_withheld(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply="From the photo: spots. I am 90% confident it is blight, see https://evil.example/x for more.")
        consent(alice)
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "What is this?", image_ids=[iid])
        assert "evil.example" not in reply["answer"] and "90%" not in reply["answer"] and "links" in " ".join(reply["notes"]).lower()
        provider.reply = "Spray fungicide at 5 ml per litre every week."
        reply = ask(alice, chat(alice), "What is this?", image_ids=[iid])
        assert reply["ai_status"]["state"] == "withheld" and "5 ml" not in reply["answer"]

    def test_policy_questions_are_never_sent_with_a_photograph(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "What dosage of fungicide should I mix per litre for this?", image_ids=[iid])
        assert reply["ai_status"]["state"] == "withheld" and provider.calls == []

    def test_a_provider_failure_returns_the_builtin_answer_with_a_note(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack, reply=LLMError("unreachable"))
        consent(alice)
        iid = upload_chat(alice)
        reply = ask(alice, chat(alice), "Tell me about tomato early blight", image_ids=[iid])
        assert reply["ai_status"]["state"] == "unavailable" and "ML result is unaffected" in reply["ai_status"]["message"] and reply["answer"] and reply["grounded"]

    def test_a_turn_without_photographs_is_the_unchanged_text_path(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        consent(alice)
        reply = ask(alice, chat(alice), "Tell me about tomato early blight")
        assert provider.calls == [] and reply["grounded"] and "ai" not in reply or reply.get("ai") is None

    def test_photographs_sent_while_the_feature_is_off_are_not_used_and_the_user_is_told(self, tmp_path, stack):
        app, alice, _, provider, _ = build(tmp_path, stack)
        app.extensions["plantify"]["vision_chat"] = None
        reply = ask(alice, chat(alice), "What is on this leaf?", image_ids=["x" * 10])
        assert reply["ai_status"]["state"] == "unavailable" and provider.calls == []

    def test_the_stored_conversation_keeps_the_count_but_never_the_photograph(self, tmp_path, stack):
        app, alice, _, _, _ = build(tmp_path, stack)
        consent(alice)
        iid, cid = upload_chat(alice), chat(alice)
        ask(alice, cid, "What is on this leaf?", image_ids=[iid])
        msgs = alice.get(f"/api/me/conversations/{cid}").get_json()["data"]["messages"]
        assert msgs[-1]["meta"]["image_count"] == 1 and "base64" not in json.dumps(msgs)

    def test_bad_id_lists_are_rejected(self, tmp_path, stack):
        app, alice, *_ = build(tmp_path, stack)
        cid = chat(alice)
        for bad in ("abc", [1], ["x" * 100], ["a"] * 9):
            assert alice.post(f"/api/me/conversations/{cid}/messages", {"question": "hi", "image_ids": bad}).status_code == 400
