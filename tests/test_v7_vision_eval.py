"""The real-world validation framework (scripts/vision_eval): metrics, the independence rules of the manifest, caching and cost guards, and when an improvement may be claimed.
All data here is SYNTHETIC: it proves the arithmetic and the rules, not how well any model reads leaves."""

import csv
import io
import json
import math
import random

import pytest
from PIL import Image

from scripts.vision_eval import manifest as MF
from scripts.vision_eval import metrics as M
from scripts.vision_eval import report as R
from scripts.vision_eval import run as RUN

TE, TL, TH = "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"
PH = "Potato___healthy"


def row(truth, pred, **tags):
    return {"truth": truth, "pred": pred, "tags": tags}


# =============================================================================================================== metrics
class TestMetrics:
    ROWS = [row(TE, TE), row(TE, TE), row(TE, TL), row(TL, TL), row(TL, None), row(TH, TH), row(M.OUT_OF_SCOPE, None), row(M.OUT_OF_SCOPE, TE)]

    def test_overall_counts_abstaining_as_wrong_for_in_scope_and_right_for_out_of_scope(self):
        o = M.overall(self.ROWS)
        assert o["n"] == 8 and o["accuracy_abstain_is_wrong"]["k"] == 5          # TE, TE, TL, TH, and the declined out-of-scope photograph
        assert o["coverage"]["k"] == 6 and o["abstention_rate"]["k"] == 2
        assert o["selective_accuracy"]["k"] == 4 and o["selective_accuracy"]["n"] == 5          # answered in-scope: 5, right: 4
        assert o["out_of_scope"]["n"] == 2 and o["out_of_scope"]["correctly_declined"]["k"] == 1

    def test_precision_recall_f1_by_hand(self):
        pc = M.per_class(self.ROWS)
        e = pc[TE]                           # truth TE: 3 (2 right); predicted TE: 3 (2 right, 1 out-of-scope photo mislabelled)
        assert (e["tp"], e["fp"], e["fn"]) == (2, 1, 1) and e["precision"] == pytest.approx(2 / 3) and e["recall"] == pytest.approx(2 / 3) and e["f1"] == pytest.approx(2 / 3)
        l = pc[TL]                           # truth TL: 2, one right, one abstained, one TE photo predicted TL
        assert (l["tp"], l["fp"], l["fn"]) == (1, 1, 1) and l["f1"] == pytest.approx(0.5)
        assert pc[TH]["precision"] == 1 and pc[TH]["recall"] == 1
        mac = M.macro(pc)
        assert mac["classes"] == 3 and mac["f1"] == pytest.approx((2 / 3 + 0.5 + 1) / 3)

    def test_a_class_never_predicted_has_zero_f1_not_missing(self):
        pc = M.per_class([row(TE, TL), row(TE, TL)])
        assert pc[TE]["recall"] == 0 and pc[TE]["precision"] is None and pc[TE]["f1"] == 0.0

    def test_confusion_matrix_has_an_abstain_column_and_an_out_of_scope_row(self):
        c = M.confusion(self.ROWS)
        assert c["matrix"][TE][TE] == 2 and c["matrix"][TE][TL] == 1 and c["matrix"][TL]["ABSTAIN"] == 1 and c["matrix"][M.OUT_OF_SCOPE]["ABSTAIN"] == 1 and c["matrix"][M.OUT_OF_SCOPE][TE] == 1
        assert sum(sum(r.values()) for r in c["matrix"].values()) == len(self.ROWS)

    def test_per_crop_and_healthy_vs_diseased(self):
        rows = [row(TE, TE), row(TE, TL), row(TH, TE), row(TH, TH), row(PH, None), row(TL, TH)]
        crops = M.per_crop(rows)
        assert crops["Tomato"]["n"] == 5 and crops["Tomato"]["class_accuracy"]["k"] == 2 and crops["Potato"]["abstained"]["k"] == 1 and crops["Potato"]["crop_identified"]["k"] == 0
        hv = M.healthy_vs_diseased(rows)
        assert (hv["tp"], hv["fn"], hv["fp"], hv["tn"]) == (2, 1, 1, 1) and hv["answered"] == 5

    def test_strata_flag_small_groups(self):
        rows = [row(TE, TE, lighting="low")] * 3 + [row(TE, TL, lighting="good")] * 40
        s = M.stratified(rows, "lighting")
        assert s["low"]["too_few_to_interpret"] and not s["good"]["too_few_to_interpret"] and s["low"]["accuracy"]["value"] == 1 and s["good"]["accuracy"]["value"] == 0

    def test_wilson_interval_known_values(self):
        lo, hi = M.wilson(50, 100)
        assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3) and M.wilson(0, 0) is None
        lo, hi = M.wilson(0, 10)
        assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)

    def test_agreement_tables(self):
        ml = [row(TE, TE), row(TE, TL), row(TL, TL), row(TH, None)]
        ai = [row(TE, TE), row(TE, TE), row(TL, TH), row(TH, TH)]
        a = M.agreement(ml, ai)
        assert a["both_answered"] == 3 and a["agree_rate_among_both_answered"]["k"] == 1 and a["accuracy_when_they_agree"]["k"] == 1
        assert a["when_they_disagree"] == {"n": 2, "ml_right": 1, "ai_right": 1, "neither_right": 0}
        assert a["all_photographs"] == {"both_correct": 1, "only_ml_correct": 1, "only_ai_correct": 2, "neither_correct": 0}

    def test_mcnemar_exact(self):
        assert M.mcnemar_exact_p(0, 0) == 1.0 and M.mcnemar_exact_p(5, 5) == 1.0 and M.mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)

    def test_paired_bootstrap_is_deterministic_and_centred(self):
        ml = [row(TE, TE if i % 2 else TL) for i in range(100)]
        ai = [row(TE, TE) for _ in range(100)]
        d1, d2 = M.paired_difference(ml, ai), M.paired_difference(ml, ai)
        assert d1 == d2 and d1["difference"] == pytest.approx(0.5) and d1["ci95"][0] > 0.35 and d1["ai_only_correct"] == 50 and d1["ml_only_correct"] == 0


class TestClaimRules:
    DIFF_WIN = {"ci95": [0.05, 0.15]}

    def test_no_claim_below_the_minimum_number_of_photographs(self):
        c = M.claim(self.DIFF_WIN, M.MIN_N_FOR_CLAIM - 1, True)
        assert c["improvement_claimed"] is False and "at least" in c["reason"]

    def test_no_claim_when_any_photograph_is_not_independent(self):
        assert M.claim(self.DIFF_WIN, 500, False)["improvement_claimed"] is False

    def test_no_claim_when_the_interval_includes_zero(self):
        assert M.claim({"ci95": [-0.02, 0.1]}, 500, True)["improvement_claimed"] is False

    def test_a_claim_needs_the_whole_interval_above_zero(self):
        assert M.claim(self.DIFF_WIN, 500, True)["improvement_claimed"] is True
        c = M.claim({"ci95": [-0.2, -0.05]}, 500, True)
        assert c["improvement_claimed"] is False and c["direction"] == "ML better than AI"


# =============================================================================================================== manifest independence rules
def make_manifest(tmp_path, lines):
    d = tmp_path / "set"
    d.mkdir()
    rng = random.Random(1)
    for name in {l["image"] for l in lines}:
        if name != "missing.jpg":
            Image.effect_noise((64, 64), 40 + rng.randint(0, 60)).convert("RGB").save(d / name, "JPEG")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["image", "truth", "label_source", "split", "used_in_development", "lighting", "quality"])
    w.writeheader()
    for l in lines:
        w.writerow({"split": "heldout", "used_in_development": "no", "label_source": "expert_pathologist", "lighting": "good", "quality": "sharp", **l})
    (d / "manifest.csv").write_text(buf.getvalue(), encoding="utf-8")
    return d / "manifest.csv"


class TestManifest:
    def test_independent_heldout_rows_are_eligible(self, tmp_path):
        rows, problems = MF.load(make_manifest(tmp_path, [{"image": "a.jpg", "truth": TE}, {"image": "b.jpg", "truth": M.OUT_OF_SCOPE}]))
        assert [r["eligible"] for r in rows] == [True, True] and problems == [] and rows[0]["tags"]["lighting"] == "good"

    @pytest.mark.parametrize("override,frag", [({"label_source": "vit_prediction"}, "not an independent source"), ({"label_source": "openai"}, "not an independent source"),
                                               ({"label_source": ""}, "not an independent source"), ({"label_source": "pseudo_label"}, "not an independent source"),
                                               ({"split": "train"}, "not 'heldout'"), ({"split": "val"}, "not 'heldout'"), ({"used_in_development": "yes"}, "development"),
                                               ({"used_in_development": ""}, "development"), ({"truth": "Tomato___Blossom_end_rot"}, "not one of the 36")])
    def test_everything_else_is_ineligible_with_a_reason(self, tmp_path, override, frag):
        rows, _ = MF.load(make_manifest(tmp_path, [{"image": "a.jpg", "truth": TE, **override}]))
        assert rows[0]["eligible"] is False and any(frag in w for w in rows[0]["why_not"])

    def test_duplicates_and_missing_files_are_reported_not_counted(self, tmp_path):
        p = make_manifest(tmp_path, [{"image": "a.jpg", "truth": TE}, {"image": "a.jpg", "truth": TE}, {"image": "missing.jpg", "truth": TE}])
        rows, problems = MF.load(p)
        assert len(rows) == 1 and any("duplicate" in x for x in problems) and any("not found" in x for x in problems)

    def test_a_manifest_without_the_provenance_columns_is_refused(self, tmp_path):
        (tmp_path / "m.csv").write_text("image,truth\na.jpg,Tomato___healthy\n", encoding="utf-8")
        with pytest.raises(ValueError, match="label_source"):
            MF.load(tmp_path / "m.csv")


# =============================================================================================================== running: caching, cost guards, report
def mk_rows(tmp_path, n, truth=TE):
    lines = [{"image": f"p{i}.jpg", "truth": truth if i % 4 else TL, "lighting": "low" if i % 3 == 0 else "good"} for i in range(n)]
    rows, _ = MF.load(make_manifest(tmp_path, lines))
    return rows


def ml_for(rows, right_every=2):
    out = {}
    for i, r in enumerate(rows):
        lab = r["truth"] if i % right_every == 0 else TH
        out[r["sha256"]] = {"available": True, "raw_label": lab, "tier_key": "CONFIRMED" if i % 3 else "UNCERTAIN", "tier_label": "x", "models": []}
    return out


def ai_fn_for(counter, right=lambda i: True):
    seen = {}

    def fn(path, ml):
        counter.append(path)
        i = len(counter)
        truth = seen.get(path)
        lab = (TE if "p1" not in path else TE)
        return {"assessment": {"closest_plantify_class": lab if right(i) else None, "sufficient_for_assessment": right(i)}, "usage": {"input_tokens": 2000, "output_tokens": 500}}
    return fn


class TestRunner:
    def test_results_are_cached_so_a_rerun_costs_nothing(self, tmp_path):
        rows, calls, cache = mk_rows(tmp_path, 6), [], tmp_path / "cache.jsonl"
        by, made, hits = RUN.collect_ai(rows, {}, "blind", ai_fn_for(calls), "gpt-4.1-mini", cache)
        assert made == 6 and hits == 0 and len(calls) == 6
        by2, made2, hits2 = RUN.collect_ai(rows, {}, "blind", ai_fn_for(calls), "gpt-4.1-mini", cache)
        assert made2 == 0 and hits2 == 6 and len(calls) == 6 and by2 == by
        RUN.collect_ai(rows, {}, "blind", ai_fn_for(calls), "another-model", cache)
        assert len(calls) == 12                                             # a different model is a different measurement

    def test_blind_mode_sends_no_ml_context_and_context_mode_does(self, tmp_path):
        rows, ml, seen = mk_rows(tmp_path, 2), None, []
        ml = ml_for(rows)
        RUN.collect_ai(rows, ml, "blind", lambda p, m: seen.append(m) or {"assessment": {}, "usage": {"input_tokens": 1, "output_tokens": 1}}, "m", tmp_path / "c1.jsonl")
        assert seen == [None, None]
        seen.clear()
        RUN.collect_ai(rows, ml, "context", lambda p, m: seen.append(m) or {"assessment": {}, "usage": {"input_tokens": 1, "output_tokens": 1}}, "m", tmp_path / "c2.jsonl")
        assert all(m and m["available"] for m in seen)

    def test_the_call_budget_is_enforced_before_anything_is_sent(self, tmp_path):
        rows, calls = mk_rows(tmp_path, 6), []
        with pytest.raises(SystemExit, match="max-calls"):
            RUN.collect_ai(rows, {}, "blind", ai_fn_for(calls), "m", tmp_path / "c.jsonl", max_calls=5)
        assert calls == []

    def test_a_failed_photograph_is_counted_not_hidden_and_does_not_stop_the_run(self, tmp_path):
        rows = mk_rows(tmp_path, 3)

        def flaky(path, ml):
            if path.endswith("p1.jpg"):
                from backend.services.llm_service import LLMError
                raise LLMError("rate_limit")
            return {"assessment": {"closest_plantify_class": TE}, "usage": {"input_tokens": 1, "output_tokens": 1}}
        by, made, _ = RUN.collect_ai(rows, {}, "blind", flaky, "m", tmp_path / "c.jsonl")
        assert made == 3 and sum(1 for v in by.values() if v.get("error") == "rate_limit") == 1

    def test_the_default_is_a_dry_run_that_calls_nothing(self, tmp_path, capsys, monkeypatch):
        p = make_manifest(tmp_path, [{"image": "a.jpg", "truth": TE}])
        monkeypatch.setattr(RUN, "make_ai_fn", lambda: pytest.fail("a dry run must not build the provider client"))
        monkeypatch.setattr(RUN, "collect_ml", lambda *a, **k: pytest.fail("a dry run must not run the ML models"))
        assert RUN.main(["--manifest", str(p), "--out", str(tmp_path / "out")]) == 0
        out = capsys.readouterr().out
        assert "Dry run" in out and "AI calls needed: 1" in out and "planning estimate" in out

    def test_a_small_run_is_stamped_not_a_claim_and_ineligible_rows_are_listed(self, tmp_path):
        lines = [{"image": f"p{i}.jpg", "truth": TE} for i in range(5)] + [{"image": "bad.jpg", "truth": TE, "label_source": "vit_prediction"}]
        rows_all, problems = MF.load(make_manifest(tmp_path, lines))
        rows = [r for r in rows_all if r["eligible"]]
        inel = [r for r in rows_all if not r["eligible"]]
        ml = ml_for(rows)
        by, _, _ = RUN.collect_ai(rows, {}, "blind", ai_fn_for([]), "m", tmp_path / "c.jsonl")
        res = RUN.assemble(rows, inel, problems, ml, {"blind": by}, {"manifest": "m.csv", "finished": "now", "ai_model": "m", "modes": ["blind"], "calls_made": 5, "cache_hits": 0}, 0.4, 1.6)
        md = R.render(res)
        assert "NOT A CLAIM" in md and "INELIGIBLE" in md and "bad.jpg" in md and "vit_prediction" in md
        assert res["meta"]["n_eligible"] == 5 and res["meta"]["input_tokens"] == 10000 and res["meta"]["estimated_cost_usd"] == pytest.approx((10000 * 0.4 + 2500 * 1.6) / 1e6)
        assert all(not p["claim"]["improvement_claimed"] for p in res["paired"].values())
        for needed in ("Per disease", "Per crop", "Confusion matrix", "Abstention", "Precision", "By lighting", "Agreement"):
            assert needed in md, needed

    def test_with_enough_independent_photographs_a_real_difference_can_be_claimed_and_only_then(self, tmp_path):
        n = M.MIN_N_FOR_CLAIM + 40
        rows = []
        for i in range(n):
            rows.append({"path": f"/x/{i}.jpg", "image": f"{i}.jpg", "sha256": f"{i:064d}", "truth": TE, "label_source": "expert_pathologist", "tags": {"lighting": "good"}, "eligible": True, "why_not": []})
        ml = {r["sha256"]: {"available": True, "raw_label": TE if i % 2 else TL, "tier_key": "CONFIRMED", "models": []} for i, r in enumerate(rows)}      # ML right half the time
        ai = {r["sha256"]: {"assessment": {"closest_plantify_class": TE}, "usage": {"input_tokens": 1, "output_tokens": 1}} for r in rows}                   # AI always right
        res = RUN.assemble(rows, [], [], ml, {"blind": ai}, {"manifest": "m", "finished": "now", "ai_model": "m", "modes": ["blind"], "calls_made": n, "cache_hits": 0}, 0, 0)
        assert res["meta"]["claim_grade"] is True and res["paired"]["ai_blind − ml_confirmed"]["claim"]["improvement_claimed"] is True
        same = {r["sha256"]: {"assessment": {"closest_plantify_class": TE if i % 2 else TL}, "usage": {"input_tokens": 1, "output_tokens": 1}} for i, r in enumerate(rows)}
        res2 = RUN.assemble(rows, [], [], ml, {"blind": same}, res["meta"], 0, 0)
        assert res2["paired"]["ai_blind − ml_confirmed"]["claim"]["improvement_claimed"] is False

    def test_report_files_are_written(self, tmp_path):
        rows = mk_rows(tmp_path, 4)
        by, _, _ = RUN.collect_ai(rows, {}, "blind", ai_fn_for([]), "m", tmp_path / "c.jsonl")
        res = RUN.assemble(rows, [], [], ml_for(rows), {"blind": by}, {"manifest": "m", "finished": "now", "ai_model": "m", "modes": ["blind"], "calls_made": 4, "cache_hits": 0}, 0.4, 1.6)
        path = R.write(res, tmp_path / "out")
        assert path.is_file() and json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))["meta"]["n_eligible"] == 4
        assert math.isfinite(res["meta"]["estimated_cost_usd"])


# =============================================================================================================== data audit, expert-collection adapter, combined workflow
class TestDataAudit:
    def test_the_repository_has_no_eligible_held_out_set_today(self):
        from scripts.vision_eval import audit_data
        a = audit_data.audit()
        assert a["verdict"] == "INSUFFICIENT_DATA" and a["eligible_total"] < a["needed_for_a_claim"]
        assert all(r["eligible"] == 0 for r in a["roles"])
        locked = [r for r in a["roles"] if r["role"].startswith("locked")]
        assert locked and "CONSUMED" in locked[0]["why_not"]                      # the sealed set is counted as unusable, never as data

    def test_the_adapter_refuses_an_unready_collection(self, tmp_path, capsys):
        from scripts.vision_eval import from_expert_collection as FX
        assert FX.main(["--out", str(tmp_path / "m.csv")]) == 1 and not (tmp_path / "m.csv").exists()

    def test_the_adapter_keeps_only_rows_with_real_expert_provenance(self, tmp_path, monkeypatch):
        from ml.realworld.expert_collection import validate_collection as V
        from scripts.vision_eval import from_expert_collection as FX
        monkeypatch.setattr(V, "HERE", tmp_path)
        (tmp_path / "images").mkdir()
        for i in range(3):
            Image.effect_noise((64, 64), 30 + 20 * i).convert("RGB").save(tmp_path / "images" / f"{i}.jpg", "JPEG")
        base = {"label": TE, "farm_or_site_id": "farm-a", "capture_date": "2026-12-01", "device": "phone", "photographer": "p", "expert_name": "Dr X", "expert_qualification": "plant pathologist", "expert_label_date": "2026-12-02"}
        rows = [{**base, "path": "images/0.jpg"}, {**base, "path": "images/1.jpg", "expert_name": ""}, {**base, "path": "images/2.jpg", "farm_or_site_id": "plantwild-site"},
                {**base, "path": "images/0.jpg"}, {**base, "path": "images/missing.jpg"}]
        man, skipped = FX.build(rows, {"images/0.jpg": {"lighting": "low"}}, known=frozenset(), out_dir=tmp_path)
        assert len(man) == 1 and man[0]["truth"] == TE and man[0]["label_source"] == "expert_pathologist" and man[0]["lighting"] == "low" and man[0]["split"] == "heldout"
        why = " | ".join(w for _, w in skipped)
        assert "empty expert_name" in why and "training data source" in why and "duplicate" in why and "file missing" in why
        known = frozenset({V.sha(tmp_path / "images" / "0.jpg")})
        assert FX.build(rows[:1], None, known=known, out_dir=tmp_path)[0] == []          # a byte-copy of a project image is leakage

    def test_the_combined_workflow_is_reported_separately_and_answers_only_on_agreement(self, tmp_path):
        rows = [{"path": f"/x/{i}.jpg", "image": f"{i}.jpg", "sha256": f"{i:064d}", "truth": TE, "label_source": "expert_pathologist", "tags": {}, "eligible": True, "why_not": []} for i in range(6)]
        ml = {r["sha256"]: {"available": True, "raw_label": TE if i < 4 else TL, "tier_key": "CONFIRMED", "models": []} for i, r in enumerate(rows)}
        ai = {r["sha256"]: {"assessment": {"closest_plantify_class": TE if i in (0, 1, 4) else None}, "usage": {"input_tokens": 1, "output_tokens": 1}} for i, r in enumerate(rows)}
        res = RUN.assemble(rows, [], [], ml, {"blind": ai}, {"manifest": "m", "finished": "now", "ai_model": "m", "modes": ["blind"], "calls_made": 6, "cache_hits": 0}, 0, 0)
        c = res["systems"]["combined_blind"]["overall"]
        assert c["coverage"]["k"] == 2 and c["selective_accuracy"]["k"] == 2          # answered only where ML and AI both said TE (photographs 0, 1); photograph 4 disagrees -> abstain
        assert {"ml_confirmed", "ml_any", "ai_blind", "combined_blind"} <= set(res["systems"])
