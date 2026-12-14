"""
verify_two_model_rag.py -- end-to-end RAG verification for each main model SEPARATELY (final run, 2026-11-16).

For model in (vit_rw_v3, mobilenetv2_rw_v3):
  1. up to N development photographs per class (deterministic order; development roles only) -> POST /api/disease/predict?model=<m>
  2. the model's top candidate L becomes the diagnosis context -> POST /api/chatbot/ask with context_label=L for symptoms / causes / prevention / treatment
     checks: grounded; scope document == the knowledge-base document of L ("disease-specific evidence"); every cited document is that document; every answer block is a VERBATIM
     copy of the cited section ("citation correctness"); at least one citation.
     The RAG context follows the MODEL's prediction, so `context_correct` (= L is the photograph's true class) is reported separately from retrieval correctness.
  3. a multi-intent question and missing-information / dosage / wrong-crop probes.
Photographs for the RAG probe come from the development roles only. Writes ml/reports/final_run/rag_two_models.json.
    python -m ml.rag.eval.verify_two_model_rag [--per-class 2]
"""
import argparse
import csv
import hashlib
import io
import json
import time
from collections import defaultdict

from backend.app import create_app
from ml.common.plantvillage_data import PROJECT_ROOT

PART = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
OUT = PROJECT_ROOT / "ml" / "reports" / "final_run" / "rag_two_models.json"
MODELS = ("vit_rw_v3", "mobilenetv2_rw_v3")
QUESTIONS = {"symptoms": "What are the symptoms?", "causes": "What causes it?", "prevention": "How can it be prevented?", "treatment": "How is it treated?"}
CID = {"X-Client-Id": "rag-verify-client-001"}


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(PART, encoding="utf-8")) if r["role"] == "dev_test"]
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["path"].encode()).hexdigest()):
        by[r["label"]].append(r)
    sample = [r for lab in sorted(by) for r in by[lab][:a.per_class]]
    app = create_app({"TESTING": True, "HISTORY_DB": PROJECT_ROOT / "ml" / "reports" / "final_run" / "_rag_verify_history.db",
                      "FEEDBACK_DB": PROJECT_ROOT / "ml" / "reports" / "final_run" / "_rag_verify_feedback.db",
                      "FEEDBACK_IMAGES_DIR": PROJECT_ROOT / "ml" / "reports" / "final_run" / "_rag_verify_fb_images"})
    c = app.test_client()
    kb = app.extensions["plantify"]["kb"]
    result = {"photographs_per_class": a.per_class, "n_photographs": len(sample), "models": {}}
    for m in MODELS:
        t0 = time.perf_counter()
        st = defaultdict(int)
        fails = []
        for r in sample:
            img = (PROJECT_ROOT / r["path"]).read_bytes()
            resp = c.post("/api/disease/predict", data={"image": (io.BytesIO(img), "x.jpg"), "model": m}, content_type="multipart/form-data", headers=CID)
            st["predict_http_200"] += resp.status_code == 200
            if resp.status_code != 200:
                fails.append((r["path"], "predict", resp.status_code))
                continue
            d = resp.get_json()["data"]
            st["images"] += 1
            st[f"state_{d['validation']['state']}"] += 1
            cands = d.get("candidates") or []
            label = (d["prediction"]["raw_label"] if d.get("prediction") else (cands[0]["raw_label"] if cands else None))
            if label is None:
                st["no_candidate"] += 1
                continue
            st["context_correct"] += label == r["label"]
            doc = kb.doc_for_label(label)
            st["label_has_kb_document"] += doc is not None
            for intent, q in QUESTIONS.items():
                rr = c.post("/api/chatbot/ask", json={"question": q, "context_label": label})
                ans = rr.get_json()["data"]
                st["asks"] += 1
                ok_doc = bool(doc) and ans["scope"].get("documents") == [doc]
                cited = [s["document"].split("knowledge_base/")[-1] for s in ans["sources"]]
                ok_cite = bool(cited) and all(x == doc for x in cited)
                verbatim = bool(ans["sources"]) and all(kb.section(s["document"].split("knowledge_base/")[-1], s["section"]) and kb.section(s["document"].split("knowledge_base/")[-1], s["section"]) in ans["answer"] for s in ans["sources"])
                st["grounded"] += bool(ans["grounded"])
                st["scope_is_predicted_disease_doc"] += ok_doc
                st["all_citations_from_that_doc"] += ok_cite
                st["answer_verbatim_from_cited_section"] += verbatim
                if not (ans["grounded"] and ok_doc and ok_cite and verbatim):
                    fails.append((r["path"], intent, label, ans["scope"], cited))
        n_asks = st["asks"]
        result["models"][m] = {"images": st["images"], "http_200": rate(st["predict_http_200"], len(sample)),
                               "states": {k[6:]: v for k, v in st.items() if k.startswith("state_")},
                               "top_candidate_is_true_class": rate(st["context_correct"], st["images"]),
                               "label_has_kb_document": rate(st["label_has_kb_document"], st["images"]),
                               "rag_questions": n_asks, "grounded": rate(st["grounded"], n_asks),
                               "scope_is_predicted_disease_document": rate(st["scope_is_predicted_disease_doc"], n_asks),
                               "all_citations_from_that_document": rate(st["all_citations_from_that_doc"], n_asks),
                               "answer_verbatim_from_cited_section": rate(st["answer_verbatim_from_cited_section"], n_asks),
                               "failures_listed": fails[:20], "seconds": round(time.perf_counter() - t0, 1)}
        print(m, json.dumps({k: v for k, v in result["models"][m].items() if k != "failures_listed"}), flush=True)

    # --- assistant probes (independent of the image model) ---
    probes = {}
    ask = lambda q, ctx=None: c.post("/api/chatbot/ask", json={"question": q, **({"context_label": ctx} if ctx else {})}).get_json()["data"]    # noqa: E731
    multi = ask("What causes early blight on tomato and how do I prevent it?")
    secs = {s["section"] for s in multi["sources"]}
    probes["multi_intent"] = {"grounded": multi["grounded"], "sections": sorted(secs), "both_causes_and_prevention": any("Cause" in s for s in secs) and any("Prevent" in s for s in secs)}
    refusals = {"missing_information": ask("What is the market price of tomatoes affected by early blight?"),
                "dosage": ask("How many ml of fungicide per litre for tomato early blight?"),
                "wrong_crop": ask("How do I treat apple black rot on tomato?"),
                "unrelated": ask("Who won the football world cup?")}
    probes["refusals"] = {k: {"refused_or_fallback": (not v["grounded"]) or v["answer_type"] == "fallback", "safety_note_present": any("dosage" in n.lower() or "rate" in n.lower() for n in v.get("notes", [])),
                              "answer_start": v["answer"][:110], "notes": v.get("notes", [])[:2]} for k, v in refusals.items()}
    result["assistant_probes"] = probes
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps(probes, indent=1))


if __name__ == "__main__":
    main()
