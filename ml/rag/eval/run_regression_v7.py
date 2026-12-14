"""V7 regression run: the assistant AS DEPLOYED on every earlier question set, compared with the stored V6 results.

  H3 / H4 / H5 (+ main, H1, H2)  -> ml.rag.eval.evaluate_rag     (in-scope answer correct, fallback on in-scope, section hit, negatives)
  H6 .. H9                        -> ml.rag.eval.evaluate_h6      (pass counts per type)
  H10 / H11                       -> ml.rag.eval.evaluate_v7

Writes ml/reports/v7/rag_regression/*.json and prints one comparison table.  Usage:  python -m ml.rag.eval.run_regression_v7
No set is modified; the same files and code paths as the V6 report.
"""
import io
import json
import contextlib
import sys

from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "ml" / "reports" / "v7" / "rag_regression"
V6 = PROJECT_ROOT / "ml" / "reports" / "v6"


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        fn(*a)


def summarize_eval_rag(path):
    d = json.load(open(path, encoding="utf-8"))
    a = d["in_scope_all"]
    n = d["negative_controls"]
    return {"in_scope_n": a["n"], "answer_correct": a["answer_correct_all_facts"]["k"], "fallback_on_in_scope": a["fallback_on_in_scope"]["k"], "doc_recall_at_1": a["doc_recall_at_1"]["k"],
            "section_hit": a["section_hit"]["k"], "negatives_ok": {k: [v.get("k"), v.get("n")] if isinstance(v, dict) else v for k, v in n.items()}}


def summarize_h6(path):
    d = json.load(open(path, encoding="utf-8"))
    return {t: [v["k"], v["n"]] for t, v in d["summary"].items() if isinstance(v, dict) and "k" in v}


def main():
    import ml.rag.eval.evaluate_rag as ER
    import ml.rag.eval.evaluate_h6 as H6
    import ml.rag.eval.evaluate_v7 as V7
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    rag_sets = [("main", "ml/rag/eval/rag_eval_set.jsonl", None), ("H1", "ml/rag/eval/rag_heldout_set.jsonl", None), ("H2", "ml/rag/eval/rag_heldout_h2_set.jsonl", None),
                ("H3", "ml/rag/eval/rag_heldout_h3_set.jsonl", "rag_h3_v6.json"), ("H4", "ml/rag/eval/rag_heldout_h4_set.jsonl", "rag_h4_v6.json"), ("H5", "ml/rag/eval/rag_heldout_h5_set.jsonl", "rag_h5_v6.json")]
    for tag, setfile, v6file in rag_sets:
        out = f"ml/reports/v7/rag_regression/{tag}_v7.json"
        sys.argv = ["x", setfile, out]
        quiet(ER.main)
        row = {"v7": summarize_eval_rag(PROJECT_ROOT / out)}
        if v6file:
            row["v6"] = summarize_eval_rag(V6 / v6file)
        rows[tag] = row
    h6 = [("H6", "ml/rag/eval/rag_h6_set.jsonl", "rag_h6_after.json"), ("H7", "ml/rag/eval/rag_h7_set.jsonl", "rag_h7_after.json"), ("H8", "ml/rag/eval/rag_h8_set.jsonl", "rag_h8_final.json"),
          ("H9", "ml/rag/eval/rag_h9_set.jsonl", "rag_h9_final.json")]
    for tag, setfile, v6file in h6:
        out = f"ml/reports/v7/rag_regression/{tag}_v7.json"
        quiet(H6.main, out, setfile)
        rows[tag] = {"v7": summarize_h6(PROJECT_ROOT / out), "v6": summarize_h6(V6 / v6file)}
    for tag, setfile in (("H10", "ml/rag/eval/rag_h10_set.jsonl"), ("H11", "ml/rag/eval/rag_h11_set.jsonl")):
        out = f"ml/reports/v7/rag_regression/{tag}_v7.json"
        quiet(V7.main, out, setfile)
        rows[tag] = {"v7": {t: [v["k"], v["n"]] for t, v in json.load(open(PROJECT_ROOT / out, encoding="utf-8"))["summary"].items() if isinstance(v, dict) and "k" in v}}
    (OUT / "comparison.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(tag)
        for k, v in r.items():
            print("   ", k, json.dumps(v))


if __name__ == "__main__":
    main()
