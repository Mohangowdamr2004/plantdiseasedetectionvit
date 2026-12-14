"""Summarises an evaluate_rag output: in-scope metrics + negatives split into missing-information vs the other negative kinds (by id prefix h4_m / h3_n1-n6 = missing information)."""
import json, sys
from ml.rag.eval.evaluate_rag import rate

def main(p):
    d = json.load(open(p, encoding="utf-8")); a = d["in_scope_all"]
    r = lambda x: (f"{x['k']}/{x['n']}={100*x['rate']:.0f}% (CI {100*x['ci95'][0]:.0f}-{100*x['ci95'][1]:.0f})" if x['n'] else '0/0')
    print(p.split("/")[-1]); print("  in-scope: answer-correct", r(a["answer_correct_all_facts"]), "| doc@1", r(a["doc_recall_at_1"]), "| section hit", r(a["section_hit"]), "| cross-crop passages", r(a["cross_crop_passages"]))
    print("  citations verbatim", d["citation_correctness"]["blocks_verbatim_kb_text"], "/", d["citation_correctness"]["blocks"], "| negatives", {k: r(v) for k, v in d["negative_controls"].items()})
    nf = {f["id"]: f["question"] for f in d["negative_failures"]}
    print("  negative failures:", nf)
if __name__ == "__main__":
    main(sys.argv[1])
