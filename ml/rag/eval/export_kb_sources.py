"""Exports the external-source registry (the same sources used by the RAG evaluation) to backend/kb_sources.json so the application can show them next to knowledge-base passages.
The knowledge-base TEXT is not modified. Each source carries how it was verified (search-result summary, full text not read) and where authoritative sources disagree with, or add to,
the knowledge-base statement."""
import json

from backend.services.knowledge_base import LABEL_TO_DOC
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.build_eval_set import SPEC

DOC_TO_LABEL = {v: k for k, v in LABEL_TO_DOC.items()}
NOTES = {
    "apple/cedar_apple_rust.md": "Extension advice differs on spraying: Penn State gives a protectant window from pink bud; University of Minnesota and Purdue say fungicides are generally not needed for ornamental / home trees. The knowledge base states only the spray option.",
    "peach/bacterial_spot.md": "University of Georgia Extension (2025) reports that spray programs have limited effect and that cultivar resistance matters most; the knowledge base presents copper as reducing severity.",
    "tomato/septoria_leaf_spot.md": "Sources disagree on whether the fungus survives in soil (Wisconsin) or only on crop residue (Penn State); removing debris is advised by both.",
    "tomato/mosaic_virus.md": "Disposal advice differs between sources (burn vs. bury / compost away from fields); follow local extension guidance.",
    "tomato/spider_mites.md": "No tomato-specific extension page was found; general spider-mite guidance from other crops (UC IPM) was not used as a source for this document.",
    "grape/leaf_blight_isariopsis.md": "No authoritative page was found for this disease; the document is not externally source-backed.",
    "cherry/powdery_mildew.md": "No authoritative page was found for this disease; the document is not externally source-backed.",
    "squash/powdery_mildew.md": "Cornell reports that resistance in squash and pumpkin varieties is only intermediate and that fungicide resistance is documented.",
}
out = {"_note": "External sources located by web search on 2026-11-15; each 'supports' statement comes from the search-result summary of the page, not from reading its full text. The knowledge-base text itself is project-authored and unchanged.",
       "by_label": {}}
for doc, (crop, name, sources, _qs) in SPEC.items():
    out["by_label"][DOC_TO_LABEL[doc]] = {"document": f"legacy_flask_app/knowledge_base/{doc}", "sources": sources, "source_notes": NOTES.get(doc), "externally_source_backed": bool(sources)}
for doc in NOTES:
    assert doc in SPEC
json.dump(out, open(PROJECT_ROOT / "backend" / "kb_sources.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(out["by_label"]), "labels,", sum(1 for v in out["by_label"].values() if v["externally_source_backed"]), "source-backed")
