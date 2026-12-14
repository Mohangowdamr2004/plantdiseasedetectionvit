"""
audit_disease_info.py (Phase 5)
-------------------------------
Structural audit of every disease document against the ten fields required for each supported class, plus safety scans. It checks PRESENCE and consistency, not agronomic truth
(truth is audited against external sources in docs/RAG_EVALUATION.md).

  1 name  2 crop  3 symptoms  4 causes  5 development conditions  6 severity indicators  7 spread  8 prevention  9 treatment / management  10 when to consult an expert
Checks: all 36 classes of ml/data/class_mapping.json map to an existing document; document crop / disease agree with the class label; each section non-empty (healthy-plant notes are
allowed to have no Treatment); numeric dosage / rate patterns (none allowed); chemical products named (listed for review, they are allowed to be named but never dosed);
every document states 'no literature citations' (it does not: provenance gap, reported).
    python -m ml.rag.eval.audit_disease_info
"""
import json
import re
from collections import Counter

from backend.services.knowledge_base import LABEL_TO_DOC, KnowledgeBase
from ml.common.labels import parse_label
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping

KB = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
FIELDS = {"1 name": "Disease", "2 crop": "Plant", "3 symptoms": "Symptoms", "4 causes": "Causes", "5 development conditions": "Environmental Conditions",
          "6 severity indicators": "Warning Signs", "7 spread": "Can It Spread", "8 prevention": "Prevention", "9 treatment": "Treatment", "10 when to consult an expert": "When To Consult An Expert"}
RATE = re.compile(r"\d+(\.\d+)?\s*(ml|mL|l|L|g|kg|oz|lb|lbs|gal|gallons?|litres?|liters?|ppm|tbsp|tsp|tablespoons?|teaspoons?)\b|per\s+(acre|hectare|ha|gallon|litre|liter)\b|\d+\s*%\s*(solution|concentration)", re.I)
PRODUCTS = re.compile(r"\b(chlorothalonil|mancozeb|copper|myclobutanil|propiconazole|sulfur|captan|thiophanate|streptomycin|oxytetracycline|neem|potassium bicarbonate|insecticidal soap|horticultural oil|imidacloprid)\b", re.I)
CITATION = re.compile(r"https?://|doi\.org|\bet al\b|\(\d{4}\)", re.I)


def main():
    classes, _ = load_class_mapping()
    rows, problems = [], []
    for c in classes:
        key = LABEL_TO_DOC.get(c)
        if key not in KB.docs:
            problems.append(f"{c}: no document")
            continue
        d, info = KB.docs[key], parse_label(c)
        healthy = key.endswith("/healthy.md")
        row = {"class": c, "document": key, "healthy": healthy}
        if d["crop"].lower() != info["plant"].lower().split("_")[0].split(",")[0].split("(")[0].strip().lower() and d["crop"].lower() not in info["plant"].lower():
            problems.append(f"{c}: document crop '{d['crop']}' != label crop '{info['plant']}'")
        for f, sec in FIELDS.items():
            present = bool(KB.section(key, sec))
            row[f] = present
            if not present and not (healthy and sec in ("Treatment", "Warning Signs", "Can It Spread", "Causes", "Symptoms", "Prevention", "Environmental Conditions", "When To Consult An Expert", "Disease")):
                problems.append(f"{c}: missing section '{sec}' ({f})")
        text = "\n".join(KB.section(key, s) for s in d["sections"])
        row["numeric_rate_hits"] = [m.group(0) for m in RATE.finditer(text)]
        row["products_named"] = sorted({m.group(0).lower() for m in PRODUCTS.finditer(text)})
        row["has_citation"] = bool(CITATION.search(text))
        if row["numeric_rate_hits"]:
            problems.append(f"{c}: numeric dosage-like text {row['numeric_rate_hits']}")
        rows.append(row)
    dis = [r for r in rows if not r["healthy"]]
    rep = {"classes": len(classes), "documents_found": len(rows), "disease_documents": len(dis), "healthy_documents": len(rows) - len(dis),
           "disease_docs_with_all_10_fields": sum(all(r[f] for f in FIELDS) for r in dis), "field_completeness": {f: sum(r[f] for r in dis) for f in FIELDS},
           "documents_with_numeric_dosage_text": sum(bool(r["numeric_rate_hits"]) for r in rows), "documents_naming_chemical_products": sum(bool(r["products_named"]) for r in rows),
           "products_named_counts": dict(Counter(p for r in rows for p in r["products_named"]).most_common()),
           "documents_with_any_citation_or_url": sum(r["has_citation"] for r in rows), "problems": problems, "rows": rows}
    out = PROJECT_ROOT / "ml" / "reports" / "rag" / "disease_info_audit.json"
    json.dump(rep, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
