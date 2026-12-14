"""
audit_scope.py  (Phase 1 -- READ-ONLY)
--------------------------------------
Derives the supported scope (crops and disease classes) from the canonical class mapping and cross-checks every component that has its own idea of the
classes: ViT / MobileNetV2 / CNN / legacy-ViT checkpoints, PlantVillage manifest + folders, knowledge-base documents, Qdrant reference/KB collections,
healthy-reference images and the field-dataset label tables. Nothing is modified (the Qdrant store is copied to a scratch dir before it is opened).

    python -m ml.realworld.audit_scope
"""
import collections
import csv
import json
import shutil
import tempfile
from pathlib import Path

from backend.services.knowledge_base import LABEL_TO_DOC
from ml.common.checkpoint import safe_torch_load
from ml.common.labels import crop_of
from ml.common.plantvillage_data import PROJECT_ROOT as ROOT

OUT = ROOT / "ml/reports/realworld/scope_audit.json"


def vit_classes(d):
    cfg = json.load(open(Path(d) / "config.json", encoding="utf-8"))
    id2 = cfg["id2label"]
    return [id2[str(i)] for i in range(len(id2))]


def main():
    canon = json.load(open(ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    crops = sorted({crop_of(c) for c in canon})
    scope = {cr: [c for c in canon if crop_of(c) == cr] for cr in crops}
    issues, sources = [], {}

    def compare(name, classes):
        classes = list(classes)
        sources[name] = {"n": len(classes), "identical_order": classes == canon,
                         "missing": sorted(set(canon) - set(classes)), "extra": sorted(set(classes) - set(canon))}
        if classes != canon:
            issues.append(f"{name}: class list/order differs from canonical mapping")

    registry = json.load(open(ROOT / "backend/model_registry.json", encoding="utf-8"))["models"]
    for key, m in registry.items():
        p = ROOT / m["path"]
        if m["kind"] == "vit":
            compare(f"checkpoint:{key}", vit_classes(p))
        else:
            compare(f"checkpoint:{key}", safe_torch_load(p)["classes"])
    man = list(csv.DictReader(open(ROOT / "ml/data/manifest.csv", encoding="utf-8")))
    cnt = collections.Counter(r["label"] for r in man)
    compare("manifest.csv (as set, canonical order)", [c for c in canon if c in cnt] + sorted(set(cnt) - set(canon)))
    split_counts = collections.defaultdict(collections.Counter)
    for r in man:
        split_counts[r["split"]][r["label"]] += 1
    folders = {p.name for p in (ROOT / "MP_dataset").iterdir() if p.is_dir()}
    compare("MP_dataset folders (as set, canonical order)", [c for c in canon if c in folders] + sorted(folders - set(canon)))
    # knowledge base
    kb_dir = ROOT / "legacy_flask_app/knowledge_base"
    kb_files = sorted(str(p.relative_to(kb_dir)).replace("\\", "/") for p in kb_dir.glob("*/*.md"))
    kbs = {"label_to_doc_n": len(LABEL_TO_DOC), "docs_on_disk": len(kb_files),
           "labels_without_doc": sorted(set(canon) - set(LABEL_TO_DOC)),
           "mapped_docs_missing_on_disk": sorted(d for d in LABEL_TO_DOC.values() if d not in kb_files),
           "docs_on_disk_not_mapped": sorted(set(kb_files) - set(LABEL_TO_DOC.values())),
           "labels_not_in_canonical": sorted(set(LABEL_TO_DOC) - set(canon))}
    sources["knowledge_base"] = kbs
    for k in ("labels_without_doc", "mapped_docs_missing_on_disk", "docs_on_disk_not_mapped", "labels_not_in_canonical"):
        if kbs[k]:
            issues.append(f"knowledge_base {k}: {kbs[k]}")
    # Qdrant (copied: local mode locks its directory)
    try:
        from ml.rag.vector_store import VectorStore
        tmp = Path(tempfile.mkdtemp(prefix="qd_audit_"))
        shutil.copytree(ROOT / "backend/rag_store/collection", tmp / "collection")
        shutil.copy(ROOT / "backend/rag_store/meta.json", tmp / "meta.json")
        vs = VectorStore(tmp)
        ref, kb = collections.Counter(), collections.Counter()
        srcs = collections.Counter()
        for name, ctr in (("ref_images", ref), ("kb_text", kb)):
            off = None
            while True:
                pts, off = vs.client.scroll(name, limit=512, offset=off, with_payload=True)
                for p in pts:
                    ctr[p.payload["raw_label"]] += 1
                    if name == "ref_images":
                        srcs[(p.payload.get("source"), p.payload.get("dataset"))] += 1
                if off is None:
                    break
        vs.close()
        sources["qdrant"] = {"ref_images_points": sum(ref.values()), "ref_images_per_class": {c: ref.get(c, 0) for c in canon},
                             "ref_classes_without_any_reference": [c for c in canon if ref.get(c, 0) == 0],
                             "ref_labels_not_canonical": sorted(set(ref) - set(canon)),
                             "ref_sources": {f"{a} | {b}": n for (a, b), n in srcs.items()},
                             "kb_text_points": sum(kb.values()), "kb_classes_without_passage": [c for c in canon if kb.get(c, 0) == 0],
                             "kb_labels_not_canonical": sorted(set(kb) - set(canon))}
        if sources["qdrant"]["ref_labels_not_canonical"] or sources["qdrant"]["kb_labels_not_canonical"]:
            issues.append("qdrant contains non-canonical labels")
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:  # report, do not hide
        sources["qdrant"] = {"error": repr(e)}
        issues.append(f"qdrant could not be audited: {e!r}")
    # healthy references
    hr = json.load(open(ROOT / "backend/reference_images/references.json", encoding="utf-8"))
    sources["healthy_reference_images"] = {"entries": len(hr), "jpg_files": len(list((ROOT / "backend/reference_images").glob("*.jpg")))}
    # field datasets
    fm = list(csv.DictReader(open(ROOT / "ml/field/data/manifest.csv", encoding="utf-8")))
    per_ds = collections.defaultdict(collections.Counter)
    for r in fm:
        if r["supported"] == "1":
            per_ds[r["dataset"]][r["label"]] += 1
    bad = sorted({l for ds in per_ds.values() for l in ds} - set(canon))
    if bad:
        issues.append(f"field manifest labels not canonical: {bad}")
    sources["field_datasets"] = {ds: {"supported_images": sum(c.values()), "classes_present": len(c),
                                      "classes_absent": sorted(set(canon) - set(c)), "per_class": {k: c.get(k, 0) for k in canon}}
                                 for ds, c in per_ds.items()}
    pooled = collections.Counter()
    for c in per_ds.values():
        pooled.update(c)
    absent = [c for c in canon if pooled.get(c, 0) == 0]
    thin = {c: pooled.get(c, 0) for c in canon if 0 < pooled.get(c, 0) < 100}
    report = {"crops": crops, "n_crops": len(crops), "n_classes": len(canon), "scope": scope,
              "pv_split_counts": {s: dict(c) for s, c in split_counts.items()},
              "sources": sources, "pooled_real_world_images_per_class": {c: pooled.get(c, 0) for c in canon},
              "classes_with_no_real_world_image": absent, "classes_with_under_100_real_world_images": thin,
              "inconsistencies": issues}
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(crops)} crops, {len(canon)} classes; inconsistencies: {len(issues)}")
    for i in issues:
        print("  -", i)
    for k, v in sources.items():
        if isinstance(v, dict) and "identical_order" in v:
            print(f"  {k}: n={v['n']} identical_order={v['identical_order']}")
    print("no real-world image:", absent)
    print("<100 real-world:", thin)


if __name__ == "__main__":
    main()
