"""
build_index_rw.py  (Phase 4)
----------------------------
Builds the NEW, separately versioned visual+text vector database of the real-world profile (default: backend/rag_store_rw_v2/). The original store backend/rag_store/ is
never opened for writing.

  ref_images   PlantVillage reference photographs (30 per class, TRAIN split) + every real-world TRAIN photograph of ml/realworld/data/splits.csv
               (group-disjoint from validation and test), in the embedding space chosen by the retrieval evaluation (default CLIP + ViT-v2 penultimate embedding)
               payload: ref_id, raw_label, crop, plant, disease, is_healthy, source ('lab' | 'field'), dataset, license, origin (original dataset id)
  kb_text      the preserved knowledge base (one point per passage, bge-small text embeddings), identical to the original index

    python -m ml.realworld.build_index_rw --space clip+vit_rw_v2 --store backend/rag_store_rw_v2
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from backend.services.knowledge_base import KnowledgeBase
from ml.common.labels import crop_of, parse_label
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.rag import kb_index
from ml.rag.vector_store import VectorStore
from ml.realworld.retrieval import embed
from ml.realworld.sets import DATA, get_set

THUMB = 256
LICENSES = {"plantdoc_train": "cc-by-4.0", "plantdoc_extended": "cc-by-nc-sa-4.0", "plantwild": "cc-by-nc-nd-4.0 (research use)", "plantseg": "cc-by-nc-nd-4.0 (research use)",
            "plantpathology2021": "apache-2.0", "digigreen": "cc-by-4.0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="clip+vit_rw_v2")
    ap.add_argument("--store", default=str(PROJECT_ROOT / "backend" / "rag_store_rw_v2"))
    args = ap.parse_args()
    store_path = Path(args.store)
    if store_path.name == "rag_store":
        raise SystemExit("refusing to rebuild the ORIGINAL store; choose a new directory")
    classes, _ = load_class_mapping()
    if store_path.exists():
        shutil.rmtree(store_path)
    (store_path / "thumbs").mkdir(parents=True)
    pv = get_set("pv_ref")
    rw = get_set("rw_train")
    vecs = np.concatenate([embed("pv_ref", args.space), embed("rw_train", args.space)]).astype(np.float32)
    payloads = []
    for name, d, source in (("pv_ref", pv, "lab"), ("rw_train", rw, "field")):
        for i, (p, lab) in enumerate(zip(d["paths"], d["labels"])):
            rid = len(payloads)
            info = parse_label(classes[int(lab)])
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB, THUMB))
                im.save(store_path / "thumbs" / f"{rid}.jpg", quality=88)
            ds = d["dataset"][i]
            payloads.append({"ref_id": rid, "raw_label": classes[int(lab)], "crop": crop_of(classes[int(lab)]), "plant": info["plant"], "disease": info["disease"],
                             "is_healthy": info["is_healthy"], "source": source,
                             "dataset": "PlantVillage (MP_dataset copy; original download source not recorded)" if source == "lab" else ds,
                             "license": "as distributed with PlantVillage" if source == "lab" else LICENSES.get(ds, "see docs/DATASETS.md")})
    store = VectorStore(store_path)
    store.recreate("ref_images", vecs.shape[1])
    store.upsert("ref_images", vecs, payloads)
    n_text = kb_index.build(store, kb=KnowledgeBase(kb_index.KB_DIR))
    print(f"reference images: {len(payloads)} ({len(pv['paths'])} laboratory + {len(rw['paths'])} real-world), dimension {vecs.shape[1]}; knowledge-base passages: {n_text}")
    store.close()


if __name__ == "__main__":
    main()
