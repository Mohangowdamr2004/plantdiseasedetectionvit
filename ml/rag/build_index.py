"""
build_index.py
--------------
Builds the backend's LOCAL vector database (Qdrant embedded mode, directory backend/rag_store/):

  kb_text      the preserved knowledge base, one point per passage (bge-small text embeddings)
  ref_images   dataset-labelled reference photographs (the "reference" role of ml/field/roles.csv: a PlantVillage train subset (lab photographs) and half of
               PlantDoc-train (field photographs)) in the combined CLIP+ViT embedding space chosen on development data (ml/field/tune_policy.py).
               Each point keeps its dataset label, source, dataset and licence; a 256-px thumbnail is stored in backend/rag_store/thumbs/.

The reference labels are the DATASETS' labels. They are evidence the pipeline shows and compares against; they never modify a model.

    python -m ml.rag.build_index        (stop the backend first: Qdrant local mode locks its directory)
"""

import argparse
import shutil

import numpy as np
from PIL import Image

from backend.services.knowledge_base import KnowledgeBase
from ml.common.labels import crop_of, parse_label
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.field.extract_field_features import FEATURES
from ml.field.tune_policy import SPACES, load, roles, select
from ml.rag import kb_index
from ml.rag.vector_store import VectorStore

STORE = PROJECT_ROOT / "backend" / "rag_store"
REF = "ref_images"
THUMB = 256
SOURCES = {"pv_ref": ("lab", "PlantVillage (MP_dataset copy; the project does not record the original download source)", "as distributed with the PlantVillage dataset"),
           "plantdoc_train": ("field", "PlantDoc (agyaatcoder/PlantDoc, train split)", "cc-by-4.0")}


def build(store_path=STORE):
    classes = __import__("json").load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    cfg = __import__("json").load(open(PROJECT_ROOT / "backend/analysis_config.json", encoding="utf-8"))
    embed = SPACES[cfg["embedding_space"]]
    R = roles()
    pdt = load("plantdoc_train")
    role = np.array([R.get(str(p), "") for p in pdt["paths"]])
    parts = [("pv_ref", load("pv_ref")), ("plantdoc_train", select(pdt, (role == "reference") & (pdt["labels"] >= 0)))]
    if store_path.exists():
        shutil.rmtree(store_path)
    thumbs = store_path / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    vecs, payloads = [], []
    for name, d in parts:
        source, dataset, licence = SOURCES[name]
        e = embed(d)
        for i, (path, label) in enumerate(zip(d["paths"], d["labels"])):
            rid = len(payloads)
            info = parse_label(classes[int(label)])
            with Image.open(str(path)) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB, THUMB))
                im.save(thumbs / f"{rid}.jpg", quality=88)
            payloads.append({"ref_id": rid, "raw_label": classes[int(label)], "crop": crop_of(classes[int(label)]), "plant": info["plant"], "disease": info["disease"],
                             "is_healthy": info["is_healthy"], "source": source, "dataset": dataset, "license": licence})
            vecs.append(e[i])
    store = VectorStore(store_path)
    store.recreate(REF, len(vecs[0]))
    store.upsert(REF, np.stack(vecs), payloads)
    n_text = kb_index.build(store, kb=KnowledgeBase(kb_index.KB_DIR))
    print(f"reference images: {len(payloads)} ({sum(p['source'] == 'lab' for p in payloads)} lab + {sum(p['source'] == 'field' for p in payloads)} field); knowledge-base passages: {n_text}")
    store.close()
    return len(payloads), n_text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(STORE))
    from pathlib import Path
    build(Path(ap.parse_args().store))
