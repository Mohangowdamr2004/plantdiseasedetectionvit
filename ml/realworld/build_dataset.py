"""
build_dataset.py  (Phase 2, stage A)
------------------------------------
Standardises every REAL-WORLD (non-laboratory) photograph source used for the 14-crop / 36-class scope into ONE manifest, ml/realworld/data/manifest.csv:

  plantdoc_train / plantdoc_test   re-used, already standardised by ml/field/build_external_sets.py (agyaatcoder/PlantDoc, cc-by-4.0)
  plantpathology2021               re-used (timm/plant-pathology-2021, apache-2.0): apple rust / healthy; `origin_split` = validation | train
  digigreen                        re-used (DigiGreen/Crop_Disease_Images, cc-by-4.0)
  plantwild                        RE-EXTRACTED WITHOUT the earlier per-class cap (uqtwei2/PlantWild, cc-by-nc-nd-4.0, research use); unsupported rows re-used
  plantseg                         NEW  (LFTTim/plantseg_disease_segmentation = PlantSeg, Wei et al. 2024, cc-by-nc-nd-4.0); keeps host plant, disease, original
                                   split and the web page URL (used to group images that come from the same source page)
  plantdoc_extended                NEW  (MuzammilMax/Plant_Doc_Extended, cc-by-nc-sa-4.0): only the two classes no other real-world source covers
                                   (Tomato spider mites, Tomato target spot); every other class folder of that dataset is skipped (it re-packages PlantDoc)

Images are stored with the longest side <= 768 px under ml/realworld/data/<dataset>/ (git-ignored; nothing is redistributed). Labels come ONLY from the
datasets' own categories through explicit, reviewable mapping tables (below, plus ml/field/plantwild_mapping.json); nothing is labelled by a model.

Columns: path, dataset, source_category, label (one of the 36 classes or ""), supported (1 = supported crop AND class), license, origin_split, source_group, source_index
    python -m ml.realworld.build_dataset
"""
import csv
import glob
import io
import json
import re
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "ml" / "realworld" / "data"
OLD = PROJECT_ROOT / "ml" / "field" / "data" / "manifest.csv"
CACHE = Path.home() / ".cache" / "huggingface" / "hub"
MAX_SIDE = 768
FIELDS = ["path", "dataset", "source_category", "label", "supported", "license", "origin_split", "source_group", "source_index"]

# PlantSeg disease name (its `disease` column already starts with the host plant) -> class (only the diseases that have a class in the 36-class scope). Written by the project author from the PlantSeg class list.
PLANTSEG_TO_CLASS = {
    "apple rust": "Apple___Cedar_apple_rust",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
    "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
    "citrus greening disease": "Orange___Haunglongbing_(Citrus_greening)",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust": "Corn_(maize)___Common_rust_",
    "grape black rot": "Grape___Black_rot",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "squash powdery mildew": "Squash___Powdery_mildew",
    "strawberry leaf scorch": "Strawberry___Leaf_scorch",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}
SUPPORTED_PLANTSEG_HOSTS = {"apple", "bell pepper", "blueberry", "cherry", "citrus", "corn", "grape", "peach", "potato", "raspberry", "soybean", "squash", "strawberry", "tomato"}
EXTENDED_TO_CLASS = {"Tomato___Spider_mites Two-spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot": "Tomato___Target_Spot"}

rows = []


def save(img, dataset, name, source_category, label, license_, origin_split, source_group, source_index, supported=None):
    img = img.convert("RGB")
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    d = OUT / dataset
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.jpg"
    img.save(p, quality=90)
    rows.append({"path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"), "dataset": dataset, "source_category": source_category, "label": label,
                 "supported": int(bool(label) if supported is None else supported), "license": license_, "origin_split": origin_split,
                 "source_group": source_group, "source_index": source_index})


def reuse_old():
    """plantdoc_train, plantdoc_test, plantpathology2021, digigreen (+ the unsupported plantwild rows) exactly as already standardised."""
    n = 0
    for r in csv.DictReader(open(OLD, encoding="utf-8")):
        ds = r["dataset"]
        if ds == "plantwild" and r["supported"] == "1":
            continue                                    # re-extracted uncapped below
        origin = ""
        if ds == "plantpathology2021":
            origin = "validation" if "validation" in r["source_index"] else "train"
        elif ds in ("plantdoc_train", "plantdoc_test"):
            origin = "train" if ds == "plantdoc_train" else "test"
        rows.append({"path": r["path"], "dataset": ds, "source_category": r["source_category"], "label": r["label"], "supported": int(r["supported"]),
                     "license": r["license"], "origin_split": origin, "source_group": "", "source_index": r["source_index"]})
        n += 1
    print("re-used rows:", n, flush=True)


def plantwild_supported():
    z = zipfile.ZipFile(hf_hub_download("uqtwei2/PlantWild", "plantwild.zip", repo_type="dataset"))
    m = json.load(open(PROJECT_ROOT / "ml" / "field" / "plantwild_mapping.json", encoding="utf-8"))
    n = 0
    for name in sorted(z.namelist()):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        cls = name.split("/")[-2]
        if cls not in m["labels"]:
            continue
        save(Image.open(io.BytesIO(z.read(name))), "plantwild", f"pw_{re.sub('[^A-Za-z0-9]+', '_', cls)}_{Path(name).stem}", f"supported: {cls}", m["labels"][cls],
             "cc-by-nc-nd-4.0", "", "", name)
        n += 1
    print("plantwild supported:", n, flush=True)


def plantseg():
    files = sorted(glob.glob(str(CACHE / "datasets--LFTTim--plantseg_disease_segmentation" / "snapshots" / "*" / "data" / "train-*.parquet")))
    n = m = 0
    unknown = {}
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image", "plant", "disease", "split", "source_url"])
            for i in range(t.num_rows):
                plant, disease = str(t.column("plant")[i].as_py()).strip().lower(), str(t.column("disease")[i].as_py()).strip().lower()
                label = PLANTSEG_TO_CLASS.get(disease, "")
                if not label and plant not in SUPPORTED_PLANTSEG_HOSTS:
                    continue                                       # another crop: not needed (unsupported crops are tested elsewhere)
                if not label:
                    unknown[(plant, disease)] = unknown.get((plant, disease), 0) + 1
                url = t.column("source_url")[i].as_py() or ""
                save(Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])), "plantseg", f"ps_{n:05d}", f"{plant}: {disease}", label, "cc-by-nc-nd-4.0",
                     str(t.column("split")[i].as_py()), url, f"{Path(f).name}#{g}:{i}", supported=int(bool(label)))
                n += 1
                m += bool(label)
    print("plantseg rows", n, "mapped to a supported class", m, flush=True)
    print("plantseg unsupported-condition-of-supported-crop categories:", dict(sorted(unknown.items())), flush=True)


def plantdoc_extended():
    base = glob.glob(str(CACHE / "datasets--MuzammilMax--Plant_Doc_Extended" / "snapshots" / "*"))[0]
    n = 0
    for folder, label in EXTENDED_TO_CLASS.items():
        for f in sorted(glob.glob(str(Path(base) / folder / "*"))):
            try:
                img = Image.open(f)
                img.load()
            except Exception:                                       # noqa: BLE001 - unreadable file: skipped and counted below
                continue
            save(img, "plantdoc_extended", f"pde_{n:05d}", folder, label, "cc-by-nc-sa-4.0", "", "", f"{folder}/{Path(f).name}")
            n += 1
    print("plantdoc_extended rows", n, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reuse_old()
    plantwild_supported()
    plantseg()
    plantdoc_extended()
    with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("manifest rows", len(rows), "supported", sum(r["supported"] for r in rows))


if __name__ == "__main__":
    main()
