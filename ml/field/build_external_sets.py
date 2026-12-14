"""
build_external_sets.py
----------------------
Standardises the INDEPENDENT external field-image datasets (downloaded by ml/field/download_external.py) into ml/field/data/<dataset>/*.jpg
(longest side <= 768 px) plus ONE manifest, ml/field/data/manifest.csv. Nothing here is used to train a classifier.

Columns: path, dataset, source_category (the dataset's own label), label (the matching class of THIS project's 36 classes, or "" when the dataset's
category has no counterpart), crop (supported crop key or ""), supported (1 = a supported crop AND condition; 0 = not), license, source_index.

Datasets (provenance + licenses: docs/DATASETS.md section 6)
  plantdoc_train / plantdoc_test    agyaatcoder/PlantDoc            in-the-wild web photographs of 13 species          cc-by-4.0
  plantpathology2021                timm/plant-pathology-2021       real apple-orchard photographs (FGVC8)             apache-2.0   (single-label images: rust, healthy)
  digigreen                         DigiGreen/Crop_Disease_Images   smallholder-farmer photographs, expert-annotated   cc-by-4.0
  plantwild                         uqtwei2/PlantWild               in-the-wild web photographs, 89 classes            cc-by-nc-nd-4.0 (research use)
Dev / reference / test ROLES are assigned afterwards (ml/field/assign_roles.py) so that near-duplicates never straddle roles.

    python -m ml.field.build_external_sets [--datasets plantdoc digigreen plantpathology plantwild]
"""

import argparse
import csv
import glob
import io
import re
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from ml.common.labels import crop_key, crop_of
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.build_ood_collection import PLANTDOC_TO_CLASS

OUT = PROJECT_ROOT / "ml" / "field" / "data"
MAX_SIDE = 768
CACHE = Path.home() / ".cache" / "huggingface" / "hub"
rows = []

DIGIGREEN_TO_CLASS = {  # (crop, diagnosis) -> class; only SINGLE-diagnosis rows are used
    ("Potato", "Healthy"): "Potato___healthy", ("Potato", "Early Blight"): "Potato___Early_blight", ("Potato", "Late Blight"): "Potato___Late_blight",
    ("Maize", "Healthy"): "Corn_(maize)___healthy", ("Maize", "Turcicum Leaf Blight"): "Corn_(maize)___Northern_Leaf_Blight",
    ("Tomato", "Healthy"): "Tomato___healthy", ("Tomato", "Leaf Curl Virus"): "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    ("Tomato", "Early Blight"): "Tomato___Early_blight", ("Tomato", "Late Blight"): "Tomato___Late_blight",
}
SUPPORTED_CROPS_DIGIGREEN = {"Potato", "Maize", "Tomato"}


def classes():
    import json
    return json.load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]


def save(img, dataset, name, source_category, label, license_, source_index, supported=None):
    img = img.convert("RGB")
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    d = OUT / dataset
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.jpg"
    img.save(p, quality=90)
    rows.append({"path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"), "dataset": dataset, "source_category": source_category, "label": label,
                 "crop": crop_key(crop_of(label)) if label else "", "supported": int(bool(label) if supported is None else supported),
                 "license": license_, "source_index": source_index})


def plantdoc():
    for split, files in (("plantdoc_train", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]), ("plantdoc_test", ["data/test-00000-of-00001.parquet"])):
        n = 0
        for f in files:
            t = pq.ParquetFile(hf_hub_download("agyaatcoder/PlantDoc", f, repo_type="dataset")).read(columns=["image", "objects"])
            for i in range(t.num_rows):
                cats = t.column("objects")[i].as_py()["category"]
                cat = cats[0] if cats else ""
                multi = len(set(cats)) > 1                         # several different categories in one photograph: ambiguous label, excluded from scoring
                label = "" if multi else PLANTDOC_TO_CLASS.get(cat, "")
                save(Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])), split, f"{split}_{f[-20:-8]}_{i:05d}", cat, label, "cc-by-4.0", f"{f}#{i}",
                     supported=0 if multi else None)
                n += 1
        print(split, n, flush=True)


def digigreen():
    p = glob.glob(str(CACHE / "datasets--DigiGreen--Crop_Disease_Images" / "snapshots" / "*" / "annotations.csv"))[0]
    base = Path(p).parent
    n = m = 0
    for r in csv.DictReader(open(p, encoding="utf-8")):
        key = (r["crop"], r["diagnosis"])
        label = DIGIGREEN_TO_CLASS.get(key, "")
        # "supported" = a supported crop AND a condition this project has a class for; other crops / conditions are out of scope
        f = base / r["image_file"]
        if not f.is_file():
            continue
        save(Image.open(f), "digigreen", Path(r["image_file"]).stem, f"{r['crop']}: {r['diagnosis']}", label, "cc-by-4.0", r["image_file"])
        n += 1
        m += bool(label)
    print("digigreen", n, "mapped", m, flush=True)


def plantpathology():
    api = HfApi()
    names = {"rust": "Apple___Cedar_apple_rust", "healthy": "Apple___healthy"}
    files = [f for f in api.list_repo_files("timm/plant-pathology-2021", repo_type="dataset") if f.startswith("data/") and ("validation" in f or "train-00000" in f)]
    n = m = 0
    for f in files:
        pf = pq.ParquetFile(hf_hub_download("timm/plant-pathology-2021", f, repo_type="dataset"))
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image", "label_names", "image_id"])
            for i in range(t.num_rows):
                ln = t.column("label_names")[i].as_py()
                if len(ln) != 1:       # multi-label photographs are ambiguous for a single-label classifier: excluded
                    continue
                lab = names.get(ln[0], "")
                save(Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])), "plantpathology2021", f"pp21_{t.column('image_id')[i].as_py().split('.')[0]}",
                     f"apple {ln[0]}", lab, "apache-2.0", f"{f}#{g}:{i}", supported=int(bool(lab)))
                n += 1
                m += bool(lab)
    print("plantpathology2021", n, "mapped", m, flush=True)


def plantwild():
    import json
    import random
    z = zipfile.ZipFile(hf_hub_download("uqtwei2/PlantWild", "plantwild.zip", repo_type="dataset"))
    m = json.load(open(PROJECT_ROOT / "ml" / "field" / "plantwild_mapping.json", encoding="utf-8"))   # reviewed class mapping (see that file)
    cap = m["caps"]
    by_class = {}
    for name in z.namelist():
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            by_class.setdefault(name.split("/")[-2], []).append(name)
    n = mapped = 0
    for cls in sorted(by_class):
        if cls in m["labels"]:
            label, kind, limit = m["labels"][cls], "supported", cap["supported"]
        elif cls in m["unsupported_condition_of_supported_crop"]:
            label, kind, limit = "", "unsupported_condition_of_supported_crop", cap["unsupported_condition_of_supported_crop"]
        elif cls in m["unsupported_crop"]:
            label, kind, limit = "", "unsupported_crop", cap["unsupported_crop"]
        else:
            continue
        names = sorted(by_class[cls])
        random.Random(2026).shuffle(names)
        for k, name in enumerate(names[:limit]):
            save(Image.open(io.BytesIO(z.read(name))), "plantwild", f"pw_{re.sub('[^A-Za-z0-9]+', '_', cls)}_{k:04d}", f"{kind}: {cls}", label, "cc-by-nc-nd-4.0", name,
                 supported=int(bool(label)))
            n += 1
            mapped += bool(label)
    print("plantwild", n, "images;", mapped, "mapped to a supported class", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["plantdoc", "digigreen", "plantpathology", "plantwild"])
    args = ap.parse_args()
    assert all(v in classes() for v in PLANTDOC_TO_CLASS.values()) and all(v in classes() for v in DIGIGREEN_TO_CLASS.values())
    mf = OUT / "manifest.csv"
    old = list(csv.DictReader(open(mf, encoding="utf-8"))) if mf.is_file() else []
    keep = [r for r in old if not any(r["dataset"].startswith(d) for d in [x.replace("plantpathology", "plantpathology2021") for x in args.datasets])]
    rows.extend(keep)
    OUT.mkdir(parents=True, exist_ok=True)
    for d in args.datasets:
        {"plantdoc": plantdoc, "digigreen": digigreen, "plantpathology": plantpathology, "plantwild": plantwild}[d]()
    with open(mf, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "dataset", "source_category", "label", "crop", "supported", "license", "source_index"])
        w.writeheader()
        w.writerows(rows)
    print("manifest rows", len(rows))


if __name__ == "__main__":
    main()
