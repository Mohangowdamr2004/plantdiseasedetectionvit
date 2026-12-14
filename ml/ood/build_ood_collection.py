"""
build_ood_collection.py
-----------------------
Builds the SEPARATE evaluation collections used to measure image validation / out-of-distribution (OOD) handling.
Nothing here is used for training any classifier. All sources are public datasets downloaded from the Hugging Face Hub
(and the Oxford/CelebA/etc. collections they mirror); they are used for local evaluation only and are NOT redistributed in
this repository (ml/ood/collection/ and ml/ood/field/ are generated, git-ignored artefacts; the manifests record provenance).

Collections
  ml/ood/collection/<category>/*.jpg      "unrelated" images that must NOT be accepted as a supported leaf photograph
      flowers           Oxford Flowers-102 (nkirschi/oxford-flowers, test shard)
      animals           Oxford-IIIT Pets (enterprise-explorers/oxford-pets) -- cats and dogs
      humans            CelebA face portraits (huggan/CelebA-faces-with-attributes, shard 0)  -- faces only
      buildings         Europe landmarks (SablikJan/europe-landmarks-classification)
      ground_soil       Natural ground textures (texturedesign/td01_natural-ground-textures, test set): 512x512 crops of
                        soil/gravel/sand/ground photographs -- NOT guaranteed to be agricultural soil
      unfamiliar_leaves Leaves of crops/plants outside the 14 supported crops: blackgram and (Aegle marmelos / hog plum / lemon)
                        leaves from the AgML collections (Project-AgML/*, cc-by-4.0)
  ml/ood/field/*.jpg                      PlantDoc test set (agyaatcoder/PlantDoc): in-the-wild web photographs of leaves of
                                          the supported crops. These SHOULD be accepted; they measure false rejection on
                                          realistic (non-PlantVillage) inputs and give a first field-photo accuracy estimate.
Every image gets a deterministic dev/test half (hash of its path). Methods and operating points may be chosen on the dev half only;
the test half is used for final reporting.

    python -m ml.ood.build_ood_collection
"""

import csv
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "ml" / "ood" / "collection"
FIELD = PROJECT_ROOT / "ml" / "ood" / "field"
SEED = 2026
PER_CATEGORY = 200
MAX_SIDE = 1024

# PlantDoc category -> PlantVillage class (only where the class exists in this project's 36; others stay unmapped)
PLANTDOC_TO_CLASS = {
    "Apple leaf": "Apple___healthy", "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy", "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy", "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_", "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy", "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus", "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold", "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}

rows = []  # manifest rows for the unrelated collection
field_rows = []


def half(rel):
    return "dev" if int(hashlib.sha1(rel.encode()).hexdigest(), 16) % 2 == 0 else "test"


def save(img, folder, name, category, source, license_, extra=None, manifest=None):
    img = img.convert("RGB")
    w0, h0 = img.size
    s = min(1.0, MAX_SIDE / max(w0, h0))
    if s < 1:
        img = img.resize((round(w0 * s), round(h0 * s)), Image.LANCZOS)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jpg"
    img.save(path, quality=92)
    rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    row = {"path": rel, "category": category, "source": source, "license": license_, "original_size": f"{w0}x{h0}", "half": half(rel)}
    row.update(extra or {})
    (manifest if manifest is not None else rows).append(row)


def from_parquet(repo, filename, category, license_, n, rng, label_col=None):
    pf = pq.ParquetFile(hf_hub_download(repo, filename, repo_type="dataset"))
    table = pf.read(columns=["image"] + ([label_col] if label_col else []))
    idx = list(range(table.num_rows))
    rng.shuffle(idx)
    col = table.column("image")
    for k, i in enumerate(idx[:n]):
        img = Image.open(io.BytesIO(col[i].as_py()["bytes"]))
        save(img, OUT / category, f"{repo.split('/')[1]}_{i:05d}", category, repo, license_, {"source_index": i})
    print(f"  {category}: {min(n, len(idx))} from {repo}")


def main():
    rng = random.Random(SEED)
    api = HfApi()
    print("flowers / animals / humans")
    from_parquet("nkirschi/oxford-flowers", "data/test-00000-of-00001-96eeec628415add6.parquet", "flowers", "unknown (Oxford Flowers-102)", PER_CATEGORY, rng)
    from_parquet("enterprise-explorers/oxford-pets", "data/train-00000-of-00001-ecc2afb43dedd5e0.parquet", "animals", "cc-by-sa-4.0", PER_CATEGORY, rng)
    from_parquet("huggan/CelebA-faces-with-attributes", "data/train-00000-of-00132.parquet", "humans", "CelebA: non-commercial research use", PER_CATEGORY, rng)

    print("buildings")
    z = zipfile.ZipFile(hf_hub_download("SablikJan/europe-landmarks-classification", "data/dataset.zip", repo_type="dataset"))
    names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
    rng.shuffle(names)
    for k, n in enumerate(names[:PER_CATEGORY]):
        save(Image.open(io.BytesIO(z.read(n))), OUT / "buildings", f"landmarks_{k:05d}", "buildings", "SablikJan/europe-landmarks-classification",
             "cc-by-sa-4.0", {"source_index": n})
    print(f"  buildings: {min(PER_CATEGORY, len(names))}")

    print("ground / soil textures")
    pngs = sorted(f for f in api.list_repo_files("texturedesign/td01_natural-ground-textures", repo_type="dataset")
                  if f.startswith("test/") and f.endswith(".png"))
    rng.shuffle(pngs)
    made = 0
    for fn in pngs[:12]:
        big = Image.open(hf_hub_download("texturedesign/td01_natural-ground-textures", fn, repo_type="dataset")).convert("RGB")
        for j in range(17):
            if made >= PER_CATEGORY:
                break
            x, y = rng.randint(0, big.width - 512), rng.randint(0, big.height - 512)
            save(big.crop((x, y, x + 512, y + 512)), OUT / "ground_soil", f"td01_{Path(fn).stem}_{j:02d}", "ground_soil",
                 "texturedesign/td01_natural-ground-textures", "cc-by-nc-4.0", {"source_index": f"{fn}@{x},{y}"})
            made += 1
    print(f"  ground_soil: {made}")

    print("unfamiliar crop / plant leaves")
    from_parquet("Project-AgML/blackgram_plant_leaf_disease_classification", "data/train-00000-of-00001.parquet", "unfamiliar_leaves", "cc-by-4.0", PER_CATEGORY // 2, rng)
    # three-plant dataset (raw config): Aegle marmelos, hog plum, lemon leaves -- stratified over its crop_type column
    pf3 = pq.ParquetFile(hf_hub_download("Project-AgML/three_plant_leaf_disease_classification", "raw/train-00000-of-00001.parquet", repo_type="dataset"))
    t3 = pf3.read(columns=["image", "crop_type"])
    by_crop = {}
    for i in range(t3.num_rows):
        by_crop.setdefault(t3.column("crop_type")[i].as_py(), []).append(i)
    per = PER_CATEGORY // 2 // len(by_crop)
    for crop in sorted(by_crop):
        idx = by_crop[crop]
        rng.shuffle(idx)
        for i in idx[:per]:
            save(Image.open(io.BytesIO(t3.column("image")[i].as_py()["bytes"])), OUT / "unfamiliar_leaves", f"threeplant_{crop}_{i:05d}".replace(" ", "_"),
                 "unfamiliar_leaves", "Project-AgML/three_plant_leaf_disease_classification (raw)", "cc-by-4.0", {"source_index": i, "crop": crop})
    print(f"  unfamiliar_leaves (three-plant): {per * len(by_crop)} over crops {sorted(by_crop)}")

    print("PlantDoc (in-the-wild photographs of SUPPORTED crops)")
    pf = pq.ParquetFile(hf_hub_download("agyaatcoder/PlantDoc", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    t = pf.read(columns=["image", "objects"])
    classes = json.load(open(PROJECT_ROOT / "ml" / "data" / "class_mapping.json", encoding="utf-8"))["classes"]
    assert all(v in classes for v in PLANTDOC_TO_CLASS.values()), "PlantDoc mapping refers to a class that does not exist"
    for i in range(t.num_rows):
        cats = t.column("objects")[i].as_py()["category"]
        cat = cats[0] if cats else ""
        save(Image.open(io.BytesIO(t.column("image")[i].as_py()["bytes"])), FIELD, f"plantdoc_{i:04d}", "plantdoc_field", "agyaatcoder/PlantDoc (PlantDoc test split)",
             "cc-by-4.0", {"source_index": i, "plantdoc_category": cat, "mapped_class": PLANTDOC_TO_CLASS.get(cat, ""), "n_objects": len(cats)}, manifest=field_rows)
    print(f"  plantdoc_field: {len(field_rows)} images, {sum(1 for r in field_rows if r['mapped_class'])} with a class that exists in this project")

    for path, data in ((OUT / "manifest.csv", rows), (FIELD / "manifest.csv", field_rows)):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in data for k in r}))
            w.writeheader()
            w.writerows(data)
    summary = {}
    for r in rows:
        summary.setdefault(r["category"], {"dev": 0, "test": 0})[r["half"]] += 1
    json.dump({"seed": SEED, "per_category_target": PER_CATEGORY, "counts": summary, "field_images": len(field_rows)},
              open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
