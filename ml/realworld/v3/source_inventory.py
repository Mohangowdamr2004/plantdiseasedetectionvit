"""
source_inventory.py  (Stage C)
------------------------------
Reads the DOWNLOADED candidate real-world sources (Hugging Face cache; ml/realworld/v3/download_stageC.py) and, without writing any training data, produces
  * an inventory per source: licence, record count, per-source-label counts, available collection metadata (vineyard, capture time, lighting, weather, crop), image size statistics,
  * the PROPOSED mapping of each source label to a Plantify class, with a verification status:
        mapped_source_label     the source's own label names the same crop AND condition (label comes from the source, not from a model)
        review_required         the source label is generic / differently defined (e.g. "leaf curl", "leaf blight") and may NOT be forced into a class
        unsupported_condition   a condition of a supported crop that has no Plantify class (kept as a negative for the verification stage, never as a class)
        out_of_scope            another crop
  * preview sheets (14 random images per mapped label, seeded) under docs/dataset_previews/acquisition/ so the images can be inspected by eye.
    python -m ml.realworld.v3.source_inventory
"""
import collections
import glob
import io
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw

from ml.common.plantvillage_data import PROJECT_ROOT

CACHE = Path.home() / ".cache" / "huggingface" / "hub"
REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
PREV = PROJECT_ROOT / "docs" / "dataset_previews" / "acquisition"

# source label -> (Plantify class | None, status).  Written by the project author from the sources' own class names; NOT audited by a plant pathologist.
MAPS = {
    "plantcity": {"tomato_bacterial_spot": ("Tomato___Bacterial_spot", "mapped_source_label"), "tomato_early_blight": ("Tomato___Early_blight", "mapped_source_label"),
                  "tomato_late_blight": ("Tomato___Late_blight", "mapped_source_label"), "tomato_leaf_mold": ("Tomato___Leaf_Mold", "mapped_source_label"),
                  "tomato_septoria_leaf": ("Tomato___Septoria_leaf_spot", "mapped_source_label"), "tomato_spider_mites": ("Tomato___Spider_mites Two-spotted_spider_mite", "mapped_source_label"),
                  "tomato_healthy_leaf": ("Tomato___healthy", "mapped_source_label"), "tomato_leaf_curl": (None, "review_required"),
                  "grape_normal_leaf": ("Grape___healthy", "mapped_source_label"), "apple_normal": ("Apple___healthy", "mapped_source_label"),
                  "corn_gray_leaf_spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "mapped_source_label"), "corn_normal_leaf": ("Corn_(maize)___healthy", "mapped_source_label"),
                  "cherry_normal_leaf": ("Cherry_(including_sour)___healthy", "mapped_source_label")},
    "portugal": {"Esca Complex": ("Grape___Esca_(Black_Measles)", "mapped_source_label"), "Healthy": ("Grape___healthy", "mapped_source_label"),
                 "Downy Mildew": (None, "unsupported_condition"), "Powdery Mildew": (None, "unsupported_condition"), "Erineum Mite": (None, "unsupported_condition")},
    "gvlid": {"black_rot": ("Grape___Black_rot", "mapped_source_label"), "esca": ("Grape___Esca_(Black_Measles)", "mapped_source_label"), "healthy": ("Grape___healthy", "mapped_source_label"),
              "leaf_blight": (None, "review_required")},
    "tomato_bd": {"0": (None, "review_required"), "1": (None, "review_required"), "2": (None, "review_required"), "3": (None, "review_required"), "4": (None, "review_required"),
                  "5": (None, "review_required"), "6": (None, "review_required")},
}
SOURCES = {"plantcity": ("Project-AgML/plantcity_leaf_disease_classification", "raw", "cc-by-4.0", "PlantCity, Khyber Pakhtunkhwa, Pakistan; smartphone; expert-supervised (Chitral / Charsadda)"),
           "portugal": ("Project-AgML/grapevine_leaf_disease_portugal", "data", "cc-by-4.0", "four vineyards, northern Portugal; Xiaomi Redmi Note 12 Pro; natural daylight; labelled from visible symptoms without laboratory confirmation"),
           "gvlid": ("Project-AgML/gvlid_grapevine_leaf_disease", "data", "cc-by-4.0", "28 vineyards, Maharashtra, India; smartphones; metadata per photo (vineyard, GPS, time, lighting, weather)"),
           "tomato_bd": ("Project-AgML/tomato_leaf_disease_detection", "data", "cc-by-4.0 (article licence; dataset licence not stated)", "Dinajpur / Thakurgaon / Kushtia, Bangladesh; Canon EOS M50; tomato fields; box-annotated (detection) set")}


def label_names(readme):
    m = re.match(r"^---\n(.*?)\n---\n", readme, re.S)
    fm = yaml.safe_load(m.group(1))
    di = fm["dataset_info"]
    di = di[0] if isinstance(di, list) else di
    for f in di["features"]:
        if f["name"] in ("label", "labels"):
            names = f["dtype"]["class_label"]["names"]
            return {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {i: str(v) for i, v in enumerate(names)}
    return {}


def main():
    inv = {}
    PREV.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261116)
    for key, (repo, sub, lic, desc) in SOURCES.items():
        base = glob.glob(str(CACHE / f"datasets--{repo.replace('/', '--')}" / "snapshots" / "*"))
        if not base:
            inv[key] = {"status": "not_downloaded"}
            continue
        base = Path(base[0])
        files = sorted(glob.glob(str(base / sub / "*.parquet")))
        if not files:
            inv[key] = {"status": "not_downloaded"}
            continue
        names = label_names(open(base / "README.md", encoding="utf-8", errors="replace").read())
        cnt, meta_cols, sample_rows, sizes = collections.Counter(), None, collections.defaultdict(list), []
        extra = collections.defaultdict(collections.Counter)
        n = 0
        for f in files:
            pf = pq.ParquetFile(f)
            cols = pf.schema_arrow.names
            meta_cols = [c for c in cols if c != "image"]
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=meta_cols).to_pydict()
                m = len(next(iter(t.values())))
                for i in range(m):
                    lab = t["label"][i] if "label" in t else None
                    name = names.get(int(lab), str(lab)) if lab is not None else "?"
                    cnt[name] += 1
                    sample_rows[name].append((f, g, i))
                    for c in ("vineyard", "lighting", "weather", "cultivar", "crop"):
                        if c in t:
                            extra[c][str(t[c][i])] += 1
                    n += 1
        mp = MAPS[key]
        table = []
        for name, c in sorted(cnt.items()):
            cls, status = mp.get(name, (None, "out_of_scope"))
            table.append({"source_label": name, "images": c, "plantify_class": cls, "status": status})
        inv[key] = {"repo": repo, "license": lic, "description": desc, "records": n, "metadata_columns": meta_cols, "labels": table,
                    "metadata_value_counts": {c: dict(v.most_common(12)) for c, v in extra.items()}}
        # preview sheets for mapped / review labels
        for name in cnt:
            cls, status = mp.get(name, (None, "out_of_scope"))
            if status not in ("mapped_source_label", "review_required"):
                continue
            picks = rng.sample(sample_rows[name], min(14, len(sample_rows[name])))
            tiles = []
            for f, g, i in picks:
                row = pq.ParquetFile(f).read_row_group(g, columns=["image"]).column("image")[i].as_py()
                tiles.append(Image.open(io.BytesIO(row["bytes"])).convert("RGB").resize((150, 150)))
            sheet = Image.new("RGB", (7 * 154, 20 + 2 * 154), "white")
            ImageDraw.Draw(sheet).text((3, 3), f"{key} | source label '{name}' | {status} | {cnt[name]} images | random sample of {len(tiles)} (seed 20261116)", fill="black")
            for k, t in enumerate(tiles):
                sheet.paste(t, ((k % 7) * 154 + 2, 20 + (k // 7) * 154))
            sheet.save(PREV / f"{key}__{re.sub('[^A-Za-z0-9]+', '_', name)}.jpg", quality=85)
        print(key, n, "records;", len(cnt), "labels", flush=True)
    (REP / "source_inventory.json").write_text(json.dumps(inv, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
