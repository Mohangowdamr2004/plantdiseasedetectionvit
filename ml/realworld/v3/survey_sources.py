"""
survey_sources.py  (Stage C)
----------------------------
Read-only survey of candidate real-world sources on the Hugging Face hub (Project-AgML collection + a few other repos found by keyword search): for every repository whose name concerns
one of the 14 crops, the dataset card is read and its licence, number of images, class names and the first lines of its description are tabulated. Nothing is downloaded except the small
README / dataset-card files. The result is a LEAD LIST: no label is trusted and no image is used until the acquisition plan (docs/REALWORLD_DATA_ACQUISITION_PLAN.md) has verified it.
    python -m ml.realworld.v3.survey_sources
"""
import json
import re

import yaml
from huggingface_hub import HfApi, hf_hub_download

from ml.common.plantvillage_data import PROJECT_ROOT

KEYS = ["tomato", "potato", "pepper", "corn", "maize", "apple", "cherry", "grape", "peach", "strawberr", "orange", "citrus", "soybean", "soya", "squash", "raspberr", "blueberr", "plant_doc",
        "plantcity", "leaf_disease", "image_safari", "plant_leaf", "pdsnet", "orchard"]
EXTRA = ["cqin/strawberry-disease", "Gluwxy/Strawberry_Disease", "uqtwei2/PlantWild", "DigiGreen/Crop_Disease_Images", "timm/plant-pathology-2021"]
SKIP = ("detection", "segmentation", "ripeness", "maturity", "weed", "yolo", "count", "depth", "bunch", "flower", "fruit_detection", "harvest", "variety", "quality", "factory", "trunk")


def main():
    api = HfApi()
    names = [d.id for d in api.list_datasets(author="Project-AgML", limit=1000)]
    cand = sorted({n for n in names if any(k in n.lower() for k in KEYS) and not any(s in n.lower() for s in SKIP)}) + EXTRA
    rows = []
    for rid in cand:
        try:
            info = api.dataset_info(rid, files_metadata=True)
            lic = next((t.split(":", 1)[1] for t in info.tags if t.startswith("license:")), "")
            size = sum((f.size or 0) for f in info.siblings) / 1e6
            txt = open(hf_hub_download(rid, "README.md", repo_type="dataset"), encoding="utf-8", errors="replace").read()
            fm = {}
            m = re.match(r"^---\n(.*?)\n---\n", txt, re.S)
            if m:
                try:
                    fm = yaml.safe_load(m.group(1)) or {}
                except Exception:  # noqa: BLE001
                    fm = {}
            labels = []
            for f in (fm.get("dataset_info") or {}).get("features", []) if isinstance(fm.get("dataset_info"), dict) else (fm.get("dataset_info") or [{}])[0].get("features", []):
                if f.get("name") in ("label", "labels", "disease", "class") and isinstance(f.get("dtype"), dict):
                    labels = list((f["dtype"].get("class_label") or {}).get("names", {}).values()) if isinstance(f["dtype"].get("class_label", {}).get("names"), dict) else []
            body = re.sub(r"^---\n.*?\n---\n", "", txt, count=1, flags=re.S).strip().replace("\n", " ")
            nex = None
            di = fm.get("dataset_info")
            if isinstance(di, dict):
                nex = sum(s.get("num_examples", 0) for s in di.get("splits", []))
            elif isinstance(di, list) and di:
                nex = sum(s.get("num_examples", 0) for s in di[0].get("splits", []))
            rows.append({"repo": rid, "license": lic or str(fm.get("license", "")), "images": nex, "size_mb": round(size), "classes": labels, "description": body[:420]})
        except Exception as e:  # noqa: BLE001 - recorded, not hidden
            rows.append({"repo": rid, "error": f"{type(e).__name__}: {str(e)[:100]}"})
    out = PROJECT_ROOT / "ml" / "reports" / "realworld_v3" / "source_survey.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(len(rows), "repositories surveyed;", sum('error' in r for r in rows), "errors")


if __name__ == "__main__":
    main()
