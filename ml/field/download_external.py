"""
download_external.py -- downloads the raw files of the INDEPENDENT external field-image datasets used for real-world evaluation into the
Hugging Face cache (nothing is copied into the repository, nothing is redistributed). Provenance and licenses: docs/DATASETS.md section 6.

  uqtwei2/PlantWild                     PlantWild v1 zip (in-the-wild web images, 89 classes)            cc-by-nc-nd-4.0 (research use)
  timm/plant-pathology-2021             FGVC8 Plant Pathology 2021: real apple-orchard photographs       apache-2.0   (ONE train shard + the validation split)
  DigiGreen/Crop_Disease_Images         farmer photographs annotated by agronomists (India)              cc-by-4.0
  agyaatcoder/PlantDoc                  PlantDoc train + test (web images)                               cc-by-4.0

    python -m ml.field.download_external
"""

from huggingface_hub import HfApi, hf_hub_download

JOBS = [
    ("DigiGreen/Crop_Disease_Images", "annotations.csv"),
    ("agyaatcoder/PlantDoc", "data/train-00000-of-00002.parquet"),
    ("agyaatcoder/PlantDoc", "data/train-00001-of-00002.parquet"),
    ("agyaatcoder/PlantDoc", "data/test-00000-of-00001.parquet"),
    ("uqtwei2/PlantWild", "plantwild.zip"),
]


def main():
    api = HfApi()
    for repo, fn in JOBS:
        print("downloading", repo, fn, flush=True)
        print("  ->", hf_hub_download(repo, fn, repo_type="dataset"), flush=True)
    files = api.list_repo_files("DigiGreen/Crop_Disease_Images", repo_type="dataset")
    print("DigiGreen images:", sum(f.startswith("images/") for f in files), flush=True)
    for f in files:
        if f.startswith("images/"):
            hf_hub_download("DigiGreen/Crop_Disease_Images", f, repo_type="dataset")
    pp = [f for f in api.list_repo_files("timm/plant-pathology-2021", repo_type="dataset") if f.startswith("data/")]
    print("plant-pathology files:", len(pp), pp[:2], pp[-2:], flush=True)
    for f in [x for x in pp if "validation" in x][:2] + [x for x in pp if "train-00000" in x][:1]:
        print("downloading plant-pathology", f, flush=True)
        hf_hub_download("timm/plant-pathology-2021", f, repo_type="dataset")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
