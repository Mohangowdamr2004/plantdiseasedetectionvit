"""download_stageC.py -- downloads the candidate real-world sources chosen in Stage C into the Hugging Face cache (nothing is copied into the repository; licences: docs/REALWORLD_DATA_ACQUISITION_PLAN.md).
Order = priority: Bangladesh tomato leaves (target spot lead), PlantCity raw images (tomato weak classes, spider mites), grapevine Portugal (Esca), GVLiD (Esca / black rot / leaf blight)."""
from huggingface_hub import hf_hub_download

JOBS = [("Project-AgML/tomato_leaf_disease_detection", ["data/train-00000-of-00001.parquet"]),
        ("Project-AgML/plantcity_leaf_disease_classification", [f"raw/train-0000{i}-of-00004.parquet" for i in range(4)]),
        ("Project-AgML/grapevine_leaf_disease_portugal", [f"data/train-0000{i}-of-00004.parquet" for i in range(4)]),
        ("Project-AgML/gvlid_grapevine_leaf_disease", [f"data/train-0000{i}-of-00004.parquet" for i in range(4)])]
for repo, files in JOBS:
    hf_hub_download(repo, "README.md", repo_type="dataset")
    for f in files:
        print("downloading", repo, f, flush=True)
        hf_hub_download(repo, f, repo_type="dataset")
print("DONE", flush=True)
