"""
download_more.py -- downloads two additional real-world datasets into the Hugging Face cache (nothing is copied into the repository):
  LFTTim/plantseg_disease_segmentation   PlantSeg (Wei et al. 2024): in-the-wild web photographs, 115 diseases, with host plant, disease, split, source_url.
                                         licence cc-by-nc-nd-4.0 (research use). AgML re-packaging of https://doi.org/10.5281/zenodo.13958858
  MuzammilMax/Plant_Doc_Extended         PlantDoc-style web photographs in PlantVillage folder names (adds tomato spider mites / target spot). cc-by-nc-sa-4.0
"""
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

for f in ["data/train-00000-of-00004.parquet", "data/train-00001-of-00004.parquet", "data/train-00002-of-00004.parquet", "data/train-00003-of-00004.parquet"]:
    print("downloading", f, flush=True)
    print(hf_hub_download("LFTTim/plantseg_disease_segmentation", f, repo_type="dataset"), flush=True)
print("downloading Plant_Doc_Extended", flush=True)
print(snapshot_download("MuzammilMax/Plant_Doc_Extended", repo_type="dataset"), flush=True)
print("DONE", flush=True)
