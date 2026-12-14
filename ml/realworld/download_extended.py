"""download_extended.py -- fetches ONLY the two class folders of MuzammilMax/Plant_Doc_Extended that no other real-world source covers (Tomato spider mites, Tomato target spot).
Some file names of that dataset contain characters Windows forbids ('?'); those files cannot be stored in the cache and are skipped (the count is printed)."""
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
files = [f for f in api.list_repo_files("MuzammilMax/Plant_Doc_Extended", repo_type="dataset") if f.startswith(("Tomato___Spider_mites", "Tomato___Target_Spot"))]
ok = skipped = 0
for f in files:
    try:
        hf_hub_download("MuzammilMax/Plant_Doc_Extended", f, repo_type="dataset")
        ok += 1
    except OSError:
        skipped += 1
print("downloaded", ok, "skipped (invalid Windows file name)", skipped, "of", len(files))
