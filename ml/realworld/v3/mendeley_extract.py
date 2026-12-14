"""
mendeley_extract.py  (Stage B, step 2)
--------------------------------------
Copies ONLY the eligible, validated images of Mendeley archive A (ml/reports/realworld_v3/mendeley_candidates.csv, status == eligible) out of the ZIP, byte-for-byte (SHA-256 unchanged), into
ml/realworld/data_v3/controlled_mendeley/<class>/ and writes ml/realworld/data_v3/controlled_mendeley_manifest.csv.  The ZIP files are only read.

Every image carries the domain label `controlled_background` (never `field`), its provenance, its duplicate-family id and the verification status. Partition assignment (train / val) is NOT
done here: it is made in Stage E together with the real-world data, family by family.
    python -m ml.realworld.v3.mendeley_extract
"""
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.list_zip import ZIPS
from ml.ood.quality import sharpness

REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
OUT = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "controlled_mendeley"
MAN = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "controlled_mendeley_manifest.csv"


def main():
    classes, _ = load_class_mapping()
    rows = list(csv.DictReader(open(REP / "mendeley_candidates.csv", encoding="utf-8")))
    z = zipfile.ZipFile(ZIPS["A_without_augmentation"])
    out = []
    for r in rows:
        if r["status"] != "eligible":
            continue
        assert r["class"] in classes
        data = z.read(r["member"])
        sha = hashlib.sha256(data).hexdigest()
        name = PurePosixPath(r["member"]).name.replace(" ", "_").replace("(", "").replace(")", "")
        d = OUT / r["class"].replace("(", "").replace(")", "").replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"A__{name}"
        p.write_bytes(data)
        with Image.open(p) as im:
            w, h = im.size
            sh = sharpness(im.convert("RGB"))
        out.append({"image_id": f"mendeleyA:{sha[:16]}", "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"), "label": r["class"], "domain": "controlled_background",
                    "source": "Mendeley Data 10.17632/tywbtsjrjv.1, archive A (without augmentation)", "license": "CC0 1.0 (as stated on the Mendeley record; not verifiable inside the archive)",
                    "original_member": r["member"], "sha256": sha, "width": w, "height": h, "sharpness": round(sh, 1), "family_id": f"A{r['family_id']}", "family_size": r["family_size"],
                    "verification_status": "validated: no verified match among 24 same-class + 4 other-class candidates (ORB inliers <= 12), no label conflict, not an embedding outlier",
                    "augmentation_family": "original photograph (archive A is the 'without augmentation' archive); family = other eligible images that match it", "partition": "unassigned"})
    with open(MAN, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    per = Counter(o["label"] for o in out)
    fam = defaultdict(set)
    for o in out:
        fam[o["label"]].add(o["family_id"])
    summ = {"eligible_images": len(out), "independent_families": sum(len(v) for v in fam.values()), "per_class_images": {c: per.get(c, 0) for c in classes}, "per_class_families": {c: len(fam.get(c, ())) for c in classes},
            "bytes": sum((PROJECT_ROOT / o["path"]).stat().st_size for o in out)}
    (REP / "mendeley_extract_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "per_class_images" and k != "per_class_families"}), "| files in", OUT)


if __name__ == "__main__":
    main()
