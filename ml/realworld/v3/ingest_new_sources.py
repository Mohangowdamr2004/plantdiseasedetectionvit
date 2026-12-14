"""
ingest_new_sources.py  (Stage E, step 1)
----------------------------------------
Extracts the MAPPED images (status `mapped_source_label` in source_inventory.MAPS) of the downloaded field sources PlantCity, Portugal and GVLiD from the Hugging Face cache into
    ml/realworld/data_v3/new_sources/<source>/<ClassDir>/<source>_<row>.jpg
and writes ml/realworld/data_v3/new_sources_manifest.csv.

* Labels are the SOURCES' OWN labels mapped by the author's table (not audited by a plant pathologist); `review_required` / `unsupported_condition` labels are NOT extracted.
* Each image is decoded, EXIF-orientation applied, metadata (EXIF) NOT carried over, long side capped at 1024 px (the locked-test rule asks >= 768 px kept, nothing below 512), saved JPEG q=92.
  SHA-256 of the ORIGINAL bytes is recorded so that a byte-identical file is recognised.
* GPS coordinates of GVLiD are NOT copied (the vineyard id is the only location information kept: it is the source-separation unit).
* Nothing existing is modified. Domain tag: `field_new_verified` (the sources are field smartphone / camera photographs; see docs/REALWORLD_DATA_ACQUISITION_PLAN.md for the caveats).
    python -m ml.realworld.v3.ingest_new_sources
"""
import csv
import glob
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v3.source_inventory import CACHE, MAPS, SOURCES, label_names

OUT = PROJECT_ROOT / "ml" / "realworld" / "data_v3"
MAX_SIDE = 1024
FIELDS = ["image_id", "path", "label", "domain", "source", "license", "source_label", "source_row", "sha256_original", "orig_width", "orig_height", "width", "height",
          "vineyard", "capture_time", "lighting", "weather", "cultivar", "date", "label_status"]


def main():
    rows, skipped = [], {}
    for key, (repo, sub, lic, desc) in SOURCES.items():
        if key == "tomato_bd":      # box-annotated detection set: nothing is mapped
            continue
        base = Path(glob.glob(str(CACHE / f"datasets--{repo.replace('/', '--')}" / "snapshots" / "*"))[0])
        names = label_names(open(base / "README.md", encoding="utf-8", errors="replace").read())
        n_row = 0
        for f in sorted(glob.glob(str(base / sub / "*.parquet"))):
            pf = pq.ParquetFile(f)
            meta = [c for c in pf.schema_arrow.names if c != "image"]
            for g in range(pf.num_row_groups):
                tb = pf.read_row_group(g).to_pydict()
                for i in range(len(tb["label"])):
                    row_id = n_row
                    n_row += 1
                    sname = names.get(int(tb["label"][i]), str(tb["label"][i]))
                    cls, status = MAPS[key].get(sname, (None, "out_of_scope"))
                    if status != "mapped_source_label":
                        skipped[(key, sname, status)] = skipped.get((key, sname, status), 0) + 1
                        continue
                    data = tb["image"][i]["bytes"]
                    sha = hashlib.sha256(data).hexdigest()
                    try:
                        with Image.open(io.BytesIO(data)) as im:
                            im.load()
                            ow, oh = im.size
                            im = ImageOps.exif_transpose(im).convert("RGB")
                    except Exception as e:  # noqa: BLE001 - recorded, never silent
                        skipped[(key, sname, f"unreadable:{type(e).__name__}")] = skipped.get((key, sname, f"unreadable:{type(e).__name__}"), 0) + 1
                        continue
                    if max(im.size) > MAX_SIDE:
                        s = MAX_SIDE / max(im.size)
                        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
                    d = OUT / "new_sources" / key / cls.replace("(", "").replace(")", "").replace(",", "")
                    d.mkdir(parents=True, exist_ok=True)
                    p = d / f"{key}_{row_id:06d}.jpg"
                    im.save(p, "JPEG", quality=92)
                    rows.append({"image_id": f"{key}:{sha[:16]}:{row_id}", "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"), "label": cls, "domain": "field_new_verified",
                                 "source": key, "license": lic, "source_label": sname, "source_row": row_id, "sha256_original": sha, "orig_width": ow, "orig_height": oh,
                                 "width": im.width, "height": im.height, "vineyard": tb["vineyard"][i] if "vineyard" in meta else "",
                                 "capture_time": tb["capture_time"][i] if "capture_time" in meta else "", "lighting": tb["lighting"][i] if "lighting" in meta else "",
                                 "weather": tb["weather"][i] if "weather" in meta else "", "cultivar": tb["cultivar"][i] if "cultivar" in meta else "",
                                 "date": tb["date"][i] if "date" in meta else "", "label_status": status})
            print(key, f, "rows so far", len(rows), flush=True)
    with open(OUT / "new_sources_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["source"], {}).setdefault(r["label"], 0)
        by[r["source"]][r["label"]] += 1
    summ = {"images": len(rows), "per_source_per_class": by, "not_extracted": {f"{a}|{b}|{c}": n for (a, b, c), n in skipped.items()}, "max_side": MAX_SIDE,
            "unique_original_sha256": len({r["sha256_original"] for r in rows})}
    (PROJECT_ROOT / "ml/reports/realworld_v3/ingest_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
