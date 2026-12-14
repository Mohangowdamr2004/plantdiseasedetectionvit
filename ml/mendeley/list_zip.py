"""list_zip.py -- Stage 1a: structural listing of the two Mendeley archives (central directory only; nothing is extracted, nothing is decoded)."""
import collections
import json
import sys
import zipfile
from pathlib import PurePosixPath

from ml.common.plantvillage_data import PROJECT_ROOT

ZIPS = {"A_without_augmentation": PROJECT_ROOT / "Plant_leaf_diseases_dataset_without_augmentation (1).zip",
        "B_with_augmentation": PROJECT_ROOT / "Plant_leaf_diseases_dataset_with_augmentation.zip"}


def main():
    out = {}
    for key, p in ZIPS.items():
        z = zipfile.ZipFile(p)
        infos = z.infolist()
        files = [i for i in infos if not i.is_dir()]
        dirs = collections.Counter()
        ext = collections.Counter()
        depth = collections.Counter()
        per_dir = collections.Counter()
        for i in files:
            pp = PurePosixPath(i.filename)
            ext[pp.suffix.lower()] += 1
            depth[len(pp.parts)] += 1
            per_dir["/".join(pp.parts[:-1])] += 1
        top = collections.Counter(PurePosixPath(i.filename).parts[0] for i in files)
        out[key] = {"file": p.name, "archive_bytes": p.stat().st_size, "entries": len(infos), "files": len(files), "directories": len(infos) - len(files), "extensions": dict(ext),
                    "path_depth": dict(depth), "top_level": dict(top), "n_leaf_directories": len(per_dir), "leaf_dir_counts": dict(sorted(per_dir.items())),
                    "uncompressed_bytes": sum(i.file_size for i in files), "zip_testzip_first_bad": z.testzip(), "non_image_files": [i.filename for i in files if PurePosixPath(i.filename).suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp")][:50]}
        print(key, "files", len(files), "dirs", len(per_dir), "ext", dict(ext), "top", dict(top))
    (PROJECT_ROOT / "ml" / "reports" / "mendeley").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "ml" / "reports" / "mendeley" / "zip_listing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
