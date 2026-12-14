"""
plantvillage_data.py
--------------------
Shared access to the grouped split produced by ml/data/prepare_plantvillage.py.
Used by the ViT, MobileNetV2 and CNN pipelines so all three train and are
evaluated on exactly the same images.

Rules enforced here:
  * `load_split(..., split="test")` is allowed only when the caller says
    `allow_test=True`. Training code never sets it.
"""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "MP_dataset"
DEFAULT_MANIFEST = PROJECT_ROOT / "ml" / "data" / "manifest.csv"
DEFAULT_MAPPING = PROJECT_ROOT / "ml" / "data" / "class_mapping.json"

_AUG_SUFFIX = re.compile(r"_(90deg|180deg|270deg|flipLR|flipTB|new\w+?)$")


@dataclass(frozen=True)
class Sample:
    path: str        # absolute path
    rel: str         # path relative to the dataset root (as in the manifest)
    label: int
    label_name: str
    group: str
    split: str

    @property
    def is_original(self) -> bool:
        """True for the un-augmented original photo (no rotation/flip/jitter suffix)."""
        return not _AUG_SUFFIX.search(Path(self.rel).stem)


def load_class_mapping(mapping_path=DEFAULT_MAPPING):
    data = json.load(open(mapping_path, encoding="utf-8"))
    return data["classes"], data["class_to_index"]


def load_split(split, dataset_root=DEFAULT_DATASET, manifest_path=DEFAULT_MANIFEST,
               mapping_path=DEFAULT_MAPPING, allow_test=False):
    if split == "test" and not allow_test:
        raise PermissionError("The test split may only be loaded by an evaluation script (allow_test=True).")
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    classes, class_to_index = load_class_mapping(mapping_path)
    dataset_root = Path(dataset_root)
    out = []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != split:
                continue
            out.append(Sample(str(dataset_root / row["path"]), row["path"], class_to_index[row["label"]],
                              row["label"], row["group"], split))
    return out, classes


def class_counts(samples, num_classes):
    counts = [0] * num_classes
    for s in samples:
        counts[s.label] += 1
    return counts


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")
