"""Phase 7 (Stages A-B) integrity tests: the Stage A correction, the validated Mendeley controlled dataset, scope and preservation. They read the real project files and skip with a reason when a file has not
been generated; nothing is mocked."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "ml/realworld/data_v3"
REP = ROOT / "ml/reports/realworld_v3"
CLASSES = json.load(open(ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]


def need(p):
    if not Path(p).is_file():
        pytest.skip(f"{p} not generated")
    return Path(p)


def test_scope_is_still_exactly_14_crops_and_36_classes():
    assert len(CLASSES) == 36 and len({c.split("___")[0] for c in CLASSES}) == 14
    for extra in ("Apple___Apple_scab", "Apple___Black_rot", "Background_without_leaves"):
        assert extra not in CLASSES
    rec = json.load(open(ROOT / "ml/reports/realworld/preserved_assets_sha256.json", encoding="utf-8"))["files"]
    h = hashlib.sha256((ROOT / "ml/data/class_mapping.json").read_bytes()).hexdigest()
    assert rec["ml/data/class_mapping.json"] == h


def test_stageA_corrected_splits_cover_every_historical_row_once():
    corr = list(csv.DictReader(open(need(V3 / "splits_corrected.csv"), encoding="utf-8")))
    hist = list(csv.DictReader(open(ROOT / "ml/realworld/data/splits.csv", encoding="utf-8")))
    assert len(corr) == len(hist) and [r["path"] for r in corr] == [r["path"] for r in hist]
    assert all(c["historical_split"] == h["split"] and c["label"] == h["label"] for c, h in zip(corr, hist))
    assert all(r["label"] in CLASSES for r in corr)


def test_no_controlled_copy_or_uncertain_image_remains_in_a_field_role():
    corr = list(csv.DictReader(open(need(V3 / "splits_corrected.csv"), encoding="utf-8")))
    live = {"train", "val_model", "val_policy", "test"}
    bad = [r for r in corr if r["domain"] in ("controlled_copy", "uncertain_provenance") and r["corrected_split"] in live]
    assert not bad
    ext = [r for r in corr if r["dataset"] == "plantdoc_extended" and r["domain"] == "controlled_copy"]
    assert len(ext) == 184 and all(r["corrected_split"] in ("removed_from_field_roles", "excluded") for r in ext)


def test_every_changed_row_is_logged_with_a_reason_and_matches_the_summary():
    corr = list(csv.DictReader(open(need(V3 / "splits_corrected.csv"), encoding="utf-8")))
    log = list(csv.DictReader(open(need(V3 / "corrections.csv"), encoding="utf-8")))
    changed = [r for r in corr if r["corrected_split"] != r["historical_split"]]
    assert [r["path"] for r in changed] == [r["path"] for r in log] and all(r["correction_reason"] for r in log)
    s = json.load(open(REP / "stageA_summary.json", encoding="utf-8"))
    assert s["rows_changed"] == len(log) and s["test_images_removed"] == sum(1 for r in log if r["historical_split"] == "test")


def test_the_31_overlapping_plantdoc_extended_test_images_are_all_verified_copies():
    corr = list(csv.DictReader(open(need(V3 / "splits_corrected.csv"), encoding="utf-8")))
    t = [r for r in corr if r["dataset"] == "plantdoc_extended" and r["historical_split"] == "test" and r["domain"] == "controlled_copy"]
    assert len(t) == 31 and all(int(r["inliers"]) >= 25 for r in t)


def test_mendeley_manifest_scope_domain_and_integrity():
    man = list(csv.DictReader(open(need(V3 / "controlled_mendeley_manifest.csv"), encoding="utf-8")))
    assert len(man) > 5000
    assert {r["label"] for r in man} <= set(CLASSES)
    assert all(r["domain"] == "controlled_background" and r["partition"] == "unassigned" for r in man)
    assert all("without augmentation" in r["source"] for r in man) and not any("with augmentation" in r["source"] and "without" not in r["source"] for r in man)
    assert len({r["sha256"] for r in man}) == len(man), "duplicate bytes inside the eligible set"
    import random
    for r in random.Random(0).sample(man, 150):
        assert hashlib.sha256((ROOT / r["path"]).read_bytes()).hexdigest() == r["sha256"]


def test_mendeley_eligible_images_are_exactly_the_eligible_candidates_and_none_is_a_byte_copy_of_mp_dataset():
    man = list(csv.DictReader(open(need(V3 / "controlled_mendeley_manifest.csv"), encoding="utf-8")))
    cand = list(csv.DictReader(open(need(REP / "mendeley_candidates.csv"), encoding="utf-8")))
    eligible = {r["member"] for r in cand if r["status"] == "eligible"}
    assert {r["original_member"] for r in man} == eligible
    mp = ROOT / "ml/mendeley/cache/mp_dataset.npz"
    if mp.is_file():
        mp_sha = set(np.load(mp)["sha256"].tolist())
        assert not any(r["sha256"] in mp_sha for r in man)


def test_original_zip_files_are_unchanged():
    rec = json.load(open(need(REP / "preserved_zip_sha256.json"), encoding="utf-8"))["files"]
    for k, v in rec.items():
        p = ROOT / v["file"]
        assert p.stat().st_size == v["bytes"]
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        assert h.hexdigest() == v["sha256"], k
        assert zipfile.ZipFile(p).testzip() is None


def test_historical_reports_carry_the_correction_notice():
    for d in ("REALWORLD_MODEL_COMPARISON.md", "REALWORLD_SCOPE_AND_DATA.md"):
        assert "CORRECTION NOTICE" in (ROOT / "docs" / d).read_text(encoding="utf-8")
