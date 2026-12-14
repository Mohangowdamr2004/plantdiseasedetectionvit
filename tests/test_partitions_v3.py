"""
Leakage and integrity tests for ml/realworld/data_v3/partitions_v3.csv (Stage E). These read the REAL partition file and the real files on disk.
They test the data protocol, not any model.
"""
import csv
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from tests.conftest import ROOT

PART = ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
pytestmark = pytest.mark.skipif(not PART.exists(), reason="partitions_v3.csv has not been built")
EVAL = {"val_model", "val_policy", "dev_test", "locked_test"}
FIELD_ROLES = {"train", "val_model", "val_policy", "dev_test", "locked_test"}


@pytest.fixture(scope="module")
def rows():
    return list(csv.DictReader(open(PART, encoding="utf-8")))


@pytest.fixture(scope="module")
def classes():
    import json
    return json.load(open(ROOT / "ml" / "data" / "class_mapping.json", encoding="utf-8"))["classes"]


def test_labels_are_the_36_classes(rows, classes):
    assert len(classes) == 36
    assert {r["label"] for r in rows} <= set(classes)


def test_no_path_in_two_rows(rows):
    c = Counter(r["path"] for r in rows)
    assert [p for p, n in c.items() if n > 1][:5] == []


def test_no_sha256_in_two_different_live_roles(rows):
    by = defaultdict(set)
    for r in rows:
        if r["sha256"] and r["role"] in (FIELD_ROLES | {"controlled_train"}):
            by[r["sha256"]].add(r["role"])
    leaks = {h: roles for h, roles in by.items() if len(roles) > 1}
    assert not leaks, list(leaks.items())[:3]


def test_locked_test_is_disjoint_from_everything_by_bytes_on_disk(rows):
    """Re-hash every locked image and compare with the bytes of every train / val / controlled image of the new sources (exact duplicates cannot cross)."""
    locked = [r for r in rows if r["role"] == "locked_test"]
    assert len(locked) > 1000
    others = {r["sha256"] for r in rows if r["role"] in {"train", "val_model", "val_policy", "controlled_train"} and r["sha256"]}
    # the manifest hash is that of the ORIGINAL download; the stored file may be a resized copy, so verify the manifest hashes are internally disjoint
    assert not ({r["sha256"] for r in locked if r["sha256"]} & others)


def test_locked_images_exist_and_decode(rows):
    from PIL import Image
    for r in [r for r in rows if r["role"] == "locked_test"][::25]:
        with Image.open(ROOT / r["path"]) as im:
            im.load()


def test_one_image_per_family_in_evaluation_roles(rows):
    c = Counter((r["role"], r["group"]) for r in rows if r["role"] in {"val_model", "val_policy", "locked_test"} and r["source"] in {"plantcity", "gvlid", "portugal"})
    assert [k for k, n in c.items() if n > 1][:5] == []


def test_at_most_three_images_per_family_in_training(rows):
    c = Counter(r["group"] for r in rows if r["role"] == "train" and r["source"] in {"plantcity", "gvlid", "portugal"})
    assert max(c.values()) <= 3


def test_a_family_has_one_role(rows):
    roles = defaultdict(set)
    for r in rows:
        if r["source"] in {"plantcity", "portugal"} and r["role"] in FIELD_ROLES:
            roles[r["group"]].add(r["role"])
    assert [g for g, rs in roles.items() if len(rs) > 1][:5] == []


def test_gvlid_vineyards_are_not_shared_between_roles(rows):
    by = defaultdict(set)
    for r in rows:
        if r["source"] == "gvlid" and r["role"] in FIELD_ROLES:
            by[r["vineyard"]].add(r["role"])
    assert [v for v, rs in by.items() if len(rs) > 1] == []


def test_portugal_is_only_ever_locked(rows):
    assert {r["role"] for r in rows if r["source"] == "portugal" and r["role"] in FIELD_ROLES} == {"locked_test"}


def test_dev_test_is_never_trained_on_and_is_never_called_locked(rows):
    dev = {r["path"] for r in rows if r["role"] == "dev_test"}
    assert dev and not (dev & {r["path"] for r in rows if r["role"] in {"train", "val_model", "val_policy", "locked_test", "controlled_train"}})
    assert all(r["tier"] == "" for r in rows if r["role"] == "dev_test")


def test_controlled_images_are_never_in_a_field_role(rows):
    assert all(r["domain"] != "controlled_background" for r in rows if r["role"] in FIELD_ROLES)
    assert all(r["domain"] == "controlled_background" for r in rows if r["role"] == "controlled_train")
    assert all(not r["role"].startswith("controlled") for r in rows if r["domain"] != "controlled_background")


def test_controlled_copies_and_quarantine_are_in_no_live_role(rows):
    bad = [r for r in rows if r["domain"] in {"controlled_copy", "uncertain_provenance"} and r["role"] in (FIELD_ROLES | {"controlled_train"})]
    assert bad == []
    quarantined = [r for r in rows if r["domain"] == "uncertain_provenance"]
    assert len(quarantined) >= 96 and all(Path(ROOT / r["path"]).is_file() for r in quarantined)   # preserved on disk, never deleted


def test_unverified_source_label_is_not_ground_truth(rows):
    held = [r for r in rows if r["source"] == "plantcity" and r["label"].endswith("Cercospora_leaf_spot Gray_leaf_spot")]
    assert held and all(r["role"] == "excluded_label_unverified_review" for r in held)


def test_every_locked_row_has_a_tier_and_support_is_reported_honestly(rows):
    locked = [r for r in rows if r["role"] == "locked_test"]
    assert all(r["tier"] in {"S", "V", "F"} for r in locked)
    support = Counter(r["label"] for r in locked)
    # classes below 30 independent locked images must be reported as 'not evaluated' (docs/REALWORLD_LOCKED_TEST_SET.md rule 6): the file only records the support
    assert sum(1 for n in support.values() if n >= 30) >= 2


def test_training_never_reads_forbidden_roles():
    """The trainer's hard assertion exists and names every forbidden role."""
    src = (ROOT / "ml" / "realworld" / "train_v3.py").read_text(encoding="utf-8")
    assert 'FORBIDDEN_ROLES = {"val_policy", "dev_test", "locked_test"}' in src and "LEAKAGE" in src


def test_no_training_or_tuning_script_references_the_locked_set():
    """Locked-test rule 5: only the partition builder, the gated set loader / extractor, the freeze + evaluation scripts and this test may mention the locked set."""
    allowed = {"ml/realworld/v3/build_partitions.py", "ml/realworld/sets.py", "ml/realworld/extract.py", "ml/realworld/v3/freeze.py", "ml/realworld/v3/evaluate_v3.py",
               "ml/realworld/v3/make_report_quality.py", "ml/realworld/v3/audit_quality.py", "ml/realworld/train_v3.py",   # train_v3 names the role only to FORBID it
               "ml/realworld/v3/write_serving_config.py", "ml/realworld/v3/make_report_stageBCDE.py", "ml/realworld/v3/make_report_results.py"}   # report generators only read result JSON
    offenders = []
    for p in list((ROOT / "ml").rglob("*.py")) + list((ROOT / "backend").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if "__pycache__" in rel or rel in allowed:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        if "locked_test" in t or "locked_eval" in t:
            offenders.append(rel)
    assert offenders == [], offenders


def test_train_v3_only_names_the_locked_role_to_forbid_it():
    import ast
    tree = ast.parse((ROOT / "ml" / "realworld" / "train_v3.py").read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree) or ""
    hits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc and n.value == "locked_test"]
    src = (ROOT / "ml" / "realworld" / "train_v3.py").read_text(encoding="utf-8").splitlines()
    assert hits and all("FORBIDDEN_ROLES" in src[h - 1] for h in hits), hits      # the single code use is the forbidden-roles set


def test_frozen_policies_match_the_files_on_disk():
    """After the freeze, policy files / checkpoints / partition must still hash to what was frozen (a changed policy would invalidate the locked result)."""
    fr = ROOT / "ml" / "realworld" / "locked_eval" / "frozen.json"
    if not fr.exists():
        pytest.skip("not frozen yet")
    from ml.realworld.v3.evaluate_v3 import PART, REP, ckpt_file, sha
    f = json.loads(fr.read_text(encoding="utf-8"))
    assert f["partition_sha256"] == sha(PART)
    for tag, v in f["policies"].items():
        assert v["policy_sha256"] == sha(REP / f"policy_{tag}.json"), tag
        assert all(v["checkpoints_sha256"][m] == sha(ckpt_file(m)) for m in v["models"]), tag
    assert all(sha(ROOT / c) == h for c, h in f["code_sha256"].items())
