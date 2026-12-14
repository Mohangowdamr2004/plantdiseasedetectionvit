"""
audit_quality.py  (Phase 1: dataset quality)
--------------------------------------------
Independent, read-only audit of every image collection used by the real-world pipeline. It trusts no earlier report: it re-opens files, re-hashes them and
recomputes the counts.

  collections   field (ml/realworld/data_v3/splits_corrected.csv: the Stage A corrected historical roster),
                new_sources (PlantCity / Portugal / GVLiD, ingested, not yet partitioned),
                mendeley (controlled-background archive A, validated), plantvillage (MP_dataset, ml/data/manifest.csv)
  checks        file exists + decodes; exact (SHA-256) duplicates inside and ACROSS roles / domains / collections (= leakage); quarantine integrity (96 images,
                none in a live role); label status; per-class support by domain and source; source concentration (a class whose field photographs
                come from one source is a source-bias risk); resolution; sharpness (sampled); class imbalance.
  output        ml/reports/realworld_v3/dataset_quality.json and docs/DATASET_QUALITY_REPORT.md

Nothing is modified, moved or deleted.
"""
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.ood.quality import min_side, sharpness

V3 = PROJECT_ROOT / "ml" / "realworld" / "data_v3"
OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
LIVE = ("train", "val_model", "val_policy", "test")


def sha_and_size(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        with Image.open(path) as im:
            im.load()
            return h.hexdigest(), im.size, None
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {str(e)[:80]}"


def sharp_of(path):
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            return min_side(im), sharpness(im)
    except Exception:  # noqa: BLE001
        return None, None


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def main():
    t0 = time.time()
    classes, _ = load_class_mapping()
    field = read(V3 / "splits_corrected.csv")
    new = read(V3 / "new_sources_manifest.csv")
    mend = read(V3 / "controlled_mendeley_manifest.csv")
    pv = read(PROJECT_ROOT / "ml" / "data" / "manifest.csv")
    print(f"field {len(field)}  new {len(new)}  mendeley {len(mend)}  plantvillage {len(pv)}", flush=True)

    items = []   # (collection, role, domain, source, label, abs_path)
    for r in field:
        items.append(("field", r["corrected_split"], r["domain"], r["dataset"], r["label"], PROJECT_ROOT / r["path"]))
    for r in new:
        items.append(("new_sources", "unpartitioned", r["domain"], r["source"], r["label"], PROJECT_ROOT / r["path"]))
    for r in mend:
        items.append(("mendeley", r["partition"] or "unpartitioned", r["domain"], "mendeleyA", r["label"], PROJECT_ROOT / r["path"]))
    for r in pv:
        items.append(("plantvillage", r["split"], "controlled_background", "plantvillage", r["label"], PROJECT_ROOT / "MP_dataset" / r["path"]))

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda it: sha_and_size(it[5]), items, chunksize=64))
    print(f"hashed + decoded {len(items)} files in {time.time() - t0:.0f}s", flush=True)

    unreadable = [(it[0], it[1], str(it[5].relative_to(PROJECT_ROOT)), r[2]) for it, r in zip(items, res) if r[0] is None]
    by_hash = defaultdict(list)
    for i, (it, r) in enumerate(zip(items, res)):
        if r[0]:
            by_hash[r[0]].append(i)

    # ---- exact duplicates: inside one role (benign for the audit), across roles / domains / collections (LEAKAGE) ----
    dup_groups = [g for g in by_hash.values() if len(g) > 1]
    cross = []
    for g in dup_groups:
        keys = {(items[i][0], items[i][1]) for i in g}
        if len(keys) > 1:
            cross.append(g)

    def describe(g):
        return [{"collection": items[i][0], "role": items[i][1], "domain": items[i][2], "source": items[i][3], "label": items[i][4],
                 "path": str(items[i][5].relative_to(PROJECT_ROOT))} for i in g]

    # classification of cross-role duplicates by severity
    sev = Counter()
    sev_examples = defaultdict(list)
    for g in cross:
        cols = {(items[i][0], items[i][1]) for i in g}
        labels = {items[i][4] for i in g}
        live_field = {r for c, r in cols if c == "field" and r in LIVE}
        kinds = []
        if len(labels) > 1:
            kinds.append("LABEL_CONFLICT")
        if len(live_field) > 1:
            kinds.append("field_train_vs_eval_roles")
        if any(c == "field" and r in LIVE for c, r in cols) and any(c == "plantvillage" for c, r in cols):
            kinds.append("field_vs_plantvillage")
        if any(c == "field" and r in LIVE for c, r in cols) and any(c == "new_sources" for c, r in cols):
            kinds.append("field_vs_new_sources")
        if any(c == "field" and r in LIVE for c, r in cols) and any(c == "mendeley" for c, r in cols):
            kinds.append("field_vs_mendeley")
        if any(c == "new_sources" for c, r in cols) and any(c in ("plantvillage", "mendeley") for c, r in cols):
            kinds.append("new_sources_vs_controlled")
        if {"train", "val", "test"} & {r for c, r in cols if c == "plantvillage"} and len({r for c, r in cols if c == "plantvillage"}) > 1:
            kinds.append("plantvillage_across_splits")
        if any(c == "mendeley" for c, r in cols) and any(c == "plantvillage" for c, r in cols):
            kinds.append("mendeley_vs_plantvillage")
        kinds = kinds or ["other_cross_role (e.g. live vs excluded/quarantined)"]
        for k in kinds:
            sev[k] += 1
            if len(sev_examples[k]) < 3:
                sev_examples[k].append(describe(g))

    # ---- quarantine integrity ----
    q = [it for it in items if it[0] == "field" and it[2] == "uncertain_provenance"]
    quarantined_rows = [r for r in field if r["corrected_split"] == "quarantined"]
    q_live = [r for r in field if r["domain"] in ("uncertain_provenance",) and r["corrected_split"] in LIVE]
    cc_live = [r for r in field if r["domain"] == "controlled_copy" and r["corrected_split"] in LIVE]
    quarantine = {"rows_domain_uncertain_provenance": len(q), "rows_corrected_split_quarantined": len(quarantined_rows),
                  "quarantined_in_a_live_role": len(q_live), "controlled_copy_in_a_live_role": len(cc_live),
                  "all_quarantined_files_exist": all(Path(PROJECT_ROOT / r["path"]).is_file() for r in quarantined_rows)}

    # ---- per-class support ----
    tab = {c: defaultdict(int) for c in classes}
    src_by_class = {c: Counter() for c in classes}
    for it in items:
        col, role, dom, src, lab, _ = it
        if lab not in tab:
            continue
        if col == "field":
            if role in LIVE and dom == "field_or_web_unverified":
                tab[lab]["field_" + role] += 1
                src_by_class[lab][src] += 1
            elif role == "quarantined" or dom == "uncertain_provenance":
                tab[lab]["quarantined"] += 1
            elif dom == "controlled_copy":
                tab[lab]["controlled_copy_removed"] += 1
            elif role == "excluded":
                tab[lab]["excluded_duplicate"] += 1
        elif col == "new_sources":
            tab[lab]["new_field_" + src] += 1
            tab[lab]["new_field_total"] += 1
            src_by_class[lab][src] += 1
        elif col == "mendeley":
            tab[lab]["mendeley_controlled"] += 1
        elif col == "plantvillage":
            tab[lab]["plantvillage_" + role] += 1

    # ---- resolution + sharpness (sample <= 40 per class and field/controlled) ----
    rng = random.Random(0)
    groups = defaultdict(list)
    for i, it in enumerate(items):
        if it[4] in tab and res[i][0] and it[0] in ("field", "new_sources", "mendeley") and it[1] != "excluded":
            groups[(it[4], "field" if it[2].startswith("field") else "controlled")].append(i)
    sample = [i for k in sorted(groups) for i in rng.sample(groups[k], min(40, len(groups[k])))]
    with ThreadPoolExecutor(8) as ex:
        ss = list(ex.map(lambda i: sharp_of(items[i][5]), sample))
    qual = defaultdict(lambda: defaultdict(list))
    for i, (ms, sh) in zip(sample, ss):
        if ms is not None:
            k = "field" if items[i][2].startswith("field") else "controlled"
            qual[items[i][4]][k + "_min_side"].append(ms)
            qual[items[i][4]][k + "_sharp"].append(sh)

    # ---- assemble ----
    rows = []
    for c in classes:
        t = tab[c]
        n_field_train = t["field_train"] + t["new_field_total"]
        srcs = src_by_class[c]
        total_f = sum(srcs.values())
        top_src, top_n = (srcs.most_common(1)[0] if srcs else (None, 0))
        flags = []
        if total_f == 0:
            flags.append("NO_FIELD_DATA")
        elif len(srcs) == 1:
            flags.append("SINGLE_FIELD_SOURCE")
        elif top_n / total_f > 0.8:
            flags.append(f"SOURCE_DOMINATED({top_src} {top_n / total_f:.0%})")
        if t["field_test"] < 30 and t["new_field_total"] < 30:
            flags.append("INSUFFICIENT_TEST_SUPPORT(<30)")
        if total_f and total_f < 100:
            flags.append("FEW_FIELD_IMAGES(<100)")
        sh_f, sh_c = qual[c].get("field_sharp", []), qual[c].get("controlled_sharp", [])
        rows.append({"class": c, **{k: int(v) for k, v in t.items()}, "field_sources": dict(srcs), "top_source_share": (top_n / total_f if total_f else None),
                     "field_min_side_median": pct(qual[c].get("field_min_side", []), 50), "field_sharp_p10": pct(sh_f, 10), "field_sharp_median": pct(sh_f, 50),
                     "controlled_sharp_median": pct(sh_c, 50), "flags": flags, "n_field_total": total_f})

    counts = [r["n_field_total"] for r in rows if r["n_field_total"]]
    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0), "files_checked": len(items), "unreadable_files": len(unreadable), "unreadable_examples": unreadable[:10],
        "exact_duplicate_groups": len(dup_groups), "exact_duplicate_groups_across_roles_or_collections": len(cross),
        "cross_role_duplicate_kinds": dict(sev), "cross_role_examples": {k: v for k, v in sev_examples.items()},
        "label_status_new_sources": dict(Counter(r["label_status"] for r in new)),
        "verification_status_mendeley_top": dict(Counter(r["verification_status"][:40] for r in mend).most_common(5)),
        "quarantine": quarantine, "imbalance_field_max_over_min": (max(counts) / min(counts)) if counts else None,
        "classes_without_any_field_image": [r["class"] for r in rows if r["n_field_total"] == 0],
        "classes_single_source": [r["class"] for r in rows if "SINGLE_FIELD_SOURCE" in r["flags"]],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "classes": rows}, open(OUT / "dataset_quality.json", "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("cross_role_examples",)}, indent=1, default=str)[:3500])


if __name__ == "__main__":
    main()
