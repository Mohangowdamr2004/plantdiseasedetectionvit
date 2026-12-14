"""
previews.py -- Stage 2: contact sheets and an HTML gallery under docs/dataset_previews/mendeley/ . Images are read from the ZIPs in memory and only down-scaled thumbnails are written;
the archives and every project image stay unchanged. Every sheet states how its images were sampled (seeded random sampling, seed shown on the sheet).
    python -m ml.mendeley.previews
"""
import io
import json
import random
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.analyze import EXTRA, MEND_TO_CANON, load
from ml.mendeley.hash_pass import CACHE, ZIPS, tasks_for

OUT = PROJECT_ROOT / "docs" / "dataset_previews" / "mendeley"
CLASSES, _ = load_class_mapping()
_Z = {}


def img(task):
    kind, loc, member = task
    if kind == "zip":
        z = _Z.get(loc) or _Z.setdefault(loc, zipfile.ZipFile(loc))
        return Image.open(io.BytesIO(z.read(member))).convert("RGB")
    return Image.open(member).convert("RGB")


def canon(m):
    c = PurePosixPath(str(m)).parts[1]
    return MEND_TO_CANON.get(c, c)


def short(m):
    return PurePosixPath(str(m)).name


def sheet(items, path, title, cols=7, th=140, note=""):
    """items: list of (PIL image, [caption lines])."""
    cap = 26
    rows = (len(items) + cols - 1) // cols
    head = 44 if note else 26
    W, H = cols * (th + 4), head + rows * (th + cap + 4)
    s = Image.new("RGB", (max(W, 640), H), "white")
    d = ImageDraw.Draw(s)
    d.text((4, 3), title, fill="black")
    if note:
        d.text((4, 17), note[:200], fill=(90, 90, 90))
        if len(note) > 200:
            d.text((4, 29), note[200:400], fill=(90, 90, 90))
    for i, (im, lines) in enumerate(items):
        x, y = (i % cols) * (th + 4) + 2, head + (i // cols) * (th + cap + 4)
        s.paste(im.resize((th, th), Image.LANCZOS), (x, y))
        for k, ln in enumerate(lines[:2]):
            d.text((x, y + th + 1 + k * 11), ln[:26], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    s.save(path, quality=88)
    return path.relative_to(OUT).as_posix()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A, B = load("A"), load("B")
    ma = np.load(CACHE / "match_arrays.npz", allow_pickle=True)
    va = np.load(CACHE / "verify_arrays.npz", allow_pickle=True)
    fc = np.load(CACHE / "final_cat.npz", allow_pickle=True)
    tA, tB, tMP, tRW = tasks_for("A"), tasks_for("B"), tasks_for("mp_dataset"), tasks_for("rw")
    bonly = ma["B_only_idx"]
    clsA = np.array([canon(m) for m in A["member"]])
    clsB = np.array([canon(m) for m in B["member"]])
    folderA = np.array([PurePosixPath(str(m)).parts[1] for m in A["member"]])
    folderB = np.array([PurePosixPath(str(m)).parts[1] for m in B["member"]])
    is_bonly = np.zeros(len(tB), bool)
    is_bonly[bonly] = True
    allc = CLASSES + EXTRA
    folder_of = {c: next((k for k, v in MEND_TO_CANON.items() if v == c), c) for c in allc}
    gal = {}
    SEED = 20261115
    # ---- 1. every class: archive A sample + B-only sample
    for n, c in enumerate(sorted(set(folderA)), 1):
        rng = random.Random(SEED + n)
        ia = np.where(folderA == c)[0]
        ib = np.where((folderB == c) & is_bonly)[0]
        items = [(img(tA[i]), [f"A | {short(A['member'][i])}", c.split("___")[-1]]) for i in rng.sample(list(ia), min(14, len(ia)))]
        items += [(img(tB[i]), [f"B-only | {short(B['member'][i])}", c.split('___')[-1]]) for i in rng.sample(list(ib), min(14, len(ib)))]
        note = f"A has {len(ia)} images; B has {int((folderB == c).sum())} of which {len(ib)} are not byte-identical to any A file. First rows: random A sample; last rows: random B-only sample (seed {SEED + n})."
        gal.setdefault("1. Every published class (A sample, then B-only sample)", []).append((c, sheet(items, OUT / "by_class" / f"{n:02d}_{c[:40]}.jpg".replace("(", "").replace(")", "").replace(" ", "_"), f"{c}", 7, 140, note)))
    # ---- 2. overviews
    for key, folder, tasks, mem, mask in (("A", folderA, tA, A["member"], np.ones(len(tA), bool)), ("B", folderB, tB, B["member"], np.ones(len(tB), bool))):
        rng = random.Random(SEED)
        items = []
        for c in sorted(set(folder)):
            idx = np.where((folder == c) & mask)[0]
            for i in rng.sample(list(idx), min(8, len(idx))):
                items.append((img(tasks[i]), [c.split("___")[0][:12] + " " + c.split("___")[-1][:10], short(mem[i])]))
        gal.setdefault("2. Dataset overviews (8 random images per class)", []).append((f"Dataset {key}", sheet(items, OUT / f"overview_{key}.jpg", f"Dataset {key}: 8 random images per class, classes in alphabetical order", 8, 100)))
    # ---- 3. appearance probe: most / least field-like
    sA, sB = np.load(CACHE / "probe_scores_A.npy"), np.load(CACHE / "probe_scores_Bonly.npy")
    top = np.argsort(-sA)[:14]
    low = np.argsort(sA)[:7]
    items = [(img(tA[i]), [f"A p={sA[i]:.3f}", canon(A['member'][i]).split('___')[-1][:22]]) for i in top] + [(img(tA[i]), [f"A p={sA[i]:.3f}", canon(A['member'][i]).split('___')[-1][:22]]) for i in low]
    gal.setdefault("3. Which Mendeley images look least like PlantVillage-style photographs? (appearance probe on CLIP embeddings)", []).append(
        ("Archive A: 14 highest and 7 lowest probe scores", sheet(items, OUT / "appearance_A_extremes.jpg", "Archive A: highest (first 14) and lowest (last 7) 'web/field-like' probe score", 7, 140,
                                                                 "Probe = logistic regression on CLIP embeddings, trained on MP_dataset (controlled) vs ml/realworld (web/field). A high score is NOT proof of a field photograph.")))
    topb = np.argsort(-sB)[:21]
    items = [(img(tB[bonly[k]]), [f"B-only p={sB[k]:.2f}", canon(B['member'][bonly[k]]).split('___')[-1][:22]]) for k in topb]
    gal["3. Which Mendeley images look least like PlantVillage-style photographs? (appearance probe on CLIP embeddings)"].append(
        ("B-only files with the highest probe scores", sheet(items, OUT / "appearance_Bonly_top.jpg", "B-only files with the highest 'web/field-like' probe score (probable augmentation artefacts)", 7, 140)))
    # ---- 4. suspicious labels: class-centroid outliers (CLIP)
    eA = np.load(CACHE / "emb_A.npy").astype(np.float32)
    out_items, outl = [], []
    for c in sorted(set(folderA)):
        if c.startswith("Background"):
            continue
        idx = np.where(folderA == c)[0]
        cen = eA[idx].mean(0)
        cen /= np.linalg.norm(cen)
        s = eA[idx] @ cen
        z = (s - s.mean()) / (s.std() + 1e-9)
        for k in np.argsort(z)[:2]:
            outl.append((z[k], idx[k]))
    outl.sort()
    items = [(img(tA[i]), [f"z={z:.1f} {short(A['member'][i])}", canon(A['member'][i]).split('___')[0][:10] + " " + canon(A['member'][i]).split('___')[-1][:12]]) for z, i in outl[:35]]
    gal.setdefault("4. Possible label problems", []).append(("The 35 images farthest from their own class centroid (2 per class considered)", sheet(
        items, OUT / "suspicious_class_outliers.jpg", "Archive A: images least similar to their class centroid (CLIP). Outliers are CANDIDATES for mislabelling, not proof.", 7, 140,
        "Caption: z-score of cosine similarity to the class centroid, file, class.")))
    # ---- 5. confusable groups
    groups = {"tomato_necrotic_spots": ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Target_Spot", "Tomato___Septoria_leaf_spot", "Tomato___Bacterial_spot"],
              "tomato_viral_and_mites": ["Tomato___Tomato_mosaic_virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Leaf_Mold"],
              "corn": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight"],
              "grape": ["Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"],
              "apple_and_potato": ["Apple___Cedar_apple_rust", "Apple___Apple_scab", "Apple___Black_rot", "Potato___Early_blight", "Potato___Late_blight"],
              "bacterial_spot_peach_pepper_tomato": ["Peach___Bacterial_spot", "Pepper,_bell___Bacterial_spot", "Tomato___Bacterial_spot"]}
    for gname, members in groups.items():
        rng = random.Random(SEED + 7)
        items = []
        for c in members:
            idx = np.where(clsA == c)[0]
            for i in rng.sample(list(idx), min(7, len(idx))):
                items.append((img(tA[i]), [c.split("___")[0][:10] + " " + c.split("___")[-1][:14], short(A["member"][i])]))
        gal.setdefault("5. Similar diseases that can be confused (7 random A images per class, one class per row)", []).append(
            (gname, sheet(items, OUT / "confusable" / f"{gname}.jpg", f"Confusable diseases: {gname}", 7, 140, f"Rows = classes in the order listed in the caption. seed {SEED + 7}. " + " | ".join(m.split('___')[-1][:18] for m in members))))
    # ---- 6. weakest Plantify classes (ViT-B/16 v2 recall on the independent real-world test set)
    ev = json.load(open(PROJECT_ROOT / "ml/reports/realworld/model_eval_compare_v1_v2.json", encoding="utf-8"))["models"]["vit_rw_v2"]["default (full image, flat)"]["per_class"]
    weak = sorted(ev, key=lambda c: ev[c]["accuracy"]["rate"])[:8]
    rng = random.Random(SEED + 9)
    items = []
    for c in weak:
        idx = np.where(clsA == c)[0]
        for i in rng.sample(list(idx), min(7, len(idx))):
            items.append((img(tA[i]), [f"{c.split('___')[0][:9]} {c.split('___')[-1][:12]}", f"recall {100 * ev[c]['accuracy']['rate']:.0f}%"]))
    gal.setdefault("6. The weakest Plantify classes", []).append(("8 classes with the lowest ViT-B/16 v2 recall on the independent test set", sheet(
        items, OUT / "weakest_classes.jpg", "Weakest Plantify classes (ViT-B/16 v2 recall, rw_test) - Mendeley A examples", 7, 140, f"Classes: {', '.join(w.split('___')[-1][:16] for w in weak)}")))
    # ---- 7. families
    pool_task = tA + [tB[i] for i in bonly] + tMP + tRW
    nA, nBo, nMP = len(tA), len(bonly), len(tMP)
    q, best, bc = va["queries"], va["best_inliers"], va["best_cand"]
    qpos = {int(x): k for k, x in enumerate(q)}
    rng = random.Random(SEED + 11)

    def pair_items(ids, label):
        its = []
        for g in ids:
            k = qpos[g]
            c = int(bc[k])
            src = va["pool_src"][c]
            extra = ""
            if src == "MP":
                extra = f" {ma['mp_split'][c - nA - nBo]}"
            its.append((img(pool_task[g]), [f"{label} {'B-only' if g >= nA else 'A'}", f"n={int(best[k])}"]))
            its.append((img(pool_task[c]), [f"matched {src}{extra}", f"{canon(A['member'][c]) if c < nA else ''}"[:26]]))
        return its
    bo_ver = [nA + k for k in range(nBo) if str(fc["catB"][bonly[k]]).startswith("verified") and (nA + k) in qpos]
    a_mp = [i for i in range(nA) if str(fc["catA"][i]).startswith("verified_match:MP")]
    a_a = [i for i in range(nA) if str(fc["catA"][i]).startswith("verified_match:A")]
    gal.setdefault("7. Duplicate and augmentation families", []).extend([
        ("B-only files and the photograph they match (verified, ORB inliers n)", sheet(pair_items(rng.sample(bo_ver, 14), "aug"), OUT / "families_Bonly_vs_source.jpg", "B-only augmented files next to the matched source photograph (ORB inliers n >= 25)", 6, 150, f"Pairs are (B-only | matched). seed {SEED + 11}")),
        ("Archive A images that are augmented / near copies of MP_dataset images (with the MP partition of the match)", sheet(pair_items(rng.sample(a_mp, 12), "A~MP"), OUT / "families_A_vs_MP.jpg", "Archive A images verified as copies of MP_dataset images (not byte-identical)", 6, 150, f"Pairs are (A | matched MP image + its partition). seed {SEED + 11}")),
        ("Archive A images that are near copies of other archive-A images", sheet(pair_items(rng.sample(a_a, 12), "A~A"), OUT / "families_A_within.jpg", "Archive A: near copies inside the archive itself", 6, 150))])
    # ---- 8. HTML gallery
    html = ["<!doctype html><meta charset='utf-8'><title>Mendeley two-dataset audit - previews</title><style>body{font-family:system-ui;max-width:1200px;margin:20px auto;padding:0 16px}img{max-width:100%;border:1px solid #ccc}h2{margin-top:36px}.note{color:#555}</style>",
            "<h1>Mendeley plant-leaf datasets: visual previews</h1><p class='note'>Generated by <code>python -m ml.mendeley.previews</code>. Archives A (without augmentation) and B (with augmentation) are read in memory; "
            f"thumbnails only are written here. All random samples use seeds derived from {SEED}. A sample is not the whole class: do not infer class-wide properties from a single sheet. "
            "Nothing here claims that an image is a field photograph; see docs/MENDELEY_TWO_DATASET_AUDIT.md for how provenance was assessed.</p>"]
    for sec, lst in gal.items():
        html.append(f"<h2>{sec}</h2>")
        for name, rel in lst:
            html.append(f"<h3>{name}</h3><a href='{rel}'><img src='{rel}' loading='lazy'></a>")
    (OUT / "index.html").write_text("\n".join(html), encoding="utf-8")
    total = sum(len(v) for v in gal.values())
    (OUT / "manifest.json").write_text(json.dumps({sec: [{"title": n, "file": r} for n, r in v] for sec, v in gal.items()}, indent=1), encoding="utf-8")
    print("sheets written:", total, "->", OUT)


if __name__ == "__main__":
    main()
