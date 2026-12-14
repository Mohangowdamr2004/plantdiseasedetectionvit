"""
train_plant_classifier.py
--------------------------
Trains a NEW classifier head for the ViT checkpoint, restricted to
exactly the 14 crops / 36 disease classes present in MP_dataset/ (the
team's own dataset), instead of the public checkpoint's 44 classes
(which included 6 unrelated tea-leaf categories with no crop name at
all -- see detection.py's _is_supported_crop_label()).

APPROACH: linear probing, not full fine-tuning.
    The public checkpoint's ViT backbone (Abhiram4/PlantDiseaseDetectorVit2)
    is already pretrained on leaf-disease imagery, so it's kept FROZEN
    and reused purely as a feature extractor. Only a fresh classifier
    head (BatchNorm + Linear) is trained, on cached CLS-token
    embeddings. This is what makes training feasible on a CPU-only
    machine: the expensive part (a forward pass through the 86M-param
    transformer) happens ONCE per image, not once per epoch.

    Full end-to-end fine-tuning would need a forward+backward pass
    through the whole backbone every epoch -- many hours-to-days on
    CPU for this dataset size. This script trades a small amount of
    accuracy for going from "impractical" to "under an hour."

OUTPUT: a self-contained checkpoint at trained_model/, loadable with
transformers.AutoModelForImageClassification.from_pretrained exactly
like the original hub checkpoint -- see model_inference.MODEL_NAME.

Usage: python train_plant_classifier.py
"""

import json
import logging
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_CHECKPOINT = "Abhiram4/PlantDiseaseDetectorVit2"
DATASET_DIR = "MP_dataset"
OUTPUT_DIR = "trained_model"
CACHE_PATH = os.path.join(OUTPUT_DIR, "embeddings_cache.pt")
PARTIAL_CACHE_PATH = os.path.join(OUTPUT_DIR, "embeddings_partial.pt")
PARTIAL_SAVE_EVERY_BATCHES = 20  # ~640 images between checkpoint saves

SAMPLES_PER_CLASS = 450   # ~16.2k images total across 36 classes
VAL_FRACTION = 0.15
EXTRACT_BATCH_SIZE = 32
SEED = 42

EPOCHS = 120
HEAD_LR = 1e-3
HEAD_WEIGHT_DECAY = 1e-4
HEAD_BATCH_SIZE = 256

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)


def _base_photo_id(filename: str) -> str:
    """
    MP_dataset stores several augmented copies (rotations, flips, pixel
    jitter -- suffixes like `_90deg`, `_new30degFlipLR`, `_newGRR`) of
    the same base photo, all sharing the leading UUID before the first
    '___'. Grouping by that UUID lets sampling spread its budget across
    distinct source photos instead of mostly picking near-duplicate
    rotations of a handful of images.
    """
    return filename.split("___", 1)[0]


def discover_and_sample():
    """
    Returns {class_name: [file_path, ...]} with up to SAMPLES_PER_CLASS
    files per class, chosen round-robin across each class's distinct
    base photos (see _base_photo_id) for maximum visual diversity per
    sampling budget.
    """
    class_names = sorted(
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    )
    logger.info(f"Found {len(class_names)} classes in {DATASET_DIR}/")

    sampled = {}
    for class_name in class_names:
        class_dir = os.path.join(DATASET_DIR, class_name)
        groups = defaultdict(list)
        for fname in os.listdir(class_dir):
            groups[_base_photo_id(fname)].append(os.path.join(class_dir, fname))

        group_lists = list(groups.values())
        random.shuffle(group_lists)
        for g in group_lists:
            random.shuffle(g)

        chosen = []
        round_idx = 0
        while len(chosen) < SAMPLES_PER_CLASS:
            progressed = False
            for g in group_lists:
                if round_idx < len(g):
                    chosen.append(g[round_idx])
                    progressed = True
                    if len(chosen) >= SAMPLES_PER_CLASS:
                        break
            if not progressed:
                break  # exhausted every file in this class
            round_idx += 1

        sampled[class_name] = chosen
        logger.info(f"  {class_name}: sampled {len(chosen)} / {sum(len(g) for g in group_lists)} files "
                    f"({len(group_lists)} distinct source photos)")

    return sampled, class_names


def extract_embeddings(sampled, class_names):
    """
    One frozen forward pass per image through the ViT backbone (no
    gradient), batched for throughput. Returns (embeddings, labels) as
    tensors, plus the same split into train/val index lists.

    Checkpoints progress to PARTIAL_CACHE_PATH every
    PARTIAL_SAVE_EVERY images, and resumes from there if that file
    already exists and matches this run's file list -- this ~45 min
    step has twice been killed mid-run by the harness restarting the
    session, so losing zero progress on a restart matters more than
    the small overhead of periodic saves.
    """
    logger.info(f"Loading frozen backbone from '{BASE_CHECKPOINT}' for feature extraction...")
    processor = AutoImageProcessor.from_pretrained(BASE_CHECKPOINT)
    full_model = AutoModelForImageClassification.from_pretrained(BASE_CHECKPOINT)
    full_model.eval()
    backbone = full_model.vit
    for p in backbone.parameters():
        p.requires_grad_(False)

    label2id = {name: i for i, name in enumerate(class_names)}

    all_paths = []
    all_labels = []
    for class_name, paths in sampled.items():
        all_paths.extend(paths)
        all_labels.extend([label2id[class_name]] * len(paths))

    total = len(all_paths)
    labels = torch.tensor(all_labels, dtype=torch.long)

    start_index = 0
    embeddings = torch.zeros((total, backbone.config.hidden_size), dtype=torch.float32)

    if os.path.exists(PARTIAL_CACHE_PATH):
        partial = torch.load(PARTIAL_CACHE_PATH)
        same_run = (
            partial.get("label2id") == label2id
            and partial.get("all_paths") == all_paths
            and partial["embeddings"].shape == embeddings.shape
        )
        if same_run:
            embeddings = partial["embeddings"]
            start_index = partial["next_index"]
            logger.info(f"Resuming extraction from partial cache: {start_index}/{total} already embedded.")
        else:
            logger.info("Partial cache found but doesn't match this run's file list/sampling -- starting over.")

    if start_index >= total:
        return embeddings, labels, label2id

    logger.info(f"Extracting embeddings for {total - start_index} remaining images "
                f"of {total} total (batch size {EXTRACT_BATCH_SIZE})...")

    start = time.time()
    i = start_index
    while i < total:
        batch_paths = all_paths[i:i + EXTRACT_BATCH_SIZE]
        images = []
        for p in batch_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception as e:
                logger.warning(f"Skipping unreadable file {p}: {e}")
        if not images:
            i += EXTRACT_BATCH_SIZE
            continue

        inputs = processor(images=images, return_tensors="pt")
        with torch.no_grad():
            out = backbone(**inputs)
        cls_emb = out.last_hidden_state[:, 0, :]
        embeddings[i:i + cls_emb.shape[0]] = cls_emb

        i += EXTRACT_BATCH_SIZE
        done = min(i, total)
        if (i // EXTRACT_BATCH_SIZE) % PARTIAL_SAVE_EVERY_BATCHES == 0 or i >= total:
            elapsed = time.time() - start
            rate = (done - start_index) / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else float("inf")
            logger.info(f"  {done}/{total} embedded "
                        f"({elapsed/60:.1f} min elapsed, ~{eta/60:.1f} min remaining)")
            torch.save({
                "embeddings": embeddings,
                "next_index": done,
                "label2id": label2id,
                "all_paths": all_paths,
            }, PARTIAL_CACHE_PATH)

    return embeddings, labels, label2id


def split_train_val(embeddings, labels, num_classes):
    """Stratified split: VAL_FRACTION of each class's samples held out."""
    train_idx, val_idx = [], []
    for c in range(num_classes):
        idx = (labels == c).nonzero(as_tuple=True)[0].tolist()
        random.shuffle(idx)
        n_val = max(1, int(len(idx) * VAL_FRACTION))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    random.shuffle(train_idx)
    random.shuffle(val_idx)
    return torch.tensor(train_idx), torch.tensor(val_idx)


def train_head(train_x, train_y, val_x, val_y, num_classes, hidden_size):
    """
    A plain nn.Linear trained on cached embeddings -- fast (a fraction
    of a second per epoch) since no backbone forward pass is involved
    here at all.

    IMPORTANT: this must end up as a bare `nn.Linear(hidden_size,
    num_classes)` with no wrapping module (no Sequential, no
    BatchNorm). transformers.AutoModelForImageClassification.from_pretrained
    reconstructs ViTForImageClassification from config alone -- it
    does NOT know about any custom module structure we used in
    memory, so it always allocates `self.classifier` as a plain
    nn.Linear and loads the saved state dict into THAT by parameter
    name. A `classifier.0.weight` / `classifier.1.weight` (Sequential)
    key simply doesn't match `classifier.weight` and is silently
    dropped -- the reloaded model then has a randomly re-initialized,
    *never-trained* classifier. (This is exactly what happened on the
    first attempt here: verified before integrating, per the "load
    successfully" requirement, and it failed that check.)

    Standardizing the input features still helps optimization, so
    that's kept -- but as a manual (mean, std) computed from the
    TRAINING split only, then folded into the linear layer's weight
    and bias algebraically before returning, so the saved module is a
    bare nn.Linear that already has standardization baked in.
    """
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_x_std = (train_x - mean) / std
    val_x_std = (val_x - mean) / std

    linear = nn.Linear(hidden_size, num_classes)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=HEAD_LR, weight_decay=HEAD_WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    n = train_x_std.shape[0]
    for epoch in range(1, EPOCHS + 1):
        linear.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, HEAD_BATCH_SIZE):
            idx = perm[start:start + HEAD_BATCH_SIZE]
            xb, yb = train_x_std[idx], train_y[idx]
            optimizer.zero_grad()
            logits = linear(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]

        linear.eval()
        with torch.no_grad():
            val_logits = linear(val_x_std)
            val_acc = (val_logits.argmax(dim=-1) == val_y).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in linear.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1 or epoch == EPOCHS:
            logger.info(f"  epoch {epoch:3d}/{EPOCHS} - train_loss {total_loss/n:.4f} - val_acc {val_acc*100:.2f}%")

    linear.load_state_dict(best_state)

    # Fold standardization into the linear layer so the returned module
    # is architecturally a bare nn.Linear(hidden_size, num_classes):
    #   logits = W((x - mean) / std) + b = (W / std) x + (b - W @ (mean / std))
    with torch.no_grad():
        std_vec = std.squeeze(0)         # (hidden_size,)
        mean_vec = mean.squeeze(0)       # (hidden_size,)
        folded = nn.Linear(hidden_size, num_classes)
        folded.weight.copy_(linear.weight / std_vec)
        folded.bias.copy_(linear.bias - linear.weight @ (mean_vec / std_vec))

    # Sanity check: folded plain-Linear must reproduce the standardized
    # model's predictions on raw (non-standardized) input exactly, or
    # the fold has a bug and must not be shipped silently.
    with torch.no_grad():
        ref_logits = linear(val_x_std)
        folded_logits = folded(val_x)
        max_diff = (ref_logits - folded_logits).abs().max().item()
    if max_diff > 1e-3:
        raise RuntimeError(
            f"Folding standardization into the linear head failed sanity check "
            f"(max logit diff {max_diff}) -- refusing to save a head that doesn't "
            f"match its own validation accuracy."
        )
    logger.info(f"Folded standardization into plain nn.Linear (sanity check max diff: {max_diff:.2e}).")

    return folded, best_val_acc


def confidence_report(head, val_x, val_y, id2label):
    """
    Softmax-confidence stats on correct vs. incorrect validation
    predictions -- used to sanity-check detection.py's
    CONFIDENCE_THRESHOLD against this specific trained head rather
    than guessing a number.
    """
    head.eval()
    with torch.no_grad():
        probs = torch.softmax(head(val_x), dim=-1)
        conf, pred = probs.max(dim=-1)
    correct_mask = pred == val_y
    correct_conf = conf[correct_mask]
    wrong_conf = conf[~correct_mask]

    logger.info(f"Validation accuracy: {correct_mask.float().mean().item()*100:.2f}% "
                f"({int(correct_mask.sum())}/{len(val_y)})")
    if len(correct_conf) > 0:
        logger.info(f"Confidence on CORRECT predictions: mean {correct_conf.mean()*100:.1f}%, "
                     f"min {correct_conf.min()*100:.1f}%, p10 {torch.quantile(correct_conf, 0.10)*100:.1f}%")
    if len(wrong_conf) > 0:
        logger.info(f"Confidence on WRONG predictions:   mean {wrong_conf.mean()*100:.1f}%, "
                     f"max {wrong_conf.max()*100:.1f}%")

    # Per-class recall, to spot any class the head is weak on.
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    for p, y in zip(pred.tolist(), val_y.tolist()):
        per_class_total[y] += 1
        if p == y:
            per_class_correct[y] += 1
    per_class = {
        id2label[c]: round(100 * per_class_correct[c] / per_class_total[c], 1)
        for c in sorted(per_class_total)
    }
    logger.info("Per-class validation recall (%):")
    for name, acc in per_class.items():
        logger.info(f"  {name}: {acc}")

    return {
        "val_accuracy": correct_mask.float().mean().item(),
        "correct_confidence_mean": correct_conf.mean().item() if len(correct_conf) else None,
        "correct_confidence_p10": torch.quantile(correct_conf, 0.10).item() if len(correct_conf) else None,
        "per_class_recall": per_class,
    }


def assemble_and_save(head, id2label):
    """
    Loads a fresh copy of the base checkpoint (full model, including
    the backbone), swaps in the trained head, updates the label
    mapping, and saves a standalone checkpoint that
    model_inference.py can point MODEL_NAME at directly.
    """
    logger.info(f"Assembling final checkpoint into {OUTPUT_DIR}/ ...")
    processor = AutoImageProcessor.from_pretrained(BASE_CHECKPOINT)
    model = AutoModelForImageClassification.from_pretrained(BASE_CHECKPOINT)

    model.classifier = head
    model.config.num_labels = len(id2label)
    model.config.id2label = {i: name for i, name in id2label.items()}
    model.config.label2id = {name: i for i, name in id2label.items()}

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    logger.info(f"Saved fine-tuned checkpoint to {OUTPUT_DIR}/ "
                f"({len(id2label)} classes, all from MP_dataset).")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.exists(CACHE_PATH):
        logger.info(f"Found cached embeddings at {CACHE_PATH}, skipping extraction.")
        cache = torch.load(CACHE_PATH)
        embeddings, labels, label2id = cache["embeddings"], cache["labels"], cache["label2id"]
    else:
        sampled, class_names = discover_and_sample()
        embeddings, labels, label2id = extract_embeddings(sampled, class_names)
        torch.save({"embeddings": embeddings, "labels": labels, "label2id": label2id}, CACHE_PATH)
        logger.info(f"Cached embeddings to {CACHE_PATH} (safe to delete once training is finished).")
        if os.path.exists(PARTIAL_CACHE_PATH):
            os.remove(PARTIAL_CACHE_PATH)

    id2label = {i: name for name, i in label2id.items()}
    num_classes = len(label2id)
    hidden_size = embeddings.shape[1]

    train_idx, val_idx = split_train_val(embeddings, labels, num_classes)
    train_x, train_y = embeddings[train_idx], labels[train_idx]
    val_x, val_y = embeddings[val_idx], labels[val_idx]
    logger.info(f"Train/val split: {len(train_idx)} train, {len(val_idx)} val, {num_classes} classes.")

    logger.info("Training classifier head on cached embeddings...")
    head, best_val_acc = train_head(train_x, train_y, val_x, val_y, num_classes, hidden_size)

    stats = confidence_report(head, val_x, val_y, id2label)

    assemble_and_save(head, id2label)

    with open(os.path.join(OUTPUT_DIR, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_checkpoint": BASE_CHECKPOINT,
            "samples_per_class": SAMPLES_PER_CLASS,
            "num_classes": num_classes,
            "classes": list(label2id.keys()),
            "val_accuracy": stats["val_accuracy"],
            "correct_confidence_mean": stats["correct_confidence_mean"],
            "correct_confidence_p10": stats["correct_confidence_p10"],
            "per_class_recall": stats["per_class_recall"],
        }, f, indent=2)

    logger.info("Done. See trained_model/training_report.json for the full metrics summary.")


if __name__ == "__main__":
    main()
