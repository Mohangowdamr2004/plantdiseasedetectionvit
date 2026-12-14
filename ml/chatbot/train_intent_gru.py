"""
train_intent_gru.py
-------------------
Trains the GRU question-intent classifier on the SYNTHETIC corpus built by ml/chatbot/build_corpus.py
(NOT KCC data -- see that file's docstring), selects the best epoch on VALIDATION accuracy, then evaluates once on the
template-held-out TEST split and compares against the keyword-rule router the chatbot used before.

    python -m ml.chatbot.build_corpus
    python -m ml.chatbot.train_intent_gru --run-name intent_gru_v1

CPU only (tiny model); run it with the GPU hidden so it can never compete with an image-model training job.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ml.chatbot.intent_model import INTENTS, IntentGRU
from ml.chatbot.text import EntityMasker, Vocab, build_lexicon, tokenize
from ml.common.evaluation import compute_metrics
from ml.common.plantvillage_data import PROJECT_ROOT

CORPUS = PROJECT_ROOT / "ml" / "chatbot" / "data" / "intent_corpus.jsonl"
RUNS = PROJECT_ROOT / "ml" / "chatbot" / "runs"


def load(split_rows, vocab, masker):
    x = torch.tensor([vocab.encode(tokenize(masker.mask(r["text"]))) for r in split_rows])
    y = torch.tensor([INTENTS.index(r["intent"]) for r in split_rows])
    return x, y


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    logits = model(x)
    return (logits.argmax(1) == y).float().mean().item(), nn.functional.cross_entropy(logits, y).item()


def keyword_baseline(rows):
    """The previous router: backend keyword rules (+ the 'which diseases' regex); no match -> OUT_OF_SCOPE."""
    from backend.services.chatbot_service import ChatbotService
    listing = re.compile(r"\b(which|what|list|common|all)\b.*\b(disease|diseases|problem|problems|issues)\b")
    preds = []
    for r in rows:
        q = " ".join(r["text"].lower().split())
        sec = ChatbotService._detect_intent(q)
        preds.append("LIST_DISEASES" if listing.search(q) else (sec or "OUT_OF_SCOPE"))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="intent_gru_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--word-dropout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    lexicon = build_lexicon(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    masker = EntityMasker(lexicon)
    vocab = Vocab.build([tokenize(masker.mask(r["text"])) for r in by["train"]])  # vocabulary from TRAIN only
    xtr, ytr = load(by["train"], vocab, masker)
    xva, yva = load(by["val"], vocab, masker)
    model = IntentGRU(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    out = RUNS / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    history, best, t0 = [], {"val_acc": -1.0, "val_loss": 9e9, "epoch": 0}, time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        tl = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = xtr[idx].clone()
            drop = (torch.rand(xb.shape) < args.word_dropout) & (xb != 0)
            xb[drop] = 1  # <unk>: word dropout regularisation
            loss = nn.functional.cross_entropy(model(xb), ytr[idx], label_smoothing=0.05)
            opt.zero_grad(), loss.backward(), nn.utils.clip_grad_norm_(model.parameters(), 1.0), opt.step()
            tl += loss.item() * len(idx)
        va, vl = accuracy(model, xva, yva)
        history.append({"epoch": ep, "train_loss": tl / len(xtr), "val_acc": va, "val_loss": vl})
        if va > best["val_acc"] + 1e-12 or (abs(va - best["val_acc"]) <= 1e-12 and vl < best["val_loss"]):
            best = {"val_acc": va, "val_loss": vl, "epoch": ep}
            torch.save({"state_dict": model.state_dict(), "vocab": vocab.itos, "intents": INTENTS, "lexicon": lexicon,
                        "meta": {"data": "SYNTHETIC template corpus (not KCC)", "selected_on": "validation accuracy", **best,
                                 "seed": args.seed, "torch": torch.__version__}}, out / "best.pt")
        print(f"epoch {ep:2d} train_loss {tl / len(xtr):.4f} val_acc {va:.4f} val_loss {vl:.4f}", flush=True)
    train_seconds = time.perf_counter() - t0
    json.dump(history, open(out / "history.json", "w"), indent=2)

    # ---- single test evaluation of the selected checkpoint ----
    from ml.chatbot.intent_model import IntentModel
    best_model = IntentModel.load(out / "best.pt")
    preds = [best_model.predict(r["text"])[0] for r in by["test"]]
    truth = [r["intent"] for r in by["test"]]
    idx = {n: i for i, n in enumerate(INTENTS)}
    gru = compute_metrics([idx[t] for t in truth], [idx[p] for p in preds], INTENTS)
    kw_preds = keyword_baseline(by["test"])
    kw = compute_metrics([idx[t] for t in truth], [idx[p] for p in kw_preds], INTENTS)
    report = {
        "data_provenance": "SYNTHETIC template corpus (not KCC, not real user questions); test templates unseen in training",
        "n_test": len(truth), "gru": {k: gru[k] for k in ("accuracy", "macro", "weighted", "per_class")},
        "keyword_rules_baseline": {k: kw[k] for k in ("accuracy", "macro", "weighted", "per_class")},
        "caveat": "Both routers are evaluated on questions written by the same author; real farmers' phrasing will differ.",
    }
    json.dump(report, open(out / "test_report.json", "w"), indent=2)
    summary = {"run_name": args.run_name, "model": "bi-GRU(96) intent classifier", "epochs_completed": len(history),
               "best_epoch": best["epoch"], "best_val_acc": best["val_acc"], "training_seconds": train_seconds,
               "parameters": sum(p.numel() for p in model.parameters()), "vocab_size": len(vocab),
               "n_train": len(by["train"]), "n_val": len(by["val"]), "device": "cpu", "test_split_used_for_selection": False,
               "data_provenance": report["data_provenance"]}
    json.dump(summary, open(out / "training_summary.json", "w"), indent=2)
    print(f"TEST (held-out templates, synthetic): GRU acc {gru['accuracy']:.4f} macroF1 {gru['macro']['f1']:.4f} | "
          f"keyword rules acc {kw['accuracy']:.4f} macroF1 {kw['macro']['f1']:.4f}")


if __name__ == "__main__":
    main()
