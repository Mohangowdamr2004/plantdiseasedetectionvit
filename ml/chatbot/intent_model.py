"""
intent_model.py
---------------
Bidirectional GRU question encoder -> intent classifier (the "RNN architecture" block of the architecture).

Intents are the knowledge-base sections a question can be answered from, plus LIST_DISEASES and OUT_OF_SCOPE.
The model decides *which kind of question* the user asked; the answer text is still retrieved verbatim from the
knowledge base (nothing is generated).
"""

import torch
import torch.nn as nn

from ml.chatbot.text import PAD, EntityMasker, Vocab, tokenize

INTENTS = ["Symptoms", "Causes", "Environmental Conditions", "Treatment", "Prevention", "Crop Management",
           "Immediate Action", "Warning Signs", "Can It Spread", "Distinguishing Features",
           "When To Consult An Expert", "LIST_DISEASES", "OUT_OF_SCOPE"]


class IntentGRU(nn.Module):
    def __init__(self, vocab_size, n_classes=len(INTENTS), emb=64, hidden=96, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1)
        h, _ = self.gru(self.drop(self.emb(x)))
        h = h.masked_fill(~mask, -1e9).max(dim=1).values  # masked max-pool over time
        return self.out(self.drop(h))


class IntentModel:
    """Inference wrapper: IntentModel.load(path).predict("how do I treat it?") -> (intent, confidence)."""

    def __init__(self, model, vocab, meta, lexicon=None):
        self.model, self.vocab, self.meta = model.eval(), vocab, meta
        self.masker = EntityMasker(lexicon) if lexicon else None

    def prepare(self, text):
        return tokenize(self.masker.mask(text) if self.masker else text)

    @classmethod
    def load(cls, path):
        from ml.common.checkpoint import safe_torch_load
        ck = safe_torch_load(path)
        vocab = Vocab(ck["vocab"])
        model = IntentGRU(len(vocab), len(ck["intents"]))
        model.load_state_dict(ck["state_dict"])
        return cls(model, vocab, ck.get("meta", {}), ck.get("lexicon"))

    @torch.no_grad()
    def predict(self, text):
        ids = torch.tensor([self.vocab.encode(self.prepare(text))])
        probs = torch.softmax(self.model(ids), 1)[0]
        conf, idx = probs.max(0)
        return INTENTS[int(idx)], float(conf)
