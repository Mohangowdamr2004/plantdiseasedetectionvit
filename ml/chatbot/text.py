"""
text.py
-------
Query-text preprocessing for the chatbot pipeline (the "Preprocess Query Text" block of the architecture).
It shares no code path with image preprocessing.
"""

import re

_TOKEN = re.compile(r"[a-z0-9]+")
PAD, UNK = 0, 1
MAX_LEN = 32


def tokenize(text):
    return _TOKEN.findall(str(text).lower().replace("'", ""))[:MAX_LEN]


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists, min_freq=1):
        from collections import Counter
        c = Counter(t for toks in token_lists for t in toks)
        return cls(["<pad>", "<unk>"] + sorted(t for t, n in c.items() if n >= min_freq))

    def encode(self, tokens, max_len=MAX_LEN):
        ids = [self.stoi.get(t, UNK) for t in tokens][:max_len]
        return ids + [PAD] * (max_len - len(ids))

    def __len__(self):
        return len(self.itos)


# ---------------------------------------------------------------------------
# Entity masking: the intent of a question does not depend on WHICH crop/disease it names, so crop and
# disease names are replaced by placeholder tokens before the GRU sees the text. This stops the model from
# memorising names and forces it to learn the question wording.
# ---------------------------------------------------------------------------
CROP_ALIASES = {"corn": ["maize", "sweetcorn"], "pepper": ["bell pepper", "capsicum"], "orange": ["citrus"],
                "soybean": ["soy", "soya"], "grape": ["grapevine", "vine"], "squash": ["pumpkin", "zucchini"]}
DISEASE_EXTRA = ["citrus greening", "huanglongbing", "black measles", "esca", "gray leaf spot", "grey leaf spot", "cedar rust",
                 "leaf curl", "mosaic", "spider mites", "mites", "septoria", "target spot", "leaf mold", "early blight",
                 "late blight", "powdery mildew", "bacterial spot", "black rot", "common rust", "leaf scorch", "blight"]


def build_lexicon(kb_dir):
    """Returns {"crops": [...], "diseases": [...]} from the knowledge-base folder/file names and Disease sections."""
    import re
    from pathlib import Path
    crops, diseases = set(), set(DISEASE_EXTRA)
    for f in sorted(Path(kb_dir).glob("*/*.md")):
        crops.add(f.parent.name)
        crops.update(CROP_ALIASES.get(f.parent.name, []))
        m = re.search(r"^##\s+Disease\s*\n(.+)$", f.read_text(encoding="utf-8"), re.M)
        title = re.sub(r"\s*\(.*?\)", "", (m.group(1) if m else f.stem.replace("_", " ")).strip().lower())
        if title != "healthy":
            diseases.add(title)
    return {"crops": sorted(crops), "diseases": sorted(diseases)}


class EntityMasker:
    def __init__(self, lexicon):
        import re
        self.lexicon = lexicon

        def rx(words):
            return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")s?\b") if words else None
        self._d, self._c = rx(lexicon["diseases"]), rx(lexicon["crops"])

    def mask(self, text):
        t = str(text).lower()
        if self._d:
            t = self._d.sub(" xdisease ", t)
        if self._c:
            t = self._c.sub(" xcrop ", t)
        return t
