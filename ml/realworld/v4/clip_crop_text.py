"""
clip_crop_text.py -- CLIP (ViT-B/32, zero-shot, never fine-tuned) text embeddings for crop identification.
Vocabulary fixed BEFORE any evaluation: the 14 supported crops (with synonyms) + other crops / plants. The names of the held-out TEST crops of the independent unsupported-crop set
(banana, coffee, bean, garlic, rice, eggplant, broccoli, cauliflower, basil) are deliberately NOT in the vocabulary, so the test measures crops the gate has never been told about
(a conservative lower bound: a deployed vocabulary would list them). Chilli pepper, lemon / other citrus, pumpkin / zucchini are omitted from the 'other' list (they are, or look like, supported crops).
    python -m ml.realworld.v4.clip_crop_text
"""
import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import CLIP_REPO, CLIP_REVISION

SUPPORTED = {"Apple": ["apple"], "Blueberry": ["blueberry"], "Cherry_(including_sour)": ["cherry"], "Corn_(maize)": ["corn", "maize"], "Grape": ["grape", "grapevine"], "Orange": ["orange tree", "citrus"],
             "Peach": ["peach"], "Pepper,_bell": ["bell pepper"], "Potato": ["potato"], "Raspberry": ["raspberry"], "Soybean": ["soybean"], "Squash": ["squash", "zucchini", "pumpkin"],
             "Strawberry": ["strawberry"], "Tomato": ["tomato"]}
OTHER = ["wheat", "cucumber", "cabbage", "plum", "tobacco", "carrot", "lettuce", "ginger", "celery", "maple", "mango", "papaya", "cotton", "sugarcane", "tea", "onion", "spinach", "radish", "sunflower",
         "peanut", "sorghum", "barley", "oat", "turmeric", "cassava", "sweet potato", "pear", "apricot", "walnut", "olive", "rose", "hibiscus", "mint", "rosemary", "avocado", "pomegranate", "fig", "guava",
         "coconut", "oak", "ivy", "fern", "cactus", "grass", "clover", "melon", "watermelon", "okra", "beetroot", "kale", "leek", "asparagus", "artichoke", "mulberry", "persimmon", "kiwi", "pineapple", "jasmine"]
TEMPLATES = ["a photo of a {} leaf", "a close-up photo of the leaves of a {} plant"]


def main():
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True).eval()
    pr = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True)
    names, group = [], []   # group: index into sorted supported crops, or -1 for other
    crops = sorted(SUPPORTED)
    for gi, c in enumerate(crops):
        for n in SUPPORTED[c]:
            names.append(n), group.append(gi)
    for n in OTHER:
        names.append(n), group.append(-1)
    embs = []
    with torch.no_grad():
        for n in names:
            tok = pr(text=[t.format(n) for t in TEMPLATES], return_tensors="pt", padding=True)
            t = m.get_text_features(**tok)
            t = t / t.norm(dim=-1, keepdim=True)
            e = t.mean(0)
            embs.append((e / e.norm()).numpy())
    np.savez(PROJECT_ROOT / "ml" / "realworld" / "v4" / "clip_crop_text.npz", names=np.array(names), group=np.array(group), emb=np.stack(embs).astype(np.float32), crops=np.array(crops), scale=float(m.logit_scale.exp()))
    print(len(names), "names;", len(crops), "supported crops")


if __name__ == "__main__":
    main()
