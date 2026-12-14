"""
plant_presence.py
-----------------
Zero-shot "is there a plant / a leaf in this photograph?" scoring with a PRETRAINED vision-language model.

Provenance
  Model     OpenAI CLIP ViT-B/32 (Radford et al., 2021), Hugging Face repo `openai/clip-vit-base-patch32`,
            revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 (pytorch_model.bin). MIT-licensed release by OpenAI.
            Pre-trained by OpenAI on ~400M web image-text pairs. It was NOT trained, fine-tuned or modified in this project;
            it is used zero-shot with the fixed text prompts below.
  Prompts   Written BEFORE any evaluation result was looked at and kept fixed (changing them after seeing the dev/test numbers would
            leak the evaluation data into the method). They are grouped as leaf / other_plant / not_plant.

How it is used: P(group) = sum of the softmax probabilities (over ALL prompts, CLIP's learned temperature) of that group's prompts.
  plant_prob = P(leaf) + P(other_plant)      -> low  => the photograph is probably not of a plant at all
  leaf_prob  = P(leaf)                       -> low while plant_prob is high => a plant, but not a close-up leaf photograph (flower, tree, ...)

LIMITATIONS (also in docs/KNOWN_ISSUES.md): a language-image model can be fooled by unusual images, depends on prompt wording, is biased
by its web training data, and says nothing about WHICH crop or disease it is. A plant-presence score is not a diagnosis and does not
establish that the plant belongs to a supported crop.
"""

import numpy as np
import torch

CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

PROMPTS = {
    "leaf": [
        "a photo of a plant leaf",
        "a close-up photo of a single leaf",
        "a photo of a diseased plant leaf",
        "a photo of a healthy green leaf",
        "a leaf on a plain background",
    ],
    "other_plant": [
        "a photo of a flower",
        "a photo of a tree",
        "a photo of grass",
        "a photo of a fruit",
        "a photo of a vegetable",
        "a photo of a field of crops",
        "a photo of a whole plant in a garden",
    ],
    "not_plant": [
        "a photo of soil or dirt",
        "a photo of a person",
        "a photo of a human face",
        "a photo of an animal",
        "a photo of a dog or a cat",
        "a photo of a building",
        "a photo of a car",
        "a photo of food on a plate",
        "a photo of a room interior",
        "a photo of the sky",
        "a photo of text or a document",
        "a photo of a rock or sand",
        "a photo of a landscape",
    ],
}
ALL_PROMPTS = [p for g in ("leaf", "other_plant", "not_plant") for p in PROMPTS[g]]
GROUP_SLICES = {}
_i = 0
for _g in ("leaf", "other_plant", "not_plant"):
    GROUP_SLICES[_g] = slice(_i, _i + len(PROMPTS[_g]))
    _i += len(PROMPTS[_g])


def group_scores(prompt_probs):
    """prompt_probs: (N, n_prompts) softmax probabilities -> dict of (N,) arrays: leaf, other_plant, not_plant, plant (= leaf + other_plant)."""
    p = np.asarray(prompt_probs)
    out = {g: p[:, s].sum(1) for g, s in GROUP_SLICES.items()}
    out["plant"] = out["leaf"] + out["other_plant"]
    return out


class PlantPresenceDetector:
    def __init__(self, device="cpu"):
        from transformers import CLIPModel, CLIPProcessor
        self.device = torch.device(device)
        try:   # use the local Hugging Face cache without contacting the Hub; download only if the files are not cached yet
            model = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True)
            self.processor = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True)
        except OSError:
            model = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION)
            self.processor = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION)
        self.model = model.to(self.device).eval()
        with torch.no_grad():
            tok = self.processor(text=ALL_PROMPTS, return_tensors="pt", padding=True).to(self.device)
            t = self.model.get_text_features(**tok)
            self.text = (t / t.norm(dim=-1, keepdim=True)).float()
        self.scale = float(self.model.logit_scale.exp())

    @torch.no_grad()
    def embed_and_probs(self, images):
        """One forward pass: (L2-normalised 512-d CLIP image embeddings [N, 512], softmax probabilities over all prompts [N, n_prompts])."""
        px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        f = self.model.get_image_features(pixel_values=px)
        f = (f / f.norm(dim=-1, keepdim=True)).float()
        probs = torch.softmax(self.scale * f @ self.text.T, dim=1)
        return f.cpu().numpy().astype(np.float32), probs.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def prompt_probs(self, images):
        """images: list of PIL RGB images -> (N, n_prompts) float32 softmax probabilities over all prompts."""
        px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        f = self.model.get_image_features(pixel_values=px)
        f = (f / f.norm(dim=-1, keepdim=True)).float()
        return torch.softmax(self.scale * f @ self.text.T, dim=1).cpu().numpy().astype(np.float32)

    def scores(self, images):
        return group_scores(self.prompt_probs(images))
