"""
text_embedder.py
----------------
Local text embeddings for document retrieval. No API key, no network at inference time once the weights are in the local Hugging Face cache.

  Model   BAAI/bge-small-en-v1.5 (MIT license), revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, 384-d, CLS pooling, L2-normalised.
          Loaded with plain `transformers` (no sentence-transformers dependency). Unmodified.
  Queries are prefixed with BGE's retrieval instruction; documents are embedded as they are.

This is a TEXT embedding model: it is used to retrieve knowledge-base passages. It performs no image recognition.
"""

import numpy as np
import torch

REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DIM = 384


class TextEmbedder:
    def __init__(self, device="cpu"):
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device)
        try:
            self.tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, local_files_only=True)
            model = AutoModel.from_pretrained(REPO, revision=REVISION, local_files_only=True)
        except OSError:
            self.tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
            model = AutoModel.from_pretrained(REPO, revision=REVISION)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def _embed(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            cls = self.model(**enc).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def embed_documents(self, texts):
        return self._embed(list(texts))

    def embed_query(self, text):
        return self._embed([QUERY_PREFIX + text])[0]

    def embed_queries(self, texts):
        """Several queries in one forward pass (V7 master pass). Same prefix and pooling as embed_query; results agree with it to float tolerance (padding is masked by the tokenizer)."""
        return self._embed([QUERY_PREFIX + t for t in texts])
