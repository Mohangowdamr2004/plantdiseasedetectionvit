"""
vector_store.py
---------------
Thin wrapper around Qdrant in EMBEDDED LOCAL mode (a real vector database stored in a directory; no server, no network, no API key).
Collections used by Plantify (cosine distance):
  kb_text      one point per knowledge-base passage (384-d bge-small text embedding)   payload: document, section, raw_label, crop, text
  ref_images   one point per reference photograph (512-d CLIP image embedding)          payload: path, label, crop, source, split_role

Qdrant's local mode locks its directory: only ONE process can open a given store at a time (the backend, an evaluation script ...).
Evaluation scripts therefore build their own stores in a scratch directory.
"""

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


class VectorStore:
    def __init__(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.client = QdrantClient(path=self.path)

    def close(self):
        self.client.close()

    def recreate(self, name, dim):
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))

    def exists(self, name):
        return self.client.collection_exists(name)

    def count(self, name):
        return self.client.count(name).count if self.exists(name) else 0

    def upsert(self, name, vectors, payloads, batch=256):
        vectors = np.asarray(vectors, dtype=np.float32)
        for i in range(0, len(vectors), batch):
            pts = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}:{i + j}")), vector=v.tolist(), payload=payloads[i + j])
                   for j, v in enumerate(vectors[i:i + batch])]
            self.client.upsert(name, points=pts)

    def search(self, name, vector, limit=5, where=None):
        """where: {field: value | [values]}  (all conditions must hold). Returns [{'score', 'payload'}] best first."""
        flt = None
        if where:
            must = []
            for k, v in where.items():
                must.append(models.FieldCondition(key=k, match=models.MatchAny(any=list(v)) if isinstance(v, (list, tuple, set)) else models.MatchValue(value=v)))
            flt = models.Filter(must=must)
        res = self.client.query_points(name, query=np.asarray(vector, dtype=np.float32).tolist(), limit=limit, query_filter=flt, with_payload=True).points
        return [{"score": float(r.score), "payload": r.payload} for r in res]
