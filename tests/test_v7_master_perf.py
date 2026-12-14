"""V7 master pass: the batched / cached evidence retrieval must return exactly what the one-query-at-a-time retrieval returned (performance change, outputs preserved)."""
import numpy as np
import pytest

from backend.services.analysis_service import ASPECTS
from backend.services.knowledge_base import KnowledgeBase
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    from ml.rag import kb_index
    from ml.rag.text_embedder import TextEmbedder
    from ml.rag.vector_store import VectorStore
    emb = TextEmbedder("cpu")
    s = VectorStore(tmp_path_factory.mktemp("qd_perf"))
    kb_index.build(s, embedder=emb, kb=KnowledgeBase(ROOT / "legacy_flask_app" / "knowledge_base"))
    yield emb, s
    s.close()


def test_batched_query_embeddings_equal_single_query_embeddings(stack):
    emb, _ = stack
    qs = [f"Tomato Early blight {name.replace('_', ' ')}" for name, _ in ASPECTS]
    batch = emb.embed_queries(qs)
    single = np.stack([emb.embed_query(q) for q in qs])
    assert batch.shape == single.shape == (len(ASPECTS), 384)
    assert np.allclose(batch, single, atol=1e-4)


@pytest.mark.parametrize("label,plant,disease", [("Tomato___Early_blight", "Tomato", "Early blight"), ("Strawberry___Leaf_scorch", "Strawberry", "Leaf scorch"),
                                                  ("Grape___Black_rot", "Grape", "Black rot")])
def test_batched_retrieval_returns_the_same_passages_as_the_original_per_aspect_loop(stack, label, plant, disease):
    emb, s = stack
    old = []
    for name, section in ASPECTS:
        r = s.search("kb_text", emb.embed_query(f"{plant} {disease} {name.replace('_', ' ')}"), limit=1, where={"raw_label": label, "section": section})
        old.append((name, r[0]["payload"]["text"], r[0]["score"]) if r else None)
    new = []
    for (name, section), qv in zip(ASPECTS, emb.embed_queries([f"{plant} {disease} {n.replace('_', ' ')}" for n, _ in ASPECTS])):
        r = s.search("kb_text", qv, limit=1, where={"raw_label": label, "section": section})
        new.append((name, r[0]["payload"]["text"], r[0]["score"]) if r else None)
    assert [o and (o[0], o[1]) for o in old] == [n and (n[0], n[1]) for n in new]         # same aspects, same verbatim passages
    assert all((o is None) == (n is None) for o, n in zip(old, new))
    assert all(abs(o[2] - n[2]) < 1e-4 for o, n in zip(old, new) if o)                    # same similarity to float tolerance
