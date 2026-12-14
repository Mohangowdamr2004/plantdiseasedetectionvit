# V7 RAG enhancement report

*Master pass, 2026-11-17. Companion to `V7_RAG_IMPLEMENTATION_AUDIT.md` (what exists) — this file records what was **changed**, what was **deliberately not changed**, and the tests.*

## 1. Decision rule

An improvement was implemented only if (a) the audit showed a concrete problem, (b) its benefit could be measured, and (c) it left every output the user sees unchanged or demonstrably better. Techniques from the brief (re-chunking, overlap, metadata filters, reranking, compression, query normalisation, citation validation, out-of-scope detection, fallback) were each checked against the actual architecture:

| Technique | Already present? | Action |
|---|---|---|
| Chunking / overlap | one chunk per section, median 196 characters, max 464 | **none needed**: chunks are already smaller than the embedder window; overlap would only duplicate sentences |
| Metadata filtering by crop / disease | yes (`raw_label`, `crop`, `section` payload filters; document scoping in the assistant) | none |
| Query normalisation | yes (synonyms, typo repair with a vocabulary, phonetic map, informal-phrase rewrites; V7) | none |
| Relevance filtering / fallback | yes (answerability similarity, TF-IDF floor, refusals) | none; verified by tests |
| Out-of-scope detection | yes (regex categories + BGE topic detector + "disease outside the 36 classes") | none; verified by probes |
| Duplicate removal | no duplicates produced | test added (guard) |
| Citation validation | answers are verbatim sections, so every citation is checkable | test added: every cited document/section exists and every answer line is a substring of it |
| Context compression, reranking | not applicable (no LLM; one passage per aspect) | none |
| Efficient embedding reuse / caching | **no** — 8 separate query embeddings per analysis, recomputed for every photograph | **implemented** (§2) |
| Separation of retrieved evidence and generated explanation | by construction: nothing is generated | none |

## 2. Implemented

### 2.1 Batched + cached evidence retrieval (performance, output-neutral)

* **Problem** (measured, `ml/reports/v7/master/rag_stage_timing.json`): the evidence block embeds 8 aspect queries one by one (15 ms each, BGE on CPU) and searches Qdrant 8 times: **188 ms median** (min 160, max 228) per analysis, recomputed identically for every photograph of the same class.
* **Change**: `TextEmbedder.embed_queries` (one forward pass) and `AnalysisService._kb_cache` (class → rank + passages; the knowledge base and index are read-only at run time).
* **Measured**: 188 ms → **89 ms** (batched, cold class, same process) → ~0 ms on a repeated class. Results identical (`batched_results_identical_to_current: true`).
* **Verified on the live backend** with the 5 demo photographs (before/after probes): same tier and status, same fused confidence (difference 0.0), identical evidence passages, similarity difference ≤ 1e-7.
* **Files**: `backend/services/analysis_service.py` (evidence block, `__init__`), `ml/rag/text_embedder.py` (new method). Backups: `backups/pre_v7_master/backend/`.
* **Risk**: the cache holds at most 36 entries (one per class). If the knowledge base were edited while the server runs, the old text would be served until restart; the knowledge base is read-only in this project.

### 2.2 UI de-duplication
On a Confirmed result the retrieved passages and the guidance cards carried the same text. The retrieval card is now folded (`data-testid="retrieved-evidence-fold"`) with an explanation; nothing is removed, and it stays one click away for a demonstration of the retrieval.

## 3. Tests (all run; exact results in `V7_FINAL_TEST_RESULTS.md`)

`tests/test_v7_master_rag.py` — 37 tests, **37 passed** (36 s): ingestion (36 documents, 396 chunks, metadata), embeddings (384-d, unit norm, deterministic), Qdrant storage and retrieval (unfiltered semantic queries find the right disease; label+section filter; empty filter → empty list; stored text equals knowledge-base text), citation correctness for 5 questions, no duplicate sources, refusals (price, dosage, citation, unsupported disease), irrelevant / empty retrieval (4), no numeric application rates, embedder-unavailable fallback, no-LLM architecture guard, chat API validation (4 bad inputs), `/api/coverage`.
`tests/test_v7_master_perf.py` — 4 tests, **4 passed**: batched embeddings equal single embeddings (≤ 1e-4); passages and similarities equal the original loop for three classes.

Not testable here, and why: *LLM failure / timeout handling* — there is no LLM; *context injection* — there is no prompt. Said plainly rather than mocked.

## 4. Not implemented, with reasons

* Unifying the two retrieval pipelines and any ranking change: the assistant was tuned on question sets H10–H12 (97 % of ordinary questions and 100 % of refusals on the final set, n = 56 — development evidence); changing the retriever would require a new question set to evaluate, and there is no measured defect to justify it.
* LLM generation: see the audit, §7.

## 5. Remaining RAG limitations
Knowledge base unreviewed by an agronomist; project-authored text without literature citations; extractive answers only; the question sets are written by the project owner, not by independent users.
