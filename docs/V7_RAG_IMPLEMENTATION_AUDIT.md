# V7 RAG implementation audit

*Master pass, 2026-11-17. Method: read the code, traced the pipeline, then confirmed each step on the **running backend** (probe files in `ml/reports/v7/master/`) and with new tests (`tests/test_v7_master_rag.py`, 37 tests). Nothing here is inferred from the presence of a folder or a library.*

## 1. Headline findings

1. **There are two separate retrieval pipelines, and neither contains a language model.**
   * **Analysis path** (`POST /api/disease/analyze`): BGE-small query embedding → **Qdrant** `kb_text` → verbatim passages with document + section. This is a genuine vector-database retrieval.
   * **Assistant path** (`POST /api/chatbot/ask`): lexical routing + **TF-IDF** over the knowledge base held in memory → verbatim passages. **Qdrant is not used by the assistant.** BGE embeddings are used there only for the refusal / answerability checks, in memory.
2. **There is no LLM anywhere in the runtime path** (`chatbot_service.py` docstring: *"Retrieval only … Nothing is generated"*; guarded by `test_there_is_no_language_model_in_the_runtime_path`). "LLM prompt construction", "context injection into an LLM" and "LLM timeout" therefore **do not exist**; they are not broken, they were never built. Plantify's RAG is **extractive**: retrieval and verbatim display, not retrieval-augmented *generation*. This is a deliberate safety design (nothing can be invented) and should be presented as such in the viva.
3. The text passages are **project-authored** (36 Markdown files, `legacy_flask_app/knowledge_base/`), have not been reviewed by an agronomist, and carry no literature citations. The assistant says so and refuses to produce paper references (`citation_request` probe).
4. On a Confirmed result the page showed the **same knowledge-base text twice** (the retrieved-evidence card, then the guidance cards, which are read directly from the knowledge base by `RecommendationService`). Fixed in the UI in this pass (§5); the backend behaviour is unchanged.

## 2. Architecture (as verified)

```
                       OFFLINE (python -m ml.rag.build_index)
 legacy_flask_app/knowledge_base/*/*.md  (36 docs)
        │ KnowledgeBase._load: split at "## Section" headings  → 396 chunks (11 sections × 36 docs)
        │ chunk_records: embed_text = "<plant> - <disease>. <section>: <text>"
        ▼
 BAAI/bge-small-en-v1.5 (384-d, CLS, L2-norm, revision pinned)  ──►  Qdrant (embedded, backend/rag_store/)
                                                                      ├ kb_text    396 pts, payload: document, doc_key, section, raw_label, crop, plant, disease, text
                                                                      └ ref_images 2,188 pts, 1280-d CLIP+ViT image embeddings (visual references; used by profiles that enable it)

 ANALYSIS PATH (runtime)                                 ASSISTANT PATH (runtime)
 photo → 2 models → fused class (cand_label)             question (≤ 500 chars)
        │                                                    │ ChatbotService.answer
        │ text.search("<plant> <disease>", 3)  → doc rank    │  1. refusal rules (regex) + BGE topic detector (in memory)
        │ 8 aspect queries embedded (ONE batch, V7 master)   │  2. crop / disease / intent detection (keywords, synonyms, typo repair, GRU intent)
        │ Qdrant filter {raw_label, section} limit=1 ×8      │  3. KnowledgeBase.search: TF-IDF cosine, top_k 4, within the matched documents
        ▼                                                    ▼
 evidence[] = verbatim passage + document + section     answer = verbatim section text + sources[] (document, section, rank) or fallback
 (only identification aspects if not Confirmed)         (dosage / price / citation / unknown disease → refusal, no sources)
        ▼                                                    ▼
 JSON → AnalysisPanels.EvidencePassages / CitedEvidence      JSON → Assistant.jsx (Sources (n), follow-ups)
```

Guidance (symptoms, causes, treatment, prevention …) on a Confirmed result is a **third**, non-retrieval read: `RecommendationService.structured()` returns the same sections by exact document lookup and labels them "From the knowledge base (verbatim)".

## 3. Component classification

| # | Component | Where | Verdict | Evidence |
|---|---|---|---|---|
| 1 | Qdrant initialisation | `ml/rag/vector_store.py` `VectorStore` (embedded local mode); opened lazily by `AnalysisService` | **PASS** | `/api/health` → `vector_database: Qdrant (embedded local mode)`; probe: evidence returned |
| 2 | Collection creation / names | `kb_index.build` (`kb_text`), `ml/rag/build_index.py` (`ref_images`) | **PASS** | `backend/rag_store/meta.json`; test `test_every_chunk_is_stored_in_qdrant_with_its_metadata` |
| 3 | BGE-small embeddings | `ml/rag/text_embedder.py` (pinned revision, local files) | **PASS** | test: 384-d, unit norm, deterministic |
| 4 | Document loading | `KnowledgeBase._load` | **PASS** | 36 docs (test) |
| 5 | Chunking | one chunk per `## Section`, no overlap | **PASS (adequate)** | median 196 characters, max 464, none near the 512-token limit; overlap or smaller windows would add nothing. 12 chunks are the placeholder "N/A" (Distinguishing Features of healthy classes): indexed but never shown (the guidance code treats "N/A" as unavailable, and the label+section filter excludes them) |
| 6 | Metadata | `chunk_records` | **PASS** | every chunk has document path, section, crop, raw_label (test) |
| 7 | Vector insertion | `VectorStore.upsert` | **PASS** | 396 stored = 396 chunks (test) |
| 8 | Similarity search | `TextRetriever.search`, `analysis_service` evidence block | **PARTIAL** | The search is real (unfiltered natural-language queries return the right disease document: 4/4 tests, score > 0.5) **but** on the analysis path the query is filtered by `raw_label` + `section` with `limit=1`, so the passage is effectively a keyed lookup; embedding similarity does not decide which passage is shown (it only fills the displayed `similarity`). Honest description: *vector database with metadata-filtered retrieval*, not open semantic search |
| 9 | Top-k selection | analysis: 1 per aspect (8); assistant: TF-IDF `top_k=4` | **PASS** | code |
| 10 | Context construction | none: passages are shown verbatim | **N/A by design** | no prompt exists |
| 11 | LLM prompt / injection / generation | none | **NOT IMPLEMENTED (by design)** | architecture guard test |
| 12 | Source attribution / citations | `sources[]` (document, section, rank); evidence `document › section` | **PASS** | 5/5 in-scope probes: every cited section exists and every answer line is a substring of the cited text |
| 13 | Citation fabrication | refused | **PASS** | probe `citation_request`: "I do not generate scientific citations…"; external page URLs shown only when recorded in `backend/kb_sources.json` |
| 14 | Assistant knowledge retrieval | `chatbot_service.py`, `knowledge_base.py` | **PASS** for function, **PARTIAL** as "RAG over Qdrant" | works (live probes), but TF-IDF + rules, not the vector DB |
| 15 | Disease / treatment retrieval | `recommendation_service.py` | **PARTIAL** | static exact lookup, honestly labelled "verbatim"; same text as retrieved evidence |
| 16 | Separate pipelines | analysis vs assistant | **PARTIAL (finding)** | two retrieval implementations over the same KB; results are consistent because both return verbatim sections, but a fix to one does not fix the other |
| 17 | Frontend displays static content as retrieved? | `AnalysisPanels.jsx` | **PASS** | evidence card says "retrieved by local text embeddings"; guidance carries "From the knowledge base (verbatim)" |
| 18 | Retrieval relevance / out-of-scope handling | regex + BGE topic detector + answerability | **PASS** | probes: price, dosage, citation, unsupported disease (coffee rust), gibberish, off-topic all → `grounded:false`, no sources |
| 19 | Empty retrieval | `answer_type: fallback` | **PASS** | `test_irrelevant_or_empty_retrieval_gives_an_explicit_fallback_not_a_guess` (4 cases) and the Qdrant empty-filter test |
| 20 | Duplicate retrieval | `sources[]` | **PASS** | no duplicate (document, section) pairs in any tested answer |
| 21 | Embedder failure | `_emb_failed` path | **PASS** | assistant still answers an in-scope question when the embedder is unavailable |

## 4. Runtime evidence (live backend, 2026-11-17)

Files: `ml/reports/v7/master/rag_runtime_probe.json` (first run) and `rag_runtime_probe_after.json` (after restart).

| Probe | Result |
|---|---|
| "What are the symptoms of tomato late blight?" | grounded, 1 source (Tomato — Late Blight › Symptoms) |
| "How can I prevent it?" with context Strawberry leaf scorch | grounded, Strawberry — Leaf Scorch › Prevention |
| "how do i treet tomatto erly blite" | grounded, Tomato — Early Blight › Treatment (typo repair) |
| price / dosage / citation / "coffee leaf rust" / gibberish / "quantum computing" / cricket | all refused or "no grounded answer", 0 sources |
| Analyse the confirmed strawberry photograph | 8 passages retrieved (symptoms, causes, treatment, prevention, management, monitoring, immediate action, consult expert), similarity 0.78–0.92, each with document + section |

## 5. Changes made in this pass

| Change | Why | Effect on outputs |
|---|---|---|
| Evidence retrieval: 8 aspect queries embedded in one batch (`TextEmbedder.embed_queries`) and the per-class result cached in memory (`AnalysisService._kb_cache`) | measured 188 ms of CPU time per analysis (8 separate embeddings) | **none**: identical passages, similarity differences ≤ 1e-7 on all 5 demo photographs; tests `tests/test_v7_master_perf.py` |
| UI: the retrieved-evidence card is folded under "Passages retrieved from the vector database (same text as the guidance below)" on Confirmed results | the same text appeared twice in a row | display only |
| `accuracy_context.distinguish[0]` text corrected (real-world models are evaluated on a *development* set, not a held-out laboratory test set) | wording was wrong for the served models | text only |

## 6. Limitations (unchanged)

* No LLM: answers are fixed passages; a question needing synthesis across several sections gets the closest section, not a composed answer.
* Knowledge base unreviewed by an agronomist; "no dosage" is enforced, but product names appear when the text names them (e.g. chlorothalonil, mancozeb) with a label-following note.
* Two pipelines (TF-IDF vs Qdrant) are not unified (§7).
* Qdrant embedded mode allows one process at a time: evaluation scripts must use their own store.

## 7. Recommendations not implemented (need your decision)

1. Route the assistant's retrieval through Qdrant as well (one pipeline). Benefit: one index to maintain and evaluate; risk: the H10–H12 question sets (97 % ordinary, 100 % refusals) were tuned against the TF-IDF router, so this needs a re-evaluation on a **new** question set. I did not do it: no measured benefit, non-trivial regression risk.
2. Add an LLM for answer composition only if citations can be validated against the retrieved passages. Not recommended before an agronomist reviews the knowledge base.
