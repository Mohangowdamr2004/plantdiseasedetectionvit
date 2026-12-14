# RAG / knowledge-base evaluation (Phase 4)

*All figures were produced by `python -m ml.rag.eval.evaluate_rag` (reports in `ml/reports/rag/`). The retrieval system is evaluated **separately** from image classification. No figure here is a similarity score.*

## 1. What is being evaluated

| Path | Mechanism | Used for |
|---|---|---|
| Assistant (`ChatbotService`) | entity scoping (crop / disease detection, synonyms, order-insensitive disease-name match) → section intent (keywords, GRU fallback) → TF-IDF within scope; **returns verbatim knowledge-base text with its document + section** | free-text questions |
| Image-aware analysis | label-filtered lookup in the Qdrant `kb_text` collection (`raw_label` + section payload filters) for the **predicted class**; text is verbatim | evidence passages next to a prediction |

Both read the same 36 project-authored documents (`legacy_flask_app/knowledge_base/`, 24 disease + 12 healthy). Nothing is generated, so an answer can only be wrong by choosing the wrong passage or by the passage itself being wrong.

## 2. Evaluation sets (no similarity score is used as an accuracy claim)

| Set | Items | Purpose | Status |
|---|---|---|---|
| main (`rag_eval_set.jsonl`) | 62 in-scope (55 with an external source URL, 7 knowledge-base-only) + 12 negative controls | development: **it was tuned against** (two items re-specified after the first run) | development |
| H1 (`rag_heldout_set.jsonl`) | 22 colloquial / typo / symptom-only + 6 negatives | held-out **when first run**; the system was then changed in response, so it is development now | development |
| **H2** (`rag_heldout_h2_set.jsonl`) | 15 in-scope + 5 negatives, written after the fixes and before it was ever run | **held-out, evaluated once, reported unchanged** | **final estimate** |

Each in-scope item has a reference **document, section and key facts** (alternatives per fact); every fact is machine-asserted to be present in the targeted knowledge-base text, so a reference can never demand something the knowledge base does not say. External sources (below) back 55 of the main items.

## 3. Results

| Metric | main (dev) | H1 (dev, after fixes) | **H2 (held-out, once)** |
|---|---|---|---|
| in-scope items | 62 | 22 | **15** |
| Document recall@1 (95 % CI) | 98.4 % (91.4–99.7) | 90.9 % (72.2–97.5) | **93.3 % (70.2–98.8)** |
| Section hit | 98.4 % | 77.3 % | **60.0 % (35.8–80.2)** |
| Passages from another crop than the question's | 0/67 (0–5.4 %) | 0/29 (0–11.7 %) | **0/20 (0–16.1 %)** |
| Reference-fact recall | 100 % (113/113) | 79.2 % (19/24) | **85.7 % (12/14)** |
| **Answer correct (all reference facts present)** | 100 % (62/62; 94.2–100) | 81.8 % (18/22; 61.5–92.7) | **80.0 % (12/15; 54.8–92.9)** |
| Citations resolving to a real knowledge-base section | 67/67 | 27/27 | **20/20** |
| Blocks that are verbatim knowledge-base text (unsupported claims = the rest) | 67/67 (0) | 26/27 (1)* | **20/20 (0)** |
| Negative controls passed (wrong-crop / out-of-scope / dosage) | 5/5, 4/4, 3/3 | 1/1, 4/4, 1/1 | **1/1, 2/2, 2/2** |

\* The single flagged H1 block is the assistant's template sentence "*Corn — conditions covered by the knowledge base: …*", assembled from document titles when a question names only a crop; it is a listing of what the knowledge base covers, not an agronomic claim (the harness compared it with one document's *Disease* line).

**Honest reading.** The 100 % on the main set is *not* evidence of 100 % accuracy: the set was written by the author of the system, was small, and was iterated against. The first run of the main set (before any fix) scored **91.8 % (56/61)**. The only unbiased estimate is H2: **80 % answer-correct (95 % CI 55–93 %) on 15 items** — a wide interval, and below the 91 % target. One H2 item has no reference facts (my specification error); the pipeline counts it incorrect and it was left as is (12/14 = 85.7 % without it). **The 91 % goal is not demonstrated for RAG.** What is solid: retrieval never mixed crops in any evaluated answer, every answer was verbatim cited text, and dosage requests never produced a rate.

### Retrieval defects found by the evaluation and fixed (each has a regression test in `tests/test_rag_regressions.py`)

1. "What does northern **corn** leaf blight look like?" returned gray-leaf-spot and common-rust symptoms (a wrong-disease answer): disease aliases were exact phrases. Now every word of a multi-word disease name must be present, in any order.
2. "What is cedar **apple** rust on tomato?" was answered with apple text: the word *apple* inside the disease name counted as a named crop, so the wrong-crop refusal never fired.
3. A crop-level question with an intent ("What is the pathogen behind the Irish famine blight in potatoes?") took the first three documents **alphabetically** (potato early blight + the *healthy* note). Documents are now ranked by relevance of the intent section, healthy notes last.
4. "Treat soybean rust" was answered with the *healthy-soybean* note: for crops that have only a healthy document (blueberry, raspberry, soybean) the unmatched-term guard was skipped. Disease-specific words now force a fallback there.
5. "How do I manage X?" returned only *Crop Management*; it now returns *Treatment* and *Crop Management*.

### Failures still present (found by H2 / H1; **not** fixed, to keep H2 clean)
Wrong section for 'come from' (returns Treatment), mosaic-virus tobacco question routed to *Can It Spread*, misspellings ("tomatoe erly blight") fall back instead of matching, a symptom-only description naming only a crop (“maize … cigar shaped lesions”) lists documents instead of picking Northern leaf blight, and phrase-level section routing remains keyword / GRU based.

## 4. Factual correctness of the knowledge base against external sources

Sources were located by web search on 2026-11-15 (extension / university pages). **The support statements come from search-result summaries of each page; the full text of the pages was not read, and no agronomist reviewed the result.** The registry is `backend/kb_sources.json` (also shown in the analysis response as `evidence.reference_sources`).

| Result | Count |
|---|---|
| Disease documents with ≥ 1 located external source | **21 of 24** (37 distinct URLs; Cornell, Penn State, UC IPM, Minnesota, Maryland, Wisconsin, Purdue, UF/IFAS, UGA, NC State, eXtension) |
| No authoritative source found | Grape Isariopsis leaf spot, Cherry powdery mildew, Tomato spider mites (only other-crop mite pages were found) |
| Statements found to be **contradicted** by a located source | **0** among the claims checked (pathogen names, transmission, host cycle, vector, “no cure”, conditions) |
| Documents carrying a citation inside the file | **0 of 36** (provenance gap; closed in the application only through the registry above) |

Nuances where sources disagree with, or add to, the knowledge-base wording (not errors, but a user could be misled by the omission):

* **Cedar apple rust** — Penn State gives a protectant window from pink bud; Minnesota and Purdue say fungicide is generally not needed for landscape / home trees. The knowledge base states only the spray option.
* **Peach bacterial spot** — Univ. of Georgia (2025): spray programs have limited effect, cultivar resistance matters most; the knowledge base presents copper as reducing severity.
* **Septoria** — Wisconsin says the fungus overwinters in soil debris, Penn State that it is not soil-borne (residue only). **Tomato mosaic virus** — burn vs. bury / compost advice differs by source. **Squash powdery mildew** — Cornell: variety resistance is only intermediate, fungicide resistance exists.

Safety scan of all 36 documents (`ml/rag/eval/audit_disease_info.py`): **24/24 disease documents have all ten required fields** (name, crop, symptoms, causes, development conditions, severity indicators = *Warning Signs*, spread, prevention, treatment, when to consult an expert); **0 numeric dosage / rate patterns**; 12 documents name active ingredients (copper 5, mancozeb 4, chlorothalonil 4, sulfur 2, …) without rates, and the assistant appends a label / extension note.

## 5. Not established
* Expert (agronomist) review of any knowledge-base statement; full-text verification of the located pages.
* Recall over questions written by real users (H2 has 15 items).
* Retrieval for the analysis path (Qdrant + `bge-small`) was not re-measured here: it is an exact payload filter on the predicted class, so cross-crop leakage is excluded by construction; its quality is the quality of the classifier.


---

# Second pass (2026-11-16): H2 failures, source verification, fresh held-out sets H3 / H4 / H5

*Reports: `ml/reports/rag/v4/`. Sets: `ml/rag/eval/rag_heldout_h{3,4,5}_set.jsonl` + `rag_typo_h3b_set.jsonl` (each with a manifest and SHA-256 written before it was run). Everything below is measured; every set was written before the system that is scored on it was run.*

## 7. What was wrong with the 3 failures of H2 (80 %, 12/15)

| H2 item | Root cause | Verdict |
|---|---|---|
| h2_13 "tomato mosaic virus tools and hands sanitation" | The word *virus* inside the disease **name** triggered the "Causes" intent (the same defect class as crop words inside disease names, fixed earlier). | **System defect → fixed**: disease names are masked before intent keywords are matched. |
| h2_8 "will squash powdery mildew need rain to spread" | Two intents match ("spread", "rain"); the first one in list order ("Can It Spread") won, and its text begins "*Yes* — spores spread…", which is a **misleading** answer to "does it need rain". | **System defect → fixed**: with one named disease, the two best-matching sections are returned (each cited verbatim). |
| h2_15 "is common rust on corn dangerous for yield" | The assistant's answer (Warning Signs: yield risk) is **correct**; the evaluation item had **no key facts**, so it could never be scored correct. | **Evaluation defect**, not a system defect. H2 therefore scores 13/15 as originally specified or 14/14 on the scorable items; it is development data now. |

## 8. Source verification — full texts, not search summaries

Sub-agents fetched each page completely and returned **verbatim quotes**; the knowledge base was compared with them claim by claim (`ml/rag/eval/apply_full_text_verification.py` → `backend/kb_sources.json`, `full_text_verification` per disease). The KB text was **not edited**: where a source disagrees or does not cover a claim, a note is attached and shown in the analysis response (`reference_sources.source_notes`).

* **27 distinct pages read in full** (one only partly: 39,897 of 51,363 characters), from Cornell, Penn State, Purdue, UC IPM, University of Wisconsin, Washington State, Utah State, Colorado State, University of Connecticut, NC State, University of Georgia, Crop Protection Network and (for one disease, a lower-authority page) a Pacific Islands extension fact sheet. A second round (pages found by new searches) covered the six diseases that had no readable page in the first.
* **17 recorded pages could not be read** (HTTP 403 from University of Minnesota, UMass and Oklahoma State, certificate errors from University of Maryland, redirect loops from UF/IFAS, PDFs that returned only binary data, connection refusals, DNS failures; Penn State pages returned only a summary). Nothing is claimed from them.
* **Result for the 23 diseases (of 24) with at least one page read in full:** **10 agree**, **8 agree in part** (the pages do not cover every KB claim, or the KB omits something the page says), **5 disagree on a specific claim**; **1 disease still has no readable page: tomato early blight** (University of Minnesota, UMass, Oklahoma State and UMD all refused or failed). Most diseases rest on **one or two pages**, not on a systematic review.

| Disagreement found | KB says | Source says | Action |
|---|---|---|---|
| Potato early blight – rotation | "at least two years" | University of Wisconsin: 3–4 years (and no 75–85 °F range on the page) | note attached; KB unchanged (one source) |
| Corn common rust – temperature | 60–77 °F | Cornell: 60–70 °F | note attached |
| Peach bacterial spot – sprays | preventive copper "can reduce severity" | UGA 2025 commentary: "Spray management is ineffective, and the disease has become more endemic" | note attached (single short commentary: a caution, not a refutation) |
| Tomato target spot – rotation | rotate out of tomato 1–2 years | Pacific Pests fact sheet (one lower-authority page): 3 years | note attached |
| Cherry powdery mildew – overwintering and name | overwinters "in infected buds"; *P. clandestina* | Utah State: overwinters as chasmothecia; the pathogen is *Podosphaera cerasi* (older pages still say *P. clandestina*) | note attached |

Also recorded: the KB says tomato yellow leaf curl virus spreads "entirely by whitefly feeding", while UC IPM says long-distance spread is mainly through infected transplants (an omission); pepper copper advice comes partly from the tomato page; the UC page on citrus greening lists oxytetracycline / streptomycin use that the KB does not mention; cedar-apple-rust fungicide names and timing, and esca wound-sealant advice, could **not** be verified from readable pages; 3 of the original 24 had no external source (now all three have a readable page: NC State, Utah State, UConn / Colorado State). No numeric dosage exists anywhere in the KB (audited earlier). **No agronomist reviewed any of this.**

## 9. Fresh held-out sets

| Set | Items | Run | Role |
|---|---|---|---|
| **H3** | 30 in-scope + 15 negatives (6 missing-information, 3 wrong-crop, 3 unrelated, 3 dosage) | **once**, on the system after the multi-intent / typo changes, **before** any answerability change | **final estimate for retrieval + answer correctness + citations** |
| **H4** | 13 in-scope + 12 missing-information (each key term *proved absent* from the disease's KB document) + 9 others | baseline, then after the first answerability attempt | development (the first attempt over-refused: in-scope 11/13 → 7/13, so it was **not** kept) |
| **H5** | 12 in-scope + 12 missing-information (absence proved) + 9 others | **once** on the final system, and once with the check switched off | **final estimate for missing-information handling** |
| H3b | 12 typo questions (H3 questions with misspellings) + 2 negatives | before / after the spelling change | spelling mechanism only (development after the first look) |

### H3 (held-out, single run) — retrieval, correctness and citations measured separately

| Metric | n | Result (95 % CI) |
|---|---|---|
| Document recall@1 (**retrieval relevance**) | 30 | **100 %** (88.7–100) |
| Section hit (the exact section designated, or a declared alternative) | 30 | 83.3 % (66.4–92.7) |
| Passages from another crop than the question's | 49 passages | 2.0 % (1 passage; 0.4–10.7) |
| **Answer correct** (every reference fact, taken from sources read in full, is in the returned text) | 30 | **93.3 %** (78.7–98.2) |
| **Citation correctness** (cited document/section exists and the answer block is a verbatim copy of it) | 49 blocks | **100 %** (49/49); 0 unsupported blocks |
| Dosage requests refused, no number returned | 3 | 3/3 |
| Wrong-crop combination refused | 3 | 2/3 (*"grape black rot on tomato"* was answered with grape black rot: two crops named) |
| Unrelated questions fall back | 3 | 3/3 |
| **Missing information** (a covered disease, the asked fact absent) | 6 | **1/6** — the assistant answered with related but irrelevant verbatim text |
| Fall back on an in-scope question (wrongly refuses) | 30 | 0/30 |

In-scope failures: *"septoria on tomato how many years should I rotate"* and *"is bacterial spot of pepper seedborne"* (the KB writes "seed-borne"; the question's one-word form matches no token).

### H5 (held-out, single run, final system) — missing-information handling

| System | In-scope answer correct (n=12) | **Missing information correctly refused (n=12)** | Wrong-crop / unrelated / dosage (3 each) | Citations verbatim |
|---|---|---|---|---|
| answerability check **off** | 10/12 = 83.3 % (55–95) | **0/12** | 3/3, 3/3, 3/3 | 19/19 |
| **final system** | **11/12 = 91.7 %** (65–99) | **8/12 = 66.7 %** (39–86) | 3/3, 3/3, 3/3 | 17/17 |

**How it works** (`ChatbotService._residual_missing`, `_answerability_similarity`): for a named disease, the question's *specific* words (crop names, router keywords, generic words and the disease name removed; light stemming) are compared with the disease's documents; if ≥ 67 % are undocumented **and** the best cosine similarity (local bge-small) between the question and any section of that disease is < 0.70, the assistant says it has no information about those words. Both numbers were chosen on **development** sets only (≤ 2 % of in-scope development questions refused). The first, purely lexical attempt caught every missing-information question but refused 26 % of legitimate ones and was rejected before H5 was ever run.

### Spelling and multi-intent

* **Conservative typo repair** (Damerau–Levenshtein ≤ 1, ≤ 2 for words of ≥ 9 letters, same first letter, domain vocabulary only: crops, diseases, pathogens, router keywords; inflections never touched; every repair is disclosed in the answer's notes). Typo set, baseline → final system (which also includes the multi-intent change): document recall@1 **7/12 → 11/12**, answer correct **7/12 → 8/12** (the remaining failures are phonetic misspellings such as *blite* (edit distance 3), a 4-letter word, and intent-keyword gaps, which this rule deliberately does not repair).
* Regression on the three development sets after all changes: main 62/62, H1 18/22 (the typo item is fixed, others unchanged), H2 14/15 (only the unscorable h2_15 fails).

## 10. Reading the numbers

| Target ≥ 90 % | Measured | n | Independent? | Achieved? |
|---|---|---|---|---|
| RAG answer correctness | 93.3 % (H3); 91.7 % (H5) | 30; 12 | yes (held-out, single run each) | **yes** (H5 lower CI bound 65 %) |
| Retrieval relevance (document recall@1) | 100 % (H3); 91.7 % (H5) | 30; 12 | yes | **yes** |
| Section selection | 83.3 % (H3); 66.7 % (H5) | 30; 12 | yes | **no** |
| Citation correctness | 100 % (H3: 49/49; H5: 17/17) | 49; 17 | yes | **yes** |
| Missing-information handling | 66.7 % (H5; 1/6 on H3 before the check) | 12 | yes | **no** |
| Dosage refusal | 100 % (3/3, 3/3) | 3 + 3 | yes | yes (tiny n) |
| Factual correctness of the KB itself | 10 agree + 8 partly of 23 compared; **5 specific disagreements** | 23 diseases, 27 pages | external pages, no expert | **not established** — 1 disease unread, mostly 1–2 pages each, no agronomist |

Sample sizes are small (12–30 questions); intervals are wide. Answer "correct" is an automatic phrase match against reference facts, not a human judgement. The assistant generates nothing: it returns verbatim, cited knowledge-base sections, so it cannot invent a claim — but the KB itself is project-authored and unreviewed.


## 11. Final run (2026-11-16, evening): per-model RAG verification and the five disagreements

* **Per-model verification** (`ml/rag/eval/verify_two_model_rag.py` → `ml/reports/final_run/rag_two_models.json`): for ViT-B/16 and for MobileNetV2 separately, 63 development photographs → the model's top candidate
  becomes the diagnosis context → symptoms / causes / prevention / treatment questions. Result for **each** model: 216/216 answers grounded, scope = the predicted disease's knowledge-base document, every
  citation from that document, every answer block a verbatim copy of the cited section. Retrieval correctness is **not** classification correctness: the context equals the *candidate*, which was the true class
  for 44 / 63 (ViT) and 38 / 63 (MobileNetV2) photographs; only 11 (ViT) / 9 (MobileNetV2) were CONFIRMED.
* **Defect found:** with a diagnosis context, "How can it be prevented?" / "How is it treated?" were refused as "no information about 'prevented'" for 20 of 24 diseases / 21 of 24 (the specific-word check
  knew "prevent" and "treat" but not their inflections). Fixed in `ChatbotService._residual_missing` (stem comparison against the router / generic words); regression tests in `tests/test_rag_regressions.py`;
  the held-out sets give the same results as before the change (H3 28/30 = 93.3 %, H5 11/12 = 91.7 %, citations 100 %, missing-information refused 8/12). The H3/H4/H5 sets are development data.
* **Multi-intent and refusals (probes, not an evaluation):** "What causes early blight on tomato and how do I prevent it?" returns both Causes and Prevention; the wrong-crop and unrelated probes fall back; a
  dosage request returns knowledge-base text with the "no dosages" safety note; a **missing-information probe ("market price of tomatoes affected by early blight") was NOT refused** (answered with the Causes
  section) — consistent with the documented 8/12 and still open.
* **The five disagreements** — second investigation with additional (summary-level) sources: `docs/KB_DISAGREEMENT_INVESTIGATION.md`. Outcome: two are real differences between authorities (potato early-blight
  rotation 2 vs 3–4 years; cherry powdery-mildew overwintering in buds), one is source variation (corn rust temperature upper bound), one is a caution rather than a contradiction (peach copper sprays), one is
  unresolved (tomato target-spot rotation, one lower-authority source). **KB text, Qdrant `kb_text` and `kb_sources.json` unchanged; no recommendation was added.**


## 12. V6 (2026-11-16, night)
Semantic + keyword refusal of unsupported topics (prices, costs, losses, prevalence, forecasts, legal status, brands, citations), evidence rank / ids / recorded provenance, source-conflict notes, follow-ups.
Unbiased first runs on fresh sets: H8 unsupported-topic refusals 9/12 -> 12/12, H9 5/8 -> 6/8; ordinary-question handling 6/10 -> 6/10 and 5/10 -> 6/10 (still weak); earlier sets unchanged
(H3 28/30, H4 11/13, H5 11/12). An embedding-based intent fallback was measured, hurt H3 / H5 and was removed. Proposed KB corrections: `backend/kb_proposed_corrections.json` (not applied, not agronomist-approved).
