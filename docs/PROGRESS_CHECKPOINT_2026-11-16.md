# Progress checkpoint — 2026-11-16 (autonomous sprint)

*Written for the owner's return at 15:00; the work continued after it. The authoritative figures are in `docs/ACCURACY_REPORT.md` (S1–S6).*

## Done and verified
* **Recovery:** crashed extraction cleaned up; `sets.py` restored to its frozen hash; **12/12 feature files validated**.
* **Unsupported-image safety:** two gates (CLIP crop agreement, class-embedding similarity), veto-only, in both endpoints for ViT v3 and MobileNetV2 v3. Unseen unsupported crops falsely CONFIRMED 2.2 % → 0.8 % (n = 962); development coverage 16.7 % → 13.6 %; τ unchanged.
* **Weak-class diagnosis** (no retraining): look-alike lesions and source shift, not label noise or scarcity alone.
* **Defects fixed:** single-model serving view mismatch (confidence off by up to 0.26, now exact on 60 real requests); EXIF orientation; cited evidence hidden for confirmed v3 results.
* **RAG:** fresh held-out sets; answer-correct 93.3 % (n = 30) and 91.7 % (n = 12); citations 100 %; missing-information refused 8/12 (was 0/12); 27 external pages read in full for 23 of 24 diseases (5 claims disagree with a source, recorded).
* **Tests:** pytest 372 passed; Vitest 85 passed; browser QA and a 66-request concurrency stress run with no server error.

## Not achieved (stated, not hidden)
* **≥ 90 % real-world classification accuracy** (76.5 % / 79.1 % on a non-independent development set; macro-F1 0.75 / 0.77).
* RAG section selection (67–83 %) and missing-information handling (67 %) are below 90 %.
* False CONFIRMED is reduced, not zero (0.8 % unseen crops; 4.4 % unsupported conditions).

## Open
No physical phone test; tomato early blight source unreadable; knowledge base not reviewed by an agronomist; Vitest flake not reproduced.
