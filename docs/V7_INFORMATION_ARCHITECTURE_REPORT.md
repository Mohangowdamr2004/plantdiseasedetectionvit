# V7 information architecture report

*Master pass, 2026-11-17. Goal: one job per page, each figure stated once, technical detail behind a disclosure, nothing removed that a user needs.*

## 1. One purpose per page

| Page (route) | Purpose | What it deliberately does **not** do |
|---|---|---|
| Dashboard (`/`) | state of the system and this browser: coverage, saved analyses, recent activity, model status | no accuracy claims, no model cards with descriptions, no sensor or "live farm" data |
| Detect (`/detect`, `/capture`) | choose / capture one photograph, see the photo check, start the analysis | no results, no long model descriptions unless "Single model" is chosen |
| Result (`/analysis`; `/results` for single-model) | the current prediction: crop, disease, fused confidence, tier, evidence, guidance | no history, no model leaderboard |
| Models (`/compare`) | evaluation: current system (development set), laboratory split, earlier baseline | no per-photograph information |
| Assistant (`/assistant`) | question → cited, verbatim knowledge-base answer or refusal | does not restate the diagnosis; answers one question |
| History (`/history`) | this browser's saved confirmed analyses | no re-opening of results (photographs are never stored) |
| About (`/about`) | what Plantify is, how a photograph is processed, limitations | no crop list (it lives on the dashboard) |

## 2. Repetition found and removed

| Where | Repetition | Resolution |
|---|---|---|
| Dashboard (before) | model cards with long descriptions + "How it works" steps that About also contains | replaced by KPIs from the API, recent activity, one system-status list, crop coverage; "How it works" moved to About only |
| Dashboard | model availability stated in cards and again as a KPI | model status appears **once** (system status list); KPIs are crops, classes, saved analyses (each with a one-line definition and source) |
| Result header vs tier card vs fusion banner vs "three numbers" panel | the fused confidence (e.g. 98.4 %) was printed in four places, once called the "primary model's score" | printed **once**: header for confirmed results; for other tiers the tier card prints it. The fusion banner explains what the fused score is without repeating it; the tier card shows the same value as a meter against its thresholds (visual only); the notions panel describes it |
| Result: "Your photo" in the sidebar, then again as "Original photo" in each attention-map card | photo shown 3 times | the sidebar copy is gone (the photo is in the header card); the map cards keep their "Original photo" because the side-by-side comparison needs it |
| Result (Confirmed) | retrieved knowledge-base passages, then the same passages as guidance cards | retrieved passages folded under a labelled disclosure; guidance cards stay open |
| Result guidance | summary card repeating crop and disease name; source list repeated under every card and again at the end | summary card omitted on the result page (`compact`); the final source list is folded |
| Model table | checkpoint version and SHA-256 columns made the main table 9 columns wide | moved to "Checkpoint versions and SHA-256" disclosure; main table shows model, prediction, raw and calibrated score, agreement, evaluation accuracy, rule |
| Assistant | "Understood as: intent (GRU)" under every answer | moved inside the "Sources" disclosure |
| History | free-text "low confidence" badge only | status column (Confirmed / Single-model prediction / Low confidence) |

## 3. Terminology (one meaning each)

| Term | Meaning in the UI |
|---|---|
| Raw score | a model's softmax output for its top class |
| Calibrated score | the temperature-scaled score; **this** is what a model's own confidence rule is checked against |
| Fused confidence | the fused calibrated score of both models for the decided class; compared with the confirmation threshold (94.8 %) |
| Tier / status | Confirmed, Probable, Uncertain, Possibly unsupported, Unsuitable image — how far the evidence goes; **not** a probability |
| Development-set accuracy (not independent) | how often a model/system was right on the real-world development set; never called "held-out test" or "independent" |
| Severity | never computed; stated wherever confidence appears ("not accuracy, not severity") |

## 4. Technical detail behind disclosures
Checkpoint hashes; every model's per-class scores (36 rows each); "What this map can and cannot tell you"; general photo tips; "Passages retrieved from the vector database"; source references; "Conditions per crop"; the "Sources (n)" list under each assistant answer; the "report it" feedback form.

## 5. Information kept visible on purpose
Fused confidence and tier, disagreement between models, why a result is not confirmed, what photograph would help, the development-set labelling of every accuracy figure, the "decision support, not a guarantee" banner.
