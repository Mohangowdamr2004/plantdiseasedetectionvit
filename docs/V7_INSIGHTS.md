# Plantify V7 — disease links, detection reports, analytics and the assistant router

Added on 2026-11-19 to the existing V7 application. Nothing was rebuilt; the ML models, fusion weights (0.7 / 0.3), thresholds, class mapping, authentication and the database schema are unchanged
(see "What did not change" at the end).

## 1. "Read more about this disease" (clickable, safe, per class)

| | |
|---|---|
| Data | `backend/disease_links.json` (built by `scripts/build_disease_links.py` from `backend/kb_sources.json`, then **live-checked**; the HTTP status and date are stored for every page) |
| Lookup | `backend/services/disease_links.py` → `GET /api/disease-info?label=<class>` (one class) / `GET /api/disease-info` (all 36). The same object is attached as `disease_info` to every `POST /api/disease/analyze` and `/api/disease/predict` result |
| UI | `DiseaseInfoButton` (`frontend-react/src/components/ExternalLink.jsx`): one button, opens a **new tab**, `rel="noopener noreferrer"`, names the source and how it was verified, lists alternative sources |

* **24 disease classes** get a page about that disease on a university-extension / plant-pathology site (Cornell, UC IPM, Penn State, Purdue, Wisconsin, NC State, Utah State, UGA, UConn, Maryland, …).
  Pages the project read in full (2026-11-16) are preferred; a page that answered the live check comes before one that merely refuses automated clients (HTTP 403); a page that did not answer is never offered.
* **12 healthy classes** have no disease page, so the button is labelled "Find *crop* care guides" and opens a **search page** with the crop pre-filled. It says it is a search.
* Every disease class also lists search links (Cornell CALS, UC IPM, **CABI PlantwisePlus Knowledge Bank**). The CABI template could not be tested automatically (the site answers every automated request with 403), so its entry is marked `link_checked: false`.
  CABI is therefore an alternative, not the primary link: no CABI *disease page* URL was invented.
* Validation: https only, no credentials / whitespace / quotes, default port, host in an allow-list built from the data file — enforced on the server (`safe_external_url`) and again in the browser (`safeHttpsUrl`; anything unsafe is rendered as plain text, never as a link).
* For a *probable* (unconfirmed) result the button is shown with "information about the suggested condition — not confirmed"; for uncertain / unsuitable results no button is shown.

## 2. Reports and analytics

### Individual report (one per saved detection) — `GET /api/me/predictions/<id>/report`, page `/history/<id>`
Photo (only if the user kept it), crop, disease, prediction status (tier), confidence, date and time, the **model output** table (each model's predicted class, raw and calibrated score, agreement with the decision, fusion weights and threshold), a **confidence chart**, recommended next steps and the disease link. Print / save-as-PDF button.

* **Chart data are real.** `AnalysisService._probabilities` (read-only; added after the decision is made) exposes the top-5 of the *distribution the decision was made from* (the fused softmax that already existed as `fused_p`), plus the remaining mass. It is returned as `probabilities` and stored in the compact result JSON (no schema change).
  The top item's probability equals the fused confidence (`candidate.calibrated_confidence`).
* A detection saved **before** this change has no distribution; its report shows only the per-model top-3 that *were* stored and says so. A rejected photograph has no chart.
* Next steps follow the existing rule: treatment / prevention text (verbatim knowledge base) only for a CONFIRMED result; an unconfirmed result gets symptoms, warning signs, "when to ask an expert" and the safe-care list.

### Analytics — `GET /api/me/analytics?from=YYYY-MM-DD&to=YYYY-MM-DD&tz=<minutes>`, page `/analytics`
Detections over time (per day / week / month, or running total), healthy vs disease (confirmed results only; "not confirmed" and "unsuitable" are separate), crop-wise and disease-wise distribution (confirmed vs not confirmed), confidence histogram, and the list of individual detections, each linking to its own report. Quick ranges (7 / 30 / 90 days, 12 months, all time) and a custom range. Every figure is an aggregate over the signed-in user's own rows; an empty range shows an empty state, never a chart.

Charts are dependency-free SVG/CSS (like the existing dashboard charts), colours from the validated default palette (`validate_palette.js` passes in light and dark), every value is also text.

## 3. Assistant router

`backend/services/assistant_service.py` sits in front of the unchanged disease assistant and chooses the source:

| Question | Answered from | Label shown |
|---|---|---|
| "my profile", "how many plants have I analysed", "latest detection", "show my previous reports", "compare…", "which plants should I monitor", "generate a report", "what improvements…" | the signed-in user's **own rows** (`assistant_tools.py`; `uid` comes from the session, never from the text) | *Your Plantify records* |
| a named crop / disease, or a question about the current diagnosis | the 36-document knowledge base, verbatim, cited, with the recorded external pages | *Knowledge base — cross-checked* / *— not independently verified* |
| watering, fertilisers, soil, mulch, pruning, seasons, IPM, organic pest control, pesticide safety, nutrient deficiency, common problems | `backend/care_knowledge/care_guides.md` (15 guides, each citing pages that passed `scripts/check_care_sources.py`) | *General guidance* |
| greetings, "what can you do", date, arithmetic | local rules | *Plantify assistant* |
| anything else | an **optional** external model only if the operator set `PLANTIFY_GENERAL_LLM_KEY`; otherwise an honest "not a plant question and no general model is connected" | *General answer from an AI model* / none |

* No training or fine-tuning was done and none is claimed. Disease, care and personal answers contain no generated text.
* Personal questions for an anonymous caller return a sign-in prompt, never data. Requests for another person's data are refused; user ids in the text are ignored.
* Pesticide / fertiliser: no doses, rates or product names are generated; answers point to the label, local regulation and the user's country when the profile has one.
* Conversation context: a follow-up ("How can I prevent it?", "What are the common mistakes?") uses the subject stored with the previous turn; asking the identical question again does not repeat the same passage.
* The optional external model receives only the text of the single question (no profile, history, conversation or photographs), is never used for personal, disease or care questions, and its answer is labelled. It is **off by default and was only tested with a fake transport** (no API key was available).
* The care guides are project-authored general guidance written from the cited extension pages; they have not been reviewed by an agronomist, and they are labelled "not verified for your situation".

## API additions
`GET /api/disease-info[?label=]` · `GET /api/me/predictions/<id>/report` · `GET /api/me/analytics` · additive fields: `disease_info` and `probabilities` on analysis results; `category`, `evidence`, `actions`, `document`, `data_source`, `subject`, `groups` on assistant replies. **No database migration.**

## What did not change
ViT-B/16 and MobileNetV2 checkpoints, 0.7 / 0.3 fusion, confirmation / probable thresholds, class mapping, crop-view logic, calibration, decision rules, training and evaluation code, authentication, the `user_predictions` schema and all stored data. Verified with `scripts/hash_ml_files.py --compare backups/pre_v7_insights/ML_BASELINE_SHA256.json` (see TESTING section of the delivery note) and by `tests/test_v7_insights.py::TestMlBehaviourUntouched` (every line of the original `analysis_service.py` is still present; the probability helper is a pure read-out).
Backup of everything edited: `backups/pre_v7_insights/`.
