# Real-world validation of the ML result and the AI visual assessment

Purpose: measure — not assume — how well (a) the existing ML result and (b) the OpenAI-vision assessment identify the crop and disease on **real photographs with independently verified labels**, how often each one abstains, and whether the AI is actually better. Nothing here may be used to tune the ML pipeline or the AI prompt.

## What counts as evidence
* **Ground truth** must come from someone other than the systems under test: `expert_pathologist`, `laboratory_test`, `extension_specialist`, `dataset_annotation_verified`, `grower_confirmed_by_expert`. A label produced by the project's ViT / MobileNetV2, by OpenAI, by any classifier or a pseudo-label is rejected (the row becomes *ineligible* and is listed in the report).
* **Held-out**: `split=heldout` and `used_in_development=no` — the photograph was never used to train, calibrate, choose thresholds or write prompts.
* The previously sealed real-world test set was consumed on 2026-11-15; it must not be reused. The photographs used by `scripts/check_vision_live.py` are development-set photographs with unverified labels and are a *smoke test only*.
* A claim that the AI improves on the ML needs ≥ 200 eligible photographs **and** a paired 95 % interval that excludes zero. Otherwise the report says **NOT A CLAIM** / "Improvement claimed: NO".

## Manifest (CSV)
```
image,truth,label_source,split,used_in_development,lighting,quality,background,orientation,multi_leaf,stage
field/tomato_001.jpg,Tomato___Early_blight,expert_pathologist,heldout,no,low,sharp,field,upright,no,early
field/rose_004.jpg,OUT_OF_SCOPE,expert_pathologist,heldout,no,good,sharp,plain,close_up,no,unknown
```
`truth` = one of the 36 class names or `OUT_OF_SCOPE` (a plant or condition Plantify does not cover; the correct behaviour is to decline). Tags (free text, grouped in the report): `lighting` good|low|harsh|uneven · `quality` sharp|blurry|low_res · `background` plain|field|cluttered|hand · `orientation` upright|angled|close_up|underside · `multi_leaf` yes|no · `stage` healthy|early|advanced|unknown. Exact duplicates (same bytes) are dropped.

## Running it
```
.venv-1\Scripts\python.exe -m scripts.vision_eval.run --manifest eval\manifest.csv --out eval\run1 --ml-live                  # dry run: counts, eligibility, cost estimate; nothing is sent
.venv-1\Scripts\python.exe -m scripts.vision_eval.run --manifest eval\manifest.csv --out eval\run1 --ml-live --modes blind context --yes --max-calls 400
```
* `--ml-live` runs the served ML pipeline read-only (loads the models: one heavy job at a time on this machine); `--ml-file` reuses earlier results. ML results and AI answers are cached in `--out` (an AI answer is keyed by photograph + mode + model + prompt hash), so a re-run costs nothing and a different model or prompt is a different measurement.
* `blind` = the AI sees only the photograph (the fair measure of its own skill); `context` = it also sees the ML class names (what the product does).
* `--max-calls` aborts **before** anything is sent if more calls are needed. A failed photograph is counted (`ai_errors`) and treated as an abstention, never hidden.

## What the report contains
Overall accuracy (abstaining = wrong for an in-scope photograph, right for an out-of-scope one), coverage, accuracy among answered, abstention / uncertain rate, out-of-scope handling · precision / recall / F1 per class, macro and weighted · confusion matrix (with an ABSTAIN column) · per-crop table (exact class, crop identified, abstained) · healthy-vs-diseased sensitivity / specificity · results stratified by lighting, quality (blur), background, orientation, multi-leaf and stage (strata under 30 photographs flagged "too few") · agreement of ML and AI (agree rate, accuracy when they agree, who is right when they disagree) · paired difference AI − ML with bootstrap interval and exact McNemar p · tokens measured and the estimated cost. Systems reported: *ML confirmed-only*, *ML any lead*, *AI blind*, *AI with ML context*.

## Tests
`tests/test_v7_vision_eval.py` (34): hand-computed precision / recall / F1, abstention conventions, confusion matrix, Wilson interval values, McNemar, paired bootstrap, the claim rules, manifest independence rules, caching, the call budget, dry-run-by-default, and the "NOT A CLAIM" stamp. All data is synthetic — these tests prove the arithmetic and the rules, not any model's skill.

## Where the data must come from (added 2026-11-19)
* `python -m scripts.vision_eval.audit_data` → `docs/V7_VISION_DATA_AUDIT.md`: counts what is usable. **Today: 0 eligible photographs** (everything in the project is development data, an excluded duplicate / unverified-label image, or the consumed sealed set; the expert collection is empty). The framework therefore has **not been run on real data**.
* `python -m scripts.vision_eval.from_expert_collection` builds the evaluation manifest from `ml/realworld/expert_collection` (refuses unless the validator says READY).
* The report also contains the **combined workflow** (ML lead and AI must name the same class, otherwise abstain) as its own system next to ML-confirmed, ML-any, AI-blind and AI-with-context.
* How to collect and label the data, the sample sizes and the cost: `docs/V7_VISION_DATASET_PLAN.md`.
