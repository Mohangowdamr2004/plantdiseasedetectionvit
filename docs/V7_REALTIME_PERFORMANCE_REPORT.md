# V7 real-time performance report

*Master pass, 2026-11-17. Machine: i5-10300H, **7.9 GB RAM (0.25–0.5 GB free during these runs)**, GTX 1650 4 GB (2.2 GB used by the backend), Windows 11, backend on CUDA. All numbers are from the running application; raw data in `ml/reports/v7/master/`. Speed and accuracy were measured separately: **no prediction changed** (tier, status, fused confidence and evidence identical on all 5 demo photographs before and after).*

## 1. What "real time" means here
Plantify analyses **a photograph that the user uploads or captures**; each request is independent. It does **not** monitor a field, a video stream or a sensor continuously, and the camera page captures one still photograph. No webcam / phone test has been performed on this machine (human-only item).

## 2. Measurements

| Metric | Value | n | Method |
|---|---|---|---|
| Application start-up (launcher: backend ready + Vite ready + browser→Vite→Flask check) | **17.9 s** and **18.1 s** | 2 | `scripts/plantify_launcher.ps1 start -Detach -NoBrowser` |
| Model loading at start-up | **0 s — models load lazily** (backend reports ready with no model in memory) | — | code + `final_reliability` pass |
| **Cold** first analysis after a restart (loads ViT-B/16 + MobileNetV2 + CLIP + gates) | **14.7 s** server-side (14.9 s wall) | 1 (earlier passes: 11–18 s) | `analyze_probe_after.json` |
| **Warm** analysis, no attention maps | **258–314 ms server-side, median 287 ms** (wall 270–450 ms, median 331 ms) | 20 (5 photographs × 4) | same |
| Warm analysis with both attention maps | **535–622 ms, median 572 ms** | 4 | same; the maps cost ≈ 285 ms |
| Single forward pass (lab checkpoints) | ViT-B/16 29 ms GPU / 440 ms CPU; MobileNetV2 8.7 / 30.6 ms | — | `ml/reports/model_comparison.json` |
| Evidence retrieval (8 aspect queries, BGE on CPU) | 188 ms → **89 ms** batched → ≈ 0 ms cached | 15 each | `rag_stage_timing.json` |
| One query embedding | 15 ms; embedder load 1.4 s | — | same |
| Assistant answer, warm | **8–40 ms**; first questions 240–420 ms (embedder / router warm-up) | 10 | `rag_runtime_probe_after.json` |
| Assistant, very first question of an earlier session | 7.5 s (lazy embedder load) | 1 | `rag_runtime_probe.json` |
| Photo-quality pre-check | ≈ 10 ms (earlier measurement, `V7_FINAL_DEMO_SCRIPT.md`) | — | not re-measured |
| LLM response time | **not applicable — there is no LLM** | — | audit |
| Backend working set | 628 MB before → 1,391 MB after the analyses; GPU 2,209 MiB | 1 | probe + `nvidia-smi` |

Not measured: per-stage GPU timings inside one analysis (the service has no stage instrumentation, and a second process would not fit in 8 GB RAM alongside the backend), and the cost of a fully cold OS cache.

## 3. Where the time goes (analysis path)
Per analysis, each model runs 6 forward passes (whole photograph and two centre crops, each with its mirror image), plus CLIP for the plant gate, the safety gates and the evidence retrieval. Warm total ≈ 290 ms of which the evidence retrieval **was** ≈ 190 ms of CPU embedding before this pass. With attention maps +285 ms. The cold start (≈ 15 s) is model loading and CUDA initialisation, and it **depends on memory pressure**: earlier investigations (`V7_FINAL_COMPLETION_REPORT.md` § 10) found 13 s → 44 s → 452 s as free RAM fell, on a machine with a 5400 rpm page file.

## 4. What was optimised, and the honest size of the effect
* **Implemented**: batched + cached knowledge-base evidence retrieval (`analysis_service.py`, `text_embedder.py`). Controlled component measurement: 188 → 89 ms cold class, ~0 ms repeat. Outputs identical.
* **End-to-end before → after** (warm, no maps, server-side): median 573 ms (n = 10) → 287 ms (n = 20). **This is larger than the component measurement explains (≤ ≈ 190 ms) and is confounded**: the "before" runs were on a backend that had been up for a long time on a machine with almost no free RAM; the "after" runs were on a freshly restarted backend. Treat ≈ 100–190 ms as attributable to the change, and the rest as unexplained variance. A clean A/B was not run.
* **Not changed**: models, number of views, thresholds, precision (fp16 is slower on this GPU: `PROJECT_STATUS.md` § 1).

## 5. Reliability behaviour (verified)
| Behaviour | Status |
|---|---|
| Invalid file type / over 8 MB | rejected in the browser with a message (test `upload`, browser sweep) and by the backend (HTTP 400 / 413 tests) |
| Non-image or corrupt image | backend validation error, shown as "Image could not be read" |
| Backend down | "Backend unavailable" banner with retry (tests); assistant returns the question to the input box so a retry never duplicates it |
| Duplicate submission | the Detect submit is ignored while an analysis is running (`busy` guard) and the button is disabled; the assistant ignores a second send while busy |
| Stale result | the analysis page reads router state first, then the last stored analysis; a new analysis overwrites both |
| GPU out of memory | HTTP 503 `gpu_memory_exhausted` handler (existing, tested) |
| Progress feedback | real elapsed seconds only; no fake percentages or ticks (changed in this pass) |
| Model-loading error / timeout | existing handlers return an error envelope; **no client-side timeout** exists, so a stalled cold load (observed once at 304 s) shows "Analysing… N s elapsed" until it returns — a known limitation |

## 6. Recommendations (not implemented)
1. Warm up before a demonstration (run one analysis and one assistant question) and close other programs; this is in `V7_FINAL_DEMO_SCRIPT.md`.
2. A warm-up call at backend start would hide the 15 s cold start but would hold ≈ 1.4 GB at idle; with 0.25–0.5 GB free RAM this trade-off is yours to make.
3. Add stage timings to the analysis response if a finer breakdown is needed.
