# Knowledge-base disagreements — second investigation (2026-11-16, final run)

**Scope.** The five claims where an earlier full-text read found a disagreement between the project-authored knowledge base (KB) and an external page
(`docs/RAG_EVALUATION.md` §8, `backend/kb_sources.json`). This pass looked for **additional** sources for each claim.

**Evidence level — read this first.** The new evidence below comes from **web-search result summaries** of the named pages, **not** from reading the full pages
(the earlier full-text pass remains the stronger evidence where it exists). No agronomist reviewed anything. **The KB text, the Qdrant `kb_text` collection and
`backend/kb_sources.json` were not modified** (hash-checked); no recommendation was added or changed. The table is therefore a map of *how strong each disagreement is*,
not a correction.

| # | KB claim | Earlier source | Additional sources found (summary level) | Assessment | Action |
|---|---|---|---|---|---|
| 1 | Potato early blight: rotate for "at least two years" | Univ. of Wisconsin: 3–4 years | NDSU Extension: ≥ 3 years (3–4-year rotation); Univ. of Maine Extension: 3 years; a Danish field study (J. Phytopathology) supports a **2-year minimum** to delay onset | KB figure is the research minimum; extension guidance is 3+ years. Two extension pages agree with Wisconsin. | **KB understates the common recommendation.** Keep the recorded note; an expert should decide whether to say "2–4 years". |
| 2 | Corn common rust favoured by 60–77 °F | Cornell: 60–70 °F | An agronomy article and a seed-company page: 61–77 °F; a Pacific pest database: 16–23 °C (≈ 61–73 °F); Headrick & Pataky 1986: fastest development at night temperatures of 16–24 °C | Sources differ only in the **upper bound** (70 vs 77 °F); the lower bound agrees. | **Genuine source variation, not an error.** Keep. |
| 3 | Peach bacterial spot: preventive copper "can reduce severity" | UGA commentary: spray management "ineffective" | Penn State Extension: no completely successful spray programme; copper / oxytetracycline give *moderate* efficacy, protective only; Clemson: copper still the most effective treatment tested but causes phytotoxicity; UGA guide: reduced copper sensitivity in some orchards | The KB wording ("can reduce") is **consistent** with Penn State / Clemson; the UGA remark is a caution about efficacy and resistance. | **Not a contradiction; add-on caution** (moderate, preventive only, resistance, leaf injury). Recorded; KB unchanged. |
| 4 | Tomato target spot: rotate out of tomato 1–2 years | Pacific Pests fact sheet: 3 years | Pacific Pests (repeated by an encyclopedia page): 3 years; World Vegetable Center sheet: fungus remains viable up to 2 years; no source gave a rotation longer than 3 years | The **only** explicit rotation figure found is 3 years, from a lower-authority fact sheet; the viability figure (≤ 2 years) is consistent with KB's 1–2 years. | **Unresolved.** Keep the note; needs a university source. |
| 5 | Cherry powdery mildew overwinters "in infected buds"; *P. clandestina* | Utah State: chasmothecia; *P. cerasi* | WSU and a BC tree-fruit guide: chasmothecia are the principal inoculum and **no evidence of mycelium in dormant buds**; WSU renamed the pathogen *P. cerasi*; **Penn State and UC IPM still list buds** | **Sources genuinely conflict** on the bud claim; the name *P. cerasi* is the current one (older pages use *P. clandestina*). | **Real disagreement among authorities.** KB is supported by two sources and contradicted by two; keep, flagged. |

## What changed in the application
Nothing. The assistant already attaches the recorded source notes to the analysis response (`reference_sources.source_notes`). Items 1, 4 and 5 are the ones a reviewer
could still challenge; they are listed as open in `docs/RAG_EVALUATION.md` and `docs/KNOWN_ISSUES.md`.

## Sources consulted (search summaries)
NDSU Extension, "Early Blight in Potato" (PP1892); University of Maine Extension, Bulletin #5087; Headrick & Pataky (1986), *Plant Disease* 70:950; Mississippi State
research report rr22-9; Bayer crop-science article on corn rusts; Penn State Extension, "Stone fruit disease: bacterial spot"; UGA Bulletin 1171; Clemson extension
blog / USDA-NIFA project page; Pacific Pests fact sheet "Tomato target spot"; World Vegetable Center fact sheet; PNW Plant Disease Handbook and WSU (cherry powdery
mildew); BC Tree Fruit Production Guide; UC IPM cherry guidelines; Penn State "Powdery mildew of cherry and plum".
