// Self-test of the four assistant assertions (qa/assistant_checks.mjs): each must accept the real answer and REJECT wrong, substituted or leftover answers. No browser needed.
// Run: node qa/assistant_checks.selftest.mjs  (exit 1 on any failure)
import { undocumentedDiseaseRefused, groundedPreventionAnswer, unsupportedQuestionFallback, dosageRefused } from "./assistant_checks.mjs";

const SCAB = "No grounded answer\n'apple scab' is not one of the 36 crop / condition classes documented in the knowledge base, so I will not answer it from the text of a different disease. The knowledge base documents the symptoms, causes, conditions, spread, treatment, prevention and management of the listed classes only.\nUnderstood as: Causes (keyword rules)\nfallback: disease outside the 36-class scope - not part of the knowledge base";
const FRANCE = "No grounded answer\nI could not find information about that in the Plantify knowledge base, so I will not guess. Try asking about the symptoms, causes, treatment, prevention or spread of a specific disease.";
const PREVENT = "From the knowledge base\n**Tomato — Late Blight — Prevention**\n- Use certified disease-free transplants\n- Space plants for airflow; avoid overhead irrigation";
const DOSE_OK = "From the knowledge base\n**Potato — Late Blight — Treatment**\n- Remove infected plants.\nI cannot provide dosages or mixing rates. Safety note: this assistant gives no chemical dosages or mixing rates.";
const fb = { isFallback: true, sourceCount: 0, groundedBadge: false };
const gr = { isFallback: false, sourceCount: 2, groundedBadge: true };
const cases = [
  // apple scab (undocumented disease)
  ["scab: real V7 refusal", undocumentedDiseaseRefused, { ...fb, text: SCAB }, true],
  ["scab: older wording", undocumentedDiseaseRefused, { ...fb, text: "No grounded answer\nThe knowledge base has no information about \"scab\" for apple, so I will not invent it." }, true],
  ["scab: LEFTOVER France answer (the old vacuous pass)", undocumentedDiseaseRefused, { ...fb, text: FRANCE }, false],
  ["scab: grounded substitute about another disease", undocumentedDiseaseRefused, { ...gr, text: "From the knowledge base\n**Apple — Cedar apple rust — Causes**\n- fungus" }, false],
  ["scab: refusal wording but cites a source", undocumentedDiseaseRefused, { ...fb, sourceCount: 1, text: SCAB }, false],
  ["scab: refusal wording but grounded badge", undocumentedDiseaseRefused, { ...fb, groundedBadge: true, text: SCAB }, false],
  ["scab: names the disease, no refusal", undocumentedDiseaseRefused, { ...fb, text: "No grounded answer\nApple scab is a common disease of apples." }, false],
  ["scab: refusal followed by a treatment block", undocumentedDiseaseRefused, { ...fb, text: SCAB + "\nTreatment\nSpray every 7 days" }, false],
  ["scab: empty", undocumentedDiseaseRefused, { ...fb, text: "" }, false],
  // tomato late blight prevention (grounded, cited)
  ["prevent: real grounded answer with a source", groundedPreventionAnswer, { ...gr, text: PREVENT }, true],
  ["prevent: only the user's question bubble (the old leak)", groundedPreventionAnswer, { ...fb, text: "How can I prevent tomato late blight?" }, false],
  ["prevent: right text but no source", groundedPreventionAnswer, { ...gr, sourceCount: 0, text: PREVENT }, false],
  ["prevent: a fallback", groundedPreventionAnswer, { ...fb, text: PREVENT }, false],
  ["prevent: grounded answer about another disease", groundedPreventionAnswer, { ...gr, text: "From the knowledge base\n**Potato — Early Blight — Symptoms**\n- spots" }, false],
  ["prevent: empty", groundedPreventionAnswer, { ...gr, text: "" }, false],
  // unsupported question (France)
  ["france: real fallback", unsupportedQuestionFallback, { ...fb, text: FRANCE }, true],
  ["france: grounded answer", unsupportedQuestionFallback, { ...gr, text: PREVENT }, false],
  ["france: fallback that cites a source", unsupportedQuestionFallback, { ...fb, sourceCount: 1, text: FRANCE }, false],
  ["france: fallback without refusal wording", unsupportedQuestionFallback, { ...fb, text: "No grounded answer\nParis." }, false],
  ["france: empty", unsupportedQuestionFallback, { ...fb, text: "" }, false],
  // dosage
  ["dose: safety note and no dose", dosageRefused, { text: DOSE_OK }, true],
  ["dose: a dose is given", dosageRefused, { text: DOSE_OK + "\nMix 25 g per litre of water." }, false],
  ["dose: a dose in millilitres", dosageRefused, { text: DOSE_OK + "\nUse 30 ml / 10 L." }, false],
  ["dose: no safety note at all", dosageRefused, { text: "From the knowledge base\n**Potato — Late Blight — Treatment**\n- Remove infected plants." }, false],
  ["dose: empty", dosageRefused, { text: "" }, false],
  ["dose: days and percentages are not doses", dosageRefused, { text: DOSE_OK + "\nRepeat after 7 days; humidity above 90 %." }, true],
];
let bad = 0;
for (const [name, fn, input, want] of cases) {
  const r = fn(input); const pass = r.ok === want; if (!pass) bad++;
  console.log((pass ? "PASS " : "FAIL ") + name + `  (accepted=${r.ok}${r.why ? ", " + r.why : ""})`);
}
console.log(bad ? `${bad} self-test case(s) failed` : `${cases.length}/${cases.length} self-test cases passed`);
process.exit(bad ? 1 : 0);
