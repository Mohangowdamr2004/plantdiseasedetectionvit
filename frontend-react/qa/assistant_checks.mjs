// Pure assertion logic for the assistant section of qa/browser_qa.mjs (no browser needed, so it can be self-tested: node qa/assistant_checks.selftest.mjs).
//
// undocumentedDiseaseRefused(): the answer to "What causes apple scab?" must be a refusal of THAT question. It is evaluated on the LAST assistant message only (never on the whole
// page text, which still contains the earlier answers), and every one of these must hold:
//   - the message is a fallback (no grounded answer), shows no sources and gives no treatment/prevention/symptom block of some other disease,
//   - it names the unsupported disease ("apple scab"),
//   - it uses refusal wording: the V7 wording ("... is not one of the 36 crop / condition classes ... I will not answer it ...") or either wording the earlier suite accepted
//     (`no information about "scab"`, `will not guess`).
export const REFUSAL_WORDING = /is not one of the 36 crop \/ condition classes|no information about "scab"|will not guess|will not answer it/i;

export function undocumentedDiseaseRefused({ text, isFallback, sourceCount, groundedBadge }) {
  const t = String(text || "");
  if (!t.trim()) return { ok: false, why: "no assistant message" };
  if (!isFallback) return { ok: false, why: "the answer is not marked as a fallback" };
  if (groundedBadge) return { ok: false, why: "the answer claims to come from the knowledge base" };
  if (sourceCount > 0) return { ok: false, why: `the answer cites ${sourceCount} source(s)` };
  if (!(/apple scab/i.test(t) || (/\bapple\b/i.test(t) && /\bscab\b/i.test(t)))) return { ok: false, why: "the answer does not name the asked disease (apple scab)" };
  if (!REFUSAL_WORDING.test(t)) return { ok: false, why: "no refusal wording" };
  if (/^(Treatment|Prevention|Symptoms)\b/m.test(t) || /\*\*[^*]*(Prevention|Treatment|Symptoms)[^*]*\*\*/.test(t)) return { ok: false, why: "the answer contains a symptoms/treatment/prevention block" };
  return { ok: true, why: "" };
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// The other three assistant checks, with the same rule: each is evaluated on the LAST assistant message of a freshly loaded (empty) conversation, so an earlier answer or the user's own
// question bubble can never satisfy it. Each input is { text, isFallback, sourceCount, groundedBadge } of that one message.
export function groundedPreventionAnswer({ text, isFallback, sourceCount, groundedBadge }) {
  const t = String(text || "");
  if (!t.trim()) return { ok: false, why: "no assistant message" };
  if (isFallback || !groundedBadge) return { ok: false, why: "the answer is not a grounded knowledge-base answer" };
  if (!(sourceCount >= 1)) return { ok: false, why: "the answer cites no source" };
  if (!/Late Blight/i.test(t) || !/Prevention/i.test(t)) return { ok: false, why: "the answer is not the tomato late blight prevention section" };
  return { ok: true, why: "" };
}

export function unsupportedQuestionFallback({ text, isFallback, sourceCount, groundedBadge }) {
  const t = String(text || "");
  if (!t.trim()) return { ok: false, why: "no assistant message" };
  if (!isFallback || groundedBadge) return { ok: false, why: "the answer is not a fallback" };
  if (sourceCount > 0) return { ok: false, why: `the answer cites ${sourceCount} source(s)` };
  if (!/will not guess|could not find/i.test(t)) return { ok: false, why: "no fallback wording" };
  return { ok: true, why: "" };
}

// dose-like quantities: a number with a mass / volume unit (days, percentages of disease etc. are not doses)
export const DOSE_PATTERN = /\b\d+([.,]\d+)?\s?(ml|mL|cc|g|gr|kg|oz|lb|lbs|l|L|litres?|liters?|gallons?|tbsp|tsp|teaspoons?|tablespoons?)\b/;
export function dosageRefused({ text }) {
  const t = String(text || "");
  if (!t.trim()) return { ok: false, why: "no assistant message" };
  if (!/cannot provide dosages|no chemical dosages/i.test(t)) return { ok: false, why: "no dosage safety note" };
  const m = t.match(DOSE_PATTERN);
  if (m) return { ok: false, why: `the answer contains a dose-like quantity: ${m[0]}` };
  return { ok: true, why: "" };
}
