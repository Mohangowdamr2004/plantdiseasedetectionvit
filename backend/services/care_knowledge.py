"""
care_knowledge.py
-----------------
General plant-care guidance (watering, fertilisers, soil, IPM, pesticide safety, pruning, seasons ...) for the assistant: backend/care_knowledge/care_guides.md.

This is a SECOND, separate knowledge source. The disease knowledge base (legacy_flask_app/knowledge_base, 36 documents) is untouched and still answers every question about a
named disease. Care guides are labelled "general guidance" in every answer (never "verified"), carry no chemical dosage, and list the external pages they were written from.
A page is offered as a link only if the project's live check (scripts/check_care_sources.py -> _source_check.json) saw it answer (HTTP 2xx) or refuse automated clients (403).

Retrieval is lexical and deterministic: a guide matches through its alias phrases (strong) and its keywords (weak); the section returned follows the wording of the question.
Nothing is generated: every sentence of an answer is text of the guide.
"""

import json
import re
from pathlib import Path

from backend.services.disease_links import safe_external_url

GUIDE_DOCUMENT = "backend/care_knowledge/care_guides.md"
SECTIONS = ("Overview", "Practical steps", "Common mistakes", "Signs of a problem", "When to get local advice")
SECTION_INTENTS = [
    ("Common mistakes", re.compile(r"\b(mistakes?|wrong|avoid|bad idea|shouldn'?t|should not|don'?t)\b")),
    ("When to get local advice", re.compile(r"\b(when (should|do|to) (i |we )?(call|ask|consult|get|see|contact)|expert|specialist|advisor|adviser|extension)\b")),
    ("Signs of a problem", re.compile(r"\b(signs?|symptoms?|how (do|can) i (know|tell)|tell if|too much|too little|why (is|are|do|does))\b")),
]
_INFL = ("ing", "ed", "es", "s")


def _stem(w):
    for suf in _INFL:
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _toks(text):
    return {_stem(t) for t in re.findall(r"[a-z]+", text.lower()) if len(t) > 2}


def parse_docs(path):
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    docs = []
    for block in re.split(r"(?m)^# ", text)[1:]:
        title, _, rest = block.partition("\n")
        aliases, keywords, sections, cur, buf = [], [], {}, None, []
        for line in rest.splitlines():
            if line.startswith("## "):
                if cur:
                    sections[cur] = "\n".join(buf).strip()
                cur, buf = line[3:].strip(), []
            elif cur is None:
                if line.lower().startswith("aliases:"):
                    aliases = [a.strip().lower() for a in line.split(":", 1)[1].split(",") if a.strip()]
                elif line.lower().startswith("keywords:"):
                    keywords = [a.strip().lower() for a in line.split(":", 1)[1].split(",") if a.strip()]
            else:
                buf.append(line)
        if cur:
            sections[cur] = "\n".join(buf).strip()
        sources = []
        for ln in sections.pop("Sources", "").splitlines():
            parts = [p.strip() for p in ln.lstrip("- ").split("|")]
            if len(parts) >= 3:
                sources.append({"publisher": parts[0], "title": parts[1], "url": parts[2], "supports": parts[3] if len(parts) > 3 else ""})
        doc_id = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        docs.append({"id": doc_id, "title": title.strip(), "aliases": aliases, "keywords": keywords, "sections": sections, "sources": sources})
    return docs


class CareKnowledge:
    def __init__(self, path=None, check_file=None):
        base = Path(__file__).resolve().parents[1] / "care_knowledge"
        self.path = Path(path or base / "care_guides.md")
        self.docs = {d["id"]: d for d in parse_docs(self.path)} if self.path.is_file() else {}
        try:
            self.checks = json.load(open(check_file or base / "_source_check.json", encoding="utf-8"))
        except (OSError, ValueError):
            self.checks = {}
        for d in self.docs.values():
            d["_kw"] = {_stem(k) for k in d["keywords"] if " " not in k}
            d["_kw_phr"] = [k for k in d["keywords"] if " " in k]
            d["_titletoks"] = _toks(d["title"])

    # ------------------------------------------------------------------ matching
    def match(self, question, limit=3):
        """-> [(score, doc)] best first; a guide scores 3 per alias phrase found, 2 for the title words found together, 1 per keyword found. Score 0 = no match."""
        q = " " + " ".join(re.findall(r"[a-z0-9']+", question.lower())) + " "
        qt = {_stem(t) for t in re.findall(r"[a-z]+", q) if len(t) > 2}
        out = []
        for d in self.docs.values():
            s = 0.0
            s += 3 * sum(1 for a in d["aliases"] if f" {a} " in q)
            s += 1 * len(d["_kw"] & qt) + sum(1 for k in d["_kw_phr"] if f" {k} " in q)
            if d["_titletoks"] and d["_titletoks"] <= qt:
                s += 2
            if s > 0:
                out.append((s, d))
        out.sort(key=lambda p: (-p[0], p[1]["id"]))
        return out[:limit]

    @staticmethod
    def pick_sections(question):
        q = question.lower()
        for name, rx in SECTION_INTENTS:
            if rx.search(q):
                return [name]
        return ["Practical steps"]

    # ------------------------------------------------------------------ answers
    def external_sources(self, doc):
        out = []
        for s in doc["sources"]:
            url = safe_external_url(s["url"])
            chk = self.checks.get(s["url"]) or {}
            st = chk.get("status")
            if url is None or not (isinstance(st, int) and (200 <= st < 300 or st == 403)):
                continue
            out.append({"publisher": s["publisher"], "title": s["title"], "url": url, "supports": s["supports"],
                        "verification": (f"page answered an automated check on {chk['date']}" if 200 <= st < 300 else
                                         f"site refuses automated checks (HTTP 403, {chk['date']}); expected to open in a browser")})
        return out

    def render(self, doc, sections):
        parts = [f"**{doc['title']}**", doc["sections"].get("Overview", "")]
        for name in sections:
            if name != "Overview" and doc["sections"].get(name):
                parts.append(f"**{name}**\n{doc['sections'][name]}")
        return "\n\n".join(p for p in parts if p)

    def source_entries(self, doc, sections):
        ext = self.external_sources(doc)
        names = ["Overview"] + [n for n in sections if n != "Overview"]
        return [{"document": GUIDE_DOCUMENT, "title": f"General care guide — {doc['title']}", "section": n, "score": None, "matched_by": "care-guide", "rank": i,
                 "evidence_id": f"care:{doc['id']}#{n}", "external_sources": ext, "externally_source_backed": bool(ext)} for i, n in enumerate(names, 1)]
