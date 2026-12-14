"""
assistant_service.py
--------------------
The Plantify assistant's ROUTER. It sits in front of the existing, tested disease-knowledge assistant (ChatbotService, untouched) and decides which source a question belongs to:

  personal data ...... "my profile", "how many plants have I analysed", "generate a report", "which crops should I monitor" -> PersonalTools (the signed-in user's own rows only)
  disease knowledge .. a named crop / disease, or a question about the current diagnosis -> ChatbotService (36-document knowledge base, verbatim + cited, no dosages)
  plant care ......... watering, fertilisers, soil, IPM, pesticide safety, pruning, seasons ... -> CareKnowledge (general guidance, labelled as such, cited pages)
  conversation ....... greetings, "what can you do", date / time, simple arithmetic -> answered locally
  general ............ anything else: answered by an optional external language model ONLY if the operator configured one (off by default); otherwise an honest statement that this
                       installation cannot answer general-knowledge questions, with what it CAN do. It never answers a non-plant question with plant-disease text.

This router itself contains no language model: its answers are database values or stored text. An OPTIONAL AI layer (llm_assistant.py, off unless the operator configures a provider,
signed-in users only) may rewrite them conversationally afterwards, always labelled, with the verified text returned next to it. Every reply says where it came from (`evidence`), so verified
knowledge-base text, general guidance, the user's own data and any external-model text are never mixed up.  Personal intents need a signed-in user; for an anonymous caller they get
a sign-in prompt, never data.
"""

import ast
import json
import operator
import os
import re
import time
import urllib.request
from datetime import datetime

from backend.services.chatbot_service import COVERAGE_PATTERN, DOSAGE_STRONG, PHOTO_PATTERN, UNSUPPORTED_TOPICS
from backend.services.knowledge_base import LABEL_TO_DOC

DOC_TO_LABEL = {v: k for k, v in LABEL_TO_DOC.items()}
DAY = 86400

EVIDENCE = {
    "user_data": ("Your Plantify records", "Taken from your own saved profile and detections. Nothing is estimated."),
    "knowledge_base_checked": ("Knowledge base — cross-checked", "Text of the Plantify knowledge base; the cited external page(s) were read and compared with it. Not reviewed by an agronomist."),
    "knowledge_base": ("Knowledge base — not independently verified", "Project-authored knowledge-base text. No external page has been checked against this passage; not reviewed by an agronomist."),
    "care_guidance": ("General guidance", "General plant-care guidance written for Plantify from the pages listed; it is not specific to your crop, soil or country and is not verified for your situation."),
    "general_ai": ("General answer from an AI model", "Written by an external language model, not by Plantify's knowledge base. It is not verified; double-check anything important."),
    "ai_sources": ("AI answer based on cited sources", "Written by an external language model from the retrieved knowledge-base text shown below it. The wording is the model's and is not verified; the retrieved text is."),
    "ai_records": ("AI answer using your records", "Written by an external language model. Statements about your own detections come from your saved records (the figures were checked against them); anything else is general knowledge and is not verified."),
    "assistant": ("Plantify assistant", "A statement about what the assistant can do."),
    "none": ("No supported answer", "Nothing in the knowledge base or your records supports an answer, so none is given."),
}

# ----------------------------------------------------------------------------------------------------------------- personal-intent patterns
DATA_NOUNS = r"(?:profile|account|detections?|analys[ie]s|history|results?|reports?|scans?|photos?|photographs?|diagnos[ei]s|records?|settings|preferences|username|email|details|information|info|activity|conversations?|uploads?)"
PERSONAL_CUE = re.compile(
    rf"\bmy\b[^.?!]{{0,40}}\b{DATA_NOUNS}\b|\bmy (?:preferred |favou?rite |chosen )?crops\b|\bwho am i\b|\babout me\b|\bam i (?:signed|logged) in\b"
    r"|\bhow many\b[^.?!]{0,50}\b(?:have|did) i\b|\bthe most (?:detections?|analys[ei]s|scans?|results?)\b|\b(?:have|did) i (?:analy[sz]ed?|scanned?|checked|uploaded|detected|tested|photographed)\b"
    r"|\bi(?:'ve| have) (?:analy[sz]ed|scanned|checked|uploaded|detected|tested|photographed)\b"
    r"|\b(?:which|what) (?:plants?|crops?|leaves)\b[^.?!]{0,30}\b(?:should i|do i need to|ought i to) (?:monitor|watch|check|worry)\b"
    r"|\b(?:monitor|watch)\b[^.?!]{0,30}\b(?:more carefully|closely)\b[^.?!]{0,20}\bfor me\b|\b(?:what|which) (?:improvements?|changes) should i (?:make|do)\b"
    r"|\bbased on my\b|\bfrom my (?:history|detections?|results?|photos?)\b|\bpersonali[sz]ed\b|\bfor me\b[^.?!]{0,30}\b(?:report|summary)\b")
OTHER_USER = re.compile(r"\b(?:someone else|somebody else|another (?:user|person|account)|other users?|everyone|all users|other people|his|her|their|admin|user id|someone'?s)\b[^.?!]{0,40}\b" + DATA_NOUNS + r"\b"
                        r"|\b(?!my\b|the\b|plant\b|leaf\b|crop\b)[a-z]{2,20}'s\s+(?:\w+\s+){0,2}(?:profile|account|detections?|history|reports?|analys[ei]s|records?|email|results)\b"      # "Bob's detection history"
                        r"|\b(?:user|account) (?:id )?[0-9a-f]{8,}\b|\b" + DATA_NOUNS + r"\b[^.?!]{0,30}\b(?:of|for) (?:another|other|someone else|a different)\b")
RANGES = [(re.compile(r"\btoday\b"), None, "today"), (re.compile(r"\b(?:this|past|last) week\b|\blast 7 days\b|\bpast 7 days\b"), 7, "in the last 7 days"),
          (re.compile(r"\b(?:this|past|last) month\b|\blast 30 days\b|\bpast 30 days\b"), 30, "in the last 30 days"),
          (re.compile(r"\blast (?:3|three) months\b|\bpast (?:3|three) months\b|\bthis quarter\b|\blast 90 days\b"), 90, "in the last 90 days"),
          (re.compile(r"\b(?:this|past|last) year\b|\blast 12 months\b|\blast 365 days\b"), 365, "in the last 12 months")]

PLANT_WORDS = {"plant", "plants", "leaf", "leaves", "crop", "crops", "soil", "seed", "seeds", "seedling", "seedlings", "garden", "gardening", "farm", "farming", "farmer", "farmers", "fruit", "fruits",
               "vegetable", "vegetables", "tree", "trees", "flower", "flowers", "weed", "weeds", "pest", "pests", "insect", "insects", "fungus", "fungal", "fungi", "disease", "diseases",
               "harvest", "irrigation", "irrigate", "fertilizer", "fertiliser", "fertilizers", "fertilisers", "fertilize", "fertilise", "compost", "mulch", "mulching", "prune", "pruning",
               "watering", "orchard", "vineyard", "greenhouse", "blight", "mildew", "wilt", "wilting", "canker", "scab", "mite", "mites", "aphid", "aphids", "fungicide", "pesticide",
               "pesticides", "herbicide", "insecticide", "nutrient", "nutrients", "nitrogen", "manure", "sprout", "photosynthesis", "agriculture", "agricultural", "agronomy", "horticulture",
               "ipm", "transplant", "transplanting", "germination", "foliage", "cultivar", "cultivation", "yellowing", "chlorosis", "potting", "pot", "raised", "bed", "beds", "lawn", "grass", "shrub", "shrubs",
               "npk", "whitefly", "whiteflies", "thrips", "caterpillar", "caterpillars", "slug", "slugs", "snail", "snails", "nematode", "nematodes", "rose", "roses", "basil", "herb", "herbs", "lettuce",
               "cabbage", "carrot", "carrots", "onion", "onions", "cucumber", "cucumbers", "eggplant", "bean", "beans", "peas", "spinach", "mango", "banana", "rice", "wheat", "sunflower",
               "houseplant", "houseplants", "cactus", "succulent", "succulents", "orchid", "orchids", "sowing", "sow", "planting", "pollination", "pollinator", "pollinators", "topsoil", "perennial", "perennials"}
PLANT_PHRASES = re.compile(r"\bwater(?:ing|ed)?\s+(?:my|the|your|our|plants?|it|them|at|in|on|before|after|daily|often|every|once|twice|too)\b|\b(?:how (?:often|much)|when|should i|do i need to|can i)\s+(?:to\s+)?water\b"
                           r"|\bplant(?:ing)? (?:time|season|date|dates)\b|\bwhen (?:to|should i|do i) (?:plant|sow)\b")
FOLLOW_UP_CUE = re.compile(r"\b(it|its|this|that|they|them|those|these|there|same|also|else|more)\b|^(and|also|what about|how about|what|why|how|can|could|does|do|is|are|should|will)\b")
GREETING = re.compile(r"^(hi|hello|hey|hiya|howdy|namaste|good (morning|afternoon|evening)|greetings)\b[\s!.,]*(there|plantify|assistant)?[\s!.]*$")
THANKS = re.compile(r"^(thanks|thank you|thank u|thx|cheers|much appreciated|great,? thanks|ok,? thanks)\b")
BYE = re.compile(r"^(bye|goodbye|see you|good night|cya)\b")
ABOUT_ME = re.compile(r"^(who are you|what are you|what is plantify|what's plantify|what can you do|what can you help( me)? with|how can you help( me)?|what do you do|help|help me|what are you able to do|what questions can i ask)\b[\s?!.]*$")
DATE_Q = re.compile(r"\bwhat(?:'s| is) (?:today'?s |the )?(?:date|day|time)\b|\bwhat day is (?:it|today)\b|\btoday'?s date\b|\bcurrent (?:date|time)\b")
MATH_Q = re.compile(r"^(?:what(?:'s| is)|calculate|compute|solve)?\s*([0-9.+\-*/x×÷()%\s^]+?)\s*[=?]?\s*$")
CHEM_Q = re.compile(r"\b(fertili[sz]er|pesticide|fungicide|herbicide|insecticide|miticide|spray|chemical|dose|dosage|npk)\b")
DEFINE_MY = re.compile(r"\bmy\b")

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


def _calc(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported")
    return ev(ast.parse(expr, mode="eval"))


class GeneralModel:
    """OPTIONAL external language model for questions the knowledge sources cannot answer. OFF unless PLANTIFY_GENERAL_LLM_KEY is set by whoever runs the server.
    Privacy: only the text of the single question is sent (no profile, no detection history, no conversation, no photographs), and the reply is labelled as an external model's."""

    def __init__(self, key, model="claude-sonnet-5-5", url="https://api.anthropic.com/v1/messages", post=None, timeout=25):
        self.key, self.model, self.url, self.timeout, self._post = key, model, url, timeout, post or self._http

    @classmethod
    def from_env(cls):
        key = os.environ.get("PLANTIFY_GENERAL_LLM_KEY", "").strip()
        if not key:
            return None
        return cls(key, os.environ.get("PLANTIFY_GENERAL_LLM_MODEL", "claude-sonnet-5-5"), os.environ.get("PLANTIFY_GENERAL_LLM_URL", "https://api.anthropic.com/v1/messages"))

    def _http(self, url, headers, body, timeout):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 - the URL is operator configuration, https only (checked in ask)
            return json.loads(r.read().decode())

    def ask(self, question, plant=False):
        if not self.url.startswith("https://"):
            raise ValueError("the general-model URL must be https")
        system = ("You are the general-knowledge fallback of Plantify, a plant-health app. Answer briefly and plainly. If you are not sure, say so. Never give pesticide, fungicide or fertiliser "
                  "doses, mixing rates or product recommendations; say that product choice must follow the label, local regulations and a local extension service. "
                  + ("The question is about plants: give general guidance only and recommend a local extension service for anything specific." if plant else ""))
        out = self._post(self.url, {"content-type": "application/json", "x-api-key": self.key, "anthropic-version": "2023-06-01"},
                         {"model": self.model, "max_tokens": 500, "system": system, "messages": [{"role": "user", "content": question[:500]}]}, self.timeout)
        text = "".join(b.get("text", "") for b in (out.get("content") or []) if b.get("type") == "text").strip()
        if not text:
            raise ValueError("empty reply")
        return text


class AssistantService:
    def __init__(self, chatbot, care=None, general=None, kb=None, llm=None):
        """`general` is the older single-question model hook (kept); `llm` is the optional conversational layer (llm_assistant.LLMAssistant) that sits behind this router for signed-in users."""
        self.chatbot, self.care, self.general, self.kb, self.llm = chatbot, care, general, kb, llm
        self._names = None

    # ------------------------------------------------------------------ small helpers
    @staticmethod
    def _norm(q):
        return " ".join((q or "").lower().replace("’", "'").split())

    def _reply(self, question, answer, category, answer_type="fallback", evidence="none", grounded=False, **kw):
        label, meaning = EVIDENCE[evidence]
        r = {"question": question, "source_type": kw.pop("source_type", "assistant"), "grounded": grounded, "answer_type": answer_type, "answer": answer, "sources": [], "scope": {}, "notes": [],
             "category": category, "evidence": {"level": evidence, "label": label, "meaning": meaning}, "actions": [], "follow_ups": [], "understanding": {"method": "router", "intent": category, "confidence": None}}
        r.update(kw)
        return r

    def suggestions(self):
        base = self.chatbot.suggestions() if hasattr(self.chatbot, "suggestions") else {"crops": [], "example_questions": []}
        base = dict(base)
        base["groups"] = [
            {"title": "Plant diseases", "questions": ["What are the symptoms of tomato late blight?", "How can I prevent powdery mildew on cherry?", "Can grape black rot spread to other plants?"]},
            {"title": "Plant care", "questions": ["How often should I water my vegetable garden?", "How do I read a fertilizer label?", "What is integrated pest management?"]},
            {"title": "My Plantify data (sign in)", "questions": ["How many plants have I analysed?", "What was my latest detection?", "Which crops should I monitor more carefully?", "Generate a report of my plant analysis"]},
        ]
        return base

    # ------------------------------------------------------------------ classification
    def is_personal(self, q):
        return bool(PERSONAL_CUE.search(q)) and not PHOTO_PATTERN.search(q)        # "why was my photo rejected?" asks about the photo guidance, not about the user's records

    def _names_entity(self, q):
        """True when the question itself names a crop or a documented disease (then it is a fresh question, not a follow-up to the previous turn)."""
        if self._names is None:
            phrases = set()
            for ps in (getattr(self.chatbot, "_doc_phrases", None) or {}).values():
                phrases |= set(ps)
            self._names = {n for n in (set(getattr(self.chatbot, "_crop_names", None) or ()) | phrases) if len(n) > 3}
        return any(re.search(rf"\b{re.escape(n)}", q) for n in self._names)

    def _plant_related(self, q):
        toks = set(re.findall(r"[a-z]+", q))
        if toks & PLANT_WORDS or PLANT_PHRASES.search(q):
            return True
        if self._names_entity(q):
            return True
        intents = getattr(self.chatbot, "_detect_intents", None)
        if intents and re.search(r"\b(it|this|that|they|them)\b", q) and set(intents(q)) & {"Prevention", "Treatment", "Symptoms", "Can It Spread", "Immediate Action", "Warning Signs"}:
            return True            # "How can I prevent it?" with no antecedent: the disease assistant explains what it needs, instead of a general-knowledge refusal
        return bool(COVERAGE_PATTERN.search(q) or PHOTO_PATTERN.search(q))

    @staticmethod
    def _prior(history):
        """What the previous assistant turn was about (read from what was stored with it), or {}."""
        for m in reversed(history or []):
            if m.get("sender") == "assistant":
                meta = m.get("meta") or {}
                return {"subject": meta.get("subject"), "category": meta.get("category"), "evidence_ids": {s.get("evidence_id") for s in (m.get("sources") or []) if s.get("evidence_id")}}
        return {}

    @staticmethod
    def _asked_before(q, history):
        """True when this exact question (ignoring case / spacing) was asked earlier in the same conversation (`history` holds the turns stored before this one)."""
        return any(m.get("sender") == "user" and AssistantService._norm(m.get("text")) == q for m in history or [])

    # ------------------------------------------------------------------ public entry point
    def answer(self, question, context_label=None, tools=None, uid=None, history=None):
        """The router's own answer first (knowledge base / care guides / the user's rows / local abilities), then - only for a signed-in user and only when the operator connected a
        language model - the optional AI layer may turn it into a conversational answer. If that layer is off, unreachable or its text fails a safeguard, this router's answer is what is returned."""
        base = self._answer_builtin(question, context_label, tools, uid, history)
        if self.llm is None:
            return base
        if uid is None:
            if base.get("category") == "general" and not base.get("grounded"):
                base["answer"] = ("That is a general question. Sign in to use the AI-assisted answers; without an account I can only answer questions about plant diseases and plant care "
                                  "from the Plantify knowledge base:")
                base["actions"] = [{"label": "Sign in", "to": "/login"}, {"label": "Create an account", "to": "/register"}]
                base["ai_status"] = {"state": "needs_sign_in", "message": "AI-assisted answers need a signed-in account."}
            return base
        try:
            return self.llm.enhance(self, question, self._norm(question), base, tools, uid, history, context_label)
        except Exception:  # noqa: BLE001 - the AI layer can never take the built-in answer away
            import logging
            logging.getLogger("plantify.llm").exception("AI layer failed; returning the built-in answer")
            base["ai_status"] = {"state": "unavailable", "reason": "internal error", "message": "The AI assistant could not be used for this answer. The built-in answer is shown instead."}
            return base

    def _answer_builtin(self, question, context_label=None, tools=None, uid=None, history=None):
        q = self._norm(question)
        prior = self._prior(history)

        if OTHER_USER.search(q):
            return self._reply(question, "I can only show data from your own Plantify account. I cannot look up, list or compare another person's profile or detections.", "personal",
                               "fallback", "none", notes=["Access to other users' data is not available to anyone through the assistant."])
        if self.is_personal(q):
            if tools is None or uid is None:
                r = self._reply(question, "Your profile and detection history are private to your account, so I can only answer questions about them when you are signed in.", "personal", "needs_sign_in", "none")
                r["actions"] = [{"label": "Sign in", "to": "/login"}, {"label": "Create an account", "to": "/register"}]
                return r
            return self._personal(question, q, tools, uid, history)

        small = self._conversation(question, q)
        if small:
            return small

        follow = bool(prior.get("category") in ("disease", "care") and FOLLOW_UP_CUE.search(q) and len(q.split()) <= 8 and not self._names_entity(q))
        if not (self._plant_related(q) or context_label or follow):
            return self._general(question, q, plant=False)
        reply = self._plant(question, q, context_label, prior, follow, history, tools, uid)
        return reply

    # ------------------------------------------------------------------ conversation / local abilities
    def _conversation(self, question, q):
        caps = ("I can help with four things:\n- **Plant diseases** — symptoms, causes, spread, prevention and management for the 36 crop/condition classes Plantify covers, with cited sources.\n"
                "- **Plant care** — watering, fertilisers and nutrients, soil health, pruning, mulching, seasonal care, integrated and organic pest management, and pesticide safety.\n"
                "- **Your own Plantify data (when you are signed in)** — your profile, how many plants you have analysed, your latest and previous detections, summaries, comparisons, reports and "
                "monitoring suggestions drawn from your saved history.\n- **Everyday questions** — the date, simple arithmetic" + (", and general questions through the connected AI model (when you are signed in)." if (self.general or self.llm) else ".") +
                "\nI never give chemical dosages.")
        if GREETING.match(q):
            return self._reply(question, "Hello! I am the Plantify assistant.\n" + caps, "conversation", "assistant_info", "assistant")
        if THANKS.match(q):
            return self._reply(question, "You are welcome. Ask me anything else about your plants or your Plantify results.", "conversation", "assistant_info", "assistant")
        if BYE.match(q):
            return self._reply(question, "Goodbye! Your conversation stays saved in your account if you are signed in.", "conversation", "assistant_info", "assistant")
        if ABOUT_ME.match(q) and not re.search(r"\b(detect|cover|crops?|diseases?|supported|know)\b", q):
            return self._reply(question, caps, "conversation", "assistant_info", "assistant")
        if DATE_Q.search(q):
            now = datetime.now()
            return self._reply(question, f"It is {now.strftime('%A, %d %B %Y, %H:%M')} on the computer running Plantify.", "conversation", "assistant_info", "assistant")
        m = MATH_Q.match(q.replace(",", ""))
        if m and re.search(r"[0-9]\s*[+\-*/x×÷^%]\s*[0-9(]", m.group(1)):
            try:
                expr = m.group(1).replace("x", "*").replace("×", "*").replace("÷", "/").replace("^", "**")
                v = _calc(expr)
                return self._reply(question, f"{m.group(1).strip()} = **{round(v, 10):g}**", "conversation", "assistant_info", "assistant")
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
                return None
        return None

    def _general(self, question, q, plant):
        if self.general is not None:
            try:
                text = self.general.ask(question, plant=plant)
                return self._reply(question, text, "general", "general_ai", "general_ai", source_type="external_model", notes=["Written by an external AI model, not by Plantify's knowledge base or your records."])
            except Exception:  # noqa: BLE001 - an unreachable model must degrade to the honest message, never to a plant answer
                pass
        r = self._reply(question, ("That is not a question about plants or your Plantify data, and this installation has no general-purpose language model connected, so I cannot answer it reliably "
                                   "and I will not guess. I can help with plant diseases, plant care, and your own Plantify records:"), "general", "fallback", "none")
        r["notes"].append("fallback: general-knowledge question outside the plant knowledge and your records")
        r["suggestions"] = self.suggestions()
        return r

    # ------------------------------------------------------------------ plant questions
    def _subject_of(self, reply):
        docs = (reply.get("scope") or {}).get("documents") or []
        if len(docs) == 1 and docs[0] in DOC_TO_LABEL:
            raw = DOC_TO_LABEL[docs[0]]
            d = self.kb.docs.get(docs[0]) if self.kb else None
            return {"kind": "disease", "raw_label": raw, "crop": (d or {}).get("plant"), "name": (d or {}).get("title")}
        return None

    def _plant(self, question, q, context_label, prior, follow, history, tools, uid):
        unsupported = any(p.search(q) for _, p, _ in UNSUPPORTED_TOPICS)
        owned = bool(PHOTO_PATTERN.search(q) or COVERAGE_PATTERN.search(q))
        detects = getattr(self.chatbot, "detects_disease", None)
        disease_named = bool(detects(question)) if detects else False
        care_hits = self.care.match(q) if (self.care and not unsupported and not owned) else []
        if context_label or ((prior.get("subject") or {}).get("kind") == "disease" and follow):
            care_hits = [h for h in care_hits if h[0] >= 3]       # a diagnosis is in context: only an unmistakable care topic (alias phrase) takes the question away from it
        prior_care = (prior.get("subject") or {}).get("doc_id") if (prior.get("subject") or {}).get("kind") == "care" else None
        if not care_hits and follow and prior_care and self.care and prior_care in self.care.docs and not disease_named:
            care_hits = [(1.0, self.care.docs[prior_care])]
        if care_hits and not disease_named:
            r = self._care(question, q, care_hits, prior, history, tools, uid)
            if r:
                return r
        ctx = context_label
        used_prior = False
        if not ctx and follow and (prior.get("subject") or {}).get("kind") == "disease" and not disease_named:
            ctx, used_prior = prior["subject"]["raw_label"], True
        reply = self.chatbot.answer(question, context_label=ctx)
        if not reply.get("grounded") and care_hits and not unsupported and not disease_named:         # the disease knowledge base had nothing: a care guide may
            r = self._care(question, q, care_hits, prior, history, tools, uid)
            if r:
                return r
        reply.setdefault("category", "disease" if reply.get("grounded") else "plant")
        if reply.get("grounded"):
            reply["category"] = "disease" if reply.get("source_type") != "system_guidance" else "assistant"
            ext = any(s.get("externally_source_backed") for s in reply.get("sources") or [])
            lvl = "knowledge_base_checked" if ext else "knowledge_base"
            reply["evidence"] = {"level": lvl, "label": EVIDENCE[lvl][0], "meaning": EVIDENCE[lvl][1]}
            sub = self._subject_of(reply)
            if sub:
                reply["subject"] = sub
            if used_prior and sub:
                reply["notes"].append(f"Answered for {sub['name']} from your previous question.")
            if self._asked_before(q, history) and prior.get("evidence_ids") and {s.get("evidence_id") for s in reply.get("sources") or []} <= prior["evidence_ids"]:
                reply["answer"] = ("I answered this earlier in this conversation (see above), and the knowledge base has nothing new to add to it. You could ask about a different aspect instead:")
                reply["sources"] = []
                reply["conflicts"] = []
        else:
            lvl = "none"
            reply["evidence"] = {"level": lvl, "label": EVIDENCE[lvl][0], "meaning": EVIDENCE[lvl][1]}
            refusal_kind = bool((reply.get("understanding") or {}).get("unsupported_topic") or (reply.get("understanding") or {}).get("out_of_scope_disease"))
            if self.general is not None and not refusal_kind and not DOSAGE_STRONG.search(q):
                try:
                    text = self.general.ask(question, plant=True)
                    return self._reply(question, text, "plant", "general_ai", "general_ai", source_type="external_model",
                                       notes=["Not found in the Plantify knowledge base. Written by an external AI model: general guidance only, not verified."])
                except Exception:  # noqa: BLE001
                    pass
            if not refusal_kind and not (self.care and care_hits):
                reply["suggestions"] = self.suggestions()
        return reply

    def _care(self, question, q, hits, prior, history, tools, uid):
        score, doc = hits[0]
        sections = self.care.pick_sections(q)
        text = self.care.render(doc, sections)
        r = self._reply(question, text, "care", "care_guidance", "care_guidance", grounded=True, source_type="care_guidance")
        r["sources"] = self.care.source_entries(doc, sections)
        r["subject"] = {"kind": "care", "doc_id": doc["id"], "name": doc["title"]}
        r["scope"] = {"reason": "care guide", "documents": [doc["id"]], "intent_section": sections[0]}
        r["understanding"] = {"method": "care-guide keywords", "intent": sections[0], "confidence": None}
        r["notes"].append("General guidance, not verified for your crop, soil or country. Check local conditions and your local extension service.")
        if CHEM_Q.search(q) and (DOSAGE_STRONG.search(q) or re.search(r"\bhow (much|many|often)\b", q)) and not re.search(r"\bwater\b", q):
            r["notes"].append("I cannot give dosages, application rates, mixing ratios or spray intervals: they depend on the product label, your crop, your country and local rules.")
        if doc["id"].startswith("pesticide") and tools is not None and uid is not None:
            try:
                country = tools.users.serialize(uid)["profile"].get("country")
            except Exception:  # noqa: BLE001
                country = None
            r["notes"].append(f"Your profile lists {country} as your country. Products and rules differ by country: check with the plant-protection or agriculture authority there." if country else
                              "Add your country to your profile so I can remind you that products and rules are country-specific.")
        shown = set(sections) | {"Overview"}
        others = [s for s in ("Common mistakes", "Signs of a problem", "When to get local advice") if s not in shown and doc["sections"].get(s)]
        low = doc["title"].lower()
        fu = {"Common mistakes": f"What are common mistakes with {low}?", "Signs of a problem": f"What are the signs of a problem with {low}?", "When to get local advice": f"When should I ask for local advice about {low}?"}
        r["follow_ups"] = [{"question": fu[s], "section": s} for s in others[:2]] + [{"question": f"Tell me about {d['title'].lower()}", "section": "Overview"} for sc, d in hits[1:3] if sc >= 1 and d["id"] != doc["id"]][:1]
        if self._asked_before(q, history) and prior.get("evidence_ids") and {s["evidence_id"] for s in r["sources"]} <= prior["evidence_ids"]:
            r["answer"] = "I gave this guidance earlier in this conversation (see above). You could ask about a different aspect instead:"
            r["sources"] = []
        return r

    # ------------------------------------------------------------------ personal questions
    def _range(self, q):
        now = time.time()
        for rx, days, label in RANGES:
            if rx.search(q):
                if days is None:
                    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp(), label
                return now - days * DAY, label
        m = re.search(r"\blast (\d{1,3}) (day|week|month)s?\b", q)
        if m:
            n = int(m.group(1)) * {"day": 1, "week": 7, "month": 30}[m.group(2)]
            return now - n * DAY, f"in the last {m.group(1)} {m.group(2)}s"
        return None, ""

    def _personal(self, question, q, tools, uid, history):
        since, label = self._range(q)
        crop = next((c for c in tools.crops_in_history(uid) if re.search(rf"\b{re.escape(c.lower().split(' (')[0])}\b", q)), None)
        has = lambda p: bool(re.search(p, q))   # noqa: E731
        if has(r"\b(generate|create|make|write|prepare|produce|build)\b[^.?!]{0,40}\b(report|summary|overview)\b|\b(give me|show me|i need|i want|can i get|get me)\s+(?:a |an |the |my )?(?:full |detailed |short |quick |complete )?(report|summary|overview)\b|\b(report|summary|overview) (of|on|for|about)\b|\bsummari[sz]e\b"):
            short = has(r"\b(summary|overview|summari[sz]e)\b") and not has(r"\breport\b")
            out = tools.report(uid, since=since, label=label, crop=crop, full=not short)
        elif has(r"\bcompare\b|\bcomparison\b|\bversus\b|\bvs\b|\bchanged?\b.{0,20}\bsince\b|\bbetter or worse\b"):
            single = has(r"\b(latest|last|most recent|newest)\b") and has(r"\b(previous|earlier|before|prior)\b") and not has(r"\bdetections\b|\bresults\b|\banalyses\b")
            out = tools.compare_latest(uid) if single else tools.compare_windows(uid, 30)
        elif has(r"\b(monitor|watch|keep an eye|at risk|attention|worry|worried)\b") and has(r"\b(plants?|crops?|which|what)\b"):
            out = tools.monitor(uid)
        elif has(r"\b(improve|improvements?|suggestions?|recommend\w*|advice|what should i (do|change)|next steps?|follow[- ]?up|preventive|prevention|care plan)\b"):
            out = tools.improve(uid)
        elif has(r"\bwhich (crop|plant)s?\b[^.?!]{0,40}\b(most|top|highest|frequent\w*|common\w*|often)\b|\bmost (analy[sz]ed|detected|common|frequent|scanned)\b[^.?!]{0,20}\b(crops?|plants?)\b|\btop crops?\b"):
            out = tools.top_crop(uid, since=since, label=label)
        elif has(r"\b(what|which)\b[^.?!]{0,30}\bdiseases?\b|\bdiseases?\b[^.?!]{0,30}\b(detected|found|named|in my)\b|\bconditions?\b[^.?!]{0,20}\b(detected|found)\b"):
            out = tools.diseases(uid, since=since, label=label)
        elif has(r"\b(latest|last|most recent|newest|recent)\b[^.?!]{0,25}\b(detection|analysis|analyses|result|scan|photo|photograph|diagnosis|report)\b") and not has(r"\b(detections|results|reports|analyses)\b"):
            out = tools.latest(uid)
        elif has(r"\b(show|list|see|open|view|display|give me|previous|past|earlier|recent|all)\b[^.?!]{0,30}\b(detections?|reports?|results?|analys[ei]s|history|scans?)\b"):
            out = tools.listing(uid, since=since, label=label)
        elif has(r"\bhow (many|much|often)\b|\bnumber of\b|\btotal\b|\bcount\b|\bhave i (analy|scan|check|upload|detect|test|photograph)|\bi(?:'ve| have) (analy|scan|check|upload|detect|test|photograph)"):
            out = tools.count(uid, since=since, label=label)
        elif has(r"\b(settings?|preferences?|retain|keep my (photo|image)|notifications?|theme|dark mode)\b"):
            out = tools.settings(uid)
        elif has(r"\bprofile\b|\baccount\b|\bwho am i\b|\babout me\b|\bmy (name|email|username|country|region|location|language|role|details|information|info|crops?)\b|\bsigned in\b|\blogged in\b"):
            out = tools.profile(uid)
        else:
            out = {"answer": ("I can answer questions about your own Plantify data. For example: your profile, how many plants you have analysed, your latest detection, the diseases in your history, "
                              "which crop has the most detections, a summary or report of your history, a comparison of recent and earlier detections, and which plants to monitor."),
                   "actions": [{"label": "Open my history", "to": "/history"}, {"label": "Open my analytics", "to": "/analytics"}], "data": None, "document": None, "notes": []}
        r = self._reply(question, out["answer"], "personal", "user_data", "user_data", grounded=True, source_type="user_data")
        r["actions"], r["notes"] = out["actions"], out["notes"]
        if out.get("document"):
            r["document"] = out["document"]
        r["data_source"] = "Your saved Plantify records (profile and detection history)"
        r["data"] = out.get("data")
        r["follow_ups"] = [{"question": s, "section": "personal"} for s in ("What was my latest detection?", "Give me a summary of my detection history", "Which plants should I monitor more carefully?")
                           if self._norm(s) != q][:2]
        return r


def assistant_for(svc):
    """The assistant router for an application's service dict. Normally the one built at start-up; a minimal test application that only holds a (fake) chatbot gets a router over that chatbot,
    so every question still reaches it."""
    a = svc.get("assistant")
    if a is not None:
        return a
    return AssistantService(svc["chatbot"], svc.get("care"), svc.get("general_model"), svc.get("kb"), svc.get("llm_assistant"))


def tools_for(svc, auth):
    """PersonalTools over the account services, or None when the application has no account system."""
    if auth is None:
        return None
    from backend.services.assistant_tools import PersonalTools
    return PersonalTools(auth, svc.get("kb"), svc.get("guidance"))
