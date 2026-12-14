"""
chatbot_service.py
------------------
Source-grounded agricultural assistant over the project knowledge base. Retrieval only:
every sentence in an answer is verbatim knowledge-base text (with its file + section cited),
or an explicit fallback message. Nothing is generated, so nothing can be invented.

Safety rules enforced here (and tested):
  * NO chemical dosages / mixing rates / numeric application rates are ever produced.
    Questions asking for them get the grounded management text (if any) plus a refusal note.
  * Product names appear only when the knowledge-base text itself names them; the answer then
    carries a "follow the label / local extension" note.
  * If nothing relevant is found: answer_type = "fallback", grounded = false.

NOT implemented (documented in docs/KNOWN_ISSUES.md): the KCC-dataset / RNN-GRU chatbot. No verified
KCC data exists in this project, so no learned conversational model is claimed.
"""

import difflib
import json
import re
from pathlib import Path

from backend.services.knowledge_base import KnowledgeBase, tokenize

SYNONYMS = {  # alias -> KB crop folder
    "maize": "corn", "sweetcorn": "corn", "capsicum": "pepper", "bell pepper": "pepper", "peppers": "pepper",
    "tomatoes": "tomato", "potatoes": "potato", "apples": "apple", "grapes": "grape", "vine": "grape",
    "grapevine": "grape", "citrus": "orange", "oranges": "orange", "peaches": "peach", "cherries": "cherry",
    "strawberries": "strawberry", "raspberries": "raspberry", "blueberries": "blueberry", "soy": "soybean",
    "soya": "soybean", "soybeans": "soybean", "squashes": "squash", "pumpkin": "squash", "zucchini": "squash",
}
DISEASE_ALIASES = {  # extra phrases -> doc_key suffix match on file stem
    "huanglongbing": "huanglongbing_citrus_greening", "citrus greening": "huanglongbing_citrus_greening",
    "hlb": "huanglongbing_citrus_greening", "greening": "huanglongbing_citrus_greening",
    "black measles": "esca_black_measles", "esca": "esca_black_measles",
    "isariopsis": "leaf_blight_isariopsis", "tylcv": "yellow_leaf_curl_virus", "leaf curl": "yellow_leaf_curl_virus",
    "yellow leaf curl": "yellow_leaf_curl_virus", "mosaic": "mosaic_virus", "mites": "spider_mites",
    "spider mite": "spider_mites", "gray leaf spot": "cercospora_gray_leaf_spot", "grey leaf spot": "cercospora_gray_leaf_spot",
    "cercospora": "cercospora_gray_leaf_spot", "septoria": "septoria_leaf_spot", "leaf mold": "leaf_mold",
    "target spot": "target_spot", "cedar apple": "cedar_apple_rust", "cedar rust": "cedar_apple_rust",
    "bacterial spot": "bacterial_spot", "powdery mildew": "powdery_mildew", "late blight": "late_blight",
    "early blight": "early_blight", "northern leaf blight": "northern_leaf_blight", "common rust": "common_rust",
    "black rot": "black_rot", "leaf scorch": "leaf_scorch",
}
INTENTS = [  # (keywords, KB section)
    (("spread", "contagious", "infect other", "neighbo", "travel", "transmit", "move between", "passed on",
      "jump", "move from", "to other plant", "to my other", "to others", "one plant to another"), "Can It Spread"),      # V7 patch 2 (lexical additions)
    (("weather", "humid", "temperature", "condition", "climate", "rain", "wet"), "Environmental Conditions"),
    (("prevent", "avoid", "next season", "future", "protect", "reduce", "stop", "coming back", "come back", "comes back", "next year", "recur", "returning"), "Prevention"),
    (("distinguish", "difference", "tell apart", "confuse", "similar", "versus", " vs "), "Distinguishing Features"),
    (("right now", "right away", "immediately", "first step", "first thing", "what to do first", "what should i do", "what do i do", "urgent"), "Immediate Action"),
    (("treat", "cure", "fix", "remedy", "control", "manage disease", "fungicide", "spray", "medicine", "pesticide", "what can i do", "do about"), "Treatment"),
    (("manage", "management", "practice", "best practice", "long term", "scout", "monitor", "care"), "Crop Management"),
    (("expert", "consult", "specialist", "extension", "professional", "agronomist"), "When To Consult An Expert"),
    (("symptom", "look like", "signs", "identify", "recognise", "recognize", "spots", "do to the", "does to the", "what happens to", "damage"), "Symptoms"),
    (("cause", "why", "reason", "what is", "what causes", "pathogen", "fungus", "bacteria", "virus"), "Causes"),
    (("warning", "danger", "serious", "severe"), "Warning Signs"),
]
DOSAGE_PATTERN = re.compile(
    r"\b(dos(e|age|ing)|how (much|many)|concentration|mix(ing)? ratio|dilut\w*|ml\s*(per|/)|g\s*(per|/)|"
    r"per (litre|liter|gallon|acre|hectare|ha)|rate of application|application rate|ppm|tablespoon|teaspoon)\b", re.I)
UNSUPPORTED_TOPICS = [   # (category, pattern, what the knowledge base does not contain). Checked BEFORE retrieval: such a question is refused, never answered with the closest-looking text.
    ("market_price", re.compile(r"\b(prices?|pricing|market (value|price|rate)|costs?|costly|profit\w*|revenue|income|earnings?|stock price|afford\w*|expensive|cheap(er|est)?|economic\w*|how much money|farmers? (lose|lost)|losses? (each|per|every) (year|season)|how much (yield|crop|harvest|fruit)|will i lose|yield loss|hir(e|ing)|wages?|salary|going rate|fees?)\b", re.I),
     "prices, costs, profit, losses or other economics"),
    ("prevalence", re.compile(r"\b(prevalen\w+|incidence|statistic\w*|how common|how widespread|how many (acres|hectares|farms|farmers|fields|plants|countries|people)|what (percent\w*|proportion|share|fraction|number) of|percentage|per cent|which (countr\w+|regions?|states?|continents?)|where in the world|in the world|most (common|widespread|affected))\b", re.I),
     "how common or widespread a disease is, or any statistics about it"),
    ("forecast", re.compile(r"\b(forecast\w*|predict\w*|weather (be|will be)|will the weather|tomorrow|next (week|weekend|month)|this (week|weekend)|will (my|the|our) [\w ]{1,30}(get|catch|have|suffer))\b", re.I), "weather or outbreak forecasts"),
    ("legal", re.compile(r"\b(legal\w*|illegal|lawful|laws?|regulat\w+|banned|licen[cs]\w*|permit(ted)?|prohibited|registered for|approved for|organic certif\w+)\b", re.I), "legal or regulatory status of products or practices"),
    ("brand", re.compile(r"\b(brands?|buy|purchase|suppliers?|shops?|where (can|do) i (get|find))\b", re.I), "product brands, shops or suppliers"),
    ("citation", re.compile(r"\b(doi|citations?|cite|journals?|papers?|research papers?|scientific (paper|papers|study|studies|reference|references)|peer[- ]review\w*|academic|bibliography|references? for)\b", re.I), "scientific citations"),
]
# ---- V7 additions (each answers a failure found on the fresh H10 set; regression-tested against every earlier set) -----------------------------------------------------------
EXTRA_VOCAB = {"symptoms", "treatment", "treatments", "prevention", "management", "severity", "humidity", "temperature", "spreading", "contagious", "fungicide", "infection"}
TYPO_MAP = {"blite": "blight", "blyt": "blight", "bligt": "blight", "blihgt": "blight", "blaight": "blight", "mildue": "mildew", "milldew": "mildew", "mildwe": "mildew"}   # phonetic spellings the distance-1 repair cannot reach
# "what makes it worse" / "when does it get worse": a question about the weather and conditions that favour the disease (the verb + 'worse' is rewritten, the words between are kept)
WORSE_PHRASE = re.compile(r"\b(?:make|makes|made|get|gets|become|becomes)\b((?:\s+\w+){0,3}?)\s+worse\b(?!\s+(?:on|in|with|at|for|under|than)\b)")
EXPERT_PHRASE = re.compile(r"\b(?:call|contact|phone|ring|ask|see|get|visit)\b(?=\s+(?:an?\s+|the\s+|my\s+|local\s+|some\s+)*(?:expert|specialist|agronomist|extension|professional|adviser|advisor))")
COMPARE_PHRASE = re.compile(r"\btell\b.*\bfrom\b|\btell (?:it|them|this|these|those)\b.*\bapart\b|\bapart from\b|\bdifferences? between\b|\bwhat(?:'s| is) the differences?\b|\bdifferent from\b|\bversus\b|\bvs\b\.?|\bcompare\b|\bmistake\b.*\bfor\b|\bconfus\w+\b.*\b(?:with|for)\b")
# plant diseases that are NOT among the 36 documented classes: such a question is refused instead of being answered with the text of a different, similar-sounding disease
OUT_OF_SCOPE_DISEASE = re.compile(
    r"\b(apple scab|(?:common |potato |powdery )?scab|fire ?blight|fusarium\w*|verticillium\w*|bacterial wilt|southern wilt|downy mildew|anthracnose|rice blast|leaf blast|neck blast|panama disease|"
    r"(?:black )?sigatoka|club ?root|(?:corn |loose |covered )?smut|stem rust|leaf rust|wheat rust|yellow rust|blossom[- ]end rot|damping[- ]off|crown gall|root rot|white mold|sclerotinia|gummosis|"
    r"witches'? broom|ring ?spot|cucumber mosaic|bean rust|coffee rust|potato virus y|pvy|black ?leg|canker|brown rot|shot ?hole|peach leaf curl|sooty mold|botrytis|gray mold|grey mold)\b", re.I)

DOSAGE_STRONG = re.compile(r"\b(dos(e|age|ing)|mix(ing)? ratio|dilut\w*|ml\s*(per|/)|g\s*(per|/)|per (litre|liter|gallon|acre|hectare|ha)|rate of application|application rate|ppm|tablespoon|teaspoon|concentration)\b", re.I)
GRU_MIN_CONF = 0.50           # GRU intent accepted only above this confidence (keyword rules take priority)
MIN_SCORE = 0.12              # (kept for the post-filter below; open questions use MIN_SCORE_OPEN as well)
MIN_SCORE_OPEN = 0.25         # unanchored question: cosine similarity required
MIN_SCORE_ANCHORED = 0.04     # lower bar once the question is anchored to a specific crop/disease
GENERIC_WORDS = {"find", "found", "notice", "noticed", "symptoms", "symptom", "signs", "sign", "treatment", "treat", "prevent", "prevention", "cause", "causes",
                 "disease", "diseases", "problem", "problems", "manage", "management", "control", "spread", "look", "looks",
                 "plant", "plants", "crop", "crops", "help", "need", "want", "know", "get", "tell", "give",
                 "way", "ways", "stop", "stopping", "getting", "thing", "things", "first", "travel", "keep", "avoid",
                 "option", "options", "early", "happen", "happens", "happened", "happening", "possible", "available"}      # V7: filler words that made ordinary questions look "undocumented"
NOT_AVAILABLE = "The knowledge base has no information on that topic."
HEALTHY_WORDS = {"healthy", "health", "keep", "keeping", "care", "grow", "growing", "grown", "maintain", "normal", "good", "fine", "tips", "tip", "stay", "stays"}
PHOTO_PATTERN = re.compile(
    r"\b(how|what|which)\b.*\b(take|taking|capture|photograph|photo|picture)\b.*\b(photo|photograph|picture|image|leaf)\b"
    r"|\b(photo|photograph|picture|image)\b.*\b(tips?|requirements?|suitable|good|best|accepted|rejected|declined|refused|not accepted|quality|blurry)\b"
    r"|\b(why)\b.*\b(my|the|this)\b.*\b(photo|photograph|picture|image)\b.*\b(rejected|declined|refused|not accepted|not diagnosed|no diagnosis)\b"
    r"|\b(out[- ]of[- ]distribution|ood)\b|\bwhy (does|did|is) (plantify|the app|the system)\b.*\b(refuse|reject|decline|not diagnose)\w*", re.I)
COVERAGE_PATTERN = re.compile(
    r"\b(what|which|list|show)\b.*\b(diseases?|crops?|plants?|conditions?)\b.*\b(detect|cover|covered|know|support|supported|identify|recogni[sz]e|handle)\b"
    r"|\bwhat (can|do) you (do|know|cover|detect)\b|\bwhich (crops|plants) (do you|are)\b", re.I)
DISEASE_MISSING_SHARE = 0.67  # named disease: the answerability check below runs when at least this share of the question's specific words is not documented for it ...
ANSWERABLE_MIN_SIM = 0.70     # ... and refuses when the question is also lexically far (bge cosine to the best section of the disease) from everything the KB says about it.
#                               Both numbers were chosen on DEVELOPMENT sets only (ml/rag/eval/answerability_signals.py): <= 2 % of in-scope questions refused there.
MIN_RESIDUAL_MATCH = 0.5      # share of a question's specific words that must occur in the scoped documents
SAFETY_NOTE = ("Safety note: this assistant gives no chemical dosages or mixing rates. Product choice, rate, timing and "
               "safety precautions must follow the product label and advice from your local agricultural extension office.")
CHEMICAL_WORDS = re.compile(r"fungicide|bactericide|miticide|insecticid|pesticide|spray|copper|sulfur|mancozeb|"
                            r"chlorothalonil|myclobutanil|propiconazole|oil", re.I)


class ChatbotService:
    def __init__(self, kb: KnowledgeBase, intent_model=None, guidance=None, sources_file=None, corrections_file=None):
        self.kb = kb
        base = Path(__file__).resolve().parents[1]
        self._ext, self._conflicts = {}, []
        self._topic_cfg, self._topic_P, self._topic_S, self._topic_names = None, None, None, []
        try:
            self._topic_cfg = json.load(open(base / "rag_topic_detector.json", encoding="utf-8"))
        except (OSError, ValueError):
            self._topic_cfg = None
        try:       # recorded external sources per knowledge-base document (provenance, never invented) and PROPOSED corrections (never applied)
            for lab, v in json.load(open(sources_file or base / "kb_sources.json", encoding="utf-8")).get("by_label", {}).items():
                self._ext[v["document"].split("knowledge_base/")[-1]] = v
            self._conflicts = json.load(open(corrections_file or base / "kb_proposed_corrections.json", encoding="utf-8")).get("entries", [])
        except (OSError, ValueError, KeyError):
            pass
        self.guidance = guidance  # optional GuidanceService: image-capture / rejection guidance (system guidance, not agronomy)
        self.intent_model = intent_model  # optional ml.chatbot.intent_model.IntentModel (bi-GRU question-intent classifier)
        self._crop_names = set(kb.crops()) | set(SYNONYMS)
        # words that carry no topic information of their own (crop names, intent keywords, generic words)
        self._ignorable = set(GENERIC_WORDS) | {t for n in self._crop_names for t in tokenize(n)} |             {t for kws, _ in INTENTS for kw in kws for t in tokenize(kw)} |             {"dose", "dosage", "dosing", "much", "many", "concentration", "mixing", "ratio", "dilute", "diluted", "litre", "liter",
             "gallon", "acre", "hectare", "rate", "application", "ppm", "tablespoon", "teaspoon", "per"}
        # words a misspelling may be repaired TO: crop / disease names, pathogen names (the italic names in the 'Causes' sections) and the router's own keywords -- not ordinary prose words
        self._emb = None         # local text embedder, loaded lazily the first time the answerability check needs it
        self._emb_failed = False
        self._sec_vecs = {}
        self._vocab = ({t for n in self._crop_names for t in tokenize(n)} | {t for al in DISEASE_ALIASES for t in tokenize(al)} | {t for kws, _ in INTENTS for kw in kws for t in tokenize(kw)} |
                       {t for d in kb.docs.values() for t in tokenize(d["disease"] + " " + d["title"])} |
                       {t for d in kb.docs.values() for m in re.findall(r"\*([A-Za-z. ]+)\*", d["sections"].get("Causes", "")) for t in tokenize(m)})
        self._vocab = {t for t in (self._vocab | EXTRA_VOCAB) if len(t) >= 5}
        stems = {k: k.split("/", 1)[1][:-3] for k in kb.docs}
        self._doc_phrases = {}
        for k, d in kb.docs.items():
            if d["sections"].get("Disease", "").lower() == "healthy" or stems[k] == "healthy":
                continue
            phrases = {stems[k].replace("_", " "), d["disease"].lower()}
            self._doc_phrases[k] = {p for p in phrases if len(p) > 3}
        for alias, stem in DISEASE_ALIASES.items():
            for k, s in stems.items():
                if s == stem and k in self._doc_phrases:
                    self._doc_phrases[k].add(alias)

    # ---- entity detection ---------------------------------------------------
    def _detect_crops(self, q):
        found = set()
        for name in self._crop_names:
            if re.search(rf"\b{re.escape(name)}\b", q):
                found.add(SYNONYMS.get(name, name))
        return found

    def _detect_docs(self, q):
        scored = {}
        q_tokens = set(tokenize(q))
        for k, phrases in self._doc_phrases.items():
            hits = [p for p in phrases if re.search(rf"\b{re.escape(p)}", q)]
            # order-insensitive match: every word of a multi-word disease name occurs in the question ("northern corn leaf blight" ~ "northern leaf blight")
            for p in phrases:
                toks = tokenize(p)
                if len(toks) >= 2 and set(toks) <= q_tokens:
                    hits.append(p)
            if hits:
                scored[k] = max(len(h) for h in hits)
        return scored

    def _matched_phrases(self, q, doc_keys):
        """Disease phrases of `doc_keys` found in the question (exact or word-set match). Used so that a crop word that is part of a disease name
        ('cedar APPLE rust') is not counted as a crop the user named."""
        q_tokens, out = set(tokenize(q)), []
        for k in doc_keys:
            for p in self._doc_phrases.get(k, ()):
                toks = tokenize(p)
                if re.search(rf"\b{re.escape(p)}", q):
                    out.append(p)
                elif len(toks) >= 2 and set(toks) <= q_tokens:
                    out.extend(toks)
        return out

    @staticmethod
    def _is_healthy_doc(key):
        return key.endswith("/healthy.md")

    def _scope_vocab(self, doc_keys):
        """Content words that occur in the disease documents of the scope. Healthy-plant notes and the 'Distinguishing
        Features' sections are excluded: they only mention *other* diseases for comparison (e.g. 'apple scab' in the
        apple notes), which must not make an undocumented topic look covered. Returns None when the scope has no
        disease document (e.g. a 'healthy' diagnosis), in which case the check is skipped."""
        keys = {k for k in doc_keys if not self._is_healthy_doc(k)}
        if not keys:
            # only healthy-plant notes in scope (blueberry, raspberry, soybean, or a 'healthy' diagnosis): they document no disease, so an EMPTY vocabulary is returned and every
            # disease-specific word of the question counts as undocumented ("treat soybean rust" -> fallback), whatever the healthy note happens to mention in passing
            return set()
        vocab = set()
        for c, ts in zip(self.kb.chunks, self.kb.token_sets):
            if c.doc_key in keys and c.section != "Distinguishing Features":
                vocab |= ts
        return vocab

    @staticmethod
    def _stem(w):
        """Very light inflection stripping so that 'favors' / 'favored', 'causes' / 'cause', 'organisms' / 'organism' compare equal."""
        for suf in ("ing", "ied", "ies", "ed", "es", "ly", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                return w[:-len(suf)] + ("y" if suf in ("ied", "ies") else "")
        return w

    def _ensure_emb(self):
        """The local text embedder (loaded lazily, shared by the answerability check and the semantic topic detector); None when unavailable."""
        if self._emb_failed:
            return None
        if self._emb is None:
            try:
                from ml.rag.text_embedder import TextEmbedder
                self._emb = TextEmbedder("cpu")
            except Exception:  # noqa: BLE001 -- no embedder: the semantic checks are skipped, never turned into a refusal
                self._emb_failed = True
                return None
        return self._emb

    def _mask_names(self, q, doc_hits):
        """the question with crop and disease names replaced by 'it', so that the topic detector compares what is being ASKED, not which disease it is about."""
        m = q
        for ph in sorted(self._matched_phrases(q, doc_hits), key=len, reverse=True):
            m = re.sub(rf"\b{re.escape(ph)}", " it ", m)
        for name in sorted(self._crop_names, key=len, reverse=True):
            m = re.sub(rf"\b{re.escape(name)}\b", " it ", m)
        return " ".join(m.split())

    def _topic_scores(self, q, doc_hits):
        """-> (best unsupported category, s_unsupported, s_supported) from the masked question; None when the detector or the embedder is unavailable."""
        cfg = self._topic_cfg
        if not cfg:
            return None
        emb = self._ensure_emb()
        if emb is None:
            return None
        try:
            import numpy as np
            if self._topic_P is None:
                names, sent = [], []
                for c, ss in cfg["prototypes"]["unsupported"].items():
                    for s_ in ss:
                        names.append(c)
                        sent.append(s_)
                self._topic_names = names
                self._topic_P = np.asarray(emb.embed_documents(sent))
                self._topic_S = np.asarray(emb.embed_documents(cfg["prototypes"]["supported"]))
            qv = np.asarray(emb.embed_query(self._mask_names(q, doc_hits)))
            su, ss_ = self._topic_P @ qv, self._topic_S @ qv
            return self._topic_names[int(su.argmax())], float(su.max()), float(ss_.max())
        except Exception:  # noqa: BLE001
            return None

    def _semantic_topic(self, q, doc_hits):
        """V6: embedding detector for questions of a kind the knowledge base can never answer (money, statistics, forecasts, law, shopping, history, research news, climate trends).
        Rule (backend/rag_topic_detector.json, fitted by ml/rag/eval/fit_topic_detector.py with zero false refusals of in-scope development questions):
        s_unsupported >= T and s_unsupported - s_supported >= delta, both computed on the question with crop / disease names masked. -> (category, s_un, s_sup) or None."""
        r = self._topic_scores(q, doc_hits)
        if r and r[1] >= self._topic_cfg["T"] and r[1] - r[2] >= self._topic_cfg["delta"]:
            return r
        return None

    def _answerability_similarity(self, q, doc_keys):
        """Max cosine similarity (local BAAI/bge-small-en-v1.5) between the question and any section of the given disease documents; None if the embedder is unavailable."""
        if self._emb_failed:
            return None
        try:
            if self._emb is None:
                from ml.rag.text_embedder import TextEmbedder
                self._emb = TextEmbedder("cpu")
            best = -1.0
            qv = self._emb.embed_query(q)
            for k in doc_keys:
                if k not in self._sec_vecs:
                    sec = {n: t for n, t in self.kb.docs[k]["sections"].items() if n not in ("Distinguishing Features", "Plant", "Disease")}
                    self._sec_vecs[k] = self._emb.embed_documents(list(sec.values())) if sec else None
                v = self._sec_vecs[k]
                if v is not None:
                    best = max(best, float((v @ qv).max()))
            return best if best > -1.0 else None
        except Exception:  # noqa: BLE001 -- no embedder: the check is skipped (the assistant then behaves as before), never turned into a refusal
            self._emb_failed = True
            return None

    def _residual_missing(self, q, scope_docs, drop=()):
        """(specific words of the question that are NOT documented for the scoped documents, number of specific words). Crop names, router keywords, generic words and `drop` (the disease name) are not specific.
        None when the scope has no disease document to compare with."""
        # inflected forms of the router / generic words ("prevented", "treated", "caused") are as generic as their base forms; without this "How can it be prevented?" was refused
        # as an undocumented topic (found by ml/rag/eval/verify_two_model_rag.py, final run)
        norm = lambda w: self._stem(w).rstrip("e")      # noqa: E731
        ign_norm = {norm(w) for w in self._ignorable}
        residual = {t for t in tokenize(q) if t not in self._ignorable and norm(t) not in ign_norm and t not in drop}
        vocab = self._scope_vocab(scope_docs)
        if vocab is not None and not vocab:                  # healthy-only scope: words about keeping a plant healthy are fine, anything else is a disease question
            residual -= HEALTHY_WORDS
        if not residual or vocab is None:
            return None
        stems = {self._stem(t) for t in vocab}
        return sorted(t for t in residual if t not in vocab and self._stem(t) not in stems), len(residual)

    def _unmatched_terms(self, q, scope_docs, drop=(), max_missing_share=None):
        """Specific words of the question that do not occur in the scoped documents, when they make up too much of
        the question. e.g. 'What causes apple scab?' scoped to apple: 'scab' is not documented for any apple
        disease, so the topic is not covered and the assistant must not answer with the closest-looking entry."""
        r = self._residual_missing(q, scope_docs, drop)
        if r is None:
            return []
        missing, n = r
        if max_missing_share is not None:      # named-disease scope: the question's own specific words must (mostly) be documented for THAT disease
            return missing if missing and len(missing) >= max_missing_share * n else []
        return missing if n - len(missing) < MIN_RESIDUAL_MATCH * n else []

    def _coverage_answer(self):
        lines, sources = [], []
        for c in self.kb.crops():
            keys = self.kb.docs_for_crop(c)
            names = [self.kb.docs[k]["disease"] for k in keys if not self._is_healthy_doc(k)]
            lines.append(f"- **{c.title()}**: " + (", ".join(names) if names else "healthy-plant class only"))
            sources += [{"document": f"legacy_flask_app/knowledge_base/{k}", "title": self.kb.docs[k]["title"],
                         "section": "Disease", "score": None} for k in keys]
        return ("The knowledge base (and the image classifiers, which use the same 36 classes) cover these crops and conditions; "
                "each crop also has a 'healthy' class:\n" + "\n".join(lines)), sources

    @staticmethod
    def _detect_intents(q):
        """Every KB section whose keywords occur in the question, in INTENTS order."""
        return [section for keywords, section in INTENTS if any(kw in q for kw in keywords)]

    @classmethod
    def _detect_intent(cls, q):
        found = cls._detect_intents(q)
        return found[0] if found else None

    @staticmethod
    def _dl_distance(a, b):
        """Damerau-Levenshtein (optimal string alignment) distance."""
        d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            d[i][0] = i
        for j in range(len(b) + 1):
            d[0][j] = j
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                c = 0 if a[i - 1] == b[j - 1] else 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
                if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                    d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
        return d[len(a)][len(b)]

    def _correct_spelling(self, q):
        """Conservative typo repair. A word of >= 5 letters that is not a known domain word is replaced by a domain word (crop / disease / pathogen / router keyword) only when
        the Damerau-Levenshtein distance is 1 (2 for words of >= 9 letters), the first letter is the same, and the pair is not an ordinary inflection (-s, -es, -ed, -ing, -er, -ly).
        The nearest candidate wins; no candidate -> the word is left alone (out-of-scope questions stay out of scope). Returns (text, [(old, new)])."""
        fixes, out = [], []
        for w in re.findall(r"[a-z]+|[^a-z]+", q):
            if w in TYPO_MAP:
                fixes.append((w, TYPO_MAP[w]))
                w = TYPO_MAP[w]
            elif w.isalpha() and len(w) >= 5 and w not in self._vocab:
                limit = 2 if len(w) >= 9 else 1
                cands = []
                for v in self._vocab:
                    if v[0] != w[0] or abs(len(v) - len(w)) > limit:
                        continue
                    dist = self._dl_distance(w, v)
                    if dist > limit:
                        continue
                    longer, shorter = (v, w) if len(v) > len(w) else (w, v)
                    if longer.startswith(shorter) and longer[len(shorter):] in {"s", "es", "ed", "ing", "er", "ly", "d"}:
                        continue
                    cands.append((dist, len(v), v))
                if cands:
                    best = min(cands)[2]
                    fixes.append((w, best))
                    w = best
            out.append(w)
        return "".join(out), fixes

    def _resolve_intent(self, q, candidates, scope_docs):
        """Several sections match the keywords ("will powdery mildew need RAIN to SPREAD?" -> Can It Spread / Environmental Conditions). Picking the first in list order
        answered the wrong one; instead choose the candidate whose section in the scoped documents is lexically closest to the question (TF-IDF cosine), ties by list order."""
        if len(candidates) <= 1 or not scope_docs:
            return list(candidates)
        best = {c: 0.0 for c in candidates}
        for s, chunk in self.kb.search(q, doc_keys=set(scope_docs), top_k=400):
            if chunk.section in best and s > best[chunk.section]:
                best[chunk.section] = s
        return sorted(candidates, key=lambda c: (-best[c], candidates.index(c)))      # best first; the caller answers with the best two when one document is in scope

    # ---- public API ----------------------------------------------------------
    def detects_disease(self, question):
        """True when the question names one of the documented diseases (after the same spelling repair `answer` applies). Read-only helper for the assistant router."""
        q, _ = self._correct_spelling(" ".join((question or "").lower().split()))
        return bool(self._detect_docs(q))

    def answer(self, question, context_label=None):
        q = " ".join((question or "").lower().split())
        q, spelling = self._correct_spelling(q)
        q = q.replace("getting worse", "severe")        # a phrase, not a topic: "is it getting worse" asks how serious it is (the bare word "worse" stays a specific word: "worse on sandy soil" is undocumented)
        res = {"question": question, "source_type": "knowledge_base", "grounded": False, "answer_type": "fallback",
               "answer": "", "sources": [], "scope": {}, "notes": []}

        q = EXPERT_PHRASE.sub("consult", q)                   # V7: "should I call / see / get an expert" -> the expert-consultation intent ('call' alone stays a specific word: "a hotline I can call" is refused)
        q = WORSE_PHRASE.sub(r" weather conditions\1", q)       # V7: "what makes grape esca worse" -> "what weather conditions grape esca"
        doc_hits = self._detect_docs(q)
        q_for_crops = q
        for ph in sorted(self._matched_phrases(q, doc_hits), key=len, reverse=True):   # 'cedar apple rust' names a disease, not an apple crop
            q_for_crops = re.sub(rf"\b{re.escape(ph)}", " ", q_for_crops)
        crops = self._detect_crops(q_for_crops)
        intents = self._detect_intents(q_for_crops)      # a disease NAME ("tomato mosaic virus") must not trigger an intent keyword ("virus" -> Causes)
        comparing = bool(COMPARE_PHRASE.search(q)) and len(doc_hits) >= 2
        if COMPARE_PHRASE.search(q) and (doc_hits or context_label):
            intents = ["Distinguishing Features"]          # V7: "how do I tell X from Y" / "the difference between X and Y" asks for the distinguishing features, nothing else
        intent = intents[0] if intents else None
        understanding = {"method": "keyword" if intent else "none", "intent": intent, "confidence": None}
        gru_intent, gru_conf = (self.intent_model.predict(question) if self.intent_model else (None, 0.0))
        if self.intent_model:
            understanding["gru"] = {"intent": gru_intent, "confidence": round(gru_conf, 3)}
            if intent is None and gru_conf >= GRU_MIN_CONF and gru_intent not in ("OUT_OF_SCOPE", "LIST_DISEASES"):
                intent = gru_intent
                understanding.update(method="gru", intent=gru_intent, confidence=round(gru_conf, 3))
        res["understanding"] = understanding
        asks_dosage = bool(DOSAGE_PATTERN.search(q))
        # the semantic check is skipped for questions that a dedicated path already owns (dosage wording, "which crops do you cover", photo / rejection questions): it was fitted on disease questions only
        owned = DOSAGE_STRONG.search(q) or COVERAGE_PATTERN.search(q) or PHOTO_PATTERN.search(q)
        sem = None if (owned or any(p.search(q) for _, p, _ in UNSUPPORTED_TOPICS)) else self._semantic_topic(q, doc_hits)
        if sem:
            understanding["unsupported_topic"] = "semantic:" + sem[0]
            understanding["topic_scores"] = {"similarity_to_unsupported_topics": round(sem[1], 3), "similarity_to_supported_question_types": round(sem[2], 3)}
            res["answer"] = ("The knowledge base contains no information about that kind of question (it is not about the symptoms, causes, conditions, spread, treatment, prevention or management "
                             "of a listed crop disease), so I will not guess or invent an answer.")
            res["notes"].append(f"fallback: unsupported topic ({sem[0]}, semantic check) - not part of the knowledge base")
            res["suggestions"] = self.suggestions()
            return res
        for cat, pat, what in UNSUPPORTED_TOPICS:
            if pat.search(q):
                understanding["unsupported_topic"] = cat
                if cat == "citation":
                    return self._citation_answer(res, doc_hits, what)
                res["answer"] = (f"The knowledge base contains no information about {what}, so I will not guess or invent it. It documents the symptoms, causes, conditions, spread, treatment, "
                                 "prevention and management of each of the 36 listed crop/condition classes.")
                res["notes"].append(f"fallback: unsupported topic ({cat}) - not part of the knowledge base")
                res["suggestions"] = self.suggestions()
                return res

        # --- V7: a real disease that is not one of the 36 documented classes is refused, never answered with a similar-sounding disease ---
        oos = OUT_OF_SCOPE_DISEASE.search(q)
        if oos and not doc_hits:
            understanding["out_of_scope_disease"] = oos.group(0)
            res["answer"] = (f"'{oos.group(0)}' is not one of the 36 crop / condition classes documented in the knowledge base, so I will not answer it from the text of a different disease. "
                             "The knowledge base documents the symptoms, causes, conditions, spread, treatment, prevention and management of the listed classes only.")
            res["notes"].append("fallback: disease outside the 36-class scope - not part of the knowledge base")
            res["suggestions"] = self.suggestions()
            return res

        # --- scope resolution: explicit mentions in the question win over the diagnosed class ---
        scope_docs, scope_reason = None, "open knowledge base"
        if doc_hits:
            best = max(doc_hits.values())
            cand = [k for k, v in doc_hits.items() if v == best]
            if comparing:                                  # V7: every disease the question names is compared, not only the longest-named one
                cand = list(doc_hits)
            if crops:
                narrowed = [k for k in cand if self.kb.docs[k]["crop"] in crops]
                cand = narrowed or cand
            scope_docs, scope_reason = cand, "named disease"
        elif crops and re.search(r"\bhealthy\b", q) and any(self._is_healthy_doc(k) for c in crops for k in self.kb.docs_for_crop(c)):
            scope_docs = [k for c in crops for k in self.kb.docs_for_crop(c) if self._is_healthy_doc(k)]
            scope_reason = "named crop (healthy plant)"
        elif crops:
            scope_docs = [k for c in crops for k in self.kb.docs_for_crop(c)]
            scope_reason = "named crop"
        elif context_label and self.kb.doc_for_label(context_label):
            scope_docs = [self.kb.doc_for_label(context_label)]
            scope_reason = "current diagnosis"
        extra_intents = []
        if len(intents) > 2 and "Treatment" in intents and "Crop Management" in intents:
            intents = [i for i in intents if i != "Crop Management"]        # "manage" maps to both; with two other explicit intents answer those, not three passages
        if len(intents) > 1:
            ranked_intents = self._resolve_intent(q_for_crops, intents, scope_docs)
            intent = ranked_intents[0]
            extra_intents = ranked_intents[1:2] if scope_docs and len(scope_docs) == 1 else []     # one document in scope: answer with both matching sections (<= 2 passages)
            understanding["intent"] = intent
            understanding["also_matched"] = extra_intents
        if spelling:
            understanding["spelling_corrections"] = [{"from": a_, "to": b_} for a_, b_ in spelling]
        res["scope"] = {"reason": scope_reason, "documents": scope_docs or [], "intent_section": intent}

        # --- "how do I photograph a leaf / why was my image rejected?" -> answered from the system guidance document (cited) ---
        if self.guidance is not None and self.guidance.sections and PHOTO_PATTERN.search(q) and not doc_hits:
            if re.search(r"reject|declin|refus|not accepted|why|ood|out[- ]of[- ]distribution", q):
                names = ["Why Plantify may decline to diagnose", "Prediction confidence, out-of-distribution checks and severity"]
            else:
                names = ["How to take a suitable photo", "What Plantify can analyse"]
            blocks = [f"**{self.guidance.title} — {n}**\n{self.guidance.section_text(n)}" for n in names if self.guidance.sections.get(n)]
            res.update(answer="\n\n".join(blocks), grounded=True, answer_type="knowledge_base", source_type="system_guidance",
                       sources=[{"document": "backend/guidance/image_capture.md", "title": self.guidance.title, "section": n, "score": None,
                                 "matched_by": "intent"} for n in names if self.guidance.sections.get(n)])
            res["notes"].append("System guidance about Plantify's input requirements and general photography advice; it is not from the agricultural knowledge base and is not agronomic advice.")
            return res

        # --- "what can you detect / which crops are covered?" ---
        if COVERAGE_PATTERN.search(q) and not doc_hits:
            text, srcs = self._coverage_answer()
            res.update(answer=text, grounded=True, answer_type="knowledge_base", sources=srcs)
            return res

        # --- a disease named together with a crop it is not documented for (e.g. 'apple black rot' vs grape black rot) ---
        if doc_hits and crops and not any(self.kb.docs[k]["crop"] in crops for k in doc_hits):
            named = ", ".join(sorted(crops))
            res["answer"] = (f"The knowledge base has no entry for that disease on {named}. It documents these conditions for "
                             f"{named}: " + ", ".join(sorted({self.kb.docs[k]["disease"] for c in crops for k in self.kb.docs_for_crop(c)
                                                              if not self._is_healthy_doc(k)}) or ["none"]) +
                             ". I will not substitute a different crop's disease.")
            res["notes"].append("fallback: named disease/crop combination is not in the knowledge base")
            res["suggestions"] = self.suggestions()
            return res

        # --- "which diseases affect <crop>?" listing ---
        if crops and not doc_hits and re.search(r"\b(which|what|list|common|all)\b.*\b(disease|diseases|problem|problems|issues)\b", q):
            lines, sources = [], []
            for c in sorted(crops):
                titles = [self.kb.docs[k]["disease"] for k in self.kb.docs_for_crop(c) if not self._is_healthy_doc(k)]
                if titles:
                    lines.append(f"**{c.title()}** — conditions covered by the knowledge base: " + ", ".join(titles) + ".")
                    sources += [{"document": k, "title": self.kb.docs[k]["title"], "section": "Disease", "score": None}
                                for k in self.kb.docs_for_crop(c) if not self._is_healthy_doc(k)]
            if lines:
                res.update(answer="\n\n".join(lines), grounded=True, answer_type="knowledge_base", sources=sources)
                return res

        # --- crop- or diagnosis-scoped question whose specific words are not in the scoped documents ---
        if scope_docs is not None and scope_reason in ("named crop", "current diagnosis"):
            missing = self._unmatched_terms(q, scope_docs)
            if missing:
                what = ", ".join(sorted(crops)) if crops else "the diagnosed condition"
                res["answer"] = (f"The knowledge base has no information about \"{' '.join(missing)}\" for {what}, so I will not "
                                 "guess or answer with a different disease. It covers the symptoms, causes, treatment, prevention, "
                                 "spread and management of the 36 listed crop/condition classes.")
                res["notes"].append("fallback: question terms not found in the scoped knowledge-base documents")
                res["suggestions"] = self.suggestions()
                if asks_dosage:
                    res["notes"].append(SAFETY_NOTE)
                return res
        # --- a named disease, but the asked-for fact is not in the knowledge base (answerability check: lexical coverage AND semantic similarity) ---
        if scope_docs is not None and scope_reason == "named disease":
            name_tokens = {t for ph in self._matched_phrases(q, doc_hits) for t in tokenize(ph)}
            rm = self._residual_missing(q, scope_docs, name_tokens)
            if rm and rm[0] and len(rm[0]) >= DISEASE_MISSING_SHARE * rm[1]:
                sim = self._answerability_similarity(q, scope_docs)
                if sim is not None and sim < ANSWERABLE_MIN_SIM:
                    what = ", ".join(sorted({self.kb.docs[k]["disease"].lower() + " (" + self.kb.docs[k]["plant"].lower() + ")" for k in scope_docs}))
                    res["answer"] = (f"The knowledge base has no information about \"{' '.join(rm[0])}\" for {what}, so I will not guess or answer with unrelated text. "
                                     "It documents the symptoms, causes, conditions, spread, treatment, prevention and management of each listed disease.")
                    res["notes"].append("fallback: the asked-for facts are not in the knowledge base documents of the named disease")
                    res["understanding"]["answerability"] = {"missing_terms": rm[0], "similarity": round(sim, 3), "threshold": ANSWERABLE_MIN_SIM}
                    res["suggestions"] = self.suggestions()
                    if asks_dosage:
                        res["answer"] = "I cannot provide chemical dosages, mixing rates or application rates, and the knowledge base contains none. " + res["answer"]
                        res["notes"].append(SAFETY_NOTE)
                    return res

        # --- retrieval ---
        picks = self._retrieve(q, scope_docs, intent, extra_intents)
        anchored = scope_docs is not None
        floor = MIN_SCORE_ANCHORED if anchored else MIN_SCORE
        picks = [p for p in picks if p[0] >= floor or p[3] == "intent"]

        if not picks:
            res["answer"] = (
                "I could not find information about that in the Plantify knowledge base, so I will not guess. "
                "Try asking about the symptoms, causes, treatment, prevention or spread of a specific disease "
                "(for example: \"How do I prevent early blight on tomato?\").")
            res["notes"].append("fallback: no sufficiently relevant knowledge-base text")
            res["suggestions"] = self.suggestions()
            if asks_dosage:
                res["answer"] = ("I cannot provide chemical dosages, mixing rates or application rates, and the knowledge base "
                                 "contains none. " + res["answer"])
                res["notes"].append(SAFETY_NOTE)
            return res

        blocks, sources, chem = [], [], False
        for score, chunk, doc_key, how in picks:
            title = self.kb.docs[doc_key]["title"]
            blocks.append(f"**{title} — {chunk.section}**\n{chunk.text}")
            sources.append({"document": f"legacy_flask_app/knowledge_base/{doc_key}", "title": title,
                            "section": chunk.section, "score": round(float(score), 3), "matched_by": how})
            chem = chem or bool(CHEMICAL_WORDS.search(chunk.text))
        self._enrich(sources)
        res.update(answer="\n\n".join(blocks), grounded=True, answer_type="knowledge_base", sources=sources)
        res["conflicts"] = self._conflict_notes(sources)
        res["follow_ups"] = self._follow_ups(sources)
        if spelling:
            res["notes"].append("Spelling interpreted: " + ", ".join(f"'{a_}' as '{b_}'" for a_, b_ in spelling) + ".")
        if any(p[3] == "symptom-similarity" for p in picks):
            res["notes"].append("No crop or disease was named, so this is only the closest text match to the symptoms you "
                                "described -- not a diagnosis. Upload a leaf photo for classification, or name the crop.")
        if asks_dosage:
            res["notes"].append("I cannot provide dosages or mixing rates. " + SAFETY_NOTE)
        elif chem:
            res["notes"].append(SAFETY_NOTE)
        return res

    # ---- V6: evidence ranking, traceability, conflicts, follow-ups ----------------------------------------------------------------------------
    def _enrich(self, sources):
        """rank (1 = strongest passage), a stable evidence id and the RECORDED external sources of the cited document (provenance only: a passage is project-authored text and is not
        'proved' by those pages; backend/kb_sources.json says how each page was checked)."""
        for i, s in enumerate(sources, 1):
            doc = s["document"].split("knowledge_base/")[-1]
            s["rank"] = i
            s["evidence_id"] = f"kb:{doc}#{s['section']}"
            ext = self._ext.get(doc) or {}
            s["external_sources"] = [{"publisher": x.get("publisher"), "title": x.get("title"), "url": x.get("url"), "verification": x.get("verification")} for x in (ext.get("sources") or [])][:4]
            s["externally_source_backed"] = ext.get("externally_source_backed")

    def _conflict_notes(self, sources):
        out = []
        for e in self._conflicts:
            if any(s["document"].split("knowledge_base/")[-1] == e["document"] and s["section"] == e["section"] for s in sources):
                out.append({"id": e["id"], "kb_claim": e["kb_claim"], "conflict": e["conflict"], "proposal": e["proposal"], "status": "proposed, not applied; not reviewed by an agronomist", "evidence": e["evidence"]})
        return out

    _FOLLOW = [("Symptoms", "What are the symptoms of {d}?"), ("Causes", "What causes {d}?"), ("Prevention", "How can I prevent {d}?"), ("Treatment", "What is the treatment for {d}?"),
               ("Can It Spread", "How does {d} spread?"), ("Environmental Conditions", "What weather favours {d}?"), ("When To Consult An Expert", "When should I consult an expert about {d}?")]

    def _follow_ups(self, sources, limit=3):
        docs = []
        for s in sources:
            k = s["document"].split("knowledge_base/")[-1]
            if k not in docs:
                docs.append(k)
        if len(docs) != 1 or docs[0] not in self.kb.docs:
            return []
        doc = docs[0]
        d = self.kb.docs[doc]
        name = (d["plant"] + " " + d["disease"]).lower() if not self._is_healthy_doc(doc) else "a healthy " + d["plant"].lower() + " plant"
        shown = {s["section"] for s in sources}
        return [{"question": t.format(d=name), "section": sec} for sec, t in self._FOLLOW if sec not in shown and self.kb.section(doc, sec)][:limit]

    def _citation_answer(self, res, doc_hits, what):
        lines = []
        for k in (sorted(doc_hits) if doc_hits else []):
            for x in (self._ext.get(k, {}).get("sources") or [])[:3]:
                lines.append(f"- {x.get('publisher')}: {x.get('title')} ({x.get('url')})  [{x.get('verification')}]")
        res["answer"] = ("I do not generate scientific citations or paper references, and the knowledge base text is project-authored: it is not itself a published study. " +
                         ("The external pages recorded for the disease you named are listed below (provenance only: they were consulted when the knowledge base was prepared; they are not a guarantee "
                          "of every statement, and no agronomist has reviewed the knowledge base):\n" + "\n".join(lines) if lines else
                          "Name a disease and I will list the external pages recorded for it, together with how they were checked."))
        res["notes"].append("fallback: citation request - recorded provenance only, nothing generated")
        res["suggestions"] = self.suggestions()
        return res

    def suggestions(self):
        return {"crops": self.kb.crops(),
                "example_questions": [
                    "What are the symptoms of tomato late blight?",
                    "How can I prevent powdery mildew on cherry?",
                    "Can grape black rot spread to other plants?",
                    "Which diseases affect potato?"]}

    # ---- internals -----------------------------------------------------------
    def _rank_docs_for_intent(self, q, doc_pool, intent):
        """Orders the scoped documents by lexical relevance of their `intent` section to the question; healthy-plant notes last; ties keep the original order."""
        if len(doc_pool) <= 1:
            return list(doc_pool)
        score = {k: 0.0 for k in doc_pool}
        for s, c in self.kb.search(q, doc_keys=set(doc_pool), top_k=400):
            if c.section == intent:
                score[c.doc_key] = max(score[c.doc_key], s)
        order = {k: i for i, k in enumerate(doc_pool)}
        return sorted(doc_pool, key=lambda k: (self._is_healthy_doc(k), -score[k], order[k]))

    def _retrieve(self, q, scope_docs, intent, extra_intents=()):
        """Returns [(score, Chunk, doc_key, how)] best first, at most 2 chunks (one per doc when several docs)."""
        results = []
        doc_pool = scope_docs if scope_docs is not None else list(self.kb.docs)
        # 1. intent-section hit inside the scoped documents (only meaningful when a scope exists)
        if intent and scope_docs is not None:
            ranked = self._rank_docs_for_intent(q, doc_pool, intent)
            for k in ranked[:3]:
                text = self.kb.section(k, intent)
                if text:
                    chunk = next((c for c in self.kb.chunks if c.doc_key == k and c.section == intent), None)
                    if chunk:
                        results.append((1.0, chunk, k, "intent"))
        if results:
            if intent == "Crop Management" and re.search(r"\bmanage\b", q) and len(doc_pool) == 1:
                # "How do I manage X?" asks for the treatment AND the management practice of the one named disease
                tchunk = next((c for c in self.kb.chunks if c.doc_key == doc_pool[0] and c.section == "Treatment"), None)
                return ([(1.0, tchunk, doc_pool[0], "intent")] if tchunk else []) + results[:1]
            if len(doc_pool) == 1 and extra_intents:       # multi-intent question about one document: add the other matching section
                extra = [(1.0, c, doc_pool[0], "intent") for e in extra_intents for c in self.kb.chunks if c.doc_key == doc_pool[0] and c.section == e]
                return results[:1] + extra[:1]
            return results[:2] if len(doc_pool) > 1 else results[:1]
        # 2. TF-IDF similarity within scope
        scored = self.kb.search(q, doc_keys=set(doc_pool), top_k=6)
        if scope_docs is None:
            # Unanchored question (no crop, disease or diagnosis named): only accept a strong, specific
            # lexical match -- >= 3 distinct content words shared with the chunk -- e.g. a described symptom.
            # Generic words ("symptoms", "treatment", ...) never count, so "What are the symptoms?" falls back.
            content = {t for t in tokenize(q) if t not in GENERIC_WORDS}
            index = {id(c): i for i, c in enumerate(self.kb.chunks)}
            strong = [(s, c) for s, c in scored
                      if s >= MIN_SCORE_OPEN and len(content & self.kb.token_sets[index[id(c)]]) >= 3]
            return [(s, c, c.doc_key, "symptom-similarity") for s, c in strong[:1]]
        seen_docs, out = {}, []
        for s, c in scored:
            if seen_docs.get(c.doc_key, 0) >= (2 if len(doc_pool) == 1 else 1):
                continue
            seen_docs[c.doc_key] = seen_docs.get(c.doc_key, 0) + 1
            out.append((s, c, c.doc_key, "similarity"))
            if len(out) == 2:
                break
        return out
