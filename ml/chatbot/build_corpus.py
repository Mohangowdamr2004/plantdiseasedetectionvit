"""
build_corpus.py
---------------
Builds the SYNTHETIC intent-classification corpus for the GRU chatbot component.

IMPORTANT PROVENANCE (also written to ml/chatbot/data/corpus_meta.json):
  * This is NOT the Kisan Call Centre (KCC) dataset and NOT real user questions. No KCC data exists in this project.
  * Questions are generated from hand-written phrasing templates, filled with crop / disease names taken from the
    project knowledge base (legacy_flask_app/knowledge_base).
  * To measure generalisation to unseen *phrasing*, the split is by TEMPLATE: the templates used for validation and
    test never appear in training. Accuracy on this corpus therefore says how well the model handles new wordings of
    the same kinds of question, and is an optimistic proxy for real farmers' questions.

    python -m ml.chatbot.build_corpus
"""

import json
import random
import re
from pathlib import Path

from ml.common.plantvillage_data import PROJECT_ROOT

KB_DIR = PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"
OUT_DIR = PROJECT_ROOT / "ml" / "chatbot" / "data"
SEED = 7

CROP_ALIASES = {"corn": ["corn", "maize"], "pepper": ["pepper", "bell pepper", "capsicum"], "orange": ["orange", "citrus"],
                "soybean": ["soybean", "soy"], "grape": ["grape", "grapevine"]}

# {c} = crop, {d} = disease, {cd} = "crop disease"
TEMPLATES = {
    "Symptoms": [
        "what are the symptoms of {d} on {c}", "how do i recognise {d} in {c}", "what does {d} look like",
        "{c} leaves show {d} signs what are they", "describe {d} symptoms", "how can i identify {d}",
        "what are the signs of {d} in {c}", "tell me how {d} appears on {c} plants", "visual signs of {d}",
        "how to spot {d} early", "{d} on {c} what to look for", "what will i see if {c} has {d}"],
    "Causes": [
        "what causes {d} in {c}", "why does my {c} get {d}", "what is the reason for {d}", "which pathogen is behind {d}",
        "how does {c} catch {d}", "where does {d} come from", "what is the cause of {cd}", "is {d} a fungus or a bacteria",
        "why did {d} appear on my {c}", "what makes {c} susceptible to {d}", "origin of {d} infection", "what is {d} caused by"],
    "Environmental Conditions": [
        "what weather favours {d}", "which conditions make {d} worse on {c}", "does humidity increase {d}",
        "when is {d} most likely in {c}", "what temperature does {d} like", "does rain make {cd} spread faster",
        "in what climate does {d} thrive", "which season is {d} a problem for {c}", "what environmental factors help {d}",
        "is wet weather bad for {c} with {d}", "under what conditions does {d} develop", "how does the weather affect {d}"],
    "Treatment": [
        "how do i treat {d} on {c}", "how to cure {d}", "what is the treatment for {cd}", "how can i control {d} in my {c}",
        "what should i spray on {c} for {d}", "any remedy for {d}", "how do i get rid of {d}", "best way to manage {d} once it is there",
        "which fungicide works against {d}", "how to fix {c} plants with {d}", "can {d} be cured", "what can i do to treat {cd}"],
    "Prevention": [
        "how can i prevent {d} on {c}", "how do i avoid {d} next season", "how to stop {c} getting {d}", "prevention of {cd}",
        "what practices protect {c} from {d}", "how do i keep {d} away", "ways to reduce the risk of {d}", "how to avoid {d} in future",
        "what can i do beforehand so {c} does not get {d}", "steps to prevent {d} infection", "how do i protect my {c} from {d}",
        "can {d} be avoided"],
    "Crop Management": [
        "how should i manage {c} affected by {d} long term", "what are good management practices for {cd}",
        "how should i scout {c} for {d}", "crop management advice for {d}", "how do i monitor {c} for {d}",
        "what routine care helps with {d} on {c}", "best practices for growing {c} with {d} pressure", "how to look after {c} with {d}",
        "management plan for {d}", "what farm practices reduce {d} damage", "how often should i check {c} for {d}",
        "how do i handle {d} across the season"],
    "Immediate Action": [
        "what should i do right now about {d} on {c}", "i just found {d} what is the first step", "urgent {d} on my {c} what now",
        "what do i do immediately if {c} has {d}", "first thing to do when {d} is found", "i see {d} today what action should i take",
        "quick action for {cd}", "{c} has {d} what should i do first", "emergency steps for {d}", "what to do at once about {d}",
        "just spotted {d} help me act", "immediate response to {d}"],
    "Warning Signs": [
        "what are the warning signs that {d} is getting serious", "when does {d} become dangerous for {c}", "how severe can {d} get",
        "signs that {cd} is out of control", "how do i know {d} is getting worse", "what indicates a heavy {d} infection",
        "how serious is {d}", "danger signs of {d} in {c}", "when should i worry about {d}", "what shows {d} is spreading badly",
        "is {d} a threat to the whole {c} crop", "red flags for {d}"],
    "Can It Spread": [
        "can {d} spread to other plants", "is {d} contagious", "will {d} infect my neighbouring {c}", "does {d} spread from plant to plant",
        "how does {d} move between {c} plants", "can {cd} infect the next crop", "is it infectious to other {c}",
        "will my other {c} catch {d}", "how fast does {d} spread", "can wind carry {d}", "does {d} pass to nearby fields",
        "can i spread {d} on my tools"],
    "Distinguishing Features": [
        "how do i tell {d} apart from other diseases", "what is the difference between {d} and similar problems", "{d} versus other {c} diseases",
        "how can i distinguish {d}", "is it {d} or something else on {c}", "what makes {d} different from look alikes",
        "how to confuse less {d} with other leaf spots", "which features separate {d}", "how to differentiate {cd}",
        "what looks similar to {d}", "can i mistake {d} for another disease", "key difference of {d}"],
    "When To Consult An Expert": [
        "when should i call an expert about {d}", "should i see a specialist for {d} on {c}", "when do i need extension help with {d}",
        "do i need an agronomist for {cd}", "at what point should i consult a professional about {d}", "who can advise me on {d}",
        "is it time to get expert advice on {d}", "when to ask the local extension office about {d}", "should i get help with {d}",
        "when is professional help needed for {d}", "can an advisor help me with {c} and {d}", "who do i contact about {d}"],
    "LIST_DISEASES": [
        "which diseases affect {c}", "what are the common {c} diseases", "list the problems of {c}", "what diseases can {c} get",
        "tell me all diseases of {c}", "which conditions does the system cover for {c}", "what issues attack {c}",
        "common problems in {c} farming", "name the diseases of {c} plants", "what can go wrong with {c}",
        "show diseases for {c}", "kinds of {c} disease"],
}
OUT_OF_SCOPE = [
    "what is the capital of france", "who won the football match yesterday", "tell me a joke", "what is two plus two",
    "how is the weather today", "hello how are you", "what is your name", "play some music", "who is the prime minister",
    "what time is it", "translate hello to spanish", "how do i cook rice", "best phone to buy", "recommend a movie",
    "what is the price of gold", "how do i fix my laptop", "tell me a story", "what is the meaning of life",
    "who invented the telephone", "how tall is mount everest", "thanks bye", "good morning", "can you sing a song",
    "what is the stock market doing", "how do i lose weight", "what is the speed of light", "write a poem",
    "which team is best at cricket", "how to book a train ticket", "what is bitcoin", "where is the nearest restaurant",
    "how many days in a year", "what is your favourite colour", "explain quantum physics", "how do i learn guitar",
    "who is the richest person", "what year did the war end", "help me with my homework", "what is the news today", "open the door"]
TYPOS = str.maketrans({"a": "s", "e": "r", "i": "o", "o": "p", "t": "y", "n": "m"})


def kb_slots():
    pairs = []  # (crop, disease phrase)
    for f in sorted(KB_DIR.glob("*/*.md")):
        text = f.read_text(encoding="utf-8")
        m = re.search(r"^##\s+Disease\s*\n(.+)$", text, re.M)
        disease = (m.group(1).strip() if m else f.stem.replace("_", " ")).lower()
        if f.stem == "healthy" or disease == "healthy":
            continue
        pairs.append((f.parent.name, re.sub(r"\s*\(.*?\)", "", disease)))
    return pairs


def split_templates(templates, rng):
    t = templates[:]
    rng.shuffle(t)
    return {"train": t[:8], "val": t[8:10], "test": t[10:]}


def noise(s, rng):
    r = rng.random()
    if r < 0.12 and len(s) > 6:  # one-character typo
        i = rng.randrange(len(s))
        s = s[:i] + s[i].translate(TYPOS) + s[i + 1:]
    elif r < 0.2:
        s = s + rng.choice([" please", " thanks", "?", " ?", " help"])
    return s


def main():
    rng = random.Random(SEED)
    pairs = kb_slots()
    crops = sorted({c for c, _ in pairs})
    rows = []
    for intent, temps in TEMPLATES.items():
        assert len(temps) == 12, (intent, len(temps))
        parts = split_templates(temps, rng)
        for split, tl in parts.items():
            n_per = {"train": 14, "val": 10, "test": 14}[split]
            for t in tl:
                for _ in range(n_per):
                    c, d = rng.choice(pairs)
                    c_name = rng.choice(CROP_ALIASES.get(c, [c]))
                    if intent == "LIST_DISEASES":
                        c_name = rng.choice(CROP_ALIASES.get(rng.choice(crops), [c]))
                    text = t.format(c=c_name, d=d, cd=f"{c_name} {d}")
                    if split == "train":
                        text = noise(text, rng)
                    rows.append({"text": text, "intent": intent, "split": split, "template": t})
    oos = OUT_OF_SCOPE[:]
    rng.shuffle(oos)
    for split, items, rep in (("train", oos[:26], 6), ("val", oos[26:33], 6), ("test", oos[33:], 6)):
        for s in items:
            for _ in range(rep):
                rows.append({"text": noise(s, rng) if split == "train" else s, "intent": "OUT_OF_SCOPE", "split": split, "template": s})
    rng.shuffle(rows)
    # sanity: no template appears in two splits
    tmpl_splits = {}
    for r in rows:
        tmpl_splits.setdefault(r["template"], set()).add(r["split"])
    assert all(len(s) == 1 for s in tmpl_splits.values()), "template leaked across splits"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "intent_corpus.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    meta = {"provenance": "SYNTHETIC: hand-written phrasing templates x crop/disease names from the project knowledge base. "
                          "NOT KCC data, NOT real user questions.",
            "seed": SEED, "split_unit": "phrasing template (val/test templates never appear in train)",
            "rows": len(rows), "per_split": counts, "n_intents": len(TEMPLATES) + 1,
            "crop_disease_pairs_from_kb": len(pairs)}
    json.dump(meta, open(OUT_DIR / "corpus_meta.json", "w"), indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
