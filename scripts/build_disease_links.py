"""
Builds backend/disease_links.json: one entry per supported class (the 36 classes of ml/data/class_mapping.json) with the disease-information page the
"Read more about this disease" button opens.

Nothing here is invented. Every URL comes from backend/kb_sources.json (pages that the project located and, where the verification field says so, read in full), and every URL is
live-checked by this script (HTTP status recorded with the date). Search pages are built from a fixed template with the crop and disease name filled in.

    .venv-1\\Scripts\\python.exe scripts\\build_disease_links.py            # rebuild + live check (needs internet)
    .venv-1\\Scripts\\python.exe scripts\\build_disease_links.py --offline  # rebuild without checking (keeps earlier check results where the URL is unchanged)
"""

import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.knowledge_base import LABEL_TO_DOC  # noqa: E402
from ml.common.labels import parse_label  # noqa: E402

OUT = ROOT / "backend" / "disease_links.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
# Search templates: {q} is the URL-encoded "<crop> <disease>" query.  `checked` says whether this script could verify the template (CABI blocks automated clients).
SEARCH = {
    "cornell": {"publisher": "Cornell CALS", "url": "https://cals.cornell.edu/search?search_api_fulltext={q}", "checked": True},
    "ucipm": {"publisher": "UC IPM (University of California)", "url": "https://ipm.ucanr.edu/search/?q={q}", "checked": True},
    "cabi": {"publisher": "CABI PlantwisePlus Knowledge Bank", "url": "https://www.cabidigitallibrary.org/action/doSearch?AllField={q}", "checked": False,
             "note": "the site refuses automated checks (HTTP 403), so this search link could not be tested by the build script"},
}
GENERIC_PATH = re.compile(r"/(disease-factsheets|diseases?|plant-diseases|pest-management)/?$")


def is_generic(url):
    """A listing / index page is not a page about THIS disease."""
    return bool(GENERIC_PATH.search(urlsplit(url).path))


def verification_level(text):
    t = (text or "").lower()
    if t.startswith("full page text read") or t.startswith("full text of"):
        return "page_read"
    return "listed"


def check(url):
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=25, context=ctx) as r:
            return {"status": r.status, "final_url": r.geturl()}
    except urllib.error.HTTPError as e:
        return {"status": e.code}
    except Exception as e:  # noqa: BLE001
        return {"status": None, "error": type(e).__name__}


def main(offline=False):
    src = json.load(open(ROOT / "backend" / "kb_sources.json", encoding="utf-8"))["by_label"]
    old = {}
    if OUT.is_file():
        for lab, e in json.load(open(OUT, encoding="utf-8"))["classes"].items():
            for s in e.get("sources", []):
                old[s["url"]] = s.get("live_check")
    classes = {}
    for label in LABEL_TO_DOC:
        info = parse_label(label)
        entry = {"crop": info["plant"], "disease": info["disease"], "is_healthy": bool(info["is_healthy"]), "sources": []}
        if not info["is_healthy"]:
            for s in (src.get(label) or {}).get("sources", []):
                if is_generic(s["url"]):
                    continue
                entry["sources"].append({"publisher": s["publisher"], "title": s["title"], "url": s["url"], "verification": verification_level(s.get("verification")),
                                         "verification_note": s.get("verification"), "live_check": old.get(s["url"])})
        classes[label] = entry
    if not offline:
        urls = sorted({s["url"] for e in classes.values() for s in e["sources"]})
        today = date.today().isoformat()
        res = {}
        for i, u in enumerate(urls, 1):
            res[u] = {**check(u), "date": today}
            print(f"[{i}/{len(urls)}] {res[u].get('status')}  {u}")
            time.sleep(0.4)
        for e in classes.values():
            for s in e["sources"]:
                s["live_check"] = res[s["url"]]
        for k, t in SEARCH.items():
            if t["checked"]:
                r = check(t["url"].format(q="tomato+early+blight"))
                print("search template", k, r.get("status"))
                t["live_check"] = {**r, "date": today}
    json.dump({"_note": "Built by scripts/build_disease_links.py from backend/kb_sources.json. verification='page_read': the page text was read in full and compared with the knowledge base (2026-11-16); "
                        "'listed': the page was located by search but its text could not be read by the project. live_check is the HTTP status of an automated request on the date shown "
                        "(403 means the site refuses automated clients, not that the page is missing).",
               "search": SEARCH, "classes": classes}, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", OUT, len(classes), "classes")


if __name__ == "__main__":
    main(offline="--offline" in sys.argv)
