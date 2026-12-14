"""
Live-checks every external page listed under '## Sources' in backend/care_knowledge/*.md (status + page <title>) and writes backend/care_knowledge/_source_check.json.
The assistant only offers a care-guide link whose check is recorded there as answered (HTTP 2xx) - or as 403 (the site refuses automated clients).

    .venv-1\\Scripts\\python.exe scripts\\check_care_sources.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.care_knowledge import parse_docs  # noqa: E402

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=25, context=ssl.create_default_context()) as r:
            body = r.read(200000).decode("utf-8", "replace")
            m = re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I)
            return {"status": r.status, "title": re.sub(r"\s+", " ", m.group(1)).strip()[:160] if m else None}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "title": None}
    except Exception as e:  # noqa: BLE001
        return {"status": None, "error": type(e).__name__, "title": None}


def main():
    d = ROOT / "backend" / "care_knowledge"
    urls = {}
    for doc in parse_docs(d / "care_guides.md"):
        for s in doc["sources"]:
            urls.setdefault(s["url"], []).append(doc["id"])
    out, today = {}, date.today().isoformat()
    for i, u in enumerate(sorted(urls), 1):
        out[u] = {**fetch(u), "date": today, "used_by": urls[u]}
        print(f"[{i}/{len(urls)}] {out[u]['status']}  {u}  |  {out[u].get('title')}")
        time.sleep(0.4)
    json.dump(out, open(d / "_source_check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
