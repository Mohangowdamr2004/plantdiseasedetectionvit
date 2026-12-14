"""
disease_links.py
----------------
"Read more about this disease": the external page that belongs to a detected crop + condition.  Purely a lookup keyed by the predicted class (it never influences a
prediction) over backend/disease_links.json, which scripts/build_disease_links.py builds from the project's recorded sources (backend/kb_sources.json) and live-checks.

Rules enforced here (and tested for all 36 classes):
  * every URL is https, has a host, no credentials / control characters / whitespace, and its host is one of the hosts recorded in the data file (an allow-list);
  * the primary link is the best DISEASE-SPECIFIC page: pages whose text the project read in full and that answered the live check come first; a page that merely refuses
    automated clients (HTTP 403) comes after those; a page that did not answer is never offered;
  * when no disease-specific page can be offered (all 12 "healthy" classes, or a class without a usable page) the link is a SEARCH page with the crop and condition pre-filled,
    and it is labelled as a search, never as the disease page;
  * the source name and how the link was verified are always returned, so the interface can say where the user is being sent.
"""

import json
import re
from pathlib import Path
from urllib.parse import quote_plus, urlsplit

_BAD = re.compile(r"[\s\x00-\x1f\x7f<>\"'\\]")


def safe_external_url(url, allowed_hosts=None):
    """-> the URL when it is a safe external link, otherwise None. https only; no credentials; no whitespace / control / quote characters; host in `allowed_hosts` when given."""
    if not isinstance(url, str) or not url or len(url) > 2000 or _BAD.search(url):
        return None
    try:
        p = urlsplit(url)
        host = (p.hostname or "").lower()
        port = p.port
    except ValueError:
        return None
    if p.scheme != "https" or not host or "." not in host or p.username or p.password or port not in (None, 443):
        return None
    if allowed_hosts is not None and not any(host == h or host.endswith("." + h) for h in allowed_hosts):
        return None
    return url


def _rank(src):
    """lower = better. page_read + answered the live check first; refuses automated clients next; unreachable pages are excluded by the caller."""
    st = (src.get("live_check") or {}).get("status")
    reachable = isinstance(st, int) and 200 <= st < 300
    blocked = st == 403
    pdf = src["url"].lower().split("?")[0].endswith(".pdf")
    read = src.get("verification") == "page_read"
    return (0 if reachable else 1, 0 if read else 1, 1 if pdf else 0)


def _usable(src):
    st = (src.get("live_check") or {}).get("status")
    return isinstance(st, int) and (200 <= st < 300 or st == 403)


class DiseaseLinks:
    def __init__(self, data_file):
        self.data = json.load(open(Path(data_file), encoding="utf-8"))
        self.search = self.data.get("search", {})
        hosts = {urlsplit(t["url"]).hostname for t in self.search.values()}
        for e in self.data["classes"].values():
            hosts |= {urlsplit(s["url"]).hostname for s in e["sources"]}
        self.allowed_hosts = sorted(h for h in hosts if h)

    def labels(self):
        return list(self.data["classes"])

    def _search_link(self, key, query, label):
        t = self.search[key]
        url = safe_external_url(t["url"].format(q=quote_plus(query)), self.allowed_hosts)
        return None if url is None else {"label": label, "url": url, "source": t["publisher"], "kind": "search", "verification": "search_page",
                                         "verification_text": "A search page with the crop and condition already filled in. It is not a page about this one disease.",
                                         "link_checked": bool(t.get("checked"))}

    def for_label(self, raw_label):
        e = self.data["classes"].get(raw_label)
        if e is None:
            return None
        crop, disease, healthy = e["crop"], e["disease"], e["is_healthy"]
        pages = []
        for s in sorted((s for s in e["sources"] if _usable(s)), key=_rank):
            url = safe_external_url(s["url"], self.allowed_hosts)
            if url is None:
                continue
            st = (s.get("live_check") or {}).get("status")
            read = s.get("verification") == "page_read"
            pages.append({"label": f"{s['title']}", "url": url, "source": s["publisher"], "kind": "disease_page", "verification": s["verification"],
                          "verification_text": ("The project read this page in full and compared it with its knowledge base (2026-11-16)." if read else
                                                "The project located this page but could not read its text."),
                          "link_checked": isinstance(st, int) and 200 <= st < 300,
                          "link_check_text": ("The page answered an automated check on " + s["live_check"]["date"] + "." if isinstance(st, int) and 200 <= st < 300 else
                                              "The site refuses automated checks (HTTP 403); the page itself is expected to open in a normal browser.")})
        query = f"{crop} plant care and growing guide" if healthy else f"{crop} {disease}"
        searches = [x for x in (self._search_link("cabi", query, f"Search CABI PlantwisePlus for {crop} — {disease}" if not healthy else f"Search CABI PlantwisePlus for {crop}"),
                                self._search_link("cornell", query, f"Search Cornell CALS for {crop} — {disease}" if not healthy else f"Search Cornell CALS for {crop} care"),
                                self._search_link("ucipm", query, f"Search UC IPM for {crop} — {disease}" if not healthy else f"Search UC IPM for {crop}")) if x]
        if pages:
            primary, rest = pages[0], pages[1:] + searches
            kind = "disease_page"
        else:
            # the search provider whose template the build script could actually test comes first
            ordered = sorted(searches, key=lambda s: 0 if s["link_checked"] else 1)
            primary, rest = ordered[0], ordered[1:]
            kind = "search"
        if kind == "disease_page":
            button = "Read more about this disease"
        elif healthy:
            button = f"Find {crop} care guides"
        else:
            button = "Search for this disease"
        return {"available": True, "raw_label": raw_label, "crop": crop, "disease": disease, "is_healthy": healthy, "kind": kind, "button_label": button, "primary": primary,
                "alternatives": rest[:4],
                "note": ("Links go to independent third-party sites and open in a new tab. Plantify does not control their content." +
                         ("" if kind == "disease_page" else " No disease-specific page is recorded for this class, so the button opens a search with the crop and condition filled in."))}
