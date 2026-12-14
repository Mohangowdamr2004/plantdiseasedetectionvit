"""
assistant_tools.py
------------------
The assistant's read-only access to the AUTHENTICATED user's own Plantify records (profile, preferences, saved detections).

SAFETY RULES (tested in tests/test_v7_insights_assistant.py):
  * `uid` is the session's user id, passed by the route. It is never taken from the question text, and every SQL statement binds it as `user_id = ?`.
  * Nothing is invented: every number, name and date in an answer comes from a query result; when a table has no matching rows the answer says so.
  * Advice sentences are either verbatim knowledge-base text (cited by document + section) or fixed statements that restate a counted fact ("3 of 8 photographs were rejected").
  * Nothing here runs a model, writes to the database, or reads another user's rows.
"""

import json
import re
import statistics
import time
from datetime import datetime

TIER_LABEL = {"CONFIRMED": "Confirmed", "PROBABLE": "Probable", "UNCERTAIN": "Uncertain", "UNSUPPORTED": "Possibly unsupported", "UNSUITABLE": "Unsuitable image",
              "SINGLE_MODEL": "Single model"}
ROLE_LABEL = {"farmer": "Farmer / grower", "student": "Student", "researcher": "Researcher", "professional": "Agricultural professional", "general": "General interest"}
DAY = 86400


def fmt_when(ts):
    return datetime.fromtimestamp(ts).strftime("%d %b %Y, %H:%M")


def fmt_day(ts):
    return datetime.fromtimestamp(ts).strftime("%d %b %Y")


def pct(v, d=0):
    return "n/a" if v is None else f"{100 * v:.{d}f}%"


def plural(n, one, many=None):
    return f"{n} {one if n == 1 else (many or one + 's')}"


class PersonalTools:
    def __init__(self, auth, kb=None, guidance=None):
        self.db, self.users, self.data = auth.db, auth.users, auth.data
        self.kb, self.guidance = kb, guidance

    # ------------------------------------------------------------------ raw, user-scoped reads
    def rows(self, uid, since=None, until=None, crop=None):
        where, args = ["user_id=?"], [uid]
        if since is not None:
            where.append("created_at>=?"), args.append(since)
        if until is not None:
            where.append("created_at<?"), args.append(until)
        if crop:
            where.append("lower(crop)=lower(?)"), args.append(crop)
        with self.db.read() as c:
            rs = c.execute(f"SELECT id, created_at, crop, disease, raw_label, is_healthy, tier, fused_confidence FROM user_predictions WHERE {' AND '.join(where)} ORDER BY created_at DESC", args).fetchall()
        return [{"id": r["id"], "created_at": r["created_at"], "crop": r["crop"], "disease": r["disease"], "raw_label": r["raw_label"],
                 "is_healthy": None if r["is_healthy"] is None else bool(r["is_healthy"]), "tier": r["tier"], "confidence": r["fused_confidence"]} for r in rs]

    def crops_in_history(self, uid):
        with self.db.read() as c:
            return [r[0] for r in c.execute("SELECT DISTINCT crop FROM user_predictions WHERE user_id=? AND crop IS NOT NULL ORDER BY crop", (uid,))]

    @staticmethod
    def name(r):
        if not r["crop"]:
            return "Unsuitable photograph (no crop identified)"
        return f"{r['crop']} — {'healthy' if r['is_healthy'] else r['disease']}"

    @staticmethod
    def line(r):
        return f"{PersonalTools.name(r)} · {TIER_LABEL.get(r['tier'], r['tier'])}" + (f" · {pct(r['confidence'])}" if r["confidence"] is not None else "") + f" · {fmt_when(r['created_at'])}"

    @staticmethod
    def link(r, label=None):
        return {"label": label or f"Open report: {PersonalTools.name(r)} ({fmt_day(r['created_at'])})", "to": f"/history/{r['id']}"}

    # ------------------------------------------------------------------ result helpers
    @staticmethod
    def _out(answer, actions=None, data=None, document=None, notes=None):
        return {"answer": answer, "actions": actions or [], "data": data, "document": document, "notes": notes or []}

    NONE_YET = ("You have no saved detections{scope} yet, so there is nothing to summarise. Analyse a leaf photograph while signed in and the result is saved to your history "
                "automatically.")

    # ------------------------------------------------------------------ profile / settings
    def profile(self, uid):
        u = self.users.serialize(uid)
        p, comp = u["profile"], u["profile_completion"]
        loc = ", ".join(x for x in (p["district"], p["state"], p["country"]) if x)
        lines = ["Here is what your Plantify profile contains:",
                 f"- **Name:** {u['full_name']}", f"- **Username:** @{u['username']}", f"- **Email:** {u['email'] or 'not set'}",
                 f"- **Member since:** {fmt_day(u['created_at'])}",
                 f"- **Farming role:** {ROLE_LABEL.get(p['farming_role'], 'not set')}", f"- **Location:** {loc or 'not set'}", f"- **Language:** {p['language']}",
                 f"- **Preferred crops:** {', '.join(p['preferred_crops']) if p['preferred_crops'] else 'none selected'}",
                 f"- **Profile completion:** {comp['percent']}%" + (f" (missing: {', '.join(comp['missing'])})" if comp["missing"] else "")]
        return self._out("\n".join(lines), [{"label": "Edit profile", "to": "/profile"}], {"profile_completion": comp["percent"]})

    def settings(self, uid):
        u = self.users.serialize(uid)
        pr = u["preferences"]
        lines = ["Your current settings:",
                 f"- **Theme:** {pr['theme']}", f"- **Keep analysed photographs:** {'on' if pr['retain_images'] else 'off'}" +
                 (" (photographs are stored only when you ask for it on an analysis)" if pr["retain_images"] else " (only the result is saved, not the photograph)"),
                 f"- **Notifications:** {'on' if pr['notifications'] else 'off'}", f"- **Language:** {pr['language']}"]
        return self._out("\n".join(lines), [{"label": "Open settings", "to": "/settings"}])

    # ------------------------------------------------------------------ counts and lists
    def count(self, uid, since=None, label=""):
        rs = self.rows(uid, since=since)
        if not rs:
            return self._out(self.NONE_YET.format(scope=f" {label}" if label else ""), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        conf = [r for r in rs if r["tier"] == "CONFIRMED"]
        healthy = sum(1 for r in conf if r["is_healthy"])
        dis = len(conf) - healthy
        unsuit = sum(1 for r in rs if r["tier"] == "UNSUITABLE")
        other = len(rs) - len(conf) - unsuit
        lines = [f"You have **{plural(len(rs), 'saved detection')}**{(' ' + label) if label else ''}.",
                 f"- **Confirmed:** {len(conf)} ({healthy} healthy, {dis} with a disease)",
                 f"- **Not confirmed** (probable, uncertain, unsupported or single-model): {other}",
                 f"- **Unsuitable photographs** (rejected before any diagnosis): {unsuit}",
                 f"- **First:** {fmt_day(rs[-1]['created_at'])} · **Latest:** {fmt_day(rs[0]['created_at'])}"]
        return self._out("\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"total": len(rs), "confirmed": len(conf), "healthy": healthy, "disease": dis, "unsuitable": unsuit})

    def latest(self, uid):
        rs = self.rows(uid)
        if not rs:
            return self._out(self.NONE_YET.format(scope=""), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        r = rs[0]
        lines = ["Your latest detection:", f"- **Result:** {self.name(r)}", f"- **Outcome:** {TIER_LABEL.get(r['tier'], r['tier'])}",
                 f"- **Confidence:** {pct(r['confidence'], 1)}" if r["confidence"] is not None else "- **Confidence:** none (no diagnosis was made)", f"- **When:** {fmt_when(r['created_at'])}"]
        if r["tier"] not in ("CONFIRMED", "UNSUITABLE"):
            lines.append("This result is not confirmed, so treat it as a lead, not a diagnosis.")
        return self._out("\n".join(lines), [self.link(r, "Open this report")], {"id": r["id"]})

    def listing(self, uid, since=None, label="", n=6):
        rs = self.rows(uid, since=since)
        if not rs:
            return self._out(self.NONE_YET.format(scope=f" {label}" if label else ""), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        shown = rs[:n]
        lines = [f"Your {'most recent ' if len(rs) > n else ''}{plural(len(shown), 'detection')}" + (f" (of {len(rs)} {label})" if len(rs) > n else f" {label}") + ":"] + [f"- {self.line(r)}" for r in shown]
        return self._out("\n".join(lines), [self.link(r) for r in shown[:5]] + [{"label": "See all in my history", "to": "/history"}], {"total": len(rs), "shown": len(shown)})

    def diseases(self, uid, since=None, label=""):
        rs = [r for r in self.rows(uid, since=since) if r["is_healthy"] is False]
        if not rs:
            allrows = self.rows(uid, since=since)
            if not allrows:
                return self._out(self.NONE_YET.format(scope=f" {label}" if label else ""), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
            return self._out(f"None of your {plural(len(allrows), 'saved detection')}{(' ' + label) if label else ''} named a disease: they are healthy results, unsuitable photographs or results that did not "
                             "name a condition.", [{"label": "Open my analytics", "to": "/analytics"}], {"diseases": 0})
        agg = {}
        for r in rs:
            e = agg.setdefault((r["crop"], r["disease"]), {"confirmed": 0, "unconfirmed": 0, "last": 0})
            e["confirmed" if r["tier"] == "CONFIRMED" else "unconfirmed"] += 1
            e["last"] = max(e["last"], r["created_at"])
        order = sorted(agg.items(), key=lambda kv: (-(kv[1]["confirmed"] + kv[1]["unconfirmed"]), kv[0]))
        lines = [f"Conditions named in your detections{(' ' + label) if label else ''}:"]
        for (crop, dis), e in order:
            parts = [f"{e['confirmed']} confirmed"] if e["confirmed"] else []
            if e["unconfirmed"]:
                parts.append(f"{e['unconfirmed']} not confirmed")
            lines.append(f"- **{crop} — {dis}:** {', '.join(parts)} (latest {fmt_day(e['last'])})")
        lines.append("\"Not confirmed\" means a possible condition that Plantify did not confirm; it is not a diagnosis.")
        return self._out("\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"conditions": len(order)})

    def top_crop(self, uid, since=None, label=""):
        rs = [r for r in self.rows(uid, since=since) if r["crop"]]
        if not rs:
            return self._out(self.NONE_YET.format(scope=f" {label}" if label else "") if not self.rows(uid, since=since) else
                             "None of your saved detections identified a crop (the photographs were unsuitable).", [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        cnt = {}
        for r in rs:
            cnt[r["crop"]] = cnt.get(r["crop"], 0) + 1
        order = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        top = order[0]
        tie = [c for c, n in order if n == top[1]]
        head = (f"**{top[0]}** has the most detections ({top[1]} of {len(rs)} that named a crop)." if len(tie) == 1 else
                f"**{', '.join(tie)}** are tied for the most detections ({top[1]} each, of {len(rs)} that named a crop).")
        lines = [head + (f" {label}" if label else "")] + [f"- {c}: {n}" for c, n in order[:8]]
        return self._out("\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"top": tie})

    # ------------------------------------------------------------------ comparison / monitoring
    def compare_windows(self, uid, days=30):
        now = time.time()
        rec = self.rows(uid, since=now - days * DAY)
        prev = self.rows(uid, since=now - 2 * days * DAY, until=now - days * DAY)
        if not rec and not prev:
            return self._out(self.NONE_YET.format(scope=f" in the last {2 * days} days"), [{"label": "Analyse a leaf", "to": "/detect"}], {"recent": 0, "previous": 0})

        def stats(rs):
            conf = [r for r in rs if r["tier"] == "CONFIRMED"]
            vals = [r["confidence"] for r in rs if r["confidence"] is not None]
            dis = [r for r in conf if r["is_healthy"] is False]
            return {"n": len(rs), "confirmed": len(conf), "disease": len(dis), "healthy": len(conf) - len(dis), "unsuitable": sum(1 for r in rs if r["tier"] == "UNSUITABLE"),
                    "mean_conf": statistics.fmean(vals) if vals else None, "crops": sorted({r["crop"] for r in rs if r["crop"]}), "diseases": sorted({f"{r['crop']} — {r['disease']}" for r in dis})}
        a, b = stats(rec), stats(prev)

        def row(label, k, f=str):
            return f"- **{label}:** {f(a[k])} in the last {days} days vs {f(b[k])} in the {days} days before"
        lines = [f"Your last {days} days compared with the {days} days before that:", row("Detections", "n"), row("Confirmed disease results", "disease"), row("Confirmed healthy results", "healthy"),
                 row("Unsuitable photographs", "unsuitable"), row("Average confidence score", "mean_conf", lambda v: pct(v, 1))]
        new = [d for d in a["diseases"] if d not in b["diseases"]]
        gone = [d for d in b["diseases"] if d not in a["diseases"]]
        if new:
            lines.append(f"- **New in the recent period:** {', '.join(new)}")
        if gone:
            lines.append(f"- **Not seen again in the recent period:** {', '.join(gone)}")
        if not a["n"]:
            lines.append(f"You have no detections in the last {days} days, so there is nothing recent to compare.")
        if not b["n"]:
            lines.append(f"You have no detections in the {days} days before, so these figures have nothing to be compared with yet.")
        lines.append("Counts depend on how many photographs you took in each period; a difference is not by itself an improvement or a worsening of your plants.")
        return self._out("\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"recent": a, "previous": b})

    def compare_latest(self, uid):
        rs = self.rows(uid)
        if len(rs) < 2:
            return self._out("You need at least two saved detections to compare the latest with an earlier one." + ("" if rs else " You have none yet."), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": len(rs)})
        r = rs[0]
        prev = next((x for x in rs[1:] if x["crop"] and x["crop"] == r["crop"]), rs[1])
        same = prev["crop"] == r["crop"] and r["crop"]
        lines = [f"Latest detection vs {'the previous one for the same crop' if same else 'the one before it'}:", f"- **Latest:** {self.line(r)}", f"- **Earlier:** {self.line(prev)}"]
        if same and r["confidence"] is not None and prev["confidence"] is not None:
            lines.append(f"- **Confidence change:** {pct(prev['confidence'], 1)} → {pct(r['confidence'], 1)} (a model score, not a measure of plant health)")
        if same and r["disease"] != prev["disease"]:
            lines.append("The named condition differs between the two photographs; they may show different plants or leaves.")
        return self._out("\n".join(lines), [self.link(r, "Open latest report"), self.link(prev, "Open earlier report")], {"latest": r["id"], "earlier": prev["id"]})

    def monitor(self, uid, days=60):
        rs = self.rows(uid, since=time.time() - days * DAY)
        if not rs:
            return self._out(self.NONE_YET.format(scope=f" in the last {days} days"), [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        by = {}
        for r in rs:
            if not r["crop"]:
                continue
            e = by.setdefault(r["crop"], {"conf_dis": 0, "unconf_dis": 0, "unsuit": 0, "n": 0, "last": 0, "diseases": {}})
            e["n"] += 1
            e["last"] = max(e["last"], r["created_at"])
            if r["is_healthy"] is False:
                e["conf_dis" if r["tier"] == "CONFIRMED" else "unconf_dis"] += 1
                e["diseases"][r["disease"]] = e["diseases"].get(r["disease"], 0) + 1
        flagged = sorted(((c, e) for c, e in by.items() if e["conf_dis"] or e["unconf_dis"] >= 2), key=lambda ce: (-(ce[1]["conf_dis"] * 2 + ce[1]["unconf_dis"]), ce[0]))
        if not flagged:
            return self._out(f"In the last {days} days none of your {plural(len(rs), 'detection')} named a confirmed disease, and no crop had repeated unconfirmed disease guesses, so the records do "
                             "not point to a plant that needs extra attention. Keep up your regular checks.", [{"label": "Open my analytics", "to": "/analytics"}], {"flagged": []})
        lines = [f"Based on your detections in the last {days} days, these crops deserve closer monitoring:"]
        for c, e in flagged[:5]:
            ds = ", ".join(f"{d} ×{n}" for d, n in sorted(e["diseases"].items(), key=lambda kv: -kv[1]))
            lines.append(f"- **{c}:** {e['conf_dis']} confirmed and {e['unconf_dis']} unconfirmed disease result(s) — {ds}; latest {fmt_day(e['last'])}")
        lines.append("This is a monitoring suggestion drawn from your own counts, not a diagnosis. Re-photograph the affected plants, check the undersides of leaves and compare with your earlier reports.")
        return self._out("\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"flagged": [c for c, _ in flagged]})

    # ------------------------------------------------------------------ recommendations
    def _kb_text(self, raw_label, section):
        if not self.kb or not raw_label:
            return None, None
        doc = self.kb.doc_for_label(raw_label)
        t = self.kb.section(doc, section) if doc else ""
        return (t, f"legacy_flask_app/knowledge_base/{doc}") if t and t.strip().upper() != "N/A" else (None, None)

    def recommendations(self, uid, days=90):
        """-> (list of {title, because, text, source}, rows used). Every item states the counted fact it is based on."""
        rs = self.rows(uid, since=time.time() - days * DAY)
        prof = self.users.serialize(uid)["profile"]
        recs, n = [], len(rs)
        if not n:
            return recs, rs
        unsuit = [r for r in rs if r["tier"] == "UNSUITABLE"]
        unconf = [r for r in rs if r["tier"] in ("UNCERTAIN", "UNSUPPORTED")]
        if unsuit and len(unsuit) / n >= 0.2:
            tip = (self.guidance.section_text("How to take a suitable photo") if self.guidance and getattr(self.guidance, "sections", None) and self.guidance.sections.get("How to take a suitable photo") else None)
            recs.append({"title": "Improve your photographs", "because": f"{len(unsuit)} of your {n} detections in the last {days} days were rejected as unsuitable photographs.",
                         "text": tip or "Take a sharp, well-lit, close photograph of a single leaf.", "source": "backend/guidance/image_capture.md" if tip else None})
        if unconf and len(unconf) / n >= 0.3:
            recs.append({"title": "Retake photographs that were not confirmed", "because": f"{len(unconf)} of your {n} detections were uncertain or possibly unsupported.",
                         "text": "Take several clear close-up photographs in daylight: the upper and lower surface of one or two affected leaves, each filling most of the frame, plus one of the whole plant. "
                                 "Do not choose a chemical product on the basis of an unconfirmed result.", "source": "Plantify safe-care guidance"})
        rec_dis = {}
        for r in rs:
            if r["tier"] == "CONFIRMED" and r["is_healthy"] is False:
                rec_dis.setdefault(r["raw_label"], []).append(r)
        for raw, items in sorted(rec_dis.items(), key=lambda kv: -len(kv[1]))[:2]:
            r0 = items[0]
            prev, src = self._kb_text(raw, "Prevention")
            watch, src2 = self._kb_text(raw, "Warning Signs")
            body = (f"Prevention (knowledge base, verbatim):\n{prev}" if prev else "") + (f"\n\nWarning signs (knowledge base, verbatim):\n{watch}" if watch else "")
            recs.append({"title": f"{r0['crop']} — {r0['disease']}: " + ("prevention for a recurring problem" if len(items) >= 2 else "follow-up"),
                         "because": f"{plural(len(items), 'confirmed detection')} of this condition in the last {days} days (latest {fmt_day(items[0]['created_at'])}).",
                         "text": body or "The knowledge base has no prevention text for this condition; ask a local extension service.", "source": src or src2})
        listed = set(prof["preferred_crops"])
        seen = {r["crop"] for r in rs if r["crop"]}
        missing = sorted(c for c in listed if c not in seen)
        if missing:
            recs.append({"title": "Check the crops you care about", "because": f"Your profile lists {', '.join(missing)}, but none of your last-{days}-day detections is for them.",
                         "text": "Photograph a leaf of each of these crops now and then so problems are caught early.", "source": None})
        if not rec_dis and not unsuit and not unconf:
            recs.append({"title": "Keep up your routine", "because": f"None of your {n} detections in the last {days} days named a confirmed disease or was unclear.",
                         "text": "Keep inspecting plants weekly (including the undersides of leaves), water at the base, keep the area clean of fallen leaves and fruit. Ask me about \"keeping plants healthy\" for the care checklist.", "source": None})
        if prof.get("country") is None and any(r["tier"] == "CONFIRMED" and r["is_healthy"] is False for r in rs):
            recs.append({"title": "Add your country to your profile", "because": "Disease-management advice and the products allowed for it differ by country, and your profile has no country.",
                         "text": "Product choice and rules are local: follow the product label and ask a local extension service. Plantify gives no dosages.", "source": None})
        return recs, rs

    def improve(self, uid):
        recs, rs = self.recommendations(uid)
        if not rs:
            return self._out(self.NONE_YET.format(scope=" in the last 90 days") + " Recommendations are drawn from your own detection history, so there is nothing to base them on yet.",
                             [{"label": "Analyse a leaf", "to": "/detect"}], {"recommendations": 0})
        lines = [f"Suggestions based on your {plural(len(rs), 'detection')} in the last 90 days:"]
        for i, r in enumerate(recs, 1):
            lines += [f"**{i}. {r['title']}**", f"Why: {r['because']}", r["text"]]
        lines.append("These suggestions come from your saved records and the Plantify knowledge base. They are not a diagnosis; follow product labels and local extension advice.")
        return self._out("\n\n".join(lines), [{"label": "Open my analytics", "to": "/analytics"}], {"recommendations": len(recs)})

    # ------------------------------------------------------------------ report
    def report(self, uid, since=None, label="", crop=None, full=True):
        u = self.users.serialize(uid)
        rs = self.rows(uid, since=since, crop=crop)
        scope = (f"{crop} " if crop else "") + label
        if not rs:
            return self._out(self.NONE_YET.format(scope=f" for {scope.strip()}" if scope.strip() else "") + " A report needs saved detections to draw on.", [{"label": "Analyse a leaf", "to": "/detect"}], {"total": 0})
        conf = [r for r in rs if r["tier"] == "CONFIRMED"]
        healthy = sum(1 for r in conf if r["is_healthy"])
        dis = [r for r in conf if r["is_healthy"] is False]
        unsuit = sum(1 for r in rs if r["tier"] == "UNSUITABLE")
        unconf = len(rs) - len(conf) - unsuit
        vals = [r["confidence"] for r in rs if r["confidence"] is not None]
        today = datetime.now().strftime("%Y-%m-%d")
        sec = []
        sec.append(("Overview", [f"Prepared for {u['full_name']} on {fmt_day(time.time())}." + (f" Scope: {scope.strip()}." if scope.strip() else " Scope: all saved detections."),
                                 f"{plural(len(rs), 'detection')} between {fmt_day(rs[-1]['created_at'])} and {fmt_day(rs[0]['created_at'])}."]))
        sec.append(("Outcomes", [f"Confirmed healthy: {healthy}", f"Confirmed with a disease: {len(dis)}", f"Not confirmed (probable, uncertain, unsupported, single-model): {unconf}",
                                 f"Unsuitable photographs: {unsuit}"] + ([f"Average confidence score: {pct(statistics.fmean(vals), 1)} (median {pct(statistics.median(vals), 1)})"] if vals else [])))
        cc = {}
        for r in rs:
            if r["crop"]:
                cc[r["crop"]] = cc.get(r["crop"], 0) + 1
        if cc:
            sec.append(("Crops", [f"{c}: {n}" for c, n in sorted(cc.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]))
        dc = {}
        for r in rs:
            if r["is_healthy"] is False:
                e = dc.setdefault((r["crop"], r["disease"]), [0, 0])
                e[0 if r["tier"] == "CONFIRMED" else 1] += 1
        if dc:
            sec.append(("Conditions named", [f"{c} — {d}: {a} confirmed, {b} not confirmed" for (c, d), (a, b) in sorted(dc.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:10]]))
        sec.append(("Recent detections", [self.line(r) for r in rs[:8]]))
        if full:
            recs, _ = self.recommendations(uid)
            if recs:
                sec.append(("Recommendations", [f"{r['title']} — {r['because']}" for r in recs]))
        sec.append(("Limits of this report", ["Built only from your saved Plantify detections; photographs that were not saved are not included.",
                                               "Confidence is the system's score for a result, not accuracy and not severity. A result that is not confirmed is a lead, not a diagnosis.",
                                               "Plantify gives no chemical dosages; follow product labels and local extension advice."]))
        title = "Plantify plant-health report"
        shown = [f"**{title}**"]
        doc = [f"# {title}", ""]
        for h, items in sec:
            shown.append(f"**{h}**\n" + "\n".join(f"- {i}" for i in items) if h not in ("Overview",) else f"**{h}**\n" + "\n".join(items))
            doc += [f"## {h}", ""] + ([f"{i}" for i in items] if h == "Overview" else [f"- {i}" for i in items]) + [""]
        acts = [self.link(r) for r in rs[:4]] + [{"label": "Open my analytics", "to": "/analytics"}]
        return self._out("\n\n".join(shown), acts, {"total": len(rs)}, document={"filename": f"plantify-report-{today}.md", "text": "\n".join(doc)})

    # ------------------------------------------------------------------ what an optional external language model may be shown
    @staticmethod
    def _clean(s, n=60):
        """Free text from a profile field, reduced to letters, spaces and a few separators (it is placed in a prompt)."""
        return re.sub(r"[^A-Za-zÀ-ɏ .,'()-]", "", str(s or ""))[:n].strip() or None

    def llm_snapshot(self, uid, limit=15):
        """A compact, DE-IDENTIFIED summary of ONE user's own saved records, for the optional AI layer (only built when the operator enabled PLANTIFY_LLM_SHARE_USER_DATA).
        Contains no name, username, e-mail address, user id, prediction id, photograph or place smaller than a country. Every number is read from the user's rows (`uid` is the
        session's user; every query binds it). Returns (json_text, retrieved_sources) where the sources are verbatim knowledge-base passages for the user's recurring confirmed diseases."""
        u = self.users.serialize(uid)
        p, comp = u["profile"], u["profile_completion"]
        rs = self.rows(uid)
        now = time.time()
        conf = [r for r in rs if r["tier"] == "CONFIRMED"]
        healthy = sum(1 for r in conf if r["is_healthy"])
        unsuit = sum(1 for r in rs if r["tier"] == "UNSUITABLE")
        vals = [r["confidence"] for r in rs if r["confidence"] is not None]
        crops, conds = {}, {}
        for r in rs:
            if r["crop"]:
                crops[r["crop"]] = crops.get(r["crop"], 0) + 1
            if r["is_healthy"] is False:
                e = conds.setdefault(f"{r['crop']} - {r['disease']}", {"confirmed": 0, "not_confirmed": 0})
                e["confirmed" if r["tier"] == "CONFIRMED" else "not_confirmed"] += 1
        detections = []
        for i, r in enumerate(rs[:limit], 1):
            detections.append({"id": f"D{i}", "date": datetime.fromtimestamp(r["created_at"]).strftime("%Y-%m-%d"), "days_ago": int((now - r["created_at"]) // DAY),
                               "crop": r["crop"], "result": "healthy" if r["is_healthy"] else r["disease"], "outcome": TIER_LABEL.get(r["tier"], r["tier"]),
                               "confidence_percent": None if r["confidence"] is None else round(100 * r["confidence"], 1)})
        snap = {"profile": {"farming_role": ROLE_LABEL.get(p.get("farming_role")), "country": self._clean(p.get("country")), "language": self._clean(p.get("language"), 10),
                            "preferred_crops": [self._clean(c, 40) for c in (p.get("preferred_crops") or [])][:12], "profile_completion_percent": comp["percent"]},
                "totals": {"saved_detections": len(rs), "confirmed": len(conf), "confirmed_healthy": healthy, "confirmed_with_disease": len(conf) - healthy,
                           "not_confirmed": len(rs) - len(conf) - unsuit, "unsuitable_photographs": unsuit,
                           "average_confidence_percent": round(100 * statistics.fmean(vals), 1) if vals else None,
                           "first_detection": datetime.fromtimestamp(rs[-1]["created_at"]).strftime("%Y-%m-%d") if rs else None,
                           "latest_detection": datetime.fromtimestamp(rs[0]["created_at"]).strftime("%Y-%m-%d") if rs else None,
                           "in_last_7_days": sum(1 for r in rs if r["created_at"] >= now - 7 * DAY), "in_last_30_days": sum(1 for r in rs if r["created_at"] >= now - 30 * DAY),
                           "in_last_90_days": sum(1 for r in rs if r["created_at"] >= now - 90 * DAY)},
                "detections_per_crop": crops, "conditions_named": conds, f"latest_{limit}_detections_newest_first": detections,
                "note": "Confidence is a model score for one photograph, not accuracy or severity. Only 'Confirmed' outcomes are confirmed; the rest are leads."}
        sources = []
        try:
            recs, _ = self.recommendations(uid)
        except Exception:  # noqa: BLE001 - the snapshot is useful without the knowledge-base passages
            recs = []
        for rec in recs:
            if rec.get("source") and rec.get("text"):
                sources.append({"title": rec["title"], "origin": rec["source"], "because": rec["because"], "text": rec["text"][:2500]})
        return json.dumps(snap, ensure_ascii=False, separators=(",", ":")), sources[:3]
