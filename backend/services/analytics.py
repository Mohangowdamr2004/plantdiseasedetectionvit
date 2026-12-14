"""
analytics.py
------------
Detection-history analytics for ONE signed-in user: every figure is an aggregate over that user's own saved rows in `user_predictions` (user_id = the authenticated user, always
bound as a SQL parameter). Nothing is estimated, smoothed, sampled or invented; a range with no rows returns zeros and `has_data: false`, never a made-up series.

Meaning of the categories (stated in the response so the interface can repeat it):
  healthy / disease .... CONFIRMED results only (a probable / uncertain result is somebody's best guess, not a finding)
  not_confirmed ........ PROBABLE, UNCERTAIN, UNSUPPORTED and single-model results
  unsuitable ........... the photograph was rejected before any diagnosis (no crop / disease stored)
Crop and disease distributions count every result that names a crop / disease and split each count into confirmed vs not confirmed, so an unconfirmed guess is visible as such.
"""

import statistics
from datetime import date, datetime, timedelta, timezone

MAX_RANGE_DAYS = 3660
BINS = 10


class RangeError(ValueError):
    pass


def _parse_day(s, name):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise RangeError(f"'{name}' must be a date like 2026-11-19.")


class Analytics:
    def __init__(self, db):
        self.db = db

    def _local(self, ts, offset_min):
        """epoch seconds -> naive datetime in the viewer's local time (offset_min = JavaScript getTimezoneOffset(): minutes BEHIND UTC)."""
        return datetime.fromtimestamp(ts - offset_min * 60, tz=timezone.utc).replace(tzinfo=None)

    def resolve_range(self, start, end, offset_min=0, now=None):
        now = now if now is not None else datetime.now(timezone.utc).timestamp()
        today = self._local(now, offset_min).date()
        d_to = _parse_day(end, "to") if end else today
        d_from = _parse_day(start, "from") if start else d_to - timedelta(days=29)
        if d_from > d_to:
            raise RangeError("'from' must not be after 'to'.")
        if (d_to - d_from).days + 1 > MAX_RANGE_DAYS:
            raise RangeError(f"The date range is limited to {MAX_RANGE_DAYS} days.")
        return d_from, d_to

    @staticmethod
    def _epoch_bounds(d_from, d_to, offset_min):
        lo = datetime(d_from.year, d_from.month, d_from.day, tzinfo=timezone.utc).timestamp() + offset_min * 60
        hi = datetime(d_to.year, d_to.month, d_to.day, tzinfo=timezone.utc).timestamp() + 86400 + offset_min * 60
        return lo, hi

    def summary(self, user_id, start=None, end=None, offset_min=0):
        offset_min = max(-840, min(840, int(offset_min)))
        d_from, d_to = self.resolve_range(start, end, offset_min)
        lo, hi = self._epoch_bounds(d_from, d_to, offset_min)
        with self.db.read() as c:
            rows = c.execute("SELECT id, created_at, crop, disease, raw_label, is_healthy, tier, fused_confidence FROM user_predictions "
                             "WHERE user_id=? AND created_at>=? AND created_at<? ORDER BY created_at DESC", (user_id, lo, hi)).fetchall()
            all_time = c.execute("SELECT COUNT(*), MIN(created_at) FROM user_predictions WHERE user_id=?", (user_id,)).fetchone()
        days = (d_to - d_from).days + 1
        out = {"range": {"from": d_from.isoformat(), "to": d_to.isoformat(), "days": days}, "total": len(rows), "all_time_total": all_time[0],
               "first_detection_at": all_time[1], "has_data": bool(rows)}

        # ---- timeline (counts per day / week / month, every bucket of the range present, zeros included) ----
        gran = "day" if days <= 62 else "week" if days <= 400 else "month"

        def bucket(d):
            if gran == "day":
                return d
            if gran == "week":
                return d - timedelta(days=d.weekday())
            return d.replace(day=1)

        counts = {}
        for r in rows:
            k = bucket(self._local(r["created_at"], offset_min).date())
            counts[k] = counts.get(k, 0) + 1
        keys, k = [], bucket(d_from)
        while k <= d_to:
            keys.append(k)
            k = k + timedelta(days=1) if gran == "day" else k + timedelta(days=7) if gran == "week" else (k.replace(day=28) + timedelta(days=4)).replace(day=1)
        cum, pts = 0, []
        for k in keys:
            cum += counts.get(k, 0)
            pts.append({"date": k.isoformat(), "count": counts.get(k, 0), "cumulative": cum})
        out["timeline"] = {"granularity": gran, "points": pts}

        # ---- outcome mix ----
        o = {"healthy": 0, "disease": 0, "not_confirmed": 0, "unsuitable": 0}
        tiers = {}
        for r in rows:
            tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
            if r["tier"] == "UNSUITABLE":
                o["unsuitable"] += 1
            elif r["tier"] == "CONFIRMED" and r["is_healthy"] is not None:
                o["healthy" if r["is_healthy"] else "disease"] += 1
            else:
                o["not_confirmed"] += 1
        out["outcomes"] = o
        out["tiers"] = tiers

        # ---- crops / diseases (confirmed vs not confirmed) ----
        crops, dis = {}, {}
        for r in rows:
            conf = r["tier"] == "CONFIRMED"
            if r["crop"]:
                e = crops.setdefault(r["crop"], {"crop": r["crop"], "confirmed": 0, "unconfirmed": 0})
                e["confirmed" if conf else "unconfirmed"] += 1
            if r["disease"] and r["is_healthy"] == 0:
                e = dis.setdefault(r["raw_label"], {"raw_label": r["raw_label"], "crop": r["crop"], "disease": r["disease"], "confirmed": 0, "unconfirmed": 0})
                e["confirmed" if conf else "unconfirmed"] += 1
        for lst in (crops, dis):
            for e in lst.values():
                e["total"] = e["confirmed"] + e["unconfirmed"]
        out["crops"] = sorted(crops.values(), key=lambda e: (-e["total"], e["crop"]))
        out["diseases"] = sorted(dis.values(), key=lambda e: (-e["total"], e["crop"] or "", e["disease"]))

        # ---- confidence distribution (results that carry a confidence: every result except an unsuitable photograph) ----
        bins = [{"from": i / BINS, "to": (i + 1) / BINS, "confirmed": 0, "other": 0} for i in range(BINS)]
        vals = []
        for r in rows:
            v = r["fused_confidence"]
            if v is None:
                continue
            vals.append(v)
            b = bins[min(BINS - 1, int(v * BINS))]
            b["confirmed" if r["tier"] == "CONFIRMED" else "other"] += 1
        out["confidence"] = {"bins": bins, "n": len(vals), "mean": statistics.fmean(vals) if vals else None, "median": statistics.median(vals) if vals else None,
                             "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                             "meaning": "the system's score for each result (not accuracy, not severity); results from a single-model prediction use that model's score"}

        # ---- individual detections (each opens its own report) ----
        out["recent"] = [{"id": r["id"], "created_at": r["created_at"], "crop": r["crop"], "disease": r["disease"], "is_healthy": None if r["is_healthy"] is None else bool(r["is_healthy"]),
                          "tier": r["tier"], "fused_confidence": r["fused_confidence"]} for r in rows[:50]]
        out["definitions"] = {"healthy / disease": "confirmed results only", "not confirmed": "probable, uncertain, unsupported and single-model results",
                              "unsuitable": "photographs rejected before any diagnosis"}
        out["source"] = "your own saved detection records (database); nothing here is estimated"
        return out
