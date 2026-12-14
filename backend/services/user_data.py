"""
User-owned data: prediction history, assistant conversations and the dashboard figures.

OWNERSHIP RULE: every function takes `user_id` (always the authenticated session's user) and every SQL statement that reads, updates or deletes a row filters by it
(`... WHERE id=? AND user_id=?`). A row that belongs to someone else is indistinguishable from a row that does not exist (404), so ids cannot be probed.

Images: a photograph is stored ONLY when `image` is passed, which the route does only when the user's `retain_images` preference is on AND the request asks for it.
The stored file is a re-encoded JPEG (metadata stripped) named by a random id inside the server's private image directory; it is served only to its owner.
"""

import io
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image

TIERS = ("CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE", "SINGLE_MODEL")
SORTS = {"date": "created_at", "confidence": "fused_confidence", "crop": "crop", "disease": "disease", "tier": "tier", "time": "processing_ms"}
MAX_RESULT_JSON = 64 * 1024


class NotFound(LookupError):
    pass


def _like(value):
    return "%" + value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def compact_result(result):
    """The re-openable summary of an analysis result: no photograph, no 36-value score vectors, bounded size."""
    models = [{k: m.get(k) for k in ("key", "label", "predicted_label", "predicted_crop", "predicted_disease", "confidence", "calibrated_confidence", "agrees_with_decision", "top3")}
              for m in (result.get("models") or [])]
    for m in models:
        m["top3"] = [{k: t.get(k) for k in ("raw_label", "plant", "disease", "score", "calibrated_score")} for t in (m.get("top3") or [])]
    tier = result.get("tier") or {}
    ver = result.get("verification") or {}
    fusion = result.get("fusion") or {}
    out = {
        "analysis_id": result.get("analysis_id"), "status": result.get("status"), "state": result.get("state"), "primary_model": result.get("primary_model"),
        "tier": {k: tier.get(k) for k in ("key", "label", "kind", "headline", "meaning", "fused_confidence", "confirmation_threshold", "probable_threshold")},
        "candidate": {k: (result.get("candidate") or {}).get(k) for k in ("raw_label", "crop", "disease", "is_healthy", "prediction_confidence", "calibrated_confidence", "decision_basis", "confirmed")} if result.get("candidate") else None,
        "models": models,
        "fusion": {k: fusion.get(k) for k in ("weights", "fused_confidence", "threshold", "individual_predictions", "models_disagree")} if fusion else None,
        "probabilities": result.get("probabilities"),
        "verification": {"status": ver.get("status"), "summary": ver.get("summary"), "reasons": ver.get("reason_text") or ver.get("reasons")},
        "quality_failures": (result.get("image_analysis") or {}).get("quality_failures"),
        "latency_ms": result.get("latency_ms"),
    }
    text = json.dumps(out)
    if len(text) > MAX_RESULT_JSON:                      # never store an unbounded blob
        out["models"], out["truncated"] = [{k: m.get(k) for k in ("key", "label", "predicted_label", "confidence", "calibrated_confidence")} for m in models], True
    return out


class UserData:
    def __init__(self, db, images_dir):
        self.db, self.images_dir = db, Path(images_dir)

    # ================================================================= predictions
    def save_prediction(self, user_id, result, processing_ms, filename=None, image=None):
        cand = result.get("candidate") or {}
        tier = (result.get("tier") or {}).get("key") or "UNCERTAIN"
        fused = (result.get("tier") or {}).get("fused_confidence")
        if fused is None:
            fused = cand.get("calibrated_confidence")
        scores = [{"key": m.get("key"), "label": m.get("label"), "predicted_label": m.get("predicted_label"), "confidence": m.get("confidence"),
                   "calibrated_confidence": m.get("calibrated_confidence")} for m in (result.get("models") or [])]
        pid = uuid.uuid4().hex
        image_file = None
        if image is not None:
            image_file = self._store_image(image)
        try:
            with self.db.tx() as c:
                c.execute("INSERT INTO user_predictions (id, user_id, analysis_id, created_at, crop, disease, raw_label, is_healthy, status, tier, fused_confidence, model_scores_json, "
                          "processing_ms, filename, image_file, result_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (pid, user_id, result.get("analysis_id"), time.time(), cand.get("crop"), cand.get("disease"), cand.get("raw_label"),
                           None if cand.get("is_healthy") is None else int(bool(cand.get("is_healthy"))), result.get("status") or "UNCERTAIN", tier,
                           None if fused is None else max(0.0, min(1.0, float(fused))), json.dumps(scores), processing_ms, (filename or "")[:120] or None, image_file,
                           json.dumps(compact_result(result))))
        except BaseException:
            if image_file:
                self._unlink(image_file)
            raise
        return pid

    def save_single_model_prediction(self, user_id, result, filename=None, image=None):
        """A one-model prediction (POST /api/disease/predict). It has no tier or confirmation step, so it is stored as tier SINGLE_MODEL -- never as a confirmed result."""
        p = result.get("prediction") or {}
        pid, image_file = uuid.uuid4().hex, (self._store_image(image) if image is not None else None)
        model = result.get("model") or {}
        scores = [{"key": model.get("key"), "label": model.get("label"), "predicted_label": p.get("raw_label"), "confidence": p.get("confidence"), "calibrated_confidence": None}]
        summary = {"status": "SINGLE_MODEL", "tier": {"key": "SINGLE_MODEL", "label": "Single-model prediction", "kind": "muted", "headline": "One model's answer, without the confirmation checks.",
                                                      "meaning": "This came from a single model. It has not been cross-checked by a second model or confirmed against reference photographs.",
                                                      "fused_confidence": None}, "candidate": {"raw_label": p.get("raw_label"), "crop": p.get("plant"), "disease": p.get("disease"), "is_healthy": p.get("is_healthy"),
                                                                                              "prediction_confidence": p.get("confidence")},
                   "models": [{**scores[0], "top3": [{k: t.get(k) for k in ("raw_label", "plant", "disease", "confidence")} for t in (result.get("top_k") or [])[:3]]}],
                   "low_confidence": bool(result.get("low_confidence")), "latency_ms": result.get("inference_ms")}
        try:
            with self.db.tx() as c:
                c.execute("INSERT INTO user_predictions (id, user_id, analysis_id, created_at, crop, disease, raw_label, is_healthy, status, tier, fused_confidence, model_scores_json, "
                          "processing_ms, filename, image_file, result_json) VALUES (?,?,?,?,?,?,?,?,'SINGLE_MODEL','SINGLE_MODEL',?,?,?,?,?,?)",
                          (pid, user_id, None, time.time(), p.get("plant"), p.get("disease"), p.get("raw_label"), None if p.get("is_healthy") is None else int(bool(p.get("is_healthy"))),
                           None if p.get("confidence") is None else max(0.0, min(1.0, float(p["confidence"]))), json.dumps(scores), result.get("inference_ms"), (filename or "")[:120] or None,
                           image_file, json.dumps(summary)))
        except BaseException:
            if image_file:
                self._unlink(image_file)
            raise
        return pid

    def _store_image(self, image):
        self.images_dir.mkdir(parents=True, exist_ok=True)
        img = image.convert("RGB")
        scale = min(1.0, 1024 / max(img.size))
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        name = f"{uuid.uuid4().hex}.jpg"
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=88)                # re-encoded: EXIF / GPS dropped
        (self.images_dir / name).write_bytes(buf.getvalue())
        return name

    def _unlink(self, name):
        try:
            (self.images_dir / name).unlink()
        except OSError:
            pass

    @staticmethod
    def _row(r, detail=False):
        d = {"id": r["id"], "created_at": r["created_at"], "crop": r["crop"], "disease": r["disease"], "raw_label": r["raw_label"],
             "is_healthy": None if r["is_healthy"] is None else bool(r["is_healthy"]), "status": r["status"], "tier": r["tier"], "fused_confidence": r["fused_confidence"],
             "processing_ms": r["processing_ms"], "filename": r["filename"], "image_retained": r["image_file"] is not None, "model_scores": json.loads(r["model_scores_json"])}
        if detail:
            d["result"] = json.loads(r["result_json"])
        return d

    def list_predictions(self, user_id, q=None, crop=None, tier=None, sort="date", order="desc", page=1, per_page=10):
        where, args = ["user_id=?"], [user_id]
        if q:
            where.append("(crop LIKE ? ESCAPE '\\' OR disease LIKE ? ESCAPE '\\' OR filename LIKE ? ESCAPE '\\')")
            args += [_like(q)] * 3
        if crop:
            where.append("crop=?"), args.append(crop)
        if tier:
            where.append("tier=?"), args.append(tier)
        col = SORTS.get(sort, "created_at")
        direction = "ASC" if str(order).lower() == "asc" else "DESC"
        per_page = max(1, min(int(per_page), 100))
        page = max(1, int(page))
        w = " AND ".join(where)
        with self.db.read() as c:
            total = c.execute(f"SELECT COUNT(*) FROM user_predictions WHERE {w}", args).fetchone()[0]
            rows = c.execute(f"SELECT * FROM user_predictions WHERE {w} ORDER BY {col} {direction}, created_at DESC LIMIT ? OFFSET ?", (*args, per_page, (page - 1) * per_page)).fetchall()
            crops = [r[0] for r in c.execute("SELECT DISTINCT crop FROM user_predictions WHERE user_id=? AND crop IS NOT NULL ORDER BY crop", (user_id,))]
        return {"items": [self._row(r) for r in rows], "total": total, "page": page, "per_page": per_page, "pages": max(1, -(-total // per_page)), "crops": crops}

    def get_prediction(self, user_id, pid):
        r = self.db.one("SELECT * FROM user_predictions WHERE id=? AND user_id=?", (pid, user_id))
        if r is None:
            raise NotFound()
        return self._row(r, detail=True)

    def prediction_image_path(self, user_id, pid):
        r = self.db.one("SELECT image_file FROM user_predictions WHERE id=? AND user_id=?", (pid, user_id))
        if r is None or not r["image_file"]:
            raise NotFound()
        p = self.images_dir / r["image_file"]
        if not p.is_file():
            raise NotFound()
        return p

    def delete_prediction(self, user_id, pid):
        with self.db.tx() as c:
            r = c.execute("SELECT image_file FROM user_predictions WHERE id=? AND user_id=?", (pid, user_id)).fetchone()
            if r is None:
                raise NotFound()
            c.execute("DELETE FROM user_predictions WHERE id=? AND user_id=?", (pid, user_id))
        if r["image_file"]:
            self._unlink(r["image_file"])

    def clear_predictions(self, user_id):
        with self.db.tx() as c:
            files = [r["image_file"] for r in c.execute("SELECT image_file FROM user_predictions WHERE user_id=? AND image_file IS NOT NULL", (user_id,))]
            n = c.execute("DELETE FROM user_predictions WHERE user_id=?", (user_id,)).rowcount
        for f in files:
            self._unlink(f)
        return n

    # ================================================================= dashboard (every figure is a query over this user's rows)
    def dashboard(self, user_id, days=30):
        now = time.time()
        with self.db.read() as c:
            total = c.execute("SELECT COUNT(*) FROM user_predictions WHERE user_id=?", (user_id,)).fetchone()[0]
            by_tier = {r[0]: r[1] for r in c.execute("SELECT tier, COUNT(*) FROM user_predictions WHERE user_id=? GROUP BY tier", (user_id,))}
            crops = [{"crop": r[0], "count": r[1]} for r in c.execute(
                "SELECT crop, COUNT(*) n FROM user_predictions WHERE user_id=? AND crop IS NOT NULL GROUP BY crop ORDER BY n DESC, crop LIMIT 6", (user_id,))]
            recent = [self._row(r) for r in c.execute("SELECT * FROM user_predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 5", (user_id,))]
            since = now - days * 86400
            per_day = {}
            for (ts,) in c.execute("SELECT created_at FROM user_predictions WHERE user_id=? AND created_at>=?", (user_id, since)):
                key = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                per_day[key] = per_day.get(key, 0) + 1
            conv_total = c.execute("SELECT COUNT(*) FROM conversations WHERE user_id=?", (user_id,)).fetchone()[0]
            convs = [dict(r) for r in c.execute("SELECT id, title, updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC LIMIT 4", (user_id,))]
            last_30 = c.execute("SELECT COUNT(*) FROM user_predictions WHERE user_id=? AND created_at>=?", (user_id, since)).fetchone()[0]
            avg_ms = c.execute("SELECT AVG(processing_ms) FROM user_predictions WHERE user_id=? AND processing_ms IS NOT NULL", (user_id,)).fetchone()[0]
        series = []
        for i in range(days - 1, -1, -1):
            key = datetime.fromtimestamp(now - i * 86400).strftime("%Y-%m-%d")
            series.append({"date": key, "count": per_day.get(key, 0)})
        return {"total_analyses": total, "analyses_last_30_days": last_30, "by_tier": by_tier, "frequent_crops": crops, "recent_predictions": recent, "daily_counts": series,
                "conversation_count": conv_total, "recent_conversations": convs, "average_processing_ms": None if avg_ms is None else round(avg_ms, 1),
                "generated_at": now, "source": "your own saved records (database); nothing here is estimated"}

    # ================================================================= conversations
    def create_conversation(self, user_id, title=None, context_label=None):
        cid, now = uuid.uuid4().hex, time.time()
        with self.db.tx() as c:
            c.execute("INSERT INTO conversations (id, user_id, title, context_label, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                      (cid, user_id, (title or "New conversation").strip()[:120] or "New conversation", context_label, now, now))
        return cid

    def _owned(self, c, user_id, cid):
        r = c.execute("SELECT * FROM conversations WHERE id=? AND user_id=?", (cid, user_id)).fetchone()
        if r is None:
            raise NotFound()
        return r

    def list_conversations(self, user_id, q=None, limit=50, offset=0):
        where, args = ["cv.user_id=?"], [user_id]
        if q:
            where.append("(cv.title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id=cv.id AND m.text LIKE ? ESCAPE '\\'))")
            args += [_like(q)] * 2
        w = " AND ".join(where)
        with self.db.read() as c:
            rows = c.execute(f"SELECT cv.id, cv.title, cv.context_label, cv.created_at, cv.updated_at, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=cv.id) AS n "
                             f"FROM conversations cv WHERE {w} ORDER BY cv.updated_at DESC LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
            total = c.execute(f"SELECT COUNT(*) FROM conversations cv WHERE {w}", args).fetchone()[0]
        return [{"id": r["id"], "title": r["title"], "context_label": r["context_label"], "created_at": r["created_at"], "updated_at": r["updated_at"], "message_count": r["n"]} for r in rows], total

    def get_conversation(self, user_id, cid):
        with self.db.read() as c:
            cv = self._owned(c, user_id, cid)
            msgs = c.execute("SELECT id, sender, text, created_at, grounded, sources_json, meta_json FROM messages WHERE conversation_id=? ORDER BY id", (cid,)).fetchall()
        return {"id": cv["id"], "title": cv["title"], "context_label": cv["context_label"], "created_at": cv["created_at"], "updated_at": cv["updated_at"],
                "messages": [{"id": m["id"], "sender": m["sender"], "text": m["text"], "at": m["created_at"], "grounded": None if m["grounded"] is None else bool(m["grounded"]),
                              "sources": json.loads(m["sources_json"]) if m["sources_json"] else [], "meta": json.loads(m["meta_json"]) if m["meta_json"] else None} for m in msgs]}

    def rename_conversation(self, user_id, cid, title):
        title = (title or "").strip()
        if not title or len(title) > 120:
            raise ValueError("Enter a title of 1-120 characters.")
        with self.db.tx() as c:
            self._owned(c, user_id, cid)
            c.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=? AND user_id=?", (title, time.time(), cid, user_id))

    def delete_conversation(self, user_id, cid):
        with self.db.tx() as c:
            self._owned(c, user_id, cid)
            c.execute("DELETE FROM conversations WHERE id=? AND user_id=?", (cid, user_id))

    def add_exchange(self, user_id, cid, question, reply):
        """Stores one question and its answer. `reply` is the assistant's real response: its text, its grounded flag and exactly the sources it returned."""
        sources = reply.get("sources") or []
        meta = {"answer_type": reply.get("answer_type"), "understanding": reply.get("understanding"), "notes": reply.get("notes"), "follow_ups": reply.get("follow_ups"),
                "conflicts": reply.get("conflicts"), "suggestions": reply.get("suggestions") if not reply.get("grounded") else None,
                "category": reply.get("category"), "subject": reply.get("subject"), "evidence": reply.get("evidence"), "actions": reply.get("actions"),
                "document": reply.get("document"), "data_source": reply.get("data_source"), "answer_type_detail": reply.get("source_type"),
                "verified": reply.get("verified"), "ai": reply.get("ai"), "ai_status": reply.get("ai_status"),
                "image_count": reply.get("image_count")}               # how many photographs the question carried (the photographs themselves are never stored in the conversation)
        now = time.time()
        with self.db.tx() as c:
            cv = self._owned(c, user_id, cid)
            c.execute("INSERT INTO messages (conversation_id, sender, text, created_at) VALUES (?,?,?,?)", (cid, "user", question, now))
            c.execute("INSERT INTO messages (conversation_id, sender, text, created_at, grounded, sources_json, meta_json) VALUES (?,?,?,?,?,?,?)",
                      (cid, "assistant", reply.get("answer") or "", now + 0.001, int(bool(reply.get("grounded"))), json.dumps(sources) if sources else None, json.dumps(meta)))
            title = cv["title"]
            if title == "New conversation":
                title = question.strip()[:60] or title
            c.execute("UPDATE conversations SET updated_at=?, title=? WHERE id=?", (now, title, cid))
        return title

    def clear_all_conversations(self, user_id):
        with self.db.tx() as c:
            return c.execute("DELETE FROM conversations WHERE user_id=?", (user_id,)).rowcount
