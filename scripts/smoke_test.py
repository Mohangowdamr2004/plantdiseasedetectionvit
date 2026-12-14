"""End-to-end smoke test of a RUNNING Plantify stack, through the same URL the browser uses (default: the Vite dev server, which proxies /api to Flask).

    .venv-1\\Scripts\\python.exe scripts\\smoke_test.py [--base http://localhost:5173] [--image path\\to\\leaf.jpg]

Everything is real: real HTTP, real cookies / CSRF, the real models (no mocks). It creates ONE throw-away account, uses it, and deletes it again at the
end (the account-deletion flow is itself one of the checks), so the database is left as it was. Standard library only. Exit code 0 = all checks passed.
"""
import argparse
import http.cookiejar
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = ROOT / "backend" / "reference_images" / "apple.jpg"
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)
    return ok


class Session:
    """A browser stand-in: keeps cookies, remembers the CSRF token and sends it on unsafe requests (as frontend-react/src/api/client.js does)."""

    def __init__(self, base):
        self.base, self.csrf = base.rstrip("/"), None
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.client_id = str(uuid.uuid4())

    def call(self, method, path, body=None, form=None, timeout=300):
        headers = {"X-Client-Id": self.client_id, "Accept": "application/json" if path.startswith("/api/") else "text/html"}   # Vite serves the SPA page only for text/html requests
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        if form is not None:
            boundary = "----plantify" + uuid.uuid4().hex
            parts = []
            for k, v in form.items():
                if isinstance(v, tuple):
                    fname, content, ctype = v
                    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fname}"\r\nContent-Type: {ctype}\r\n\r\n'.encode() + content + b"\r\n")
                else:
                    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
            data = b"".join(parts) + f"--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        if self.csrf and method not in ("GET", "HEAD"):
            headers["X-CSRF-Token"] = self.csrf
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=timeout) as r:
                raw, status, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            raw, status, ctype = e.read(), e.code, e.headers.get("Content-Type", "")
        if "json" in ctype:
            try:
                doc = json.loads(raw)
            except ValueError:
                doc = None
            return status, (doc.get("data") if isinstance(doc, dict) and "data" in doc and doc.get("error") is None else doc), doc
        return status, raw, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:5173")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    a = ap.parse_args()
    image = Path(a.image)
    print(f"Plantify smoke test against {a.base}\n")

    s = Session(a.base)
    st, page, _ = s.call("GET", "/")
    check("frontend page loads (HTML with the React root)", st == 200 and b'id="root"' in page, f"HTTP {st}")
    st, h, _ = s.call("GET", "/api/health")
    check("GET /api/health through the frontend origin reaches the backend", st == 200 and isinstance(h, dict) and h.get("service") == "plantify-backend", f"HTTP {st}")
    models = (h or {}).get("models_available", [])
    check("both serving models are available (vit_rw_v3 + mobilenetv2_rw_v3)", "vit_rw_v3" in models and "mobilenetv2_rw_v3" in models, ",".join(models))
    check("image-aware analysis is available", bool(((h or {}).get("image_aware_analysis") or {}).get("available")))
    for path in ("/api/coverage", "/api/models", "/api/model/performance", "/api/chatbot/info", "/api/chatbot/suggestions", "/api/reference/healthy"):
        st, _, _ = s.call("GET", path)
        check(f"GET {path}", st == 200, f"HTTP {st}")

    # ---------------- authentication
    tag = uuid.uuid4().hex[:8]
    user, email, pw, pw2 = f"smoke_{tag}", f"smoke_{tag}@example.com", "Correct-Horse-9-Battery", "Another-Horse-7-Staple"
    st, d, raw = s.call("GET", "/api/auth/me")
    check("GET /api/auth/me while signed out says so", st == 200 and not (d or {}).get("authenticated", False) and not (d or {}).get("user"), f"HTTP {st}")
    st, d, raw = s.call("POST", "/api/auth/register", {"full_name": "Smoke Test", "username": user, "email": email, "password": pw, "confirm_password": pw, "remember": False})
    check("register a throw-away account (Argon2id)", st == 201, f"HTTP {st}" + ("" if st == 201 else f" {raw}"))
    if st != 201:
        return finish()
    s.csrf = d.get("csrf_token")
    st, d, _ = s.call("GET", "/api/auth/me")
    check("session cookie works: /api/auth/me is signed in as the new user", st == 200 and ((d.get("user") or {}).get("username") == user), f"HTTP {st}")
    s.csrf = d.get("csrf_token") or s.csrf
    st, _, _ = s.call("POST", "/api/auth/logout")
    check("sign out", st in (200, 204), f"HTTP {st}")
    st, d, _ = s.call("GET", "/api/auth/me")
    check("after sign-out /api/auth/me is signed out", st == 200 and not (d or {}).get("user"))
    s.csrf = (d or {}).get("csrf_token")
    st, _, raw = s.call("POST", "/api/auth/login", {"identifier": user, "password": "wrong-password-123", "remember": False})
    check("wrong password is rejected (401)", st == 401, f"HTTP {st}")
    st, d, raw = s.call("POST", "/api/auth/login", {"identifier": email, "password": pw, "remember": False})
    check("sign in with the E-MAIL + password", st == 200, f"HTTP {st}")
    s.csrf = (d or {}).get("csrf_token")
    s.call("POST", "/api/auth/logout")
    st, d, _ = s.call("GET", "/api/auth/me")
    s.csrf = (d or {}).get("csrf_token")
    st, d, raw = s.call("POST", "/api/auth/login", {"identifier": user, "password": pw, "remember": False})
    check("sign in with the USERNAME + password", st == 200, f"HTTP {st}")
    s.csrf = (d or {}).get("csrf_token")

    # ---------------- detection / prediction (real models)
    if not image.is_file():
        check("sample image exists", False, str(image))
        return finish()
    t0 = time.time()
    st, d, raw = s.call("POST", "/api/disease/analyze", form={"image": (image.name, image.read_bytes(), "image/jpeg"), "explain": "1", "save_history": "1"})
    ok = st == 200 and isinstance(d, dict) and "status" in d
    check("POST /api/disease/analyze (real ViT + MobileNetV2 fusion) answers", ok, f"HTTP {st}, {time.time() - t0:.1f}s" + ("" if ok else f" {str(raw)[:200]}"))
    if ok:
        cand = d.get("candidate") or {}
        print(f"        -> status={d.get('status')}  state={d.get('state')}  tier={d.get('tier')}  candidate={cand.get('raw_label')}  conf={cand.get('prediction_confidence')}")
        check("the analysis returned a decision (status + model scores), not a placeholder", bool(d.get("status")) and ("models" in d or "model_scores" in d or cand or d.get("reasons") is not None))
    st, d, _ = s.call("POST", "/api/disease/analyze", form={"image": ("bad.jpg", b"this is not an image", "image/jpeg")})
    check("a non-image upload is rejected cleanly (4xx, no 500)", 400 <= st < 500, f"HTTP {st}")

    # ---------------- history / profile / settings / assistant
    st, d, _ = s.call("GET", "/api/me/predictions")
    items = d.get("items") if isinstance(d, dict) else d
    check("history: GET /api/me/predictions lists the saved analysis", st == 200 and isinstance(items, list) and len(items) >= 1, f"HTTP {st}, {len(items) if isinstance(items, list) else '?'} item(s)")
    st, d, _ = s.call("GET", "/api/me/dashboard")
    check("dashboard: GET /api/me/dashboard", st == 200, f"HTTP {st}")
    st, d, _ = s.call("GET", "/api/account/profile")
    check("profile: GET /api/account/profile", st == 200, f"HTTP {st}")
    st, d, _ = s.call("PATCH", "/api/account/profile", {"full_name": "Smoke Tester", "state": "Kerala", "farming_role": "researcher"})
    check("profile: PATCH /api/account/profile", st == 200, f"HTTP {st}")
    st, d, _ = s.call("PATCH", "/api/account/preferences", {"theme": "dark", "notifications": True, "retain_images": False, "language": "en"})
    check("settings: PATCH /api/account/preferences", st == 200, f"HTTP {st}")
    st, d, _ = s.call("GET", "/api/account/preferences")
    check("settings: the saved preference reads back", st == 200 and (d or {}).get("theme") == "dark", f"HTTP {st}")
    st, d, raw = s.call("POST", "/api/chatbot/ask", {"question": "How do I manage tomato early blight?"})
    check("assistant: POST /api/chatbot/ask answers from the knowledge base", st == 200 and isinstance(d, dict) and bool(d.get("answer") or d.get("response") or d.get("text") or d), f"HTTP {st}")
    st, d, _ = s.call("GET", "/api/account/export")
    check("account export (GET /api/account/export)", st == 200, f"HTTP {st}")

    # ---------------- password change and account deletion
    st, d, raw = s.call("POST", "/api/account/password", {"current_password": pw, "new_password": pw2, "confirm_password": pw2})
    check("password change", st == 200, f"HTTP {st}" + ("" if st == 200 else f" {raw}"))
    s.call("POST", "/api/auth/logout")
    st, d, _ = s.call("GET", "/api/auth/me")
    s.csrf = (d or {}).get("csrf_token")
    st, _, _ = s.call("POST", "/api/auth/login", {"identifier": user, "password": pw, "remember": False})
    check("the OLD password no longer works", st == 401, f"HTTP {st}")
    st, d, _ = s.call("POST", "/api/auth/login", {"identifier": user, "password": pw2, "remember": True})
    check("the NEW password works (remember-me sign-in)", st == 200, f"HTTP {st}")
    s.csrf = (d or {}).get("csrf_token")
    st, _, raw = s.call("POST", "/api/account/delete", {"password": pw2, "confirm": "DELETE"})
    check("account deletion (cleans up the throw-away account)", st in (200, 204), f"HTTP {st}" + ("" if st in (200, 204) else f" {raw}"))
    st, d, _ = s.call("GET", "/api/auth/me")
    s.csrf = (d or {}).get("csrf_token")
    st, _, _ = s.call("POST", "/api/auth/login", {"identifier": user, "password": pw2, "remember": False})
    check("a deleted account can no longer sign in", st == 401, f"HTTP {st}")
    return finish()


def finish():
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed" + ("" if not bad else "  -- FAILED: " + "; ".join(r[0] for r in bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
