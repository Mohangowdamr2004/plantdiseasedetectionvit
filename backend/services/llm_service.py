"""
llm_service.py
--------------
The OPTIONAL external language-model layer of the Plantify assistant: configuration, providers, usage limits.

  * OFF by default. Nothing here runs, and nothing leaves the server, unless the operator sets PLANTIFY_LLM_API_KEY (or PLANTIFY_LLM_PROVIDER=openai_compatible with a local endpoint).
  * The API key is read from the SERVER's environment only. It is never put in a response, a log line, an exception message or a page: `LLMSettings.api_key` is excluded from repr, `public()`
    carries no secret, and every provider error is reduced to a short fixed reason (`LLMError.kind`) before it leaves this module.
  * Two providers, one interface (`complete(system, messages, max_tokens) -> LLMResult`):
      anthropic ............ the official `anthropic` SDK (default model claude-sonnet-5-5)
      openai_compatible .... any "/chat/completions" endpoint (OpenAI, Groq, OpenRouter, Gemini's compatibility endpoint, a local Ollama ...) over plain HTTPS via `requests`
  * Cost control: a hard cap on output tokens, a per-user and a total daily call cap (in memory, per server process), a timeout, and at most ONE SDK retry.

Configuration (environment variables; backend/.env is read too, real variables win):
  PLANTIFY_LLM_PROVIDER ............ off | anthropic | openai_compatible   (default: anthropic when a key is set, else off)
  PLANTIFY_LLM_API_KEY ............. the provider's secret key (server only).  The older PLANTIFY_GENERAL_LLM_KEY is still honoured.
  PLANTIFY_LLM_MODEL ............... default claude-sonnet-5-5 for anthropic; REQUIRED for openai_compatible
  PLANTIFY_LLM_BASE_URL ............ openai_compatible: default https://api.openai.com/v1 ; anthropic: optional proxy / gateway URL
  PLANTIFY_LLM_MAX_OUTPUT_TOKENS ... default 1200      PLANTIFY_LLM_TIMEOUT ... seconds, default 30
  PLANTIFY_LLM_DAILY_CALLS_PER_USER  default 40        PLANTIFY_LLM_DAILY_CALLS_TOTAL  default 500
  PLANTIFY_LLM_SHARE_USER_DATA ..... 0 (default) | 1 : allow a compact, de-identified summary of the signed-in user's OWN detections to be sent to the provider
  PLANTIFY_LLM_HISTORY_TURNS ....... earlier question/answer pairs sent for context (default 6)
  PLANTIFY_LLM_TOKEN_PARAM ......... openai_compatible only: max_tokens (default) | max_completion_tokens
"""

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

log = logging.getLogger("plantify.llm")

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
MODERN_CLAUDE = re.compile(r"^claude-(?:fable|mythos|opus|sonnet|haiku)-5")      # these accept output_config.effort; older ids may reject it

# what a user may be told for each failure kind (never provider text, never a key)
REASONS = {
    "auth": "the AI service rejected the server's credentials",
    "model": "the configured AI model was not found",
    "invalid": "the AI service rejected the request",
    "rate_limit": "the AI service is busy (rate limited)",
    "unreachable": "the AI service could not be reached",
    "provider": "the AI service reported an error",
    "refused": "the AI model declined to answer this",
    "empty": "the AI model returned no text",
    "unavailable": "the AI client library is not installed on the server",
    "malformed": "the AI model returned an answer Plantify could not read",
    "limit_minute": "you are sending requests too quickly; wait a minute and try again",
    "limit_user": "you have reached today's limit of AI-assisted answers",
    "limit_total": "this server has reached today's limit of AI-assisted answers",
}


class LLMError(Exception):
    """A provider failure reduced to a fixed `kind`. The message never contains the key, the prompt or provider text."""

    def __init__(self, kind, detail=""):
        super().__init__(kind)
        self.kind = kind
        self.detail = detail

    @property
    def reason(self):
        return REASONS.get(self.kind, "the AI service is unavailable")


@dataclass
class LLMResult:
    text: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False


def _int(env, name, default, lo, hi):
    try:
        v = int(str(env.get(name, default)).strip())
    except ValueError:
        return default
    return max(lo, min(hi, v))


def _flag(env, name, default=False):
    v = str(env.get(name, "1" if default else "0")).strip().lower()
    return v in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "off"                       # off | anthropic | openai_compatible
    api_key: str = field(default="", repr=False)
    model: str = ""
    base_url: str = ""
    max_output_tokens: int = 1200
    timeout: float = 30.0
    daily_per_user: int = 40
    daily_total: int = 500
    share_user_data: bool = False
    history_turns: int = 6
    token_param: str = "max_tokens"
    problem: str = ""                           # why the AI layer is off although something was configured (never contains the key)
    text_enabled: bool = True                   # PLANTIFY_LLM_TEXT_ENABLED=0 keeps the provider configured (e.g. for the image analysis) but switches the TEXT chatbot AI off

    @property
    def enabled(self):
        """A provider + key are configured (this is what the image analysis needs, too)."""
        return self.provider in ("anthropic", "openai_compatible")

    @property
    def text_on(self):
        return self.enabled and self.text_enabled

    def __repr__(self):                         # belt and braces: a settings object can never print the key
        return f"LLMSettings(provider={self.provider!r}, model={self.model!r}, key={'set' if self.api_key else 'unset'})"

    __str__ = __repr__

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        key = (env.get("PLANTIFY_LLM_API_KEY") or env.get("PLANTIFY_GENERAL_LLM_KEY") or "").strip()
        provider = (env.get("PLANTIFY_LLM_PROVIDER") or "").strip().lower()
        if provider in ("", "auto"):
            provider = "anthropic" if key else "off"
        if provider in ("none", "disabled", "0", "false"):
            provider = "off"
        common = dict(max_output_tokens=_int(env, "PLANTIFY_LLM_MAX_OUTPUT_TOKENS", 1200, 100, 8000), timeout=float(_int(env, "PLANTIFY_LLM_TIMEOUT", 30, 3, 300)),
                      daily_per_user=_int(env, "PLANTIFY_LLM_DAILY_CALLS_PER_USER", 40, 0, 100000), daily_total=_int(env, "PLANTIFY_LLM_DAILY_CALLS_TOTAL", 500, 0, 10000000),
                      share_user_data=_flag(env, "PLANTIFY_LLM_SHARE_USER_DATA"), history_turns=_int(env, "PLANTIFY_LLM_HISTORY_TURNS", 6, 0, 20),
                      text_enabled=_flag(env, "PLANTIFY_LLM_TEXT_ENABLED", True))
        if provider == "off":
            return cls(provider="off", **common)
        base = (env.get("PLANTIFY_LLM_BASE_URL") or "").strip().rstrip("/")
        if provider == "anthropic":
            if not key:
                return cls(provider="off", problem="PLANTIFY_LLM_PROVIDER=anthropic but PLANTIFY_LLM_API_KEY is empty", **common)
            if base and not base.startswith("https://"):
                return cls(provider="off", problem="PLANTIFY_LLM_BASE_URL must be https", **common)
            return cls(provider="anthropic", api_key=key, model=(env.get("PLANTIFY_LLM_MODEL") or env.get("PLANTIFY_GENERAL_LLM_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip(), base_url=base, **common)
        if provider == "openai_compatible":
            model = (env.get("PLANTIFY_LLM_MODEL") or "").strip()
            base = base or "https://api.openai.com/v1"
            host = (urlparse(base).hostname or "").lower()
            local = host in LOCAL_HOSTS
            if not model:
                return cls(provider="off", problem="PLANTIFY_LLM_MODEL is required for the openai_compatible provider", **common)
            if not (base.startswith("https://") or (local and base.startswith("http://"))):
                return cls(provider="off", problem="PLANTIFY_LLM_BASE_URL must be https (plain http is accepted only for localhost)", **common)
            if not key and not local:
                return cls(provider="off", problem="PLANTIFY_LLM_API_KEY is empty (a key is optional only for a localhost endpoint)", **common)
            tp = (env.get("PLANTIFY_LLM_TOKEN_PARAM") or "max_tokens").strip()
            return cls(provider="openai_compatible", api_key=key, model=model, base_url=base, token_param=tp if tp in ("max_tokens", "max_completion_tokens") else "max_tokens", **common)
        return cls(provider="off", problem=f"unknown PLANTIFY_LLM_PROVIDER {provider[:30]!r} (use off, anthropic or openai_compatible)", **common)

    def public(self):
        """What the front end may be told. No key, no base URL, no prompt."""
        on = self.text_on
        return {"enabled": on, "provider": self.provider if on else None, "model": self.model if on else None,
                "shares_user_data": bool(on and self.share_user_data), "requires_sign_in": True, "daily_limit_per_user": self.daily_per_user if on else None,
                "misconfigured": bool(self.problem)}


def scrub(text, key):
    """Removes the key (and any bearer-looking token) from a string that is about to be logged."""
    text = str(text)
    if key:
        text = text.replace(key, "***")
    return re.sub(r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)", "***", text)


# ============================================================================================================== providers
class AnthropicProvider:
    """Claude through the official SDK. `client` may be injected (tests)."""
    name = "anthropic"

    def __init__(self, settings, client=None):
        self.s, self._client = settings, client

    @property
    def model(self):
        return self.s.model

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("unavailable") from e
            kw = {"api_key": self.s.api_key, "timeout": self.s.timeout, "max_retries": 1}
            if self.s.base_url:
                kw["base_url"] = self.s.base_url
            self._client = anthropic.Anthropic(**kw)
        return self._client

    @staticmethod
    def _content(content):
        """Neutral parts -> Anthropic blocks. A plain string is passed through (every text-only caller)."""
        if isinstance(content, str):
            return content
        out = []
        for p in content:
            if p.get("type") == "image":
                out.append({"type": "image", "source": {"type": "base64", "media_type": p.get("media_type", "image/jpeg"), "data": p["data"]}})
            else:
                out.append({"type": "text", "text": p.get("text", "")})
        return out

    def complete(self, system, messages, max_tokens, json_mode=False):          # json_mode: the prompt itself demands JSON; Claude has no separate switch
        client = self._get_client()
        params = {"model": self.s.model, "max_tokens": max_tokens, "system": system, "messages": [{"role": m["role"], "content": self._content(m["content"])} for m in messages]}
        if MODERN_CLAUDE.match(self.s.model):
            params["output_config"] = {"effort": "low"}        # chat-style answers: low effort keeps cost and latency down (thinking tokens are billed as output)
        try:
            resp = client.messages.create(**params)
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001 - mapped to a fixed kind below; the text of `e` is never propagated
            raise LLMError(self._kind(e)) from None
        if getattr(resp, "stop_reason", None) == "refusal":
            raise LLMError("refused")
        text = "".join(getattr(b, "text", "") for b in (getattr(resp, "content", None) or []) if getattr(b, "type", None) == "text").strip()
        if not text:
            raise LLMError("empty")
        u = getattr(resp, "usage", None)
        return LLMResult(text, getattr(resp, "model", self.s.model) or self.s.model, int(getattr(u, "input_tokens", 0) or 0), int(getattr(u, "output_tokens", 0) or 0),
                         getattr(resp, "stop_reason", None) == "max_tokens")

    @staticmethod
    def _kind(e):
        try:
            import anthropic
        except ImportError:
            return "provider"
        if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
            return "auth"
        if isinstance(e, anthropic.NotFoundError):
            return "model"
        if isinstance(e, anthropic.RateLimitError):
            return "rate_limit"
        if isinstance(e, anthropic.BadRequestError):
            return "invalid"
        if isinstance(e, anthropic.APIConnectionError):         # includes APITimeoutError
            return "unreachable"
        return "provider"


class OpenAICompatibleProvider:
    """Any `/chat/completions` endpoint. `post(url, headers, body, timeout) -> (status, json)` may be injected (tests)."""
    name = "openai_compatible"

    def __init__(self, settings, post=None):
        self.s, self._post = settings, post or self._http

    @property
    def model(self):
        return self.s.model

    @staticmethod
    def _http(url, headers, body, timeout):
        import requests
        r = requests.post(url, headers=headers, json=body, timeout=timeout)
        try:
            data = r.json()
        except ValueError:
            data = {}
        return r.status_code, data

    @staticmethod
    def _content(content):
        """Neutral parts -> Chat Completions parts (`image_url` with a data URI: the photograph travels inside the request, no public URL is ever created)."""
        if isinstance(content, str):
            return content
        out = []
        for p in content:
            if p.get("type") == "image":
                out.append({"type": "image_url", "image_url": {"url": f"data:{p.get('media_type', 'image/jpeg')};base64,{p['data']}", "detail": p.get("detail", "auto")}})
            else:
                out.append({"type": "text", "text": p.get("text", "")})
        return out

    def complete(self, system, messages, max_tokens, json_mode=False):
        headers = {"content-type": "application/json"}
        if self.s.api_key:
            headers["authorization"] = f"Bearer {self.s.api_key}"
        body = {"model": self.s.model, self.s.token_param: max_tokens, "messages": [{"role": "system", "content": system}, *[{"role": m["role"], "content": self._content(m["content"])} for m in messages]]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            status, data = self._post(self.s.base_url + "/chat/completions", headers, body, self.s.timeout)
            if status == 400 and json_mode:                  # an OpenAI-compatible server that does not know `response_format`: ask again without it (the prompt still demands JSON)
                body.pop("response_format", None)
                status, data = self._post(self.s.base_url + "/chat/completions", headers, body, self.s.timeout)
        except Exception:  # noqa: BLE001
            raise LLMError("unreachable") from None
        if status in (401, 403):
            raise LLMError("auth")
        if status == 404:
            raise LLMError("model")
        if status == 429:
            raise LLMError("rate_limit")
        if status >= 500:
            raise LLMError("provider")
        if status >= 400:
            raise LLMError("invalid")
        try:
            choice = (data.get("choices") or [])[0]
            text = ((choice.get("message") or {}).get("content") or "").strip()
            finish = choice.get("finish_reason")
        except (AttributeError, IndexError, TypeError):
            raise LLMError("provider") from None
        if finish == "content_filter":
            raise LLMError("refused")
        if not text:
            raise LLMError("empty")
        u = data.get("usage") or {}
        return LLMResult(text, data.get("model") or self.s.model, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), finish == "length")


# ============================================================================================================== limits + engine
class UsageLimiter:
    """Per-user and total daily call counters (in memory: they reset when the server restarts or the local date changes). A second line of defence is the spend limit
    that the provider's own console offers; set one there too."""

    def __init__(self, per_user, total, today=lambda: time.strftime("%Y-%m-%d")):
        self.per_user, self.total, self._today = per_user, total, today
        self._day, self._users, self._all = None, {}, 0
        self._lock = threading.Lock()

    def _roll(self):
        d = self._today()
        if d != self._day:
            self._day, self._users, self._all = d, {}, 0

    def take(self, uid):
        """Counts one call, or raises LLMError('limit_user' / 'limit_total') without counting."""
        with self._lock:
            self._roll()
            if self._all >= self.total:
                raise LLMError("limit_total")
            if self._users.get(uid, 0) >= self.per_user:
                raise LLMError("limit_user")
            self._users[uid] = self._users.get(uid, 0) + 1
            self._all += 1

    def used(self, uid):
        with self._lock:
            self._roll()
            return {"user": self._users.get(uid, 0), "total": self._all}


class LLMEngine:
    """Provider + limiter + settings. `ask()` is the only call the assistant makes."""

    def __init__(self, settings, provider, limiter=None):
        self.settings, self.provider = settings, provider
        self.limiter = limiter or UsageLimiter(settings.daily_per_user, settings.daily_total)
        self.totals = {"calls": 0, "failures": 0, "input_tokens": 0, "output_tokens": 0}

    @classmethod
    def from_env(cls, env=None):
        s = LLMSettings.from_env(env)
        if s.problem:
            log.warning("AI assistant layer is OFF: %s", s.problem)
        return cls.from_settings(s)

    @classmethod
    def from_settings(cls, s):
        if not s.text_on:
            return None
        return cls(s, AnthropicProvider(s) if s.provider == "anthropic" else OpenAICompatibleProvider(s))

    @property
    def share_user_data(self):
        return self.settings.share_user_data

    def public(self):
        return self.settings.public()

    def ask(self, system, messages, uid):
        self.limiter.take(uid)
        try:
            res = self.provider.complete(system, messages, self.settings.max_output_tokens)
        except LLMError as e:
            self.totals["failures"] += 1
            log.warning("AI call failed: %s", e.kind)
            raise
        except Exception:  # noqa: BLE001 - an injected provider that raises something else
            self.totals["failures"] += 1
            log.warning("AI call failed: provider")
            raise LLMError("provider") from None
        log.info("AI call ok: %s input / %s output tokens", res.input_tokens, res.output_tokens)          # counts only: never the question, the answer or the key
        self.totals["calls"] += 1
        self.totals["input_tokens"] += res.input_tokens
        self.totals["output_tokens"] += res.output_tokens
        return res
