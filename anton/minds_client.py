"""Minds REST API client helpers.

All Minds HTTP calls are kept here to make a future SDK migration easy.
Full migration is blocked on the SDK supporting custom request headers —
related to Cloudflare. Once the SDK exposes that,
this module can be replaced with a thin Client wrapper.
@TODO: check_minds_token_limits should be added to the SDK too
"""

from __future__ import annotations

import io
import json as _json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING

import truststore

from anton.core.llm.openai import build_chat_completion_kwargs

if TYPE_CHECKING:
    from anton.config.settings import AntonSettings

# Tier-default models on MindsHub Cloud — bare catalogue ids, the same pair
# cowork-server's apply_model_defaults seeds. Used when /v1/models is not
# deployed on the target host (not every MindsHub host serves listing routes).
MINDS_DEFAULT_PLANNING_MODEL = "sonnet"
MINDS_DEFAULT_CODING_MODEL = "haiku"

# The free-bucket model present in every tier (auth's model_policy.json sets
# free_bucket only for it) — the last resort when the catalogue says the key
# cannot use the tier defaults, and cowork-server's probe model (ENG-576).
MINDS_FREE_TIER_MODEL = "mindshub_air"

# Dead mdb.ai smart-router aliases — never usable, whatever a server claims
# to serve (ENG-1140).
LEGACY_SMART_ROUTER_ALIASES = frozenset({"_reason_", "_code_"})


def minds_v1_base(base_url: str) -> str:
    """Host-aware OpenAI-compatible base URL.

    api.mindshub.ai serves the OpenAI-compatible API at /v1, the legacy
    mdb.ai host at /api/v1. Same rule as AntonSettings.model_post_init
    (ENG-436) and cowork-server's minds_chat_base_url; a shell twin lives in
    anton_services snapshots/cowork/setup.sh (mh_fetch_model_catalog) — keep
    them aligned.
    """
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base
    if "mdb.ai" in base:
        return f"{base}/api/v1"
    return f"{base}/v1"


# urllib timeout on every Minds API call, including POST /upload. cowork-server
# imports it to size its lock TTL around a publish.
DEFAULT_REQUEST_TIMEOUT_S = 30


def _http_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return None
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return parts.scheme, parts.hostname, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib resolves relative locations before this call. Check each hop
        # before urllib constructs another request with the original headers.
        origin = _http_origin(req.full_url)
        if origin is None or origin != _http_origin(newurl):
            raise urllib.error.HTTPError(
                req.full_url, code, "MindsHub refused a redirect to a different origin", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_same_origin_request(request: urllib.request.Request, *, context: ssl.SSLContext, timeout: int):
    """Open a MindsHub request, permitting redirects within its original HTTP origin."""
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context), _SameOriginRedirectHandler()
    )
    return opener.open(request, timeout=timeout)


def minds_request_with_status(
    url: str,
    api_key: str,
    *,
    method: str = "GET",
    payload: bytes | None = None,
    verify: bool = True,
    timeout: int = DEFAULT_REQUEST_TIMEOUT_S,
) -> tuple[int, bytes]:
    """HTTP transport for all Minds API calls; returns (status, body).

    Sets browser-like headers to pass through Cloudflare bot detection.
    This is why we use raw urllib instead of the minds-sdk (which uses
    plain requests with no such headers).
    """
    req = urllib.request.Request(url, data=payload, method=method)
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    req.add_header(
        "User-Agent",
        "Mozilla/5.0 (compatible; Anton/1.0;"
        " +https://github.com/mindsdb/anton)",
    )
    req.add_header("Accept-Language", "en-US,en;q=0.9")
    req.add_header("Accept-Encoding", "identity")
    req.add_header("Connection", "keep-alive")

    # truststore delegates verification to the OS-native trust APIs
    # (SChannel on Windows, Security framework on macOS) instead of
    # CPython's own cert-store enumeration, which some Windows machines
    # behind a TLS-inspecting corporate proxy/AV don't pick up even though
    # the injected root CA is trusted by the OS (and thus the browser).
    ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if not verify:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    try:
        with open_same_origin_request(req, context=ctx, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        raise MindsHTTPError(err, method=method) from err
    except OSError as err:
        # URLError, timeouts and TLS failures keep their type; they only gain
        # the request they belong to.
        err.request_line = f"{method} {url}"
        raise


def minds_request(url: str, api_key: str, **kwargs) -> bytes:
    """Body-only wrapper over minds_request_with_status (the historical API);
    takes the same keyword arguments."""
    return minds_request_with_status(url, api_key, **kwargs)[1]


# Callers in this package and in cowork-server read at most this much of an
# error body.
_ERROR_BODY_LIMIT = 65_536


class MindsHTTPError(urllib.error.HTTPError):
    """An HTTP error answer from `minds_request`, with its request and body kept.

    A urllib error body can be read once, and several readers want it: the
    publisher's upload refusal check, `test_llm`, cowork-server's upload classification,
    and the failure message. `body` holds it for all of them, and `read()`
    still returns it once for readers written against plain `HTTPError`.
    `str()`, `reason` and `code` are unchanged.
    """

    def __init__(self, err: urllib.error.HTTPError, *, method: str) -> None:
        try:
            body = err.read(_ERROR_BODY_LIMIT) or b""
        except Exception:
            body = b""
        finally:
            err.close()
        super().__init__(err.url, err.code, err.msg, err.hdrs, io.BytesIO(body))
        self.body = body
        self.request_line = f"{method} {err.url}"


def normalize_minds_url(url: str) -> str:
    """Add https:// if no scheme present, strip trailing slash."""
    url = url.strip()
    if url and not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url
    return url.rstrip("/")


def describe_minds_connection_error(err: Exception) -> tuple[str, str]:
    import socket
    import ssl

    if isinstance(err, urllib.error.HTTPError):
        reason = err.reason or "HTTP error"
        if err.code in (401, 403):
            return (
                f"Connection failed (HTTP {err.code}: {reason}). The server rejected the request.",
                "Common reasons: invalid or expired credentials, insufficient access, or the wrong server/endpoint.",
            )
        if 400 <= err.code < 500:
            return (
                f"Connection failed (HTTP {err.code}: {reason}). The server rejected the request.",
                "Common reasons: wrong URL, malformed request, or access restrictions on that endpoint.",
            )
        if err.code >= 500:
            return (
                f"Connection failed (HTTP {err.code}: {reason}). The server returned an error.",
                "Common reasons: server-side failure or a temporary outage.",
            )
        return (
            f"Connection failed (HTTP {err.code}: {reason}).",
            "Common reasons: a server response Anton could not use or a transient connectivity problem.",
        )

    if isinstance(err, urllib.error.URLError):
        reason = getattr(err, "reason", None)
        if isinstance(reason, ssl.SSLCertVerificationError):
            return (
                "Connection failed during TLS certificate verification.",
                "Common reasons: a self-signed, expired, or otherwise untrusted certificate.",
            )
        if (
            isinstance(reason, (TimeoutError, socket.timeout))
            or "timed out" in str(reason).lower()
        ):
            return (
                "Connection failed because the request timed out.",
                "Common reasons: the server is slow or unavailable, the URL is wrong, or there is a network path issue.",
            )
        return (
            f"Connection failed ({err}).",
            "Common reasons: network connectivity problems, DNS issues, or a server Anton could not reach.",
        )

    if "timed out" in str(err).lower():
        return (
            "Connection failed because the request timed out.",
            "Common reasons: the server is slow or unavailable, the URL is wrong, or there is a network path issue.",
        )

    return (
        f"Connection failed ({err}).",
        "Common reasons: network connectivity problems, authentication issues, or a server-side failure.",
    )


def list_minds(base_url: str, api_key: str, verify: bool = True) -> list[dict]:
    url = f"{base_url}/v1/minds"  # new format (legacy /api/v1 still works but /v1 is preferred)
    raw = minds_request(url, api_key, verify=verify)
    data = _json.loads(raw.decode())
    if isinstance(data, list):
        return data
    return data.get("minds", data if isinstance(data, list) else [])


def get_mind(
    base_url: str, api_key: str, mind_name: str, verify: bool = True
) -> dict | None:
    url = f"{base_url}/v1/minds/{mind_name}"
    try:
        raw = minds_request(url, api_key, verify=verify, timeout=15)
        return _json.loads(raw.decode())
    except Exception:
        return None


def refresh_knowledge(settings: AntonSettings, cortex) -> None:
    """Fetch the configured mind's parameters and update the memory topic file."""
    if not settings.minds_api_key or not settings.minds_mind_name or cortex is None:
        return

    mind = get_mind(
        normalize_minds_url(settings.minds_url),
        settings.minds_api_key,
        settings.minds_mind_name,
        verify=settings.minds_ssl_verify,
    )
    if not mind:
        return

    params = mind.get("parameters", {}) or {}
    parts = []
    if params.get("system_prompt"):
        parts.append(params["system_prompt"])
    if params.get("prompt_template"):
        parts.append(params["prompt_template"])

    if not parts:
        return

    knowledge = "\n\n".join(parts)
    topic_content = f"# Minds — {settings.minds_mind_name}\n\n{knowledge}\n"
    cortex.project_hc.encode_lesson(topic_content, topic='minds-datasource')


def list_datasources(
    base_url: str, api_key: str, verify: bool = True
) -> list[dict]:
    url = f"{base_url}/v1/datasources"
    raw = minds_request(url, api_key, verify=verify)
    data = _json.loads(raw.decode())
    if isinstance(data, list):
        return data
    return data.get("datasources", data if isinstance(data, list) else [])


def list_models(base_url: str, api_key: str, verify: bool = True) -> list[str]:
    """List the chat-model ids this key can actually use.

    Filters the catalogue on the fields that say whether a model is usable,
    not just listed: ``kind`` names what a model does, and only ``"chat"``
    models can plan or code (a ``"decision"`` model such as jev answers the
    chat probe with 400 invalid_param, "Model 'jev' does not support this
    endpoint"; unsupported_model_kind is only auth's internal reason, which
    inference does not forward); ``embedding`` models can't chat; and
    ``enabled`` is auth's wallet/allowance-aware access decision:
    a free-tier or wallet-empty key sees paid models with ``enabled: false``
    (clients must not recompute access themselves; ENG-576). Entries without
    ``kind`` or ``enabled`` are kept, so older hosts that don't send them
    still work. The dead smart-router aliases are dropped defensively.

    Short timeout: the catalogue is advisory (callers fall back to defaults),
    so it must not double the worst-case spinner hang of the probe itself.
    """
    ids: list[str] = []
    for entry in fetch_model_catalog(base_url, api_key, verify=verify):
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        # Older hosts send no kind; their rows fall through to the
        # embedding check below.
        kind = entry.get("kind")
        if kind is not None and kind != "chat":
            continue
        if entry.get("embedding") or entry.get("enabled") is False:
            continue
        model_id = str(entry["id"])
        if model_id in LEGACY_SMART_ROUTER_ALIASES:
            continue
        ids.append(model_id)
    return ids


def fetch_model_catalog(
    base_url: str, api_key: str, verify: bool = True, *, timeout: int = 10, kind: str | None = None
) -> list[dict]:
    """The rows of ``GET /v1/models``, or only those of ``kind``. Raises like `minds_request`.

    `list_models` reads the chat models from it and `role_default_model` the
    alias auth names as a role's default. Image models are listed only under ``kind="image"``.
    """
    url = f"{minds_v1_base(base_url)}/models" + (f"?kind={kind}" if kind else "")
    raw = minds_request(url, api_key, verify=verify, timeout=timeout)
    data = _json.loads(raw.decode())
    entries = data.get("data") if isinstance(data, dict) else data
    return [entry for entry in entries or [] if isinstance(entry, dict)]


def usable_models_of_kind(entries: list[dict], kind: str) -> list[str]:
    """The ids of the catalogue rows of ``kind`` the key may use (not ``enabled: false``)."""
    return [
        str(entry["id"])
        for entry in entries
        if entry.get("id") and entry.get("kind") == kind and entry.get("enabled") is not False
    ]


def role_default_model(entries: list[dict], role: str, *, kind: str | None = None) -> str | None:
    """The id of the catalogue row whose ``default_for`` names ``role``, or None.

    ``kind`` also requires the row's ``kind``, so a misconfigured catalogue
    cannot hand a chat model to the images API. A row the key may not use
    (``enabled: false``) is skipped like `list_models` skips it.
    """
    for entry in entries:
        default_for = entry.get("default_for")
        if not entry.get("id") or not isinstance(default_for, list) or role not in default_for:
            continue
        if kind is not None and entry.get("kind") != kind:
            continue
        if entry.get("enabled") is False:
            continue
        return str(entry["id"])
    return None


@dataclass
class MindsModels:
    """Resolved (planning, coding) pair plus the model to probe with.

    ``probe`` is always one of the pair, so a passing probe validates the
    configuration that gets persisted — that invariant is the point of
    ENG-1140 and must hold on every branch.

    With no catalogue to trust, the pair is the tier defaults and
    ``free_fallback`` names the free-bucket model to *escalate down to* if the
    paid probe is denied. Probing the free model directly instead would pass
    for a free-tier key and then persist an unvalidated paid pair that 403s on
    the first real request — "Connected" masking a broken install, which is
    the exact class this ticket exists to remove (#317 re-review). Probing the
    paid default alone would wrongly block free-tier keys (ENG-576), so
    neither single probe is correct: the escalation is.
    """

    planning: str
    coding: str
    probe: str
    # None when the pair came from the live catalogue (already access-aware —
    # /v1/models only lists what the key may use, so no escalation exists).
    free_fallback: str | None = None


def resolve_minds_models(
    base_url: str, api_key: str, verify: bool = True
) -> MindsModels:
    """Pick the setup models from the live catalogue.

    Falls back to the tier defaults when /v1/models is unreachable — listing
    routes are not deployed on every MindsHub host and can 404 even for valid
    keys — so setup never blocks on the catalogue being available.
    """
    try:
        ids = list_models(base_url, api_key, verify=verify)
    except Exception:
        ids = []
    if not ids:
        # Probe the model we would actually configure, and let the caller
        # escalate down to the free bucket if that probe is denied.
        return MindsModels(
            planning=MINDS_DEFAULT_PLANNING_MODEL,
            coding=MINDS_DEFAULT_CODING_MODEL,
            probe=MINDS_DEFAULT_CODING_MODEL,
            free_fallback=MINDS_FREE_TIER_MODEL,
        )

    def pick(preferred: tuple[str, ...], fallback: str) -> str:
        for name in preferred:
            if name in ids:
                return name
        return fallback

    # The free-bucket model sits last in each chain: when the catalogue says
    # the key can't use the paid defaults (free tier / empty wallet), land on
    # the model it is entitled to instead of one that will 403 (ENG-576).
    planning = pick(
        (MINDS_DEFAULT_PLANNING_MODEL, "opus", "fable", MINDS_FREE_TIER_MODEL),
        ids[0],
    )
    coding = pick((MINDS_DEFAULT_CODING_MODEL, MINDS_FREE_TIER_MODEL), planning)
    return MindsModels(planning=planning, coding=coding, probe=coding)


@dataclass
class LLMTestResult:
    """Outcome of an LLM connectivity probe, with the provider's own error.

    ``http_status`` is set when the server answered with an HTTP error — which
    proves the transport (TLS included) worked, so callers can skip
    no-SSL-verification retries that cannot change the outcome.
    """

    ok: bool
    rate_limited: bool = False
    error: str | None = None
    http_status: int | None = None


def _http_error_detail(e: urllib.error.HTTPError) -> str:
    """Extract the provider's error message from an HTTP error body.

    MindsHub returns OpenAI-shaped error envelopes ({"error": {"code":
    "model_not_found", "message": ...}}); surface that instead of a bare
    status so setup can tell the user what actually failed.
    """
    body = e.body if isinstance(e, MindsHTTPError) else None
    if body is None:
        try:
            body = e.read()
        except Exception:
            body = b""
    return _error_body_message(body) or f"HTTP {e.code}: {e.reason or 'error'}"


def _error_body_message(body: bytes) -> str | None:
    """The message in a JSON error body: the OpenAI-shaped envelope, the
    upload service's {"error": "..."}, or a bare {"message": "..."}.

    None for an empty or non-JSON body (a proxy's HTML error page, say), so
    callers fall back to the status line instead of showing markup.
    """
    try:
        payload = _json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return None
    err = payload.get("error", payload) if isinstance(payload, dict) else None
    if isinstance(err, dict):
        message = err.get("message")
        code = err.get("code")
        if message:
            return _clip(f"{code}: {message}" if code else str(message))
    elif isinstance(err, str) and err:
        return _clip(err)
    return None


def _clip(text: str, head: int = 100, tail: int = 300) -> str:
    """Server text short enough to show; keeps the end, where build logs name the cause."""
    gap = " … "
    if len(text) <= head + len(gap) + tail:
        return text
    return f"{text[:head]}{gap}{text[-tail:]}"


def describe_minds_request_failure(err: BaseException) -> str | None:
    """What a failed `minds_request` asked for and what came back, in one line.

    Names the request, the HTTP status and the server's own message, then what
    to check. The agent reads this line, so it reports what was observed and
    never offers a cause (an outage, a removed tool) that nothing here shows.
    The server's words are quoted and anton's advice is labelled as anton's,
    so a reader cannot repeat the advice as something the server said.
    None when `err` did not come out of `minds_request` (a local failure before
    any request was sent), so callers show `str(err)` instead.
    """
    request_line = getattr(err, "request_line", None)
    if not request_line or not isinstance(err, Exception):
        return None
    if isinstance(err, urllib.error.HTTPError):
        body = getattr(err, "body", None)
        detail = _error_body_message(body) if isinstance(body, bytes) else None
        if detail:
            answer = f'HTTP {err.code}. The server said: "{detail}".'
        else:
            answer = f"HTTP {err.code} {err.reason or ''}".rstrip() + "."
        return f"{request_line} returned {answer} Anton's note: {_http_failure_hint(err.code)}"
    headline, _advice = describe_minds_connection_error(err)
    return (
        f"{request_line} got no response. {headline} "
        "Check the URL and this machine's network connection."
    )


def _http_failure_hint(status: int) -> str:
    if status == 401:
        return "the API key was rejected; check ANTON_MINDS_API_KEY."
    if status == 403:
        return "the server refused this key for this action."
    if status == 404:
        return "nothing answers at that URL for this key; check the URL and the id in it."
    if 400 <= status < 500:
        return "the server refused the request."
    if 500 <= status < 600:
        return (
            "the HTTP status alone doesn't tell us what caused the failure, "
            "whether it's temporary, or whether retrying would help."
        )
    return "the server answered with an unexpected status."


def test_llm(
    base_url: str,
    api_key: str,
    verify: bool = True,
    model: str = MINDS_DEFAULT_CODING_MODEL,
) -> LLMTestResult:
    """Probe the server's chat-completions endpoint with a tiny request.

    Probes with the model setup is about to configure (resolved from the live
    catalogue by the caller), so a passing probe validates the actual config.

    max_tokens must be >= 16: the OpenAI-backed catalogue entries (gpt-*,
    mindshub_air) reject smaller values with integer_below_min_value, so a
    1-token probe was a deterministic false negative on those models. 20
    matches cowork-server's validate_minds.
    """
    payload = _json.dumps(build_chat_completion_kwargs(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        max_tokens=20,
    )).encode()

    url = f"{minds_v1_base(base_url)}/chat/completions"
    try:
        minds_request(url, api_key, method="POST", payload=payload, verify=verify)
        return LLMTestResult(ok=True)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return LLMTestResult(
                ok=False,
                rate_limited=True,
                error=_http_error_detail(e),
                http_status=429,
            )
        return LLMTestResult(ok=False, error=_http_error_detail(e), http_status=e.code)
    except Exception as e:
        headline, _advice = describe_minds_connection_error(e)
        return LLMTestResult(ok=False, error=headline)


def resolve_and_probe(
    base_url: str, api_key: str, verify: bool = True
) -> tuple[MindsModels, LLMTestResult]:
    """Resolve the setup models and validate them with one probe.

    Returns the pair that should be PERSISTED together with the probe result
    for it — so callers never persist a configuration no probe covered
    (ENG-1140's invariant).

    On the no-catalogue branch, a paid-default probe denied for model-access
    reasons escalates once to the free bucket and, on success, returns the
    free pair. Only access denials escalate: a 401 is a bad key, a 429 is
    throttling, and a transport failure says nothing about entitlement — all
    of those must surface as themselves rather than be retried as if the model
    were the problem (#317 re-review).
    """
    models = resolve_minds_models(base_url, api_key, verify=verify)
    result = test_llm(base_url, api_key, verify=verify, model=models.probe)
    if (
        result.ok
        or models.free_fallback is None
        or models.free_fallback == models.probe
        # 403 = model_access_denied/model_disabled, 404 = model_not_found.
        # Anything else is not an entitlement signal.
        or result.http_status not in (403, 404)
    ):
        return models, result

    free = models.free_fallback
    free_result = test_llm(base_url, api_key, verify=verify, model=free)
    if not free_result.ok:
        # Report the ORIGINAL denial: it names the model the user actually
        # asked to be set up with, which is the more useful message.
        return models, result
    return MindsModels(planning=free, coding=free, probe=free), free_result
