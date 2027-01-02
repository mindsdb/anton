"""Handler-dispatched fallbacks for ``web_search`` / ``web_fetch``.

These tools are registered on the session's ``ToolRegistry`` only when the
active LLM provider does *not* expose the equivalent capability natively
(see ``LLMProvider.native_web_tools()``). On Anthropic BYOK, OpenAI BYOK, and
the mdb.ai passthrough the model uses the provider's server-side tools and
this module is dormant.

For generic OpenAI-compatible third-party endpoints (Case 3 in the design):

- ``web_search`` is dispatched to Exa.ai or Brave Search using a key the user
  configured via ``anton setup search``. Without a configured key the handler
  returns a clear error message pointing at that command.
- ``web_fetch`` always works — it is a stdlib-style HTTP GET (via httpx, which
  Anton already depends on transitively through the LLM SDKs) plus a
  lightweight HTML→text stripper, so it does not need a third-party key.

Future enhancement (intentionally deferred from v1): when
``external_search_provider == "exa"`` and ``exa_api_key`` is set, ``web_fetch``
could route through Exa's ``/contents`` endpoint instead of stdlib HTTP for
higher-quality extraction (handles paywalls, JS-rendered nav, ad/boilerplate
stripping). Held back for now to keep behavior uniform across Exa, Brave, and
unconfigured users — the swap is local to ``handle_web_fetch_fallback``.
"""

from __future__ import annotations

import asyncio
import html
import ipaddress
import logging
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx2 as httpx

from anton.core.browser.page import PAGE_TEXT_HEADING
from anton.core.llm.web_sources import web_sources_event
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# External search provider adapters
# ─────────────────────────────────────────────────────────────────────────────

EXA_DEFAULT_BASE_URL = "https://api.exa.ai"
EXA_SEARCH_ENDPOINT = f"{EXA_DEFAULT_BASE_URL}/search"
BRAVE_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

_HTTP_TIMEOUT = 30.0

# ─────────────────────────────────────────────────────────────────────────────
# Retry policy (transient failures only)
# ─────────────────────────────────────────────────────────────────────────────

# web_fetch is GET-only, so retries are always idempotent. We retry ONLY
# transient failures and fail fast on permanent ones:
# - retry:    transient DNS (EAI_AGAIN), connect/read errors, timeouts, HTTP 5xx
# - no retry: NXDOMAIN, SSL/certificate errors, HTTP 4xx
# 2 attempts (1 retry): a transient blip almost always clears on the first
# retry, and a second retry mostly adds latency — up to _HTTP_TIMEOUT per extra
# attempt on a hang. Only ~6/42 observed failures were transient at all.
_MAX_FETCH_ATTEMPTS = 2
_FETCH_BACKOFF_BASE_S = 0.5  # single 0.5s pause before the retry

# Only these 5xx codes are transient. Others (501 Not Implemented, 505 HTTP
# Version Not Supported, 511 Network Authentication Required, ...) are permanent
# and must fail fast — retrying them just adds latency.
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})

# glibc EAI_AGAIN ("Temporary failure in name resolution") is a transient DNS
# error worth retrying; EAI_NONAME ("Name or service not known") is a permanent
# NXDOMAIN and must fail fast. getattr keeps import safe on platforms lacking it.
_TRANSIENT_GAI_ERRNOS = {getattr(socket, "EAI_AGAIN", -3)}


class _TransientFetchError(Exception):
    """Retryable fetch failure: transient DNS, connect/read error, timeout, or 5xx.

    The message is caller-facing — it is surfaced verbatim once retries are
    exhausted, so it must read as a normal ``web_fetch`` error string.
    """


@dataclass(frozen=True)
class _FetchResult:
    """Result of a single ``_fetch_once`` attempt, carrying audit metadata.

    ``status`` is the HTTP status code for any received response, or a short
    label ("blocked", "transport_error") for failures that never got one.
    """

    text: str  # caller-facing content or error message
    status: int | str
    num_bytes: int = 0


@dataclass(frozen=True)
class _SearchResult:
    """A formatted search response plus whether results were actually served.

    Carried for the same reason ``_FetchResult`` carries ``status`` (ENG-2677):
    the caller cannot tell a results block from an error message by reading it.
    The results block is arbitrary web prose — up to 20 snippets of 600
    characters — and routinely contains words like "failed", which is exactly
    what the ENG-1276 substring fallback scans for.
    """

    text: str
    served: bool  # True only when real hits were returned
    # The hits as {"url", "title", "snippet", "published_date"}, for the host
    # to show as sources (ENG-6076). Not what the model reads.
    hits: tuple[dict, ...] = ()


# ─────────────────────────────────────────────────────────────────────────────
# SSRF guard
# ─────────────────────────────────────────────────────────────────────────────

# Private/loopback/link-local/cloud-metadata ranges that must never be fetched
# server-side.  Cloud instance metadata (169.254.169.254) lives in link-local.
_BLOCKED_NETWORKS = [
    ipaddress.ip_network("127.0.0.0/8"),      # loopback
    ipaddress.ip_network("::1/128"),           # IPv6 loopback
    ipaddress.ip_network("10.0.0.0/8"),        # RFC1918 private
    ipaddress.ip_network("172.16.0.0/12"),     # RFC1918 private
    ipaddress.ip_network("192.168.0.0/16"),    # RFC1918 private
    ipaddress.ip_network("169.254.0.0/16"),    # link-local / cloud metadata
    ipaddress.ip_network("fe80::/10"),         # IPv6 link-local
    ipaddress.ip_network("fc00::/7"),          # IPv6 unique-local
    ipaddress.ip_network("100.64.0.0/10"),     # carrier-grade NAT / GCP metadata
    ipaddress.ip_network("0.0.0.0/8"),         # unspecified
]


# IPv6 prefixes that carry an IPv4 address in their last 32 bits (NAT64): the
# embedded address is what a translator connects to, so it is the one checked.
_NAT64_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


def _embedded_v4(ip: "ipaddress.IPv4Address | ipaddress.IPv6Address") -> "ipaddress.IPv4Address | None":
    """The IPv4 address an IPv6 one stands for (mapped, 6to4, Teredo, NAT64), or None."""
    if ip.version != 6:
        return None
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        return ip.teredo[1]
    if any(ip in net for net in _NAT64_NETWORKS):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def _is_blocked_ip(addr: str) -> bool:
    """Whether a server-side fetch must not reach `addr`: anything that is not
    a globally routable unicast address (private, loopback, link-local and
    cloud metadata, carrier-grade NAT, benchmarking, documentation, reserved,
    multicast, unspecified), checked again for the IPv4 address an IPv6 one
    embeds (`::ffff:127.0.0.1`, NAT64 `64:ff9b::a9fe:a9fe`)."""
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return True  # unparseable address → block
    embedded = _embedded_v4(ip)
    if embedded is not None:
        # The translation prefixes are not "global" themselves: the address
        # they carry decides.
        return _is_blocked_ip(str(embedded))
    if any(ip in net for net in _BLOCKED_NETWORKS):
        return True
    if ip.is_multicast or ip.is_unspecified or ip.is_loopback or ip.is_link_local or ip.is_reserved:
        return True
    return not ip.is_global


def _check_url_ssrf(url: str) -> str | None:
    """Return an error string if *url* targets a private/internal host, else None.

    Resolves the hostname to its IP addresses and rejects any that fall in
    private/loopback/link-local/cloud-metadata ranges.  This prevents both
    direct private-IP requests and 302-to-internal redirect bypasses (each
    redirect target is checked before following).

    Set ANTON_ALLOW_PRIVATE_FETCH=1 to disable (self-hosted / LAN use only).
    """
    if os.environ.get("ANTON_ALLOW_PRIVATE_FETCH") == "1":
        return None

    try:
        parsed = urlparse(url)
        host = parsed.hostname
        if not host:
            return f"Invalid URL — could not parse hostname: {url!r}"

        # Resolve all A/AAAA records and reject if any land in a blocked range.
        # Using all records (not just the first) guards against DNS round-robin
        # where one record is public and another is internal.
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror as exc:
            if exc.errno in _TRANSIENT_GAI_ERRNOS:
                raise _TransientFetchError(
                    f"DNS temporarily failed for {host!r}: {exc}"
                ) from exc
            return f"Could not resolve host {host!r}: {exc}"

        addrs = {info[4][0] for info in infos}
        for addr in addrs:
            if _is_blocked_ip(addr):
                return (
                    f"Fetch blocked: {host!r} resolves to a private or "
                    f"reserved address ({addr}). "
                    "Set ANTON_ALLOW_PRIVATE_FETCH=1 to allow fetching from "
                    "private/LAN addresses (self-hosted deployments only)."
                )
    except _TransientFetchError:
        raise  # let the retry loop handle transient DNS failures
    except Exception as exc:
        return f"SSRF pre-flight check failed for {url!r}: {exc}"

    return None


def exa_base_url(value: object) -> str:
    """``value`` as an Exa-compatible base URL, without a trailing slash (ENG-6076).

    Exa's own when ``value`` is unset or is not an http(s) URL with a host, so
    an unset or bad setting behaves exactly as before. The one check of the
    `exa_base_url` setting, used by the setting itself and by every search.
    """
    if not isinstance(value, str) or not value.strip():
        return EXA_DEFAULT_BASE_URL
    base = value.strip().rstrip("/")
    try:
        parsed = urlparse(base)
        ok = parsed.scheme in ("http", "https") and bool(parsed.hostname)
    except ValueError:
        ok = False
    if not ok:
        logger.warning("exa_base_url is not an http(s) URL; using Exa's own")
        return EXA_DEFAULT_BASE_URL
    return base


def exa_search_endpoint(base_url: object) -> str:
    """The ``/search`` endpoint under an Exa-compatible ``base_url``."""
    return f"{exa_base_url(base_url)}/search"


_MALFORMED_REPLY = "{provider} search failed: the search server's reply was not the expected JSON."


def _json_reply(resp: Any) -> dict | None:
    """The reply's JSON object, or None when it is not one (a compatible server
    can answer anything)."""
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _dict_items(value: Any) -> list[dict]:
    """The objects in a reply's list of results; nothing for anything else."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


async def _search_exa(
    query: str, api_key: str, max_results: int, base_url: str | None = None
) -> _SearchResult:
    """Hit the ``/search`` endpoint of Exa, or of an Exa-compatible server at
    ``base_url``, and format hits as markdown."""
    payload: dict[str, Any] = {
        "query": query,
        "num_results": max_results,
        # Include a short excerpt with each result so the model can answer
        # many questions without a follow-up fetch round-trip.
        "contents": {"text": {"max_characters": 600}},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.post(exa_search_endpoint(base_url), json=payload, headers=headers)
        if resp.status_code != 200:
            return _SearchResult(
                f"Exa search failed ({resp.status_code}): {resp.text[:500]}", served=False
            )
        data = _json_reply(resp)
    if data is None:
        return _SearchResult(_MALFORMED_REPLY.format(provider="Exa"), served=False)

    results = _dict_items(data.get("results"))
    if not results:
        # Tier 3: the search ran and found nothing. Not a tool failure.
        return _SearchResult(f"No results for query: {query!r}", served=False)
    lines = [f"Web search results for: {query!r} (Exa, {len(results)} hits)\n"]
    hits = []
    for i, r in enumerate(results, 1):
        title = r.get("title") or r.get("url") or "(untitled)"
        url = r.get("url") or ""
        snippet = (r.get("text") or "").strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "…"
        lines.append(f"{i}. **{title}**\n   {url}")
        if snippet:
            lines.append(f"   {snippet}")
        hits.append({"url": url, "title": r.get("title") or "", "snippet": snippet,
                     "published_date": r.get("publishedDate")})
    return _SearchResult("\n".join(lines), served=True, hits=tuple(hits))


async def _search_brave(query: str, api_key: str, max_results: int) -> _SearchResult:
    """Hit Brave Search's web endpoint and format hits as markdown."""
    headers = {
        "X-Subscription-Token": api_key,
        "Accept": "application/json",
    }
    params = {"q": query, "count": max_results}
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.get(BRAVE_SEARCH_ENDPOINT, headers=headers, params=params)
        if resp.status_code != 200:
            return _SearchResult(
                f"Brave search failed ({resp.status_code}): {resp.text[:500]}", served=False
            )
        data = _json_reply(resp)
    if data is None or not isinstance(data.get("web") or {}, dict):
        return _SearchResult(_MALFORMED_REPLY.format(provider="Brave"), served=False)

    web = _dict_items((data.get("web") or {}).get("results"))
    if not web:
        # Tier 3: the search ran and found nothing. Not a tool failure.
        return _SearchResult(f"No results for query: {query!r}", served=False)
    lines = [f"Web search results for: {query!r} (Brave, {len(web)} hits)\n"]
    hits = []
    for i, r in enumerate(web, 1):
        title = r.get("title") or r.get("url") or "(untitled)"
        url = r.get("url") or ""
        snippet = (r.get("description") or "").strip()
        lines.append(f"{i}. **{title}**\n   {url}")
        if snippet:
            lines.append(f"   {snippet}")
        # Brave marks query terms in descriptions with <strong>.
        hits.append({"url": url, "title": r.get("title") or "",
                     "snippet": html.unescape(re.sub(r"<[^>]*>", "", snippet)),
                     "published_date": r.get("page_age")})
    return _SearchResult("\n".join(lines), served=True, hits=tuple(hits))


# ─────────────────────────────────────────────────────────────────────────────
# Stdlib HTTP fetch + lightweight HTML extraction
# ─────────────────────────────────────────────────────────────────────────────


# Every piece of text a page carries reaches the model, including text the
# page hides (inline style, `hidden`, classes, colour, position). The
# untrusted-data heading and the `> ` prefix on each page line are the
# protection: no page line can pass for the tool's own lines or the person's.
# Known limits: markup in a `text/plain` body that starts with `<` is
# stripped as HTML; text in tags that do not end a line runs together, and
# an SVG icon's `title` inside a sentence splits that sentence.
class _TextExtractor(HTMLParser):
    """Tiny stdlib-only HTML→text converter.

    Skips ``script``/``style``/``noscript`` content, decodes character refs,
    and normalizes whitespace. Good enough for the model to read article-style
    pages; will produce noisy output for heavily JS-driven SPAs (acceptable
    for v1 — the future Exa ``/contents`` enhancement covers that case).
    """

    # Not ``head``: ``</head>`` is optional, and skipping from ``<head>`` on
    # dropped the whole of a page that leaves it out.
    _SKIP_TAGS = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        # Block-level tags and titles get an implicit newline so paragraphs
        # don't smush and a page or feed title stays on its own line.
        if tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "title"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        # Collapse runs of whitespace; preserve paragraph breaks.
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _strip_html(body: str) -> str:
    """Return the text of an HTML page, or ``""`` when it cannot be parsed.

    The raw body is never the fallback: it would carry script and style text.
    The exception type is logged.
    """
    parser = _TextExtractor()
    try:
        parser.feed(body)
    except Exception as exc:
        logger.warning("web_fetch could not parse an HTML page: %s", type(exc).__name__)
        return ""
    return parser.text()


async def _fetch_once(url: str, max_chars: int) -> _FetchResult:
    """One fetch attempt.

    Raises ``_TransientFetchError`` on retryable failures (transient DNS,
    connect/read errors, timeouts, HTTP 5xx); returns a ``_FetchResult`` on
    success or on any permanent failure (SSRF block, NXDOMAIN, SSL, HTTP 4xx).
    """
    # SSRF guard: resolve the initial URL before opening any connection.
    if err := _check_url_ssrf(url):
        return _FetchResult(err, status="blocked")

    try:
        # follow_redirects=False so we can inspect each redirect target before
        # following it — prevents a public URL redirecting to an internal one.
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT, follow_redirects=False
        ) as client:
            resp = await client.get(url, headers={"User-Agent": "AntonBot/1.0"})

            # Manually follow redirects, checking each destination for SSRF.
            hops = 0
            while resp.is_redirect and hops < 10:
                location = resp.headers.get("location", "")
                if not location:
                    break
                # Resolve relative redirects against the current URL.
                next_url = str(resp.next_request.url) if resp.next_request else location
                if err := _check_url_ssrf(next_url):
                    return _FetchResult(err, status="blocked")
                resp = await client.send(resp.next_request)
                hops += 1
    except httpx.TimeoutException as exc:
        raise _TransientFetchError(
            f"Fetch timed out after {_HTTP_TIMEOUT}s for {url}"
        ) from exc
    except httpx.HTTPError as exc:
        # A ConnectError wrapping an SSL/certificate failure is a permanent
        # config problem; every other transport error is a transient network
        # blip worth retrying.
        is_ssl = isinstance(exc, httpx.ConnectError) and isinstance(
            exc.__cause__, ssl.SSLError
        )
        # Error text can carry words the server chose (a header line, a
        # redirect scheme, a certificate hostname); only the type reaches the model.
        detail = type(exc).__name__
        if isinstance(exc, httpx.TransportError) and not is_ssl:
            raise _TransientFetchError(f"Fetch failed for {url}: {detail}") from exc
        return _FetchResult(f"Fetch failed for {url}: {detail}", status="transport_error")

    if resp.status_code in _RETRYABLE_STATUS:
        raise _TransientFetchError(f"Fetch returned HTTP {resp.status_code} for {url}")
    if resp.status_code >= 400:
        return _FetchResult(
            f"Fetch returned HTTP {resp.status_code} for {url}", status=resp.status_code
        )

    content_type = (resp.headers.get("content-type") or "").lower()
    body = resp.text

    if "html" in content_type or body.lstrip().startswith("<"):
        text = _strip_html(body)
    else:
        text = body

    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True

    num_bytes = len(resp.content)
    header = f"Fetched {url} (HTTP {resp.status_code}, {num_bytes} bytes)"
    # Every page line starts with "> ", so no page line can start a line and
    # pass for one of the tool's own lines. splitlines() also splits on the
    # rarer breaks (\r, \x85, U+2028...) a model may read as a new line.
    page_lines = "".join(f"\n> {line}" for line in text.splitlines())
    suffix = "\n... [truncated]" if truncated else ""
    return _FetchResult(
        f"{header}\n\n{PAGE_TEXT_HEADING}{page_lines}{suffix}",
        status=resp.status_code,
        num_bytes=num_bytes,
    )


def _redact_url(url: str) -> str:
    """Reduce a URL to scheme://host[:port]/<N chars> for logging.

    A model-supplied URL can carry credentials in the query (``?api_key=…``),
    in userinfo (``user:pass@host``), or in the path itself: Slack and Discord
    webhooks and Telegram bot URLs put their token in a path segment. So the
    log keeps the scheme and host, replaces a non-root path with its length,
    marks a query as ``?<redacted>``, and drops userinfo and the fragment.
    """
    try:
        parts = urlparse(url)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
    except ValueError:
        return "<unparseable-url>"
    path = parts.path if parts.path in ("", "/") else f"/<{len(parts.path)} chars>"
    base = f"{parts.scheme}://{host}{path}"
    return f"{base}?<redacted>" if parts.query else base


def _log_fetch(
    url: str,
    status: object,
    num_bytes: int,
    attempts: int,
    started: float,
    *,
    level: int,
) -> None:
    """Emit one structured audit line per web_fetch call."""
    logger.log(
        level,
        "web_fetch url=%s method=GET status=%s bytes=%d attempts=%d elapsed_ms=%d",
        _redact_url(url),
        status,
        num_bytes,
        attempts,
        int((time.monotonic() - started) * 1000),
    )


async def _fetch_url(url: str, max_chars: int) -> _FetchResult:
    """GET a URL with bounded retry on transient failures.

    GET is idempotent, so retrying is safe. Permanent failures (4xx, NXDOMAIN,
    SSL) short-circuit inside ``_fetch_once`` and never reach a second attempt.
    Emits exactly one structured log line per call, whatever the outcome.

    Returns the whole ``_FetchResult``, not just ``.text`` (ENG-2677). The
    status is the caller's only honest way to tell a fetched page from an
    error message: both arrive as prose, and the error prose is indistinguishable
    from page content that happens to discuss errors. Flattening it here was
    what forced the verdict to be guessed from the text downstream.
    """
    started = time.monotonic()
    last_error = ""
    for attempt in range(1, _MAX_FETCH_ATTEMPTS + 1):
        try:
            outcome = await _fetch_once(url, max_chars)
        except _TransientFetchError as exc:
            last_error = str(exc)
            if attempt < _MAX_FETCH_ATTEMPTS:
                await asyncio.sleep(_FETCH_BACKOFF_BASE_S * 2 ** (attempt - 1))
            continue
        _log_fetch(
            url, outcome.status, outcome.num_bytes, attempt, started, level=logging.INFO
        )
        return outcome

    _log_fetch(
        url, "transient_giveup", 0, _MAX_FETCH_ATTEMPTS, started, level=logging.WARNING
    )
    return _FetchResult(
        f"{last_error} (gave up after {_MAX_FETCH_ATTEMPTS} attempts)",
        status="transient_giveup",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Handlers + ToolDefs
# ─────────────────────────────────────────────────────────────────────────────


_NO_PROVIDER_MSG = (
    "No search provider configured for this LLM endpoint. Web search is "
    "unavailable in this session; if you're running the anton CLI standalone, "
    "run `anton setup search` to configure Exa.ai or Brave Search."
)


def has_search_credential(settings: object) -> bool:
    """Whether ``settings`` has a usable Exa/Brave key for the fallback handler.

    Shared by the registration gate (``ChatSession.__init__`` skips registering
    ``WEB_SEARCH_FALLBACK_TOOL`` when this is False) and the handler itself, so
    the two can't drift out of sync.
    """
    provider = (getattr(settings, "external_search_provider", None) or "").lower()
    if provider == "exa":
        return bool(getattr(settings, "exa_api_key", None))
    if provider == "brave":
        return bool(getattr(settings, "brave_api_key", None))
    return False


SearchProvider = Literal["exa", "brave"]
SEARCH_PROVIDER_EXA: SearchProvider = "exa"
SEARCH_PROVIDER_BRAVE: SearchProvider = "brave"
SEARCH_PROVIDERS: tuple[SearchProvider, ...] = (SEARCH_PROVIDER_EXA, SEARCH_PROVIDER_BRAVE)
#: How each provider's key shows in scrubbed output: its setting's env name.
SEARCH_KEY_LABELS: dict[str, str] = {
    SEARCH_PROVIDER_EXA: "ANTON_EXA_API_KEY",
    SEARCH_PROVIDER_BRAVE: "ANTON_BRAVE_API_KEY",
}


@dataclass(frozen=True)
class ExternalSearch:
    """The search provider a host configured for endpoints without native web
    search (ENG-6076): Exa (or an Exa-compatible server at ``base_url``) or
    Brave. ``api_key`` is a secret: never logged, and scrubbed from what the
    model reads. ``allow_private`` lets ``base_url`` name a private or local
    address, which only the person's own machine (desktop, CLI) allows."""

    provider: SearchProvider
    api_key: str = field(repr=False)
    base_url: str | None = None
    allow_private: bool = False


def external_search_config(settings: object, *, allow_private: bool = False) -> ExternalSearch | None:
    """The configured provider in ``settings``, or None (as ``has_search_credential``)."""
    if not has_search_credential(settings):
        return None
    provider = (getattr(settings, "external_search_provider", None) or "").lower()
    if provider == SEARCH_PROVIDER_EXA:
        base_url = exa_base_url(getattr(settings, "exa_base_url", None))
        return ExternalSearch(
            SEARCH_PROVIDER_EXA, settings.exa_api_key,
            None if base_url == EXA_DEFAULT_BASE_URL else base_url, allow_private,
        )
    return ExternalSearch(SEARCH_PROVIDER_BRAVE, settings.brave_api_key, None, allow_private)


def private_search_allowed(surface: object) -> bool:
    """Whether a session on ``surface`` may search a private or local address:
    only on the person's own machine (desktop, CLI). A server, or an unknown
    surface, checks."""
    from anton.core.llm.tracing import SURFACE_CLI, SURFACE_DESKTOP

    return surface in (SURFACE_DESKTOP, SURFACE_CLI)


async def external_search(config: ExternalSearch | None, query: str, max_results: int) -> _SearchResult | None:
    """Run ``query`` on ``config``'s provider; None when there is none.

    A custom ``base_url`` is checked against private and internal addresses
    first (``_check_url_ssrf``) unless ``config.allow_private``.
    """
    if config is None:
        return None
    if config.provider == SEARCH_PROVIDER_EXA:
        if config.base_url and not config.allow_private:
            try:
                blocked = await asyncio.to_thread(_check_url_ssrf, config.base_url)
            except _TransientFetchError as exc:
                blocked = str(exc)
            if blocked:
                return _SearchResult(f"Exa search failed: the configured search server was refused. {blocked}",
                                     served=False)
        return await _search_exa(query, config.api_key, max_results, config.base_url)
    if config.provider == SEARCH_PROVIDER_BRAVE:
        return await _search_brave(query, config.api_key, max_results)
    return None


async def handle_web_search_fallback(
    session: "ChatSession", tc_input: dict
) -> "str | ToolOutcome":
    """Search the web through the configured provider.

    Verdicts (ENG-2677) — the same defect as `web_fetch` had, for the same
    reason. On success this returns a results block of up to 20 snippets at 600
    characters each: arbitrary web prose, which the ENG-1276 substring fallback
    scanned for "failed" / "timed out". One snippet about a failed merger made a
    working search count as a failed tool call.

    * `ok=True`  — real hits were returned.
    * `ok=None`  — everything else, deliberately: a provider error, "no
      results", or no configured provider. "No results" is tier 3 (the search
      ran and found nothing, cf. `recall_skill`'s NO MATCH); the provider-error
      string contains "failed" and so is already counted by the substring
      fallback, exactly as it is today.

    No branch returns `ok=False`, so this can only remove a nudge or breaker
    firing, never add one.
    """
    query = (tc_input.get("query") or "").strip()
    if not query:
        return "web_search requires a non-empty `query`."
    max_results = int(tc_input.get("max_results") or 5)
    max_results = max(1, min(max_results, 20))

    settings = session._settings
    if not has_search_credential(settings):
        return _NO_PROVIDER_MSG

    found = await external_search(
        external_search_config(settings, allow_private=private_search_allowed(getattr(session, "_surface", None))),
        query, max_results,
    )
    if found is None:
        return _NO_PROVIDER_MSG
    return ToolOutcome(
        content=found.text,
        ok=True if found.served else None,
        web_sources=web_sources_event(tool_use_id=None, query=query, sources=found.hits),
    )


async def handle_web_fetch_fallback(
    session: "ChatSession", tc_input: dict
) -> "str | ToolOutcome":
    """Fetch a URL and return its text.

    Verdicts (ENG-2677). `ok` drives the per-tool error streak, so it fires the
    resilience nudge at 2 consecutive failures and the circuit breaker at 5 —
    a verdict here is a behaviour decision, not a label.

    * `ok=True` — a 2xx response, i.e. we returned a page. **This is the whole
      point of the change.** On success this handler returns the PAGE CONTENT,
      up to 20,000 characters of arbitrary prose, and the ENG-1276 substring
      fallback scans it for the words "failed" / "timed out" / "[error]".
      An ordinary article about a failed merger, a postmortem, or a refund
      policy therefore counted as a FAILED tool call — five such pages in a row
      told the agent to stop retrying an approach that was working, and the
      richer the page the likelier the misjudgement.

    * `ok=None` — everything else, DELIBERATELY, not an oversight. A 404 is not
      a tool failure: the tool worked and the answer was negative, which is the
      tier-3 category `recall_skill`'s NO MATCH family already occupies (see
      ENG-2248). Whether repeated 403/404 should eventually nudge is a real
      product question with its own before/after on the nudge rate, and it gets
      its own ticket rather than riding along here.

    Because no branch returns `ok=False`, this change can only ever REMOVE a
    nudge or breaker firing, never add one. Timeouts and transport errors keep
    counting exactly as they do today, via the substring fallback.

    **Expected side effect on the root-cause ledger.** `_record_root_cause`
    returns early on `ok=True`, so a successful page mentioning "failed" no
    longer books a phantom failure. Measured before/after on one such page:
    `failures=1, tiers={'unclassified': 1}` -> `failures=0, tiers={}`. So
    `root_cause_failures` and `root_cause_unclassified` will DROP for this
    cohort after release. That is the noise leaving, not tool health improving
    — do not read the drop as fewer real failures.
    """
    del session  # unused — fetch needs no settings
    url = (tc_input.get("url") or "").strip()
    if not url:
        return "web_fetch requires a `url`."
    if not (url.startswith("http://") or url.startswith("https://")):
        return f"web_fetch only supports http(s) URLs; got: {url!r}"
    if len(url.splitlines()) > 1:
        # The URL is echoed in the result and in error messages; a line break
        # in it could start a line that passes for one of the tool's own.
        return f"web_fetch URLs cannot contain line breaks; got: {url!r}"
    max_chars = int(tc_input.get("max_chars") or 20000)
    max_chars = max(500, min(max_chars, 200_000))
    result = await _fetch_url(url, max_chars)
    served = isinstance(result.status, int) and 200 <= result.status < 300
    return ToolOutcome(content=result.text, ok=True if served else None)


WEB_SEARCH_FALLBACK_TOOL = ToolDef(
    name="web_search",
    description=(
        "Search the web for up-to-date information. Returns a ranked list of "
        "results with title, URL, and a short excerpt. Use this when you need "
        "facts that may have changed recently, breaking news, or to discover "
        "URLs to fetch in detail. Backed by Exa.ai or Brave Search."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum results to return (1-20, default 5).",
            },
        },
        "required": ["query"],
    },
    handler=handle_web_search_fallback,
)


WEB_FETCH_FALLBACK_TOOL = ToolDef(
    name="web_fetch",
    description=(
        "Fetch a URL and return its text content. Strips HTML markup; works "
        "best on article-style pages. Use this after web_search when you need "
        "the full body of a result, or directly when the user provides a URL. "
        "The page text comes back marked as untrusted website data, each line "
        "prefixed with '> '."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Absolute http(s) URL to fetch.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum characters of page text to return (default 20000, max 200000).",
            },
        },
        "required": ["url"],
    },
    handler=handle_web_fetch_fallback,
)
