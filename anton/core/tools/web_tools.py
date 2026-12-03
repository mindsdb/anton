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
  Anton already depends on transitively through the LLM SDKs) plus an
  HTML→text step that drops text a person cannot see, so it does not need
  a third-party key.

Future enhancement (intentionally deferred from v1): when
``external_search_provider == "exa"`` and ``exa_api_key`` is set, ``web_fetch``
could route through Exa's ``/contents`` endpoint instead of stdlib HTTP for
higher-quality extraction (handles paywalls, JS-rendered nav, ad/boilerplate
stripping). Held back for now to keep behavior uniform across Exa, Brave, and
unconfigured users — the swap is local to ``handle_web_fetch_fallback``.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx2 as httpx
from selectolax.lexbor import LexborHTMLParser

from anton.core.browser.page import PAGE_TEXT_HEADING
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# External search provider adapters
# ─────────────────────────────────────────────────────────────────────────────

EXA_SEARCH_ENDPOINT = "https://api.exa.ai/search"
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


def _is_blocked_ip(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return True  # unparseable address → block
    return any(ip in net for net in _BLOCKED_NETWORKS)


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


async def _search_exa(query: str, api_key: str, max_results: int) -> _SearchResult:
    """Hit Exa's ``/search`` endpoint and format hits as markdown."""
    payload: dict[str, Any] = {
        "query": query,
        "num_results": max_results,
        # Include a short excerpt with each result so the model can answer
        # many questions without a follow-up fetch round-trip.
        "contents": {"text": {"max_characters": 600}},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.post(EXA_SEARCH_ENDPOINT, json=payload, headers=headers)
        if resp.status_code != 200:
            return _SearchResult(
                f"Exa search failed ({resp.status_code}): {resp.text[:500]}", served=False
            )
        data = resp.json()

    results = data.get("results") or []
    if not results:
        # Tier 3: the search ran and found nothing. Not a tool failure.
        return _SearchResult(f"No results for query: {query!r}", served=False)
    lines = [f"Web search results for: {query!r} (Exa, {len(results)} hits)\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title") or r.get("url") or "(untitled)"
        url = r.get("url") or ""
        snippet = (r.get("text") or "").strip()
        if len(snippet) > 600:
            snippet = snippet[:600] + "…"
        lines.append(f"{i}. **{title}**\n   {url}")
        if snippet:
            lines.append(f"   {snippet}")
    return _SearchResult("\n".join(lines), served=True)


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
        data = resp.json()

    web = (data.get("web") or {}).get("results") or []
    if not web:
        # Tier 3: the search ran and found nothing. Not a tool failure.
        return _SearchResult(f"No results for query: {query!r}", served=False)
    lines = [f"Web search results for: {query!r} (Brave, {len(web)} hits)\n"]
    for i, r in enumerate(web, 1):
        title = r.get("title") or r.get("url") or "(untitled)"
        url = r.get("url") or ""
        snippet = (r.get("description") or "").strip()
        lines.append(f"{i}. **{title}**\n   {url}")
        if snippet:
            lines.append(f"   {snippet}")
    return _SearchResult("\n".join(lines), served=True)


# ─────────────────────────────────────────────────────────────────────────────
# HTTP fetch + HTML text extraction
# ─────────────────────────────────────────────────────────────────────────────


# Which page text a person cannot see, and so never reaches the model. The
# untrusted-data heading in front of every fetched page is the protection;
# this filter is best effort against one closed list, and any other way of
# hiding text is a known limit whose text arrives under that heading
# (stylesheet rules, colour, size, opacity, position, `aria-hidden`, `object`
# fallback, MathML annotations, closed `select` options, SVG `defs` and
# `metadata`, unslotted shadow-root content, `progress`/`meter` text...).
#
# HTML standard, Rendering, 15.3.1 "Hidden elements": the browser's own
# `display: none` list. `noscript` is on it because a person's browser runs
# scripts, which is also why the page is parsed with scripting on.
_HIDDEN_ELEMENTS = frozenset({
    "area", "base", "basefont", "datalist", "head", "link", "meta", "noembed",
    "noframes", "noscript", "param", "rp", "script", "style", "template", "title",
})
# Content a browser never renders: an iframe shows its document, not its
# children, and fallback content shows only where the element is unsupported.
_UNRENDERED_CONTENT = frozenset({"iframe", "canvas", "audio", "video"})
# SVG 2: `desc` is not rendered as text. SVG `title` is caught by "title" above.
_SVG_UNRENDERED = frozenset({"desc"})
# An RSS or Atom `title` is a headline, not the hidden HTML `title`. It is
# recognised by its parent in the parsed tree, never by the Content-Type or
# a sniff of the body, which the server controls, and it is exempt only from
# the `_HIDDEN_ELEMENTS` entry: every other hiding rule still applies. Known
# limit: in an HTML page a browser hides every `title`, so a page that wraps
# one in a feed element gets its text through, under the untrusted heading.
_FEED_PARENTS = frozenset({"channel", "item", "entry", "feed", "source", "textinput"})
_BLOCK_TAGS = frozenset({"p", "br", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"})
_CSS_COMMENT = re.compile(r"/\*.*?(?:\*/|$)", re.S)
_IMPORTANT = re.compile(r"!\s*important$")
_WATCHED_CSS = frozenset({"display", "visibility", "content-visibility"})
# Pushed after a block element's children, so its text ends a line.
_LINE_BREAK = object()


def _css_declarations(style: str) -> list[tuple[str, str]]:
    """Inline ``style`` text as lower-cased ``(property, value)`` pairs.

    Comments are removed first and ``!important`` is dropped. A ``;`` inside
    a quoted value can split a declaration wrongly; for the three watched
    properties that only ever hides more, never less.
    """
    declarations = []
    for part in _CSS_COMMENT.sub("", style).split(";"):
        name, sep, value = part.partition(":")
        if sep:
            value = _IMPORTANT.sub("", value.strip().lower()).strip()
            declarations.append((name.strip().lower(), value))
    return declarations


def _css_hides(declarations: list[tuple[str, str]], prop: str, values: tuple[str, ...]) -> bool:
    """Whether any declaration sets ``prop`` to one of ``values``, failing closed.

    Any matching declaration counts, even one a later declaration overrides,
    and a CSS escape (backslash) in a property name, or in a watched
    property's value, counts as hidden: escapes are a way to spell ``none``
    that a plain comparison would miss.
    """
    for name, value in declarations:
        if "\\" in name:
            return True
        if name == prop and ("\\" in value or value in values):
            return True
    return False


def _subtree_hidden(
    tag: str, attrs: dict[str, str | None], in_svg: bool, feed_title: bool = False
) -> bool:
    """Whether an element hides itself and everything inside it.

    ``feed_title`` marks a feed headline, which skips only the hidden-element
    list; the attribute, popover and inline-style rules apply to it as to any
    element.
    """
    if (tag in _HIDDEN_ELEMENTS and not feed_title) or tag in _UNRENDERED_CONTENT:
        return True
    if in_svg and tag in _SVG_UNRENDERED:
        return True
    if "hidden" in attrs:
        return True
    # HTML standard, Rendering, flow content: `dialog:not([open])` and
    # `[popover]:not(:popover-open)`. A fetched page has no open popover;
    # `<dialog open popover>` is shown by a browser and dropped here.
    if (tag == "dialog" and "open" not in attrs) or "popover" in attrs:
        return True
    declarations = _css_declarations(attrs.get("style") or "")
    if _css_hides(declarations, "display", ("none",)):
        return True
    if _css_hides(declarations, "content-visibility", ("hidden",)):
        return True
    # SVG presentation attribute; on an HTML element it means nothing.
    return in_svg and (attrs.get("display") or "").strip().lower() == "none"


def _invisible(attrs: dict[str, str | None], in_svg: bool, inherited: bool) -> bool:
    """Whether an element's own text is invisible, following CSS inheritance.

    ``visibility`` is inherited, and a descendant that sets ``visible`` shows
    again. ``initial`` and the other keywords keep the inherited value here,
    though a browser would show ``initial``: that only drops more text.
    """
    hiding = ("hidden", "collapse")
    declarations = _css_declarations(attrs.get("style") or "")
    if _css_hides(declarations, "visibility", hiding):
        return True
    svg_value = (attrs.get("visibility") or "").strip().lower() if in_svg else ""
    if svg_value in hiding:
        return True
    if ("visibility", "visible") in declarations or svg_value == "visible":
        return False
    return inherited


def _is_feed_title(node: Any, tag: str, in_svg: bool) -> bool:
    """Whether ``node`` is a feed headline: a ``title`` inside a feed element.

    An SVG ``title`` never is: SVG does not render it, whatever its parent.
    """
    if tag != "title" or in_svg:
        return False
    return (node.parent.tag or "").lower() in _FEED_PARENTS


def _rendered_children(node: Any, tag: str, attrs: dict[str, str | None]) -> list[Any]:
    """The children of ``node`` a browser renders.

    A ``details`` without ``open`` shows only its first ``summary`` child
    (HTML standard, the details element); every other element shows all.
    """
    children = []
    child = node.first_child
    while child is not None:
        children.append(child)
        child = child.next
    if tag == "details" and "open" not in attrs:
        summaries = [c for c in children if c.is_element_node and (c.tag or "").lower() == "summary"]
        return summaries[:1]
    return children


def _strip_html(body: str) -> str:
    """Return the text of an HTML page that a person would see.

    Parses with lexbor, which builds the element tree the HTML standard
    defines, with scripting on as in a person's browser, and walks it with an
    explicit stack so a deeply nested page cannot exhaust recursion. Hidden
    subtrees (see ``_HIDDEN_ELEMENTS`` and the helpers above) are skipped.
    Block elements end a line; each line is stripped and empty lines are
    dropped. When the page cannot be parsed, returns an empty string rather
    than the raw body, which would carry the hidden text.
    """
    try:
        tree = LexborHTMLParser(body, scripting=True)
    except Exception as exc:
        logger.warning("web_fetch could not parse an HTML page: %s", type(exc).__name__)
        return ""
    chunks: list[str] = []
    stack: list[Any] = [(tree.root, False, False)] if tree.root is not None else []
    while stack:
        item = stack.pop()
        if item is _LINE_BREAK:
            chunks.append("\n")
            continue
        node, invisible, in_svg = item
        if node.is_text_node:
            if not invisible:
                chunks.append(node.text_content or "")
            continue
        if not node.is_element_node:
            continue
        tag = (node.tag or "").lower()
        attrs = node.attributes
        in_svg = in_svg or tag == "svg"
        feed_title = _is_feed_title(node, tag, in_svg)
        if _subtree_hidden(tag, attrs, in_svg, feed_title):
            continue
        invisible = _invisible(attrs, in_svg, invisible)
        if tag in _BLOCK_TAGS or tag in _FEED_PARENTS or feed_title:
            stack.append(_LINE_BREAK)
        for child in reversed(_rendered_children(node, tag, attrs)):
            stack.append((child, invisible, in_svg))
    lines = [line.strip() for line in "".join(chunks).splitlines()]
    return "\n".join(line for line in lines if line)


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
        if isinstance(exc, httpx.TransportError) and not is_ssl:
            raise _TransientFetchError(f"Fetch failed for {url}: {exc}") from exc
        return _FetchResult(f"Fetch failed for {url}: {exc}", status="transport_error")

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

    provider = (getattr(settings, "external_search_provider", None) or "").lower()
    if provider == "exa":
        found = await _search_exa(query, settings.exa_api_key, max_results)
    elif provider == "brave":
        found = await _search_brave(query, settings.brave_api_key, max_results)
    else:
        return _NO_PROVIDER_MSG
    return ToolOutcome(content=found.text, ok=True if found.served else None)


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
