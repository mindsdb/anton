"""Verifiers for the artifact-generation FSM.

`verify_frontend` and `evaluate_backend` are pure functions (deterministic,
no I/O) so they are fully unit-testable. `verify_backend` is the async glue
that installs deps in the scratchpad venv, imports the module in a subprocess
with a timeout, and folds the result into `evaluate_backend`.
"""
from __future__ import annotations

import ast
import asyncio
import functools
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from anton.core.artifacts.web_fonts import is_font_url, is_web_font_stylesheet
from anton.core.artifacts import html_lint, render_check
from anton.core.artifacts.geography import GeographyRequirement, check_geography
from anton.core.artifacts.html_lint import lint_html, lint_url
from anton.core.artifacts.preview_policy import DEFAULT, PagePolicy, PreviewPolicy, host_urls, no_host_but
from anton.core.artifacts.render_check import RenderFinding
from anton.core.artifacts.report_tools import shown_markup
from anton.core.backends.seatbelt import SeatbeltSandbox, seatbelt_of
from anton.core.backends.sandbox import (
    CellSandbox,
    ReadPolicy,
    SandboxedSpawn,
    agent_env,
    cell_sandbox_of,
    inherits_server_env,
)
from anton.core.utils.scratchpad import install_call_failed
from anton.utils.datasources import scrub_output

from anton.core.artifacts.live_data_guidance import data_service_in_page

from .state import BrowserCheck, VerifyResult

_FETCH_CALL = re.compile(r"""fetch\s*\(\s*(?:api\s*\(\s*)?['"]([^'"]+)['"]""")
# Every literal `fetch()` target, template literals included: the `api()`
# helper is the documented shape, and a path with a parameter is written as
# `fetch(api(`/api/rooms/${code}`))` — backticks, which `_FETCH_CALL` never
# saw. A non-literal first argument (a variable) is not a match and is not
# checked: there is nothing static to compare. Group 3 catches a `+` right
# after the literal — `fetch(api('/api/rooms/' + code))` — where the literal
# is a prefix of the path, not the path: compared as written it normalises
# to `/api/rooms` and fails a contract that only has `/api/rooms/{code}`.
# Such a call is skipped like a variable.
_FETCH_TARGET = re.compile(
    r"""fetch\s*\(\s*(?:api\s*\(\s*)?(['"`])(.*?)\1(\s*\+)?""", re.S
)
_API_METHODS = ("get", "post", "put", "patch", "delete")
_HEALTH_PATH = "/api/health"


# Rule 4's one exception: a data file of an npm package, pinned to an exact
# version, on a host the policy lets a page fetch from (`connect_hosts`), such
# as a map atlas. A URL passed through api() is not one: api() prefixes the
# backend's base and breaks it.
# Each segment after the version must not start with `.`: that rejects `.` and
# `..`, which a CDN would resolve out of the pinned package.
_PINNED_DATA_PATH = re.compile(
    r"/npm/(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*@[0-9]+\.[0-9]+\.[0-9]+"
    r"(?:/[A-Za-z0-9_-][A-Za-z0-9._-]*)+"
)
# The opening of a `fetch(` or `EventSource(` call, up to its first argument.
# The global is caught bare or as `window.`/`self.`/`globalThis.`;
# `cache.fetch(` is some object's own method and `prefetch(` another name.
# `(?=[wsgfE])` holds the first letters, so the engine skips to candidates.
_CALL_HEAD = (
    r"""(?=[wsgfE])(?<![\w$.])(?:(?:window|self|globalThis)\.)?"""
    r"""(?P<name>fetch|EventSource)\s*\(\s*"""
)
# A `fetch()` or `new EventSource()` whose first argument is a string or
# template literal with an absolute http(s) URL, directly or through `api()`.
# Names are case-sensitive, as in JS; only the scheme is not. Not seen: a
# scheme built in JS (`${proto}://host`).
_ABSOLUTE_CALL = re.compile(
    _CALL_HEAD + r"""(?P<api>api\s*\(\s*)?['"`](?P<url>(?i:https?)://[^'"`\s)]*)"""
)


def _host_is_interpolated(url: str) -> bool:
    """Whether a template literal starts the host with an interpolation
    (`https://${host}/x`): such a URL cannot be checked without running the
    page. A literal host followed by one (`https://example.com${path}`,
    `…:${port}`) is checked: the request goes to that host whatever follows."""
    return url.split("://", 1)[1].startswith("${")


def _fetch_allowed_absolute(via_api: bool, url: str, hosts: tuple[str, ...]) -> bool:
    """Whether an absolute `fetch()` or `new EventSource()` target is a file
    of an exact-version npm package on one of `hosts`, called directly. An
    interpolated file part (`${name}`) fails: it may become `..`. Scheme and
    host compare case-insensitively and the path as written, so
    `https://cdn.jsdelivr.net.evil.com/npm/`, `/gh/`, a version range or tag,
    and a path with a `.`/`..` segment or an encoded dot all fail."""
    if via_api:
        return False
    for host in hosts:
        origin = f"https://{host}/"
        if url[: len(origin)].lower() == origin:
            path = re.split(r"[?#]", url[len(origin) - 1:], maxsplit=1)[0]
            return "%2e" not in path.lower() and _PINNED_DATA_PATH.fullmatch(path) is not None
    return False


def _data_file_hint(page: PagePolicy) -> str | None:
    """Where a page may fetch a data file from, or None when from nowhere."""
    if not page.connect_hosts:
        return None
    return " or ".join(f"https://{host}/npm/<package>@<exact version>/..." for host in page.connect_hosts)


def normalise_api_path(path: str) -> str:
    """`/api/rooms/{code}/` and `/api/rooms/{id}` compare equal: parameter
    names are the contract writer's to choose, the segments are not."""
    return re.sub(r"\{[^}]*\}", "{}", str(path).rstrip("/"))


def contract_operations(api_spec: str | None) -> set[str] | None:
    """`METHOD /normalised/path` for every operation `openapi.json` defines.

    None — not an empty set — when there is no usable contract (no document,
    not JSON, no `paths`): the callers then skip the comparison instead of
    reporting every route as undeclared. `/api/health` is left out on both
    sides; it is a launcher requirement, not part of the contract.
    """
    if not api_spec:
        return None
    try:
        spec = json.loads(api_spec)
    except (TypeError, json.JSONDecodeError):
        return None
    paths = spec.get("paths") if isinstance(spec, dict) else None
    if not isinstance(paths, dict) or not paths:
        return None
    ops: set[str] = set()
    for path, methods in paths.items():
        key = normalise_api_path(path)
        if key == _HEALTH_PATH or not isinstance(methods, dict):
            continue
        for method in _API_METHODS:
            if isinstance(methods.get(method), dict):
                ops.add(f"{method.upper()} {key}")
    return ops or None


def contract_paths(operations: set[str] | None) -> set[str] | None:
    """The normalised paths behind `contract_operations`, or None with it."""
    if operations is None:
        return None
    return {op.split(" ", 1)[1] for op in operations}


def _fetch_path_key(raw: str) -> str | None:
    """The contract key a literal `fetch()` target compares under, or None
    when there is nothing to compare: an absolute URL (flagged elsewhere), a
    call outside `/api/` (flagged elsewhere), the health route."""
    target = raw.strip()
    if target.lower().startswith("http"):
        return None
    # `${API_BASE}/api/items` — the base spliced in by hand instead of `api()`.
    target = re.sub(r"^\$\{[^}]*\}", "", target)
    target = target.split("?", 1)[0]
    # `${code}` inside the path is a parameter, same as `{code}` in the contract.
    target = re.sub(r"\$\{[^}]*\}", "{}", target)
    if not target.startswith("/api/"):
        return None
    key = normalise_api_path(target)
    return None if key == _HEALTH_PATH else key
# The body of a tag, scanned for attributes in a second step so that every
# `src`/`href` of one tag is seen. Two steps also keep it linear: a single
# `<[a-z][^>]*?…(src|href)` pattern rescanned to the next `>` from every `<b`
# of embedded data, which is quadratic in the page size.
_TAG_BODY = re.compile(r"<[a-z][^>]*", re.I)
# A `src`/`href` value that starts with exactly one `/`: a path from the root.
# `(?<![\w-])` keeps `data-src`/`data-href` out; `(?![/\\])` lets `//host` and
# `/\host` through (browsers read both as another host). Quoted or not, with
# leading spaces the browser strips; `\\?` takes the escaped quote of HTML held
# in a JS string (`"<a href=\"/x\">"`), which innerHTML makes a real link. The
# quote and the spaces after it are one optional group, so a run of spaces
# stays linear. `(?=[sh])` lets the engine skip to candidate letters.
_ROOT_RELATIVE_ATTR = re.compile(
    r"""(?=[sh])(?<![\w-])(?P<name>src|href)\s*=\s*(?:\\?['"]\s*)?(?P<value>/(?![/\\])[^\s'"<>\\]*)""",
    re.I,
)
# What every `_ROOT_RELATIVE_ATTR` match contains, anchored on a literal so a
# page without any such text skips the per-tag pass in a few milliseconds.
_ROOT_RELATIVE_ATTR_GATE = re.compile(r"""=\s*(?:\\?['"]\s*)?/(?![/\\])""")
_LINK_TAG = re.compile(r"<link\b", re.I)
_LINK_REL = re.compile(
    r"""(?<![\w-])rel\s*=\s*\\?(?:['"](?P<quoted>[^'"<>]*)|(?P<bare>[^\s'"<>\\]+))""",
    re.I,
)
# The only `<link>` relations that load something into the page. Icons, the
# manifest, canonical and alternate links are read for the top-level page or
# not fetched at all, so a root-relative `href` on them breaks nothing.
_LOADING_LINK_RELS = frozenset({"stylesheet", "preload", "modulepreload", "prefetch"})
# A `fetch()` or `new EventSource()` whose first argument is a string literal
# from the root, i.e. not wrapped in `api()`; `re.S` for multi-line template
# literals.
_ROOT_RELATIVE_CALL = re.compile(
    _CALL_HEAD + r"""(?P<quote>['"`])(?P<value>/(?![/\\]).*?)(?P=quote)""",
    re.S,
)
# The page gets one retry, so the message names enough paths for a page full
# of copied links to be fixed in one go.
_ROOT_RELATIVE_SHOWN = 20
_ROOT_RELATIVE_VALUE_MAX = 80
_HINT_RELATIVE = (
    "Use a relative path for files and links, e.g. logo.png, "
    "or a full https:// URL for an external page."
)
_HINT_STATIC = (
    "A fullstack page is itself served from static/, "
    "so a file in static/ is app.js, not static/app.js."
)
_HINT_API_ATTR = "Set an API address in an attribute from JS: a.href = api('/api/export')."
_HINT_API_CALL = (
    "Call the API through api(): fetch(api('/api/items')), "
    "new EventSource(api('/api/stream'))."
)
_HINT_EMBED = "Embed the data in the page instead of fetching it."
_SCRIPT_TAG = re.compile(r"<script\b[^>]*>", re.I)
_IMG_TAG = re.compile(r"<img\b[^>]*>", re.I)
_SRC_ATTR = re.compile(r"""(?<![\w-])src\s*=\s*(?:['"](?P<quoted>[^'"]*)['"]|(?P<bare>[^\s'"<>]+))""", re.I)
_HREF_ATTR = re.compile(r"""(?<![\w-])href\s*=\s*(?:['"](?P<quoted>[^'"]*)['"]|(?P<bare>[^\s'"<>]+))""", re.I)
# `import x from 'https://…'`, `import 'https://…'` and `import('https://…')`
# in a module script: loaded under the same `script-src`.
_MODULE_IMPORT = re.compile(
    r"""\bimport\s*(?:\(\s*|[\w*{}\s,$]*?\bfrom\s*|\s)['"](?P<url>(?:https?:)?//[^'"]+)['"]""", re.I
)
_EXTERNAL_SHOWN = 5

_UNIVERSAL_IMPORTANT = re.compile(r"\*\s*\{[^}]*!important")
# Media queries whose universal `!important` blocks are legitimate practice
# rather than a global style override: the reduced-motion accessibility reset
# (`* { animation: none !important; }`) and print stylesheets. The rule this
# feeds exists to stop a page from fighting the host application's styles;
# neither of these contexts can do that. Measured 2026-08-27: the reset is
# something models emit reflexively, and flagging it failed an otherwise
# valid artifact.
_EXEMPT_MEDIA_HEADER = re.compile(
    r"@media[^{]*(?:prefers-reduced-motion|\bprint\b)[^{]*\{", re.I
)
# Since Tailwind v4, `cdn.jsdelivr.net/npm/tailwindcss` has no browser bundle
# (returns non-JS / ORB-blocked); the browser build is `@tailwindcss/browser`.
@functools.cache
def _tailwind_v4_cdn(host: str) -> re.Pattern[str]:
    return re.compile(
        rf"^(?:https?:)?//{re.escape(host)}/npm/tailwindcss(?:@(?:latest|[\^~]?4(?:[.-][^/?#]*)?))?(?:/[^?#]*)?(?:[?#].*)?$",
        re.I,
    )


def _strip_html_comments_linear(html: str) -> str:
    """Linear-time HTML comment removal (avoids O(N^2) backtracking on unclosed `<!--`)."""
    if "<!--" not in html:
        return html
    out: list[str] = []
    pos = 0
    n = len(html)
    while pos < n:
        start = html.find("<!--", pos)
        if start < 0:
            out.append(html[pos:])
            break
        out.append(html[pos:start])
        end = html.find("-->", start + 4)
        if end < 0:
            break
        pos = end + 3
    return "".join(out)


def _exempt_media_spans(html: str) -> list[tuple[int, int]]:
    """(start, end) spans of @media blocks exempt from the `* { !important }` rule.

    The block end is found by brace counting from the header's opening brace —
    CSS inside `@media` nests rule blocks, so a non-greedy regex would stop at
    the first `}` and truncate the span.
    """
    spans: list[tuple[int, int]] = []
    for m in _EXEMPT_MEDIA_HEADER.finditer(html):
        depth = 1
        i = m.end()
        while i < len(html) and depth:
            if html[i] == "{":
                depth += 1
            elif html[i] == "}":
                depth -= 1
            i += 1
        spans.append((m.start(), i))
    return spans


def _shown_value(value: str) -> str:
    """A value for the message: one line, at most `_ROOT_RELATIVE_VALUE_MAX`
    characters, in single quotes whatever quote the page used."""
    value = re.sub(r"\s+", " ", value)
    if len(value) > _ROOT_RELATIVE_VALUE_MAX:
        value = value[: _ROOT_RELATIVE_VALUE_MAX - 1] + "…"
    return f"'{value}'"


def _absolute_call_detail(html: str, *, is_fullstack: bool, page: PagePolicy) -> str | None:
    """The rest of rule 4's message after its fixed head, or None when no
    call has a disallowed absolute URL: every such call in page order without
    repeats, so the one retry can fix them all, then the hint."""
    found = list(dict.fromkeys(
        (m["name"], bool(m["api"]), m["url"])
        for m in _ABSOLUTE_CALL.finditer(html)
        if not _host_is_interpolated(m["url"])
        and not _fetch_allowed_absolute(bool(m["api"]), m["url"], page.connect_hosts)
    ))
    if not found:
        return None
    listed = ", ".join(
        f"{name}(api({_shown_value(url)}))" if via_api else f"{name}({_shown_value(url)})"
        for name, via_api, url in found[:_ROOT_RELATIVE_SHOWN]
    )
    if len(found) > _ROOT_RELATIVE_SHOWN:
        listed += f" and {len(found) - _ROOT_RELATIVE_SHOWN} more"
    data_file = _data_file_hint(page)
    if is_fullstack:
        hint = "Call the backend with a path through api(), e.g. api('/api/items'), not a full URL"
        hint += f"; a data file may come only from {data_file}." if data_file else "."
    elif data_file:
        hint = f"A data file may come only from {data_file}; embed other data in the page."
    else:
        hint = "Embed the data in the page."
    return f"{listed}. {hint}"


def _loads_nothing(tag: str) -> bool:
    """A `<link>` with no relation in `_LOADING_LINK_RELS`."""
    if not _LINK_TAG.match(tag):
        return False
    m = _LINK_REL.search(tag)
    rels = (m["quoted"] or m["bare"] or "").lower().split() if m else []
    return _LOADING_LINK_RELS.isdisjoint(rels)


def _attr_value(pattern: re.Pattern[str], tag: str) -> str | None:
    m = pattern.search(tag)
    if m is None:
        return None
    return (m["quoted"] if m["quoted"] is not None else m["bare"]).strip()


def _external_host(url: str) -> str | None:
    """The host of an `http(s)://` or `//` URL, lower case, or None for any
    other value (a relative path, `data:`, `blob:`)."""
    m = re.match(r"(?:https?:)?//([^/?#\s:]+)", url.strip(), re.I)
    return m.group(1).lower() if m else None


# A URL in CSS: an `@import`, or a `url(...)` such as a `@font-face` source.
_CSS_URL = re.compile(
    r"""@import\s+(?:url\(\s*)?['"]?(?P<imported>[^'")\s;]+)|url\(\s*['"]?(?P<url>(?:https?:)?//[^'")\s]+)""", re.I
)


def _unlisted_fonts(html: str) -> list[str]:
    """Font stylesheets and files the page loads from outside the verified
    list (`web_fonts`), in page order without repeats."""
    found: list[str] = []
    for tag in _LINK_TAG.finditer(html):
        body = _TAG_BODY.match(html, tag.start())
        href = _attr_value(_HREF_ATTR, body.group() if body else "")
        if href and is_font_url(href) and not is_web_font_stylesheet(href):
            found.append(href)
    for m in _CSS_URL.finditer(html):
        url = m["imported"] or m["url"]
        if is_font_url(url) and not is_web_font_stylesheet(url):
            found.append(url)
    return list(dict.fromkeys(found))


def _resources_the_preview_blocks(html: str, page: PagePolicy) -> list[str]:
    """External scripts, stylesheets and images from a host the policy does
    not allow for their type, in page order without repeats; a listed web
    font's stylesheet is allowed on any page. Matched by host, not by library
    name, so a library from another CDN is flagged whatever it is called."""
    found: list[tuple[int, str]] = []
    for tag in _SCRIPT_TAG.finditer(html):
        src = _attr_value(_SRC_ATTR, tag.group())
        host = _external_host(src) if src else None
        if host is not None and host not in page.script_hosts:
            found.append((tag.start(), src))
    for m in _MODULE_IMPORT.finditer(html):
        if _external_host(m["url"]) not in page.script_hosts:
            found.append((m.start(), m["url"]))
    for tag in _LINK_TAG.finditer(html):
        body = _TAG_BODY.match(html, tag.start())
        text = body.group() if body else ""
        rel = _LINK_REL.search(text)
        rels = (rel["quoted"] or rel["bare"] or "").lower().split() if rel else []
        href = _attr_value(_HREF_ATTR, text)
        host = _external_host(href) if href else None
        if (
            "stylesheet" in rels
            and host is not None
            and host not in page.style_hosts
            and not is_web_font_stylesheet(href)
        ):
            found.append((tag.start(), href))
    for tag in _IMG_TAG.finditer(html):
        src = _attr_value(_SRC_ATTR, tag.group())
        host = _external_host(src) if src else None
        if host is not None and host not in page.img_hosts:
            found.append((tag.start(), src))
    return list(dict.fromkeys(url for _, url in sorted(found)))


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
# `<script type="importmap">`: the addresses its `imports` and `scopes` map
# modules to load under `script-src` too.
_IMPORT_MAP = re.compile(
    r"""<script\b[^>]*\btype\s*=\s*['"]?importmap['"]?[^>]*>(?P<body>.*?)</script\b[^>]*>""", re.I | re.S
)
# `_MODULE_IMPORT`, plus `export ... from` and backtick quotes, which a live
# app's script rule fails and the preview's advisory warning never needed.
_LIVE_APP_MODULE_IMPORT = re.compile(
    r"""\b(?:import|export)\s*(?:\(\s*|[\w*{}\s,$]*?\bfrom\s*|\s)['"`](?P<url>(?:https?:)?//[^'"`]+)['"`]""", re.I
)


def _from_live_app_host(url: str, hosts: tuple[str, ...]) -> bool:
    """An https URL on one of `hosts` at its default port: what a live app's
    policy loads. A protocol-relative `//cdn.jsdelivr.net` URL isn't, since
    the app is served over http and it would load over http."""
    parts = urlsplit(url.strip())
    try:
        port = parts.port
    except ValueError:
        return False
    return parts.scheme.lower() == "https" and parts.hostname in hosts and port in (None, 443)


def _import_map_urls(html: str) -> list[tuple[int, str]]:
    """Each address an import map maps a module to, at the map's position.
    A map that doesn't parse maps nothing in a browser either."""
    found: list[tuple[int, str]] = []
    for m in _IMPORT_MAP.finditer(html):
        try:
            data = json.loads(m["body"])
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        scopes = data.get("scopes")
        tables = [data.get("imports"), *(scopes.values() if isinstance(scopes, dict) else ())]
        for table in tables:
            if isinstance(table, dict):
                found += [(m.start(), url) for url in table.values() if isinstance(url, str)]
    return found


def _scripts_a_live_app_blocks(html: str, page: PagePolicy) -> list[str]:
    """External scripts a live app's policy blocks: a `<script src>`, a
    module import or an import map's address that isn't an https URL on a
    script host, in page order without repeats. Commented-out markup loads
    nothing, so it is left out."""
    html = _HTML_COMMENT.sub("", html)
    found: list[tuple[int, str]] = []
    for tag in _SCRIPT_TAG.finditer(html):
        src = _attr_value(_SRC_ATTR, tag.group())
        if src and _external_host(src) is not None and not _from_live_app_host(src, page.script_hosts):
            found.append((tag.start(), src))
    for m in _LIVE_APP_MODULE_IMPORT.finditer(html):
        if not _from_live_app_host(m["url"], page.script_hosts):
            found.append((m.start(), m["url"]))
    for start, url in _import_map_urls(html):
        if _external_host(url) is not None and not _from_live_app_host(url, page.script_hosts):
            found.append((start, url))
    return list(dict.fromkeys(url for _, url in sorted(found)))


def _resources_a_live_app_blocks(html: str, page: PagePolicy) -> list[str]:
    """Every external stylesheet or image not over https on a host the policy
    allows for its type, in page order without repeats: what a live app's
    policy blocks besides scripts."""
    html = _HTML_COMMENT.sub("", html)
    found: list[tuple[int, str]] = []
    for tag in _LINK_TAG.finditer(html):
        body = _TAG_BODY.match(html, tag.start())
        text = body.group() if body else ""
        rel = _LINK_REL.search(text)
        rels = (rel["quoted"] or rel["bare"] or "").lower().split() if rel else []
        href = _attr_value(_HREF_ATTR, text)
        if "stylesheet" in rels and href and _external_host(href) is not None and not _from_live_app_host(href, page.style_hosts):
            found.append((tag.start(), href))
    for tag in _IMG_TAG.finditer(html):
        src = _attr_value(_SRC_ATTR, tag.group())
        if src and _external_host(src) is not None and not _from_live_app_host(src, page.img_hosts):
            found.append((tag.start(), src))
    return list(dict.fromkeys(url for _, url in sorted(found)))


def _styles_and_images(page: PagePolicy) -> str:
    """What the policy lets a page load besides scripts, as prose."""
    styles = f"stylesheets only from {host_urls(page.style_hosts)}" if page.style_hosts else "no external stylesheet"
    images = f"images only from {host_urls(page.img_hosts)}" if page.img_hosts else "no external image"
    return f"{styles} and {images}"


def _fix_styles_and_images(page: PagePolicy) -> str:
    other_styles = "other " if page.style_hosts else ""
    other_images = "other " if page.img_hosts else ""
    return f"put {other_styles}styles in a <style> block and embed {other_images}images as data: URIs"


def _root_relative_detail(html: str, *, is_fullstack: bool) -> str | None:
    """The rest of rule 4a's message after its fixed head, or None when the
    page has no root-relative path: every finding in page order without
    repeats, then the hints that fit what was found and the page kind."""
    hits = []
    if _ROOT_RELATIVE_ATTR_GATE.search(html):
        for tag in _TAG_BODY.finditer(html):
            body = tag.group()
            if not _loads_nothing(body):
                hits += [
                    (tag.start() + m.start(), True, m["name"].lower(), m["value"])
                    for m in _ROOT_RELATIVE_ATTR.finditer(body)
                ]
    hits += [(m.start(), False, m["name"], m["value"]) for m in _ROOT_RELATIVE_CALL.finditer(html)]
    if not hits:
        return None
    # Repeats are dropped by the full value: two long paths that differ only
    # after the cut are still two findings.
    found = list(dict.fromkeys(hit[1:] for hit in sorted(hits)))

    listed = ", ".join(
        f"{name}={_shown_value(value)}" if in_attr else f"{name}({_shown_value(value)})"
        for in_attr, name, value in found[:_ROOT_RELATIVE_SHOWN]
    )
    if len(found) > _ROOT_RELATIVE_SHOWN:
        listed += f" and {len(found) - _ROOT_RELATIVE_SHOWN} more"

    attr_values = [value for in_attr, _, value in found if in_attr]
    hints = []
    if attr_values:
        hints.append(_HINT_RELATIVE)
    if is_fullstack and any(v.startswith("/static/") for v in attr_values):
        hints.append(_HINT_STATIC)
    if is_fullstack and any(v.startswith("/api/") for v in attr_values):
        hints.append(_HINT_API_ATTR)
    if any(not in_attr for in_attr, _, _ in found):
        hints.append(_HINT_API_CALL if is_fullstack else _HINT_EMBED)
    return (
        f"{listed}. The page is served under a path prefix, in the app preview "
        "and once published, and a path from the root drops it. " + " ".join(hints)
        + " Moving the same root-relative path into a JS string does not fix it."
    )


# A deck's stage scaled by the window's width and height (ENG-5126): one
# scaled by a single axis ran past the right edge.
_READS_WIDTH = re.compile(r"\b(?:innerWidth|clientWidth|\d*vw)\b")
_READS_HEIGHT = re.compile(r"\b(?:innerHeight|clientHeight|\d*vh)\b")


def _fits_both_ways(html: str) -> bool:
    # The host's fit script does it (ENG-5521) for a page that marks its
    # stage. The script alone, with nothing marked, may find nothing to fit,
    # and its own text reads both axes, so it is never taken as the page's
    # own fit code: an unmarked page must still scale both ways itself.
    from anton.core.artifacts.deck_fit import has_deck_fit, has_deck_stage, strip_deck_fit

    if has_deck_fit(html) and has_deck_stage(html):
        return True
    own = strip_deck_fit(html)
    return "scale(" in own and bool(_READS_WIDTH.search(own)) and bool(_READS_HEIGHT.search(own))


def verify_frontend(
    html: str, *, is_fullstack: bool, api_paths: set[str] | None = None, live_app: bool = False,
    geography: GeographyRequirement | None = None, presentation: bool = False,
    policy: PreviewPolicy = DEFAULT,
) -> VerifyResult:
    """Static checks of the page. `api_paths` (from `contract_paths`) is the
    set of normalised `openapi.json` paths a fullstack page may call; None
    skips that comparison — html-app pages and callers without a contract.
    `live_app` is set for a fullstack page that runs as a live app, whose
    content security policy loads scripts from one origin only."""
    geographic = check_geography(html, geography)
    errors: list[str] = []
    warnings: list[str] = []
    errors.extend(geographic.errors)
    warnings.extend(geographic.warnings)
    low = html.lower()

    # 1. Valid document with an explicit <body>.
    if "<body" not in low or "</body>" not in low:
        errors.append("Frontend must be a valid HTML document with an explicit <body>...</body>.")

    # 2. viewport meta (match the actual <meta> tag, not incidental JS strings).
    if not re.search(r"""<meta[^>]+name=['"]viewport['"]""", html, re.I):
        errors.append('Missing <meta name="viewport" content="width=device-width, initial-scale=1.0">.')

    # 2b. A deck's slides fit the window both ways.
    if presentation and not _fits_both_ways(html):
        errors.append(
            "A slide must fit the window's width and height: no element is marked "
            "data-deck-stage. Build every slide inside ONE element with width: 1920px; "
            "height: 1080px and the attribute data-deck-stage; the host's script scales "
            "and centres that element to the window."
        )

    # 3. api-base meta (fullstack only).
    if is_fullstack and not re.search(r"""<meta[^>]+name=['"]api-base['"]""", html, re.I):
        errors.append('Missing <meta name="api-base" content=""> (required for fullstack frontends).')

    # 4. No absolute URLs in fetch() or new EventSource() calls, in a quoted
    #    or a template literal. Only these calls — a hardcoded host in a data
    #    call breaks the artifact the moment it is published: the backend it
    #    names is the local one, and the artifact hosts' connect-src blocks
    #    any other host. A template literal that builds the host is skipped:
    #    it cannot be checked from the text.
    #
    #    Absolute URLs in `href`/`src` are NOT checked at all — not an error and
    #    not a warning. The rule used to cover them and produced two live
    #    failures in a row: a dashboard built from a web article legitimately
    #    links back to its source (`<a href>`) and shows the source's images
    #    (`<img src>`), and the accepted PRD had asked for both. Worse, the
    #    check only ever saw HTML text, so the retry "fixed" it by moving the
    #    same URLs into JS strings rendered through innerHTML — identical DOM,
    #    a full regeneration burned, and the model now knows the workaround.
    #    A check that a correct artifact fails and an incorrect one passes is
    #    worse than no check.
    #
    #    A data file of an exact-version npm package on a policy data host is
    #    the one absolute URL allowed: the artifact hosts let a page reach it.
    page = policy.page(live_app=live_app)
    absolute = _absolute_call_detail(html, is_fullstack=is_fullstack, page=page)
    if absolute:
        errors.append(f"Absolute URL is not allowed in fetch() or new EventSource(): {absolute}")

    # 4b. No data service called from the browser (ENG-5126): a page that did
    #     showed nothing in the preview and once published.
    hit = data_service_in_page(html, allowed_hosts=page.connect_hosts)
    if hit:
        errors.append(
            f"A data service is called from the browser: {hit[:80]!r}. The preview and a "
            f"published page reach {no_host_but(page.connect_hosts)}: gather the data into the page."
        )

    # 4a. No root-relative path in a `src`/`href` value or a literal `fetch()`
    #     / `new EventSource()` target. The page is served under a path prefix
    #     (the app preview's proxy route, the published host's `/_t/<…>/`) that
    #     such a path drops, and `verify_app_live` loads the fullstack page from
    #     the backend root, where it works, so only this check sees it. It does
    #     not reopen rule 4's decision on ABSOLUTE URLs. Not seen: `srcset`,
    #     `action`, CSS `url()`, an attribute after a `>` inside an earlier
    #     quoted value, and most addresses built in JS.
    root_relative = _root_relative_detail(html, is_fullstack=is_fullstack)
    if root_relative:
        errors.append("Root-relative path is not allowed: " + root_relative)

    # 5. All backend calls under /api/* (fullstack only).
    if is_fullstack:
        for call in _FETCH_CALL.findall(html):
            path = call.strip()
            if path.startswith("http"):
                continue  # absolute: rule 4 decides
            if path.startswith("/") and not path.startswith("/api/"):
                errors.append(f"Backend call must use the /api/* prefix, got: {path!r}")
                break

    # 5a. Every literal backend call names a path the contract defines
    #     (fullstack only, and only when a contract is known). The backend is
    #     held to the same document from its side, so a page that passes here
    #     calls routes that exist (I-34). Reported once, with the whole
    #     contract, so the retry has what it needs to fix the call.
    if is_fullstack and api_paths is not None:
        for _quote, raw, concatenated in _FETCH_TARGET.findall(html):
            if concatenated:
                continue
            key = _fetch_path_key(raw)
            if key is None or key in api_paths:
                continue
            errors.append(
                f"fetch() calls `{raw.strip()}`, which openapi.json does not define; "
                "the contract's paths are: " + ", ".join(sorted(api_paths))
            )
            break

    # 5b. Script-tag integrity — the "JS never runs" class: an opening
    # `<script` with no closing `</script` anywhere.
    if "<script" in low and "</script" not in low:
        errors.append("Frontend opens a <script> block but never closes it with </script>.")

    # 5c. Markup shown as text. Escaped tags load without an error, so the
    #     browser check passes such a page.
    shown = shown_markup(html)
    if shown:
        errors.append(
            f"The page shows HTML tags as text, so that markup does not render or run: {shown}. "
            "Escape only text values, never the page's own markup."
        )

    # 5d. Tailwind v4 browserless CDN script: `cdn.jsdelivr.net/npm/tailwindcss@4...`
    #     (or bare/latest) serves no browser build and fails with ORB/404 in previews.
    if "tailwindcss" in low:
        html_no_comments = _strip_html_comments_linear(html)
        for tag in _SCRIPT_TAG.finditer(html_no_comments):
            src = _attr_value(_SRC_ATTR, tag.group())
            if src and any(_tailwind_v4_cdn(host).match(src.strip()) for host in page.script_hosts):
                errors.append(
                    f"Tailwind v4 script {_shown_value(src)} has no browser build; "
                    f"load {page.library_base}@tailwindcss/browser@4 instead (or use inline CSS)."
                )
                break

    # 6. Forbidden globals / CSS.
    if "__antonCommentsLayer" in html:
        errors.append("Frontend must not use the global name window.__antonCommentsLayer.")
    exempt_spans = _exempt_media_spans(html)
    for m in _UNIVERSAL_IMPORTANT.finditer(html):
        if any(start <= m.start() < end for start, end in exempt_spans):
            continue
        errors.append("Frontend must not use universal `* { ... !important }` rules.")
        break
    for m in re.finditer(r"z-index\s*:\s*(\d+)", low):
        if int(m.group(1)) > 1000:
            errors.append("Frontend uses an extreme z-index (> 1000); keep it within a sane range.")
            break

    # A live app's page opens at its own address, whose content security
    # policy loads scripts only from its script hosts: any other script never
    # runs there, so the page fails rather than warns.
    if live_app:
        blocked_scripts = _scripts_a_live_app_blocks(html, page)
        if blocked_scripts:
            listed = ", ".join(_shown_value(url) for url in blocked_scripts[:_EXTERNAL_SHOWN])
            if len(blocked_scripts) > _EXTERNAL_SHOWN:
                listed += f" and {len(blocked_scripts) - _EXTERNAL_SHOWN} more"
            errors.append(
                f"Script from a host a live app does not load: {listed}. A live app loads scripts "
                f"only from {host_urls(page.script_hosts)}, so load each library from there at the "
                "version these rules name, or write the code into the page."
            )

    # A font from anywhere but the verified list: an unpinned or unhashed file
    # could change under the page, and the hosts allow only these.
    fonts = _unlisted_fonts(html)
    if fonts:
        listed = ", ".join(_shown_value(url) for url in fonts[:_EXTERNAL_SHOWN])
        if len(fonts) > _EXTERNAL_SHOWN:
            listed += f" and {len(fonts) - _EXTERNAL_SHOWN} more"
        errors.append(
            f"Font not in the verified list: {listed}. Load only the `<link>` tags the STYLE section "
            "lists, copied whole with their `integrity`, or use system font stacks."
        )

    # ── Warnings (advisory) ────────────────────────────────────────────────
    # Block-level containers without any stable id — weak anchors for the
    # comment layer. Advisory only (never fails the step).
    block_tags = re.findall(r"<(?:div|section|table|main|article)\b", low)
    if block_tags and "id=" not in low:
        warnings.append("Significant blocks have no stable `id` attributes.")
    # A stylesheet or image a live app's own content security policy blocks.
    # Advisory, as for the preview: the page still works without it. Its
    # scripts are the error above.
    if live_app:
        blocked = _resources_a_live_app_blocks(html, page)
        if blocked:
            listed = ", ".join(_shown_value(url) for url in blocked[:_EXTERNAL_SHOWN])
            if len(blocked) > _EXTERNAL_SHOWN:
                listed += f" and {len(blocked) - _EXTERNAL_SHOWN} more"
            warnings.append(
                f"External resource a live app does not load: {listed}. A live app loads "
                f"{_styles_and_images(page)}: {_fix_styles_and_images(page)}."
            )
        return VerifyResult(errors=errors, warnings=warnings)
    # A script, stylesheet or image the app preview's content security policy
    # blocks. Advisory: the page works opened from disk or on the desktop,
    # and the browser check reports what the preview really blocks.
    blocked = _resources_the_preview_blocks(html, page)
    if blocked:
        listed = ", ".join(_shown_value(url) for url in blocked[:_EXTERNAL_SHOWN])
        if len(blocked) > _EXTERNAL_SHOWN:
            listed += f" and {len(blocked) - _EXTERNAL_SHOWN} more"
        # A listed web font's stylesheet passes the check under any policy, so
        # the message says so: else the model drops fonts it was told to use.
        styles = (
            f"stylesheets only from {host_urls(page.style_hosts)} or a listed web font's"
            if page.style_hosts else "no external stylesheet but a listed web font's"
        )
        images = f"images only from {host_urls(page.img_hosts)}" if page.img_hosts else "no external image"
        loads = f"{styles}, and {images}"
        warnings.append(
            f"External resource the app preview does not load: {listed}. The preview loads "
            f"scripts only from {host_urls(page.script_hosts)}, {loads}: {_fix_styles_and_images(page)}."
        )

    return VerifyResult(errors=errors, warnings=warnings)


_EXEC_JS_SCRIPT_TYPES = frozenset({
    "",
    "text/javascript",
    "application/javascript",
    "application/ecmascript",
    "text/ecmascript",
    "module",
})


def _extract_inline_scripts(html: str) -> list[tuple[str, str]]:
    """Return ``(mime_type, body)`` for executable inline ``<script>`` tags.

    Uses stdlib ``HTMLParser`` so HTML comments, quoted ``>`` inside attributes,
    and ``<textarea>``/``<title>`` text cannot create false matches. Host-injected
    ``data-cowork-observed`` tags and external ``src=`` tags are skipped.
    """
    from html.parser import HTMLParser

    found: list[tuple[str, str]] = []

    class _ScriptCollector(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=False)
            self._script_type: str | None = None
            self._chunks: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() != "script":
                return
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            if "src" in attr_map or "data-cowork-observed" in attr_map:
                self._script_type = None
                return
            raw_type = attr_map.get("type", "")
            mime = raw_type.split(";", 1)[0].strip().lower()
            if mime in _EXEC_JS_SCRIPT_TYPES:
                self._script_type = mime
                self._chunks = []
            else:
                self._script_type = None

        def handle_data(self, data: str) -> None:
            if self._script_type is not None:
                self._chunks.append(data)

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() == "script" and self._script_type is not None:
                body = "".join(self._chunks)
                if body.strip():
                    found.append((self._script_type, body))
                self._script_type = None
                self._chunks = []

    parser = _ScriptCollector()
    parser.feed(html)
    parser.close()
    return found


def _format_node_syntax_error(stderr: str, tmp_path: str) -> str:
    """Keep location, offending source snippet, and SyntaxError line; drop Node internal frames."""
    kept: list[str] = []
    for raw in stderr.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("Node.js v") or stripped.startswith("at "):
            continue
        kept.append(stripped.replace(tmp_path, "<script>"))
    if not kept:
        return "JavaScript syntax error"
    # Keep the opening location/code lines and always include the SyntaxError line if present.
    err_lines = [line for line in kept if "SyntaxError:" in line]
    head = kept[:3]
    for line in err_lines[:1]:
        if line not in head:
            head.append(line)
    return " | ".join(head)[:300]


@functools.lru_cache(maxsize=4)
def _node_parses_modern_js(node: str) -> bool:
    """Whether ``node`` compiles optional chaining and ``??``.

    The page's own runtime script uses both, so an older node (12 on Ubuntu
    22.04) would call valid code a syntax error the model cannot repair. A node
    that cannot be probed counts as unsupported, and the check is skipped.
    """
    import subprocess

    try:
        proc = subprocess.run(
            [node, "-e", "new (require('vm').Script)('let a={};a?.b??1')"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def check_inline_js_syntax(html: str, *, timeout_s: float = 3.0, cell_sandbox: CellSandbox | None = None) -> list[str]:
    """Syntax-check executable inline ``<script>`` blocks using Node.js.

    Classic ``<script>`` blocks are compiled with ``vm.Script`` (exact ECMAScript
    Script goal — no CommonJS wrapper globals like ``exports``/``module``/``require``
    and no silent acceptance of top-level ``return``). ``type="module"`` blocks
    use ``node --check`` on a ``.mjs`` file. Runs outside ``verify_frontend`` so
    ``verify_frontend`` remains pure and I/O-free. Under a sandbox policy no
    host process is started on the page, so the check is skipped.
    """
    import shutil
    import subprocess
    import tempfile

    if cell_sandbox is not None:
        return []
    node = shutil.which("node")
    if not node or "<script" not in html.lower() or not _node_parses_modern_js(node):
        return []
    errors: list[str] = []
    for idx, (script_type, body) in enumerate(_extract_inline_scripts(html), start=1):
        is_module = script_type == "module"
        suffix = ".mjs" if is_module else ".js"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", suffix=suffix, encoding="utf-8", delete=False
            ) as tf:
                tf.write(body)
                tmp_path = tf.name
            if is_module:
                cmd = [node, "--check", tmp_path]
            else:
                cmd = [
                    node,
                    "-e",
                    "const fs=require('fs'),vm=require('vm');"
                    "new vm.Script(fs.readFileSync(process.argv[1],'utf8'),{filename:'<script>'});",
                    tmp_path,
                ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                detail = _format_node_syntax_error(proc.stderr or proc.stdout or "", tmp_path)
                errors.append(f"Inline <script> #{idx} has a JavaScript syntax error: {detail}")
                break
        except (OSError, subprocess.TimeoutExpired):
            return []
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    return errors


def verify_frontend_live(
    entry: Path,
    *,
    cell_sandbox: CellSandbox | None,
    screenshot: bool = True,
    previous_html: str | None = None,
    read_policy: ReadPolicy | None = None,
    policy: PreviewPolicy = DEFAULT,
) -> BrowserCheck:
    """Load the written page once in a browser.

    The class of defects the text checks above cannot see: a script that
    throws on load, a library the preview's content security policy blocks,
    a separate file the preview never serves, a chart that stays blank, a
    loading message left over a view that drew, a renderer crash. Findings
    become verifier errors with the fixed prefixes the contract lock
    registers, so the retry kickoff carries the browser's
    own message (`Uncaught ReferenceError: state is not defined (line 4)`),
    which is exactly what the generator needs.

    With `ANTON_RENDER_CHECK_URL` set, the render-check service loads the
    page the way the app preview does, sandbox policy or not: the browser
    runs in its own container and only the page's text leaves this process.
    Otherwise the local Electron browser loads it (`html_lint`), which a
    shared-server policy refuses. Desktop checks serve allowed files over
    HTTP. `screenshot=False` asks the service for no screenshot. `previous_html`, the page as the turn found it, asks the
    render-check service to compare the two; a loaded page's `comparison`
    carries the answer. The local browser compares nothing. A loaded page's
    `coverage` names the views the browser measured: the service's, with the
    tabs and toggles it did not press, or the page as it opens from the
    local browser, which presses nothing.

    `unverified` when no browser loaded the page or the check could not
    vouch for it (no browser configured, a timeout, a library the check
    cannot load); `reason` says why and the caller rests on the static
    verdict. Never a pass in that case. Below that line, `reason` lists what
    the render check still found (`render_check.unverified_findings`), such
    as a blank map measured before the deadline, so the agent can fix it.

    Single-file `html-app` pages only: `lint_html` loads through `file://`,
    where a fullstack frontend's relative `/api/*` fetches cannot resolve and
    surface as `TypeError: Failed to fetch` console errors that are the
    harness's doing, not the page's (measured 2026-09-17). The fullstack
    page gets the same check from `verify_app_live`, through its running
    backend, after `run_app`. The path is resolved here as well as in
    `lint_html`: Electron's `loadFile` reads a relative path against its own
    app directory, not the cwd.
    """
    hosts = policy.static.hosts
    read = read_policy if read_policy is not None else cell_sandbox
    if render_check.configured_url() is not None:
        outcome = render_check.check_file(
            entry.resolve(), cell_sandbox=read,
            screenshot=screenshot, previous_html=previous_html,
        )
        if outcome.status == "unverified":
            found = render_check.unverified_findings(outcome)
            return BrowserCheck(
                status="unverified", reason=_unverified_reason(outcome, found=found),
                findings_listed=bool(found.lines), screenshot=outcome.screenshot,
            )
        verdict = _render_verdict(outcome.findings)
        return BrowserCheck(
            status="passed" if verdict.ok else "failed", verdict=verdict, screenshot=outcome.screenshot,
            coverage=outcome.coverage, views=tuple(outcome.views), comparison=outcome.comparison,
        )
    findings = lint_html(entry.absolute(), cell_sandbox=read, hosts=hosts)
    if findings is None:
        return BrowserCheck(
            status="unverified", reason=browser_check_skip_reason(sandboxed=cell_sandbox is not None)
        )
    verdict = _browser_verdict(findings, served=False, hosts=hosts)
    # The local browser presses nothing: it saw the page as it opens.
    return BrowserCheck(
        status="passed" if verdict.ok else "failed", verdict=verdict, coverage=render_check.view_coverage()
    )


def _unverified_reason(
    outcome: render_check.RenderCheckOutcome, *, found: render_check.UnverifiedFindings
) -> str:
    """`unverified: <why>`, and under it one line per finding the check still
    made (`found`), so the agent sees a problem the check found before it
    gave up."""
    lines = [f"unverified: {outcome.unverified_reason}"]
    if found.lines:
        lines.append(f"{found.lead.capitalize()}:")
        lines += [f"- {line}" for line in found.lines]
    if found.more:
        lines.append(f"- and {found.more} more distinct findings, not listed")
    return "\n".join(lines)


def _render_verdict(findings: list[RenderFinding]) -> VerifyResult:
    """The render check's findings as verifier errors, each named once with
    the viewports it was seen in.

    Every literal below is a `.append(...)` on purpose: the contract lock
    reads them from this file and requires each in the generator prompts.
    A `timeout` finding adds no error: it reaches here only beside a
    finding that failed the page, which fails it with or without the
    deadline.
    Past `render_check.MAX_FINDINGS_SHOWN` distinct findings, the rest are
    counted in one line, so a page that logs one error per data row cannot
    fill the retry prompt.
    """
    errors: list[str] = []
    grouped = render_check.grouped_findings(findings)
    for kind, detail, where in grouped.shown:
        if kind == "csp_violation":
            errors.append(
                "Loaded in a headless browser, the page broke the app preview's content "
                f"security policy ({where}): {detail}"
            )
        elif kind == "separate_file":
            errors.append(
                "Loaded in a headless browser, the page asked for a separate file, which the "
                f"app preview never serves ({where}): {detail}"
            )
        elif kind == "console_error":
            errors.append(
                f"Loaded in a headless browser, the page logged a console error: {detail} ({where})"
            )
        elif kind == "uncaught_exception":
            errors.append(
                f"Loaded in a headless browser, the page threw an uncaught exception: {detail} ({where})"
            )
        elif kind == "blank_view":
            errors.append(
                f"Loaded in a headless browser, a chart, map or canvas stayed blank: {detail} ({where})"
            )
        elif kind == "overflow":
            errors.append(
                f"Loaded in a headless browser, the page is wider than the screen: {detail} ({where})"
            )
        elif kind == "overlap":
            errors.append(
                f"Loaded in a headless browser, text was drawn over other text: {detail} ({where})"
            )
        elif kind == "loading_label":
            errors.append(
                "Loaded in a headless browser, a loading message still showed over a view that had "
                f"drawn: {detail} ({where})"
            )
        elif kind == "crashed":
            errors.append("Loaded in a headless browser, the page crashed the renderer process.")
    if grouped.more:
        errors.append(
            f"Loaded in a headless browser, the page had {grouped.more} more distinct problems, "
            "not listed here: fix the ones above first."
        )
    return VerifyResult(errors=errors)


def verify_app_live(url: str, *, cell_sandbox: ReadPolicy | None) -> VerifyResult | None:
    """Load the fullstack page from its running backend in a headless browser.

    The counterpart of `verify_frontend_live` for `static/index.html`: served
    by the backend `run_app` just launched, the page's relative `/api/*`
    fetches resolve, so a console error is the page's own. A 4xx/5xx from the
    origin — an asset missing from `static/`, a `fetch()` to a route the
    backend does not serve — is reported as a failed request. Same `None`
    contract as the file-based check (no browser, timeout, garbage output,
    a sandbox policy).
    """
    findings = lint_url(url, cell_sandbox=cell_sandbox)
    if findings is None:
        return None
    return _browser_verdict(findings, served=True)


def _reach(hosts: tuple[str, ...]) -> str:
    return "no host but " + " or ".join(f"https://{h}" for h in hosts) if hosts else "no other host"


def _browser_verdict(findings, *, served: bool, hosts: tuple[str, ...] = DEFAULT.static.hosts) -> VerifyResult:
    """Browser findings as verifier errors and warnings.

    Every literal below is a `.append(...)` on purpose: the contract lock
    reads them from this file and requires each in the generator prompts.
    `served` picks the wording for a failed request — a local file under
    file://, a URL of the page's own origin over http.
    """
    errors: list[str] = []
    warnings: list[str] = []
    for f in findings:
        if f.kind == "console_error":
            errors.append(
                f"Loaded in a headless browser, the page logged a console error: {f.detail}"
            )
        elif f.kind == "crashed":
            errors.append("Loaded in a headless browser, the page crashed the renderer process.")
        elif f.kind == "failed_request" and served:
            errors.append(
                "Loaded in a headless browser from the running backend, the page "
                f"requested a URL that failed: {f.detail}"
            )
        elif f.kind == "failed_request":
            errors.append(
                "Loaded in a headless browser, the page requested a local file that "
                f"does not exist: {f.detail}"
            )
        elif f.kind == "blocked_request":
            # The local browser loads a page the way the preview does, held to the policy's hosts.
            errors.append(
                "Loaded in a headless browser, the page broke the app preview's content "
                f"security policy (it reaches {_reach(hosts)}): {f.detail}"
            )
        elif f.kind == "overlap":
            errors.append(
                f"Loaded in a headless browser, text was drawn over other text: {f.detail}"
            )
        elif f.kind == "empty_page":
            # A warning, not an error: the runner calls this a heuristic. A
            # canvas-only page or one that fills in from a timer renders no
            # text at load, and both are legitimate.
            warnings.append(
                "Loaded in a headless browser, the page rendered no visible text or elements."
            )
    return VerifyResult(errors=errors, warnings=warnings)


def browser_can_load(*, sandboxed: bool) -> bool:
    """Whether `verify_frontend_live` will try to load the page in a browser:
    the render check is configured, or a local browser is and no sandbox
    policy refuses it. Decides only the progress line; the check itself
    still reports `unverified` when the load produces nothing."""
    if render_check.configured_url() is not None:
        return True
    return not sandboxed and html_lint.discover_browser() is not None


def browser_check_skip_reason(*, sandboxed: bool = False) -> str:
    """Why the local browser (`lint_html`) loaded nothing, for the trace and
    the result's `checks_skipped`.

    `sandboxed` says the check never ran because agent code runs in a sandbox
    on this host, which starts no browser.

    `lint_html` folds every "could not check" into one None. A live trace
    said "ANTON_HTML_LINT_BROWSER unset" for what may
    have been a wrong path or a timeout — the three need different fixes, so
    the trace has to tell them apart. Evaluated after the fact, so a variable
    that changes between the check and this call could mislabel one run; the
    environment of a generation process does not change underneath it.
    """
    if sandboxed:
        return "skipped: agent code runs in a sandbox on this deployment, which starts no browser"
    configured = os.environ.get(html_lint.BROWSER_ENV_VAR)
    if not configured:
        return f"no headless browser configured ({html_lint.BROWSER_ENV_VAR} unset)"
    if html_lint.discover_browser() is None:
        return (
            f"{html_lint.BROWSER_ENV_VAR} names no executable "
            f"(not a file, not on PATH): {configured!r}"
        )
    return (
        "browser configured but the check produced no result "
        f"(runner timeout of {html_lint.TIMEOUT_SECONDS}s, crash or malformed output)"
    )


# ---------------------------------------------------------------------------
# Backend evaluation — pure
# ---------------------------------------------------------------------------

_DS_KEY = re.compile(r"DS_[A-Z0-9_]+__[A-Z0-9_]+")
_CORE_REQS = ("fastapi", "mangum", "uvicorn")

# PEP 508: the package name is the leading letters/digits/._- run; anything
# after it (extras like `[standard]`, version specifiers, spaces) is not part
# of the name.
_REQ_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def _ds_keys(source: str) -> list[str]:
    """Every distinct `DS_<PREFIX>__<FIELD>` name `source` reads, sorted."""
    return sorted(set(_DS_KEY.findall(source)))


def _canonical_name(name: str) -> str:
    """A package name as PEP 503 normalizes it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_names(requirements: str) -> set[str]:
    """PEP 503-normalized package names from requirements.txt lines.

    Accepts extras (`uvicorn[standard]`) and any version specifier
    (`fastapi>=0.100`, `pkg ~= 1.2`): the verifier must never be stricter
    than pip about valid input, or the generate→verify retry loop turns a
    perfectly good file into a guaranteed terminal failure.
    """
    names: set[str] = set()
    for raw in requirements.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = _REQ_NAME.match(line)
        if m:
            names.add(_canonical_name(m.group(0)))
    return names


def _imports_anton_state(source: str) -> bool:
    """True if the module imports the anton_state SDK (any form)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "anton_state" for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "anton_state":
                return True
    return False


# The functions whose module-level call means "STATE store built at import
# time". `get_store` is the conventional helper name from the backend template;
# calling it at module level defeats its whole purpose.
_STORE_BUILDERS = ("open_store", "from_backend_state", "get_store")


def _module_level_store_builds(source: str) -> list[str]:
    """Names of store-builder functions called at module level (import time).

    Mirrors `_module_level_secret_copies`: the cloud runner overlays
    `backend.STATE` after import, so a store built at import time binds to the
    local SQLite driver even in the cloud. Walks only statements outside
    function/class bodies — a call inside a route is exactly what we want.
    """
    offenders: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return offenders
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in _STORE_BUILDERS:
                offenders.append(name)
    return offenders


def _module_level_secret_copies(source: str) -> list[str]:
    """Return names of module-level vars assigned directly from SECRETS[...]."""
    offenders: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return offenders
    for node in tree.body:  # module level only
        if not isinstance(node, ast.Assign):
            continue
        val = node.value
        # match SECRETS[...] or SECRETS.get(...)
        is_secret = (
            isinstance(val, ast.Subscript)
            and isinstance(val.value, ast.Name)
            and val.value.id == "SECRETS"
        ) or (
            isinstance(val, ast.Call)
            and isinstance(val.func, ast.Attribute)
            and isinstance(val.func.value, ast.Name)
            and val.func.value.id == "SECRETS"
        )
        if is_secret:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    offenders.append(tgt.id)
    return offenders


def evaluate_backend(
    introspection: dict,
    source: str,
    requirements: str,
    *,
    artifact_type: str = "",
    state_manifest: str | None = None,
    api_operations: set[str] | None = None,
    live_app: bool = False,
) -> tuple[VerifyResult, list[str]]:
    """Pure contract evaluation of a generated backend.

    `artifact_type` enables the type-specific STATE checks; the empty default
    keeps the pre-stateful call shape (and its direct-call tests) intact.
    `state_manifest` is the raw text of `state_manifest.json` (None = the file
    does not exist) — read by the async glue, validated here to stay pure.
    `api_operations` (from `contract_operations`) is what `openapi.json`
    promises; None skips the comparison. `live_app` is set for a backend that
    runs in an app slot, which installs nothing, so its `requirements.txt`
    needs no core package line; `verify_backend` has already refused any
    package it names that isn't installed.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not introspection.get("import_ok"):
        errors.append(
            "backend.py failed to import in the venv: "
            + scrub_output(introspection.get("import_error") or "unknown error")
        )
        # Without a successful import, route/contract data is unreliable — stop here.
        return VerifyResult(errors=errors, warnings=warnings), _ds_keys(source)

    if not introspection.get("app_ok"):
        errors.append("backend.py must define `app` as a FastAPI instance.")
    if not introspection.get("handler_ok"):
        errors.append('backend.py must define `handler = Mangum(app, lifespan="off")`.')
    if not introspection.get("secrets_ok"):
        errors.append("backend.py must define a module-level `SECRETS` dict.")

    api_routes = list(introspection.get("api_routes") or [])
    root_routes = list(introspection.get("root_routes") or [])
    if root_routes:
        errors.append(
            "All API routes must live under /api/*; found root routes: "
            + ", ".join(sorted(root_routes))
        )
    if "/api/health" not in api_routes:
        errors.append("backend.py must expose GET /api/health.")

    if api_operations is not None:
        # The contract from the backend's side (I-34): every operation the
        # document promises has a route with that method and those segments.
        # A route the document does not list is only a warning — it breaks
        # nothing, and a regeneration costs rounds; a missing one is the page
        # calling a 404.
        implemented = {
            f"{method} {normalise_api_path(path)}"
            for method, _, path in (
                op.partition(" ") for op in introspection.get("api_operations") or []
            )
            if normalise_api_path(path) != _HEALTH_PATH
            and method.lower() in _API_METHODS
        }
        missing = sorted(api_operations - implemented)
        if missing:
            errors.append(
                "backend.py does not implement " + ", ".join(f"`{op}`" for op in missing)
                + " from openapi.json — every operation of the contract needs a "
                "route with that method and path (parameter names may differ)."
            )
        extra = sorted(implemented - api_operations)
        if extra:
            warnings.append(
                "backend.py adds routes that openapi.json does not define: "
                + ", ".join(f"`{op}`" for op in extra)
                + " — the frontend cannot know them."
            )

    for name in _module_level_secret_copies(source):
        errors.append(
            f"Secret copied into module-level variable `{name}` at import time — "
            "read SECRETS[...] at point of use inside the route instead."
        )

    req_names = _requirement_names(requirements)
    # Every other launch installs `requirements.txt`, so it must name the core
    # packages. An app slot installs nothing and runs the ones in its image,
    # whatever the file lists.
    if not live_app:
        for core in _CORE_REQS:
            if core not in req_names:
                # Self-evidencing message: show what WAS parsed, so a mismatch
                # between the file and this parser is visible to the retry loop.
                errors.append(
                    f"requirements.txt must list `{core}`. Parsed package names: "
                    + (", ".join(sorted(req_names)) or "(none)")
                )
    if "anton-state" in req_names:
        # Applies to every type: the package is not on any registry, so pip
        # fails on the line. The install step filters it defensively, but the
        # correct file simply does not carry it.
        errors.append(
            "requirements.txt must not list `anton_state` — the STATE SDK is "
            "injected at runtime; remove that line."
        )

    if artifact_type == "fullstack-stateful-app":
        if not introspection.get("state_defined"):
            errors.append(
                "backend.py must define a module-level `STATE = None` slot "
                "(the cloud runner overlays it before each request)."
            )
        if state_manifest is None:
            errors.append(
                "state_manifest.json is missing — a stateful backend must "
                "declare its STATE key schema next to backend.py."
            )
        else:
            manifest_error = _validate_state_manifest(state_manifest)
            if manifest_error:
                errors.append("state_manifest.json is invalid: " + manifest_error)
        for name in _module_level_store_builds(source):
            errors.append(
                f"STATE store built at import time via `{name}(...)` — build "
                "it at point of use inside the route instead (the cloud "
                "overlay of STATE happens after import)."
            )
    elif artifact_type == "fullstack-stateless-app":
        if _imports_anton_state(source):
            errors.append(
                "anton_state imported in a stateless backend — the STATE "
                "store is for fullstack-stateful-app only; persistence goes "
                "to external data sources here."
            )

    return VerifyResult(errors=errors, warnings=warnings), _ds_keys(source)


def _validate_state_manifest(text: str) -> str | None:
    """One-line validation error for state_manifest.json, or None if valid.

    Delegates to `anton_state.schema.StateSchema` — the same model the SDK
    loads at runtime — so the verifier can never accept a manifest the
    backend would then fail on. Imported lazily: the anton process has the
    package on its path (unlike the scratchpad venv), and the html-app path
    never needs it.
    """
    from anton_state.schema import StateSchema
    from pydantic import ValidationError

    try:
        StateSchema.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ())) or "(root)"
        return f"{loc}: {first.get('msg', 'invalid')}"
    except ValueError as exc:  # not JSON at all
        return str(exc)
    return None


# ---------------------------------------------------------------------------
# Backend verification — async scratchpad-venv glue
# ---------------------------------------------------------------------------

# Compiles backend.py without writing anything: `python -m py_compile` always
# leaves `__pycache__/backend.*.pyc` in the artifact folder. The output matches
# py_compile's for a SyntaxError. Any exception is reported the same way, as
# py_compile does: a MemoryError or RecursionError from the parser must not
# show this script's own traceback.
_SYNTAX_CHECK_SCRIPT = r'''
import sys, traceback
try:
    with open("backend.py", "rb") as f:
        compile(f.read(), "backend.py", "exec")
except Exception as exc:
    sys.stderr.write("".join(traceback.format_exception_only(type(exc), exc)))
    sys.exit(1)
'''


# Runs inside the scratchpad venv. Imports the artifact backend, introspects
# `app`, and prints one JSON line. Docs routes and the StaticFiles Mount are
# excluded so only real API routes remain.
_INTROSPECT_SCRIPT = r'''
import json, sys
result = {"import_ok": False, "import_error": "", "handler_ok": False,
          "app_ok": False, "secrets_ok": False, "state_defined": False,
          "api_routes": [], "root_routes": [], "api_operations": []}
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("artifact_backend", "backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result["import_ok"] = True
    from fastapi import FastAPI
    from fastapi.routing import APIRoute
    from mangum import Mangum
    app = getattr(mod, "app", None)
    result["app_ok"] = isinstance(app, FastAPI)
    result["handler_ok"] = isinstance(getattr(mod, "handler", None), Mangum)
    result["secrets_ok"] = isinstance(getattr(mod, "SECRETS", None), dict)
    result["state_defined"] = hasattr(mod, "STATE")
    _DOCS = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    if result["app_ok"]:
        for r in app.routes:
            if not isinstance(r, APIRoute):
                continue  # skips Mount("/") and Starlette internals
            if r.path in _DOCS:
                continue
            (result["api_routes"] if r.path.startswith("/api/")
             else result["root_routes"]).append(r.path)
            if r.path.startswith("/api/"):
                for m in sorted(r.methods or ()):
                    result["api_operations"].append(f"{m} {r.path}")
except Exception as exc:  # noqa: BLE001
    result["import_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result))
'''


# The syntax gate parses agent-written source, so under a sandbox policy it
# gets a bound like the import. Without a policy it waits as long as it takes.
_COMPILE_TIMEOUT = 30.0


@dataclass
class _Check:
    """One running verifier check, and its launch when it runs under a sandbox policy."""

    proc: asyncio.subprocess.Process
    launch: SandboxedSpawn | None = None


async def _spawn_check(
    *,
    policy: CellSandbox | None,
    argv: list[str],
    cwd: Path,
    env: dict[str, str] | None,
    seatbelt: SeatbeltSandbox | None = None,
) -> _Check:
    """Start one verifier check, through the sandbox launcher when the pool has a policy.

    With no policy the child gets `env` as given; None means the server's own.
    Under the desktop's Seatbelt sandbox it starts through `sandbox-exec`.
    """
    if policy is None:
        if seatbelt is not None:
            seatbelt.prepare()
            argv, env = seatbelt.wrap(argv), seatbelt.child_env(env if env is not None else os.environ)
        return _Check(await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=env,
        ))
    launch = policy.launch(argv, env=policy.child_env(env or {}))
    try:
        proc = await asyncio.create_subprocess_exec(
            *launch.argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=launch.env,
            pass_fds=launch.pass_fds,
        )
    except BaseException:
        launch.refusal()
        raise
    finally:
        launch.close()
    return _Check(proc, launch)


async def _finish_check(check: _Check, *, timeout: float | None) -> tuple[bytes, bytes] | None:
    """The check's output, or None after killing it at `timeout` (None waits unbounded).

    Under a sandbox policy, raises the launcher's refusal, read from its
    refusal pipe: the check's own exit code and stderr are agent code's.
    """
    proc = check.proc
    try:
        output = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        output = None
    finally:
        refusal = check.launch.refusal() if check.launch is not None else None
    if refusal is not None:
        raise refusal
    return output


def _sandboxed_check_env(ds_env: dict[str, str] | None) -> dict[str, str]:
    """The import check's environment under a sandbox, before the allowlist.

    The server's environment with its `DS_*` replaced by the artifact's own.
    No `anton_state_pp` folder: `anton_state` imports from the server's
    site-packages, which the venv's `_parent_venv.pth` already lists.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
    env.update(ds_env or {})
    return env


async def _check_backend_syntax(
    venv_python: str,
    artifact_path: Path,
    *,
    policy: CellSandbox | None = None,
    inherit_server_env: bool = False,
    seatbelt: SeatbeltSandbox | None = None,
) -> str | None:
    """Compile `backend.py` with the backend's own interpreter.

    Returns None when it compiles, else the compiler's error text; raises
    `asyncio.TimeoutError` when the sandbox bound kills it. `-I` keeps the
    artifact folder off sys.path, so a user `traceback.py` cannot stand in for
    the stdlib module; `-B` disables bytecode writes regardless of env. `-I`
    also drops an inherited `PYTHONUTF8`, so `-X utf8` keeps stderr in UTF-8,
    which is how it is decoded here.

    The venv's Python still reads its site-packages' `.pth` files, which
    agent code can write, so with no policy the check gets the allowlist,
    unless the host keeps the server's environment (`inherit_server_env`).
    """
    if policy is not None or inherit_server_env:
        env = None
    else:
        env = agent_env(dict(os.environ), ds_env={}, host_basics=True)
    check = await _spawn_check(
        policy=policy,
        argv=[venv_python, "-I", "-B", "-X", "utf8", "-c", _SYNTAX_CHECK_SCRIPT],
        cwd=artifact_path,
        env=env,
        seatbelt=seatbelt,
    )
    finished = await _finish_check(check, timeout=_COMPILE_TIMEOUT if policy is not None else None)
    if finished is None:
        raise asyncio.TimeoutError
    _, err = finished
    if check.proc.returncode == 0:
        return None
    return err.decode(errors="replace")


# A requirement line's distribution name.
_REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _missing_here(packages: Sequence[str]) -> list[str]:
    """The requirements a live app's slot lacks, by name. The slot runs this
    same image with nothing installed, and imports from the base interpreter's
    packages and this process's, as the scratchpad venv does (system site
    packages, and its `.pth`). This process's own environment alone misses
    what only the base interpreter holds, such as `mangum`."""
    import site
    import sys
    from importlib.metadata import distributions

    paths = [*sys.path, *site.getsitepackages([sys.base_prefix])]
    installed = {_canonical_name(d.metadata["Name"]) for d in distributions(path=paths) if d.metadata["Name"]}
    missing: list[str] = []
    for line in packages:
        match = _REQUIREMENT_NAME.match(line.strip())
        if match is not None and _canonical_name(match.group()) not in installed:
            missing.append(match.group())
    return missing


async def verify_backend(
    *,
    scratchpad_pool,
    slug: str,
    artifact_path: Path,
    import_timeout: float = 15.0,
    artifact_type: str = "",
    api_operations: set[str] | None = None,
    ds_env: dict[str, str] | None = None,
    live_app: bool = False,
) -> tuple[VerifyResult, list[str]]:
    """Install the backend's requirements, compile it, then import it in its venv.

    Under the pool's sandbox policy both checks run through the launcher.
    With or without one, a given `ds_env` (the artifact's own `DS_*`)
    replaces the server's `DS_*` for the import, as it does for the launch;
    with none, the import inherits them. For a live app nothing is
    installed, since its app slot installs nothing: a requirement the
    slot lacks fails the check instead, before any launch card.
    """
    from anton.core.artifacts.backend_launcher import read_artifact_text

    # Under a read policy these are read as the sandbox would, so a link agent
    # code planted at one of them can't bring a denied file's lines into the
    # verifier's errors.
    try:
        source = read_artifact_text(artifact_path, "backend.py", scratchpad_pool)
        if source is None:
            return VerifyResult(errors=["backend.py was not written."]), []
        req_text = read_artifact_text(artifact_path, "requirements.txt", scratchpad_pool) or ""
        state_manifest = read_artifact_text(artifact_path, "state_manifest.json", scratchpad_pool)
    except OSError as exc:
        return VerifyResult(errors=[f"A backend file could not be read: {exc}"]), []

    # Provision venv and install deps. The launcher's parser, so the verifier
    # installs exactly what the real launch will: `anton_state` is skipped
    # (injected at runtime, never installable), which keeps the install step
    # alive so `evaluate_backend`'s contract error about that line reaches the
    # retry loop instead of an opaque pip failure.
    from anton.core.artifacts.backend_launcher import build_backend_env, parse_requirements

    pad = await scratchpad_pool.get_or_create(slug)
    pkgs = parse_requirements(req_text)
    if live_app:
        missing = _missing_here(pkgs)
        if missing:
            named = ", ".join(f"`{name}`" for name in missing)
            return VerifyResult(errors=[
                f"requirements.txt names a package a live app can't have: {named}. A live app's slot "
                "installs nothing and runs only the packages installed here, so use those or none."
            ]), _ds_keys(source)
    elif pkgs:
        install = await pad.install_packages(pkgs)
        if isinstance(install, str) and install_call_failed(install):
            return VerifyResult(errors=[f"Dependency install failed:\n{install}"]), []

    venv_python = await scratchpad_pool.venv_python(slug)
    if not venv_python:
        return VerifyResult(errors=["Scratchpad venv Python is unavailable (remote runtime?)."]), []

    policy = cell_sandbox_of(scratchpad_pool)

    try:
        compile_error = await _check_backend_syntax(
            venv_python, artifact_path, policy=policy, inherit_server_env=inherits_server_env(pad),
            seatbelt=seatbelt_of(scratchpad_pool),
        )
    except asyncio.TimeoutError:
        return VerifyResult(errors=[f"backend.py compile timed out after {_COMPILE_TIMEOUT:.0f}s."]), \
            _ds_keys(source)
    if compile_error is not None:
        return VerifyResult(errors=[f"backend.py failed to compile:\n{compile_error}"]), \
            _ds_keys(source)

    # Import + introspect in a subprocess with a timeout. The env matters:
    # `build_backend_env` puts `anton_state` on PYTHONPATH exactly like the
    # launcher does for the real backend process — without it a correct
    # stateful backend fails right here on its own SDK import. `-B` because
    # the sandbox's env allowlist drops `PYTHONDONTWRITEBYTECODE`, and the
    # import would leave `__pycache__` in the artifact folder.
    check = await _spawn_check(
        policy=policy,
        argv=[venv_python, "-B", "-c", _INTROSPECT_SCRIPT],
        cwd=artifact_path,
        env=(
            build_backend_env(None, ds_env, inherit_server_env=inherits_server_env(pad))
            if policy is None
            else _sandboxed_check_env(ds_env)
        ),
        seatbelt=seatbelt_of(scratchpad_pool),
    )
    finished = await _finish_check(check, timeout=import_timeout)
    if finished is None:
        return VerifyResult(errors=[f"backend.py import timed out after {import_timeout}s."]), \
            _ds_keys(source)
    out, err = finished

    line = (out.decode(errors="replace").strip().splitlines() or [""])[-1]
    try:
        introspection = json.loads(line)
    except json.JSONDecodeError:
        return VerifyResult(
            errors=["backend introspection produced no JSON. stderr:\n" + scrub_output(err.decode(errors="replace"))]
        ), _ds_keys(source)

    return evaluate_backend(
        introspection, source, req_text,
        artifact_type=artifact_type, state_manifest=state_manifest,
        api_operations=api_operations, live_app=live_app,
    )
