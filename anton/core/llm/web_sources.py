"""The web sources a search found, as ``StreamWebSources`` events (ENG-6076).

Every provider reports its native search in its own shape: Anthropic as
``server_tool_use`` and ``web_search_tool_result`` blocks plus ``citations`` on
text, the OpenAI Responses API as ``web_search_call`` items plus ``url_citation``
annotations, and chat completions (the MindsHub passthrough) as
``message.annotations`` in the nested ``url_citation`` shape. Each reader feeds a
``WebSourcesCollector``, which turns what it saw into events.

Display only: nothing here changes what the model is sent or reads. Nothing here
raises either: a shape this module does not expect yields no event, never a
failed model call.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from urllib.parse import quote, urlsplit, urlunsplit
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from .provider import StreamWebSources

logger = logging.getLogger(__name__)

MAX_WEB_SOURCES = 10
MAX_WEB_SOURCE_SNIPPET = 300
# Text the model cites can name many pages; the event keeps a bounded list.
MAX_CITED_URLS = 20
MAX_WEB_SOURCE_TITLE = 300
MAX_WEB_SOURCE_QUERY = 500
MAX_WEB_SOURCE_URL = 1024
# The most one event's JSON may take, well under the 64 KB a wire line may
# carry (cloud pod, scratchpad marker). The caps above keep an ASCII event
# within it; JSON-escaped non-ASCII text could double that, so past this budget
# the last cited URLs, then the last sources, are left out.
MAX_WEB_SOURCES_JSON = 40 * 1024
# What an URL keeps unescaped: printable ASCII. The rest is percent-encoded, so
# an URL's JSON is as long as the URL.
_URL_SAFE = "".join(chr(code) for code in range(33, 127))
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
# Bidirectional overrides and isolates, which can make a title read as something else.
_BIDI = re.compile(r"[\u202a-\u202e\u2066-\u2069]+")
_SPACE = re.compile(r"\s+")


def field_of(obj: Any, name: str) -> Any:
    """``obj[name]`` for a dict, ``obj.name`` for an SDK object, else None."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Cut long input first, so a huge value costs no more than a short one.
    value = value[: limit * 4]
    value = _SPACE.sub(" ", _CONTROL.sub(" ", _BIDI.sub("", value))).strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _url(value: Any) -> str | None:
    """``value`` as an http(s) URL without user info (``https://u:p@host`` → ``https://host``), or None."""
    if not isinstance(value, str) or len(value) > MAX_WEB_SOURCE_URL * 4:
        return None
    value = value.strip()
    if not value.lower().startswith(("https://", "http://")):
        return None
    if _CONTROL.search(value) or _BIDI.search(value) or " " in value:
        return None
    value = quote(value, safe=_URL_SAFE)
    if len(value) > MAX_WEB_SOURCE_URL:
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if not parts.hostname:
        return None
    if "@" in parts.netloc:
        value = urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))
    return value


def web_source(url: Any, title: Any = "", snippet: Any = "", published_date: Any = None) -> dict | None:
    """One source as the event carries it, or None when ``url`` is not an http(s) URL."""
    clean = _url(url)
    if clean is None:
        return None
    date = _text(published_date, 64) or None
    return {
        "url": clean,
        "title": _text(title, MAX_WEB_SOURCE_TITLE),
        "snippet": _text(snippet, MAX_WEB_SOURCE_SNIPPET),
        "published_date": date,
    }


def web_sources_event(
    *,
    tool_use_id: Any,
    query: Any,
    sources: Iterable[Any] = (),
    cited_urls: Iterable[Any] = (),
) -> StreamWebSources | None:
    """A normalized ``StreamWebSources``, or None when there is nothing to show.

    ``sources`` holds dicts with ``url`` and optional ``title``, ``snippet`` and
    ``published_date``. A source without an http(s) URL is dropped, a repeated URL
    keeps its first entry (filling in what that one lacked), and both lists are
    capped.
    """
    try:
        kept: dict[str, dict] = {}
        for raw in sources or ():
            if not isinstance(raw, dict):
                continue
            source = web_source(raw.get("url"), raw.get("title"), raw.get("snippet"), raw.get("published_date"))
            if source is None:
                continue
            known = kept.get(source["url"])
            if known is not None:
                for key in ("title", "snippet", "published_date"):
                    known[key] = known[key] or source[key]
            elif len(kept) < MAX_WEB_SOURCES:
                kept[source["url"]] = source
        cited: list[str] = []
        for raw in cited_urls or ():
            url = _url(raw)
            if url is not None and url not in cited:
                cited.append(url)
                if len(cited) >= MAX_CITED_URLS:
                    break
        if not kept and not cited:
            return None
        step = tool_use_id if isinstance(tool_use_id, str) and tool_use_id else None
        event = StreamWebSources(
            tool_use_id=step[:256] if step else None,
            query=_text(query, MAX_WEB_SOURCE_QUERY) or None,
            sources=list(kept.values()),
            cited_urls=cited,
        )
        while len(json.dumps(web_sources_wire(event))) > MAX_WEB_SOURCES_JSON:
            (event.cited_urls or event.sources).pop()
        return event if event.sources or event.cited_urls else None
    except Exception:
        logger.debug("could not build a web sources event", exc_info=True)
        return None


def web_sources_wire(event: StreamWebSources) -> dict:
    """The event's fields as JSON-able data (the scratchpad marker and the cloud pod's wire)."""
    return {
        "tool_use_id": event.tool_use_id,
        "query": event.query,
        "sources": [dict(source) for source in event.sources],
        "cited_urls": list(event.cited_urls),
    }


def merge_web_sources(events: Iterable[StreamWebSources], *, tool_use_id: Any, query: Any) -> StreamWebSources | None:
    """One event holding the sources and citations of ``events``, for a single step."""
    events = list(events)
    return web_sources_event(
        tool_use_id=tool_use_id,
        query=query,
        sources=[source for event in events for source in event.sources],
        cited_urls=[url for event in events for url in event.cited_urls],
    )


class WebSourcesCollector:
    """Gathers what one model call reports about its native searches.

    A reader calls ``query`` when it learns what a search looked for, ``results``
    when the search's pages arrive (which returns the event to yield right away),
    and ``cite`` for each citation in the model's text; ``finish`` returns the
    event for the citations, after the text is complete. ``events`` keeps every
    event returned, for a non-streamed call's ``LLMResponse.web_sources``.
    Every method swallows its own errors.
    """

    def __init__(self) -> None:
        self._queries: dict[str, str] = {}
        self._reported: set[str] = set()
        self._last_search: str | None = None
        self._cited: dict[str, dict] = {}
        self.events: list[StreamWebSources] = []

    def query(self, search_id: Any, query: Any) -> None:
        """Note a web search and what it looked for. Only searches: a fetch's
        id must not become the step its citations attach to."""
        try:
            if isinstance(search_id, str) and search_id:
                self._last_search = search_id
                if isinstance(query, str) and query.strip():
                    self._queries[search_id] = query
        except Exception:
            logger.debug("could not note a web search query", exc_info=True)

    def reported(self, search_id: Any) -> bool:
        """Whether ``results`` already ran for this search."""
        return isinstance(search_id, str) and search_id in self._reported

    def results(self, search_id: Any, sources: Iterable[Any], *, query: Any = None) -> StreamWebSources | None:
        try:
            if isinstance(search_id, str) and search_id:
                self._reported.add(search_id)
                self._last_search = search_id
            if query is None and isinstance(search_id, str):
                query = self._queries.get(search_id)
            return self._keep(web_sources_event(tool_use_id=search_id, query=query, sources=sources))
        except Exception:
            logger.debug("could not read web search results", exc_info=True)
            return None

    def cite(self, url: Any, title: Any = "", quote: Any = "") -> None:
        try:
            source = web_source(url, title, quote)
            if source is None:
                return
            known = self._cited.get(source["url"])
            if known is None:
                self._cited[source["url"]] = source
            elif not known["snippet"] and source["snippet"]:
                known["snippet"] = source["snippet"]
        except Exception:
            logger.debug("could not read a web citation", exc_info=True)

    def finish(self) -> StreamWebSources | None:
        try:
            if not self._cited:
                return None
            cited = list(self._cited.values())
            self._cited = {}
            search = self._last_search
            return self._keep(web_sources_event(
                tool_use_id=search,
                query=self._queries.get(search) if search else None,
                sources=cited,
                cited_urls=[source["url"] for source in cited],
            ))
        except Exception:
            logger.debug("could not finish the web citations", exc_info=True)
            return None

    def _keep(self, event: StreamWebSources | None) -> StreamWebSources | None:
        if event is not None:
            self.events.append(event)
        return event


# ─────────────────────────────────────────────────────────────────────────────
# Per-provider readers
# ─────────────────────────────────────────────────────────────────────────────

_R = TypeVar("_R")


def _never_raises(default: Callable[[], _R]) -> Callable[[Callable[..., _R]], Callable[..., _R]]:
    """A reader that returns ``default()`` instead of raising: a shape it doesn't
    expect must never fail the model call it reads."""

    def wrap(reader: Callable[..., _R]) -> Callable[..., _R]:
        @functools.wraps(reader)
        def safe(*args: Any, **kwargs: Any) -> _R:
            try:
                return reader(*args, **kwargs)
            except Exception:
                logger.debug("could not read web sources (%s)", reader.__name__, exc_info=True)
                return default()

        return safe

    return wrap


@_never_raises(list)
def anthropic_search_results(block: Any) -> list[dict]:
    """The pages of an Anthropic ``web_search_tool_result`` block.

    Its ``content`` is a list of ``web_search_result`` entries (``url``,
    ``title``, ``page_age``, and ``encrypted_content`` that is not readable
    text), or an error object, which has no pages.
    """
    content = field_of(block, "content")
    if not isinstance(content, (list, tuple)):
        return []
    pages = []
    for entry in content:
        if field_of(entry, "type") not in (None, "web_search_result"):
            continue
        pages.append({
            "url": field_of(entry, "url"),
            "title": field_of(entry, "title"),
            "snippet": "",
            "published_date": field_of(entry, "page_age"),
        })
    return pages


@_never_raises(lambda: None)
def anthropic_cite(collector: WebSourcesCollector, citations: Any) -> None:
    """Note an Anthropic text block's ``citations`` (or one ``citations_delta``'s citation)."""
    if citations is None:
        return
    if not isinstance(citations, (list, tuple)):
        citations = [citations]
    for citation in citations:
        if field_of(citation, "type") not in (None, "web_search_result_location"):
            continue
        collector.cite(field_of(citation, "url"), field_of(citation, "title"), field_of(citation, "cited_text"))


@_never_raises(lambda: None)
def chat_annotations_cite(collector: WebSourcesCollector, annotations: Any) -> None:
    """Note chat-completions ``annotations``: ``{"type": "url_citation", "url_citation":
    {"url", "title", "start_index", "end_index"}}`` (the flat Responses spelling too).

    No snippet: the offsets point into the model's own answer, usually at the
    link itself, so the text there is not a quote from the page.
    """
    if not isinstance(annotations, (list, tuple)):
        return
    for annotation in annotations:
        if field_of(annotation, "type") != "url_citation":
            continue
        body = field_of(annotation, "url_citation") or annotation
        collector.cite(field_of(body, "url"), field_of(body, "title"))


@_never_raises(list)
def responses_output_sources(collector: WebSourcesCollector, output: Any) -> list[StreamWebSources]:
    """Read a Responses API ``output`` list: ``web_search_call`` items and the
    ``url_citation`` annotations on ``output_text`` parts. Returns the events for
    searches not reported before; citations wait for ``collector.finish()``."""
    events: list[StreamWebSources] = []
    if not isinstance(output, (list, tuple)):
        return events
    for item in output:
        kind = field_of(item, "type")
        if kind == "web_search_call":
            event = responses_search_call(collector, item)
            if event is not None:
                events.append(event)
        elif kind == "message":
            for part in field_of(item, "content") or []:
                if field_of(part, "type") == "output_text":
                    chat_annotations_cite(collector, field_of(part, "annotations"))
    return events


@_never_raises(lambda: None)
def responses_search_call(collector: WebSourcesCollector, item: Any) -> StreamWebSources | None:
    """Read one ``web_search_call`` item: ``action.query`` and, when the request
    asked for them, ``action.sources``. The event, unless reported before."""
    search_id = field_of(item, "id")
    if collector.reported(search_id):
        return None
    action = field_of(item, "action")
    query = field_of(action, "query")
    if not query:
        queries = field_of(action, "queries")
        if isinstance(queries, (list, tuple)) and queries:
            query = queries[0]
    collector.query(search_id, query)
    sources = [
        {"url": field_of(source, "url"), "title": field_of(source, "title")}
        for source in field_of(action, "sources") or []
    ]
    return collector.results(search_id, sources, query=query)

