"""ENG-6076: a host without MindsHub can plug in its own search provider.

Exa, an Exa-compatible server at `exa_base_url`, or Brave reaches both the
session's fallback `web_search` tool and the scratchpad's `web_search()` on a
model without native search. With no provider configured, everything stays
exactly as it was.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from anton.config.settings import AntonSettings
from anton.core.backends.local import LocalScratchpadRuntime, local_scratchpad_runtime_factory
from anton.core.backends.manager import ScratchpadManager
from anton.core.backends.wire import SEARCH_API_KEY_ENV, SEARCH_PROVIDER_ENV
from anton.core.llm.provider import StreamWebSources
from anton.core.tools import web_tools
from anton.core.tools.web_tools import (
    EXA_SEARCH_ENDPOINT,
    ExternalSearch,
    exa_search_endpoint,
    external_search_config,
)
from anton.utils.datasources import scrub_output

KEY = "exa-test-key-0123456789abcdef"

# What the pad's web_search() returns today when the model has no native search
# and no provider is configured. Pinned byte for byte.
_UNAVAILABLE = (
    "web_search is unavailable: the configured LLM "
    "provider/endpoint does not expose a native web search tool. "
    "Native web search is available on Anthropic, OpenAI (BYOK), "
    "and Minds Cloud (mdb.ai)."
)
# And what the fallback tool says with no provider.
_NO_PROVIDER = (
    "No search provider configured for this LLM endpoint. Web search is "
    "unavailable in this session; if you're running the anton CLI standalone, "
    "run `anton setup search` to configure Exa.ai or Brave Search."
)


@pytest.fixture(autouse=True)
def _own_secret_registry(monkeypatch):
    """A session registers its search key for scrubbing process-wide; keep it to this file's tests."""
    from anton.utils import datasources

    monkeypatch.setattr(datasources, "_registered_provider_secrets", {})


# ── settings ────────────────────────────────────────────────────────────────


def test_exa_base_url_defaults_to_exa_and_reads_its_env_var(monkeypatch):
    assert AntonSettings(_env_file=None).exa_base_url == "https://api.exa.ai"
    monkeypatch.setenv("ANTON_EXA_BASE_URL", "https://search.example.com/exa/")
    assert AntonSettings(_env_file=None).exa_base_url == "https://search.example.com/exa"


@pytest.mark.parametrize("bad", ["", "  ", "ftp://x.example", "not a url", "http://", "http://[bad"])
def test_a_bad_exa_base_url_falls_back_to_exa(monkeypatch, bad):
    monkeypatch.setenv("ANTON_EXA_BASE_URL", bad)
    assert AntonSettings(_env_file=None).exa_base_url == "https://api.exa.ai"
    assert exa_search_endpoint(bad) == EXA_SEARCH_ENDPOINT


def test_the_endpoint_is_the_base_urls_search():
    assert exa_search_endpoint(None) == EXA_SEARCH_ENDPOINT == "https://api.exa.ai/search"
    assert exa_search_endpoint("https://api.exa.ai") == EXA_SEARCH_ENDPOINT
    assert exa_search_endpoint("http://localhost:8080/v1/") == "http://localhost:8080/v1/search"


def test_the_config_comes_from_the_settings_and_hides_its_key():
    assert external_search_config(AntonSettings(_env_file=None)) is None
    assert external_search_config(SimpleNamespace(external_search_provider="exa", exa_api_key=None)) is None
    exa = external_search_config(AntonSettings(
        _env_file=None, external_search_provider="exa", exa_api_key=KEY, exa_base_url="https://s.example",
    ))
    assert exa == ExternalSearch("exa", KEY, "https://s.example")
    # Exa's own URL is no custom server.
    default = external_search_config(AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY))
    assert default.base_url is None and not default.allow_private
    assert KEY not in repr(exa)
    brave = external_search_config(SimpleNamespace(external_search_provider="brave", brave_api_key=KEY))
    assert brave == ExternalSearch("brave", KEY)


# ── a local Exa-compatible server ───────────────────────────────────────────


@contextmanager
def _exa_server(results=None):
    seen: list[dict] = []
    data = json.dumps({"results": results if results is not None else [
        {"title": "Rover news", "url": "https://nasa.gov/rover", "text": "Sample 30.", "publishedDate": "2026-12-01"},
    ]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/exa", seen=seen)
    finally:
        server.shutdown()


# ── the fallback tool ───────────────────────────────────────────────────────


async def test_the_fallback_tool_searches_the_configured_base_url():
    with _exa_server() as server:
        session = SimpleNamespace(_surface="desktop", _settings=AntonSettings(
            _env_file=None, external_search_provider="exa", exa_api_key=KEY, exa_base_url=server.url,
        ))
        outcome = await web_tools.handle_web_search_fallback(session, {"query": "mars rover"})
    assert server.seen[0]["path"] == "/exa/search"
    assert server.seen[0]["auth"] == f"Bearer {KEY}"
    assert server.seen[0]["body"]["query"] == "mars rover"
    assert outcome.ok is True and "https://nasa.gov/rover" in outcome.content
    assert KEY not in outcome.content
    assert outcome.web_sources.sources[0]["url"] == "https://nasa.gov/rover"


async def test_without_a_base_url_the_fallback_tool_posts_to_exa_as_before(monkeypatch):
    posted: list[str] = []

    class _Client:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, **_):
            posted.append(url)
            return SimpleNamespace(status_code=200, json=lambda: {"results": []}, text="")

    monkeypatch.setattr(web_tools.httpx, "AsyncClient", _Client)
    session = SimpleNamespace(_settings=SimpleNamespace(external_search_provider="exa", exa_api_key=KEY))
    outcome = await web_tools.handle_web_search_fallback(session, {"query": "q"})
    assert posted == ["https://api.exa.ai/search"]
    assert outcome.content == "No results for query: 'q'"


async def test_with_no_provider_the_fallback_tool_says_what_it_said():
    for settings in (AntonSettings(_env_file=None), None, SimpleNamespace()):
        assert await web_tools.handle_web_search_fallback(
            SimpleNamespace(_settings=settings), {"query": "q"}) == _NO_PROVIDER


# ── the scratchpad ──────────────────────────────────────────────────────────

_CELL = (
    "import os\n"
    "print(repr(web_search('latest mars rover news')))\n"
    f"print('key in env:', os.environ.get({SEARCH_API_KEY_ENV!r}))\n"
    f"print('provider in env:', os.environ.get({SEARCH_PROVIDER_ENV!r}))\n"
)


async def _run_pad(tmp_path, search, *, extra_kwargs=None):
    """A real local pad on a model without native search (a generic
    OpenAI-compatible endpoint nothing is asked of here)."""
    pad = LocalScratchpadRuntime(
        name="byo-search", coding_provider="openai-compatible", coding_model="local-model",
        coding_api_key="unused", coding_base_url="http://127.0.0.1:9/v1", workspace_path=tmp_path,
        **({"external_search": search} if search is not None else {}), **(extra_kwargs or {}),
    )
    await pad.start()
    try:
        return [item async for item in pad.execute_streaming(_CELL)]
    finally:
        await pad.close()


@pytest.mark.slow
async def test_a_pad_without_native_search_uses_the_configured_provider(tmp_path):
    with _exa_server() as server:
        items = await _run_pad(tmp_path, ExternalSearch("exa", KEY, server.url, allow_private=True))
    cell = items[-1]
    assert cell.error is None, cell.error
    assert "Web search results for: 'latest mars rover news' (Exa, 1 hits)" in cell.stdout
    assert "**Rover news**" in cell.stdout and "https://nasa.gov/rover" in cell.stdout
    # The cell can't read the key: it left the pad's environment at boot.
    assert "key in env: None" in cell.stdout
    assert server.seen[0]["auth"] == f"Bearer {KEY}"
    (found,) = [item for item in items if isinstance(item, StreamWebSources)]
    assert found.query == "latest mars rover news"
    assert found.sources[0] == {"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "Sample 30.",
                                "published_date": "2026-12-01"}


@pytest.mark.slow
async def test_a_pad_with_no_provider_returns_the_same_message_and_no_event(tmp_path, monkeypatch):
    # An inherited value must not configure one either.
    monkeypatch.setenv(SEARCH_PROVIDER_ENV, "exa")
    monkeypatch.setenv(SEARCH_API_KEY_ENV, KEY)
    items = await _run_pad(tmp_path, None)
    cell = items[-1]
    assert cell.error is None, cell.error
    assert cell.stdout.splitlines() == [repr(_UNAVAILABLE), "key in env: None", "provider in env: None"]
    assert not any(isinstance(item, StreamWebSources) for item in items)


@pytest.mark.slow
@pytest.mark.parametrize("off", ["internet_research_enabled", "scratchpad_web_search_enabled"])
async def test_research_off_and_zero_retention_keep_their_stubs(tmp_path, off):
    with _exa_server() as server:
        items = await _run_pad(tmp_path, ExternalSearch("exa", KEY, server.url), extra_kwargs={off: False})
    error = items[-1].error or ""
    assert "Internet research is turned off" in error or "zero data retention" in error
    assert server.seen == []


async def test_the_manager_passes_the_provider_only_when_configured(tmp_path):
    seen: list[dict] = []

    def factory(*, name, coding_provider, coding_model, coding_api_key, coding_base_url, cells, workspace_path,
                external_search=None):
        seen.append({"external_search": external_search})
        raise RuntimeError("stop")

    for search in (None, ExternalSearch("exa", KEY)):
        manager = ScratchpadManager(runtime_factory=factory, coding_provider="anthropic", coding_model="m",
                                    coding_api_key="", coding_base_url="", external_search=search)
        with pytest.raises(RuntimeError):
            await manager.get_or_create("p")
    assert seen == [{"external_search": None}, {"external_search": ExternalSearch("exa", KEY)}]
    assert local_scratchpad_runtime_factory.__kwdefaults__["external_search"] is None


# ── the session ─────────────────────────────────────────────────────────────


def _session(tmp_path, settings, *, native=frozenset()):
    from unittest.mock import MagicMock

    from anton.core.session import ChatSession, ChatSessionConfig
    from tests.conftest import make_mock_llm

    llm = make_mock_llm()
    llm.planning_provider.native_web_tools = MagicMock(return_value=set(native))
    llm.coding_provider.native_web_tools = MagicMock(return_value=set(native))
    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    workspace.build_anton_md_context.return_value = ""
    return ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace, settings=settings))


async def test_with_no_provider_the_session_offers_what_it_offered(tmp_path):
    session = _session(tmp_path, AntonSettings(_env_file=None))
    try:
        session._build_core_tools()
        names = [tool.name for tool in session.tool_registry.get_tool_defs()]
        assert "web_search" not in names
        assert session._scratchpads._external_search is None
    finally:
        await session.close()


async def test_a_configured_provider_reaches_the_tool_and_the_pad_and_its_key_is_scrubbed(tmp_path):
    settings = AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY,
                             exa_base_url="https://s.example")
    session = _session(tmp_path, settings)
    try:
        session._build_core_tools()
        assert "web_search" in [tool.name for tool in session.tool_registry.get_tool_defs()]
        assert session._scratchpads._external_search == ExternalSearch("exa", KEY, "https://s.example")
        assert KEY not in scrub_output(f"the key is {KEY}")
        assert "[ANTON_EXA_API_KEY]" in scrub_output(f"the key is {KEY}")
    finally:
        await session.close()


async def test_a_pad_whose_model_searches_natively_gets_no_key(tmp_path):
    settings = AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY)
    session = _session(tmp_path, settings, native={"web_search", "web_fetch"})
    try:
        assert session._scratchpads._external_search is None
    finally:
        await session.close()


# ── review fixes ────────────────────────────────────────────────────────────


@contextmanager
def _raw_server(body: bytes):
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", seen=seen)
    finally:
        server.shutdown()


@pytest.mark.parametrize("body", [b"<html>not json</html>", b"[1, 2]", b'{"results": "nope"}', b'{"results": [1, "x"]}'])
async def test_a_malformed_reply_is_an_error_result_not_a_raise(body):
    with _raw_server(body) as server:
        session = SimpleNamespace(_surface="desktop", _settings=AntonSettings(
            _env_file=None, external_search_provider="exa", exa_api_key=KEY, exa_base_url=server.url,
        ))
        outcome = await web_tools.handle_web_search_fallback(session, {"query": "q"})
    assert server.seen == ["/search"]
    assert outcome.ok is None and outcome.web_sources is None
    assert outcome.content in (
        "Exa search failed: the search server's reply was not the expected JSON.", "No results for query: 'q'",
    )


@pytest.mark.parametrize("surface", [None, "web"])
async def test_off_the_persons_own_machine_a_private_base_url_is_refused(surface):
    with _exa_server() as server:
        session = SimpleNamespace(_surface=surface, _settings=AntonSettings(
            _env_file=None, external_search_provider="exa", exa_api_key=KEY, exa_base_url=server.url,
        ))
        outcome = await web_tools.handle_web_search_fallback(session, {"query": "q"})
    assert server.seen == []
    assert outcome.content.startswith("Exa search failed: the configured search server was refused.")
    assert outcome.ok is None


@pytest.mark.slow
async def test_a_pad_refuses_a_private_base_url_off_the_persons_machine(tmp_path):
    with _exa_server() as server:
        items = await _run_pad(tmp_path, ExternalSearch("exa", KEY, server.url))
    cell = items[-1]
    assert cell.error is None, cell.error
    assert cell.stdout.splitlines()[0][1:].startswith(
        "Web search failed: Exa search failed: the configured search server was refused.")
    assert server.seen == []
    assert not any(isinstance(item, StreamWebSources) for item in items)


@pytest.mark.slow
async def test_a_pad_whose_provider_cannot_be_reached_returns_a_failure_text(tmp_path):
    # Nothing listens on port 9.
    items = await _run_pad(tmp_path, ExternalSearch("exa", KEY, "http://127.0.0.1:9", allow_private=True))
    cell = items[-1]
    assert cell.error is None, cell.error
    first = cell.stdout.splitlines()[0]
    assert first[1:].startswith("Web search failed: ") and "could not be reached" in first and KEY not in first


async def test_a_released_key_leaves_later_sessions_output_as_a_fresh_process_would(tmp_path):
    from anton.utils.datasources import exact_secret_prefix_at_end, longest_exact_secret

    text = f"the key is {KEY} and the end is {KEY[:12]}"
    fresh = (scrub_output(text), exact_secret_prefix_at_end(text), longest_exact_secret())

    with_provider = _session(tmp_path, AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY))
    try:
        assert KEY not in scrub_output(text)
    finally:
        await with_provider.close()
    await with_provider.close()  # a second close releases nothing more

    without = _session(tmp_path, AntonSettings(_env_file=None))
    try:
        assert (scrub_output(text), exact_secret_prefix_at_end(text), longest_exact_secret()) == fresh
    finally:
        await without.close()


async def test_two_sessions_sharing_a_key_keep_it_hidden_until_both_close(tmp_path):
    settings = AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY)
    first, second = _session(tmp_path, settings), _session(tmp_path, settings)
    await first.close()
    try:
        assert KEY not in scrub_output(KEY)
    finally:
        await second.close()
    assert scrub_output(KEY) == KEY


def test_a_short_key_is_not_registered():
    from anton.utils import datasources

    release = datasources.register_provider_secret("ANTON_EXA_API_KEY", "short-key-123")
    assert datasources._registered_provider_secrets == {}
    release()


async def test_a_pad_whose_model_searches_natively_registers_nothing(tmp_path):
    from anton.utils import datasources

    session = _session(tmp_path, AntonSettings(_env_file=None, external_search_provider="exa", exa_api_key=KEY),
                       native={"web_search"})
    try:
        assert datasources._registered_provider_secrets == {}
    finally:
        await session.close()
