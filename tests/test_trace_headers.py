"""Unit tests for OpenAIProvider._build_trace_headers.

Locks in the load-bearing behavior of the langfuse trace headers that the
MindsHub router reads: caller-supplied tags are appended after the harness
identity and sanitized, and built-in identity metadata (turn_id / harness)
always wins over caller-supplied metadata on key collision.
"""

import json

import pytest

from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.tracing import (
    SURFACE_CLI,
    SURFACE_DESKTOP,
    SURFACE_WEB,
    TraceContext,
    call_role,
    reset_trace_context,
    set_trace_context,
    surface_tag,
    trace_context_from_json,
    trace_context_to_json,
)


def _provider() -> OpenAIProvider:
    # A MindsHub base URL turns on trace-header emission; no network at init.
    return OpenAIProvider(api_key="test", base_url="https://api.mindshub.ai/v1")


def _headers_for(ctx: TraceContext) -> dict[str, str] | None:
    token = set_trace_context(ctx)
    try:
        return _provider()._build_trace_headers()
    finally:
        reset_trace_context(token)


def test_caller_tags_appended_after_harness():
    headers = _headers_for(
        TraceContext(session_id="s1", turn_id=3, harness="anton",
                     tags=("eval", "eval_run:r1"))
    )
    assert headers["Langfuse-Session-Id"] == "s1"
    assert headers["Langfuse-Tags"] == "anton,eval,eval_run:r1"


def test_builtin_metadata_wins_over_caller():
    headers = _headers_for(
        TraceContext(turn_id=7, harness="anton",
                     metadata={"harness": "spoof", "turn_id": "spoof", "eval_run_id": "r1"})
    )
    meta = json.loads(headers["Langfuse-Metadata"])
    assert meta["harness"] == "anton"   # identity wins
    assert meta["turn_id"] == 7         # identity wins
    assert meta["eval_run_id"] == "r1"  # caller-only key preserved


def test_tags_are_sanitized():
    headers = _headers_for(
        TraceContext(harness="anton",
                     tags=("good", "ba,d", "wi\nth-nl", "   ", "  spaced  "))
    )
    # comma + newline stripped (not split into new tags), blank dropped,
    # surrounding whitespace trimmed.
    assert headers["Langfuse-Tags"].split(",") == [
        "anton", "good", "bad", "with-nl", "spaced",
    ]


def test_no_trace_context_returns_none():
    assert _provider()._build_trace_headers() is None


def test_anton_version_is_always_reported():
    """ENG-1279: every trace must carry the build that produced it.

    The router lifts `anton_version` onto the Langfuse trace's native
    `version` field, which is what a metrics query can group by — so this
    key is what makes a release's effect measurable.
    """
    from anton import __version__

    headers = _headers_for(TraceContext(harness="anton"))
    meta = json.loads(headers["Langfuse-Metadata"])
    assert meta["anton_version"] == __version__


def test_anton_version_reported_even_with_no_other_metadata():
    # A turn with no session/turn/harness identity still identifies its build:
    # otherwise standalone anton (CLI, hub instance) would be unattributable.
    headers = _headers_for(TraceContext())
    assert headers is not None
    assert "anton_version" in json.loads(headers["Langfuse-Metadata"])


def test_caller_cannot_spoof_anton_version():
    # Only anton knows which anton is running; a host reporting a stale
    # value (version skew between cowork-server and its anton pin) must lose.
    from anton import __version__

    headers = _headers_for(
        TraceContext(harness="anton", metadata={"anton_version": "1.0.0-spoof"})
    )
    meta = json.loads(headers["Langfuse-Metadata"])
    assert meta["anton_version"] == __version__


# ---------------------------------------------------------------------------
# ENG-1459: `surface` says WHERE the user was, so web and desktop use can be
# told apart. Orthogonal to `harness`, which says which agent ran.
# ---------------------------------------------------------------------------


def test_surface_rides_as_a_prefixed_tag_and_plain_metadata():
    headers = _headers_for(
        TraceContext(session_id="s1", turn_id=1, harness="anton", surface=SURFACE_WEB)
    )
    # Prefixed in tags: cheap to filter, and unambiguous next to `harness`.
    assert headers["Langfuse-Tags"] == "anton,surface:web"
    # Unprefixed in metadata: what a human reads on a single trace.
    assert json.loads(headers["Langfuse-Metadata"])["surface"] == "web"


def test_web_and_desktop_are_distinguishable():
    """The whole point of the ticket: these two must not look alike."""
    web = _headers_for(TraceContext(turn_id=1, harness="anton", surface=SURFACE_WEB))
    desktop = _headers_for(TraceContext(turn_id=1, harness="anton", surface=SURFACE_DESKTOP))
    assert web["Langfuse-Tags"] != desktop["Langfuse-Tags"]
    assert surface_tag(SURFACE_WEB) in web["Langfuse-Tags"]
    assert surface_tag(SURFACE_DESKTOP) in desktop["Langfuse-Tags"]


def test_surface_is_prefixed_so_it_cannot_be_confused_with_the_harness_tag():
    """`cli` is currently a legal value of BOTH fields (until ENG-1694).

    Emitted bare, a `surface` of "cli" would be indistinguishable from a
    `harness` of "cli" in a tag filter — which is the ambiguity this pair of
    fields exists to remove, reintroduced one layer down.
    """
    headers = _headers_for(TraceContext(turn_id=1, harness="anton", surface=SURFACE_CLI))
    tags = headers["Langfuse-Tags"].split(",")
    assert "surface:cli" in tags
    assert "cli" not in tags, "a bare surface tag collides with the harness vocabulary"


def test_absent_surface_emits_nothing_rather_than_a_placeholder():
    """An unidentified host must stay visibly unknown.

    An empty-string or "unknown" surface would become a junk row in every
    breakdown, and would repeat the ENG-1495 failure where "" meant both "CLI"
    and "the host did not say".
    """
    headers = _headers_for(TraceContext(session_id="s1", turn_id=1, harness="anton"))
    assert headers["Langfuse-Tags"] == "anton"
    assert "surface" not in json.loads(headers["Langfuse-Metadata"])


def test_a_caller_cannot_smuggle_a_second_surface_through_metadata():
    """Built-in identity wins on collision, as it does for harness/turn_id."""
    headers = _headers_for(
        TraceContext(turn_id=1, harness="anton", surface=SURFACE_WEB,
                     metadata={"surface": "desktop"})
    )
    assert json.loads(headers["Langfuse-Metadata"])["surface"] == "web"


# ---------------------------------------------------------------------------
# Each call names its role, so usage can be summed per role even when two
# roles run the same model.
# ---------------------------------------------------------------------------


def _metadata_for(provider: OpenAIProvider, ctx: TraceContext) -> dict:
    token = set_trace_context(ctx)
    try:
        return json.loads(provider._build_trace_headers()["Langfuse-Metadata"])
    finally:
        reset_trace_context(token)


def test_the_call_role_rides_in_metadata_and_wins_over_the_caller():
    with call_role("router"):
        meta = _metadata_for(_provider(), TraceContext(metadata={"role": "spoof"}))
    assert meta["role"] == "router"


def test_a_direct_call_reports_the_providers_default_role():
    provider = _provider()
    provider.trace_role = "router"
    assert _metadata_for(provider, TraceContext())["role"] == "router"
    with call_role("planning"):
        assert _metadata_for(provider, TraceContext())["role"] == "planning"


def test_no_role_emits_no_role_key():
    assert "role" not in _metadata_for(_provider(), TraceContext())


def test_trace_context_survives_the_trip_to_a_scratchpad():
    ctx = TraceContext(
        session_id="s1", turn_id=2, harness="anton", surface=SURFACE_WEB,
        tags=("eval",), metadata={"question_id": "q1"},
    )
    assert trace_context_from_json(trace_context_to_json(ctx)) == ctx


def test_an_unreadable_trace_line_yields_no_context():
    assert trace_context_from_json("not json") is None
    assert trace_context_from_json('{"unknown": 1}') is None


def test_fusion_headers_emit_explicit_subpipeline_datasources_and_turn():
    from anton.core.llm.tracing import call_subpipeline, detached_from_session

    ctx = TraceContext(
        session_id="sess-42",
        turn_id=3,
        harness="anton",
        surface=SURFACE_WEB,
        has_datasources=True,
    )
    tok = set_trace_context(ctx)
    try:
        with call_role("coding"), call_subpipeline("artifact_discovery"):
            hdrs = _provider()._build_trace_headers()
        assert hdrs["X-Fusion-Session-Id"] == "sess-42"
        assert hdrs["X-Fusion-Subpipeline"] == "artifact_discovery"
        assert hdrs["X-Fusion-Has-Datasources"] == "true"
        assert hdrs["X-Fusion-Turn-Index"] == "3"

        # Without call_subpipeline, derive cleanly from call_role
        with call_role("router"):
            hdrs_r = _provider()._build_trace_headers()
        assert hdrs_r["X-Fusion-Subpipeline"] == "router_aux"

        with call_role("planning"):
            hdrs_p = _provider()._build_trace_headers()
        assert hdrs_p["X-Fusion-Subpipeline"] == "main_planning"
    finally:
        reset_trace_context(tok)

    # Local-only workspace emits false; detached background trace omits session id
    ctx_local = TraceContext(session_id="sess-99", turn_id=1, has_datasources=False)
    tok2 = set_trace_context(detached_from_session(ctx_local))
    try:
        hdrs_bg = _provider()._build_trace_headers()
        assert "X-Fusion-Session-Id" not in hdrs_bg
        assert hdrs_bg["X-Fusion-Has-Datasources"] == "false"
    finally:
        reset_trace_context(tok2)

    # Round-trip serialization preserves has_datasources
    assert trace_context_from_json(trace_context_to_json(ctx)) == ctx


def test_coding_role_maps_to_coding_other_and_unknown_datasources_are_omitted():
    hdrs = None
    tok = set_trace_context(TraceContext(session_id="s", turn_id=2))
    try:
        with call_role("coding"):
            hdrs = _provider()._build_trace_headers()
    finally:
        reset_trace_context(tok)
    assert hdrs["X-Fusion-Subpipeline"] == "coding_other"
    assert "X-Fusion-Has-Datasources" not in hdrs


def test_vault_has_connections_is_none_when_unknown():
    from anton.core.session import _vault_has_connections

    class _Vault:
        def __init__(self, conns=None, exc=None):
            self.conns, self.exc = conns, exc

        def list_connections(self):
            if self.exc:
                raise self.exc
            return self.conns

    assert _vault_has_connections(None) is None
    assert _vault_has_connections(_Vault(exc=OSError("unreadable"))) is None
    assert _vault_has_connections(_Vault(conns=[])) is False
    assert _vault_has_connections(_Vault(conns=[{"name": "pg"}])) is True


async def test_in_subpipeline_labels_calls_inside_the_decorated_function():
    from anton.core.llm.tracing import get_call_subpipeline, in_subpipeline

    @in_subpipeline("artifact_writer")
    async def write():
        return get_call_subpipeline()

    assert await write() == "artifact_writer"
    assert get_call_subpipeline() is None


async def test_in_subpipeline_resets_the_label_when_the_call_fails():
    from anton.core.llm.tracing import get_call_subpipeline, in_subpipeline

    @in_subpipeline("artifact_editor")
    async def fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await fail()
    assert get_call_subpipeline() is None


async def test_parallel_steps_keep_their_own_labels():
    import asyncio

    from anton.core.llm.tracing import get_call_subpipeline, in_subpipeline

    @in_subpipeline("artifact_writer")
    async def write():
        await asyncio.sleep(0)
        return get_call_subpipeline()

    @in_subpipeline("artifact_discovery")
    async def discover():
        await asyncio.sleep(0)
        return get_call_subpipeline()

    assert await asyncio.gather(write(), discover()) == ["artifact_writer", "artifact_discovery"]


def test_in_subpipeline_refuses_an_unknown_label_or_a_sync_function():
    from anton.core.llm.tracing import in_subpipeline

    with pytest.raises(ValueError):
        in_subpipeline("artifact_writr")
    with pytest.raises(TypeError):
        in_subpipeline("artifact_writer")(lambda: None)


def test_artifact_pipeline_steps_carry_their_subpipeline():
    from anton.core.tools.generate_artifact import fast_static, orchestrator
    from anton.core.tools.generate_artifact.discovery import orchestrator as discovery

    def label(fn):
        return getattr(fn, "fusion_subpipeline", None)

    for fn in (discovery.run_discovery, fast_static.prepare):
        assert label(fn) == "artifact_discovery", fn.__name__
    # Left to the router's prompt detection, which routed them before the headers existed.
    for fn in (orchestrator._data_phase, orchestrator._write_tech_spec, orchestrator._make_api_spec):
        assert label(fn) is None, fn.__name__
    for fn in (
        fast_static.run,
        orchestrator._gen_verify_backend,
        orchestrator._gen_verify_frontend,
        orchestrator._run_and_verify_app,
    ):
        assert label(fn) == "artifact_writer", fn.__name__
