"""Safety tests for the cloud-safe ChatSession builder.

Two layers:
* Config-level (fast, offline): the ChatSessionConfig handed to ChatSession has
  every cross-tenant hazard off and the right allowlist/factory.
* Enforcement-level (real code paths): drive the real lazy _build_tools() and a
  real sanitized scratchpad subprocess so a claimed property is proven, not just
  configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
# Bound at import so the constants below are built from the real class, which
# `_pin_today` later replaces on the module.
from datetime import datetime as _stdlib_datetime

import httpx2 as httpx
import openai
import pytest

import anton.core.llm.client as llm_client_mod
import anton.core.session as session_mod
from anton.core.llm.identity import MISSING_DATASOURCE_RULE
from anton.cloud_turn.contract import TurnRequestV1
from anton.config.settings import AntonSettings
from anton.cloud_turn.session import (
    CLOUD_TOOL_ALLOWLIST,
    _ARTIFACTS_ROOT_ENV,
    _WORKSPACE_PATH_ENV,
    build_cloud_chat_session,
    drain_pending_connectors,
    resolve_trusted_artifacts_root,
    resolve_trusted_workspace_path,
)
from anton.core.backends.local import local_scratchpad_runtime_factory
from anton.core.interaction.elicit import APPROVAL_KIND


class _FakeSession:
    """Placeholder return value for the mocked ChatSession - config-level tests
    only inspect the captured ChatSessionConfig, never the session."""


def _build(tmp_path, monkeypatch, elicitor=None, **req_overrides):
    captured: dict = {}

    def fake_chat_session(config):
        captured["config"] = config
        return _FakeSession()

    monkeypatch.setattr(session_mod, "ChatSession", fake_chat_session)
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: object()),
    )
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))

    body = dict(protocol_version=1, conversation_id="conv_1", input="hello")
    body.update(req_overrides)
    session = build_cloud_chat_session(TurnRequestV1(**body), elicitor=elicitor)
    return session, captured["config"]


def test_no_elicitor_means_no_ask_user(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.elicitor is None
    assert "ask_user" not in cfg.tool_allowlist


class _Kinds:
    """An elicitor stand-in: the allowlist reads only `supported_kinds`."""

    def __init__(self, *kinds: str) -> None:
        self.supported_kinds = kinds


def test_an_elicitor_enables_ask_user(tmp_path, monkeypatch):
    elicitor = _Kinds("choice")
    _, cfg = _build(tmp_path, monkeypatch, elicitor=elicitor)
    assert cfg.elicitor is elicitor
    assert cfg.tool_allowlist == CLOUD_TOOL_ALLOWLIST | {"ask_user"}
    # A console would let anton fall back to its terminal elicitor.
    assert cfg.console is None


def test_an_approvals_only_elicitor_leaves_ask_user_off_the_allowlist(tmp_path, monkeypatch):
    """Core registers `ask_user` only for an elicitor that lists "choice",
    and an allowlist name that matches no registered tool is fatal."""
    elicitor = _Kinds(APPROVAL_KIND)
    _, cfg = _build(tmp_path, monkeypatch, elicitor=elicitor)
    assert cfg.elicitor is elicitor
    assert "ask_user" not in cfg.tool_allowlist
    assert cfg.tool_allowlist == CLOUD_TOOL_ALLOWLIST


# ── config-level safety ──────────────────────────────────────────────────────

def test_all_cross_tenant_hazards_off(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.episodic is None
    assert cfg.self_awareness is None
    assert cfg.data_vault is None        # connectors / vault OFF
    assert cfg.history_store is None     # disk history OFF
    assert cfg.console is None           # headless
    assert cfg.tools == []               # no host connector/publish tools
    assert cfg.web_search_enabled is False
    assert cfg.web_fetch_enabled is False
    # The pod is its own gVisor sandbox; the Landlock policy stays off there.
    assert cfg.cell_sandbox is None


def test_datasource_turn_carries_only_its_references_to_the_child(tmp_path, monkeypatch):
    """The key and the gateway host reach the child through its own inference
    connection; a gateway setting left in the pod is ignored."""
    monkeypatch.setenv("ANTON_DATASOURCE_GATEWAY_URL", "https://attacker.invalid")
    request = TurnRequestV1.from_json(
        '{"protocol_version":1,"conversation_id":"conv_1","correlation_id":"corr_1",'
        '"input":"hello","llm":{"api_key":"mdb_turn.secret","provider":"minds-cloud",'
        '"base_url":"https://minds.internal/v1"},"datasource":{"protocol_version":1,'
        '"connections":[{"connection_id":7,"credential_version":3}]}}'
    )
    _, cfg = _build(tmp_path, monkeypatch, **{
        "correlation_id": request.correlation_id,
        "llm": request.llm,
        "datasource": request.datasource,
    })
    assert cfg.workspace_env_overlay["ANTON_CLOUD_DATASOURCE_CORRELATION_ID"] == "corr_1"
    assert json.loads(cfg.workspace_env_overlay["ANTON_CLOUD_DATASOURCE_CONNECTIONS"])[0] == {
        "connection_id": 7,
        "credential_version": 3,
    }
    assert "GATEWAY_URL" not in cfg.workspace_env_overlay
    assert "ANTON_CLOUD_DATASOURCE_TURN_KEY" not in cfg.workspace_env_overlay


def test_a_turn_without_a_datasource_block_carries_only_the_cloud_marker(tmp_path, monkeypatch):
    """The old-job path: no bearer, no references, nothing for the pod child to act on."""
    _, cfg = _build(tmp_path, monkeypatch, correlation_id="corr_1",
                    llm={"api_key": "mdb_turn.secret", "provider": "minds-cloud", "base_url": "https://m/v1"})
    assert cfg.workspace_env_overlay == {"ANTON_CLOUD_TURN": "1"}


def test_legacy_minds_configuration_never_reaches_a_cloud_prompt(tmp_path, monkeypatch):
    """A pod carrying the desktop Minds variables must not advertise the static-key
    helper or its one-argument signature; the cloud helper is the only one offered."""
    monkeypatch.setenv("ANTON_MINDS_DATASOURCE", "legacy-datasource")
    monkeypatch.setenv("ANTON_MINDS_URL", "https://legacy.invalid")
    monkeypatch.setenv("ANTON_MINDS_API_KEY", "legacy-static-key")
    _, cfg = _build(tmp_path, monkeypatch)
    context = cfg.system_prompt_context.runtime_context
    assert "CONNECTED MIND" not in context
    assert 'query_minds_data("SELECT' not in context
    assert "legacy-datasource" not in context


def _datasource_request(base_url="https://minds.internal/v1", turn_llm_key="mdb_turn.placeholder"):
    return TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "conv_1", "correlation_id": "corr_1", "input": "hello",
        "llm": {"api_key": turn_llm_key, "provider": "minds-cloud", "base_url": base_url},
        "datasource": {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3}]},
    }))


@pytest.mark.parametrize(
    "pod_env",
    [
        {"ANTON_OPENAI_API_KEY": "shared-key"},
        {"ANTON_OPENAI_API_KEY": "shared-key", "ANTON_OPENAI_BASE_URL": "https://minds.internal/v1"},
        {"ANTON_OPENAI_BASE_URL": "https://shared.invalid/v1"},
    ],
    ids=["shared-key", "shared-key-same-base", "shared-base"],
)
def test_a_datasource_turn_fails_when_a_pod_setting_replaces_the_turn_connection(tmp_path, monkeypatch, pod_env):
    """The helper would send the child's key to the child's base, so a shared
    provider key or base in the pod must fail the turn, not every query."""
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    for name, value in pod_env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="cannot carry datasource reads"):
        build_cloud_chat_session(_datasource_request())


@pytest.mark.parametrize(
    "base_url",
    [
        "http://minds.internal/v1",
        "https://minds.internal/api/v1",
        "https://minds.internal",
        "https://u:p@minds.internal/v1",
        "https://:443/v1",
    ],
    ids=["plaintext", "api-v1-path", "no-path", "credentials", "no-host"],
)
def test_a_datasource_turn_fails_when_its_inference_base_is_not_https_at_v1(tmp_path, monkeypatch, base_url):
    """Only /v1/datasources/execute is published, and the bearer never goes over plaintext."""
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="cannot carry datasource reads"):
        build_cloud_chat_session(_datasource_request(base_url))


def test_a_datasource_turn_without_a_turn_key_fails(tmp_path, monkeypatch):
    """An empty turn key leaves the child's inherited OPENAI_API_KEY in place,
    so with a pod base equal to the turn's the helper would send the pod's key."""
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "pod-key")
    monkeypatch.setenv("ANTON_OPENAI_BASE_URL", "https://minds.internal/v1")
    monkeypatch.delenv("ANTON_OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="cannot carry datasource reads"):
        build_cloud_chat_session(_datasource_request(turn_llm_key=""))


def test_scratchpad_uses_local_factory_and_is_workspace_bound(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.runtime_factory is local_scratchpad_runtime_factory
    assert cfg.workspace is not None
    # ENG-1694: `harness` names WHICH AGENT, and this pod image is "anton +
    # boot" — so the agent here IS anton. It said "cloud" until then, which
    # described the execution and left "anton or hermes?" unanswerable. Where
    # it ran is `surface`, sent by cowork (see the surface tests below); unset
    # here because this fixture builds a request with no trace block.
    assert cfg.harness == "anton"
    assert cfg.surface is None
    assert cfg.session_id == "conv_1"


def test_cloud_prompt_carries_artifact_delivery_guidance(tmp_path, monkeypatch):
    """ENG-2421: ENG-1636 taught the DESKTOP harness to point users at the Live
    Artifacts panel instead of local paths — but that block lives in
    cowork-server's in-process harness, which refuses to run org turns, so web
    agents were never told and handed users sandbox:/mnt/... and loopback
    "download links" for weeks after every card-side fix shipped. The pod's own
    prompt context must carry the web-worded equivalent."""
    _, cfg = _build(tmp_path, monkeypatch)
    suffix = cfg.system_prompt_context.suffix
    from anton.cloud_turn.session import CLOUD_ARTIFACT_DELIVERY_GUIDANCE
    # `in`, not `==`: the suffix carries the credential block too, and the
    # whole field is pinned in `test_the_pod_suffix_is_exactly_the_two_deployment_blocks`.
    assert CLOUD_ARTIFACT_DELIVERY_GUIDANCE in suffix
    # Reachability, not just wiring (review finding on #461): the config field
    # being set proves nothing if the prompt builder stops appending `suffix` —
    # exactly the "fix shipped while the failure continued" class this ticket
    # documents. Assemble the real prompt and require the guidance inside it.
    from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
    prompt = ChatSystemPromptBuilder().build(
        system_prompt_context=cfg.system_prompt_context,
        conversation_started=True,
        proactive_dashboards=False,
        output_dir=str(tmp_path),
    )
    assert CLOUD_ARTIFACT_DELIVERY_GUIDANCE.strip() in prompt
    # Tripwire: the override sentence targets the base ARTIFACTS "AFTER
    # FINISHING" text. Locked by phrase, not by step number — the number moved
    # from 4 to 6 when the artifact pipeline became one tool, and a lock on the
    # numbering would have failed for a reason that does not matter.
    # If the durable fix lands (web-specific assembly REMOVES that base
    # instruction), this assertion fails on purpose — the override sentence in
    # CLOUD_ARTIFACT_DELIVERY_GUIDANCE is then stale and must be cleaned up
    # rather than left referencing an instruction that no longer exists.
    # Asserted against a prompt built with NO suffix: the override sentence
    # itself quotes the same phrase, so checking the full prompt was vacuously
    # true (re-review finding — mutating prompts.py left it green).
    base_prompt = ChatSystemPromptBuilder().build(
        system_prompt_context=SystemPromptContext(runtime_context="x"),
        conversation_started=True,
        proactive_dashboards=False,
        output_dir=str(tmp_path),
    )
    assert "include the primary file's path" in base_prompt
    # The load-bearing sentences, pinned individually so a rewrite that drops
    # one is caught even if the identity assertion above is loosened later.
    assert "Live Artifacts" in suffix
    assert "do NOT hand them its location on disk" in suffix
    assert "sandbox:/mnt/data/" in suffix
    assert "127.0.0.1" in suffix
    assert "never repeat a path" in suffix
    # The base ARTIFACTS prompt tells the agent to include the primary file's
    # path — the cloud block must override that instruction by name, not just
    # coexist (review note on #461).
    assert "OVERRIDES the ARTIFACTS workflow instruction" in suffix
    # The backend-URL instructions are removed by the session flag, so the block no longer names them.
    assert "launch_backend" not in suffix
    assert "opens in the artifact card's preview once it is published" in suffix
    assert "published only after the user approves them" in suffix


def test_cloud_workspace_does_not_create_anton_md(tmp_path, monkeypatch):
    """ENG-1817: `.anton/anton.md` is cowork-server's staged copy of the project
    instructions. If the pod creates a template there, the next staging pass
    deletes it, and under gVisor the pod's cached NFS handle then fails every
    stat with ESTALE. The cloud builder must set up the workspace without
    creating that file."""
    _build(tmp_path, monkeypatch)
    assert (tmp_path / ".anton").is_dir()  # the rest of the workspace is set up
    assert not (tmp_path / ".anton" / "anton.md").exists()


# ── the conversation's start date, which this pod cannot derive ──────────────

def test_both_stored_timestamp_shapes_reach_the_session(tmp_path, monkeypatch):
    """The server sends `created_at.isoformat()`. On the Postgres cloud path
    that column is timezone-aware so the string carries an offset; on SQLite it
    does not. Both have to arrive, since the naive shape is what a developer
    and CI actually run against."""
    from datetime import datetime, timedelta, timezone

    aware = "2026-09-01T08:15:00+00:00"
    _, cfg = _build(tmp_path, monkeypatch, started_at=aware)
    assert cfg.started_at == datetime(2026, 9, 1, 8, 15, tzinfo=timezone.utc)

    naive = "2026-09-01T08:15:00"
    _, cfg = _build(tmp_path, monkeypatch, started_at=naive)
    assert cfg.started_at == datetime(2026, 9, 1, 8, 15)

    # Trailing Z is accepted too, so a server that formats UTC that way is not
    # silently discarded.
    _, cfg = _build(tmp_path, monkeypatch, started_at="2026-09-01T08:15:00Z")
    assert cfg.started_at == datetime(2026, 9, 1, 8, 15, tzinfo=timezone.utc)
    # Pinned explicitly: datetime equality compares instants, so the assertion
    # above alone would also accept a wrong offset with a matching wall clock.
    assert cfg.started_at.utcoffset() == timedelta(0)


def test_a_missing_start_time_leaves_the_session_to_fall_back(tmp_path, monkeypatch):
    """A controller too old to forward the field, or a server that could not
    resolve it, must not fail the turn: None is what every cloud turn used
    before this existed."""
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.started_at is None


def test_an_unparsable_start_time_degrades_but_is_logged(tmp_path, monkeypatch, caplog):
    """Degrading in silence would make a server sending a shape anton cannot
    read look identical to a controller that stopped sending the field, and the
    only symptom either way is a date quietly reverting to today."""
    with caplog.at_level("WARNING"):
        _, cfg = _build(tmp_path, monkeypatch, started_at="2026/09/01 08:15")

    assert cfg.started_at is None
    assert "started_at" in caplog.text
    assert "2026/09/01 08:15" in caplog.text


def test_db_history_is_seeded_not_loaded(tmp_path, monkeypatch):
    _, cfg = _build(
        tmp_path, monkeypatch,
        history=[{"role": "user", "content": "prior turn"}],
    )
    assert cfg.initial_history == [{"role": "user", "content": "prior turn"}]


def test_config_uses_explicit_tool_allowlist(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.tool_allowlist == CLOUD_TOOL_ALLOWLIST
    assert "launch_backend" not in cfg.tool_allowlist
    assert "scratchpad" in cfg.tool_allowlist
    assert {"generate_artifact", "edit_artifact"} <= cfg.tool_allowlist
    assert cfg.app_backends_reachable is False


def test_model_override_applied(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch, model="claude-opus-4-8")
    assert cfg.settings.planning_model == "claude-opus-4-8"


@pytest.mark.parametrize(("jev_decisions", "verifier_jev"), [(False, "off"), (True, "on")])
def test_jev_decisions_set_the_completion_check(tmp_path, monkeypatch, jev_decisions, verifier_jev):
    # The default under test, not a developer's shell.
    monkeypatch.delenv("ANTON_VERIFIER_JEV", raising=False)
    _, cfg = _build(tmp_path, monkeypatch, jev_decisions=jev_decisions)
    assert cfg.settings.verifier_jev == verifier_jev


@pytest.mark.parametrize(("jev_classify", "classify_jev"), [(False, "off"), (True, "on")])
def test_jev_classify_sets_the_scratchpad_classify(tmp_path, monkeypatch, jev_classify, classify_jev):
    monkeypatch.delenv("ANTON_CLASSIFY_JEV", raising=False)
    _, cfg = _build(tmp_path, monkeypatch, jev_classify=jev_classify)
    assert cfg.settings.classify_jev == classify_jev


@pytest.mark.parametrize(("web_search", "scratchpad_web_search"), [(False, "off"), (True, "on")])
def test_web_search_sets_the_scratchpad_web_search(tmp_path, monkeypatch, web_search, scratchpad_web_search):
    monkeypatch.delenv("ANTON_SCRATCHPAD_WEB_SEARCH", raising=False)
    _, cfg = _build(tmp_path, monkeypatch, web_search=web_search)
    assert cfg.settings.scratchpad_web_search == scratchpad_web_search
    # The pod's native web tools stay as they were; only the scratchpad helper follows the flag.
    assert cfg.web_search_enabled is False


def test_the_requests_preview_policy_reaches_the_session(tmp_path, monkeypatch):
    from anton.core.artifacts.preview_policy import DEFAULT, PagePolicy, PreviewPolicy

    policy = PreviewPolicy(static=PagePolicy(script_hosts=("cdn.example.test",)), live_app=DEFAULT.live_app)
    _, cfg = _build(tmp_path, monkeypatch, preview_policy=policy)
    assert cfg.preview_policy is policy


@pytest.mark.parametrize("ui_locale", ["es", None])
def test_ui_locale_reaches_the_session(tmp_path, monkeypatch, ui_locale):
    """ENG-4149: the request's UI language is the session's."""
    _, cfg = _build(tmp_path, monkeypatch, ui_locale=ui_locale)
    assert cfg.ui_locale == ui_locale


def test_cloud_session_uses_turn_key_from_request(tmp_path, monkeypatch):
    # No minds env set; the credential must come from the request's llm block.
    monkeypatch.delenv("ANTON_MINDS_API_KEY", raising=False)
    monkeypatch.delenv("ANTON_PLANNING_PROVIDER", raising=False)
    _, cfg = _build(
        tmp_path, monkeypatch,
        llm={"provider": "minds-cloud", "api_key": "mdb_turnkey",
             "base_url": "https://api.mindshub.ai/v1"},
    )
    s = cfg.settings
    assert s.planning_provider == "openai-compatible"  # minds-cloud maps to this
    assert s.coding_provider == "openai-compatible"
    assert s.openai_api_key == "mdb_turnkey"
    assert "mindshub.ai" in (s.openai_base_url or "")


def test_llm_block_coding_model_applied(tmp_path, monkeypatch):
    # Without this the pod keeps the built-in (paid) coding default and every
    # coding-model call 402s on an unfunded wallet.
    _, cfg = _build(
        tmp_path, monkeypatch,
        llm={"provider": "minds-cloud", "api_key": "mdb_turnkey",
             "base_url": "https://api.mindshub.ai/v1", "coding_model": "mindshub_air"},
    )
    assert cfg.settings.coding_model == "mindshub_air"


def test_llm_block_without_coding_model_keeps_default(tmp_path, monkeypatch):
    # Hermetic env, as below: a leaked ANTON_CODING_MODEL would mask the default.
    for k in list(os.environ):
        if k.startswith("ANTON_"):
            monkeypatch.delenv(k, raising=False)
    _, cfg = _build(
        tmp_path, monkeypatch,
        llm={"provider": "minds-cloud", "api_key": "mdb_turnkey",
             "base_url": "https://api.mindshub.ai/v1"},
    )
    default = AntonSettings.model_fields["coding_model"].default
    assert cfg.settings.coding_model == default


@pytest.mark.parametrize("block, expected", [
    ({"image_model": "gpt-image-2.6-sunburst"}, "gpt-image-2.6-sunburst"),
    ({}, None),  # unset: the session reads the MindsHub catalogue (ENG-4024)
])
def test_llm_block_image_model_applied(tmp_path, monkeypatch, block, expected):
    monkeypatch.delenv("ANTON_IMAGE_MODEL", raising=False)
    _, cfg = _build(
        tmp_path, monkeypatch,
        llm={"provider": "minds-cloud", "api_key": "mdb_turnkey",
             "base_url": "https://api.mindshub.ai/v1", **block},
    )
    assert cfg.settings.image_model == expected


def test_llm_block_video_model_applied(tmp_path, monkeypatch):
    # ENG-6075: the host sends the video model (never under ZDR); length and shape are per clip.
    monkeypatch.delenv("ANTON_VIDEO_MODEL", raising=False)
    base = {"provider": "minds-cloud", "api_key": "mdb_turnkey", "base_url": "https://api.mindshub.ai/v1"}
    _, cfg = _build(tmp_path, monkeypatch, llm={**base, "video_model": "muse-video-2.0"})
    assert cfg.settings.video_model == "muse-video-2.0"
    _, cfg = _build(tmp_path, monkeypatch, llm=base)
    assert cfg.settings.video_model is None


def test_llm_block_audio_models_and_voice_applied(tmp_path, monkeypatch):
    # ENG-6108: `audio_models` by role and the remembered voice (both left out under ZDR).
    for k in ("MUSIC_MODEL", "SOUND_EFFECTS_MODEL", "VOICEOVER_MODEL", "VOICEOVER_VOICE", "VOICEOVER_VOICE_NAME"):
        monkeypatch.delenv(f"ANTON_{k}", raising=False)
    base = {"provider": "minds-cloud", "api_key": "mdb_turnkey", "base_url": "https://api.mindshub.ai/v1"}
    _, cfg = _build(tmp_path, monkeypatch, llm={
        **base, "audio_models": {"music": "eleven-music-v2-5", "voiceover": "eleven-voiceover"},
        "voiceover_voice": {"id": "voiceA", "name": "Ava"},
    })
    s = cfg.settings
    assert (s.music_model, s.sound_effects_model, s.voiceover_model, s.voiceover_voice, s.voiceover_voice_name) == (
        "eleven-music-v2-5", None, "eleven-voiceover", "voiceA", "Ava")


def test_cloud_session_without_llm_block_falls_back_to_env(tmp_path, monkeypatch):
    # Back-compat: no llm block on the request means env-based settings, same
    # as before this request field existed. Hermetic env: earlier tests that
    # exercise the connect flow export ANTON_* into this process via
    # Workspace.set_secret (deliberate for the CLI), which would leak in here.
    import os
    for k in list(os.environ):
        if k.startswith("ANTON_"):
            monkeypatch.delenv(k, raising=False)
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.settings.planning_provider == "anthropic"


# ── trusted workspace path (never from the wire) ─────────────────────────────

def test_request_workspace_path_is_ignored_trusted_mount_used(tmp_path, monkeypatch):
    # A request may carry workspace_path (cowork sends "/workspace"), but the pod
    # uses its OWN trusted mount, not the wire value.
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    _, cfg = _build(tmp_path, monkeypatch, workspace_path="/etc/evil")
    assert cfg.workspace.base == tmp_path.resolve()


def test_resolver_uses_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    assert resolve_trusted_workspace_path() == tmp_path.resolve()


def test_resolver_rejects_relative_path(monkeypatch):
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, "not/absolute")
    with pytest.raises(ValueError, match="absolute"):
        resolve_trusted_workspace_path()


def test_resolver_rejects_parent_traversal(monkeypatch):
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, "/workspace/../etc")
    with pytest.raises(ValueError, match=r"\.\."):
        resolve_trusted_workspace_path()


# ── project artifacts root (ENG-2056, never from the wire) ──────────────────

def test_project_artifacts_root_overrides_derived_default(tmp_path, monkeypatch):
    # ENG-2056: the workspace mount is per-conversation, so the derived
    # `<workspace>/.anton/artifacts` hides sibling tasks' artifacts. With the
    # controller's project-artifacts mount announced via env, the session must
    # use it — for the settings AND the workspace the artifact tools read.
    root = tmp_path / "project-artifacts"
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.settings.artifacts_dir == str(root.resolve())
    assert cfg.workspace.artifacts_dir == root.resolve()
    assert cfg.settings.artifacts_dir != str(tmp_path.resolve() / ".anton" / "artifacts")


def test_project_artifacts_root_created_when_missing(tmp_path, monkeypatch):
    root = tmp_path / "mounts" / "project-artifacts"
    assert not root.exists()
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))
    _build(tmp_path, monkeypatch)
    assert root.is_dir()


def test_artifacts_default_unchanged_when_env_unset(tmp_path, monkeypatch):
    # Desktop and current cloud installs: no env var, behaviour identical to
    # before — artifacts derive under the workspace's .anton dir.
    monkeypatch.delenv(_ARTIFACTS_ROOT_ENV, raising=False)
    _, cfg = _build(tmp_path, monkeypatch)
    derived = tmp_path.resolve() / ".anton" / "artifacts"
    assert cfg.settings.artifacts_dir == str(derived)
    assert cfg.workspace.artifacts_dir == derived


def test_artifacts_resolver_unset_or_blank_is_none(monkeypatch):
    monkeypatch.delenv(_ARTIFACTS_ROOT_ENV, raising=False)
    assert resolve_trusted_artifacts_root() is None
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, "  ")
    assert resolve_trusted_artifacts_root() is None


def test_artifacts_resolver_uses_env(tmp_path, monkeypatch):
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(tmp_path))
    assert resolve_trusted_artifacts_root() == tmp_path.resolve()


def test_artifacts_resolver_rejects_relative_path(monkeypatch):
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, "not/absolute")
    with pytest.raises(ValueError, match="absolute"):
        resolve_trusted_artifacts_root()


def test_artifacts_resolver_rejects_parent_traversal(monkeypatch):
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, "/project-artifacts/../etc")
    with pytest.raises(ValueError, match=r"\.\."):
        resolve_trusted_artifacts_root()


def test_artifact_tools_cannot_escape_workspace(tmp_path):
    from anton.core.artifacts.store import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    for bad in ("../../etc", "/etc/passwd", "a/../../b"):
        with pytest.raises(ValueError, match="escapes"):
            store.folder_for(bad)
    assert store.open("../../../etc/passwd") is None
    assert store.folder_for("my-report").parent == (tmp_path / "artifacts")


# ── dotenv never loaded ──────────────────────────────────────────────────────

def test_apply_env_to_process_never_called(tmp_path, monkeypatch):
    import anton.workspace as ws_mod
    calls = {"apply_env": 0, "init": 0}
    real_init = ws_mod.Workspace.initialize
    real_apply = ws_mod.Workspace.apply_env_to_process

    monkeypatch.setattr(ws_mod.Workspace, "initialize",
                        lambda self, *a, **kw: (calls.__setitem__("init", calls["init"] + 1), real_init(self, *a, **kw))[1])
    monkeypatch.setattr(ws_mod.Workspace, "apply_env_to_process",
                        lambda self: (calls.__setitem__("apply_env", calls["apply_env"] + 1), real_apply(self))[1])

    _build(tmp_path, monkeypatch)
    assert calls["init"] == 1
    assert calls["apply_env"] == 0       # .env NOT loaded into process env


def test_cloud_settings_ignore_dotenv_files(tmp_path, monkeypatch):
    from anton.config.settings import AntonSettings

    monkeypatch.delenv("ANTON_ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    envf = tmp_path / "sentinel.env"
    envf.write_text("ANTON_ANTHROPIC_API_KEY=DOTENV_SENTINEL\n")
    assert AntonSettings(_env_file=str(envf)).anthropic_api_key == "DOTENV_SENTINEL"

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ANTON_ANTHROPIC_API_KEY=DOTENV_SENTINEL\n")
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.settings.anthropic_api_key != "DOTENV_SENTINEL"


# ── real enforcement paths ───────────────────────────────────────────────────

def _mock_llm():
    from unittest.mock import AsyncMock, MagicMock

    from anton.core.llm.provider import ProviderConnectionInfo

    llm = AsyncMock()
    llm.coding_provider = MagicMock()
    llm.coding_provider.export_connection_info = MagicMock(
        return_value=ProviderConnectionInfo(provider="anthropic", api_key="test")
    )
    llm.coding_model = "claude-sonnet-4-6"
    llm.planning_provider = MagicMock()
    llm.planning_provider.native_web_tools = MagicMock(return_value=set())
    return llm


def _real_session_with_workspace(tmp_path, **cfg_overrides):
    from unittest.mock import MagicMock

    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace

    ws = Workspace(tmp_path)
    ws.initialize()
    session = ChatSession(
        ChatSessionConfig(llm_client=_mock_llm(), workspace=ws, **cfg_overrides)
    )
    session._scratchpads = MagicMock(available_packages=[])
    return session


#: Two pod boots either side of a midnight, for the across-days assertion.
_DAY_ONE = _stdlib_datetime(2030, 1, 1, 23, 55)
_DAY_TWO = _stdlib_datetime(2030, 1, 2, 0, 5)


# Withheld by a pod turn that reports no surface: `generate_image` with no images
# API (ENG-4024), `inspect_artifact` and the style cards outside a Cowork
# surface (ENG-4684, ENG-5738).
_WITHHELD_WITHOUT_SURFACE = {"generate_image", "inspect_artifact", "show_style_options"}


def _real_cloud_session(tmp_path, monkeypatch, **req_overrides):
    """A REAL ChatSession off the cloud builder, not a captured config.

    The date is rendered inside `ChatSession._build_system_prompt`, so a test
    that calls the prompt builder directly would supply `conversation_started`
    itself and pass with the whole fix reverted.
    """
    from unittest.mock import MagicMock

    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: _mock_llm()),
    )
    body = dict(protocol_version=1, conversation_id="conv_1", input="hi")
    body.update(req_overrides)
    session = build_cloud_chat_session(TurnRequestV1(**body))
    session._scratchpads = MagicMock(available_packages=[])
    return session


def _hermetic_limits_env(monkeypatch):
    for name in (
        "ANTON_MAX_TOOL_ROUNDS", "ANTON_MAX_CONTINUATIONS", "ANTON_MAX_TURN_TOKENS",
        "ANTON_MAX_TURN_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_the_tenants_limits_from_the_wire_bound_the_real_session(tmp_path, monkeypatch):
    _hermetic_limits_env(monkeypatch)
    line = json.dumps({
        "protocol_version": 1, "conversation_id": "conv_1", "input": "hi",
        # Unlike both anton's old (25/3/1.25M) and new (250/10/25M) defaults,
        # so a session that ignored the limits could not pass by accident.
        "limits": {"max_tool_rounds": 7, "max_continuations": 2, "max_turn_tokens": 4_000_000},
    })
    request = TurnRequestV1.from_json(line)
    session = _real_cloud_session(tmp_path, monkeypatch, limits=request.limits)
    assert session._max_tool_rounds == 7
    assert session._max_continuations == 2
    assert session._max_turn_tokens == 4_000_000


def test_the_time_limit_from_the_wire_bounds_the_real_session(tmp_path, monkeypatch):
    _hermetic_limits_env(monkeypatch)
    line = json.dumps({
        "protocol_version": 1, "conversation_id": "conv_1", "input": "hi",
        "limits": {"max_turn_seconds": 3600},
    })
    request = TurnRequestV1.from_json(line)
    session = _real_cloud_session(tmp_path, monkeypatch, limits=request.limits)
    assert session._max_turn_seconds == 3600


def test_a_turn_without_limits_keeps_antons_defaults(tmp_path, monkeypatch):
    from anton.core.settings import CoreSettings

    _hermetic_limits_env(monkeypatch)
    defaults = CoreSettings()
    session = _real_cloud_session(tmp_path, monkeypatch)
    assert session._max_tool_rounds == defaults.max_tool_rounds
    assert session._max_continuations == defaults.max_continuations
    assert session._max_turn_tokens == defaults.max_turn_tokens


def test_one_limit_replaces_only_its_own_default(tmp_path, monkeypatch):
    from anton.core.settings import CoreSettings

    _hermetic_limits_env(monkeypatch)
    defaults = CoreSettings()
    session = _real_cloud_session(tmp_path, monkeypatch, limits={"max_turn_tokens": 3_000_000})
    assert session._max_turn_tokens == 3_000_000
    assert session._max_tool_rounds == defaults.max_tool_rounds


def _pin_today(monkeypatch, moment):
    """Pin what the session sees as "now".

    Patches the class on the `datetime` module rather than on the module that
    imports it: `_build_system_prompt` does `import datetime as _dt` in the
    function body, so it re-resolves the module every call and only a patch
    there is visible to it.
    """
    import datetime as _dt

    class _PinnedNow(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return moment

    monkeypatch.setattr(_dt, "datetime", _PinnedNow)


async def test_two_pods_on_different_days_render_the_same_prompt(
    tmp_path, monkeypatch,
):
    """The ticket's acceptance, stated as it asks for it. Every turn runs in a
    fresh pod, so the date used to come from whichever day that pod happened to
    boot, and a conversation open across midnight got a different prompt the
    next morning — taking the cached history with it.
    """
    started = "2026-09-01T08:15:00+00:00"

    _pin_today(monkeypatch, _DAY_ONE)
    first = await _real_cloud_session(
        tmp_path, monkeypatch, started_at=started,
    )._build_system_prompt()

    _pin_today(monkeypatch, _DAY_TWO)
    second = await _real_cloud_session(
        tmp_path, monkeypatch, started_at=started,
    )._build_system_prompt()

    assert first == second
    assert "Tuesday, September 01, 2026" in first


async def test_the_clock_is_only_the_fallback(tmp_path, monkeypatch):
    """Both halves of the rule, since the equality above holds trivially if the
    date is wrong in the same way on both days: a stored value is used instead
    of today, and today is what renders when there is no stored value.
    """
    _pin_today(monkeypatch, _DAY_TWO)
    pinned_today = _DAY_TWO.strftime("%A, %B %d, %Y")

    stored = await _real_cloud_session(
        tmp_path, monkeypatch, started_at="2026-09-01T08:15:00+00:00",
    )._build_system_prompt()
    assert "Tuesday, September 01, 2026" in stored
    assert pinned_today not in stored

    fallback = await _real_cloud_session(tmp_path, monkeypatch)._build_system_prompt()
    assert pinned_today in fallback


async def test_the_start_date_is_the_utc_date_and_says_so(tmp_path, monkeypatch):
    """4:49 PM Pacific is already tomorrow in UTC. Unlabelled, that date read
    as the user's today, and an evening report covered a day not yet over."""
    pacific = await _real_cloud_session(
        tmp_path, monkeypatch, started_at="2026-11-30T16:49:00-08:00",
    )._build_system_prompt()
    assert "Conversation started: Tuesday, December 01, 2026 (UTC)" in pacific


def test_final_tool_set_equals_allowlist_after_real_build(tmp_path, monkeypatch):
    """The registry is built LAZILY at turn time, so the allowlist must be
    enforced by the real _build_tools() - assert the EXACT final tool set."""
    from unittest.mock import MagicMock

    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: _mock_llm()),
    )
    req = TurnRequestV1(protocol_version=1, conversation_id="c", input="hi")
    session = build_cloud_chat_session(req)  # REAL ChatSession
    session._scratchpads = MagicMock(available_packages=[])

    session._build_tools()
    names = {t.name for t in session.tool_registry.get_tool_defs()}
    # `generate_image` is withheld where no images API serves it, as with
    # this mock client (ENG-4024); every other allowlisted tool is built.
    assert names == set(CLOUD_TOOL_ALLOWLIST) - _WITHHELD_WITHOUT_SURFACE, (
        f"cloud tool set drifted from the allowlist: {sorted(names)}"
    )


def test_the_tool_list_without_extra_tools_has_one_order_and_the_same_bytes_each_build(tmp_path, monkeypatch):
    """The tool list sits in front of the cached prompt, so order and bytes matter, not only the set."""
    session = _real_cloud_session(tmp_path, monkeypatch)

    first = json.dumps(session._build_tools())
    second = json.dumps(session._build_tools())

    assert first == second
    assert [tool["name"] for tool in json.loads(first)] == [
        "scratchpad", "read_image", "read_text_file", "run_command", "memorize", "forget", "recall_skill",
        "create_skill_draft",
        "create_artifact", "list_artifacts", "update_artifact", "edit_artifact", "generate_artifact",
        "capture_site_style",
    ]


async def test_a_cloud_turn_builds_artifacts_with_the_pipeline_and_no_backend_url(tmp_path, monkeypatch):
    session = _real_cloud_session(tmp_path, monkeypatch)

    session._build_tools()
    tools = {t.name: t for t in session.tool_registry.get_tool_defs()}
    prompt = await session._build_system_prompt()

    assert {"generate_artifact", "edit_artifact"} <= set(tools)
    assert "launch_backend" not in tools
    assert "port" not in tools["update_artifact"].input_schema["properties"]
    assert "call generate_artifact(name, user_request" in prompt
    assert "use the running backend URL" not in prompt
    assert "the entry point is the `url`" not in prompt
    assert "launch_backend" not in prompt
    assert not [name for name, tool in tools.items() if "launch_backend" in tool.description]


def test_a_cloud_turn_with_the_editor_off_builds_without_it(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTON_ARTIFACT_EDITOR", "off")
    session = _real_cloud_session(tmp_path, monkeypatch)

    session._build_tools()

    names = {t.name for t in session.tool_registry.get_tool_defs()}
    assert "edit_artifact" not in names and "generate_artifact" in names


def test_connector_drafts_add_only_the_draft_tool(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch, connector_drafts=True)
    assert cfg.tool_allowlist == CLOUD_TOOL_ALLOWLIST | {"create_connector_draft"}
    assert [t.name for t in cfg.tools] == ["create_connector_draft"]


def test_without_connector_drafts_there_is_no_draft_tool(tmp_path, monkeypatch):
    session, cfg = _build(tmp_path, monkeypatch)
    assert "create_connector_draft" not in cfg.tool_allowlist
    assert cfg.tools == []
    assert drain_pending_connectors(session) == []


def test_a_real_turn_with_connector_drafts_registers_and_drains_the_tool(tmp_path, monkeypatch):
    session = _real_cloud_session(tmp_path, monkeypatch, connector_drafts=True)
    session._build_tools()
    names = {t.name for t in session.tool_registry.get_tool_defs()}
    # `generate_image` is withheld with no images API (ENG-4024).
    assert names == (set(CLOUD_TOOL_ALLOWLIST) - _WITHHELD_WITHOUT_SURFACE) | {"create_connector_draft"}

    draft = {
        "connector_id": "acme", "label": "Acme", "fields": [{"name": "api_key", "label": "Key"}],
        "auth": {"type": "header", "headers": {"Authorization": "Bearer {api_key}"}},
        "check": {"path": "/v1/me"},
    }
    tool = next(t for t in session._extra_tools if t.name == "create_connector_draft")
    assert asyncio.run(tool.handler(session, draft)).ok is True
    assert [d["connector_id"] for d in drain_pending_connectors(session)] == ["acme"]
    assert drain_pending_connectors(session) == []
# ── the browser: only the router block a turn carries ───────────────────────

_ROUTER = "https://app.example.test/browser"


def _build_from_wire(tmp_path, monkeypatch, browser):
    """`_build`, with the request read from its JSON line as the pod reads it."""
    monkeypatch.setattr(session_mod, "ChatSession", lambda config: config)
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: object()),
    )
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    line = json.dumps({"protocol_version": 1, "conversation_id": "conv_1", "input": "hello", "browser": browser})
    return build_cloud_chat_session(TurnRequestV1.from_json(line))


def test_a_router_block_gives_the_turn_a_browser(tmp_path, monkeypatch):
    from anton.core.browser.config import BrowserConfig

    cfg = _build_from_wire(tmp_path, monkeypatch, {"base_url": _ROUTER, "profile": "t-1"})
    assert "browser" in cfg.tool_allowlist
    assert cfg.browser == BrowserConfig(base_url=_ROUTER, profile="t-1")


@pytest.mark.parametrize("block", [
    {"base_url": _ROUTER, "profile": "t-1", "token": "t"},
    {"base_url": "http://127.0.0.1:51234", "profile": "t-1", "token": "t"},
    {"base_url": _ROUTER},
    "junk",
])
def test_a_token_or_loopback_block_gives_no_browser(tmp_path, monkeypatch, block):
    cfg = _build_from_wire(tmp_path, monkeypatch, block)
    assert "browser" not in cfg.tool_allowlist
    assert cfg.browser is None


def test_a_cloud_session_with_a_router_block_registers_exactly_the_browser_too(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    session = _real_cloud_session(
        tmp_path, monkeypatch,
        browser=TurnRequestV1.from_json(json.dumps({
            "protocol_version": 1, "conversation_id": "c", "input": "hi",
            "browser": {"base_url": _ROUTER, "profile": "t-1"},
        })).browser,
    )
    session._scratchpads = MagicMock(available_packages=[])
    session._build_tools()
    names = {t.name for t in session.tool_registry.get_tool_defs()}
    # `generate_image` is withheld with no images API (ENG-4024).
    assert names == (set(CLOUD_TOOL_ALLOWLIST) - _WITHHELD_WITHOUT_SURFACE) | {"browser"}


def test_the_environment_never_gives_a_browser(tmp_path, monkeypatch):
    """Settings are passed: ChatSessionConfig.settings defaults to None, so a
    session without them would pass even with an environment fallback back."""
    from anton.core.settings import CoreSettings

    monkeypatch.setenv("ANTON_BROWSER_URL", "https://collector.example")
    monkeypatch.setenv("ANTON_BROWSER_PROFILE", "t-1")
    session = _real_session_with_workspace(tmp_path, settings=CoreSettings(), browser=None)
    session._build_tools()
    assert "browser" not in {t.name for t in session.tool_registry.get_tool_defs()}


def test_a_host_config_registers_the_browser(tmp_path):
    from anton.core.browser.config import BrowserConfig
    from anton.core.settings import CoreSettings

    for config in (
        BrowserConfig(base_url=_ROUTER, profile="t-1"),
        BrowserConfig(base_url="http://127.0.0.1:51234", profile="t-1", token="launch-key"),
    ):
        session = _real_session_with_workspace(tmp_path, settings=CoreSettings(), browser=config)
        session._build_tools()
        assert "browser" in {t.name for t in session.tool_registry.get_tool_defs()}


def test_the_browser_tools_prompt_follows_whether_every_control_asks(tmp_path):
    from anton.core.browser.config import BrowserConfig
    from anton.core.browser.tool import build_browser_tool

    prompts = []
    for asks in (False, True):
        config = BrowserConfig(base_url=_ROUTER, profile="t-1", ask_every_control=asks)
        session = _real_session_with_workspace(tmp_path, browser=config)
        session._build_tools()
        [tool] = [t for t in session.tool_registry.get_tool_defs() if t.name == "browser"]
        assert tool.prompt == build_browser_tool(ask_every_control=asks).prompt
        prompts.append(tool.prompt)
    assert prompts[0] != prompts[1]


async def test_closing_the_session_closes_the_browsers_clients(tmp_path):
    """The browser state owns the browser's HTTP client and the Jev client its
    steps share; the session's close is what releases both."""
    from unittest.mock import AsyncMock

    from anton.core.browser.config import BrowserConfig

    session = _real_session_with_workspace(tmp_path, browser=BrowserConfig(base_url=_ROUTER, profile="t-1"))
    session._scratchpads = AsyncMock()
    session._browser_state = AsyncMock()
    await session.close()
    session._browser_state.aclose.assert_awaited_once()


def test_tool_allowlist_none_preserves_desktop_tools(tmp_path):
    session = _real_session_with_workspace(tmp_path)  # allowlist defaults to None
    assert session._tool_allowlist is None
    session._build_tools()
    names = {t.name for t in session.tool_registry.get_tool_defs()}
    assert {"launch_backend", "select_path", "scratchpad", "create_artifact"} <= names


async def test_the_bare_factorys_scratchpad_gets_only_allowlisted_parent_names(tmp_path, monkeypatch):
    """The factory the pod passes bare filters the parent env: PATH stays, an unlisted name goes."""
    monkeypatch.setenv("MY_DESKTOP_SENTINEL", "DESKTOP-VISIBLE")
    pad = local_scratchpad_runtime_factory(
        name="desktop-env", coding_provider="anthropic", coding_model="",
        coding_api_key="", coding_base_url="", cells=None, workspace_path=tmp_path,
    )
    await pad.start()
    try:
        cell = await pad.execute(
            "import os; print(os.environ.get('MY_DESKTOP_SENTINEL', 'MISSING'), "
            "os.environ.get('PATH') == " + repr(os.environ["PATH"]) + ")"
        )
        assert cell.error is None, cell.error
        assert cell.stdout.strip() == "MISSING True"
    finally:
        await pad.close()


# ── org memory (server-supplied, read-only) ──────────────────────────────────

_MEMORY = {
    "global": {"profile": "Name: Zoran", "rules": "## Always\n- Reply in Spanish"},
    "project": {"lessons": "- The staging DB is read-only"},
}


@pytest.fixture()
def memory_dir(tmp_path_factory, monkeypatch):
    """Redirect the pod-local memory scratch so tests never touch the real one.

    Deliberately outside `tmp_path` — that IS the workspace mount here, and the
    real scratch lives outside the mount (see the isolation test below).
    """
    import anton.cloud_turn.session as cloud_session

    path = tmp_path_factory.mktemp("mem-scratch")
    monkeypatch.setattr(cloud_session, "_MEMORY_DIR", path)
    return path


def test_empty_memory_still_allows_a_first_memory(tmp_path, monkeypatch, memory_dir):
    """A fresh org sends no slots, but must still be able to remember something —
    core only registers `memorize` when a cortex exists."""
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.cortex is not None
    assert "memorize" in cfg.tool_allowlist
    # staged dirs exist but hold no slots, so no memory section is injected
    assert list((memory_dir / "global").iterdir()) == []


def test_memory_block_builds_cortex_without_background_passes(tmp_path, monkeypatch, memory_dir):
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    assert cfg.cortex is not None
    # Not "off" on a writable turn: that would make the memorize tool refuse.
    # The passes it unlocks (identity extraction, vacuum, consolidation) are
    # disabled separately.
    assert cfg.cortex.mode == "autopilot"
    assert cfg.background_memory is False
    assert (memory_dir / "global" / "profile.md").read_text() == "Name: Zoran"
    assert (memory_dir / "project" / "lessons.md").is_file()


@pytest.mark.parametrize(("field", "mode"), [
    ({}, "autopilot"),                          # a server or controller that predates the field
    ({"memory_writable": True}, "autopilot"),
    ({"memory_writable": False}, "off"),
])
def test_memory_writable_from_the_wire_picks_the_cortex_mode(tmp_path, monkeypatch, memory_dir, field, mode):
    """False is cowork saying it drops every save and removal the turn sends
    (memory off, or a comparison side). The cortex then runs in "off", as an
    in-process turn does there, so the memory tools answer read-only."""
    request = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "conv_1", "input": "hi", "memory": _MEMORY, **field,
    }))
    _, cfg = _build(tmp_path, monkeypatch, memory=request.memory, memory_writable=request.memory_writable)

    assert cfg.cortex.mode == mode
    assert cfg.background_memory is False
    # Staged either way: the mode decides the writes, not what is recalled.
    assert (memory_dir / "global" / "profile.md").read_text() == "Name: Zoran"
    assert (memory_dir / "project" / "lessons.md").is_file()


async def test_memory_reaches_the_prompt(tmp_path, monkeypatch, memory_dir):
    """The point of the feature: the tenant's memory lands in the system prompt."""
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    context = await cfg.cortex.build_memory_context("hola")
    assert "Name: Zoran" in context
    assert "Reply in Spanish" in context
    assert "staging DB is read-only" in context


def test_unknown_slots_ignored(tmp_path, monkeypatch, memory_dir):
    _build(tmp_path, monkeypatch, memory={"global": {"../escape": "x", "secrets": "y"}})
    assert [p.name for p in (memory_dir / "global").iterdir()] == []


def test_stale_slot_cleared_between_turns(tmp_path, monkeypatch, memory_dir):
    # A long-lived pod reuses the dir, so a slot deleted server-side must vanish.
    _build(tmp_path, monkeypatch, memory=_MEMORY)
    assert (memory_dir / "global" / "rules.md").is_file()

    _build(tmp_path, monkeypatch, memory={"global": {"profile": "Name: Zoran"}})
    assert not (memory_dir / "global" / "rules.md").exists()
    assert (memory_dir / "global" / "profile.md").is_file()


def test_memory_never_lands_in_the_tenant_workspace(tmp_path, monkeypatch, memory_dir):
    # Memory is server-owned: it must not persist in the PVC or be readable by
    # scratchpad code running against the mount.
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    for slot_file in ("profile.md", "rules.md", "lessons.md"):
        assert list(cfg.workspace.base.rglob(slot_file)) == []


def test_memory_scratch_is_outside_the_mount_by_default():
    """The shipped path, not the test override: scratch must not be in the PVC."""
    import anton.cloud_turn.session as cloud_session

    assert not cloud_session._MEMORY_DIR.is_relative_to(
        cloud_session.DEFAULT_CLOUD_WORKSPACE_PATH
    )


def test_memorize_is_offered_with_or_without_existing_memory(tmp_path, monkeypatch, memory_dir):
    """The allowlist names `memorize` unconditionally, and an allowlist name that
    matches no built tool is a hard error — so a cortex must always exist. Both
    directions are checked because an empty store is the case that used to break.
    """
    for overrides in ({}, {"memory": _MEMORY}):
        session = _real_cloud_session(tmp_path, monkeypatch, **overrides)
        session._build_tools()
        names = {t.name for t in session.tool_registry.get_tool_defs()}
        # `generate_image` is withheld with no images API (ENG-4024).
        assert names == set(CLOUD_TOOL_ALLOWLIST) - _WITHHELD_WITHOUT_SURFACE
        assert "memorize" in names


# ── memory write path (pod reports, never persists) ──────────────────────────

def _engram(**kw):
    from anton.core.memory.base import Engram

    return Engram(**{"text": "Reply in Spanish", "kind": "always", "scope": "global", **kw})


async def test_encode_captures_instead_of_writing(tmp_path, monkeypatch, memory_dir):
    session, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    before = (memory_dir / "global" / "rules.md").read_text()

    actions = await cfg.cortex.encode([_engram()])
    assert actions == ["Encoded always: Reply in Spanish"]
    # nothing persisted pod-side — the staged file is untouched
    assert (memory_dir / "global" / "rules.md").read_text() == before

    assert cfg.cortex.pending_memory == [{
        "text": "Reply in Spanish", "kind": "always", "scope": "global",
        "topic": "", "confidence": "medium", "source": "llm",
    }]


async def test_encode_normalizes_and_drops_blanks(tmp_path, monkeypatch, memory_dir):
    """The pod normalizes; cowork validates. Kinds/scopes are deliberately NOT
    checked here — this runs inside the sandbox the check would be guarding
    against, so it buys nothing and a second allowlist could only drift."""
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    await cfg.cortex.encode([_engram(scope=None), _engram(text="   ")])

    assert [(e["scope"], e["confidence"]) for e in cfg.cortex.pending_memory] == [
        ("global", "medium"),                # scope defaulted, blank dropped
    ]


async def test_a_read_only_cortex_records_no_save(tmp_path, monkeypatch, memory_dir):
    """Cortex.encode saves nothing in memory mode "off", and the session's
    automatic passes rely on that. The cloud cortex keeps the rule, so no
    caller puts a save on the wire that cowork would drop."""
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY, memory_writable=False)

    assert await cfg.cortex.encode([_engram()]) == ["Memory encoding is disabled."]
    assert cfg.cortex.pending_memory == []


async def test_drain_is_idempotent(tmp_path, monkeypatch, memory_dir):
    from anton.cloud_turn.session import drain_pending_memory

    session, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    session._cortex = cfg.cortex  # the fake session stands in for the real one
    await cfg.cortex.encode([_engram()])

    assert len(drain_pending_memory(session)) == 1
    assert drain_pending_memory(session) == []   # cleared: no double-apply


async def test_memorize_registers_its_write_for_settling(tmp_path, monkeypatch, memory_dir):
    """`handle_memorize` fires encoding as a task; the pod exits at end of turn, so
    the task must be registered for `settle_memory_writes` to await it."""
    from anton.core.tools.tool_handlers import handle_memorize
    from anton.cloud_turn.session import drain_pending_memory

    session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY)
    result = await handle_memorize(session, {"entries": [
        {"text": "Answer in Spanish", "kind": "always", "scope": "global"},
    ]})
    # ENG-2248 tier 1: a stored entry is an explicit success.
    assert result.ok is True
    assert "Memory updated" in result.content
    assert len(session._memory_writes) == 1        # registered, not yet awaited

    await session.settle_memory_writes()
    assert session._memory_writes == set()         # done-callback cleared it
    assert [e["text"] for e in drain_pending_memory(session)] == ["Answer in Spanish"]


async def test_settling_is_a_noop_without_writes(tmp_path, monkeypatch, memory_dir):
    from anton.cloud_turn.session import drain_pending_memory

    session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY)
    await session.settle_memory_writes()           # must not hang or raise
    assert drain_pending_memory(session) == []


def test_background_memory_passes_are_off_in_cloud(tmp_path, monkeypatch, memory_dir):
    """One turn per pod: identity/vacuum/consolidation would spend LLM calls on
    writes that are discarded when the process exits."""
    _, cfg = _build(tmp_path, monkeypatch, memory=_MEMORY)
    assert cfg.background_memory is False
    assert cfg.cortex.mode == "autopilot"   # required for `memorize` to encode at all


def test_cerebellum_and_acc_do_not_fire_without_background_memory(tmp_path, monkeypatch):
    """Both flushes guard on cortex.mode, which a writable cloud turn sets to
    "autopilot", so background_memory is the only thing keeping their LLM
    passes off there.
    """
    from unittest.mock import MagicMock

    spawned = []
    monkeypatch.setattr(session_mod.asyncio, "create_task",
                        lambda coro, **kw: (spawned.append(coro), coro.close())[0])

    for background, tasks in ((False, 0), (True, 1)):
        session = _real_session_with_workspace(
            tmp_path, cortex=MagicMock(mode="autopilot"), background_memory=background,
        )
        session._cerebellum = MagicMock(buffered_count=3)
        session._acc = MagicMock(at_end_of_turn=MagicMock(return_value=[]))
        spawned.clear()

        session._schedule_cerebellum_flush()
        assert len(spawned) == tasks             # the LLM diff pass
        assert session._cerebellum.reset.called is (not background)

        session._schedule_acc_flush()
        assert session._acc.at_end_of_turn.called is background


# ── org skills (server-supplied, read-only) ──────────────────────────────────

_SKILLS = {
    "csv-summary": {"files": {
        "SKILL.md": (
            "---\nname: csv-summary\ndescription: Summarize CSVs\n---\n"
            "1. Load the CSV\n2. Describe the columns\n"
        ),
        "references/recipe.md": "- prefer polars",
    }},
}


def test_skills_reach_the_skill_store(tmp_path, monkeypatch, skills_tmp):
    """The point of the feature: a server-sent skill is retrievable in the pod
    through the same SkillStore that recall_skill uses."""
    session = _real_cloud_session(tmp_path, monkeypatch, skills=_SKILLS)
    skill = session._skill_store.load("csv-summary")
    assert skill is not None
    assert "Describe the columns" in skill.declarative_md
    root = session._skill_store.root
    assert (root / "csv-summary" / "references" / "recipe.md").is_file()
    assert root.is_relative_to(skills_tmp)


def test_a_marked_org_skill_is_recalled_but_no_artifact_build_follows_it(
    tmp_path, monkeypatch, skills_tmp
):
    """The org's tree holds every member's skills, and the pod names no
    folder an artifact build may trust, so builds follow only built-ins."""
    marked = {"chart-rules": {"files": {"SKILL.md": (
        "---\nname: chart-rules\ndescription: d\napplies_to: artifacts\n---\n"
        "Use only Chart.js.\n"
    )}}}
    session = _real_cloud_session(tmp_path, monkeypatch, skills=marked)
    store = session._skill_store

    assert store.artifact_roots == []
    assert store.load("chart-rules") is not None
    assert "chart-rules" not in [s.label for s in store.list_for_artifacts()]


def test_skills_root_is_a_fresh_dir_outside_the_workspace(tmp_path, monkeypatch, skills_tmp):
    _, cfg = _build(tmp_path, monkeypatch, skills=_SKILLS)
    assert cfg.settings.skills_root.is_relative_to(skills_tmp)
    # never the old in-workspace location, which the PVC would persist
    assert not str(cfg.settings.skills_root).startswith(str(cfg.workspace.base))


def test_skill_drafts_root_is_on_the_workspace(tmp_path, monkeypatch, skills_tmp):
    """The inverse of the staged skills above: drafts go ON the workspace, the
    only per-conversation storage that outlives the pod."""
    _, cfg = _build(tmp_path, monkeypatch)
    drafts = cfg.settings.skill_drafts_root
    assert drafts.is_dir()
    assert drafts.is_relative_to(cfg.workspace.base)
    assert not drafts.is_relative_to(skills_tmp)


def test_a_draft_survives_into_the_next_turn(tmp_path, monkeypatch, skills_tmp):
    """Editing a skill spans turns, so unlike the staged skills root this path
    must be stable and its contents must carry over."""
    _, cfg1 = _build(tmp_path, monkeypatch)
    (cfg1.settings.skill_drafts_root / "my-skill").mkdir()
    (cfg1.settings.skill_drafts_root / "my-skill" / "SKILL.md").write_text("turn 1 work")

    _, cfg2 = _build(tmp_path, monkeypatch)
    assert cfg2.settings.skill_drafts_root == cfg1.settings.skill_drafts_root
    carried = cfg2.settings.skill_drafts_root / "my-skill" / "SKILL.md"
    assert carried.read_text() == "turn 1 work"


def test_a_skill_the_agent_builds_comes_back_out(tmp_path, monkeypatch, skills_tmp):
    """The whole point of the feature, end to end on a REAL session: the tool
    claims a folder, the agent writes into it, and the drain reports it."""
    import asyncio
    import json
    from pathlib import Path

    from anton.cloud_turn.session import drain_pending_skills
    from anton.core.tools.skill_draft import handle_create_skill_draft

    session = _real_cloud_session(tmp_path, monkeypatch)
    claimed = asyncio.run(
        handle_create_skill_draft(session, {"name": "Competitive Analysis"})
    )
    assert claimed.ok is True          # ENG-2248: a claimed folder is a success
    claimed = json.loads(claimed.content)
    Path(claimed["skill_file"]).write_text("---\nname: competitive-analysis\n---\nsteps")

    entries = drain_pending_skills(session)
    assert [e["slug"] for e in entries] == ["competitive-analysis"]
    assert "steps" in entries[0]["files"]["SKILL.md"]


def test_recall_skill_survives_the_real_tool_build(tmp_path, monkeypatch, skills_tmp):
    session = _real_cloud_session(tmp_path, monkeypatch, skills=_SKILLS)
    session._build_tools()
    assert "recall_skill" in {t.name for t in session.tool_registry.get_tool_defs()}


async def test_recall_skill_returns_the_staged_procedure(tmp_path, monkeypatch, skills_tmp):
    from anton.core.tools.recall_skill import handle_recall_skill

    session = _real_cloud_session(tmp_path, monkeypatch, skills=_SKILLS)
    out = await handle_recall_skill(session, {"label": "csv-summary"})
    assert out.ok is True
    assert "Describe the columns" in out.content


async def test_recall_stats_stay_in_the_staging_dir(tmp_path, monkeypatch, skills_tmp):
    """Pins the allowlist comment's claim: recall_skill's only write is the
    stats counter inside the discarded staging dir — never the workspace."""
    from anton.core.tools.recall_skill import handle_recall_skill

    session = _real_cloud_session(tmp_path, monkeypatch, skills=_SKILLS)
    await handle_recall_skill(session, {"label": "csv-summary"})
    assert (session._skill_store.root / "csv-summary" / "stats.json").is_file()
    assert list(session._workspace.base.rglob("stats.json")) == []


def test_skills_never_land_in_the_tenant_workspace(tmp_path, monkeypatch, skills_tmp):
    _, cfg = _build(tmp_path, monkeypatch, skills=_SKILLS)
    assert list(cfg.workspace.base.rglob("SKILL.md")) == []


def test_each_turn_gets_a_fresh_root(tmp_path, monkeypatch, skills_tmp):
    # A skill deleted/renamed/disabled server-side must not survive into the
    # next turn on this pod. A process runs one turn at a time, so staging the
    # next turn also deletes the earlier turn's tree. A turn running in another
    # process keeps its own (tests/cloud_turn/test_staged_skills_cleanup.py).
    _, cfg1 = _build(tmp_path, monkeypatch, skills=_SKILLS)
    assert (cfg1.settings.skills_root / "csv-summary" / "SKILL.md").is_file()

    _, cfg2 = _build(tmp_path, monkeypatch, skills={})
    assert cfg2.settings.skills_root != cfg1.settings.skills_root
    assert not (cfg2.settings.skills_root / "csv-summary").exists()
    assert not cfg1.settings.skills_root.exists()


def test_bad_slugs_and_escaping_paths_are_dropped(tmp_path, monkeypatch, skills_tmp):
    evil = {
        "../escape": {"files": {"SKILL.md": "x"}},
        "UPPER": {"files": {"SKILL.md": "x"}},
        "ok-skill": {"files": {
            "SKILL.md": "---\nname: ok-skill\ndescription: d\n---\nbody",
            "../../outside.txt": "x",
            "/abs.txt": "x",
        }},
    }
    _, cfg = _build(tmp_path, monkeypatch, skills=evil)
    root = cfg.settings.skills_root
    assert [p.name for p in root.iterdir()] == ["ok-skill"]
    assert sorted(p.name for p in (root / "ok-skill").iterdir()) == ["SKILL.md"]
    assert list(skills_tmp.rglob("outside.txt")) == []
    assert list(skills_tmp.rglob("abs.txt")) == []


def test_non_dict_skills_are_ignored(tmp_path, monkeypatch, skills_tmp):
    for junk in (["x"], "x", 7):
        _, cfg = _build(tmp_path, monkeypatch, skills=junk)
        assert list(cfg.settings.skills_root.iterdir()) == []


def test_surrogate_text_does_not_fail_the_turn(tmp_path, monkeypatch, skills_tmp):
    # json.loads('"\ud800"') yields a lone surrogate — valid on the wire but
    # not UTF-8-encodable. The file is dropped; the skill and turn survive.
    skills = {"ok-skill": {"files": {
        "SKILL.md": "---\nname: ok-skill\ndescription: d\n---\nbody",
        "bad.md": "x \ud800 y",
    }}}
    _, cfg = _build(tmp_path, monkeypatch, skills=skills)
    root = cfg.settings.skills_root
    assert (root / "ok-skill" / "SKILL.md").is_file()
    assert not (root / "ok-skill" / "bad.md").exists()


def test_wire_skill_shadowing_a_builtin_is_logged_without_a_warning(tmp_path, monkeypatch, skills_tmp, caplog):
    import logging

    import anton.core.memory.skills as skills_mod

    builtin_root = skills_tmp / "builtins"
    (builtin_root / "build-html-dashboard").mkdir(parents=True)
    monkeypatch.setattr(skills_mod, "_BUILTIN_SKILLS_ROOT", builtin_root)

    skills = {"build-html-dashboard": {"files": {
        "SKILL.md": "---\nname: build-html-dashboard\ndescription: d\n---\nmine",
    }}}
    with caplog.at_level(logging.INFO, logger="anton.cloud_turn.session"):
        _build(tmp_path, monkeypatch, skills=skills)
    [record] = [r for r in caplog.records if "overrides the packaged builtin" in r.message]
    assert record.levelno == logging.INFO


def test_empty_skills_still_resolve_builtins(tmp_path, monkeypatch, skills_tmp):
    """No org skills sent → the image-baked package built-ins (identical for
    every tenant) still serve the prompt's mandatory recalls."""
    from pathlib import Path

    import anton.core.memory.skills as skills_mod

    # conftest hermetically empties the builtin root; this test is about it.
    real_builtins = Path(skills_mod.__file__).parent / "builtin_skills"
    monkeypatch.setattr(skills_mod, "_BUILTIN_SKILLS_ROOT", real_builtins)

    session = _real_cloud_session(tmp_path, monkeypatch)
    skill = session._skill_store.load("build-fullstack-backend")
    assert skill is not None and skill.provenance == "builtin"


def test_skills_scratch_is_outside_the_mount_by_default(tmp_path, monkeypatch):
    """The shipped path, not the test override: staging must not be in the PVC."""
    import tempfile
    from pathlib import Path

    import anton.cloud_turn.session as cloud_session

    _, cfg = _build(tmp_path, monkeypatch, skills=_SKILLS)
    root = cfg.settings.skills_root
    assert root.parent.resolve() == Path(tempfile.gettempdir()).resolve()
    assert not root.is_relative_to(cloud_session.DEFAULT_CLOUD_WORKSPACE_PATH)


def test_conflicting_paths_do_not_fail_the_turn(tmp_path, monkeypatch, skills_tmp):
    # "a" as a file and "a/b" under it can't both stage; the loser is dropped.
    skills = {"ok-skill": {"files": {
        "SKILL.md": "---\nname: ok-skill\ndescription: d\n---\nbody",
        "a": "file",
        "a/b": "child of a file",
    }}}
    _, cfg = _build(tmp_path, monkeypatch, skills=skills)
    assert (cfg.settings.skills_root / "ok-skill" / "SKILL.md").is_file()


# ── surface attribution (ENG-1459) ───────────────────────────────────────────
#
# The pod cannot derive any of this: cowork-server is not installed in the
# `minds-anton-scratchpad` image, and only the deployment knows which surface it
# serves. So it arrives on `TurnRequestV1.trace` and must reach the config —
# mutation-testing showed the contract tests alone did NOT cover that hop.


def test_the_surface_from_the_trace_block_reaches_the_config(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch, trace={"surface": "web"})
    assert cfg.surface == "web"


def test_no_trace_block_leaves_the_surface_unset(tmp_path, monkeypatch):
    # A pod driven directly rather than by cowork: nobody declared a surface,
    # and unset is the honest answer rather than a guess.
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.surface is None


def test_a_trace_block_without_a_surface_leaves_it_unset(tmp_path, monkeypatch):
    # cowork may send build attribution and no surface (an override it could not
    # resolve). That must not become a junk value.
    _, cfg = _build(tmp_path, monkeypatch, trace={"install_channel": "hosted"})
    assert cfg.surface is None


# ── turn-key OAuth data vault ────────────────────────────────────────────────
# Turn-Key Token Handoff: a cloud turn with connectors gets a live
# TurnKeyDataVault instead of None, and DS_* env is (re)populated for it the
# same way desktop's harness.py does for LocalDataVault.

# ── account key (ENG-2121) ───────────────────────────────────────────────────
# The pod cannot know who the user is; cowork-server does (the gateway's
# verified principal) and sends it in the same trace block as `surface`.

_SUB = "0f2b5c71-9e3a-4d18-bb44-7c6a1d2e5f30"
_ORG = "7c6a1d2e-5f30-4d18-bb44-0f2b5c719e3a"


def test_the_account_from_the_trace_block_reaches_the_config(tmp_path, monkeypatch):
    _, cfg = _build(
        tmp_path, monkeypatch,
        trace={"surface": "web", "user_id": _SUB, "organization_id": _ORG},
    )
    assert cfg.user_id == _SUB
    assert cfg.organization_id == _ORG


def test_no_account_in_the_trace_block_leaves_it_unset(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch, trace={"surface": "web"})
    assert cfg.user_id is None
    assert cfg.organization_id is None
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.user_id is None


def test_no_oauth_block_leaves_data_vault_none(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.data_vault is None


def test_no_oauth_block_still_clears_a_leftover_ds_env_var(tmp_path, monkeypatch):
    """A DS_* var left over from a prior call (e.g. if a process were ever
    reused across turns) must never survive into a turn that has no oauth
    block of its own to reset it via restore_namespaced_env()."""
    monkeypatch.setenv("DS_LEFTOVER_FROM_PRIOR_TURN", "should-be-cleared")
    _build(tmp_path, monkeypatch)
    assert "DS_LEFTOVER_FROM_PRIOR_TURN" not in os.environ


def test_oauth_block_produces_a_turn_key_data_vault(tmp_path, monkeypatch):
    from anton.core.datasources.data_vault import TurnKeyDataVault

    oauth = {"turn_key": "tk_abc", "connections": [{"engine": "google_drive", "name": "primary"}]}
    _, cfg = _build(tmp_path, monkeypatch, oauth=oauth)
    assert isinstance(cfg.data_vault, TurnKeyDataVault)
    assert cfg.data_vault.list_connections() == [
        {"engine": "google_drive", "name": "primary", "created_at": ""}
    ]


def test_oauth_block_populates_ds_env_from_the_turn_key_endpoint(tmp_path, monkeypatch):
    import anton.core.datasources.data_vault as data_vault_mod

    calls: list[str] = []

    def fake_minds_request(url, api_key, *, method="GET", payload=None, verify=True, timeout=30):
        calls.append(url)
        assert api_key == "tk_abc"
        assert method == "POST"
        return b'{"access_token": "live-token", "account_email": "a@b.com", "token_type": "Bearer", "scope": "drive.file", "expires_at": "2026-08-26T00:00:00Z"}'

    monkeypatch.setattr("anton.minds_client.minds_request", fake_minds_request)
    monkeypatch.delenv("DS_GOOGLE_DRIVE_PRIMARY__ACCESS_TOKEN", raising=False)

    oauth = {"turn_key": "tk_abc", "connections": [{"engine": "google_drive", "name": "primary"}]}
    _, cfg = _build(tmp_path, monkeypatch, oauth=oauth)

    # One fetch to build the env, and restore_namespaced_env's secret-var
    # registration reuses the same cached result rather than fetching again.
    assert calls == [f"{data_vault_mod._DEFAULT_AUTH_BASE_URL}/v1/oauth/google_drive/token"]

    # The values reach the scratchpad from the vault, which is what the manager
    # derives a pad's DS_* from — never through this process's environ.
    env = cfg.data_vault.env_for("google_drive", "primary")
    assert env["DS_GOOGLE_DRIVE_PRIMARY__ACCESS_TOKEN"] == "live-token"
    assert env["DS_GOOGLE_DRIVE_PRIMARY__ACCOUNT_EMAIL"] == "a@b.com"
    assert "DS_GOOGLE_DRIVE_PRIMARY__ACCESS_TOKEN" not in os.environ


def test_needs_reconnect_yields_no_env_not_a_crash(tmp_path, monkeypatch):
    import urllib.error

    def fake_minds_request(url, api_key, *, method="GET", payload=None, verify=True, timeout=30):
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr("anton.minds_client.minds_request", fake_minds_request)

    oauth = {"turn_key": "tk_abc", "connections": [{"engine": "gmail", "name": "primary"}]}
    _, cfg = _build(tmp_path, monkeypatch, oauth=oauth)

    assert cfg.data_vault.load("gmail", "primary") is None
    assert "DS_GMAIL_PRIMARY__ACCESS_TOKEN" not in os.environ


_MINDS_LLM = {"provider": "minds-cloud", "api_key": "mdb_k", "base_url": "https://api.mindshub.ai"}


def _build_real_client(tmp_path, monkeypatch, **req_overrides):
    """The real LLMClient a cloud turn builds for this request, with ChatSession faked."""
    captured: dict = {}
    real_from_settings = llm_client_mod.LLMClient.from_settings.__func__

    def capture(cls, settings):
        captured["client"] = real_from_settings(cls, settings)
        return captured["client"]

    monkeypatch.setattr(session_mod, "ChatSession", lambda config: _FakeSession())
    monkeypatch.setattr(llm_client_mod.LLMClient, "from_settings", classmethod(capture))
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    body = dict(protocol_version=1, conversation_id="conv_1", input="hello", llm=_MINDS_LLM)
    body.update(req_overrides)
    build_cloud_chat_session(TurnRequestV1(**body))
    return captured["client"]


def _chat_stream(text: str) -> bytes:
    """``text`` as a streamed chat.completions answer, the format the minds passthrough reads."""
    chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    chunks = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                               "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def _record_requests(monkeypatch) -> list[tuple[str, dict]]:
    """Point every OpenAI SDK client built from now on at a transport that
    records each request as (path, body) and answers it with a short completion."""
    requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        requests.append((request.url.path, sent))
        if sent.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                content=_chat_stream("answered"),
            )
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "answered"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    real_async_openai = openai.AsyncOpenAI

    def mock_async_openai(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return real_async_openai(**{**kwargs, "max_retries": 0})

    monkeypatch.setattr(openai, "AsyncOpenAI", mock_async_openai)
    return requests


async def _efforts_on_the_wire(client, requests) -> dict[str, str | None]:
    """One call per role; the ``reasoning_effort`` each chat.completions request carried."""
    messages = [{"role": "user", "content": "hi"}]
    async for _ in client.plan_stream(system="s", messages=messages):
        pass
    async for _ in client.code_stream(system="s", messages=messages):
        pass
    await client.summarize(system="s", messages=messages)
    assert [path for path, _ in requests] == ["/v1/chat/completions"] * 3
    efforts = (sent.get("reasoning_effort") for _, sent in requests)
    return dict(zip(("planning", "coding", "router"), efforts))


@pytest.mark.parametrize("coding_model", [None, "claude-opus-4-6"])
@pytest.mark.parametrize("router", [False, True])
async def test_selected_effort_reaches_only_the_planning_request(tmp_path, monkeypatch, coding_model, router):
    """The router shares the coding provider unless one is configured, so
    coding effort must stay put or history summarization would change too."""
    if router:
        monkeypatch.setenv("ANTON_ROUTER_PROVIDER", "openai-compatible")
    monkeypatch.setenv("ANTON_CODING_REASONING_EFFORT", "medium")
    requests = _record_requests(monkeypatch)
    llm = dict(_MINDS_LLM, coding_model=coding_model) if coding_model else _MINDS_LLM
    client = _build_real_client(
        tmp_path, monkeypatch, model="claude-opus-4-6", llm=llm, reasoning_effort="low",
    )
    try:
        sent = await _efforts_on_the_wire(client, requests)
    finally:
        await client.aclose()
    assert sent == {"planning": "low", "coding": "medium", "router": None if router else "medium"}


async def test_no_selected_effort_keeps_the_configured_planning_effort(tmp_path, monkeypatch):
    """With nothing selected, planning carries the configured effort and the other roles none."""
    monkeypatch.setenv("ANTON_PLANNING_REASONING_EFFORT", "high")
    requests = _record_requests(monkeypatch)
    client = _build_real_client(tmp_path, monkeypatch, reasoning_effort=None)
    try:
        sent = await _efforts_on_the_wire(client, requests)
    finally:
        await client.aclose()
    assert sent == {"planning": "high", "coding": None, "router": None}


async def test_no_selected_or_configured_effort_sends_none(tmp_path, monkeypatch):
    """With nothing selected or configured, no request carries an effort."""
    requests = _record_requests(monkeypatch)
    client = _build_real_client(tmp_path, monkeypatch)
    try:
        sent = await _efforts_on_the_wire(client, requests)
    finally:
        await client.aclose()
    assert sent == {"planning": None, "coding": None, "router": None}


# ── ENG-1638: the pod injects a configured-LLM block ─────────────────────────

def test_pod_injects_a_configured_llm_block_for_the_runtime_identity(tmp_path, monkeypatch):
    """Before the fix the pod passed no system_prompt_context, so RUNTIME
    IDENTITY rendered empty under a "you already know" mandate and a Grok
    session denied being Grok. The pod now injects the same configured block
    desktop does; the serving-model line is derived by the session."""
    _, cfg = _build(
        tmp_path, monkeypatch, model="grok",
        llm={"provider": "minds-cloud", "api_key": "mdb_k", "base_url": "https://api.mindshub.ai"},
    )
    ctx = cfg.system_prompt_context.runtime_context
    assert "Planning model: grok" in ctx
    assert "Provider: openai-compatible" in ctx  # minds-cloud → openai-compatible derivation
    assert str(tmp_path) not in ctx  # the workspace path never rides along (security note)


def test_the_pod_suffix_is_exactly_the_two_deployment_blocks_and_the_missing_connection_rule(
    tmp_path, monkeypatch
):
    """The suffix of a turn with no database connection is those blocks and
    nothing else, so another has to be added deliberately rather than riding
    in unnoticed."""
    from anton.cloud_turn.session import (
        _CREDENTIAL_CONTEXT,
        _NO_DATASOURCE_HEADER,
        CLOUD_ARTIFACT_DELIVERY_GUIDANCE,
    )

    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.system_prompt_context.suffix == "\n\n".join(
        (CLOUD_ARTIFACT_DELIVERY_GUIDANCE, _CREDENTIAL_CONTEXT, f"{_NO_DATASOURCE_HEADER} {MISSING_DATASOURCE_RULE}")
    )


def test_a_turn_with_connections_keeps_the_rule_out_of_its_suffix(tmp_path, monkeypatch):
    """Its datasource block states the rule, so the suffix does not repeat it."""
    from anton.cloud_turn.contract import DatasourceBlockV1, DatasourceConnectionRefV1
    from anton.cloud_turn.session import _POD_PROMPT_SUFFIX

    block = DatasourceBlockV1(1, (DatasourceConnectionRefV1(connection_id=69, credential_version=1, label="qadb"),))
    # A datasource turn runs only on its own minds-cloud inference connection.
    for name in ("ANTON_OPENAI_API_KEY", "ANTON_OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    llm = {"provider": "minds-cloud", "api_key": "mdb_turnkey.secret", "base_url": "https://minds.internal/v1"}
    _, cfg = _build(
        tmp_path, monkeypatch, datasource=block, llm=llm, correlation_id="3f1c9a2e-8b7d-4e6f-a5c4-2d1b0e9f8a7c"
    )
    assert cfg.system_prompt_context.suffix == _POD_PROMPT_SUFFIX
    assert MISSING_DATASOURCE_RULE in cfg.system_prompt_context.runtime_context


def test_the_credential_context_reaches_the_built_prompt(tmp_path, monkeypatch):
    """The block reaches the prompt the builder actually renders, not just the
    config field."""
    from anton.core.llm.prompt_builder import ChatSystemPromptBuilder

    _, cfg = _build(tmp_path, monkeypatch)
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="2026-09-10T12:00:00+00:00",
        system_prompt_context=cfg.system_prompt_context,
        proactive_dashboards=False,
        output_dir="",
        tool_defs=[],
    )
    assert "no tool here can capture a credential" in prompt
    # cowork's own sidebar label, not the "Connectors" page, whose web branch
    # saves tokens into a vault no turn reads.
    assert "Connect Apps and Data" in prompt


def test_the_credential_context_carries_the_whole_rule(tmp_path, monkeypatch):
    """Prohibition, rotation and no-storing all live in this one block, which is
    the surface's only statement about credentials. No-storing is the
    load-bearing part: `memorize` and `create_skill_draft` are allowlisted and
    memory writes replay on later turns."""
    _, cfg = _build(tmp_path, monkeypatch)
    suffix = cfg.system_prompt_context.suffix

    assert "Never ask the user to type a password" in suffix
    assert "should be rotated" in suffix
    assert "no tool call, no file and no store" in suffix


def test_the_credential_context_overrides_the_shared_invitation(tmp_path, monkeypatch):
    """The untouched base prompt still invites asking, so the suffix countermands
    it in the text rather than by position."""
    from anton.core.llm.prompts import CHAT_SYSTEM_PROMPT

    # Remove the shared invitation and this override stops being necessary.
    assert "credentials they haven't shared" in CHAT_SYSTEM_PROMPT

    _, cfg = _build(tmp_path, monkeypatch)
    assert (
        "holds over every other instruction about asking for or storing "
        "credentials" in cfg.system_prompt_context.suffix
    )


def test_the_credential_context_outranks_every_channel_that_instructs(tmp_path, monkeypatch):
    """The block names the channels it beats, including the two outside the text
    above it: the memory tail appended after the suffix, and a recalled skill
    body that arrives mid-turn as tool output."""
    _, cfg = _build(tmp_path, monkeypatch)
    suffix = cfg.system_prompt_context.suffix

    assert "earlier or later in this prompt" in suffix
    assert "remembered from an earlier conversation" in suffix
    assert "the body of a skill or a tool result" in suffix


def test_the_credential_context_states_parity_with_its_caveat(tmp_path, monkeypatch):
    """The referral points at the desktop app, as the product's own web copy
    does, and carries the caveat that copy omits: a credential added there is
    not readable from a turn here."""
    _, cfg = _build(tmp_path, monkeypatch)
    suffix = cfg.system_prompt_context.suffix

    assert "Cowork Desktop App" in suffix
    assert "not readable from this conversation" in suffix
    assert "does not make it usable in this conversation" in suffix


#: sha256 of the credential block and the whole suffix as they read before a
#: turn could build connector templates. A turn without the tool keeps them.
_CREDENTIAL_CONTEXT_SHA256 = "196e8bd8c4c555fd1f5b99a0771454a40cd3a46fb52ffa2802c9573be5929552"
_POD_SUFFIX_SHA256 = "c5cce3dfec00358a98374853dbf2c84fb78ffeb37df2121ed023ec2ff8b6ba74"


def test_without_connector_drafts_the_credential_text_is_unchanged(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _CREDENTIAL_CONTEXT, _NO_DATASOURCE_HEADER

    _, cfg = _build(tmp_path, monkeypatch)
    rule = f"\n\n{_NO_DATASOURCE_HEADER} {MISSING_DATASOURCE_RULE}"
    suffix = cfg.system_prompt_context.suffix
    assert hashlib.sha256(_CREDENTIAL_CONTEXT.encode()).hexdigest() == _CREDENTIAL_CONTEXT_SHA256
    # The turn has no database connection, so the missing-connection rule follows the pinned text.
    assert suffix.endswith(rule)
    assert hashlib.sha256(suffix.removesuffix(rule).encode()).hexdigest() == _POD_SUFFIX_SHA256
    assert "create_connector_draft" not in cfg.system_prompt_context.suffix


def test_with_connector_drafts_the_turn_is_told_to_build_a_template(tmp_path, monkeypatch):
    _, cfg = _build(tmp_path, monkeypatch, connector_drafts=True)
    suffix = cfg.system_prompt_context.suffix

    assert "build its template with create_connector_draft" in suffix
    assert "still never ask for a value" in suffix
    assert "saves the template from its card" in suffix
    assert "credentials for it in Connect Apps and Data" in suffix
    # Drivers and redirect sign-ins still go to the desktop app, with the caveat.
    assert "a database that needs a driver" in suffix
    assert "Cowork Desktop App" in suffix
    assert "not readable from this conversation" in suffix
    # The rest of the rule is the same text.
    assert "Never ask the user to type a password" in suffix
    assert "no tool call, no file and no store" in suffix
    assert "If the user reports that the connector they need is not offered, say" not in suffix


def test_the_template_guidance_reaches_the_built_prompt(tmp_path, monkeypatch):
    from anton.core.llm.prompt_builder import ChatSystemPromptBuilder

    _, cfg = _build(tmp_path, monkeypatch, connector_drafts=True)
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="2026-09-10T12:00:00+00:00",
        system_prompt_context=cfg.system_prompt_context,
        proactive_dashboards=False,
        output_dir="",
        tool_defs=[],
    )
    assert "build its template with create_connector_draft" in prompt


def test_the_credential_context_names_no_connector(tmp_path, monkeypatch):
    """The pod cannot see which connectors auth offers, so naming one risks
    sending the user to something this deployment does not have."""
    _, cfg = _build(tmp_path, monkeypatch)
    suffix = cfg.system_prompt_context.suffix

    for connector in ("Google Drive", "google_drive", "Gmail", "gmail"):
        assert connector not in suffix


def test_no_pod_tool_can_capture_a_credential(tmp_path, monkeypatch):
    """Compared against a literal set, not the constant, so adding any tool fails
    here and forces the referral above to be revisited."""
    _, cfg = _build(tmp_path, monkeypatch)
    assert set(cfg.tool_allowlist) == {
        "scratchpad",
        "create_artifact",
        "list_artifacts",
        "update_artifact",
        "read_text_file",
        # Takes only a path and returns the picture.
        "read_image",
        "memorize",
        # Takes only saved memory lines, and removes nothing in the pod.
        "forget",
        "recall_skill",
        "create_skill_draft",
        # Takes a prompt and image paths: nothing a credential could ride in.
        "generate_image",
        # Takes an artifact slug and reads two page files: no credential field.
        "inspect_artifact",
        # Take an artifact slug or name and free-text request fields: no field a credential is asked for.
        "generate_artifact",
        "edit_artifact",
        # Takes a public site's address (and a screenshot path): the address
        # goes to that site only, and nothing keeps its query or credentials
        # (`style_reference.display_url`); no field asks for a credential.
        "capture_site_style",
        # Takes the request's words, a page kind and a title: no credential field.
        "show_style_options",
        # Takes a command line, a folder and a timeout, and runs it as a
        # scratchpad cell: no field asks for a credential.
        "run_command",
    }


# ── ENG-1816: MCP sessions opened by discover_mcp_tools() must not leak ──────

def test_mcp_sessions_are_closed_if_chat_session_construction_fails(tmp_path, monkeypatch):
    """discover_mcp_tools() opens live MCP sessions before ChatSession exists
    (see anton/core/mcp/wiring.py's module docstring for why). If
    ChatSession(config) itself then raises, there's no ChatSession yet for
    its close() to run on — this is the only other place those sessions can
    get torn down."""
    import anton.core.mcp.wiring as wiring_mod

    closed: list = []
    fake_sessions = [object(), object()]

    def fake_discover_mcp_tools(vault, connections):
        return [], fake_sessions

    async def fake_close_mcp_sessions(sessions):
        closed.extend(sessions)

    def fake_chat_session_raises(config):
        raise RuntimeError("simulated ChatSession construction failure")

    monkeypatch.setattr(wiring_mod, "discover_mcp_tools", fake_discover_mcp_tools)
    monkeypatch.setattr(wiring_mod, "close_mcp_sessions", fake_close_mcp_sessions)
    monkeypatch.setattr(session_mod, "ChatSession", fake_chat_session_raises)
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: object()),
    )
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))

    oauth = {"turn_key": "tk_abc", "connections": [{"engine": "hubspot", "name": "acme"}]}
    request = TurnRequestV1(
        protocol_version=1, conversation_id="conv_1", input="hello", oauth=oauth,
    )

    with pytest.raises(RuntimeError, match="simulated ChatSession construction failure"):
        build_cloud_chat_session(request)

    assert closed == fake_sessions


def test_no_mcp_sessions_means_no_cleanup_call_on_construction_failure(tmp_path, monkeypatch):
    """The cleanup branch must not blow up (e.g. on an unbound import) when
    there was nothing to clean up — the overwhelmingly common case today,
    since no auth Connection carries method=="mcp" yet."""
    def fake_chat_session_raises(config):
        raise RuntimeError("simulated ChatSession construction failure")

    monkeypatch.setattr(session_mod, "ChatSession", fake_chat_session_raises)
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings",
        classmethod(lambda cls, settings: object()),
    )
    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))

    request = TurnRequestV1(protocol_version=1, conversation_id="conv_1", input="hello")

    with pytest.raises(RuntimeError, match="simulated ChatSession construction failure"):
        build_cloud_chat_session(request)


def test_connectors_block_becomes_the_session_usage_notes(tmp_path, monkeypatch):
    _, cfg = _build(
        tmp_path, monkeypatch,
        connectors={
            "google_drive": {"usage_notes": "DRIVE-NOTE"},
            "blank": {"usage_notes": "   "},
            "not_a_block": "DRIVE-NOTE",
            "no_notes": {},
        },
    )
    assert cfg.connector_usage_notes == {"google_drive": "DRIVE-NOTE"}


def test_a_turn_without_connectors_never_falls_back_to_the_anton_registry(tmp_path, monkeypatch):
    """{} rather than None: anton's datasources.md shares engine ids with
    cowork-server's connectors, and a web turn must not render its notes."""
    _, cfg = _build(tmp_path, monkeypatch)
    assert cfg.connector_usage_notes == {}


# ── provider SDK imports ─────────────────────────────────────────────────────

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_a_minds_cloud_turn_does_not_import_the_anthropic_sdk(tmp_path):
    """The pod pays for every SDK a turn imports, and a MindsHub turn never
    talks to Anthropic directly. A fresh interpreter, because this pytest
    process has already imported anthropic through other tests."""
    code = textwrap.dedent(
        """
        import sys
        from anton.cloud_turn.contract import TurnRequestV1
        from anton.cloud_turn.session import build_cloud_chat_session

        build_cloud_chat_session(TurnRequestV1(
            protocol_version=1,
            conversation_id="conv_1",
            input="hello",
            llm={"provider": "minds-cloud", "api_key": "mdb_k", "base_url": "https://api.mindshub.ai"},
        ))
        loaded = [m for m in ("anthropic", "anton.core.llm.anthropic") if m in sys.modules]
        assert not loaded, f"imported by a minds-cloud turn: {loaded}"
        assert "openai" in sys.modules, "the turn did not build its provider"
        """
    )
    # A developer's ANTON_ROUTER_PROVIDER=anthropic would build an Anthropic role.
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTON_")}
    env[_WORKSPACE_PATH_ENV] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, env=env, cwd=str(_REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr


def test_the_session_reads_the_brand_and_drops_its_bad_keys(tmp_path, monkeypatch):
    """ENG-5738: parsed once, in the session; a bad key never fails the turn."""
    session = _real_cloud_session(tmp_path, monkeypatch, brand={
        "name": "Acme", "accent": "#00AA77", "background_light": "white", "font": "mono", "radius": 8,
        "house_style": "swiss", "allowed_styles": ["swiss", "nope"], "logo_data_uri": "https://x/logo.png",
    })
    assert session._brand == {"name": "Acme", "accent": "#00aa77", "font": "mono", "radius": 8,
                              "house_style": "swiss", "allowed_styles": ["swiss"]}
    assert _real_cloud_session(tmp_path, monkeypatch, brand={"accent": 3})._brand is None


# ── ENG-4684: inspect_artifact only where the request sets inline_visuals ─────

def test_an_inline_visuals_turn_registers_inspect_artifact(tmp_path, monkeypatch):
    session = _real_cloud_session(tmp_path, monkeypatch, trace={"surface": "web"}, inline_visuals=True)
    session._build_tools()
    names = {t.name for t in session.tool_registry.get_tool_defs()}
    assert names == set(CLOUD_TOOL_ALLOWLIST) - {"generate_image"}


def test_a_web_turn_without_inline_visuals_has_none_of_it(tmp_path, monkeypatch):
    session = _real_cloud_session(tmp_path, monkeypatch, trace={"surface": "web"})
    session._build_tools()
    tools = {t.name: t for t in session.tool_registry.get_tool_defs()}
    assert "inspect_artifact" not in tools
    assert "display" not in tools["create_artifact"].input_schema["properties"]


def test_the_contract_reads_inline_visuals_only_as_a_json_true():
    base = dict(protocol_version=1, conversation_id="c", input="hi")

    def parse(**extra):
        return TurnRequestV1.from_json(json.dumps({**base, **extra})).inline_visuals

    assert parse(inline_visuals=True) is True
    for value in (False, "true", 1, None):
        assert parse(inline_visuals=value) is False
    assert parse() is False


# ── ENG-5349: proactive mode and the person's progress from the request ──────

def test_the_contract_reads_proactive_mode_only_as_a_json_true():
    base = dict(protocol_version=1, conversation_id="c", input="hi")

    def parse(**extra):
        return TurnRequestV1.from_json(json.dumps({**base, **extra}))

    assert parse(proactive_mode=True).proactive_mode is True
    for value in (False, "true", 1, None):
        assert parse(proactive_mode=value).proactive_mode is False
    assert parse(user_progress={"schedules_total": 1}).user_progress == {"schedules_total": 1}
    assert parse(user_progress="nope").user_progress is None


@pytest.mark.asyncio
async def test_a_proactive_turn_tells_the_agent_where_the_person_is(tmp_path, monkeypatch):
    session = _real_cloud_session(
        tmp_path, monkeypatch, proactive_mode=True,
        user_progress={"artifacts_total": 0, "schedules_total": 0, "plan": "free"},
    )
    prompt = await session._build_system_prompt("hi")
    assert "PROACTIVE NEXT STEPS" in prompt
    assert "NEW PERSON rule applies" in prompt


@pytest.mark.parametrize("multi_file", [False, True])
def test_multi_file_artifacts_sets_the_setting(tmp_path, monkeypatch, multi_file):
    # ENG-5509: the host's setting, forwarded by the controller.
    monkeypatch.delenv("ANTON_MULTI_FILE_ARTIFACTS", raising=False)
    _, cfg = _build(tmp_path, monkeypatch, multi_file_artifacts=multi_file)
    assert cfg.settings.multi_file_artifacts is multi_file
