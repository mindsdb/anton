"""Tests for ANTON_SWE_MODE=1, interleaved Chat Completions reasoning replay, and multi-model support."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from anton.core.llm.anthropic import _strip_unsigned_thinking
from anton.core.llm.endpoints import supports_session_affinity
from anton.core.llm.openai import (
    _IMAGE_INPUT_REFUSED,
    _REASONING_CONTENT_REFUSED,
    OpenAIProvider,
    _has_oai_image_parts,
    _strip_oai_image_parts,
    _translate_messages,
)
from anton.core.llm.provider import context_window
from anton.core.tools.swe_bash import SweBashState, handle_swe_bash, swe_mode_enabled, truncate_head_tail


def _load_anton_common():
    p = Path(__file__).resolve().parents[1] / "contrib/frontierharness/anton_common.py"
    spec = importlib.util.spec_from_file_location("anton_common_test", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_context_window_slash_aware_frontier_models():
    assert context_window("accounts/fireworks/models/kimi-k3") == 1_000_000
    assert context_window("moonshotai/Kimi-K3") == 1_000_000
    assert context_window("moonshotai/Kimi-K2.5") == 262_144
    assert context_window("zai-org/GLM-5.3") == 1_000_000
    assert context_window("zai-org/GLM-5.3-Flash") == 1_000_000
    assert context_window("accounts/fireworks/models/glm-5p3") == 1_000_000
    assert context_window("deepseek-ai/DeepSeek-V4.1-Flash-1017") == 1_000_000
    assert context_window("accounts/fireworks/models/deepseek-v4p1-flash-1017") == 1_000_000
    assert context_window("meta-models/muse-spark-open") == 1_000_000
    assert context_window("claude-opus-5-5") >= 200_000
    assert context_window("unknown-tiny-model") == 128_000


def test_session_affinity_hosts():
    assert supports_session_affinity("https://api.fireworks.ai/inference/v1")
    assert supports_session_affinity("https://inference.baseten.co/v1")
    assert not supports_session_affinity("https://api.fireworks.ai.evil.example/v1")
    assert not supports_session_affinity("https://api.openai.com/v1")


def test_reasoning_replay_gating_and_exclusion():
    fw = OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")
    assert fw._supports_reasoning_content_replay("accounts/fireworks/models/kimi-k3")
    assert fw._supports_reasoning_content_replay("zai-org/GLM-5.3")
    assert fw._supports_reasoning_content_replay("deepseek-ai/DeepSeek-V4.1-Flash-1017")
    assert fw._supports_reasoning_content_replay("meta-models/muse-spark-open")
    # OpenAI GPT/o-series and Claude stay strictly excluded
    assert not fw._supports_reasoning_content_replay("gpt-5")
    assert not fw._supports_reasoning_content_replay("openai/o3")
    assert not fw._supports_reasoning_content_replay("claude-opus-5-5")

    # Auto-observed reasoning model works for unseen open-weight models
    assert not fw._supports_reasoning_content_replay("custom/unseen-reasoner-v1")
    fw._observed_reasoning_content = True
    assert fw._supports_reasoning_content_replay("custom/unseen-reasoner-v1")
    assert not fw._supports_reasoning_content_replay("claude-sonnet-4-5")

    # Direct OpenAI / Anthropic endpoints stay strictly excluded
    direct_oai = OpenAIProvider(api_key="k", base_url="https://api.openai.com/v1")
    assert not direct_oai._supports_reasoning_content_replay("kimi-k3")


def test_translate_messages_replays_reasoning_content_only_when_enabled():
    msgs = [
        {"role": "user", "content": "solve"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "step 1"},
                {"type": "tool_use", "id": "c1", "name": "bash", "input": {"command": "ls"}},
            ],
        },
    ]
    with_rc = _translate_messages("sys", msgs, include_reasoning_content=True)
    assert with_rc[2]["reasoning_content"] == "step 1"
    without_rc = _translate_messages("sys", msgs, include_reasoning_content=False)
    assert "reasoning_content" not in without_rc[2]


def test_strip_unsigned_thinking_for_direct_anthropic():
    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning_content": "drop-me",
            "content": [
                {"type": "thinking", "thinking": "unsigned"},
                {"type": "thinking", "thinking": "signed", "signature": "sig123"},
                {"type": "text", "text": "ok"},
            ],
        },
    ]
    cleaned = _strip_unsigned_thinking(msgs)
    assert "reasoning_content" not in cleaned[1]
    assert cleaned[1]["content"] == [
        {"type": "thinking", "thinking": "signed", "signature": "sig123"},
        {"type": "text", "text": "ok"},
    ]


@pytest.mark.asyncio
async def test_image_input_refusal_graceful_fallback():
    base_url = "https://api.fireworks.ai/inference/v1"
    model = "accounts/fireworks/models/glm-5p3-test-only"
    _IMAGE_INPUT_REFUSED.discard((base_url, model))
    prov = OpenAIProvider(api_key="k", base_url=base_url)

    req = httpx.Request("POST", f"{base_url}/chat/completions")
    resp_400 = httpx.Response(
        400,
        json={"error": {"message": "Model does not support image_url / multimodal input"}},
        request=req,
    )
    bad_req = openai.BadRequestError("image_url not supported", response=resp_400, body=resp_400.json())
    ok_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))])

    seen_payloads: list[dict] = []

    async def fake_create(**kwargs):
        seen_payloads.append(kwargs)
        if len(seen_payloads) == 1:
            raise bad_req
        return ok_resp

    prov._client.chat.completions.create = AsyncMock(side_effect=fake_create)
    msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]
    assert _has_oai_image_parts(msgs)
    res = await prov._create_chat({"model": model, "messages": msgs}, model, msgs)
    assert res is ok_resp
    assert len(seen_payloads) == 2
    assert not _has_oai_image_parts(seen_payloads[1]["messages"])
    assert (base_url, model) in _IMAGE_INPUT_REFUSED
    _IMAGE_INPUT_REFUSED.discard((base_url, model))


@pytest.mark.asyncio
async def test_stateful_bash_cwd_and_truncation(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTON_SWE_MODE", raising=False)
    assert not swe_mode_enabled()
    monkeypatch.setenv("ANTON_SWE_MODE", "1")
    assert swe_mode_enabled()

    fake_session = SimpleNamespace(
        working_dir=tmp_path,
        _swe_bash_state=SweBashState(cwd=tmp_path, initial_cwd=tmp_path),
    )
    sub = tmp_path / "subdir"
    sub.mkdir()
    r1 = await handle_swe_bash(fake_session, {"command": f"cd {sub} && pwd", "timeout_s": 15})
    assert r1.ok
    assert str(sub) in r1.content
    r2 = await handle_swe_bash(fake_session, {"command": "pwd", "timeout_s": 15})
    assert r2.ok
    assert str(sub) in r2.content

    big = "A" * 10_000 + "B" * 20_000
    trunc = truncate_head_tail(big)
    assert len(trunc) < len(big)
    assert trunc.startswith("A" * 100)
    assert trunc.endswith("B" * 100)


def test_anton_common_model_id_preserves_org_namespaces():
    ac = _load_anton_common()
    empty = lambda _k: None
    assert ac.model_id(empty, "openai/kimi-k3") == "kimi-k3"
    assert ac.model_id(empty, "openai/moonshotai/Kimi-K3") == "moonshotai/Kimi-K3"
    assert ac.model_id(empty, "fireworks/accounts/fireworks/models/kimi-k3") == "accounts/fireworks/models/kimi-k3"
    assert ac.model_id(empty, "moonshotai/Kimi-K3") == "moonshotai/Kimi-K3"
    assert ac.model_id(empty, "zai-org/GLM-5.3") == "zai-org/GLM-5.3"
    assert ac.model_id(empty, "deepseek-ai/DeepSeek-V4.1-Flash-1017") == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert ac.model_id(empty, "meta-models/muse-spark-open") == "meta-models/muse-spark-open"
    assert ac.model_id(empty, "accounts/fireworks/models/kimi-k3") == "accounts/fireworks/models/kimi-k3"
    assert ac.model_id(lambda k: "custom-override" if k == "ANTON_FH_MODEL" else None, "openai/kimi-k3") == "custom-override"


def test_v31_spin_force_finalize_and_tmp_edit_exemption(tmp_path):
    from anton.core.tools.swe_bash import SweBashState

    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.reset_turn_pacing(started_monotonic=0.0)
    # Editing /tmp scratch scripts and echoing placeholders must NOT reset progress
    for r in range(1, 35):
        if r % 5 == 0:
            st.record_file_edit("/tmp/verify_final.sh")
        else:
            st.record_bash_execution(f'echo "ready {r}"', 0, f"ready {r}")
        notes = st.collect_pacing_notes(turn_rounds=r, now=float(r), started_monotonic=0.0)
        if st.force_text_exit:
            assert any("FINALIZE" in n for n in notes)
            assert r <= 30, f"Expected hard finalize by round 30, got {r}"
            break
    assert st.force_text_exit is True
    # A real workspace edit resets rounds_since_progress
    st.reset_turn_pacing(started_monotonic=0.0)
    for r in range(1, 10):
        st.record_bash_execution(f'echo "check {r}"', 0, f"check {r}")
    assert st.rounds_since_progress == 9
    st.record_file_edit(str(tmp_path / "solution.py"))
    assert st.rounds_since_progress == 0
    assert st.has_unverified_edit is True


def test_v31_syntax_check_skips_untouched_cloned_git_files(tmp_path):
    import subprocess
    from anton.core.tools.swe_bash import check_modified_file_syntax

    repo = tmp_path / "upstream_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    py2 = repo / "legacy_py2.py"
    py2.write_text("print 'hello py2'\n", encoding="utf-8")
    subprocess.run(["git", "add", "legacy_py2.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    # Untouched tracked py2 file must be skipped (e.g. after git checkout)
    assert check_modified_file_syntax([py2]) == []

    # Agent-created broken .py file inside the same repo MUST still be caught
    agent_py = repo / "agent_script.py"
    agent_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
    errs = check_modified_file_syntax([py2, agent_py])
    assert len(errs) == 1 and "agent_script.py" in errs[0]


def test_v31_qa_breaker_gates_out_trivial_lite_runs():
    from anton.core.tools.swe_bash import should_run_swe_qa_breaker

    # Short/Lite runs (<28 rounds and <35K peak prompt) skip Blind QA cleanly
    ok, reason = should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=18, elapsed_s=120.0, budget_s=900.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=15_000,
    )
    assert (ok, reason) == (False, "below_min_complexity")

    # Deep runs (>=28 rounds OR >=35K peak prompt) with modified files trigger Blind QA
    ok2, reason2 = should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=28, elapsed_s=300.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=20_000,
    )
    assert (ok2, reason2) == (True, "")

    ok3, reason3 = should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=16, elapsed_s=300.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=40_000,
    )
    assert (ok3, reason3) == (True, "")


def test_v31_cowork_scheduled_run_and_lazy_import_compat():
    import anton.core.session as s
    assert "scheduled_run" in s.ChatSessionConfig.__dataclass_fields__
    assert "seatbelt_sandbox" in s.ChatSessionConfig.__dataclass_fields__
