"""Tests for ANTON_SWE_MODE=1, interleaved Chat Completions reasoning replay, and multi-model support."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2 as httpx
import openai
import pytest

from anton.core.llm.anthropic import _strip_unsigned_thinking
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


def test_session_affinity_stays_off_for_third_party_hosts_without_opt_in(monkeypatch):
    monkeypatch.delenv("ANTON_SESSION_AFFINITY", raising=False)
    assert not OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")._emit_session_affinity
    monkeypatch.setenv("ANTON_SESSION_AFFINITY", "1")
    assert OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")._emit_session_affinity


def test_reasoning_replay_off_without_swe_mode(monkeypatch):
    monkeypatch.delenv("ANTON_SWE_MODE", raising=False)
    fw = OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")
    fw._observed_reasoning_content = True
    assert not fw._supports_reasoning_content_replay("accounts/fireworks/models/kimi-k3")


def test_reasoning_replay_gating_and_exclusion(monkeypatch):
    monkeypatch.setenv("ANTON_SWE_MODE", "1")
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


def _image_refusal() -> openai.BadRequestError:
    req = httpx.Request("POST", "https://api.fireworks.ai/inference/v1/chat/completions")
    resp_400 = httpx.Response(
        400,
        json={"error": {"message": "Model does not support image_url / multimodal input"}},
        request=req,
    )
    return openai.BadRequestError("image_url not supported", response=resp_400, body=resp_400.json())


def test_image_refusal_is_raised_without_swe_mode(monkeypatch):
    monkeypatch.delenv("ANTON_SWE_MODE", raising=False)
    prov = OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    assert prov._chat_retry_kwargs({"model": "m", "messages": msgs}, _image_refusal(), "m", msgs) is None


@pytest.mark.asyncio
async def test_reasoning_not_captured_without_swe_mode(monkeypatch):
    monkeypatch.delenv("ANTON_SWE_MODE", raising=False)
    prov = OpenAIProvider(api_key="k", base_url="https://api.fireworks.ai/inference/v1")
    message = SimpleNamespace(content="answer", tool_calls=None, reasoning_content="thought")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None, model="kimi-k3"
    )
    prov._client.chat.completions.create = AsyncMock(return_value=response)
    res = await prov.complete(model="kimi-k3", system="s", messages=[{"role": "user", "content": "q"}])
    assert res.content == "answer"
    assert res.reasoning_content is None
    assert not prov._observed_reasoning_content


@pytest.mark.asyncio
async def test_session_history_stores_no_thinking_without_swe_mode(make_session):
    """A tool round's reasoning must not reach stored history outside SWE mode."""
    from anton.core.llm.provider import LLMResponse, ToolCall
    from tests.conftest import run_turn

    session = make_session()
    session._llm.plan = AsyncMock(
        side_effect=[
            LLMResponse(
                content="checking",
                tool_calls=[ToolCall(id="t1", name="no_such_tool", input={})],
                stop_reason="tool_use",
                reasoning_content="thought",
            ),
            LLMResponse(content="done", stop_reason="end_turn", reasoning_content="thought"),
        ]
    )
    await run_turn(session, "hello")
    blocks = [
        b
        for m in session._history
        if m["role"] == "assistant" and isinstance(m["content"], list)
        for b in m["content"]
    ]
    assert blocks, "the tool round should be stored as content blocks"
    assert all(b.get("type") != "thinking" for b in blocks)


@pytest.mark.asyncio
async def test_image_input_refusal_graceful_fallback(monkeypatch):
    monkeypatch.setenv("ANTON_SWE_MODE", "1")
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


# ---------------------------------------------------------------------------
# SWE Mode v2 tests (bash hygiene, cwd-aware edit_file, pacing, PeriodicCoTTrim)
# ---------------------------------------------------------------------------


def test_swe_bash_sanitize_ansi_cr_and_repeated_lines():
    from anton.core.tools.swe_bash import sanitize_bash_output, truncate_head_tail

    raw = (
        "\x1b[32mBuilding...\x1b[0m\n"
        "progress 10%\rprogress 50%\rprogress 100%\n"
        + ("same warning line\n" * 12)
        + "done\n"
    )
    cleaned = sanitize_bash_output(raw)
    assert "\x1b[" not in cleaned
    assert "\r" not in cleaned
    assert "progress 100%" in cleaned
    assert "progress 10%" not in cleaned
    assert "done" in cleaned
    assert len(cleaned) < len(raw)

    big = "A" * 5000 + "B" * 10000 + "C" * 5000
    trunc = truncate_head_tail(big)
    assert len(trunc) < 10_000
    assert trunc.startswith("A" * 100)
    assert trunc.endswith("C" * 100)


def test_swe_edit_file_exact_replace_all_and_mismatch(tmp_path):
    from anton.core.tools.swe_bash import _edit_file_blocking

    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")

    out1 = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="app.py", old_string="x = 1", new_string="x = 9", replace_all=False)
    assert "Error:" in out1.content and "2" in out1.content

    out2 = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="app.py", old_string="x = 1", new_string="x = 9", replace_all=True)
    assert "Error:" not in out2.content
    assert target.read_text(encoding="utf-8") == "x = 9\ny = 2\nx = 9\n"

    out3 = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="app.py", old_string="y = 2", new_string="y = 42", replace_all=False)
    assert "Error:" not in out3.content
    assert target.read_text(encoding="utf-8") == "x = 9\ny = 42\nx = 9\n"

    out4 = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="app.py", old_string="y = 999", new_string="y = 0", replace_all=False)
    assert "Error:" in out4.content and "y = 42" in out4.content


def test_swe_edit_file_preserves_crlf_when_single_line_match_expands(tmp_path):
    from anton.core.tools.swe_bash import _edit_file_blocking

    target = tmp_path / "crlf.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    out = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="crlf.txt", old_string="two", new_string="two\nthree", replace_all=False)
    assert "Error:" not in out.content
    assert target.read_bytes() == b"one\r\ntwo\r\nthree\r\n"


def test_swe_edit_file_replace_all_reports_first_ten_lines(tmp_path):
    from anton.core.tools.swe_bash import _edit_file_blocking

    target = tmp_path / "many.txt"
    target.write_text("x\n" * 25, encoding="utf-8")
    out = _edit_file_blocking(target=target, cwd=tmp_path, raw_path="many.txt", old_string="x", new_string="y", replace_all=True)
    assert "25 replacements" in out.content
    assert "(+15 more)" in out.content
    assert target.read_text(encoding="utf-8") == "y\n" * 25


@pytest.mark.asyncio
async def test_swe_bash_does_not_spin_after_output_eof(tmp_path):
    import time

    session = SimpleNamespace(_workspace=SimpleNamespace(base=tmp_path))
    cpu_before = time.process_time()
    out = await handle_swe_bash(session, {"command": "exec >/dev/null 2>&1; sleep 1.5", "timeout_s": 10})
    cpu_used = time.process_time() - cpu_before
    assert out.ok is not None
    assert cpu_used < 0.75


def test_swe_pacing_wall_clock_and_true_stall(monkeypatch, tmp_path):
    from anton.core.tools.swe_bash import SweBashState, append_pacing_notes_to_tool_results

    monkeypatch.setenv("ANTON_FH_AGENT_TIMEOUT_SEC", "1000")
    st = SweBashState(initial_cwd=tmp_path, cwd=tmp_path)
    st.reset_turn_pacing(started_monotonic=100.0)
    st.record_edit()

    assert st.collect_pacing_notes(turn_rounds=5, now=600.0) == []

    # 4 consecutive non-zero bash exits -> true-stall notice
    for _ in range(4):
        st.record_bash_exit(1)
    stall_notes = st.collect_pacing_notes(turn_rounds=6, now=620.0)
    assert len(stall_notes) == 1
    st.record_bash_exit(0)

    # Crossing 70% -> 1-shot wall-clock notice
    notes_70 = st.collect_pacing_notes(turn_rounds=7, now=810.0)
    assert len(notes_70) == 1
    assert st.collect_pacing_notes(turn_rounds=8, now=820.0) == []

    # Crossing 88% -> 1-shot final wrap-up notice
    notes_88 = st.collect_pacing_notes(turn_rounds=9, now=990.0)
    assert len(notes_88) == 1

    tr = [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]
    assert append_pacing_notes_to_tool_results(tr, notes_88)
    assert tr[0]["content"] == "ok"
    assert tr[-1] == {"type": "text", "text": notes_88[0]}


def test_pacing_note_reaches_chat_completions_as_its_own_user_message():
    from anton.core.tools.swe_bash import append_pacing_notes_to_tool_results

    tr = [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]
    append_pacing_notes_to_tool_results(tr, ["[Loop breaker: stop]"])
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]},
        {"role": "user", "content": tr},
    ]
    out = _translate_messages("sys", msgs)
    assert out[-2] == {"role": "tool", "tool_call_id": "t1", "content": "ok"}
    assert out[-1]["role"] == "user"
    assert "Loop breaker" in str(out[-1]["content"])


def test_nothing_written_note_fires_once_at_a_third_of_the_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTON_FH_AGENT_TIMEOUT_SEC", "900")
    st = SweBashState(initial_cwd=tmp_path, cwd=tmp_path)
    st.reset_turn_pacing(started_monotonic=0.0)
    assert st.collect_pacing_notes(turn_rounds=1, now=200.0) == []
    notes = st.collect_pacing_notes(turn_rounds=2, now=310.0)
    assert len(notes) == 1
    assert st.collect_pacing_notes(turn_rounds=3, now=320.0) == []


@pytest.mark.asyncio
async def test_bash_timeout_is_clipped_to_the_time_left(monkeypatch, tmp_path):
    import time as _time

    monkeypatch.setenv("ANTON_FH_AGENT_TIMEOUT_SEC", "100")
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.reset_turn_pacing(started_monotonic=_time.monotonic() - 68)
    result = await handle_swe_bash(SimpleNamespace(_swe_bash_state=st), {"command": "sleep 5", "timeout_s": 600})
    assert result.ok is False
    assert result.reason == "timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "refused"),
    [
        ("vim main.py", True),
        ("git log | less", True),
        ("tail -f /tmp/srv.log", True),
        ("cd src && top", True),
        ("tail -n 50 /tmp/srv.log", False),
        ("grep -rn 'less than' src", False),
        ("echo more", False),
        ("cat <<'EOF' > notes.txt\nvim\nEOF", False),
        ("cat <<'EOF' > f.txt\nx\nEOF\nvim f.txt", True),
        ("tail -n 5 -f /tmp/srv.log", True),
    ],
)
async def test_bash_refuses_commands_that_wait_on_a_terminal(tmp_path, command, refused):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    result = await handle_swe_bash(SimpleNamespace(_swe_bash_state=st), {"command": command, "timeout_s": 15})
    assert (result.reason == "invalid_args") is refused


def test_swe_periodic_cot_pruning_keeps_last_8_and_tool_history():
    from anton.core.session import ChatSession

    sess = ChatSession.__new__(ChatSession)
    sess._swe_mode = True
    sess._swe_last_cot_prune_round = None
    sess._swe_cot_prune_count = 0
    sess._turn_tool_rounds = 12
    sess.conversation_id = "test-cot-prune"
    sess._history = [{"role": "user", "content": "Solve task"}]
    for i in range(12):
        sess._history.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": f"thought-{i}-" + ("x" * 6000)},
                {"type": "tool_use", "id": f"tu_{i}", "name": "bash", "input": {"command": f"echo {i}"}},
            ],
        })
        sess._history.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": f"out {i}"}],
        })

    assert not sess._maybe_prune_swe_reasoning(80_000)
    assert sess._swe_cot_prune_count == 0

    assert sess._maybe_prune_swe_reasoning(120_000)
    assert sess._swe_cot_prune_count == 1
    assistants = [m for m in sess._history if m["role"] == "assistant"]
    assert len(assistants) == 12
    for m in assistants[:4]:
        types = [b["type"] for b in m["content"]]
        assert "thinking" not in types
        assert "tool_use" in types
    for m in assistants[4:]:
        types = [b["type"] for b in m["content"]]
        assert "thinking" in types and "tool_use" in types

    sess._turn_tool_rounds = 15
    assert not sess._maybe_prune_swe_reasoning(125_000)


@pytest.mark.asyncio
async def test_swe_bash_hides_secrets_but_keeps_toolchain_env(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTON_OPENAI_API_KEY", "GITHUB_TOKEN", "DB_PASSWORD",
                 "SCRATCHPAD_CONTROLLER__REDIS_URL", "DATABASE_URI"):
        monkeypatch.setenv(name, "s3cr3t-value")
    monkeypatch.setenv("CARGO_HOME", "/opt/cargo")
    session = SimpleNamespace(_swe_bash_state=SweBashState(cwd=tmp_path, initial_cwd=tmp_path))
    result = await handle_swe_bash(session, {"command": "env", "timeout_s": 15})
    assert result.ok
    assert "s3cr3t-value" not in result.content
    assert "CARGO_HOME=/opt/cargo" in result.content


def test_stop_check_reports_a_failed_test_once_per_turn(tmp_path):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.reset_turn_pacing()
    st.record_command("python -m pytest -q tests/", 1)
    assert st.stop_check_note() is not None
    assert st.stop_check_note() is None
    st.reset_turn_pacing()
    assert st.stop_check_note() is not None


def test_stop_check_reports_changes_after_a_passing_test(tmp_path):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.record_command("pytest -q", 0)
    assert st.stop_check_note() is None
    st.record_edit()
    assert st.stop_check_note() is not None


def test_stop_check_is_quiet_without_a_test_run(tmp_path):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.record_command("cat > out.txt <<'EOF'\nhi\nEOF", 0)
    st.record_edit()
    assert st.stop_check_note() is None


@pytest.mark.asyncio
async def test_stop_check_reports_a_background_process_still_running(tmp_path):
    import os
    import signal

    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    session = SimpleNamespace(_swe_bash_state=st)
    result = await handle_swe_bash(session, {"command": "sleep 30 >/dev/null 2>&1 &", "timeout_s": 15})
    assert result.ok
    try:
        note = st.stop_check_note()
        assert note and "sleep 30" in note
    finally:
        for pgid in list(st.background_groups or {}):
            os.killpg(pgid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_swe_turn_sends_the_answer_back_once_on_a_failed_test(make_session):
    from anton.core.llm.provider import LLMResponse
    from tests.conftest import run_turn

    session = make_session(swe_mode=True)
    session._swe_bash_state.record_command("pytest -q", 1)
    session._llm.plan = AsyncMock(
        side_effect=[
            LLMResponse(content="all done", stop_reason="end_turn"),
            LLMResponse(content="fixed and re-ran", stop_reason="end_turn"),
        ]
    )
    await run_turn(session, "fix the bug")
    assert session._llm.plan.await_count == 2
    users = [m for m in session._history if m["role"] == "user"]
    assert len(users) == 2  # the request and one stop-check note
    assert session._history[-1]["content"] == "fixed and re-ran"


@pytest.mark.asyncio
async def test_swe_turn_without_facts_ends_on_the_first_answer(make_session):
    from anton.core.llm.provider import LLMResponse
    from tests.conftest import run_turn

    session = make_session(swe_mode=True)
    session._swe_bash_state.record_command("pytest -q", 0)
    session._llm.plan = AsyncMock(return_value=LLMResponse(content="all done", stop_reason="end_turn"))
    await run_turn(session, "fix the bug")
    assert session._llm.plan.await_count == 1


@pytest.mark.parametrize(
    ("command", "counts_as_write"),
    [
        ("ls -la 2>&1", False),
        ("make build >/dev/null 2>&1", False),
        ("grep -rn foo src | head", False),
        ("echo hi > out.txt", True),
        ("sed -i 's/a/b/' f.py", True),
        ("cat <<'EOF' > f.py\nx\nEOF", True),
        ("mv tmp.py f.py", True),
        ("pip install -q numpy > /tmp/pip.log 2>&1", False),
    ],
)
def test_write_detection(tmp_path, command, counts_as_write):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.record_command(command, 0)
    assert (st.writes_since_test > 0) is counts_as_write


def test_stop_check_reports_edited_test_files(tmp_path):
    st = SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.record_edit(tmp_path / "src" / "app.py")
    assert st.stop_check_note() is None
    st.record_edit(tmp_path / "tests" / "test_app.py")
    note = st.stop_check_note()
    assert note is not None and "test_app.py" in note
