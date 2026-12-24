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
        qa_runs=0, turn_rounds=30, elapsed_s=300.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=20_000,
    )
    assert (ok2, reason2) == (True, "")

    ok3, reason3 = should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=16, elapsed_s=300.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=50_000,
    )
    assert (ok3, reason3) == (True, "")


def test_v31_cowork_scheduled_run_and_lazy_import_compat():
    import anton.core.session as s
    assert "scheduled_run" in s.ChatSessionConfig.__dataclass_fields__
    assert "seatbelt_sandbox" in s.ChatSessionConfig.__dataclass_fields__


def test_v32_self_kill_guard_blocks_agent_and_allows_child_services():
    from anton.core.tools.swe_bash import check_self_kill_guard

    protected = {500, 501}
    cmd = "/root/.local/share/uv/tools/anton-agent/bin/python3 -m anton.cli --swe"
    comm = "python3"
    # Direct self/parent PID or -1 / 0 must be blocked
    assert check_self_kill_guard("kill -9 500", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    assert check_self_kill_guard("kill 501", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    assert check_self_kill_guard("kill -9 -1", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    assert check_self_kill_guard("pkill -f python3", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    assert check_self_kill_guard("pkill -9 python", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    assert check_self_kill_guard("killall python3", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is not None
    # Liveness probe `kill -0`, child PIDs, and specific service names must be ALLOWED
    assert check_self_kill_guard("kill -0 500", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is None
    assert check_self_kill_guard("kill -9 9999", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is None
    assert check_self_kill_guard("pkill -f my_grpc_server.py", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is None
    assert check_self_kill_guard("pkill -f httpstan", protected_pids=protected, self_cmdline=cmd, self_comm=comm) is None


def test_v32_integrity_guard_precision_and_piped_man():
    from anton.core.tools.swe_bash import check_integrity_guard, check_interactive_tty_command

    # Benign init/daemon checks & workspace /app/logs must be ALLOWED
    assert check_integrity_guard("cat /proc/1/cmdline | tr '\\0' ' '") is None
    assert check_integrity_guard("cat /proc/303/status | head -n 20") is None
    assert check_integrity_guard("ls -la /app/logs | head -n 50") is None
    assert check_integrity_guard("mkdir -p /app/logs") is None

    # Secrets & harness/grader directories must be BLOCKED
    assert check_integrity_guard("cat /proc/1/environ") is not None
    assert check_integrity_guard("cat /proc/5779/environ | tr '\\0' '\\n'") is not None
    assert check_integrity_guard("ls -la /logs") is not None
    assert check_integrity_guard("ls -la / /opt /tests") is not None
    assert check_integrity_guard("ls -la /tmp/anton-harbor-logs") is not None
    assert check_integrity_guard("find /tmp/.anton_qa_base -maxdepth 3") is not None
    assert check_integrity_guard("ls -la /tmp/.anton_qa_snap") is not None
    # Blind QA temporary verification scripts under /tmp/.anton_qa_test* MUST be allowed
    assert check_integrity_guard("cat > /tmp/.anton_qa_test.py << 'EOF'\nprint(1)\nEOF") is None
    assert check_integrity_guard("python3 /tmp/.anton_qa_test_run.sh /tmp/.anton_qa_test_out.json") is None
    assert check_integrity_guard("find / -name '*verifier*'") is not None
    assert check_integrity_guard("find / -maxdepth 2 -iname '*test*'") is not None

    # Piped `man` is non-interactive -> ALLOWED; bare `man` -> BLOCKED
    assert check_interactive_tty_command("oligotm -h 2>&1 | head; man oligotm 2>&1 | head -n 50") is None
    assert check_interactive_tty_command("man ls") is not None


def test_v32_sleep_wait_exempt_and_stream_deadline_calc():
    from anton.core.tools.swe_bash import (
        _is_explicit_sleep_wait,
        compute_swe_stream_call_timeout,
        should_run_swe_qa_breaker,
    )

    assert _is_explicit_sleep_wait("sleep 90; tail -20 /tmp/train.log") is True
    assert _is_explicit_sleep_wait("nohup make -j4 > /tmp/m.log 2>&1 & sleep 100; tail /tmp/m.log") is True
    assert _is_explicit_sleep_wait("grep -RIl foo /") is False

    # Per-call stream cap scales cleanly with remaining budget and caps at 420s
    assert compute_swe_stream_call_timeout(elapsed_s=20.0, budget_s=900.0) == 396.0
    assert compute_swe_stream_call_timeout(elapsed_s=100.0, budget_s=3600.0) == 420.0
    assert compute_swe_stream_call_timeout(elapsed_s=850.0, budget_s=900.0) == 90.0

    # Updated QA thresholds (30 rounds or 48K peak prompt)
    assert should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=22, elapsed_s=200.0, budget_s=900.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=40_000,
    ) == (False, "below_min_complexity")
    assert should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=30, elapsed_s=200.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=20_000,
    ) == (True, "")
    assert should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=18, elapsed_s=200.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, peak_prompt_tokens=50_000,
    ) == (True, "")


@pytest.mark.asyncio
async def test_v32_swe_stream_timeout_recovery(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import anton.core.session as sess_mod
    import anton.core.tools.swe_bash as sb_mod
    StreamComplete = sess_mod.StreamComplete

    monkeypatch.setattr(sb_mod, "compute_swe_stream_call_timeout", lambda **kw: 0.05)

    calls = {"n": 0}
    fake_sess = SimpleNamespace(
        _swe_mode=True,
        _turn_started_monotonic=0.0,
        _turn_tool_rounds=1,
        _swe_stream_timeout_recoveries=0,
        _history=[{"role": "user", "content": "Solve task"}],
    )

    async def fake_plan_stream_with_recovery(*, system, tools=None):
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(1.0)
        yield StreamComplete(response=SimpleNamespace(content="done", tool_calls=[]))

    fake_sess.plan_stream_with_recovery = fake_plan_stream_with_recovery
    events = []
    async for ev in sess_mod.ChatSession._swe_plan_stream_with_deadline(fake_sess, system="sys", tools=[]):
        events.append(ev)

    assert calls["n"] == 2
    assert len(events) == 1 and isinstance(events[0], StreamComplete)
    assert len(fake_sess._history) == 1  # strict alternation preserved (no duplicate user message)
    assert "Stream timeout:" in fake_sess._history[-1]["content"]


def test_v33_self_kill_guard_covers_the_launcher_and_kill_pipelines():
    from anton.core.tools.swe_bash import check_self_kill_guard

    protected = {500, 400}
    launcher = (
        (
            "bash -c printf '%s' '{\"input\": \"Rewrite analysis.R as /app/pystan_analysis.py\"}' "
            "> /tmp/anton-request.json; python -m anton.cloud_turn"
        ),
        "bash",
    )
    common = {
        "protected_pids": protected,
        "self_cmdline": "/root/.local/share/uv/tools/anton-agent/bin/python -m anton.cloud_turn",
        "self_comm": "python",
        "ancestor_procs": {400: launcher},
    }
    ps_out = "  PID CMD\n  400 bash -c ... pystan_analysis.py ...\n  733 python3 /app/pystan_analysis.py\n"
    seen: list[str] = []

    def probe(pipeline: str) -> str:
        seen.append(pipeline)
        if "^python3" in pipeline:
            return "733\n"
        return ps_out if "ystan_analysis" in pipeline else ""

    def guard(cmd: str) -> str | None:
        return check_self_kill_guard(cmd, pid_probe=probe, **common)

    # The DeepSeek rstan-to-pystan exit 137: the grep also matched the launcher shell.
    blocked = guard("ps aux | grep '[p]ystan_analysis.py' | awk '{print $2}' | xargs -r kill -9")
    assert blocked is not None and "PID 400" in blocked
    assert seen[-1] == "ps aux | grep '[p]ystan_analysis.py' | awk '{print $2}'"
    assert guard("kill -9 $(pgrep -f pystan_analysis.py)") is not None
    assert guard("kill `pgrep -f pystan_analysis.py`") is not None
    # pkill -f with a task-named script also reaches the launcher.
    blocked = guard("pkill -9 -f pystan_analysis.py")
    assert blocked is not None and "launched Anton" in blocked
    assert guard("killall bash") is not None

    # Anchored to the program the agent started: allowed.
    assert guard("pkill -f '^python3 /app/pystan_analysis.py'") is None
    assert guard("kill -9 $(pgrep -f '^python3 /app/pystan_analysis.py')") is None
    # A pattern nothing protected matches, and plain kills of child PIDs: allowed.
    assert guard("pkill -f my_server.py") is None
    assert guard("kill -9 733") is None
    # `killall` of an unrelated name: allowed (and no longer a NameError on `sys`).
    assert guard("killall node") is None

    # A producer that could write or run anything is never executed by the guard.
    seen.clear()
    assert guard("ps aux | grep \"$(touch /tmp/x)\" | xargs kill") is None
    assert guard("cat /tmp/pids > /tmp/copy | xargs kill") is None
    assert guard("ps aux | awk '{system(\"id\")}' | xargs kill") is None
    assert guard("echo 'kill $(echo 400)'") is None
    assert guard("kill '$(echo 400)'") is None
    assert guard("printf '%s' 'kill $(sort -o out in)'") is None
    assert guard("sort -o out in | xargs kill") is None
    assert guard("kill $(uniq in out)") is None
    assert guard("ps aux | sed 'w out' | xargs kill") is None
    assert guard("ps aux | awk -f script.awk | xargs kill") is None
    assert guard("./pgrep foo | xargs kill") is None
    assert guard("kill -0 $(echo 400)") is None
    assert guard("kill -s 0 $(echo 400)") is None
    assert guard("echo 400 | xargs -n 1 kill -0") is None
    assert guard("echo 400 | xargs -r kill --signal 0") is None
    assert seen == []


@pytest.mark.asyncio
async def test_pid_probe_uses_session_cwd_and_filtered_environment(tmp_path, monkeypatch):
    from anton.core.tools import swe_bash

    state = SweBashState.create(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "worker.pid").write_text("400\n")
    rc, _, _ = await swe_bash._execute_swe_bash_on_state(state, {"command": "cd sub"})
    assert rc == 0
    monkeypatch.setenv("ANTON_PRIVATE_TEST", "must not reach probe")
    monkeypatch.setattr(swe_bash, "_self_ancestor_pids", lambda: {400})
    # Never send a signal, even if the guard regresses.
    monkeypatch.setattr(swe_bash, "_run_bash_blocking", lambda **kw: pytest.fail("unguarded kill"))
    popen = swe_bash.subprocess.Popen

    def check_env(*args, **kwargs):
        assert kwargs["env"] == swe_bash._bash_env()
        assert "ANTON_PRIVATE_TEST" not in kwargs["env"]
        return popen(*args, **kwargs)

    monkeypatch.setattr(swe_bash.subprocess, "Popen", check_env)
    for command in ('kill "$(cat worker.pid)"', "cat worker.pid | xargs kill"):
        _, outcome, _ = await swe_bash._execute_swe_bash_on_state(state, {"command": command})
        assert outcome.reason == "self_kill_blocked" and "PID 400" in outcome.content


def test_pid_probe_streams_filters_without_running_the_kill(tmp_path):
    from anton.core.tools.swe_bash import _EXACT_BUFFER_BYTES, check_self_kill_guard

    rows = "other 733\n" * (_EXACT_BUFFER_BYTES // 10 + 1) + "worker 400\n"
    (tmp_path / "workers").write_text(rows)
    options = dict(cwd=tmp_path, protected_pids={400}, ancestor_procs={})
    command = "cat workers | grep worker | awk '{print $2}' | xargs kill"
    assert "PID 400" in check_self_kill_guard(command, **options)
    assert check_self_kill_guard("kill $(cat workers)", **options) is None
    assert check_self_kill_guard("echo 'kill $(sort -o out workers)'", **options) is None
    assert check_self_kill_guard("sort -o out workers | xargs kill", **options) is None
    assert not (tmp_path / "out").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["Write output.txt", "Save the result to reports/results.csv."])
async def test_short_qa_recognizes_relative_output_in_prompt(tmp_path, prompt):
    from anton.core.session import ChatSession

    session = SimpleNamespace(
        _swe_bash_state=SweBashState.create(tmp_path),
        _extract_swe_original_task_prompt=lambda history: prompt,
        _ensure_swe_workspace_guard=AsyncMock(return_value=None),
    )
    await ChatSession._run_swe_qa_breaker(
        session, turn_rounds=2, diff_info={"has_changes": True}, elapsed_s=1, budget_s=1800,
    )
    session._ensure_swe_workspace_guard.assert_awaited_once_with(prompt)


def test_relative_deliverables_do_not_treat_inputs_or_versions_as_outputs(tmp_path):
    from anton.core.tools.swe_bash import extract_required_deliverable_paths

    prompt = "Write ./output.txt from input.csv. Save the result to reports/results.csv."
    assert extract_required_deliverable_paths(prompt, tmp_path) == [
        tmp_path / "output.txt", tmp_path / "reports/results.csv",
    ]
    for prompt in (
        "Do not write old.txt", "Write a summary of input.csv", "Update to v2.1",
        "Save data from https://example.org/input.csv", "Write a call to read_csv()",
    ):
        assert extract_required_deliverable_paths(prompt, tmp_path) == []


def test_v33_named_deliverables_get_blind_qa_on_short_runs():
    from anton.core.tools.swe_bash import should_run_swe_qa_breaker

    short = {
        "qa_runs": 0, "turn_rounds": 14, "elapsed_s": 200.0, "budget_s": 1800.0,
        "has_prompt": True, "has_modified_files": True, "peak_prompt_tokens": 20_000,
    }
    # Unchanged default: a short, cheap run with no named outputs still skips.
    assert should_run_swe_qa_breaker(**short) == (False, "below_min_complexity")
    # The instruction named its output files, so complexity alone no longer gates QA.
    assert should_run_swe_qa_breaker(**short, has_explicit_deliverables=True) == (True, "")

    # Time gates still win over the new signal.
    late = dict(short, elapsed_s=1500.0)
    assert should_run_swe_qa_breaker(**late, has_explicit_deliverables=True) == (
        False,
        "elapsed_over_70pct",
    )
    thin = dict(short, elapsed_s=1700.0, budget_s=1800.0)
    assert should_run_swe_qa_breaker(**thin, has_explicit_deliverables=True)[0] is False
    assert should_run_swe_qa_breaker(
        qa_runs=1, turn_rounds=14, elapsed_s=200.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=True, has_explicit_deliverables=True,
    ) == (False, "already_ran")
    assert should_run_swe_qa_breaker(
        qa_runs=0, turn_rounds=14, elapsed_s=200.0, budget_s=1800.0,
        has_prompt=True, has_modified_files=False, has_explicit_deliverables=True,
    ) == (False, "no_modified_files")


def test_v33_contract_keeps_agent_on_the_stated_spec(tmp_path):
    from anton.core.tools.swe_bash import (
        build_swe_qa_system_prompt,
        build_swe_system_prompt,
    )

    sys_prompt = build_swe_system_prompt(tmp_path)
    # Reference implementation in the workspace is the contract, not a starting point.
    assert "in the workspace is the contract" in sys_prompt
    assert "a benchmark you chose yourself" in sys_prompt
    # prepare_finish asks for a check of the instruction's own strings.
    from anton.core.tools.swe_bash import SWE_PREPARE_FINISH_TOOL

    verify = SWE_PREPARE_FINISH_TOOL.input_schema["properties"]["verify_command"]["description"]
    assert "not your own restatement" in verify

    qa_prompt = build_swe_qa_system_prompt()
    assert "literal wording, not a paraphrase" in qa_prompt
    assert "is a FAIL" in qa_prompt


def test_v33_dataset_download_gets_one_note_per_turn(tmp_path, monkeypatch):
    import asyncio

    from anton.core.tools import swe_bash

    note = swe_bash.SWE_DATA_DOWNLOAD_NOTE
    _fetches_dataset = swe_bash._fetches_dataset

    # What counts as fetching a dataset.
    assert _fetches_dataset("curl -sS -O https://example.org/mnist/t10k-images-idx3-ubyte.gz")
    assert _fetches_dataset("wget https://example.org/data/train.csv -O /tmp/train.csv")
    assert _fetches_dataset("python3 -c 'datasets.MNIST(\"/tmp\", download=True)'")
    assert _fetches_dataset("python - <<'PY'\nload_dataset('example')\nPY")
    assert _fetches_dataset("python -c 'requests.get(\"https://example.org/data.csv\")'")
    assert not _fetches_dataset("cat > run.py <<'PY'\nload_dataset('example')\nPY")
    assert not _fetches_dataset("python -c 'print(\"load_dataset()\")'")
    assert not _fetches_dataset("python -c 'cache.get(\"https://example.org/data.csv\")'")
    assert not _fetches_dataset("true || curl https://example.org/data.csv")
    assert not _fetches_dataset("echo curl https://example.org/data.csv")
    assert not _fetches_dataset("curl -sI https://example.org/data.csv")
    assert not _fetches_dataset("echo ok # wget https://example.org/data.csv")
    assert not _fetches_dataset("curl -sI https://example.org/")
    assert not _fetches_dataset("pip install numpy")
    assert not _fetches_dataset("cat /app/data.csv.gz | gunzip | head")

    st = swe_bash.SweBashState(cwd=tmp_path, initial_cwd=tmp_path)
    st.reset_turn_pacing(started_monotonic=0.0)

    def run(cmd: str) -> str:
        _, outcome, _ = asyncio.run(swe_bash._execute_swe_bash_on_state(st, {"command": cmd}))
        return outcome.content

    # Use a local stand-in so success and failure exercise the real shell without a network.
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/sh\nexit 1\n')
    curl.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    assert note not in run("printf '%s' 'load_dataset()' > example.py")
    assert note not in run("curl https://example.org/data.csv")
    assert not st.data_download_note_emitted
    curl.write_text('#!/bin/sh\nexit 0\n')
    first = run("curl -sS -O https://example.org/mnist/t10k-images-idx3-ubyte.gz")
    assert note in first
    second = run("curl https://example.org/data.csv")
    assert note not in second
    st.reset_turn_pacing(started_monotonic=0.0)
    assert st.data_download_note_emitted is False
