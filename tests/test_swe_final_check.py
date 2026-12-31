"""The blind check before a SWE run finishes: when it runs, for how long, and that a fix is checked again."""

from __future__ import annotations

import pytest

from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.settings import CoreSettings
from anton.core.tools.swe_bash import (
    AGENT_TIMEOUT_ENV,
    SWE_TOOL_ALLOWLIST,
    compute_swe_qa_budget,
    should_run_swe_qa_breaker,
)
from anton.workspace import Workspace
from tests.conftest import make_mock_llm

FAILING = ("bash", {"command": "grep -qx 42 answer.txt || { echo want 42; exit 1; }"})


@pytest.fixture(autouse=True)
def no_limit(monkeypatch):
    monkeypatch.delenv(AGENT_TIMEOUT_ENV, raising=False)


def test_the_time_for_the_check_follows_the_work_and_the_known_limit():
    assert compute_swe_qa_budget(30.0, 0.0) == 180.0
    assert compute_swe_qa_budget(600.0, 0.0) == 300.0
    assert compute_swe_qa_budget(7200.0, 0.0) == 480.0
    assert compute_swe_qa_budget(500.0, 900.0) == 100.0
    assert compute_swe_qa_budget(1000.0, 900.0) == 0.0


def test_a_second_check_needs_a_failed_first_one():
    run = dict(turn_rounds=9, elapsed_s=60.0, budget_s=0.0, has_prompt=True, has_modified_files=True)
    assert should_run_swe_qa_breaker(qa_runs=1, **run) == (False, "already_ran")
    assert should_run_swe_qa_breaker(qa_runs=1, last_run_failed=True, **run) == (True, "")
    assert should_run_swe_qa_breaker(qa_runs=2, last_run_failed=True, **run) == (False, "already_ran")


async def _run(tmp_path, solver, checker):
    """Drive the real `turn_stream`; a step is a tool call or a text. Returns what each side was shown."""
    steps = {"solver": list(solver), "checker": list(checker)}
    seen = {"solver": [], "checker": []}

    async def plan_stream(*, messages, tools=None, **_):
        side = "checker" if [t["name"] for t in tools or []] == ["bash"] else "solver"
        seen[side].append(str(messages[-1]["content"]))
        step = steps[side].pop(0) if steps[side] else "Done."
        call = [] if isinstance(step, str) else [ToolCall(id=f"{side}{len(seen[side])}", name=step[0], input=step[1])]
        yield StreamComplete(
            response=LLMResponse(
                content="" if call else step, tool_calls=call, usage=Usage(),
                stop_reason="tool_use" if call else "end_turn",
            )
        )

    llm = make_mock_llm()
    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(
        llm_client=llm, settings=CoreSettings(), workspace=Workspace(tmp_path), swe_mode=True,
        tool_allowlist=SWE_TOOL_ALLOWLIST, background_memory=False,
    ))
    async for _ in session.turn_stream("Write the answer to answer.txt"):
        pass
    return seen, steps


async def test_a_fix_is_checked_again_and_a_pass_ends_the_turn(tmp_path):
    finish = ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})
    seen, left = await _run(
        tmp_path,
        [("bash", {"command": "echo 41 > answer.txt"}), finish, ("bash", {"command": "echo 42 > answer.txt"}), finish],
        [FAILING, "Wrong value.\nQA_RESULT: FAIL", FAILING, "All good.\nQA_RESULT: PASS"],
    )
    assert "want 42" in seen["solver"][2] and "Wrong value." in seen["solver"][2]
    assert left == {"solver": [], "checker": []}
    assert (tmp_path / "answer.txt").read_text() == "42\n"


async def test_the_turn_ends_after_two_failed_checks(tmp_path):
    finish = ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})
    edit = ("bash", {"command": "echo 41 >> answer.txt"})
    seen, left = await _run(
        tmp_path, [edit, finish, edit, finish, edit, finish], [FAILING, "QA_RESULT: FAIL"] * 4,
    )
    assert len(seen["checker"]) == 4
    assert left["solver"] == []


async def test_the_check_leaves_the_work_as_it_was(tmp_path):
    await _run(
        tmp_path,
        [("bash", {"command": "echo 42 > answer.txt"}), ("prepare_finish", {"summary": "done"})],
        [("bash", {"command": "echo broken > answer.txt; touch extra"}), "QA_RESULT: PASS"],
    )
    assert (tmp_path / "answer.txt").read_text() == "42\n"
    assert not (tmp_path / "extra").exists()


async def test_a_fix_is_checked_again_when_the_turn_ends_with_plain_text(tmp_path):
    look = ("bash", {"command": "cat answer.txt"})
    seen, left = await _run(
        tmp_path,
        [("bash", {"command": "echo 41 > answer.txt"}), look, "Done.",
         ("bash", {"command": "echo 42 > answer.txt"}), look, "Done."],
        [FAILING, "QA_RESULT: FAIL", FAILING, "QA_RESULT: PASS"],
    )
    assert "want 42" in seen["solver"][3]
    assert left == {"solver": [], "checker": []}


async def test_work_left_as_it_was_is_not_checked_twice(tmp_path):
    finish = ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})
    seen, _ = await _run(
        tmp_path, [("bash", {"command": "echo 41 > answer.txt"}), finish, finish], [FAILING, "QA_RESULT: FAIL"] * 2,
    )
    assert len(seen["checker"]) == 2 and len(seen["solver"]) == 3


async def test_a_check_script_killed_for_time_is_no_proof(tmp_path, monkeypatch):
    monkeypatch.setattr("anton.core.tools.swe_bash.QA_BASH_MAX_TIMEOUT_S", 5)
    slow = ("bash", {"command": "echo working; sleep 20 # /tmp/.anton_qa_test.sh"})
    seen, _ = await _run(
        tmp_path,
        [("bash", {"command": "echo 42 > answer.txt"}), ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})],
        [slow, "I ran out of time."],
    )
    assert len(seen["checker"]) == 2 and len(seen["solver"]) == 2


async def test_the_solver_hears_about_a_file_the_check_broke_for_good(tmp_path, monkeypatch):
    monkeypatch.setattr("anton.core.tools.swe_bash._QA_MAX_BLOB_FILE_BYTES", 10)
    seen, _ = await _run(
        tmp_path,
        [("bash", {"command": "seq 100 > answer.txt"}), ("prepare_finish", {"summary": "done"}), "Done."],
        [("bash", {"command": "echo broken > answer.txt"}), "QA_RESULT: PASS"],
    )
    assert "could not restore" in seen["solver"][2] and "answer.txt" in seen["solver"][2]


async def test_a_fail_report_counts_when_the_command_hid_its_exit_code(tmp_path):
    hidden = ("bash", {"command": "(grep -qx 42 answer.txt || echo too small) | tail -1"})
    finish = ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})
    seen, _ = await _run(
        tmp_path, [("bash", {"command": "echo 41 > answer.txt"}), finish, "Done."],
        [hidden, "The answer is 41, not 42.\nQA_RESULT: FAIL"],
    )
    assert "The answer is 41, not 42." in seen["solver"][2]


async def test_a_fail_report_without_any_command_is_ignored(tmp_path):
    finish = ("prepare_finish", {"summary": "done", "verify_command": "test -s answer.txt"})
    seen, _ = await _run(tmp_path, [("bash", {"command": "echo 42 > answer.txt"}), finish], ["QA_RESULT: FAIL"])
    assert len(seen["solver"]) == 2
