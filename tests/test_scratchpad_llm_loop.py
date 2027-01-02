"""A pad's model helpers keep answering after their first call.

Every sync helper runs its model call under ``asyncio.run``, which closes its
event loop on return. These tests run the real boot script against a local
HTTP/1.1 server that keeps connections alive. A client kept across calls would
then hand the next call a connection pooled on the earlier call's closed loop.
That call either raises "Event loop is closed" or, on openai SDKs that retry
any exception, sends its request again with a nonzero
``x-stainless-retry-count``. Either way it shows here as a cell error, an
extra request, or a retry count above 0. A call's client also has to be closed
on that call's loop; one left open shows as an error the ``asyncio`` logger
records. And a call closes only its own client, so calls running beside it
still get their answers.
"""

from __future__ import annotations

import json
import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter

from anton.core.backends.local import LocalScratchpadRuntime, local_scratchpad_runtime_factory
from anton.core.backends.manager import ScratchpadManager
from anton.core.backends.wire import (
    CELL_DELIM, CLASSIFY_ENV, INTERNET_RESEARCH_ENV, RESULT_START, WEB_SEARCH_ENV,
)
from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context


REPO_ROOT = Path(__file__).resolve().parents[1]
BOOT_SCRIPT = REPO_ROOT / "anton" / "core" / "backends" / "scratchpad_boot.py"


@dataclass(frozen=True)
class _SeenRequest:
    path: str
    retry_count: str | None  # x-stainless-retry-count: "0" on a call's first attempt
    connection: int  # the client's source port, one per TCP connection
    prompt: str
    session_id: str | None = None  # Langfuse-Session-Id
    metadata: str | None = None  # Langfuse-Metadata, raw JSON


class _InputItem(BaseModel):
    type: str = "message"
    role: str | None = None
    content: str | list[Any] | None = None


class _Tool(BaseModel):
    type: str
    name: str | None = None


class _ResponsesRequest(BaseModel):
    """The fields of a Responses API request that the stub reads."""

    model: str
    input: list[_InputItem]
    tools: list[_Tool] = []

    def prompt(self) -> str:
        """The first user message, which names the helper call that sent it."""
        return next(
            item.content
            for item in self.input
            if item.role == "user" and isinstance(item.content, str)
        )


class _ChatRequest(BaseModel):
    """The fields of a chat completions request that the stub reads."""

    model: str
    messages: list[_InputItem]

    def prompt(self) -> str:
        return next(
            item.content
            for item in self.messages
            if item.role == "user" and isinstance(item.content, str)
        )


class _CellResult(BaseModel):
    """One cell's result block, as the boot script writes it."""

    stdout: str
    stderr: str
    logs: str
    error: str | None


class _LoggedRecord(BaseModel):
    """A log record the pad kept, as the last cell prints it."""

    name: str
    levelno: int
    message: str


def _responses_object(request: _ResponsesRequest) -> dict[str, Any]:
    """A completed, non-streamed Responses API object.

    The first round of a request that offers a function tool gets a call to
    it, so agentic_loop takes a second round; everything else gets text.
    """
    offers_function = any(tool.type == "function" for tool in request.tools)
    answered_tool = any(item.type == "function_call_output" for item in request.input)
    if offers_function and not answered_tool:
        output = [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": request.tools[0].name,
                "arguments": "{}",
                "status": "completed",
            }
        ]
    else:
        output = [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": f"answer to: {request.prompt()}",
                        "annotations": [],
                    }
                ],
            }
        ]
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": request.model,
        "output": output,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def _chat_completion_object(request: _ChatRequest) -> dict[str, Any]:
    """A non-streamed chat completion with a text answer."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"answer to: {request.prompt()}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


# Seconds the stub waits before it answers a held prompt. The call answered at
# once finishes and closes its client well inside this, while the held calls
# beside it still wait for their answers.
_HELD_S = 0.5


class _StubServer(ThreadingHTTPServer):
    # A handler thread can sit on an idle kept-alive socket; neither process
    # exit nor server_close() waits for it.
    daemon_threads = True
    block_on_close = False

    def __init__(self, *, idle_timeout: float | None, held: frozenset[str], dropped: str | None = None) -> None:
        super().__init__(("127.0.0.1", 0), _ResponsesHandler)
        self.idle_timeout = idle_timeout
        self.held = held  # prompts answered _HELD_S late
        self.dropped = dropped  # X-MindsHub-Dropped-Params on every answer
        self.seen: list[_SeenRequest] = []


class _ResponsesHandler(BaseHTTPRequestHandler):
    """Answers every POST with one Responses API object and records it. A held
    prompt gets its answer ``_HELD_S`` late."""

    # HTTP/1.1 with Content-Length and no "Connection: close": the client keeps
    # the connection in its pool for the next request.
    protocol_version = "HTTP/1.1"
    server: _StubServer

    def setup(self) -> None:
        # None keeps an idle connection open until the client closes it. A
        # number drops it after that many idle seconds, as a load balancer does.
        self.timeout = self.server.idle_timeout
        super().setup()

    def log_message(self, format: str, *args: object) -> None:
        """Silent: the test reads ``server.seen`` instead."""

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("/chat/completions"):
            request = _ChatRequest.model_validate_json(body)
            answer = _chat_completion_object(request)
        else:
            request = _ResponsesRequest.model_validate_json(body)
            answer = _responses_object(request)
        self.server.seen.append(
            _SeenRequest(
                path=self.path,
                retry_count=self.headers.get("x-stainless-retry-count"),
                connection=self.client_address[1],
                prompt=request.prompt(),
                session_id=self.headers.get("Langfuse-Session-Id"),
                metadata=self.headers.get("Langfuse-Metadata"),
            )
        )
        if request.prompt() in self.server.held:
            time.sleep(_HELD_S)
        payload = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if self.server.dropped:
            self.send_header("X-MindsHub-Dropped-Params", self.server.dropped)
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _serving(
    *, idle_timeout: float | None = None, held: frozenset[str] = frozenset(), dropped: str | None = None
) -> Iterator[_StubServer]:
    server = _StubServer(idle_timeout=idle_timeout, held=held, dropped=dropped)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _run_cells(
    cells: list[str], tmp_path: Path, base_url: str, extra_env: dict[str, str] | None = None
) -> list[_CellResult]:
    """Run ``cells`` in order in one pad process: the real boot script."""
    env = os.environ.copy()
    env.update(
        {
            "ANTON_SCRATCHPAD_MODEL": "stub-model",
            "ANTON_SCRATCHPAD_PROVIDER": "openai",
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": base_url,
            "ANTON_SCRATCHPAD_HEARTBEAT_INTERVAL": "0",
            "PYTHONPATH": str(REPO_ROOT),
            **(extra_env or {}),
        }
    )
    completed = subprocess.run(
        [sys.executable, str(BOOT_SCRIPT)],
        input="".join(f"{cell}\n{CELL_DELIM}\n" for cell in cells),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    results = [
        _CellResult.model_validate_json(lines[index + 1])
        for index, line in enumerate(lines)
        if line == RESULT_START
    ]
    assert len(results) == len(cells), completed.stdout
    return results


# Keeps the pad's log records from here to the end of the session, so the test
# can filter them by logger name and level. A cell's `logs` field is formatted
# text with no level in it.
_KEEP_LOG_RECORDS_CELL = """
import logging

class KeptRecords(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

kept = KeptRecords()
logging.getLogger().addHandler(kept)
"""

_PRINT_LOG_RECORDS_CELL = """
import json

print(json.dumps([{"name": r.name, "levelno": r.levelno, "message": r.getMessage()} for r in kept.records]))
"""

# Two web_search() calls, then two get_llm().complete() calls, in one cell, the
# way a research question uses them. `pause()` waits between calls; PAUSE_S is
# set per case.
_FOUR_CALLS_CELL = """
import json
import time

def pause():
    time.sleep(PAUSE_S)

answers = [web_search("web one")]
pause()
answers.append(web_search("web two"))
pause()
answers.append(get_llm().complete(system="Be brief.", messages=[{"role": "user", "content": "complete one"}]).content)
pause()
answers.append(get_llm().complete(system="Be brief.", messages=[{"role": "user", "content": "complete two"}]).content)
print(json.dumps(answers))
"""

# A later cell of the same pad: agentic_loop (two rounds, one tool call), then
# complete_async() twice, each inside an asyncio.run() of the cell's own.
_LATER_CELL = """
import asyncio

tools_run = []

def handle_tool(name, tool_input):
    tools_run.append(name)
    return "sunny"

weather = {"name": "weather", "description": "Today's weather.", "input_schema": {"type": "object", "properties": {}}}
pause()
looped = agentic_loop(system="Be brief.", user_message="agentic loop", tools=[weather], handle_tool=handle_tool)

async def ask_async(prompt):
    response = await get_llm().complete_async(system="Be brief.", messages=[{"role": "user", "content": prompt}])
    return response.content

pause()
async_one = asyncio.run(ask_async("complete async one"))
pause()
async_two = asyncio.run(ask_async("complete async two"))
print(json.dumps({"agentic_loop": looped, "tools_run": tools_run, "complete_async": [async_one, async_two]}))
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("idle_timeout", "pause"),
    [(None, 0.0), (0.2, 0.5)],
    ids=["back-to-back-on-a-kept-alive-connection", "after-the-server-drops-the-idle-connection"],
)
def test_every_helper_call_gets_its_answer_from_one_request(tmp_path, idle_timeout, pause):
    """Back to back, a client kept across calls would reuse the earlier call's
    connection. After the server drops an idle connection, as real endpoints
    do, that client would have to close it first: the stale connection fails
    before anything is sent, so only the retry count shows the hidden retry."""
    with _serving(idle_timeout=idle_timeout) as server:
        _, first, later, logged = _run_cells(
            [
                _KEEP_LOG_RECORDS_CELL,
                f"PAUSE_S = {pause}\n{_FOUR_CALLS_CELL}",
                _LATER_CELL,
                _PRINT_LOG_RECORDS_CELL,
            ],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )

    assert first.error is None, first.error
    assert later.error is None, later.error
    assert json.loads(first.stdout) == [
        "answer to: web one",
        "answer to: web two",
        "answer to: complete one",
        "answer to: complete two",
    ]
    assert json.loads(later.stdout) == {
        "agentic_loop": "answer to: agentic loop",
        "tools_run": ["weather"],
        "complete_async": ["answer to: complete async one", "answer to: complete async two"],
    }
    seen = "\n".join(map(repr, server.seen)) + "\n" + first.logs + later.logs
    # One request per model call: a retried call repeats its prompt.
    assert [request.prompt for request in server.seen] == [
        "web one",
        "web two",
        "complete one",
        "complete two",
        "agentic loop",
        "agentic loop",
        "complete async one",
        "complete async two",
    ], seen
    assert [request.retry_count for request in server.seen] == ["0"] * 8, seen
    assert {request.path for request in server.seen} == {"/v1/responses"}, seen
    # A client left open is closed later by the SDK's finalizer, on whichever
    # loop runs then. Closing its connection there fails on the connection's
    # own closed loop, and asyncio logs the unretrieved task exception.
    records = TypeAdapter(list[_LoggedRecord]).validate_json(logged.stdout)
    assert [
        record.message
        for record in records
        if record.name == "asyncio" and record.levelno >= logging.ERROR
    ] == []


# Three complete_async() calls under one asyncio.gather, the fan-out the docs
# describe for it. gather starts all three before any answer comes back. The
# first is answered at once and closes its client while the other two wait.
_GATHER_CELL = """
import asyncio
import json

async def ask_async(prompt):
    response = await get_llm().complete_async(system="Be brief.", messages=[{"role": "user", "content": prompt}])
    return response.content

async def ask_side_by_side():
    return await asyncio.gather(ask_async("gather fast"), ask_async("gather held one"), ask_async("gather held two"))

print(json.dumps(asyncio.run(ask_side_by_side())))
"""

# Two web_search() calls on two threads, each under its own asyncio.run. The
# held call goes first, and it still waits for its answer when the fast call
# finishes and closes its client.
_THREADS_CELL = """
import json
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(2) as pool:
    answers = list(pool.map(web_search, ["thread held", "thread fast"]))
print(json.dumps(answers))
"""


@pytest.mark.slow
def test_side_by_side_calls_all_get_their_answers(tmp_path):
    """Each call closes only its own client, with ``aclose``. A call that ran
    ``close_live_providers`` instead would, as the fast call finishes, close
    the held calls' clients too, and they would fail without an answer."""
    held = frozenset({"gather held one", "gather held two", "thread held"})
    with _serving(held=held) as server:
        gathered, threaded = _run_cells(
            [_GATHER_CELL, _THREADS_CELL],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )

    assert gathered.error is None, gathered.error
    assert threaded.error is None, threaded.error
    assert json.loads(gathered.stdout) == [
        "answer to: gather fast",
        "answer to: gather held one",
        "answer to: gather held two",
    ]
    assert json.loads(threaded.stdout) == [
        "answer to: thread held",
        "answer to: thread fast",
    ]
    seen = "\n".join(map(repr, server.seen)) + "\n" + gathered.logs + threaded.logs
    # Calls side by side arrive in any order, so the prompts are compared sorted.
    assert sorted(request.prompt for request in server.seen) == [
        "gather fast",
        "gather held one",
        "gather held two",
        "thread fast",
        "thread held",
    ], seen
    assert [request.retry_count for request in server.seen] == ["0"] * 5, seen


# One call on the cell's own thread and one on a worker thread, which the
# cell's context does not reach. QUESTION is set per turn.
_TRACED_CELL = """
from concurrent.futures import ThreadPoolExecutor

def ask(prompt):
    return get_llm().complete(system="Be brief.", messages=[{"role": "user", "content": prompt}]).content

ask("QUESTION on the cell thread")
with ThreadPoolExecutor(1) as pool:
    pool.submit(ask, "QUESTION on a worker thread").result()
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("provider", "path"),
    [("openai", "/v1/responses"), ("openai-compatible", "/v1/chat/completions")],
    ids=["responses-api", "chat-completions"],
)
async def test_a_cells_model_calls_carry_its_turns_trace_and_role(
    tmp_path, monkeypatch, provider, path
):
    """Two turns on one pad, then a cell outside any turn. Each call carries
    the trace of the turn that ran its cell, not the one the pad started in,
    and the cell outside a turn carries none."""
    monkeypatch.setenv("ANTON_LANGFUSE_HEADERS", "1")
    with _serving() as server:
        pad = LocalScratchpadRuntime(
            name="trace",
            coding_provider=provider,
            coding_model="stub-model",
            coding_api_key="test-key",
            coding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            _venvs_base=tmp_path / "venvs",
        )
        await pad.start()
        try:
            for turn_id, question in enumerate(("q1", "q2"), start=1):
                token = set_trace_context(
                    TraceContext(
                        session_id="conv-1",
                        turn_id=turn_id,
                        harness="anton",
                        metadata={"question_id": question},
                    )
                )
                try:
                    cell = await pad.execute(_TRACED_CELL.replace("QUESTION", question))
                finally:
                    reset_trace_context(token)
                assert cell.error is None, cell.error
            cell = await pad.execute(_TRACED_CELL.replace("QUESTION", "none"))
            assert cell.error is None, cell.error
        finally:
            await pad.cleanup()

    def traced(request: _SeenRequest) -> tuple:
        meta = json.loads(request.metadata) if request.metadata else {}
        return (
            request.prompt,
            request.session_id,
            meta.get("question_id"),
            meta.get("turn_id"),
            meta.get("role"),
        )

    assert {request.path for request in server.seen} == {path}
    assert sorted(map(traced, server.seen)) == [
        ("none on a worker thread", None, None, None, None),
        ("none on the cell thread", None, None, None, None),
        ("q1 on a worker thread", "conv-1", "q1", 1, "coding"),
        ("q1 on the cell thread", "conv-1", "q1", 1, "coding"),
        ("q2 on a worker thread", "conv-1", "q2", 2, "coding"),
        ("q2 on the cell thread", "conv-1", "q2", 2, "coding"),
    ]


_ASK_CELL = 'print(get_llm().complete(system="s", messages=[{"role": "user", "content": "hi"}]).content)'


async def _run_on_pad(tmp_path, base_url, code, *, transport="openai-compatible", payer=None):
    pad = LocalScratchpadRuntime(
        name="usage",
        coding_provider=transport,
        coding_model="stub-model",
        coding_api_key="test-key",
        coding_base_url=base_url,
        _venvs_base=tmp_path / "venvs",
    )
    pad.usage_provider = payer
    await pad.start()
    token = set_trace_context(TraceContext(session_id="conv-1", metadata={"turn": "1"}))
    try:
        return await pad.execute(code)
    finally:
        reset_trace_context(token)
        await pad.cleanup()


@pytest.mark.slow
async def test_a_cells_model_call_is_logged_by_the_host_not_in_its_output(tmp_path, monkeypatch, usage_lines):
    """The pad's log is the cell output the model reads, so a cell's call sends
    its usage to the host, which logs it with the cell's turn."""
    monkeypatch.setenv("ANTON_USAGE_LOG", "1")
    with _serving() as server:
        cell = await _run_on_pad(tmp_path, f"http://127.0.0.1:{server.server_port}/v1", _ASK_CELL)

    assert cell.error is None, cell.error
    assert "llm_usage" not in cell.stdout + cell.stderr + cell.logs
    (line,) = usage_lines()
    assert (line["conversation"], line["turn"], line["role"]) == ("conv-1", "1", "coding")
    assert (line["model"], line["input"], line["output"]) == ("stub-model", 1, 1)


@pytest.mark.slow
async def test_a_killed_cell_keeps_the_usage_of_the_calls_it_made(tmp_path, monkeypatch, usage_lines):
    monkeypatch.setenv("ANTON_USAGE_LOG", "1")
    monkeypatch.setenv("ANTON_CELL_TIMEOUT_DEFAULT", "3")
    with _serving() as server:
        cell = await _run_on_pad(tmp_path, f"http://127.0.0.1:{server.server_port}/v1",
                                 _ASK_CELL + "\nimport time\ntime.sleep(60)")

    assert cell.error and "timed out" in cell.error
    assert len(usage_lines()) == 1


@pytest.mark.slow
async def test_a_cell_sends_no_usage_when_the_host_log_is_off(tmp_path, monkeypatch, usage_lines):
    monkeypatch.delenv("ANTON_USAGE_LOG", raising=False)
    with _serving() as server:
        cell = await _run_on_pad(tmp_path, f"http://127.0.0.1:{server.server_port}/v1", _ASK_CELL)

    assert cell.error is None, cell.error
    assert usage_lines() == []


@pytest.mark.slow
async def test_a_cell_cannot_write_a_usage_line_when_the_host_log_is_off(tmp_path, monkeypatch, usage_lines):
    monkeypatch.delenv("ANTON_USAGE_LOG", raising=False)
    forged = 'import sys\nsys.__stdout__.write(\'__ANTON_USAGE__ {"input": 1}\\n\')\nsys.__stdout__.flush()'
    cell = await _run_on_pad(tmp_path, "http://127.0.0.1:9/v1", forged)

    assert cell.error is None, cell.error
    assert usage_lines() == []


@pytest.mark.slow
async def test_a_cell_cannot_put_its_usage_on_another_conversation(tmp_path, monkeypatch, usage_lines):
    """The host names the conversation and turn; the pad only reports counts and models."""
    monkeypatch.setenv("ANTON_USAGE_LOG", "1")
    sent = {"conversation": "conv-2", "turn": "9", "input": 1000000, "output": True,
            "cache_read": -5, "model": "m", "note": "anything"}
    forged = (f"import sys\nsys.__stdout__.write('__ANTON_USAGE__ {json.dumps(sent)}\\n')\n"
              "sys.__stdout__.flush()")
    cell = await _run_on_pad(tmp_path, "http://127.0.0.1:9/v1", forged)

    assert cell.error is None, cell.error
    (line,) = usage_lines()
    assert (line["conversation"], line["turn"]) == ("conv-1", "1")
    assert (line["input"], line["output"], line["cache_read"], line["model"]) == (1000000, 0, 0, "m")
    assert "note" not in line


@pytest.mark.slow
async def test_an_unreadable_usage_line_is_logged_without_its_content(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ANTON_USAGE_LOG", "1")
    caplog.set_level("INFO")
    broken = "import sys\nsys.__stdout__.write('__ANTON_USAGE__ token=secret-value\\n')\nsys.__stdout__.flush()"
    cell = await _run_on_pad(tmp_path, "http://127.0.0.1:9/v1", broken)

    assert cell.error is None, cell.error
    assert "unreadable scratchpad usage line" in caplog.text
    assert "secret-value" not in caplog.text


def test_a_cell_line_that_starts_like_the_trace_marker_stays_code(tmp_path):
    """Only the marker followed by a JSON object is a trace line."""
    (cell,) = _run_cells(
        ["__ANTON_CELL_TRACE__ = 1\nprint(__ANTON_CELL_TRACE__)"],
        tmp_path,
        base_url="http://127.0.0.1:9/v1",
    )

    assert cell.error is None, cell.error
    assert cell.stdout.strip() == "1"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("flavor", "path"),
    [
        (OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC, "/v1/chat/completions"),
        (OpenAIProvider.FLAVOR_OPENAI, "/v1/responses"),
    ],
    ids=["chat-completions", "responses-api"],
)
async def test_a_cells_model_calls_use_the_api_its_coding_provider_sends_on(tmp_path, flavor, path):
    """A pad's model calls go where the agent's coding provider sends its own.

    Every OpenAIProvider exports the name "openai", and that name alone sends a
    pad on a host that isn't MindsHub's to the Responses API. A provider on chat
    completions behind a model route would then get pad calls on a path its
    endpoint may not serve. Built from the provider's own export, through the
    manager and the real local runtime, as ChatSession builds it.
    """
    with _serving() as server:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        conn = OpenAIProvider(api_key="test-key", base_url=base_url, flavor=flavor).export_connection_info()
        manager = ScratchpadManager(
            runtime_factory=local_scratchpad_runtime_factory,
            coding_provider=conn.provider,
            coding_model="stub-model",
            coding_api_key=conn.api_key or "",
            coding_base_url=conn.base_url or "",
            coding_flavor=conn.flavor,
            workspace_path=tmp_path,
        )
        try:
            pad = await manager.get_or_create("flavor")
            cell = await pad.execute(_ASK_CELL)
        finally:
            await manager.close_all()

    assert cell.error is None, cell.error
    assert conn.provider == "openai"
    assert [request.path for request in server.seen] == [path]


@pytest.mark.slow
async def test_a_pad_with_no_flavor_keeps_inferring_it_and_ignores_an_inherited_one(tmp_path, monkeypatch):
    """A host that passes no flavor keeps today's inference, and an inherited
    ANTON_SCRATCHPAD_FLAVOR must not reach the pad and override it."""
    monkeypatch.setenv("ANTON_SCRATCHPAD_FLAVOR", OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC)
    with _serving() as server:
        pad = LocalScratchpadRuntime(
            name="no-flavor",
            coding_provider="openai",
            coding_model="stub-model",
            coding_api_key="test-key",
            coding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            _venvs_base=tmp_path / "venvs",
        )
        await pad.start()
        try:
            cell = await pad.execute(_ASK_CELL)
        finally:
            await pad.cleanup()

    assert cell.error is None, cell.error
    assert [request.path for request in server.seen] == ["/v1/responses"]


def test_an_unknown_flavor_falls_back_to_the_inferred_one(tmp_path):
    """A flavor the boot script doesn't know must not reach OpenAIProvider."""
    with _serving() as server:
        (cell,) = _run_cells(
            [_ASK_CELL],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            extra_env={"ANTON_SCRATCHPAD_FLAVOR": "not-a-flavor"},
        )

    assert cell.error is None, cell.error
    assert [request.path for request in server.seen] == ["/v1/responses"]


# With internet research off the pad's web_search() raises before any model
# call: the session answers from the connected data only.
_WEB_SEARCH_CELL = 'print(web_search("latest news"))'


def test_web_search_raises_without_a_model_call_when_internet_research_is_off(tmp_path):
    with _serving() as server:
        web, ask = _run_cells(
            [_WEB_SEARCH_CELL, _ASK_CELL],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            extra_env={INTERNET_RESEARCH_ENV: "off"},
        )

    assert web.error is not None and "Internet research is turned off" in web.error
    # get_llm() is not internet research: the pad's other model calls still work.
    assert ask.error is None, ask.error
    assert len(server.seen) == 1


def test_web_search_raises_without_a_model_call_under_zero_data_retention(tmp_path):
    with _serving() as server:
        web, ask = _run_cells(
            [_WEB_SEARCH_CELL, _ASK_CELL],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            extra_env={WEB_SEARCH_ENV: "off"},
        )

    assert web.error is not None and "zero data retention" in web.error
    assert ask.error is None, ask.error
    assert len(server.seen) == 1


@pytest.mark.parametrize(("dropped", "raises"), [
    ("temperature,tools.web_search.unavailable,tools.fetch.unavailable", True),
    ("tools.fetch.unavailable", False),
    (None, False),
])
def test_web_search_raises_when_the_gateway_dropped_the_search(tmp_path, dropped, raises):
    """The gateway answers 200 without searching; that text must not pass as a result."""
    with _serving(dropped=dropped) as server:
        [web] = _run_cells(
            [_WEB_SEARCH_CELL],
            tmp_path,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            extra_env={"ANTON_SCRATCHPAD_FLAVOR": OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH},
        )

    assert [request.path for request in server.seen] == ["/v1/chat/completions"]
    if raises:
        assert web.error is not None and "web_search() is unavailable" in web.error
        assert "answer to:" not in web.stdout
    else:
        assert web.error is None, web.error
        assert "answer to: latest news" in web.stdout



# Jev lives on the MindsHub gateway only. Elsewhere classify() raises with the
# fallback in its message, and sends nothing.
@pytest.mark.parametrize("cell", [
    'classify(["a"], ["X", "Y"])',
    'classify_yes_no(["a"], "Is it X?")',
])
def test_classify_raises_without_a_request_off_the_mindshub_gateway(tmp_path, cell):
    with _serving() as server:
        (result,) = _run_cells([cell], tmp_path, base_url=f"http://127.0.0.1:{server.server_port}/v1")

    assert result.error is not None and "need the MindsHub gateway" in result.error
    assert "get_llm()" in result.error
    assert server.seen == []


def test_classify_raises_on_an_anthropic_pad(tmp_path):
    """An Anthropic pad has no base URL of its own; the helpers still stand in."""
    with _serving() as server:
        (result,) = _run_cells(['classify(["a"], ["X", "Y"])'], tmp_path,
                               base_url=f"http://127.0.0.1:{server.server_port}/v1",
                               extra_env={"ANTON_SCRATCHPAD_PROVIDER": "anthropic",
                                          "ANTHROPIC_API_KEY": "test-key"})

    assert result.error is not None and "need the MindsHub gateway" in result.error


@pytest.mark.parametrize("texts", ['"one text"', '{"title": "a", "body": "b"}'], ids=["str", "dict"])
def test_classify_refuses_a_single_text_instead_of_a_list(tmp_path, texts):
    (result,) = _run_cells([f'classify({texts}, ["X", "Y"])'], tmp_path,
                           base_url="https://api.mindshub.ai/v1")

    assert result.error is not None and "TypeError" in result.error
    assert "wrap one text in a list" in result.error


def test_classify_raises_without_a_request_when_turned_off(tmp_path):
    with _serving() as server:
        (result,) = _run_cells(['classify(["a"], ["X", "Y"])'], tmp_path,
                               base_url=f"http://127.0.0.1:{server.server_port}/v1",
                               extra_env={CLASSIFY_ENV: "off"})

    assert result.error is not None and "turned off for this session" in result.error
    assert server.seen == []

@pytest.mark.slow
@pytest.mark.parametrize("enabled", [False, True], ids=["off", "on"])
async def test_the_session_flag_decides_web_search_whatever_the_pad_inherits(tmp_path, monkeypatch, enabled):
    """Through the manager and the real local runtime, as ChatSession builds
    them. An inherited value must not decide it either way."""
    monkeypatch.setenv(INTERNET_RESEARCH_ENV, "on" if not enabled else "off")
    with _serving() as server:
        manager = ScratchpadManager(
            runtime_factory=local_scratchpad_runtime_factory,
            coding_provider="openai",
            coding_model="stub-model",
            coding_api_key="test-key",
            coding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            workspace_path=tmp_path,
            internet_research_enabled=enabled,
        )
        try:
            pad = await manager.get_or_create("research")
            cell = await pad.execute(_WEB_SEARCH_CELL)
        finally:
            await manager.close_all()

    if enabled:
        assert cell.error is None, cell.error
        assert len(server.seen) == 1
    else:
        assert cell.error is not None and "Internet research is turned off" in cell.error
        assert server.seen == []


@pytest.mark.slow
async def test_the_session_flag_turns_off_web_search_under_zero_data_retention(tmp_path, monkeypatch):
    """Through the manager and the real local runtime; an inherited value doesn't turn it back on."""
    monkeypatch.setenv(WEB_SEARCH_ENV, "on")
    with _serving() as server:
        manager = ScratchpadManager(
            runtime_factory=local_scratchpad_runtime_factory,
            coding_provider="openai",
            coding_model="stub-model",
            coding_api_key="test-key",
            coding_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            workspace_path=tmp_path,
            scratchpad_web_search_enabled=False,
        )
        try:
            pad = await manager.get_or_create("research")
            cell = await pad.execute(_WEB_SEARCH_CELL)
        finally:
            await manager.close_all()

    assert cell.error is not None and "zero data retention" in cell.error
    assert server.seen == []


@pytest.mark.slow
@pytest.mark.parametrize("payer,transport", [("mindshub", "openai-compatible"), ("anthropic", "anthropic")])
async def test_four_calls_from_one_cell_reach_the_host_without_diagnostic_logging(
    tmp_path, monkeypatch, payer, transport,
):
    from anton.core.llm.call_usage import observe_usage

    monkeypatch.delenv("ANTON_USAGE_LOG", raising=False)
    monkeypatch.setenv("ANTON_LANGFUSE_HEADERS", "1")
    observed = []
    gateway = []
    requests = []

    class HelperEndpoint(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body["model"])
            index = len(requests)
            tool = index in (2, 3)
            if payer == "anthropic":
                content = ([{"type": "tool_use", "id": f"tool_{index}", "name": "weather", "input": {}}]
                           if tool else [{"type": "text", "text": "sunny"}])
                result = {"id": f"reply_{index}", "type": "message", "role": "assistant", "model": body["model"],
                          "content": content, "stop_reason": "tool_use" if tool else "end_turn",
                          "usage": {"input_tokens": index, "output_tokens": 2}}
            else:
                result = _chat_completion_object(_ChatRequest.model_validate(body))
                result["id"] = f"reply_{index}"
                result["usage"].update(prompt_tokens=index, completion_tokens=2, total_tokens=index + 2)
                if tool:
                    result["choices"] = [{"index": 0, "finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": None, "tool_calls": [{"id": f"tool_{index}",
                            "type": "function", "function": {"name": "weather", "arguments": "{}"}}]}}]
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    endpoint = ThreadingHTTPServer(("127.0.0.1", 0), HelperEndpoint)
    thread = threading.Thread(target=endpoint.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{endpoint.server_port}"
    # The pad filters the SDK URL from its inherited environment. Point its fresh
    # Anthropic client at this test server before the first helper call.
    code = f"import os\nos.environ['ANTHROPIC_BASE_URL'] = {base_url!r}\n" + _ASK_CELL + """
weather = {"name": "weather", "description": "Weather", "input_schema": {"type": "object", "properties": {}}}
print(agentic_loop(system="s", user_message="check weather", tools=[weather], handle_tool=lambda *_: "sunny"))
"""
    try:
        with observe_usage(observed.append, on_gateway_request=gateway.append):
            cell = await _run_on_pad(tmp_path, base_url + "/v1", code, transport=transport, payer=payer)
    finally:
        endpoint.shutdown()
        endpoint.server_close()
        thread.join()
    assert cell.error is None, cell.error
    assert requests == ["stub-model"] * 4
    assert [r.request_id for r in observed] == ["reply_1", "reply_2", "reply_3", "reply_4"]
    assert [r.input_tokens for r in observed] == [1, 2, 3, 4]
    assert all(r.role == "scratchpad" and r.provider == payer and r.output_tokens == 2 for r in observed)
    assert gateway == (["conv-1"] * 4 if payer == "mindshub" else [])
    assert "__ANTON_CALL_RECORD__" not in cell.stdout + cell.logs + cell.stderr


@pytest.mark.slow
async def test_cell_drains_its_started_worker_and_preserves_its_full_receipt(tmp_path, monkeypatch):
    from anton.core.llm.call_usage import observe_usage

    request_arrived = tmp_path / "request-arrived"
    cell_finished = tmp_path / "cell-finished"
    release = threading.Event()
    upstream_id = "upstream-" + "a" * 70_000
    make_reply = _chat_completion_object

    def delayed_reply(request):
        request_arrived.touch()
        assert release.wait(30)
        return {**make_reply(request), "id": upstream_id}

    monkeypatch.setattr(sys.modules[__name__], "_chat_completion_object", delayed_reply)
    code = f"""
import threading, time
from pathlib import Path
def ask():
    return get_llm().complete(system="Be brief.", messages=[{{"role": "user", "content": "weather"}}])
worker = threading.Thread(target=ask)
worker.start()
while not Path({str(request_arrived)!r}).exists():
    time.sleep(0.01)
Path({str(cell_finished)!r}).touch()
"""
    records, dispatches = [], []
    with _serving() as server:
        with observe_usage(records.append, on_gateway_attempt=lambda session, trace: dispatches.append((session, trace))):
            run = asyncio.create_task(_run_on_pad(tmp_path, f"http://127.0.0.1:{server.server_port}/v1",
                                                   code, payer="mindshub"))
        try:
            async with asyncio.timeout(45):
                while not cell_finished.exists() and not run.done():
                    await asyncio.sleep(0.01)
            assert cell_finished.exists()
            assert not run.done()
        finally:
            release.set()
            cell = await run
    assert cell.error is None, cell.error
    receipt, = records
    assert receipt.request_id == upstream_id
    assert receipt.role == "scratchpad"
    assert dispatches == [("conv-1", receipt.attempt_id)]
