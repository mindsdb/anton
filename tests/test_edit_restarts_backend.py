"""edit_artifact restarts a running app when its backend code changed, outside app slots."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore, backend_launcher, backend_record
from anton.core.artifacts.store import BACKEND_LOG_FILENAME
from anton.core.tools.tool_handlers import handle_launch_backend

from tests.test_artifact_editor_loop import PAGE, ScriptedLLM, diff, reply
from tests.test_edit_artifact_tool import FULLSTACK_COLOR_PATCH, _drive, _session

BACKEND = '''import http.server, sys

ANSWER = "v1"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write((ANSWER + " " + " ".join(sys.argv[3:])).encode())

    def log_message(self, *a):
        pass


http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
'''
V2 = '@backend.py\n-ANSWER = "v1"\n+ANSWER = "v2"\n'
DOES_NOT_START = '@backend.py\n-ANSWER = "v1"\n+ANSWER = missing_name\n'
STARTS_AGAIN = '@backend.py\n-ANSWER = missing_name\n+ANSWER = "v3"\n'


class _Pool:
    """Scratchpads that run backends on this Python, with no sandbox policy."""

    cell_sandbox = None

    async def venv_python(self, slug):
        return sys.executable

    async def get_or_create(self, slug):
        return object()


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    from anton.core.artifact_editor.records import LOG_ENV_VAR

    monkeypatch.setenv(LOG_ENV_VAR, str(tmp_path / "record.jsonl"))
    for name in ("ANTON_RENDER_CHECK_URL", "ANTON_ARTIFACT_EDITOR", "ANTON_LIVE_APP_SLOTS"):
        monkeypatch.delenv(name, raising=False)


class _App:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.store = ArtifactStore(tmp_path / "artifacts")
        self.slug = self.store.create(
            name="Orders", description="orders app", type="fullstack-stateless-app", primary="static/index.html",
        ).slug
        self.folder = self.store.folder_for(self.slug)
        (self.folder / "static").mkdir(exist_ok=True)
        (self.folder / "static" / "index.html").write_text(PAGE)
        (self.folder / "backend.py").write_text(BACKEND)

    def session(self, *steps, **extra):
        """A new turn's session: it tracks no backend an earlier one started."""
        return _session(self.tmp_path, ScriptedLLM(list(steps)), _scratchpads=_Pool(), _tracked_backends={}, **extra)

    async def start(self, **tool_input) -> None:
        """Start the app from another session, as the preview or an earlier turn does."""
        outcome = await handle_launch_backend(self.session(), {"slug": self.slug, **tool_input})
        assert outcome.ok, outcome.content

    async def edit(self, session):
        return (await _drive(session, {"slug": self.slug, "task": "change it"}))[1]

    def pid(self) -> int | None:
        found = backend_record.find_recorded_process(self.folder)
        return None if found is None else found.process.pid

    def port(self) -> int:
        return self.store.open(self.slug).port

    def answer(self) -> str:
        """What the app says on the port the preview opens."""
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port()}/", timeout=2) as response:
            return response.read().decode().strip()


@pytest.fixture
async def app(tmp_path):
    made = _App(tmp_path)
    yield made
    found = backend_record.find_recorded_process(made.folder)
    if found is not None:
        await asyncio.to_thread(backend_record.stop_process_tree, found.process, timeout=1)


async def test_a_backend_edit_restarts_the_running_app_before_the_preview_is_asked(app):
    await app.start()
    old_pid = app.pid()
    seen = []

    async def preview(slug, timeout_s):
        seen.append(await asyncio.to_thread(app.answer))
        return {"status": "passed", "errors": [], "ms": 5}

    outcome = await app.edit(app.session(reply(diff(V2)), _preview_checker=preview))

    assert outcome.ok is True
    assert seen == ["v2"]
    assert await asyncio.to_thread(app.answer) == "v2"
    assert app.pid() != old_pid
    assert f"restarted on the new backend code at http://127.0.0.1:{app.port()}" in outcome.content


async def test_a_backend_edit_restarts_the_app_when_no_preview_is_open(app):
    await app.start()
    outcome = await app.edit(app.session(reply(diff(V2))))
    assert outcome.ok is True
    assert await asyncio.to_thread(app.answer) == "v2"


async def test_a_page_edit_leaves_the_app_running(app):
    await app.start()
    old_pid = app.pid()
    outcome = await app.edit(app.session(reply(diff(FULLSTACK_COLOR_PATCH))))
    assert outcome.ok is True
    assert app.pid() == old_pid
    assert "restarted" not in outcome.content


async def test_an_app_that_is_not_running_is_not_started(app):
    outcome = await app.edit(app.session(reply(diff(V2))))
    assert outcome.ok is True
    assert app.pid() is None


async def test_the_restart_keeps_the_arguments_the_app_was_started_with(app):
    await app.start(extra_args=["--team", "north"])
    await app.edit(app.session(reply(diff(V2))))
    assert await asyncio.to_thread(app.answer) == "v2 --team north"


async def test_a_backend_that_does_not_start_goes_back_to_the_editor(app):
    await app.start()
    session = app.session(reply(diff(DOES_NOT_START)), reply(diff(STARTS_AGAIN)))
    outcome = await app.edit(session)
    assert outcome.ok is True
    assert await asyncio.to_thread(app.answer) == "v3"
    assert "missing_name" in str(session._llm.calls[1]["messages"])


async def test_an_edit_given_up_on_leaves_the_old_app_running(app):
    await app.start()
    outcome = await app.edit(app.session(reply(diff(DOES_NOT_START)), RuntimeError("boom")))
    assert outcome.ok is False
    assert (app.folder / "backend.py").read_text() == BACKEND
    assert await asyncio.to_thread(app.answer) == "v1"
    assert "app is stopped" not in outcome.content


async def test_a_cancelled_edit_leaves_the_old_app_running(app):
    await app.start()
    asked = asyncio.Event()
    seen = []

    async def preview(slug, timeout_s):
        seen.append(await asyncio.to_thread(app.answer))
        asked.set()
        await asyncio.sleep(60)

    edit = asyncio.create_task(app.edit(app.session(reply(diff(V2)), _preview_checker=preview)))
    await asyncio.wait_for(asked.wait(), 20)
    edit.cancel()
    with pytest.raises(asyncio.CancelledError):
        await edit
    assert seen == ["v2"]
    assert (app.folder / "backend.py").read_text() == BACKEND
    assert await asyncio.to_thread(app.answer) == "v1"


async def test_where_the_user_sees_only_the_published_app_nothing_is_restarted(app):
    await app.start()
    old_pid = app.pid()
    outcome = await app.edit(app.session(reply(diff(V2)), _app_backends_reachable=False))
    assert outcome.ok is True
    assert app.pid() == old_pid


async def test_a_page_edit_does_not_restart_an_app_whose_backend_was_already_out_of_date(app):
    await app.start()
    old_pid = app.pid()
    (app.folder / "backend.py").write_text(BACKEND + "\n# changed earlier\n")
    await app.edit(app.session(reply(diff(FULLSTACK_COLOR_PATCH))))
    assert app.pid() == old_pid


async def test_a_repair_that_leaves_the_broken_backend_is_not_a_success(app):
    await app.start()
    outcome = await app.edit(app.session(reply(diff(DOES_NOT_START)), reply(diff(FULLSTACK_COLOR_PATCH))))
    assert outcome.ok is False
    assert "could not be restarted on the changed code" in outcome.content
    assert "browser check twice" not in outcome.content
    assert (app.folder / "backend.py").read_text() == BACKEND
    assert await asyncio.to_thread(app.answer) == "v1"


@pytest.mark.parametrize("launched_with, restarted_with", [(10, 60), (90, 90)])
async def test_the_restart_gives_a_slow_app_time_to_start(app, monkeypatch, launched_with, restarted_with):
    from anton.core.artifacts import backend_launcher

    allowed = []
    launch = backend_launcher.launch_artifact_backend

    async def recorded(**kwargs):
        allowed.append(kwargs["health_timeout"])
        return await launch(**kwargs)

    monkeypatch.setattr(backend_launcher, "launch_artifact_backend", recorded)
    await app.start(health_timeout=launched_with)
    await app.edit(app.session(reply(diff(V2))))
    assert allowed == [launched_with, restarted_with]


async def test_a_repair_in_a_data_file_the_backend_reads_is_tried(app):
    (app.folder / "static" / "cfg.json").write_text('{"team": 1}')
    await app.start()
    reads_config = (
        '@backend.py\n-ANSWER = "v1"\n+import json, pathlib\n'
        '+ANSWER = json.loads((pathlib.Path(__file__).parent / "static/cfg.json").read_text())["name"]\n'
    )
    fixed = '@static/cfg.json\n-{"team": 1}\n+{"name": "v2"}\n'
    outcome = await app.edit(app.session(reply(diff(reads_config)), reply(diff(fixed))))
    assert outcome.ok is True, outcome.content
    assert await asyncio.to_thread(app.answer) == "v2"


async def test_an_app_opened_during_the_edit_ends_on_the_edited_code(app):
    """The preview starts the app on the first version of the edit; the repair then changes it again."""
    seen = []

    async def preview(slug, timeout_s):
        if not seen:
            await app.start()
        seen.append(await asyncio.to_thread(app.answer))
        failed = len(seen) == 1
        return {"status": "failed" if failed else "passed", "errors": [{"message": "x"}] if failed else [], "ms": 5}

    to_v3 = '@backend.py\n-ANSWER = "v2"\n+ANSWER = "v3"\n'
    outcome = await app.edit(app.session(reply(diff(V2)), reply(diff(to_v3)), _preview_checker=preview))
    assert outcome.ok is True
    assert seen == ["v2", "v3"]


async def test_a_launcher_that_raises_is_not_a_success(app, monkeypatch):
    await app.start()

    async def refuse(self, slug):
        raise PermissionError("no venv")

    monkeypatch.setattr(_Pool, "venv_python", refuse)
    outcome = await app.edit(app.session(reply(diff(V2)), RuntimeError("boom")))
    assert outcome.ok is False
    assert (app.folder / "backend.py").read_text() == BACKEND
    assert await asyncio.to_thread(app.answer) == "v1"


async def test_a_second_cancel_still_brings_the_old_app_back(app):
    await app.start()
    asked = asyncio.Event()

    async def preview(slug, timeout_s):
        asked.set()
        await asyncio.sleep(60)

    edit = asyncio.create_task(app.edit(app.session(reply(diff(V2)), _preview_checker=preview)))
    await asyncio.wait_for(asked.wait(), 20)
    edit.cancel()
    await asyncio.sleep(0.05)
    edit.cancel()
    with pytest.raises(asyncio.CancelledError):
        await edit
    for _ in range(100):
        with contextlib.suppress(OSError):
            if await asyncio.to_thread(app.answer) == "v1":
                return
        await asyncio.sleep(0.1)
    pytest.fail("the old app did not come back")


async def test_a_restart_keeps_the_address_the_user_was_given(app):
    await app.start()
    given = app.port()
    # A visit leaves a just-closed connection on the port, as a browser does.
    assert await asyncio.to_thread(app.answer) == "v1"
    await app.edit(app.session(reply(diff(V2))))
    assert app.port() == given
    assert await asyncio.to_thread(app.answer) == "v2"


async def test_an_edit_given_up_on_keeps_the_address(app):
    await app.start()
    given = app.port()
    outcome = await app.edit(app.session(reply(diff(DOES_NOT_START)), RuntimeError("boom")))
    assert f"restarted on its current files at http://127.0.0.1:{given}" in outcome.content
    assert app.port() == given
    assert await asyncio.to_thread(app.answer) == "v1"


@pytest.mark.parametrize("host", ["127.0.0.1", ""], ids=["loopback", "every-interface"])
async def test_a_taken_address_is_left_alone_and_the_new_one_is_given(app, host):
    await app.start()
    given = app.port()
    found = backend_record.find_recorded_process(app.folder)
    await asyncio.to_thread(backend_record.stop_process_tree, found.process)
    with socket.create_server((host, given)):
        await app.start()
        assert app.port() != given
        outcome = await app.edit(app.session(reply(diff(V2))))
        assert f"at http://127.0.0.1:{app.port()}" in outcome.content
        assert await asyncio.to_thread(app.answer) == "v2"


@pytest.mark.parametrize("port", [0, -1, 6000, 70_000])
async def test_a_saved_port_no_browser_can_open_is_ignored(app, port):
    app.store.update(app.slug, port=port)
    await app.start()
    assert app.port() not in (0, port)
    assert await asyncio.to_thread(app.answer) == "v1"


async def test_a_server_that_cannot_reuse_a_visited_port_starts_on_a_new_one(app):
    strict = BACKEND.replace(
        "http.server.HTTPServer((", "import socketserver\nsocketserver.TCPServer((")
    (app.folder / "backend.py").write_text(strict)
    await app.start()
    assert await asyncio.to_thread(app.answer) == "v1"
    outcome = await app.edit(app.session(reply(diff(V2))))
    assert outcome.ok is True, outcome.content
    assert f"at http://127.0.0.1:{app.port()}" in outcome.content
    assert await asyncio.to_thread(app.answer) == "v2"


async def test_a_backend_that_crashes_is_started_once(app):
    await app.start()
    runs = app.folder / "runs.txt"
    (app.folder / "backend.py").write_text(f"open({str(runs)!r}, 'a').write('x')\nraise SystemExit(1)\n")
    with (app.folder / BACKEND_LOG_FILENAME).open("a") as log:
        log.write("OSError: Address already in use\n")  # from an earlier run
    outcome = await handle_launch_backend(app.session(), {"slug": app.slug})
    assert outcome.ok is False
    assert runs.read_text() == "x"
    assert "already in use" not in outcome.content


async def test_two_apps_saved_with_one_port_both_run(tmp_path):
    apps = [_App(tmp_path / name) for name in ("a", "b")]
    with socket.create_server(("127.0.0.1", 0)) as probe:
        shared = probe.getsockname()[1]
    for one in apps:
        one.store.update(one.slug, port=shared)
    try:
        await asyncio.gather(*(one.start(extra_args=[name]) for one, name in zip(apps, "ab")))
        assert apps[0].port() != apps[1].port()
        assert [await asyncio.to_thread(one.answer) for one in apps] == ["v1 a", "v1 b"]
    finally:
        for one in apps:
            found = backend_record.find_recorded_process(one.folder)
            if found is not None:
                await asyncio.to_thread(backend_record.stop_process_tree, found.process, timeout=1)


async def test_launches_waiting_on_each_other_end_on_one_address(app):
    with socket.create_server(("127.0.0.1", 0)) as taken:
        app.store.update(app.slug, port=taken.getsockname()[1])
        outcomes = await asyncio.gather(*(
            handle_launch_backend(app.session(), {"slug": app.slug}) for _ in range(2)))
    assert len({json.loads(outcome.content)["external_url"] for outcome in outcomes}) == 1
    assert await asyncio.to_thread(app.answer) == "v1"


async def test_an_app_that_moves_away_from_a_taken_port_does_not_hold_it():
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        async with backend_launcher._kept_port(port) as moved:
            assert moved is None
            taken.close()
            async with backend_launcher._kept_port(port) as owner:
                assert owner == port


async def test_a_rollback_restart_that_raises_gives_no_address(app, monkeypatch):
    await app.start()
    launch = backend_launcher.launch_artifact_backend
    calls = []

    async def second_raises(**kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise OSError("no link")
        return await launch(**kwargs)

    async def preview(slug, timeout_s):
        return {"status": "failed", "errors": [{"message": "x"}], "ms": 5}

    monkeypatch.setattr(backend_launcher, "launch_artifact_backend", second_raises)
    outcome = await app.edit(app.session(reply(diff(V2)), RuntimeError("boom"), _preview_checker=preview))
    assert outcome.ok is False
    assert "no link" in outcome.content
    assert "restarted on its current files" not in outcome.content
