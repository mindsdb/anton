from __future__ import annotations

import asyncio
import os
import sys

import pytest

from anton.core.backends.base import Cell
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.utils import compute_timeouts as _compute_timeouts
from anton.core.backends.manager import ScratchpadManager
from anton.core.backends.wire import NOTHING_KEPT
from anton.core.backends.local import local_scratchpad_runtime_factory

# Alias for brevity in tests
Scratchpad = LocalScratchpadRuntime

_SCRATCHPAD_DEFAULTS = dict(
    coding_provider="anthropic",
    coding_model="",
    coding_api_key="",
    coding_base_url="",
)

_MANAGER_DEFAULTS = dict(
    runtime_factory=local_scratchpad_runtime_factory,
    **_SCRATCHPAD_DEFAULTS,
)


def make_scratchpad(name: str, **kwargs) -> LocalScratchpadRuntime:
    return Scratchpad(name=name, **{**_SCRATCHPAD_DEFAULTS, **kwargs})


def make_manager(**kwargs) -> ScratchpadManager:
    return ScratchpadManager(**{**_MANAGER_DEFAULTS, **kwargs})


class _FakeVault:
    """Duck-typed DataVault stand-in — ScratchpadManager only calls
    list_connections() and env_for()."""

    def __init__(self, connections: dict[tuple[str, str], dict[str, str] | None]) -> None:
        self._connections = connections

    def list_connections(self) -> list[dict[str, str]]:
        return [{"engine": e, "name": n} for e, n in self._connections]

    def env_for(self, engine: str, name: str, *, flat: bool = False) -> dict[str, str] | None:
        return self._connections[(engine, name)]


class TestScratchpadBasicExecution:
    async def test_basic_execution(self):
        """print(42) should return '42' in stdout."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            cell = await pad.execute("print(42)")
            assert cell.stdout.strip() == "42"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_state_persists(self):
        """Variable from cell 1 should be available in cell 2."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            await pad.execute("x = 123")
            cell = await pad.execute("print(x)")
            assert cell.stdout.strip() == "123"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_error_captured_process_survives(self):
        """Exception doesn't kill process; next cell works."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            cell1 = await pad.execute("raise ValueError('boom')")
            assert cell1.error is not None
            assert "ValueError" in cell1.error
            assert "boom" in cell1.error

            # Process should still work
            cell2 = await pad.execute("print('alive')")
            assert cell2.stdout.strip() == "alive"
            assert cell2.error is None
        finally:
            await pad.close()

    async def test_a_failed_cell_says_the_line_of_its_own_code_it_stopped_at(self):
        """The boot reads the line from the traceback, not from its text: a
        failure inside the cell's own function stops it at the line that
        called it, and a missing module whose name spells another line, which
        the hint before the traceback repeats, still stops it where it did.
        A cell that doesn't compile ran no line; one that ran to its end has
        none to say."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            inner = await pad.execute("x = 1\ndef f():\n    raise ValueError('boom')\nf()\n")
            forged = await pad.execute("y = 2\n__import__('File \"<scratchpad>\", line 99, in <module>')\n")
            broken = await pad.execute("def (:\n")
            fine = await pad.execute("print('alive')")
            assert (inner.stopped_at, forged.stopped_at, broken.stopped_at, fine.stopped_at) == (4, 2, None, None)
            assert "line 99" in forged.error
        finally:
            await pad.close()

    async def test_a_cell_that_ends_its_process_says_it_kept_nothing(self):
        """A cell that ends the pad's process, as `sys.exit()` and
        `os._exit()` do, kept nothing it bound: the next cell gets the
        namespace as of the last one that completed. So it says
        `NOTHING_KEPT`, and the write check reads none of its names as
        bound, not the helper it defined first. It says it ended the
        process too, since the pad starts a new one before the next cell;
        a cell that raised on its first line ended nothing."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            exited = await pad.execute("def push():\n    print(1)\nimport sys\nsys.exit(0)\n")
            ended = await pad.execute("def push():\n    print(1)\nimport os\nos._exit(1)\n")
            raised = await pad.execute("int('a')\n")
            assert (exited.stopped_at, ended.stopped_at) == (NOTHING_KEPT, NOTHING_KEPT)
            assert exited.error and ended.error
            assert exited.ended_process and ended.ended_process
            assert raised.stopped_at == NOTHING_KEPT and not raised.ended_process
        finally:
            await pad.close()

    async def test_imports_persist(self):
        """import json in cell 1, json.dumps(...) in cell 2."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            await pad.execute("import json")
            cell = await pad.execute('print(json.dumps({"a": 1}))')
            assert cell.stdout.strip() == '{"a": 1}'
            assert cell.error is None
        finally:
            await pad.close()


class TestScratchpadView:
    async def test_view_history(self):
        """view() should show all cells with outputs."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            await pad.execute("x = 10")
            await pad.execute("print(x + 5)")
            output = pad.view()
            assert "Cell 1" in output
            assert "Cell 2" in output
            assert "x = 10" in output
            assert "15" in output
        finally:
            await pad.close()

    async def test_view_empty(self):
        """view() on empty pad returns a message."""
        pad = make_scratchpad(name="empty")
        await pad.start()
        try:
            output = pad.view()
            assert "empty" in output.lower()
        finally:
            await pad.close()


class TestScratchpadReset:
    async def test_reset_clears_state(self):
        """Variables should be gone after reset."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            await pad.execute("x = 42")
            await pad.reset()
            cell = await pad.execute("print(x)")
            assert cell.error is not None
            assert "NameError" in cell.error
            # Cells list should only have the post-reset cell
            assert len(pad.cells) == 1
        finally:
            await pad.close()


class TestAutoResume:
    """ENG-1273: `resume()` restarts without discarding the snapshot, and
    `_auto_resume()`'s cap falls back to a real `reset()` instead of
    retrying `resume()` forever."""

    async def test_resume_preserves_namespace_reset_does_not(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(
            name="resume-vs-reset", _venvs_base=tmp_path / "venvs", session_id="conv"
        )
        await pad.start()
        try:
            await pad.execute("kept = 'alive'")

            await pad.resume()
            cell = await pad.execute("print(kept)")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "alive"

            await pad.reset()
            cell = await pad.execute("print('kept' in dir())")
            assert cell.stdout.strip() == "False"
        finally:
            await pad.cleanup()

    async def test_falls_back_to_reset_after_max_consecutive_deaths(self, monkeypatch):
        pad = make_scratchpad(name="cap-test")
        calls: list[str] = []

        async def _fake_resume():
            calls.append("resume")

        async def _fake_reset():
            calls.append("reset")

        monkeypatch.setattr(pad, "resume", _fake_resume)
        monkeypatch.setattr(pad, "reset", _fake_reset)

        cap = pad._MAX_CONSECUTIVE_AUTO_RESUMES
        for _ in range(cap):
            await pad._auto_resume()
        assert calls == ["resume"] * cap

        await pad._auto_resume()
        assert calls[-1] == "reset"

    async def test_seatbelt_refusal_preserves_the_saved_pad(self, monkeypatch):
        from anton.core.backends.seatbelt import SeatbeltUnavailable

        pad = make_scratchpad(name="seatbelt-refusal")

        async def refused():
            raise SeatbeltUnavailable("launcher unavailable")

        monkeypatch.setattr(pad, "resume", refused)
        for _ in range(pad._MAX_CONSECUTIVE_AUTO_RESUMES + 1):
            assert not await pad._auto_resume()
            assert pad._last_resume_refused
            assert pad._consecutive_deaths == 0

    async def test_manual_reset_also_clears_the_death_counter(self):
        pad = make_scratchpad(name="manual-reset-clears")
        await pad.start()
        try:
            pad._consecutive_deaths = 2
            await pad.reset()
            assert pad._consecutive_deaths == 0
        finally:
            await pad.cleanup()

    async def test_auto_resume_reports_the_underlying_error_when_unrecoverable(
        self, monkeypatch
    ):
        pad = make_scratchpad(name="unrecoverable")

        async def _broken_resume():
            raise RuntimeError("venv is gone")

        monkeypatch.setattr(pad, "resume", _broken_resume)
        ok = await pad._auto_resume()
        assert ok is False
        assert "venv is gone" in pad._last_resume_error

    async def test_a_successful_cell_resets_the_death_counter(self):
        pad = make_scratchpad(name="counter-reset")
        await pad.start()
        try:
            pad._consecutive_deaths = 1  # simulate one prior death this streak
            cell = await pad.execute("print('alive')")
            assert cell.error is None
            assert pad._consecutive_deaths == 0
        finally:
            await pad.close()


class TestScratchpadEdgeCases:
    async def test_timeout_kills_process(self, monkeypatch):
        """Long-running code triggers timeout."""
        monkeypatch.setenv("ANTON_CELL_TIMEOUT_DEFAULT", "1")
        monkeypatch.setenv("ANTON_CELL_INACTIVITY_TIMEOUT", "1")
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            cell = await pad.execute("import time; time.sleep(60)")
            assert cell.error is not None
            assert "timed out" in cell.error.lower() or "inactivity" in cell.error.lower()
            # The kill takes what the cell bound with it, and the process.
            assert cell.stopped_at == NOTHING_KEPT
            assert cell.ended_process
        finally:
            await pad.close()

    async def test_dead_process_auto_resumes(self):
        """If the process dies, the NEXT exec call auto-resumes instead of
        just reporting it dead (ENG-1273) — no explicit reset needed."""
        pad = make_scratchpad(name="test")
        await pad.start()
        # Kill the process manually, simulating a crash/watchdog kill.
        pad._proc.kill()
        await pad._proc.wait()
        cell = await pad.execute("print(1)")
        assert cell.error is None, cell.error
        assert cell.stdout.strip() == "1"
        await pad.close()

    async def test_the_pad_says_whether_its_process_is_running(self):
        """A process that died between cells is found only as the next cell
        runs, which starts a new one first. Until then the pad says its
        process isn't running, so the write check knows the next cell runs
        in a new process."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            assert pad.process_running
            pad._proc.kill()
            await pad._proc.wait()
            assert not pad.process_running
            cell = await pad.execute("print(1)")
            assert cell.error is None, cell.error
            assert pad.process_running
        finally:
            await pad.close()

    async def test_a_cancel_says_it_ended_the_process(self):
        """A cancel kills the pad's process and starts a new one, which runs
        the startup hooks a cell wrote before the next cell: the cell it
        records says it ended the process."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            await pad.cancel()
            assert pad.cells[-1].error == "Cancelled by user."
            assert pad.cells[-1].ended_process
            assert pad.cells[-1].stopped_at == NOTHING_KEPT
            assert pad.process_running
        finally:
            await pad.close()

    async def test_a_cancel_records_the_cell_it_stopped(self):
        """A Stop while a cell runs cancels it as the session does, at the
        cell's next progress: the cell the cancel records holds the stopped
        cell's own code, so the write check reads what it wrote before it
        stopped, and it kept none of its names."""
        pad = make_scratchpad(name="test")
        await pad.start()
        code = "progress('started')\nimport time\ntime.sleep(60)\n"
        try:
            async for item in pad.execute_streaming(code):
                if isinstance(item, str):
                    await pad.cancel()
                    break
            cancelled = [c for c in pad.cells if c.error == "Cancelled by user."]
            assert [c.code for c in cancelled] == [code]
            assert cancelled[0].ended_process
            assert cancelled[0].stopped_at == NOTHING_KEPT
            assert pad.process_running
        finally:
            await pad.close()

    async def test_stderr_captured(self):
        """stderr output is captured separately."""
        pad = make_scratchpad(name="test")
        await pad.start()
        try:
            cell = await pad.execute("import sys; sys.stderr.write('warn\\n')")
            assert "warn" in cell.stderr
        finally:
            await pad.close()


class TestScratchpadManager:
    async def test_get_or_create(self):
        """Auto-creates a scratchpad on first access."""
        mgr = make_manager()
        try:
            pad = await mgr.get_or_create("alpha")
            assert pad.name == "alpha"
            assert "alpha" in mgr.list_pads()

            # Second call returns the same pad
            pad2 = await mgr.get_or_create("alpha")
            assert pad2 is pad
        finally:
            await mgr.close_all()

    async def test_remove(self):
        """remove() kills and deletes the scratchpad."""
        mgr = make_manager()
        try:
            await mgr.get_or_create("beta")
            result = await mgr.remove("beta")
            assert "beta" in result
            assert "beta" not in mgr.list_pads()
        finally:
            await mgr.close_all()

    async def test_remove_nonexistent(self):
        """remove() on unknown name returns a message."""
        mgr = make_manager()
        result = await mgr.remove("nope")
        assert "nope" in result

    async def test_close_all(self):
        """close_all() cleans up everything."""
        mgr = make_manager()
        await mgr.get_or_create("a")
        await mgr.get_or_create("b")
        assert len(mgr.list_pads()) == 2
        await mgr.close_all()
        assert len(mgr.list_pads()) == 0

    async def test_close_all_does_not_restart_processes(self):
        """close_all() kills worker processes without restarting them.

        cancel_all_running() would leave _proc pointing to a new (orphan-prone)
        process. close_all() must leave _proc as None.
        """
        mgr = make_manager()
        pad = await mgr.get_or_create("test")
        try:
            await pad.execute("x = 1")
            assert pad._proc is not None, "process should be alive after execution"
        finally:
            await mgr.close_all()
        assert pad._proc is None, "close_all() must not restart the worker process"

    async def test_get_or_create_derives_ds_env_from_vault(self):
        """A new pad gets exactly this vault's current DS_* values."""
        vault = _FakeVault({
            ("postgres", "prod"): {"DS_POSTGRES_PROD__HOST": "db.example.com"},
            ("slack", "main"): {"DS_SLACK_MAIN__BOT_TOKEN": "xoxb-123"},
        })
        mgr = make_manager(data_vault=vault)
        try:
            pad = await mgr.get_or_create("alpha")
            assert pad._scratchpad_ds_env == {
                "DS_POSTGRES_PROD__HOST": "db.example.com",
                "DS_SLACK_MAIN__BOT_TOKEN": "xoxb-123",
            }
        finally:
            await mgr.close_all()

    async def test_get_or_create_skips_connection_whose_env_for_fails(self):
        """A connection whose env_for() returns None contributes nothing,
        not a crash."""
        vault = _FakeVault({
            ("postgres", "gone"): None,
            ("postgres", "prod"): {"DS_POSTGRES_PROD__HOST": "db.example.com"},
        })
        mgr = make_manager(data_vault=vault)
        try:
            pad = await mgr.get_or_create("alpha")
            assert pad._scratchpad_ds_env == {"DS_POSTGRES_PROD__HOST": "db.example.com"}
        finally:
            await mgr.close_all()

    async def test_get_or_create_without_vault_passes_none(self):
        """No data_vault (default) -> scratchpad_ds_env stays None, so
        LocalScratchpadRuntime keeps its legacy full-copy behaviour."""
        mgr = make_manager()  # no data_vault
        try:
            pad = await mgr.get_or_create("alpha")
            assert pad._scratchpad_ds_env is None
        finally:
            await mgr.close_all()

    async def test_get_or_create_applies_ds_env_override_to_new_pad(self):
        """ds_env_override on a freshly created pad takes effect after reset()."""
        mgr = make_manager()  # no data_vault
        try:
            pad = await mgr.get_or_create(
                "test", ds_env_override={"DS_HOST": "override.example.com"}
            )
            await pad.reset()
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_HOST', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "override.example.com"
        finally:
            await mgr.close_all()

    async def test_get_or_create_applies_ds_env_override_to_cached_pad(self):
        """ds_env_override on an ALREADY-cached pad also takes effect after
        reset() — this is the exact shape the connection-test flow needs:
        get_or_create the shared test pad, then override, then reset."""
        mgr = make_manager()
        try:
            pad = await mgr.get_or_create("test")
            await pad.reset()
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_HOST', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "NOT_FOUND"

            pad2 = await mgr.get_or_create(
                "test", ds_env_override={"DS_HOST": "override.example.com"}
            )
            assert pad2 is pad
            await pad2.reset()
            cell2 = await pad2.execute(
                "import os; print(os.environ.get('DS_HOST', 'NOT_FOUND'))"
            )
            assert cell2.stdout.strip() == "override.example.com"
        finally:
            await mgr.close_all()

    async def test_get_or_create_does_not_recompute_for_cached_pad(self):
        """A second get_or_create() for an existing pad name does not
        re-derive scratchpad_ds_env — the pad keeps what it started with."""
        vault = _FakeVault({("postgres", "prod"): {"DS_POSTGRES_PROD__HOST": "db.example.com"}})
        mgr = make_manager(data_vault=vault)
        try:
            pad = await mgr.get_or_create("alpha")
            vault._connections[("postgres", "prod")] = {"DS_POSTGRES_PROD__HOST": "changed.example.com"}
            pad2 = await mgr.get_or_create("alpha")
            assert pad2 is pad
            assert pad2._scratchpad_ds_env == {"DS_POSTGRES_PROD__HOST": "db.example.com"}
        finally:
            await mgr.close_all()

    async def test_get_or_create_passes_workspace_env_overlay_to_new_pad(self):
        """A manager constructed with workspace_env_overlay hands it to
        every new pad it creates."""
        mgr = make_manager(workspace_env_overlay={"MY_PROJECT_VAR": "project-value"})
        try:
            pad = await mgr.get_or_create("alpha")
            assert pad._workspace_env_overlay == {"MY_PROJECT_VAR": "project-value"}
        finally:
            await mgr.close_all()


class TestScratchpadRenderNotebook:
    async def test_render_notebook_basic(self):
        """Produces markdown with code blocks and output."""
        pad = make_scratchpad(name="main")
        await pad.start()
        try:
            await pad.execute("x = 1")
            await pad.execute("print(x + 1)")
            md = pad.render_notebook()
            assert "## Scratchpad: main (2 cells)" in md
            assert "### Cell 1" in md
            assert "```python" in md
            assert "x = 1" in md
            assert "**Output:**" in md
            assert "2" in md
        finally:
            await pad.close()

    async def test_render_notebook_empty(self):
        """Empty pad returns a message."""
        pad = make_scratchpad(name="empty")
        await pad.start()
        try:
            md = pad.render_notebook()
            assert "no cells" in md.lower()
        finally:
            await pad.close()

    async def test_render_notebook_skips_empty_cells(self):
        """Whitespace-only cells are filtered out."""
        pad = make_scratchpad(name="gaps")
        await pad.start()
        try:
            await pad.execute("print('a')")
            await pad.execute("   \n  ")
            await pad.execute("print('b')")
            md = pad.render_notebook()
            assert "(2 cells)" in md
            assert "Cell 2" not in md  # whitespace cell skipped
            assert "Cell 1" in md
            assert "Cell 3" in md
        finally:
            await pad.close()

    async def test_render_notebook_truncates_long_output(self):
        """Long stdout shows 'more lines' indicator."""
        pad = make_scratchpad(name="long")
        await pad.start()
        try:
            await pad.execute("for i in range(50): print(i)")
            md = pad.render_notebook()
            assert "more lines" in md
        finally:
            await pad.close()

    async def test_render_notebook_error_summary(self):
        """Only last traceback line shown, not full trace."""
        pad = make_scratchpad(name="err")
        await pad.start()
        try:
            await pad.execute("raise ValueError('boom')")
            md = pad.render_notebook()
            assert "**Error:**" in md
            assert "ValueError: boom" in md
            # Full traceback details should NOT be present
            assert "Traceback" not in md
        finally:
            await pad.close()

    async def test_render_notebook_hides_stderr_without_error(self):
        """Warnings (stderr only, no error) are filtered out of output sections."""
        pad = make_scratchpad(name="warn")
        await pad.start()
        try:
            await pad.execute("import sys; sys.stderr.write('some warning\\n')")
            md = pad.render_notebook()
            # stderr content should NOT appear as output
            assert "**Output:**" not in md
            assert "**Error:**" not in md
        finally:
            await pad.close()

    async def test_truncate_output_lines(self):
        """Respects line limit."""
        text = "\n".join(f"line {i}" for i in range(50))
        result = LocalScratchpadRuntime._truncate_output(text, max_lines=10)
        assert "line 0" in result
        assert "line 9" in result
        assert "line 10" not in result
        assert "(40 more lines)" in result

    async def test_truncate_output_chars(self):
        """Respects char limit."""
        text = "\n".join("x" * 80 for _ in range(5))
        result = LocalScratchpadRuntime._truncate_output(text, max_lines=100, max_chars=200)
        assert "(truncated)" in result
        assert len(result) < len(text)


class TestCellMetadata:
    async def test_cell_stores_description_and_estimated_time(self):
        """execute() should store description and estimated_time on the Cell."""
        pad = make_scratchpad(name="meta")
        await pad.start()
        try:
            cell = await pad.execute(
                "print('hi')",
                description="Say hello",
                estimated_time="1s",
            )
            assert cell.description == "Say hello"
            assert cell.estimated_time == "1s"
            assert cell.stdout.strip() == "hi"
        finally:
            await pad.close()

    async def test_cell_defaults_empty_metadata(self):
        """Without arguments, description and estimated_time default to empty."""
        pad = make_scratchpad(name="defaults")
        await pad.start()
        try:
            cell = await pad.execute("print(1)")
            assert cell.description == ""
            assert cell.estimated_time == ""
        finally:
            await pad.close()

    async def test_view_shows_description_in_header(self):
        """view() should include description in the cell header."""
        pad = make_scratchpad(name="view-desc")
        await pad.start()
        try:
            await pad.execute("print(1)", description="Count to one")
            output = pad.view()
            assert "--- Cell 1: Count to one ---" in output
        finally:
            await pad.close()

    async def test_view_without_description(self):
        """view() without description falls back to plain header."""
        pad = make_scratchpad(name="view-plain")
        await pad.start()
        try:
            await pad.execute("print(1)")
            output = pad.view()
            assert "--- Cell 1 ---" in output
        finally:
            await pad.close()

    async def test_render_notebook_shows_description(self):
        """render_notebook() should include description in markdown header."""
        pad = make_scratchpad(name="nb-desc")
        await pad.start()
        try:
            await pad.execute("print(1)", description="Count to one")
            md = pad.render_notebook()
            assert "### Cell 1 \u2014 Count to one" in md
        finally:
            await pad.close()

    async def test_render_notebook_without_description(self):
        """render_notebook() without description uses plain header."""
        pad = make_scratchpad(name="nb-plain")
        await pad.start()
        try:
            await pad.execute("print(1)")
            md = pad.render_notebook()
            assert "### Cell 1" in md
            assert "\u2014" not in md
        finally:
            await pad.close()


class TestScratchpadEnvironment:
    @pytest.mark.parametrize(
        ("inherit_server_env", "expected"), [(True, "s3cret_value"), (False, "NOT_FOUND")]
    )
    async def test_an_unlisted_server_name_reaches_only_a_cli_cell(
        self, monkeypatch, inherit_server_env, expected
    ):
        """The CLI copies .anton/.env into os.environ and its cells see it;
        any other host's cell gets only the allowlisted names."""
        monkeypatch.setenv("MY_TEST_SECRET", "s3cret_value")
        pad = make_scratchpad(name="env-test", inherit_server_env=inherit_server_env)
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('MY_TEST_SECRET', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == expected
        finally:
            await pad.close()

    async def test_get_llm_available_when_model_set(self):
        """get_llm() should be injected when ANTON_SCRATCHPAD_MODEL is set."""
        pad = make_scratchpad(name="llm-test", coding_model="claude-test-model")
        await pad.start()
        try:
            cell = await pad.execute("llm = get_llm(); print(llm.model)")
            assert cell.stdout.strip() == "claude-test-model"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_get_llm_not_available_without_model(self):
        """get_llm() should not be in namespace when no model is configured."""
        pad = make_scratchpad(name="no-llm")
        await pad.start()
        try:
            cell = await pad.execute("get_llm()")
            assert cell.error is not None
            assert "NameError" in cell.error
        finally:
            await pad.close()

    async def test_agentic_loop_available_when_model_set(self):
        """agentic_loop() should be injected alongside get_llm()."""
        pad = make_scratchpad(name="agentic-test", coding_model="claude-test-model")
        await pad.start()
        try:
            cell = await pad.execute("print(callable(agentic_loop))")
            assert cell.stdout.strip() == "True"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_agentic_loop_not_available_without_model(self):
        """agentic_loop() should not be in namespace when no model is configured."""
        pad = make_scratchpad(name="no-agentic")
        await pad.start()
        try:
            cell = await pad.execute("agentic_loop()")
            assert cell.error is not None
            assert "NameError" in cell.error
        finally:
            await pad.close()

    async def test_web_search_available_when_model_set(self):
        """web_search() should be injected alongside get_llm()."""
        pad = make_scratchpad(name="websearch-test", coding_model="claude-test-model")
        await pad.start()
        try:
            cell = await pad.execute("print(callable(web_search))")
            assert cell.stdout.strip() == "True"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_web_search_not_available_without_model(self):
        """web_search() should not be in namespace when no model is configured."""
        pad = make_scratchpad(name="no-websearch")
        await pad.start()
        try:
            cell = await pad.execute("web_search('anything')")
            assert cell.error is not None
            assert "NameError" in cell.error
        finally:
            await pad.close()

    async def test_generate_object_available_when_model_set(self):
        """generate_object() should be available on the LLM wrapper."""
        pad = make_scratchpad(name="genobj-test", coding_model="claude-test-model")
        await pad.start()
        try:
            cell = await pad.execute(
                "llm = get_llm(); print(hasattr(llm, 'generate_object') and callable(llm.generate_object))"
            )
            assert cell.stdout.strip() == "True"
            assert cell.error is None
        finally:
            await pad.close()

    async def test_api_key_bridged(self, monkeypatch):
        """ANTON_ANTHROPIC_API_KEY should be bridged to ANTHROPIC_API_KEY."""
        monkeypatch.setenv("ANTON_ANTHROPIC_API_KEY", "sk-ant-test-123")
        # Remove ANTHROPIC_API_KEY if set, to test the bridge
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        pad = make_scratchpad(name="key-test", coding_model="test-model")
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('ANTHROPIC_API_KEY') == 'sk-ant-test-123')"
            )
            assert cell.stdout.strip() == "True"
        finally:
            await pad.close()

    @pytest.mark.parametrize(("inherit_server_env", "expected"), [(True, "True"), (False, "False")])
    async def test_scratchpad_ds_env_none_keeps_inherited_ds_vars_only_in_a_cli_cell(
        self, monkeypatch, inherit_server_env, expected
    ):
        """scratchpad_ds_env=None (default): a CLI cell keeps inherited DS_*
        vars; any other host's cell gets none."""
        monkeypatch.setenv("DS_POSTGRES_PROD__PASSWORD", "inherited-secret")
        pad = make_scratchpad(name="ds-env-none", inherit_server_env=inherit_server_env)
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_POSTGRES_PROD__PASSWORD') == 'inherited-secret')"
            )
            assert cell.stdout.strip() == expected
        finally:
            await pad.close()

    async def test_scratchpad_ds_env_empty_strips_all_inherited_ds_vars(self, monkeypatch):
        """An explicit empty dict (empty vault / all connections disabled)
        strips every inherited DS_* var — none are added back."""
        monkeypatch.setenv("DS_POSTGRES_PROD__PASSWORD", "should-not-leak")
        pad = make_scratchpad(name="ds-env-empty", scratchpad_ds_env={})
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_POSTGRES_PROD__PASSWORD', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "NOT_FOUND"
        finally:
            await pad.close()

    async def test_scratchpad_ds_env_only_exposes_explicit_keys(self, monkeypatch):
        """Only the DS_* pairs in scratchpad_ds_env are visible — a DS_* var
        inherited for a different connection is stripped even though a
        DIFFERENT DS_* var was explicitly allowed, and an inherited value for
        the SAME key is overridden, not merged."""
        monkeypatch.setenv("DS_SLACK_MAIN__BOT_TOKEN", "wrong-conversation-token")
        monkeypatch.setenv("DS_POSTGRES_PROD__PASSWORD", "stale-inherited-value")
        pad = make_scratchpad(
            name="ds-env-scoped",
            scratchpad_ds_env={"DS_POSTGRES_PROD__PASSWORD": "right-conversation-secret"},
        )
        await pad.start()
        try:
            cell = await pad.execute(
                "import os\n"
                "print(os.environ.get('DS_POSTGRES_PROD__PASSWORD', 'NOT_FOUND'))\n"
                "print(os.environ.get('DS_SLACK_MAIN__BOT_TOKEN', 'NOT_FOUND'))"
            )
            lines = cell.stdout.strip().splitlines()
            assert lines[0] == "right-conversation-secret"
            assert lines[1] == "NOT_FOUND"
        finally:
            await pad.close()

    async def test_set_scratchpad_ds_env_overrides_before_reset(self):
        """set_scratchpad_ds_env() takes effect on the NEXT start()/reset(),
        not retroactively on an already-running process."""
        pad = make_scratchpad(name="override-test")
        await pad.start()
        try:
            pad.set_scratchpad_ds_env({"DS_TEST__KEY": "new-value"})
            await pad.reset()
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_TEST__KEY', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "new-value"
        finally:
            await pad.close()

    async def test_workspace_env_overlay_applied(self):
        """workspace_env_overlay adds its keys to the subprocess env."""
        pad = make_scratchpad(
            name="workspace-env-test",
            workspace_env_overlay={"MY_PROJECT_VAR": "project-value"},
        )
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('MY_PROJECT_VAR', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "project-value"
        finally:
            await pad.close()

    @pytest.mark.parametrize(
        ("name", "inherit_server_env", "expected"),
        [
            ("ALREADY_SET_VAR", True, "parent-value"),
            # Off the allowlist: the filter drops the server's value, so the
            # .env one takes its place.
            ("ALREADY_SET_VAR", False, "project-value"),
            ("HTTPS_PROXY", False, "parent-value"),
        ],
    )
    async def test_workspace_env_overlay_never_overrides_inherited(
        self, monkeypatch, name, inherit_server_env, expected
    ):
        """The project .env never replaces a value the cell gets from the
        server; it fills only names the cell would otherwise lack."""
        monkeypatch.setenv(name, "parent-value")
        pad = make_scratchpad(
            name="workspace-env-no-override",
            workspace_env_overlay={name: "project-value"},
            inherit_server_env=inherit_server_env,
        )
        await pad.start()
        try:
            cell = await pad.execute(
                f"import os; print(os.environ.get({name!r}, 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == expected
        finally:
            await pad.close()

    async def test_workspace_env_overlay_cannot_smuggle_ds_vars(self):
        """A project .env must not be able to define a DS_* the vault did not
        — the overlay lands before the DS_* strip."""
        pad = make_scratchpad(
            name="workspace-env-no-ds",
            scratchpad_ds_env={},
            workspace_env_overlay={"DS_FAKE__PASSWORD": "from-dotenv"},
        )
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('DS_FAKE__PASSWORD', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "NOT_FOUND"
        finally:
            await pad.close()

    @pytest.mark.parametrize(
        ("inherit_server_env", "expected"), [(True, "inherited-value"), (False, "NOT_FOUND")]
    )
    async def test_workspace_env_overlay_none_leaves_only_a_cli_cells_env_unchanged(
        self, monkeypatch, inherit_server_env, expected
    ):
        """workspace_env_overlay=None (default): a CLI cell keeps an unrelated
        inherited var; any other host's cell gets only the allowlisted names."""
        monkeypatch.setenv("SOME_INHERITED_VAR", "inherited-value")
        pad = make_scratchpad(name="workspace-env-none", inherit_server_env=inherit_server_env)
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('SOME_INHERITED_VAR', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == expected
        finally:
            await pad.close()

    async def test_scratchpad_model_not_leaked_when_unconfigured(self, monkeypatch):
        """An inherited ANTON_SCRATCHPAD_MODEL must not reach a pad that has
        no coding model configured."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_MODEL", "inherited-model")
        pad = make_scratchpad(name="ds-env-no-model")  # coding_model="" by default
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('ANTON_SCRATCHPAD_MODEL', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "NOT_FOUND"
        finally:
            await pad.close()

    async def test_scratchpad_provider_not_leaked_when_unconfigured(self, monkeypatch):
        """An inherited ANTON_SCRATCHPAD_PROVIDER must not reach a pad that
        has no coding provider configured."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PROVIDER", "inherited-provider")
        pad = make_scratchpad(name="ds-env-no-provider", coding_provider="")
        await pad.start()
        try:
            cell = await pad.execute(
                "import os; print(os.environ.get('ANTON_SCRATCHPAD_PROVIDER', 'NOT_FOUND'))"
            )
            assert cell.stdout.strip() == "NOT_FOUND"
        finally:
            await pad.close()


class TestScratchpadVenv:
    async def test_venv_created_on_start(self):
        """Venv directory should be created when the scratchpad starts."""
        pad = make_scratchpad(name="venv-test")
        await pad.start()
        try:
            assert pad._venv_dir is not None
            assert os.path.isdir(pad._venv_dir)
            assert pad._venv_python is not None
            assert os.path.isfile(pad._venv_python)
        finally:
            await pad.close()

    async def test_venv_persisted_on_close(self):
        """Venv directory should be preserved when the scratchpad is closed."""
        pad = make_scratchpad(name="venv-close")
        await pad.start()
        venv_dir = pad._venv_dir
        assert os.path.isdir(venv_dir)
        await pad.close()
        # Venv directory persists on disk
        assert os.path.isdir(venv_dir)
        # But internal pointers are cleared
        assert pad._venv_dir is None
        assert pad._venv_python is None
        # Cleanup
        import shutil
        shutil.rmtree(venv_dir, ignore_errors=True)

    async def test_venv_persists_across_reset(self):
        """Venv should survive a reset (only the process restarts)."""
        pad = make_scratchpad(name="venv-reset")
        await pad.start()
        venv_dir = pad._venv_dir
        try:
            await pad.reset()
            assert pad._venv_dir == venv_dir
            assert os.path.isdir(venv_dir)
        finally:
            await pad.close()

    async def test_subprocess_uses_venv_python(self):
        """The subprocess should run with the venv's Python executable."""
        pad = make_scratchpad(name="venv-exec")
        await pad.start()
        try:
            cell = await pad.execute("import sys; print(sys.executable)")
            assert cell.error is None
            assert pad._venv_dir in cell.stdout.strip()
        finally:
            await pad.close()

    async def test_system_packages_available(self):
        """System site-packages should be accessible (e.g. pydantic from parent env)."""
        pad = make_scratchpad(name="venv-syspkg")
        await pad.start()
        try:
            cell = await pad.execute("import pydantic; print(pydantic.__name__)")
            assert cell.error is None
            assert cell.stdout.strip() == "pydantic"
        finally:
            await pad.close()


class TestVenvPersistence:
    """Tests for persistent venv recycling across sessions."""

    async def test_venv_recycled_on_restart(self, tmp_path):
        """Close + reopen same name → packages remembered."""
        import shutil
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="recycle", _venvs_base=venvs_base)
        await pad.start()
        await pad.install_packages(["cowsay"])
        venv_dir = pad._venv_dir
        await pad.close()

        # Venv persists on disk with requirements.txt
        assert os.path.isdir(venv_dir)
        req_path = os.path.join(venv_dir, "requirements.txt")
        assert os.path.isfile(req_path)
        with open(req_path) as f:
            assert "cowsay" in f.read()

        # Reopen — should recycle the existing venv
        pad2 = make_scratchpad(name="recycle", _venvs_base=venvs_base)
        await pad2.start()
        try:
            assert "cowsay" in pad2._installed_packages
            cell = await pad2.execute("import cowsay; print('ok')")
            assert cell.error is None
            assert cell.stdout.strip() == "ok"
        finally:
            await pad2.close()
            shutil.rmtree(venvs_base, ignore_errors=True)

    async def test_venv_nuked_on_version_mismatch(self, tmp_path, monkeypatch):
        """Wrong .python_version → recreates venv."""
        import shutil
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="ver-mismatch", _venvs_base=venvs_base)
        await pad.start()
        venv_dir = pad._venv_dir
        await pad.close()

        # Tamper with the .python_version file
        ver_path = os.path.join(venv_dir, ".python_version")
        with open(ver_path, "w") as f:
            f.write("2.7\n")

        # Reopen — should detect mismatch, nuke, and recreate
        pad2 = make_scratchpad(name="ver-mismatch", _venvs_base=venvs_base)
        await pad2.start()
        try:
            assert pad2._venv_dir is not None
            # The new venv should have the correct version
            with open(os.path.join(pad2._venv_dir, ".python_version")) as f:
                saved = f.read().strip()
            import sys as _sys
            assert saved == f"{_sys.version_info.major}.{_sys.version_info.minor}"
        finally:
            await pad2.close()
            shutil.rmtree(venvs_base, ignore_errors=True)

    async def test_venv_nuked_on_corruption(self, tmp_path):
        """Delete Python binary → recreates venv."""
        import shutil
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="corrupt", _venvs_base=venvs_base)
        await pad.start()
        venv_dir = pad._venv_dir
        python_path = pad._venv_python
        await pad.close()

        # Delete the Python binary to simulate corruption
        os.remove(python_path)

        # Reopen — should detect corruption, nuke, and recreate
        pad2 = make_scratchpad(name="corrupt", _venvs_base=venvs_base)
        await pad2.start()
        try:
            assert pad2._venv_dir is not None
            assert pad2._venv_python is not None
            assert os.path.isfile(pad2._venv_python)
            cell = await pad2.execute("print('alive')")
            assert cell.error is None
            assert cell.stdout.strip() == "alive"
        finally:
            await pad2.close()
            shutil.rmtree(venvs_base, ignore_errors=True)

    async def test_remove_deletes_persistent_venv(self, tmp_path):
        """ScratchpadManager.remove() fully deletes the persistent venv dir."""
        import shutil
        mgr = make_manager(workspace_path=tmp_path)
        try:
            pad = await mgr.get_or_create("deleteme")
            venv_dir = pad._venv_dir
            assert os.path.isdir(venv_dir)
            await mgr.remove("deleteme")
            assert not os.path.exists(venv_dir)
        finally:
            await mgr.close_all()
            shutil.rmtree(tmp_path / ".anton", ignore_errors=True)

    async def test_requirements_saved_on_close(self, tmp_path):
        """requirements.txt is written when pad has installed packages."""
        import shutil
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="req-save", _venvs_base=venvs_base)
        await pad.start()
        await pad.install_packages(["cowsay"])
        await pad.close()

        req_path = os.path.join(str(venvs_base / "req-save"), "requirements.txt")
        assert os.path.isfile(req_path)
        with open(req_path) as f:
            contents = f.read()
        assert "cowsay" in contents
        shutil.rmtree(venvs_base, ignore_errors=True)


class TestScratchpadInstall:
    async def test_install_packages_success(self):
        """install_packages should install a package into the venv."""
        pad = make_scratchpad(name="install-test")
        await pad.start()
        try:
            result = await pad.install_packages(["cowsay"])
            assert "cowsay" in result.lower() or "already satisfied" in result.lower() or "already installed" in result.lower()
            # Verify the package is importable
            cell = await pad.execute("import cowsay; print('ok')")
            assert cell.error is None
            assert cell.stdout.strip() == "ok"
        finally:
            await pad.close()

    async def test_install_empty_list(self):
        """install_packages with empty list returns a message."""
        pad = make_scratchpad(name="install-empty")
        await pad.start()
        try:
            result = await pad.install_packages([])
            assert "no packages" in result.lower()
        finally:
            await pad.close()

    async def test_install_invalid_package(self):
        """install_packages with a bogus name should report failure."""
        pad = make_scratchpad(name="install-bad")
        await pad.start()
        try:
            result = await pad.install_packages(["this-package-does-not-exist-xyz123"])
            assert "failed" in result.lower() or "error" in result.lower()
        finally:
            await pad.close()

    async def test_install_survives_reset(self):
        """Packages installed before a reset should still be available after."""
        pad = make_scratchpad(name="install-reset")
        await pad.start()
        try:
            await pad.install_packages(["cowsay"])
            await pad.reset()
            cell = await pad.execute("import cowsay; print('ok')")
            assert cell.error is None
            assert cell.stdout.strip() == "ok"
        finally:
            await pad.close()


class TestProgressAndTimeouts:
    async def test_progress_function_available_in_namespace(self):
        """progress() should be callable in scratchpad code."""
        pad = make_scratchpad(name="progress-ns")
        await pad.start()
        try:
            cell = await pad.execute("print(callable(progress))")
            assert cell.error is None
            assert cell.stdout.strip() == "True"
        finally:
            await pad.close()

    async def test_progress_resets_inactivity_timeout(self, monkeypatch):
        """Code that calls progress() frequently should survive even with a short inactivity timeout."""
        monkeypatch.setenv("ANTON_CELL_INACTIVITY_TIMEOUT", "2")
        monkeypatch.setenv("ANTON_CELL_TIMEOUT_DEFAULT", "10")
        pad = make_scratchpad(name="progress-keep-alive")
        await pad.start()
        try:
            code = (
                "import time\n"
                "for i in range(3):\n"
                "    progress(f'step {i}')\n"
                "    time.sleep(1)\n"
                "print('done')\n"
            )
            cell = await pad.execute(code)
            assert cell.error is None
            assert cell.stdout.strip() == "done"
        finally:
            await pad.close()

    async def test_silence_kill_names_liveness(self, monkeypatch):
        """A worker that sends no liveness signal is killed on the silence window.

        Since ENG-578 the runtime heartbeats on a working cell's behalf, so a
        plain sleep survives; disabling the heartbeat simulates a dead/wedged
        worker and must still be killed — with the liveness wording, not the
        old "no output" story.
        """
        monkeypatch.setenv("ANTON_CELL_INACTIVITY_TIMEOUT", "2")
        monkeypatch.setenv("ANTON_CELL_TIMEOUT_DEFAULT", "60")
        monkeypatch.setenv("ANTON_SCRATCHPAD_HEARTBEAT_INTERVAL", "0")
        pad = make_scratchpad(name="no-progress")
        await pad.start()
        try:
            cell = await pad.execute("import time; time.sleep(30)")
            assert cell.error is not None
            assert "liveness" in cell.error.lower()
        finally:
            await pad.close()

    async def test_execute_streaming_yields_progress(self):
        """execute_streaming() should yield progress strings and a final Cell."""
        pad = make_scratchpad(name="streaming")
        await pad.start()
        try:
            code = (
                "progress('hello')\n"
                "progress('world')\n"
                "print('result')\n"
            )
            items = []
            async for item in pad.execute_streaming(code):
                items.append(item)

            # Should have at least 2 progress strings and 1 Cell
            progress_items = [i for i in items if isinstance(i, str)]
            cell_items = [i for i in items if isinstance(i, Cell)]
            assert len(progress_items) >= 2
            assert "hello" in progress_items[0]
            assert "world" in progress_items[1]
            assert len(cell_items) == 1
            assert cell_items[0].stdout.strip() == "result"
            assert cell_items[0].error is None
        finally:
            await pad.close()

    async def test_compute_timeouts_no_estimate(self):
        """No estimate should use defaults."""
        from anton.core.backends.utils import compute_timeouts as _compute_timeouts
        total, inactivity = _compute_timeouts(0)
        assert total == 120.0
        assert inactivity == 30.0

    async def test_compute_timeouts_with_estimate(self):
        """Estimate scales the total with no cap; inactivity is clamped to cell_inactivity_max (default 60)."""
        from anton.core.backends.utils import compute_timeouts as _compute_timeouts

        # Small estimate: max(10*2, 10+30) = max(20, 40) = 40
        total, inactivity = _compute_timeouts(10)
        assert total == 40.0
        assert inactivity == 30.0  # max(5, 30) = 30, under the cap

        # Medium estimate: max(60*2, 60+30) = max(120, 90) = 120
        total, inactivity = _compute_timeouts(60)
        assert total == 120.0
        assert inactivity == 30.0  # max(30, 30) = 30, under the cap

        # Large estimate: total still scales, inactivity is capped at 60
        total, inactivity = _compute_timeouts(300)
        assert total == 600.0
        assert inactivity == 60.0  # min(max(150, 30), 60) = 60

        # Very large estimate: total keeps scaling so long-but-active cells
        # can run; the silence window stays capped.
        total, inactivity = _compute_timeouts(1000)
        assert total == 2000.0
        assert inactivity == 60.0  # min(max(500, 30), 60) = 60

    async def test_compute_timeouts_inactivity_cap_is_configurable(self):
        """cell_inactivity_max bounds the silence window regardless of estimate."""
        from anton.core.backends import utils as _utils
        from anton.core.settings import CoreSettings

        # est=300 would scale inactivity to 150s without the cap; with the
        # default cap (60) it is clamped, and the cap is tunable via settings.
        total, inactivity = _utils.compute_timeouts(300)
        assert inactivity == float(CoreSettings().cell_inactivity_max)
        assert total == 600.0  # total is intentionally left uncapped

    async def test_compute_timeouts_total_max_capped_by_default(self):
        """cell_total_max defaults to 1h. Since the liveness heartbeat keeps
        deliberately-quiet cells alive (ENG-578), a deadlock or infinite loop
        beats like a working cell — this ceiling is the only bound that ends
        it, so it must be on out of the box (and generous enough for a
        throttled batch campaign)."""
        from anton.core.settings import CoreSettings
        assert CoreSettings().cell_total_max == 3600

    async def test_compute_timeouts_total_max_backstop(self, monkeypatch):
        """When set, cell_total_max bounds the total; inactivity stays capped."""
        from anton.core.backends.utils import compute_timeouts as _compute_timeouts
        monkeypatch.setenv("ANTON_CELL_TOTAL_MAX", "300")
        total, inactivity = _compute_timeouts(1000)
        assert total == 300.0  # min(2000, 300)
        assert inactivity == 60.0


class TestSampleFunction:
    async def test_sample_available_in_namespace(self):
        """sample() should be callable in scratchpad code."""
        pad = make_scratchpad(name="sample-ns")
        await pad.start()
        try:
            cell = await pad.execute("print(callable(sample))")
            assert cell.error is None
            assert cell.stdout.strip() == "True"
        finally:
            await pad.close()

    async def test_sample_dict_preview(self):
        """sample() on a dict should show keys and truncated values."""
        pad = make_scratchpad(name="sample-dict")
        await pad.start()
        try:
            cell = await pad.execute(
                "d = {'name': 'Alice', 'age': 30, 'city': 'NYC'}\n"
                "sample(d)"
            )
            assert cell.error is None
            assert "[sample:dict]" in cell.stdout
            assert "Keys (3)" in cell.stdout
            assert "'name'" in cell.stdout
            assert "'Alice'" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_list_preview(self):
        """sample() on a list should show length and first/last items."""
        pad = make_scratchpad(name="sample-list")
        await pad.start()
        try:
            cell = await pad.execute(
                "data = list(range(100))\n"
                "sample(data)"
            )
            assert cell.error is None
            assert "[sample:list]" in cell.stdout
            assert "Length: 100" in cell.stdout
            assert "[0]" in cell.stdout
            assert "95 more" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_string_preview(self):
        """sample() on a string should show length and a preview."""
        pad = make_scratchpad(name="sample-str")
        await pad.start()
        try:
            cell = await pad.execute(
                "s = 'hello world' * 100\n"
                "sample(s)"
            )
            assert cell.error is None
            assert "[sample:str]" in cell.stdout
            assert "Length: 1100" in cell.stdout
            assert "hello world" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_full_mode(self):
        """sample(var, mode='full') should show more content."""
        pad = make_scratchpad(name="sample-full")
        await pad.start()
        try:
            cell = await pad.execute(
                "d = {f'key_{i}': i for i in range(20)}\n"
                "sample(d, mode='full')"
            )
            assert cell.error is None
            # Full mode uses json.dumps for dicts
            assert '"key_0"' in cell.stdout
            assert '"key_19"' in cell.stdout
        finally:
            await pad.close()

    async def test_sample_set(self):
        """sample() on a set should show length and items."""
        pad = make_scratchpad(name="sample-set")
        await pad.start()
        try:
            cell = await pad.execute(
                "s = {1, 2, 3, 4, 5}\n"
                "sample(s)"
            )
            assert cell.error is None
            assert "[sample:set]" in cell.stdout
            assert "Length: 5" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_custom_object(self):
        """sample() on an unknown object should show type and repr."""
        pad = make_scratchpad(name="sample-obj")
        await pad.start()
        try:
            cell = await pad.execute(
                "class Foo:\n"
                "    def __init__(self): self.x = 42\n"
                "    def __repr__(self): return 'Foo(x=42)'\n"
                "sample(Foo())"
            )
            assert cell.error is None
            assert "[sample:Foo]" in cell.stdout
            assert "Foo(x=42)" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_bytes(self):
        """sample() on bytes should show length and preview."""
        pad = make_scratchpad(name="sample-bytes")
        await pad.start()
        try:
            cell = await pad.execute("sample(b'hello world')")
            assert cell.error is None
            assert "[sample:bytes]" in cell.stdout
            assert "Length: 11 bytes" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_named(self):
        """sample() with _name parameter should include the label."""
        pad = make_scratchpad(name="sample-named")
        await pad.start()
        try:
            cell = await pad.execute(
                "x = [1, 2, 3]\n"
                "sample(x, _name='my_list')"
            )
            assert cell.error is None
            assert "my_list" in cell.stdout
            assert "list" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_empty_dict(self):
        """sample() on an empty dict should not crash."""
        pad = make_scratchpad(name="sample-empty")
        await pad.start()
        try:
            cell = await pad.execute("sample({})")
            assert cell.error is None
            assert "Keys (0)" in cell.stdout
        finally:
            await pad.close()

    async def test_sample_empty_list(self):
        """sample() on an empty list should not crash."""
        pad = make_scratchpad(name="sample-empty-list")
        await pad.start()
        try:
            cell = await pad.execute("sample([])")
            assert cell.error is None
            assert "Length: 0" in cell.stdout
        finally:
            await pad.close()


class TestSessionPersistence:
    """ENG-1124 — the namespace must survive the pad process being replaced.

    In the product a new `ChatSession` (and so a new `ScratchpadManager`) is built for
    every user turn, which spawns a brand-new interpreter for the same pad name. Closing
    the pad and reopening it under the same name is that turn boundary.
    """

    async def test_namespace_survives_restart(self, tmp_path, monkeypatch):
        """Variables, imports and agent-defined functions survive a pad restart."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="persist", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        cell = await pad.execute(
            "import json\n"
            "master_df = {'a': [1, 2, 3]}\n"
            "def style_title(x):\n"
            "    return f'<b>{x}</b>'\n"
            "print('built')\n"
        )
        assert cell.error is None
        await pad.close()

        pad2 = make_scratchpad(name="persist", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            # This is the exact shape that failed for the reporting customer:
            # `NameError: name 'master_df' is not defined` on the first cell of the
            # next turn, which forced a full rebuild.
            cell = await pad2.execute(
                "print(len(master_df['a']), style_title('x'), json.dumps([1]))"
            )
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "3 <b>x</b> [1]"
        finally:
            await pad2.cleanup()

    async def test_variables_are_cleared_when_a_connection_is_gone(self, tmp_path, monkeypatch):
        """ENG-3305: a variable can hold a copy of a connection secret.

        The next turn's output scrubber knows only the connections that turn
        still has, so restoring such a copy after its connection was removed
        would print the secret in clear.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(
            name="gone", _venvs_base=venvs_base, session_id="c",
            scratchpad_ds_env={"DS_A": "a-secret-value"},
        )
        await pad.start()
        cell = await pad.execute("import os\nkept = os.environ['DS_A']")
        assert cell.error is None, cell.error
        await pad.close()

        pad2 = make_scratchpad(
            name="gone", _venvs_base=venvs_base, session_id="c", scratchpad_ds_env={},
        )
        await pad2.start()
        try:
            cell = await pad2.execute("print('kept' in dir())")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "False"
            assert "A connection this conversation used is gone" in cell.logs
        finally:
            await pad2.cleanup()

    @pytest.mark.parametrize(
        "restart_env",
        [
            {"DS_A": "a-secret-value", "DS_B": "b-secret-value"},
            {"DS_A": "a-secret-value", "DS_B": "b-secret-value", "DS_C": "added-later"},
        ],
        ids=["unchanged", "one-added"],
    )
    async def test_variables_survive_when_every_connection_is_still_there(
        self, tmp_path, monkeypatch, restart_env
    ):
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(
            name="kept", _venvs_base=venvs_base, session_id="c",
            scratchpad_ds_env={"DS_A": "a-secret-value", "DS_B": "b-secret-value"},
        )
        await pad.start()
        cell = await pad.execute("import os\nkept = os.environ['DS_A']")
        assert cell.error is None, cell.error
        await pad.close()

        pad2 = make_scratchpad(
            name="kept", _venvs_base=venvs_base, session_id="c", scratchpad_ds_env=restart_env,
        )
        await pad2.start()
        try:
            cell = await pad2.execute("print(kept == os.environ['DS_A'])")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "True"
            assert "cleared" not in cell.logs
        finally:
            await pad2.cleanup()

    async def test_namespace_isolated_per_pad_name(self, tmp_path, monkeypatch):
        """A different pad name must not see another pad's namespace."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="pad-one", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        await pad.execute("secret = 'one'")
        await pad.close()

        other = make_scratchpad(name="pad-two", _venvs_base=venvs_base, session_id="c")
        await other.start()
        try:
            cell = await other.execute("print('secret' in dir())")
            assert cell.stdout.strip() == "False"
        finally:
            await other.cleanup()

    async def test_oversized_namespace_is_skipped_and_reported(self, tmp_path, monkeypatch):
        """Over the cap we skip the write and say so on `logs` — never on `error`.

        `error` would feed the consecutive-error circuit breaker and the resilience
        nudge, turning a snapshot problem into an apparent cell failure.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        monkeypatch.setenv("ANTON_SCRATCHPAD_SESSION_MAX_BYTES", "2048")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="too-big", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        try:
            cell = await pad.execute("blob = 'x' * 200000\nprint('made')")
            # Reported, and NEVER on `error` — that would feed the circuit breaker.
            assert cell.error is None
            assert "NOT saved" in cell.logs and "cap" in cell.logs
        finally:
            await pad.cleanup()

    async def test_no_session_path_reports_instead_of_pretending(self, tmp_path, monkeypatch):
        """Persistence on but no path → say so, don't silently no-op (the ENG-1124 bug)."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="nopath", _venvs_base=venvs_base, session_id="c")
        # Simulate an unwritable snapshot dir — start() then leaves the env var unset.
        monkeypatch.setattr(pad, "_session_snapshot_path", lambda **kw: None)
        await pad.start()
        try:
            cell = await pad.execute("print('ran')")
            assert cell.error is None
            assert cell.stdout.strip() == "ran"
            assert "ANTON_SCRATCHPAD_SESSION_PATH is unset" in cell.logs
        finally:
            await pad.cleanup()

    async def test_namespace_isolated_per_session_id(self, tmp_path, monkeypatch):
        """Same pad name in two conversations must not share state.

        Without conversation scoping, two conversations in one workspace that both use
        the pad name the agent likes (`main`, `analysis`, …) would read each other's
        variables — wrong, and a confidentiality problem when a datasource was only
        enabled in one of them.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        first = make_scratchpad(name="main", _venvs_base=venvs_base, session_id="conv-a")
        await first.start()
        await first.execute("secret = 'from-conv-a'")
        await first.close()

        second = make_scratchpad(name="main", _venvs_base=venvs_base, session_id="conv-b")
        await second.start()
        try:
            cell = await second.execute("print('secret' in dir())")
            assert cell.stdout.strip() == "False"
        finally:
            await second.cleanup()

        # ...and conversation A still has its own state on a later turn.
        again = make_scratchpad(name="main", _venvs_base=venvs_base, session_id="conv-a")
        await again.start()
        try:
            cell = await again.execute("print(secret)")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "from-conv-a"
        finally:
            await again.cleanup()

    def test_snapshot_path_contains_a_traversing_pad_name(self, tmp_path):
        """A model-chosen pad name flows into a path, so it must not escape the root.

        The runtime refuses such a name outright; the snapshot path stays
        inside its root even for a name that reaches it some other way.
        """
        from anton.core.backends.local import snapshot_file

        with pytest.raises(ValueError, match="'..'"):
            make_scratchpad(name="../../etc/passwd", _venvs_base=tmp_path / "venvs", session_id="conv")
        path = snapshot_file(tmp_path / "venvs", "conv", "../../etc/passwd")
        assert path is not None
        root = (tmp_path / "venvs").parent / "scratchpad-sessions"
        assert str(path.resolve()).startswith(str(root.resolve()))
        assert ".." not in path.parts

    async def test_reset_still_clears_state(self, tmp_path, monkeypatch):
        """`reset` is documented as "clearing all state" — persistence must not defeat it.

        Regression guard: with a snapshot on disk, restarting the process would reload it
        and `reset` would silently stop resetting anything.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(
            name="resettable", _venvs_base=tmp_path / "venvs", session_id="conv"
        )
        await pad.start()
        try:
            await pad.execute("kept = 'before reset'")
            cell = await pad.execute("print(kept)")
            assert cell.stdout.strip() == "before reset"

            await pad.reset()

            cell = await pad.execute("print('kept' in dir())")
            assert cell.stdout.strip() == "False"
        finally:
            await pad.cleanup()

    async def test_cleanup_removes_the_snapshot(self, tmp_path, monkeypatch):
        """`remove` deletes the venv; it must not leave the namespace pickle behind."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(
            name="disposable", _venvs_base=tmp_path / "venvs", session_id="conv"
        )
        await pad.start()
        await pad.execute("x = 1")
        snapshot = pad._session_snapshot_path()
        assert snapshot is not None and snapshot.exists()
        await pad.cleanup()
        assert not snapshot.exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
    async def test_a_snapshot_writes_through_no_link_at_a_temp_name(self, tmp_path, monkeypatch):
        """The pad wrote its snapshot to ``<snapshot>.<pid>.tmp`` through whatever held that name, then moved
        that name over the snapshot, which the next pad loads as code."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(name="planted", _venvs_base=tmp_path / "venvs", session_id="conv")
        await pad.start()
        try:
            snapshot = pad._session_snapshot_path()
            assert snapshot is not None and pad._proc is not None
            elsewhere = tmp_path / "elsewhere.pkl"
            elsewhere.write_bytes(b"not the pad's namespace")
            snapshot.with_name(f"{snapshot.name}.{pad._proc.pid}.tmp").symlink_to(elsewhere)

            cell = await pad.execute("x = 1")

            assert cell.error is None
            assert elsewhere.read_bytes() == b"not the pad's namespace"
            assert not snapshot.is_symlink() and snapshot.is_file()
        finally:
            await pad.cleanup()

    async def test_agent_variable_shadowing_a_helper_name_survives(self, tmp_path, monkeypatch):
        """Adversarial: `sample` is both an injected helper and a plausible variable.

        Excluding helpers from the snapshot *by name* silently destroyed the agent's
        data — `sample = df.sample(100)` came back as `<function sample>` on the next
        turn, with no error. Two things are needed: exclude helpers by identity (so a
        rebound name is treated as data), and inject with `setdefault` (because the
        injections run after the snapshot is loaded and would otherwise clobber it).
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="shadow", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        await pad.execute("sample = [1, 2, 3]\nprogress = 0.5")
        await pad.close()

        pad2 = make_scratchpad(name="shadow", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            cell = await pad2.execute("print(sample, progress)")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "[1, 2, 3] 0.5"
        finally:
            await pad2.cleanup()

    async def test_helpers_still_injected_for_a_pad_that_never_rebound_them(
        self, tmp_path, monkeypatch
    ):
        """The other direction: `setdefault` must not stop the helpers being injected."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(name="fresh", _venvs_base=tmp_path / "venvs", session_id="c")
        await pad.start()
        try:
            cell = await pad.execute("print(callable(sample), callable(progress))")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "True True"
        finally:
            await pad.cleanup()

    async def test_pad_names_that_sanitise_alike_do_not_share_a_snapshot(
        self, tmp_path, monkeypatch
    ):
        """Adversarial: `'my pad'` and `'my_pad'` both sanitise to `my_pad`.

        Without a digest in the filename they shared one snapshot, so one pad loaded
        the other's namespace — the same cross-contamination the per-conversation
        scoping exists to prevent, just within a conversation.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        a = make_scratchpad(name="my pad", _venvs_base=venvs_base, session_id="c")
        await a.start()
        await a.execute("who = 'space'")
        await a.close()

        b = make_scratchpad(name="my_pad", _venvs_base=venvs_base, session_id="c")
        await b.start()
        try:
            cell = await b.execute("print('who' in dir())")
            assert cell.stdout.strip() == "False", "distinct pads must not share a snapshot"
        finally:
            await b.cleanup()

    async def test_oversized_snapshot_aborts_the_write_instead_of_finishing_it(
        self, tmp_path, monkeypatch
    ):
        """The cap must bound the COST, not just what we keep.

        Writing the whole pickle and then deleting it meant a huge namespace paid a
        full serialise + write on every cell — the exact cost the cap exists to avoid.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        monkeypatch.setenv("ANTON_SCRATCHPAD_SESSION_MAX_BYTES", "4096")
        pad = make_scratchpad(name="huge", _venvs_base=tmp_path / "venvs", session_id="c")
        await pad.start()
        try:
            cell = await pad.execute("blob = 'x' * 500000\nprint('made')")
            assert cell.error is None
            assert "NOT saved" in cell.logs and "cap" in cell.logs
            snapshot = pad._session_snapshot_path()
            assert snapshot is not None
            # No snapshot, and no abandoned temp file left behind.
            assert not snapshot.exists()
            assert list(snapshot.parent.glob("*.tmp")) == []
        finally:
            await pad.cleanup()

    async def test_one_unpicklable_object_does_not_lose_the_rest(self, tmp_path, monkeypatch):
        """A live DB connection must not take the whole namespace down with it.

        Pickling is all-or-nothing per file, so before this a single unpicklable value
        lost everything. The objects that fail are exactly the ones long stateful tasks
        hold — `sqlite3.Connection`, sockets (SMTP for a mail campaign), generators — so
        the workloads that most need persistence were the ones getting none of it.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="withconn", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        cell = await pad.execute(
            "import sqlite3\n"
            "conn = sqlite3.connect(':memory:')\n"
            "master_df = {'a': [1, 2, 3]}\n"
            "rates = 0.458\n"
        )
        assert cell.error is None
        # Reported, naming the casualty, and never on `error`.
        assert "conn" in cell.logs and "could not be preserved" in cell.logs
        await pad.close()

        pad2 = make_scratchpad(name="withconn", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            cell = await pad2.execute(
                "print(master_df['a'], rates, 'conn' in dir())"
            )
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "[1, 2, 3] 0.458 False"
        finally:
            await pad2.cleanup()

    async def test_file_handle_does_not_truncate_its_file_on_restart(
        self, tmp_path, monkeypatch
    ):
        """ENG-1726: a leftover `'w'` handle must never reach the snapshot.

        dill reconstructs a pickled file object by re-calling `open()` with the
        original mode — even for an already-closed handle — so loading a snapshot
        holding `fh` from `with open(path, 'w') as fh:` truncated the file on disk.
        In cloud mode the snapshot is reloaded on every turn, which wiped artifact
        files turn after turn (empty index.html published to S3).
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        target = tmp_path / "index.html"
        pad = make_scratchpad(name="writer", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        cell = await pad.execute(
            f"with open({str(target)!r}, 'w') as fh:\n"
            "    fh.write('<html>content</html>')\n"
            "kept = 'alive'\n"
        )
        assert cell.error is None, cell.error
        # The casualty is reported by name, on `logs`, never on `error`.
        assert "fh" in cell.logs and "could not be preserved" in cell.logs
        assert target.read_text() == "<html>content</html>"
        await pad.close()

        pad2 = make_scratchpad(name="writer", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            cell = await pad2.execute("print(kept, 'fh' in dir())")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "alive False"
            # The point of the ticket: the file the handle pointed at is intact.
            assert target.read_text() == "<html>content</html>"
        finally:
            await pad2.cleanup()

    async def test_file_handle_nested_in_a_container_is_not_persisted(
        self, tmp_path, monkeypatch
    ):
        """A handle hidden inside a container pickles without error too.

        An isinstance check on the value would miss it; the byte-scan of the
        serialised blob is what catches the nested case.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        target = tmp_path / "log.txt"
        target.write_text("first line\n")
        pad = make_scratchpad(name="nested", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        cell = await pad.execute(
            f"box = {{'sink': open({str(target)!r}, 'w')}}\n"
            "box['sink'].write('rewritten')\n"
            "box['sink'].close()\n"
            "safe = 7\n"
        )
        assert cell.error is None, cell.error
        assert "box" in cell.logs and "could not be preserved" in cell.logs
        await pad.close()

        pad2 = make_scratchpad(name="nested", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            cell = await pad2.execute("print(safe, 'box' in dir())")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "7 False"
            assert target.read_text() == "rewritten"
        finally:
            await pad2.cleanup()

    async def test_legacy_snapshot_with_a_file_handle_is_not_materialised(
        self, tmp_path, monkeypatch
    ):
        """A snapshot file can hold a handle the dump-side filter never saw.

        Loading such a snapshot must drop the handle instead of re-opening (and
        truncating) its file.
        """
        import dill

        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        target = tmp_path / "victim.html"
        legacy = open(target, "w")
        legacy.write("precious")
        legacy.close()
        blob = dill.dumps(legacy)  # pickles fine: a closed 'w' handle

        pad = make_scratchpad(name="legacy", _venvs_base=venvs_base, session_id="c")
        snapshot = pad._session_snapshot_path(create=True)
        assert snapshot is not None
        # The on-disk envelope format of scratchpad_boot (magic, version, blobs,
        # DS_* names).
        envelope = ("__anton_snapshot__", 3, {"legacy": blob, "ok": dill.dumps(42)}, ())
        with open(snapshot, "wb") as f:
            dill.dump(envelope, f)

        await pad.start()
        try:
            cell = await pad.execute("print(ok, 'legacy' in dir())")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "42 False"
            # The handle was refused, so its file was not truncated by the load.
            assert target.read_text() == "precious"
            assert "legacy" in cell.logs and "file handle" in cell.logs
        finally:
            await pad.cleanup()

    async def test_unpicklable_warning_is_not_repeated_every_cell(self, tmp_path, monkeypatch):
        """Told once, not on every cell — and the per-key scan runs once, not per cell."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(name="quiet", _venvs_base=tmp_path / "venvs", session_id="c")
        await pad.start()
        try:
            first = await pad.execute("import socket\nsck = socket.socket()\nkeep = 1")
            assert "could not be preserved" in first.logs
            second = await pad.execute("print('again')")
            assert "could not be preserved" not in (second.logs or "")
        finally:
            await pad.cleanup()

    async def test_rebinding_an_unpicklable_name_to_data_is_retried(self, tmp_path, monkeypatch):
        """The skip is keyed on the object, not the name — a rebind must be persisted."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="rebind", _venvs_base=venvs_base, session_id="c")
        await pad.start()
        await pad.execute("import socket\nthing = socket.socket()")
        await pad.execute("thing = 'now just a string'")
        await pad.close()

        pad2 = make_scratchpad(name="rebind", _venvs_base=venvs_base, session_id="c")
        await pad2.start()
        try:
            cell = await pad2.execute("print(thing)")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "now just a string"
        finally:
            await pad2.cleanup()

    async def test_no_persistence_without_a_session_id(self, tmp_path, monkeypatch):
        """A runtime with no conversation scope must not persist anywhere.

        There used to be a shared `_no-session` fallback bucket. That is a
        confidentiality boundary, not a convenience: cowork-server's transient
        `CredentialProbe` builds a `ChatSession` with **no** session id and parses `DS_*`
        datasource credentials in the scratchpad, and `ANTON_SCRATCHPAD_PERSIST_SESSION`
        is process-global — so a probe inherits it once any normal chat has enabled it.
        With a shared bucket those credentials reach disk on a predictable path and a
        later probe reusing the pad name reloads them.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(name="unscoped", _venvs_base=venvs_base)  # no session_id
        await pad.start()
        try:
            cell = await pad.execute("secret = 'DS_POSTGRES_PROD__PASSWORD'")
            assert cell.error is None
            # Says so rather than silently pretending to persist.
            assert "ANTON_SCRATCHPAD_SESSION_PATH is unset" in cell.logs
            assert pad._session_snapshot_path() is None
            # And nothing was written anywhere under the snapshot tree.
            sessions = venvs_base.parent / "scratchpad-sessions"
            assert not sessions.exists() or list(sessions.rglob("*.pkl")) == []
        finally:
            await pad.cleanup()

    async def test_a_non_path_safe_session_id_is_refused(self, tmp_path, monkeypatch):
        """`_safe_segment` is not injective, so refuse rather than transform.

        `tenant/a` and `tenant_a` would sanitise to one directory. Transforming the id
        would also break the path cowork-server computes when it prunes, so the id must
        be path-safe as supplied. A UUID — what every real host passes — is unchanged.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        for bad in ["tenant/a", "../escape", ".hidden", "a b"]:
            pad = make_scratchpad(name="p", _venvs_base=tmp_path / "venvs", session_id=bad)
            assert pad._session_snapshot_path() is None, bad
        ok = make_scratchpad(
            name="p", _venvs_base=tmp_path / "venvs",
            session_id="e08a7ebd-e83c-4353-b0b9-550280b5bdd0",
        )
        assert ok._session_snapshot_path() is not None

    async def test_value_survives_repeated_restarts_not_just_one(self, tmp_path, monkeypatch):
        """Regression: the helper-identity fix worked for exactly ONE restart.

        `_INJECTED_HELPERS` was built from `namespace` *after* injection, so on the first
        restore it recorded the agent's own restored value as though it were our helper —
        and the next dump then excluded it. `sample` came back correct on turn 2 and was
        `<function sample>` from turn 3 on. Caught in review; my original test only did
        one restart.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        first = make_scratchpad(name="many", _venvs_base=venvs_base, session_id="c")
        await first.start()
        await first.execute("sample = [1, 2, 3]")
        await first.close()

        for _ in range(3):
            pad = make_scratchpad(name="many", _venvs_base=venvs_base, session_id="c")
            await pad.start()
            cell = await pad.execute("print(repr(sample))")
            await pad.close()
            assert cell.stdout.strip() == "[1, 2, 3]", cell.stdout


_HELPER_MODULE_SRC = (
    "class Campaign:\n"
    "    def __init__(self, name):\n"
    "        self.name = name\n"
    "    def send(self):\n"
    "        return 'sent ' + self.name\n"
)


def _write_and_import_helper(module: str = "campaign_engine") -> str:
    """Cell source that authors a local module, imports it, and binds an instance.

    This is the shape ENG-1124's dill probe never covered: its agent-defined functions
    were declared *inside* the exec namespace (pickled by value, always fine), never in
    a .py file the agent wrote. dill stores objects from a real module by REFERENCE to
    that module, which is the whole bug.
    """
    return (
        "import sys, os\n"
        f"open({module + '.py'!r}, 'w').write({_HELPER_MODULE_SRC!r})\n"
        # The agent adds cwd itself — Python never does. This works for the rest of
        # THIS process and is gone by the time the next one loads the snapshot.
        "sys.path.insert(0, os.getcwd())\n"
        f"import {module}\n"
        f"c = {module}.Campaign('august')\n"
        "rates = 0.458\n"
    )


async def test_cells_use_the_worktree_and_persist_in_the_project(tmp_path, monkeypatch):
    from pathlib import Path

    from anton.core.backends.wire import ARTIFACTS_ROOT_ENV
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.utils.scratchpad import WriteGate, workspace_discovery_names
    from anton.core.utils.write_check import find_cell_writes
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
    workspace = Workspace(tmp_path / "project")
    workspace.initialize()
    (workspace.base / "project.txt").touch()
    first, second = tmp_path / "first", tmp_path / "second"
    for tree in (first, second):
        tree.mkdir()
        (tree / "tree.txt").touch()

    def session(tree):
        return ChatSession(ChatSessionConfig(
            llm_client=make_mock_llm(), workspace=workspace, cell_working_directory=tree,
            session_id=tree.name,
        ))

    for tree in (first, second):
        chat = session(tree)
        try:
            manager = chat._scratchpads
            assert manager.workspace_path == workspace.base
            assert workspace_discovery_names(manager)["root"] == ["tree.txt"]
            gate = WriteGate()
            await gate.begin_turn(manager=manager)
            assert gate.snapshots[0].root == tree
            assert "tree.txt" in gate.snapshots[0].files
            relative = find_cell_writes(code="open('project.txt', 'w').write('new')",
                                        earlier=(), snapshots=gate.snapshots)
            assert not any(change.held for change in relative.files)
            absolute = find_cell_writes(code=f"open({str(workspace.base / 'project.txt')!r}, 'w').write('edit')",
                                        earlier=(), snapshots=gate.snapshots)
            assert any(change.held for change in absolute.files)
            pad = await manager.get_or_create("work")
            cwd = await pad.execute("import os; print(os.getcwd())")
            assert Path(cwd.stdout.strip()) == tree.resolve()
            artifacts = await pad.execute(f"print(os.environ[{ARTIFACTS_ROOT_ENV!r}])")
            assert Path(artifacts.stdout.strip()) == workspace.artifacts_dir.resolve()
            saved = await pad.execute(_write_and_import_helper())
            assert saved.error is None
        finally:
            await chat.close()
        assert (tree / "campaign_engine.py").is_file()
        assert not (tree / ".anton").exists()

    reopened = session(first)
    try:
        pad = await reopened._scratchpads.get_or_create("work")
        restored = await pad.execute("print(c.send(), rates)")
        assert restored.error is None
        assert restored.stdout.strip() == "sent august 0.458"
    finally:
        await reopened.close()
    assert not (workspace.base / "campaign_engine.py").exists()
    assert (workspace.base / ".anton" / "scratchpad-venvs").is_dir()


async def test_cells_in_a_worktree_find_the_workspaces_own_artifacts_folder(tmp_path):
    """A host may keep artifacts outside the Project's .anton; cells in a worktree
    find that folder, not one the runtime guesses from the Project's path."""
    from pathlib import Path

    from anton.config.settings import AntonSettings
    from anton.core.backends.wire import ARTIFACTS_ROOT_ENV
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    elsewhere = tmp_path / "artifacts-elsewhere"
    workspace = Workspace(tmp_path / "project", settings=AntonSettings(_env_file=None, artifacts_dir=str(elsewhere)))
    workspace.initialize()
    tree = tmp_path / "tree"
    tree.mkdir()
    chat = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=workspace, cell_working_directory=tree))
    try:
        pad = await chat._scratchpads.get_or_create("main")
        ran = await pad.execute(f"import os; print(os.environ[{ARTIFACTS_ROOT_ENV!r}])")
        assert ran.error is None, ran.error
        assert Path(ran.stdout.strip()) == elsewhere.resolve()
    finally:
        await chat.close()


def test_a_pad_outside_its_workspace_needs_the_artifacts_folder(tmp_path):
    with pytest.raises(ValueError, match="artifacts_dir"):
        LocalScratchpadRuntime(
            name="main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
            workspace_path=tmp_path / "project", cell_working_directory=tmp_path / "tree",
        )


async def test_file_tools_and_write_approval_use_all_assigned_worktrees(tmp_path):
    import json
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import handle_read_text_file, handle_select_path
    from anton.core.utils.scratchpad import WriteGate
    from anton.core.utils.write_check import find_cell_writes
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    project, primary, secondary = (tmp_path / name for name in ("project", "first", "second"))
    for root in (project, primary, secondary):
        root.mkdir()
        (root / "README.md").write_text(root.name)
    ws = Workspace(project)
    ws.initialize()
    (ws.artifacts_dir / "saved.txt").write_text("saved in Project")
    chat = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=ws,
                       cell_working_directory=primary, worktree_dirs=(primary, secondary, secondary)))
    try:
        for path, marker in [("README.md", primary.name), (str(secondary / "README.md"), secondary.name),
                             (str((ws.artifacts_dir / "saved.txt").relative_to(project)), "saved in Project")]:
            result = await handle_read_text_file(chat, {"path": path})
            assert result.ok and marker in result.content
        private = await handle_read_text_file(chat, {"path": ".anton/anton.md"})
        assert not private.ok and private.reason == "access_denied"
        outside = tmp_path / "outside.md"
        outside.write_text("outside")
        assert not (await handle_read_text_file(chat, {"path": str(outside)})).ok
        for folder in (primary, secondary):
            query = {"pattern": "README.md"}
            if folder == secondary:
                query["base_dir"] = str(folder)
            chosen = json.loads(await handle_select_path(chat, query))
            assert chosen["path"] == str(folder / "README.md")
        gate = WriteGate()
        await gate.begin_turn(manager=chat._scratchpads)
        assert {snapshot.root for snapshot in gate.snapshots} == {primary, secondary, project}
        assert len(gate.snapshots) == 3
        file = str(secondary / "README.md")
        writes = find_cell_writes(code=f"open({file!r}, 'w').close()", earlier=(), snapshots=gate.snapshots)
        assert any(change.held and file in change.paths for change in writes.files)
    finally:
        await chat.close()

    ordinary = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=ws))
    try:
        result = await handle_read_text_file(ordinary, {"path": "README.md"})
        assert result.ok and result.content.rstrip().endswith("project")
        gate = WriteGate()
        await gate.begin_turn(manager=ordinary._scratchpads)
        assert [(snapshot.root, snapshot.label) for snapshot in gate.snapshots] == [(project, "project")]
    finally:
        await ordinary.close()


def _worktree_chat(tmp_path, *names: str):
    """A Project with an initialized workspace, and a chat whose host assigned
    it the checkouts `names` (the cells' own first), each a linked worktree of
    the Project's repository."""
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace
    from tests.conftest import link_worktree, make_mock_llm

    ws = Workspace(tmp_path / "project")
    ws.initialize()
    trees = tuple(link_worktree(ws.base, tmp_path / name) for name in names)
    chat = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=ws, cell_working_directory=trees[0], worktree_dirs=trees,
    ))
    return chat, ws, trees


def _png_bytes(color: str) -> bytes:
    """A 4 x 4 PNG header that read_image sniffs, its tail naming the color so each file differs."""
    import struct

    ihdr = struct.pack(">II", 4, 4) + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 4 + color.encode()


async def test_a_read_of_the_project_checkout_names_the_same_file_in_the_chats_checkout(tmp_path):
    from anton.core.tools.tool_handlers import handle_read_text_file

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    project = ws.base
    for root in (project, tree):
        (root / "src").mkdir()
        (root / "src" / "login.py").write_text(f"login in {root.name}")
    (project / ".env").write_text("SECRET=1")
    (ws.artifacts_dir / "notes.md").write_text("artifact notes")
    drafts = project / ".anton" / "skill_drafts" / "deploy"
    drafts.mkdir(parents=True)
    (drafts / "SKILL.md").write_text("draft skill")
    try:
        instead = f"Error: This chat works in {tree}; read {tree / 'src' / 'login.py'} instead."
        # By absolute path, and by a relative path that climbs out of the checkout into the Project.
        for path in (str(project / "src" / "login.py"), "../project/src/login.py"):
            refused = await handle_read_text_file(chat, {"path": path})
            assert (refused.ok, refused.reason, refused.content) == (False, "access_denied", instead)
        relative = await handle_read_text_file(chat, {"path": "src/login.py"})
        assert relative.ok and "login in tree" in relative.content
        # A Project dot-file stays hidden; there is no copy of it to offer.
        hidden = await handle_read_text_file(chat, {"path": str(project / ".env")})
        assert not hidden.ok and "dot-file" in hidden.content and "This chat works in" not in hidden.content
        for path, marker in [(str(ws.artifacts_dir / "notes.md"), "artifact notes"),
                             (".anton/artifacts/notes.md", "artifact notes"),
                             (str(drafts / "SKILL.md"), "draft skill"),
                             (".anton/skill_drafts/deploy/SKILL.md", "draft skill")]:
            result = await handle_read_text_file(chat, {"path": path})
            assert result.ok and marker in result.content, (path, result.content)
    finally:
        await chat.close()


async def test_read_text_file_in_a_worktree_chat_refuses_a_file_outside_its_folders_without_naming_the_project(
    tmp_path,
):
    from anton.core.tools.tool_handlers import handle_read_text_file

    chat, ws, _ = _worktree_chat(tmp_path, "tree")
    notes = tmp_path / "elsewhere" / "notes.md"
    notes.parent.mkdir()
    notes.write_text("elsewhere")
    outside = "outside this chat's checkouts, the artifacts and the conversation's attachments"
    try:
        text = await handle_read_text_file(chat, {"path": str(notes)})
        assert (text.ok, text.reason) == (False, "access_denied")
        assert text.content == (
            f"Error: access denied: {notes} is {outside}. "
            "If the user wants you to use this file, ask them to attach it to the conversation."
        )
    finally:
        await chat.close()


async def test_a_project_holding_its_repositories_names_each_files_copy_in_its_repositorys_checkout(tmp_path):
    """A Project folder may hold its repositories in subfolders, the chat a
    checkout of each: a Project file maps through the repository that holds
    it, and a Project file no checkout's repository holds is outside this
    chat's checkouts, with no path named that isn't there."""
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import _image_references, handle_read_image, handle_read_text_file
    from anton.workspace import Workspace
    from tests.conftest import link_worktree, make_mock_llm

    ws = Workspace(tmp_path / "project")
    ws.initialize()
    project = ws.base
    alpha, beta = project / "alpha", project / "beta"
    first, second = link_worktree(alpha, tmp_path / "first"), link_worktree(beta, tmp_path / "second")
    for root in (alpha, beta, first, second):
        (root / "src").mkdir(parents=True)
        (root / "src" / "main.py").write_text(f"main in {root.name}")
        (root / "docs").mkdir()
        (root / "docs" / "arch.png").write_bytes(_png_bytes(root.name))
    (project / "notes.md").write_text("the Project's own notes")
    (project / "cover.png").write_bytes(_png_bytes("black"))
    chat = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=ws, cell_working_directory=first, worktree_dirs=(first, second),
    ))
    outside = "outside this chat's checkouts, the artifacts and the conversation's attachments"
    try:
        for repository, checkout in ((alpha, first), (beta, second)):
            text = await handle_read_text_file(chat, {"path": str(repository / "src" / "main.py")})
            assert (text.ok, text.reason) == (False, "access_denied")
            assert text.content == f"Error: This chat works in {checkout}; read {checkout / 'src' / 'main.py'} instead."
            image = await handle_read_image(chat, {"file_path": str(repository / "docs" / "arch.png")})
            assert (image.ok, image.reason) == (False, "access_denied")
            assert image.content == f"Error: This chat works in {checkout}; read {checkout / 'docs' / 'arch.png'} instead."
            assert _image_references(chat, [str(repository / "docs" / "arch.png")]) == (
                [], f"This chat works in {checkout}; read {checkout / 'docs' / 'arch.png'} instead.",
            )
        notes = await handle_read_text_file(chat, {"path": str(project / "notes.md")})
        assert (notes.ok, notes.reason) == (False, "access_denied")
        assert notes.content == (
            f"Error: access denied: {project / 'notes.md'} is {outside}. "
            "If the user wants you to use this file, ask them to attach it to the conversation."
        )
        cover = await handle_read_image(chat, {"file_path": str(project / "cover.png")})
        assert (cover.ok, cover.reason) == (False, "access_denied")
        assert cover.content == f"Error: access denied: {project / 'cover.png'} is {outside}."
        assert _image_references(chat, [str(project / "cover.png")]) == (
            [], f"access denied: {project / 'cover.png'} is {outside}.",
        )
    finally:
        await chat.close()


async def test_read_image_in_a_worktree_chat_reads_a_temp_file_as_a_desktop_chat_does(tmp_path):
    """Only the Project checkout's files are turned away: a chart a cell saved
    in a temp folder reads back as it does in an ordinary desktop chat."""
    import base64

    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import handle_read_image
    from tests.conftest import make_mock_llm

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    project = ws.base
    chart = tmp_path / "tmp" / "chart.png"
    chart.parent.mkdir()
    chart.write_bytes(_png_bytes("red"))
    (project / "docs").mkdir()
    (project / "docs" / "arch.png").write_bytes(_png_bytes("blue"))
    (project / ".github").mkdir()
    (project / ".github" / "logo.png").write_bytes(_png_bytes("green"))
    ordinary = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=ws))
    try:
        for session in (chat, ordinary):
            image = await handle_read_image(session, {"file_path": str(chart)})
            assert image.ok is True, image.content
            assert base64.b64decode(image.content[0]["source"]["data"]) == chart.read_bytes()
        refused = await handle_read_image(chat, {"file_path": str(project / "docs" / "arch.png")})
        assert (refused.ok, refused.reason) == (False, "access_denied")
        assert refused.content == f"Error: This chat works in {tree}; read {tree / 'docs' / 'arch.png'} instead."
        hidden = await handle_read_image(chat, {"file_path": str(project / ".github" / "logo.png")})
        assert (hidden.ok, hidden.reason) == (False, "access_denied")
        assert hidden.content == (
            f"Error: access denied: {project / '.github' / 'logo.png'} is a dot-file or inside a dot-directory."
        )
    finally:
        await chat.close()
        await ordinary.close()


async def test_read_image_in_a_worktree_chat_on_a_narrowed_host_keeps_the_whole_fence(tmp_path):
    """A host that narrows the tool set holds read_image to what read_text_file reads."""
    from anton.core.tools.tool_handlers import handle_read_image

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    chat._tool_allowlist = frozenset({"read_image"})
    project = ws.base
    chart = tmp_path / "tmp" / "chart.png"
    chart.parent.mkdir()
    chart.write_bytes(_png_bytes("red"))
    for root in (project, tree):
        (root / "docs").mkdir()
        (root / "docs" / "arch.png").write_bytes(_png_bytes("blue"))
    try:
        refused = await handle_read_image(chat, {"file_path": str(chart)})
        assert (refused.ok, refused.reason) == (False, "access_denied")
        assert refused.content == (
            f"Error: access denied: {chart} is outside this chat's checkouts, the artifacts and the "
            "conversation's attachments. If the user wants you to see this image, ask them to attach it "
            "to the conversation."
        )
        project_image = await handle_read_image(chat, {"file_path": str(project / "docs" / "arch.png")})
        assert project_image.content == (
            f"Error: This chat works in {tree}; read {tree / 'docs' / 'arch.png'} instead."
        )
        assert (await handle_read_image(chat, {"file_path": "docs/arch.png"})).ok is True
    finally:
        await chat.close()


@pytest.mark.skipif(sys.platform == "win32", reason="the Seatbelt policy is macOS-only")
async def test_read_image_in_a_worktree_chat_under_the_desktop_sandbox_reads_the_cells_temp_folder(tmp_path):
    """Under the desktop sandbox the cells' own temp folder reads as in an
    ordinary chat; the sandbox still refuses what the cells may not read."""
    from types import SimpleNamespace

    from anton.core.backends.seatbelt import SeatbeltSandbox
    from anton.core.tools.tool_handlers import handle_read_image
    from anton.workspace import Workspace
    from tests.conftest import link_worktree

    home = tmp_path / "cowork-home"
    ws = Workspace(home / "projects" / "p")
    ws.initialize()
    tree = link_worktree(ws.base, home / "worktrees" / "tree")
    (home / "secret.png").write_bytes(_png_bytes("black"))
    sandbox = SeatbeltSandbox(
        project_dir=ws.base, private_dir=tmp_path / "private", denied_roots=(home,), worktree_dirs=(tree,),
    )
    sandbox.prepare()
    chart = tmp_path / "private" / "tmp" / "chart.png"
    chart.write_bytes(_png_bytes("red"))
    (ws.base / "chart.png").write_bytes(_png_bytes("blue"))
    session = SimpleNamespace(
        _workspace=ws,
        _scratchpads=SimpleNamespace(worktree_dirs=(tree,), cell_sandbox=None, seatbelt_sandbox=sandbox),
    )

    image = await handle_read_image(session, {"file_path": str(chart)})
    assert image.ok is True, image.content
    project_image = await handle_read_image(session, {"file_path": str(ws.base / "chart.png")})
    assert project_image.content == f"Error: This chat works in {tree}; read {tree / 'chart.png'} instead."
    denied = await handle_read_image(session, {"file_path": str(home / "secret.png")})
    assert (denied.ok, denied.reason) == (False, "access_denied")
    assert "outside the files this conversation may read" in denied.content


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks needs privileges")
async def test_a_project_folder_named_relative_to_the_checkout_refuses_dot_dot_and_links_out(tmp_path):
    from pathlib import Path

    from anton.core.tools.tool_handlers import _checkout_path, handle_read_text_file

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    project = ws.base
    (project / ".anton" / "anton.md").write_text("PRIVATE memory")
    outside = tmp_path / "outside.md"
    outside.write_text("PRIVATE outside")
    uploads = project / ".anton" / "uploads"
    uploads.mkdir()
    (uploads / "memory.md").symlink_to(project / ".anton" / "anton.md")
    (uploads / "outside.md").symlink_to(outside)
    (uploads / "paste.md").write_text("pasted text")
    swapped = tmp_path / "swapped-drafts"
    swapped.mkdir()
    (swapped / "SKILL.md").write_text("PRIVATE swapped")
    (project / ".anton" / "skill_drafts").symlink_to(swapped, target_is_directory=True)
    try:
        escapes = (".anton/artifacts/../anton.md", ".anton/uploads/../anton.md", ".anton/uploads/memory.md",
                   ".anton/uploads/outside.md", ".anton/skill_drafts/SKILL.md", ".anton/anton.md")
        for path in escapes:
            # The helper every file tool resolves a relative path with refuses
            # each one itself, before any tool's own read check.
            with pytest.raises(PermissionError):
                _checkout_path(session=chat, path=Path(path))
            result = await handle_read_text_file(chat, {"path": path})
            assert (result.ok, result.reason) == (False, "access_denied"), path
            assert "PRIVATE" not in result.content, path
        pasted = await handle_read_text_file(chat, {"path": ".anton/uploads/paste.md"})
        assert pasted.ok and "pasted text" in pasted.content
        assert _checkout_path(session=chat, path=Path("src/main.py")) == tree / "src" / "main.py"
    finally:
        await chat.close()


async def test_read_image_in_a_worktree_chat_reads_the_checkout_and_names_it_for_a_project_image(tmp_path):
    import base64

    from anton.core.tools.tool_handlers import handle_read_image

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    project = ws.base
    mine, theirs, chart = _png_bytes("red"), _png_bytes("blue"), _png_bytes("green")
    for root, data in ((project, theirs), (tree, mine)):
        (root / "docs").mkdir()
        (root / "docs" / "arch.png").write_bytes(data)
    (ws.artifacts_dir / "chart.png").write_bytes(chart)
    try:
        relative = await handle_read_image(chat, {"file_path": "docs/arch.png"})
        assert relative.ok is True
        assert base64.b64decode(relative.content[0]["source"]["data"]) == mine
        refused = await handle_read_image(chat, {"file_path": str(project / "docs" / "arch.png")})
        assert (refused.ok, refused.reason) == (False, "access_denied")
        assert refused.content == f"Error: This chat works in {tree}; read {tree / 'docs' / 'arch.png'} instead."
        artifact = await handle_read_image(chat, {"file_path": ".anton/artifacts/chart.png"})
        assert artifact.ok is True
        assert base64.b64decode(artifact.content[0]["source"]["data"]) == chart
    finally:
        await chat.close()


async def test_a_worktree_chat_reads_the_projects_output_folder_and_no_other_anton_data(tmp_path):
    """The cells save to the Project's .anton/output, which the prompt names as
    one the agent may read: the image tools read a chart saved there, by
    absolute and relative path, and read_text_file reads extracted text there.
    The rest of .anton stays refused."""
    import base64

    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import _image_references, handle_read_image, handle_read_text_file
    from tests.conftest import make_mock_llm

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    output = ws.base / ".anton" / "output"
    (output / "extracted_text").mkdir(parents=True)
    chart = _png_bytes("red")
    (output / "chart.png").write_bytes(chart)
    (output / "extracted_text" / "page_0001.txt").write_text("page text")
    (ws.base / ".anton" / "private.png").write_bytes(_png_bytes("black"))
    ordinary = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=ws))
    try:
        assert chat._output_dir == str(output)
        for path in (str(output / "chart.png"), ".anton/output/chart.png"):
            image = await handle_read_image(chat, {"file_path": path})
            assert image.ok is True, (path, image.content)
            assert base64.b64decode(image.content[0]["source"]["data"]) == chart
            refs, error = _image_references(chat, [path])
            assert error is None and len(refs) == 1, (path, error)
        for path in (str(output / "extracted_text" / "page_0001.txt"), ".anton/output/extracted_text/page_0001.txt"):
            text = await handle_read_text_file(chat, {"path": path})
            assert text.ok and "page text" in text.content, (path, text.content)
        private = await handle_read_image(chat, {"file_path": str(ws.base / ".anton" / "private.png")})
        assert private.content == (
            f"Error: access denied: {ws.base / '.anton' / 'private.png'} is a dot-file or inside a dot-directory."
        )
        relative = await handle_read_image(chat, {"file_path": ".anton/private.png"})
        assert (relative.ok, relative.reason) == (False, "access_denied")
        # An ordinary chat's read_text_file keeps refusing its own .anton/output as hidden.
        hidden = await handle_read_text_file(ordinary, {"path": ".anton/output/extracted_text/page_0001.txt"})
        assert not hidden.ok and "dot-file" in hidden.content
    finally:
        await chat.close()
        await ordinary.close()


async def test_read_image_reads_a_dot_path_in_a_project_its_agent_works_in(tmp_path):
    """An agent in a Project with no repository works in the Project folder
    itself, its one checkout: read_image reads there as an ordinary chat does."""
    import base64

    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import handle_read_image
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    ws = Workspace(tmp_path / "project")
    ws.initialize()
    logo = _png_bytes("green")
    (ws.base / ".github").mkdir()
    (ws.base / ".github" / "logo.png").write_bytes(logo)
    chat = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=ws, cell_working_directory=ws.base, worktree_dirs=(ws.base,),
    ))
    try:
        for path in (str(ws.base / ".github" / "logo.png"), ".github/logo.png"):
            image = await handle_read_image(chat, {"file_path": path})
            assert image.ok is True, (path, image.content)
            assert base64.b64decode(image.content[0]["source"]["data"]) == logo
    finally:
        await chat.close()


def _case_insensitive(folder) -> bool:
    return (folder.parent / folder.name.upper()).exists()


async def test_a_worktree_chat_refuses_the_project_named_in_another_case(tmp_path):
    """On a case-insensitive volume, macOS's default, `PROJECT` names the
    Project folder too: the image and text tools answer as for the Project."""
    from anton.core.tools.tool_handlers import handle_read_image, handle_read_text_file

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    if not _case_insensitive(ws.base):
        await chat.close()
        pytest.skip("the temp volume is case-sensitive")
    (ws.base / "docs").mkdir()
    (ws.base / "docs" / "arch.png").write_bytes(_png_bytes("blue"))
    (ws.base / "docs" / "notes.md").write_text("the Project's notes")
    variant = ws.base.parent / ws.base.name.upper() / "docs"
    try:
        image = await handle_read_image(chat, {"file_path": str(variant / "arch.png")})
        assert (image.ok, image.reason) == (False, "access_denied")
        assert image.content == f"Error: This chat works in {tree}; read {tree / 'docs' / 'arch.png'} instead."
        text = await handle_read_text_file(chat, {"path": str(variant / "notes.md")})
        assert text.content == f"Error: This chat works in {tree}; read {tree / 'docs' / 'notes.md'} instead."
    finally:
        await chat.close()


@pytest.mark.parametrize("given", ["absolute", "relative"])
async def test_a_worktree_chats_cells_and_prompt_share_the_hosts_output_folder(tmp_path, given):
    """The host's own output_dir, not a second guess at `.anton/output`, is the
    folder the cells find in their environment: the one the prompt names."""
    from pathlib import Path

    from anton.core.backends.wire import OUTPUT_DIR_ENV
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    ws = Workspace(tmp_path / "project")
    ws.initialize()
    tree = tmp_path / "tree"
    tree.mkdir()
    output_dir, expected = {
        "absolute": (str(tmp_path / "host-output"), tmp_path / "host-output"),
        "relative": ("exports/anton", ws.base / "exports" / "anton"),
    }[given]
    chat = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=ws, cell_working_directory=tree, output_dir=output_dir,
    ))
    try:
        assert chat._output_dir == str(expected)
        pad = await chat._scratchpads.get_or_create("main")
        ran = await pad.execute(f"import os; print(os.environ[{OUTPUT_DIR_ENV!r}])")
        assert ran.error is None, ran.error
        assert Path(ran.stdout.strip()) == expected.resolve()
    finally:
        await chat.close()


async def test_the_reading_files_output_folder_is_the_projects_in_a_worktree_chat(tmp_path, monkeypatch):
    """The skill's own line, run in a real pad: its extracted text lands in the
    Project's .anton/output, never in the agent's checkout, where a commit
    could pick it up. An ordinary chat keeps the relative folder, whatever the
    server's environment holds."""
    import re
    from pathlib import Path

    from anton.core.backends.wire import OUTPUT_DIR_ENV
    from anton.core.memory import skills as skills_mod
    from anton.core.session import ChatSession, ChatSessionConfig
    from tests.conftest import make_mock_llm

    skill = Path(skills_mod.__file__).parent / "builtin_skills" / "reading-files" / "SKILL.md"
    (line,) = re.findall(r"^out_dir = .*$", skill.read_text(), re.M)
    cell = "\n".join([
        "import os, pathlib",
        "path, digest = 'scan.pdf', 'abc123'",
        line,
        "out_dir.mkdir(parents=True, exist_ok=True)",
        "(out_dir / 'page_0001.txt').write_text('page text')",
        "print(out_dir.resolve())",
    ])
    monkeypatch.setenv(OUTPUT_DIR_ENV, str(tmp_path / "server-output"))

    chat, ws, (tree,) = _worktree_chat(tmp_path, "tree")
    try:
        assert chat._output_dir == str(ws.base / ".anton" / "output")
        pad = await chat._scratchpads.get_or_create("main")
        ran = await pad.execute(cell)
        assert ran.error is None, ran.error
        saved = ws.base.resolve() / ".anton" / "output" / "extracted_text" / "scan-abc123"
        assert Path(ran.stdout.strip()) == saved
        assert (saved / "page_0001.txt").read_text() == "page text"
        assert not (tree / ".anton").exists()
    finally:
        await chat.close()

    ordinary = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=ws))
    try:
        assert ordinary._output_dir == ".anton/output"
        pad = await ordinary._scratchpads.get_or_create("main")
        ran = await pad.execute(f"import os; print(os.environ.get({OUTPUT_DIR_ENV!r}, 'unset'))")
        assert ran.stdout.strip() == "unset"
    finally:
        await ordinary.close()
    assert not (tmp_path / "server-output").exists()


def test_an_unsupported_runtime_or_relative_cell_working_directory_is_refused(tmp_path):
    from pathlib import Path

    def legacy_factory(**kwargs):
        raise AssertionError("incompatible runtime should never start")

    with pytest.raises(TypeError, match="does not support cell_working_directory"):
        make_manager(runtime_factory=legacy_factory, cell_working_directory=tmp_path)
    with pytest.raises(ValueError, match="must be an absolute path"):
        make_manager(cell_working_directory=Path("relative"))
    manager = make_manager(runtime_factory=legacy_factory, workspace_path=tmp_path)
    assert manager.cell_working_directory == tmp_path and manager.worktree_dirs == ()


class TestAgentAuthoredModuleSnapshots:
    """ENG-1366 — a namespace holding objects from an agent-written .py file.

    Measured at 8% of cells for one production user, costing a cache-cold reload each
    time. It never surfaced as an error because the agent absorbs the loss by re-reading
    from disk, which is why it survived the fix that was meant to end it.
    """

    async def test_namespace_survives_an_agent_written_local_module(
        self, tmp_path, monkeypatch
    ):
        """The reported bug: one agent-authored helper discarded the whole namespace."""
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        workspace = tmp_path / "ws"
        workspace.mkdir()

        pad = make_scratchpad(
            name="helpermod",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad.start()
        cell = await pad.execute(_write_and_import_helper())
        assert cell.error is None, cell.error
        await pad.close()
        assert (workspace / "campaign_engine.py").exists()

        pad2 = make_scratchpad(
            name="helpermod",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad2.start()
        try:
            cell = await pad2.execute("print(c.send(), rates)")
            # Before the fix: `logs` carried "Failed to load scratchpad session" with
            # ModuleNotFoundError, and BOTH names were gone — not just the helper.
            assert "Failed to load scratchpad session" not in (cell.logs or "")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "sent august 0.458", cell.stdout
        finally:
            await pad2.cleanup()

    async def test_an_unresolvable_value_drops_only_itself(self, tmp_path, monkeypatch):
        """When a reference genuinely cannot be rebuilt, the rest must still load.

        The helper file is deleted between turns, so no `sys.path` entry can save it.
        This is the case the per-value snapshot format exists for: a pickle stream is a
        sequential program, so a single unresolvable reference used to kill everything
        after it too.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        workspace = tmp_path / "ws"
        workspace.mkdir()

        pad = make_scratchpad(
            name="goneaway",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad.start()
        cell = await pad.execute(_write_and_import_helper())
        assert cell.error is None, cell.error
        await pad.close()
        (workspace / "campaign_engine.py").unlink()

        pad2 = make_scratchpad(
            name="goneaway",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad2.start()
        try:
            cell = await pad2.execute("print(rates, 'c' in dir())")
            assert cell.error is None, cell.error
            # The unrelated variable survived; only the helper-backed one is gone.
            assert cell.stdout.strip() == "0.458 False", cell.stdout
            # …and the loss is NAMED, on `logs` and never on `error` (a snapshot
            # problem must not feed the consecutive-error circuit breaker).
            logs = cell.logs or ""
            assert "could not be rebuilt" in logs, logs
            # Match the rendered name list, not a bare "c" — the letter appears in
            # the prose of the note itself, so a substring check would pass even if
            # nothing were named at all.
            named = logs.split("now undefined: ", 1)[1].split(".", 1)[0]
            assert sorted(n.strip() for n in named.split(",")) == [
                "c",
                "campaign_engine",
            ], named
            assert "ModuleNotFoundError" in logs, logs
            assert cell.error is None
        finally:
            await pad2.cleanup()

    async def test_the_workspace_is_not_left_on_syspath(self, tmp_path, monkeypatch):
        """The import path is widened for the load only, not for the agent's cells.

        Guards the load-scoped design against drifting into a process-wide one: the
        workspace is the agent's own directory and may hold files named after stdlib
        modules, so leaving it on `sys.path` would change import resolution for every
        subsequent cell.
        """
        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        workspace = tmp_path / "ws"
        workspace.mkdir()

        pad = make_scratchpad(
            name="scoped",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad.start()
        assert (await pad.execute(_write_and_import_helper())).error is None
        await pad.close()

        pad2 = make_scratchpad(
            name="scoped",
            _venvs_base=venvs_base,
            session_id="c",
            workspace_path=workspace,
        )
        await pad2.start()
        try:
            cell = await pad2.execute(
                "import sys, os\n"
                "here = os.path.realpath(os.getcwd())\n"
                "on_path = any(os.path.realpath(p) == here for p in sys.path)\n"
                # Restored AND not left on the path — the pair is the point.
                "print(c.send(), on_path)\n"
            )
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "sent august False", cell.stdout
        finally:
            await pad2.cleanup()

    async def test_the_snapshot_is_not_a_bare_dict(self, tmp_path, monkeypatch):
        """An anton predating this format must REPORT, not silently load junk.

        The older loader accepts any dict in the session file as the namespace itself.
        A dict envelope would therefore hand it `{'values': ..., '__anton_snapshot__':
        2}` as the agent's variables — every real name gone, nothing said — which is
        the exact silent no-op ENG-1124 exists to end, reachable by a rollback or an
        older desktop build resuming the conversation. A non-dict trips that loader's
        `isinstance(ns, dict)` guard so it starts fresh AND reports.

        Verified against the real staging loader at review time; this pins it so the
        envelope cannot drift back to a dict.
        """
        import dill

        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        pad = make_scratchpad(
            name="notadict", _venvs_base=tmp_path / "venvs", session_id="c"
        )
        await pad.start()
        try:
            assert (await pad.execute("kept = 1")).error is None
            snapshot = pad._session_snapshot_path()
            assert snapshot is not None and snapshot.exists()
            written = dill.loads(snapshot.read_bytes())
            assert not isinstance(written, dict), (
                "a dict snapshot is silently mistaken for a namespace by older anton"
            )
        finally:
            await pad.cleanup()

    @pytest.mark.parametrize("old_format", ["single-stream", "envelope-v2"])
    async def test_a_snapshot_in_an_older_format_is_discarded_once(
        self, tmp_path, monkeypatch, old_format
    ):
        """ENG-3305: an older snapshot does not record which connections it saw.

        A variable in it can hold a copy of a connection secret that the current
        turn no longer scrubs, so it is cleared once, and the snapshot the next
        cell writes loads as usual.
        """
        import dill

        monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
        venvs_base = tmp_path / "venvs"
        pad = make_scratchpad(
            name="legacy", _venvs_base=venvs_base, session_id="c", scratchpad_ds_env={},
        )
        snapshot = pad._session_snapshot_path(create=True)
        assert snapshot is not None
        if old_format == "single-stream":
            # Before ENG-1366: one stream holding the real objects.
            old = {"carried_over": [1, 2, 3]}
        else:
            old = ("__anton_snapshot__", 2, {"carried_over": dill.dumps([1, 2, 3])})
        snapshot.write_bytes(dill.dumps(old))

        await pad.start()
        cell = await pad.execute("print('carried_over' in dir())\nfresh = 1")
        assert cell.error is None, cell.error
        assert cell.stdout.strip() == "False"
        assert "older format" in cell.logs
        await pad.close()

        pad2 = make_scratchpad(
            name="legacy", _venvs_base=venvs_base, session_id="c", scratchpad_ds_env={},
        )
        await pad2.start()
        try:
            cell = await pad2.execute("print(fresh)")
            assert cell.error is None, cell.error
            assert cell.stdout.strip() == "1"
            assert "cleared" not in cell.logs
        finally:
            await pad2.cleanup()


class TestConcurrentTurnsOnDivergentVaults:
    """The ticket's acceptance criteria, at the only boundary that decides
    them: the environment a scratchpad's child process actually receives.

    Two turns run at once on vaults that disagree — same connection name with
    a different password, plus a connection only one of them has. Each cell
    must read its own turn's value, and neither may see the other's.
    """

    @staticmethod
    def _vault(tmp_path, subdir: str, connections: dict[str, dict[str, str]]):
        from anton.core.datasources.data_vault import LocalDataVault

        vault = LocalDataVault(vault_dir=tmp_path / subdir)
        for name, fields in connections.items():
            vault.save("postgres", name, fields, secure_keys=["password"])
        return vault

    async def test_neither_turn_sees_the_others_credentials(self, tmp_path, monkeypatch):
        # The shared process env, polluted the way the old code left it.
        # Neither of these may win over a turn's own vault.
        monkeypatch.setenv("DS_POSTGRES_SHARED__PASSWORD", "leaked-from-elsewhere")
        monkeypatch.setenv("DS_POSTGRES_ONLY_IN_A__PASSWORD", "leaked-from-elsewhere")

        # Turn A also has `only_in_a`, which turn B has disabled — B's vault
        # is the filtered one the harness builds for a disabled connection.
        vault_a = self._vault(tmp_path, "vault_a", {
            "shared": {"password": "turn-a-password"},
            "only_in_a": {"password": "a-only-password"},
        })
        vault_b = self._vault(tmp_path, "vault_b", {
            "shared": {"password": "turn-b-password"},
        })

        code = (
            "import os\n"
            "print(os.environ.get('DS_POSTGRES_SHARED__PASSWORD', 'ABSENT'))\n"
            "print(os.environ.get('DS_POSTGRES_ONLY_IN_A__PASSWORD', 'ABSENT'))"
        )

        async def turn(vault, pad_name: str) -> list[str]:
            mgr = make_manager(data_vault=vault)
            pad = await mgr.get_or_create(pad_name)
            try:
                # Yield after start so the other turn's pad spawns in between.
                await asyncio.sleep(0)
                cell = await pad.execute(code)
                return cell.stdout.strip().splitlines()
            finally:
                await mgr.close_all()

        lines_a, lines_b = await asyncio.gather(
            turn(vault_a, "turn-a-pad"),
            turn(vault_b, "turn-b-pad"),
        )

        # Each turn reads its own vault's value, not the one sitting in the
        # shared process env.
        assert lines_a[0] == "turn-a-password"
        assert lines_b[0] == "turn-b-password"

        # The connection turn B disabled is never reinstated — not by turn A
        # running alongside it, and not by the value left in the process env.
        assert lines_a[1] == "a-only-password"
        assert lines_b[1] == "ABSENT"


def test_injected_helper_names_match_the_boot() -> None:
    """`INJECTED_HELPER_NAMES` is a hand-kept copy of the names the boot
    passes to `_inject_helper`. The write check reads a call to one as bound,
    so a helper added to the boot without adding its name here would get a
    false "can't be checked" card. Collect the boot's injected names from its
    source and pin the two in step."""
    import ast
    import importlib.util
    from pathlib import Path

    from anton.core.backends.wire import INJECTED_HELPER_NAMES

    # Read the boot's source without importing it: the module runs its boot
    # on import, which reads the environment.
    origin = importlib.util.find_spec("anton.core.backends.scratchpad_boot").origin
    tree = ast.parse(Path(origin).read_text())
    injected = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_inject_helper"
        and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
    }
    assert injected == set(INJECTED_HELPER_NAMES)


def test_boot_imports_match_the_boot() -> None:
    """`BOOT_IMPORTS` is a hand-kept copy of the top-level packages the boot
    imports before any cell runs. The write check reads a cell's import of
    one as the module the boot loaded, whatever folder a cell puts on
    `sys.path`, so a name the boot stops importing must leave the set, or a
    module an archive unpacks under that name would run with no card. Pin
    the two in step, from the boot's source."""
    import ast
    import importlib.util
    from pathlib import Path

    from anton.core.backends.wire import BOOT_IMPORTS

    origin = importlib.util.find_spec("anton.core.backends.scratchpad_boot").origin
    tree = ast.parse(Path(origin).read_text())
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported.update(a.name.partition(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module.partition(".")[0])
    assert imported == set(BOOT_IMPORTS)


@pytest.mark.parametrize("code, line", [
    ("x = 1\nraise KeyError('amount')\n", 2),
    ("def f():\n    raise KeyError('amount')\n\nf()\n", 4),
    ("exec(compile('raise KeyError(1)', CELL_FILENAME, 'exec'))\n", 1),
    ("raise ValueError('Traceback (most recent call last):\\n  File \"<scratchpad>\", line 99, in <module>')\n", 1),
], ids=["module-line", "inside-its-own-function", "inside-code-it-compiles-under-the-same-name", "a-line-its-message-names"])
def test_the_stop_line_is_the_frame_of_the_cells_own_code(code, line) -> None:
    """`cell_stopped_at` finds the cell's own frame by its code object in the
    traceback, so neither its own functions, nor code it compiles under the
    boot's file name, nor an error message that spells a frame moves it."""
    import sys

    from anton.core.backends.wire import CELL_FILENAME, cell_stopped_at

    compiled = compile(code, CELL_FILENAME, "exec")
    try:
        exec(compiled, {"CELL_FILENAME": CELL_FILENAME})
    except Exception:
        assert cell_stopped_at(sys.exc_info()[2], compiled) == line
    else:
        raise AssertionError("the cell ran to its end")
    assert cell_stopped_at(None, compiled) is None
