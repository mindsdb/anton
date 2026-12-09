"""`anton sessions`, `anton session <id>` and the dashboard read chat history from HistoryStore."""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from rich.console import Console

import anton.cli as cli_mod
from anton.channel.theme import build_rich_theme
from anton.config.settings import AntonSettings
from anton.memory.history_store import HistoryStore, format_local_time

_LAST = datetime(2026, 12, 9, 10, 42, tzinfo=timezone.utc)


def _console(buf: io.StringIO, width: int) -> Console:
    return Console(file=buf, theme=build_rich_theme("dark"), width=width, no_color=True)


def _settings(tmp_path: Path) -> AntonSettings:
    settings = AntonSettings(memory_enabled=False, _env_file=None)
    settings.resolve_workspace(str(tmp_path))
    return settings


def _save(tmp_path: Path, session_id: str, history: list[dict]) -> None:
    episodes = tmp_path / ".anton" / "episodes"
    HistoryStore(episodes).save(session_id, history)
    path = episodes / f"{session_id}_history.json"
    os.utime(path, (_LAST.timestamp(), _LAST.timestamp()))


@pytest.fixture
def out(monkeypatch) -> io.StringIO:
    buf = io.StringIO()
    monkeypatch.setattr(cli_mod, "console", _console(buf, 200))
    return buf


def _ctx(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(obj={"settings": _settings(tmp_path)})


def test_sessions_lists_chat_history(tmp_path, out):
    _save(tmp_path, "20261208_141530", [
        {"role": "user", "content": "Load [bold]sales.csv"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "now chart it"},
    ])

    cli_mod.list_sessions(_ctx(tmp_path))

    text = out.getvalue()
    assert "20261208_141530" in text
    started = format_local_time(datetime(2026, 12, 8, 14, 15, 30, tzinfo=timezone.utc))
    assert started in text
    assert format_local_time(_LAST) in text
    # Rich markup in user text is printed literally.
    assert "Load [bold]sales.csv" in text


def test_sessions_empty_workspace(tmp_path, out):
    cli_mod.list_sessions(_ctx(tmp_path))
    assert "No sessions found." in out.getvalue()


def test_session_shows_times_turns_and_task(tmp_path, out):
    first = "Build a dashboard of monthly revenue by region " * 4
    _save(tmp_path, "20261208_141530", [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "thanks"},
    ])

    cli_mod.show_session(_ctx(tmp_path), "20261208_141530")

    lines = out.getvalue().splitlines()
    started = format_local_time(datetime(2026, 12, 8, 14, 15, 30, tzinfo=timezone.utc))
    assert lines[:4] == [
        "Session:  20261208_141530",
        f"Started:  {started}",
        f"Last:     {format_local_time(_LAST)}",
        "Turns:    2",
    ]
    task = lines[5].removeprefix("Task: ")
    assert len(task) == 80
    assert task.endswith("...")
    assert first.startswith(task[:-3])


@pytest.mark.parametrize("session_id", ["20990101_000000", "../episodes/20261208_141530"])
def test_session_not_found(tmp_path, out, session_id):
    _save(tmp_path, "20261208_141530", [{"role": "user", "content": "hi"}])

    with pytest.raises(typer.Exit) as exc:
        cli_mod.show_session(_ctx(tmp_path), session_id)

    assert exc.value.exit_code == 1
    assert "not found" in out.getvalue()


def test_dashboard_counts_sessions_with_memory_disabled(tmp_path):
    from anton.channel.branding import render_dashboard

    for sid in ("20261201_100000", "20261202_100000"):
        _save(tmp_path, sid, [{"role": "user", "content": "hi"}])
    buf = io.StringIO()

    render_dashboard(_console(buf, 120), _settings(tmp_path))

    assert "Sessions  2 stored" in buf.getvalue()
