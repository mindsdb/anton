from __future__ import annotations

import json
from pathlib import Path

import pytest

from anton.memory.reconsolidator import needs_reconsolidation, reconsolidate


@pytest.fixture()
def project_dir(tmp_path):
    d = tmp_path / ".anton"
    d.mkdir()
    return d


class TestNeedsReconsolidation:
    def test_no_legacy_no_new(self, project_dir):
        assert needs_reconsolidation(project_dir) is False

    def test_legacy_context_exists(self, project_dir):
        ctx = project_dir / "context"
        ctx.mkdir()
        (ctx / "overview.md").write_text("Python project")
        assert needs_reconsolidation(project_dir) is True

    def test_legacy_learnings_exists(self, project_dir):
        learn = project_dir / "learnings"
        learn.mkdir()
        (learn / "api.md").write_text("API facts")
        assert needs_reconsolidation(project_dir) is True

    def test_already_migrated(self, project_dir):
        # Legacy exists
        ctx = project_dir / "context"
        ctx.mkdir()
        (ctx / "overview.md").write_text("Python project")
        # New also exists
        mem = project_dir / "memory"
        mem.mkdir()
        (mem / "lessons.md").write_text("# Lessons\n- Already migrated")
        assert needs_reconsolidation(project_dir) is False

    def test_empty_legacy_dirs(self, project_dir):
        (project_dir / "context").mkdir()
        (project_dir / "learnings").mkdir()
        # Dirs exist but are empty
        assert needs_reconsolidation(project_dir) is False


class TestReconsolidate:
    def test_migrates_context_files(self, project_dir):
        ctx = project_dir / "context"
        ctx.mkdir()
        (ctx / "stack.md").write_text("Python 3.11\nasyncio-based\nUses pytest")

        actions = reconsolidate(project_dir)
        assert len(actions) >= 1  # At least the summary + 1 file
        assert any("context/stack.md" in a for a in actions)

        # Check new format
        lessons = project_dir / "memory" / "lessons.md"
        assert lessons.exists()
        content = lessons.read_text()
        assert "Python 3.11" in content

    def test_migrates_learnings_files(self, project_dir):
        learn = project_dir / "learnings"
        learn.mkdir()
        (learn / "api_design.md").write_text("## API Design\n\nUse REST conventions\nAlways version your API")
        (learn / "index.json").write_text(json.dumps({
            "api_design": {"topic": "API Design", "summary": "REST conventions"}
        }))

        actions = reconsolidate(project_dir)
        assert any("learnings/api_design.md" in a for a in actions)

        lessons = project_dir / "memory" / "lessons.md"
        assert lessons.exists()
        content = lessons.read_text()
        assert "REST conventions" in content

    def test_no_legacy_returns_empty(self, project_dir):
        actions = reconsolidate(project_dir)
        assert actions == []

    def test_skips_short_lines(self, project_dir):
        ctx = project_dir / "context"
        ctx.mkdir()
        (ctx / "notes.md").write_text("OK\n\nThis is a real fact about the project")

        reconsolidate(project_dir)
        lessons = project_dir / "memory" / "lessons.md"
        content = lessons.read_text()
        assert "OK" not in content.split("\n")  # "OK" alone shouldn't be a lesson
        assert "This is a real fact" in content

    def test_skips_dotfiles_and_dirs(self, project_dir):
        ctx = project_dir / "context"
        ctx.mkdir()
        (ctx / ".hidden").write_text("secret")
        sub = ctx / "subdir"
        sub.mkdir()
        (sub / "nested.md").write_text("nested")
        (ctx / "visible.md").write_text("This is visible content here")

        actions = reconsolidate(project_dir)
        lessons = project_dir / "memory" / "lessons.md"
        content = lessons.read_text()
        assert "secret" not in content
        assert "nested" not in content
        assert "visible content" in content


def test_reconsolidator_resumes_after_mid_migration_crash(tmp_path, monkeypatch):
    from anton.core.memory.hippocampus import Hippocampus

    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "prefs.md").write_text("- Prefer Postgres over CSV exports\n- Keep charts monochrome\n", encoding="utf-8")
    orig_encode = Hippocampus.encode_lesson
    calls = 0

    def crash_on_second(self, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated mid-migration crash")
        return orig_encode(self, *a, **kw)

    assert needs_reconsolidation(tmp_path) is True
    monkeypatch.setattr(Hippocampus, "encode_lesson", crash_on_second)
    with pytest.raises(RuntimeError, match="simulated mid-migration crash"):
        reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is True

    monkeypatch.setattr(Hippocampus, "encode_lesson", orig_encode)
    reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is False
    lessons_text = (tmp_path / "memory" / "lessons.md").read_text(encoding="utf-8")
    assert "Prefer Postgres over CSV exports" in lessons_text
    assert "Keep charts monochrome" in lessons_text


def test_reconsolidator_stays_incomplete_when_a_legacy_file_cannot_be_read(tmp_path, monkeypatch):
    ctx = tmp_path / "context"
    ctx.mkdir()
    flaky = ctx / "prefs.md"
    flaky.write_text("- Prefer Postgres over CSV exports\n", encoding="utf-8")
    orig_read_text = Path.read_text

    def failing_read_text(self, *a, **kw):
        if self == flaky:
            raise OSError("transient read failure")
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is True

    monkeypatch.setattr(Path, "read_text", orig_read_text)
    reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is False
    lessons_text = (tmp_path / "memory" / "lessons.md").read_text(encoding="utf-8")
    assert "Prefer Postgres over CSV exports" in lessons_text


def test_reconsolidator_tolerates_a_malformed_learnings_index(tmp_path):
    learnings = tmp_path / "learnings"
    learnings.mkdir()
    (learnings / "index.json").write_text(json.dumps({"prefs": "not a dict"}), encoding="utf-8")
    (learnings / "prefs.md").write_text("- Prefer Postgres over CSV exports\n", encoding="utf-8")

    reconsolidate(tmp_path)

    assert needs_reconsolidation(tmp_path) is False
    assert "Prefer Postgres" in (tmp_path / "memory" / "lessons.md").read_text(encoding="utf-8")


def test_reconsolidator_gives_up_after_bounded_attempts(tmp_path, monkeypatch):
    ctx = tmp_path / "context"
    ctx.mkdir()
    flaky = ctx / "prefs.md"
    flaky.write_text("- Prefer Postgres over CSV exports\n", encoding="utf-8")
    orig_read_text = Path.read_text

    def failing_read_text(self, *a, **kw):
        if self == flaky:
            raise OSError("always failing")
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    for _ in range(3):
        assert needs_reconsolidation(tmp_path) is True
        reconsolidate(tmp_path)
    # Marker is committed on the next run instead of retrying forever.
    assert needs_reconsolidation(tmp_path) is True
    reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is False


def test_reconsolidator_skips_permanently_unreadable_file(tmp_path):
    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "gone.md").symlink_to(tmp_path / "missing-target")
    (ctx / "prefs.md").write_text("- Prefer Postgres over CSV exports\n", encoding="utf-8")

    reconsolidate(tmp_path)

    assert needs_reconsolidation(tmp_path) is False
