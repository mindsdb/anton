"""Coverage for the exec-time artifact lint hook's html path.

Mirrors `test_tool_handlers_xlsx_lint.py` — same `_FakeStore`/`_make_artifact`
shape, exercising `lint_changed_artifact_files` directly rather than the
standalone `lint_html` (see `test_html_lint.py` for that).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from anton.core.artifacts import report_tools as rt
from anton.core.tools import tool_handlers
from anton.core.tools.tool_handlers import ArtifactFiles, lint_changed_artifact_files, snapshot_existing_artifacts

requires_browser = pytest.mark.skipif(
    not os.environ.get("ANTON_HTML_LINT_BROWSER"),
    reason="ANTON_HTML_LINT_BROWSER not set to a real browser binary",
)

_BROKEN_HTML = """<!DOCTYPE html>
<html>
<head><script src="missing.js"></script></head>
<body><script>undefinedFunctionCallXYZ();</script></body>
</html>
"""


class _FakeStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def folder_for(self, slug: str) -> Path:
        return self.root / slug

    def iter_folders(self):
        return ((child.name, child) for child in self.root.iterdir() if child.is_dir())

    def read_metadata(self, slug: str) -> None:
        # The real store's answer for this file's `{}` metadata.json.
        return None


@pytest.fixture
def store(tmp_path: Path) -> _FakeStore:
    return _FakeStore(tmp_path)


def _make_artifact(store: _FakeStore, slug: str) -> Path:
    folder = store.root / slug
    folder.mkdir()
    (folder / "metadata.json").write_text("{}")
    return folder


def test_the_local_browser_holds_a_page_to_the_hosts_it_is_given(monkeypatch, store: _FakeStore):
    from anton.core.tools import tool_handlers

    seen: list = []
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html", lambda path, *, cell_sandbox, hosts=(): seen.append(hosts) or []
    )
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text("<html><body>ok</body></html>")

    tool_handlers.lint_changed_artifact_files(store, {"dash-abc12345": ArtifactFiles()}, hosts=("data.example.test",))

    assert seen == [("data.example.test",)]


def test_no_browser_configured_says_the_page_was_not_checked(monkeypatch, store: _FakeStore):
    """No browser configured (the cloud, a bare CLI) means the checker can't
    run at all. The cell says so: silence used to read as a pass to an agent
    told that a page that could not be checked gets a line. The line also
    keeps the agent from telling the user the page is unverified: with no
    check on the deployment, every page would carry that warning."""
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text(_BROKEN_HTML)
    before = {"dash-abc12345": ArtifactFiles()}

    lint = lint_changed_artifact_files(store, before)

    assert lint.messages == [f"dash-abc12345/dash.html — {tool_handlers._NO_PAGE_CHECK}"]
    assert tool_handlers._NO_PAGE_CHECK.startswith("not checked in a browser: ")
    assert "Do not tell the user it is unverified or may not display correctly" in tool_handlers._NO_PAGE_CHECK
    assert lint.page_checks == {("dash-abc12345", "dash.html"): "unverified"}


def test_a_configured_browser_that_is_missing_still_says_why(monkeypatch, store: _FakeStore):
    """A deployment that has a browser check whose browser is gone hears the
    failure, never the no-check line that keeps it from the user."""
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", str(store.root / "no-such-browser"))
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text(_BROKEN_HTML)

    lint = lint_changed_artifact_files(store, {"dash-abc12345": ArtifactFiles()})

    assert lint.messages == [
        "dash-abc12345/dash.html — not checked in a browser: the configured browser was not found"
    ]
    assert lint.page_checks == {("dash-abc12345", "dash.html"): "unverified"}


@pytest.mark.skipif(shutil.which("true") is None, reason="no 'true' binary on PATH")
def test_a_configured_browser_that_fails_to_produce_output_says_so(
    monkeypatch, store: _FakeStore
):
    """A browser IS configured here — the run itself just didn't produce a
    usable result (stands in for a crash/timeout/malformed output). The
    cell says the page was not checked, never nothing.

    `shutil.which`, not a hardcoded `/bin/true` — that path doesn't exist on
    macOS (`/usr/bin/true` there), which silently degenerated this into the
    no-browser-at-all case above instead of what it claims to test.
    """
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", shutil.which("true"))  # exits 0, no output
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text(_BROKEN_HTML)
    before = {"dash-abc12345": ArtifactFiles()}

    assert lint_changed_artifact_files(store, before).messages == [
        "dash-abc12345/dash.html — not checked in a browser: the local browser check gave no answer"
    ]


def test_a_clean_load_in_the_local_browser_adds_no_line(monkeypatch, store: _FakeStore):
    """A pass adds no line: a page no browser loaded still gets one, so
    silence means a pass. The record still says it passed."""
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    monkeypatch.setattr("anton.core.artifacts.html_lint.lint_html", lambda path, *, cell_sandbox, hosts=(): [])
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text("<html><body>ok</body></html>")

    lint = tool_handlers.lint_changed_artifact_files(store, {"dash-abc12345": ArtifactFiles()})

    assert lint.messages == []
    assert lint.page_checks == {("dash-abc12345", "dash.html"): "passed"}


def test_a_page_over_the_size_ceiling_says_it_was_not_checked(monkeypatch, store: _FakeStore):
    """The size ceiling used to drop the page before it reached the browser
    pass, with no line and no record."""
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    monkeypatch.setattr(tool_handlers, "_ARTIFACT_LINT_SIZE_CEILING", 1024 * 1024)
    loaded: list[Path] = []
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html", lambda path, *, cell_sandbox, hosts=(): loaded.append(path) or []
    )
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text("<html><body>" + "x" * (1024 * 1024) + "</body></html>")

    lint = tool_handlers.lint_changed_artifact_files(store, {"dash-abc12345": ArtifactFiles()})

    assert loaded == []
    assert lint.messages == ["dash-abc12345/dash.html — not checked in a browser: the page is over 1 MB"]
    assert lint.page_checks == {("dash-abc12345", "dash.html"): "unverified"}


def test_a_page_the_cell_wrote_with_markup_shown_as_text_fails(monkeypatch, store: _FakeStore):
    """Escaped markup loads without an error, so no browser check fails the page."""
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text(rt.page("Exceptions", rt.para("<style>.x{color:red}</style>")))

    lint = lint_changed_artifact_files(store, {"dash-abc12345": ArtifactFiles()})

    assert lint.messages[0].startswith("dash-abc12345/dash.html — the page shows HTML tags as text")
    assert "['<style>', '</style>']" in lint.messages[0]
    assert lint.page_checks == {("dash-abc12345", "dash.html"): "failed"}


def test_markup_shown_as_text_is_reported_only_on_a_page_the_cell_wrote(monkeypatch, store: _FakeStore):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "index.html").write_text(rt.page("Old", rt.para("<div>escaped before this cell</div>")))
    before = snapshot_existing_artifacts(store)
    (folder / "notes.html").write_text(rt.page("Notes", rt.para("Fine.")))

    lint = lint_changed_artifact_files(store, before)

    assert not any("HTML tags as text" in m for m in lint.messages)
    assert ("dash-abc12345", "index.html") not in lint.page_checks


@requires_browser
def test_flags_a_changed_html_artifact(store: _FakeStore):
    folder = _make_artifact(store, "dash-abc12345")
    (folder / "dash.html").write_text(_BROKEN_HTML)
    before = {"dash-abc12345": ArtifactFiles()}

    messages = lint_changed_artifact_files(store, before).messages

    assert any("dash-abc12345/dash.html" in m for m in messages)


@requires_browser
def test_skips_artifacts_the_cell_did_not_touch(store: _FakeStore):
    """A broken page already on disk before this cell ran must not be
    re-flagged every unrelated turn: only a change to its files counts."""
    folder = _make_artifact(store, "dash-abc12345")
    page = folder / "dash.html"
    page.write_text(_BROKEN_HTML)
    before = snapshot_existing_artifacts(store)

    assert lint_changed_artifact_files(store, before).messages == []


def _dashboard(
    tmp_path: Path, *, primary: str | None = "index.html", pages: tuple[str, ...] = ("index.html", "details.html")
):
    """A dashboard whose `pages` read `data.csv`. By default its primary
    `index.html` has a second page beside it."""
    from anton.core.artifacts.store import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    slug = store.create(name="Dash", description="d", type="html-app", primary=primary).slug
    folder = store.root / slug
    for name in pages:
        (folder / name).write_text(f"<html><body>{name}</body></html>")
    (folder / "data.csv").write_text("a,b\n1,2\n")
    return store, slug


@pytest.mark.parametrize(
    ("primary", "pages", "cell", "loaded_pages"),
    [
        ("index.html", ("index.html", "details.html"), "data.csv", ["index.html"]),
        ("index.html", ("index.html", "details.html"), "details.html", ["details.html"]),
        (None, ("index.html", "details.html"), "data.csv", ["index.html"]),
        (None, ("dashboard.html",), "data.csv", ["dashboard.html"]),
        (None, ("summary.html", "details.html"), "data.csv", ["details.html"]),
        ("summary.html", ("summary.html", "details.html"), "data.csv", ["summary.html"]),
    ],
)
def test_the_local_browser_loads_only_the_edited_pages_and_says_nothing_on_a_pass(
    monkeypatch, tmp_path: Path, primary: str | None, pages: tuple[str, ...], cell: str, loaded_pages: list[str]
):
    """Without the render-check service, the local browser loads the page
    the cell edited, or the artifact's main page when the cell changed only
    a file the page reads, the same pages the service would get. The main
    page is the primary, else `index.html`, else the first page by name,
    so an artifact created without a primary still gets one checked. A
    clean page adds no line: the result stays in history and is resent on
    every model call, and silence already means a pass, since a page the
    browser could not load still gets a line."""
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    loaded: list[str] = []
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html",
        lambda path, *, cell_sandbox, hosts=(): loaded.append(path.name) or [],
    )
    store, slug = _dashboard(tmp_path, primary=primary, pages=pages)
    before = tool_handlers.snapshot_existing_artifacts(store)
    (store.root / slug / cell).write_text("changed by this cell")

    lint = tool_handlers.lint_changed_artifact_files(store, before)

    assert loaded == loaded_pages
    assert lint.messages == []
    assert lint.page_checks == {(slug, page): "passed" for page in loaded_pages}


def test_a_host_with_no_browser_names_only_the_page_the_cell_edited(monkeypatch, tmp_path: Path):
    """A cell that edits one page of a two-page artifact, on a host with no
    browser, gets one line, for that page, saying why it was not checked."""
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    store, slug = _dashboard(tmp_path)
    before = tool_handlers.snapshot_existing_artifacts(store)
    (store.root / slug / "details.html").write_text("<html><body>new details</body></html>")

    lint = tool_handlers.lint_changed_artifact_files(store, before)

    assert lint.messages == [f"{slug}/details.html — {tool_handlers._NO_PAGE_CHECK}"]
    assert lint.page_checks == {(slug, "details.html"): "unverified"}


def test_a_finding_on_an_edited_page_still_reaches_the_agent(monkeypatch, tmp_path: Path):
    from anton.core.artifacts.html_lint import HtmlFinding
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html",
        lambda path, *, cell_sandbox, hosts=(): [HtmlFinding(kind="console_error", detail="boom")],
    )
    store, slug = _dashboard(tmp_path)
    before = tool_handlers.snapshot_existing_artifacts(store)
    (store.root / slug / "index.html").write_text("<html><body><script>boom()</script></body></html>")

    lint = tool_handlers.lint_changed_artifact_files(store, before)

    assert lint.messages == [
        f"{slug}/index.html — console_error: boom",
        f"{slug}/index.html — {tool_handlers._repairs_left_line(tool_handlers.REPAIR_CELLS)}",
    ]
    assert lint.page_checks == {(slug, "index.html"): "failed"}


def test_the_local_browser_holds_a_failed_page_to_the_same_repair_budget(monkeypatch, tmp_path: Path):
    """Without the render-check service the local browser checks the page,
    and the second failed repair of it lists no findings either."""
    from anton.core.artifacts.html_lint import HtmlFinding
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "electron")
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html",
        lambda path, *, cell_sandbox, hosts=(): [HtmlFinding(kind="console_error", detail="boom")],
    )
    store, slug = _dashboard(tmp_path)
    key = tool_handlers.PageKey(slug, "index.html")
    for used in range(tool_handlers.REPAIR_CELLS):
        before = tool_handlers.snapshot_existing_artifacts(store)
        (store.root / slug / "index.html").write_text(f"<html><body><script>boom({used})</script></body></html>")
        lint = tool_handlers.lint_changed_artifact_files(
            store, before, failing=frozenset({key}), repairs_used={key: used},
        )
        assert lint.repaired == frozenset({key})

    assert lint.messages == [f"{slug}/index.html — {tool_handlers._NO_REPAIRS_LEFT}"]
    assert lint.page_checks == {key: "failed"}
    assert lint.out_of_repairs == frozenset({key})


def test_a_page_showing_markup_as_text_runs_out_of_repair_cells_without_the_service(monkeypatch, tmp_path: Path):
    """Without the render-check service a page that shows its own markup
    fails before any browser loads it, and the repair cells still run out."""
    from anton.core.tools import tool_handlers

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setattr(
        "anton.core.artifacts.html_lint.lint_html",
        lambda path, *, cell_sandbox, hosts=(): pytest.fail("the page failed before any browser loaded it"),
    )
    store, slug = _dashboard(tmp_path)
    key = tool_handlers.PageKey(slug, "index.html")
    for used in range(tool_handlers.REPAIR_CELLS):
        before = tool_handlers.snapshot_existing_artifacts(store)
        (store.root / slug / "index.html").write_text(
            f"<html><body>&lt;style&gt;.x{{color:red}}&lt;/style&gt;{used}</body></html>"
        )
        lint = tool_handlers.lint_changed_artifact_files(
            store, before, failing=frozenset({key}), repairs_used={key: used},
        )
        assert lint.out_of_repairs == (frozenset({key}) if used else frozenset())

    assert lint.messages == [f"{slug}/index.html — {tool_handlers._NO_REPAIRS_LEFT}"]
