import json
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts import report_tools as rt
from anton.core.artifacts.refresh_data import refresh_data, typed_figures
from anton.core.memory import skills
from anton.core.tools.generate_artifact import observed_data
from anton.core.tools.recall_skill import handle_recall_skill
from anton.core.tools.tool_handlers import handle_scratchpad
from anton.workspace import Workspace


def dashboard(root):
    store = ArtifactStore(root)
    artifact = store.create(name="Counts", description="Daily counts", type="html-app", primary="counts.html")
    folder = store.folder_for(artifact.slug)
    old = {"rows": [{"count": 12, "label": "Monday"}]}
    key = observed_data.identity(old)
    code = f'<script>document.body.textContent = window.ARTIFACT_DATA["{key}"].rows[0].count;</script>'
    page = observed_data.bind(f"<html><head></head><body>{code}</body></html>", {key: old}, checks=True)
    (folder / "counts.html").write_text(page)
    (folder / "observed-data.json").write_text(json.dumps(old))
    return folder, key, code


async def test_skill_refreshes_in_existing_scratchpad(make_session, tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "_BUILTIN_SKILLS_ROOT", Path(skills.__file__).parent / "builtin_skills")
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    workspace = Workspace(tmp_path)
    workspace.initialize()
    folder, key, code = dashboard(workspace.artifacts_dir)
    session = make_session(workspace=workspace)
    session._skill_store = skills.SkillStore(root=tmp_path / "skills")
    try:
        before = session._build_tools()
        assert "update_artifact_data" not in {tool["name"] for tool in before}
        assert "refresh-artifact-data" in await session._build_system_prompt()
        recalled = await handle_recall_skill(session, {"label": "refresh-artifact-data"})
        assert recalled.ok and "from anton.core.artifacts.refresh_data import refresh_data" in recalled.content
        assert session._build_tools() == before
        fresh = {"rows": [{"count": 24, "label": "</script>"}]}
        result = await handle_scratchpad(session, {
            "action": "exec", "name": "dashboard",
            "code": f"from anton.core.artifacts.refresh_data import refresh_data\n"
                    f"undo_refresh = refresh_data({str(folder)!r}, {fresh!r})",
        })
        assert result.ok, result.content
        html = (folder / "counts.html").read_text()
        assert code in html and r"\u003c/script>" in html
        assert observed_data.previous_data(html, fresh) == {key: fresh}
        assert json.loads((folder / "observed-data.json").read_text()) == fresh
        assert folder.name in session._artifacts_touched
        undone = await handle_scratchpad(session, {"action": "exec", "name": "dashboard", "code": "undo_refresh()"})
        assert undone.ok, undone.content
        assert json.loads((folder / "observed-data.json").read_text())["rows"][0]["count"] == 12
    finally:
        await session.close()


@pytest.mark.parametrize("fresh", [
    {"rows": [{"count": 9}]},
    {"rows": [{"count": True, "label": "Monday"}]},
    {"rows": [{"count": 3, "label": "Monday"}], "api_key": "example"},
    {"rows": [{"count": 3, "label": "x" * (4 * 1024 * 1024)}]},
])
def test_invalid_refresh_preserves_both_files(tmp_path, fresh):
    folder, _, _ = dashboard(tmp_path)
    files = [folder / "counts.html", folder / "observed-data.json"]
    before = [p.read_bytes() for p in files]
    with pytest.raises(ValueError):
        refresh_data(folder, fresh)
    assert [p.read_bytes() for p in files] == before


def test_ambiguous_datasets_are_left_intact(tmp_path):
    folder, _, _ = dashboard(tmp_path)
    page = folder / "counts.html"
    html = observed_data.bind(page.read_text(), {"one": [1], "two": [2]})
    page.write_text(html)
    with pytest.raises(ValueError, match="exactly one"):
        refresh_data(folder, [3])
    assert page.read_text() == html


def test_undo_refuses_to_overwrite_a_later_edit(tmp_path):
    folder, _, _ = dashboard(tmp_path)
    undo = refresh_data(folder, {"rows": []})
    page = folder / "counts.html"
    later = page.read_text() + "<!-- later edit -->"
    page.write_text(later)
    with pytest.raises(ValueError, match="changed after"):
        undo()
    assert page.read_text() == later


def test_a_field_only_some_old_rows_carry_stays_optional(tmp_path):
    store = ArtifactStore(tmp_path)
    artifact = store.create(name="Notes", description="Rows", type="html-app", primary="notes.html")
    folder = store.folder_for(artifact.slug)
    old = {"rows": [{"count": 1, "note": "late"}, {"count": 2}]}
    page = observed_data.bind("<html><head></head><body></body></html>", {observed_data.identity(old): old})
    (folder / "notes.html").write_text(page)
    refresh_data(folder, {"rows": [{"count": 3}]})
    with pytest.raises(ValueError, match="count is missing"):
        refresh_data(folder, {"rows": [{"note": "x"}]})


async def test_a_report_with_its_figures_as_text_is_refreshed_in_place(make_session, tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "_BUILTIN_SKILLS_ROOT", Path(skills.__file__).parent / "builtin_skills")
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    workspace = Workspace(tmp_path)
    workspace.initialize()
    store = ArtifactStore(workspace.artifacts_dir)
    artifact = store.create(name="Weekly", description="Totals", type="html-app", primary="weekly.html")
    folder = store.folder_for(artifact.slug)
    page = folder / "weekly.html"
    rt.save(page, rt.page("Weekly", rt.section("Total", rt.para("The total is 12.")),
                          rt.section("Days", rt.table(["Day", "Count"], [["Monday", 12]], id="days")),
                          rt.section("Method", rt.para("Counted by hand."))))
    original = page.read_text()
    with pytest.raises(ValueError, match="exactly one"):
        refresh_data(folder, {"total": 24})

    session = make_session(workspace=workspace)
    session._skill_store = skills.SkillStore(root=tmp_path / "skills")
    try:
        recalled = await handle_recall_skill(session, {"label": "refresh-artifact-data"})
        assert recalled.ok and "from anton.core.artifacts import report_tools as rt" in recalled.content
        result = await handle_scratchpad(session, {
            "action": "exec", "name": "report",
            "code": "from pathlib import Path\nfrom anton.core.artifacts import report_tools as rt\n"
                    f"page = Path({str(page)!r})\noriginal = page.read_bytes()\n"
                    "rt.update(page, {'total-section': rt.para('The total is 24.'), "
                    "'days': rt.table(['Day', 'Count'], [['Monday', 24]], id='days')})",
        })
        assert result.ok, result.content
        assert page.read_text() == original.replace("is 12.", "is 24.").replace(">12<", ">24<")
        assert folder.name in session._artifacts_touched
        undone = await handle_scratchpad(session, {
            "action": "exec", "name": "report", "code": "page.write_bytes(original)"})
        assert undone.ok and page.read_text() == original
    finally:
        await session.close()


async def test_a_page_with_a_dataset_and_figures_as_text_is_refreshed_and_undone_whole(make_session, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    workspace = Workspace(tmp_path)
    workspace.initialize()
    folder, key, _ = dashboard(workspace.artifacts_dir)
    page, data = folder / "counts.html", folder / "observed-data.json"
    page.write_text(page.read_text().replace("<body>", "<body><p id=\"note\">Monday had 12.</p>"))
    before = [page.read_bytes(), data.read_bytes()]
    fresh = {"rows": [{"count": 24, "label": "Monday"}]}
    session = make_session(workspace=workspace)
    try:
        for code in (
            f"from anton.core.artifacts.refresh_data import refresh_data\nundo_refresh = refresh_data({str(folder)!r}, {fresh!r})",
            "from pathlib import Path\nfrom anton.core.artifacts import report_tools as rt\n"
            f"page = Path({str(page)!r})\noriginal = page.read_bytes()",
            "rt.update(page, {'note': 'Monday had 24.'})",
        ):
            result = await handle_scratchpad(session, {"action": "exec", "name": "mixed", "code": code})
            assert result.ok, result.content
        html = page.read_text()
        assert "Monday had 24." in html and observed_data.previous_data(html, fresh) == {key: fresh}
        undone = await handle_scratchpad(session, {
            "action": "exec", "name": "mixed", "code": "page.write_bytes(original)\nundo_refresh()"})
        assert undone.ok, undone.content
        assert [page.read_bytes(), data.read_bytes()] == before
    finally:
        await session.close()


TYPED = '''const all = rows.concat([{ day: "2026-12-12", running: 2248 }]);
title("Updated Sat Dec 12");
lead("2,248");
const bars=[2101,2248];
const TARGET = 2500, WIDTH = 24, SHADE = "#224800";'''


@pytest.mark.parametrize("compiled", [True, False])
def test_a_refresh_lists_figures_typed_into_the_script(tmp_path, capsys, compiled):
    folder, _, code = dashboard(tmp_path)
    page = folder / "counts.html"
    runtime = "const build = '2020-01-01';"
    script = (f"<script>{runtime}\n/* cowork-presentation-begin */\n{TYPED}\n/* cowork-presentation-end */</script>"
              if compiled else f"<script>\n{TYPED}\n</script>")
    page.write_text(page.read_text().replace(code, script))
    refresh_data(folder, {"rows": [{"count": 2248, "label": "Saturday"}]})
    assert typed_figures(folder) == TYPED.splitlines()[:4]
    out = capsys.readouterr().out
    assert all(line in out for line in TYPED.splitlines()[:4]) and "#224800" not in out


def test_a_page_that_reads_its_dataset_gets_no_warning(tmp_path, capsys):
    folder, _, _ = dashboard(tmp_path)
    refresh_data(folder, {"rows": [{"count": 2248, "label": "2026-12-12"}]})
    assert typed_figures(folder) == [] and capsys.readouterr().out == ""
