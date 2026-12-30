"""Bound data as files (ENG-5509): bind, read back, strip, refresh, and the editor's guard."""

from __future__ import annotations

import json
import sys

import pytest

from anton.core.artifact_editor import prompts
from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError
from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.data_files import parse_loader_js, write_data_files
from anton.core.artifacts.refresh_data import refresh_data
from anton.core.tools.generate_artifact import observed_data

SHELL = "<html><head></head><body><p>hi</p></body></html>"


def _files_page(folder, value, *, checks=False, page="index.html"):
    key = observed_data.identity(value)
    data = {key: value}
    html = observed_data.bind(SHELL, data, checks=checks, as_files=True)
    (folder / page).write_text(html)
    for rel, text in observed_data.data_file_texts(data).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    return key, html


# ── bind / read back / strip ──────────────────────────────────────────


def test_bind_as_files_carries_a_loader_tag_not_the_data():
    value = {"rows": [{"secret_word": "zebra"}]}
    html = observed_data.bind(SHELL, {observed_data.identity(value): value}, as_files=True)
    assert '<script src="data/observed.js" data-cowork-observed></script>' in html
    assert "zebra" not in html
    assert observed_data.DATA_ID not in html
    assert observed_data.bound_data_file(html) == "data/observed.json"


def test_inline_bind_is_unchanged():
    value = {"rows": [1]}
    html = observed_data.bind(SHELL, {observed_data.identity(value): value})
    assert observed_data.DATA_ID in html
    assert observed_data.bound_data_file(html) is None


def test_data_file_texts_match_the_bound_data():
    data = {"k": [{"x": "</script>"}]}
    texts = observed_data.data_file_texts(data)
    assert json.loads(texts["data/observed.json"]) == data
    assert parse_loader_js(texts["data/observed.js"]) == data
    assert "</script" not in texts["data/observed.js"]


def test_strip_binding_removes_the_loader_tag():
    value = {"rows": [1]}
    html = observed_data.bind(SHELL, {observed_data.identity(value): value}, as_files=True)
    assert observed_data.strip_binding(html) == SHELL


def test_rebinding_a_file_page_inline_and_back_keeps_one_binding():
    value = {"rows": [1]}
    data = {observed_data.identity(value): value}
    files = observed_data.bind(SHELL, data, as_files=True)
    inline = observed_data.bind(files, data)
    assert observed_data.bound_data_file(inline) is None and inline.count(observed_data.MARKER) == 3
    again = observed_data.bind(inline, data, as_files=True)
    assert again == files


def test_previous_data_reads_either_form(tmp_path):
    value = {"rows": [{"n": 1}]}
    key, html = _files_page(tmp_path, value)
    file_data = observed_data.read_bound_file(tmp_path, html)
    assert file_data == {key: value}
    assert observed_data.previous_data(html, file_data=file_data) == {key: value}
    inline = observed_data.bind(SHELL, {key: value})
    assert observed_data.previous_data(inline) == {key: value}
    # The file's content is authenticated exactly like the inline block's.
    assert observed_data.previous_data(html, file_data={"forged-key": value}) == {}
    assert observed_data.previous_data(html, file_data={key: {"api_key": "x"}}) == {}


def test_collect_keeps_a_file_page_data(tmp_path):
    value = {"rows": [{"n": 1}]}
    key, html = _files_page(tmp_path, value)
    data, contract = observed_data.collect(None, html, file_data=observed_data.read_bound_file(tmp_path, html))
    assert data == {key: value}
    assert key in contract


@pytest.mark.skipif(sys.platform == "win32", reason="links differ on Windows")
def test_read_bound_file_never_follows_a_link(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    value = {"rows": [1]}
    _, html = _files_page(folder, value)
    (folder / "data/observed.json").unlink()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"stolen": True}))
    (folder / "data/observed.json").symlink_to(outside)
    assert observed_data.read_bound_file(folder, html) is None


def test_read_bound_file_ignores_a_loader_outside_data(tmp_path):
    html = SHELL.replace("<head>", '<head><script src="../x.js" data-cowork-observed></script>')
    assert observed_data.bound_data_file(html) is None
    assert observed_data.read_bound_file(tmp_path, html) is None


# ── refresh ───────────────────────────────────────────────────────────


def _files_dashboard(root, *, checks=False):
    store = ArtifactStore(root)
    artifact = store.create(name="Counts", description="Daily counts", type="html-app", primary="index.html")
    folder = store.folder_for(artifact.slug)
    old = {"rows": [{"count": 12, "label": "Monday"}]}
    key, html = _files_page(folder, old, checks=checks)
    (folder / "observed-data.json").write_text(json.dumps(old))
    return folder, key, html


def test_refresh_of_a_file_page_changes_only_its_data_files(tmp_path):
    folder, key, html = _files_dashboard(tmp_path)
    fresh = {"rows": [{"count": 99, "label": "Tuesday"}]}
    refresh_data(folder, fresh)
    assert (folder / "index.html").read_text() == html
    assert json.loads((folder / "data/observed.json").read_text()) == {key: fresh}
    assert parse_loader_js((folder / "data/observed.js").read_text()) == {key: fresh}
    assert json.loads((folder / "observed-data.json").read_text()) == fresh


def test_refresh_of_a_file_page_with_checks_rebinds_the_checks_inline(tmp_path):
    folder, key, _ = _files_dashboard(tmp_path, checks=True)
    refresh_data(folder, {"rows": [{"count": 5, "label": "Wed"}]})
    page = (folder / "index.html").read_text()
    assert observed_data.bound_data_file(page) == "data/observed.json"
    assert observed_data.CHECKS_ID in page and observed_data.DATA_ID not in page


def test_refresh_of_a_file_page_checks_the_shape(tmp_path):
    folder, _, _ = _files_dashboard(tmp_path)
    before = (folder / "data/observed.json").read_bytes()
    with pytest.raises(ValueError, match="count is missing"):
        refresh_data(folder, {"rows": [{"label": "x"}]})
    assert (folder / "data/observed.json").read_bytes() == before


def test_refresh_undo_restores_the_data_files(tmp_path):
    folder, _, _ = _files_dashboard(tmp_path)
    before = {rel: (folder / rel).read_bytes() for rel in ("data/observed.json", "data/observed.js", "index.html")}
    undo = refresh_data(folder, {"rows": [{"count": 1, "label": "x"}]})
    undo()
    assert {rel: (folder / rel).read_bytes() for rel in before} == before


def test_refresh_of_an_inline_page_stays_inline(tmp_path):
    store = ArtifactStore(tmp_path)
    artifact = store.create(name="Counts", description="c", type="html-app", primary="index.html")
    folder = store.folder_for(artifact.slug)
    old = {"rows": [{"count": 1}]}
    (folder / "index.html").write_text(observed_data.bind(SHELL, {observed_data.identity(old): old}))
    refresh_data(folder, {"rows": [{"count": 2}]})
    assert not (folder / "data").exists()
    assert observed_data.DATA_ID in (folder / "index.html").read_text()


# ── the editor ────────────────────────────────────────────────────────


def _page(folder, text="<html><head></head><body>x</body></html>"):
    (folder / "index.html").write_text(text)


@pytest.mark.parametrize("rel", ["styles/site.css", "assets/app.js", "assets/m.mjs", "assets/icon.svg",
                                 "data/extra.json", "notes.txt", "rows.csv", "about.md"])
def test_editor_with_the_flag_creates_text_files(tmp_path, rel):
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    assert ws.refuse_reason(rel, create=True) is None
    ws.write({rel: "/* x */"})
    assert (tmp_path / rel).read_text() == "/* x */"


@pytest.mark.parametrize("rel", ["assets/logo.png", "a.woff2", ".env", "assets/.hidden.js", "../out.css",
                                 "metadata.json", "README.md", "prd.md", "state.json", "backend.py", "x.exe",
                                 "a\\b.css", "observed-data.json", "other.html", "pages/two.htm"])
def test_editor_with_the_flag_refuses_other_files(tmp_path, rel):
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    assert ws.refuse_reason(rel, create=True) is not None
    with pytest.raises(WorkspaceError):
        ws.write({rel: "x"})
    assert not (tmp_path / "x.exe").exists()


def test_editor_without_the_flag_refuses_a_second_file(tmp_path):
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html")
    assert "single self-contained page" in ws.refuse_reason("styles/site.css", create=True)


@pytest.mark.skipif(sys.platform == "win32", reason="links differ on Windows")
def test_editor_with_the_flag_never_writes_through_a_linked_folder(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    _page(folder)
    outside = tmp_path / "outside"
    outside.mkdir()
    (folder / "styles").symlink_to(outside, target_is_directory=True)
    ws = ArtifactWorkspace(folder, kind="html-app", primary="index.html", multi_file=True)
    with pytest.raises(WorkspaceError):
        ws.write({"styles/site.css": "body{}"})
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("multi_file", [False, True])
def test_editor_refuses_the_bound_data_files(tmp_path, multi_file):
    _page(tmp_path)
    write_data_files(tmp_path, "observed", {"k": [1]})
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=multi_file)
    for rel in ("data/observed.json", "data/observed.js"):
        assert "source data" in ws.refuse_reason(rel, create=False)
    # A plain JSON file of the author's own stays editable.
    (tmp_path / "data/config.json").write_text("{}")
    assert ws.refuse_reason("data/config.json", create=False) is None


def test_editor_masks_the_file_binding_like_the_inline_block(tmp_path):
    value = {"rows": [1]}
    _files_page(tmp_path, value)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    view = ws.read("index.html")
    assert "anton:keep observed-data" in view and "data/observed.js" not in view
    ws.write({"index.html": view.replace("<p>hi</p>", "<p>hello</p>")})
    page = (tmp_path / "index.html").read_text()
    assert '<script src="data/observed.js" data-cowork-observed></script>' in page and "hello" in page


def test_editor_prompt_follows_the_flag():
    off, on = prompts.instructions(), prompts.instructions(multi_file=True)
    assert prompts.INSTRUCTIONS == off
    assert "ONE self-contained page" in off and "ONE self-contained page" not in on
    assert "styles/site.css" in on and "never edit either" in on


def test_editor_system_prompt_uses_the_workspace_flag(tmp_path):
    from anton.core.artifact_editor.editor import ArtifactEditor

    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    editor = ArtifactEditor(ws, object(), None, None)
    assert prompts.MULTI_FILE_HTML_RULE in editor.system


# ── security review of #964 ───────────────────────────────────────────


@pytest.mark.parametrize("rel", ["DATA/observed.js", "data/Observed.JSON", "Data/OBSERVED.js", "data/observed.JS"])
def test_editor_refuses_the_bound_data_files_in_any_case(tmp_path, rel):
    """Review item 2: on a case-insensitive disk these name the host-written files."""
    _page(tmp_path)
    write_data_files(tmp_path, "observed", {"k": [1]})
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    for create in (False, True):
        assert "source data" in ws.refuse_reason(rel, create=create)
    with pytest.raises(WorkspaceError):
        ws.write({rel: "window.ARTIFACT_DATA = {};"})
    assert parse_loader_js((tmp_path / "data/observed.js").read_text()) == {"k": [1]}


@pytest.mark.parametrize("multi_file", [False, True])
@pytest.mark.parametrize("rel", ["METADATA.json", "Prd.md", "readme.MD", "Observed-Data.json",
                                 "Presentation-Program.js", ".Published.json"])
def test_editor_refuses_internal_files_in_any_case(tmp_path, rel, multi_file):
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=multi_file)
    assert ws.refuse_reason(rel, create=False) is not None
    assert ws.refuse_reason(rel, create=True) is not None


@pytest.mark.parametrize("rel", ["state.json", "STATE.JSON", "Snapshot.json"])
def test_editor_with_the_flag_refuses_the_saved_page_state(tmp_path, rel):
    _page(tmp_path)
    (tmp_path / "state.json").write_text("{}")
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    assert "saved state" in ws.refuse_reason(rel, create=False)


def test_editor_with_the_flag_never_creates_a_second_page(tmp_path):
    """Review item 10: only the primary page is render-checked, so no new pages."""
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    assert "Another page" in ws.refuse_reason("about.html", create=True)
    assert "never a second page" in prompts.instructions(multi_file=True).lower() or \
        "Never a second page" in prompts.instructions(multi_file=True)


def test_refresh_keeps_a_non_default_data_name(tmp_path):
    """Review item 7: the page keeps loading the file the refresh wrote."""
    folder, key, html = _files_dashboard(tmp_path, checks=True)
    html = html.replace("data/observed.js", "data/sales.js")
    (folder / "index.html").write_text(html)
    write_data_files(folder, "sales", {key: {"rows": [{"count": 12, "label": "Monday"}]}})
    fresh = {"rows": [{"count": 99, "label": "Tue"}]}
    refresh_data(folder, fresh)
    page = (folder / "index.html").read_text()
    assert observed_data.bound_data_file(page) == "data/sales.json"
    assert parse_loader_js((folder / "data/sales.js").read_text()) == {key: fresh}
    assert json.loads((folder / "data/sales.json").read_text()) == {key: fresh}


def test_a_loader_name_in_another_case_is_not_a_file_binding():
    html = SHELL.replace("<head>", '<head><SCRIPT SRC="data/Observed.js" DATA-COWORK-OBSERVED></SCRIPT>')
    assert observed_data.bound_data_file(html) is None
    upper_tag = SHELL.replace("<head>", '<head><SCRIPT SRC="data/sales.js" DATA-COWORK-OBSERVED></SCRIPT>')
    assert observed_data.bound_data_name(upper_tag) == "sales"


def test_bind_takes_the_data_name():
    value = {"rows": [1]}
    html = observed_data.bind(SHELL, {observed_data.identity(value): value}, as_files=True, name="sales")
    assert '<script src="data/sales.js" data-cowork-observed></script>' in html
    with pytest.raises(ValueError):
        observed_data.bind(SHELL, {"k": value}, as_files=True, name="../x")


@pytest.mark.parametrize("rel", ["server.pem", "assets/id_rsa", "credentials.json", "data/secrets.json",
                                 "app.sqlite", "gcp.key.json", "service-account.json", "notes/.npmrc", "LICENSE"])
def test_editor_with_the_flag_never_creates_secret_named_files(tmp_path, rel):
    """Second review B: the secret-name denylist holds in the editor too."""
    _page(tmp_path)
    ws = ArtifactWorkspace(tmp_path, kind="html-app", primary="index.html", multi_file=True)
    assert ws.refuse_reason(rel, create=True) is not None
