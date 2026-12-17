"""An artifact's data as files (ENG-5509): the JSON and the loader the page includes."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from anton.core.artifacts.bundle import is_bundle_path
from anton.core.artifacts.data_files import (
    LOADER_PREFIX,
    data_loader_js,
    data_paths,
    parse_loader_js,
    write_data_files,
)

HOSTILE = {
    "close": "</script><script>alert(1)</script>",
    "comment": "<!-- <script>",
    "quotes": "\"'`${x}`",
    "backslashes": "\\\\\"\\n\\u2028",
    "separators": "a b c",
    "emoji": "📈 Ünïcødé — 東京",
    "nested": [{"k</script>": "<b>x</b>"}, None, True, 1.5, -2],
    "statement": "\"; alert(1); //",
}


def test_loader_is_the_prefix_and_json():
    js = data_loader_js(HOSTILE)
    assert js.startswith(LOADER_PREFIX) and js.endswith(";\n")
    assert json.loads(js[len(LOADER_PREFIX):-2]) == HOSTILE
    assert parse_loader_js(js) == HOSTILE


def test_loader_never_carries_a_raw_lt_or_line_separator():
    js = data_loader_js(HOSTILE)
    assert "<" not in js
    assert " " not in js and " " not in js
    assert "</script" not in js.lower()
    # Non-ASCII text stays readable, not \u-escaped.
    assert "📈" in js and "東京" in js


def test_loader_is_one_statement_inline_in_a_page():
    """Inlined into a <script>, nothing in the data can end the element or add a statement."""
    js = data_loader_js(HOSTILE)
    page = f"<script>{js}</script>"
    assert page.lower().count("</script") == 1
    assert js.count(";\n") == 1 and js.rstrip().endswith(";")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_loader_evaluates_to_the_same_object_in_javascript(tmp_path):
    js = data_loader_js(HOSTILE)
    script = tmp_path / "check.js"
    script.write_text(
        "const vm = require('vm');\n"
        "const fs = require('fs');\n"
        "const ctx = {window: {}, alert: () => { throw new Error('ran'); }};\n"
        "vm.runInNewContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);\n"
        "process.stdout.write(JSON.stringify(ctx.window.ARTIFACT_DATA));\n",
        encoding="utf-8",
    )
    loader = tmp_path / "observed.js"
    loader.write_text(js, encoding="utf-8")
    out = subprocess.run(["node", str(script), str(loader)], capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(out.stdout) == HOSTILE


def test_loader_refuses_non_json_values():
    with pytest.raises(ValueError):
        data_loader_js({"x": float("nan")})
    with pytest.raises(TypeError):
        data_loader_js({"x": object()})


@pytest.mark.parametrize("name", ["observed", "sales-2024", "a", "x" * 40])
def test_data_paths(name):
    json_rel, js_rel = data_paths(name)
    assert (json_rel, js_rel) == (f"data/{name}.json", f"data/{name}.js")
    assert is_bundle_path(json_rel) and is_bundle_path(js_rel)


@pytest.mark.parametrize(
    "name", ["", "../x", "a/b", "Sales", "a.b", "a_b", ".env", "x" * 41, "a b", "a\x00", "é"]
)
def test_data_names_refused(name):
    with pytest.raises(ValueError):
        data_paths(name)


def test_write_data_files(tmp_path):
    folder = tmp_path / "artifact"
    folder.mkdir()
    rels = write_data_files(folder, "sales", HOSTILE)
    assert rels == ("data/sales.json", "data/sales.js")
    assert json.loads((folder / "data/sales.json").read_text(encoding="utf-8")) == HOSTILE
    assert parse_loader_js((folder / "data/sales.js").read_text(encoding="utf-8")) == HOSTILE


def test_write_refuses_a_bad_name_before_writing(tmp_path):
    with pytest.raises(ValueError):
        write_data_files(tmp_path, "../escape", {})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="no O_NOFOLLOW on Windows")
def test_write_never_follows_a_linked_data_folder(tmp_path):
    folder = tmp_path / "artifact"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (folder / "data").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        write_data_files(folder, "sales", {"a": 1})
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="no O_NOFOLLOW on Windows")
def test_write_replaces_a_planted_link_instead_of_writing_through_it(tmp_path):
    folder = tmp_path / "artifact"
    (folder / "data").mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("theirs")
    (folder / "data/sales.json").symlink_to(victim)
    write_data_files(folder, "sales", {"a": 1})
    assert victim.read_text() == "theirs"
    assert not (folder / "data/sales.json").is_symlink()
    assert json.loads((folder / "data/sales.json").read_text()) == {"a": 1}


def test_bundle_lists_the_data_files(tmp_path):
    from anton.core.artifacts.bundle import bundle_files

    folder = tmp_path / "artifact"
    folder.mkdir()
    (folder / "index.html").write_text("<script src='data/sales.js'></script>")
    write_data_files(folder, "sales", [1, 2])
    assert [f.path for f in bundle_files(folder, primary="index.html")] == [
        "index.html", "data/sales.js", "data/sales.json",
    ]


def test_parse_loader_refuses_other_scripts():
    for text in ("alert(1)", "window.ARTIFACT_DATA = 1; alert(1);", "window.X = {};"):
        with pytest.raises(ValueError):
            parse_loader_js(text)


def test_path_type(tmp_path):
    assert isinstance(write_data_files(Path(tmp_path), "a", {})[0], str)
