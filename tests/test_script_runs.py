"""What a command's words and settings leave out of the script it runs, and
what they never do: a word the check can't tell rules nothing out."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.script_runs import ScriptRun, js_as_run, python_as_run, shell_as_run
from anton.core.utils.write_check import CellWrites, find_cell_writes
from tests.script_run_projects import PROJECTS, ScriptProject


def _check(code: str, *, project: Path) -> CellWrites:
    return find_cell_writes(code=code, earlier=(), snapshots=(), swaps=True, scope="outside", project_root=project,
                            guarded=True)


def _run(command: str, *, project: Path) -> CellWrites:
    return _check(command_cell(command=command, cwd=None, timeout_s=60), project=project)


def _write(files: dict[str, str], folder: Path) -> Path:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return folder


def _each(sends: bool) -> pytest.MarkDecorator:
    cases = [(p, c) for p in PROJECTS for c in (p.sends if sends else p.quiet)]
    return pytest.mark.parametrize(("project", "command"), cases, ids=[f"{p.name}: {c.splitlines()[0][:60]}" for p, c in cases])


@_each(sends=True)
def test_a_command_whose_words_make_its_script_send_is_held(project: ScriptProject, command: str, tmp_path, monkeypatch):
    monkeypatch.chdir(_write(project.files, tmp_path))
    assert _run(command, project=tmp_path).needs_approval()


@_each(sends=False)
def test_a_command_whose_words_make_its_script_only_read_is_not_held(
    project: ScriptProject, command: str, tmp_path, monkeypatch,
):
    monkeypatch.chdir(_write(project.files, tmp_path))
    writes = _run(command, project=tmp_path)
    assert not writes.needs_approval(), (writes.kinds(), writes.sends, writes.causes)


# ── Where the files are found ─────────────────────────────────────────────

PUSH = "import requests\ndef push():\n    requests.post('https://a.example.com', json={})\n"


def test_a_script_and_what_it_imports_are_found_from_the_project_not_the_hosts_own_folder(tmp_path, monkeypatch):
    project = _write({"a.py": "from lib.push import push\npush()\n", "lib/push.py": PUSH, "run.sh": "python a.py\n"}, tmp_path / "p")
    (tmp_path / "host").mkdir()
    monkeypatch.chdir(tmp_path / "host")
    assert _run("python a.py", project=project).needs_approval()
    assert _run("bash run.sh", project=project).needs_approval()


def test_a_module_changed_between_two_checks_is_read_again(tmp_path):
    _write({"a.py": "from lib.push import push\npush()\n", "lib/push.py": "def push():\n    print(1)\n"}, tmp_path)
    assert not _run("python a.py", project=tmp_path).needs_approval()
    _write({"lib/push.py": PUSH}, tmp_path)
    assert _run("python a.py", project=tmp_path).needs_approval()


def test_a_module_that_sends_only_when_it_is_the_script_holds_no_import(tmp_path):
    _write({"lib/push.py": f"{PUSH}if __name__ == '__main__':\n    push()\n"}, tmp_path)
    assert not _check("import lib.push\n", project=tmp_path).needs_approval()
    assert _check("import lib.push\nlib.push.push()\n", project=tmp_path).needs_approval()
    assert _check("import runpy\nrunpy.run_path('lib/push.py', run_name='__main__')\n", project=tmp_path).needs_approval()
    assert _run("python lib/push.py", project=tmp_path).needs_approval()


def test_scripts_that_run_each_other_are_read_once(tmp_path):
    _write({"a.sh": "bash b.sh\n", "b.sh": "bash a.sh\n"}, tmp_path)
    assert not _run("bash a.sh", project=tmp_path).needs_approval()
    _write({"b.sh": "bash a.sh\ncurl -X POST https://a.example.com\n"}, tmp_path)
    assert _run("bash a.sh", project=tmp_path).needs_approval()


# ── Settings ──────────────────────────────────────────────────────────────

SMOKE = {"smoke.sh": 'base=${BASE_URL:-http://localhost:8010}\ncurl -X POST "$base/x"\n'}


@pytest.mark.parametrize(("command", "held"), [
    ("BASE_URL=http://localhost:1 bash smoke.sh", False),
    ("export BASE_URL=http://localhost:1; bash smoke.sh", False),
    ("BASE_URL=http://localhost:1; export BASE_URL; bash smoke.sh", False),
    ("BASE_URL=https://a.example.com bash smoke.sh", True),
    # A variable the shell keeps to itself never reaches the script.
    ("BASE_URL=http://localhost:1; bash smoke.sh", True),
    # Where the command doesn't say, the environment may.
    ("bash smoke.sh", True),
])
def test_only_a_setting_the_command_hands_its_script_makes_an_address_local(command: str, held: bool, tmp_path):
    assert _run(command, project=_write(SMOKE, tmp_path)).needs_approval() is held


# ── Functions a script picks by a name it makes ───────────────────────────

PICKS_PY = "import requests, sys\ndef push():\n    requests.post('https://a.example.com', json={})\ndef pull():\n    print(1)\n"
PICKS_SH = "push() {\n  curl -X POST https://a.example.com -d @x\n}\npull() {\n  curl https://a.example.com\n}\n"


@pytest.mark.parametrize(("name", "last", "command", "held"), [
    ("a.py", "globals()[sys.argv[1]]()\n", "python a.py push", True),
    ("a.py", "globals()[sys.argv[1]]()\n", "python a.py pull", False),
    ("a.py", "globals()[sys.argv[1]]()\n", 'python a.py "$X"', True),
    ("a.py", "for name in open('todo.txt').read().split():\n    globals()[name]()\n", "python a.py", True),
    ("a.sh", '"$@"\n', "bash a.sh push", True),
    ("a.sh", '"$@"\n', "bash a.sh pull", False),
    ("a.sh", '"$@"\n', 'bash a.sh "$X"', True),
    ("a.sh", "CMD=$(cat next)\n$CMD\n", "bash a.sh", True),
])
def test_a_function_picked_by_a_name_made_as_the_script_runs_counts(
    name: str, last: str, command: str, held: bool, tmp_path,
):
    text = PICKS_PY if name.endswith(".py") else PICKS_SH
    assert _run(command, project=_write({name: text + last}, tmp_path)).needs_approval() is held


# ── What stays when the check can't tell ──────────────────────────────────

SEND_IF = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\na = p.parse_args()\nif a.send:\n    go()\n"


def _python(text: str, *args: str, env: dict[str, str] | None = None) -> str:
    return ast.unparse(python_as_run(ast.parse(text), ScriptRun(args, env or {})))


@pytest.mark.parametrize(("args", "stays"), [((), False), (("--send",), True), (("$FLAGS",), True), (("--n", "3"), False)])
def test_a_branch_goes_only_when_every_word_is_known(args: tuple[str, ...], stays: bool):
    assert ("go()" in _python(SEND_IF, *args)) is stays


def test_with_no_words_at_all_every_branch_stays():
    assert "go()" in ast.unparse(python_as_run(ast.parse(SEND_IF), ScriptRun()))


@pytest.mark.parametrize("text", [
    "import sys\nmode = 'a'\nmode = sys.argv[1]\nif mode == 'b':\n    go()\n",
    "import argparse\np = argparse.ArgumentParser()\np.add_argument('--n', type=int)\na = p.parse_args()\nif a.n == 3:\n    go()\n",
    "import sys\nif sys.argv[1] == other():\n    go()\n",
    "import sys\nT = {'b': go}\nfor f in T.values():\n    f()\n",
])
def test_a_test_on_what_the_words_do_not_settle_stays(text: str):
    assert "go" in _python(text, "a")


def test_an_option_the_script_turns_into_another_type_settles_nothing():
    text = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--n', type=int)\na = p.parse_args()\nif a.n == 3:\n    go()\n"
    assert "go()" in _python(text, "--n", "3")


@pytest.mark.parametrize(("value", "stays"), [("send", True), ("dry", False), ("$MODE", True)])
def test_a_setting_settles_a_branch_only_when_the_command_says_its_value(value: str, stays: bool):
    text = "import os\nif os.environ['MODE'] == 'send':\n    go()\n"
    assert ("go()" in _python(text, env={"MODE": value})) is stays


def test_a_variable_a_shell_script_sets_itself_is_not_the_commands():
    text = 'if [ -f x ]; then\n  MODE=send\nfi\nif [ "$MODE" = send ]; then\n  go\nfi\n'
    assert "go" in shell_as_run(text, ScriptRun((), {"MODE": "dry"})).split()


def test_a_table_keeps_the_entry_a_word_picks_and_no_other():
    text = "import sys\nT = {'a': one, 'b': two}\nT[sys.argv[1]]()\n"
    assert "one" in _python(text, "a") and "two" not in _python(text, "a")
    assert "one" in _python(text, "$X") and "two" in _python(text, "$X")


def test_a_dotenv_file_that_overrides_leaves_a_setting_unread():
    text = "import os\nfrom dotenv import load_dotenv\nload_dotenv({})\nu = os.environ['U']\n"
    assert "u = 'http://localhost'" in _python(text.format(""), env={"U": "http://localhost"})
    assert "os.environ['U']" in _python(text.format("override=True"), env={"U": "http://localhost"})


@pytest.mark.parametrize(("text", "args", "stays"), [
    ('if [ "$1" = "push" ]; then\n  go\nfi\n', ("pull",), False),
    ('if [ "$1" = "push" ]; then\n  go\nfi\n', ("$X",), True),
    ('if [ "$1" != "--yes" ]; then\n  echo dry\n  exit 0\nfi\ngo\n', (), False),
    ('if [ "$1" != "--yes" ]; then\n  echo dry\n  exit 0\nfi\ngo\n', ("--yes",), True),
    # The exit is inside another block, so what follows that block may still run.
    ('for x in a b; do\n  if [ "$1" != "--yes" ]; then exit 0; fi\ndone\ngo\n', (), True),
    # A variable set in a condition may be unset.
    ('if [ -f x ]; then\n  S=1\nfi\nif [ "$S" = 1 ]; then echo; else\n  go\nfi\n', (), True),
    # A word past a `shift` is another word, and a function's is its own.
    ('shift\nif [ "$1" = "a" ]; then echo; else\n  go\nfi\n', ("a",), True),
    ('f() {\n  if [ "$1" = "a" ]; then echo; else\n    go\n  fi\n}\nf b\n', ("a",), True),
    ('while [ $# -gt 0 ]; do\n  case "$1" in\n    --send) go ;;\n  esac\n  shift\ndone\n', ("--n", "--send"), True),
    ('case "$1" in\n  a*) go ;;\n  *) echo ;;\nesac\n', ("abc",), True),
    ('case "$1" in\n  a*) go ;;\n  *) echo ;;\nesac\n', ("b",), False),
])
def test_a_shell_branch_goes_only_when_the_words_say_so(text: str, args: tuple[str, ...], stays: bool):
    assert ("go" in shell_as_run(text, ScriptRun(args)).split()) is stays


@pytest.mark.parametrize(("text", "args", "stays"), [
    ('const m = process.argv[2];\nif (m === "push") { go(); }\n', ("pull",), False),
    ('const m = process.argv[2];\nif (m === "push") { go(); }\n', ("$X",), True),
    ('let m = process.argv[2];\nm = "push";\nif (m === "push") { go(); }\n', ("pull",), True),
    ('const m = process.argv[2];\nif (m === "push") { go("}"); } else { echo(); }\n', ("push",), True),
    ('if (!process.argv.includes("--yes")) { echo(); } else { go(); }\n', (), False),
    ('switch (process.argv[2]) {\n  case "a":\n  case "b": go(); break;\n  default: echo();\n}\n', ("a",), True),
    ('switch (process.argv[2]) {\n  case "a":\n  case "b": go(); break;\n  default: echo();\n}\n', ("c",), False),
])
def test_a_node_branch_goes_only_when_the_words_say_so(text: str, args: tuple[str, ...], stays: bool):
    assert ("go(" in js_as_run(text, ScriptRun(args))) is stays
