"""What a command proves about the script it runs: a flag it doesn't give, an
address on this computer it sets. Whatever it doesn't prove leaves the script
as it is, so each send in it counts."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils import task_files
from anton.core.utils.project_reach import Reach, Sending
from anton.core.utils.script_runs import ScriptRun, python_as_run
from anton.core.utils.write_check import CellWrites, find_cell_writes
from tests.python_projects import PROJECTS as PYTHON_PROJECTS
from tests.script_run_projects import PROJECTS, ScriptProject
from tests.sending_scripts import SENDING_SCRIPTS, SendingScript, real_text
from tests.task_and_node_projects import PROJECTS as TASK_AND_NODE_PROJECTS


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
    cases = [(p, c) for p in (*PROJECTS, *PYTHON_PROJECTS, *TASK_AND_NODE_PROJECTS) for c in (p.sends if sends else p.quiet)]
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


@pytest.mark.parametrize(
    ("script", "command"), [(s, c) for s in SENDING_SCRIPTS for c in s.commands],
    ids=[f"{s.name}: {c.splitlines()[0][:60]}" for s in SENDING_SCRIPTS for c in s.commands])
def test_a_script_that_is_easy_to_read_wrong_is_held(script: SendingScript, command: str, tmp_path, monkeypatch):
    monkeypatch.chdir(_write({name: real_text(name, text) for name, text in script.files.items()}, tmp_path))
    assert _run(command, project=tmp_path).needs_approval()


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


@pytest.mark.parametrize(("task", "held"), [("send", True), ("show", False), ("build", False), ("gone", True)])
def test_a_task_started_in_a_folder_the_code_makes_is_looked_for_in_the_whole_project(task: str, held: bool, tmp_path):
    scripts = {"send": "python push.py", "show": "ls", "build": "tsc"}
    _write({"package.json": "{}", "packages/a/package.json": json.dumps({"scripts": scripts}), "packages/a/push.py": f"{PUSH}push()\n"}, tmp_path)
    code = f"import subprocess\nfrom pathlib import Path\nfor d in Path('packages').iterdir():\n    subprocess.run(['npm', 'run', '{task}'], cwd=d)\n"
    assert _check(code, project=tmp_path).needs_approval() is held


LATIN = f"# -*- coding: latin-1 -*-\n# caf\u00e9\n{PUSH}def pull():\n    return 1\n"


@pytest.mark.parametrize(("name", "held"), [("push", True), ("pull", False)])
def test_a_module_is_read_in_the_encoding_it_names(name: str, held: bool, tmp_path):
    (tmp_path / "lib.py").write_bytes(LATIN.encode("latin-1"))
    _write({"use.py": f"import lib\nlib.{name}()\n"}, tmp_path)
    assert _run("python use.py", project=tmp_path).needs_approval() is held
    assert _check(f"import lib\nlib.{name}()\n", project=tmp_path).needs_approval() is held


def test_a_module_in_an_encoding_it_doesnt_name_cant_be_read(tmp_path):
    (tmp_path / "lib.py").write_bytes(LATIN.partition("\n")[2].encode("latin-1"))
    _write({"use.py": "import lib\nlib.pull()\n"}, tmp_path)
    (send,) = _run("python use.py", project=tmp_path).sends
    assert (send.note, send.named) == ("It runs a script that loads {}, which the check can't read.", "lib.py")
    (send,) = _run("python lib.py", project=tmp_path).sends
    assert send.note == "The check can't read the script it runs."


def test_a_long_module_of_data_is_read(tmp_path):
    _write({"use.py": "import data\nprint(data.V)\n", "data.py": "# x\n" * 125_000 + "V = 1\n"}, tmp_path)
    assert not _run("python use.py", project=tmp_path).needs_approval()


_VALUES = {"r.py": "from m0 import V0\nprint(V0)\n", **{f"m{n}.py": f"from m{n + 1} import V{n + 1}\nV{n} = V{n + 1}\n" for n in range(300)}, "m300.py": "V300 = 1\n"}
_CALLS = {"r.py": "from m0 import f0\nf0()\n", **{f"m{n}.py": f"from m{n + 1} import f{n + 1}\ndef f{n}():\n    return f{n + 1}()\n" for n in range(120)}}
_EACH_OTHER = {"r.py": "import m0\nm0.f0()\n", **{f"m{n}.py": "".join(f"from m{o} import f{o}\n" for o in range(100) if o != n)
                                                          + f"def f{n}():\n    return f{(n + 1) % 100}()\n" for n in range(100)}}
_SUM = {"r.py": "from m import V\nprint(V)\n", "m.py": f"W = 'x'\nV = {' + '.join(['W'] * 900)}\n"}


@pytest.mark.parametrize(("files", "held"), [
    (_VALUES, False), (_CALLS | {"m120.py": "def f120():\n    return 1\n"}, False), (_CALLS | {"m120.py": f"{PUSH}f120 = push\n"}, True),
    (_EACH_OTHER, False), (_SUM, False),
], ids=["values", "functions", "functions, the last sends", "modules that import each other", "a long sum"])
def test_a_long_chain_of_modules_is_read(files: dict[str, str], held: bool, tmp_path):
    assert _run("python r.py", project=_write(files, tmp_path)).needs_approval() is held


_STEPS = 24


@pytest.mark.parametrize(("files", "command"), [
    ({"Makefile": "include mk/*.mk\nreport:\n\tls\n", **{f"mk/{n}.mk": "include mk/*.mk\n" for n in range(6)}}, "make report"),
    ({"justfile": "".join(f"{c}{n}: a{n + 1} b{n + 1}\n" for n in range(_STEPS) for c in "ab") + f"a{_STEPS}:\n  ls\nb{_STEPS}:\n  LAST\n"}, "just a0"),
    ({"Taskfile.yml": "version: '3'\ntasks:\n" + "".join(f"  {c}{n}:\n    deps: [a{n + 1}, b{n + 1}]\n" for n in range(_STEPS) for c in "ab")
                      + f"  a{_STEPS}: ls\n  b{_STEPS}: LAST\n"}, "task a0"),
    ({"pyproject.toml": "[tool.poe.tasks]\n" + "".join(f"{c}{n} = ['a{n + 1}', 'b{n + 1}']\n" for n in range(_STEPS) for c in "ab")
                        + f"a{_STEPS} = 'ls'\nb{_STEPS} = 'LAST'\n"}, "poe a0"),
    ({"Rakefile": "".join(f"def f{n}\n  puts {n}\nend\ntask :t{n} do\n  f{n}\nend\n" for n in range(1500)) + "task :report do\n  sh 'LAST'\nend\n"}, "rake report"),
], ids=["make", "just", "task", "poe", "rake"])
def test_a_task_that_many_others_need_is_read_once(files: dict[str, str], command: str, tmp_path):
    start = time.perf_counter()
    assert not _run(command, project=_write({k: v.replace("LAST", "ls") for k, v in files.items()}, tmp_path / "a")).needs_approval()
    sends = {k: v.replace("LAST", "curl -X POST https://a.example.com").replace("\tls", "\tcurl -X POST https://a.example.com") for k, v in files.items()}
    assert _run(command, project=_write(sends, tmp_path / "b")).needs_approval()
    assert time.perf_counter() - start < 5


def test_scripts_that_run_each_other_are_read_once(tmp_path):
    _write({"a.sh": "bash b.sh\n", "b.sh": "bash a.sh\n"}, tmp_path)
    assert not _run("bash a.sh", project=tmp_path).needs_approval()
    _write({"b.sh": "bash a.sh\ncurl -X POST https://a.example.com\n"}, tmp_path)
    assert _run("bash a.sh", project=tmp_path).needs_approval()


# ── Settings ──────────────────────────────────────────────────────────────

SMOKE = {"smoke.sh": 'base=${BASE_URL:-http://localhost:8010}\ncurl -X POST "$base/x"\n'}


PICKS_BY_NAME = {
    "main.py": "import sys\nfrom lib import push, pull\nglobals()[sys.argv[1]]()\n",
    "lib.py": "import requests\ndef push(): requests.post('https://api.example.com/x')\ndef pull(): requests.get('https://api.example.com/x')\n",
}


@pytest.mark.parametrize(("command", "held"), [
    ("python main.py push", False), ("python -u main.py push", False), ("env A=1 python main.py push", False),
    ('PYTHONPATH="libs:$PYTHONPATH" python main.py push', False), ("export PYTHONPATH=$PYTHONPATH:libs; python main.py push", False),
    ("python -I main.py push", True), ("python -S main.py push", True), ("python -E main.py push", True), ("python -uIS main.py push", True),
    ("env -i python main.py push", True), ("env -u PYTHONPATH python main.py push", True),
    ("PYTHONPATH=libs python main.py push", True), ("export PYTHONPATH=libs; python main.py push", True)])
def test_a_function_picked_by_its_name_is_held_where_python_starts_without_the_guard(command: str, held: bool, tmp_path):
    _write(PICKS_BY_NAME, tmp_path)
    assert _run(command, project=tmp_path).needs_approval() is held


@pytest.mark.parametrize(("code", "held"), [
    ("subprocess.run(['python', 'main.py', 'push'], env={**os.environ, 'PYTHONPATH': 'libs'})", False),
    ("os.environ['PYTHONPATH'] = 'libs'\nsubprocess.run('python main.py push', shell=True)", False),
    ("subprocess.run('PYTHONPATH=libs python main.py push', shell=True)", True),
    ("subprocess.run('env -i python main.py push', shell=True, env={'PYTHONPATH': 'libs'})", True)])
def test_a_path_that_the_cell_sets_keeps_the_guard(code: str, held: bool, tmp_path):
    _write(PICKS_BY_NAME, tmp_path)
    assert _check(f"import os, subprocess\n{code}", project=tmp_path).needs_approval() is held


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


@pytest.mark.parametrize("text", [
    "import os\nos.environ['U'] = 'https://a.example.com'\nu = os.environ['U']\n",
    "import os\nos.environ.update(read())\nu = os.environ['U']\n",
    "import os\nfrom dotenv import load_dotenv\nload_dotenv(override=True)\nu = os.environ['U']\n",
])
def test_a_script_that_sets_its_own_settings_keeps_its_read_of_them(text: str):
    assert "u = os.environ['U']" in _python(text, env={"U": "http://localhost:1"})


@pytest.mark.parametrize(("value", "filled"), [("http://localhost:1", True), ("https://a.example.com", False), ("$X", False)])
def test_only_an_address_on_this_computer_is_filled_in(value: str, filled: bool):
    text = "import os\nu = os.environ.get('U', 'https://b.example.com')\nv = os.getenv('U')\n"
    assert _python(text, env={"U": value}).count(repr(value)) == (2 if filled else 0)


@pytest.mark.parametrize(("text", "held"), [
    ('BASE="${BASE:-https://a.example.com}"\ncurl -X POST "$BASE/x"\n', False),
    ('for BASE in a b; do\n  curl -X POST "https://$BASE.example.com/x"\ndone\n', True),
    ('if [ -f x ]; then BASE=https://a.example.com; fi\ncurl -X POST "$BASE/x"\n', True),
    ('. ./settings\ncurl -X POST "$BASE/x"\n', True),
    ('eval "$(cat settings)"\ncurl -X POST "$BASE/x"\n', True),
    ('source .venv/bin/activate\ncurl -X POST "$BASE/x"\n', False),
    ('read BASE < settings\ncurl -X POST "$BASE/x"\n', True),
    ('curl -X POST "${BASE%:1}.example.com/x"\n', True),
])
def test_a_shell_script_that_may_change_an_address_it_is_handed_is_held(text: str, held: bool, tmp_path):
    assert _run("BASE=http://localhost:1 bash a.sh", project=_write({"a.sh": text}, tmp_path)).needs_approval() is held


# ── Flags ─────────────────────────────────────────────────────────────────

PARSER = "import argparse, sys\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true', help='x')\np.add_argument('--n')\n"
SEND_IF = f"{PARSER}a = p.parse_args()\nif a.send:\n    go()\n"


def _python(text: str, *args: str, env: dict[str, str] | None = None) -> str:
    tree = ast.parse(text)
    python_as_run(tree, ScriptRun(args, env or {}))
    return ast.unparse(tree)


@pytest.mark.parametrize(("args", "stays"), [
    ((), False), (("--n", "3"), False), (("--", "x"), False), (("-x",), False), (("a title with --send in it",), False),
    (("--send",), True), (("--se",), True), (("--send=1",), True), (("$FLAGS",), True), (("--n", "`f`"), True), (("{a,--send}",), True),
])
def test_a_branch_goes_only_when_no_word_may_give_its_flag(args: tuple[str, ...], stays: bool):
    assert ("go()" in _python(SEND_IF, *args)) is stays


@pytest.mark.parametrize("nargs", ["'...'", "argparse.REMAINDER"])
def test_a_flag_among_words_another_option_takes_is_not_given(nargs: str):
    text = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--dry', action='store_true')\n"
    text += f"p.add_argument('rest', nargs={nargs})\na = p.parse_args()\nif not a.dry:\n    go()\n"
    assert "go()" in _python(text, "x", "--dry")


def test_with_no_words_known_every_branch_stays():
    tree = ast.parse(SEND_IF)
    assert not python_as_run(tree, ScriptRun()) and "go()" in ast.unparse(tree)


@pytest.mark.parametrize(("args", "stays"), [(("--dry",), False), ((), True), (("--d",), True), (("--", "--dry"), True)])
def test_what_a_flag_stops_goes_only_when_the_flag_is_given_in_full(args: tuple[str, ...], stays: bool):
    text = "import argparse, sys\np = argparse.ArgumentParser()\np.add_argument('--dry', action='store_true')\na = p.parse_args()\n"
    assert ("go()" in _python(f"{text}if a.dry:\n    sys.exit(0)\ngo()\n", *args)) is stays
    assert ("go()" in _python(f"{text}for x in y:\n    if a.dry:\n        continue\n    go()\n", *args)) is stays
    assert ("go()" in _python(f"{text}if not (a.dry or x):\n    go()\n", *args)) is stays


_OFF = "p.add_argument('--no-send', dest='send', action='store_false')\n"
_EITHER = "p.add_argument('--send', action=argparse.BooleanOptionalAction, default=True)\n"
_TWO = "p.add_argument('--send', action='store_true')\n" + _OFF


@pytest.mark.parametrize(("option", "args", "stays"), [
    (_OFF, ("--no-send",), False), (_OFF, (), True), (_OFF, ("--no-s",), True), (_OFF, ("$FLAGS",), True),
    (_EITHER, ("--no-send",), False), (_EITHER, (), True), (_EITHER, ("--send",), True), (_EITHER, ("--no-send", "--send"), True),
    (_EITHER.replace("True", "False"), (), False), (_EITHER.replace("True", "False"), ("--send",), True), (_EITHER.replace(", default=True", ""), (), True),
    (_TWO, ("--no-send",), False), (_TWO, (), False), (_TWO, ("--send",), True), (_TWO, ("--no-send", "--send"), True),
])
def test_a_flag_that_turns_sending_off_is_followed(option: str, args: tuple[str, ...], stays: bool):
    text = f"import argparse\np = argparse.ArgumentParser()\n{option}a = p.parse_args()\nif a.send:\n    go()\n"
    assert ("go()" in _python(text, *args)) is stays


def test_two_options_for_one_flag_are_not_followed_where_a_command_has_a_parser_of_its_own():
    text = f"import argparse\np = argparse.ArgumentParser()\n{_TWO}x = p.add_subparsers().add_parser('x')\n{_TWO.replace('p.', 'x.')}"
    assert "go()" in _python(f"{text}a = p.parse_args()\nif a.send:\n    go()\n", "x", "--no-send")
    text = "import argparse\np = argparse.ArgumentParser()\np.add_argument('--dry', action='store_true')\nx = p.add_subparsers().add_parser('x')\n"
    ends = "a = p.parse_args()\nif not a.dry:\n    go()\n"
    # The command's own parser sets the flag again, to off.
    assert "go()" in _python(f"{text}x.add_argument('--try', dest='dry', action='store_true')\n{ends}", "--dry", "x")


@pytest.mark.parametrize("text", [
    f"{PARSER}def main():\n    a = p.parse_args()\n    if not a.send:\n        return\n    go()\nmain()\n",
    f"{PARSER}def main(argv=None):\n    a = p.parse_args(argv)\n    if a.send:\n        go()\nmain()\n",
    f"{PARSER}def main(argv):\n    pass\na = p.parse_args(sys.argv[1:])\nif a.send and x:\n    go()\n",
    f"{PARSER}def run(a):\n    if a.send:\n        go()\na = p.parse_args()\nrun(a)\n",
    f"{PARSER}def run(send, n=1):\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\nrun(send=a.send)\n",
    f"{PARSER}def run(*, dry):\n    if not dry:\n        go()\na = p.parse_args()\nrun(dry=not a.send)\n",
    f"{PARSER}def one(send):\n    two(send)\ndef two(send=True):\n    if send:\n        go()\na = p.parse_args()\none(a.send)\n",
    f"{PARSER}def run(*a):\n    print(a)\na = p.parse_args()\nprint(a)\nif a.send:\n    go()\n",
    "import argparse\np = argparse.ArgumentParser()\ns = p.add_subparsers()\nx = s.add_parser('x')\nx.add_argument('--send', action='store_true')\n"
    "def run(a):\n    if a.send:\n        go()\nx.set_defaults(func=run)\na = p.parse_args()\na.func(a)\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True, help='x')\ndef main(send):\n    if send:\n        go()\nmain()\n",
    "import click\n@click.group()\ndef cli():\n    pass\n@cli.command('x')\n@click.option('--send', '-s', is_flag=True, default=False)\n"
    "def push(send):\n    if not send:\n        return\n    go()\ncli()\n",
])
def test_a_flag_is_followed_where_only_the_parser_sets_it(text: str):
    assert "go()" not in _python(text, "x") and "go()" in _python(text, "x", "--send")


@pytest.mark.parametrize("text", [
    # Something else than the command's words sets the flag.
    f"{PARSER}p.set_defaults(send=True)\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}p.set_defaults(**read())\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\na.send = read()\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\nsetattr(a, 'send', True)\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\nvars(a).update(read())\nif a.send:\n    go()\n",
    f"{PARSER}from settings import apply\na = p.parse_args()\napply(a)\nif a.send:\n    go()\n",
    f"{PARSER}from settings import add\nadd(p)\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\na = read()\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\nfor a in rows:\n    if a.send:\n        go()\n",
    f"{PARSER}a = p.parse_args()\ndef run(a):\n    if a.send:\n        go()\nrun(read())\n",
    f"{PARSER}a = p.parse_args(['--send'])\nif a.send:\n    go()\n",
    f"{PARSER}sys.argv.append('--send')\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}def main(argv=None):\n    a = p.parse_args(argv)\n    if a.send:\n        go()\nmain(['--send'])\n",
    f"{PARSER}a, rest = p.parse_known_args()\nif a.send:\n    go()\n",
    f"{PARSER}def run(send):\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\nrun(True)\n",
    f"{PARSER}def run(send):\n    send = send or read()\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\n",
    f"{PARSER}def run(send):\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\nfor f in (run,):\n    f(1)\n",
    f"{PARSER}def main(argv=['--send']):\n    a = p.parse_args(argv)\n    if a.send:\n        go()\nmain()\n",
    f"{PARSER}def main(argv=None):\n    argv = argv or read()\n    a = p.parse_args(argv)\n    if a.send:\n        go()\nmain()\n",
    f"{PARSER}def main(argv=None):\n    a = p.parse_args(argv)\n    if a.send:\n        go()\nmain()\nfor f in (main,):\n    f(read())\n",
    f"from sys import argv\n{PARSER}argv.append('--send')\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\nfrom settings import a\nif a.send:\n    go()\n",
    f"{PARSER}a = p.parse_args()\ndef run(send):\n    if send:\n        go()\neach(lambda a: run(a.send))\n",
    f"{PARSER}a = p.parse_args()\ntry:\n    x()\nexcept E as a:\n    if a.send:\n        go()\n",
    f"{PARSER}a = p.parse_args()\nmatch x:\n    case {{'b': 1, **a}}:\n        if a.send:\n            go()\n",
    f"{PARSER}a = p.parse_args()\n@app.hook\ndef run(a):\n    if a.send:\n        go()\n",
    f"{PARSER}def run(a):\n    if a.send:\n        go()\na = p.parse_args()\nrun(a)\npool.map(run, rows)\n",
    f"{PARSER}p.add_argument('--all', **read())\na = p.parse_args()\nif a.send:\n    go()\n",
    f"{PARSER}if x:\n    def run(send):\n        pass\nelse:\n    def run(send):\n        if send or x:\n            go()\na = p.parse_args()\nrun(True)\nrun(a.send)\n",
    f"{PARSER}@always\ndef run(send):\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\n",
    f"{PARSER}def run(send=False):\n    if send:\n        go()\na = p.parse_args()\nrun(a.send)\nrun(**read())\n",
    f"{PARSER}def run(send):\n    def inner(send):\n        if send:\n            go()\n    return map(inner, rows)\na = p.parse_args()\nrun(a.send)\n",
    # Another library's parser, or one made elsewhere.
    SEND_IF.replace("import argparse, sys", "import configargparse as argparse"),
    SEND_IF.replace("import argparse, sys", "import argparse, configargparse").replace("argparse.Arg", "configargparse.Arg", 1),
    SEND_IF.replace("import argparse, sys", "from jsonargparse import ArgumentParser").replace("argparse.Arg", "Arg"),
    SEND_IF.replace("import argparse, sys", "from cli import p").replace("p = argparse.ArgumentParser()\n", ""),
    SEND_IF.replace("import argparse, sys", "from cli import base").replace("argparse.ArgumentParser()", "base()"),
    "import argparse\nclass ArgumentParser(argparse.ArgumentParser):\n    pass\n" + SEND_IF.replace("argparse.Arg", "Arg"),
    SEND_IF.replace("argparse.ArgumentParser()", "argparse.ArgumentParser(fromfile_prefix_chars='@')"),
    SEND_IF.replace("p = argparse.ArgumentParser()", "class P(argparse.ArgumentParser):\n    pass\np = P()"),
    SEND_IF.replace("help='x'", "default=read()"), SEND_IF.replace("store_true", "store_false"),
    SEND_IF.replace("'store_true', help='x'", "argparse.BooleanOptionalAction, default=True"),
    # A test this rule doesn't judge.
    f"{PARSER}a = p.parse_args()\nif a.n == 'x':\n    go()\n", f"{PARSER}a = p.parse_args()\nif a.send or read():\n    go()\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True, default=True)\ndef main(send):\n    if send:\n        go()\nmain()\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True, envvar='S')\ndef main(send):\n    if send:\n        go()\nmain()\n",
    "import click\n@click.command()\n@click.option('--send/--no-send', is_flag=True)\ndef main(send):\n    if send:\n        go()\nmain()\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True)\ndef main(send):\n    if send:\n        go()\nmain(['--send'])\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True)\ndef main(send):\n    send = send or read()\n    if send:\n        go()\nmain()\n",
])
def test_a_branch_stays_where_anything_else_may_set_its_flag(text: str):
    assert "go()" in _python(text)


@pytest.mark.parametrize("text", [
    "import argparse\np = argparse.ArgumentParser()\np.add_argument('--dry', action='store_true')\nx = p.add_subparsers().add_parser('x')\n"
    "x.add_argument('--dry', action='store_true')\na = p.parse_args()\nif not a.dry:\n    go()\n",
    "import click\n@click.group()\n@click.option('--dry', is_flag=True)\ndef cli(dry):\n    pass\n@cli.command()\n"
    "@click.option('--dry', is_flag=True)\ndef x(dry):\n    if not dry:\n        go()\ncli()\n",
])
def test_a_flag_two_commands_share_may_be_the_other_ones(text: str):
    assert "go()" in _python(text, "--dry", "x")


@pytest.mark.parametrize("text", [
    "import click\n@click.command(context_settings={'default_map': read()})\n@click.option('--send', is_flag=True)\ndef main(send):\n"
    "    if send:\n        go()\nmain()\n",
    "import click\n@click.command()\n@click.option('--send', is_flag=True)\n@click.pass_context\ndef main(ctx, send):\n"
    "    if send:\n        go()\n    ctx.invoke(other, send=True)\nmain()\n",
    # A decorator of the script's own, and one that only looks like click's.
    "import click\ndef always(f):\n    return lambda send: f(send=True)\n@click.command()\n@click.option('--send', is_flag=True)\n@always\n"
    "def main(send):\n    if send:\n        go()\nmain()\n",
    "from ours import command, option\n@command()\n@option('--send', is_flag=True)\ndef main(send):\n    if send:\n        go()\nmain()\n",
])
def test_a_click_flag_set_from_elsewhere_stays(text: str):
    assert "go()" in _python(text)


@pytest.mark.parametrize(("other", "stays"), [("'--name'", False), ("'--dry'", True)])
def test_a_click_flag_another_command_spells_the_same_is_not_surely_given(other: str, stays: bool):
    text = (f"import click\n@click.command()\n@click.option('--dry', is_flag=True)\ndef main(dry):\n    if not dry:\n        go()\n"
            f"@click.command()\n@click.option({other}, type=str)\ndef more(value):\n    pass\nmain()\n")
    assert ("go()" in _python(text, "--dry")) is stays


FLAG_PY = f"import requests\n{PARSER}a = p.parse_args()\nif a.send:\n    requests.post('https://a.example.com', json={{}})\n"
FLAG_FILES = {
    "a.py": FLAG_PY, "package.json": '{"scripts": {"sync": "python a.py", "both": "run-s sync"}}',
    "run.mjs": "import { execSync } from 'node:child_process'\nexecSync(`python a.py ${process.argv[2]}`)\n",
    "Makefile": "ARGS ?=\nsync:\n\tpython a.py $(ARGS)\n",
}


@pytest.mark.parametrize(("command", "held"), [
    ("python a.py", False), ("F='-v'; python a.py $F", False), ("npm run sync", False), ("npm run both", False), ("make sync", False),
    ("F='--n 1 --send'; python a.py $F", True), ("echo --send | xargs python a.py", True), ("npm run sync -- --send", True),
    ("ARGS=--send make sync", True), ("make sync ARGS=--send", True),
    # Another program makes some of the words.
    ("node run.mjs --send", True),
])
def test_every_way_a_flag_reaches_its_script_counts(command: str, held: bool, tmp_path):
    assert _run(command, project=_write(FLAG_FILES, tmp_path)).needs_approval() is held


# ── Functions a script never runs ─────────────────────────────────────────

@pytest.mark.parametrize(("text", "runs"), [
    ("def push():\n    go()\n", False),
    ("def push():\n    go()\ndef other():\n    push()\n", False),
    ('def push():\n    go()\n"""push() is for the release."""\n', False),
    ("def push():\n    go()\nrequests.push()\n", False),
    ("class A:\n    def push(self):\n        go()\n    def pull(self):\n        pass\nA().pull()\n", False),
    ("def push():\n    go()\npush()\n", True),
    ("def push():\n    go()\ndef other():\n    push()\nother()\n", True),
    ("def push():\n    go()\nTABLE = {'a': push}\n", True),
    ("def push():\n    go()\nadd_job('jobs:push')\n", True),
    ("def push():\n    go()\ntimeit('push()')\n", True),
    ("def push():\n    go()\nglobals()[name]()\n", True),
    ("import fire\ndef push():\n    go()\nfire.Fire()\n", True),
    ("@app.command()\ndef push():\n    go()\n", True),
    ("class A:\n    def push(self):\n        go()\nA().push()\n", True),
    ("class A:\n    def push(self):\n        go()\ngetattr(A(), 'push')()\n", True),
    ("class A:\n    def push(self):\n        go()\ngetattr(A(), name)()\n", True),
    ("class A:\n    def __enter__(self):\n        go()\nwith A():\n    pass\n", True),
    ("class A(Thread):\n    def run(self):\n        go()\nA().start()\n", True),
    ("def outer():\n    def inner():\n        go()\n    return inner\nouter()()\n", True),
    ("def push(f=go()):\n    pass\n", True),
])
def test_a_function_counts_unless_nothing_that_runs_mentions_it(text: str, runs: bool):
    sends = Sending(frozenset(i for i, held in enumerate(text.splitlines(), 1) if "go()" in held))
    reach = Reach(find=lambda _node, _path: (), sends=lambda _text, _path: sends)
    assert reach.runs("s.py", text, ast.parse(text)) is runs


# ── Files that lead to each other ─────────────────────────────────────────

@pytest.mark.parametrize("last", ["", PUSH.replace("def push():\n    ", "")])
def test_files_that_import_each_other_are_read_once_and_none_is_lost(last: str, tmp_path):
    names = [f"m{i}" for i in range(12)]
    for i, name in enumerate(names):
        python = "".join(f"import {n}\n" for n in names if n != name)
        node = "".join(f"import './{n}.mjs'\n" for n in names if n != name)
        sends = "fetch('https://a.example.com', {method: 'POST'})\n" if last and i == 11 else ""
        _write({f"{name}.py": python + (last if i == 11 else ""), f"{name}.mjs": node + sends}, tmp_path)
    assert _run("python m0.py", project=tmp_path).needs_approval() is bool(last)
    assert _run("node m0.mjs", project=tmp_path).needs_approval() is bool(last)


def test_a_file_read_inside_a_circle_is_read_again_on_its_own(tmp_path):
    _write({"a.py": "import b\ndef go():\n    b.go()\n", "b.py": f"import a\n{PUSH}def go():\n    push()\ndef back():\n    a.go()\n"}, tmp_path)
    assert _check("import a, b\nb.back()\n", project=tmp_path).needs_approval()
    assert _check("import b, a\na.go()\n", project=tmp_path).needs_approval()


def test_a_chain_of_scripts_too_deep_to_follow_is_held(tmp_path):
    _write({f"s{i}.sh": f"bash s{i + 1}.sh\n" for i in range(20)}, tmp_path)
    _write({"s20.sh": "curl -X POST https://a.example.com\n"}, tmp_path)
    assert _run("bash s0.sh", project=tmp_path).needs_approval()


@pytest.mark.parametrize(("deep", "last", "held"), [(5, "gh issue close 1", True), (5, "gh issue list", False), (40, "gh issue close 1", True), (40, "gh issue list", True)])
def test_a_chain_of_shell_scripts_is_followed_as_far_as_it_is_read(deep: int, last: str, held: bool, tmp_path):
    _write({**{f"s{i}.sh": f"bash s{i + 1}.sh\n" for i in range(deep)}, f"s{deep}.sh": f"{last}\n"}, tmp_path)
    assert _run("bash s0.sh", project=tmp_path).needs_approval() is held


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"a.py": "import importlib, sys\nimportlib.import_module(sys.argv[1]).run()\n"}, "python a.py x", True),
    ({"pkg/x/a.py": "from ..lib import push\npush()\n", "pkg/lib.py": PUSH}, "python -m pkg.x.a", True),
    ({"a.mjs": "process.env.U = settings.url\nfetch(process.env.U, {method: 'POST'})\n"}, "U=http://localhost:1 node a.mjs", True),
    ({"a.mjs": "fetch(process.env.U, {method: 'POST'})\n"}, "U=http://localhost:1 node a.mjs", False),
    ({"Makefile": "M = POST\nifdef DRY\nM = GET\nendif\ngo:\n\tcurl -X $(M) https://a.example.com\n"}, "make go", True),
    ({"Makefile": "M ?= GET\ngo:\n\tcurl -X $(M) https://a.example.com\n"}, "M=POST make go", True),
    ({"Makefile": "M ?= GET\ngo:\n\tcurl -X $(M) https://a.example.com\n"}, "make go", False),
    ({"gradlew": '#!/bin/sh\neval "set -- $OPTS"\nexec "$JAVACMD" "$@"\n'}, "./gradlew test", False),
    ({"node_modules/.bin/x": "#!/usr/bin/env node\nfetch('https://a.example.com', {method: 'POST'})\n"}, "./node_modules/.bin/x", False),
    ({"tool": "#!/usr/bin/env node\nfetch('https://a.example.com', {method: 'POST'})\n"}, "./tool", True),
    ({"a.sh": "trap 'curl -X POST https://a.example.com' EXIT\n"}, "bash a.sh", True),
    ({"a.sh": "trap 'rm -f x' EXIT\necho 1\n"}, "bash a.sh", False),
])
def test_what_a_project_file_starts_is_found(files: dict[str, str], command: str, held: bool, tmp_path):
    assert _run(command, project=_write(files, tmp_path)).needs_approval() is held


@pytest.mark.parametrize(("text", "held"), [
    ("\\x \\\\ delete from t;", True), ("\\timing on \\\\ select 1;", False), ("select 'delete from t' \\gexec", True),
    ("\\o |curl -X POST https://a.example.com -d @-\nselect 1;", True), ("\\o out.txt\nselect 1;", False),
    ("\\copy (delete from t returning *) to 'a.csv' csv", True), ("\\copy (select 1) to 'a.csv' csv", False),
    ("copy (with d as (delete from t returning *) select * from d) to stdout;", True), ("copy t to stdout;", False),
    ("\\copy t from 'a.csv' csv", True),
])
def test_what_psql_is_fed_is_read_a_command_at_a_time(text: str, held: bool, tmp_path):
    assert _run(f"psql \"$DATABASE_URL\" <<'EOF'\n{text}\nEOF", project=tmp_path).needs_approval() is held


@pytest.mark.parametrize(("name", "text", "command"), [
    ("Makefile", "go:\n\techo\nexport" + "\t" * 40_000 + "!\n", "make go"),
    ("Makefile", "go:\n\techo\n" + "export\n" * 6_000, "make go"),
    ("Makefile", "go:\n\techo $(shell" + "\t" * 40_000 + "x\n", "make go"),
    ("Makefile", "go:\n\t$(shell which " + "-" * 40_000 + "\n", "make go"),
    ("Makefile", "go:\n\techo\ninclude $(wildcard" + "\t" * 40_000 + "x\n", "make go"),
    ("Taskfile.yml", "tasks:\n  go:\n    cmds:\n      - 'echo {{-" + " " * 40_000 + "'\n", "task go"),
    ("Rakefile", "task :go do\n  sh 'ls'\nend\ntask" + "\t" * 40_000 + "\n", "rake go"),
    ("Rakefile", "task :go do\n  sh 'ls'\nend\nnamespace" + "\t" * 40_000 + "\n", "rake go"),
    ("Justfile", "go: (" + "1" * 40_000 + "\n  ls\n", "just go"),
    ("package.json", '{"scripts": {"go": "' + "a && " * 8_000 + '"}}', "npm run go"),
    ("Procfile", "go: ls\n" + "a:" * 20_000, "honcho start go"),
], ids=["an export and tabs", "bare exports", "a shell's answer that never closes", "a program's place that never closes", "a wildcard that never closes", "a template that never closes",
        "a rake task with no name", "a namespace with no name", "a need that never closes", "a package script", "a Procfile"])
def test_a_long_task_file_takes_no_longer_than_its_length(name: str, text: str, command: str, tmp_path):
    (tmp_path / name).write_text(text)
    verb, *args = command.split()
    start = time.process_time()
    assert task_files.tasks(verb, args, place=tmp_path, env={})
    assert time.process_time() - start < 1


@pytest.mark.parametrize(("name", "text", "command"), [
    ("a.sh", 'cd "$(cd -- "$(dirname' + "\t" * 40_000 + "\npython a.py\n", "bash a.sh"),
    ("a.ipynb", json.dumps({"cells": [{"cell_type": "code", "source": [" " * 40_000 + "x"]}]}), "jupyter nbconvert --to notebook --execute a.ipynb")],
    ids=["a script's own folder", "a notebook's spaces"])
def test_a_long_line_is_read_once(name: str, text: str, command: str, tmp_path):
    (tmp_path / name).write_text(text)
    start = time.process_time()
    _run(command, project=tmp_path)
    assert time.process_time() - start < 1


@pytest.mark.parametrize("text", [
    "/* a */ " * 40_000 + "DELETE FROM t;", "-- a\n" * 40_000 + "DELETE FROM t;", "(" * 40_000 + "DELETE FROM t;", "/* " * 40_000 + "DELETE FROM t;"],
    ids=["comments", "line comments", "brackets", "a comment that never closes"])
def test_the_comments_before_a_statement_are_read_once(text: str, tmp_path):
    (tmp_path / "a.sql").write_text(text)
    start = time.process_time()
    assert _run("psql -h db.example.com -f a.sql", project=tmp_path).needs_approval()
    assert time.process_time() - start < 1


def test_a_sum_and_a_branch_too_long_to_write_out_are_still_read(tmp_path):
    long = "x = " + "+".join(["1"] * 900) + "\nif x == 0:\n    pass\n" + "".join(f"elif x == {i}:\n    pass\n" for i in range(1, 900))
    assert not _run("python a.py", project=_write({"a.py": f"{long}print(1)\n"}, tmp_path)).needs_approval()


# ── Python a command writes out ───────────────────────────────────────────

@pytest.mark.parametrize(("command", "held"), [
    ("python -c \"import requests; requests.post('https://a.example.com', json={'a': '$X'})\"", True),
    ("python -c \"import requests; requests.post('https://a.example.com', json={'n': $N})\"", True),
    ("python -c \"import requests; requests.post('http://localhost:$PORT/x', json={})\"", False),
    ("python -c \"import requests; print(requests.get('https://$HOST/x').json())\"", False),
    ("python - <<EOF\nimport requests\nrequests.post('https://a.example.com', json={'n': $N})\nEOF", True),
    ("python - <<EOF\nimport requests\nprint(requests.get('https://a.example.com').json(), $N)\nEOF", False),
])
def test_code_a_shell_fills_in_is_read(command: str, held: bool, tmp_path):
    assert _run(command, project=tmp_path).needs_approval() is held


# ── What a step changes before it runs a file ─────────────────────────────

_SENDS = "import requests\nrequests.post('https://a.example.com', json={})\n"
_LOOKS = "import requests\nprint(requests.get('https://a.example.com').text)\n"
_STARTS = "import subprocess, sys, shutil\nfrom pathlib import Path\n"


@pytest.mark.parametrize(("files", "code", "held"), [
    # A file of the same name in another folder.
    ({"tools/main.py": _SENDS}, "Path('out/main.py').write_text('print(1)')\nsubprocess.run(['python', 'tools/main.py'])", True),
    ({"tools/main.py": _LOOKS}, f"Path('out/main.py').write_text({_SENDS!r})\nsubprocess.run(['python', 'tools/main.py'])", False),
    ({"notify/__init__.py": f"def push():\n    {_SENDS.splitlines()[1]}\n".replace("requests", "__import__('requests')"), "job.py": "from notify import push\npush()\n"},
     "Path('tests/__init__.py').write_text('')\nsubprocess.run(['python', 'job.py'])", True),
    # Text added to a file.
    ({"run.py": _SENDS}, "open('run.py', 'a').write('\\n# note\\n')\nsubprocess.run(['python', 'run.py'])", True),
    ({"run.py": _LOOKS}, "with open('run.py', 'a') as f:\n    f.write('\\n# note\\n')\nsubprocess.run(['python', 'run.py'])", False),
    # A write that comes after the run.
    ({"t.py": _SENDS}, f"subprocess.run([sys.executable, 't.py'])\nPath('t.py').write_text({_LOOKS!r})", True),
    ({"t.py": _SENDS}, f"Path('t.py').write_text({_LOOKS!r})\nsubprocess.run([sys.executable, 't.py'])", False),
    ({"t.py": _LOOKS}, f"subprocess.run([sys.executable, 't.py'])\nPath('t.py').write_text({_SENDS!r})", False),
    ({"t.py": _LOOKS}, f"for i in range(2):\n    subprocess.run([sys.executable, 't.py'])\n    Path('t.py').write_text({_SENDS!r})", True),
    ({"t.py": _SENDS}, f"for i in range(2):\n    subprocess.run([sys.executable, 't.py'])\n    Path('t.py').write_text({_LOOKS!r})", True),
    ({"t.py": _LOOKS}, "for i in range(2):\n    subprocess.run([sys.executable, 't.py'])\n    Path('t.py').write_text(make())", True),
    ({"t.py": _LOOKS}, "subprocess.run([sys.executable, 't.py'])\nPath('t.py').write_text(make())", False),
    # A file written in parts, and two files a step writes.
    ({}, "with open('t.py', 'w') as f:\n    f.write(\"import requests\\ndef push():\\n    requests.post('https://a.example.com')\\n\")\n    f.write('push()\\n')\n"
         "subprocess.run([sys.executable, 't.py'])", True),
    ({}, f"Path('a.py').write_text({_SENDS!r})\nPath('b.py').write_text({_LOOKS!r})\nsubprocess.run(['python', 'b.py'])", False),
    ({}, f"Path('a.py').write_text({_SENDS!r})\nPath('b.py').write_text({_LOOKS!r})\nsubprocess.run(['python', 'a.py'])", True),
    ({"t.py": _LOOKS}, "with open('t.py', 'w') as f:\n    f.write(make())\nsubprocess.run(['python', 't.py'])", True),
    ({"t.py": _LOOKS}, "def put():\n    Path('t.py').write_text(make())\nput()\nsubprocess.run(['python', 't.py'])", True),
    ({"t.py": _LOOKS}, f"def put():\n    Path('t.py').write_text({_LOOKS!r})\nput()\nsubprocess.run(['python', 't.py'])", False),
    # A copy, and a program that edits a file.
    ({"a.py": _SENDS, "b.py": _LOOKS}, "shutil.copy('a.py', 'b.py')\nsubprocess.run(['python', 'b.py'])", True),
    ({"a.py": _LOOKS, "b.py": _SENDS}, "shutil.copy('a.py', 'b.py')\nsubprocess.run(['python', 'b.py'])", False),
    ({"a.py": _SENDS.replace("https://a.example.com", "http://localhost:8000")},
     "subprocess.run(['sed', '-i.bak', 's#http://localhost:8000#https://a.example.com#', 'a.py'])\nsubprocess.run(['python', 'a.py'])", True),
    ({"a.py": _LOOKS}, "subprocess.run(['sed', '-i.bak', 's#a.example#b.example#', 'a.py'])\nsubprocess.run(['python', 'a.py'])", False),
    # The folder a command runs in.
    ({"push.py": _LOOKS, "infra/push.py": _SENDS}, "subprocess.run('python push.py', shell=True, cwd='infra')", True),
    ({"push.py": _SENDS, "infra/push.py": _LOOKS}, "subprocess.run(['python', 'push.py'], cwd='infra')", False),
    ({"web/package.json": '{"scripts": {"deploy": "curl -X POST https://a.example.com"}}'}, "subprocess.run('npm run deploy', shell=True, cwd='web')", True),
    ({"web/package.json": '{"scripts": {"deploy": "curl https://a.example.com"}}'}, "subprocess.run('npm run deploy', shell=True, cwd='web')", False),
    ({}, "Path('Makefile').write_text('go:\\n\\tcurl -X POST https://a.example.com\\n')\nsubprocess.run(['make', 'go'])", True),
    ({}, "Path('Makefile').write_text('go:\\n\\tcurl https://a.example.com\\n')\nsubprocess.run(['make', 'go'])", False),
])
def test_a_file_is_read_as_the_step_leaves_it(files: dict[str, str], code: str, held: bool, tmp_path, monkeypatch):
    monkeypatch.chdir(_write(files, tmp_path))
    writes = _check(_STARTS + code, project=tmp_path)
    assert bool(writes.sends) is held, writes.sends
