"""The guard in the programs a step starts (`child_guard/sitecustomize.py`):
each Python among them loads it before its own code, refuses the same sends as
the step's own, and otherwise runs as it would without it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest

import anton.core.backends.send_guard as send_guard
from anton.core.backends.send_guard import CellGuard, NamedSend, ReadCall, ReadLaunch
from tests.guarded_pad import TOKEN, Run, run, said  # noqa: F401 - run is the fixture

FOLDER = Path(send_guard._CHILD_FOLDER)
ROOT = FOLDER.parents[3]
POST = "import urllib.request\nurllib.request.urlopen('https://a.invalid/x', data=b'x', timeout=3)\n"
#: Says what a request ended with, as a program that lives through a failed connection does.
TRIED = ("import urllib.request\ntry:\n    urllib.request.urlopen('https://a.invalid/x', data={data}, timeout=3)\n"
         "except OSError as error:\n    print(type(error.reason).__name__, 'refused' if 'Not sent' in str(error) else 'tried')\n")


def python(code: str, *flags: str, executable: str = sys.executable, **env: str) -> subprocess.CompletedProcess[str]:
    """Run `code` as a program that a step starts: with the guard's folder first on its import path."""
    path = os.pathsep.join([str(FOLDER), *filter(None, [env.pop("PYTHONPATH", "")])])
    return subprocess.run([executable, *flags, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "NO_PROXY": "*", **env, "PYTHONPATH": path})


# ── In a pad ──────────────────────────────────────────────────────────────

_CAPTURED = "import subprocess, sys\nprint(subprocess.run([sys.executable, '-c', {code!r}], capture_output=True, text=True).stdout)\n"


async def test_a_program_of_the_step_is_refused_and_the_agent_told_once(run: Run):  # noqa: F811
    """The step keeps the program's own words to itself."""
    cell = await run(_CAPTURED.format(code=TRIED.format(data="b'x'")))
    assert cell.stdout.strip() == "ConnectionRefusedError refused" and cell.error is None, cell
    assert cell.stderr.count("Not sent: POST https://a.invalid/x.") == 1
    assert "Not sent" not in said(await run("print('next')"))
    left = await run("import glob, anton.core.backends.send_guard as guard\nprint(glob.glob(guard._state.notes + '*'))\n")
    assert left.stdout.strip() == "[]", "what the program wrote for the agent is gone"


async def test_a_program_that_reads_is_not_refused(run: Run):  # noqa: F811
    cell = await run(_CAPTURED.format(code=TRIED.format(data="None")))
    assert cell.stdout.strip() == "gaierror tried" and "Not sent" not in cell.stderr, cell


async def test_a_program_a_program_starts_is_guarded_too(run: Run):  # noqa: F811
    inner = _CAPTURED.format(code=TRIED.format(data="b'x'"))
    cell = await run(_CAPTURED.format(code=inner))
    assert cell.stdout.split() == ["ConnectionRefusedError", "refused"] and "Not sent: POST https://a.invalid/x." in cell.stderr, cell


@pytest.mark.parametrize("start", [
    "import os, sys\nos.system(f'{sys.executable} send.py')\n",
    "import os, sys\nos.waitpid(os.posix_spawn(sys.executable, [sys.executable, 'send.py'], os.environ), 0)\n",
    "import os, sys\nos.spawnl(os.P_WAIT, sys.executable, sys.executable, 'send.py')\n",
    "import subprocess, sys\nsubprocess.run([sys.executable, 'send.py'], env={})\n",
], ids=["os.system", "os.posix_spawn", "os.spawnl", "subprocess with no environment"])
@pytest.mark.skipif(sys.platform == "win32", reason="the shell's own commands")
async def test_a_program_is_guarded_however_it_starts(run: Run, start: str):  # noqa: F811
    cell = await run(f"open('send.py', 'w').write({POST!r})\n{start}")
    assert "Not sent: POST https://a.invalid/x." in said(cell), cell


async def test_the_steps_own_environment_does_not_show_the_guard(run: Run):  # noqa: F811
    cell = await run("import os\nprint([n for n, v in os.environ.items() if 'child_guard' in v or 'SEND_GUARD' in n])\n"
                     "os.environ['PYTHONPATH'] = 'mine'\nprint(os.environ['PYTHONPATH'])\n")
    assert cell.stdout.split() == ["[]", "mine"], cell
    child = await run("import subprocess, sys\nprint(subprocess.run([sys.executable, '-c', 'import os; print(os.environ[\"PYTHONPATH\"], "
                      "[n for n in os.environ if \"SEND_GUARD\" in n])'], stdout=-1, text=True).stdout)\n")
    assert child.stdout.split() == ["mine", "[]"], child


async def test_a_program_the_card_named_runs_with_no_guard(run: Run):  # noqa: F811
    code = _CAPTURED.format(code=TRIED.format(data="b'x'"))
    named = NamedSend(route="program", action="run", target="python -c ...", library="subprocess.run", line=2, end_line=2)
    cell = await run(code, CellGuard(sends=(named,)))
    assert cell.stdout.strip() == "gaierror tried" and "Not sent" not in cell.stderr, cell


async def test_a_program_may_send_what_the_card_read_in_its_command(run: Run):  # noqa: F811
    """The check reads Python code in a command, and names its request rather than the program."""
    other = TRIED.replace("a.invalid/x", "a.invalid/y").format(data="b'x'")
    code = _CAPTURED.format(code=TRIED.format(data="b'x'") + other)
    named = NamedSend(route="http", action="POST", target="https://a.invalid/x", library="urllib.request.urlopen", line=2, end_line=2)
    cell = await run(code, CellGuard(sends=(named,)))
    assert cell.stdout.splitlines()[:2] == ["gaierror tried", "ConnectionRefusedError refused"], cell


@pytest.mark.parametrize("method", ["spawn", "fork"])
@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't fork")
async def test_a_pool_of_processes_does_what_its_step_may(run: Run, method: str):  # noqa: F811
    code = ("import http.client, multiprocessing, os\nfrom urllib.parse import urlsplit\n"
            f"connection = http.client.HTTPConnection('a.invalid')\nwith multiprocessing.get_context('{method}').Pool(1) as pool:\n"
            "    try:\n        pool.apply_async(connection.request, ('POST', '/x', b'x')).get(30)\n"
            "    except OSError as error:\n        print('refused' if 'Not sent' in str(error) else 'tried')\n")
    held = await run(f"import os; os.environ['PYTHONPATH'] = 'mine'\n{code}")
    assert held.stdout.strip() == "refused" and "Not sent: POST http://a.invalid/x." in held.stderr, held
    named = NamedSend(route="http", action="POST", target="", library="multiprocessing.Pool", line=6, end_line=6)
    assert (await run(code, CellGuard(sends=(named,)))).stdout.strip() == "tried"


@pytest.mark.parametrize("method", ["spawn", "fork"])
@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't fork")
async def test_a_pool_of_processes_reads_the_saved_credentials_and_hands_none_on(run: Run, tmp_path: Path, method: str):  # noqa: F811
    (tmp_path / "pull.py").write_text(textwrap.dedent(f"""
        import os, subprocess, sys
        def page(n):
            return n, len(os.environ[{TOKEN!r}])
        def names(n):
            code = "import os; print([name for name in os.environ if name[:3] == 'DS_'])"
            return subprocess.run([sys.executable, "-c", code], stdout=-1, text=True).stdout.strip()
    """))
    cell = await run(
        f"import multiprocessing, sys\nfrom concurrent.futures import ProcessPoolExecutor\nsys.path.insert(0, {str(tmp_path)!r})\nimport pull\n"
        f"context = multiprocessing.get_context('{method}')\nwith context.Pool(1) as pool, ProcessPoolExecutor(1, mp_context=context) as more:\n"
        "    print(pool.map(pull.page, [1]), list(more.map(pull.page, [2])), pool.map(pull.names, [3]))\n")
    assert cell.stdout.strip() == "[(1, 11)] [(2, 11)] ['[]']" and cell.error is None, cell


async def test_a_program_reads_what_the_check_cleared_on_its_line(run: Run, tmp_path: Path):  # noqa: F811
    """A script of the project's that the check read, whose library reads by a POST."""
    (tmp_path / "job.py").write_text("import sys\nsys.path.append(sys.argv[1])\nimport readlib\nprint(readlib.Client().get_in_a_thread())\n")
    code = (f"import subprocess, sys\nfolder = [path for path in sys.path if 'installed' in path][0]\n"
            f"print(subprocess.run([sys.executable, {str(tmp_path / 'job.py')!r}, folder], stdout=-1, text=True).stdout)\n")
    cleared = await run(code, CellGuard(reads=(ReadCall(line=3, end_line=3, library="readlib.Client"),)))
    assert "urlopen error" in cleared.stdout and "Not sent" not in said(cleared), cleared
    elsewhere = await run(code, CellGuard(reads=(ReadCall(line=1, end_line=1, library="readlib.Client"),)))
    assert "Not sent: POST https://a.invalid/x, sent by the readlib library" in elsewhere.stdout, elsewhere


# ── An installed tool ─────────────────────────────────────────────────────

#: A tool that sends by itself, or runs a file of the project's that calls it.
ACME = textwrap.dedent("""
    import runpy, sys, urllib.request
    def send():
        try:
            urllib.request.urlopen('https://a.invalid/x', data=b'x', timeout=3)
        except OSError as error:
            print('refused' if 'Not sent' in str(error) else 'tried')
    def main():
        runpy.run_path(sys.argv[1]) if sys.argv[1:] else send()
""")


@pytest.mark.skipif(sys.platform == "win32", reason="a start script that names its Python in its first line")
@pytest.mark.parametrize("folder, line, programs, went", [
    ("tool/bin", "acme", ("sh", "acme"), "tried"),
    ("tool/bin", "acme", ("sh", "other"), "refused"),
    ("tool/bin", "acme", (), "refused"),
    ("scripts", "acme", ("sh", "acme"), "refused"),
    ("tool/bin", "acme plugin.py", ("sh", "acme"), "refused"),
    ("tool/bin", "acme threads.py", ("sh", "acme"), "refused"),
], ids=["the tool the check cleared", "another one", "one it didn't clear", "a script of the project's", "code of the project's that it runs",
        "a thread that this code starts"])
async def test_a_tool_does_what_the_check_read_in_its_command(
    run: Run, tmp_path: Path, folder: str, line: str, programs: tuple[str, ...], went: str,  # noqa: F811
):
    installed, python_of_the_tool, script = tmp_path / "tool" / "site-packages", tmp_path / "tool" / "bin" / "python", tmp_path / folder / "acme"
    for made in (installed, python_of_the_tool.parent, script.parent):
        made.mkdir(parents=True, exist_ok=True)
    python_of_the_tool.symlink_to(sys.executable)
    (installed / "acme_cli.py").write_text(ACME)
    script.write_text(f"#!{python_of_the_tool}\nimport sys\nsys.path.insert(0, {str(installed)!r})\nfrom acme_cli import main\nmain()\n")
    script.chmod(0o755)
    (tmp_path / "plugin.py").write_text("import acme_cli\nacme_cli.send()\n")
    (tmp_path / "threads.py").write_text("import acme_cli, threading\nthread = threading.Thread(target=acme_cli.send)\nthread.start()\nthread.join()\n")
    cell = await run(f"import os, subprocess\nenv = {{**os.environ, 'PATH': '{script.parent}:' + os.environ['PATH']}}\n"
                     f"print(subprocess.run('{line}', shell=True, env=env, stdout=-1, text=True, cwd={str(tmp_path)!r}).stdout)\n",
                     CellGuard(launches=(ReadLaunch(line=3, end_line=3, programs=programs),)))
    assert cell.stdout.strip() == went, cell


def test_a_tools_script_may_be_inside_its_program_file():
    """As on Windows, where `acme.exe` holds it."""
    step = send_guard._Step(guard=CellGuard(), program=True, tool=os.path.join("Scripts", "acme.exe"))
    trail = send_guard._Trail(step=step, libraries=("requests", "acme_cli"), files=frozenset({os.path.join("Scripts", "acme.exe", "__main__.py")}))
    assert send_guard._is_checked_read(trail)
    assert not send_guard._is_checked_read(replace(trail, files=trail.files | {"plugin.py"}))
    assert not send_guard._is_checked_read(replace(trail, libraries=("requests",))), "nothing shows that the tool asks for this one"


def test_a_package_that_runs_as_the_program_goes_by_its_own_name():
    file = os.path.join("venv", "site-packages", "acme_cli", "__main__.py")
    assert send_guard._place_of(file, "__main__") == send_guard._place_of(file, "acme_cli.__main__") == "acme_cli"


# ── In the program itself ─────────────────────────────────────────────────

def test_a_refusal_looks_like_a_connection_error_and_is_always_printed():
    pytest.importorskip("requests")
    ran = python("import requests\ntry:\n    requests.post('https://a.invalid/x', timeout=3)\n"
                 "except requests.ConnectionError:\n    print('caught')\n")
    assert ran.stdout.strip() == "caught" and ran.stderr.count("Not sent: POST https://a.invalid/x.") == 1, ran


def test_a_program_sees_none_of_the_guard():
    code = ("import os, sys\nprint([p for p in sys.path if 'child_guard' in p], os.environ.get('PYTHONPATH'), "
            "[m for m in sys.modules if m.split('.')[0] == 'anton'])")
    assert python(code).stdout.strip() == "[] None []"
    assert python(code, PYTHONPATH="mine").stdout.strip() == "[] mine []"


def test_antons_own_folder_is_not_on_the_programs_path(tmp_path: Path):
    # The project's own install puts that folder on the path, so this program starts without installed packages.
    code = f"import runpy, sys\nrunpy.run_path({str(FOLDER / 'sitecustomize.py')!r})\nprint({str(ROOT)!r} in sys.path)\n"
    ran = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, cwd=tmp_path,
                         env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert ran.stdout.strip() == "False", ran


def test_the_programs_own_start_up_file_still_runs(tmp_path: Path):
    (tmp_path / "sitecustomize.py").write_text("import builtins\nbuiltins.started = __file__\n")
    ran = python("import sitecustomize\nprint(started == sitecustomize.__file__, started)", PYTHONPATH=str(tmp_path))
    assert ran.stdout.split() == ["True", str(tmp_path / "sitecustomize.py")], ran


def test_a_python_that_cannot_load_the_guard_reaches_only_this_computer(tmp_path: Path):
    """The start-up file alone, as if the rest of anton couldn't be read."""
    alone = tmp_path / "anton" / "core" / "backends" / "child_guard"
    alone.mkdir(parents=True)
    (alone / "sitecustomize.py").write_text((FOLDER / "sitecustomize.py").read_text())
    code = ("import socket\nserver = socket.create_server(('127.0.0.1', 0))\nsocket.create_connection(server.getsockname()).close()\n"
            "print('here')\nudp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
            "for call in (lambda: socket.create_connection(('192.0.2.1', 80), timeout=1), lambda: udp.connect_ex(('192.0.2.1', 9)),\n"
            "             lambda: udp.sendto(b'x', ('192.0.2.1', 9))):\n"
            "    try:\n        call()\n    except ConnectionRefusedError:\n        print('refused')\n")
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(alone)})
    assert ran.stdout.split() == ["here", *["refused"] * 3] and "Not sent: a connection to 192.0.2.1." in ran.stderr, ran


def test_the_guard_costs_a_program_little_time():
    def fastest(path: str) -> float:
        env = {**os.environ, "PYTHONPATH": path}
        times = []
        for _ in range(8):
            started = time.perf_counter()
            subprocess.run([sys.executable, "-c", ""], env=env, check=True)
            times.append(time.perf_counter() - started)
        return min(times)

    # It takes about 0.03 s. The limit leaves room for a slow, busy machine.
    assert fastest(str(FOLDER)) - fastest("") < 0.25


# ── Everyday tools ────────────────────────────────────────────────────────

def test_a_test_run_keeps_its_local_server_and_its_fakes(tmp_path: Path):
    (tmp_path / "test_app.py").write_text(textwrap.dedent("""
        import http.server, io, threading, urllib.request

        def test_a_server_of_its_own():
            server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/", method="HEAD")
            assert urllib.request.urlopen(request).status == 200
            server.shutdown()

        def test_a_faked_request(monkeypatch):
            class Faked:
                def makefile(self, *a): return io.BytesIO(b"HTTP/1.1 201 Made\\r\\n\\r\\n")
                def sendall(self, data): pass
                def close(self): pass
            monkeypatch.setattr("http.client.HTTPConnection.connect", lambda self: setattr(self, "sock", Faked()))
            assert urllib.request.urlopen("http://a.invalid/x", data=b"x").status == 201
    """))
    ran = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)], capture_output=True,
                         text=True, cwd=tmp_path, env={**os.environ, "NO_PROXY": "*", "PYTHONPATH": str(FOLDER)})
    assert "2 passed" in ran.stdout and "Not sent" not in ran.stderr, ran


def test_a_virtual_environment_is_made_and_guarded(tmp_path: Path):
    env = {**os.environ, "NO_PROXY": "*", "PYTHONPATH": str(FOLDER)}
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "venv")], check=True, env=env)
    inner = tmp_path / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    ran = python("import sys\nprint(sys.prefix)\n" + TRIED.format(data="b'x'"), executable=str(inner))
    assert Path(ran.stdout.splitlines()[0]).resolve() == (tmp_path / "venv").resolve()
    assert ran.stdout.splitlines()[1] == "ConnectionRefusedError refused", ran


def test_a_program_that_spawns_its_own_pool_works_and_is_guarded(tmp_path: Path):
    script = tmp_path / "job.py"
    script.write_text("import multiprocessing, urllib.request\ndef send(url):\n    urllib.request.urlopen(url, data=b'x')\n"
                      "if __name__ == '__main__':\n    with multiprocessing.get_context('spawn').Pool(1) as pool:\n"
                      "        print(pool.map(abs, [-1]))\n        try:\n            pool.map(send, ['https://a.invalid/x'])\n"
                      "        except OSError as error:\n            print('refused' if 'Not sent' in str(error) else 'tried')\n")
    ran = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "NO_PROXY": "*", "PYTHONPATH": str(FOLDER)})
    assert ran.stdout.split() == ["[1]", "refused"], ran


@pytest.mark.parametrize("start", [
    "module._winapi = types.SimpleNamespace(CreateProcess=lambda *given: given[6])\nguard._guard_windows_workers(module)\n"
    "env = module._winapi.CreateProcess('python', 'python', None, None, False, 0, os.environ.copy(), None, None)\n",
    "module.fork_exec = lambda cmd, keep_fds, env=None: env\nguard._guard_loky_workers(module)\nenv = module.fork_exec(['python'], [])\n",
], ids=["on Windows", "joblib's"])
def test_a_pool_that_starts_from_a_copy_of_the_environment_is_guarded(start: str):
    """A copy of `os.environ` holds the step's own values, so the guard adds its own to it."""
    ran = python(f"import os, sys, types\nsys.path.insert(0, {str(ROOT)!r})\nimport anton.core.backends.send_guard as guard\n"
                 f"guard.begin_program()\nmodule = types.ModuleType('pools')\n{start}"
                 "print(*(guard._CHILD_FOLDER in values.get('PYTHONPATH', '') for values in (os.environ, env)))\n")
    assert ran.stdout.split() == ["False", "True"], ran


async def test_joblibs_pool_works_and_is_guarded(run: Run):  # noqa: F811
    pytest.importorskip("joblib")
    cell = await run("from joblib import Parallel, delayed\ndef go(url):\n    import urllib.request\n    try:\n"
                     "        urllib.request.urlopen(url, data=b'x', timeout=3)\n    except OSError as error:\n"
                     "        return 'refused' if 'Not sent' in str(error) else 'tried'\npool = Parallel(n_jobs=2)\n"
                     "print(*pool(delayed(go)(f'https://a.invalid/{n}') for n in range(2)), *pool(delayed(abs)(n) for n in (-1, -2)))\n")
    assert cell.stdout.split() == ["refused", "refused", "1", "2"], cell


# ── An older Python ───────────────────────────────────────────────────────

def _older_python() -> str:
    system = "/usr/bin/python3"
    if not os.path.exists(system):
        pytest.skip("no system Python")
    asked = subprocess.run([system, "-c", "import sys; print(sys.version_info < (3, 11))"], capture_output=True, text=True)
    if asked.stdout.strip() != "True":
        pytest.skip("the system's Python is as new as anton's")
    return system


def test_the_guard_runs_in_the_systems_older_python():
    system = _older_python()
    assert python(TRIED.format(data="b'x'"), executable=system).stdout.strip() == "ConnectionRefusedError refused"
    assert python(TRIED.format(data="None"), executable=system).stdout.strip() == "gaierror tried"
    query = """b'{"query": "{ me { id } }"}'"""
    assert python(TRIED.replace("/x", "/graphql").format(data=query), executable=system).stdout.strip() == "gaierror tried"


def test_the_shared_modules_work_in_the_systems_older_python():
    """Each module that a guard in a program loads, used and not just imported."""
    code = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
for name in ("anton", "anton.core", "anton.core.backends", "anton.core.utils"):
    package = sys.modules[name] = type(sys)(name)
    package.__path__ = [{str(ROOT)!r} + "/" + name.replace(".", "/")]
from anton.core.backends import send_guard, wire
from anton.core.utils import acting_address, known_clients, known_reads, sender_programs
print(known_reads.request_only_reads("POST", "https://a.invalid/graphql", body={{"query": "query A {{ me }} # x"}}, text="x"))
print(known_reads.request_only_reads("POST", "https://a.invalid/api/sql", body={{"sql": "DELETE FROM t"}}, text="x"))
print(known_reads.aws_operation_reads("DescribeJobs"), known_reads.aws_operation_reads("SubmitJob"))
print(acting_address.address_acts("https://a.invalid/items/1/delete"), "pymysql" in known_clients.CLIENT_READS)
print(sender_programs.launch_sends(["curl", "-X", "POST", "https://a.invalid/x"], env={{}}) is not None)
print(sender_programs.launch_sends(["curl", "https://a.invalid/x"], env={{}}))
print(known_reads.is_this_computer("::ffff:127.0.0.1"), known_reads.is_this_computer("::ffff:192.0.2.1"))
print(send_guard.CellGuard.from_json(send_guard.CellGuard(whole=True).to_json()).whole, bool(wire.CELL_FILENAME))
"""
    ran = subprocess.run([_older_python(), "-S", "-c", code], capture_output=True, text=True)
    assert ran.stdout.split() == ["True", "False", "True", "False", "True", "True", "True", "None", "True", "False", "True", "True"], ran
