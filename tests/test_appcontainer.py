"""The Windows AppContainer sandbox: what agent code started through it can reach.

The tests marked ``windows`` start real processes in the container and run on
the windows-latest CI job. The others check the command and environment on any
platform.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from anton.core.backends import appcontainer
from anton.core.backends.appcontainer import AppContainerSandbox
from anton.core.backends.seatbelt import SeatbeltSandbox, SeatbeltUnavailable, seatbelt_of

windows = pytest.mark.skipif(sys.platform != "win32", reason="AppContainer is Windows only")


@pytest.fixture
def layout(tmp_path):
    project = tmp_path / "project"
    private = tmp_path / "private"
    denied = tmp_path / "cowork-home"
    for folder in (project, private, denied):
        folder.mkdir()
    (denied / ".master_key").write_text("server secret")
    (project / "data.csv").write_text("a,b\n1,2\n3,4\n")
    sandbox = AppContainerSandbox(project_dir=project, private_dir=private, denied_roots=(denied,))
    return sandbox, project, private, denied


def test_a_pool_carrying_one_is_read_as_the_desktop_sandbox(layout):
    sandbox, *_ = layout

    class Pool:
        seatbelt_sandbox = sandbox

    assert isinstance(sandbox, SeatbeltSandbox)
    assert seatbelt_of(Pool()) is sandbox


def test_temp_points_at_the_private_folder(layout):
    sandbox, _, private, _ = layout
    env = sandbox.child_env({"PATH": "x"})
    assert env["TMPDIR"] == env["TEMP"] == env["TMP"] == str(private / "tmp")
    assert env["PIP_CACHE_DIR"] == str(private / "pip-cache")


def test_every_python_in_the_container_loads_the_temp_folder_hook(layout):
    sandbox, _, private, _ = layout
    env = sandbox.child_env({"PYTHONPATH": "mine"})
    assert env["PYTHONPATH"].split(os.pathsep) == [str(private / "python-startup"), "mine"]


@windows
def test_a_temporary_directory_works_in_the_container(layout):
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as folder:
            (pathlib.Path(folder) / "f.txt").write_text("x")
            print((pathlib.Path(folder) / "f.txt").read_text())
    """)
    assert result.stdout.strip() == "x", result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="checks the refusal off Windows")
def test_it_refuses_rather_than_run_unconfined_off_windows(layout):
    sandbox, *_ = layout
    with pytest.raises(SeatbeltUnavailable):
        sandbox.wrap([sys.executable, "-c", "pass"])


def test_wrap_starts_the_launcher_in_isolated_mode(layout, monkeypatch):
    sandbox, *_ = layout
    granted = []
    monkeypatch.setattr(appcontainer.sys, "platform", "win32")
    listed = []
    monkeypatch.setattr(appcontainer, "_grant", lambda path, rights, name: granted.append((path, rights, name)))
    monkeypatch.setattr(appcontainer, "_grant_one", lambda path, ace, name: listed.append((path, ace, name)))
    program = str(Path(sys.executable).resolve())
    argv = sandbox.wrap([program, "-c", "pass"])
    assert argv[:7] == [sys.executable, "-I", "-m", "anton.core.backends.appcontainer",
                        "--container", sandbox.container_name, "--"]
    assert argv[7:] == [program, "-c", "pass"]
    assert granted and all(rights == "RX" and name == sandbox.container_name for _, rights, name in granted)
    # The folder holding anton's package: listed, this folder only, never inherited.
    assert listed == [(appcontainer.ANTON_PACKAGE.parent, "(RX)", sandbox.container_name)]


def test_a_venv_program_gets_the_startup_hook(tmp_path):
    venv = tmp_path / "venv"
    site = venv / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = C:\\Python312\n")
    appcontainer._install_venv_hook(venv / "Scripts" / "python.exe")
    assert (site / "_anton_appcontainer_hook.pth").read_text() == "import _anton_appcontainer_hook\n"
    assert (site / "_anton_appcontainer_hook.py").read_text() == appcontainer.SITECUSTOMIZE


def test_the_hook_does_nothing_outside_the_container(monkeypatch):
    import os as real_os

    monkeypatch.delenv("ANTON_APPCONTAINER_VOLUMES", raising=False)
    before = real_os.mkdir
    exec(compile(appcontainer.SITECUSTOMIZE, "hook", "exec"), {})
    assert real_os.mkdir is before


def test_a_venv_outside_the_grants_gets_its_base_python_granted(tmp_path):
    venv = tmp_path / "venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = C:\\Python312\ninclude-system-site-packages = false\n")
    dirs = appcontainer._program_dirs(venv / "Scripts" / "python.exe", writable=(tmp_path / "project",))
    assert dirs[-2:] == [venv, Path("C:\\Python312")]


def test_a_venv_agent_code_can_write_never_names_a_grant(layout):
    """A cell can rewrite its venv's pyvenv.cfg, so its `home` must not widen the container's reads."""
    sandbox, project, _, denied = layout
    venv = project / ".anton" / "scratchpad-venvs" / "pad"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {denied}\n")
    dirs = appcontainer._program_dirs(venv / "Scripts" / "python.exe", writable=(project, sandbox.private_dir))
    assert dirs == [Path(sys.base_prefix), Path(sys.prefix), Path(sys.executable).parent,
                    Path(appcontainer.__file__).resolve().parents[2]]


def test_each_account_has_a_container_of_its_own(tmp_path):
    def sandbox(home):
        (home / "project").mkdir(parents=True)
        return AppContainerSandbox(project_dir=home / "project", private_dir=home / "private",
                                   denied_roots=(tmp_path / "elsewhere",))

    first, second = sandbox(tmp_path / "a"), sandbox(tmp_path / "b")
    assert first.container_name != second.container_name
    (tmp_path / "a" / "other-project").mkdir()
    same_account = AppContainerSandbox(project_dir=tmp_path / "a" / "other-project", private_dir=tmp_path / "a" / "private",
                                       denied_roots=(tmp_path / "elsewhere",))
    assert same_account.container_name == first.container_name
    assert first.container_name.startswith(appcontainer.CONTAINER_NAME) and len(first.container_name) <= 64


def test_a_host_tool_reads_only_what_the_container_can(layout, tmp_path):
    sandbox, project, _, denied = layout
    pictures = tmp_path / "Pictures"
    pictures.mkdir()
    (pictures / "me.png").write_bytes(b"png")
    assert sandbox.allows_read(project / "data.csv")
    assert not sandbox.allows_read(pictures / "me.png")
    assert not sandbox.allows_read(denied / ".master_key")


def test_the_launcher_refuses_an_empty_command(capsys):
    assert appcontainer.main([]) == 2
    assert appcontainer.main(["--container", "c", "--"]) == 2
    assert appcontainer.main(["--", "program"]) == 2


# ----------------------------------------------------------------- in the container


#: The Windows basics anton's agent environment keeps (sandbox.py). Windows
#: needs the profile ones to set up the container's own folders.
AGENT_BASICS = {"SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE",
                "USERNAME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH"}


def run_cell(sandbox: AppContainerSandbox, code: str, *, stdin: str | None = None, timeout: float = 60):
    sandbox.prepare()
    argv = sandbox.wrap([str(Path(sys.executable).resolve()), "-c", textwrap.dedent(code)])
    env = sandbox.child_env({k: v for k, v in __import__("os").environ.items()
                             if k.upper() in AGENT_BASICS})
    return subprocess.run(argv, input=stdin, capture_output=True, text=True, env=env,
                          cwd=sandbox.project_dir, timeout=timeout)


@windows
def test_a_cell_cannot_read_a_file_in_cowork_s_home(layout):
    sandbox, _, _, denied = layout
    result = run_cell(sandbox, f"""
        try:
            print(open({str(denied / ".master_key")!r}).read())
        except PermissionError:
            print("refused")
    """)
    assert result.stdout.strip() == "refused", result.stderr


@windows
def test_a_cell_cannot_list_the_person_s_home(layout):
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import os
        try:
            os.listdir(os.path.expanduser("~"))
            print("listed")
        except PermissionError:
            print("refused")
    """)
    assert result.stdout.strip() == "refused", result.stderr


@windows
def test_a_cell_resolves_full_paths_in_its_project(layout):
    """realpath works in the container: tarfile runs it on every archive member."""
    sandbox, project, _, _ = layout
    result = run_cell(sandbox, f"""
        import nt, os
        path = {str(project / "data.csv")!r}
        steps = {{
            "nt._getfinalpathname": lambda: nt._getfinalpathname(path),
            "realpath": lambda: os.path.realpath(path, strict=os.path.ALLOW_MISSING),
            "realpath of a missing child": lambda: os.path.realpath(path + "-new", strict=os.path.ALLOW_MISSING),
        }}
        for name, step in steps.items():
            try:
                print(name, "->", step())
            except Exception as exc:
                print(name, "-> ERROR", type(exc).__name__, exc)
    """)
    assert "ERROR" not in result.stdout, result.stdout + result.stderr
    assert str(project / "data.csv").lower() in result.stdout.lower(), result.stdout


@windows
def test_a_cell_reads_and_writes_its_project_and_temp(layout):
    sandbox, project, _, _ = layout
    result = run_cell(sandbox, """
        import csv, tempfile
        rows = list(csv.DictReader(open("data.csv")))
        open("out.txt", "w").write(str(sum(int(r["b"]) for r in rows)))
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"x")
        print(fh.name)
    """)
    assert result.returncode == 0, result.stderr
    assert (project / "out.txt").read_text() == "6"
    assert Path(result.stdout.strip()).is_relative_to(sandbox.private_dir / "tmp")


@windows
def test_a_cell_cannot_open_the_server_process(layout):
    sandbox, *_ = layout
    import os

    result = run_cell(sandbox, f"""
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        print("opened" if k32.OpenProcess(0x1000 | 0x0010, False, {os.getpid()}) else "refused")
    """)
    assert result.stdout.strip() == "refused", result.stderr


@windows
def test_a_cell_cannot_read_the_credential_manager(layout):
    import ctypes.wintypes as wt

    class Credential(ctypes.Structure):
        _fields_ = [("Flags", wt.DWORD), ("Type", wt.DWORD), ("TargetName", wt.LPWSTR), ("Comment", wt.LPWSTR),
                    ("LastWritten", ctypes.c_uint64), ("CredentialBlobSize", wt.DWORD),
                    ("CredentialBlob", ctypes.c_void_p), ("Persist", wt.DWORD), ("AttributeCount", wt.DWORD),
                    ("Attributes", ctypes.c_void_p), ("TargetAlias", wt.LPWSTR), ("UserName", wt.LPWSTR)]

    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    target = "cowork-oauth-test/appcontainer"
    secret = ctypes.create_string_buffer(b"refresh-token", 13)
    cred = Credential(Type=1, TargetName=target, CredentialBlobSize=13,
                      CredentialBlob=ctypes.cast(secret, ctypes.c_void_p), Persist=2, UserName="test")
    assert adv.CredWriteW(ctypes.byref(cred), 0)
    try:
        sandbox, *_ = layout
        result = run_cell(sandbox, f"""
            import ctypes
            adv = ctypes.WinDLL("advapi32", use_last_error=True)
            out = ctypes.c_void_p()
            print("read" if adv.CredReadW({target!r}, 1, 0, ctypes.byref(out)) else "refused")
        """)
        assert result.stdout.strip() == "refused", result.stderr
    finally:
        adv.CredDeleteW(target, 1, 0)


@windows
def test_a_child_the_cell_starts_stays_in_the_container(layout):
    sandbox, _, _, denied = layout
    # The path goes to the child as an argument: pasted into nested string
    # literals, a Windows path's backslashes are unescaped twice.
    result = run_cell(sandbox, f"""
        import subprocess, sys
        code = "import sys\\ntry:\\n    print(open(sys.argv[1]).read())\\nexcept Exception as exc:\\n    print(type(exc).__name__)"
        child = subprocess.run([sys.executable, "-c", code, {str(denied / ".master_key")!r}], capture_output=True, text=True)
        print(child.stdout.strip() or "no output: " + child.stderr.strip()[-300:])
    """)
    assert result.stdout.strip() == "PermissionError", result.stdout + result.stderr


@windows
def test_the_null_device_works_in_the_container(layout):
    """The container can't open NUL; the startup hook stands in for it."""
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import os, subprocess, sys
        with open(os.devnull, "rb") as fh:
            assert fh.read() == b""
        with open(os.devnull, "w") as fh:
            fh.write("x" * 200000)
        with open(os.devnull, "a") as fh:
            fh.write("x")
        os.close(os.open(os.devnull, os.O_RDWR))
        child = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.stdin.read())); print('e', file=sys.stderr)"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        print(child.returncode, child.stdout.strip())
        import dill
        print("ok")
    """)
    assert result.stdout.split() == ["0", "''", "ok"], result.stdout + result.stderr


@windows
def test_stdin_stdout_and_the_exit_code_pass_through(layout):
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import sys
        sys.stdout.write(sys.stdin.read().upper())
        sys.stderr.write("to stderr")
        sys.exit(7)
    """, stdin="hello")
    assert (result.returncode, result.stdout, result.stderr) == (7, "HELLO", "to stderr")


@windows
def test_killing_the_launcher_ends_everything_the_cell_started(layout):
    sandbox, project, _, _ = layout
    sandbox.prepare()
    code = textwrap.dedent("""
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        open("child.pid", "w").write(str(child.pid))
        time.sleep(120)
    """)
    launcher = subprocess.Popen(sandbox.wrap([str(Path(sys.executable).resolve()), "-c", code]),
                                cwd=project, env=sandbox.child_env(dict(__import__("os").environ)))
    pid_file = project / "child.pid"
    deadline = time.time() + 30
    while not pid_file.exists() and time.time() < deadline:
        time.sleep(0.2)
    pid = int(pid_file.read_text())
    launcher.kill()
    launcher.wait()

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    deadline = time.time() + 10
    while time.time() < deadline:
        handle = k32.OpenProcess(0x1000 | 0x00100000, False, pid)  # QUERY_LIMITED | SYNCHRONIZE
        if not handle:
            return
        still_running = k32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT
        k32.CloseHandle(ctypes.c_void_p(handle))
        if not still_running:
            return
        time.sleep(0.2)
    pytest.fail("the cell's child outlived the launcher")


@windows
def test_a_package_with_a_build_step_installs_into_a_project_venv(layout):
    sandbox, project, _, _ = layout
    venv = project / ".venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    python = venv / "Scripts" / "python.exe"
    sandbox.prepare()
    argv = sandbox.wrap([str(python), "-m", "pip", "install", "-v", "--no-binary", ":all:", "six==1.16.0"])
    import os

    result = subprocess.run(argv, capture_output=True, text=True, cwd=project,
                            env=sandbox.child_env(dict(os.environ)), timeout=600)
    if result.returncode != 0:
        # What the folders pip made look like to Windows, to see which grant is missing.
        tmp = sandbox.private_dir / "tmp"
        acls = subprocess.run(["icacls", str(tmp), "/T"], capture_output=True, text=True).stdout
        pytest.fail(f"{result.stdout[-6000:]}{result.stderr[-4000:]}\n{sys.version}\n{acls[-2000:]}")
    check = subprocess.run(sandbox.wrap([str(python), "-c", "import six; print(six.__version__)"]),
                           capture_output=True, text=True, cwd=project, env=sandbox.child_env(dict(os.environ)))
    assert check.stdout.strip() == "1.16.0", check.stderr


@windows
@pytest.mark.xfail(reason="uv names the interpreter by drive letter, which an AppContainer may not look up; "
                          "anton installs with pip in the container instead", strict=False)
def test_a_package_with_a_build_step_installs_with_uv(layout):
    """The path anton takes: ``uv pip install --python <pad>``, in the container."""
    import shutil

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH")
    sandbox, project, _, _ = layout
    venv = project / ".venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    python = venv / "Scripts" / "python.exe"
    uv_dir = Path(os.path.realpath(uv)).parent
    sandbox = AppContainerSandbox(project_dir=sandbox.project_dir, private_dir=sandbox.private_dir,
                                  denied_roots=sandbox.denied_roots, read_only_dirs=(uv_dir,))
    sandbox.prepare()
    env = sandbox.child_env(dict(os.environ))
    argv = sandbox.wrap([str(Path(os.path.realpath(uv))), "pip", "install", "-v", "--python", str(python),
                         "--no-binary", ":all:", "six==1.16.0"])
    result = subprocess.run(argv, capture_output=True, text=True, cwd=project, env=env, timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-5000:]
    check = subprocess.run(sandbox.wrap([str(python), "-c", "import six; print(six.__version__)"]),
                           capture_output=True, text=True, cwd=project, env=env)
    assert check.stdout.strip() == "1.16.0", check.stderr


@windows
async def test_a_real_cell_runs_in_the_container(layout):
    """Through the runtime Cowork uses, not a bare interpreter: the venv, the boot script and the cell."""
    from anton.core.backends.local import LocalScratchpadRuntime

    sandbox, project, _, denied = layout
    pad = LocalScratchpadRuntime(
        "appcontainer", coding_provider="openai", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=project, seatbelt_sandbox=sandbox,
    )
    await pad.start()
    try:
        cell = await pad.execute(textwrap.dedent(f"""
            import csv, json, pathlib, tempfile
            report = {{}}
            rows = list(csv.reader(open({str(project / "data.csv")!r})))
            report["analyze project"] = sum(int(r[0]) for r in rows[1:])
            pathlib.Path({str(project / "out.txt")!r}).write_text("ok")
            with tempfile.TemporaryDirectory() as folder:
                (pathlib.Path(folder) / "t").write_text("ok")
            try:
                open({str(denied / ".master_key")!r}).read()
                report["read key"] = "allowed"
            except OSError:
                report["read key"] = "refused"
            print(json.dumps(report))
        """))
        if cell.error is not None and pad._proc is not None and pad._proc.stderr is not None:
            stderr = (await pad._proc.stderr.read()).decode("utf-8", errors="replace")
            pytest.fail(f"{cell.error}\n{stderr[-4000:]}")
        assert cell.error is None, cell.error
        assert json.loads(cell.stdout.strip().splitlines()[-1]) == {"analyze project": 4, "read key": "refused"}
        assert (project / "out.txt").read_text() == "ok"
        assert pad._verify_venv_python()
    finally:
        await pad.close()
