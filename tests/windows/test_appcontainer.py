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
from anton.core.backends.seatbelt import (
    OTHER_PROJECT_NOTE,
    PRIVATE_NOTE,
    PROJECT_OR_PRIVATE_NOTE,
    UNGRANTED_NOTE,
    _quoted,
    SeatbeltSandbox,
    SeatbeltUnavailable,
    seatbelt_of,
)


def _shown(path) -> str:
    """How a note names a path; pinned by the hard-coded cases in test_seatbelt.py."""
    return _quoted(path)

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
    assert env["TMPDIR"] == env["TEMP"] == env["TMP"] == str(sandbox.private_dir / "tmp")
    assert env["PIP_CACHE_DIR"] == str(sandbox.private_dir / "pip-cache")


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


def test_wrap_writes_nothing_into_the_program_s_venv(layout, monkeypatch):
    """A venv agent code can write may hold a planted link: the server never writes there."""
    sandbox, project, _, _ = layout
    monkeypatch.setattr(appcontainer.sys, "platform", "win32")
    monkeypatch.setattr(appcontainer, "_grant", lambda path, rights, name: None)
    monkeypatch.setattr(appcontainer, "_grant_one", lambda path, ace, name: None)
    venv = project / ".venv"
    site = venv / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = C:\\Python312\n")
    sandbox.wrap([str(venv / "Scripts" / "python.exe"), "-c", "pass"])
    assert list(site.iterdir()) == []


def test_the_startup_hook_lives_where_the_container_cannot_write(layout):
    sandbox, _, private, _ = layout
    assert sandbox.startup_dir == private / appcontainer.STARTUP_DIR
    assert not any(appcontainer._inside(sandbox.startup_dir, grant) for grant in sandbox._writable)
    assert sandbox.child_env({})["PYTHONPATH"] == str(sandbox.startup_dir)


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


def test_each_project_has_a_container_of_its_own(tmp_path):
    """A container's grants stay on its SID, so a shared one would let projects reach each other."""
    def sandbox(account, project):
        (tmp_path / account / project).mkdir(parents=True, exist_ok=True)
        return AppContainerSandbox(project_dir=tmp_path / account / project, private_dir=tmp_path / account / "private",
                                   denied_roots=(tmp_path / "elsewhere",))

    first, other_project, other_account = sandbox("a", "p"), sandbox("a", "q"), sandbox("b", "p")
    names = {s.container_name for s in (first, other_project, other_account)}
    privates = {s.private_dir for s in (first, other_project, other_account)}
    assert len(names) == len(privates) == 3
    assert other_project.private_dir.parent == first.private_dir.parent == tmp_path / "a" / "private" / "projects"
    assert sandbox("a", "p").container_name == first.container_name
    # Built again from its own fields, it is the same sandbox.
    again = AppContainerSandbox(project_dir=first.project_dir, private_dir=first.private_dir,
                                denied_roots=first.denied_roots)
    assert (again.private_dir, again.container_name) == (first.private_dir, first.container_name)
    assert first.container_name.startswith(appcontainer.CONTAINER_NAME) and len(first.container_name) <= 64


def test_a_host_tool_reads_only_what_the_container_can(layout, tmp_path):
    sandbox, project, _, denied = layout
    pictures = tmp_path / "Pictures"
    pictures.mkdir()
    (pictures / "me.png").write_bytes(b"png")
    assert sandbox.allows_read(project / "data.csv")
    assert not sandbox.allows_read(pictures / "me.png")
    assert not sandbox.allows_read(denied / ".master_key")


@pytest.fixture
def desktop_layout(tmp_path):
    """Folders as cowork-server's build_seatbelt_sandbox lays them out on Windows."""
    home = tmp_path / "cowork-home"
    project, sibling = home / "projects" / "a", home / "projects" / "b"
    documents = tmp_path / "Documents"
    for folder in (project, sibling, documents):
        folder.mkdir(parents=True)
    (sibling / "contacts.csv").write_text("name\nx\n")
    (documents / "notes.txt").write_text("mine")
    sandbox = AppContainerSandbox(
        project_dir=project, private_dir=home / "desktop-sandbox", denied_roots=(home,),
    )
    return sandbox, project, sibling, documents


def _refused(path) -> str:
    return f"PermissionError: [WinError 5] Access is denied: {str(path)!r}"


def test_a_file_in_another_project_gets_the_same_note_as_on_a_mac(desktop_layout):
    sandbox, _, sibling, _ = desktop_layout
    target = sibling / "contacts.csv"
    assert sandbox.refusal_note(_refused(target)) == OTHER_PROJECT_NOTE.format(path=_shown(str(target)))


def test_a_file_outside_the_grants_gets_the_note_for_a_read_or_a_save(desktop_layout):
    """The container reads only its grants, and the error can't say which was tried."""
    sandbox, project, _, documents = desktop_layout
    target = documents / "notes.txt"
    expected = UNGRANTED_NOTE.format(path=_shown(str(target)), project=_shown(project))
    assert sandbox.refusal_note(_refused(target)) == expected
    assert "attach" in expected and "save a file, save it in the project" in expected
    # A save that doesn't exist yet is told the same way.
    saved = documents / "out.csv"
    assert sandbox.refusal_note(_refused(saved)) == UNGRANTED_NOTE.format(path=_shown(str(saved)), project=_shown(project))


def test_cowork_s_private_data_is_never_offered_for_attaching(desktop_layout):
    sandbox, _, _, _ = desktop_layout
    home = sandbox.denied_roots[0]
    for private in (home / ".master_key", sandbox.private_dir.parent / "other" / "x", home / "desktop-sandbox" / "y"):
        note = sandbox.refusal_note(_refused(private))
        assert note == PRIVATE_NOTE.format(path=_shown(str(private)))
        assert "attach the file" not in note and "to this chat" not in note


def _errno13(path) -> str:
    """What a real ``open()`` in the container raises for a file outside its grants."""
    return f"PermissionError: [Errno 13] Permission denied: {str(path)!r}"


def test_the_error_a_real_open_raises_gets_the_note_for_a_read_or_a_save(desktop_layout):
    sandbox, project, _, documents = desktop_layout
    for target in (documents / "notes.txt", documents / "out.csv"):
        note = sandbox.refusal_note(_errno13(target))
        assert note == UNGRANTED_NOTE.format(path=_shown(str(target)), project=_shown(project))


def test_an_adopted_project_offers_the_move_never_attaching_and_no_working_folder(tmp_path):
    project, home = tmp_path / "Work" / "p", tmp_path / "home"
    for folder in (project, home / "projects" / "q", home / ".anton"):
        folder.mkdir(parents=True)
    sandbox = AppContainerSandbox(project_dir=project, private_dir=home / "desktop-sandbox", denied_roots=(home,))
    for target in (home / "projects" / "q" / "a.csv", home / ".anton" / ".env"):
        note = sandbox.refusal_note(_errno13(target))
        assert note == PROJECT_OR_PRIVATE_NOTE.format(path=_shown(str(target)))
        assert "working folder" not in note
        assert "attach" not in note.replace("don't ask the person to attach it", "")


@pytest.mark.parametrize("name", [".anton", ".ANTON"])
def test_another_adopted_project_s_memory_is_private_never_offered_for_attaching(tmp_path, name):
    """A folder the container can't read is ungranted, unless it holds a project's ``.anton``, its keys included."""
    project, other, home = tmp_path / "Work" / "p", tmp_path / "Work" / "q", tmp_path / "home"
    for folder in (project, other / name, home):
        folder.mkdir(parents=True)
    sandbox = AppContainerSandbox(project_dir=project, private_dir=home / "desktop-sandbox", denied_roots=(home,))
    for target in (other / name / ".env", other / name / "memory" / "notes.md"):
        note = sandbox.refusal_note(_errno13(target))
        assert note == PRIVATE_NOTE.format(path=_shown(str(target)))
        assert "attach the file" not in note and "to this chat" not in note


def test_a_link_into_another_project_s_memory_is_private_too(tmp_path):
    """The check reads the path the link leads to, not the name the cell opened."""
    project, other, home = tmp_path / "Work" / "p", tmp_path / "Work" / "q" / ".anton", tmp_path / "home"
    for folder in (project, other, home, tmp_path / "Documents"):
        folder.mkdir(parents=True)
    link = tmp_path / "Documents" / "innocent"
    link.symlink_to(other, target_is_directory=True)
    sandbox = AppContainerSandbox(project_dir=project, private_dir=home / "desktop-sandbox", denied_roots=(home,))
    target = link / ".env"
    assert sandbox.refusal_note(_errno13(target)) == PRIVATE_NOTE.format(path=_shown(str(target)))


def test_a_skills_folder_outside_the_grants_is_still_offered_for_attaching(desktop_layout):
    sandbox, project, _, documents = desktop_layout
    target = documents / "skills" / "report.md"
    assert sandbox.refusal_note(_errno13(target)) == UNGRANTED_NOTE.format(path=_shown(str(target)), project=_shown(project))


def test_a_file_in_the_project_or_its_private_folder_gets_no_note(desktop_layout):
    sandbox, project, _, _ = desktop_layout
    assert sandbox.refusal_note(_refused(project / "data.csv")) is None
    assert sandbox.refusal_note(_refused(sandbox.private_dir / "tmp" / "x")) is None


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
def test_a_second_project_cannot_reach_the_first(tmp_path):
    """Project A's grants stay on its container; project B's cell must not hold them."""
    private, denied = tmp_path / "private", tmp_path / "cowork-home"
    first, second, attached = tmp_path / "first", tmp_path / "second", tmp_path / "attached"
    for folder in (private, denied, first, second, attached):
        folder.mkdir()
    (first / "notes.txt").write_text("first project")
    (attached / "invoice.pdf").write_text("attachment")
    sandbox_a = AppContainerSandbox(project_dir=first, private_dir=private, denied_roots=(denied,),
                                    attachment_dirs=(attached,))
    sandbox_b = AppContainerSandbox(project_dir=second, private_dir=private, denied_roots=(denied,))
    assert run_cell(sandbox_a, "print(open('notes.txt').read())").stdout.strip() == "first project"
    result = run_cell(sandbox_b, f"""
        def attempt(step):
            try:
                step()
                return "allowed"
            except PermissionError:
                return "refused"
        print(attempt(lambda: open({str(first / "notes.txt")!r}).read()),
              attempt(lambda: open({str(first / "planted.txt")!r}, "w").write("x")),
              attempt(lambda: open({str(attached / "invoice.pdf")!r}).read()),
              attempt(lambda: open({str(sandbox_a.private_dir / "tmp" / "x")!r}, "w").write("x")),
              attempt(lambda: open({str(sandbox_b.startup_dir / "sitecustomize.py")!r}, "a").write("x")))
    """)
    assert result.stdout.split() == ["refused"] * 5, result.stdout + result.stderr
    assert not (first / "planted.txt").exists()


@windows
def test_a_link_planted_in_the_venv_leads_nowhere_new(layout, tmp_path):
    """The hook installs itself from inside the container, so a junction there writes only where a cell could."""
    sandbox, project, _, _ = layout
    venv = project / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    site = venv / "Lib" / "site-packages"
    import shutil

    shutil.rmtree(site)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(site), str(outside)], check=True, capture_output=True)
    sandbox.prepare()
    import os

    result = subprocess.run(sandbox.wrap([str(venv / "Scripts" / "python.exe"), "-c", "print('ran')"]),
                            capture_output=True, text=True, cwd=project, env=sandbox.child_env(dict(os.environ)))
    assert result.stdout.strip() == "ran", result.stderr
    assert list(outside.iterdir()) == []


@windows
def test_stdin_stdout_and_the_exit_code_pass_through(layout):
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import sys
        sys.stdout.write(sys.stdin.read().upper())
        sys.stderr.write("to stderr")
        sys.exit(7)
    """, stdin="hello")
    # Python 3.13 warns at startup, before any hook runs, that it can't resolve
    # its own path: the container may not ask the mount manager.
    stderr = "".join(line for line in result.stderr.splitlines(keepends=True)
                     if not line.startswith("Failed to find real location of "))
    assert (result.returncode, result.stdout, stderr) == (7, "HELLO", "to stderr")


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
    # The file exists before the cell finishes writing it.
    while not (pid_file.exists() and pid_file.read_text().strip()) and time.time() < deadline:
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


# Exact SITECUSTOMIZE from staging 17bc29892b6afb3db2a520a3d9ec5ff14f0c2b77,
# before #947. Keep the full mkdir, null-device and subprocess compatibility shims.
OLDER_VENV_HOOK = (Path(__file__).parent / "fixtures" / "appcontainer_hook_v1.py").read_text(encoding="utf-8")


@windows
def test_a_cell_can_import_ctypes(layout):
    """On Python 3.13 ctypes imports sysconfig, which resolves the interpreter's path while ctypes loads."""
    sandbox, *_ = layout
    result = run_cell(sandbox, """
        import ctypes, sysconfig, os, sys
        assert os.path.samefile(os.path.realpath(sys.executable, strict=True), sys.executable)
        assert os.path.samefile(os.path.realpath("data.csv", strict=True), "data.csv")
        try:
            os.path.realpath("missing.csv", strict=True)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("strict realpath accepted a missing file")
        print("ok")
    """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "ok", result.stderr


@windows
def test_a_venv_holding_an_older_hook_still_runs_cells_and_gets_the_current_one(layout):
    sandbox, project, _, _ = layout
    venv = project / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    site = venv / "Lib" / "site-packages"
    (site / f"{appcontainer.VENV_HOOK}.py").write_text(OLDER_VENV_HOOK, encoding="utf-8")
    (site / f"{appcontainer.VENV_HOOK}.pth").write_text(f"import {appcontainer.VENV_HOOK}\n", encoding="utf-8")
    sandbox.prepare()
    code = textwrap.dedent("""
        import ctypes, os, sys, tempfile, pathlib, subprocess
        assert os._anton_container == 2
        assert os.path.samefile(os.path.realpath(sys.executable, strict=True), sys.executable)
        assert os.path.samefile(os.path.realpath("data.csv", strict=True), "data.csv")
        try:
            os.path.realpath("missing.csv", strict=True)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("strict realpath accepted a missing file")
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "works.txt"
            path.write_text("inherited ACL")
            assert path.read_text() == "inherited ACL"
        with open(os.devnull, "w") as sink:
            sink.write("discarded")
        with open(os.devnull) as source:
            assert source.read() == ""
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            assert os.read(fd, 1) == b""
        finally:
            os.close(fd)
        child = subprocess.run(
            [sys.executable, "-c", "import sys; assert sys.stdin.read() == ''; print('discarded'); print('discarded', file=sys.stderr)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=30,
        )
        assert child.returncode == 0, child.returncode
        print("ok")
    """)
    env = sandbox.child_env({k: v for k, v in os.environ.items() if k.upper() in AGENT_BASICS})
    for _ in range(2):
        result = subprocess.run(sandbox.wrap([str(venv / "Scripts" / "python.exe"), "-c", code]),
                                capture_output=True, text=True, cwd=project, env=env, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == "ok", result.stderr
        assert (site / f"{appcontainer.VENV_HOOK}.py").read_text(encoding="utf-8") == appcontainer.SITECUSTOMIZE


@pytest.mark.parametrize("older", [False, True], ids=["fresh", "migrating"])
@pytest.mark.parametrize("failure_at", ["ctypes", "persistence"])
def test_a_failed_hook_rolls_back_and_can_retry(monkeypatch, older, failure_at):
    """Failed imports and late exceptions restore every patch and preserve the prior version."""
    import builtins
    import io
    import ntpath
    import types

    native_final = lambda path: path
    nt = types.SimpleNamespace(_getfinalpathname=native_final)
    mkdir_calls = []
    real_open = os.open

    def denied_null(path, *args, **kwargs):
        if path == os.devnull:
            raise PermissionError("AppContainer cannot open the null device")
        return real_open(path, *args, **kwargs)

    # Record absence too: deleting an already absent attribute would not make
    # monkeypatch clean up the version marker installed by a successful retry.
    missing = object()
    host_marker = getattr(os, "_anton_container", missing)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(sys, "prefix", sys.base_prefix)
        patch.setenv(appcontainer.VOLUMES_ENV, "C:=test-device")
        patch.setattr(os, "_anton_container", None, raising=False)
        patch.delattr(os, "_anton_container")
        patch.setattr(os, "mkdir", lambda path, mode, **kwargs: mkdir_calls.append(mode))
        patch.setattr(os, "open", denied_null)
        patch.setattr(builtins, "open", builtins.open)
        patch.setattr(io, "open", io.open)
        patch.setattr(subprocess.Popen, "_get_handles", lambda *args: None, raising=False)
        patch.setitem(sys.modules, "nt", nt)
        patch.setattr(ntpath, "_getfinalpathname", native_final, raising=False)
        if older:
            module = types.ModuleType(appcontainer.VENV_HOOK)
            patch.setitem(sys.modules, appcontainer.VENV_HOOK, module)
            exec(compile(OLDER_VENV_HOOK, "old-hook", "exec"), module.__dict__)
            assert os._anton_container is True
        else:
            patch.delitem(sys.modules, appcontainer.VENV_HOOK, raising=False)

        def state():
            return (os.mkdir, os.open, builtins.open, io.open, subprocess.Popen._get_handles,
                    nt._getfinalpathname, ntpath._getfinalpathname)

        previous = state()
        marker = getattr(os, "_anton_container", None)
        real_import = builtins.__import__

        def failing_import(name, *args, **kwargs):
            if name == "ctypes":
                # Initialization has already patched compatibility functions and
                # restored the native final-path function when the import fails.
                assert nt._getfinalpathname is native_final
                raise ImportError("injected ctypes failure")
            return real_import(name, *args, **kwargs)

        def failing_open(path, *args, **kwargs):
            if path == "current-hook.py":
                assert nt._getfinalpathname is not native_final
                raise RuntimeError("injected persistence failure")
            return previous[2](path, *args, **kwargs)

        namespace = {"__file__": "current-hook.py"}
        code = compile(appcontainer.SITECUSTOMIZE, "current-hook", "exec")
        with patch.context() as failure:
            if failure_at == "ctypes":
                failure.setattr(builtins, "__import__", failing_import)
                error = ImportError
            else:
                failure.setattr(sys, "prefix", "test-venv")
                failure.setattr(builtins, "open", failing_open)
                error = RuntimeError
            with pytest.raises(error, match="injected .* failure"):
                exec(code, namespace)
        assert getattr(os, "_anton_container", None) is marker
        assert state() == previous

        exec(code, namespace)
        assert os._anton_container == 2
        os.mkdir("unused", 0o700)
        assert mkdir_calls == [0o777]
        with open(os.devnull) as source:
            assert source.read() == ""
        completed = state()
        if older:
            assert completed[:5] == previous[:5]
        exec(code, namespace)
        assert state() == completed
    assert getattr(os, "_anton_container", missing) is host_marker


@windows
def test_a_real_refused_save_in_the_container_gets_the_note_for_a_read_or_a_save(desktop_layout):
    """A save outside the grants, raised by the container itself, is told to save in the project."""
    sandbox, project, _, documents = desktop_layout
    target = documents / "out.csv"
    result = run_cell(sandbox, f"""
        try:
            open({str(target)!r}, "w").write("x")
        except OSError as error:
            print("caught:", error)
    """)
    assert "caught:" in result.stdout, result.stdout + result.stderr
    assert not target.exists()
    expected = UNGRANTED_NOTE.format(path=_shown(str(target)), project=_shown(project))
    assert sandbox.refusal_note(result.stdout) == expected, result.stdout


@windows
def test_a_real_refusal_in_the_container_gets_the_note(desktop_layout):
    """The real Windows error text, printed by a cell that caught it, yields the note."""
    sandbox, _, sibling, _ = desktop_layout
    target = sibling / "contacts.csv"
    result = run_cell(sandbox, f"""
        try:
            open({str(target)!r}).read()
        except OSError as error:
            print("caught:", error)
    """)
    assert "caught:" in result.stdout, result.stdout + result.stderr
    assert sandbox.refusal_note(result.stdout) == OTHER_PROJECT_NOTE.format(path=_shown(str(target))), result.stdout
