"""Execute the shipped installers' release sections without changing user state."""

import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TAG = "v9.8.7"
TAG_OBJECT = "f" * 40
COMMIT = "1" * 40
REPOSITORY = "https://github.com/mindsdb/anton.git"
CONTRACT = "fixture-dependency==1.2.3\n"
#: The Python the release checks install the dependency contract on, and the shell installer installs anton on.
RELEASE_PYTHON = "3.12"
INSTALLERS = [
    pytest.param("shell", marks=pytest.mark.skipif(os.name == "nt" or shutil.which("sh") is None, reason="requires POSIX sh")),
    pytest.param("powershell", marks=pytest.mark.skipif(shutil.which("pwsh") is None, reason="requires PowerShell")),
]


def release_sections(source):
    """Keep the real control flow; omit prerequisites, profile edits and app startup."""
    headings = list(re.finditer(r"^# ── \d+\. ([^\n]+)$", source, re.MULTILINE))
    sections = []
    for title in ("Resolve latest release tag", "Install anton via uv tool"):
        matches = [index for index, heading in enumerate(headings) if heading[1].startswith(title)]
        assert len(matches) == 1, f"Expected one installer section: {title}"
        index = matches[0]
        end = headings[index + 1].start() if index + 1 < len(headings) else len(source)
        sections.append(source[headings[index].end():end])
    return "\n".join(sections)


SHELL_COMMAND = r'''
import json
import os
from pathlib import Path
import sys

name, args = Path(sys.argv[0]).name, sys.argv[1:]
mask = os.umask(0)
os.umask(mask)
record = {"command": name, "args": args, "umask": mask}
if name == "uv":
    record["python_env"] = {
        key: os.environ.get(key) for key in ("UV_PYTHON_INSTALL_DIR", "UV_PYTHON_PREFERENCE", "UV_PYTHON_INSTALL_BIN")
    }
if name == "uv" and "--constraints" in args:
    contract = Path(args[args.index("--constraints") + 1])
    record.update(contract=contract.read_text(), contract_path=str(contract))
with open(os.environ["ANTON_TEST_LOG"], "a") as output:
    output.write(json.dumps(record) + "\n")
if name == "curl":
    url = next(value for value in args if value.startswith("https://"))
    if url == "https://api.github.com/repos/mindsdb/anton/releases/latest":
        print(json.dumps({"tag_name": os.environ["ANTON_TEST_TAG"]}))
    elif url.startswith("https://raw.githubusercontent.com/mindsdb/anton/"):
        if os.environ["ANTON_TEST_EXPORT"] == "missing":
            raise SystemExit(22)
        content = "" if os.environ["ANTON_TEST_EXPORT"] == "empty" else os.environ["ANTON_TEST_CONTRACT"]
        Path(args[args.index("-o") + 1]).write_text(content)
    else:
        raise SystemExit("Unexpected download: " + url)
elif name == "git":
    print(os.environ["ANTON_TEST_REFS"])
elif name != "uv":
    raise SystemExit("Unexpected command: " + name)
'''


POWERSHELL_COMMANDS = r'''
$ErrorActionPreference = "Stop"
function Write-TestRecord($record) {
    Add-Content -LiteralPath $env:ANTON_TEST_LOG -Value ($record | ConvertTo-Json -Compress) -Encoding utf8
}
function Confirm-Step { return $true }
function Invoke-RestMethod {
    param([string]$Uri)
    Write-TestRecord @{ command = "release"; args = @($Uri) }
    if ($Uri -ne "https://api.github.com/repos/mindsdb/anton/releases/latest") { throw "Unexpected release endpoint" }
    return [pscustomobject]@{ tag_name = $env:ANTON_TEST_TAG }
}
function git {
    Write-TestRecord @{ command = "git"; args = @($args) }
    $global:LASTEXITCODE = 0
    return $env:ANTON_TEST_REFS -split "`n"
}
function Invoke-WebRequest {
    param([Parameter(Position=0)][string]$Uri, [switch]$UseBasicParsing, [string]$OutFile)
    Write-TestRecord @{ command = "contract"; args = @($Uri, $OutFile) }
    if ($env:ANTON_TEST_EXPORT -eq "missing") { throw "HTTP 404: no release contract" }
    $content = if ($env:ANTON_TEST_EXPORT -eq "empty") { "" } else { $env:ANTON_TEST_CONTRACT }
    [System.IO.File]::WriteAllText($OutFile, $content)
}
function uv {
    $record = @{ command = "uv"; args = @($args) }
    $index = [Array]::IndexOf($args, "--constraints")
    if ($index -ge 0) {
        $record.contract_path = $args[$index + 1]
        $record.contract = [System.IO.File]::ReadAllText($record.contract_path)
    }
    Write-TestRecord $record
    $global:LASTEXITCODE = 0
}
'''


def run_installer(tmp_path, kind, *, refs, tag=TAG, export="present", before=None):
    # Spaces exercise quoting of both executable and temporary contract paths.
    fixture = tmp_path / "release fixture"
    fixture.mkdir()
    home = fixture / "home"
    home.mkdir()
    home.chmod(0o755)
    if before is not None:
        before(home)
    log = fixture / "calls.jsonl"
    environment = {
        **os.environ,
        "ANTON_TEST_LOG": str(log),
        "ANTON_TEST_TAG": tag,
        "ANTON_TEST_REFS": refs,
        "ANTON_TEST_EXPORT": export,
        "ANTON_TEST_CONTRACT": CONTRACT,
        "TMPDIR": str(fixture),
        "TMP": str(fixture),
        "TEMP": str(fixture),
    }
    if kind == "shell":
        commands = fixture / "bin"
        commands.mkdir()
        for name in ("curl", "git", "uv"):
            command = commands / name
            command.write_text(f"#!{sys.executable}\n" + SHELL_COMMAND)
            command.chmod(0o755)
        environment["PATH"] = str(commands) + os.pathsep + os.environ["PATH"]
        # The installer makes the folder anton's Python sits in, in uv's data folder in the home folder.
        environment["HOME"] = str(home)
        environment.pop("XDG_DATA_HOME", None)
        script = fixture / "install.sh"
        script.write_text("set -e\ninfo() { :; }\nwarn() { :; }\nerror() { echo \"$1\" >&2; }\nconfirm() { return 0; }\n" + release_sections((ROOT / "install.sh").read_text(encoding="utf-8")), encoding="utf-8")
        command = [shutil.which("sh"), str(script)]
    else:
        script = fixture / "install.ps1"
        script.write_text(POWERSHELL_COMMANDS + release_sections((ROOT / "install.ps1").read_text(encoding="utf-8")), encoding="utf-8")
        command = [shutil.which("pwsh"), "-NoProfile", "-NonInteractive", "-File", str(script)]
    result = subprocess.run(command, cwd=fixture, env=environment, capture_output=True, text=True, timeout=15)
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()] if log.exists() else []
    return result, calls


@pytest.mark.parametrize("kind", INSTALLERS)
@pytest.mark.parametrize("tag_kind", ["annotated", "annotated-reversed", "lightweight"])
def test_code_and_contract_use_the_same_peeled_release_commit(tmp_path, kind, tag_kind):
    refs = [f"{TAG_OBJECT}\trefs/tags/{TAG}", f"{COMMIT}\trefs/tags/{TAG}^{{}}"]
    if tag_kind == "annotated-reversed":
        refs.reverse()
    elif tag_kind == "lightweight":
        refs = [f"{COMMIT}\trefs/tags/{TAG}"]
    result, calls = run_installer(tmp_path, kind, refs="\n".join(refs))
    assert result.returncode == 0, result.stdout + result.stderr
    git = [call for call in calls if call["command"] == "git"]
    assert [call["args"] for call in git] == [["ls-remote", REPOSITORY, f"refs/tags/{TAG}", f"refs/tags/{TAG}^{{}}"]]
    installs = [call for call in calls if call["command"] == "uv"]
    assert len(installs) == 1
    install = installs[0]
    assert "contract_path" in install, "uv must receive the downloaded release contract"
    # The shell installer reads nothing from uv's shared cache, which the user's umask may have left open on
    # Linux; on Windows that cache sits in the profile.
    cache = ["--no-cache"] if kind == "shell" else []
    # The shell installer's interpreter is anton's own, of the version the release checks verify.
    python = ["--python", RELEASE_PYTHON] if kind == "shell" else []
    assert install["args"] == [
        "tool", "install", f"git+{REPOSITORY}@{COMMIT}", "--force", "--constraints", install["contract_path"],
        *cache, *python,
    ]
    assert install["contract"] == CONTRACT
    contract_url = f"https://raw.githubusercontent.com/mindsdb/anton/{COMMIT}/anton/release-requirements.txt"
    downloads = [call for call in calls if contract_url in call["args"]]
    assert len(downloads) == 1
    assert install["contract_path"] in downloads[0]["args"]
    assert calls.index(downloads[0]) < calls.index(install)
    assert not Path(install["contract_path"]).exists(), "The temporary contract must be cleaned up"


@pytest.mark.parametrize("kind", INSTALLERS)
@pytest.mark.parametrize("export", ["missing", "empty"])
def test_missing_or_empty_export_refuses_install(tmp_path, kind, export):
    result, calls = run_installer(tmp_path, kind, refs=f"{COMMIT}\trefs/tags/{TAG}", export=export)
    assert result.returncode != 0, "An unavailable release contract must stop installation"
    assert not any(call["command"] == "uv" for call in calls)


@pytest.mark.parametrize("kind", INSTALLERS)
@pytest.mark.parametrize("failure", ["missing-tag", "invalid-commit"])
def test_unresolved_release_never_falls_back_to_a_branch(tmp_path, kind, failure):
    result, calls = run_installer(
        tmp_path, kind,
        refs="invalid\trefs/tags/" + TAG if failure == "invalid-commit" else "",
        tag="" if failure == "missing-tag" else TAG,
    )
    assert result.returncode != 0, "An unresolved release must stop installation"
    assert not any(call["command"] == "uv" for call in calls)


@pytest.mark.skipif(os.name == "nt" or shutil.which("sh") is None, reason="requires POSIX sh")
def test_the_shell_installer_runs_uv_under_umask_077(tmp_path):
    """Under a shell's umask of 002, uv left anton's tool environment 0775 and its files 0664, for the group to change."""
    old = os.umask(0o002)
    try:
        result, calls = run_installer(tmp_path, "shell", refs=f"{COMMIT}\trefs/tags/{TAG}")
    finally:
        os.umask(old)

    assert result.returncode == 0, result.stdout + result.stderr
    (install,) = [call for call in calls if call["command"] == "uv"]
    assert install["umask"] == 0o077
    # Only the install runs under it: the rest of the script keeps the user's umask.
    (git,) = [call for call in calls if call["command"] == "git"]
    assert git["umask"] == 0o002


SHELL_ONLY = pytest.mark.skipif(os.name == "nt" or shutil.which("sh") is None, reason="requires POSIX sh")
#: What the shell installer hands uv for the folder anton's Python sits in.
PYTHON_SETTINGS = ("UV_PYTHON_PREFERENCE", "only-managed"), ("UV_PYTHON_INSTALL_BIN", "0")


def private_python(tmp_path):
    """The folder the shell installer keeps anton's Python in, in run_installer's home folder."""
    return tmp_path / "release fixture" / "home" / ".local" / "share" / "uv" / ".anton-python"


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


@SHELL_ONLY
def test_the_shell_installer_installs_onto_a_python_of_anton_s_own(tmp_path):
    """uv's shared interpreters keep the modes the user's umask gave them; anton's folder, and the folders above it, are closed to other accounts."""
    old = os.umask(0o002)
    try:
        result, calls = run_installer(tmp_path, "shell", refs=f"{COMMIT}\trefs/tags/{TAG}")
    finally:
        os.umask(old)

    assert result.returncode == 0, result.stdout + result.stderr
    (install,) = [call for call in calls if call["command"] == "uv"]
    folder = private_python(tmp_path)
    assert install["python_env"] == {"UV_PYTHON_INSTALL_DIR": str(folder), **dict(PYTHON_SETTINGS)}
    assert _mode(folder) == 0o700
    # Made under the umask of 002, then closed.
    for above in (folder.parent, folder.parent.parent, folder.parent.parent.parent):
        assert _mode(above) == 0o755, above


@SHELL_ONLY
def test_the_shell_installer_keeps_a_python_folder_it_can_vouch_for(tmp_path):
    """One anton made, 0700 and holding only the user's entries, such as uv's lock, which uv makes 0666 whatever the umask."""
    def before(home):
        folder = home / ".local" / "share" / "uv" / ".anton-python"
        old = os.umask(0o077)
        try:
            (folder / "cpython-3.12.99-test-none").mkdir(parents=True)
            (folder / "cpython-3.12.99-test-none" / "kept").write_text("x")
            (folder / ".lock").write_text("")
        finally:
            os.umask(old)
        (folder / ".lock").chmod(0o666)

    result, _ = run_installer(tmp_path, "shell", refs=f"{COMMIT}\trefs/tags/{TAG}", before=before)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (private_python(tmp_path) / "cpython-3.12.99-test-none" / "kept").read_text() == "x"


@SHELL_ONLY
@pytest.mark.parametrize("held_by", ["a-link", "a-file", "an-open-folder", "a-second-name-others-could-write", "a-previously-refused-folder"])
def test_the_shell_installer_makes_a_python_folder_it_cannot_vouch_for_again(tmp_path, held_by):
    """anton refuses such a folder and says to run the installer again, so the installer has to start it afresh."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "theirs").write_text("x")

    def before(home):
        folder = home / ".local" / "share" / "uv" / ".anton-python"
        folder.parent.mkdir(parents=True)
        if held_by == "a-link":
            folder.symlink_to(elsewhere)
        elif held_by == "a-file":
            folder.write_text("x")
        elif held_by == "an-open-folder":
            folder.mkdir()
            folder.chmod(0o755)
            (folder / "planted").write_text("x")
        elif held_by == "a-previously-refused-folder":
            folder.mkdir(mode=0o700)
            (folder / ".anton-reinstall-required").touch(mode=0o600)
            (folder / "old-runtime").write_text("fixture")
        else:
            folder.mkdir(mode=0o700)
            (elsewhere / "theirs").chmod(0o664)
            os.link(elsewhere / "theirs", folder / "linked")

    result, calls = run_installer(tmp_path, "shell", refs=f"{COMMIT}\trefs/tags/{TAG}", before=before)

    assert result.returncode == 0, result.stdout + result.stderr
    folder = private_python(tmp_path)
    assert folder.is_dir() and not folder.is_symlink()
    assert list(folder.iterdir()) == []
    assert _mode(folder) == 0o700
    # What a link at the name led to, or what the second name named, is left as it was.
    assert (elsewhere / "theirs").read_text() == "x"
    assert any(call["command"] == "uv" for call in calls)


@SHELL_ONLY
def test_the_shell_installer_quarantines_the_refused_tree_without_changing_its_contents(tmp_path):
    """Even read-only contents are preserved in a private sibling directory."""
    folder = private_python(tmp_path)
    locked = folder / "locked"

    def before(home):
        locked.mkdir(parents=True)
        (locked / "inside").write_text("x")
        locked.chmod(0o500)
        folder.chmod(0o755)

    try:
        result, calls = run_installer(tmp_path, "shell", refs=f"{COMMIT}\trefs/tags/{TAG}", before=before)
        assert result.returncode == 0, result.stderr
        (quarantine,) = folder.parent.glob(".anton-python-repair.*")
        saved = quarantine / "python" / "locked"
        assert (saved / "inside").read_text() == "x"
        assert _mode(saved) == 0o500 and _mode(quarantine) == 0o700
        assert list(folder.iterdir()) == []
        assert any(call["command"] == "uv" for call in calls)
    finally:
        for saved in folder.parent.glob(".anton-python-repair.*/python/locked"):
            saved.chmod(0o700)
        if locked.exists():
            locked.chmod(0o700)


def test_the_shell_installer_s_python_is_the_one_the_release_checks_verify():
    """The release checks install the contract with binary wheels on one Python version; a fresh install gets the same one."""
    workflow = (ROOT / ".github" / "workflows" / "publish-staging.yml").read_text(encoding="utf-8")
    (checked,) = re.findall(r"uv venv --python (\S+) /tmp/anton-release", workflow)
    (installed,) = re.findall(r"^ANTON_PYTHON_VERSION=(\S+)$", (ROOT / "install.sh").read_text(encoding="utf-8"), re.MULTILINE)
    assert checked == installed == RELEASE_PYTHON



@SHELL_ONLY
def test_linux_installer_mount_check_retains_attached_data(tmp_path):
    # Exercise the shipped Linux parser on an authored mount table, even on macOS.
    tree = tmp_path / "private Python"
    tree.mkdir()
    table = tmp_path / "fixture-mounts"
    source = (ROOT / "install.sh").read_text(encoding="utf-8")
    check = source[source.index("python_tree_on_one_mount() {"):source.index("# Whether the installer can vouch")]
    check = check.replace("/proc/self/mountinfo", '"$MOUNT_TABLE"')
    script = 'uname() { echo Linux; }\n' + check + '\npython_tree_on_one_mount\n'
    env = {**os.environ, "ANTON_PYTHON": str(tree), "MOUNT_TABLE": str(table)}
    table.write_text("11 1 0:1 / / rw - local fixture rw\n")
    assert subprocess.run(["sh", "-c", script], env=env, check=False).returncode == 0
    encoded = str(tree.resolve()).replace(" ", r"\040")
    table.write_text(f"12 11 0:1 / {encoded}/saved-data rw - local fixture rw\n")
    assert subprocess.run(["sh", "-c", script], env=env, check=False).returncode == 1
