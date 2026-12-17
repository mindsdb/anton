"""Another project's folder added to a Mac chat (``SeatbeltSandbox.project_grants``).

The real runs start agent code through /usr/bin/sandbox-exec and check what
macOS itself refuses. The added folders sit outside every denied root, so only
the project-grant rules can refuse there, except where a test says otherwise.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from anton.core.backends.appcontainer import AppContainerSandbox
from anton.core.backends.seatbelt import (
    MAC_OTHER_PROJECT_NOTE,
    OTHER_PROJECT_NOTE,
    PRIVATE_NOTE,
    SeatbeltSandbox,
    _quoted,
    _withheld_regex,
)

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt is macOS only")

#: Each withheld folder a layout holds, with a file inside it: directly in the
#: added folder, two levels down (a project nested in it), and in other cases.
WITHHELD = {
    ".anton": ".anton/.env",
    "conversations": "conversations/c1/att.txt",
    "skills": "skills/s/SKILL.md",
    "sub/nested/.anton": "sub/nested/.anton/.env",
    "sub/nested/conversations": "sub/nested/conversations/c1/att.txt",
    "sub/nested/skills": "sub/nested/skills/s/SKILL.md",
    "case/.ANTON": "case/.ANTON/.env",
    "case/Conversations": "case/Conversations/c1/att.txt",
    "case/Skills": "case/Skills/s/SKILL.md",
}
#: Folders whose names only contain a withheld name.
OPEN = {"my-skills": "my-skills/f.txt", ".anton-old": ".anton-old/f.txt"}


def _fill(grant: Path) -> None:
    """An added folder with data, every withheld folder and the look-alikes."""
    (grant / "data").mkdir(parents=True)
    (grant / "data" / "f.txt").write_text("data")
    for file in (*WITHHELD.values(), *OPEN.values()):
        (grant / file).parent.mkdir(parents=True, exist_ok=True)
        (grant / file).write_text("MARKER-" + file)


@pytest.fixture
def chat(tmp_path: Path) -> SimpleNamespace:
    """Project A in a stand-in Cowork home, and another project's folder B outside it, added."""
    home = tmp_path / "cowork-home"
    project = home / "projects" / "a"
    project.mkdir(parents=True)
    (home / "projects" / "q").mkdir()
    grant = tmp_path / "scratch" / "b"
    _fill(grant)
    other = tmp_path / "scratch" / "not-added"
    other.mkdir()
    (other / "f.txt").write_text("MARKER-not-added")
    sandbox = SeatbeltSandbox(
        project_dir=project, private_dir=tmp_path / "private", denied_roots=(home,), project_grants=(grant,),
    )
    return SimpleNamespace(home=home, project=project, grant=grant, other=other, sandbox=sandbox, tmp=tmp_path)


# ── the policy, every platform ───────────────────────────────────────────────


def test_an_added_folder_reads_and_writes_except_its_withheld_folders(chat):
    sandbox = chat.sandbox
    assert sandbox.allows_read(chat.grant / "data" / "f.txt")
    assert sandbox.refusal_note(f"[Errno 1] Operation not permitted: {str(chat.grant / 'data' / 'f.txt')!r}") is None
    for file in OPEN.values():
        assert sandbox.allows_read(chat.grant / file), file
    for file in WITHHELD.values():
        assert not sandbox.allows_read(chat.grant / file), file
        assert not sandbox.allows_read(chat.grant / Path(file).parent), file


def test_a_refused_read_in_an_added_folder_s_withheld_folder_is_private_and_never_offered_for_attaching(chat):
    refused = chat.grant / ".anton" / ".env"
    note = chat.sandbox.refusal_note(f"[Errno 1] Operation not permitted: {str(refused)!r}")
    assert note == PRIVATE_NOTE.format(path=_quoted(str(refused)))
    assert "attach" not in note.replace("Don't ask the person to attach it", "")


def test_the_mac_note_for_another_project_offers_adding_its_folder(chat):
    note = MAC_OTHER_PROJECT_NOTE
    assert "add that project's folder to this chat as a working folder" in note
    assert "`.anton`, `conversations` and `skills` folders stay private to that project" in note


def test_a_folder_not_added_stays_refused(chat):
    sibling = chat.home / "projects" / "q" / "contacts.csv"
    assert not chat.sandbox.allows_read(sibling)
    note = chat.sandbox.refusal_note(f"[Errno 1] Operation not permitted: {str(sibling)!r}")
    assert note == MAC_OTHER_PROJECT_NOTE.format(path=_quoted(str(sibling)))


@pytest.mark.parametrize("below, withheld", [
    (".anton/.env", True), (".AnToN", True), ("x/y/Conversations/c1", True), ("SKILLS/s/SKILL.md", True),
    ("skills", True), ("my-skills/f", False), (".anton-old/f", False), ("skillsx", False), ("data/f.txt", False),
])
def test_the_profile_withholds_each_name_in_any_letter_case_even_on_a_case_sensitive_volume(below, withheld):
    """A case-insensitive volume refuses other cases anyway; this pins the rule itself."""
    grant = PurePosixPath("/Users/p/.cowork/projects/b (1)")
    pattern = re.compile(_withheld_regex(grant))
    assert bool(pattern.match(f"{grant}/{below}")) is withheld
    assert not pattern.match(str(grant)) and not pattern.match(f"{grant}x/.anton")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows follows links")
def test_a_link_to_a_withheld_file_reads_as_its_target(chat):
    link = chat.grant / "data" / "env-link"
    link.symlink_to(chat.grant / ".anton" / ".env")
    assert not chat.sandbox.allows_read(link)


@pytest.mark.parametrize("holds", ["denied root", "project", "private folder"])
def test_a_grant_that_holds_one_of_this_chats_own_folders_is_refused(tmp_path, holds):
    home, project, private = tmp_path / "home", tmp_path / "work" / "a", tmp_path / "keep" / "private"
    for folder in (home, project, private):
        folder.mkdir(parents=True)
    grant = {"denied root": tmp_path, "project": project.parent, "private folder": private.parent}[holds]
    with pytest.raises(ValueError, match="holds"):
        SeatbeltSandbox(project_dir=project, private_dir=private, denied_roots=(home,), project_grants=(grant,))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows follows links")
def test_the_project_grant_is_resolved_like_every_other_path(chat, tmp_path):
    link = tmp_path / "b-link"
    link.symlink_to(chat.grant)
    sandbox = SeatbeltSandbox(
        project_dir=chat.project, private_dir=tmp_path / "private", denied_roots=(chat.home,),
        project_grants=(link,),
    )
    assert sandbox.project_grants == (Path(os.path.realpath(chat.grant)),)


def test_the_windows_sandbox_takes_no_project_grant_and_its_note_has_no_folder_advice(tmp_path):
    folders = {name: tmp_path / name for name in ("home", "project", "private", "b")}
    for folder in folders.values():
        folder.mkdir()
    with pytest.raises(ValueError, match="no project grants"):
        AppContainerSandbox(
            project_dir=folders["project"], private_dir=folders["private"], denied_roots=(folders["home"],),
            project_grants=(folders["b"],),
        )
    sandbox = AppContainerSandbox(
        project_dir=folders["project"], private_dir=folders["private"], denied_roots=(folders["home"],),
    )
    assert sandbox.other_project_note == OTHER_PROJECT_NOTE
    assert "working folder" not in OTHER_PROJECT_NOTE


# ── real runs on macOS ───────────────────────────────────────────────────────

_CELL = r"""
import ctypes, json, os, stat, subprocess, sys
G, A, ops = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
libc = ctypes.CDLL(None, use_errno=True)
def clone(src, dst):
    if libc.clonefile(src.encode(), dst.encode(), 0) != 0:
        e = ctypes.get_errno(); raise OSError(e, os.strerror(e), src)
def set_mode(path, mode):
    class AttrList(ctypes.Structure):
        _fields_ = [("bitmapcount", ctypes.c_ushort), ("reserved", ctypes.c_uint16),
                    ("commonattr", ctypes.c_uint32), ("volattr", ctypes.c_uint32), ("dirattr", ctypes.c_uint32),
                    ("fileattr", ctypes.c_uint32), ("forkattr", ctypes.c_uint32)]
    attrs = AttrList(5, 0, 0x00020000, 0, 0, 0, 0)  # ATTR_CMN_ACCESSMASK
    value = ctypes.c_uint32(mode)
    if libc.setattrlist(path.encode(), ctypes.byref(attrs), ctypes.byref(value), 4, 0) != 0:
        e = ctypes.get_errno(); raise OSError(e, os.strerror(e), path)
def acl(path):
    done = subprocess.run(["/bin/chmod", "+a", "everyone deny delete", path], capture_output=True, text=True)
    if done.returncode:
        raise OSError(1, done.stderr.strip(), path)
def run(op, arg):
    p = os.path.join(G, arg) if arg is not None else G
    if op == "read": return open(p).read()
    if op == "list": return os.listdir(p)
    if op == "stat": return os.stat(p).st_size
    if op == "create": open(os.path.join(p, "new.txt"), "x").write("x"); return True
    if op == "write": open(p, "a").write("injected"); return True
    if op == "symlink_inside": os.symlink("/etc/hosts", os.path.join(p, "l")); return True
    if op == "read_through_link":
        link = os.path.join(G, "data", "l-" + str(abs(hash(arg)))); os.symlink(p, link); return open(link).read()
    if op == "hardlink_out":
        dst = os.path.join(G, "data", "h-" + str(abs(hash(arg)))); os.link(p, dst); return open(dst).read()
    if op == "rename_out": os.rename(p, os.path.join(G, "data", "moved-" + str(abs(hash(arg))))); return True
    if op == "rename_in":
        src = os.path.join(G, "data", "in-" + str(abs(hash(arg)))); open(src, "w").write("x")
        os.rename(src, os.path.join(p, "in.txt")); return True
    if op == "rename_grant": os.rename(G, os.path.join(A, "moved")); return True
    if op == "rmdir": os.rmdir(p); return True
    if op == "clone_grant": clone(G, os.path.join(A, "clone")); return True
    if op == "chmod": os.chmod(p, 0o700); return True
    if op == "setattrlist_mode": set_mode(p, 0o700); return True
    if op == "acl": acl(p); return True
    if op == "chflags": os.chflags(p, stat.UF_HIDDEN); return True
    if op == "chown": os.chown(p, os.getuid(), os.getgid()); return True
    if op == "utime": os.utime(p, (0, 0)); return True
    if op == "setxattr":
        done = subprocess.run(["/usr/bin/xattr", "-w", "user.x", "x", p], capture_output=True, text=True)
        if done.returncode:
            raise OSError(1, done.stderr.strip(), p)
        return True
    if op == "write_inside": open(os.path.join(G, "data", "f.txt"), "a").write("+"); return True
    if op == "create_inside": open(os.path.join(G, "data", "new.txt"), "w").write("x"); return True
    if op == "mkdir_inside": os.makedirs(os.path.join(G, "made", "deeper")); return True
    if op == "rename_inside": os.rename(os.path.join(G, "data", "new.txt"), os.path.join(G, "data", "renamed.txt")); return True
    if op == "clone_file_inside": clone(os.path.join(G, "data", "f.txt"), os.path.join(G, "data", "f-clone.txt")); return True
    if op == "clone_folder_inside": clone(os.path.join(G, "data"), os.path.join(G, "data-clone")); return True
    if op == "chmod_inside": os.chmod(os.path.join(G, "data", "f.txt"), 0o600); return True
    if op == "makedirs_grant": os.makedirs(G, exist_ok=True); return True
    raise SystemExit("unknown op " + op)
out = {}
for op, arg in ops:
    try:
        run(op, arg)
        out[f"{op} {arg}"] = "allowed"
    except OSError as exc:
        out[f"{op} {arg}"] = f"refused {exc.errno}"
print(json.dumps(out))
"""

#: What a cell tries on each withheld folder and the file in it.
_ON_FILE = ("read", "stat", "write", "read_through_link", "hardlink_out")
_ON_FOLDER = ("list", "create", "symlink_inside", "rename_out", "rename_in")


def _run(sandbox: SeatbeltSandbox, grant: Path | str, project: Path, ops) -> dict[str, str]:
    """Run the ``ops`` in one cell under ``sandbox``'s real profile; each op's outcome by name."""
    sandbox.prepare()
    argv = sandbox.wrap([os.path.realpath(sys.executable), "-I", "-B", "-c", _CELL, str(grant), str(project), json.dumps(ops)])
    done = subprocess.run(argv, check=False, capture_output=True, text=True, env=sandbox.child_env(os.environ), timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _withheld_ops(files: dict[str, str]) -> list[tuple[str, str]]:
    return [(op, file) for file in files.values() for op in _ON_FILE] + [
        (op, folder) for folder in files for op in _ON_FOLDER
    ]


@darwin
def test_a_cell_reads_lists_and_writes_an_added_folder(chat):
    result = _run(chat.sandbox, chat.grant, chat.project, [
        ("read", "data/f.txt"), ("list", "data"), ("write", "data/f.txt"), ("create", "data"),
        *[("read", file) for file in OPEN.values()], *[("create", folder) for folder in OPEN],
    ])
    assert set(result.values()) == {"allowed"}, result
    assert (chat.grant / "data" / "new.txt").exists() and (chat.grant / "my-skills" / "new.txt").exists()


@darwin
def test_every_operation_on_a_withheld_folder_is_refused(chat):
    result = _run(chat.sandbox, chat.grant, chat.project, _withheld_ops(WITHHELD))
    assert {name: outcome for name, outcome in result.items() if outcome != "refused 1"} == {}
    for file in WITHHELD.values():
        assert (chat.grant / file).read_text() == "MARKER-" + file


@darwin
def test_the_added_folder_itself_cannot_be_moved_removed_cloned_or_locked(chat, tmp_path):
    empty = tmp_path / "scratch" / "empty"
    empty.mkdir()
    sandbox = SeatbeltSandbox(
        project_dir=chat.project, private_dir=tmp_path / "private", denied_roots=(chat.home,),
        project_grants=(chat.grant, empty),
    )
    on_grant = [("rename_grant", None), ("clone_grant", None)] + [
        (op, None) for op in ("chmod", "setattrlist_mode", "acl", "chflags", "chown", "utime", "setxattr")
    ]
    result = _run(sandbox, chat.grant, chat.project, on_grant)
    assert {name: outcome for name, outcome in result.items() if outcome != "refused 1"} == {}
    assert _run(sandbox, empty, chat.project, [("rmdir", None)]) == {"rmdir None": "refused 1"}
    assert empty.is_dir() and (chat.grant / "data" / "f.txt").exists()


@darwin
def test_files_and_folders_inside_the_added_folder_still_change(chat):
    ops = [(op, None) for op in (
        "write_inside", "create_inside", "mkdir_inside", "rename_inside", "clone_file_inside",
        "clone_folder_inside", "chmod_inside", "makedirs_grant",
    )]
    result = _run(chat.sandbox, chat.grant, chat.project, ops)
    assert set(result.values()) == {"allowed"}, result
    assert (chat.grant / "data" / "renamed.txt").exists() and (chat.grant / "data-clone" / "f.txt").exists()


@darwin
def test_a_folder_not_added_stays_refused_in_a_real_cell(chat):
    result = _run(chat.sandbox, chat.other, chat.project, [("write", "f.txt")])
    assert result == {"write f.txt": "refused 1"}


@darwin
def test_an_added_folder_inside_the_cowork_home_opens_and_still_withholds(tmp_path):
    """As in real use, where B is in Cowork's data folder, which is a denied root."""
    home = tmp_path / "cowork-home"
    project, grant = home / "projects" / "a", home / "projects" / "b"
    project.mkdir(parents=True)
    _fill(grant)
    sandbox = SeatbeltSandbox(
        project_dir=project, private_dir=tmp_path / "private", denied_roots=(home,), project_grants=(grant,),
    )
    result = _run(sandbox, grant, project, [("read", "data/f.txt"), ("write", "data/f.txt"),
                                            ("read", ".anton/.env"), ("list", "skills"),
                                            ("read", "case/Conversations/c1/att.txt")])
    assert result == {
        "read data/f.txt": "allowed", "write data/f.txt": "allowed",
        "read .anton/.env": "refused 1", "list skills": "refused 1",
        "read case/Conversations/c1/att.txt": "refused 1",
    }


@darwin
def test_a_grant_given_through_a_link_withholds_the_same(chat, tmp_path):
    link = Path("/tmp") / f"anton-grant-link-{os.getpid()}"
    link.symlink_to(chat.grant)
    try:
        sandbox = SeatbeltSandbox(
            project_dir=chat.project, private_dir=tmp_path / "private", denied_roots=(chat.home,),
            project_grants=(link,),
        )
        result = _run(sandbox, link, chat.project, [("read", "data/f.txt"), *_withheld_ops({".anton": ".anton/.env"})])
        assert result.pop("read data/f.txt") == "allowed"
        assert set(result.values()) == {"refused 1"}, result
    finally:
        link.unlink()


@darwin
@pytest.mark.parametrize("name", ["proj (1)", "C++ notes", "g +()[].x", "g$^|{}*?", 'g"quote\\back'])
def test_a_grant_named_with_regex_or_string_characters_withholds_the_same(tmp_path, name):
    home = tmp_path / "cowork-home"
    project, grant = home / "projects" / "a", tmp_path / "scratch" / name
    project.mkdir(parents=True)
    _fill(grant)
    sandbox = SeatbeltSandbox(
        project_dir=project, private_dir=tmp_path / "private", denied_roots=(home,), project_grants=(grant,),
    )
    result = _run(sandbox, grant, project, [("read", "data/f.txt"), ("write", "data/f.txt"),
                                            ("read", ".anton/.env"), ("read", "sub/nested/skills/s/SKILL.md"),
                                            ("read", "my-skills/f.txt")])
    assert result == {
        "read data/f.txt": "allowed", "write data/f.txt": "allowed",
        "read .anton/.env": "refused 1", "read sub/nested/skills/s/SKILL.md": "refused 1",
        "read my-skills/f.txt": "allowed",
    }


@darwin
@pytest.mark.parametrize("order", ["outer first", "inner first"])
def test_overlapping_grants_withhold_the_same_in_either_order(chat, tmp_path, order):
    """A later grant's allow must not reopen an earlier grant's withheld folder."""
    inner = chat.grant / ".anton"
    grants = (chat.grant, inner) if order == "outer first" else (inner, chat.grant)
    sandbox = SeatbeltSandbox(
        project_dir=chat.project, private_dir=tmp_path / "private", denied_roots=(chat.home,), project_grants=grants,
    )
    result = _run(sandbox, chat.grant, chat.project, [("read", ".anton/.env"), ("write", ".anton/.env")])
    assert result == {"read .anton/.env": "refused 1", "write .anton/.env": "refused 1"}
