"""The ``anton`` command's entry point, and ``python -m anton``'s.

It runs the start's gate (`anton.utils.private_dir.refuse_others_fuse_mounts_at_start`)
before it imports the CLI. Importing the CLI imports the settings, which
look for each ``.env`` of their chain, ``~/.anton/.env`` and the working
folder's ``.anton/.env`` among them, so the gate must come first: on Linux
it refuses the start when another account's FUSE mount sits at, above or
inside ``~/.anton`` or a project's ``.anton``, before anything looks a
name up there.

``python -m anton`` runs `main` too, but Python first puts the working
folder on its import path and looks there for ``anton`` before any of this
runs, so the ``anton`` command is the entry the gate covers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    """Run the start's gate on the folders this start uses, then the CLI; a refusal prints its message and ends the command with exit code 1."""
    from anton.utils.private_dir import StartRefused, refuse_others_fuse_mounts_at_start

    try:
        refuse_others_fuse_mounts_at_start(start_folders(sys.argv[1:]))
    except StartRefused as exc:
        print(f"{exc.strerror}.", file=sys.stderr)
        raise SystemExit(1) from None

    from anton.cli import app

    app()


def start_folders(args: list[str]) -> list[tuple[Path, str]]:
    """The folders the start's gate checks, each with the way a refusal shows it.

    They are the ``.anton`` folders the CLI's start reads before anything
    else (`anton.cli._private_startup_settings`): ``~/.anton``, the working
    folder's ``.anton``, each ``.anton`` the working folder is or sits in,
    and the ``.anton`` of the project ``--folder`` names, read from ``args``
    (`folder_option`). Each path is absolute and kept as it reads, links and
    ``..`` included, for the gate to follow. A working folder that is gone
    gives no folder of its own: nothing can be looked up through it. A
    refusal shows each folder from ``~`` where it is in the home folder
    (`_shown_from_home`).
    """
    try:
        cwd: Path | None = Path(os.getcwd())
    except OSError:
        cwd = None
    folders = [(_absolute(Path.home() / ".anton", cwd=cwd), "~/.anton")]
    if cwd is not None:
        folders.append((cwd / ".anton", _shown_from_home(cwd / ".anton")))
        folders.extend((folder, _shown_from_home(folder)) for folder in (cwd, *cwd.parents) if folder.name == ".anton")
    project = folder_option(args)
    if project:
        anton_dir = _absolute(Path(project), cwd=cwd) / ".anton"
        folders.append((anton_dir, _shown_from_home(anton_dir)))
    return folders


def _shown_from_home(path: Path) -> str:
    """The absolute path ``path`` as the start gate's refusal shows it: from ``~`` where it is in the home folder, else in full.

    It compares the two paths as cowork's ``shownFromHome`` does, by their
    text with each ``.`` and ``..`` step taken by name and nothing looked
    up (`os.path.relpath`, as Node's ``path.relative`` takes them), so the
    two gates show a folder the user names the same way. A ``--folder`` may
    hold such a step: ``/home/u/a/../b/.anton`` is shown as
    ``~/b/.anton``, and ``/home/u/../v/.anton``, which the steps lead out of
    the home folder, is shown in full, as it reads. cowork-server's
    ``shown_from_home`` takes the paths as they read, with no step taken,
    so it shows a path the same way unless the path holds such a step.
    """
    try:
        relative = os.path.relpath(path, Path.home())
    except ValueError:
        # On Windows, a path on another drive than the home folder's.
        return str(path)
    if relative == os.pardir or relative.startswith(os.pardir + os.sep) or os.path.isabs(relative):
        return str(path)
    relative = Path(relative).as_posix()
    return "~" if relative == "." else f"~/{relative}"


def folder_option(args: list[str]) -> str | None:
    """The value of the CLI's ``--folder`` (``-f``) option in ``args``, read as click reads the options before the subcommand; None without one.

    Click reads them up to the first argument that is no option, which
    names the subcommand, or up to ``--``. ``--folder VALUE``,
    ``--folder=VALUE``, ``-f VALUE`` and ``-fVALUE`` give the value, and so
    does ``-f`` at the end of a run of short flags, such as ``-rf VALUE``.
    The last one given counts, as in click. Every other option takes no
    value.
    """
    folder = None
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--" or arg == "-" or not arg.startswith("-"):
            break
        if arg.startswith("--"):
            name, equals, value = arg.partition("=")
            if name != "--folder":
                continue
            if equals:
                folder = value
            elif index < len(args):
                folder = args[index]
                index += 1
            continue
        flags = arg[1:]
        at = flags.find("f")
        if at < 0:
            continue
        if flags[at + 1 :]:
            folder = flags[at + 1 :]
        elif index < len(args):
            folder = args[index]
            index += 1
    return folder


def _absolute(path: Path, *, cwd: Path | None) -> Path:
    """``path``, joined to the working folder ``cwd`` when it is relative, as the kernel reads a relative path."""
    if path.is_absolute() or cwd is None:
        return path
    return cwd / path
