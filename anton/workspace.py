"""Workspace initialization and management for Anton.

Handles:
- anton.md creation and reading (project context file)
- .env secret vault (store secrets without passing through LLM)
- Non-empty folder detection and user confirmation
"""

from __future__ import annotations

import errno
import io
import os
import re
import stat
from datetime import datetime
from pathlib import Path

from anton.config.settings import (
    AntonSettings,
    checked_env_text,
    env_chain_checked,
    env_text_to_rewrite,
)
from anton.utils.nofollow import create_text_nofollow, make_dirs_nofollow, read_text_nofollow
from anton.utils.private_dir import (
    OwnEntryCheck,
    anton_dir_marker,
    anton_dir_refused,
    check_private_tree_once,
    drop_tree_markers,
    give_private_file_mode,
    keeps_profile_list,
    left_unread,
    require_private_dir,
    root_leftover_refused,
    write_private_text,
)

ANTON_MD_TEMPLATE = """\
# Anton Workspace

Created: {date}

<!-- Add project context, conventions, and notes below.
     Anton reads this file at the start of every conversation. -->
"""

# Boilerplate of ANTON_MD_TEMPLATE, matched loosely so files created by any
# anton version (any date, CRLF, BOM, reflowed comment) count as unedited.
# The heading and the date line are each optional: a user may delete one.
_TEMPLATE_HEADER_RE = re.compile(
    r"\A\ufeff?\s*(?:# Anton Workspace[ \t\r]*$)?"
    r"(?:\s*Created:[ \t]*\d{4}-\d{2}-\d{2}[ \t\r]*$)?",
    re.MULTILINE,
)
_TEMPLATE_COMMENT_RE = re.compile(
    r"<!--\s*Add project context, conventions, and notes below\.\s*"
    r"Anton reads this file at the start of every conversation\.\s*-->"
)


def anton_md_user_text(content: str | None) -> str:
    """What the user wrote in anton.md, without the template boilerplate.

    Returns "" for a missing file, a blank file or the untouched template.
    """
    if not content:
        return ""
    text = _TEMPLATE_HEADER_RE.sub("", content)
    text = _TEMPLATE_COMMENT_RE.sub("", text)
    return text.strip()


_SECRET_FILE_MODE = 0o600


def vault_key(env_path: Path, key: str = "ANTON_MINDS_API_KEY") -> str | None:
    """Read a key from a .env file with the SAME parser that resolved settings.

    `load_env` below only `.strip()`s the value, while pydantic-settings goes
    through python-dotenv, which also unquotes and drops inline comments. The
    two disagree on ordinary hand-edited lines::

        ANTON_MINDS_API_KEY="abc"       load_env -> '"abc"'      dotenv -> 'abc'
        ANTON_MINDS_API_KEY=abc # note  load_env -> 'abc # note' dotenv -> 'abc'

    Anywhere a decision compares a file's contents against a RESOLVED setting,
    the file has to be read the way the setting was, or a quoted vault silently
    takes the "this is not our key" branch.

    A folder the CLI's start refused (`refuse_anton_dir_env`), such as a
    ``.anton`` another account owns, or a ``~/.cowork`` whose ``.env`` is not
    the user's, lends no key: the file is not read. Once the process checked
    the settings' chain, the file is read as that check reads it, judged
    now (`anton.config.settings.checked_env_text`), as the settings
    themselves read it, so a ``.env`` the settings leave out lends no key
    either, such as the user's own ``~/.cowork/.env`` that another account
    can write, even after that account wrote it again.
    """
    from dotenv import dotenv_values

    if anton_dir_refused(env_path.parent):
        return None
    if env_chain_checked():
        text = checked_env_text(env_path)
        return None if text is None else dotenv_values(stream=io.StringIO(text)).get(key)
    if not env_path.is_file():
        return None
    try:
        return dotenv_values(env_path).get(key)
    except OSError:
        return None


def append_env_flag(*, env_path: Path, key: str) -> None:
    """Append a first-run flag to a private dotenv, detaching external aliases on write.

    The file is made 0600 before the flag is written (`give_private_file_mode`).
    On a filesystem that keeps no modes, or records no owner, the file keeps
    its mode after a warning, and the flag is written. Any other chmod error
    raises PrivateFolderRefused, naming the file, and nothing is written, as
    it is for a file of root's the check of ``~/.anton`` passed over
    (`left_unread`), and for the user's file the settings leave out because
    another account can write it. What the file holds is read as the
    settings' check reads it, judged now (`anton.config.settings.env_text_to_rewrite`),
    so a link at the name to a file another account wrote since saves none
    of that account's lines.
    """
    if left_unread(env_path):
        raise root_leftover_refused(path=env_path)
    existing = env_text_to_rewrite(env_path)
    if key in existing:
        return
    line = ("\n" if existing and not existing.endswith("\n") else "") + f"{key}=true\n"
    try:
        entry = env_path.lstat()
    except FileNotFoundError:
        entry = None
    if entry and (stat.S_ISLNK(entry.st_mode) or entry.st_nlink > 1 or getattr(entry, "st_reparse_tag", 0)):
        write_private_text(env_path, existing + line)
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(env_path, flags, _SECRET_FILE_MODE)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        current = os.fstat(fd)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or not os.path.samestat(current, env_path.lstat())
        ):
            raise PermissionError(f"Cannot append to a linked or non-regular dotenv: {env_path}")
        if os.name != "nt":
            give_private_file_mode(fd=fd, path=env_path)
        handle.write(line)


#: The names directly in a ``.anton`` that anton reads or writes, in a
#: project's folder or in ``~/.anton``. `check_anton_entries` checks each one
#: that exists, and what the folders whose files reach the prompt hold.
ANTON_ENTRY_NAMES = (
    ".env",
    ".env.superseded",
    ".gitignore",
    ".installation_id",
    ".update_skip_tag",
    "anton.md",
    "anton_state_pp",
    "artifacts",
    "context",
    "data_vault",
    "datasources.md",
    "episodes",
    "explainability",
    "learnings",
    "memory",
    "output",
    "scratchpad-venvs",
    "secrets.json",
    "sessions",
    "skill_drafts",
    "skills",
    "uploads",
)


#: The folders in a ``.anton`` that hold code the user runs and that the
#: scratchpad makes again when they are missing: the scratchpad environments
#: (`anton.core.backends.local.default_venvs_base`) and the saved sessions the
#: next scratchpad loads with dill (`anton.core.backends.local.snapshot_dir`).
#: The one-time walk of a project's ``.anton`` and of ``~/.anton``, which a
#: workspace at the home folder uses, removes them when another account could
#: write them (`check_anton_dir`).
SCRATCHPAD_FOLDERS = ("scratchpad-sessions", "scratchpad-venvs")


def is_home_folder(*, folder: Path) -> bool:
    """Whether ``folder`` is the user's home folder, however either path reaches it.

    A home reached through a link, such as ``/home -> /export/home``, or a
    Windows 8.3 short name in ``USERPROFILE`` spells the same folder another
    way, so the paths are compared as files.
    """
    try:
        return os.path.samefile(folder, Path.home())
    except (OSError, RuntimeError):
        return False


def protect_anton_dir(*, base: Path) -> None:
    """Make ``base/.anton`` private, then check what an earlier run left in it.

    On macOS and Linux the folder ends 0700. On Windows a project's
    ``.anton`` gets the owner-only access list, because the project can sit
    outside the user's profile, such as ``C:\\src\\app``. ``~/.anton``, the
    ``.anton`` of a workspace at the home folder, sits in the profile, so it
    keeps the profile's list, and it may be a link the user made.

    The folder was open to other accounts before, so `check_anton_entries`
    checks the names anton reads before anything reads them, and
    `check_private_tree_once` then checks every entry under it, once: behind
    `PRIVATE_TREE_MARKER` in a project's ``.anton``, which cowork-server's
    walk shares, and behind `HARD_LINKS_CUT_MARKER` in ``~/.anton``, which
    cowork's pass shares. A run that had to close the folder walks it even
    behind a marker, since the folder was open until then. A ``~/.anton`` in
    the Windows profile is not walked: the profile's list kept other
    accounts out of it. Raises PrivateFolderRefused, naming the case, when
    the folder or an entry is refused; another OSError, such as EROFS on a
    read-only filesystem, says nothing about whose folder it is. It builds no
    settings, so the CLI can call it before ``AntonSettings`` reads the
    folder's ``.env``.
    """
    anton_dir = base / ".anton"
    at_home = is_home_folder(folder=base)
    # A workspace at the home folder is ~/.anton itself, which the user
    # may link elsewhere; a project's .anton link stays refused.
    closed_this_run = require_private_dir(
        path=anton_dir,
        windows_acl=not at_home,
        follow_link=at_home,
        marker=anton_dir_marker(base=base, at_home=at_home),
    )
    check_anton_dir(base=base, at_home=at_home, closed_this_run=closed_this_run)


def check_anton_dir(*, base: Path, at_home: bool, closed_this_run: bool) -> None:
    """What `protect_anton_dir` checks in ``base/.anton`` once it is private.

    `check_anton_entries` runs first, then the one-time walk: behind
    `PRIVATE_TREE_MARKER` for a project, where the walk also takes the group
    and other bits off each folder it enters, and behind
    `HARD_LINKS_CUT_MARKER` for ``~/.anton`` (``at_home``), which it leaves
    at its modes, and which it doesn't walk in the Windows profile.
    ``closed_this_run`` says the folder was open until now, so the walk runs
    despite its marker, and the user's old marker is removed before either
    check (`drop_tree_markers`): a check that refuses the folder then leaves
    no marker for the next start, which finds the folder private, to take.
    On Windows `require_private_dir` already removed it just before it
    applied the owner-only list. `anton.utils.private_dir.require_private_home`
    calls it too, at each call that reaches ``~/.anton`` from another host
    or writer.

    Before either walk, the scratchpad folders (`SCRATCHPAD_FOLDERS`) are
    removed when another account can write an entry in them, so a saved
    session or an environment another account changed never runs as the
    user; the scratchpad makes them again. On macOS and Linux that takes
    proven exposure: another account owns the entry, its other-write bit is
    set, or its group-write bit is set and its group has a member other than
    the user and the administrators, or members that can't be read. A group
    only the user is in, as umask 002 with a user-private group gives, keeps
    them, and so does an entry that can't be read, after a warning. In
    ``~/.anton`` that removal is the walk's one change: it changes no mode
    there.
    """
    anton_dir = base / ".anton"
    walked = not (at_home and keeps_profile_list(path=anton_dir))
    marker = anton_dir_marker(base=base, at_home=at_home).name
    if closed_this_run and walked:
        drop_tree_markers(folder=anton_dir, shown_from=base, marker=marker)
    check_anton_entries(base=base)
    if walked:
        check_private_tree_once(
            folder=anton_dir,
            shown_from=base,
            marker=marker,
            closed_this_run=closed_this_run,
            close_folders=not at_home,
            rebuilt_folders=SCRATCHPAD_FOLDERS,
        )


def check_anton_entries(*, base: Path, cut_names: bool = True) -> None:
    """Check what an earlier run left in ``base/.anton`` before anything reads it.

    Each name anton reads or writes there (`ANTON_ENTRY_NAMES`) goes through
    `OwnEntryCheck`, and so does each entry of the folders whose files reach
    the prompt: ``memory``, ``memory/topics`` and ``context``, and every
    level of ``skills``, whose skills carry scripts. Raises
    PrivateFolderRefused, naming the entry, when one is refused, and
    `SecondNameKept` for a file it couldn't give a single name. A folder it
    can't read or list, such as on EIO, is refused with a message that says
    to try again, except an entry of root's in ``~/.anton`` that it passes
    over and doesn't list (`OwnEntryCheck`, `left_unread`): one the user
    can't read, root's file its group or others can write or whose copy the
    kernel refused, or a link of root's or an administrator's that leads
    nowhere anton takes. It changes no mode. Without ``cut_names`` it also
    leaves a file with a second name as it is, so a folder anton couldn't
    make private, such as one on a read-only filesystem, can still be
    checked.
    """
    anton_dir = base / ".anton"
    check = OwnEntryCheck(folder=anton_dir, shown_from=base, cut_names=cut_names)
    for name in ANTON_ENTRY_NAMES:
        check.require(anton_dir / name)
    memory = anton_dir / "memory"
    # Each folder is an entry checked before it is listed: topics is one of
    # memory, and each skill folder one of its parent.
    for folder in (memory, memory / "topics", anton_dir / "context"):
        if check.is_folder(folder):
            check.require_each(folder)
    skills = anton_dir / "skills"
    if check.is_folder(skills):
        for dirpath, dirnames, filenames in os.walk(skills, onerror=check.refuse_unlisted):
            readable = [name for name in sorted([*dirnames, *filenames]) if check.require(Path(dirpath, name))]
            # An entry the check passed over (`left_unread`), such as root's folder
            # the user can't read or root's link that leads nowhere anton takes, is
            # not walked into.
            dirnames[:] = [name for name in dirnames if name in readable]


class Workspace:
    """Manages the .anton/ workspace directory and its files."""

    def __init__(self, base: Path, settings: AntonSettings | None = None) -> None:
        self._base = base
        self._anton_dir = base / ".anton"
        self._anton_md = self._anton_dir / "anton.md"
        self._env_file = self._anton_dir / ".env"
        self._anton_md_last_read: datetime | None = None
        # Set by initialize(refuse_links=True): the reads below refuse a link too.
        self._refuse_links = False
        # Standalone secret writes protect the directory. Managed initialization
        # selects the mount owner's permissions for subsequent writes too.
        self._private_writes = True

        # Reuse a caller's settings so the cloud pod's dotenv-disabled
        # AntonSettings isn't bypassed by a second one built here. Only
        # `artifacts_dir` is read; None = desktop behaviour unchanged.
        settings = settings or AntonSettings()
        self._artifacts_dir = self._anton_dir / settings.artifacts_dir

    @property
    def base(self) -> Path:
        return self._base

    @property
    def anton_md_path(self) -> Path:
        return self._anton_md

    @property
    def env_path(self) -> Path:
        return self._env_file

    # ── Folder state checks ──────────────────────────────────────

    def is_initialized(self) -> bool:
        """Check if this workspace has been initialized (anton.md exists)."""
        return self._anton_md.is_file()

    def has_non_anton_files(self) -> bool:
        """Check if the folder contains files that aren't part of Anton."""
        if not self._base.exists():
            return False
        for item in self._base.iterdir():
            name = item.name
            # Skip Anton's own files/dirs
            if name in (".anton", ".env"):
                continue
            # Skip common hidden files
            if name.startswith("."):
                continue
            return True
        return False

    def needs_confirmation(self) -> bool:
        """Check if the user should confirm before initializing.

        Returns True if the folder is non-empty and doesn't have anton.md.
        """
        return not self.is_initialized() and self.has_non_anton_files()

    # ── Initialization ───────────────────────────────────────────

    def make_anton_dir_private(self) -> None:
        """Create ``.anton`` so only the current user can open it, or make an existing one so.

        It holds the project's memory, conversation records and .env.
        `protect_anton_dir` says how, and what it checks inside an existing one.
        """
        protect_anton_dir(base=self._base)

    def initialize(
        self, *, create_anton_md: bool = True, refuse_links: bool = False, private: bool = False
    ) -> list[str]:
        """Create the workspace structure. Returns list of actions taken.

        Desktop and CLI callers pass ``private=True`` to enforce user-only access.
        Managed callers retain the permissions selected for their mounted workspace.

        Retries once on ESTALE: on a shared NFS/EFS workspace another
        client (cowork-server re-staging `.anton/anton.md`, or a workspace
        wipe) can delete an inode this pod still has cached, so the first
        stat fails with a stale handle. That failed stat drops the cached
        dentry, so a second pass does a fresh lookup and succeeds.

        ``create_anton_md=False`` is the cloud mode (ENG-1817): there
        ``.anton/anton.md`` is owned by cowork-server, which stages the
        project's instructions into it before every turn and clears it when
        they are removed. A template written by the pod would be treated as
        a stale staged copy and deleted — and under gVisor the pod then
        keeps hitting the dead inode via its cached handle (ESTALE), which
        the retry above cannot recover. Not creating the file removes the
        ownership fight entirely; skipping the stat also removes the one
        ESTALE-prone call from the cloud turn's critical path.

        ``refuse_links=True`` is for a host that runs agent code in a sandbox,
        where that code can write the workspace: ``.anton`` and
        ``.anton/memory`` must not be links, and ``anton.md`` and ``.env`` are
        created only where nothing, not even a dangling link, holds the name.
        From then on ``read_anton_md`` and ``load_env`` raise OSError when
        either file is a link, a hard link or not a regular file, or
        ``.anton`` is a link. The default follows links, as the desktop, the
        CLI and the cloud pod always have.
        """
        self._private_writes = private
        if refuse_links:
            self._refuse_links = True
        try:
            return self._initialize_once(create_anton_md=create_anton_md, refuse_links=refuse_links, private=private)
        except OSError as exc:
            if exc.errno != errno.ESTALE:
                raise
            return self._initialize_once(create_anton_md=create_anton_md, refuse_links=refuse_links, private=private)

    def _initialize_once(self, *, create_anton_md: bool, refuse_links: bool, private: bool) -> list[str]:
        actions: list[str] = []

        # Create .anton/ directory and memory subdirectory.
        if private:
            self.make_anton_dir_private()
        if refuse_links:
            self._base.mkdir(parents=True, exist_ok=True)
            make_dirs_nofollow(self._base, self._anton_dir / "memory")
        else:
            (self._anton_dir / "memory").mkdir(parents=True, exist_ok=True)
        actions.append(f"Created {self._anton_dir}")

        # Create anton.md if it doesn't exist
        if create_anton_md and self._create_if_missing(
            self._anton_md,
            ANTON_MD_TEMPLATE.format(date=datetime.now().strftime("%Y-%m-%d")),
            private=False,
            refuse_links=refuse_links,
        ):
            actions.append(f"Created {self._anton_md}")

        # Create .env if it doesn't exist
        if self._create_if_missing(
            self._env_file, "# Anton environment variables\n", private=True, refuse_links=refuse_links
        ):
            actions.append(f"Created {self._env_file}")

        # Visible artifacts directory at the workspace root. Replaces
        # the legacy hidden `.anton/output/` dump — one folder per
        # artifact, each owning its own metadata.json + README.md.
        # Idempotent: existing artifact subfolders are left alone.
        if not self._artifacts_dir.exists():
            self._artifacts_dir.mkdir(parents=True, exist_ok=True)
            actions.append(f"Created {self._artifacts_dir}")

        return actions

    def _create_if_missing(self, path: Path, text: str, *, private: bool, refuse_links: bool) -> bool:
        """Write ``text`` to ``path`` unless it is already there; returns whether it wrote.

        ``private`` creates the file 0600. With ``refuse_links``, nothing (not
        even a dangling link) may hold the name, and no folder between the
        workspace and the file may be a link.
        """
        if refuse_links:
            return create_text_nofollow(
                self._base, path, text, mode=_SECRET_FILE_MODE if private else 0o666
            )
        if path.is_file():
            return False
        if private:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _SECRET_FILE_MODE)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
        else:
            path.write_text(text, encoding="utf-8")
        return True

    @property
    def artifacts_dir(self) -> Path:
        """Where artifacts live. Created lazily by `initialize()`."""
        return self._artifacts_dir

    # ── anton.md reading ─────────────────────────────────────────

    def _read_own_file(self, path: Path) -> str | None:
        """``path``'s text, or None when it doesn't exist.

        After ``initialize(refuse_links=True)``, a link at the file or at
        ``.anton``, a hard link, or anything but a regular file raises
        OSError: a host that runs unlocked would otherwise read another
        person's file through a link left in the project. A file of root's
        in ``~/.anton`` that the check of the folder passed over
        (`left_unread`), such as one the user can't read or one its group or
        others can write, reads as missing.
        """
        if left_unread(path):
            return None
        if not self._refuse_links:
            if not path.is_file():
                return None
            return path.read_text(encoding="utf-8")
        try:
            return read_text_nofollow(self._base, path)
        except FileNotFoundError:
            return None

    def read_anton_md(self) -> str | None:
        """Read anton.md content. Returns None if it doesn't exist."""
        return self._read_own_file(self._anton_md)

    def anton_md_modified_since_last_read(self) -> bool:
        """Check if anton.md has been modified since last read_anton_md_tracked()."""
        if not self._anton_md.is_file():
            return False
        mtime = datetime.fromtimestamp(self._anton_md.stat().st_mtime)
        if self._anton_md_last_read is None:
            return True
        return mtime > self._anton_md_last_read

    def read_anton_md_tracked(self) -> str | None:
        """Read anton.md and track the read timestamp."""
        content = self.read_anton_md()
        if content is not None:
            self._anton_md_last_read = datetime.now()
        return content

    def read_anton_md_user_text(self) -> str:
        """anton.md without the template boilerplate, or "" when nothing is left.

        Unlike ``read_anton_md_tracked`` it does not mark the file as read.
        """
        return anton_md_user_text(self.read_anton_md())

    def build_anton_md_context(self) -> str:
        """Build a prompt section from anton.md content, if any."""
        text = anton_md_user_text(self.read_anton_md_tracked())
        if not text:
            return ""

        return (
            "\n\n## Project Context (anton.md)\n"
            "The following was written by the user in .anton/anton.md:\n\n"
            f"{text}\n"
        )

    # ── Secret vault (.env management) ───────────────────────────

    def load_env(self) -> dict[str, str]:
        """Load all variables from .anton/.env. Returns key=value dict.

        A ``.anton`` the CLI's start refused (`refuse_anton_dir_env`), such as
        one another account owns, lends nothing: its ``.env`` is not read, so
        `apply_env_to_process` promotes nothing from it. Nor does a ``.env``
        of root's that the check of ``~/.anton`` passed over
        (`_read_own_file`). Once the process checked the settings' chain, as
        the CLI's start and a host with a private workspace do, the file is
        read as that check reads it (`anton.config.settings.checked_env_text`),
        so nothing the settings leave out, such as the user's link to a file
        another account can write, reaches ``os.environ``. A workspace that
        refuses links keeps its own read, which refuses any link.
        """
        result: dict[str, str] = {}
        if anton_dir_refused(self._anton_dir):
            return result
        if env_chain_checked() and not self._refuse_links:
            text = checked_env_text(self._env_file)
        else:
            text = self._read_own_file(self._env_file)
        if text is None:
            return result
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                result[key.strip()] = value.strip()
        return result

    def get_secret(self, key: str) -> str | None:
        """Get a specific secret from .anton/.env."""
        env = self.load_env()
        return env.get(key)

    def has_secret(self, key: str) -> bool:
        """Check if a secret exists in .anton/.env."""
        return self.get_secret(key) is not None

    def set_secret(self, key: str, value: str) -> None:
        """Store a secret in .anton/.env without passing it through the LLM.

        The value is written directly to the .env file, and the
        environment variable is set in the current process.

        The value must be single-line. Every caller writes user-supplied input
        straight through — a pasted "API key" containing a newline would append
        arbitrary further ``ANTON_*`` settings to the file, which is a config
        injection with no legitimate use (no key, URL or model name contains a
        newline). Rejected rather than escaped: silently persisting half a
        credential, or the injected lines, is worse than failing.

        Raises rather than returning a flag because most callers write literals
        (provider names, model ids, booleans) that cannot contain one, so this
        is unreachable for them. The callers that DO pass pasted input are the
        provider-setup prompts in ``cli.py`` and ``chat.py``; of those only
        ``_persist_key_best_effort`` currently catches it, so a newline pasted
        at first-run onboarding still surfaces as a traceback. Handling it at
        each prompt is worth doing and is not part of this change.

        Once the process checked the settings' chain, the lines the file
        holds are read as that check reads them, judged now
        (`anton.config.settings.env_text_to_rewrite`): a file the check
        leaves out, such as the user's link to a file another account can
        write, raises PrivateFolderRefused and nothing is saved.
        """
        if "\n" in value or "\r" in value:
            raise ValueError(f"{key} must not contain a newline")

        if self._private_writes:
            self.make_anton_dir_private()
        else:
            self._anton_dir.mkdir(parents=True, exist_ok=True)
        if left_unread(self._env_file):
            # Root's, and passed over: rewriting it would drop what it holds.
            raise root_leftover_refused(path=self._env_file)

        # Read existing lines, as the settings' check reads them: a file it
        # leaves out, such as one another account can write, raises, since
        # the private file this saves would load that account's lines.
        lines: list[str] = []
        replaced = False
        for line in env_text_to_rewrite(self._env_file).splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                existing_key = stripped.partition("=")[0].strip()
                if existing_key == key:
                    lines.append(f"{key}={value}")
                    replaced = True
                    continue
            lines.append(line)

        if not replaced:
            lines.append(f"{key}={value}")

        write_private_text(self._env_file, "\n".join(lines) + "\n")

        # Also set in current process environment
        os.environ[key] = value

    def remove_secret(self, key: str) -> bool:
        """Remove a secret from .anton/.env.

        Returns True if the key was found and removed, False otherwise.
        A private workspace's ``.anton`` is checked before its ``.env`` is
        read (`make_anton_dir_private`), as `set_secret` checks it, and the
        file is read as `set_secret` reads it
        (`anton.config.settings.env_text_to_rewrite`).
        """
        if not self._env_file.is_file():
            return False
        if self._private_writes:
            self.make_anton_dir_private()
        if left_unread(self._env_file):
            raise root_leftover_refused(path=self._env_file)

        lines: list[str] = []
        found = False
        for line in env_text_to_rewrite(self._env_file).splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                existing_key = stripped.partition("=")[0].strip()
                if existing_key == key:
                    found = True
                    continue
            lines.append(line)

        if found:
            write_private_text(self._env_file, "\n".join(lines) + "\n")
            os.environ.pop(key, None)

        return found

    def apply_env_to_process(self) -> int:
        """Load .anton/.env variables into os.environ. Returns count loaded."""
        env = self.load_env()
        count = 0
        for key, value in env.items():
            if key not in os.environ:
                os.environ[key] = value
                count += 1
        return count
