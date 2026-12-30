"""Which local accounts can already act as root, and who else is in a group, on macOS and Linux.

anton's checks of ``~/.anton`` and of a project's ``.anton`` ask whether
another account can write an entry (`exposure`). Root can write every entry
already, and so can an administrator, who can become root, so both count as
root: another account is any account other than the user, root and the
administrators. A group-writable entry is open to another account only when
its group has a member other than the user and the administrators.

The answer comes from the system's account directory, read once per process
and only when a check first needs it (`directory`): on Linux through the
name services, as ``getent group`` and ``getent passwd`` read them, and on
macOS from the local directory by ``dscl``. cowork's ``readAccountDirectory``
and ``otherMembers`` (src/main/private-files.ts) read the same sources and
treat the same cases as unknown. Where the directory can't be read whole,
only uid 0 counts as root, and every group-writable entry counts as open to
another account.
"""

from __future__ import annotations

import functools
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

#: The groups whose members can already act as root: macOS's ``admin``, and
#: on Linux ``sudo`` (Debian, Ubuntu), ``wheel`` (Fedora, Arch) and ``admin``
#: (older Ubuntu). cowork's ``ADMINISTRATOR_GROUPS`` holds the same names.
ADMINISTRATOR_GROUPS: Mapping[str, tuple[str, ...]] = {"darwin": ("admin",), "linux": ("sudo", "wheel", "admin")}

#: macOS's groups whose members opendirectoryd computes rather than lists, so
#: ``dscl`` names none of them, though every local account is in
#: ``everyone`` and ``localaccounts``. cowork's ``COMPUTED_GROUPS_ON_MACOS``
#: holds the same names.
COMPUTED_GROUPS_ON_MACOS = (
    "everyone",
    "localaccounts",
    "netaccounts",
    "authedusers",
    "interactusers",
    "netusers",
    "consoleusers",
)

#: The name services that list their accounts and groups whole: the local
#: files and systemd's own accounts. A directory service such as sss, ldap or
#: winbind lists only what it has cached, or nothing, by default. cowork's
#: ``LISTED_NAME_SERVICES`` holds the same names.
LISTED_NAME_SERVICES = frozenset({"files", "compat", "systemd", "altfiles", "extrausers", "db"})

_NSSWITCH_CONF = "/etc/nsswitch.conf"
_DSCL = "/usr/bin/dscl"
_TOOL_SECONDS = 10

#: dscl's read of the search path the Mac uses now (`search_path_nodes`).
#: ``SearchPath`` is the path of the policy in effect, the custom one or the
#: automatic one, while ``CSPSearchPath`` holds the custom path even where
#: the Mac runs the automatic policy (``SearchPolicy: NSPSearchPath``), which
#: adds a node DHCP names, such as an LDAP server's. cowork's
#: ``DSCL_SEARCH_PATH`` and cowork-server's ``_DSCL_SEARCH_PATH`` ask the
#: same key.
_DSCL_SEARCH_PATH = ("/Search", "-read", "/", "SearchPath")


class OtherMembers(Enum):
    """Whether a group has a member other than the user and the administrators (`AccountDirectory.other_members`)."""

    NONE = "none"
    SOME = "some"
    #: The group couldn't be listed, or its members can't all be named.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AccountDirectory:
    """The groups and the accounts in them, as `directory` read them.

    ``members`` holds, by group id, each group's listed members and every
    account whose primary group it is, by name, or None for a group whose
    members can't all be named, such as one with nested groups on macOS. A
    group missing from it could not be listed. ``administrators`` holds the
    names of every uid 0 account and of each member of an administrator
    group (`ADMINISTRATOR_GROUPS`), and ``administrator_uids`` their uids.
    """

    user: str
    members: Mapping[int, frozenset[str] | None]
    administrators: frozenset[str]
    administrator_uids: frozenset[int]

    def other_members(self, gid: int) -> OtherMembers:
        """Whether the group ``gid`` has a member other than the user and the administrators."""
        if gid not in self.members:
            return OtherMembers.UNKNOWN
        members = self.members[gid]
        if members is None:
            return OtherMembers.UNKNOWN
        if any(name != self.user and name not in self.administrators for name in members):
            return OtherMembers.SOME
        return OtherMembers.NONE


class Exposure(Enum):
    """Whether another account can write an entry (`exposure`)."""

    #: No other account can write it.
    NONE = "none"
    #: Another account owns it.
    OWNER = "another-owner"
    #: Its other-write bit is set, or its group-write bit is set and its
    #: group has a member other than the user and the administrators, or
    #: members that can't be read.
    WRITE_BITS = "write-bits"


@functools.lru_cache(maxsize=1)
def directory() -> AccountDirectory | None:
    """The account directory, read once per process (`_read_directory`), or None where it can't be read whole."""
    return _read_directory()


def is_administrator(uid: int) -> bool:
    """Whether the account ``uid`` can already act as root: uid 0, or an administrator (`AccountDirectory.administrator_uids`).

    Only uid 0 counts where the directory can't be read. The directory is
    read only for a uid other than 0.
    """
    if uid == 0:
        return True
    found = directory()
    return found is not None and uid in found.administrator_uids


def is_another_account(uid: int) -> bool:
    """Whether the account ``uid`` is neither the user, nor root, nor an administrator (`is_administrator`)."""
    return uid != os.getuid() and not is_administrator(uid)


def exposure(st: os.stat_result, *, compare_owner: bool = True) -> Exposure:
    """Whether another account can write the entry whose lstat is ``st``.

    It can when another account owns it (`is_another_account`), when its
    other-write bit is set, or when its group-write bit is set and its group
    has a member other than the user and the administrators, counting the
    group's listed members and every account whose primary group it is, or
    members that can't be read (`AccountDirectory.other_members`). A link's
    own mode means nothing, so a link counts only by its owner. The
    directory is read only for an owner other than the user and root, or
    for a group-writable entry.

    Without ``compare_owner``, for a filesystem that records no owner, where
    every entry reports the same foreign uid, only the mode bits count.
    """
    if compare_owner and is_another_account(st.st_uid):
        return Exposure.OWNER
    if stat.S_ISLNK(st.st_mode):
        return Exposure.NONE
    if st.st_mode & stat.S_IWOTH:
        return Exposure.WRITE_BITS
    if not st.st_mode & stat.S_IWGRP:
        return Exposure.NONE
    found = directory()
    others = OtherMembers.UNKNOWN if found is None else found.other_members(st.st_gid)
    return Exposure.NONE if others is OtherMembers.NONE else Exposure.WRITE_BITS


def _read_directory() -> AccountDirectory | None:
    """Read the account directory from the system: macOS by ``dscl``, Linux and other POSIX systems through the name services.

    None on Windows, and where the directory can't be read whole: a Mac that
    searches a directory beyond its local one, or whose search path dscl
    names no node of (`search_path_nodes`), a host that reads accounts or
    groups from a service that doesn't list them whole
    (`names_accounts_unlisted`), or a read that fails.
    """
    if sys.platform == "win32":
        return None
    try:
        import pwd

        user = pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        return None
    if sys.platform == "darwin":
        return _read_dscl(user=user)
    try:
        with open(_NSSWITCH_CONF, encoding="utf-8") as conf:
            nsswitch: str | None = conf.read()
    except FileNotFoundError:
        nsswitch = None
    except (OSError, UnicodeDecodeError):
        return None
    if nsswitch is not None and names_accounts_unlisted(nsswitch):
        return None
    return _read_name_services(user=user)


def names_accounts_unlisted(nsswitch: str) -> bool:
    """Whether ``/etc/nsswitch.conf``, whose text is ``nsswitch``, reads accounts or groups from a service outside `LISTED_NAME_SERVICES`.

    sssd with ``enumerate = false``, its default on a Linux host joined to
    Active Directory or LDAP, lists none of its accounts, so a local group
    may be the primary group of an account no listing shows. A bracketed
    action, such as ``[NOTFOUND=return]``, names no service. Without the
    file, glibc reads the local files, and musl, which has no name services,
    reads only those.
    """
    for line in nsswitch.splitlines():
        found = re.match(r"^\s*(passwd|group)\s*:(.*)$", line.split("#", 1)[0])
        if found is None:
            continue
        services = re.sub(r"\[[^\]]*\]", " ", found.group(2)).split()
        if any(service not in LISTED_NAME_SERVICES for service in services):
            return True
    return False


def _read_name_services(*, user: str) -> AccountDirectory | None:
    """The directory through the name services, as ``getent group`` and ``getent passwd`` read them."""
    import grp
    import pwd

    try:
        groups = [(entry.gr_name, entry.gr_gid, tuple(entry.gr_mem)) for entry in grp.getgrall()]
        accounts = [(entry.pw_name, entry.pw_uid, entry.pw_gid) for entry in pwd.getpwall()]
    except OSError:
        return None
    return build_directory(
        user=user,
        groups=groups,
        accounts=accounts,
        unnamed_groups=(),
        administrator_groups=ADMINISTRATOR_GROUPS.get(
            "linux" if sys.platform.startswith("linux") else sys.platform, ()
        ),
    )


def _read_dscl(*, user: str) -> AccountDirectory | None:
    """The directory from macOS's local node by ``dscl``; None when the search path in effect names no node, or names another directory node (`search_path_nodes`)."""
    search = _tool_output([_DSCL, *_DSCL_SEARCH_PATH])
    gids = _dscl_list("/Groups", "PrimaryGroupID")
    memberships = _dscl_list("/Groups", "GroupMembership")
    nested = _dscl_list("/Groups", "NestedGroups")
    primary = _dscl_list("/Users", "PrimaryGroupID")
    uids = _dscl_list("/Users", "UniqueID")
    if search is None or gids is None or memberships is None or nested is None or primary is None or uids is None:
        return None
    nodes = search_path_nodes(search)
    if not nodes or searches_another_directory(nodes):
        return None
    listed: dict[str, list[str]] = {}
    for name, *members in memberships:
        listed.setdefault(name, []).extend(members)
    groups = [(name, int(gid), tuple(listed.get(name, ()))) for name, gid, *_ in gids if _is_int(gid)]
    uid_of = {name: int(uid) for name, uid, *_ in uids if _is_int(uid)}
    accounts = [(name, uid_of[name], int(gid)) for name, gid, *_ in primary if _is_int(gid) and name in uid_of]
    unnamed = {fields[0] for fields in nested} | set(COMPUTED_GROUPS_ON_MACOS)
    return build_directory(
        user=user,
        groups=groups,
        accounts=accounts,
        unnamed_groups=tuple(sorted(unnamed)),
        administrator_groups=ADMINISTRATOR_GROUPS["darwin"],
    )


def search_path_nodes(output: str) -> tuple[str, ...]:
    """The directory nodes that ``dscl /Search -read / SearchPath`` (`_DSCL_SEARCH_PATH`) names in its output ``output``, in order; none where the output holds no ``SearchPath`` key.

    dscl writes a key's values on the key's line, after the key, or, where a
    value holds a space, such as ``/Active Directory/CORP/All Domains``, one
    value to a line below it, each such line starting with a space. Only the
    values of the ``SearchPath`` key count. dscl answers a key it doesn't
    hold with ``No such key: SearchPath`` and exit status 0, which names no
    node, so the caller can't tell which directory the Mac searches.
    """
    nodes: list[str] = []
    in_the_key = False
    for line in output.splitlines():
        if line.startswith(" "):
            if in_the_key and line.strip():
                nodes.append(line.strip())
            continue
        key, colon, values = line.partition(":")
        in_the_key = bool(colon) and key == "SearchPath"
        if in_the_key:
            nodes.extend(values.split())
    return tuple(nodes)


def searches_another_directory(nodes: Iterable[str]) -> bool:
    """Whether the search path's ``nodes`` (`search_path_nodes`) hold a directory node beyond the local ones, ``/Local/...`` and ``/BSD/...``.

    A Mac bound to Active Directory or LDAP, or one whose automatic policy
    takes an LDAP node from DHCP, searches such a node, whose accounts the
    local node doesn't list.
    """
    return any(not node.startswith(("/Local/", "/BSD/")) for node in nodes)


def build_directory(
    *,
    user: str,
    groups: list[tuple[str, int, tuple[str, ...]]],
    accounts: list[tuple[str, int, int]],
    unnamed_groups: tuple[str, ...],
    administrator_groups: tuple[str, ...],
) -> AccountDirectory:
    """The directory from its groups, as (name, gid, listed members), and its accounts, as (name, uid, primary gid).

    A gid that more than one group holds gets all their members. Each
    account joins its primary group's members, unless that group couldn't
    be listed. A group in ``unnamed_groups`` has members that can't all be
    named. The administrators are every uid 0 account and each member of a
    group in ``administrator_groups``.
    """
    gid_of: dict[str, int] = {}
    listed: dict[int, set[str] | None] = {}
    for name, gid, members in groups:
        gid_of[name] = gid
        known = listed.setdefault(gid, set())
        if known is not None:
            known.update(members)
    for name in unnamed_groups:
        if name in gid_of:
            listed[gid_of[name]] = None
    for name, _uid, gid in accounts:
        known = listed.get(gid)
        if known is not None:
            known.add(name)
    administrators = {name for name, uid, _gid in accounts if uid == 0} | {"root"}
    for group in administrator_groups:
        members = listed.get(gid_of[group]) if group in gid_of else None
        administrators.update(members or ())
    administrator_uids = frozenset({0, *(uid for name, uid, _gid in accounts if name in administrators)})
    return AccountDirectory(
        user=user,
        members={gid: None if names is None else frozenset(names) for gid, names in listed.items()},
        administrators=frozenset(administrators),
        administrator_uids=administrator_uids,
    )


def _is_int(text: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", text))


def _tool_output(argv: list[str]) -> str | None:
    """A tool's standard output, or None when it fails to run or exits with an error."""
    try:
        result = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=_TOOL_SECONDS, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _dscl_list(record_path: str, key: str) -> list[list[str]] | None:
    """``dscl . -list <record_path> <key>``'s lines: a record's name, then the key's values, split on blanks."""
    output = _tool_output([_DSCL, ".", "-list", record_path, key])
    if output is None:
        return None
    return [fields for fields in (line.split() for line in output.splitlines()) if fields]
