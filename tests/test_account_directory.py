"""Who counts as an administrator, and who else is in a group, as `anton.utils.account_directory` reads them.

cowork's ``readAccountDirectory`` and ``otherMembers`` read the same sources
and treat the same cases as unknown; the cases here follow theirs.
"""

from __future__ import annotations

import os
import stat
import sys

import pytest

from anton.utils import account_directory as directory_module
from anton.utils.account_directory import (
    AccountDirectory,
    Exposure,
    OtherMembers,
    build_directory,
    exposure,
    names_accounts_unlisted,
    searches_another_directory,
)
from anton.utils.account_directory import _read_directory as _host_read_directory

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX accounts")


def _directory(**overrides) -> AccountDirectory:
    """Groups 10 (alice and an administrator), 20 (alice alone, as her primary group) and 80 (admin)."""
    options = {
        "user": "alice",
        "groups": [("team", 10, ("alice", "carol")), ("alice", 20, ()), ("admin", 80, ("carol",))],
        "accounts": [("root", 0, 0), ("alice", 501, 20), ("carol", 502, 80), ("bob", 503, 30)],
        "unnamed_groups": (),
        "administrator_groups": ("admin",),
    }
    return build_directory(**{**options, **overrides})


def test_a_groups_members_are_its_listed_ones_and_each_account_whose_primary_group_it_is():
    directory = _directory()

    assert directory.members[10] == frozenset({"alice", "carol"})
    assert directory.members[20] == frozenset({"alice"})
    assert directory.administrators == frozenset({"root", "carol"})
    assert directory.administrator_uids == frozenset({0, 502})


def test_a_primary_group_with_no_group_entry_cannot_be_listed():
    """bob's primary group 30 has no entry of its own, so who else is in it is unknown."""
    assert _directory().other_members(30) is OtherMembers.UNKNOWN


@pytest.mark.parametrize(
    ("gid", "others"),
    [(10, OtherMembers.NONE), (20, OtherMembers.NONE), (80, OtherMembers.NONE), (99, OtherMembers.UNKNOWN)],
)
def test_the_user_and_the_administrators_are_no_other_members(gid, others):
    assert _directory().other_members(gid) is others


def test_a_member_beside_the_user_and_the_administrators_is_another():
    directory = _directory(groups=[("team", 10, ("alice", "bob"))])

    assert directory.other_members(10) is OtherMembers.SOME


def test_a_group_whose_members_the_system_computes_has_unknown_members():
    directory = _directory(unnamed_groups=("team",))

    assert directory.other_members(10) is OtherMembers.UNKNOWN


def test_groups_that_share_a_gid_share_their_members():
    directory = _directory(groups=[("team", 10, ("alice",)), ("team-alias", 10, ("bob",))])

    assert directory.other_members(10) is OtherMembers.SOME


def test_every_uid_0_account_counts_as_root():
    directory = _directory(accounts=[("root", 0, 0), ("toor", 0, 0), ("alice", 501, 20)])

    assert {"root", "toor"} <= directory.administrators


@pytest.mark.parametrize(
    ("nsswitch", "unlisted"),
    [
        ("passwd: files systemd\ngroup: files systemd\n", False),
        ("passwd: compat\ngroup: files [NOTFOUND=return] db\n", False),
        ("passwd: files sss\ngroup: files sss\n", True),
        ("passwd: files\ngroup: files ldap\n", True),
        ("# group: files ldap\nhosts: files dns mdns4\n", False),
    ],
    ids=["files-and-systemd", "bracketed-action", "sss", "ldap-groups", "comment-and-other-databases"],
)
def test_a_name_service_that_may_not_list_its_accounts_makes_the_directory_unknown(nsswitch, unlisted):
    assert names_accounts_unlisted(nsswitch) is unlisted


@pytest.mark.parametrize(
    ("search_path", "another"),
    [
        ("CSPSearchPath:\n /Local/Default\n", False),
        ("CSPSearchPath: /Local/Default /BSD/local\n", False),
        ("CSPSearchPath:\n /Local/Default\n /Active Directory/CORP/All Domains\n", True),
        ("CSPSearchPath: /Local/Default /LDAPv3/ldap.example.test\n", True),
    ],
)
def test_a_mac_that_searches_another_directory_has_accounts_its_local_node_doesnt_list(search_path, another):
    assert searches_another_directory(search_path) is another


def test_the_local_directory_on_macos_is_read_from_dscl(monkeypatch):
    """dscl lists names then values; a group in NestedGroups, and each group macOS computes, has unknown members."""
    outputs = {
        ("/Search", "-read", "/", "CSPSearchPath"): "CSPSearchPath:\n /Local/Default\n",
        (".", "-list", "/Groups", "PrimaryGroupID"): "admin 80\nstaff 20\nteam 10\nnested 11\neveryone 12\n",
        (".", "-list", "/Groups", "GroupMembership"): "admin root carol\nteam alice bob\n",
        (".", "-list", "/Groups", "NestedGroups"): "nested ABCDEFAB-CDEF-ABCD-EFAB-CDEF00000050\n",
        (".", "-list", "/Users", "PrimaryGroupID"): "root 0\nalice 20\ncarol 20\nbob 20\n",
        (".", "-list", "/Users", "UniqueID"): "root 0\nalice 501\ncarol 502\nbob 503\n",
    }
    monkeypatch.setattr(directory_module, "_tool_output", lambda argv: outputs.get(tuple(argv[1:])))

    directory = directory_module._read_dscl(user="alice")

    assert directory is not None
    assert directory.administrators == frozenset({"root", "carol"})
    assert directory.administrator_uids == frozenset({0, 502})
    assert directory.other_members(10) is OtherMembers.SOME
    assert directory.other_members(20) is OtherMembers.SOME
    assert directory.other_members(11) is OtherMembers.UNKNOWN
    assert directory.other_members(12) is OtherMembers.UNKNOWN


def test_a_dscl_read_that_fails_makes_the_directory_unknown(monkeypatch):
    monkeypatch.setattr(directory_module, "_tool_output", lambda argv: None)

    assert directory_module._read_dscl(user="alice") is None


def _st(*, mode: int, uid: int, gid: int = 10) -> os.stat_result:
    return os.stat_result((mode, 1, 1, 1, uid, gid, 0, 0, 0, 0))


@pytest.mark.parametrize(
    ("entry", "found"),
    [
        (dict(mode=stat.S_IFREG | 0o644, uid=os.getuid() + 1), Exposure.OWNER),
        (dict(mode=stat.S_IFREG | 0o644, uid=7777), Exposure.NONE),
        (dict(mode=stat.S_IFLNK | 0o777, uid=0), Exposure.NONE),
        (dict(mode=stat.S_IFLNK | 0o777, uid=os.getuid() + 1), Exposure.OWNER),
        (dict(mode=stat.S_IFREG | 0o646, uid=0), Exposure.WRITE_BITS),
        (dict(mode=stat.S_IFREG | 0o664, uid=0, gid=10), Exposure.NONE),
        (dict(mode=stat.S_IFREG | 0o664, uid=0, gid=40), Exposure.WRITE_BITS),
        (dict(mode=stat.S_IFREG | 0o664, uid=0, gid=99), Exposure.WRITE_BITS),
    ],
    ids=[
        "another-account-owns-it",
        "an-administrator-owns-it",
        "roots-link",
        "another-accounts-link",
        "others-can-write",
        "group-of-the-user-and-administrators",
        "group-with-another-member",
        "group-unknown",
    ],
)
def test_an_entry_is_exposed_only_when_another_account_can_write_it(account_directory, entry, found):
    account_directory(
        members={10: {"USER", "an-admin"}, 40: {"USER", "someone"}}, administrators={"an-admin"}, administrator_uids={7777}
    )

    assert exposure(_st(**entry)) is found


def test_without_a_directory_only_uid_0_is_root_and_every_group_writable_entry_is_exposed():
    assert exposure(_st(mode=stat.S_IFREG | 0o644, uid=7777)) is Exposure.OWNER
    assert exposure(_st(mode=stat.S_IFREG | 0o664, uid=0, gid=10)) is Exposure.WRITE_BITS


def test_on_a_filesystem_that_records_no_owner_only_the_bits_count():
    entry = _st(mode=stat.S_IFREG | 0o644, uid=os.getuid() + 1)

    assert exposure(entry, compare_owner=False) is Exposure.NONE


def test_the_directory_is_read_once_and_only_when_a_check_needs_it(monkeypatch):
    reads: list[int] = []
    monkeypatch.setattr(directory_module, "_read_directory", lambda: reads.append(1))
    directory_module.directory.cache_clear()

    exposure(_st(mode=stat.S_IFREG | 0o644, uid=0))
    exposure(_st(mode=stat.S_IFREG | 0o644, uid=os.getuid()))
    assert reads == []
    exposure(_st(mode=stat.S_IFREG | 0o664, uid=0))
    exposure(_st(mode=stat.S_IFREG | 0o644, uid=os.getuid() + 1))
    assert reads == [1]


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") or sys.platform == "darwin"), reason="reads macOS's dscl or Linux's name services"
)
def test_the_hosts_own_directory_reads_the_user_in_their_group_and_root_as_an_administrator():
    """The suite reads no host directory (`_no_host_account_directory`), so this case alone runs the real read.

    It reads dscl on macOS, and /etc/nsswitch.conf and the name services on
    Linux. A read that fails there, or a slip in its parse, would leave
    every real run with no directory: every group-writable entry would then
    count as open to another account, under a umask of 002 too. The
    reader was taken before the suite's fixture replaced it.
    """
    import pwd

    found = _host_read_directory()

    assert found is not None
    assert found.user == pwd.getpwuid(os.getuid()).pw_name
    members = found.members.get(os.getgid())
    assert members is not None and found.user in members
    assert 0 in found.administrator_uids and "root" in found.administrators
