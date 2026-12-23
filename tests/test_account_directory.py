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

if sys.platform == "win32":
    pytest.skip("POSIX accounts", allow_module_level=True)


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
    ("output", "nodes", "another"),
    [
        ("SearchPath:\n /Local/Default\n", ("/Local/Default",), False),
        ("SearchPath: /Local/Default /BSD/local\n", ("/Local/Default", "/BSD/local"), False),
        (
            "SearchPath:\n /Local/Default\n /Active Directory/CORP/All Domains\n",
            ("/Local/Default", "/Active Directory/CORP/All Domains"),
            True,
        ),
        (
            "SearchPath: /Local/Default /LDAPv3/ldap.example.test\n",
            ("/Local/Default", "/LDAPv3/ldap.example.test"),
            True,
        ),
        ("CSPSearchPath: /Local/Default\nSearchPath: /Local/Default /LDAPv3/dhcp.example.test\n", None, True),
        ("No such key: SearchPath\n", (), False),
        ("CSPSearchPath: /Local/Default\n", (), False),
    ],
    ids=["local", "local-and-bsd", "active-directory", "ldap", "only-the-searchpath-key", "no-such-key", "another-key"],
)
def test_a_mac_that_searches_another_directory_has_accounts_its_local_node_doesnt_list(output, nodes, another):
    """Only the values of the ``SearchPath`` key name the nodes the Mac searches, one to a line where one holds a space."""
    found = directory_module.search_path_nodes(output)

    if nodes is not None:
        assert found == nodes
    assert searches_another_directory(found) is another


#: dscl's answers for a Mac whose own directory lists alice, carol and bob,
#: by the arguments after ``dscl``, but for the search path's key.
_DSCL_LISTS = {
    (".", "-list", "/Groups", "PrimaryGroupID"): "admin 80\nstaff 20\nteam 10\nnested 11\neveryone 12\n",
    (".", "-list", "/Groups", "GroupMembership"): "admin root carol\nteam alice bob\n",
    (".", "-list", "/Groups", "NestedGroups"): "nested ABCDEFAB-CDEF-ABCD-EFAB-CDEF00000050\n",
    (".", "-list", "/Users", "PrimaryGroupID"): "root 0\nalice 20\ncarol 20\nbob 20\n",
    (".", "-list", "/Users", "UniqueID"): "root 0\nalice 501\ncarol 502\nbob 503\n",
}


def test_the_local_directory_on_macos_is_read_from_dscl(monkeypatch):
    """dscl lists names then values; a group in NestedGroups, and each group macOS computes, has unknown members.

    The stand-in answers only the ``SearchPath`` key of the search path,
    the path of the policy in effect, so a reader that asks another key,
    such as ``CSPSearchPath``, gets no answer and reads no directory.
    """
    outputs = {
        ("/Search", "-read", "/", "SearchPath"): "SearchPath:\n /Local/Default\n",
        **_DSCL_LISTS,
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


def test_a_mac_on_the_automatic_search_policy_with_an_ldap_node_from_dhcp_reads_no_directory(monkeypatch):
    """A Mac on the automatic policy (``SearchPolicy: NSPSearchPath``) keeps its custom path, ``/Local/Default`` alone, in ``CSPSearchPath``, while the path in effect adds an LDAP node DHCP named.

    The reader asked ``CSPSearchPath``, so it took the local directory for
    the whole one and missed that node's accounts in a local group: a
    group-writable entry whose group holds one of them counted as no other
    account's. It now asks ``SearchPath``, finds the LDAP node, and reads
    no directory, so such an entry counts as open to another account.
    """
    outputs = {
        ("/Search", "-read", "/", "CSPSearchPath"): "CSPSearchPath: /Local/Default\n",
        ("/Search", "-read", "/", "SearchPath"): "SearchPath: /Local/Default /LDAPv3/dhcp.example.test\n",
        ("/Search", "-read", "/", "SearchPolicy"): "SearchPolicy: dsAttrTypeStandard:NSPSearchPath\n",
        **_DSCL_LISTS,
    }
    monkeypatch.setattr(directory_module, "_tool_output", lambda argv: outputs.get(tuple(argv[1:])))

    assert directory_module._read_dscl(user="alice") is None


def test_a_dscl_answer_that_names_no_search_path_node_reads_no_directory(monkeypatch):
    """dscl answers a key it doesn't hold with ``No such key: <key>`` and exit status 0.

    The reader found no node beyond the local ones in that answer and took
    the local directory for the whole one. An answer that names no node
    can't tell which directory the Mac searches, so it now reads none.
    """

    def tool_output(argv: list[str]) -> str | None:
        if tuple(argv[1:4]) == ("/Search", "-read", "/"):
            return f"No such key: {argv[4]}\n"
        return _DSCL_LISTS.get(tuple(argv[1:]))

    monkeypatch.setattr(directory_module, "_tool_output", tool_output)

    assert directory_module._read_dscl(user="alice") is None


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
        members={10: {"USER", "an-admin"}, 40: {"USER", "someone"}},
        administrators={"an-admin"},
        administrator_uids={7777},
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


@pytest.mark.parametrize("service", ["files", "sss"])
def test_a_local_directory_is_used_only_when_the_service_enumerates_accounts(tmp_path, monkeypatch, service):
    import grp
    import pwd
    from types import SimpleNamespace

    config = tmp_path / "nsswitch.conf"
    config.write_text(f"passwd: {service}\ngroup: {service}\n")
    monkeypatch.setattr(directory_module, "_NSSWITCH_CONF", config)
    monkeypatch.setattr(sys, "platform", "linux")
    user = SimpleNamespace(pw_name="alice", pw_uid=501, pw_gid=20)
    root = SimpleNamespace(pw_name="root", pw_uid=0, pw_gid=0)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: user)
    monkeypatch.setattr(pwd, "getpwall", lambda: [user, root])
    monkeypatch.setattr(grp, "getgrall", lambda: [SimpleNamespace(gr_name="staff", gr_gid=20, gr_mem=[])])

    found = _host_read_directory()

    if service == "sss":
        assert found is None
    else:
        assert found is not None and found.user == "alice"
        assert found.members[20] == {"alice"}
        assert 0 in found.administrator_uids and "root" in found.administrators
