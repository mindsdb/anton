"""Names and limits anton and cowork-server share for the artifact staging folder."""
from __future__ import annotations

import pytest

from anton.core.artifacts import staging_contract as contract


@pytest.mark.parametrize("parts", [
    (".revisions",), (".revisions", "journal.jsonl"), (".published.json",),
    (".state_manifest.published.json",), ("draft-review.json",), (".anton_state.db",),
    (".anton_state.db-wal",), (".anton_state.db-shm",), ("backend.log",),
    ("__pycache__", "x.pyc"), ("pkg", "__pycache__", "m.cpython-313.pyc"), ("pkg", "m.pyc"),
])
def test_protected_names_are_never_carried(parts):
    assert contract.is_commit_protected(parts)


@pytest.mark.parametrize("parts", [
    ("index.html",), ("metadata.json",), ("README.md",), ("data", "backend.log"),
    ("static", ".revisions"), ("state.json",),
])
def test_content_and_store_files_are_carried(parts):
    assert not contract.is_commit_protected(parts)


def test_an_empty_path_is_not_protected():
    assert not contract.is_commit_protected(())


def test_the_contract_values_match_the_server_side():
    assert contract.STAGING_RELPATH == ".anton/artifact-staging"
    assert (contract.COMMIT_MAX_FILES, contract.COMMIT_MAX_BYTES, contract.COMMIT_MAX_DEPTH) == (5000, 1 << 30, 32)
    assert (contract.ADOPT_LOCK_NAME, contract.ADOPT_LOCK_STALE_S) == (".adopt.lock", 600)
    assert (contract.ADOPT_MAX_SLUGS, contract.ADOPT_MAX_BYTES) == (50, 2 << 30)
    assert contract.MAX_RELPATH_BYTES == 4096


@pytest.mark.parametrize("name", [
    "MANIFEST_DIRNAME", "BASE_DIRNAME", "COMMITTED_DIRNAME", "CHECKOUT_TMP_PREFIX", "MARKER_SAVED",
    "BASE_KIND_CREATE", "BASE_KIND_CHECKOUT", "STATE_FORMAT_VERSION", "STATE_FILE_MAX_BYTES",
    "COMMIT_TOOL_NAME", "COMMIT_MAX_SLUGS", "COMMIT_MAX_CALL_BYTES", "COMMIT_TIMEOUT_S",
    "STAGING_ACK_PHASE", "STAGING_ENV", "DOC_FILENAME",
])
def test_the_commit_protocol_names_are_gone(name):
    assert not hasattr(contract, name)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b", "a\x00b", "bad\udcff"])
def test_names_the_server_refuses_are_not_transportable(name):
    assert not contract.is_transportable_name(name)


@pytest.mark.parametrize("name", ["index.html", ".hidden", "Отчёт.csv", "a b"])
def test_ordinary_names_are_transportable(name):
    assert contract.is_transportable_name(name)


def test_a_path_too_long_for_the_server_is_not_transportable():
    assert contract.is_transportable_path(("data", "x.csv"))
    assert not contract.is_transportable_path(("d" * 250,) * 17)
