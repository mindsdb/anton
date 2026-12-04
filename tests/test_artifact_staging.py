"""The conversation's artifact staging area: names, layout, checkout and change lists."""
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


def test_the_contract_values_match_the_server_side():
    assert contract.STAGING_RELPATH == ".anton/artifact-staging"
    assert (contract.MANIFEST_DIRNAME, contract.BASE_DIRNAME, contract.COMMITTED_DIRNAME) == (
        ".manifest", ".base", ".committed")
    assert contract.CHECKOUT_TMP_PREFIX == ".checkout-"
    assert contract.MARKER_SAVED == "saved"
    assert (contract.BASE_KIND_CREATE, contract.BASE_KIND_CHECKOUT) == ("create", "checkout")
    assert contract.STATE_FORMAT_VERSION == 1
    assert (contract.COMMIT_MAX_FILES, contract.COMMIT_MAX_BYTES, contract.COMMIT_MAX_DEPTH) == (5000, 1 << 30, 32)
    assert contract.STATE_FILE_MAX_BYTES == 4 * 1024 * 1024
    assert contract.COMMIT_TOOL_NAME == "commit_artifacts"
    assert (contract.COMMIT_MAX_SLUGS, contract.COMMIT_MAX_CALL_BYTES, contract.COMMIT_TIMEOUT_S) == (
        50, 256 * 1024, 60.0)
    assert contract.STAGING_ACK_PHASE == "artifact_staging"
    assert contract.DOC_FILENAME == "doc.cdoc.json"
    assert contract.STAGING_ENV == "ANTON_CLOUD_ARTIFACTS_STAGING"
    assert contract.MAX_RELPATH_BYTES == 4096


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b", "a\x00b", "bad\udcff"])
def test_names_the_server_refuses_are_not_transportable(name):
    assert not contract.is_transportable_name(name)


@pytest.mark.parametrize("name", ["index.html", ".hidden", "Отчёт.csv", "a b"])
def test_ordinary_names_are_transportable(name):
    assert contract.is_transportable_name(name)


def test_a_path_too_long_for_the_server_is_not_transportable():
    assert contract.is_transportable_path(("data", "x.csv"))
    assert not contract.is_transportable_path(("d" * 250,) * 17)
