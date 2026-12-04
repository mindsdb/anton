"""Names, limits and protected files of a conversation's artifact staging area.

A cloud turn writes artifacts into `<workspace>/.anton/artifact-staging/`, and
cowork-server moves them into the project's shared artifacts folder after it
checks who may write there. Both sides read this module: cowork-server imports
it, so a value here changes the server too. Limits may only grow, and on the
server first, or a checkout would accept a folder the server then refuses.
"""

from __future__ import annotations

from collections.abc import Sequence

from anton.core.artifacts.internal_files import (
    BACKEND_LOG_FILENAME,
    PUBLISHED_FILENAME,
    REVISIONS_DIRNAME,
    STATE_DB_FILENAME,
    STATE_SNAPSHOT_FILENAME,
    is_bytecode_name,
)

STAGING_RELPATH = ".anton/artifact-staging"
MANIFEST_DIRNAME = ".manifest"
BASE_DIRNAME = ".base"
COMMITTED_DIRNAME = ".committed"
CHECKOUT_TMP_PREFIX = ".checkout-"
MARKER_SAVED = "saved"

BASE_KIND_CREATE = "create"
BASE_KIND_CHECKOUT = "checkout"
STATE_FORMAT_VERSION = 1

COMMIT_MAX_FILES = 5000
COMMIT_MAX_BYTES = 1 << 30
COMMIT_MAX_DEPTH = 32
STATE_FILE_MAX_BYTES = 4 * 1024 * 1024

COMMIT_TOOL_NAME = "commit_artifacts"
COMMIT_MAX_SLUGS = 50
COMMIT_MAX_CALL_BYTES = 256 * 1024
COMMIT_TIMEOUT_S = 60.0

STAGING_ACK_PHASE = "artifact_staging"
# The pod process learns its staging folder from this variable.
STAGING_ENV = "ANTON_CLOUD_ARTIFACTS_STAGING"

# A Docs document: the server's doc tools change it in the shared folder, so a
# staged copy would go stale after every edit.
DOC_FILENAME = "doc.cdoc.json"
DRAFT_REVIEW_FILENAME = "draft-review.json"

# Matched against the first component of a path inside an artifact folder.
COMMIT_PROTECTED_NAMES = frozenset({
    REVISIONS_DIRNAME,
    PUBLISHED_FILENAME,
    STATE_SNAPSHOT_FILENAME,
    DRAFT_REVIEW_FILENAME,
    STATE_DB_FILENAME,
    f"{STATE_DB_FILENAME}-wal",
    f"{STATE_DB_FILENAME}-shm",
    BACKEND_LOG_FILENAME,
})


def is_commit_protected(parts: Sequence[str]) -> bool:
    """Whether a path inside an artifact folder never moves between staging and the shared folder."""
    if not parts:
        return False
    return parts[0] in COMMIT_PROTECTED_NAMES or any(is_bytecode_name(part) for part in parts)


# The server refuses a whole base for one path it cannot take, so anton never
# writes or sends such a path: the same rule as the server's `is_child_name`,
# plus valid UTF-8 (a lone surrogate from an undecodable file name cannot be encoded).
MAX_RELPATH_BYTES = 4096


def is_transportable_name(name: str) -> bool:
    if not name or name in (".", "..") or any(ch in name for ch in ("/", "\\", "\x00")):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def is_transportable_path(parts: Sequence[str]) -> bool:
    return (
        all(is_transportable_name(part) for part in parts)
        and len("/".join(parts).encode("utf-8")) <= MAX_RELPATH_BYTES
    )
