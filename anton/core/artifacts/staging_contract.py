"""Names and limits of a conversation's artifact staging folder.

When the project's shared artifacts folder is read-only for a cloud turn, the
turn creates new artifacts in `<workspace>/.anton/artifact-staging/<slug>/`,
and cowork-server moves them into the shared folder when the turn ends.
cowork-server imports this module, so a value here changes the server too.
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

# One staged artifact.
COMMIT_MAX_FILES = 5000
COMMIT_MAX_BYTES = 1 << 30
COMMIT_MAX_DEPTH = 32

# One pass of the server's move, which takes the conversation's lock file.
ADOPT_LOCK_NAME = ".adopt.lock"
ADOPT_LOCK_STALE_S = 600
ADOPT_MAX_SLUGS = 50
ADOPT_MAX_BYTES = 2 << 30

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
    """Whether a path inside an artifact folder never moves from staging to the shared folder."""
    if not parts:
        return False
    return parts[0] in COMMIT_PROTECTED_NAMES or any(is_bytecode_name(part) for part in parts)


# The server's `is_child_name` rule, plus valid UTF-8: a lone surrogate from an
# undecodable file name cannot be encoded.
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
