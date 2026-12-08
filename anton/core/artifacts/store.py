"""ArtifactStore — CRUD over the artifact folders under one artifacts root.

One folder per artifact. Each folder owns:
  - `metadata.json` — Pydantic-validated source of truth
  - `README.md`     — rendered from metadata, never authored by hand
  - The artifact's actual files (HTML, datasets, etc.)

Provenance accumulates across conversations: every turn that
touches files in the folder appends a `TurnEntry` (or upserts the
matching `ProvenanceEntry` for that conversation).

Slug naming follows the same convention as `projects_store.py`:
sanitize the name, suffix `-2` / `-3` / … on collision.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.backends.sandbox import ReadPolicy
from anton.utils.nofollow import make_dirs_nofollow, read_text_nofollow, replace_text_nofollow

from anton.core.artifacts.models import (
    ARTIFACT_DISPLAYS,
    ARTIFACT_ID_SLUG_PREFIX_LEN,
    ARTIFACT_TYPES,
    METADATA_SCHEMA_VERSION,
    Artifact,
    ArtifactDisplay,
    ArtifactType,
    DatasourceRef,
    FileEntry,
    ProvenanceEntry,
    TurnEntry,
    canonical_artifact_id,
)
# BACKEND_LOG_FILENAME is re-exported for backend_launcher and generate_artifact.
from anton.core.artifacts.internal_files import (
    BACKEND_LOG_FILENAME,
    GENERATION_INPUT_FILES,
    HOUSEKEEPING_DIRS,
    HOUSEKEEPING_FILES,
    METADATA_FILENAME,
    NON_CONTENT_NAMES,
    README_FILENAME,
    is_bytecode_name,
)

if TYPE_CHECKING:
    from anton.core.artifacts.staging import CheckoutResult, StagingArea


logger = logging.getLogger(__name__)


# `_reconcile` matches these file names against the whole relative path and
# `HOUSEKEEPING_DIRS` against its first component. The only difference from
# `iter_content_files` is a top-level directory named like a housekeeping file.
_EXCLUDED_FROM_FILES = HOUSEKEEPING_FILES | GENERATION_INPUT_FILES


def iter_content_files(folder: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield (path, lstat) for each regular file that is artifact content.

    Top-level `NON_CONTENT_NAMES` and Python bytecode at any depth
    (`is_bytecode_name`) are pruned without descending, and symlinks are
    never followed. An entry or directory that errors is skipped on its
    own; a missing `folder` yields nothing. Order is unspecified.

    Directories are told apart by the scan's own entry type, so only files
    cost a stat call (none at all on Windows, where the scan carries it).
    """
    stack = [(os.fspath(folder), True)]
    while stack:
        current, is_root = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            if is_root and entry.name in NON_CONTENT_NAMES:
                continue
            if is_bytecode_name(entry.name):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, False))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            yield Path(entry.path), st


# Same character whitelist projects_store uses — keeps slug shapes
# consistent across antontron's project names AND artifact slugs.
_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9._-]+")
_NAME_HYPHEN_RUNS = re.compile(r"-{2,}")
_NAME_MAX_LEN = 64
_NAME_FALLBACK = "untitled-artifact"

# Maximum turn-summary length stored in provenance. Long user
# prompts get truncated with an ellipsis; the full text always
# lives in the conversation history.
_SUMMARY_MAX = 240


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex


#: Width of the slug's id suffix, plus the hyphen joining it to the name. Every
#: slug ends in `-<id[:8]>` (see `create`) — the full id is too long to read in
#: a folder name — and the name is trimmed by this much so the whole slug still
#: respects `_NAME_MAX_LEN`.
_ID_SUFFIX_LEN = ARTIFACT_ID_SLUG_PREFIX_LEN + 1


_UNSET = object()


def _sanitize_slug(value: str, max_len: int = _NAME_MAX_LEN) -> str:
    """Map any name to a folder-safe slug.

    Always returns a non-empty string. Strange characters collapse
    to hyphens; runs are deduped; leading/trailing punctuation is
    stripped. Lowercased so the slug reads consistently (matters for
    case-insensitive filesystems on macOS / Windows).

    The whitelist is ASCII, so a name in a non-Latin script collapses
    entirely and falls back to `_NAME_FALLBACK` — every artifact a
    Russian- or Chinese-speaking user names gets the SAME base. That is
    why `create` appends an id rather than relying on the name to
    distinguish folders.
    """
    raw = (value or "").strip().lower()
    cleaned = _NAME_DISALLOWED.sub("-", raw)
    cleaned = _NAME_HYPHEN_RUNS.sub("-", cleaned)
    cleaned = cleaned.strip("-._")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-._")
    return cleaned or _NAME_FALLBACK


def _truncate_summary(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= _SUMMARY_MAX:
        return text
    return text[: _SUMMARY_MAX - 1].rstrip() + "…"


def _as_id(key: str) -> str | None:
    """`key` as an artifact id would be stored, or None if it cannot be one."""
    try:
        return canonical_artifact_id(key)
    except ValueError:
        return None


class ArtifactStore:
    """File-backed artifact store rooted at the artifacts folder it is given
    (`Workspace.artifacts_dir` in a session).

    Stateless beyond the root path — every method reads + writes the
    on-disk metadata.json directly, so concurrent calls (e.g. two
    chat sessions in the same workspace) Just Work as long as they
    don't race on the same artifact slug.
    """

    def __init__(
        self,
        root: Path | str,
        *,
        policy: ReadPolicy | None = None,
        read_only_slugs: Iterable[str] = (),
        staging: "StagingArea | None" = None,
    ) -> None:
        self._root = Path(root)
        self._policy = policy
        # Artifacts whose metadata.json and README.md a read must leave as
        # they are: they belong to someone else.
        self._read_only_slugs = frozenset(read_only_slugs)
        # With a staging area the shared root is read-only: new artifacts and
        # checked-out copies live in staging, and reads prefer the staged copy.
        self._staging = staging

    @property
    def staging(self) -> "StagingArea | None":
        return self._staging

    def _staged_key(self, slug: str) -> str | None:
        """`slug`'s folder name when this turn has a staged copy of it."""
        if self._staging is None:
            return None
        try:
            key = self._staging.key(slug)
        except ValueError:
            return None
        if not self._staging.is_marked(key):
            return None
        folder = self._staging.root / key
        # A marker whose folder a cell removed: reads go to the shared folder
        # until the next checkout starts over.
        return key if folder.is_dir() and not folder.is_symlink() else None

    def root_for(self, slug: str) -> tuple[Path, Path]:
        """(the root a nofollow helper must stay inside, the artifact's folder)."""
        key = self._staged_key(slug)
        if key is not None:
            return self._staging.root, self._staging.root / key
        return self._root, self.folder_for(slug)

    def iter_folders(self) -> Iterator[tuple[str, Path]]:
        """(slug, folder) of every artifact folder, the staged copy in place of
        the shared one. Raises OSError when the shared root cannot be listed."""
        staged: set[str] = set()
        if self._staging is not None:
            for key in self._staging.marked_slugs():
                folder = self._staging.root / key
                if folder.is_dir() and not folder.is_symlink():
                    staged.add(key)
                    yield key, folder
        if not self._root.is_dir():
            return
        for child in self._root.iterdir():
            # A dot name is never a slug: the server's `.commit-new-*` folders
            # exist only while a commit runs.
            if child.name in staged or child.name.startswith("."):
                continue
            try:
                is_dir = child.is_dir()
            except OSError:
                is_dir = True  # the caller's own stat names it unreadable
            if is_dir:
                yield child.name, child

    def checkout(self, slug: str) -> "CheckoutResult":
        """The folder to write `slug` into: its staged copy, made now if needed."""
        from anton.core.artifacts.staging import CheckoutRefused, CheckoutResult

        if self._staging is None:
            return CheckoutResult(self.folder_for(slug))
        try:
            key = self._staging.key(slug)
        except ValueError:
            raise CheckoutRefused("artifact_not_found", f"`{slug}` is not an artifact slug.") from None
        return self._staging.checkout(self._root / key, key)

    def discard(self, slug: str) -> None:
        """Drop `slug`'s staged copy; without staging, remove its folder."""
        if self._staging is not None:
            self._staging.discard(slug)
            return
        from anton.utils.nofollow import rmtree_nofollow

        rmtree_nofollow(self._root, self.folder_for(slug))

    def _writable_folder(self, slug: str) -> Path:
        return self.checkout(slug).folder if self._staging is not None else self.folder_for(slug)

    # ── Path helpers ────────────────────────────────────────────

    @property
    def root(self) -> Path:
        return self._root

    def ensure_root(self) -> Path:
        if self._policy is None:
            self._root.mkdir(parents=True, exist_ok=True)
        else:
            anchor, root = artifact_io_paths(self._root, self._policy)
            make_dirs_nofollow(anchor, root)
        return self._root

    def folder_for(self, slug: str) -> Path:
        key = self._staged_key(slug)
        if key is not None:
            return self._staging.root / key
        # `open`/`update` take the slug straight from tool input. Reject anything
        # that resolves outside the root (``..``, absolute, or symlink escape);
        # nested-but-contained paths are fine (create never emits them).
        candidate = (self._root / slug).resolve()
        root = self._root.resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(f"artifact slug escapes the workspace: {slug!r}")
        return self._root / slug

    def _io_folder(self, slug: str) -> tuple[Path, Path]:
        base, folder = self.root_for(slug)
        return self._io_paths(base, folder)

    def _io_paths(self, base: Path, folder: Path) -> tuple[Path, Path]:
        """(the root a nofollow helper stays inside, `folder`) where `base` is
        the shared root, or the staging root for a staged copy."""
        folder = folder.absolute()
        if self._policy is not None:
            anchor, folder = artifact_io_paths(folder, self._policy)
            _, store_root = artifact_io_paths(base, self._policy)
            folder.relative_to(store_root)
            return anchor, folder
        # A caller can configure the store itself through an alias, or name
        # the same artifact by an absolute path under the canonical root.
        root = base.absolute()
        return (root if folder.is_relative_to(root) else root.resolve()), folder

    def metadata_path(self, slug: str) -> Path:
        return self.folder_for(slug) / METADATA_FILENAME

    def readme_path(self, slug: str) -> Path:
        return self.folder_for(slug) / README_FILENAME

    # ── Slug uniqueness ─────────────────────────────────────────

    def _taken(self, slug: str) -> bool:
        if self.folder_for(slug).exists() or os.path.lexists(self._root / slug):
            return True
        return self._staging is not None and os.path.lexists(self._staging.root / slug)

    def _unique_slug(self, base: str) -> str:
        """Append `-2`, `-3`, … on collision. Mirrors
        `projects_store.unique_name` semantics.

        A backstop since `create` began ending every slug in a random id:
        it now fires only on an id collision within one store, and cannot
        help across stores (see `create`), which is why it is not the
        thing keeping slugs distinct.
        """
        if not self._taken(base):
            return base
        i = 2
        while True:
            candidate = f"{base}-{i}"
            if not self._taken(candidate):
                return candidate
            i += 1

    # ── CRUD ────────────────────────────────────────────────────

    def create(
        self,
        *,
        name: str,
        description: str,
        type: ArtifactType,
        primary: str | None = None,
        display: ArtifactDisplay | None = None,
    ) -> Artifact:
        """Create a fresh artifact folder + metadata.json + README.

        Slug is `<sanitised name>-<id[:8]>`, e.g. `sales-report-a1b2c3d4`.
        Returns the populated `Artifact`. The folder is empty other
        than the two metadata files — the agent writes its own
        files into it.

        The id prefix is IN the folder name, not just in metadata.json,
        because the name alone does not identify an artifact:

        * `_sanitize_slug`'s whitelist is ASCII, so every artifact named
          in a non-Latin script collapses to the same `untitled-artifact`
          base;
        * `_unique_slug`'s `-2`/`-3` counter only sees the store it is
          rooted at, and on the cloud deployment each conversation gets
          its own store (the agent's workspace is a conversation, not a
          project), so the counter restarts per conversation and two
          conversations happily produce the same folder name.

        Together those made `project + slug` — which is how cowork-server
        addresses an artifact once paths stop being usable — ambiguous in
        the common case rather than the rare one.

        Only NEW artifacts get the suffix; existing folders keep their
        slugs, so consumers still cannot assume every slug carries one.

        `primary` (optional) is the relative path of the artifact's
        entry-point file. The renderer reads this to decide what to
        open by default. Falls back to a heuristic when None.
        Stored as-is — we don't validate it against the (empty)
        folder at create time, since the agent is about to write
        the file in the next scratchpad cell.

        `display` (optional) is how the chat shows it: None for the usual
        card, "inline" for a page shown live inside the chat reply that is
        worth keeping or sharing, "widget" for one that collects the user's
        input in this conversation (no Share, not in the Artifacts list).
        """
        if display is not None and display not in ARTIFACT_DISPLAYS:
            raise ValueError(f"`display` must be one of {ARTIFACT_DISPLAYS} or None. Got: {display!r}.")
        self.ensure_root()
        # The id prefix is part of the slug, so the id has to exist before it.
        artifact_id = _new_id()
        slug_base = _sanitize_slug(name, max_len=_NAME_MAX_LEN - _ID_SUFFIX_LEN)
        slug = self._unique_slug(f"{slug_base}-{artifact_id[:ARTIFACT_ID_SLUG_PREFIX_LEN]}")
        now = _utc_now()
        artifact = Artifact(
            schemaVersion=METADATA_SCHEMA_VERSION,
            id=artifact_id,
            slug=slug,
            createdAt=now,
            updatedAt=now,
            # `slug_base`, not `slug`: this is the human-facing name, and it
            # surfaces as the card title wherever the UI falls back to it
            # (cowork-server's card_for_folder, the chat stream adapter). The
            # id belongs in the folder name, not on screen.
            name=name.strip() or slug_base,
            description=description.strip(),
            type=type,
            primary=(primary.strip() if isinstance(primary, str) and primary.strip() else None),
            display=display,
            files=[],
            provenance=[],
        )
        if self._staging is not None:
            folder = self._staging.root / slug
            self._staging.root.mkdir(parents=True, exist_ok=True)
            folder.mkdir(exist_ok=False)
            self._save(artifact, folder=folder)
            root, folder = self._io_paths(self._staging.root, folder)
            metadata = json.loads(read_text_nofollow(root, folder / METADATA_FILENAME))
            self._staging.begin_create(slug, metadata)
            return artifact
        self._save(artifact)
        return artifact

    def update(
        self,
        slug: str,
        *,
        primary: str | None = _UNSET,  # type: ignore[assignment]
        port: int | None = _UNSET,  # type: ignore[assignment]
        datasources: list[DatasourceRef] | None = _UNSET,  # type: ignore[assignment]
        type: ArtifactType | None = _UNSET,  # type: ignore[assignment]  # noqa: A002 (shadows builtin `type` — matches `create()`'s existing param name below)
        display: ArtifactDisplay | None = _UNSET,  # type: ignore[assignment]
    ) -> Artifact | None:
        """Update mutable agent-supplied fields on an existing artifact.

        Only fields explicitly passed are modified; omitted fields are
        left unchanged. Pass `primary=None` or `primary=""` to clear
        the entry-point pointer. Pass `port=None` to clear the port.
        Pass `datasources=[]` to clear the datasource list. Pass
        `display=None` to go back to the usual card. Turning a "widget" into
        "inline" (the user wants to keep or share it) is this metadata
        change alone; the slug and files stay.

        `type` is validated against `ARTIFACT_TYPES` after the slug is
        confirmed to exist, but before anything is mutated — Pydantic's
        `Artifact` model has no `validate_assignment`, so an invalid value
        assigned directly would write corrupt JSON that only fails on the
        *next* load. A missing slug always returns `None` regardless of
        `type`'s validity (checked first): `None` already means "slug not
        found", so a bad `type` on top of a missing slug must not escalate
        that into a `ValueError` — the two causes stay distinguishable by
        checking existence before validity.

        Returns the updated artifact, or None when the slug is missing.
        """
        artifact = self.read_metadata(slug)
        if artifact is None:
            return None
        if type is not _UNSET and type not in ARTIFACT_TYPES:
            raise ValueError(
                f"`type` must be one of {ARTIFACT_TYPES}. Got: {type!r}."
            )
        if display is not _UNSET and display is not None and display not in ARTIFACT_DISPLAYS:
            raise ValueError(
                f"`display` must be one of {ARTIFACT_DISPLAYS} or None. Got: {display!r}."
            )
        if primary is not _UNSET:
            artifact.primary = (
                primary.strip() if isinstance(primary, str) and primary.strip() else None
            )
        if port is not _UNSET:
            artifact.port = int(port) if port is not None else None
        if datasources is not _UNSET:
            artifact.datasources = list(datasources or [])
        if type is not _UNSET:
            artifact.type = type
        if display is not _UNSET:
            artifact.display = display
        artifact.updatedAt = _utc_now()
        self._save(artifact)
        return artifact

    def list(self) -> list[Artifact]:
        """Every artifact under the root, sorted by `updatedAt` desc.

        Folders without a valid `metadata.json` are skipped (they're
        either incomplete writes mid-flight or user-dropped folders
        the agent never claimed). A warning logs once so we notice
        if it happens repeatedly.
        """
        self.ensure_root()
        out: list[Artifact] = []
        for slug, _folder in self.iter_folders():
            artifact = self.read_metadata(slug)
            if artifact is not None:
                # Reconcile against disk so file counts are accurate even
                # though scratchpad writes bypass the store (see _reconcile_files).
                out.append(self._reconcile_files(artifact))
        out.sort(key=lambda a: a.updatedAt, reverse=True)
        return out

    def open(self, slug: str) -> Artifact | None:
        """Load an artifact by slug, reconciling `files[]` against disk.

        None when the folder doesn't exist or the metadata file is
        missing/corrupt. Reconciliation (see `_reconcile_files`) is what
        makes scratchpad-written files show up in `files[]` — the agent
        writes them directly to the folder, bypassing the store.
        """
        artifact = self.read_metadata(slug)
        if artifact is None:
            return None
        return self._reconcile_files(artifact)

    def find(self, keys: Iterable[str]) -> tuple[list[Artifact], list[str]]:
        """Artifacts whose slug or id equals one of `keys`, newest first, and
        the keys that matched nothing, in request order.

        Only the matches are reconciled against disk, so a lookup does not
        rewrite every artifact's metadata the way `list()` can.
        """
        wanted = list(dict.fromkeys(keys))
        found: dict[str, Artifact] = {}
        unmatched: list[str] = []
        for key in wanted:
            artifact = self.read_metadata(key) if key else None
            if artifact is None:
                unmatched.append(key)
            else:
                found[artifact.slug] = artifact
        # Only a key that parses as an id can match one; a mistyped slug must
        # not load every artifact's metadata.
        by_id: dict[str, list[str]] = {}
        for key in unmatched:
            artifact_id = _as_id(key)
            if artifact_id is not None:
                by_id.setdefault(artifact_id, []).append(key)
        if by_id:
            # A slug ends with `-<id[:8]>`, so the folders that do are loaded
            # first, and the scan stops once every id (unique in a store) has
            # its artifact.
            suffixes = tuple({f"-{artifact_id[:ARTIFACT_ID_SLUG_PREFIX_LEN]}" for artifact_id in by_id})
            children = sorted(
                (folder for _slug, folder in self.iter_folders()),
                key=lambda child: not child.name.endswith(suffixes),
            )
            matched: set[str] = set()
            pending = set(by_id)
            for child in children:
                if not pending:
                    break
                artifact = found.get(child.name) or self.read_metadata(child.name)
                if artifact is not None and artifact.id in pending:
                    pending.discard(artifact.id)
                    found.setdefault(artifact.slug, artifact)
                    matched.update(by_id[artifact.id])
            unmatched = [key for key in unmatched if key not in matched]
        result = [self._reconcile_files(artifact) for artifact in found.values()]
        result.sort(key=lambda a: a.updatedAt, reverse=True)
        return result, unmatched

    # ── Provenance + per-turn updates ───────────────────────────

    def record_turn(
        self,
        slug: str,
        *,
        conversation_id: str,
        conversation_title: str | None,
        turn_index: int,
        summary: str,
        files_touched: list[str],
    ) -> Artifact | None:
        """Append a turn to the artifact's provenance.

        Upserts the matching `ProvenanceEntry` for `conversation_id`:
        first call for a conversation creates the entry, subsequent
        calls within the same conversation append to its `turns[]`.
        Files are deduped per-turn (a turn that writes the same path
        twice still yields a single `files_touched` entry).

        Returns the updated artifact, or None when the slug is
        missing on disk.
        """
        artifact = self.read_metadata(slug)
        if artifact is None:
            return None
        prov_entry = next(
            (p for p in artifact.provenance if p.conversation == conversation_id),
            None,
        )
        if prov_entry is None:
            prov_entry = ProvenanceEntry(
                conversation=conversation_id,
                title=conversation_title,
                turns=[],
            )
            artifact.provenance.append(prov_entry)
        elif conversation_title and prov_entry.title != conversation_title:
            # Conversation got renamed since the last turn — keep
            # the latest title so the README stays current.
            prov_entry.title = conversation_title
        prov_entry.turns.append(
            TurnEntry(
                index=turn_index,
                timestamp=_utc_now(),
                summary=_truncate_summary(summary),
                files_touched=sorted(set(files_touched)),
            )
        )
        artifact.updatedAt = _utc_now()
        self._save(artifact)
        return artifact

    def rescan_files(self, slug: str) -> Artifact | None:
        """Reconcile `files[]` with what's actually on disk, by slug.

        Returns the (possibly refreshed) artifact, or None when the slug
        is missing. See `_reconcile_files` for the why.
        """
        artifact = self.read_metadata(slug)
        if artifact is None:
            return None
        return self._reconcile_files(artifact)

    def _reconcile_files(self, artifact: Artifact) -> Artifact:
        """Re-derive `files[]` from disk for an already-loaded artifact.

        Scratchpad code writes artifact files straight into the folder via
        plain ``open()``, bypassing the store — so without this, `files[]`
        stays frozen at whatever ``create()``/``update()`` last set (usually
        empty), and ``open()``/``list()`` report no files for artifacts that
        are fully written on disk. The agent then concludes the file is
        missing and burns turns in a recovery loop.

        Persists (and bumps ``updatedAt``) ONLY when the on-disk file set
        actually changed, so this is safe and cheap to call on every read —
        no metadata/README churn and no spurious ``updatedAt`` bumps when
        nothing moved. Skips everything in ``_EXCLUDED_FROM_FILES``: the
        store's own files, the backend log, and the generation pipeline's
        inputs (`prd.md` / `spec.md` / `openapi.json`) — the last group sits
        in the folder but is not what the user asked to be built, and listing
        it invites the agent to present a spec as a deliverable.
        Python bytecode (`is_bytecode_name`) is skipped at any depth.
        """
        folder = self.folder_for(artifact.slug)
        entries: list[FileEntry] = []
        for p in sorted(folder.rglob("*")):
            parts = p.relative_to(folder).parts
            # Before any stat: bytecode is dropped without touching the disk.
            if any(is_bytecode_name(part) for part in parts):
                continue
            if not p.is_file() or p.is_symlink():
                continue
            # POSIX separators regardless of platform: FileEntry.path is
            # persisted to metadata.json and compared against the stored
            # fingerprint, so a Windows-written artifact must not disagree
            # with the same artifact written anywhere else.
            rel = "/".join(parts)
            if rel in _EXCLUDED_FROM_FILES or parts[0] in HOUSEKEEPING_DIRS:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            mtime_iso = datetime.fromtimestamp(
                st.st_mtime, timezone.utc
            ).isoformat(timespec="seconds")
            entries.append(FileEntry(path=rel, bytes=st.st_size, modifiedAt=mtime_iso))

        def _fingerprint(files: list[FileEntry]) -> list[tuple]:
            return sorted((f.path, f.bytes, f.modifiedAt) for f in files)

        if _fingerprint(entries) == _fingerprint(artifact.files):
            return artifact  # nothing changed on disk — don't rewrite metadata

        artifact.files = entries
        if artifact.slug in self._read_only_slugs or (
            self._staging is not None and self._staged_key(artifact.slug) is None
        ):
            # The caller sees the files as they are on disk; the folder is not written.
            return artifact
        artifact.updatedAt = _utc_now()
        self._save(artifact)
        return artifact

    def render_readme(self, slug: str) -> str | None:
        """Re-render README.md from the current metadata. Returns the
        rendered text, or None when the slug is missing."""
        artifact = self.read_metadata(slug)
        if artifact is None:
            return None
        text = self._render_readme_text(artifact)
        self._writable_folder(slug)  # with staging: check the artifact out first
        root, folder = self._io_folder(artifact.slug)
        replace_text_nofollow(root, folder / README_FILENAME, text)
        return text

    # ── Internals ───────────────────────────────────────────────

    def _save(self, artifact: Artifact, *, folder: Path | None = None) -> None:
        """Atomic write of metadata.json + re-render of README.md. With staging
        a write goes into the staged copy, checked out first when needed."""
        if folder is None:
            self._writable_folder(artifact.slug)
            root, folder = self._io_folder(artifact.slug)
        else:
            root, folder = self._io_paths(self._staging.root, folder)
        replace_text_nofollow(
            root, folder / METADATA_FILENAME, artifact.model_dump_json(indent=2), create_parents=True,
        )
        replace_text_nofollow(root, folder / README_FILENAME, self._render_readme_text(artifact))

    def read_metadata(self, slug: str) -> Artifact | None:
        """The artifact's metadata as stored, without reconciling its file
        list, so nothing is rewritten; None when the slug escapes the store or
        the metadata is missing or does not parse.

        Its `slug` is the folder it was read from, not the stored value: a
        host that moves a task renames a colliding folder without rewriting
        its metadata, and `_save` writes to `folder_for(artifact.slug)`, so
        the stored value would send the next write into the other folder.
        The folder is named from resolved paths, the form `folder_for` checks
        containment in, so a slug that reaches it through another path form
        (an absolute path, or the real path of a root reached by a link)
        names it too."""
        try:
            root, folder = self._io_folder(slug)
            path = folder / METADATA_FILENAME
        except (ValueError, OSError):
            # Escaping slug → treat as "no such artifact" so open/update stay graceful.
            logger.warning("Rejected out-of-workspace artifact slug %r", slug)
            return None
        try:
            data = json.loads(read_text_nofollow(root, path))
            artifact = Artifact.model_validate(data)
        except FileNotFoundError:
            return None
        except Exception:
            logger.warning("Could not load artifact metadata at %s", path, exc_info=True)
            return None
        staged = self._staged_key(slug)
        if staged is not None:
            artifact.slug = staged
        else:
            store_root = artifact_io_paths(self._root, self._policy)[1] if self._policy is not None else root
            artifact.slug = Path(os.path.normpath(folder)).relative_to(store_root).as_posix()
        return artifact

    @staticmethod
    def _render_readme_text(artifact: Artifact) -> str:
        """Render the human-readable README from the metadata.

        Format mirrors what we agreed in the design — title, type +
        file-count line, description paragraph, file list, then a
        provenance section grouped by conversation. The rendering is
        purely deterministic (no LLM) so a re-render is idempotent
        as long as the metadata didn't change.
        """
        lines: list[str] = []
        lines.append(f"# {artifact.name}")
        file_count = len(artifact.files)
        meta_line = f"*{artifact.type} · {file_count} file{'s' if file_count != 1 else ''} · last updated {artifact.updatedAt}*"
        lines.append(meta_line)
        lines.append("")
        if artifact.description:
            lines.append(artifact.description)
            lines.append("")
        if artifact.files:
            lines.append("## Files")
            for f in artifact.files:
                size_kb = max(1, round(f.bytes / 1024))
                lines.append(f"- `{f.path}` ({size_kb} KB)")
            lines.append("")
        if artifact.datasources:
            lines.append("## Data sources")
            for d in artifact.datasources:
                lines.append(f"- `{d.slug}` ({d.engine}) — env prefix `{d.env_prefix}`")
            lines.append("")
        if artifact.provenance:
            lines.append("## Provenance")
            for entry in artifact.provenance:
                title = entry.title or entry.conversation
                lines.append(f"**Conversation: {title}**")
                for turn in entry.turns:
                    lines.append(f"- Turn {turn.index} — {turn.summary}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"
