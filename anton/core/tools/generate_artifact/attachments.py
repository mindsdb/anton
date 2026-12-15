"""Files the user attached to the conversation, carried into the pipeline.

Without this module the pipeline could not see them at all: the paths
an upload gets (`.cowork/files/<uuid>/<name>` in the app, `.anton/uploads/`
for a CLI paste) live only in the outer conversation, and the html-app task
forbids referencing any other file of the artifact. A request over "this CSV"
or "put my logo on it" had no path into the run.

Two kinds, handled differently:

- DATA files (csv, json, xlsx, ...) are read where every other source is
  read — by the gathering step, in the scratchpad, from the absolute path
  this module lists in the kickoff. Their content reaches the generators the
  usual way, as `## Data` notes. They are never copied into the artifact:
  an html-app embeds the aggregated data, and a published copy of the raw
  file would be dead weight (or worse, more than the user meant to share).
- ASSETS (images, fonts, anything else) are copied into the artifact folder
  by the orchestrator right before generation — `static/` for a fullstack
  app, the root for an html-app — and the generators are told the relative
  name to reference. The copy is a deterministic step, not a model action:
  a model cannot emit a binary file, and base64 in a reply is exactly the
  size problem the write protocol exists to avoid.

Which paths are accepted is decided here too, and strictly: the path comes
from the calling model, and a wrong one is not a failed run but a leak. A
path like `.anton/.env` has no data suffix, so without a fence it would be
copied into the artifact folder and published with it; `.anton/secrets.json`
would be read by the gathering step and its content carried into the PRD.
`accept_reason` below says what qualifies — an upload the host staged, or a
plain file inside the workspace outside any dot-directory. `resolve_attachments`
also takes a file inside a folder anton manages (`owned_roots`: the artifacts
root), so an image `generate_image` saved as an artifact can go into a page.
Everything else is dropped with the reason, for both kinds of file.
"""

from __future__ import annotations

import base64
import errno
import mimetypes
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.artifacts.render_check import MAX_PAGE_BYTES
from anton.core.artifacts.staging import owned_artifact_roots
from anton.core.tools import file_access
from anton.utils.nofollow import (
    make_dirs_nofollow,
    opened_dir_nofollow,
    read_bytes_nofollow,
    relative_parts,
    replace_bytes_nofollow,
)

if TYPE_CHECKING:
    from anton.core.artifacts.style_reference import StyleReference
    from anton.core.backends.sandbox import ReadPolicy

# Suffixes the gathering step reads as data rather than ships as an asset.
DATA_SUFFIXES: frozenset[str] = frozenset({
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls", ".parquet",
    ".txt", ".md",
})

# An asset above this is not copied: the artifact folder is what gets
# published, and the browser gate loads the page from disk in 8 seconds.
ASSET_MAX_BYTES = 15 * 1024 * 1024
# The single-file page carries each asset inside it as a base64 `data:` URI,
# a third larger than the file, and the render check loads a page of at most
# `MAX_PAGE_BYTES`. The URIs of one page may take this much of it; the rest
# is left for the page's own markup, script and data.
EMBED_MAX_BYTES = MAX_PAGE_BYTES - 2 * 1024 * 1024

KIND_DATA = "data"
KIND_ASSET = "asset"

ATTACHMENTS_HEADER = "## Attached files"

# Where each host stages a conversation upload, relative to the workspace:
# the CLI's clipboard/paste directory and the cloud turn's shared mount.
# The cowork app keeps its uploads OUTSIDE the workspace, under
# `<COWORK_HOME>/files/<uuid>/<name>` where COWORK_HOME is `~/.cowork` or a
# `~/.cowork-<kind>` dev variant — matched by that layout instead.
UPLOAD_ROOTS_IN_WORKSPACE: tuple[tuple[str, ...], ...] = (
    (".anton", "uploads"),
    ("attachments",),
)
_COWORK_HOME_PREFIX = ".cowork"
_COWORK_FILES_DIRNAME = "files"

REFUSED_OUTSIDE = "outside the workspace and not a conversation upload"
REFUSED_HIDDEN = "a dot-file or inside a dot-directory, which only a conversation upload may be"


@dataclass
class Attachment:
    path: str  # absolute source path, as the conversation showed it
    name: str
    size: int
    kind: str
    # Relative path inside the artifact once an asset has been copied; ""
    # for data files and for assets the staging step skipped.
    staged: str = ""
    # Why staging skipped this one, when it did.
    skipped: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: object) -> "Attachment | None":
        if not isinstance(raw, dict):
            return None
        try:
            return cls(
                path=str(raw["path"]), name=str(raw["name"]),
                size=int(raw.get("size", 0)), kind=str(raw.get("kind", KIND_ASSET)),
                staged=str(raw.get("staged", "")), skipped=str(raw.get("skipped", "")),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _kind(path: Path) -> str:
    return KIND_DATA if path.suffix.lower() in DATA_SUFFIXES else KIND_ASSET


def _is_cowork_upload(resolved: Path) -> bool:
    """`.../.cowork[-<kind>]/files/<...>/<name>` — the cowork app's upload
    store, which lives outside any workspace."""
    parts = resolved.parts
    for i in range(len(parts) - 2):
        if parts[i].startswith(_COWORK_HOME_PREFIX) and parts[i + 1] == _COWORK_FILES_DIRNAME:
            return True
    return False


def refusal_reason(resolved: Path, workspace: Path | None) -> str | None:
    """Why a RESOLVED file path may not be attached, or None when it may.

    Checked on the resolved path so a symlink inside the workspace cannot
    point the copy at something outside it. Three ways in:

    - a cowork upload, by layout (see `_is_cowork_upload`);
    - a file under one of `UPLOAD_ROOTS_IN_WORKSPACE`;
    - a file inside the workspace with no dot-component in its relative
      path — a user's own project file, never `.anton/`, `.git/`, `.env`.

    Without a workspace only the first applies: there is nothing to be
    "inside" of, and guessing would be the leak this function exists to
    stop.
    """
    if _is_cowork_upload(resolved):
        return None
    if workspace is None:
        return REFUSED_OUTSIDE
    try:
        rel = resolved.relative_to(workspace.resolve())
    except (ValueError, OSError):
        return REFUSED_OUTSIDE
    for root in UPLOAD_ROOTS_IN_WORKSPACE:
        if rel.parts[: len(root)] == root and len(rel.parts) > len(root):
            return None
    if any(part.startswith(".") for part in rel.parts):
        return REFUSED_HIDDEN
    return None


def attachment_roots(*, session: object) -> file_access.ReadRoots | None:
    """The folders a session's attachments may come from: those its read
    tools read (`file_access.read_roots`). None for a session without a
    workspace (bench, some tests), which takes only conversation uploads:
    the strict reading, not a permissive one."""
    if not isinstance(getattr(getattr(session, "_workspace", None), "base", None), Path):
        return None
    return file_access.read_roots(session=session)


def owned_attachment_roots(roots: file_access.ReadRoots | None, session: object) -> tuple[Path, ...]:
    """anton's folders an attachment may come from: those the read tools read
    (`roots.owned`), and the artifact folders anton manages for the session,
    a staging turn's staging folder among them (`owned_artifact_roots`)."""
    read = roots.owned if roots is not None else ()
    return tuple(dict.fromkeys((*read, *owned_artifact_roots(session))))


def _inside_owned_root(resolved: Path, owned_roots: Sequence[Path], policy: ReadPolicy | None) -> bool:
    """Whether `resolved` sits in one of `owned_roots` with no dot-component
    below it, the rule `file_access.read_refusal` reads anton's folders by."""
    from anton.core.backends.seatbelt import SeatbeltSandbox

    for root in owned_roots:
        try:
            if policy is None:
                root = Path(root).resolve()
            elif isinstance(policy, SeatbeltSandbox) and Path(root) in policy.worktree_dirs:
                # A checkout the host assigned the session: the sandbox holds
                # it as an existing canonical folder, outside the project
                # grant that `artifact_io_paths` maps.
                root = Path(root)
            else:
                _, root = artifact_io_paths(Path(root), policy)
            rel = resolved.relative_to(root)
        except (ValueError, OSError, RuntimeError):
            continue
        if rel.parts and not any(part.startswith(".") for part in rel.parts):
            return True
    return False


def _attachment_refusal(
    source: Path, workspace: Path | None, owned_roots: Sequence[Path], policy: ReadPolicy | None
) -> str | None:
    reason = refusal_reason(source, workspace)
    if reason is not None and _inside_owned_root(source, owned_roots, policy):
        reason = None
    return file_access.under_policy(reason, source, policy, outside=REFUSED_OUTSIDE)


def resolve_attachments(
    paths,
    *,
    workspace: Path | None = None,
    policy: "ReadPolicy | None" = None,
    owned_roots: Sequence[Path] = (),
) -> tuple[list[Attachment], list[str]]:
    """Turn the tool's `attachments` argument into records, dropping what is
    not a readable, attachable file. Returns (kept, reasons for the dropped
    ones).

    `workspace` is the session's workspace base; `refusal_reason` says which
    paths pass, and a file in one of `owned_roots` (the artifacts root, which
    `refusal_reason` refuses as a dot-directory) passes too. Both are held
    under a sandbox `policy` to what the person's own cells may read
    (`file_access.under_policy`). Duplicates collapse on the resolved path.
    Nothing here raises: a wrong path is the calling agent's mistake, recorded
    in the trace, and must not cost the run.
    """
    kept: list[Attachment] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for raw in paths or ():
        text = str(raw or "").strip()
        if not text:
            continue
        p = Path(text).expanduser()
        try:
            resolved = p.resolve()
            if not p.is_file():
                dropped.append(f"{text}: not a file")
                continue
            size = p.stat().st_size
        except OSError as exc:
            dropped.append(f"{text}: {exc.__class__.__name__}")
            continue
        reason = _attachment_refusal(resolved, workspace, owned_roots, policy)
        if reason is not None:
            dropped.append(f"{text}: {reason}")
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        kept.append(Attachment(path=key, name=p.name, size=size, kind=_kind(p)))
    return kept, dropped


def _data_uri_prefix(name: str) -> str:
    """What `embed_assets` writes before the base64 bytes of the file `name`."""
    return f"data:{mimetypes.guess_type(name)[0] or 'application/octet-stream'};base64,"


def _data_uri_bytes(att: Attachment) -> int:
    """The length of the `data:` URI `embed_assets` writes for `att`."""
    return len(_data_uri_prefix(att.name)) + 4 * ((att.size + 2) // 3)


def _read_source(att: Attachment, policy: ReadPolicy | None, owned_roots: Sequence[Path]) -> bytes:
    """The attachment's bytes, read once without following a link; under a
    `policy`, only when the person's own cells may still read it."""
    # resolve_attachments stored the approved canonical name. Re-resolving it
    # now could silently select a different file.
    source = Path(att.path)
    if not source.is_absolute() or ".." in source.parts:
        raise PermissionError(errno.EACCES, "invalid attachment path", att.name)
    if policy is not None and _attachment_refusal(source, policy.project_dir, owned_roots, policy) is not None:
        raise PermissionError(errno.EACCES, "outside the files this conversation may read", att.name)
    return read_bytes_nofollow(source.anchor, source, limit=ASSET_MAX_BYTES)


def _copy_confined(
    att: Attachment, dest_dir: Path, policy: ReadPolicy, owned_roots: Sequence[Path], *, dest_name: str | None = None
) -> None:
    """`shutil.copyfile(att.path, dest_dir / (dest_name or att.name))` for a host that agent code can race."""
    # resolve_attachments stored the approved canonical name. Re-resolving it
    # now could silently select a different file.
    data = _read_source(att, policy, owned_roots)
    name = dest_name or att.name
    if not name or Path(name).name != name or name == "..":
        raise PermissionError(errno.EACCES, "invalid attachment filename", name)
    root, dest = artifact_io_paths(dest_dir, policy)
    make_dirs_nofollow(root, dest)
    replace_bytes_nofollow(root, dest / name, data)


# With multi-file artifacts on (ENG-5509), an html-app's assets go here and
# the page links them instead of embedding them.
ASSETS_DIRNAME = "assets"
_UNSAFE_NAME_CHARS = re.compile(r'[\x00-\x1f\x7f\\/:*?"<>|]+')


def _bundle_name(name: str, taken: set[str], *, same: "Callable[[str], bool]" = lambda _: False) -> str | None:
    """`name` made a plain `assets/` file name, unique among `taken` (casefolded:
    names already in `assets/` and those staged before it); None when its type
    is not one a page's folder may hold.

    A taken name is reused only when `same(name)` says the file there already
    holds these very bytes (a retry, a resumed run): staging never replaces a
    file the model wrote or another attachment's copy."""
    from anton.core.artifacts.bundle import is_bundle_path

    stem, suffix = os.path.splitext(name)
    stem = _UNSAFE_NAME_CHARS.sub("-", stem).strip(" .-") or "file"
    suffix = suffix.lower()
    candidate = f"{stem}{suffix}"
    n = 2
    while candidate.casefold() in taken and not same(candidate):
        candidate = f"{stem}-{n}{suffix}"
        n += 1
    if not is_bundle_path(f"{ASSETS_DIRNAME}/{candidate}"):
        return None
    taken.add(candidate.casefold())
    return candidate


def _assets_io(artifact_path: Path, policy: ReadPolicy | None) -> tuple[Path, Path]:
    """(root, assets folder) for descriptor-relative, no-follow access."""
    if policy is None:
        real = Path(os.path.realpath(artifact_path))
        return Path(real.anchor), real / ASSETS_DIRNAME
    root, folder = artifact_io_paths(artifact_path, policy)
    return root, folder / ASSETS_DIRNAME


def _names_in(root: Path, folder: Path) -> set[str]:
    """Casefolded names in `folder`, opened without following a link; none when missing."""
    try:
        with opened_dir_nofollow(root, relative_parts(root, folder), list_entries=True) as fd:
            return {name.casefold() for name in os.listdir(folder if fd is None else fd)}
    except FileNotFoundError:
        return set()


def stage_assets(
    attachments: list[Attachment],
    artifact_path: Path,
    *,
    static: bool,
    policy: ReadPolicy | None = None,
    owned_roots: Sequence[Path] = (),
    into_assets: bool = False,
) -> list[str]:
    """Copy every asset into the artifact (`static/` when `static`), return
    the relative paths written. Data files are left where they are.

    `into_assets` (an html-app with multi-file artifacts on, ENG-5509) copies
    each asset to `assets/<name>` instead, under a unique bundle-safe name,
    and the page links it there: nothing is embedded, so only the bundle's
    caps apply (one file, and all of them together). An asset whose type a
    page's folder may not hold is skipped with the reason.

    Idempotent: a retry or a resumed run copies the same source over the same
    name. Oversized assets are skipped with the reason on the record, so the
    generator is not told to reference a file that is not there. For the
    single-file page (not `static`), oversized means its `data:` URI, with
    those of the assets before it, would pass `EMBED_MAX_BYTES`.

    Under a sandbox `policy` this host process copies for agent code that can
    swap a file for a link between the check and now, and the artifact folder
    is writable by it. So the source is checked against the policy again and
    read once without following a link, and the copy is written without
    following one at the destination or in the folders above it.
    """
    from anton.core.artifacts.bundle import MAX_TOTAL_BYTES

    linked = into_assets and not static
    dest_dir = artifact_path / "static" if static else (artifact_path / ASSETS_DIRNAME if linked else artifact_path)
    written: list[str] = []
    embedded = 0
    linked_bytes = 0
    taken: set[str] = set()
    assets_root = assets_dir = None
    if linked:
        try:
            assets_root, assets_dir = _assets_io(artifact_path, policy)
            taken = _names_in(assets_root, assets_dir)
        except (OSError, ValueError):
            assets_root = None
    for att in attachments:
        if att.kind != KIND_ASSET:
            continue
        if att.size > ASSET_MAX_BYTES:
            att.staged = ""
            att.skipped = f"larger than {ASSET_MAX_BYTES // (1024 * 1024)} MB, not copied"
            continue
        if linked:
            if assets_root is None:
                att.staged = ""
                att.skipped = "copy failed: the assets folder could not be opened"
                continue
            try:
                data = _read_source(att, policy, owned_roots)
            except OSError as exc:
                att.staged = ""
                att.skipped = f"copy failed: {exc.__class__.__name__}"
                continue

            def _same(candidate: str, data: bytes = data) -> bool:
                try:
                    return read_bytes_nofollow(assets_root, assets_dir / candidate, limit=len(data)) == data
                except OSError:
                    return False

            target = _bundle_name(att.name, taken, same=_same)
            if target is None:
                att.staged = ""
                att.skipped = "not a file type a page's folder may hold (images, fonts, styles, scripts, data), not copied"
                continue
            # Leave room for the page and its data in the bundle.
            if linked_bytes + att.size > MAX_TOTAL_BYTES - 5 * 1024 * 1024:
                att.staged = ""
                att.skipped = (
                    f"with the files before it, the artifact would hold more than the "
                    f"{_human_size(MAX_TOTAL_BYTES)} one artifact may, not copied"
                )
                continue
            try:
                # The same no-follow, confined write with or without a sandbox:
                # a link planted at assets/ or at the name is refused.
                make_dirs_nofollow(assets_root, assets_dir)
                replace_bytes_nofollow(assets_root, assets_dir / target, data)
            except OSError as exc:
                att.staged = ""
                att.skipped = f"copy failed: {exc.__class__.__name__}"
                continue
            att.staged = f"{ASSETS_DIRNAME}/{target}"
            att.skipped = ""
            linked_bytes += att.size
            written.append(att.staged)
            continue
        uri_bytes = 0 if static else _data_uri_bytes(att)
        if embedded + uri_bytes > EMBED_MAX_BYTES:
            att.staged = ""
            if embedded:
                att.skipped = (
                    f"too large to embed: with the files before it, the page would carry "
                    f"{_human_size(embedded + uri_bytes)} of attached files as text, over the "
                    f"{_human_size(EMBED_MAX_BYTES)} one page may take, not copied"
                )
            else:
                att.skipped = (
                    f"too large to embed: the page would carry it as {_human_size(uri_bytes)} of text, "
                    f"over the {_human_size(EMBED_MAX_BYTES)} one page may take, not copied"
                )
            continue
        try:
            if policy is None:
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(att.path, dest_dir / att.name)
            else:
                _copy_confined(att, dest_dir, policy, owned_roots)
        except OSError as exc:
            att.staged = ""
            att.skipped = f"copy failed: {exc.__class__.__name__}"
            continue
        att.staged = (dest_dir / att.name).relative_to(artifact_path).as_posix()
        att.skipped = ""
        embedded += uri_bytes
        written.append(att.staged)
    return written


# A style reference's files staged into a single-file page are embedded in
# it as `data:` URIs, so they share the page's embed budget with nothing
# else the reference brings; the user's own attachments keep the rest.
STYLE_EMBED_MAX_BYTES = 4 * 1024 * 1024


def stage_style_assets(
    ref: "StyleReference",
    artifact_path: Path,
    *,
    policy: ReadPolicy | None = None,
    into_assets: bool = False,
    embed_budget: int | None = None,
) -> "StyleStaging":
    """Copy a style reference's files (fonts, logo, backgrounds; never the
    screenshot) into the artifact (ENG-5524): `StyleStaging` says what was
    staged, the path the page uses for each reference file, why others were
    not, and which paths this call created (a file already there with the
    same bytes is reused, never created again).

    With multi-file artifacts on (`into_assets`) each goes to `assets/` under
    a unique bundle-safe name, within the bundle's total; otherwise next to
    the page, prefixed `style-`, to be embedded as a `data:` URI
    (`embed_assets`), within `STYLE_EMBED_MAX_BYTES` and `embed_budget` (what
    the user's own attachments left of `EMBED_MAX_BYTES`). The reference folder
    is the host's own; each file is read there without following a link, and
    written into the artifact the way `stage_assets` writes, refusing a link
    at the destination or in the folders above it."""
    from anton.core.artifacts.bundle import MAX_TOTAL_BYTES
    from anton.core.artifacts.style_reference import read_asset

    result = StyleStaging()
    staged, paths, skipped = result.staged, result.paths, result.skipped
    if into_assets:
        try:
            root, folder = _assets_io(artifact_path, policy)
            taken = _names_in(root, folder)
        except (OSError, ValueError):
            skipped.append("the artifact's assets folder could not be opened")
            return result
        prefix = ASSETS_DIRNAME + "/"
        budget = MAX_TOTAL_BYTES - 5 * 1024 * 1024
    else:
        if policy is None:
            real = Path(os.path.realpath(artifact_path))
            root, folder = Path(real.anchor), real
        else:
            root, folder = artifact_io_paths(artifact_path, policy)
        taken = _names_in(root, folder)
        prefix = ""
        # What the page's own attachments left of its embed budget.
        budget = STYLE_EMBED_MAX_BYTES if embed_budget is None else max(0, min(STYLE_EMBED_MAX_BYTES, embed_budget))
    used = 0
    from anton.core.artifacts.style_reference import FONT_SUFFIXES, IMAGE_SUFFIXES, sanitize_svg_bytes, sniff

    for asset in ref.assets:
        try:
            data = read_asset(ref, asset.name)
        except OSError as exc:
            skipped.append(f"{asset.name}: could not be read ({type(exc).__name__})")
            continue
        # Checked again by its bytes: a reference kept in the workspace sits
        # where agent code can write, between its capture and now.
        kind = sniff(data)
        expected = FONT_SUFFIXES if asset.role == "font" else IMAGE_SUFFIXES
        suffix = os.path.splitext(asset.name)[1].lower()
        if kind is None or kind not in expected or (suffix != kind and not (kind == ".jpg" and suffix == ".jpeg")):
            skipped.append(f"{asset.name}: not the file it was captured as")
            continue
        if kind == ".svg":
            cleaned = sanitize_svg_bytes(data)
            if cleaned is None:
                skipped.append(f"{asset.name}: not a drawing that can be read safely")
                continue
            data = cleaned
        uri_bytes = len(data) if into_assets else len(_data_uri_prefix(asset.name)) + 4 * ((len(data) + 2) // 3)
        if used + uri_bytes > budget:
            skipped.append(f"{asset.name}: over the size the page may carry")
            continue

        def _same(candidate: str, data: bytes = data) -> bool:
            try:
                return read_bytes_nofollow(root, folder / candidate, limit=len(data)) == data
            except OSError:
                return False

        existed = {n for n in taken}
        name = _bundle_name(asset.name if into_assets else f"style-{asset.name}", taken, same=_same)
        if name is None:
            skipped.append(f"{asset.name}: not a file type a page may hold")
            continue
        rel = prefix + name
        if name.casefold() not in existed:
            try:
                make_dirs_nofollow(root, folder)
                replace_bytes_nofollow(root, folder / name, data)
            except OSError as exc:
                skipped.append(f"{asset.name}: copy failed ({type(exc).__name__})")
                continue
            result.created.append(rel)
        used += uri_bytes
        paths[asset.name] = rel
        staged.append(Attachment(path="", name=name, size=len(data), kind=KIND_ASSET, staged=rel))
    return result


@dataclass
class StyleStaging:
    staged: list[Attachment] = field(default_factory=list)
    paths: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    created: list[str] = field(default_factory=list)


def remove_created(artifact_path: Path, created: list[str], *, policy: ReadPolicy | None = None) -> None:
    """Remove files `stage_style_assets` created, for an edit that was rolled
    back; a link at the name or above it is refused, never followed."""
    for rel in created:
        parts = Path(rel).parts
        if not parts or ".." in parts or Path(rel).is_absolute():
            continue
        try:
            if policy is None:
                real = Path(os.path.realpath(artifact_path))
                root, folder = Path(real.anchor), real
            else:
                root, folder = artifact_io_paths(artifact_path, policy)
            target = folder.joinpath(*parts)
            with opened_dir_nofollow(root, relative_parts(root, target.parent)) as fd:
                if fd is None:
                    os.unlink(target)
                else:
                    os.unlink(target.name, dir_fd=fd)
        except OSError:
            continue


def embed_assets(
    html: str, attachments: list[Attachment], artifact_path: Path, *, cell_sandbox: ReadPolicy | None
) -> str:
    """`html` with each reference to a staged asset replaced by the asset
    itself as a `data:` URI.

    For the single-file page (html-app): the app preview shows only the page
    itself, so a file next to it never loads there (the render check fails
    the page for asking for one). The generator still writes the relative
    name it was given and never touches the bytes; this puts them in. A
    reference is the name, or `./` and the name, as a quoted value
    (`src="logo.png"`, `'logo.png'` in a script), an unquoted attribute value
    or a CSS `url(...)`. A name inside other text is left as it is.

    The staged copy sits where agent code can write, and its bytes end up in
    a page the agent can read, so under a policy it is read only where the
    person's cells may read, and through `read_bytes_nofollow`: a link
    swapped in for the copy is refused, never followed. A copy that cannot be
    read that way stays a reference.
    """
    for att in attachments:
        if att.kind != KIND_ASSET or not att.staged:
            continue
        names = "|".join(re.escape(n) for n in dict.fromkeys((att.staged, quote(att.staged))))
        pattern = re.compile(
            rf"""(?P<q>["'])(?:\./)?(?:{names})(?P=q)"""
            rf"""|(?P<eq>=)(?:\./)?(?:{names})(?=[\s>])"""
            rf"""|(?P<url>url\(\s*)(?:\./)?(?:{names})(?P<close>\s*\))"""
        )
        if pattern.search(html) is None:
            continue
        try:
            if cell_sandbox is None:
                real = Path(os.path.realpath(artifact_path / att.staged))
                root = real.anchor
            else:
                root, folder = artifact_io_paths(artifact_path, cell_sandbox)
                if Path(att.staged).is_absolute() or ".." in Path(att.staged).parts:
                    continue
                real = folder / att.staged
                if not cell_sandbox.allows_read(real):
                    continue
            raw = read_bytes_nofollow(root, real, limit=ASSET_MAX_BYTES)
        except OSError:
            continue
        uri = _data_uri_prefix(att.name) + base64.b64encode(raw).decode("ascii")

        def _embedded(m: re.Match[str], uri: str = uri) -> str:
            if m["q"]:
                return f"{m['q']}{uri}{m['q']}"
            if m["eq"]:
                return f'="{uri}"'
            return f"{m['url']}{uri}{m['close']}"

        html = pattern.sub(_embedded, html)
    return html


def _human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def render_for_gathering(attachments: list[Attachment]) -> str:
    """The `## Attached files` section of the gathering kickoff, or ""."""
    if not attachments:
        return ""
    lines = [ATTACHMENTS_HEADER]
    for att in attachments:
        mime = mimetypes.guess_type(att.name)[0] or "unknown type"
        role = (
            "data file — read it in the scratchpad from this path in this step"
            if att.kind == KIND_DATA
            else "asset — copied into the artifact folder before generation; "
            "the page will reference it by file name"
        )
        lines.append(f"- `{att.path}` ({mime}, {_human_size(att.size)}): {role}")
    return "\n".join(lines)


def render_for_generation(attachments: list[Attachment]) -> str:
    """The `## Attached files` section of the generation kickoff, or "".

    Lists what the page may reference (staged assets, by relative name) and
    what it may not (data files, which arrive as `## Data`; assets the staging
    step skipped). The relative name is the same whether the page is opened
    from disk or served: for a fullstack app both the page and the asset sit
    in `static/`.
    """
    if not attachments:
        return ""
    lines = [ATTACHMENTS_HEADER]
    for att in attachments:
        mime = mimetypes.guess_type(att.name)[0] or "unknown type"
        if att.kind == KIND_DATA:
            lines.append(
                f"- `{att.name}` ({mime}): data file, read during gathering — "
                "use its content from `## Data`; it is not in the artifact folder."
            )
        elif att.staged.startswith(f"{ASSETS_DIRNAME}/"):
            lines.append(
                f"- `{att.name}` ({mime}, {_human_size(att.size)}): already in the "
                f"artifact folder at `{att.staged}` — reference it by that relative path "
                f'(for example `<img src="{att.staged}">`). It stays a separate file next '
                "to the page and is not embedded."
            )
        elif att.staged:
            lines.append(
                f"- `{att.name}` ({mime}, {_human_size(att.size)}): already in the "
                f"artifact folder next to the page — reference it as `{att.name}` "
                f'(for example `<img src="{att.name}">`).'
            )
        else:
            lines.append(
                f"- `{att.name}` ({mime}): NOT available — {att.skipped or 'not copied'}. "
                "Do not reference it."
            )
    return "\n".join(lines)


__all__ = [
    "ASSETS_DIRNAME", "ASSET_MAX_BYTES", "ATTACHMENTS_HEADER", "Attachment", "DATA_SUFFIXES", "EMBED_MAX_BYTES",
    "KIND_ASSET", "KIND_DATA", "REFUSED_HIDDEN", "REFUSED_OUTSIDE",
    "UPLOAD_ROOTS_IN_WORKSPACE", "embed_assets", "refusal_reason", "render_for_gathering",
    "StyleStaging", "remove_created", "render_for_generation", "resolve_attachments", "stage_assets",
    "stage_style_assets",
]
