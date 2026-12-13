"""Which files `read_text_file` may read.

On its own not a security boundary: without a sandbox policy the scratchpad
can read any file the process can. The policy keeps this tool to the files
the agent is meant to work with and keeps secrets (`.anton/.env`, a nested
`.published.json`) out of one call. Under a sandbox policy, `under_policy`
also holds it to what the person's own cells may read.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from anton.core.backends.sandbox import ReadPolicy

REFUSED_OUTSIDE = "outside the project, the artifacts and the conversation's attachments"
# The same refusal in a chat the host gave checkouts of its own, whose files
# are those checkouts and not the Project.
REFUSED_OUTSIDE_CHECKOUTS = "outside this chat's checkouts, the artifacts and the conversation's attachments"
REFUSED_HIDDEN = "a dot-file or inside a dot-directory"
# A file in the Project checkout, read in a chat the host gave checkouts of
# its own: the tools answer with the same file's path in the chat's checkout.
REFUSED_CHECKOUT = "in the Project checkout, which this chat does not work in"


class ReadRoots(NamedTuple):
    """Where a turn's file tools read, from `read_roots`."""

    # Relative paths resolve here: the Project, or the first checkout the
    # host assigned this chat.
    base: Path
    # Folders anton manages that may be read (the artifacts root, skill
    # drafts), and in a chat with checkouts of its own, the Project's uploads,
    # the cells' output folder when it lies in the Project, and every
    # assigned checkout.
    owned: tuple[Path, ...]
    # The Project checkout when the host assigned this chat checkouts of its
    # own; None when `base` is the Project.
    project: Path | None = None
    # The checkouts the host assigned this chat (`assigned_worktrees`); () in
    # a chat without checkouts of its own.
    checkouts: tuple[Path, ...] = ()

    @property
    def outside(self) -> str:
        """The refusal `read_refusal` gives a file outside every root here."""
        return outside_refusal(project=self.project)


def read_roots(*, session: object) -> ReadRoots:
    """The folders a session's file tools read from.

    Hosts and tests pass partial sessions; anything that is not a real path is
    ignored rather than trusted.
    """
    workspace = getattr(session, "_workspace", None)
    base = getattr(workspace, "base", None)
    base = Path(base) if isinstance(base, (str, Path)) else Path.cwd()
    owned: list[Path] = []
    artifacts_dir = getattr(workspace, "artifacts_dir", None)
    if isinstance(artifacts_dir, (str, Path)):
        owned.append(Path(artifacts_dir))
    drafts_root = getattr(session, "_skill_drafts_root", None)
    if isinstance(drafts_root, (str, Path)):
        owned.append(Path(drafts_root))
    # Both hosts stage skill drafts here; the desktop host keeps its own draft
    # tool and does not pass `_skill_drafts_root`.
    owned.append(base / ".anton" / "skill_drafts")
    worktrees = assigned_worktrees(session=session)
    if not worktrees:
        return ReadRoots(base, tuple(owned))
    owned.append(base / ".anton" / "uploads")
    output_dir = getattr(session, "_output_dir", None)
    if isinstance(output_dir, (str, Path)):
        # Where the cells write their output (`ChatSessionConfig.output_dir`),
        # which this chat keeps in the Project; a relative one is in the Project.
        output = base / output_dir
        if base in output.parents:
            owned.append(output)
    owned = [root for root in owned if project_input_root(project=base, root=root)]
    owned.extend(worktrees)
    return ReadRoots(worktrees[0], tuple(owned), project=base, checkouts=worktrees)


def assigned_worktrees(*, session: object) -> tuple[Path, ...]:
    """The checkouts the host assigned this session, the cells' own first; () for none."""
    roots = getattr(getattr(session, "_scratchpads", None), "worktree_dirs", ())
    return roots if isinstance(roots, tuple) and all(isinstance(root, Path) for root in roots) else ()


def project_input_root(*, project: Path, root: Path) -> bool:
    """Whether `root` may be read as one of the Project's folders.

    The host may supply an external artifacts directory. For a root inside the
    Project, a replaced `.anton` subfolder must not grant another directory.
    """
    if not root.is_relative_to(project):
        return True
    try:
        return root.resolve() == project.resolve() / root.relative_to(project)
    except (OSError, RuntimeError):
        return False


def inside_folder(resolved: Path, *, folder: Path) -> Path | None:
    """`resolved` relative to `folder` when it lies inside it, else None.

    Names that differ from the folder's are compared by file identity: on a
    case-insensitive volume, macOS's default, `/x/PROJECT/a.png` is the file
    `/x/Project/a.png`, and `resolve()` keeps the case the caller typed.
    """
    try:
        folder = folder.resolve()
    except (OSError, RuntimeError):
        return None
    if resolved.is_relative_to(folder):
        return resolved.relative_to(folder)
    try:
        identity = folder.stat()
    except OSError:
        return None
    for ancestor in resolved.parents:
        try:
            found = ancestor.stat()
        except OSError:
            continue
        if (found.st_dev, found.st_ino) == (identity.st_dev, identity.st_ino):
            return resolved.relative_to(ancestor)
    return None


def outside_refusal(*, project: Path | None) -> str:
    """`REFUSED_OUTSIDE`, or in a chat with checkouts of its own (`project`
    set), `REFUSED_OUTSIDE_CHECKOUTS`."""
    return REFUSED_OUTSIDE if project is None else REFUSED_OUTSIDE_CHECKOUTS


def read_refusal(
    resolved: Path, *, workspace: Path, owned_roots: Sequence[Path] = (), project: Path | None = None
) -> str | None:
    """Why `resolved` may not be read, or None when it may.

    Readable: what a conversation may attach (`refusal_reason`), and files
    inside a folder anton manages (`owned_roots`: the artifacts root, skill
    drafts) with no dot-component below that folder. Roots are compared after
    `resolve()`, like the file, so a symlinked project path still matches.
    `project`, set when `workspace` is a checkout of the chat's own, is the
    Project checkout: any other file in it is `REFUSED_CHECKOUT`, and a file
    outside every root is `REFUSED_OUTSIDE_CHECKOUTS`.
    """
    # Imported here: importing the generate_artifact package loads its engine.
    from anton.core.tools.generate_artifact.attachments import (
        REFUSED_HIDDEN as ATTACHMENT_HIDDEN,
        refusal_reason,
    )

    workspace_reason = refusal_reason(resolved, workspace)
    if workspace_reason is None:
        return None
    hidden = workspace_reason == ATTACHMENT_HIDDEN
    for root in owned_roots:
        try:
            rel = resolved.relative_to(Path(root).resolve())
        except (ValueError, OSError, RuntimeError):
            continue
        if not any(part.startswith(".") for part in rel.parts):
            return None
        hidden = True
    if project is not None and not hidden:
        rel = inside_folder(resolved, folder=project)
        if rel is not None:
            return REFUSED_HIDDEN if any(part.startswith(".") for part in rel.parts) else REFUSED_CHECKOUT
    return REFUSED_HIDDEN if hidden else outside_refusal(project=project)


def project_refusal(resolved: Path, *, roots: ReadRoots) -> str | None:
    """The part of `read_refusal` that a tool reading files anywhere keeps
    in a chat with checkouts of its own, or None when `resolved` may be read.

    Such a tool (`read_image` on the desktop) refuses only the Project
    checkout's files: `REFUSED_CHECKOUT`, or `REFUSED_HIDDEN` for a Project
    dot-path. Anton's folders there read as in `read_refusal`. A file in one
    of the chat's checkouts, the Project itself for an agent that works in
    it, and a file outside the Project read as in an ordinary chat. None in a
    chat without checkouts of its own.
    """
    if roots.project is None:
        return None
    if any(inside_folder(resolved, folder=checkout) is not None for checkout in roots.checkouts):
        return None
    if inside_folder(resolved, folder=roots.project) is None:
        return None
    return read_refusal(resolved, workspace=roots.base, owned_roots=roots.owned, project=roots.project)


def checkout_instead(*, resolved: Path, roots: ReadRoots) -> str:
    """The answer to a read `read_refusal` refused as `REFUSED_CHECKOUT`: the
    same file's path in the chat's own checkout."""
    rel = None if roots.project is None else inside_folder(resolved, folder=roots.project)
    if rel is None:
        raise ValueError("this file is not in a Project this chat reads through checkouts of its own")
    return f"This chat works in {roots.base}; read {roots.base / rel} instead."


def under_policy(
    reason: str | None, resolved: Path, policy: "ReadPolicy | None", *, outside: str
) -> str | None:
    """`reason`, held to what the person's own cells may read when a policy is set.

    anton's tools read in the host process, outside the sandbox. Under a
    policy, a path the rules call `outside` passes when the person's cells may
    read it, such as a file attached to this conversation, and a path they
    admit is refused when the cells may not, such as another person's upload.
    Without a policy, `reason` stands.
    """
    if policy is None:
        return reason
    from anton.core.backends.sandbox import CellSandbox
    from anton.core.backends.seatbelt import SeatbeltSandbox

    allowed = policy.allows_read(resolved)
    # A file the tool's own rules call outside is admitted only by a grant
    # naming it: the Landlock policy's reads are the person's exact grants;
    # the desktop's Seatbelt sandbox allows most of the disk, so only the
    # turn's attachment folders count, wherever an account switch put them.
    if reason == outside:
        if isinstance(policy, CellSandbox) and allowed:
            return None
        if isinstance(policy, SeatbeltSandbox) and policy.admits_attachment(resolved):
            return None
    if reason is None and not allowed:
        return outside
    return reason
