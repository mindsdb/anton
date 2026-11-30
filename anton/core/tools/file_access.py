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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anton.core.backends.sandbox import ReadPolicy

REFUSED_OUTSIDE = "outside the project, the artifacts and the conversation's attachments"
REFUSED_HIDDEN = "a dot-file or inside a dot-directory"


def read_refusal(
    resolved: Path, *, workspace: Path, owned_roots: Sequence[Path] = ()
) -> str | None:
    """Why `resolved` may not be read, or None when it may.

    Readable: what a conversation may attach (`refusal_reason`), and files
    inside a folder anton manages (`owned_roots`: the artifacts root, skill
    drafts) with no dot-component below that folder. Roots are compared after
    `resolve()`, like the file, so a symlinked project path still matches.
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
    return REFUSED_HIDDEN if hidden else REFUSED_OUTSIDE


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
    # the desktop's Seatbelt sandbox allows most of the disk, so only its
    # named folders count (the turn's attachments, wherever an account
    # switch put them).
    if reason == outside:
        if isinstance(policy, CellSandbox) and allowed:
            return None
        if isinstance(policy, SeatbeltSandbox) and policy.grants_read(resolved):
            return None
    if reason is None and not allowed:
        return outside
    return reason
