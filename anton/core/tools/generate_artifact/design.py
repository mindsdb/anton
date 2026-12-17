"""The catalog style and the org brand in a build (ENG-5738).

Both page builders (the pipeline's `_gen_verify_frontend` and `fast_static`)
build in exactly one catalog style, held to the org's brand:

1. `settle`, before the spec step: the style is fixed when the call named one
   (`style`, from the style cards; or the request names a style or an old
   deck palette, `catalog.requested_in`), the artifact already
   has one (a rebuild keeps its look), or the org has a house style;
   otherwise code shortlists candidates for the page kind and subject,
   inside the org's allowed styles and away from recent picks.
2. The spec step writes `Style: <slug>`, choosing among the top three when
   none is fixed (`prompts.build_tech_spec_instruction`); `choose` reads it
   back. The fast path has no spec step and takes the top-ranked style.
3. `system_section` is the BRAND block and the STYLE section, after the
   builder's static rules; `stage_logo` puts the brand's logo into the
   artifact folder, where the page names it and it is embedded like any
   staged asset (`attachments.embed_assets`).
4. `mark` records the style in the artifact's metadata.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from anton.core.artifacts.styles import catalog
from anton.core.artifacts.styles.brand import allowed_styles, house_style, logo_bytes
from anton.core.artifacts.styles.render import (
    LOGO_STEM,
    render_brand_block,
    render_one_liners,
    render_style_section,
)
from anton.core.artifacts.styles.select import page_kind_of, shortlist, subjects_of

if TYPE_CHECKING:
    from .state import GenState

_log = logging.getLogger(__name__)

SPEC_CANDIDATES = 3
_RECENT = 5
_SPEC_STYLE = re.compile(r"^\W*Style:\W*([a-z0-9][a-z0-9-]*)", re.M | re.I)
_SPEC_KIND = re.compile(r"^\W*Page kind:\s*(.+)$", re.M | re.I)


def brand_of(session) -> dict | None:
    brand = getattr(session, "_brand", None)
    return brand if isinstance(brand, dict) else None


def usable(slug: object, brand: dict | None) -> bool:
    """A catalog slug the org allows."""
    allowed = allowed_styles(brand)
    return catalog.is_slug(slug) and (not allowed or slug in allowed)


def recent_styles(session, *, exclude: str = "") -> list[str]:
    """The styles of the latest artifacts in this store, newest first."""
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(session)
    if store is None:
        return []
    try:
        found = [store.read_metadata(slug) for slug, _ in store.iter_folders() if slug != exclude]
    except OSError:
        return []
    styled = sorted((a for a in found if a is not None and a.style), key=lambda a: a.updatedAt, reverse=True)
    return [a.style for a in styled[:_RECENT]]


def _stored_style(state: "GenState") -> str:
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(state.session)
    meta = store.read_metadata(state.slug) if store is not None else None
    return (meta.style if meta is not None else None) or ""


def candidates(session, *, page_kind: str, texts: tuple[str, ...], exclude_slug: str = "") -> list[str]:
    brand = brand_of(session)
    return shortlist(page_kind, subjects_of(*texts), allowed_styles(brand),
                     recent_styles(session, exclude=exclude_slug))


def settle(state: "GenState") -> None:
    """Fix the style now when something already decides it, else shortlist."""
    brand = brand_of(state.session)
    texts = (state.user_request, state.agent_understanding)
    state.page_kind = page_kind_of(*texts)
    named = next((s for s in (state.style_slug, catalog.requested_in(state.user_request)) if usable(s, brand)), "")
    stored = _stored_style(state)
    state.style_slug = named or (stored if usable(stored, brand) else "") or house_style(brand) or ""
    state.style_choices = [] if state.style_slug else candidates(
        state.session, page_kind=state.page_kind, texts=texts, exclude_slug=state.slug)


def spec_instruction(state: "GenState") -> str:
    """The `Style:` line the spec step writes under `## Design`."""
    if state.style_slug:
        return f"Second line `Style: {state.style_slug}`, the catalog style the page is built in (already chosen)."
    choices = state.style_choices[:SPEC_CANDIDATES]
    if not choices:
        return ""
    return ("Second line `Style: <slug>`: the catalog style the page is built in, the one of these that best "
            "fits the content, its audience and what the user asked for:\n" + render_one_liners(choices))


def choose(state: "GenState", spec: str | None) -> str:
    """The style the page is built in, now final; read from spec.md when the spec step chose."""
    brand = brand_of(state.session)
    if spec:
        kind = _SPEC_KIND.search(spec)
        if kind:
            state.page_kind = page_kind_of(kind.group(1))
        picked = _SPEC_STYLE.search(spec)
        if not state.style_slug and picked and usable(picked.group(1).lower(), brand):
            state.style_slug = picked.group(1).lower()
    if not state.style_slug and state.style_choices:
        state.style_slug = state.style_choices[0]
    return state.style_slug


def system_section(state: "GenState") -> str:
    """The BRAND block and the STYLE section, or "" with neither."""
    brand = brand_of(state.session)
    parts = [
        render_brand_block(brand, logo=state.brand_logo or None),
        render_style_section(state.style_slug, state.page_kind or "report", brand) if state.style_slug else "",
    ]
    return "\n\n".join(p for p in parts if p)


def stage_logo(state: "GenState") -> None:
    """Write the brand's logo into the artifact as `brand-logo.<ext>`, once per run.

    Next to the page (in `assets/` with multi-file pages, in `static/` for a
    fullstack app), joined to the staged style assets so the single-file
    page gets it embedded and a failed run's cleanup removes it."""
    from anton.core.artifacts.bundle import multi_file_artifacts_enabled
    from anton.core.artifacts.file_io import artifact_io_paths
    from anton.core.backends.sandbox import read_policy_of
    from anton.utils.nofollow import make_dirs_nofollow, replace_bytes_nofollow

    from .attachments import ASSETS_DIRNAME, KIND_ASSET, Attachment

    found = logo_bytes((brand_of(state.session) or {}).get("logo_data_uri", ""))
    if found is None or state.brand_logo:
        return
    suffix, data = found
    name = LOGO_STEM + suffix
    folder = "static" if state.is_fullstack else ASSETS_DIRNAME if multi_file_artifacts_enabled(state.session) else ""
    rel = f"{folder}/{name}" if folder else name
    policy = read_policy_of(getattr(state.session, "_scratchpads", None))
    try:
        root, dest = artifact_io_paths(state.artifact_path / folder if folder else state.artifact_path, policy)
        make_dirs_nofollow(root, dest)
        replace_bytes_nofollow(root, dest / name, data)
    except (OSError, ValueError):
        _log.info("the brand logo could not be staged", exc_info=True)
        state.record("stage_brand_logo", "skipped", "the logo could not be written")
        return
    # The page names it relative to itself: `static/` is where a fullstack page sits.
    state.brand_logo = name if state.is_fullstack else rel
    if not state.is_fullstack:
        state.style_assets.append(Attachment(path="", name=name, size=len(data), kind=KIND_ASSET, staged=rel))
        state.style_created.append(rel)
    if rel not in state.files_written:
        state.files_written.append(rel)
    state.record("stage_brand_logo", "done", rel)


def mark(state: "GenState") -> None:
    """Record the style the build used in the artifact's metadata (`style`)."""
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(state.session)
    if store is None or not state.style_slug:
        return
    current = store.read_metadata(state.slug)
    if current is not None and current.style != state.style_slug:
        store.update(state.slug, style=state.style_slug)


__all__ = [
    "brand_of", "candidates", "choose", "mark", "recent_styles", "settle", "spec_instruction", "stage_logo",
    "system_section", "usable",
]
