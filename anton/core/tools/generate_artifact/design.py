"""The catalog style and the org brand in a build (ENG-5738).

Both page builders (the pipeline's `_gen_verify_frontend` and `fast_static`)
build in exactly one catalog style, held to the org's brand:

1. `settle`, before the spec step: the style is fixed when the call asked
   for one (`style`, from the style cards: `catalog_style_requested`), the
   request names one ("in the Swiss style"), the artifact already has one (a
   rebuild keeps its look) or the org has a house style; otherwise code
   shortlists candidates for the page kind and subject, inside the org's
   allowed styles and away from recent picks.
2. The spec step writes `Style: <slug>`, choosing among the top three when
   none is fixed (`prompts.build_tech_spec_instruction`); `choose` reads it
   back. The fast path has no spec step and takes the top-ranked style.
3. `system_section` is the BRAND block and the STYLE section, after the
   builder's static rules; `stage_logo` puts the brand's logo into the
   artifact folder, where the page names it and a single-file page gets it
   embedded (`attachments.embed_assets`); `cleanup` removes what the page
   does not keep.
4. `mark` records the style in the artifact's metadata.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts.styles import catalog
from anton.core.artifacts.styles.brand import allowed_styles, house_style, logo_bytes
from anton.core.artifacts.styles.render import (
    LOGO_STEM,
    render_brand_block,
    render_one_liners,
    render_style_section,
)
from anton.core.artifacts.styles.select import page_kind_of, ranking, shortlist, subjects_of

if TYPE_CHECKING:
    from .state import GenState

_log = logging.getLogger(__name__)

SPEC_CANDIDATES = 3
_RECENT = 5
_SPEC_STYLE = re.compile(r"^\W*Style:\W*([a-z0-9][a-z0-9-]*)", re.M | re.I)
_SPEC_KIND = re.compile(r"^\W*Page kind:\s*(.+)$", re.M | re.I)


def brand_of(session) -> dict | None:
    """The org brand the session was given, parsed (`ChatSession._brand`)."""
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


def candidates(session, *, page_kind: str, texts: tuple[str, ...], exclude_slug: str = "", query: str = "",
               every: bool = False) -> list[str]:
    """The shortlist for this session, or with `every` all the org's styles in that order."""
    brand = brand_of(session)
    rank = ranking if every else shortlist
    return rank(page_kind, subjects_of(*texts), allowed_styles(brand),
                recent_styles(session, exclude=exclude_slug), query)


def settle(state: "GenState") -> None:
    """Fix the style now when something already decides it, else shortlist."""
    brand = brand_of(state.session)
    texts = (state.user_request, state.agent_understanding)
    # "" when the request's words name no kind: the spec step's line decides then.
    state.catalog_style_kind = page_kind_of(*texts, default="")
    fixed = (state.catalog_style_requested, catalog.named_in(state.user_request), _stored_style(state),
             house_style(brand))
    state.catalog_style = next((s for s in fixed if usable(s, brand)), "")
    state.catalog_style_choices = [] if state.catalog_style else candidates(
        state.session, page_kind=state.catalog_style_kind or "report", texts=texts, exclude_slug=state.slug)


def spec_instruction(state: "GenState") -> str:
    """The `Style:` line the spec step writes under `## Design`."""
    if state.catalog_style:
        return f"Second line `Style: {state.catalog_style}`, the catalog style the page is built in (already chosen)."
    choices = state.catalog_style_choices[:SPEC_CANDIDATES]
    if not choices:
        return ""
    return ("Second line `Style: <slug>`: the catalog style the page is built in, the one of these that best "
            "fits the content, its audience and what the user asked for:\n" + render_one_liners(choices))


def choose(state: "GenState", spec: str | None) -> str:
    """The style the page is built in, now final; read from spec.md when the spec step chose."""
    brand = brand_of(state.session)
    if spec:
        kind = _SPEC_KIND.search(spec)
        if kind and not state.catalog_style_kind:
            state.catalog_style_kind = page_kind_of(kind.group(1), default="")
        picked = _SPEC_STYLE.search(spec)
        if not state.catalog_style and picked and usable(picked.group(1).lower(), brand):
            state.catalog_style = picked.group(1).lower()
    if not state.catalog_style and state.catalog_style_choices:
        state.catalog_style = state.catalog_style_choices[0]
    return state.catalog_style


def _logo_ref(state: "GenState") -> str:
    """The staged logo as the page names it: `static/` is where a fullstack page sits."""
    if not state.brand_assets:
        return ""
    att = state.brand_assets[0]
    return att.name if state.is_fullstack else att.staged


def system_section(state: "GenState") -> str:
    """The BRAND block and the STYLE section, or "" with neither."""
    brand = brand_of(state.session)
    parts = [
        render_brand_block(brand, logo=_logo_ref(state) or None),
        render_style_section(state.catalog_style, state.catalog_style_kind or "report", brand)
        if state.catalog_style else "",
    ]
    return "\n\n".join(p for p in parts if p)


def stage_logo(state: "GenState") -> None:
    """Write the brand's logo into the artifact as `brand-logo.<ext>`, once per run.

    Next to the page (in `assets/` with multi-file pages, in `static/` for a
    fullstack app), under a name no other file there has."""
    from anton.core.artifacts.bundle import multi_file_artifacts_enabled
    from anton.core.artifacts.file_io import artifact_io_paths
    from anton.core.backends.sandbox import read_policy_of
    from anton.utils.nofollow import make_dirs_nofollow, read_bytes_nofollow, replace_bytes_nofollow

    from .attachments import ASSETS_DIRNAME, KIND_ASSET, Attachment, _bundle_name, _names_in

    found = logo_bytes((brand_of(state.session) or {}).get("logo_data_uri", ""))
    if found is None or state.brand_assets:
        return
    suffix, data = found
    sub = "static" if state.is_fullstack else ASSETS_DIRNAME if multi_file_artifacts_enabled(state.session) else ""
    policy = read_policy_of(getattr(state.session, "_scratchpads", None))
    try:
        if policy is None:  # as `attachments.stage_style_assets` opens it
            base = Path(os.path.realpath(state.artifact_path))
            root = Path(base.anchor)
        else:
            root, base = artifact_io_paths(state.artifact_path, policy)
        folder = base / sub if sub else base
        taken = _names_in(root, folder)

        def _same(candidate: str) -> bool:
            try:
                return read_bytes_nofollow(root, folder / candidate, limit=len(data)) == data
            except OSError:
                return False

        existed = set(taken)
        name = _bundle_name(LOGO_STEM + suffix, taken, same=_same)
        if name is None:
            return
        rel = f"{sub}/{name}" if sub else name
        if name.casefold() not in existed:
            make_dirs_nofollow(root, folder)
            replace_bytes_nofollow(root, folder / name, data)
            state.brand_created.append(rel)
    except (OSError, ValueError):
        _log.info("the brand logo could not be staged", exc_info=True)
        state.record("stage_brand_logo", "skipped", "the logo could not be written")
        return
    state.brand_assets.append(Attachment(path="", name=name, size=len(data), kind=KIND_ASSET, staged=rel))
    if rel not in state.files_written:
        state.files_written.append(rel)
    state.record("stage_brand_logo", "done", rel)


def cleanup(state: "GenState", *, failed: bool) -> None:
    """Remove the logo copy the page does not keep: a single-file page has it
    embedded, and a failed run keeps none. Never raises."""
    from anton.core.artifacts.bundle import multi_file_artifacts_enabled
    from anton.core.backends.sandbox import read_policy_of

    from .attachments import remove_created

    if not state.brand_created:
        return
    if not failed and (state.is_fullstack or multi_file_artifacts_enabled(state.session)):
        return
    remove_created(state.artifact_path, state.brand_created,
                   policy=read_policy_of(getattr(state.session, "_scratchpads", None)))
    gone = set(state.brand_created)
    state.files_written = [f for f in state.files_written if f not in gone]
    state.brand_created = []


def mark(state: "GenState") -> None:
    """Record the style the build used in the artifact's metadata (`style`);
    a page built in none (a component page) clears it."""
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(state.session)
    current = store.read_metadata(state.slug) if store is not None else None
    if current is not None and current.style != (state.catalog_style or None):
        store.update(state.slug, style=state.catalog_style or None)


__all__ = [
    "brand_of", "candidates", "choose", "cleanup", "mark", "recent_styles", "settle", "spec_instruction",
    "stage_logo", "system_section", "usable",
]
