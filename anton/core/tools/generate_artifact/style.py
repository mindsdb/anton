"""A site's look in the build (ENG-5524): stage, tell, show, compare.

The steps both page builders (the pipeline's `_gen_verify_frontend` and
`fast_static`) take when the call carried a `style_reference`:

1. `stage` copies the reference's fonts, logo and backgrounds into the
   artifact before the page is written (`attachments.stage_style_assets`),
   so the builder is told paths that exist.
2. `section` is the `## Style reference` text of the builder's kickoff, and
   `kickoff_blocks` the site's screenshot after it, when there is one and
   the builder's model takes images.
3. `check_and_repair` runs once the page passed its checks: a model
   compares the site's screenshot with the built page's, and when they
   clearly differ, the artifact editor makes one repair, which it rolls back
   if the repair fails its own checks. Without the site's screenshot or the
   page's (no browser, no render-check service), nothing is compared, and
   nothing ever fails the build here.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from anton.core.artifacts.bundle import multi_file_artifacts_enabled
from anton.core.artifacts.page_checker import page_checker_of
from anton.core.artifacts.preview_policy import preview_policy_of
from anton.core.backends.sandbox import read_policy_of

from . import attachments

if TYPE_CHECKING:
    from .state import GenState

_log = logging.getLogger(__name__)

MAX_DIFFERENCES = 8


def _screenshots_ok(state: "GenState") -> bool:
    from anton.core.tools.tool_handlers import render_screenshots_refused

    return not render_screenshots_refused(state.session)


def stage(state: "GenState") -> None:
    """Copy the reference's files into the artifact, once per run."""
    ref = state.style_reference
    if ref is None or state.style_staged:
        return
    if state.is_fullstack:
        # Its page is served from static/, where nothing here goes: the
        # builder gets the site's CSS and markup, not its files.
        state.record("stage_style_reference", "skipped", "a fullstack app gets the site's CSS only")
        return
    embedded = sum(
        attachments._data_uri_bytes(a) for a in state.attachments if a.kind == attachments.KIND_ASSET and a.staged
    )
    result = attachments.stage_style_assets(
        ref, state.artifact_path,
        policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
        into_assets=multi_file_artifacts_enabled(state.session),
        embed_budget=attachments.EMBED_MAX_BYTES - embedded,
    )
    staged, skipped = result.staged, result.skipped
    state.style_assets, state.style_staged, state.style_created = staged, result.paths, result.created
    for att in staged:
        if att.staged not in state.files_written:
            state.files_written.append(att.staged)
    state.record(
        "stage_style_reference", "done" if staged else "skipped",
        "; ".join([*(a.staged for a in staged), *skipped]) or "nothing to copy",
    )


def screenshot_attached(state: "GenState") -> bool:
    ref = state.style_reference
    return ref is not None and bool(ref.screenshot) and _screenshots_ok(state)


def section(state: "GenState") -> str:
    """The builder's `## Style reference` section, or ""."""
    from anton.core.artifacts.style_reference import render_for_generation

    ref = state.style_reference
    if ref is None:
        return ""
    return render_for_generation(ref, state.style_staged, screenshot_attached=screenshot_attached(state))


def kickoff_blocks(state: "GenState") -> list[dict]:
    """The site's screenshot as kickoff content blocks, or none."""
    from anton.core.artifacts.style_reference import screenshot_block

    ref = state.style_reference
    if ref is None or not screenshot_attached(state):
        return []
    block = screenshot_block(ref)
    if block is None:
        return []
    return [{"type": "text", "text": f"Screenshot of {ref.url}, the site whose look the page follows:"}, block]


def with_kickoff_image(state: "GenState", kickoff: "str | list[dict]") -> "str | list[dict]":
    """`kickoff` followed by the site's screenshot, when there is one."""
    blocks = kickoff_blocks(state)
    if not blocks:
        return kickoff
    if isinstance(kickoff, str):
        return [{"type": "text", "text": kickoff}, *blocks]
    return [*kickoff, *blocks]


class StyleComparison(BaseModel):
    """Whether the built page has the reference site's look."""

    matches: bool = Field(description="True when the page clearly has the site's look (fonts, colors, layout feel, logo).")
    differences: list[str] = Field(
        default_factory=list,
        description="The concrete visible differences that matter, most important first (empty when it matches).",
    )


_COMPARE_SYSTEM = (
    "You compare a built web page with the website whose look it was asked to follow. Judge only the look: "
    "fonts (family, weight, size), colors, background and pattern, logo, button and card styles, spacing "
    "and layout feel. The text and content are meant to differ: never list them. Name only differences a "
    "person would notice at a glance, each as one concrete instruction (\"the headline font is a heavy "
    "geometric sans; the site uses a lighter grotesk at a tighter letter spacing\")."
)


async def compare(state: "GenState") -> list[str] | None:
    """The visible differences between the site and the built page, [] when
    it matches, None when they could not be compared."""
    from anton.core.artifacts.style_reference import screenshot_block

    ref = state.style_reference
    built = state.browser_screenshot
    if ref is None or built is None or not screenshot_attached(state):
        return None
    reference = screenshot_block(ref)
    if reference is None:
        return None
    content = [
        {"type": "text", "text": f"The website ({ref.url}):"},
        reference,
        {"type": "text", "text": "The built page:"},
        built.image_block(),
        {"type": "text", "text": "Does the built page have the website's look? List the differences that matter."},
    ]
    try:
        result = await state.session._llm.generate_object(
            StyleComparison, system=_COMPARE_SYSTEM, messages=[{"role": "user", "content": content}],
        )
    except Exception:  # noqa: BLE001 — a comparison that cannot run is no finding
        _log.info("the style comparison did not run", exc_info=True)
        return None
    if not isinstance(result, StyleComparison):
        return None
    if result.matches:
        return []
    return [d.strip() for d in result.differences if isinstance(d, str) and d.strip()][:MAX_DIFFERENCES]


async def check_and_repair(state: "GenState") -> None:
    """Once per run, after the page passed its checks: compare it with the
    site and make one repair through the artifact editor when it clearly
    differs. Never raises, and never leaves the page worse: the editor puts
    every file back when its repair fails a check."""
    if state.style_reference is None or state.style_checked or state.is_fullstack:
        return
    state.style_checked = True
    if state.winding_down():
        state.record("style_check", "skipped", "the run is out of budget")
        return
    differences = await compare(state)
    if differences is None:
        state.record("style_check", "skipped", "no screenshot of the site or of the page to compare")
        return
    if not differences:
        state.record("style_check", "ok", "the page has the site's look")
        return
    state.record("style_check", "differs", "; ".join(differences))
    if state.winding_down():
        state.verify_warnings.append("the page's look still differs from the site: " + "; ".join(differences))
        return
    try:
        outcome = await _repair(state, differences)
    except Exception:  # noqa: BLE001 — the built page stands
        _log.warning("the style repair crashed", exc_info=True)
        outcome = None
    if outcome is not None and outcome.status == "applied":
        for rel in outcome.files:
            if rel not in state.files_written:
                state.files_written.append(rel)
        # The page changed after its browser check: what that check saw (and
        # its screenshot) is no longer this page. The editor's own check is.
        check = getattr(outcome, "check", None)
        state.browser_status = getattr(check, "status", None) or "unverified"
        state.browser_screenshot = None
        state.comparison = None
        state.record("style_repair", "applied", outcome.reply or ", ".join(outcome.files))
        return
    why = getattr(outcome, "error", "") or "the repair did not apply"
    state.record("style_repair", "skipped", why)
    state.verify_warnings.append("the page's look still differs from the site: " + "; ".join(differences))


async def _repair(state: "GenState", differences: list[str]):
    from anton.core.artifact_editor.checkers import select_checker
    from anton.core.artifact_editor.editor import ArtifactEditor
    from anton.core.artifact_editor.workspace import ArtifactWorkspace
    from anton.core.backends.sandbox import cell_sandbox_of
    from anton.core.tools.edit_artifact import editor_role

    from .prompts import HTML_APP_DEFAULT_PRIMARY

    session = state.session
    primary = state.browser_page or state.primary or HTML_APP_DEFAULT_PRIMARY
    read_policy = read_policy_of(getattr(session, "_scratchpads", None))
    ws = ArtifactWorkspace(
        state.artifact_path, kind="html-app", primary=primary, sandbox=read_policy,
        multi_file=multi_file_artifacts_enabled(session),
    )
    checker = select_checker(
        "html-app", slug=state.slug, cell_sandbox=cell_sandbox_of(getattr(session, "_scratchpads", None)),
        screenshot=False, read_policy=read_policy, preview_policy=preview_policy_of(session),
        page_checker=page_checker_of(session),
    )
    editor = ArtifactEditor(
        ws, session._llm, checker, None, role=editor_role(getattr(session, "_settings", None)),
        slug=state.slug, images=False, max_fix_rounds=1, preview_policy=preview_policy_of(session),
    )
    from anton.core.artifacts.style_reference import render_for_generation

    ref = state.style_reference
    # A single-file page carries the site's files embedded: a `style-*` file
    # next to it would not load, so the repair gets the CSS only. The editor
    # sees no images, so no screenshot is promised either.
    staged = state.style_staged if multi_file_artifacts_enabled(session) else {}
    task = (
        f"Make this page's look match {ref.url} more closely. Keep every piece of content, every slide and "
        "every interaction as it is; change only styles (CSS, fonts, colors, backgrounds, the logo's place). "
        "A comparison of the two found:\n" + "\n".join(f"- {d}" for d in differences)
        + "\n\n" + render_for_generation(ref, staged, screenshot_attached=False)
    )
    with state.page_lock:
        if state.abandoned.is_set():
            return None
    return await editor.edit(task)


def cleanup(state: "GenState", *, failed: bool) -> None:
    """Remove the reference's files staging created that the page does not
    keep: in a single-file page they were embedded and a copy next to it is
    dead weight; a failed run keeps none. Never raises."""
    if not state.style_created:
        return
    if multi_file_artifacts_enabled(state.session) and not failed:
        return
    attachments.remove_created(
        state.artifact_path, state.style_created, policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
    )
    gone = set(state.style_created)
    state.files_written = [f for f in state.files_written if f not in gone]
    state.style_created = []


__all__ = [
    "cleanup",
    "StyleComparison", "check_and_repair", "compare", "kickoff_blocks", "screenshot_attached", "section", "stage",
    "with_kickoff_image",
]
