"""`capture_site_style`: read a website's look for a page to follow (ENG-5524).

The agent calls it when the user points at a site's style ("make the deck
look like example.com"). It reads the site's code (`style_reference.capture`)
and registers the result on the session under an id that `generate_artifact`
and `edit_artifact` take as `style_reference`.

Without the browser (not offered, or the user switched browser mode off)
the capture is the same: it never needed one. Only the screenshot is
missing, so the builder matches from the code alone, the visual comparison
after the build is skipped, and `gaps` says so. A site whose HTML is an empty
shell its scripts fill in cannot be read that way: the result says so and
asks the agent to tell the user rather than build from a guess.

A screenshot comes with it when one is at hand without moving anything the
user is looking at: the shared browser already showing that site, or a
screenshot the user attached (`screenshot`, held to the same rules as any
attachment). The capture never opens or navigates the browser itself.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from anton.core.tools.registry import ToolOutcome

if TYPE_CHECKING:
    from anton.core.session import ChatSession

_log = logging.getLogger(__name__)

SCREENSHOT_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def browser_available(session: "ChatSession") -> bool:
    """Whether the shared browser is on for this session (the host gave one)."""
    return getattr(session, "_browser_config", None) is not None


def _same_site(a: str, b: str) -> bool:
    def host(url: str) -> str:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")

    return bool(host(a)) and host(a) == host(b)


async def _browser_screenshot(session: "ChatSession", url: str) -> tuple[bytes, str] | None:
    """The shared browser's view, when it is already open on this site."""
    if not browser_available(session):
        return None
    state = getattr(session, "_browser_state", None)
    page = getattr(state, "page", None)
    if state is None or not getattr(state, "opened", False) or page is None or not _same_site(page.url, url):
        return None
    try:
        image, _size = await state.client.screenshot(session_id=state.session_id, annotate=False)
    except Exception:  # noqa: BLE001 — a screenshot is a bonus, never the capture's failure
        _log.info("no browser screenshot for the style capture", exc_info=True)
        return None
    return (image, "image/jpeg", "browser") if image else None


def _attached_screenshot(session: "ChatSession", raw: object) -> tuple[tuple[bytes, str] | None, str]:
    """(the screenshot the user attached, or None; why it was not used)."""
    from anton.core.artifacts.staging import owned_artifact_roots
    from anton.core.artifacts.style_reference import MAX_SCREENSHOT_BYTES, sniff
    from anton.core.backends.sandbox import read_policy_of
    from anton.core.tools.generate_artifact.attachments import resolve_attachments
    from anton.utils.nofollow import read_bytes_nofollow

    text = str(raw or "").strip()
    if not text:
        return None, ""
    ws_base = getattr(getattr(session, "_workspace", None), "base", None)
    kept, dropped = resolve_attachments(
        [text], workspace=ws_base if isinstance(ws_base, Path) else None,
        policy=read_policy_of(getattr(session, "_scratchpads", None)), owned_roots=owned_artifact_roots(session),
    )
    if not kept:
        return None, f"the screenshot was not used: {dropped[0] if dropped else 'not a file'}"
    path = Path(kept[0].path)
    media_type = SCREENSHOT_SUFFIXES.get(path.suffix.lower())
    if media_type is None:
        return None, "the screenshot was not used: it is not a PNG, JPEG or WebP image"
    try:
        data = read_bytes_nofollow(path.anchor, path, limit=MAX_SCREENSHOT_BYTES)
    except OSError as exc:
        return None, f"the screenshot was not used ({type(exc).__name__})"
    real = sniff(data)
    if real not in (".png", ".jpg", ".webp"):
        return None, "the screenshot was not used: its bytes are not a PNG, JPEG or WebP image"
    return (data, {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[real]), ""


async def handle_capture_site_style(session: "ChatSession", tc_input: dict):
    from anton.core.artifacts import style_reference as sr

    url = str(tc_input.get("url") or "").strip()
    if not url:
        return ToolOutcome("Error: `url` (the site whose look to capture) is required.", ok=False, reason="missing_url")
    if "://" not in url:
        url = "https://" + url
    shot, shot_note = _attached_screenshot(session, tc_input.get("screenshot"))
    if shot is None:
        shot = await _browser_screenshot(session, url)
    ref_id = sr.next_id(session, url)
    folder = sr.new_reference_folder(session, ref_id)
    try:
        # The capture holds itself to its budget; this is the backstop.
        ref = await asyncio.wait_for(
            sr.capture(url, folder, ref_id=ref_id, screenshot=shot), timeout=sr.TOTAL_BUDGET_S + 20,
        )
    except asyncio.TimeoutError:
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        return ToolOutcome(f"Could not read {sr.display_url(url)} in time. Tell the user, and ask for a screenshot "
                           "of the site instead; do not guess its look.", ok=False, reason="capture_failed")
    except sr.CaptureError as exc:
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        return ToolOutcome(
            f"Could not read {sr.display_url(url)}: {exc}. Tell the user, and ask for a screenshot of the site "
            "or its colors and fonts instead; do not guess its look.",
            ok=False, reason="capture_failed",
        )
    except Exception as exc:  # noqa: BLE001 — never fail the turn over a capture
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        _log.warning("the style capture crashed", exc_info=True)
        return ToolOutcome(f"Could not read {sr.display_url(url)} ({type(exc).__name__}).", ok=False,
                           reason="capture_crashed")
    if shot_note:
        ref.gaps.append(shot_note)
    if ref.js_shell and not ref.screenshot:
        # Nothing to build from: not registered, so no build can use a guess.
        # With a screenshot the reference stands, as a screenshot-only one.
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        return ToolOutcome(sr.summary_for_agent(ref, browser=browser_available(session)), ok=False,
                           reason="site_is_js_shell")
    sr.register(session, ref)
    from anton.core.tools.edit_artifact import editor_enabled

    return ToolOutcome(
        sr.summary_for_agent(ref, editor=editor_enabled(getattr(session, "_settings", None)),
                             browser=browser_available(session)),
        ok=True,
    )


def capture_site_style_prompt(*, editor: bool) -> str:
    """The SITE STYLE section; `editor` is whether `edit_artifact` is offered."""
    targets = (
        "`generate_artifact` (new page or rebuild) or `edit_artifact` (a change to an existing page, "
        "such as adding a slide)" if editor else "`generate_artifact`"
    )
    return (
        "SITE STYLE:\n"
        "- When the user wants a page, deck or app to look like a website (its style, design, branding, "
        f"\"like this site\"), call `capture_site_style(url)` first, then pass the `style_reference` it "
        f"returns to {targets}. It reads the site's code: fonts, colors, CSS, logo, backgrounds. "
        "Never describe the look yourself instead.\n"
        "- A screenshot makes the match closer: pass `screenshot` when the user attached one of the site, "
        "or open the site in the browser first when the browser tool is available.\n"
        "- If the site is not the user's own, mention that its fonts and logo may be licensed."
    )


def capture_site_style_tool(*, editor: bool = False):
    from anton.core.tools.tool_defs import ToolDef

    return ToolDef(
        name="capture_site_style",
        description=(
            "Capture a website's look (fonts and font files, colors, CSS of its hero and header, logo, "
            "backgrounds) for an artifact to follow. Returns a `style_reference` id to pass to "
            + ("`generate_artifact` or `edit_artifact`." if editor else "`generate_artifact`.")
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The site's address, e.g. https://example.com."},
                "screenshot": {
                    "type": "string",
                    "description": "Optional: path of a screenshot of that site the user attached (PNG/JPEG/WebP).",
                },
            },
            "required": ["url"],
        },
        handler=handle_capture_site_style,
        prompt=capture_site_style_prompt(editor=editor),
    )


__all__ = ["capture_site_style_prompt", "capture_site_style_tool", "handle_capture_site_style"]
