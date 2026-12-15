"""The host's fit script for slide decks (ENG-5521).

A deck's own scale-and-centre code ran the slide off the right and bottom
of the preview. The host now adds one script that owns it: on a new deck,
on a deck rebuilt from an unrelated request, and on every edit of an
existing deck.
"""

from __future__ import annotations

import re

from anton.core.artifacts.deck_fit import (
    DECK_FIT_MARKER,
    DECK_FIT_SCRIPT,
    ensure_deck_fit,
    has_deck_fit,
    looks_like_deck,
)
from anton.core.tools.generate_artifact import verifiers

from tests.test_artifact_editor_loop import ScriptedChecker, ScriptedLLM, diff, editor, reply

DECK = """<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  #stage { position: absolute; left: 50%; top: 50%; width: 1920px; height: 1080px; }
  .slide h1 { color: black; }
</style>
</head>
<body>
<div id="stage"><section class="slide"><h1>Lean teams</h1></section></div>
<script>
  function fit() { document.getElementById('stage').style.transform = 'scale(' + innerWidth / 1920 + ')'; }
  fit();
</script>
</body>
</html>
"""


def _count(html: str) -> int:
    return html.count(DECK_FIT_MARKER)


# ── the script and where it goes ─────────────────────────────────────


def test_it_goes_right_before_the_closing_body_tag():
    out = ensure_deck_fit(DECK)
    assert _count(out) == 1
    assert out.index(DECK_FIT_SCRIPT) < out.index("</body>")
    assert out[out.index(DECK_FIT_SCRIPT) + len(DECK_FIT_SCRIPT):].lstrip().startswith("</body>")
    # Everything the page had is still there.
    assert out.replace(DECK_FIT_SCRIPT + "\n", "") == DECK


def test_it_is_idempotent_and_never_doubled():
    once = ensure_deck_fit(DECK)
    assert ensure_deck_fit(once) == once
    assert ensure_deck_fit(ensure_deck_fit(once)) == once


def test_an_old_or_changed_copy_is_replaced_by_the_current_one():
    tampered = ensure_deck_fit(DECK).replace("var W = 1920", "var W = 1000")
    stale = DECK.replace("<body>", f"<body>\n<script {DECK_FIT_MARKER}>old()</script>")
    for page in (tampered, stale):
        out = ensure_deck_fit(page)
        assert _count(out) == 1
        assert DECK_FIT_SCRIPT in out
        assert "old()" not in out and "var W = 1000" not in out


def test_a_page_without_a_closing_body_gets_it_at_the_end():
    out = ensure_deck_fit("<div style='width:1920px;height:1080px'>slide</div>")
    assert out.rstrip().endswith("</script>")
    assert ensure_deck_fit(out) == out


def test_the_script_is_plain_es5_and_steps_aside_for_print():
    body = DECK_FIT_SCRIPT
    assert not re.search(r"\b(?:let|const)\s|=>|`", body)
    for needed in ("beforeprint", "afterprint", "matchMedia('print')", "ResizeObserver", "MutationObserver",
                   "data-deck-stage", "Math.min(vw / W, vh / H)", "'fixed'", "'0px 0px'"):
        assert needed in body, needed
    assert verifiers.check_inline_js_syntax(ensure_deck_fit(DECK)) == []


def test_what_counts_as_a_deck():
    assert looks_like_deck(DECK)
    assert looks_like_deck('<div data-deck-stage style="width:100%">x</div>')
    assert looks_like_deck(ensure_deck_fit("<p>anything</p>"))
    assert not looks_like_deck("<html><body><h1>Sales dashboard</h1></body></html>")
    # A 1920x1080 image in a report is not a deck.
    assert not looks_like_deck('<img width="1920" height="1080" src="chart.png">')
    assert not looks_like_deck("")


def test_has_deck_fit():
    assert has_deck_fit(ensure_deck_fit(DECK))
    assert not has_deck_fit(DECK)


# ── the verifier ─────────────────────────────────────────────────────


def test_a_deck_with_the_host_script_fits_both_ways():
    page = DECK.replace("innerWidth / 1920", "1")  # no fit code of its own at all
    assert any("A slide must fit" in e for e in verifiers.verify_frontend(
        page, is_fullstack=False, presentation=True).errors)
    assert not any("A slide must fit" in e for e in verifiers.verify_frontend(
        ensure_deck_fit(page), is_fullstack=False, presentation=True).errors)


# ── the editor ───────────────────────────────────────────────────────


async def test_an_edit_to_an_existing_deck_adds_the_script(tmp_path):
    folder = tmp_path / "artifacts" / "deck"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(DECK, encoding="utf-8")
    patch = "@index.html\n-  .slide h1 { color: black; }\n+  .slide h1 { color: navy; }\n"
    checker = ScriptedChecker("passed")
    outcome = await editor(folder, ScriptedLLM([reply(diff(patch))]), checker).edit("make the title navy")

    page = (folder / "index.html").read_text()
    assert outcome.status == "applied"
    assert "color: navy" in page
    assert _count(page) == 1 and DECK_FIT_SCRIPT in page
    # The check saw the fitted page.
    assert checker.calls == [["index.html"]]


async def test_an_edit_to_a_deck_that_has_the_script_leaves_one_copy(tmp_path):
    folder = tmp_path / "artifacts" / "deck"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(ensure_deck_fit(DECK), encoding="utf-8")
    patch = "@index.html\n-<h1>Lean teams</h1>\n+<h1>Lean teams need clarity</h1>\n"
    outcome = await editor(folder, ScriptedLLM([reply(diff(patch))])).edit("longer title")

    page = (folder / "index.html").read_text()
    assert outcome.status == "applied"
    assert _count(page) == 1
    assert page == ensure_deck_fit(DECK).replace("<h1>Lean teams</h1>", "<h1>Lean teams need clarity</h1>")


async def test_a_failed_edit_puts_the_deck_back_without_the_script(tmp_path):
    folder = tmp_path / "artifacts" / "deck"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(DECK, encoding="utf-8")
    patch = "@index.html\n-  .slide h1 { color: black; }\n+  .slide h1 { color: navy; }\n"
    steps = [reply(diff(patch))] * 4
    ed = editor(folder, ScriptedLLM(steps), ScriptedChecker("failed", "failed", "failed", "failed"))
    ed.max_fix_rounds = 0
    outcome = await ed.edit("make the title navy")

    assert outcome.status == "restored"
    assert (folder / "index.html").read_text() == DECK


async def test_an_edit_to_a_page_that_is_not_a_deck_is_left_alone(app):
    patch = "@index.html\n-  h1 { color: black; }\n+  h1 { color: navy; }\n"
    await editor(app, ScriptedLLM([reply(diff(patch))])).edit("navy heading")
    assert DECK_FIT_MARKER not in (app / "index.html").read_text()


from tests.test_artifact_editor_loop import _record, app  # noqa: E402,F401 — the fixtures
