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
    remove_deck_fit,
    settle_deck_fit,
    has_deck_stage,
    is_component_page,
    looks_like_deck,
)
from anton.core.tools.generate_artifact import component_page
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
<div id="stage" data-deck-stage><section class="slide"><h1>Lean teams</h1></section></div>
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
                   "data-deck-stage", "Math.min(box[2] / W, box[3] / H)", "'fixed'", "'0px 0px'",
                   # the layout viewport, which a pinch-zoom does not change
                   "de.clientWidth", "de.clientHeight",
                   # a parent's zoom or scale is undone, the stage's own zoom too
                   "set(a, 'zoom', '1')", "set(a, 'scale', 'none')", "set(el, 'zoom', '1')",
                   # what the parents still do is measured and corrected
                   "getBoundingClientRect",
                   # under controls placed outside it
                   "set(el, 'z-index', '0')",
                   # full screen goes to the whole page
                   "requestFullscreen", "webkitRequestFullscreen"):
        assert needed in body, needed
    assert verifiers.check_inline_js_syntax(ensure_deck_fit(DECK)) == []


def test_what_counts_as_a_deck():
    assert looks_like_deck(DECK)
    assert looks_like_deck(DECK.replace(" data-deck-stage", ""))  # one .slide and a .slide rule
    assert looks_like_deck('<div data-deck-stage style="width:100%">x</div>')
    # The script added before is no signal of its own (#967 added it to pages that were not decks).
    assert not looks_like_deck(ensure_deck_fit("<p>anything</p>"))
    two = '<style>.s{width:1920px;height:1080px}</style><section class="slide">A</section><section class="slide on">B</section>'
    assert looks_like_deck(two)
    made_in_js = "<style>.slide{width:1920px;height:1080px}</style><script>el.className = 'slide';</script>"
    assert looks_like_deck(made_in_js)
    assert not looks_like_deck("<html><body><h1>Sales dashboard</h1></body></html>")
    # A 1920x1080 image in a report is not a deck.
    assert not looks_like_deck('<img width="1920" height="1080" src="chart.png">')
    assert not looks_like_deck("")


def test_a_wide_canvas_or_photo_next_to_slide_words_is_not_a_deck():
    # The review's two false positives: "slider" and "slideUp" are not slides.
    wallpaper = ('<h1>Wallpaper maker</h1><input type="range" class="slider">'
                 '<canvas width="1920" height="1080"></canvas>')
    photo = ('<style>@keyframes slideUp{from{opacity:0}} .hero{animation:slideUp 1s}</style>'
             '<img class="hero" src="https://images.example.com/p.jpg?w=1920&h=1080">')
    hyphen = '<div class="slide-in">x</div><div class="slide-in">y</div><img width=1920 height=1080>'
    for page in (wallpaper, photo, hyphen):
        assert not looks_like_deck(page), page


def test_a_coworkpage_page_is_never_a_deck():
    page = component_page.document(
        "await CoworkPage({title:'Deck',sections:[{type:'text',text:'1920 1080 slide slide'}]});")
    assert is_component_page(page)
    assert not looks_like_deck(page)
    assert not is_component_page(DECK)


def test_the_script_never_goes_inside_a_script_style_or_comment():
    # No real </body>: the one inside a JS string is not it.
    page = ('<div data-deck-stage>x</div><script>w.document.write("<p>x</p></body></html>");</script>'
            '<style>/* </body> */</style><!-- </body> -->')
    out = ensure_deck_fit(page)
    assert out.startswith(page)
    assert out.rstrip().endswith("</script>")
    assert verifiers.check_inline_js_syntax(out) == []
    # A real </body> after a script holding one is the one used.
    page = '<body><script>var t = "</body>";</script><div data-deck-stage>x</div></body></html>'
    out = ensure_deck_fit(page)
    assert out.index(DECK_FIT_SCRIPT) > out.index('var t = "</body>"')
    assert out.endswith("</body></html>")
    # An unclosed script runs to the end: nothing after it is a </body>.
    page = '<div data-deck-stage>x</div><script>var a = "</body>"'
    assert ensure_deck_fit(page).startswith(page)


def test_has_deck_stage_ignores_the_host_script_itself():
    assert "data-deck-stage" in DECK_FIT_SCRIPT
    plain = DECK.replace(" data-deck-stage", "")
    assert not has_deck_stage(ensure_deck_fit(plain))
    assert has_deck_stage(ensure_deck_fit(DECK))
    assert has_deck_stage("<script>stage.dataset.deckStage = '';</script>")


def test_a_page_that_is_not_a_deck_has_the_script_taken_off():
    page = "<html><body>\n<h1>Sales</h1><img width=1920 height=1080 src=a.png>\n</body></html>"
    marked_by_967 = ensure_deck_fit(page)
    assert remove_deck_fit(marked_by_967) == page
    assert settle_deck_fit(marked_by_967, looks_like_deck(marked_by_967)) == page
    assert settle_deck_fit(DECK, looks_like_deck(DECK)) == ensure_deck_fit(DECK)
    assert remove_deck_fit(DECK) == DECK


def test_the_script_source_is_plain_text_with_no_closing_tag():
    body = DECK_FIT_SCRIPT[len(f"<script {DECK_FIT_MARKER}>"):-len("</script>")]
    assert "</script" not in body.lower() and "<!--" not in body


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


def test_the_host_script_without_a_marked_stage_does_not_pass():
    # The script alone may find nothing to fit: the stage must be marked.
    page = ensure_deck_fit(DECK.replace(" data-deck-stage", "").replace("innerWidth / 1920", "1"))
    errors = verifiers.verify_frontend(page, is_fullstack=False, presentation=True).errors
    assert any("no element is marked data-deck-stage" in e for e in errors)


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


async def test_an_edit_that_only_touched_a_stylesheet_names_that_file_not_the_fitted_page(tmp_path):
    folder = tmp_path / "artifacts" / "deck"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(DECK.replace("</head>", '<link rel="stylesheet" href="styles.css">\n</head>'),
                                       encoding="utf-8")
    (folder / "styles.css").write_text("h1 { color: black; }\n", encoding="utf-8")
    patch = "@styles.css\n-h1 { color: black; }\n+h1 { color: navy; }\n"
    outcome = await editor(folder, ScriptedLLM([reply(diff(patch), text="")])).edit("navy titles")

    assert outcome.status == "applied"
    # Written, undone and versioned with the edit...
    assert set(outcome.files) == {"styles.css", "index.html"}
    assert _count((folder / "index.html").read_text()) == 1
    # ...but the reply names what the edit changed.
    assert "index.html" not in outcome.reply


async def test_a_coworkpage_page_is_not_given_the_script(tmp_path):
    folder = tmp_path / "artifacts" / "report"
    folder.mkdir(parents=True)
    program = "await CoworkPage({title:'Slides',sections:[{type:'text',text:'1920 1080 slide slide'}]});"
    page = component_page.document(program)
    (folder / "index.html").write_text(page, encoding="utf-8")
    ed = editor(folder, ScriptedLLM([]))
    ed.applied.append("index.html")
    ed._fit_decks()
    assert DECK_FIT_MARKER not in (folder / "index.html").read_text()


async def test_an_edit_takes_the_script_off_a_page_967_wrongly_took_for_a_deck(tmp_path):
    folder = tmp_path / "artifacts" / "wallpaper"
    folder.mkdir(parents=True)
    page = ("<!doctype html><html><head><style>h1 { color: black; }</style></head><body>\n"
            '<h1>Wallpaper</h1><input type="range" class="slider"><canvas width="1920" height="1080"></canvas>\n'
            "</body></html>\n")
    (folder / "index.html").write_text(ensure_deck_fit(page), encoding="utf-8")
    patch = "@index.html\n-<style>h1 { color: black; }</style>\n+<style>h1 { color: navy; }</style>\n"
    outcome = await editor(folder, ScriptedLLM([reply(diff(patch))])).edit("navy heading")

    assert outcome.status == "applied"
    assert (folder / "index.html").read_text() == page.replace("color: black", "color: navy")


from tests.test_artifact_editor_loop import _record, app  # noqa: E402,F401 — the fixtures
