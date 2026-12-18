"""The deck fit script in a real browser (ENG-5521).

Each case is one the review of the first version found broken, run in
headless Chromium. Skipped where Playwright and its Chromium are not
installed.
"""

from __future__ import annotations

import math

import pytest

from anton.core.artifacts.deck_fit import DECK_FIT_SCRIPT

playwright = pytest.importorskip("playwright.sync_api")


def _page(head: str, body: str) -> str:
    return (f"<!doctype html><html><head><style>html,body{{margin:0}}{head}</style></head>"
            f"<body>{body}\n{DECK_FIT_SCRIPT}\n</body></html>")


def _want(w: int, h: int) -> list[int]:
    k = math.floor(min(w / 1920, h / 1080) * 10000) / 10000
    return [round((w - 1920 * k) / 2), round((h - 1080 * k) / 2), round(1920 * k), round(1080 * k)]


RECT = "s => { const r = document.querySelector(s).getBoundingClientRect(); return [r.left, r.top, r.width, r.height].map(Math.round); }"


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as exc:  # noqa: BLE001 — no Chromium installed here
            pytest.skip(f"no Chromium: {exc}")
        yield b
        b.close()


def _open(browser, html: str, w: int = 1280, h: int = 720, *, wait: int = 300):
    page = browser.new_page(viewport={"width": w, "height": h})
    page.set_content(html)
    page.wait_for_timeout(wait)
    return page


def _near(got, want) -> bool:
    return all(abs(a - b) <= 1 for a, b in zip(got, want))


BROKEN = _page(
    "#stage{position:absolute;left:50%;top:50%;width:1920px;height:1080px;background:red}",
    '<div id="stage" data-deck-stage><section class="slide"><h1>Lean</h1></section></div>'
    "<script>function f(){document.getElementById('stage').style.transform='scale('+innerWidth/1920+')'}"
    "f();addEventListener('resize',f)</script>",
)


@pytest.mark.parametrize("w,h", [(1054, 641), (1280, 720), (390, 844), (2400, 900)])
@pytest.mark.parametrize("marked", [True, False])
def test_the_broken_centring_deck_fits_and_settles(browser, w, h, marked):
    html = BROKEN if marked else BROKEN.replace(" data-deck-stage", "")
    page = _open(browser, html, w, h)
    try:
        assert _near(page.evaluate(RECT, "#stage"), _want(w, h))
        changes = page.evaluate("""() => new Promise(res => { let c = 0;
          new MutationObserver(m => { c += m.length; }).observe(document.documentElement,
            {attributes: true, subtree: true, attributeFilter: ['style']});
          setTimeout(() => res(c), 600); })""")
        assert changes == 0
    finally:
        page.close()


@pytest.mark.parametrize("name,head,body", [
    ("zoom on the body", ".stage{width:1920px;height:1080px}",
     "<div class=stage data-deck-stage>x</div><script>document.body.style.zoom=0.66</script>"),
    ("zoom on the stage", ".stage{width:1920px;height:1080px}",
     "<div class=stage id=s data-deck-stage>x</div><script>s.style.zoom=0.66</script>"),
    ("scale on a parent", ".frame{scale:0.5}.stage{width:1920px;height:1080px}",
     "<div class=frame><div class=stage data-deck-stage>x</div></div>"),
    ("filter on a parent", ".frame{filter:drop-shadow(0 0 4px #000)}.stage{width:1920px;height:1080px}",
     "<div style='padding:300px'><div class=frame><div class=stage data-deck-stage>x</div></div></div>"),
    ("will-change on a parent", ".frame{will-change:transform}.stage{width:1920px;height:1080px}",
     "<div style='padding:120px'><div class=frame><div class=stage data-deck-stage>x</div></div></div>"),
])
def test_what_the_parents_do_is_undone_or_corrected(browser, name, head, body):
    page = _open(browser, _page(head, body))
    try:
        assert _near(page.evaluate(RECT, "[data-deck-stage]"), _want(1280, 720)), name
    finally:
        page.close()


@pytest.mark.parametrize("body", [
    "<h1>Wallpaper</h1><input type=range class=slider><canvas id=m width=1920 height=1080></canvas>",
    "<img id=m width=1920 height=1080 src='data:image/gif;base64,R0lGODlhAQABAAAAACw='>",
])
def test_a_picture_the_size_of_a_slide_is_left_alone(browser, body):
    page = _open(browser, _page("", body + "<div style='height:2000px'></div>"))
    try:
        assert page.evaluate("getComputedStyle(document.getElementById('m')).position") == "static"
        assert page.evaluate("getComputedStyle(document.body).overflow") == "visible"
    finally:
        page.close()


def test_a_control_next_to_the_stage_stays_clickable(browser):
    page = _open(browser, _page(
        ".wrap{display:flex;flex-direction:column}.stage{width:1920px;height:1080px;background:red}",
        "<div class=wrap><div class=stage data-deck-stage>slide</div><nav><button id=next>Next</button></nav></div>"))
    try:
        hit = page.evaluate("""() => { const r = next.getBoundingClientRect();
          return document.elementFromPoint(r.left + 2, r.top + 2).id; }""")
        assert hit == "next"
    finally:
        page.close()


def test_slides_hidden_by_a_transform_keep_switching(browser):
    page = _open(browser, _page(
        ".slide{position:absolute;top:0;left:0;width:1920px;height:1080px;transform:translateX(100vw)}"
        ".slide.active{transform:none}",
        "<section class='slide active' id=a>A</section><section class=slide id=b>B</section>"))
    try:
        assert page.evaluate("document.elementFromPoint(640, 360).id") == "a"
        assert _near(page.evaluate(RECT, "#a"), _want(1280, 720))
        page.evaluate("a.classList.remove('active'); b.classList.add('active')")
        page.wait_for_timeout(200)
        assert page.evaluate("document.elementFromPoint(640, 360).id") == "b"
    finally:
        page.close()


def test_full_screen_of_the_stage_goes_to_the_page(browser):
    page = _open(browser, _page(
        ".stage{width:1920px;height:1080px}",
        "<div class=stage data-deck-stage>x</div>"
        "<button id=fs onclick=\"document.querySelector('[data-deck-stage]').requestFullscreen()\">fs</button>"))
    try:
        page.click("#fs")
        page.wait_for_timeout(400)
        assert page.evaluate("document.fullscreenElement && document.fullscreenElement.tagName") == "HTML"
        w, h = page.evaluate("[document.documentElement.clientWidth, document.documentElement.clientHeight]")
        assert _near(page.evaluate(RECT, "[data-deck-stage]"), _want(w, h))
    finally:
        page.close()


def test_a_stage_that_stops_being_one_is_given_back(browser):
    page = _open(browser, _page(".stage{width:1920px;height:1080px}", "<div class=stage data-deck-stage>x</div>"))
    try:
        page.evaluate("""() => { const s = document.querySelector('.stage');
          s.removeAttribute('data-deck-stage'); s.style.width = '500px'; }""")
        page.wait_for_timeout(400)
        assert page.evaluate("getComputedStyle(document.querySelector('.stage')).position") == "static"
        assert page.evaluate("document.querySelector('.stage').style.width") == "500px"
        assert page.evaluate("getComputedStyle(document.body).overflow") == "visible"
    finally:
        page.close()


def test_print_gives_the_page_its_own_styles_back(browser):
    page = _open(browser, _page(
        ".stage{width:1920px;height:1080px}",
        "<div class=stage data-deck-stage>x</div>"
        "<script>document.body.style.overflow='auto';document.body.style.zoom='0.5'</script>"))
    try:
        page.emulate_media(media="print")
        page.wait_for_timeout(200)
        style = page.evaluate("document.body.getAttribute('style')")
        assert "overflow: auto" in style and "zoom: 0.5" in style and "important" not in style
        assert not page.evaluate("document.querySelector('.stage').getAttribute('style')")
        page.emulate_media(media="screen")
        page.wait_for_timeout(300)
        assert page.evaluate("document.querySelector('.stage').style.position") == "fixed"
    finally:
        page.close()


def test_a_busy_page_without_a_stage_is_not_rescanned_every_frame(browser):
    page = _open(browser, _page("", "<div id=t></div>" + "<div>x</div>" * 2000
                                + "<script>setInterval(()=>{t.textContent=Date.now()},16)</script>"))
    try:
        scans = page.evaluate("""() => new Promise(res => { let c = 0;
          const o = HTMLElement.prototype.getElementsByTagName;
          HTMLElement.prototype.getElementsByTagName = function () { c++; return o.apply(this, arguments); };
          setTimeout(() => res(c), 1000); })""")
        assert scans <= 4
    finally:
        page.close()


# ── the re-verify of the second version ─────────────────────────────


@pytest.mark.parametrize("delay", [50, 100, 250, 350, 600])
def test_a_stage_built_after_the_first_fit_is_fitted(browser, delay):
    page = _open(browser, _page(".stage{width:1920px;height:1080px}",
                                "<div id=host></div><script>setTimeout(()=>{host.innerHTML="
                                f"'<div class=stage data-deck-stage id=s>x</div>'}},{delay})</script>"),
                 wait=delay + 450)
    try:
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
    finally:
        page.close()


@pytest.mark.parametrize("name,body", [
    ("in the load handler", "<div id=host></div><script>addEventListener('load',()=>{"
                            "host.innerHTML='<div class=stage data-deck-stage id=s>x</div>'})</script>"),
    ("unmarked, built later", "<div id=host></div><script>setTimeout(()=>{"
                              "host.innerHTML='<div class=stage id=s>x</div>'},100)</script>"),
    ("marked later", "<div class=stage id=s style='width:1000px'>x</div><script>setTimeout(()=>{"
                     "s.style.width='';s.setAttribute('data-deck-stage','')},150)</script>"),
    ("sized later", "<div class=st2 id=s>x</div><script>setTimeout(()=>{s.className='stage'},150)</script>"),
])
def test_a_stage_that_appears_late_is_fitted(browser, name, body):
    page = _open(browser, _page(".stage{width:1920px;height:1080px}", body), wait=900)
    try:
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720)), name
    finally:
        page.close()


def test_a_video_inside_the_stage_keeps_its_own_full_screen(browser):
    page = _open(browser, _page(
        ".stage{width:1920px;height:1080px}",
        "<div class=stage data-deck-stage><video id=v width=640 height=360></video><div id=kid>k</div></div>"
        "<button id=fs onclick='v.requestFullscreen()' style='position:fixed;z-index:9;right:0;bottom:0'>fs</button>"
        "<button id=fk onclick='kid.requestFullscreen()' style='position:fixed;z-index:9;left:0;bottom:0'>fk</button>"))
    try:
        page.click("#fs")
        page.wait_for_timeout(400)
        assert page.evaluate("document.fullscreenElement && document.fullscreenElement.id") == "v"
        page.evaluate("document.exitFullscreen()")
        page.wait_for_timeout(400)
        page.click("#fk")
        page.wait_for_timeout(400)
        assert page.evaluate("document.fullscreenElement && document.fullscreenElement.tagName") == "HTML"
    finally:
        page.close()


@pytest.mark.parametrize("name,head,body", [
    ("absolute, no z-index, before the stage", "",
     "<button id=next style='position:absolute;right:10px;bottom:10px'>Next</button>"
     "<div class=stage data-deck-stage>slide</div>"),
    ("in a relative wrapper with no z-index", "",
     "<div class=stage data-deck-stage>slide</div><div style='position:relative'><button id=next>Next</button></div>"),
    ("in flow before the stage", "", "<button id=next>Prev</button><div class=stage data-deck-stage>slide</div>"),
])
def test_controls_beside_the_stage_are_never_covered(browser, name, head, body):
    page = _open(browser, _page(head + ".stage{width:1920px;height:1080px}", body))
    try:
        hit = page.evaluate("""() => { const r = next.getBoundingClientRect();
          return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2).id; }""")
        assert hit == "next", name
    finally:
        page.close()


def test_a_notes_panel_beside_the_slides_keeps_its_room(browser):
    page = _open(browser, _page(
        ".row{display:flex}.stage{width:1920px;height:1080px}.side{width:700px;height:720px}",
        "<div class=row><aside class=side><button id=next>Next</button><p>notes</p></aside>"
        "<div class=stage data-deck-stage id=s>slide</div></div>"))
    try:
        left, top, width, height = page.evaluate(RECT, "#s")
        assert left >= 700 and left + width <= 1281 and height <= 721
        assert abs(width - 580) <= 1  # the rest of the window's width
        hit = page.evaluate("""() => { const r = next.getBoundingClientRect();
          return document.elementFromPoint(r.left + 2, r.top + 2).id; }""")
        assert hit == "next"
    finally:
        page.close()


@pytest.mark.parametrize("css", ["contain:paint", "contain:strict", "overflow:hidden;filter:blur(0)"])
def test_a_small_clipping_parent_does_not_cut_the_stage(browser, css):
    page = _open(browser, _page(
        f".frame{{{css};width:600px;height:400px}}.stage{{width:1920px;height:1080px}}",
        "<div style='padding:50px'><div class=frame id=f><div class=stage data-deck-stage id=s>"
        "<div id=br style='position:absolute;right:0;bottom:0;width:100px;height:100px'></div></div></div></div>"))
    try:
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
        hit = page.evaluate("""() => { const r = br.getBoundingClientRect();
          return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2).id; }""")
        assert hit == "br"
        # Given back when the page prints.
        page.emulate_media(media="print")
        page.wait_for_timeout(200)
        assert not page.evaluate("f.getAttribute('style')")
    finally:
        page.close()


def test_slides_in_the_body_are_fitted_through_a_host_wrapper_and_fixed_controls_stay_unscaled(browser):
    page = _open(browser, _page(
        ".slide{position:absolute;top:0;left:0;width:1920px;height:1080px;transform:translateX(100vw)}"
        ".slide.active{transform:none}",
        "<section class='slide active' id=a>A</section><section class=slide id=b>B</section>"
        "<button id=nx style='position:fixed;z-index:5;right:4px;bottom:4px;width:40px;height:30px'"
        " onclick=\"a.classList.remove('active');b.classList.add('active')\">n</button>"))
    try:
        assert _near(page.evaluate(RECT, "#a"), _want(1280, 720))
        assert page.evaluate(RECT, "#nx") == [1236, 686, 40, 30]
        assert page.evaluate("getComputedStyle(document.body).transform") == "none"
        page.click("#nx")
        page.wait_for_timeout(200)
        assert page.evaluate("document.elementFromPoint(640, 360).id") == "b"
        assert _near(page.evaluate(RECT, "#b"), _want(1280, 720))
    finally:
        page.close()


def test_a_box_holding_one_canvas_is_not_a_stage(browser):
    page = _open(browser, _page("", "<figure id=m style='display:inline-block;margin:0;line-height:0'>"
                                    "<canvas width=1920 height=1080 style='display:block'></canvas></figure>"
                                    "<div style='height:2000px'></div>"))
    try:
        assert page.evaluate("getComputedStyle(m).position") == "static"
        assert page.evaluate("getComputedStyle(document.body).overflow") == "visible"
    finally:
        page.close()


# ── the re-verify of the third version ──────────────────────────────


def test_slides_in_the_body_that_switch_by_their_own_translate_keep_switching(browser):
    # Tailwind v4's translate-x-* writes the `translate` property, not `transform`.
    page = _open(browser, _page(
        ".slide{position:absolute;top:0;left:0;width:1920px;height:1080px;translate:100vw 0}"
        ".slide.active{translate:0 0}",
        "<section class='slide active' id=a>A</section><section class=slide id=b>B</section>"
        "<button id=nx style='position:fixed;z-index:5;right:4px;bottom:4px;width:40px;height:30px'"
        " onclick=\"a.classList.remove('active');b.classList.add('active')\">n</button>"))
    try:
        assert page.evaluate("document.elementFromPoint(300, 300).id") == "a"
        assert _near(page.evaluate(RECT, "#a"), _want(1280, 720))
        # The slides' own translate is untouched; a host wrapper is what is fitted.
        assert page.evaluate("a.style.translate || ''") == ""
        assert page.evaluate("a.parentElement.hasAttribute('data-anton-deck-wrap')")
        assert page.evaluate(RECT, "#nx") == [1236, 686, 40, 30]
        page.click("#nx")
        page.wait_for_timeout(200)
        assert page.evaluate("document.elementFromPoint(300, 300).id") == "b"
        assert _near(page.evaluate(RECT, "#b"), _want(1280, 720))
    finally:
        page.close()


def test_container_query_units_inside_the_stage_are_kept(browser):
    page = _open(browser, _page(
        ".wrap{container-type:inline-size;width:1920px}.stage{width:1920px;height:1080px}.t{font-size:5cqw;margin:0}",
        "<div class=wrap id=w><div class=stage data-deck-stage id=s><p class=t id=t>Title</p></div></div>"))
    try:
        assert page.evaluate("getComputedStyle(t).fontSize") == "96px"
        assert page.evaluate("getComputedStyle(w).containerType") == "inline-size"
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
    finally:
        page.close()


@pytest.mark.parametrize("css", [
    "left:384px;top:126px;width:512px;height:468px",   # a centred dialog
    "left:200px;top:40px;width:880px;height:640px",    # a big overlay not flush with an edge
])
def test_a_centred_dialog_never_shrinks_the_stage(browser, css):
    page = _open(browser, _page(
        f".stage{{width:1920px;height:1080px}}#help{{position:fixed;z-index:10;{css}}}",
        "<div class=stage data-deck-stage id=s>x</div><div id=help><button>Close</button></div>"))
    try:
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
    finally:
        page.close()


def test_a_strip_flush_with_the_bottom_keeps_its_room_and_a_closed_panel_gives_it_back(browser):
    page = _open(browser, _page(
        ".stage{width:1920px;height:1080px}#strip{position:fixed;z-index:3;left:0;bottom:0;width:100%;height:216px}",
        "<div class=stage data-deck-stage id=s>x</div><div id=strip><button>1</button><button>2</button></div>"))
    try:
        left, top, width, height = page.evaluate(RECT, "#s")
        assert top + height <= 720 - 216 + 1 and abs(height - 504) <= 1
    finally:
        page.close()
    page = _open(browser, _page(
        ".row{display:flex}.stage{width:1920px;height:1080px}#side{width:500px;height:720px;flex:none}"
        "#side.hide{display:none}",
        "<div class=row><aside id=side><button>x</button></aside><div class=stage data-deck-stage id=s>x</div></div>"))
    try:
        assert page.evaluate(RECT, "#s")[0] >= 500
        page.evaluate("side.classList.add('hide')")
        page.wait_for_timeout(300)
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
    finally:
        page.close()


def test_an_unmarked_title_slide_holding_one_image_is_fitted(browser):
    page = _open(browser, _page(
        ".stage{width:1920px;height:1080px}",
        "<div class=stage id=s><img width=1920 height=1080 style='display:block' "
        "src='data:image/gif;base64,R0lGODlhAQABAAAAACw='></div>"))
    try:
        assert _near(page.evaluate(RECT, "#s"), _want(1280, 720))
    finally:
        page.close()


# ── slides styled as children of the body ───────────────────────────


def test_css_for_slides_as_children_of_the_body_still_applies_once_they_are_wrapped(browser):
    page = _open(browser, _page(
        "body > .slide{position:absolute;top:0;left:0;width:1920px;height:1080px;opacity:0}"
        "html > body > .slide.on{opacity:1}"
        "@media screen{body > section.slide{background:rgb(255, 0, 0)}}",
        "<section class='slide on' id=a>A</section><section class=slide id=b>B</section>"))
    try:
        assert page.evaluate("a.parentElement.hasAttribute('data-anton-deck-wrap')")
        assert page.evaluate("getComputedStyle(a).opacity") == "1"
        assert page.evaluate("getComputedStyle(b).opacity") == "0"
        assert page.evaluate("getComputedStyle(a).backgroundColor") == "rgb(255, 0, 0)"
        assert _near(page.evaluate(RECT, "#a"), _want(1280, 720))
        assert _near(page.evaluate(RECT, "#b"), _want(1280, 720))
    finally:
        page.close()


def test_a_copied_rule_wins_and_loses_where_the_original_did(browser):
    # `.slide.hidden` (0,2,0) beat `body > .slide` (0,1,1) before wrapping, and still does.
    page = _open(browser, _page(
        ".slide.hidden{display:none}"
        "body > .slide{position:absolute;top:0;left:0;width:1920px;height:1080px;display:block}",
        "<section class=slide id=a>A</section><section class='slide' id=b>B</section>"
        "<section class='slide hidden' id=c>C</section>"))
    try:
        assert page.evaluate("getComputedStyle(c).display") == "none"
        assert page.evaluate("getComputedStyle(a).display") == "block"
    finally:
        page.close()


def test_a_slide_added_to_the_body_later_joins_the_same_wrapper(browser):
    page = _open(browser, _page(
        ".slide{position:absolute;top:0;left:0;width:1920px;height:1080px;opacity:0}.slide.on{opacity:1}",
        "<section class='slide on' id=a>A</section><section class=slide id=b>B</section>"
        "<script>setTimeout(()=>{const s=document.createElement('section');s.className='slide';s.id='c';"
        "document.body.appendChild(s)},200)</script>"), wait=900)
    try:
        assert page.evaluate("document.querySelectorAll('[data-anton-deck-wrap]').length") == 1
        assert page.evaluate("c.parentElement.hasAttribute('data-anton-deck-wrap')")
        assert _near(page.evaluate(RECT, "#a"), _want(1280, 720))
    finally:
        page.close()
