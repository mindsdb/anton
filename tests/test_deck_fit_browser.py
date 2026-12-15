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


def _open(browser, html: str, w: int = 1280, h: int = 720):
    page = browser.new_page(viewport={"width": w, "height": h})
    page.set_content(html)
    page.wait_for_timeout(300)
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
