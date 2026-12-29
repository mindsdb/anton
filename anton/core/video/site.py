"""The website side: launch a headless Chromium, research a site into a brief, film scenes.

Needs the `playwright` package and a Chromium it can launch. `ensure_chromium()`
downloads Playwright's headless shell when none is found (about 100 MB, once
per machine or pod). Only open sites the person owns or may promote.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urljoin, urlparse

from anton.core.video.ffmpeg import FPS, ClipWriter

_LAUNCH_ARGS = ["--disable-dev-shm-usage", "--hide-scrollbars", "--force-color-profile=srgb", "--mute-audio"]


class BrowserMissing(RuntimeError):
    """Playwright or a launchable Chromium is missing."""


def sync_playwright():
    try:
        from playwright.sync_api import sync_playwright as _sp
    except ImportError as exc:
        raise BrowserMissing(
            "Playwright is not installed: pass `playwright` in the scratchpad's `packages`, "
            "then call anton.core.video.site.ensure_chromium()."
        ) from exc
    return _sp()


def ensure_chromium(timeout: float = 600) -> str:
    """Make sure Playwright has a headless Chromium; downloads it when missing. Returns a status line."""
    proc = subprocess.run(
        [sys.executable, "-m", "playwright", "install", "chromium-headless-shell"],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
        raise BrowserMissing(f"could not install Chromium for Playwright:\n{tail}")
    return "Chromium headless shell is installed"


def launch_chromium(p, *, headless: bool = True):
    """A Chromium from Playwright `p`: its own build first, then an installed Google Chrome."""
    from playwright.sync_api import Error as PlaywrightError

    errors = []
    for kwargs in ({}, {"channel": "chrome"}):
        try:
            return p.chromium.launch(headless=headless, args=_LAUNCH_ARGS, **kwargs)
        except PlaywrightError as exc:
            errors.append(str(exc).strip().splitlines()[0])
    raise BrowserMissing(
        "no Chromium could be launched (" + "; ".join(errors) + "). Run "
        "anton.core.video.site.ensure_chromium() once, then try again. If it still fails here, "
        "this environment cannot run a browser: film with the shared browser's screenshots instead "
        "and animate them with stills.still_to_clip."
    )


@contextmanager
def open_site(
    url: str,
    *,
    width: int = 1280,
    height: int = 720,
    scale: float = 1.0,
    freeze_clock: bool = True,
    record_video_dir: str | Path | None = None,
    mobile: bool = False,
    color_scheme: str | None = None,
    locale: str | None = None,
    wait: str = "load",
) -> Iterator:
    """A Playwright page on `url` at a fixed viewport; closes everything on exit.

    `freeze_clock` installs Playwright's fake clock before the page loads, so
    timers and requestAnimationFrame only advance when `film_clip` steps them:
    every frame is exact, however slow the machine. `record_video_dir` records
    in real time instead (a .webm per page, at `page.video.path()` once the
    block ends): simpler for long interactions, less smooth.
    """
    with sync_playwright() as p:
        browser = launch_chromium(p)
        try:
            ctx_kwargs: dict = {"viewport": {"width": width, "height": height}, "device_scale_factor": scale}
            if mobile:
                ctx_kwargs.update(is_mobile=True, has_touch=True)
            if color_scheme:
                ctx_kwargs["color_scheme"] = color_scheme
            if locale:
                ctx_kwargs["locale"] = locale
            if record_video_dir:
                ctx_kwargs.update(record_video_dir=str(record_video_dir),
                                  record_video_size={"width": width, "height": height})
            context = browser.new_context(**ctx_kwargs)
            page = context.new_page()
            if freeze_clock:
                page.clock.install()
            page.goto(url, wait_until=wait, timeout=60_000)
            try:
                page.wait_for_load_state("networkidle", timeout=8_000)
            except Exception:  # noqa: BLE001 - pages that poll never go idle; carry on
                pass
            yield page
            context.close()
        finally:
            browser.close()


_ADVANCE_ANIMATIONS = """(dt) => {
  for (const a of document.getAnimations()) {
    try { if (a.playState !== 'paused') a.pause(); a.currentTime = (a.currentTime || 0) + dt; } catch (e) {}
  }
}"""


def film_clip(
    page,
    out: str | Path,
    *,
    seconds: float,
    fps: int = FPS,
    act: Callable | None = None,
    stepped: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    """Film the page for `seconds` into an H.264 clip, one screenshot per frame, streamed to ffmpeg.

    `act(page, t)` runs before each frame: scroll, hover, type, click at the
    right moment (`t` is seconds into the shot). With `stepped` (the page
    opened with `freeze_clock`), each frame advances the page clock and its
    CSS animations by exactly 1/fps s, so motion is perfectly smooth.
    """
    vp = page.viewport_size or {"width": 1280, "height": 720}
    n = max(1, int(round(seconds * fps)))
    elapsed_ms = 0
    with ClipWriter(out, width=vp["width"], height=vp["height"], fps=fps, encoded=True) as writer:
        for i in range(n):
            t = i / fps
            if act:
                act(page, t)
            writer.write(page.screenshot(type="png"))
            if stepped:
                target = int(round((i + 1) * 1000 / fps))
                page.clock.run_for(target - elapsed_ms)
                page.evaluate(_ADVANCE_ANIMATIONS, target - elapsed_ms)
                elapsed_ms = target
            if on_progress and i and i % (fps * 5) == 0:
                on_progress(f"filmed {i}/{n} frames")
    return Path(out)


def scroll_act(y_from: float, y_to: float, seconds: float, *, start: float = 0.0, easing: str = "in_out") -> Callable:
    """An `act` that scrolls from `y_from` to `y_to` pixels between `start` and `start + seconds`."""
    from anton.core.video.stills import ease

    def act(page, t):
        p = ease((t - start) / seconds if seconds > 0 else 1.0, easing)
        page.evaluate("y => window.scrollTo(0, y)", y_from + (y_to - y_from) * p)

    return act


def sequence(*steps: tuple[float, Callable]) -> Callable:
    """An `act` that runs each (time, fn(page)) once when the shot reaches that time,
    e.g. sequence((0.5, lambda p: p.hover("text=Pricing")), (1.2, lambda p: p.click("text=Pricing")))."""
    done: set[int] = set()

    def act(page, t):
        for i, (when, fn) in enumerate(steps):
            if t >= when and i not in done:
                done.add(i)
                fn(page)

    return act


# ── Research: the brief ─────────────────────────────────────────────────────

_EXTRACT = r"""() => {
  const q = (s) => Array.from(document.querySelectorAll(s));
  const meta = (n) => (document.querySelector(`meta[name="${n}"], meta[property="${n}"]`) || {}).content || '';
  const text = (el) => (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0.05; };
  const vars = {};
  for (const sheet of Array.from(document.styleSheets)) {
    let rules; try { rules = sheet.cssRules; } catch (e) { continue; }
    for (const r of Array.from(rules || [])) {
      if (!r.style || !r.selectorText || !/(^|,)\s*(:root|html|body)\b/.test(r.selectorText)) continue;
      for (const name of Array.from(r.style)) if (name.startsWith('--')) vars[name] = r.style.getPropertyValue(name).trim();
    }
  }
  const colors = {};
  const add = (c, w) => { if (!c || c === 'transparent' || /rgba\(.*,\s*0\)$/.test(c)) return; colors[c] = (colors[c] || 0) + w; };
  const els = q('body *').filter(visible).slice(0, 2500);
  for (const el of els) {
    const s = getComputedStyle(el); const r = el.getBoundingClientRect();
    const area = Math.min(r.width * r.height, 400000);
    add(s.backgroundColor, area);
    if (text(el) && el.children.length === 0) add(s.color, Math.min(area, 20000) + 2000);
  }
  const btns = q('a, button').filter(visible).filter(el => {
    const s = getComputedStyle(el); return s.backgroundColor && !/rgba\(0, 0, 0, 0\)|transparent/.test(s.backgroundColor); })
    .slice(0, 12).map(el => ({text: text(el).slice(0, 60), background: getComputedStyle(el).backgroundColor,
      color: getComputedStyle(el).color}));
  const fontOf = (el) => el ? getComputedStyle(el).fontFamily : '';
  const loaded = []; try { document.fonts.forEach(f => { if (f.status === 'loaded') loaded.push(f.family.replace(/["']/g, '')); }); } catch (e) {}
  const imgs = q('img').filter(visible).map(i => ({src: i.currentSrc || i.src, alt: i.alt || '',
      width: Math.round(i.getBoundingClientRect().width), height: Math.round(i.getBoundingClientRect().height)}))
    .filter(i => i.src && !i.src.startsWith('data:')).sort((a, b) => b.width * b.height - a.width * a.height).slice(0, 20);
  const logos = q('header img, nav img, a[href="/"] img, img[alt*="logo" i], img[src*="logo" i], img[class*="logo" i]')
    .map(i => i.currentSrc || i.src).filter(Boolean).slice(0, 5);
  const svgLogo = (document.querySelector('header svg, nav svg, a[href="/"] svg') || {}).outerHTML || '';
  return {
    url: location.href, title: document.title, lang: document.documentElement.lang || '',
    description: meta('description'), og: {title: meta('og:title'), description: meta('og:description'),
      image: meta('og:image'), site_name: meta('og:site_name')},
    theme_color: meta('theme-color'),
    page_background: [document.body, document.documentElement].map(e => getComputedStyle(e).backgroundColor)
      .find(c => c && !/rgba\(0, 0, 0, 0\)|transparent/.test(c)) || '',
    headings: q('h1, h2, h3').filter(visible).map(el => ({level: el.tagName, text: text(el).slice(0, 140)})).filter(h => h.text).slice(0, 40),
    nav: q('header a, nav a').filter(visible).map(a => ({text: text(a).slice(0, 40), href: a.href})).filter(a => a.text).slice(0, 30),
    ctas: btns,
    paragraphs: q('main p, section p, p').filter(visible).map(text).filter(t => t.length > 40).slice(0, 25),
    css_vars: vars, colors: Object.entries(colors).sort((a, b) => b[1] - a[1]).slice(0, 40),
    fonts: {body: fontOf(document.body), headings: fontOf(document.querySelector('h1, h2')), loaded: Array.from(new Set(loaded))},
    font_links: q('link[rel="stylesheet"], link[rel="preload"][as="font"]').map(l => l.href).filter(h => /font/i.test(h)),
    favicon: (q('link[rel~="icon"], link[rel="apple-touch-icon"]').map(l => l.href)[0]) || '',
    logos, svg_logo: svgLogo.length < 20000 ? svgLogo : '',
    images: imgs, videos: q('video').map(v => v.currentSrc || v.src || (v.querySelector('source') || {}).src).filter(Boolean),
    alternates: q('link[rel="alternate"][hreflang]').map(l => ({lang: l.hreflang, href: l.href})),
    page_height: document.documentElement.scrollHeight,
  };
}"""


def _parse_rgb(css: str) -> tuple[int, int, int, float] | None:
    import re

    m = re.match(r"rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)(?:[,\s/]+([\d.]+))?", css or "")
    if not m:
        return None
    return int(m[1]), int(m[2]), int(m[3]), float(m[4]) if m[4] else 1.0


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb[:3])


def _saturation(rgb) -> float:
    mx, mn = max(rgb[:3]) / 255, min(rgb[:3]) / 255
    return 0.0 if mx == 0 else (mx - mn) / mx


def brand_colors(weighted: list, page_background: str = "") -> dict:
    """Background, text and accent colours from (css colour, weight) pairs, heaviest first.

    The background is the page's own (body or html) when it sets one, else
    the heaviest colour; the accent is the heaviest saturated colour that is
    not the background, so a big coloured hero still leaves a page colour.
    """
    tally: Counter = Counter()
    for css, w in weighted:
        rgb = _parse_rgb(css)
        if rgb and rgb[3] > 0.5:
            tally[_hex(rgb)] += w
    ranked = [c for c, _ in tally.most_common()]
    page = _parse_rgb(page_background)
    background = _hex(page) if page and page[3] > 0.5 else (ranked[0] if ranked else "#ffffff")
    if background not in ranked:
        ranked.insert(0, background)

    def rgb(c):
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))

    def lum(c):
        r, g, b = rgb(c)
        return 0.299 * r + 0.587 * g + 0.114 * b

    readable = [c for c in ranked if c != background and abs(lum(c) - lum(background)) > 110]
    # Body text is usually a neutral; a saturated colour with contrast is more likely a brand block.
    text = next((c for c in readable if max(rgb(c)) - min(rgb(c)) < 64), readable[0] if readable else None)
    accents = [c for c in ranked if c != background and _saturation(rgb(c)) > 0.35 and 40 < lum(c) < 235]
    return {"background": background, "text": text, "accent": accents[0] if accents else None,
            "palette": ranked[:8], "accents": accents[:4]}


def _family_names(css_family: str) -> list[str]:
    generic = {"serif", "sans-serif", "monospace", "system-ui", "ui-sans-serif", "ui-serif", "cursive",
               "-apple-system", "blinkmacsystemfont", "segoe ui", "roboto", "helvetica neue", "arial",
               "helvetica", "apple color emoji", "segoe ui emoji", "noto color emoji", "inherit"}
    out = []
    for part in (css_family or "").split(","):
        name = part.strip().strip("'\"")
        if name and name.lower() not in generic and not name.startswith("var(") and name not in out:
            out.append(name)
    return out


def research_site(
    url: str,
    out_dir: str | Path,
    *,
    viewports: tuple[tuple[int, int], ...] = ((1440, 900), (390, 844)),
    pages: int = 3,
    download_assets: bool = True,
) -> dict:
    """Visit `url` (and up to `pages - 1` of its own nav links) and write brief.json in `out_dir`.

    The brief holds what later steps read: name, tagline and description,
    headings, nav, calls to action, copy for tone, brand colours (CSS
    variables and computed styles), fonts (loaded web fonts and stylesheet
    links), logo, favicon, the site's images and videos, languages offered,
    and full-page screenshots at each viewport (desktop and mobile). Logo,
    favicon and og:image are downloaded into `out_dir/assets` when
    `download_assets`. Writing the message, features and flows from it is the
    model's job: read brief.json and the screenshots.
    """
    out = Path(out_dir)
    (out / "screens").mkdir(parents=True, exist_ok=True)
    pages_seen: list[dict] = []
    with sync_playwright() as p:
        browser = launch_chromium(p)
        try:
            first = None
            for vw, vh in viewports:
                mobile = vw < 700
                ctx = browser.new_context(viewport={"width": vw, "height": vh}, is_mobile=mobile, has_touch=mobile,
                                          device_scale_factor=1)
                page = ctx.new_page()
                page.goto(url, wait_until="load", timeout=60_000)
                try:
                    page.wait_for_load_state("networkidle", timeout=8_000)
                except Exception:  # noqa: BLE001
                    pass
                tag = "mobile" if mobile else "desktop"
                shot = out / "screens" / f"home-{tag}.png"
                page.screenshot(path=str(shot), full_page=True)
                if first is None:
                    first = page.evaluate(_EXTRACT)
                    first["screenshot"] = {"desktop": str(shot)}
                    host = urlparse(first["url"]).netloc
                    links = []
                    for item in first["nav"]:
                        h = item["href"].split("#")[0]
                        if urlparse(h).netloc == host and h.rstrip("/") != first["url"].split("#")[0].rstrip("/") and h not in links:
                            links.append(h)
                    for i, link in enumerate(links[: max(0, pages - 1)]):
                        try:
                            page.goto(link, wait_until="load", timeout=30_000)
                            data = page.evaluate(_EXTRACT)
                            sub_shot = out / "screens" / f"page{i + 1}-{tag}.png"
                            page.screenshot(path=str(sub_shot), full_page=True)
                            pages_seen.append({"url": link, "title": data["title"], "headings": data["headings"][:12],
                                               "paragraphs": data["paragraphs"][:6], "screenshot": str(sub_shot)})
                        except Exception as exc:  # noqa: BLE001 - one bad page shouldn't sink the brief
                            pages_seen.append({"url": link, "error": str(exc).splitlines()[0]})
                else:
                    first["screenshot"][tag] = str(shot)
                ctx.close()
        finally:
            browser.close()
    data = first or {}
    colors = brand_colors(data.get("colors", []), data.get("page_background", ""))
    for name, value in (data.get("css_vars") or {}).items():
        rgb = _parse_rgb(value) if value.startswith("rgb") else None
        if value.startswith("#") or rgb:
            colors.setdefault("css_vars", {})[name] = value
    fonts = []
    for fam in _family_names(data.get("fonts", {}).get("headings", "")) + _family_names(
            data.get("fonts", {}).get("body", "")) + data.get("fonts", {}).get("loaded", []):
        if fam not in fonts and fam.lower() not in ("inherit",):
            fonts.append(fam)
    h1 = next((h["text"] for h in data.get("headings", []) if h["level"] == "H1"), "")
    name = (data.get("og") or {}).get("site_name") or (data.get("title") or "").split("|")[0].split(" - ")[0].strip()
    assets: dict = {}
    if download_assets:
        for key, src in (("logo", (data.get("logos") or [""])[0]), ("favicon", data.get("favicon")),
                         ("og_image", (data.get("og") or {}).get("image"))):
            if src:
                saved = _download(urljoin(data.get("url", url), src), out / "assets", key)
                if saved:
                    assets[key] = str(saved)
        if data.get("svg_logo"):
            path = out / "assets" / "logo-inline.svg"
            path.write_text(data["svg_logo"], encoding="utf-8")
            assets["logo_svg"] = str(path)
    brief = {
        "url": data.get("url", url),
        "name": name,
        "tagline": h1 or (data.get("og") or {}).get("title") or "",
        "description": data.get("description") or (data.get("og") or {}).get("description") or "",
        "headings": data.get("headings", []),
        "nav": data.get("nav", []),
        "ctas": [c["text"] for c in data.get("ctas", []) if c.get("text")],
        "copy_sample": data.get("paragraphs", []),
        "brand": {"colors": colors, "theme_color": data.get("theme_color") or None, "fonts": fonts,
                  "font_links": data.get("font_links", [])},
        "assets": assets,
        "images": data.get("images", []),
        "videos": data.get("videos", []),
        "languages": sorted(({data.get("lang") or ""} | {a["lang"] for a in data.get("alternates", [])}) - {""}),
        "screenshots": data.get("screenshot", {}),
        "pages": pages_seen,
        "page_height": data.get("page_height"),
        # Filled in by the model after reading the above:
        "message": "", "features": [], "flows": [], "tone": "",
    }
    (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    return brief


def _download(url: str, folder: Path, stem: str) -> Path | None:
    import urllib.request

    try:
        folder.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (anton-video-tools)"})
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 - the site being researched
            data = resp.read(10_000_000)
            ctype = resp.headers.get("Content-Type", "")
    except Exception:  # noqa: BLE001 - an asset we can't fetch is just left out
        return None
    ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/svg+xml": ".svg",
           "image/x-icon": ".ico", "image/vnd.microsoft.icon": ".ico", "image/gif": ".gif"}.get(
        ctype.split(";")[0].strip(), Path(urlparse(url).path).suffix or ".bin")
    path = folder / f"{stem}{ext}"
    path.write_bytes(data)
    return path


__all__ = [
    "BrowserMissing", "sync_playwright", "ensure_chromium", "launch_chromium", "open_site", "film_clip",
    "scroll_act", "sequence", "brand_colors", "research_site",
]
