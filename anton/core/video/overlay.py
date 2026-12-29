"""Captions, stickers and other overlays, rendered as transparent PNG frames.

Two renderers, both writing frame_00000.png, frame_00001.png, ... at the
video's fps, which `ffmpeg.compose` lays over the base cut:

- Pillow (`render_overlay_frames`, `render_captions`): no browser needed.
  `render_captions` animates captions and stickers from a Style.
- Chrome (`render_html_overlay`): an HTML page with one `draw(t)` function,
  screenshotted with a transparent background every 1/fps seconds. Use it
  for the site's own web fonts, CSS effects or anything easier in HTML.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from anton.core.video.ffmpeg import FPS
from anton.core.video.fonts import font_for_language, load_font, wrap_text
from anton.core.video.stills import _open, _rgb, ease
from anton.core.video.styles import Style, preset

FRAME_PATTERN = "frame_%05d.png"


def _frame_path(out_dir: Path, i: int) -> Path:
    return out_dir / (FRAME_PATTERN % i)


def render_overlay_frames(
    draw: Callable,
    out_dir: str | Path,
    *,
    duration: float,
    width: int,
    height: int,
    fps: int = FPS,
    on_progress: Callable[[str], None] | None = None,
) -> int:
    """Call `draw(t, image, ctx)` for each frame and save it as a transparent PNG.

    `image` is a blank RGBA Pillow image of the frame size and `ctx` its
    ImageDraw. Returns the number of frames written: round(duration * fps).
    """
    from PIL import Image, ImageDraw

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(duration * fps)))
    for i in range(n):
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw(i / fps, img, ImageDraw.Draw(img))
        img.save(_frame_path(out, i), compress_level=1)
        if on_progress and i and i % (fps * 5) == 0:
            on_progress(f"overlay frame {i}/{n}")
    return n


@dataclass(frozen=True)
class Caption:
    """On-screen text from `start` to `end` seconds. `sub` is a smaller second line.
    `layout`/`anim` default to the style's; `language` picks a font that covers it."""

    text: str
    start: float
    end: float
    sub: str = ""
    layout: str | None = None
    anim: str | None = None
    language: str | None = None


@dataclass(frozen=True)
class Sticker:
    """An image (PNG with transparency works best) shown from `start` to `end`.
    `at` is its centre in frame fractions; `width` a fraction of the frame width."""

    image: str | Path
    start: float
    end: float
    at: tuple[float, float] = (0.85, 0.2)
    width: float = 0.2
    anim: str = "pop"


def _with_alpha(img, alpha: float):
    if alpha >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * max(0.0, alpha))))
    return out


def _back_out(t: float) -> float:
    c = 1.70158
    t = min(1.0, max(0.0, t)) - 1
    return 1 + (c + 1) * t ** 3 + c * t ** 2


class _CaptionRenderer:
    def __init__(self, style: Style, width: int, height: int, font_override=None):
        self.style, self.w, self.h = style, width, height
        self.base = min(width, height)
        self.font_override = font_override
        self._fonts: dict = {}
        self._blocks: dict = {}

    def font(self, language: str | None, size: int, weight: int):
        key = (language, size, weight)
        if key not in self._fonts:
            path = self.font_override
            if path is None:
                path = self._font_path(language, weight)
            self._fonts[key] = load_font(path, size)
        return self._fonts[key]

    def _font_path(self, language: str | None, weight: int):
        from anton.core.video.fonts import LANGUAGE_FONTS, fetch_font

        family = self.style.font
        if Path(family).exists():
            return family
        lang = (language or "en").lower()
        try:
            if lang in LANGUAGE_FONTS or lang.split("-")[0] in LANGUAGE_FONTS:
                return font_for_language(lang, weight=weight)
            try:
                return fetch_font(family, weight=weight)
            except Exception:  # noqa: BLE001 - this weight may not exist; try the regular one
                return fetch_font(family, weight=400)
        except Exception:  # noqa: BLE001 - offline: Pillow's default font
            return None

    def sizes(self, layout: str) -> tuple[float, float]:
        return {"big_center": (0.1, 0.045), "center": (0.07, 0.038), "lower_third": (0.052, 0.032),
                "top": (0.055, 0.032), "bottom": (0.05, 0.03)}.get(layout, (0.06, 0.035))

    def block(self, cap: Caption, text: str):
        """The caption's text (or a typed prefix of it) drawn once as an RGBA image."""
        from PIL import Image, ImageDraw

        layout = cap.layout or self.style.caption_layout
        key = (id(cap), text, layout)
        if key in self._blocks:
            return self._blocks[key]
        st = self.style
        main = text.upper() if st.uppercase else text
        sub = (cap.sub.upper() if st.uppercase else cap.sub) if cap.sub else ""
        ts, ss = self.sizes(layout)
        tf = self.font(cap.language, int(self.base * ts), st.title_weight)
        sf = self.font(cap.language, int(self.base * ss), st.body_weight)
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        max_w = int(self.w * (0.62 if layout == "lower_third" else 0.86))
        lines = wrap_text(probe, main, tf, max_w) if main else []
        sub_lines = wrap_text(probe, sub, sf, max_w) if sub else []
        # Measure on the full text, so a typed prefix keeps the final box size.
        full_lines = wrap_text(probe, cap.text.upper() if st.uppercase else cap.text, tf, max_w)
        lh, sh = int(self.base * ts * 1.25), int(self.base * ss * 1.35)
        tw = max([probe.textlength(s, font=tf) for s in full_lines] + [probe.textlength(s, font=sf) for s in sub_lines] + [1])
        pad = int(self.base * 0.025)
        bw, bh = int(tw + 2 * pad), int(len(full_lines) * lh + len(sub_lines) * sh + 2 * pad)
        accent_w = int(self.base * 0.008) if layout == "lower_third" else 0
        img = Image.new("RGBA", (bw + accent_w, bh), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if st.caption_box:
            box = st.caption_box.lstrip("#")
            rgba = _rgb("#" + box[:6]) + ((int(box[6:8], 16),) if len(box) >= 8 else (200,))
            d.rounded_rectangle([accent_w, 0, bw + accent_w - 1, bh - 1], radius=int(pad * 0.6), fill=rgba)
        if accent_w:
            d.rectangle([0, 0, accent_w - 1, bh - 1], fill=_rgb(st.accent))
        centered = layout not in ("lower_third",)
        stroke = max(1, int(self.base * ts * 0.06)) if not st.caption_box else 0
        y = pad
        for line in lines:
            x = (accent_w + bw / 2) if centered else accent_w + pad
            d.text((x, y), line, font=tf, fill=_rgb(st.text), anchor="ma" if centered else "la",
                   stroke_width=stroke, stroke_fill=(0, 0, 0))
            y += lh
        y = pad + len(full_lines) * lh
        for line in sub_lines:
            x = (accent_w + bw / 2) if centered else accent_w + pad
            d.text((x, y), line, font=sf, fill=_rgb(st.accent if not st.caption_box else st.text),
                   anchor="ma" if centered else "la", stroke_width=max(0, stroke - 1), stroke_fill=(0, 0, 0))
            y += sh
        self._blocks[key] = img
        return img

    def position(self, layout: str, bw: int, bh: int) -> tuple[float, float]:
        w, h = self.w, self.h
        safe = self.style.letterbox * h
        if layout == "lower_third":
            return w * 0.06, h - safe - h * 0.1 - bh
        if layout == "top":
            return (w - bw) / 2, safe + h * 0.08
        if layout == "bottom":
            return (w - bw) / 2, h - safe - h * 0.08 - bh
        return (w - bw) / 2, (h - bh) / 2

    def draw_caption(self, frame, cap: Caption, t: float) -> None:
        from PIL import Image

        st = self.style
        anim = cap.anim or st.caption_anim
        layout = cap.layout or st.caption_layout
        t_in, t_out = st.caption_seconds_in, st.caption_seconds_out
        p_in = (t - cap.start) / t_in if t_in > 0 else 1.0
        p_out = (cap.end - t) / t_out if t_out > 0 else 1.0
        alpha = min(1.0, max(0.0, min(p_in, p_out)))
        text = cap.text
        if anim == "typewriter":
            cps = max(len(cap.text) / max(0.3, (cap.end - cap.start) * 0.5), 12.0)
            text = cap.text[: max(0, min(len(cap.text), int((t - cap.start) * cps) + 1))]
            alpha = min(1.0, max(0.0, p_out))
        block = self.block(cap, text)
        full = self.block(cap, cap.text)
        x, y = self.position(layout, full.width, full.height)
        if anim == "fade_up":
            y += (1 - ease(min(1.0, p_in), "out")) * self.base * 0.04
        elif anim == "slide":
            x -= (1 - ease(min(1.0, p_in), "out")) * (x + full.width)
        elif anim == "pop" and p_in < 1:
            s = max(0.05, _back_out(p_in) * 0.4 + 0.6 if p_in < 1 else 1.0)
            block = block.resize((max(1, int(block.width * s)), max(1, int(block.height * s))), Image.BICUBIC)
            x += (full.width - block.width) / 2
            y += (full.height - block.height) / 2
            alpha = min(1.0, p_out, p_in * 2)
        elif anim == "none":
            alpha = 1.0
        frame.alpha_composite(_with_alpha(block, alpha), (int(round(x)), int(round(y))))

    def draw_sticker(self, frame, sticker: Sticker, img, t: float) -> None:
        from PIL import Image

        p_in = (t - sticker.start) / 0.35
        p_out = (sticker.end - t) / 0.25
        alpha = min(1.0, max(0.0, min(p_in, p_out)))
        s = 1.0
        if sticker.anim == "pop" and p_in < 1:
            s = max(0.05, _back_out(p_in))
        elif sticker.anim == "float":
            s = 1 + 0.03 * math.sin((t - sticker.start) * 2 * math.pi / 2.5)
        out = img if s == 1.0 else img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BICUBIC)
        x = sticker.at[0] * self.w - out.width / 2
        y = sticker.at[1] * self.h - out.height / 2
        frame.alpha_composite(_with_alpha(out, alpha), (int(round(x)), int(round(y))))


def render_captions(
    captions: Sequence[Caption | dict],
    out_dir: str | Path,
    *,
    duration: float,
    width: int,
    height: int,
    style: Style | str = "clean",
    stickers: Sequence[Sticker | dict] = (),
    fps: int = FPS,
    font: str | Path | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> int:
    """Captions and stickers animated as the style says, plus its letterbox bars.

    Writes round(duration * fps) transparent PNGs and returns that count.
    Frames with nothing on them are written from one cached empty PNG.
    `font` overrides the style's font with a file (e.g. the site's own TTF).
    """
    from PIL import Image, ImageDraw

    st = preset(style) if isinstance(style, str) else style
    caps = [c if isinstance(c, Caption) else Caption(**c) for c in captions]
    sticks = [s if isinstance(s, Sticker) else Sticker(**s) for s in stickers]
    renderer = _CaptionRenderer(st, width, height, font_override=font)
    sticker_imgs = []
    for s in sticks:
        img = _open(s.image)
        target_w = max(1, int(width * s.width))
        sticker_imgs.append(img.resize((target_w, max(1, int(img.height * target_w / img.width))), Image.LANCZOS))
    bar = int(round(st.letterbox * height))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    empty = io.BytesIO()
    blank = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if bar:
        ImageDraw.Draw(blank).rectangle([0, 0, width, bar - 1], fill=(0, 0, 0, 255))
        ImageDraw.Draw(blank).rectangle([0, height - bar, width, height], fill=(0, 0, 0, 255))
    blank.save(empty, format="PNG", compress_level=1)
    empty_bytes = empty.getvalue()
    n = max(1, int(round(duration * fps)))
    for i in range(n):
        t = i / fps
        live_caps = [c for c in caps if c.start <= t < c.end]
        live_sticks = [(s, im) for s, im in zip(sticks, sticker_imgs) if s.start <= t < s.end]
        path = _frame_path(out, i)
        if not live_caps and not live_sticks:
            path.write_bytes(empty_bytes)
            continue
        frame = blank.copy()
        for s, im in live_sticks:
            renderer.draw_sticker(frame, s, im, t)
        for c in live_caps:
            renderer.draw_caption(frame, c, t)
        frame.save(path, compress_level=1)
        if on_progress and i % (fps * 5) == 0:
            on_progress(f"caption frame {i}/{n}")
    return n


def render_html_overlay(
    html: str | Path,
    out_dir: str | Path,
    *,
    duration: float,
    width: int,
    height: int,
    fps: int = FPS,
    on_progress: Callable[[str], None] | None = None,
) -> int:
    """Screenshot an HTML overlay page every 1/fps seconds with a transparent background.

    `html` is markup or a path to an .html file. The page must define
    `window.draw = (t) => {...}` that puts the scene for time t (seconds)
    on screen, and keep `html, body { background: transparent }`. Embed fonts
    with `fonts.font_face_css` so nothing loads from the network mid-render.
    Returns the number of frames written. Needs Playwright and a Chromium
    (`site.ensure_chromium()`).
    """
    from anton.core.video.site import launch_chromium, sync_playwright

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(duration * fps)))
    with sync_playwright() as p:
        browser = launch_chromium(p)
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            if isinstance(html, Path) or (isinstance(html, str) and html.strip().endswith(".html") and Path(html).exists()):
                page.goto(Path(html).resolve().as_uri(), wait_until="load")
            else:
                page.set_content(str(html), wait_until="load")
            page.evaluate("() => document.fonts.ready.then(() => true)")
            if not page.evaluate("() => typeof window.draw === 'function'"):
                raise ValueError("the overlay page must define window.draw(t)")
            for i in range(n):
                page.evaluate("t => window.draw(t)", i / fps)
                page.screenshot(path=str(_frame_path(out, i)), omit_background=True)
                if on_progress and i and i % (fps * 5) == 0:
                    on_progress(f"html overlay frame {i}/{n}")
        finally:
            browser.close()
    return n


__all__ = [
    "FRAME_PATTERN", "Caption", "Sticker", "render_overlay_frames", "render_captions", "render_html_overlay",
]
