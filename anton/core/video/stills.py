"""Stills as footage: motion on a single image, parallax from layers, drawn cards.

A still (a generated image, a site screenshot, a logo) becomes a clip the
edit list uses like any filmed one. Frames are drawn with Pillow at sub-pixel
precision and streamed to ffmpeg, so motion is smooth and nothing large is
written to disk.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Sequence

from anton.core.video.ffmpeg import FPS, ClipWriter

MOTIONS = (
    "none", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down",
    "slide_left", "slide_right", "slide_up", "slide_down",
)
# The sizes generate_image() takes, by the aspect they are closest to.
IMAGE_SIZES = {"16:9": "1536x1024", "9:16": "1024x1536", "1:1": "1024x1024", "4:5": "1024x1536"}


def image_size_for(aspect: str) -> str:
    """The generate_image() `size` nearest to a video aspect ("16:9", "9:16", "1:1", "4:5")."""
    from anton.core.video.ffmpeg import PLATFORM_ASPECTS

    return IMAGE_SIZES.get(PLATFORM_ASPECTS.get(aspect.lower(), aspect), "1024x1024")


def ease(t: float, kind: str = "in_out") -> float:
    """0..1 → 0..1. "linear", "in_out" (smoothstep), "out" (cubic), "in" (cubic)."""
    t = min(1.0, max(0.0, t))
    if kind == "linear":
        return t
    if kind == "out":
        return 1 - (1 - t) ** 3
    if kind == "in":
        return t ** 3
    return t * t * (3 - 2 * t)


def _rgb(color) -> tuple[int, int, int]:
    if isinstance(color, str):
        c = color.lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    return tuple(int(v) for v in color[:3])  # type: ignore[return-value]


def _open(image):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    with Image.open(image) as im:
        return im.convert("RGBA")


def _cover_window(sw: int, sh: int, width: int, height: int) -> tuple[float, float]:
    """The largest window of the frame's aspect inside a sw×sh image."""
    target = width / height
    if sw / sh > target:
        return sh * target, float(sh)
    return float(sw), sw / target


def still_frames(
    image,
    *,
    duration: float,
    width: int,
    height: int,
    fps: int = FPS,
    motion: str = "zoom_in",
    zoom: float = 1.12,
    background="#000000",
    easing: str = "in_out",
    slide_seconds: float = 0.6,
) -> Iterator:
    """Yield round(duration*fps) RGB frames of `image` with `motion` (see MOTIONS).

    zoom_*: a Ken Burns push in or out by `zoom`. pan_*: the window, `zoom`
    times smaller than the image's cover crop, travels across it. slide_*: the
    image, fitted inside the frame, slides in over `background` and holds (a
    transparent PNG slides in as a cut-out).
    """
    from PIL import Image

    if motion not in MOTIONS:
        raise ValueError(f"unknown motion {motion!r}; use one of {MOTIONS}")
    src = _open(image)
    n = max(1, int(round(duration * fps)))
    bg = _rgb(background)
    if motion.startswith("slide_"):
        fitted = src.copy()
        fitted.thumbnail((width, height), Image.LANCZOS)
        if fitted.width < width * 0.98 and fitted.height < height * 0.98 and src.width >= width:
            fitted = src.resize((width, height))
        fw, fh = fitted.size
        home = ((width - fw) / 2, (height - fh) / 2)
        direction = {"slide_left": (1, 0), "slide_right": (-1, 0), "slide_up": (0, 1), "slide_down": (0, -1)}[motion]
        travel = max(1, int(round(min(slide_seconds, duration * 0.5) * fps)))
        for i in range(n):
            p = 1 - ease(i / travel, "out") if i < travel else 0.0
            x = home[0] + direction[0] * p * (width + fw) / 2 * 1.2
            y = home[1] + direction[1] * p * (height + fh) / 2 * 1.2
            frame = Image.new("RGBA", (width, height), bg + (255,))
            frame.alpha_composite(fitted, (int(round(x)), int(round(y))))
            yield frame.convert("RGB")
        return
    flat = Image.new("RGBA", src.size, bg + (255,))
    flat.alpha_composite(src)
    flat = flat.convert("RGB")
    cw, ch = _cover_window(src.width, src.height, width, height)
    cx, cy = src.width / 2, src.height / 2
    for i in range(n):
        p = ease(i / (n - 1) if n > 1 else 1.0, easing)
        if motion in ("zoom_in", "zoom_out", "none"):
            z = 1.0 if motion == "none" else (1 + (zoom - 1) * (p if motion == "zoom_in" else 1 - p))
            w, h = cw / z, ch / z
            x0, y0 = cx - w / 2, cy - h / 2
        else:
            w, h = cw / zoom, ch / zoom
            slack_x, slack_y = src.width - w, src.height - h
            q = p if motion in ("pan_right", "pan_down") else 1 - p
            x0 = slack_x * q if motion in ("pan_left", "pan_right") else (src.width - w) / 2
            y0 = slack_y * q if motion in ("pan_up", "pan_down") else (src.height - h) / 2
        yield flat.resize((width, height), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))


def still_to_clip(image, out: str | Path, *, duration: float, width: int, height: int, fps: int = FPS,
                  motion: str = "zoom_in", zoom: float = 1.12, background="#000000",
                  easing: str = "in_out", crf: int = 18) -> Path:
    """A clip of `duration` seconds from one still, with motion (see `still_frames`)."""
    with ClipWriter(out, width=width, height=height, fps=fps, crf=crf) as writer:
        for frame in still_frames(image, duration=duration, width=width, height=height, fps=fps,
                                  motion=motion, zoom=zoom, background=background, easing=easing):
            writer.write(frame)
    return Path(out)


def parallax_frames(
    layers: Sequence[dict],
    *,
    duration: float,
    width: int,
    height: int,
    fps: int = FPS,
    direction: str = "left",
    distance: float = 0.06,
    zoom: float = 1.0,
) -> Iterator:
    """Yield frames where layers drift at different speeds (a 2.5D move).

    Each layer: {"image": path or Image, "depth": 0..1 (0 still, 1 fastest),
    "fit": "cover" (fills the frame, for a background) or a fraction of the
    frame's width, "at": (x, y) centre in frame fractions, default (0.5, 0.5)}.
    Layers draw in order, so put the background first and cut-outs (PNG with
    transparency) after it. `distance` is how far a depth-1 layer travels, as
    a fraction of the frame's width (or height, for "up"/"down").
    """
    from PIL import Image

    vec = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[direction]
    prepared = []
    for layer in layers:
        img = _open(layer["image"])
        depth = float(layer.get("depth", 0.0))
        fit = layer.get("fit", "cover")
        over = 1 + 2 * distance * depth
        if fit == "cover":
            s = max(width * over / img.width, height * over / img.height) * zoom
        else:
            s = width * float(fit) / img.width
        img = img.resize((max(1, int(round(img.width * s))), max(1, int(round(img.height * s)))), Image.LANCZOS)
        at = layer.get("at", (0.5, 0.5))
        prepared.append((img, depth, at))
    n = max(1, int(round(duration * fps)))
    for i in range(n):
        p = ease(i / (n - 1) if n > 1 else 1.0, "in_out") - 0.5
        frame = Image.new("RGBA", (width, height), (0, 0, 0, 255))
        for img, depth, at in prepared:
            dx = vec[0] * p * distance * depth * width
            dy = vec[1] * p * distance * depth * height
            x = at[0] * width - img.width / 2 + dx
            y = at[1] * height - img.height / 2 + dy
            frame.alpha_composite(img, (int(round(x)), int(round(y))))
        yield frame.convert("RGB")


def parallax_clip(layers: Sequence[dict], out: str | Path, *, duration: float, width: int, height: int,
                  fps: int = FPS, direction: str = "left", distance: float = 0.06, crf: int = 18) -> Path:
    """A clip from `parallax_frames`."""
    with ClipWriter(out, width=width, height=height, fps=fps, crf=crf) as writer:
        for frame in parallax_frames(layers, duration=duration, width=width, height=height, fps=fps,
                                     direction=direction, distance=distance):
            writer.write(frame)
    return Path(out)


def gradient(width: int, height: int, colors: Sequence, *, angle: float = 135.0):
    """A linear gradient image through `colors` at `angle` degrees (CSS-style)."""
    from PIL import Image

    stops = [_rgb(c) for c in colors] or [(0, 0, 0)]
    if len(stops) == 1:
        return Image.new("RGB", (width, height), stops[0])
    rad = math.radians(angle - 90)
    dx, dy = math.cos(rad), math.sin(rad)
    span = abs(width * dx) + abs(height * dy) or 1.0
    # One row of 256 colours, mapped through a per-pixel position via an L mask.
    ramp = Image.new("RGB", (256, 1))
    for i in range(256):
        f = i / 255 * (len(stops) - 1)
        a, b = stops[int(f)], stops[min(int(f) + 1, len(stops) - 1)]
        t = f - int(f)
        ramp.putpixel((i, 0), tuple(int(round(a[k] + (b[k] - a[k]) * t)) for k in range(3)))
    pos = Image.new("L", (width, height))
    px = pos.load()
    for y in range(height):
        for x in range(width):
            v = ((x - width / 2) * dx + (y - height / 2) * dy) / span + 0.5
            px[x, y] = max(0, min(255, int(v * 255)))
    lut = [ramp.getpixel((i, 0)) for i in range(256)]
    out = Image.new("RGB", (width, height))
    out.putdata([lut[v] for v in pos.tobytes()])
    return out


def title_card(
    out: str | Path,
    *,
    width: int,
    height: int,
    title: str,
    subtitle: str = "",
    colors: Sequence = ("#111827", "#1f2937"),
    text_color="#ffffff",
    accent=None,
    font: str | Path | None = None,
    subtitle_font: str | Path | None = None,
    logo: str | Path | None = None,
    uppercase: bool = False,
) -> Path:
    """A drawn card: gradient background, wrapped title, optional subtitle and logo.
    The fallback for a title or end card when no image model is set."""
    from PIL import Image, ImageDraw

    from anton.core.video.fonts import load_font, wrap_text

    small = max(64, min(width, height) // 4)
    bg = gradient(small * width // min(width, height), small * height // min(width, height), colors)
    bg = bg.resize((width, height), Image.BICUBIC).convert("RGBA")
    draw = ImageDraw.Draw(bg)
    base = min(width, height)
    title = title.upper() if uppercase else title
    tf = load_font(font, int(base * 0.09))
    lines = wrap_text(draw, title, tf, int(width * 0.84))
    sf = load_font(subtitle_font or font, int(base * 0.04)) if subtitle else None
    sub_lines = wrap_text(draw, subtitle, sf, int(width * 0.8)) if sf else []
    lh = int(base * 0.105)
    sh = int(base * 0.055)
    logo_img = None
    if logo:
        logo_img = _open(logo)
        logo_img.thumbnail((int(width * 0.3), int(base * 0.14)), Image.LANCZOS)
    block = len(lines) * lh + (len(sub_lines) * sh + int(base * 0.03) if sub_lines else 0)
    block += (logo_img.height + int(base * 0.04)) if logo_img else 0
    y = (height - block) / 2
    if logo_img:
        bg.alpha_composite(logo_img, (int((width - logo_img.width) / 2), int(y)))
        y += logo_img.height + base * 0.04
    for line in lines:
        draw.text((width / 2, y), line, font=tf, fill=_rgb(text_color), anchor="ma")
        y += lh
    if accent and sub_lines:
        draw.rectangle([width / 2 - base * 0.05, y + base * 0.005, width / 2 + base * 0.05, y + base * 0.012],
                       fill=_rgb(accent))
    y += base * 0.03
    for line in sub_lines:
        draw.text((width / 2, y), line, font=sf, fill=_rgb(text_color), anchor="ma")
        y += sh
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out)
    return out


def knock_out_background(image, out: str | Path, *, tolerance: int = 40, color=None, feather: int = 2) -> Path:
    """Make a generated sticker's flat background transparent (a chroma key).

    Ask the image model for the subject "on a plain solid white background"
    (or green), then knock that colour out. `color` defaults to the
    top-left pixel; `tolerance` is the RGB distance still counted as background.
    """
    from PIL import ImageChops, ImageFilter

    img = _open(image)
    key = _rgb(color) if color is not None else img.getpixel((0, 0))[:3]
    channels = img.convert("RGB").split()
    diffs = [ch.point(lambda v, k=k: abs(v - k)) for ch, k in zip(channels, key)]
    # Largest per-channel distance from the key colour: background where it is small.
    far = ImageChops.lighter(ImageChops.lighter(diffs[0], diffs[1]), diffs[2])
    mask = far.point(lambda v: 255 if v > tolerance else 0)
    if feather:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    img.putalpha(ImageChops.multiply(mask, img.getchannel("A")))
    out = Path(out)
    img.save(out.with_suffix(".png"))
    return out.with_suffix(".png")


__all__ = [
    "MOTIONS", "IMAGE_SIZES", "image_size_for", "ease", "still_frames", "still_to_clip",
    "parallax_frames", "parallax_clip", "gradient", "title_card", "knock_out_background",
]
