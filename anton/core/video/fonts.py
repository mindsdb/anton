"""Fonts for captions and cards: fetched on demand, so no image has to carry them.

Families come from Fontsource on jsDelivr (open-licence fonts, mostly SIL OFL),
one TTF per weight and subset, cached on disk. CJK subsets are about 2 MB a
weight, so a pad fetches only the languages a video uses.
"""

from __future__ import annotations

import base64
import os
import re
import tempfile
import urllib.request
from pathlib import Path

_FONTSOURCE = "https://cdn.jsdelivr.net/fontsource/fonts/{id}@latest/{subset}-{weight}-{style}.ttf"
# A family and Fontsource subset that covers each script.
LANGUAGE_FONTS: dict[str, tuple[str, str]] = {
    "ja": ("Noto Sans JP", "japanese"),
    "ko": ("Noto Sans KR", "korean"),
    "zh": ("Noto Sans SC", "chinese-simplified"),
    "zh-cn": ("Noto Sans SC", "chinese-simplified"),
    "zh-tw": ("Noto Sans TC", "chinese-traditional"),
    "zh-hk": ("Noto Sans TC", "chinese-traditional"),
    "ar": ("Noto Sans Arabic", "arabic"),
    "he": ("Noto Sans Hebrew", "hebrew"),
    "hi": ("Noto Sans Devanagari", "devanagari"),
    "th": ("Noto Sans Thai", "thai"),
    "ru": ("Noto Sans", "cyrillic"),
    "uk": ("Noto Sans", "cyrillic"),
    "el": ("Noto Sans", "greek"),
    "vi": ("Noto Sans", "vietnamese"),
}
_LATIN_EXT = {"pl", "cs", "sk", "hu", "ro", "hr", "sl", "tr", "lv", "lt", "et"}


def cache_dir() -> Path:
    """Where fetched fonts are kept: ANTON_FONT_CACHE, else a folder in the temp dir."""
    root = Path(os.environ.get("ANTON_FONT_CACHE") or Path(tempfile.gettempdir()) / "anton-fonts")
    root.mkdir(parents=True, exist_ok=True)
    return root


def font_id(family: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-")


def fetch_font(family: str, *, weight: int = 400, subset: str = "latin", style: str = "normal",
               timeout: float = 30) -> Path:
    """Download one weight of an open-licence family (e.g. "Inter", "Noto Sans JP") and return its TTF.

    `subset` picks the characters: "latin", "latin-ext", "cyrillic", "japanese",
    "korean", "chinese-simplified", ... (`font_for_language` picks it for you).
    """
    fid = font_id(family)
    target = cache_dir() / f"{fid}-{subset}-{weight}-{style}.ttf"
    if target.exists() and target.stat().st_size > 1000:
        return target
    url = _FONTSOURCE.format(id=fid, subset=subset, weight=weight, style=style)
    req = urllib.request.Request(url, headers={"User-Agent": "anton-video-tools"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https host
        data = resp.read()
    if data[:4] not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
        raise RuntimeError(f"{family} {weight} ({subset}) is not available from Fontsource")
    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


def font_for_language(language: str, *, weight: int = 400, family: str | None = None) -> Path:
    """A font that can show `language` ("en", "ja", "zh-tw", ...). Latin languages use `family`
    (default "Inter"); others use the Noto family for their script."""
    lang = language.lower()
    if lang in LANGUAGE_FONTS or lang.split("-")[0] in LANGUAGE_FONTS:
        fam, subset = LANGUAGE_FONTS.get(lang) or LANGUAGE_FONTS[lang.split("-")[0]]
        return fetch_font(fam, weight=weight, subset=subset)
    subset = "latin-ext" if lang.split("-")[0] in _LATIN_EXT else "latin"
    return fetch_font(family or "Inter", weight=weight, subset=subset)


def install_browser_font(language: str, *, weight: int = 400) -> Path:
    """Make a script's font visible to Chromium (fontconfig's per-user folder), for filming
    a page whose text in that language would otherwise show as boxes. Restart the browser after."""
    import shutil
    import subprocess

    src = font_for_language(language, weight=weight)
    folder = Path.home() / ".local" / "share" / "fonts"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / src.name
    if not target.exists():
        shutil.copyfile(src, target)
    if shutil.which("fc-cache"):
        subprocess.run(["fc-cache", "-f", str(folder)], capture_output=True, timeout=120)
    return target


def font_face_css(family: str, path: str | Path, *, weight: int = 400, style: str = "normal") -> str:
    """An @font-face rule that embeds the font file, for an HTML overlay page."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    fmt = "woff2" if str(path).endswith(".woff2") else "truetype"
    mime = "font/woff2" if fmt == "woff2" else "font/ttf"
    return (f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:{style};"
            f"src:url(data:{mime};base64,{data}) format('{fmt}');}}")


def load_font(font: str | Path | None, size: int):
    """A Pillow font: a file path, a family name to fetch, or None for Pillow's own default."""
    from PIL import ImageFont

    if font is not None:
        path = Path(font)
        if not path.exists():
            try:
                path = fetch_font(str(font))
            except Exception:  # noqa: BLE001 - offline or unknown family: fall back below
                path = None  # type: ignore[assignment]
        if path is not None:
            return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    """`text` broken into lines no wider than `max_width`. Words wrap; a run without
    spaces (Chinese, Japanese) wraps by character."""
    lines: list[str] = []
    for para in text.split("\n"):
        tokens = para.split(" ") if " " in para else list(para)
        joiner = " " if " " in para else ""
        line = ""
        for tok in tokens:
            trial = f"{line}{joiner}{tok}" if line else tok
            if draw.textlength(trial, font=font) <= max_width or not line:
                line = trial
            else:
                lines.append(line)
                line = tok
        lines.append(line)
    return lines


__all__ = [
    "LANGUAGE_FONTS", "cache_dir", "font_id", "fetch_font", "font_for_language", "install_browser_font",
    "font_face_css",
    "load_font", "wrap_text",
]
