"""Style presets: what a video looks, moves and sounds like.

A style is data. The caption renderer, the edit list's transitions, the
pacing and the soundtrack all read it, so one video can be re-made in another
look by swapping the style and re-rendering. Colours and fonts come from the
site's brand (the brief) unless the person asks for something else.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Style:
    name: str
    # Type
    font: str = "Inter"                 # a family `fetch_font` can get, or a font file path
    title_weight: int = 700
    body_weight: int = 500
    uppercase: bool = False
    # Colours (the brand's, when known)
    background: str = "#0b0f19"
    text: str = "#ffffff"
    accent: str = "#3b82f6"
    caption_box: str | None = "#000000b0"  # RGBA hex behind captions, None for none
    # Captions
    caption_layout: str = "lower_third"  # lower_third | center | big_center | top | bottom
    caption_anim: str = "fade_up"        # fade | fade_up | slide | pop | typewriter | none
    caption_seconds_in: float = 0.35
    caption_seconds_out: float = 0.25
    # Editing
    transition: str = "fade"             # see ffmpeg.TRANSITIONS
    transition_seconds: float = 0.4
    shot_seconds: float = 3.0            # typical length of one shot
    still_motion: str = "zoom_in"        # default motion for stills (stills.MOTIONS)
    letterbox: float = 0.0               # bar height as a fraction of the frame (cinematic bars)
    # Sound
    music: str = "pad"                   # see audio.BEDS
    bpm: int = 100
    music_level: float = 0.7             # bed level under the effects, 0..1
    effects: tuple[str, ...] = ("whoosh", "impact")  # cues `audio.score` adds
    typing_blips: bool = False
    image_prompt: str = ""               # the style line every generate_image() prompt reuses
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, Style] = {
    "clean": Style(
        name="clean", font="Inter", caption_layout="lower_third", caption_anim="fade_up",
        transition="fade", transition_seconds=0.4, shot_seconds=3.2, music="pad", bpm=96,
        effects=("whoosh",),
        image_prompt="clean modern product illustration, soft lighting, generous negative space, brand colours",
        notes="Corporate, calm and clear. Good for B2B, LinkedIn and websites.",
    ),
    "bold": Style(
        name="bold", font="Montserrat", title_weight=800, body_weight=700, uppercase=True,
        caption_box=None, caption_layout="big_center", caption_anim="pop", transition="cut",
        shot_seconds=1.6, still_motion="zoom_in", music="beat", bpm=122, effects=("whoosh", "impact", "riser"),
        image_prompt="bold high-contrast graphic style, saturated brand colours, punchy composition",
        notes="Fast and loud. Good for TikTok, Reels and Shorts ads.",
    ),
    "cinematic": Style(
        name="cinematic", font="Playfair Display", title_weight=700, body_weight=400,
        caption_box=None, caption_layout="center", caption_anim="fade", caption_seconds_in=0.8,
        caption_seconds_out=0.6, transition="fade", transition_seconds=0.9, shot_seconds=4.5,
        still_motion="zoom_out", letterbox=0.1, music="cinematic", bpm=72, effects=("riser", "impact"),
        image_prompt="cinematic still, dramatic lighting, shallow depth of field, film grain",
        notes="Slow, dramatic, letterboxed. Good for launches and brand films.",
    ),
    "retro": Style(
        name="retro", font="Press Start 2P", title_weight=400, body_weight=400, uppercase=True,
        caption_layout="bottom", caption_anim="typewriter", transition="cut", shot_seconds=2.4,
        still_motion="none", music="chiptune", bpm=140, effects=("laser", "fanfare", "slide_whistle"),
        typing_blips=True, image_prompt="16-bit pixel art, limited palette, crisp pixels, no anti-aliasing",
        notes="Pixel type and chiptune. Good for games and playful products.",
    ),
    "minimal": Style(
        name="minimal", font="Inter", title_weight=600, body_weight=400, caption_box=None,
        caption_layout="center", caption_anim="fade", caption_seconds_in=0.5, transition="fade",
        transition_seconds=0.6, shot_seconds=3.5, still_motion="zoom_in", music="soft", bpm=84,
        effects=(), image_prompt="minimal, airy, monochrome with one accent colour, studio light",
        notes="Quiet, lots of space, few words. Good for premium products.",
    ),
}


def preset(name: str) -> Style:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown style {name!r}; presets: {sorted(PRESETS)}") from None


def _readable_on(color: str) -> str:
    c = color.lstrip("#")[:6]
    try:
        r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return "#ffffff"
    return "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) > 160 else "#ffffff"


def _fetchable(families, weight: int) -> str | None:
    """The first brand family Fontsource serves (most Google Fonts do; system fonts don't)."""
    from anton.core.video.fonts import fetch_font

    for family in families[:4]:
        try:
            fetch_font(family, weight=weight)
            return family
        except Exception:  # noqa: BLE001 - not on Fontsource, or offline
            try:
                fetch_font(family)
                return family
            except Exception:  # noqa: BLE001
                continue
    return None


def style_for(name: str = "clean", brief: dict | None = None, **overrides) -> Style:
    """A preset, coloured and typed from the brief's brand, then `overrides` on top.

    The first brand font Fontsource has (most Google Fonts) replaces the
    preset's font, which stays when none can be fetched (system fonts such as
    Georgia, or offline). Pass `font=`/`accent=` etc. to override.
    """
    style = preset(name)
    brand = (brief or {}).get("brand") or {}
    changes: dict = {}
    colors = brand.get("colors") or {}
    if colors.get("background"):
        changes["background"] = colors["background"]
        changes["text"] = colors.get("text") or _readable_on(colors["background"])
    if colors.get("accent"):
        changes["accent"] = colors["accent"]
    if style.name != "retro" and not overrides.get("font"):
        font = _fetchable(brand.get("fonts") or [], style.title_weight)
        if font:
            changes["font"] = font
    style = replace(style, **changes)
    return replace(style, **overrides) if overrides else style


__all__ = ["Style", "PRESETS", "preset", "style_for"]
