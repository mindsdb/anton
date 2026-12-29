"""Video helpers for the scratchpad: promotional videos from a website, with no video editor.

    from anton.core import video as vt
    vt.check_environment()                      # what this pad has, and what to install
    brief = vt.research_site(url, work)         # brand, copy, screenshots → brief.json
    style = vt.style_for("clean", brief)        # a preset, in the brand's colours and fonts
    with vt.open_site(url, width=w, height=h) as page:
        vt.film_clip(page, work / "hero.mp4", seconds=4, act=vt.scroll_act(0, 900, 3.5))
    vt.still_to_clip(generated_png, work / "title.mp4", duration=3, width=w, height=h)
    scenes = vt.render_edit_list(cuts, work / "base.mp4", width=w, height=h,
                                 transition=style.transition, transition_seconds=style.transition_seconds)
    vt.render_captions(captions, work / "overlay", duration=..., width=w, height=h, style=style)
    vt.score(scenes, style, captions=captions).write(work / "music.wav")
    vt.compose(work / "base.mp4", out_mp4, overlay_dir=work / "overlay", audio=work / "music.wav")
    vt.write_video_json(out_mp4, scenes=..., fps=30, width=w, height=h, style=style.to_dict())
    vt.review(out_mp4, work)                    # contact sheet + loudness; look before delivering

Heavy dependencies (Pillow, NumPy, Playwright) are imported inside the
functions that need them, so importing this package never fails. ffmpeg is
the one on PATH or the binary from the `imageio-ffmpeg` package.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

from anton.core.video.audio import BEDS, Synth, music_bed, note_freq, score
from anton.core.video.ffmpeg import (
    ASPECTS, FPS, PLATFORM_ASPECTS, TRANSITIONS, ClipWriter, Cut, FfmpegMissing, compose, compose_args,
    conform_clip, contact_sheet, edit_list_args, join_clips, ffmpeg_exe, frames_to_clip, loudness, poster_frame,
    poster_path, probe, render_edit_list, review, run_ffmpeg, size_for, timeline, web_encode_args,
)
from anton.core.video.fonts import fetch_font, font_face_css, font_for_language, install_browser_font, load_font
from anton.core.video.overlay import Caption, Sticker, render_captions, render_html_overlay, render_overlay_frames
from anton.core.video.sidecar import (
    anchor_line, format_time, parse_anchor, parse_time, read_video_json, replace_cut, scenes_for_anchor,
    shift_after, sidecar_path,
    splice_clip, write_video_json,
)
from anton.core.video.site import (
    BrowserMissing, ensure_chromium, film_clip, launch_chromium, open_site, research_site, scroll_act, sequence,
)
from anton.core.video.stills import (
    MOTIONS, ease, gradient, image_size_for, knock_out_background, parallax_clip, still_frames, still_to_clip,
    title_card,
)
from anton.core.video.styles import PRESETS, Style, preset, style_for

# Packages a pad may need to install for the whole pipeline (pass in `packages`).
PACKAGES = ("numpy", "pillow", "playwright", "imageio-ffmpeg")


def check_environment(*, launch_browser: bool = True, work_dir: str | Path | None = None) -> dict:
    """What this scratchpad has for making videos, and what to install. Prints a summary too.

    Checks ffmpeg (and whether it is the imageio-ffmpeg fallback), NumPy,
    Pillow, Playwright and a launchable Chromium (`launch_browser`), free
    disk where frames go, and memory. About 2,000 1080p overlay frames take
    a few hundred MB; filmed scenes stream straight to ffmpeg.
    """
    report: dict = {}
    missing: list[str] = []
    try:
        exe = ffmpeg_exe()
        report["ffmpeg"] = exe + ("" if shutil.which("ffmpeg") == exe else " (imageio-ffmpeg)")
    except FfmpegMissing:
        report["ffmpeg"] = None
        missing.append("imageio-ffmpeg")
    for mod, pkg in (("numpy", "numpy"), ("PIL", "pillow"), ("playwright", "playwright")):
        ok = importlib.util.find_spec(mod) is not None
        report[pkg] = ok
        if not ok:
            missing.append(pkg)
    report["chromium"] = None
    if launch_browser and report["playwright"]:
        try:
            from anton.core.video.site import sync_playwright

            with sync_playwright() as p:
                launch_chromium(p).close()
            report["chromium"] = True
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            report["chromium"] = False
            report["chromium_error"] = str(exc).splitlines()[0][:300]
    where = Path(work_dir) if work_dir else Path(tempfile.gettempdir())
    try:
        report["free_disk_gb"] = round(shutil.disk_usage(where).free / 1e9, 1)
    except OSError:
        report["free_disk_gb"] = None
    try:
        import psutil

        report["available_memory_gb"] = round(psutil.virtual_memory().available / 1e9, 1)
    except Exception:  # noqa: BLE001
        report["available_memory_gb"] = None
    report["cpus"] = os.cpu_count()
    report["install"] = missing
    steps = []
    if missing:
        steps.append(f"install with the scratchpad's packages: {missing}")
    if report["playwright"] and report["chromium"] is False:
        steps.append("run anton.core.video.ensure_chromium() once, then check again")
    if report["free_disk_gb"] is not None and report["free_disk_gb"] < 2:
        steps.append("less than 2 GB free: render at a draft size and delete frame folders as you go")
    report["next_steps"] = steps
    for key in ("ffmpeg", "numpy", "pillow", "playwright", "chromium", "free_disk_gb", "available_memory_gb"):
        print(f"{key:>20}: {report[key]}")
    for line in steps:
        print("  next:", line)
    return report


__all__ = [
    "PACKAGES", "check_environment",
    # ffmpeg
    "ASPECTS", "FPS", "PLATFORM_ASPECTS", "TRANSITIONS", "ClipWriter", "Cut", "FfmpegMissing", "compose",
    "compose_args", "conform_clip", "contact_sheet", "join_clips", "edit_list_args", "ffmpeg_exe", "frames_to_clip", "loudness", "poster_frame", "poster_path", "probe",
    "render_edit_list", "review", "run_ffmpeg", "size_for", "timeline", "web_encode_args",
    # stills
    "MOTIONS", "ease", "gradient", "image_size_for", "knock_out_background", "parallax_clip", "still_frames",
    "still_to_clip", "title_card",
    # overlay, fonts
    "Caption", "Sticker", "render_captions", "render_html_overlay", "render_overlay_frames", "fetch_font",
    "font_face_css", "font_for_language", "install_browser_font", "load_font",
    # audio
    "BEDS", "Synth", "music_bed", "note_freq", "score",
    # site
    "BrowserMissing", "ensure_chromium", "film_clip", "launch_chromium", "open_site", "research_site",
    "scroll_act", "sequence",
    # styles, sidecar
    "PRESETS", "Style", "preset", "style_for", "anchor_line", "format_time", "parse_anchor", "parse_time", "read_video_json", "replace_cut",
    "scenes_for_anchor", "shift_after", "sidecar_path", "splice_clip", "write_video_json",
]
