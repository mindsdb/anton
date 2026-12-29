"""The `<name>.video.json` sidecar beside each MP4, and edits scoped to a time range.

The sidecar tells a preview where the scenes are, and tells a later turn
which scenes a change request covers:

    {"version": 1, "duration": 30.0, "fps": 30, "size": [1920, 1080], "aspect": "16:9",
     "scenes": [{"id": "s1", "start": 0.0, "end": 3.2, "label": "Title", "source": "generated"}, ...],
     "style": {...}, "languages": ["en"],
     "variants": [{"name": "16x9-en", "file": "promo-16x9-en.mp4", "aspect": "16:9", "language": "en"}],
     "poster": "promo.poster.jpg"}

`poster` (optional) is the still a player shows before the video plays, a
file beside it (`ffmpeg.poster_frame`).

A change request may carry a time anchor {"kind": "time", "start": 12.4,
"end": 15.0}, and from a host that read the sidecar the scenes it covers,
{..., "scenes": [{"id", "start", "end", "label"}]}; `scenes_for_anchor` maps
it to the scenes it covers, so only those are re-cut, re-captioned or re-scored.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from anton.core.video.ffmpeg import Cut, as_cut, poster_path

SIDECAR_VERSION = 1
SOURCES = ("filmed", "asset", "generated")


def sidecar_path(video: str | Path) -> Path:
    v = Path(video)
    return v.with_name(v.stem + ".video.json")


def _aspect(width: int, height: int) -> str:
    from math import gcd

    known = {(16, 9): "16:9", (9, 16): "9:16", (1, 1): "1:1", (4, 5): "4:5"}
    g = gcd(width, height) or 1
    return known.get((width // g, height // g), f"{width // g}:{height // g}")


def write_video_json(
    video: str | Path,
    *,
    scenes: Sequence[dict],
    fps: int,
    width: int,
    height: int,
    duration: float | None = None,
    style: dict | None = None,
    languages: Sequence[str] = ("en",),
    variants: Sequence[dict] = (),
    extra: dict | None = None,
    poster: str | Path | None = None,
) -> Path:
    """Write `<video stem>.video.json` beside `video` and return its path.

    `scenes` are timeline rows (from `render_edit_list`) or dicts with at
    least start/end/label; each needs a `source` of filmed, asset or
    generated (default filmed). `extra` adds keys of its own (e.g. a
    generated clip's "generation" record). Ids default to s1, s2, ... and should stay
    the same across re-renders so a preview's marks and comments keep their
    scene. `style` is `Style.to_dict()` or any small dict. `poster` is the
    poster frame's file (`ffmpeg.poster_frame`); left out, `<stem>.poster.jpg`
    is named when it is beside the video.
    """
    rows = []
    for i, sc in enumerate(scenes):
        source = sc.get("source", "filmed")
        if source not in SOURCES:
            raise ValueError(f"scene {i}: source must be one of {SOURCES}, not {source!r}")
        if sc.get("start") is None or sc.get("end") is None:
            raise ValueError(f"scene {i}: start and end are required")
        rows.append({
            "id": str(sc.get("id") or f"s{i + 1}"),
            "start": round(float(sc["start"]), 3),
            "end": round(float(sc["end"]), 3),
            "label": str(sc.get("label") or f"Scene {i + 1}"),
            "source": source,
        })
    # A transition overlaps two scenes; the mark between them goes mid-transition,
    # so scenes tile the video without overlapping.
    for prev, cur in zip(rows, rows[1:]):
        if cur["start"] < prev["end"]:
            mid = round((cur["start"] + prev["end"]) / 2, 3)
            prev["end"], cur["start"] = mid, mid
    total = duration if duration is not None else (rows[-1]["end"] if rows else 0.0)
    data = {
        "version": SIDECAR_VERSION,
        "duration": round(float(total), 3),
        "fps": fps,
        "size": [width, height],
        "aspect": _aspect(width, height),
        "scenes": rows,
        "style": style or {},
        "languages": list(languages),
        "variants": [
            {"name": v["name"], "file": Path(str(v["file"])).name, "aspect": v.get("aspect") or _aspect(width, height),
             "language": v.get("language") or (languages[0] if languages else "en")}
            for v in variants
        ],
    }
    if poster is None and poster_path(video).is_file():
        poster = poster_path(video)
    if poster is not None:
        data["poster"] = Path(str(poster)).name
    for key, value in (extra or {}).items():
        data.setdefault(key, value)
    path = sidecar_path(video)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_video_json(path_or_video: str | Path) -> dict:
    p = Path(path_or_video)
    if not p.name.endswith(".video.json"):
        p = sidecar_path(p)
    return json.loads(p.read_text(encoding="utf-8"))


def parse_time(value) -> float:
    """Seconds from 12.4, "12.4", "0:12", "1:02.5" or "00:01:02"."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if not 2 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(?:\.\d+)?", x) for x in parts):
        raise ValueError(f"not a time: {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def parse_anchor(anchor) -> tuple[float, float | None] | None:
    """(start, end) from a {"kind": "time", "start", "end"?} anchor or a line such as
    "At 0:12–0:15 (scene: Features)". None when there is no time anchor: the whole video."""
    if not anchor:
        return None
    if isinstance(anchor, dict):
        if anchor.get("kind") != "time" or anchor.get("start") is None:
            return None
        end = anchor.get("end")
        return parse_time(anchor["start"]), (parse_time(end) if end is not None else None)
    m = re.search(r"(\d+(?::\d+){0,2}(?:\.\d+)?)\s*(?:[-–—]|to)\s*(\d+(?::\d+){0,2}(?:\.\d+)?)", str(anchor))
    if m:
        return parse_time(m[1]), parse_time(m[2])
    m = re.search(r"\b(\d+:\d+(?:\.\d+)?)\b", str(anchor))
    return (parse_time(m[1]), None) if m else None


def _anchor_scenes(anchor) -> list[dict]:
    """The scenes a host put on the anchor ({"scenes": [{"id", "start", "end", "label"}]})."""
    if not isinstance(anchor, dict) or not isinstance(anchor.get("scenes"), list):
        return []
    return [s for s in anchor["scenes"] if isinstance(s, dict) and s.get("id") is not None]


def scenes_for_anchor(sidecar: dict | None, anchor) -> list[dict]:
    """The scenes a change request covers. A range takes every scene it overlaps; a single
    time takes the scene playing then; no anchor takes all scenes (a whole-video change).

    An anchor that carries its scenes (a host matched them against the
    sidecar) names them by id: those rows of `sidecar` are taken, or the
    anchor's own rows when the sidecar has none of them."""
    scenes = (sidecar or {}).get("scenes", [])
    named = _anchor_scenes(anchor)
    if named and parse_anchor(anchor) is not None:
        ids = [str(s["id"]) for s in named]
        rows = [s for s in scenes if str(s.get("id")) in ids]
        if rows:
            return rows
        if not scenes:
            return named
    span = parse_anchor(anchor)
    if span is None:
        return list(scenes)
    start, end = span
    if end is None or end <= start:
        hit = [s for s in scenes if s["start"] <= start < s["end"]]
        return hit or ([scenes[-1]] if scenes and start >= scenes[-1]["end"] else [])
    return [s for s in scenes if s["start"] < end and s["end"] > start]


def format_time(seconds: float) -> str:
    """``0:12``, ``12:05``, ``1:02:03``: whole seconds, as a player shows them."""
    total = int(max(0.0, float(seconds)))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def anchor_line(anchor) -> str:
    """One line naming what a time anchor covers, e.g. "At 0:12–0:15 (scene: Features)";
    "" when there is no time anchor."""
    span = parse_anchor(anchor)
    if span is None:
        return ""
    start, end = span
    when = format_time(start) + (f"–{format_time(end)}" if end is not None and end > start else "")
    labels = [str(s.get("label") or s["id"]) for s in _anchor_scenes(anchor)]
    if not labels:
        return f"At {when}"
    return f"At {when} ({'scene' if len(labels) == 1 else 'scenes'}: {', '.join(labels)})"


def replace_cut(cuts: Sequence, index: int, new, *, keep_duration: bool = True) -> list[Cut]:
    """The edit list with cut `index` replaced by `new` (a Cut, dict or tuple).

    With `keep_duration`, the new cut's `end` is set so it lasts as long on
    screen as the old one, so every later scene keeps its start time and the
    other scenes' captions and music cues stay in place. The old cut needs an
    `end` for that; otherwise pass `keep_duration=False` and re-time what follows.
    """
    cuts = [as_cut(c) for c in cuts]
    new = as_cut(new)
    if keep_duration:
        old = cuts[index]
        if old.end is None:
            raise ValueError("the replaced cut has no end; pass keep_duration=False")
        on_screen = (old.end - old.start) / old.speed
        new = replace(new, end=new.start + on_screen * new.speed,
                      transition=new.transition if new.transition is not None else old.transition,
                      label=new.label or old.label)
    cuts[index] = new
    return cuts


def _boundaries(scenes: Sequence[dict]) -> list[tuple[float, float]]:
    """Each scene's (start, end) with transition overlaps split at their middle."""
    spans = [[float(s["start"]), float(s["end"])] for s in scenes]
    for prev, cur in zip(spans, spans[1:]):
        if cur[0] < prev[1]:
            mid = (cur[0] + prev[1]) / 2
            prev[1] = cur[0] = mid
    return [(a, b) for a, b in spans]


def splice_clip(
    cuts: Sequence,
    scenes: Sequence[dict],
    clip: str | Path,
    *,
    start: float,
    end: float | None = None,
    clip_start: float = 0.0,
    clip_length: float | None = None,
    label: str = "Inserted clip",
) -> tuple[list[Cut], float]:
    """Put `clip` into the edit list at a time anchor; returns (new cuts, seconds later scenes move).

    `scenes` are the timeline rows of `cuts` (from `render_edit_list` or
    timeline.json), one per cut. With `end`, the clip REPLACES start..end: it
    is trimmed to that length and the cuts around it are split, so every
    other scene keeps its time (shift 0). Without `end`, the clip is
    INSERTED at `start` (the scene playing then is split around it) and
    everything after moves later by `clip_length` (required then). Joins
    next to the clip are plain cuts, so nothing else is re-timed.
    """
    cuts = [as_cut(c) for c in cuts]
    if len(scenes) != len(cuts):
        raise ValueError("pass one timeline row per cut")
    replace_range = end is not None
    if replace_range and end <= start:
        raise ValueError("end must be after start")
    length = (end - start) if replace_range else clip_length
    if not length or length <= 0:
        raise ValueError("pass clip_length to insert a clip without an end time")
    new_cut = Cut(clip, clip_start, clip_start + length, 1.0, label, "cut")
    cut_out = end if replace_range else start
    out: list[Cut] = []
    placed = False
    for c, (s0, s1) in zip(cuts, _boundaries(scenes)):
        src_end = c.end if c.end is not None else c.start + (s1 - s0) * c.speed

        def at(t: float, c=c, s0=s0) -> float:
            return c.start + (t - s0) * c.speed

        if not placed and s1 > start:
            if start > s0:
                out.append(replace(c, end=at(start)))
            out.append(new_cut)
            placed = True
            # What is left of this scene after the clip.
            if cut_out < s1:
                out.append(replace(c, start=at(max(cut_out, s0)), end=src_end, transition="cut"))
            continue
        if placed and replace_range and s1 <= cut_out:
            continue  # entirely covered by the clip
        if placed and replace_range and s0 < cut_out < s1:
            out.append(replace(c, start=at(cut_out), end=src_end, transition="cut"))
            continue
        out.append(c)
    if not placed:
        out.append(new_cut)
    return out, (0.0 if replace_range else float(length))


def shift_after(items: Sequence, t: float, by: float) -> list:
    """Captions, stickers or cue dicts with `start`/`end` moved by `by` seconds when they start at
    or after `t` (what an insert does to everything after it)."""
    moved = []
    for it in items:
        start = it["start"] if isinstance(it, dict) else it.start
        if start >= t:
            if isinstance(it, dict):
                it = {**it, "start": it["start"] + by, "end": it["end"] + by}
            else:
                it = replace(it, start=it.start + by, end=it.end + by)
        moved.append(it)
    return moved


__all__ = [
    "SIDECAR_VERSION", "SOURCES", "sidecar_path", "write_video_json", "read_video_json", "parse_time",
    "parse_anchor", "scenes_for_anchor", "replace_cut", "splice_clip", "shift_after",
]
