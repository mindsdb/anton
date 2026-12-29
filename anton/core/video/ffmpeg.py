"""ffmpeg from Python: find it, probe clips, cut an edit list, compose, review.

Everything here builds ffmpeg argument lists and runs them with `subprocess`;
nothing needs ffprobe, which some ffmpeg builds (imageio-ffmpeg's) leave out.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

FPS = 30
# Output sizes by aspect ratio, and the aspect a platform expects.
ASPECTS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}
PLATFORM_ASPECTS: dict[str, str] = {
    "youtube": "16:9", "website": "16:9", "x": "16:9", "linkedin": "1:1",
    "instagram": "4:5", "reels": "9:16", "tiktok": "9:16", "shorts": "9:16", "stories": "9:16",
}
# Transitions `xfade` draws between two cuts; "cut" is a plain join.
TRANSITIONS = frozenset({
    "cut", "fade", "fadeblack", "fadewhite", "dissolve", "slideleft", "slideright", "slideup",
    "slidedown", "wipeleft", "wiperight", "smoothleft", "smoothright", "circleopen", "zoomin",
})


class FfmpegMissing(RuntimeError):
    """No ffmpeg on PATH and no imageio-ffmpeg to fall back on."""


def size_for(aspect: str, *, scale: float = 1.0) -> tuple[int, int]:
    """(width, height) for an aspect such as "9:16", or a platform such as "tiktok".
    `scale` 0.5 gives a quick draft size; both sides stay even, as H.264 needs."""
    key = PLATFORM_ASPECTS.get(aspect.lower(), aspect)
    if key not in ASPECTS:
        raise ValueError(f"unknown aspect {aspect!r}; use one of {sorted(ASPECTS)} or {sorted(PLATFORM_ASPECTS)}")
    w, h = ASPECTS[key]
    return (int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2)


def ffmpeg_exe() -> str:
    """The ffmpeg to run: the one on PATH, else the binary imageio-ffmpeg ships."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        pass
    raise FfmpegMissing(
        "ffmpeg is not installed here. Install the `imageio-ffmpeg` package (pass it in the "
        "scratchpad's `packages`): it ships its own ffmpeg, which these helpers find by themselves."
    )


def run_ffmpeg(args: Sequence[str], *, timeout: float | None = None, input: bytes | None = None) -> str:
    """Run ffmpeg with `args` (overwriting outputs); returns stderr. Raises with its last lines on failure."""
    argv = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *map(str, args)]
    if input is not None:
        argv.remove("-nostdin")
    proc = subprocess.run(argv, input=input, capture_output=True, timeout=timeout)
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = "\n".join(err.strip().splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}):\n{tail}")
    return err


@dataclass(frozen=True)
class Probe:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool


def probe(path: str | Path) -> Probe:
    """Duration, size, frame rate and whether there is audio, read from `ffmpeg -i`."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True,
    )
    err = proc.stderr.decode("utf-8", "replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if not m:
        raise RuntimeError(f"could not read {path}: {err.strip().splitlines()[-1] if err.strip() else 'no output'}")
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    v = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", err)
    f = re.search(r"Video:.*?(\d+(?:\.\d+)?) (?:fps|tbr)", err)
    return Probe(
        duration=duration,
        width=int(v[1]) if v else 0,
        height=int(v[2]) if v else 0,
        fps=float(f[1]) if f else 0.0,
        has_audio="Audio:" in err,
    )


# ── Edit list ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Cut:
    """One entry of an edit list: `clip` from `start` to `end` seconds (None: its end),
    played at `speed` (2.0 is twice as fast). `transition` joins it to the cut before."""

    clip: str | Path
    start: float = 0.0
    end: float | None = None
    speed: float = 1.0
    label: str = ""
    transition: str | None = None  # None: the edit list's default

    def source_length(self, clip_duration: float | None = None) -> float | None:
        end = self.end if self.end is not None else clip_duration
        return None if end is None else max(0.0, end - self.start)


def as_cut(entry) -> Cut:
    """A Cut from a Cut, a dict of its fields, or a (clip, start, end[, speed]) tuple."""
    if isinstance(entry, Cut):
        return entry
    if isinstance(entry, dict):
        return Cut(**entry)
    if isinstance(entry, (tuple, list)):
        return Cut(*entry)
    raise TypeError(f"not an edit-list entry: {entry!r}")


def _scale_filter(width: int, height: int, fit: str, background: str) -> str:
    if fit == "cover":
        return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    if fit == "contain":
        return (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={background}")
    if fit == "stretch":
        return f"scale={width}:{height}"
    raise ValueError("fit must be 'cover', 'contain' or 'stretch'")


def _frames(seconds: float, fps: int) -> int:
    return max(1, int(round(seconds * fps)))


@dataclass
class _Plan:
    lengths: list[float | None]  # output seconds per cut, frame-exact, None when unknown
    starts: list[float | None] = field(default_factory=list)
    transitions: list[tuple[str, float]] = field(default_factory=list)  # into cut k (k >= 1)
    total: float | None = None


def _plan(cuts: list[Cut], fps: int, durations: Sequence[float | None] | None,
          transition: str, transition_seconds: float) -> _Plan:
    lengths: list[float | None] = []
    for i, c in enumerate(cuts):
        src = c.source_length(durations[i] if durations else None)
        lengths.append(None if src is None else _frames(src / c.speed, fps) / fps)
    plan = _Plan(lengths=lengths)
    t: float | None = 0.0
    for k, length in enumerate(lengths):
        if k == 0:
            plan.starts.append(0.0)
            t = length
            continue
        name = cuts[k].transition or transition
        if name not in TRANSITIONS:
            raise ValueError(f"unknown transition {name!r}; use one of {sorted(TRANSITIONS)}")
        d = 0.0
        if name != "cut" and t is not None and length is not None:
            # At most a third of either side, on whole frames.
            d = math.floor(min(transition_seconds, lengths[k - 1] / 3, length / 3) * fps + 1e-6) / fps
        if name != "cut" and d <= 0:
            name = "cut"
        plan.transitions.append((name, d))
        start = None if t is None else round(t - d, 6)
        plan.starts.append(start)
        t = None if (start is None or length is None) else start + length
    plan.total = t
    return plan


def edit_list_args(
    cuts: Iterable,
    out: str | Path,
    *,
    width: int,
    height: int,
    fps: int = FPS,
    fit: str = "cover",
    background: str = "black",
    transition: str = "cut",
    transition_seconds: float = 0.5,
    durations: Sequence[float | None] | None = None,
    crf: int = 18,
    preset: str = "medium",
) -> list[str]:
    """The ffmpeg arguments that trim, re-time, scale and join `cuts` into one silent H.264 clip.

    Each cut becomes `trim → setpts (speed) → scale/crop → fps`, cut to a whole
    number of frames when its length is known. Joins are `concat` for "cut"
    and `xfade` otherwise; an `xfade` needs the length of the cut before it,
    so pass `durations` (each clip's length, as `probe` reads it) for cuts
    whose `end` is None. `render_edit_list` does that for you.
    """
    cuts = [as_cut(c) for c in cuts]
    if not cuts:
        raise ValueError("the edit list is empty")
    plan = _plan(cuts, fps, durations, transition, transition_seconds)
    args: list[str] = []
    chains: list[str] = []
    for i, c in enumerate(cuts):
        if c.speed <= 0:
            raise ValueError(f"cut {i}: speed must be positive")
        args += ["-i", str(c.clip)]
        trim = f"trim=start={c.start:g}" + (f":end={c.end:g}" if c.end is not None else "")
        steps = [trim, "setpts=PTS-STARTPTS" if c.speed == 1 else f"setpts=(PTS-STARTPTS)/{c.speed:g}",
                 _scale_filter(width, height, fit, background), f"fps={fps}", "setsar=1", "format=yuv420p"]
        if plan.lengths[i] is not None:
            steps += [f"trim=end_frame={_frames(plan.lengths[i], fps)}", "setpts=PTS-STARTPTS"]
        steps.append("settb=AVTB")
        chains.append(f"[{i}:v]{','.join(steps)}[v{i}]")
    current = "v0"
    for k in range(1, len(cuts)):
        name, d = plan.transitions[k - 1]
        joined = f"j{k}"
        if name == "cut":
            chains.append(f"[{current}][v{k}]concat=n=2:v=1:a=0[{joined}]")
        else:
            chains.append(
                f"[{current}][v{k}]xfade=transition={name}:duration={d:g}:offset={plan.starts[k]:g}[{joined}]"
            )
        current = joined
    return [
        *args,
        "-filter_complex", ";".join(chains),
        "-map", f"[{current}]", "-an",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(fps),
        str(out),
    ]


def timeline(cuts: Iterable, *, fps: int = FPS, durations: Sequence[float | None] | None = None,
             transition: str = "cut", transition_seconds: float = 0.5) -> list[dict]:
    """When each cut starts and ends in the output, in seconds (what timeline.json holds)."""
    cuts = [as_cut(c) for c in cuts]
    plan = _plan(cuts, fps, durations, transition, transition_seconds)
    rows = []
    for i, c in enumerate(cuts):
        start, length = plan.starts[i], plan.lengths[i]
        rows.append({
            "index": i,
            "label": c.label or Path(str(c.clip)).stem,
            "clip": str(c.clip),
            "start": start,
            "end": None if start is None or length is None else round(start + length, 6),
            "duration": length,
            "transition_in": plan.transitions[i - 1][0] if i else None,
        })
    return rows


def render_edit_list(
    cuts: Iterable,
    out: str | Path,
    *,
    width: int,
    height: int,
    fps: int = FPS,
    fit: str = "cover",
    background: str = "black",
    transition: str = "cut",
    transition_seconds: float = 0.5,
    timeline_path: str | Path | None = None,
    timeout: float | None = None,
) -> list[dict]:
    """Cut the edit list into `out` (silent H.264) and write timeline.json beside it.
    Returns the timeline. Clips without an `end` are probed for their length."""
    cuts = [as_cut(c) for c in cuts]
    durations = [probe(c.clip).duration if c.end is None else None for c in cuts]
    common = dict(fps=fps, durations=durations, transition=transition, transition_seconds=transition_seconds)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(edit_list_args(cuts, out, width=width, height=height, fit=fit, background=background, **common),
               timeout=timeout)
    rows = timeline(cuts, **common)
    target = Path(timeline_path) if timeline_path else out.parent / "timeline.json"
    target.write_text(json.dumps({"fps": fps, "width": width, "height": height,
                                  "duration": rows[-1]["end"], "scenes": rows}, indent=2), encoding="utf-8")
    return rows


def frames_to_clip(frames_dir: str | Path, out: str | Path, *, fps: int = FPS,
                   pattern: str = "frame_%05d.png", crf: int = 18) -> Path:
    """An H.264 clip from a numbered PNG sequence."""
    out = Path(out)
    run_ffmpeg(["-framerate", str(fps), "-i", str(Path(frames_dir) / pattern),
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(fps), str(out)])
    return out


class ClipWriter:
    """Streams RGB frames (Pillow images or raw bytes) or encoded PNG/JPEG frames to ffmpeg,
    so no frame touches the disk. Use as a context manager; `write()` each frame."""

    def __init__(self, out: str | Path, *, width: int, height: int, fps: int = FPS,
                 encoded: bool = False, crf: int = 18):
        self.out, self.width, self.height, self.frames = Path(out), width, height, 0
        source = (["-f", "image2pipe", "-framerate", str(fps), "-i", "-"] if encoded else
                  ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-"])
        scale = [f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"]
        self._argv = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *source,
                      "-vf", scale[0], "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                      "-r", str(fps), str(self.out)]
        self._proc = None  # the ffmpeg process, while the writer is open

    def __enter__(self) -> "ClipWriter":
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(self._argv, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write(self, frame) -> None:
        data = frame if isinstance(frame, (bytes, bytearray)) else frame.convert("RGB").tobytes()
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(data)
        self.frames += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.close()
        err = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
        code = self._proc.wait()
        if code != 0 and exc_type is None:
            raise RuntimeError(f"ffmpeg failed (exit {code}): {err.strip()[-1500:]}")


def conform_clip(src: str | Path, out: str | Path, *, fps: int = 24, width: int, height: int,
                 fit: str = "cover", crf: int = 18, timeout: float | None = None) -> Path:
    """Re-encode a clip at `fps` and `width`×`height` (cropped to fill, or padded with "contain"),
    keeping its audio as 48 kHz stereo AAC. Use it to bring a generated 24 fps clip to the
    edit's fps, or a reference / previous clip to what a video model accepts."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(src), "-vf", f"{_scale_filter(width, height, fit, 'black')},fps={fps},setsar=1",
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(fps),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out)],
               timeout=timeout)
    return out


def join_clips_args(clips: Sequence[str | Path], out: str | Path, *, width: int, height: int, fps: int,
                    durations: Sequence[float], audio: Sequence[bool]) -> list[str]:
    """The ffmpeg arguments that join clips end to end with their audio, silence standing in
    for a clip that has none."""
    args: list[str] = []
    for c in clips:
        args += ["-i", str(c)]
    extra = len(clips)
    chains, pairs = [], []
    for i, (d, has_audio) in enumerate(zip(durations, audio)):
        chains.append(f"[{i}:v]{_scale_filter(width, height, 'cover', 'black')},fps={fps},setsar=1,format=yuv420p[v{i}]")
        if has_audio:
            chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}]")
        else:
            args += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            chains.append(f"[{extra}:a]anull[a{i}]")
            extra += 1
        pairs.append(f"[v{i}][a{i}]")
    chains.append("".join(pairs) + f"concat=n={len(clips)}:v=1:a=1[v][a]")
    return [*args, "-filter_complex", ";".join(chains), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps),
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]


def join_clips(clips: Sequence[str | Path], out: str | Path, *, fps: int | None = None,
               width: int | None = None, height: int | None = None, timeout: float | None = None) -> Path:
    """Join clips end to end, audio included (e.g. a generated clip and its continuation,
    which a video model returns as only the new part). Size and fps default to the first clip's."""
    if not clips:
        raise ValueError("no clips to join")
    infos = [probe(c) for c in clips]
    w, h = width or infos[0].width, height or infos[0].height
    rate = fps or int(round(infos[0].fps or FPS))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(join_clips_args(clips, out, width=w, height=h, fps=rate, durations=[i.duration for i in infos],
                               audio=[i.has_audio for i in infos]), timeout=timeout)
    return out


# ── Compose ─────────────────────────────────────────────────────────────────


def compose_args(base: str | Path, out: str | Path, *, overlay_dir: str | Path | None = None,
                 overlay_pattern: str = "frame_%05d.png", audio: str | Path | None = None,
                 fps: int = FPS, crf: int = 20, preset: str = "medium", audio_bitrate: str = "192k") -> list[str]:
    """The ffmpeg arguments that lay a transparent PNG sequence over `base`, add `audio`
    (padded with silence, cut at the video's end) and encode H.264 + AAC with +faststart."""
    args = ["-i", str(base)]
    vmap = "0:v"
    filters: list[str] = []
    index = 1
    if overlay_dir is not None:
        args += ["-framerate", str(fps), "-i", str(Path(overlay_dir) / overlay_pattern)]
        filters.append(f"[0:v][{index}:v]overlay=0:0:format=auto:eof_action=pass,format=yuv420p[v]")
        vmap = "[v]"
        index += 1
    amap = None
    if audio is not None:
        args += ["-i", str(audio)]
        filters.append(f"[{index}:a]apad[a]")
        amap = "[a]"
    if filters:
        args += ["-filter_complex", ";".join(filters)]
    args += ["-map", vmap]
    if amap:
        args += ["-map", amap, "-c:a", "aac", "-b:a", audio_bitrate, "-shortest"]
    else:
        args += ["-an"]
    args += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-r", str(fps), "-movflags", "+faststart", str(out)]
    return args


def web_encode_args(master: str | Path, out: str | Path, *, max_side: int = 1280, crf: int = 27) -> list[str]:
    """A smaller copy for the web: longest side at most `max_side`, lighter bitrate."""
    scale = (f"scale='if(gte(iw,ih),min({max_side},iw),-2)':'if(gte(iw,ih),-2,min({max_side},ih))'")
    return ["-i", str(master), "-vf", scale, "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]


def poster_path(video: str | Path) -> Path:
    """`promo.mp4` -> `promo.poster.jpg`, beside it."""
    v = Path(video)
    return v.with_name(v.stem + ".poster.jpg")


def poster_frame(video: str | Path, out: str | Path | None = None, *, at: float | None = None,
                 max_side: int = 1280, timeout: float | None = None) -> Path:
    """Write one JPEG frame of `video` as its poster (the still a player shows
    before it plays) and return its path: `<stem>.poster.jpg` beside it unless
    `out` says otherwise. `at` (seconds) picks the frame; by default a third of
    the way in, past a fade-in from black. The sidecar names it (`poster`)."""
    out = poster_path(video) if out is None else Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = probe(video).duration
    if at is None:
        at = duration / 3 if duration > 0 else 0.0
    if duration > 0:
        at = min(at, max(0.0, duration - 0.1))  # a seek past the last frame gives none
    # JPEG wants full-range YUV.
    vf = (f"scale='if(gt(iw,ih),min(iw,{max_side}),-2)':'if(gt(iw,ih),-2,min(ih,{max_side}))',"
          "format=yuvj420p")
    args = ["-frames:v", "1", "-vf", vf, "-q:v", "3", "-update", "1", str(out)]
    out.unlink(missing_ok=True)
    try:
        run_ffmpeg(["-ss", f"{max(0.0, at):.3f}", "-i", str(video), *args], timeout=timeout)
    except RuntimeError:
        if out.exists():
            raise
    if not out.exists():
        run_ffmpeg(["-i", str(video), *args], timeout=timeout)  # the first frame
    return out


def compose(base: str | Path, out: str | Path, *, overlay_dir: str | Path | None = None,
            overlay_pattern: str = "frame_%05d.png", audio: str | Path | None = None, fps: int = FPS,
            crf: int = 20, web_copy: bool = True, poster: bool = True,
            timeout: float | None = None) -> dict[str, Path]:
    """Overlay + soundtrack + encode. Returns {"master": path}, {"web": path} when
    `web_copy`, and {"poster": path} (`<stem>.poster.jpg`, see `poster_frame`) when `poster`."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(compose_args(base, out, overlay_dir=overlay_dir, overlay_pattern=overlay_pattern,
                            audio=audio, fps=fps, crf=crf), timeout=timeout)
    result = {"master": out}
    if web_copy:
        web = out.with_name(out.stem + "-web.mp4")
        run_ffmpeg(web_encode_args(out, web), timeout=timeout)
        result["web"] = web
    if poster:
        result["poster"] = poster_frame(out, timeout=timeout)
    return result


# ── Review ──────────────────────────────────────────────────────────────────


def _label_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has one fixed-size default font
        return ImageFont.load_default()


def contact_sheet(
    video: str | Path,
    out: str | Path,
    *,
    every: float | None = 1.0,
    count: int | None = None,
    start: float = 0.0,
    end: float | None = None,
    cols: int = 6,
    thumb_width: int = 320,
    per_sheet: int = 48,
) -> list[Path]:
    """Thumbnail grids of `video`, each frame labelled with its time.

    One frame every `every` seconds (to pick cut points in source footage), or
    `count` frames spread evenly (to review a finished cut). More than
    `per_sheet` frames go on further sheets: out-1.png, out-2.png, ...
    Look at the result with `read_image`.
    """
    from PIL import Image, ImageDraw

    info = probe(video)
    end = info.duration if end is None else min(end, info.duration)
    span = max(0.0, end - start)
    if count:
        times = [start + span * (i + 0.5) / count for i in range(count)]
    else:
        step = every or 1.0
        times = [start + i * step for i in range(max(1, math.ceil(span / step - 1e-9)))]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    thumbs: list[tuple[float, Image.Image]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(times):
            frame = Path(tmp) / f"{i:05d}.png"
            run_ffmpeg(["-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                        "-vf", f"scale={thumb_width}:-2", str(frame)])
            if frame.exists():
                with Image.open(frame) as im:
                    thumbs.append((t, im.convert("RGB")))
    if not thumbs:
        raise RuntimeError(f"no frames could be read from {video}")
    font = _label_font(14)
    tw, th = thumbs[0][1].size
    label_h = 20
    sheets: list[Path] = []
    for s in range(0, len(thumbs), per_sheet):
        chunk = thumbs[s:s + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * tw, rows * (th + label_h)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for j, (t, im) in enumerate(chunk):
            x, y = (j % cols) * tw, (j // cols) * (th + label_h)
            sheet.paste(im, (x, y + label_h))
            draw.text((x + 4, y + 3), f"{t:6.2f}s", fill=(230, 230, 230), font=font)
        path = out if len(thumbs) <= per_sheet else out.with_name(f"{out.stem}-{s // per_sheet + 1}{out.suffix}")
        sheet.save(path)
        sheets.append(path)
    return sheets


def loudness(path: str | Path) -> dict:
    """Integrated loudness (LUFS), loudness range, true peak and max/mean volume of a file's audio,
    with plain notes on anything off. Measures only: it cannot tell whether it sounds good."""
    err = run_ffmpeg(["-i", str(path), "-vn", "-af", "ebur128=peak=true,volumedetect", "-f", "null", "-"])

    def grab(pattern: str) -> float | None:
        found = re.findall(pattern, err)
        return float(found[-1]) if found else None

    result = {
        "integrated_lufs": grab(r"I:\s+(-?[\d.]+|-inf) LUFS"),
        "range_lu": grab(r"LRA:\s+(-?[\d.]+) LU"),
        "true_peak_dbfs": grab(r"Peak:\s+(-?[\d.]+|-inf) dBFS"),
        "max_volume_db": grab(r"max_volume:\s+(-?[\d.]+|-inf) dB"),
        "mean_volume_db": grab(r"mean_volume:\s+(-?[\d.]+|-inf) dB"),
    }
    notes = []
    lufs, peak, mx = result["integrated_lufs"], result["true_peak_dbfs"], result["max_volume_db"]
    if mx is not None and mx < -50:
        notes.append("the audio is silent or nearly so")
    elif lufs is not None:
        if lufs > -10:
            notes.append(f"loud ({lufs:.1f} LUFS); web video usually sits near -14 LUFS")
        elif lufs < -20:
            notes.append(f"quiet ({lufs:.1f} LUFS); web video usually sits near -14 LUFS")
    if peak is not None and peak > -0.5:
        notes.append(f"true peak {peak:.1f} dBFS may clip on some players")
    result["notes"] = notes
    return result


def review(video: str | Path, out_dir: str | Path, *, frames: int = 12) -> dict:
    """What to look at before delivering: probe, a contact sheet of `frames` frames spread over
    the whole video, and the audio measurements. Read the sheet with `read_image`."""
    out_dir = Path(out_dir)
    info = probe(video)
    sheet = contact_sheet(video, out_dir / f"{Path(video).stem}-review.png", count=frames, cols=min(6, frames))
    result: dict = {"probe": info.__dict__, "sheets": [str(p) for p in sheet]}
    result["loudness"] = loudness(video) if info.has_audio else {"notes": ["no audio track"]}
    return result


__all__ = [
    "FPS", "ASPECTS", "PLATFORM_ASPECTS", "TRANSITIONS", "FfmpegMissing", "size_for", "ffmpeg_exe",
    "run_ffmpeg", "Probe", "probe", "Cut", "as_cut", "edit_list_args", "timeline", "render_edit_list",
    "frames_to_clip", "ClipWriter", "conform_clip", "join_clips_args", "join_clips", "compose_args", "web_encode_args",
    "poster_path", "poster_frame", "compose", "contact_sheet",
    "loudness", "review",
]
