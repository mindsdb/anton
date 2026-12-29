"""The scratchpad's video helpers (`anton.core.video`, ENG-6072).

Pure parts (edit-list arguments, timelines, sidecar, splicing, styles, brand
colours) run everywhere. Pillow and NumPy parts skip without those packages,
and the parts that run ffmpeg skip without one (PATH or imageio-ffmpeg). The
sandbox-packages CI job installs all three, so nothing skips there.
"""

from __future__ import annotations

import json
import os
import wave
from pathlib import Path

import pytest

from anton.core import video as vt
from anton.core.video import ffmpeg as vff
from anton.core.video import fonts as vfonts
from anton.core.video.site import brand_colors


def _has_ffmpeg() -> bool:
    try:
        vff.ffmpeg_exe()
        return True
    except vff.FfmpegMissing:
        return False


_REQUIRED = bool(os.environ.get("ANTON_REQUIRE_SANDBOX_PACKAGES"))
needs_ffmpeg = pytest.mark.skipif(not _has_ffmpeg() and not _REQUIRED, reason="no ffmpeg here")


def _need(module: str):
    if _REQUIRED:
        return __import__(module)
    return pytest.importorskip(module)


@pytest.fixture(autouse=True)
def _offline_fonts(monkeypatch):
    """No network: font fetches fail, so renderers fall back to Pillow's own font."""

    def refuse(*args, **kwargs):
        raise RuntimeError("offline in tests")

    monkeypatch.setattr(vfonts, "fetch_font", refuse)
    monkeypatch.setattr(vfonts, "font_for_language", refuse)


# ── Edit list → ffmpeg ──────────────────────────────────────────────


def test_edit_list_builds_the_expected_ffmpeg_arguments():
    cuts = [vt.Cut("a.mp4", 1.0, 3.0), vt.Cut("b.webm", 0.5, 4.5, speed=2.0)]
    args = vt.edit_list_args(cuts, "out.mp4", width=1280, height=720, fps=30)
    assert args[:4] == ["-i", "a.mp4", "-i", "b.webm"]
    graph = args[args.index("-filter_complex") + 1].split(";")
    assert graph[0] == (
        "[0:v]trim=start=1:end=3,setpts=PTS-STARTPTS,"
        "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=30,setsar=1,format=yuv420p,"
        "trim=end_frame=60,setpts=PTS-STARTPTS,settb=AVTB[v0]"
    )
    # 4 s of source at 2x is 2 s on screen: 60 frames.
    assert graph[1].startswith("[1:v]trim=start=0.5:end=4.5,setpts=(PTS-STARTPTS)/2,")
    assert "trim=end_frame=60," in graph[1]
    assert graph[2] == "[v0][v1]concat=n=2:v=1:a=0[j1]"
    assert args[args.index("-map") + 1] == "[j1]"
    assert args[-1] == "out.mp4" and "-an" in args and args[args.index("-r") + 1] == "30"


def test_crossfades_overlap_and_the_timeline_says_so():
    cuts = [vt.Cut("a.mp4", 0, 3, label="Title"), vt.Cut("b.mp4", 0, 2), vt.Cut("c.mp4", 0, 2, transition="cut")]
    args = vt.edit_list_args(cuts, "o.mp4", width=640, height=360, transition="fade", transition_seconds=0.5)
    graph = args[args.index("-filter_complex") + 1]
    assert "[v0][v1]xfade=transition=fade:duration=0.5:offset=2.5[j1]" in graph
    assert "[j1][v2]concat=n=2:v=1:a=0[j2]" in graph
    rows = vt.timeline(cuts, transition="fade", transition_seconds=0.5)
    assert [(r["start"], r["end"]) for r in rows] == [(0.0, 3.0), (2.5, 4.5), (4.5, 6.5)]
    assert rows[0]["label"] == "Title" and rows[1]["transition_in"] == "fade"


def test_a_cut_without_an_end_needs_its_duration_for_a_crossfade():
    cuts = [vt.Cut("a.mp4"), vt.Cut("b.mp4", 0, 2)]
    rows = vt.timeline(cuts, transition="fade", durations=[4.0, None])
    assert rows[0]["end"] == 4.0 and rows[1]["start"] == 3.5
    with pytest.raises(ValueError):
        vt.edit_list_args([vt.Cut("a.mp4", 0, 1), vt.Cut("b.mp4", 0, 1)], "o.mp4", width=2, height=2,
                          transition="spin")


def test_compose_arguments_overlay_pad_the_audio_and_faststart():
    args = vt.compose_args("base.mp4", "out.mp4", overlay_dir="ov", audio="m.wav", fps=30)
    graph = args[args.index("-filter_complex") + 1]
    assert "overlay=0:0:format=auto:eof_action=pass" in graph and "[2:a]apad[a]" in graph
    assert "+faststart" in args and "-shortest" in args and args[-1] == "out.mp4"
    assert str(Path("ov") / "frame_%05d.png") in args


def test_sizes_by_aspect_and_platform():
    assert vt.size_for("16:9") == (1920, 1080)
    assert vt.size_for("tiktok") == (1080, 1920)
    assert vt.size_for("9:16", scale=0.5) == (540, 960)
    assert vt.image_size_for("9:16") == "1024x1536"
    with pytest.raises(ValueError):
        vt.size_for("2:1")


# ── Sidecar, anchors, splicing ──────────────────────────────────────


def _rows():
    return [{"start": 0.0, "end": 4.0, "label": "Title"}, {"start": 4.0, "end": 10.0, "label": "Features"},
            {"start": 10.0, "end": 14.0, "label": "End"}]


def test_the_sidecar_holds_the_contract(tmp_path):
    mp4 = tmp_path / "acme-16x9-en.mp4"
    rows = [{"start": 0.0, "end": 3.0, "label": "Title", "source": "generated"},
            {"start": 2.5, "end": 6.0, "label": "Hero"}]  # a crossfade overlap
    path = vt.write_video_json(mp4, scenes=rows, fps=30, width=1920, height=1080, style={"name": "clean"},
                               languages=["en", "ja"],
                               variants=[{"name": "16x9-en", "file": str(mp4), "language": "en"}])
    assert path.name == "acme-16x9-en.video.json"
    data = json.loads(path.read_text())
    assert set(data) == {"version", "duration", "fps", "size", "aspect", "scenes", "style", "languages", "variants"}
    assert (data["version"], data["duration"], data["fps"], data["size"], data["aspect"]) == (1, 6.0, 30, [1920, 1080], "16:9")
    assert data["scenes"] == [
        {"id": "s1", "start": 0.0, "end": 2.75, "label": "Title", "source": "generated"},
        {"id": "s2", "start": 2.75, "end": 6.0, "label": "Hero", "source": "filmed"},
    ]
    assert data["variants"] == [{"name": "16x9-en", "file": "acme-16x9-en.mp4", "aspect": "16:9", "language": "en"}]
    assert vt.read_video_json(mp4) == data
    with pytest.raises(ValueError):
        vt.write_video_json(mp4, scenes=[{"start": 0, "end": 1, "source": "stock"}], fps=30, width=2, height=2)


def test_the_sidecar_names_the_poster_beside_the_video(tmp_path):
    mp4 = tmp_path / "promo.mp4"
    rows = [{"start": 0.0, "end": 2.0, "label": "Title"}]
    explicit = vt.write_video_json(mp4, scenes=rows, fps=30, width=16, height=9, poster=tmp_path / "cover.jpg")
    assert json.loads(explicit.read_text())["poster"] == "cover.jpg"
    # Left out, the `<stem>.poster.jpg` beside the video is named when it exists.
    vt.poster_path(mp4).write_bytes(b"\xff\xd8\xff")
    assert vt.poster_path(mp4).name == "promo.poster.jpg"
    assert json.loads(vt.write_video_json(mp4, scenes=rows, fps=30, width=16, height=9).read_text())["poster"] == (
        "promo.poster.jpg")
    vt.poster_path(mp4).unlink()
    assert "poster" not in json.loads(vt.write_video_json(mp4, scenes=rows, fps=30, width=16, height=9).read_text())


def test_time_anchors_map_to_the_scenes_they_cover():
    side = {"scenes": [dict(r, id=f"s{i + 1}") for i, r in enumerate(_rows())]}
    ids = lambda anchor: [s["id"] for s in vt.scenes_for_anchor(side, anchor)]  # noqa: E731
    assert ids({"kind": "time", "start": 4.5, "end": 5.0}) == ["s2"]
    assert ids({"kind": "time", "start": 3.0, "end": 11.0}) == ["s1", "s2", "s3"]
    assert ids({"kind": "time", "start": 12.4}) == ["s3"]
    assert ids("At 0:04–0:09 (scene: Features)") == ["s2"]
    assert ids(None) == ["s1", "s2", "s3"]  # no anchor: the whole video
    # A host's anchor carries the scenes it matched: those ids are taken.
    hosted = {"kind": "time", "start": 4.5, "end": 11.0,
              "scenes": [{"id": "s2", "start": 4.0, "end": 10.0, "label": "Features"}]}
    assert ids(hosted) == ["s2"]
    assert [s["id"] for s in vt.scenes_for_anchor(None, hosted)] == ["s2"]  # no sidecar: the anchor's own
    assert ids({**hosted, "scenes": [{"id": "gone"}]}) == ["s2", "s3"]  # stale ids: by time
    assert vt.anchor_line(hosted) == "At 0:04–0:11 (scene: Features)"
    assert vt.anchor_line({"kind": "time", "start": 3}) == "At 0:03"
    assert vt.anchor_line(None) == "" and vt.format_time(3723) == "1:02:03"
    assert vt.parse_time("1:02.5") == 62.5 and vt.parse_time("00:01:02") == 62.0


def test_replacing_a_cut_keeps_its_length_on_screen():
    cuts = [vt.Cut("a.mp4", 0, 4), vt.Cut("b.mp4", 2, 8, speed=2.0)]
    new = vt.replace_cut(cuts, 1, vt.Cut("c.mp4", 1))
    assert new[1].clip == "c.mp4" and new[1].end == 4.0  # 3 s on screen, as before


def test_splicing_a_clip_over_a_range_keeps_every_other_scene_in_place():
    cuts = [vt.Cut("t.mp4", 0, 4), vt.Cut("f.mp4", 10, 16), vt.Cut("e.mp4", 0, 4)]
    new, shift = vt.splice_clip(cuts, _rows(), "gen.mp4", start=6.0, end=8.0)
    assert shift == 0.0
    assert [(c.clip, c.start, c.end) for c in new] == [
        ("t.mp4", 0, 4), ("f.mp4", 10, 12.0), ("gen.mp4", 0.0, 2.0), ("f.mp4", 14.0, 16), ("e.mp4", 0, 4),
    ]
    rows = vt.timeline(new)
    assert rows[-1]["start"] == 10.0 and rows[-1]["end"] == 14.0  # the end card did not move


def test_inserting_a_clip_moves_what_follows_by_its_length():
    cuts = [vt.Cut("t.mp4", 0, 4), vt.Cut("f.mp4", 10, 16), vt.Cut("e.mp4", 0, 4)]
    new, shift = vt.splice_clip(cuts, _rows(), "gen.mp4", start=4.0, clip_length=3.0)
    assert shift == 3.0
    assert [c.clip for c in new] == ["t.mp4", "gen.mp4", "f.mp4", "e.mp4"]
    assert vt.timeline(new)[-1]["start"] == 13.0
    caps = vt.shift_after([vt.Caption("a", 1, 2), vt.Caption("b", 5, 6)], 4.0, shift)
    assert [(c.start, c.end) for c in caps] == [(1, 2), (8, 9)]
    with pytest.raises(ValueError):
        vt.splice_clip(cuts, _rows(), "gen.mp4", start=4.0)


# ── Styles and the brief ────────────────────────────────────────────


def test_presets_are_generic_and_take_the_brand():
    assert set(vt.PRESETS) >= {"clean", "bold", "cinematic", "retro", "minimal"}
    brief = {"brand": {"colors": {"background": "#faf7ff", "accent": "#6d28d9"}, "fonts": ["Georgia"]}}
    style = vt.style_for("bold", brief, bpm=128)
    assert (style.background, style.accent, style.text, style.bpm) == ("#faf7ff", "#6d28d9", "#111111", 128)
    assert style.font == "Montserrat"  # Georgia can't be fetched (offline here): the preset's stays
    assert vt.style_for("clean").music != vt.style_for("retro").music


def test_brand_colours_keep_the_page_background_apart_from_the_accent():
    weighted = [("rgb(109, 40, 217)", 900_000), ("rgb(250, 247, 255)", 400_000), ("rgb(17, 24, 39)", 50_000)]
    colors = brand_colors(weighted, "rgb(250, 247, 255)")
    assert (colors["background"], colors["accent"], colors["text"]) == ("#faf7ff", "#6d28d9", "#111827")


# ── Pillow / NumPy ──────────────────────────────────────────────────


def test_the_synth_writes_a_valid_wav_of_the_right_length(tmp_path):
    _need("numpy")
    s = vt.music_bed("pad", 3.0, bpm=100)
    s.whoosh(1.0)
    s.typing(0.5, "Plan your week")
    s.impact(2.5)
    path = s.write(tmp_path / "m.wav")
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, 44100)
        assert w.getnframes() == 3 * 44100
    for bed in vt.BEDS:
        assert len(vt.music_bed(bed, 1.0).buf) == 44100
    assert abs(vt.note_freq("A4") - 440) < 1e-9 and abs(vt.note_freq("C5") - 523.25) < 0.01


def test_the_score_follows_the_timeline(tmp_path):
    _need("numpy")
    rows = vt.timeline([vt.Cut("a.mp4", 0, 2), vt.Cut("b.mp4", 0, 2)])
    music = vt.score(rows, "retro", captions=[vt.Caption("Hello", 0.2, 1.5)])
    assert music.duration == 4.0


def test_the_overlay_renderer_writes_n_frames(tmp_path):
    _need("PIL")

    def draw(t, image, ctx):
        ctx.rectangle([0, 0, int(t * 100), 10], fill=(255, 0, 0, 255))

    n = vt.render_overlay_frames(draw, tmp_path / "ov", duration=1.0, width=64, height=36, fps=30)
    assert n == 30
    frames = sorted((tmp_path / "ov").glob("frame_*.png"))
    assert len(frames) == 30 and frames[0].name == "frame_00000.png" and frames[-1].name == "frame_00029.png"


def test_captions_render_in_every_style(tmp_path):
    _need("PIL")
    from PIL import Image

    sticker = tmp_path / "s.png"
    Image.new("RGBA", (20, 20), (255, 200, 0, 255)).save(sticker)
    for name in vt.PRESETS:
        out = tmp_path / name
        n = vt.render_captions([vt.Caption("Plan your week", 0.1, 0.8, sub="in five minutes")], out,
                               duration=1.0, width=320, height=180, style=name, fps=10,
                               stickers=[vt.Sticker(sticker, 0.2, 0.9)])
        assert n == 10 and len(list(out.glob("frame_*.png"))) == 10
        with Image.open(out / "frame_00005.png") as live, Image.open(out / "frame_00009.png") as idle:
            assert live.mode == "RGBA" and live.getbbox() is not None
            assert idle.size == (320, 180)


def test_stills_become_frames_of_the_right_count_and_size(tmp_path):
    _need("PIL")
    from PIL import Image

    src = tmp_path / "still.png"
    vt.gradient(300, 200, ["#000000", "#ffffff"]).save(src)
    for motion in vt.MOTIONS:
        frames = list(vt.still_frames(src, duration=0.5, width=96, height=54, fps=30, motion=motion))
        assert len(frames) == 15 and {f.size for f in frames} == {(96, 54)}, motion
    zoom = list(vt.still_frames(src, duration=0.5, width=96, height=54, fps=30, motion="zoom_in"))
    assert zoom[0].tobytes() != zoom[-1].tobytes()
    rgba = Image.new("RGBA", (40, 40), (255, 255, 255, 255))
    rgba.paste((200, 0, 0, 255), (10, 10, 30, 30))
    rgba.save(tmp_path / "sticker.png")
    cut = vt.knock_out_background(tmp_path / "sticker.png", tmp_path / "cut.png", feather=0)
    with Image.open(cut) as im:
        assert im.getpixel((0, 0))[3] == 0 and im.getpixel((20, 20))[3] == 255


# ── ffmpeg ──────────────────────────────────────────────────────────


@needs_ffmpeg
def test_still_to_clip_writes_a_clip_of_the_right_duration_and_size(tmp_path):
    _need("PIL")
    src = tmp_path / "still.png"
    vt.gradient(320, 200, ["#123456", "#abcdef"]).save(src)
    clip = vt.still_to_clip(src, tmp_path / "still.mp4", duration=1.5, width=160, height=90, fps=30, motion="pan_left")
    info = vt.probe(clip)
    assert (info.width, info.height) == (160, 90)
    assert abs(info.duration - 1.5) < 0.05 and info.fps == 30


@needs_ffmpeg
def test_two_second_promo_end_to_end(tmp_path):
    """Still → clip, edit list with a crossfade, captions, synth score, compose, sidecar, review."""
    _need("PIL")
    _need("numpy")
    w, h, fps = 160, 90, 30
    a = vt.still_to_clip(vt.gradient(w, h, ["#000", "#f00"]), tmp_path / "a.mp4", duration=1.2, width=w, height=h)
    b = vt.still_to_clip(vt.gradient(w, h, ["#00f", "#fff"]), tmp_path / "b.mp4", duration=1.2, width=w, height=h,
                         motion="zoom_out")
    scenes = vt.render_edit_list([vt.Cut(a, 0, 1.2, label="Title"), vt.Cut(b, 0, 1.2, label="Hero")],
                                 tmp_path / "base.mp4", width=w, height=h, fps=fps, transition="fade",
                                 transition_seconds=0.4)
    assert scenes[-1]["end"] == 2.0
    assert json.loads((tmp_path / "timeline.json").read_text())["duration"] == 2.0
    caps = [vt.Caption("Acme", 0.1, 1.0), vt.Caption("Start free", 1.1, 1.9)]
    vt.render_captions(caps, tmp_path / "ov", duration=2.0, width=w, height=h, style="bold", fps=fps)
    vt.score(scenes, "clean", captions=caps).write(tmp_path / "m.wav")
    out = vt.compose(tmp_path / "base.mp4", tmp_path / "acme.mp4", overlay_dir=tmp_path / "ov",
                     audio=tmp_path / "m.wav", fps=fps)
    master = vt.probe(out["master"])
    assert (master.width, master.height, master.has_audio) == (w, h, True)
    assert abs(master.duration - 2.0) < 0.1
    assert out["web"].exists()
    # A poster frame with each video, named by its sidecar.
    assert out["poster"] == tmp_path / "acme.poster.jpg" and out["poster"].read_bytes()[:3] == b"\xff\xd8\xff"
    assert json.loads(vt.write_video_json(out["master"], scenes=scenes, fps=fps, width=w,
                                          height=h).read_text())["poster"] == "acme.poster.jpg"
    report = vt.review(out["master"], tmp_path, frames=4)
    assert Path(report["sheets"][0]).exists()
    assert report["loudness"]["integrated_lufs"] is not None


@needs_ffmpeg
def test_conform_and_join_bring_clips_to_one_rate_and_size(tmp_path):
    _need("PIL")
    a = vt.still_to_clip(vt.gradient(64, 64, ["#000", "#fff"]), tmp_path / "a.mp4", duration=1.0, width=64,
                         height=64, fps=24)
    conformed = vt.conform_clip(a, tmp_path / "a30.mp4", fps=30, width=96, height=54)
    info = vt.probe(conformed)
    assert (info.width, info.height, info.fps) == (96, 54, 30.0)
    joined = vt.join_clips([conformed, conformed], tmp_path / "joined.mp4")
    out = vt.probe(joined)
    assert (out.width, out.height, out.has_audio) == (96, 54, True)
    assert abs(out.duration - 2.0) < 0.1


@needs_ffmpeg
def test_a_poster_frame_is_a_jpeg_of_the_video_at_a_bounded_size(tmp_path):
    _need("PIL")
    from PIL import Image

    clip = vt.still_to_clip(vt.gradient(320, 180, ["#000", "#fff"]), tmp_path / "c.mp4", duration=1.0, width=320,
                            height=180)
    poster = vt.poster_frame(clip, max_side=160)
    assert poster == tmp_path / "c.poster.jpg"
    with Image.open(poster) as im:
        assert (im.format, im.size) == ("JPEG", (160, 90))
    # A time past the end still gives a frame.
    assert vt.poster_frame(clip, tmp_path / "late.jpg", at=30.0).exists()


@needs_ffmpeg
def test_contact_sheet_and_loudness(tmp_path):
    _need("PIL")
    _need("numpy")
    clip = vt.still_to_clip(vt.gradient(64, 36, ["#000", "#fff"]), tmp_path / "c.mp4", duration=2.0, width=64, height=36)
    sheets = vt.contact_sheet(clip, tmp_path / "sheet.png", every=0.5, cols=2)
    from PIL import Image  # noqa: E402 - after _need

    with Image.open(sheets[0]) as im:
        assert im.size[0] == 2 * 320
    silent = vt.Synth(1.0).write(tmp_path / "silent.wav", level_db=None)
    assert "silent" in " ".join(vt.loudness(silent)["notes"])
