"""Video generation (ENG-6075): the videos API client, the session's gating, and the pad's
`generate_video()` against a stub gateway. No real calls anywhere."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from anton.core.llm import videos as v

_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


def _api(statuses: list[dict], *, post_status: int = 200, content: bytes = _MP4):
    """A MockTransport playing the videos API: POST answers the first status, each GET the next."""
    calls: list[tuple[str, str, dict | None]] = []
    queue = list(statuses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.method == "POST":
            if post_status >= 400:
                return httpx2.Response(post_status, json={"error": {"code": "invalid_ratio", "message": "bad ratio"}})
            return httpx2.Response(200, json=queue.pop(0))
        if request.url.path.endswith("/content"):
            return httpx2.Response(200, content=content, headers={"Content-Type": "video/mp4"})
        return httpx2.Response(200, json=queue.pop(0) if queue else {"id": "vid_1", "status": "completed"})

    return httpx2.MockTransport(handler), calls


def _body(**kw):
    args = dict(model="muse-video-2.0", prompt="a paper plane over a city", seconds=6, ratio="16:9")
    args.update(kw)
    return v.build_request(**args)


def test_the_request_body_follows_the_contract():
    body = _body(reference_images=["data:image/png;base64,AAAA"], moderation="low")
    # The length goes as both `seconds` and `duration`: the API takes either.
    assert body == {"model": "muse-video-2.0", "prompt": "a paper plane over a city", "seconds": 6, "duration": 6,
                    "ratio": "16:9", "reference_images": ["data:image/png;base64,AAAA"], "moderation": "low"}
    assert _body(resolution="720p")["resolution"] == "720p"
    cont = _body(mode="continue", previous_video="data:video/mp4;base64,AAAA")
    assert cont["previous_video"].startswith("data:video/mp4")
    for bad in (dict(mode="continue"), dict(mode="edit"), dict(model=""), dict(prompt=" "),
                dict(reference_images=["x"] * 21), dict(reference_videos=["x"] * 6), dict(moderation="none"),
                dict(resolution="4k")):
        with pytest.raises(ValueError):
            _body(**bad)
    assert v.normalize_ratio("9/16") == "9:16"
    with pytest.raises(ValueError):
        v.normalize_ratio("2:1")
    with pytest.raises(ValueError):
        v.normalize_seconds(31)
    assert v.normalize_seconds("8") == 8


def test_the_profile_comes_from_the_pads_names_then_the_hosts():
    env = {"ANTON_SCRATCHPAD_VIDEO_DURATION": "6", "ANTON_VIDEO_DURATION": "12", "ANTON_VIDEO_RATIO": "9:16",
           "ANTON_VIDEO_RESOLUTION": "720p", "ANTON_VIDEO_MODERATION": "low"}
    assert v.profile_from_env(env) == {"duration": 6, "ratio": "9:16", "resolution": "720p", "moderation": "low"}
    # What the API would refuse is left out, so the pad's own default applies.
    bad = {"ANTON_VIDEO_DURATION": "90", "ANTON_VIDEO_RATIO": "2:1", "ANTON_VIDEO_RESOLUTION": "4k",
           "ANTON_VIDEO_MODERATION": "off"}
    assert v.profile_from_env(bad) == {} and v.profile_from_env({}) == {}


async def test_the_manager_hands_the_profile_to_the_pad(tmp_path):
    from anton.core.backends.manager import ScratchpadManager

    seen: dict = {}

    async def start():
        return None

    def factory(**kw):
        seen.update(kw)
        return SimpleNamespace(name=kw["name"], start=start)

    manager = ScratchpadManager(
        factory, coding_provider="openai-compatible", coding_model="m", coding_api_key="k",
        coding_base_url="https://llm.example.com/v1", workspace_path=tmp_path, video_model="muse-video-2.0",
        video_profile={"duration": 6, "ratio": "1:1"},
    )
    await manager.get_or_create("main")
    assert seen["video_model"] == "muse-video-2.0" and seen["video_profile"] == {"duration": 6, "ratio": "1:1"}


def test_references_become_data_uris_of_their_kind(tmp_path):
    png = tmp_path / "logo.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nxx")
    assert v.data_uri(png, kind="image").startswith("data:image/png;base64,")
    with pytest.raises(ValueError):
        v.data_uri(png, kind="video")
    with pytest.raises(ValueError):
        v.data_uri(tmp_path / "missing.mp4", kind="video")


def test_a_job_is_polled_until_done_and_downloaded():
    transport, calls = _api([{"id": "vid_1", "status": "queued"}, {"id": "vid_1", "status": "in_progress", "progress": 40},
                             {"id": "vid_1", "status": "completed", "seconds": 6, "model": "muse-video-2.0"}])
    accepted, polled, slept = [], [], []
    result = v.generate_video(_body(), base_url="https://api.example.com/v1", api_key="k", transport=transport,
                              on_accepted=accepted.append, on_poll=polled.append, sleep=slept.append, poll_seconds=15)
    assert result.data == _MP4 and result.id == "vid_1" and result.seconds == 6.0
    assert [c[:2] for c in calls] == [("POST", "/v1/videos"), ("GET", "/v1/videos/vid_1"),
                                      ("GET", "/v1/videos/vid_1"), ("GET", "/v1/videos/vid_1/content")]
    assert calls[0][2]["model"] == "muse-video-2.0"
    assert len(accepted) == 1 and [p["status"] for p in polled] == ["in_progress", "completed"]
    assert slept == [15, 15]


def test_a_rejected_request_is_not_billed_and_a_failed_job_is():
    transport, _ = _api([], post_status=400)
    with pytest.raises(v.VideoGenerationError) as err:
        v.generate_video(_body(), base_url="https://api.example.com", api_key="k", transport=transport, sleep=lambda s: None)
    assert err.value.code == "invalid_ratio" and err.value.billed is False and "bad ratio" in str(err.value)
    transport, _ = _api([{"id": "vid_2", "status": "queued"},
                         {"id": "vid_2", "status": "failed", "error": {"code": "moderation_blocked", "message": "no"}}])
    with pytest.raises(v.VideoGenerationError) as err:
        v.generate_video(_body(), base_url="https://api.example.com", api_key="k", transport=transport, sleep=lambda s: None)
    assert err.value.code == "moderation_blocked" and err.value.billed is True


def test_a_job_that_never_finishes_times_out(monkeypatch):
    transport, _ = _api([{"id": "vid_3", "status": "queued"}] + [{"id": "vid_3", "status": "in_progress"}] * 50)
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(v.time, "monotonic", lambda: next(clock))
    with pytest.raises(v.VideoGenerationError) as err:
        v.generate_video(_body(), base_url="https://api.example.com", api_key="k", transport=transport,
                         sleep=lambda s: None, timeout=500)
    assert err.value.code == "timeout" and err.value.billed is True


def test_content_that_is_not_an_mp4_is_refused():
    transport, _ = _api([{"id": "vid_4", "status": "completed"}], content=b"<html>oops</html>")
    with pytest.raises(v.VideoGenerationError) as err:
        v.generate_video(_body(), base_url="https://api.example.com", api_key="k", transport=transport, sleep=lambda s: None)
    assert err.value.code == "no_video"


# ── The session's gating ───────────────────────────────────────────


def _session(*, model="muse-video-2.0", zdr=False, mindshub=True, protocol=True, spent=False):
    from anton.core.llm.openai import OpenAIProvider
    from anton.core.session import ChatSession

    s = ChatSession.__new__(ChatSession)
    s._video_model = model
    s._scratchpad_web_search_enabled = not zdr
    s._scratchpads = SimpleNamespace(pads_offer_videos=protocol)
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.export_connection_info = lambda: SimpleNamespace(
        flavor="openai", base_url="https://api.mindshub.ai/v1" if mindshub else "https://llm.example.com/v1")
    s._llm = SimpleNamespace(coding_provider=provider)
    s._max_video_clips_per_turn, s._max_video_seconds_per_turn = 3, 30
    s._video_clips_this_turn = s._video_seconds_this_turn = 0
    s.spend_ceiling_reached = lambda: spent
    return s


def test_the_allowance_counts_clips_and_seconds():
    s = _session()
    assert s._pad_video_allowance() == (3, 30)
    s._take_pad_video(8)
    s._take_pad_video(10)
    assert s._pad_video_allowance() == (1, 12)
    assert _session(spent=True)._pad_video_allowance() == (0, 0)


@pytest.mark.parametrize("kw", [dict(model=None), dict(zdr=True), dict(mindshub=False), dict(protocol=False)])
def test_video_is_withheld_without_a_model_under_zdr_off_mindshub_or_without_the_protocol(kw):
    s = _session(**kw)
    assert s._pad_video_allowance() is None and s._pad_video_offered() is False


def test_the_offer_note_names_model_cost_and_limits():
    note = v.video_offer_note("muse-video-2.0", 3, 30)
    assert "muse-video-2.0" in note and "$0.08" in note and "3 clip(s) and 30 s" in note and "24 fps" in note


# ── The pad's generate_video(), in a real pad ───────────────────────


class _Gateway(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[tuple[str, str, dict | None]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Gateway

    def log_message(self, format: str, *args: object) -> None:
        """Silent."""

    def _send(self, raw: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(("POST", self.path, body))
        # Already done, so the helper never waits a poll interval.
        self._send(json.dumps({"id": "vid_9", "status": "completed", "seconds": body["seconds"]}).encode(),
                   "application/json")

    def do_GET(self) -> None:
        self.server.requests.append(("GET", self.path, None))
        self._send(_MP4, "video/mp4")


@contextmanager
def _serving() -> Iterator[_Gateway]:
    server = _Gateway()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


class _Turn:
    def __init__(self, clips: int, seconds: int) -> None:
        self.clips, self.seconds, self.taken = clips, seconds, []

    def budget(self) -> v.TurnVideoBudget:
        return v.TurnVideoBudget(
            allowance=lambda: (max(0, self.clips - len(self.taken)), max(0, self.seconds - sum(self.taken))),
            take=self.taken.append,
        )


@contextmanager
def _turn(clips: int = 3, seconds: int = 30) -> Iterator[_Turn]:
    turn = _Turn(clips, seconds)
    token = v.arm_turn_videos(turn.budget())
    try:
        yield turn
    finally:
        v.disarm_turn_videos(token)


@pytest.fixture
def host_env(monkeypatch):
    for name in ("ANTON_MINDS_API_KEY", "ANTON_MINDS_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTON_VIDEO_MODEL",
                 "ANTON_SCRATCHPAD_VIDEO_MODEL", "ANTON_CLOUD_ARTIFACTS_ROOT", "ANTON_CLOUD_WORKSPACE_PATH",
                 *(f"ANTON_{pad}VIDEO_{key.upper()}" for pad in ("", "SCRATCHPAD_") for key in v.PROFILE_KEYS)):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _pad(gateway: _Gateway, workspace: Path, *, video_model: str | None, zdr: bool = False,
         video_profile: dict | None = None):
    from anton.core.backends.local import LocalScratchpadRuntime

    return LocalScratchpadRuntime(
        name="videos",
        coding_provider="openai-compatible",
        coding_model="stub-model",
        coding_api_key="pad-key",
        coding_base_url=gateway.url,
        coding_flavor="minds-passthrough",  # the stub stands in for MindsHub
        workspace_path=workspace,
        video_model=video_model,
        video_profile=video_profile,
        scratchpad_web_search_enabled=not zdr,
    )


@pytest.mark.slow
async def test_the_pad_helper_saves_the_clip_with_its_sidecar_and_counts_it(tmp_path, host_env):
    with _serving() as gateway, _turn() as turn:
        pad = _pad(gateway, tmp_path, video_model="muse-video-2.0")
        await pad.start()
        try:
            cell = await pad.execute(
                "p = generate_video('a paper plane over a city', seconds=6, ratio='9:16', path='promo/plane.mp4')\n"
                "print(p)\n"
                "q = generate_video('the plane lands', seconds=5)\n"
                "print(q)\n"
            )
        finally:
            await pad.close()
    assert cell.error is None, cell.error
    first, second = (Path(line) for line in cell.stdout.split())
    assert first == (tmp_path / "promo" / "plane.mp4").resolve() and first.read_bytes() == _MP4
    side = json.loads(first.with_name("plane.video.json").read_text())
    assert (side["fps"], side["size"], side["aspect"]) == (24, [720, 1280], "9:16")
    assert side["scenes"][0]["source"] == "generated" and side["generation"]["model"] == "muse-video-2.0"
    # No path: an artifact of its own, in the project's artifacts folder.
    assert second.parent.parent == (tmp_path / ".anton" / "artifacts").resolve()
    meta = json.loads((second.parent / "metadata.json").read_text())
    assert (meta["type"], meta["primary"]) == ("mixed", second.name)
    posts = [r for r in gateway.requests if r[0] == "POST"]
    assert [p[2]["seconds"] for p in posts] == [6, 5] and posts[0][2]["model"] == "muse-video-2.0"
    assert posts[0][1] == "/v1/videos"
    assert turn.taken == [6, 5]


@pytest.mark.slow
async def test_the_pad_refuses_past_the_allowance_without_a_request(tmp_path, host_env):
    with _serving() as gateway, _turn(clips=3, seconds=10) as turn:
        pad = _pad(gateway, tmp_path, video_model="muse-video-2.0")
        await pad.start()
        try:
            ok = await pad.execute("generate_video('one', seconds=6, path='a.mp4')\n")
            over = await pad.execute("generate_video('two', seconds=6, path='b.mp4')\n")
        finally:
            await pad.close()
    assert ok.error is None, ok.error
    assert over.error and "refused" in over.error and "4 s of video left" in over.error
    assert len([r for r in gateway.requests if r[0] == "POST"]) == 1
    assert turn.taken == [6]


@pytest.mark.slow
async def test_the_pad_refuses_under_zero_data_retention_and_without_a_model(tmp_path, host_env):
    with _serving() as gateway, _turn():
        zdr = _pad(gateway, tmp_path, video_model="muse-video-2.0", zdr=True)
        await zdr.start()
        try:
            refused = await zdr.execute("generate_video('one', seconds=6)\n")
        finally:
            await zdr.close()
        none = _pad(gateway, tmp_path, video_model=None)
        await none.start()
        try:
            missing = await none.execute("generate_video('one', seconds=6)\n")
        finally:
            await none.close()
    assert refused.error and "zero data retention" in refused.error
    assert missing.error and "no video model" in missing.error
    assert gateway.requests == []


@pytest.mark.slow
async def test_the_helper_is_not_bound_outside_an_armed_turn(tmp_path, host_env):
    with _serving() as gateway:
        pad = _pad(gateway, tmp_path, video_model="muse-video-2.0")
        await pad.start()
        try:
            cell = await pad.execute("print('generate_video' in globals())\n")
        finally:
            await pad.close()
    assert cell.stdout.strip() == "False"


@pytest.mark.slow
async def test_a_call_that_leaves_the_clip_open_takes_the_profile(tmp_path, host_env):
    # The session's profile, and the host's ANTON_VIDEO_* for a key it leaves out.
    host_env.setenv("ANTON_VIDEO_MODERATION", "low")
    with _serving() as gateway, _turn() as turn:
        pad = _pad(gateway, tmp_path, video_model="muse-video-2.0",
                   video_profile={"duration": 5, "ratio": "1:1", "resolution": "720p"})
        await pad.start()
        try:
            cell = await pad.execute("print(generate_video('a paper plane', path='plane.mp4'))\n"
                                     "print(generate_video('a paper boat', seconds=4, ratio='16:9', "
                                     "path='boat.mp4'))\n")
        finally:
            await pad.close()
    assert cell.error is None, cell.error
    first, second = (r[2] for r in gateway.requests if r[0] == "POST")
    assert {k: first[k] for k in ("seconds", "duration", "ratio", "resolution", "moderation")} == {
        "seconds": 5, "duration": 5, "ratio": "1:1", "resolution": "720p", "moderation": "low"}
    assert (second["seconds"], second["duration"], second["ratio"]) == (4, 4, "16:9")
    assert turn.taken == [5, 4]
    side = json.loads((tmp_path / "plane.video.json").read_text())
    assert side["size"] == [720, 720]
