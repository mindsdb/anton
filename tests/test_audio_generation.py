"""Generated audio (ENG-6108): the audio API client, the session's gating, and the pad's
`generate_music()`, `generate_sfx()`, `speak()` and `list_voices()` against a stub gateway.
No real calls anywhere."""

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

from anton.core.llm import audio as a

_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
# GET /v1/audio/voices as inference #857 answers it.
_VOICES = {"object": "list", "data": [{"id": "v1", "name": "Rachel", "category": "premade", "description": "",
                                       "labels": {"accent": "american", "descriptive": "warm"},
                                       "preview_url": "https://cdn.example.com/v1.mp3"}, {"name": "no id"}]}


def test_the_request_bodies_follow_the_contract():
    # Music takes whole seconds.
    assert a.build_request("music", model="m", prompt="calm piano", seconds=29.6) == {
        "model": "m", "prompt": "calm piano", "seconds": 30, "instrumental": True}
    assert type(a.build_request("music", model="m", prompt="x", seconds=12)["seconds"]) is int
    assert a.build_request("sfx", model="s", prompt="soft whoosh", seconds=1.5) == {
        "model": "s", "prompt": "soft whoosh", "seconds": 1.5}
    assert a.build_request("voiceover", model="t", text="Hello.", voice="v1", speed=1.1) == {
        "model": "t", "input": "Hello.", "voice": "v1", "response_format": "mp3", "speed": 1.1}
    for kind, bad in (("music", dict(prompt="x", seconds=1)), ("music", dict(prompt="x", seconds=120)), ("music", dict(prompt=" ", seconds=10)),
                      ("sfx", dict(prompt="x", seconds=31)), ("voiceover", dict(text="Hi")),
                      ("voiceover", dict(text="x" * (a.MAX_SPEECH_CHARS + 1), voice="v1")),
                      ("voiceover", dict(text="Hi", voice="v1", speed=3))):
        with pytest.raises(ValueError):
            a.build_request(kind, model="m", **bad)


def test_the_profile_comes_from_the_pads_names_then_the_hosts():
    # The names the server lays in the host's environment.
    env = {"ANTON_SCRATCHPAD_AUDIO_MUSIC_MODEL": "eleven-music-v2-5", "ANTON_AUDIO_MUSIC_MODEL": "other",
           "ANTON_VOICEOVER_VOICE": "v1", "ANTON_VOICEOVER_VOICE_NAME": "Rachel", "ANTON_AUDIO_SFX_MODEL": " "}
    assert a.profile_from_env(env) == {"audio_music_model": "eleven-music-v2-5", "voiceover_voice": "v1",
                                       "voiceover_voice_name": "Rachel"}


def _api(status: int = 200, content: bytes = _MP3, payload: dict | None = None):
    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        if status >= 400:
            return httpx2.Response(status, json={"error": {"message": "prompt names an artist"}})
        if payload is not None:
            return httpx2.Response(200, json=payload)
        return httpx2.Response(200, content=content, headers={"Content-Type": "audio/mpeg"})

    return httpx2.MockTransport(handler), calls


def test_a_call_posts_to_its_path_and_returns_the_audio():
    transport, calls = _api()
    body = a.build_request("sfx", model="s", prompt="click", seconds=1)
    assert a.generate_audio("sfx", body, base_url="https://hub.example.com/v1", api_key="k",
                            transport=transport) == _MP3
    assert calls == [("POST", "/v1/audio/sound-effects", body)]


def test_a_refusal_carries_the_providers_words_and_non_audio_is_refused():
    transport, _ = _api(status=422)
    with pytest.raises(a.AudioGenerationError, match="names an artist") as err:
        a.generate_audio("music", {"model": "m"}, base_url="https://hub.example.com/v1", api_key="k",
                         transport=transport)
    assert err.value.code == "refused"
    transport, _ = _api(content=b"<html>nope</html>")
    with pytest.raises(a.AudioGenerationError, match="not audio"):
        a.generate_audio("music", {"model": "m"}, base_url="https://hub.example.com/v1", api_key="k",
                         transport=transport)


def _failing(exc: Exception):
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc
    return httpx2.MockTransport(handler)


@pytest.mark.parametrize("transport,code,billed", [
    (_api(status=503)[0], "provider_error", True),
    (_api(status=422)[0], "refused", False),
    (_api(status=429)[0], "rate_limited", False),
    (_api(content=b"nope")[0], "no_audio", True),
    (_failing(httpx2.ReadTimeout("slow")), "timeout", True),
    (_failing(httpx2.ReadError("dropped")), "connection_error", True),
    (_failing(httpx2.ConnectError("refused")), "connection_error", False),
])
def test_a_failure_says_whether_the_call_may_be_billed(transport, code, billed):
    # Inference keeps the charge reserved once a request reached it and was not clearly refused.
    with pytest.raises(a.AudioGenerationError) as err:
        a.generate_audio("sfx", {"model": "s"}, base_url="https://hub.example.com/v1", api_key="k",
                         transport=transport)
    assert (err.value.code, err.value.billed) == (code, billed)


def test_voices_are_listed_in_one_shape():
    transport, calls = _api(payload=_VOICES)
    voices = a.list_voices(base_url="https://hub.example.com/v1", api_key="k", transport=transport)
    assert calls[0][:2] == ("GET", "/v1/audio/voices")
    assert voices == [{"id": "v1", "name": "Rachel", "description": "american, warm", "language": "",
                       "preview_url": "https://cdn.example.com/v1.mp3"}]


# ── The session's gating ───────────────────────────────────────────


def _session(*, profile=None, zdr=False, mindshub=True, protocol=True, spent=False):
    from anton.core.llm.openai import OpenAIProvider
    from anton.core.session import ChatSession

    s = ChatSession.__new__(ChatSession)
    s._audio_profile = {"audio_music_model": "eleven-music-v2-5"} if profile is None else profile
    s._scratchpad_web_search_enabled = not zdr
    s._scratchpads = SimpleNamespace(pads_offer_audio=protocol)
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.export_connection_info = lambda: SimpleNamespace(
        flavor="openai", base_url="https://api.mindshub.ai/v1" if mindshub else "https://llm.example.com/v1")
    s._llm = SimpleNamespace(coding_provider=provider)
    s._max_audio_calls_per_turn, s._audio_calls_this_turn = 20, 0
    s.spend_ceiling_reached = lambda: spent
    return s


def test_the_allowance_counts_calls():
    s = _session()
    s._take_pad_audio()
    assert s._pad_audio_allowance() == 19 and _session(spent=True)._pad_audio_allowance() == 0


@pytest.mark.parametrize("kw", [dict(profile={"voiceover_voice": "v1"}), dict(zdr=True), dict(mindshub=False),
                                dict(protocol=False)])
def test_audio_is_withheld_without_a_model_under_zdr_off_mindshub_or_without_the_protocol(kw):
    s = _session(**kw)
    assert s._pad_audio_allowance() is None and s._pad_audio_offered() is False


def test_the_offer_note_names_only_the_configured_helpers():
    note = a.audio_offer_note({"audio_music_model": "eleven-music-v2-5", "audio_voiceover_model": "eleven-voiceover",
                               "voiceover_voice": "v1", "voiceover_voice_name": "Rachel"}, 20)
    assert "generate_music(" in note and "default: Rachel, id 'v1'" in note and "list_voices()" in note
    assert "generate_sfx" not in note and "20 call(s)" in note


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
        coding_base_url="https://llm.example.com/v1", workspace_path=tmp_path,
        audio_profile={"audio_music_model": "eleven-music-v2-5"},
    )
    await manager.get_or_create("main")
    assert seen["audio_profile"] == {"audio_music_model": "eleven-music-v2-5"} and manager.pads_offer_audio is False


# ── The pad's helpers, in a real pad ───────────────────────────────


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
        status = {"fail": 503, "refuse": 422}.get(body.get("prompt"))
        if status:
            raw = json.dumps({"error": {"message": "no"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self._send(_MP3, "audio/mpeg")

    def do_GET(self) -> None:
        self.server.requests.append(("GET", self.path, None))
        self._send(json.dumps(_VOICES).encode(), "application/json")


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


@contextmanager
def _turn(calls: int = 20) -> Iterator[list]:
    taken: list = []
    token = a.arm_turn_audio(a.TurnAudioBudget(allowance=lambda: max(0, calls - len(taken)),
                                               take=lambda: taken.append(1)))
    try:
        yield taken
    finally:
        a.disarm_turn_audio(token)


@pytest.fixture
def host_env(monkeypatch):
    for name in ("ANTON_MINDS_API_KEY", "ANTON_MINDS_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
                 "ANTON_CLOUD_ARTIFACTS_ROOT", "ANTON_CLOUD_WORKSPACE_PATH",
                 *(a.profile_env_name(k, pad=p) for k in a.PROFILE_KEYS for p in (True, False))):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _pad(gateway: _Gateway, workspace: Path, profile: dict, *, zdr: bool = False):
    from anton.core.backends.local import LocalScratchpadRuntime

    return LocalScratchpadRuntime(
        name="audio", coding_provider="openai-compatible", coding_model="stub-model", coding_api_key="pad-key",
        coding_base_url=gateway.url, coding_flavor="minds-passthrough", workspace_path=workspace,
        audio_profile=profile, scratchpad_web_search_enabled=not zdr,
    )


_PROFILE = {"audio_music_model": "eleven-music-v2-5", "audio_voiceover_model": "eleven-voiceover", "voiceover_voice": "v1"}


@pytest.mark.slow
async def test_the_pad_helpers_save_audio_count_it_and_use_the_default_voice(tmp_path, host_env):
    with _serving() as gateway, _turn() as taken:
        pad = _pad(gateway, tmp_path, _PROFILE)
        await pad.start()
        try:
            cell = await pad.execute(
                "print(generate_music('calm piano, 90 bpm', 30, path='promo/music.mp3'))\n"
                "print(speak('Meet Acme.', path='promo/line1.wav'))\n"
                "print(list_voices()[0]['name'], 'generate_sfx' in globals())\n"
            )
        finally:
            await pad.close()
    assert cell.error is None, cell.error
    music, line, rest = cell.stdout.strip().splitlines()
    assert Path(music) == (tmp_path / "promo" / "music.mp3").resolve() and Path(music).read_bytes() == _MP3
    # The extension follows what came back.
    assert Path(line) == (tmp_path / "promo" / "line1.mp3").resolve()
    assert rest == "Rachel False"  # no effects model: no generate_sfx()
    posts = [r for r in gateway.requests if r[0] == "POST"]
    assert [p[1] for p in posts] == ["/v1/audio/music", "/v1/audio/speech"]
    assert posts[1][2]["voice"] == "v1" and posts[1][2]["model"] == "eleven-voiceover"
    assert len(taken) == 2


@pytest.mark.slow
async def test_the_pad_refuses_before_any_request(tmp_path, host_env):
    outside = tmp_path.parent / "elsewhere.mp3"
    with _serving() as gateway, _turn(calls=1) as taken:
        pad = _pad(gateway, tmp_path / "ws", _PROFILE)
        (tmp_path / "ws").mkdir()
        await pad.start()
        try:
            away = await pad.execute(f"speak('Hi.', path={str(outside)!r})\n")
            long = await pad.execute(f"speak('x' * {a.MAX_SPEECH_CHARS + 1})\n")
            ok = await pad.execute("generate_music('calm', 10, path='m.mp3')\n")
            over = await pad.execute("generate_music('calm', 10, path='n.mp3')\n")
        finally:
            await pad.close()
    assert away.error and "inside the project" in away.error
    assert long.error and "Split it" in long.error
    assert ok.error is None, ok.error
    assert over.error and "used up" in over.error
    assert len([r for r in gateway.requests if r[0] == "POST"]) == 1 and len(taken) == 1


@pytest.mark.slow
async def test_the_helpers_are_withheld_under_zdr_and_outside_a_turn(tmp_path, host_env):
    with _serving() as gateway:
        pad = _pad(gateway, tmp_path, _PROFILE)
        await pad.start()
        try:
            unarmed = await pad.execute("print('speak' in globals())\n")
        finally:
            await pad.close()
        with _turn():
            zdr = _pad(gateway, tmp_path, _PROFILE, zdr=True)
            await zdr.start()
            try:
                refused = await zdr.execute("speak('Hi.')\n")
            finally:
                await zdr.close()
    assert unarmed.stdout.strip() == "False"
    assert refused.error and "zero data retention" in refused.error
    assert gateway.requests == []


def test_the_settings_fields_are_the_desktop_overlay_names():
    from anton.config.settings import AntonSettings

    fields = set(AntonSettings.model_fields)
    assert {"music_model", "sound_effects_model", "voiceover_model", "voiceover_voice"} <= fields
    assert set(a.SETTINGS_FIELDS.values()) <= fields and set(a.SETTINGS_FIELDS) == set(a.PROFILE_KEYS)


@pytest.mark.slow
async def test_a_call_that_reached_the_provider_stays_spent_and_a_refusal_is_refunded(tmp_path, host_env):
    with _serving() as gateway, _turn(calls=2) as taken:
        pad = _pad(gateway, tmp_path, _PROFILE)
        await pad.start()
        try:
            refused = await pad.execute("generate_music('refuse', 10, path='a.mp3')\n")
            failed = await pad.execute("generate_music('fail', 10, path='b.mp3')\n")
            ok = await pad.execute("generate_music('calm', 10, path='c.mp3')\n")
            over = await pad.execute("generate_music('calm', 10, path='d.mp3')\n")
        finally:
            await pad.close()
    assert refused.error and "refused" in refused.error
    assert failed.error and "HTTP 503" in failed.error
    assert ok.error is None, ok.error
    assert over.error and "used up" in over.error
    # The 503 counts against the turn (inference keeps it reserved); the 422 does not.
    assert len(taken) == 2
