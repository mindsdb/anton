"""Generated music, sound effects and speech through MindsHub's audio API (ENG-6108).

MindsHub answers these synchronously, with the audio itself, on the base URL
and key anton already sends its chat calls to:

- ``POST /v1/audio/music`` (prompt, seconds, instrumental);
- ``POST /v1/audio/sound-effects`` (prompt, seconds);
- ``POST /v1/audio/speech`` (OpenAI's speech shape: model, input, voice, speed);
- ``GET /v1/audio/voices`` lists the voices speech takes.

Each kind uses the model the person configured, never a default. Audio is not
covered by zero data retention. Only the scratchpad's ``generate_music()``,
``generate_sfx()``, ``speak()`` and ``list_voices()`` call this; the host arms a
per-turn allowance of calls (`TurnAudioBudget`), as it does for video.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any

#: Audio calls (music, effects and speech together) one agent turn may make, unless configured otherwise.
DEFAULT_MAX_AUDIO_CALLS = 20
#: The person's audio settings, under the names the host's environment gives them
#: (ANTON_AUDIO_MUSIC_MODEL, ..., ANTON_VOICEOVER_VOICE, ANTON_VOICEOVER_VOICE_NAME). The pad
#: reads ANTON_SCRATCHPAD_<KEY> (a sandbox passes only ANTON_SCRATCHPAD_*), then ANTON_<KEY>.
PROFILE_KEYS = ("audio_music_model", "audio_sfx_model", "audio_voiceover_model", "voiceover_voice",
                "voiceover_voice_name")
#: Each profile key's AntonSettings field (the names the desktop settings overlay uses).
SETTINGS_FIELDS = {"audio_music_model": "music_model", "audio_sfx_model": "sound_effects_model",
                   "audio_voiceover_model": "voiceover_model", "voiceover_voice": "voiceover_voice",
                   "voiceover_voice_name": "voiceover_voice_name"}
#: The cloud turn's `llm.audio_models` roles, by profile key.
CLOUD_ROLES = {"audio_music_model": "music", "audio_sfx_model": "sound_effects", "audio_voiceover_model": "voiceover"}
#: Each kind's model key and API path under /v1.
KINDS = {
    "music": ("audio_music_model", "audio/music"),
    "sfx": ("audio_sfx_model", "audio/sound-effects"),
    "voiceover": ("audio_voiceover_model", "audio/speech"),
}
#: The API takes 3-600 s of music, but answers within a 110 s budget: much past 90 s times out (504).
MUSIC_SECONDS = (3, 90)
SFX_SECONDS = (0.5, 30)
#: One speech call is a line or two of a script, not a document.
MAX_SPEECH_CHARS = 1000
MAX_PROMPT_CHARS = 2000
SPEEDS = (0.7, 1.2)
#: The file types the API may answer with, by their first bytes.
_MAGIC = ((b"ID3", ".mp3"), (b"\xff\xfb", ".mp3"), (b"\xff\xf3", ".mp3"), (b"\xff\xf2", ".mp3"),
          (b"RIFF", ".wav"), (b"OggS", ".ogg"), (b"fLaC", ".flac"))
SUFFIXES = (".mp3", ".wav", ".ogg", ".flac")


class AudioGenerationError(Exception):
    """An audio call that made nothing, worded for the agent to tell the user.

    ``billed`` is True when the request reached the provider and was not clearly
    refused (a timeout, a dropped connection, a 5xx, audio that isn't): MindsHub
    keeps the charge reserved, so the turn's call is spent.
    """

    def __init__(self, message: str, *, code: str, status_code: int | None = None, billed: bool = False):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.billed = billed


@dataclass(frozen=True)
class TurnAudioBudget:
    """What the running turn lets the pad's audio helpers do: `allowance` returns the
    calls still allowed (None when not offered), `take` counts one call that made audio."""

    allowance: Callable[[], "int | None"]
    take: Callable[[], None]
    spend_limited: Callable[[], bool] = lambda: False


_turn_audio: ContextVar[TurnAudioBudget | None] = ContextVar("anton_turn_audio", default=None)


def arm_turn_audio(budget: TurnAudioBudget | None) -> Token:
    return _turn_audio.set(budget)


def disarm_turn_audio(token: Token) -> None:
    _turn_audio.reset(token)


def current_turn_audio() -> TurnAudioBudget | None:
    return _turn_audio.get()


def profile_env_name(key: str, *, pad: bool = True) -> str:
    """``ANTON_SCRATCHPAD_AUDIO_MUSIC_MODEL`` (pad) or ``ANTON_AUDIO_MUSIC_MODEL`` for a profile key."""
    return ("ANTON_SCRATCHPAD_" if pad else "ANTON_") + key.upper()


def profile_from_env(env) -> dict[str, str]:
    """The audio settings an environment names, each left out when unset."""
    profile = {}
    for key in PROFILE_KEYS:
        value = str(env.get(profile_env_name(key)) or env.get(profile_env_name(key, pad=False)) or "").strip()
        if value:
            profile[key] = value
    return profile


def _text(value: object, name: str, cap: int) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is empty")
    if len(text) > cap:
        raise ValueError(f"{name} is {len(text)} characters; the most one call takes is {cap}. Split it.")
    return text


def _number(value: object, name: str, bounds: tuple[float, float]) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, not {value!r}") from None
    if not bounds[0] <= number <= bounds[1]:
        raise ValueError(f"{name} must be from {bounds[0]:g} to {bounds[1]:g}, not {number:g}")
    return number


def build_request(kind: str, *, model: str, prompt: str | None = None, seconds: float | None = None,
                  instrumental: bool = True, text: str | None = None, voice: str | None = None,
                  speed: float | None = None) -> dict[str, Any]:
    """The JSON body for one ``kind`` (music, sfx, voiceover) call. Raises ValueError."""
    if kind == "voiceover":
        if not voice:
            raise ValueError("no voice: pass voice= (an id from list_voices()); none is set in Settings")
        body: dict[str, Any] = {"model": model, "input": _text(text, "text", MAX_SPEECH_CHARS),
                                "voice": str(voice), "response_format": "mp3"}
        if speed is not None:
            body["speed"] = _number(speed, "speed", SPEEDS)
        return body
    bounds = MUSIC_SECONDS if kind == "music" else SFX_SECONDS
    body = {"model": model, "prompt": _text(prompt, "prompt", MAX_PROMPT_CHARS),
            "seconds": _number(seconds, "seconds", bounds)}
    # Music takes whole seconds; effects take tenths.
    body["seconds"] = int(round(body["seconds"])) if kind == "music" else round(body["seconds"], 1)
    if kind == "music":
        body["instrumental"] = bool(instrumental)
    return body


def audio_suffix(data: bytes) -> str | None:
    """The file type ``data`` is (".mp3", ".wav", ".ogg", ".flac"), or None."""
    return next((suffix for magic, suffix in _MAGIC if data.startswith(magic)), None)


def _error(resp, what: str, model: str) -> AudioGenerationError:
    status, message = resp.status_code, ""
    try:
        err = resp.json().get("error") or {}
        message = str(err.get("message") or "") if isinstance(err, dict) else str(err)
    except Exception:  # noqa: BLE001 - not JSON
        message = resp.text[:300] if hasattr(resp, "text") else ""
    said = f" The provider said: {message}" if message else ""
    if status == 404:
        return AudioGenerationError(f"The {what} model '{model}' or the audio API was not found at this endpoint "
                                    f"(HTTP 404), so nothing was made.{said}", code="model_not_found",
                                    status_code=status)
    if status == 429:
        return AudioGenerationError(f"The audio provider is rate limiting requests (HTTP 429), so nothing was "
                                    f"made.{said} Wait before trying again.", code="rate_limited", status_code=status)
    if status >= 500:
        return AudioGenerationError(f"The audio provider failed (HTTP {status}), so nothing was made.{said}",
                                    code="provider_error", status_code=status, billed=True)
    return AudioGenerationError(f"The {what} request was refused (HTTP {status}), so nothing was made.{said}",
                                code="refused", status_code=status)


def _client(verify: bool, timeout: float, transport: Any):
    import httpx2

    kwargs: dict[str, Any] = {"timeout": httpx2.Timeout(timeout, connect=15.0), "verify": verify}
    if transport is not None:
        kwargs["transport"] = transport
    return httpx2.Client(**kwargs)


def generate_audio(kind: str, body: dict[str, Any], *, base_url: str, api_key: str, verify: bool = True,
                   timeout: float = 240.0, transport: Any = None) -> bytes:
    """POST one ``kind`` call and return the audio bytes. Raises `AudioGenerationError`."""
    import httpx2

    from anton.minds_client import minds_v1_base

    what = {"sfx": "sound effect"}.get(kind, kind)
    with _client(verify, timeout, transport) as client:
        try:
            resp = client.post(f"{minds_v1_base(base_url)}/{KINDS[kind][1]}", json=body,
                               headers={"Authorization": f"Bearer {api_key}"})
        except (httpx2.ConnectError, httpx2.ConnectTimeout) as exc:  # never sent
            raise AudioGenerationError(f"Could not reach the audio provider ({type(exc).__name__}), so nothing "
                                       "was made.", code="connection_error") from exc
        except httpx2.TimeoutException as exc:
            raise AudioGenerationError(f"The {what} did not come back within {timeout:.0f} s, so nothing was "
                                       "saved; it may still be billed.", code="timeout", billed=True) from exc
        except httpx2.HTTPError as exc:
            raise AudioGenerationError(f"The connection to the audio provider dropped ({type(exc).__name__}), "
                                       "so nothing was saved; it may still be billed.", code="connection_error",
                                       billed=True) from exc
    if resp.status_code >= 400:
        raise _error(resp, what, str(body.get("model") or ""))
    if audio_suffix(resp.content) is None:
        raise AudioGenerationError(f"The {what} came back but is not audio.", code="no_audio", billed=True)
    return resp.content


def list_voices(*, base_url: str, api_key: str, verify: bool = True, transport: Any = None) -> list[dict]:
    """The voices speech takes: [{id, name, description, language, preview_url}]."""
    import httpx2

    from anton.minds_client import minds_v1_base

    with _client(verify, 30.0, transport) as client:
        try:
            resp = client.get(f"{minds_v1_base(base_url)}/audio/voices",
                              headers={"Authorization": f"Bearer {api_key}"})
        except httpx2.HTTPError as exc:
            raise AudioGenerationError(f"Could not reach the audio provider ({type(exc).__name__}).",
                                       code="connection_error") from exc
    if resp.status_code >= 400:
        raise _error(resp, "voice list", "")
    data = resp.json()
    rows = data if isinstance(data, list) else (data.get("data") or data.get("voices") or [])
    voices = []
    for row in rows:
        if not isinstance(row, dict) or not (row.get("id") or row.get("voice_id")):
            continue
        labels = row.get("labels") if isinstance(row.get("labels"), dict) else {}
        voices.append({
            "id": str(row.get("id") or row.get("voice_id")),
            "name": str(row.get("name") or ""),
            "description": str(row.get("description") or ", ".join(str(v) for v in labels.values()))[:200],
            "language": str(row.get("language") or labels.get("language") or ""),
            "preview_url": str(row.get("preview_url") or ""),
        })
    return voices


def audio_offer_note(profile: dict, calls: int) -> str:
    """One line for the agent's prompt: which audio helpers the pad offers and the turn's allowance."""
    offered = []
    if profile.get("audio_music_model"):
        offered.append(f"generate_music(prompt, seconds, instrumental=True, path=) ({profile['audio_music_model']})")
    if profile.get("audio_sfx_model"):
        offered.append(f"generate_sfx(prompt, seconds, path=) ({profile['audio_sfx_model']})")
    if profile.get("audio_voiceover_model"):
        voice = profile.get("voiceover_voice")
        default = f" (default: {profile.get('voiceover_voice_name') or voice}, id {voice!r})" if voice else ""
        offered.append(f"speak(text, voice=None, path=, speed=){default} and list_voices() "
                       f"({profile['audio_voiceover_model']})")
    return (f"Generated audio in the scratchpad: {'; '.join(offered)}. Each saves an audio file and returns its "
            f"path; this turn allows {calls} call(s) in all.")
