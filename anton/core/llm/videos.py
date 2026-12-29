"""Video generation through MindsHub's videos API (ENG-6075).

MindsHub serves an asynchronous videos API on the base URL and key anton
already sends its chat calls to:

- ``POST /v1/videos`` (JSON) starts a job and answers ``{"id", "status"}``;
- ``GET /v1/videos/{id}`` reports ``status`` (queued, in_progress, completed,
  failed) and, on failure, ``error: {code, message}``;
- ``GET /v1/videos/{id}/content`` returns the finished MP4.

A clip takes one to four minutes, so the caller polls every
`POLL_SECONDS`. The model is whatever the person configured
(ANTON_VIDEO_MODEL, or the host's setting): never a default here, because a
clip is billed by the second. Video is not covered by zero data retention, so
callers withhold it from an organization that has it.

Only the scratchpad's ``generate_video()`` calls this, from the pad
(`scratchpad_boot`); the host arms a per-turn allowance (`TurnVideoBudget`)
in clips and seconds, the way it arms the image allowance.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The role video calls are counted under.
VIDEO_ROLE = "video"

#: Clips and seconds one agent turn may generate, unless configured otherwise.
DEFAULT_MAX_VIDEO_CLIPS = 3
DEFAULT_MAX_VIDEO_SECONDS = 30

#: What the first model (and the API) accept.
RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
#: Output size of each ratio at 720p.
SIZES = {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (960, 720), "3:4": (720, 960),
         "1:1": (720, 720), "21:9": (1680, 720)}
MIN_SECONDS, MAX_SECONDS = 4, 30
OUTPUT_FPS = 24
MAX_REFERENCE_IMAGES = 20
MAX_REFERENCE_VIDEOS = 5
MAX_REFERENCE_AUDIOS = 5
#: Reference videos together, and each one's floor, in seconds.
MAX_REFERENCE_VIDEO_SECONDS = 30
MIN_REFERENCE_VIDEO_SECONDS = 4
MAX_REFERENCE_BYTES = 50 * 1024 * 1024
MODES = ("new", "continue", "edit")
MODERATION = ("auto", "low")
RESOLUTIONS = ("720p",)
#: A clip's length when neither the call nor the profile names one.
DEFAULT_SECONDS = 8
#: The person's video profile (the host's settings: duration, ratio,
#: resolution, moderation) as the pad's environment carries it. The pad reads
#: its own ANTON_SCRATCHPAD_VIDEO_* names first (a sandbox policy passes only
#: ANTON_SCRATCHPAD_*), then the ANTON_VIDEO_* names a host lays in itself.
PROFILE_KEYS = ("duration", "ratio", "resolution", "moderation")

POLL_SECONDS = 15.0
DEFAULT_TIMEOUT_SECONDS = 600.0
_DONE = {"completed", "succeeded"}
_FAILED = {"failed", "cancelled", "canceled", "expired"}

#: Known list prices in USD per second of output, by model id, for the note the
#: model reads. A model not listed is described as billed per second.
PRICES_PER_SECOND = {"muse-video-2.0": 0.08}


def cost_note(model: str) -> str:
    price = PRICES_PER_SECOND.get(model)
    return f"billed per second of output, about ${price:.2f} a second" if price else "billed per second of output"


class VideoGenerationError(Exception):
    """A video call that made no clip, worded for the agent to tell the user.

    ``code``: the provider's own, or one of ``bad_request``, ``timeout``,
    ``provider_error``, ``connection_error``, ``rate_limited``,
    ``model_not_found``, ``no_video``. ``billed`` is True when the job was
    accepted, so it may still be charged.
    """

    def __init__(self, message: str, *, code: str, status_code: int | None = None, billed: bool = False):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.billed = billed


@dataclass
class GeneratedVideo:
    data: bytes
    id: str
    model: str
    seconds: float
    ratio: str
    status: dict


# ── The turn's allowance, for the scratchpad ─────────────────────────


@dataclass(frozen=True)
class TurnVideoBudget:
    """What the running turn lets the pad's ``generate_video()`` do.

    `allowance` returns (clips, seconds) still allowed this turn, or None when
    the helper is not offered (no video model, zero data retention, or a
    runtime that does not speak the protocol). `take` counts one accepted
    request of that many seconds.
    """

    allowance: Callable[[], "tuple[int, int] | None"]
    take: Callable[[int], None]
    spend_limited: Callable[[], bool] = lambda: False


_turn_videos: ContextVar[TurnVideoBudget | None] = ContextVar("anton_turn_videos", default=None)


def arm_turn_videos(budget: TurnVideoBudget | None) -> Token:
    return _turn_videos.set(budget)


def disarm_turn_videos(token: Token) -> None:
    _turn_videos.reset(token)


def current_turn_videos() -> TurnVideoBudget | None:
    return _turn_videos.get()


# ── Arguments ────────────────────────────────────────────────────────


def normalize_ratio(value: object) -> str:
    text = str(value or "16:9").strip().replace("x", ":").replace("/", ":")
    if text not in RATIOS:
        raise ValueError(f"ratio must be one of {', '.join(RATIOS)}, not {value!r}")
    return text


def normalize_seconds(value: object) -> int:
    try:
        seconds = int(round(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"seconds must be a number from {MIN_SECONDS} to {MAX_SECONDS}, not {value!r}") from None
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ValueError(f"seconds must be from {MIN_SECONDS} to {MAX_SECONDS}, not {seconds}")
    return seconds


def profile_env_name(key: str, *, pad: bool = True) -> str:
    """``ANTON_SCRATCHPAD_VIDEO_RATIO`` (pad) or ``ANTON_VIDEO_RATIO`` for a profile key."""
    return ("ANTON_SCRATCHPAD_VIDEO_" if pad else "ANTON_VIDEO_") + key.upper()


def profile_from_env(env) -> dict[str, Any]:
    """The video profile an environment names: ``{duration, ratio, resolution,
    moderation}``, each left out when unset or not one the API takes."""
    profile: dict[str, Any] = {}
    for key in PROFILE_KEYS:
        raw = str(env.get(profile_env_name(key)) or env.get(profile_env_name(key, pad=False)) or "").strip()
        if not raw:
            continue
        try:
            if key == "duration":
                profile[key] = normalize_seconds(raw)
            elif key == "ratio":
                profile[key] = normalize_ratio(raw)
            elif key == "resolution" and raw in RESOLUTIONS:
                profile[key] = raw
            elif key == "moderation" and raw in MODERATION:
                profile[key] = raw
        except ValueError:
            continue
    return profile


def data_uri(path: str | Path, *, kind: str) -> str:
    """A file as a base64 data URI, refusing what is too large or not of `kind` (image/video/audio)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"reference {kind} not found: {p}")
    size = p.stat().st_size
    if size > MAX_REFERENCE_BYTES:
        raise ValueError(f"reference {kind} {p.name} is {size // (1024 * 1024)} MiB; the limit is "
                         f"{MAX_REFERENCE_BYTES // (1024 * 1024)} MiB")
    mime = mimetypes.guess_type(p.name)[0] or ""
    if p.suffix.lower() in (".m4a",):
        mime = "audio/mp4"
    if not mime.startswith(kind + "/"):
        raise ValueError(f"{p.name} is not a {kind} file ({mime or 'unknown type'})")
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def build_request(
    *,
    model: str,
    prompt: str,
    seconds: int,
    ratio: str,
    mode: str = "new",
    reference_images: list[str] | None = None,
    reference_videos: list[str] | None = None,
    reference_audios: list[str] | None = None,
    previous_video: str | None = None,
    moderation: str | None = None,
    resolution: str | None = None,
) -> dict[str, Any]:
    """The JSON body of ``POST /v1/videos``. References are data URIs (`data_uri`) or URLs.

    The length goes as both ``seconds`` and ``duration``: the API takes either.

    `mode` checks the inputs fit: "continue" needs `previous_video` (the
    output is only the new clip), "edit" needs at least one reference video
    (tag it in the prompt as @Video1). Prompts tag references in order:
    @Image1.., @Video1.., @Audio1...
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("no video model is configured")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("generate_video() needs a non-empty prompt")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    images, videos, audios = list(reference_images or []), list(reference_videos or []), list(reference_audios or [])
    if len(images) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"at most {MAX_REFERENCE_IMAGES} reference images, not {len(images)}")
    if len(videos) > MAX_REFERENCE_VIDEOS:
        raise ValueError(f"at most {MAX_REFERENCE_VIDEOS} reference videos, not {len(videos)}")
    if len(audios) > MAX_REFERENCE_AUDIOS:
        raise ValueError(f"at most {MAX_REFERENCE_AUDIOS} reference audios, not {len(audios)}")
    if mode == "continue" and not previous_video:
        raise ValueError("mode='continue' needs previous_video (the clip to continue)")
    if mode == "edit" and not videos:
        raise ValueError("mode='edit' needs a reference video (refer to it as @Video1 in the prompt)")
    if mode == "new" and previous_video:
        raise ValueError("previous_video is for mode='continue'")
    body: dict[str, Any] = {"model": model.strip(), "prompt": prompt, "seconds": seconds, "duration": seconds,
                            "ratio": ratio}
    if resolution is not None:
        if resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {', '.join(RESOLUTIONS)}, not {resolution!r}")
        body["resolution"] = resolution
    if images:
        body["reference_images"] = images
    if videos:
        body["reference_videos"] = videos
    if audios:
        body["reference_audios"] = audios
    if previous_video:
        body["previous_video"] = previous_video
    if moderation is not None:
        if moderation not in MODERATION:
            raise ValueError(f"moderation must be one of {', '.join(MODERATION)}, not {moderation!r}")
        body["moderation"] = moderation
    return body


# ── The call ─────────────────────────────────────────────────────────


def _error_from_response(resp, *, billed: bool, model: str) -> VideoGenerationError:
    status = resp.status_code
    code, message = "", ""
    try:
        err = resp.json().get("error") or {}
        if isinstance(err, dict):
            code, message = str(err.get("code") or ""), str(err.get("message") or "")
        elif isinstance(err, str):
            message = err
    except Exception:  # noqa: BLE001 - not JSON
        message = resp.text[:300] if hasattr(resp, "text") else ""
    said = f" The provider said: {message}" if message else ""
    if status == 404:
        return VideoGenerationError(f"The video model '{model}' or the videos API was not found at this "
                                    f"endpoint (HTTP 404), so no clip was made.{said}",
                                    code="model_not_found", status_code=status, billed=billed)
    if status == 429:
        return VideoGenerationError(f"The video provider is rate limiting requests (HTTP 429), so no clip was "
                                    f"made.{said} Wait before trying again, or tell the user.",
                                    code="rate_limited", status_code=status, billed=billed)
    if status >= 500:
        return VideoGenerationError(f"The video provider failed (HTTP {status}), so no clip was made.{said}",
                                    code="provider_error", status_code=status, billed=billed)
    return VideoGenerationError(f"The video request was rejected (HTTP {status}{', ' + code if code else ''}), "
                                f"so no clip was made.{said}", code=code or "bad_request",
                                status_code=status, billed=billed)


def generate_video(
    body: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    verify: bool = True,
    poll_seconds: float = POLL_SECONDS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    on_poll: Callable[[dict], None] | None = None,
    on_accepted: Callable[[dict], None] | None = None,
    transport: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> GeneratedVideo:
    """Start a job, poll until it finishes, download the MP4. Blocking.

    `on_accepted(job)` runs once the provider accepted the job (it may bill
    from then on); `on_poll(status)` after each poll, for progress. Raises
    `VideoGenerationError` with a message to relay.
    """
    import httpx2

    from anton.minds_client import minds_v1_base

    root = minds_v1_base(base_url)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    kwargs: dict[str, Any] = {"timeout": httpx2.Timeout(60.0, connect=15.0), "verify": verify}
    if transport is not None:
        kwargs["transport"] = transport
    model = str(body.get("model") or "")
    with httpx2.Client(**kwargs) as client:
        try:
            resp = client.post(f"{root}/videos", json=body, headers=headers)
        except httpx2.HTTPError as exc:
            raise VideoGenerationError(f"Could not reach the video provider ({type(exc).__name__}), so no clip "
                                       "was made.", code="connection_error") from exc
        if resp.status_code >= 400:
            raise _error_from_response(resp, billed=False, model=model)
        job = resp.json()
        job_id = job.get("id")
        if not job_id:
            raise VideoGenerationError("The video provider answered without a job id, so no clip was made.",
                                       code="no_video")
        if on_accepted:
            on_accepted(job)
        deadline = time.monotonic() + timeout
        status = job
        while str(status.get("status", "")).lower() not in _DONE:
            state = str(status.get("status", "")).lower()
            if state in _FAILED:
                err = status.get("error") or {}
                msg = err.get("message") if isinstance(err, dict) else str(err)
                code = (err.get("code") if isinstance(err, dict) else None) or "provider_error"
                raise VideoGenerationError(f"The video job {job_id} {state}: {msg or 'no reason given'}. "
                                           "Tell the user.", code=str(code), billed=True)
            if time.monotonic() >= deadline:
                raise VideoGenerationError(
                    f"The video job {job_id} did not finish within {timeout:.0f} s. It may still finish and be "
                    "billed; say so to the user rather than starting another.", code="timeout", billed=True)
            sleep(poll_seconds)
            try:
                resp = client.get(f"{root}/videos/{job_id}", headers=headers)
            except httpx2.HTTPError:
                continue  # a dropped poll is retried at the next interval
            if resp.status_code >= 400:
                if resp.status_code >= 500 or resp.status_code == 429:
                    continue
                raise _error_from_response(resp, billed=True, model=model)
            status = resp.json()
            if on_poll:
                on_poll(status)
        try:
            content = client.get(f"{root}/videos/{job_id}/content", headers=headers,
                                 timeout=httpx2.Timeout(300.0, connect=15.0))
        except httpx2.HTTPError as exc:
            raise VideoGenerationError(f"The clip {job_id} finished but could not be downloaded "
                                       f"({type(exc).__name__}).", code="connection_error", billed=True) from exc
        if content.status_code >= 400:
            raise _error_from_response(content, billed=True, model=model)
        data = content.content
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise VideoGenerationError(f"The clip {job_id} came back but is not an MP4.", code="no_video", billed=True)
    seconds = float(status.get("seconds") or body.get("seconds") or 0)
    return GeneratedVideo(data=data, id=str(job_id), model=str(status.get("model") or model), seconds=seconds,
                          ratio=str(body.get("ratio")), status=status)


def video_offer_note(model: str, clips: int, seconds: int) -> str:
    """One line for the agent's prompt: what the pad's generate_video() can do this turn."""
    return (f"generate_video(prompt, seconds=, ratio=, ...) makes a {MIN_SECONDS}-{MAX_SECONDS} s clip with "
            f"{model} ({OUTPUT_FPS} fps H.264 with audio, 720p, ratios {'/'.join(RATIOS)}; 1-4 min each; "
            f"{cost_note(model)}). This turn allows {clips} clip(s) and {seconds} s in total.")


__all__ = [
    "VIDEO_ROLE", "DEFAULT_MAX_VIDEO_CLIPS", "DEFAULT_MAX_VIDEO_SECONDS", "RATIOS", "SIZES", "MIN_SECONDS",
    "MAX_SECONDS", "OUTPUT_FPS", "MODES", "MODERATION", "RESOLUTIONS", "DEFAULT_SECONDS", "PROFILE_KEYS",
    "profile_env_name", "profile_from_env", "PRICES_PER_SECOND", "cost_note", "VideoGenerationError", "GeneratedVideo",
    "TurnVideoBudget", "arm_turn_videos", "disarm_turn_videos", "current_turn_videos", "normalize_ratio",
    "normalize_seconds", "data_uri", "build_request", "generate_video", "video_offer_note",
]
