"""HTTP client for the Cowork desktop app's computer bridge (contract §1).

The bridge listens on 127.0.0.1 and checks the bearer key the app made for
this launch. Every call carries ``Authorization: Bearer <key>``; the key
never reaches a log, an error message or a system proxy (``trust_env`` is
off). Every answer is read into the models in ``models.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TypeVar

import httpx2 as httpx
from pydantic import BaseModel, ValidationError

from anton.core.computer.models import ActAnswer, ConfirmAnswer, ErrorBody, Health, Observation

logger = logging.getLogger(__name__)

#: Most calls answer at once; observe may wait up to its own timeout_ms.
REQUEST_TIMEOUT_S = 10.0
#: An /act batch runs at most 12 commands, a wait among them up to 10 s.
ACT_TIMEOUT_S = 35.0
#: /confirm blocks until the user answers. The clock runs out at countdown_s,
#: but hovering over the pill pauses it, so the call waits that long plus
#: this much; past it, the answer is no.
CONFIRM_GRACE_S = 120.0
#: Overlay calls only change what the user sees: never wait on them.
OVERLAY_TIMEOUT_S = 2.0

_Model = TypeVar("_Model", bound=BaseModel)


@dataclass
class ComputerError(Exception):
    """A non-2xx answer from the bridge, an answer it can't read, or none at all."""

    status: int
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def _error(response: httpx.Response) -> ComputerError:
    try:
        body = ErrorBody.model_validate_json(response.content)
    except ValidationError:
        return ComputerError(response.status_code, "http_error", response.text[:300])
    return ComputerError(response.status_code, body.error, body.message[:300])


class ComputerClient:
    def __init__(self, *, url: str, key: str, http: httpx.AsyncClient | None = None) -> None:
        self._base = url.rstrip("/")
        self._key = key
        # trust_env off: the launch key must never reach a system proxy.
        self._http = http or httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S, trust_env=False)
        self._owns_http = http is None

    def __repr__(self) -> str:
        return f"ComputerClient({self._base!r})"

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _request(self, method: str, path: str, *, json: dict | None = None, timeout: float = REQUEST_TIMEOUT_S) -> httpx.Response:
        try:
            response = await self._http.request(
                method, f"{self._base}{path}", json=json,
                headers={"Authorization": f"Bearer {self._key}"}, timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise ComputerError(0, "timeout", f"the computer bridge did not answer {path} in time") from exc
        except httpx.HTTPError as exc:
            raise ComputerError(0, "unreachable", f"the computer bridge did not answer ({type(exc).__name__})") from exc
        if response.status_code >= 400:
            raise _error(response)
        return response

    async def _read(self, model: type[_Model], method: str, path: str, *, json: dict | None = None, timeout: float = REQUEST_TIMEOUT_S) -> _Model:
        response = await self._request(method, path, json=json, timeout=timeout)
        try:
            answer = model.model_validate_json(response.content)
        except ValidationError as exc:
            raise ComputerError(
                response.status_code, "bad_response",
                f"the bridge's answer to {method} {path} is not the expected shape ({exc.error_count()} problems)",
            ) from exc
        if getattr(answer, "ok", True) is False:
            raise ComputerError(response.status_code, "bad_response", f"the bridge answered {path} with ok=false")
        return answer

    async def healthz(self) -> Health:
        return await self._read(Health, "GET", "/healthz")

    async def observe(
        self, *, elements: bool = True, max_edge: int = 1280, after_seq: int | None = None,
        timeout_ms: int | None = None, target_app: str | None = None, display: int | None = None,
        keep_stop: bool = False, skip_own: bool = False, text: bool = False, frame: bool = True,
    ) -> Observation:
        """``keep_stop`` (contract v1.3): report a pending stop and leave it
        pending, so the next ``/act`` is still refused. ``skip_own`` (v1.2):
        read the frontmost app that isn't the bridge's owner. ``text``
        (v1.5): add what the app's windows say, a terminal's last lines first
        (v1.7). ``frame`` off (v1.1): the element table alone. Each is sent
        only when it differs from the default, so an older bridge sees the
        request it always did."""
        body: dict = {"elements": elements, "max_edge": max_edge}
        for name, value in (("after_seq", after_seq), ("timeout_ms", timeout_ms), ("target_app", target_app), ("display", display)):
            if value is not None:
                body[name] = value
        for name, on in (("keep_stop", keep_stop), ("skip_own", skip_own), ("text", text)):
            if on:
                body[name] = True
        if not frame:
            body["frame"] = False
        wait_s = (timeout_ms or 0) / 1000
        return await self._read(Observation, "POST", "/observe", json=body, timeout=REQUEST_TIMEOUT_S + wait_s)

    async def act(self, *, frame_seq: int, table_id: str | None, commands: list[dict], confirmed: list[int] = ()) -> ActAnswer:
        body = {"frame_seq": frame_seq, "table_id": table_id, "commands": commands, "confirmed": list(confirmed)}
        return await self._read(ActAnswer, "POST", "/act", json=body, timeout=ACT_TIMEOUT_S)

    async def confirm(
        self, *, id: str, summary: str, detail: str = "", target: dict | None = None, countdown_s: int = 10,
    ) -> ConfirmAnswer:
        """Shows the pill and waits for the user. Only an explicit approve
        reads as yes; the caller counts any error, a timeout included, as no."""
        body = {"id": id, "summary": summary, "detail": detail, "target": target, "countdown_s": countdown_s}
        return await self._read(ConfirmAnswer, "POST", "/confirm", json=body, timeout=countdown_s + CONFIRM_GRACE_S)

    async def overlay(self, op: str, **fields) -> None:
        """Fire and forget: a failure only means the widget didn't update."""
        try:
            await self._request("POST", "/overlay", json={"op": op, **fields}, timeout=OVERLAY_TIMEOUT_S)
        except ComputerError as exc:
            logger.debug("computer overlay %s not shown (%s)", op, exc.code)

    async def stop(self) -> None:
        await self._request("POST", "/stop", json={})
