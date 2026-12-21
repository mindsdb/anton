"""The computer bridge's answers as typed models (contract §1).

The JSON files in ``tests/fixtures/computer-contract`` pin these shapes, and
the cowork-server and cowork desktop repos keep byte-identical copies. A
field the bridge adds that is not listed here is ignored; a field listed
without a default that the bridge leaves out makes the answer unreadable,
and the client reports that as ``bad_response``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


#: A terminal's output area's role, and its text lines' path (contract v1.7).
TERMINAL_ROLE = "terminal"


class _Answer(BaseModel):
    model_config = ConfigDict(frozen=True)


class Permissions(_Answer):
    screen: bool = False
    accessibility: bool = False
    microphone: bool = False


class Display(_Answer):
    id: int
    x: float
    y: float
    width_pt: float
    height_pt: float
    scale: float = 1
    main: bool = False


class Health(_Answer):
    ok: bool
    version: int
    helper: Literal["ready", "starting", "missing", "crashed"]
    permissions: Permissions = Permissions()
    displays: list[Display] = []
    busy: bool = False


class Frame(_Answer):
    """One screenshot. Coordinates are frame pixels, origin top-left."""

    seq: int
    captured_at: float
    width: int
    height: int
    display: int
    changed: bool = True
    changed_rect: list[int] | None = None
    #: None for an elements-only observe (contract v1.1, ``frame: false``).
    jpeg_b64: str | None = None


class Element(_Answer):
    """One accessibility element; ``x``/``y`` are its centre in frame pixels.
    Role, name, value and dialog come from the target app: untrusted text."""

    n: int
    role: str
    name: str | None = None
    value: str | None = None
    enabled: bool = True
    layer: str | None = None
    dialog: str | None = None
    x: int
    y: int
    w: int = 0
    h: int = 0
    secure: bool = False
    #: Where it sits: the named containers above it, outermost first, the
    #: last three joined by " > " (contract v1.1). Untrusted text too.
    path: str = ""

    def contains(self, x: int, y: int) -> bool:
        return abs(x - self.x) * 2 <= self.w and abs(y - self.y) * 2 <= self.h


class TextLine(_Answer):
    text: str
    path: str = ""


class ElementsText(_Answer):
    """What the app's windows say (contract v1.5, ``observe`` with ``text: true``):
    static text in reading order, never a field's value. Untrusted text."""

    lines: list[TextLine] = []
    cut: bool = False


class Elements(_Answer):
    table_id: str
    truncated: bool = False
    app: str | None = None
    bundle: str | None = None
    pid: int | None = None
    items: list[Element] = []
    #: Only when the observe asked for ``text`` (contract v1.5): anton asks
    #: for a terminal's, whose output is the one field a read carries (v1.7).
    text: ElementsText | None = None
    #: Why the app can't be read or acted on, when it can't: ``"elevated"``,
    #: an app running as administrator on Windows (ENG-5822).
    blocked: str | None = None
    #: The titles of the app's other windows (contract v1.7): only the
    #: focused window is read, these are named, never read. Untrusted text.
    other_windows: list[str] = []

    def terminal(self) -> Element | None:
        """The terminal's output area (contract v1.7), read only, when the app is a terminal."""
        return next((el for el in self.items if (el.role or "").lower() == TERMINAL_ROLE), None)

    def terminal_lines(self) -> list[str]:
        """The terminal's last lines, oldest first, as the desktop masked them."""
        if self.text is None:
            return []
        return [line.text for line in self.text.lines if line.path == TERMINAL_ROLE]

    def get(self, n: int) -> Element | None:
        return next((el for el in self.items if el.n == n), None)

    def at(self, x: int, y: int) -> Element | None:
        """The smallest element whose box holds the point, or None."""
        hits = [el for el in self.items if el.w > 0 and el.h > 0 and el.contains(x, y)]
        return min(hits, key=lambda el: el.w * el.h) if hits else None


class App(_Answer):
    app: str | None = None
    bundle: str | None = None
    pid: int | None = None


class Point(_Answer):
    x: int
    y: int


class FramesHeld(_Answer):
    reason: str
    since: float = 0.0


class Observation(_Answer):
    ok: bool = True
    frame: Frame | None = None
    elements: Elements | None = None
    frontmost: App | None = None
    pointer: Point | None = None
    frames_held: FramesHeld | None = None
    #: The stop the user made (Esc twice, taking over, /stop) that was
    #: pending when this observe began; this observe cleared it.
    stopped: Literal["escape", "user_input", "stop_request"] | None = None


class CommandResult(_Answer):
    i: int
    ok: bool
    via: str | None = None
    observed: dict | None = None
    at: float | None = None
    error: str | None = None
    message: str | None = None


class ActAnswer(_Answer):
    ok: bool = True
    results: list[CommandResult] = []
    stopped: Literal["escape", "user_input", "stop_request"] | None = None
    last_seq: int | None = None


class ConfirmAnswer(_Answer):
    ok: bool = True
    approved: bool = False
    reason: str = ""


class ErrorBody(_Answer):
    ok: bool = False
    error: str
    message: str = ""
