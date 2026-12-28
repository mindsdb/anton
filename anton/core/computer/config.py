from __future__ import annotations

import re
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, SecretStr, field_validator, model_validator

from anton.core.browser.config import LOOPBACK_HOST, DecisionsProxy, DecisionsTarget
from anton.core.computer.per_os import PLATFORMS

#: The bridge protocol version this anton speaks (contract §0).
PROTOCOL_VERSION = 1

#: A bridge key is a bearer header value: visible ASCII, no spaces.
_TOKEN = re.compile(r"[\x21-\x7e]+")


class ComputerConfig(BaseModel):
    """Where the Cowork desktop app's computer bridge listens, and its key.

    The bridge is Electron main's loopback HTTP server (contract §1): ``url``
    is exactly ``http://127.0.0.1:<port>`` and ``key`` is the bearer the app
    made for this launch. Only a host builds one, in its own process, from
    the runtime credential the desktop app registered (contract §2); it never
    comes from a dict, a turn request, a setting or the environment, so it
    has no ``from_dict``.

    ``decisions`` is the decision model the gate's risk check and the ``do``
    loop's ``step_done`` question go to: the same target the host resolves
    for the browser (``BrowserConfig.decisions``), the organization's own
    model or Jev on MindsHub, with its key. ``decisions_proxy`` is that model
    reached through the host with the session's MindsHub credential
    (``BrowserConfig.decisions_proxy``). With neither, no decision endpoint
    is called: every line that needs a risk score asks the user, and
    ``do`` takes the planner's own ``done``.

    ``confirmations`` off turns the gate's score and floor confirmations into
    allows. Deny rules and the always-confirm shortcuts (quit, close, delete,
    send, multi-line text, starting another agent) still hold, and so do the
    floors of the kinds ``ask_before_*`` turns on.

    ``platform`` is the OS the bridge runs on, as the desktop app registered
    it (contract §2): ``"darwin"`` or ``"win32"``. None is a Mac, as before
    Windows existed. It picks the OS's words in the prompts, its shortcut
    keys and its chord rules in the gate (``per_os.py``); the tool, the gate
    and the loop are the same on every OS.

    Validation errors never echo the input and ``repr`` masks the key, so a
    refused config can be logged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    url: str
    key: SecretStr
    version: int = PROTOCOL_VERSION
    decisions: DecisionsTarget | None = None
    decisions_proxy: DecisionsProxy | None = None
    confirmations: bool = True
    #: The user's "Ask before" switches (cowork-server's
    #: ``computer_ask_before_delete``, ``_buy`` and ``_send``). True: that
    #: kind's risky names and shortcuts always ask, even with confirmations
    #: off. False: the kind is left to the decider's score. None: as before
    #: the switches existed (asks unless confirmations are off; the send
    #: shortcuts always ask). Delete asks unless explicitly False.
    ask_before_delete: bool | None = True
    ask_before_buy: bool | None = None
    ask_before_send: bool | None = None
    platform: str | None = None

    def ask_before(self) -> dict[str, bool | None]:
        """The switches by risk kind, as ``Gate(ask_before=...)`` takes them."""
        return {"delete": self.ask_before_delete is not False, "buy": self.ask_before_buy, "send": self.ask_before_send}

    @field_validator("url", mode="before")
    @classmethod
    def _without_trailing_slash(cls, value: object) -> object:
        return value.rstrip("/") if isinstance(value, str) else value

    @field_validator("key")
    @classmethod
    def _key_is_a_token(cls, value: SecretStr) -> SecretStr:
        if not _TOKEN.fullmatch(value.get_secret_value()):
            raise ValueError("the bridge needs its launch key: visible ASCII, no spaces")
        return value

    @field_validator("platform")
    @classmethod
    def _platform_is_known(cls, value: str | None) -> str | None:
        if value is not None and value not in PLATFORMS:
            raise ValueError(f"the computer bridge's platform must be one of {', '.join(PLATFORMS)}")
        return value

    @field_validator("version")
    @classmethod
    def _version_is_known(cls, value: int) -> int:
        if value != PROTOCOL_VERSION:
            raise ValueError(f"this anton speaks computer bridge protocol {PROTOCOL_VERSION}")
        return value

    @model_validator(mode="after")
    def _loopback_only(self) -> ComputerConfig:
        url = urlsplit(self.url)
        try:
            port = url.port
        except ValueError:
            port = None
        if url.scheme != "http" or url.hostname != LOOPBACK_HOST or not port or self.url != f"http://{LOOPBACK_HOST}:{port}":
            raise ValueError(f"the computer bridge's url must be exactly http://{LOOPBACK_HOST}:<port>")
        return self
