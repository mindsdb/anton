"""What differs between the operating systems the computer tool drives.

One tool, one gate and one prompt for every OS; only the words and keys an
OS truly names differently live here, in a small table per OS. The host
says which OS the bridge runs on (``ComputerConfig.platform``, the desktop
app's registered ``platform``); None is a Mac, as before Windows existed.
"""

from __future__ import annotations

from dataclasses import dataclass

DARWIN = "darwin"
WIN32 = "win32"
PLATFORMS = (DARWIN, WIN32)


def os_of(platform: str | None) -> str:
    """``darwin`` or ``win32``; None (and anything unknown) is a Mac."""
    return WIN32 if platform == WIN32 else DARWIN


@dataclass(frozen=True)
class Vocabulary:
    """The OS's words in the prompts and messages the model reads."""

    #: "the user's Mac" / "the user's PC".
    computer: str
    #: The shortcut modifier a model writes: cmd on a Mac, ctrl on Windows.
    mod: str
    #: The browser an ``open`` example names, as ``open`` finds it (on
    #: Windows the Start menu's name: "Edge" alone isn't found).
    browser: str
    #: What not to use to switch apps.
    launcher: str
    #: The app switcher shortcut.
    switcher: str
    #: The ``do`` example tasks.
    notes_task: str
    chat_app: str
    #: What ``open`` takes, in the planner's command list.
    open_note: str
    #: What a ``permission_missing`` refusal tells the model.
    permission_missing: str
    #: Whether the helper's own reason follows it: Windows' names the app run
    #: as administrator; a Mac's adds nothing to the permission it names.
    permission_reason: bool = False


VOCABULARY = {
    DARWIN: Vocabulary(
        computer="Mac",
        mod="cmd",
        browser="Safari",
        launcher="Spotlight",
        switcher="cmd+tab",
        notes_task="open Notes and start a note titled Groceries",
        chat_app="Messages",
        open_note='open or switch to an app or a folder; or open "https://…" or a "mailto:…" draft',
        permission_missing=(
            "macOS hasn't given the Cowork app Screen Recording or Accessibility permission. Tell the user to turn "
            "it on in System Settings → Privacy & Security, then ask again."
        ),
    ),
    WIN32: Vocabulary(
        computer="PC",
        mod="ctrl",
        browser="Microsoft Edge",
        launcher="the Start menu",
        switcher="alt+tab",
        notes_task="open Notepad and start a note titled Groceries",
        chat_app="Microsoft Teams",
        open_note=(
            'open or switch to an app by its Start menu name, or a folder in the home folder; or open "https://…" '
            'or a "mailto:…" draft'
        ),
        permission_missing=(
            "Windows won't let the Cowork app control that app: it is running as administrator. Don't try it another "
            "way. Tell the user to do that step themselves, or to restart the app without administrator rights, "
            "then ask again."
        ),
        permission_reason=True,
    ),
}


def vocabulary(platform: str | None) -> Vocabulary:
    return VOCABULARY[os_of(platform)]
