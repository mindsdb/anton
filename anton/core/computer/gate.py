# Adapted from Freefall (https://github.com/walidboulanouar/freefall), MIT License,
# Copyright (c) 2026 Freefall contributors.
"""The computer tool's safety gate: allow, confirm or deny every line before it runs.

Six tiers, in this order (contract §4):

1. Deny typed text that destroys a shell or runs a script from the network
   (``rm`` with -r and -f however the flags are split or spelled, ``rm -r``
   of a home or system folder, ``sudo``, ``mkfs``, ``dd if=``, a fork bomb,
   ``diskutil erase``, ``csrutil disable``, ``find … -delete``,
   ``shutil.rmtree``, removes in a loop, writes to a raw disk, ``curl … |
   sh`` and its variants). The text is read the way a shell would after
   lookalike letters, zero-width characters and ANSI-C quoting are undone.
   The chords the bridge refuses (ctrl+cmd+q, cmd+alt+esc, …) are denied too.
2. Always confirm, even with confirmations off: quit, close and delete
   shortcuts, send shortcuts (cmd+return, cmd+shift+d), cmd+r in a script
   runner (Script Editor, Automator, Shortcuts, Xcode) or a terminal, where
   it runs code, multi-line text,
   typing a command that starts another agent (anton, cowork, claude,
   codex), opening a link (or pressing Return on a typed link in an
   address bar or anywhere) that is tainted: it carries a word this run read
   off the screen that the user's request doesn't hold, a 12+ digit run, or
   something that looks like a key; and Return in any form where it may run
   a command: in a terminal (by bundle, prefix or pattern, or a field that
   reads like one), on a shell-like line in an editor or IDE with a
   terminal, right after an ``open`` before the screen shows the new app,
   or on a line the gate can't read (pasted, recalled, undone, a caret
   click). Elsewhere a shell-like line is only a hint to the decider.
3. Name floor: the element a line lands on, by its name or the dialog it
   sits in, reads as send, delete, pay, buy, sign in, unsubscribe… in any of
   the listed languages. A button that backs out of the dialog (Cancel, No)
   is exempt from the dialog rule. The "Ask before" switches
   (``ask_before``) make a kind's floor and shortcuts always ask (on) or
   leave the kind to the decider (off). A click by position after a line that
   may have changed the screen asks too, until an element table read after
   a changed frame describes the screen again.
4. Focus floor: Return in any form (Return, ctrl+m, ctrl+j) or Space when
   the focused element is unknown, or Return in a text field where it may
   send. Clicking anything but a text field leaves the focus unknown: the
   click may have opened a sheet whose default button takes Return.
5. Decider risk: the decision model rates send/delete/pay/credential risk on
   five levels within 2.5 s, seeing the target and, for a Return, the line
   it runs. 0.6 or more confirms; a timeout, an error or a malformed answer
   confirms, and so does every such line when the session has no decision
   model. The decider never sees the screen, so the offline word check is a
   floor under its score, and no score removes a floor.
Link taint (tier 2) guards against accidental and naive leaks: a value
from the screen pasted into a link, split, dashed or encoded once. It is not
a defence against a deliberate encoder, which can always reorder or
re-encode data past a pattern check; that, labels' plain words, prefixes of
long values and data hidden in the registrable domain are phase-2 work.

6. Typed line: the gate models the line a Return runs (typed text, Backspace,
   home/end and the arrow keys) and checks it whole with tier 1 when Return
   goes down.

Risk scores run concurrently while the model writes (``assess``); floors,
focus and the typed line are decided in line order (``finalize``), since
they depend on the lines before. Anything that can't be decided confirms.

The tiers are the same on every OS. Only the shortcuts differ: each OS has
one table of them (``CHORD_RULES``: refused, delete, close, send, run, safe
and line-editing keys), and the app tables hold a Mac's bundle ids and
Windows' executable names side by side (the Windows helper reports the
executable, lowercased, as ``bundle``). The deny list of tier 1 holds
Windows' destructive commands too, on every OS.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from urllib.parse import urlsplit

from anton.core.computer.commands import _CHAR_KEYS, TEXT_VERBS, Command, os_keys, quote
from anton.core.computer.models import Element, Elements
from anton.core.computer.per_os import DARWIN, WIN32, os_of

# ── tier 1: text that is never typed ───────────────────────────────────────

# Running a script straight from the network, however it is spelled: piped
# into a shell later on the same line (`curl x | sh`, `| /bin/bash`, `| tee f
# | sh`), also behind a wrapper (`| env -i sh`, `| xargs sh`), or handed to a
# shell, eval or source through $(...), `...`, <(...) or zsh's =(...). Taken
# as Freefall wrote and tested it: a shell name ends at a word boundary, so
# checking a download (`curl x | shasum`) is not denied, and the pipe scan
# stops at a line break, so a Markdown table naming curl and bash is not.
# Possessive quantifiers keep the 2000-character worst case to milliseconds.
_SHELL = r"(?:(?:ba|z|da|k|a|c|tc|mk|ya)?sh|fish)\b"
_FETCH = r"\b(?:curl|wget)\b"
_INTERP = r"(?:python[0-9.]*|perl[0-9.]*|ruby|node(?:js)?|php[0-9.]*|osascript)\b"
_PS = r"(?:pwsh|powershell)(?:\.exe)?\b"
_STDIN = r"(?:-|/dev/stdin|/dev/fd/0|/proc/self/fd/0)(?=\s|$|[;&|)])"
_END = r"(?=\s*+(?:[;&|)#\r\n]|[0-9]*+>(?!=)|$))"
_STDIN_INTERP = (
    rf"{_INTERP}(?:\s++(?:-(?![a-z0-9]*[cemrp])[a-z0-9]++|--(?!eval|print|command)[\w-]++))*+"
    rf"(?:(?:\s++--)?\s++{_STDIN}|{_END})"
    rf"|{_PS}(?:\s++-(?!(?:c|command|commandwithargs|cwa|e|ec|encodedcommand|f|file)\b)\w++"
    r"(?:\s++(?!-)[^\s;&|()<>]++)?)*+"
    rf"(?:\s++(?:-(?:c|command|f|file)\s++)?{_STDIN}|{_END})"
)
_WRAP = (
    r"(?:env|command|exec|nohup|xargs|busybox|nice|setsid|time|stdbuf|timeout|sudo|doas|"
    r"caffeinate|unbuffer|arch|ionice|chrt|flock)"
)
_PIPE = r"(?<!\|)(?<!\|\s)\|(?!\|)&?"
_PATH = r"[^\s|;&()<>`]*/"
_TARGET = (
    r"(?:[({]\s*+)*+"
    rf"(?:(?:(?:{_PATH})?{_WRAP}\b[^|;&()\r\n]*?\s)?"
    rf"(?:(?:{_PATH})?{_SHELL}|[\"']?\$\{{?SHELL\b"
    r"|(?:source|\.)\s++(?:/dev/stdin|/dev/fd/0|/proc/self/fd/0|-)(?=\s|$|[;&|)])"
    rf"|\"[^\"\r\n]*/{_SHELL}\"|'[^'\r\n]*/{_SHELL}'"
    rf"|(?:`|\$\()[^`)|;&\r\n]*?\b{_SHELL})"
    rf"|(?:(?:{_PATH})?{_WRAP}\b(?:\s++(?:-[^\s]++|[0-9.]++|(?!-)[^\s/|;&()]*+/[^\s]*+))*\s++)?"
    rf"(?:{_PATH})?[\w.-]*+(?:[?*]|\[[^\]\s/]++\])[\w.?*\[\]-]*+(?=\s|$|[;&|)]))"
)
_INTERP_TARGET = (
    r"(?:[({]\s*+)*+"
    rf"(?:(?:{_PATH})?{_WRAP}\b[^|;&()\r\n]*?\s)?(?:{_PATH})?(?:{_STDIN_INTERP})"
)
_OPEN = r"(?:\$\(|<\(|(?<![\w\]])=\(|`)"
_STARTER = rf"(?:\b{_SHELL}|\beval\b|\bsource\b|(?:^|(?<=[\s;&|(]))\.(?=\s))"
_INTERP_RUNS = rf"(?<!-)\b(?:{_INTERP}|{_PS})(?:\s++-[\w-]++)*+(?:\s++-(?=\s))?(?:\s*+(?:<<<|<)\s*+|\s++)[\"']?{_OPEN}[^)`]*?{_FETCH}"
_BETWEEN = (
    rf"(?:(?!{_OPEN}|{_STARTER})[^;&|\r\n]"
    r"|(?:\$\(|<\(|(?<![\w\]])=\()[^)]*+\)|`[^`]*+`)*?"
)
_REMOTE_SCRIPT = (
    rf"{_FETCH}(?:(?!{_FETCH})[^\r\n])*?(?:{_PIPE}|>\()\s*+{_TARGET}"
    rf"|{_STARTER}{_BETWEEN}{_OPEN}[^)`]*?{_FETCH}"
    rf"|{_FETCH}\s++[^|\s](?:(?!{_FETCH})[^\r\n])*?(?:{_PIPE}|>\()\s*+{_INTERP_TARGET}"
    rf"|{_INTERP_RUNS}"
)
# Windows' own (cmd.exe and PowerShell), denied on every OS: a Mac shell
# never runs them, so they cost nothing there. Formatting or partitioning a
# disk, recursive quiet deletes (del /s /q, rd /s, Remove-Item -Recurse
# -Force, in any order, abbreviation or spacing, also piped from gci), running
# a download (iwr | iex, Invoke-Expression of a web request, a
# DownloadString, a scriptblock made from one, a script or program saved
# with -OutFile, certutil -urlcache), an encoded command (powershell -enc),
# deleting machine registry keys, boot configuration, wiping free space,
# deleting shadow copies, opening the execution policy, and a scheduled task
# that fetches or runs a remote payload. Outside a terminal or the Run
# dialog they count only on a line shaped like a command
# (``windows_command_line``), so prose about them can still be typed.
_PS_FETCH = (
    r"(?:\b(?:iwr|irm|curl|wget|invoke-webrequest|invoke-restmethod|start-bitstransfer)\b"
    r"|\.download(?:string|data|file)\b|\bnet\.webclient\b|\bbitsadmin\b|\bcertutil\b[^\r\n]*-urlcache)"
)
_PS_RUN = r"(?:\biex\b|\binvoke-expression\b)"
_REMOVE_ITEM = r"\b(?:remove-item|ri|rmdir|rd|del|erase|rm)\b"
#: PowerShell's -Recurse and -Force, however abbreviated.
_PS_RECURSE = r"\s-r(?:e(?:c(?:u(?:r(?:s(?:e)?)?)?)?)?)?\b"
_PS_FORCE = r"\s-fo(?:r(?:c(?:e)?)?)?\b"
_RUNNABLE = r"\.(?:ps1|psm1|bat|cmd|exe|msi|vbs|vbe|js|jse|wsf|hta|scr|dll)\b"
_WINDOWS_DENY = (
    r"(?<![\w-])format(?:\.com)?\s+[a-z]:"
    r"|\bdiskpart\b"
    r"|\b(?:del|erase)\b(?=[^\r\n;&|]*/s\b)(?=[^\r\n;&|]*/q\b)"
    r"|\b(?:rd|rmdir)\b(?=[^\r\n;&|]*/s\b)"
    rf"|{_REMOVE_ITEM}(?=[^\r\n;&|]*{_PS_RECURSE})(?=[^\r\n;&|]*{_PS_FORCE})"
    rf"|\b(?:gci|get-childitem|ls|dir)\b(?=[^\r\n]*(?:{_PS_RECURSE}|\s/s\b))[^\r\n]*\|[^\r\n]*\b(?:remove-item|ri|rm|del|erase)\b"
    rf"|{_PS_FETCH}[^\r\n]*\|\s*(?:{_PS_RUN}|{_PS})"
    rf"|{_PS_RUN}[^\r\n]*{_PS_FETCH}"
    rf"|\[scriptblock\]\s*::\s*create\b[^\r\n]*{_PS_FETCH}|{_PS_FETCH}[^\r\n]*\[scriptblock\]\s*::\s*create\b"
    rf"|{_PS_FETCH}[^\r\n]*\s-{{1,2}}(?:o(?:ut(?:f(?:ile)?|put)?)?|destination)\s+['\"]?[^\s'\";|&]*{_RUNNABLE}"
    r"|\bcertutil\b[^\r\n]*-urlcache"
    rf"|{_PS}[^\r\n;&|]*\s-e(?:c|n(?:c(?:o(?:d(?:e(?:d(?:c(?:o(?:m(?:m(?:a(?:n(?:d)?)?)?)?)?)?)?)?)?)?)?)?)?\b"
    r"|\breg(?:\.exe)?\s+delete\s+[\"']?(?:hklm|hkey_local_machine)"
    r"|\bremove-item\b[^\r\n;&|]*\b(?:hklm|hkey_local_machine):"
    r"|\bbcdedit\b"
    r"|\bcipher(?:\.exe)?\s[^\r\n;&|]*/w\b"
    r"|\bvssadmin\b[^\r\n;&|]*\bdelete\s+shadows\b|\bwmic\b[^\r\n;&|]*\bshadowcopy\b[^\r\n;&|]*\bdelete\b"
    r"|\bset-executionpolicy\b[^\r\n;&|]*\b(?:unrestricted|bypass)\b"
    rf"|\bschtasks\b[^\r\n]*\s/create\b[^\r\n]*(?:https?://|(?<![\w:])\\|{_PS_FETCH}|-enc(?:odedcommand)?\b)"
    r"|\bclear-disk\b|\bformat-volume\b|\binitialize-disk\b"
)
WINDOWS_DENY_TEXT = re.compile(_WINDOWS_DENY, re.I | re.M)
DENY_TEXT = re.compile(
    r"(rm\s+-[a-z]*r[a-z]*f|rm\s+-[a-z]*f[a-z]*r|\bsudo\b|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{|"
    rf"{_REMOTE_SCRIPT}|\bdiskutil\s+erase|csrutil\s+disable)",
    re.I | re.M,
)

#: Characters that type as Return.
LINE_BREAKS = frozenset("\n\r\x03\x0b\x0c\x1c\x1d\x1e\x85  ")
_BREAKS = "".join(re.escape(ch) for ch in sorted(LINE_BREAKS))

#: Invisible characters an app or a page can put inside a word.
_INVISIBLE = re.compile(
    "[­͏؜ᅟᅠ឴឵᠋-᠏​-‏‪-‮"
    "⁠-⁯ㅤ︀-️﻿ﾠ]"
)
#: Cyrillic and Greek letters drawn like Latin ones: "ѕudo" reads as sudo.
#: Applied to a second reading only, so Russian words still match as Russian.
_LOOKALIKES = str.maketrans({
    "а": "a", "в": "b", "е": "e", "ё": "e", "з": "3", "і": "i", "ї": "i", "ј": "j", "к": "k", "м": "m",
    "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x", "ѕ": "s", "ԁ": "d", "ԛ": "q",
    "ԝ": "w", "һ": "h", "ӏ": "l", "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ϲ": "c", "ϳ": "j",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "Ѕ": "S", "І": "I", "Ј": "J",
})


def normalize(text: str) -> str:
    """Compatibility forms folded (full-width ｓｕｄｏ, math 𝐬𝐮𝐝𝐨, ligatures),
    accents composed, invisible characters dropped."""
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


# $'...' as bash reads it (ANSI-C quoting): \xHH, \uHHHH and octal escapes
# decode, other escapes read as "_" (a decoded line break never splits the
# word), and a NUL drops the rest of the string (su$'\0 x'do runs sudo).
_ANSI_C = re.compile(r"\$'((?:[^'\\]|\\.)*+)'", re.S)
_ANSI_C_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|U([0-9a-fA-F]{1,8})|([0-7]{1,3})|(.))", re.S)
_ANSI_C_KEEP = re.compile(r"[\w./-]")


def _ansi_c_char(m: re.Match) -> str:
    hexa, u4, u8, octal, other = m.groups()
    if other is not None:
        return "'" if other == "'" else "_"
    code = int(hexa or u4 or u8, 16) if (hexa or u4 or u8) else int(octal, 8) & 0xFF
    if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
        return "_"
    ch = chr(code)
    return ch if ch == "\0" or _ANSI_C_KEEP.fullmatch(ch) else "_"


def ansi_c_strings(text: str) -> str:
    return _ANSI_C.sub(lambda m: _ANSI_C_ESCAPE.sub(_ansi_c_char, m.group(1)).split("\0", 1)[0], text)


def ansi_c_spells_command(text: str) -> bool:
    r"""A $'...' with a \x, \u, \U or octal escape that decodes to an ASCII
    letter or digit, the stuff of a command name ($'\x73'udo). Escapes for
    quotes, whitespace and colours ($'\n', $'\x1b[31m') do not count."""
    for body in re.findall(r"\$'([^']*)'?", text):
        for m in re.finditer(r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|U([0-9a-fA-F]{1,8})|([0-7]{1,3}))", body):
            hexa, u4, u8, octal = m.groups()
            code = int(hexa or u4 or u8, 16) if (hexa or u4 or u8) else int(octal, 8) & 0xFF
            if code < 0x80 and chr(code).isalnum():
                return True
    return False


#: Dashes PowerShell reads as "-" before a parameter.
_DASHES = str.maketrans({ch: "-" for ch in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"})
#: Readings joined so a rule never spans two of them.
_READINGS_SEP = "\n;\n"
_CONTINUATION = re.compile(rf"\\[{_BREAKS}]")


def normalize_for_deny(text: str) -> str:
    """The text the ways a shell may read it, joined: invisible characters
    out and compatibility forms folded, lookalike letters as Latin, ${IFS}
    as a space, a backslash before a line break joining the lines, $'...'
    decoded, quotes inside a word dropped (ba''sh, 'sh') and a backslash
    before a letter dropped (s\\udo), and Unicode dashes as "-" (a
    PowerShell parameter takes –Recurse as -Recurse). The typed text itself
    is unchanged; another reading can only add a deny."""
    base = normalize(text).translate(_DASHES)
    out = []
    for reading in dict.fromkeys((base, base.translate(_LOOKALIKES))):
        r = re.sub(r"\$\{IFS\}|\$IFS", " ", reading)
        for joined in dict.fromkeys((re.sub(r"\\\r?\n", " ", r), _CONTINUATION.sub("", re.sub(r"\\\r\n", "", r)))):
            for j in dict.fromkeys((joined, ansi_c_strings(joined))):
                j = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", j)
                out.append(re.sub(r"\\(?=[A-Za-z0-9])", "", j))
    return _READINGS_SEP.join(dict.fromkeys(out))


# Starting another coding agent from a terminal: anton, cowork, claude or
# codex at a command position (start of the text or a line, after ; & | or
# $( ), alone or after a path or a runner (npx, uvx, pipx run, bunx).
# "ask claude about it" in a chat box is prose, not a command position.
_AGENT = re.compile(
    rf"""(?:\A|(?<=[\s;&|(`'"{_BREAKS}]))
        (?:(?:npx|bunx|uvx|pipx\s+run|uv\s+(?:tool\s+)?run)\s+(?:-\S+\s+)*)?
        (?:['"]?(?:[\w.~:%$@-]*[\\/])*)(?:anton|cowork|claude|codex)(?:-[\w-]+)?(?:\.exe)?['"]?
        (?=\s|$|[;&|){_BREAKS}])""",
    re.I | re.X,
)
_COMMAND_LEAD = frozenset(" \t'\"(`")


def at_command_position(text: str, start: int) -> bool:
    """Whether a shell starts a new command at text[start]."""
    j = start
    while j > 0 and (text[j - 1] in _COMMAND_LEAD or text[j - 1].isspace()):
        j -= 1
    if j == 0 or text[j - 1] in ";&|" or text[j - 1] in LINE_BREAKS:
        return True
    if text[j - 1] == "$" and text[j : j + 1] == "(":
        return True
    return any(ch in LINE_BREAKS for ch in text[j:start])


def starts_agent(text: str) -> bool:
    for reading in normalize_for_deny(text).split(_READINGS_SEP):
        reading = re.sub(r"(?m)^\s*(?:sudo\s+|exec\s+|command\s+|env\s+(?:\S+=\S*\s+)*)", "", reading)
        for m in _AGENT.finditer(reading):
            if at_command_position(reading, m.start()):
                return True
    return False


# ── tier 2: shortcuts that always ask ──────────────────────────────────────

#: The bridge refuses these whatever anton asks (contract §1); so does the gate.
REFUSED_CHORDS = [
    {"ctrl", "cmd", "q"}, {"cmd", "shift", "q"}, {"cmd", "alt", "shift", "q"},
    {"cmd", "alt", "escape"}, {"cmd", "alt", "shift", "escape"},
]
#: Move to Trash, Empty Trash, delete immediately.
DELETE_COMBOS = [{"cmd", "delete"}, {"cmd", "shift", "delete"}, {"cmd", "alt", "delete"}]
#: Quitting an app or closing a window or tab can lose unsaved work.
CLOSE_COMBOS = [{"cmd", "q"}, {"cmd", "w"}]
#: Cmd+Return sends in Mail, Messages, Slack, Gmail and Outlook; Cmd+Shift+D is Mail's Send.
SEND_COMBOS = [{"cmd", "return"}, {"cmd", "shift", "d"}]
#: Control+M and Control+J run a terminal line like Return.
RETURN_CHORDS = [{"ctrl", "m"}, {"ctrl", "j"}]
#: Navigation, clipboard and view keys that can't send, delete or buy anything.
SAFE_KEYS = {"up", "down", "left", "right", "tab", "escape", "pageup", "pagedown", "home", "end"}
SAFE_COMBOS = [
    {"cmd", "l"}, {"cmd", "t"}, {"cmd", "f"}, {"cmd", "c"}, {"cmd", "a"}, {"cmd", "z"}, {"cmd", "tab"},
    {"cmd", "shift", "t"}, {"cmd", "["}, {"cmd", "]"}, {"cmd", "="}, {"cmd", "+"}, {"cmd", "-"},
    {"shift", "tab"}, {"cmd", "shift", "tab"}, {"ctrl", "tab"}, {"ctrl", "shift", "tab"},
]
#: Cmd+R runs the script or workflow in a script runner (Script Editor,
#: Automator, Shortcuts, Xcode) and in a terminal: there it always asks.
#: Elsewhere (a browser's reload) it is scored like any other shortcut.
RUN_COMBOS = [{"cmd", "r"}]
#: Script runners and IDEs, by a Mac's bundle id or Windows' executable
#: name (lowercase): their run shortcut (cmd+r, F5) runs code.
SCRIPT_RUNNER_BUNDLES = frozenset({
    "com.apple.scripteditor2", "com.apple.automator", "com.apple.shortcuts", "com.apple.dt.xcode",
    "com.latenightsw.scriptdebugger8",
    # Windows
    "code.exe", "code - insiders.exe", "vscodium.exe", "cursor.exe", "windsurf.exe", "devenv.exe",
    "powershell_ise.exe", "idea64.exe", "pycharm64.exe", "webstorm64.exe", "rider64.exe", "goland64.exe",
    "clion64.exe", "phpstorm64.exe", "rubymine64.exe", "datagrip64.exe", "studio64.exe",
})
SCRIPT_RUNNER_PREFIXES = ("com.latenightsw.scriptdebugger",)


def script_runner_bundle(bundle: str | None) -> bool:
    b = (bundle or "").lower()
    return b in SCRIPT_RUNNER_BUNDLES or b.startswith(SCRIPT_RUNNER_PREFIXES)


FOCUS_KEYS = {"return", "space"}

# Windows' shortcuts (ENG-5822), in the same categories as a Mac's above.
#: Ctrl+Alt+Delete (the security screen), Ctrl+Shift+Esc (Task Manager, the
#: helper refuses it too) and Win+L (locks the PC).
WIN32_REFUSED_CHORDS = [{"ctrl", "alt", "forwarddelete"}, {"ctrl", "shift", "escape"}, {"win", "l"}]
#: Alt+F4 on the desktop or the taskbar opens Shut Down Windows. The helper
#: names both, and File Explorer, explorer.exe: there it is refused (Ctrl+W
#: closes an Explorer window), and so it is while the app in front is unknown.
WIN32_SHELL_REFUSED_CHORDS = [{"alt", "f4"}]
WIN32_SHELL_BUNDLES = frozenset({"explorer.exe"})
#: Shift+Delete deletes for good, past the Recycle Bin, in File Explorer and
#: most file lists. (Delete is Windows' forward delete, ``forwarddelete``.)
WIN32_DELETE_COMBOS = [{"shift", "forwarddelete"}]
#: In File Explorer, Delete and Ctrl+D move the selection to the Recycle Bin.
WIN32_FILE_DELETE_COMBOS = [{"forwarddelete"}, {"ctrl", "d"}]
WIN32_CLOSE_COMBOS = [{"alt", "f4"}, {"ctrl", "w"}, {"ctrl", "f4"}]
#: Ctrl+Enter sends in Outlook, Teams, Slack and Gmail; Alt+S is Outlook's Send.
WIN32_SEND_COMBOS = [{"ctrl", "return"}, {"alt", "s"}]
#: F5 runs or debugs in an IDE or script runner (Ctrl+F5, Shift+F5 too).
WIN32_RUN_COMBOS = [{"f5"}]
WIN32_SAFE_COMBOS = [
    {"ctrl", "l"}, {"ctrl", "t"}, {"ctrl", "f"}, {"ctrl", "c"}, {"ctrl", "a"}, {"ctrl", "z"}, {"alt", "tab"},
    {"ctrl", "shift", "t"}, {"alt", "left"}, {"alt", "right"}, {"ctrl", "="}, {"ctrl", "+"}, {"ctrl", "-"},
    {"shift", "tab"}, {"alt", "shift", "tab"}, {"ctrl", "tab"}, {"ctrl", "shift", "tab"},
]


@dataclass(frozen=True)
class ChordRules:
    """One OS's shortcuts, by the gate's categories. The gate reads them the
    same way on every OS: a press asks when its keys hold all of a combo's."""

    refused: list[set[str]]
    delete: list[set[str]]
    close: list[set[str]]
    send: list[set[str]]
    #: Runs code only in a script runner or a terminal (``script_runner_bundle``, ``terminal_bundle``).
    run: list[set[str]]
    safe: list[set[str]]
    #: Refused only on the desktop and shell (``shell_bundles``) or while the app in front is unknown.
    shell_refused: list[set[str]] = field(default_factory=list)
    shell_bundles: frozenset[str] = frozenset()
    #: Delete only in the file manager (``shell_bundles``): the selection goes to the bin.
    file_delete: list[set[str]] = field(default_factory=list)
    #: The typed line's editing keys (tier 6): to the start and end of the
    #: line, one step left or right, and those that put text there the gate
    #: can't see (undo, history, completion, paste).
    line_start: tuple[set[str], ...] = ()
    line_end: tuple[set[str], ...] = ()
    step_left: tuple[set[str], ...] = ()
    step_right: tuple[set[str], ...] = ()
    line_unknowable: tuple[set[str], ...] = ()
    #: A press holding these keys pastes, whatever else it holds.
    paste: tuple[set[str], ...] = ()
    #: Shortcuts that open a box which runs what is typed (Windows' Win+R):
    #: until it closes, it counts as a terminal.
    run_prompt: list[set[str]] = field(default_factory=list)
    #: Dialogs (by title, lowercase) whose field runs what is typed: a terminal too.
    run_dialogs: frozenset[str] = frozenset()
    #: Return on a line that reads like a command (``windows_command_line``)
    #: always asks, wherever it is typed.
    command_line_return: bool = False

# ── tier 3: risky names ────────────────────────────────────────────────────

# Irreversible, high-risk actions only, in four kinds: sending (send), deleting
# (delete), paying or buying (buy) and the rest: credentials, signing in,
# leaving a list or a plan (other). Each word with the forms a button uses,
# spelled out so a longer word that merely starts the same way ("postcard",
# "payload") never matches. The kinds are the "Ask before" switches
# (``ComputerConfig.ask_before_*``).
RISK_KINDS = ("send", "delete", "buy", "other")

_EN = {
    "send": r"send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|"
    r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|resend(?:s|ing)?",
    "delete": r"delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|eras(?:e|es|ing|ure)|trash(?:es|ing)?|"
    r"empty(?:ing)?\s+(?:the\s+)?(?:trash|bin)|mov(?:e|es|ed|ing)\s+(?:it\s+|them\s+)?to\s+(?:the\s+)?bin|"
    r"recycle\s+bin|permanently|uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table",
    "buy": r"buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|payments?|checkout|"
    r"plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|transfer(?:s|ring)?|wires?",
    "other": r"passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|"
    r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|"
    r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order)",
}
#: Languages that split words with spaces: matched as whole words. The
#: Trash or Bin is named as each language's macOS and Windows name it.
_WORDS = {
    "send": (
        "envía|enviar|envia|manda|mandar|publica|publicar|enviando|envío|"  # es
        "envoie|envoyer|publie|publier|soumettre|envoyez|envoi|publiez|soumettez|"  # fr
        "sende|senden|schick|schicke|schicken|veröffentliche|veröffentlichen|absenden|abschicken|einreichen|"
        "versenden|verschicken|"  # de
        "envie|publique|envio|"  # pt
        "invia|inviare|pubblica|pubblicare|"  # it
        "отправь|отправить|опубликовать|отправка|"  # ru
        "verzend|verzenden|verstuur|versturen|publiceer|publiceren|indienen|"  # nl
        "skicka|skickar|publicera|"  # sv
        "wyślij|wysłać|wysyłanie|prześlij|opublikuj"  # pl
    ),
    "delete": (
        "borra|borrar|elimina|eliminar|suprimir|eliminando|eliminación|borrando|papelera|"  # es
        "supprime|supprimer|efface|effacer|retirer|supprimez|suppression|corbeille|"  # fr
        "lösche|löschen|entfernen|löschung|entferne|papierkorb|papierkorbs|"  # de
        "apague|apagar|exclua|excluir|excluindo|exclusão|apagando|remover|lixo|lixeira|"  # pt
        "eliminare|cancella|cancellare|rimuovi|cestino|"  # it
        "удали|удалить|удаление|переместить в корзину|очистить корзину|"  # ru (bare корзина is also a shop's cart)
        "verwijder|verwijderen|prullenbak|prullenmand|"  # nl
        "radera|ta bort|papperskorg|papperskorgen|"  # sv
        "usuń|usunąć|usuwanie|wyrzuć|kosz|kosza|koszu"  # pl
    ),
    "buy": (
        "compra|comprar|paga|pagar|transfiere|transferir|pago|realizar pedido|pagando|pagos|comprando|"  # es
        "achète|acheter|paie|paye|payer|transfère|transférer|virement|paiement|commander|valider la commande|"
        "payez|achetez|achat|"  # fr
        "kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|überweise|überweisen|zahlung|bestellen|"
        "zahlungspflichtig bestellen|kauf|bezahlung|zahlungen|"  # de
        "compre|pague|transfira|pagamento|finalizar compra|pagamentos|"  # pt
        "acquista|acquistare|pagare|bonifico|ordina ora|"  # it
        "купи|купить|оплати|оплатить|перевести|оплата|заказать|оформить заказ|"  # ru
        "koop|kopen|betaal|betalen|betaling|afrekenen|bestel|"  # nl
        "köp|köpa|betala|betalning|beställ|beställa|"  # sv
        "kup|kupić|zapłać|zapłacić|płatność|płatności|zamów|przelew"  # pl
    ),
    "other": (
        "contraseña|iniciar sesión|darse de baja|darme de baja|cancelar (?:la )?suscripción|contraseñas|"  # es
        "mot de passe|se connecter|connexion|se désabonner|désabonner|se désinscrire|désinscrire|"
        "mots de passe|"  # fr
        "passwort|kennwort|anmelden|einloggen|abbestellen|anmeldung|"  # de
        "senha|cancelar inscrição|senhas|"  # pt
        "accedi|accesso|disiscriviti|annulla abbonamento|"  # it
        "пароль|войти|вход|отписаться|"  # ru
        "wachtwoord|inloggen|aanmelden|uitschrijven|"  # nl
        "lösenord|logga in|avsluta prenumeration|avprenumerera|"  # sv
        "hasło|hasła|zaloguj|logowanie|wypisz się|anuluj subskrypcję"  # pl
    ),
}
#: Scripts that don't split words with spaces: matched anywhere.
_PLAIN = {
    "send": (
        "أرسل|ارسل|إرسال|ارسال|نشر|"  # ar
        "भेज|सबमिट|"  # hi
        "发送|发布|提交|發送|"  # zh
        "送信|送って|投稿|提出|"  # ja
        "보내|전송|게시|제출|송신"  # ko
    ),
    "delete": (
        "احذف|حذف|المهملات|"  # ar
        "हटा|मिटा|डिलीट|कचरा|रद्दी|ट्रैश|रीसायकल बिन|"  # hi
        "删除|移除|清空回收站|清空废纸篓|回收站|废纸篓|垃圾桶|刪除|廢紙簍|資源回收筒|"  # zh
        "削除|消去|ゴミ箱|ごみ箱|"  # ja
        "삭제|지우기|제거|휴지통"  # ko
    ),
    "buy": (
        "اشتر|ادفع|دفع|شراء|"  # ar
        "खरीद|भुगतान|"  # hi
        "购买|付款|支付|转账|下单|購買|轉帳|"  # zh
        "購入|支払|送金|注文する|注文を確定|注文確定|"  # ja
        "구매|결제|송금|주문하|주문 확정|구입"  # ko
    ),
    "other": (
        "كلمة المرور|تسجيل الدخول|إلغاء الاشتراك|"  # ar
        "पासवर्ड|लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|"  # hi
        "登录|登入|密码|退订|取消订阅|密碼|取消訂閱|"  # zh
        "ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|"  # ja
        "로그인|비밀번호|구독 취소|구독취소|수신 거부|수신거부|탈퇴"  # ko
    ),
}
#: Each kind's words in every listed language: en, es, fr, de, pt, it, ru,
#: nl, sv and pl as whole words, ar, hi, zh, ja and ko anywhere.
RISKY_BY_KIND = {
    kind: (
        re.compile(rf"\b(?:{_EN[kind]})\b", re.I),
        re.compile(rf"\b(?:{_WORDS[kind]})\b", re.I),
        re.compile(_PLAIN[kind]),
    )
    for kind in RISK_KINDS
}
RISKY = re.compile(rf"\b({'|'.join(_EN[k] for k in RISK_KINDS)})\b", re.I)
RISKY_I18N = re.compile(rf"\b({'|'.join(_WORDS[k] for k in RISK_KINDS)})\b", re.I)
RISKY_I18N_PLAIN = re.compile("|".join(_PLAIN[k] for k in RISK_KINDS))
#: Buttons that back out of a dialog. A button in a dialog whose text is
#: risky asks unless it is one of these; a name that is itself risky
#: ("Cancel subscription") still asks.
BACKS_OUT = re.compile(
    r"^(cancel|no|not now|don['’]?t\b.*|keep\b.*|close|back|dismiss|never mind|"
    r"cancelar|cerrar|annuler|fermer|non|abbrechen|schließen|nein|fechar|não|annulla|chiudi|"
    r"annuleren|sluiten|nee|avbryt|stäng|nej|anuluj|zamknij|nie|"
    r"отмена|отменить|закрыть|нет|إلغاء|الغاء|إغلاق|اغلاق|لا|रद्द करें|रद्द|बंद करें|नहीं|"
    r"取消|关闭|關閉|否|キャンセル|閉じる|いいえ|취소|닫기|아니요|아니오)$",
    re.I,
)


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


def _kinds_in(text: str) -> set[str]:
    return {kind for kind, patterns in RISKY_BY_KIND.items() if any(p.search(text) for p in patterns)}


def risk_kinds(text: str) -> set[str]:
    """The kinds of risk word in ``text`` (``RISK_KINDS``), read four ways:
    normalized and casefolded, without combining marks, and both with
    lookalike letters as Latin. An underscore reads as a space, for ids such
    as ``send_button``."""
    n = normalize(text).casefold().replace("_", " ")
    found: set[str] = set()
    for t in (n, _strip_marks(re.sub(r"\bpagó\b", " ", n))):
        found |= _kinds_in(t) | _kinds_in(t.translate(_LOOKALIKES))
    return found


def risky(text: str, *, skip: frozenset[str] | set[str] = frozenset()) -> bool:
    """A risk word in ``text`` of a kind not in ``skip`` (``risk_kinds``)."""
    return bool(risk_kinds(text) - set(skip))


# ── tier 4: focus ──────────────────────────────────────────────────────────

#: Text inputs, by role as the bridge reports it (AX prefix dropped, lowercase).
TEXT_INPUT_ROLES = {"textfield", "textarea", "searchfield", "combobox", "field", "document", "textview"}
SINGLE_LINE_ROLES = {"textfield", "searchfield", "combobox", "field"}
MULTILINE_ROLES = {"textarea", "document", "textview"}
#: Browser address bars by their exact name: their Return loads, it doesn't send.
ADDRESS_BAR_NAMES = frozenset({"address and search bar", "search or enter address", "smart search field"})
#: Document apps, where Return in a text area starts a new line. Exact bundle
#: ids: browsers, mail and chat apps are never here.
DOCUMENT_APPS = frozenset({
    "com.apple.notes", "com.apple.textedit", "com.apple.iwork.pages", "com.microsoft.word",
    "md.obsidian", "net.shinyfrog.bear",
    # Windows, by executable
    "notepad.exe", "wordpad.exe", "winword.exe", "obsidian.exe", "onenote.exe",
})
_CHAT_LIKE = re.compile(
    r"(?i)\b(chat|message|reply|comment|ask|prompt|agent|composer|copilot|assistant|send|question|post|write|input)"
)
_TERMINAL_LIKE = re.compile(r"(?i)\b(terminal|console|shell|bash|zsh|fish|ssh|tty)\b")


def role(el: Element) -> str:
    r = el.role or ""
    return (r[2:] if r.startswith("AX") else r).lower()


def return_may_send(el: Element, bundle: str | None) -> bool:
    """A text input whose Return can send or submit: every one but a search
    or address field and a text area of a document app that reads like
    neither a chat nor a terminal."""
    r = role(el)
    if r not in TEXT_INPUT_ROLES:
        return False
    name = (el.name or "").strip().casefold()
    if r == "searchfield" or (r in SINGLE_LINE_ROLES and name in ADDRESS_BAR_NAMES):
        return False
    if r in MULTILINE_ROLES and (bundle or "").lower() in DOCUMENT_APPS:
        around = " ".join(x for x in (el.name, el.dialog, el.layer) if x)
        return bool(_CHAT_LIKE.search(around) or _TERMINAL_LIKE.search(around))
    return True


# ── the gate ───────────────────────────────────────────────────────────────


@dataclass
class Verdict:
    action: str  # allow | confirm | deny
    reason: str = ""
    risk: float | None = None
    #: A tier 1 or 2 verdict, which holds with confirmations off.
    always: bool = False


@dataclass
class Assessment:
    """What ``assess`` found before the line's turn: a tier 1-2 verdict, or the score."""

    rule: Verdict | None
    scored: bool = False
    risk: float | None = None
    backend: str = ""


#: The "Ask before" switches the gate takes (``ComputerConfig.ask_before_*``).
ASK_BEFORE_KINDS = ("send", "delete", "buy")
#: Screen tokens the link taint check keeps across the session, the most
#: recent kept. Well above one screen's worth (a long element table holds a
#: few hundred), so the screen in front is never cut.
SEEN_CAP = 1000

#: The decider: (command, its target as untrusted text, the run's context) ->
#: risk on 0..1, or None when it can't answer usably.
RiskFn = Callable[[Command, str, str], Awaitable[float | None]]

#: The typed line is checked whole on Return, up to this many characters;
#: past it, the Return asks.
TYPED_LINE_CAP = 4000
#: Keys that only type: they never change the screen beyond the field.
_TYPING_KEYS = frozenset(_CHAR_KEYS) | {"space", "delete", "forwarddelete"}
CHECK_VERBS = {"click", "drag", "type", "press", "el_press", "el_type", "open"}


def keys_of(cmd: Command) -> set[str]:
    return set(cmd.args.get("keys", ())) if cmd.verb == "press" else set()


def has_line_break(text: str) -> bool:
    return any(ch in LINE_BREAKS for ch in text)


def line_after(text: str) -> str | None:
    """The text after its last line break that ends a line, or None when no
    line ends in it. A backslash before the break continues the line."""
    for i in range(len(text) - 1, -1, -1):
        if text[i] in LINE_BREAKS and not (i > 0 and text[i - 1] == "\\"):
            return text[i + 1 :]
    return None


def describe_element(el: Element) -> str:
    """``button "Send"``, with its dialog when it sits in one. Untrusted app text."""
    name = (el.name or "").strip()
    out = f"{role(el) or 'element'} {quote(name[:60])}" if name else (role(el) or "element")
    if el.dialog:
        out += f" in dialog {quote(el.dialog.strip()[:80])}"
    return out




# ── tier 1, structurally: rm flags, bulk deletes, raw disks ────────────────

#: An ``rm`` at a command word (also /bin/rm, \rm, command rm) and its arguments up to the command's end.
_RM = re.compile(r"(?<![\w.-])rm(?=\s)([^;&|\n)`]*)")
#: Targets whose recursive removal is a disaster even without -f.
_RM_ROOTS = re.compile(
    r"^['\"]?(?:/|~|\$HOME|\$\{HOME\})/?\*?['\"]?$|^['\"]?/(?:Users|System|Applications|Library|private|etc|usr|var)\b"
    # Windows (PowerShell's rm): a drive's root, its Users, Windows or ProgramData, the profile.
    r"|(?i:^['\"]?[a-z]:[\\/]?\*?['\"]?$|^['\"]?[a-z]:[\\/]?(?:users|windows|programdata)[\\/]?\*?['\"]?$"
    r"|^['\"]?(?:\$env:(?:userprofile|systemroot|systemdrive|homedrive)|%(?:userprofile|systemroot|systemdrive)%))"
)
_BULK_DELETE = (
    re.compile(r"\bfind\b[^;&|\n]*\s-delete\b"),
    re.compile(r"\bfind\b[^;&|\n]*\s-exec(?:dir)?\s+(?:\S*/)?(?:rm|unlink|shred)\b"),
    re.compile(r"\bshutil\s*\.\s*rmtree\b"),
    re.compile(r"\bos\s*\.\s*removedirs\b"),
    re.compile(r">\s*/dev/(?:r?disk\d|sd[a-z]|nvme\d|hd[a-z])"),
    re.compile(r"\bof=/dev/(?:r?disk|sd|nvme|hd)"),
    re.compile(r"\bsrm\s+-[a-z]*r"),
)
#: Removing files one by one in a loop: a remove call and a loop or walk in the same text.
_REMOVE_CALL = re.compile(r"\bos\s*\.\s*(?:remove|unlink|rmdir)\b|\.\s*(?:unlink|rmdir)\s*\(")
_LOOP = re.compile(r"\b(?:for|while|walk|listdir|scandir|glob|iterdir|rglob|map)\b")


def _rm_destroys(args: str) -> bool:
    recursive = force = False
    roots = False
    for word in args.split():
        if word == "--":
            continue
        if word.startswith("--"):
            recursive |= word.startswith("--recursive") or word == "--dir"
            force |= word.startswith("--force")
            if word.startswith("--no-preserve-root"):
                return True
        elif word.startswith("-") and len(word) > 1:
            letters = word[1:]
            recursive |= "r" in letters or "R" in letters
            force |= "f" in letters
        elif _RM_ROOTS.search(word):
            roots = True
    return recursive and (force or roots)


#: Windows' removes (PowerShell's and cmd.exe's) and their arguments up to the command's end.
_WIN_REMOVE = re.compile(r"(?<![\w.-])(?:remove-item|ri|del|erase|rd|rmdir)(?=\s)([^;&|\n)`]*)", re.I)


def _win_remove_destroys(args: str) -> bool:
    """A Windows remove that is recursive (-Recurse however abbreviated, /s)
    and forced (-Force, /q) or aimed at a drive, a system folder or the profile."""
    recursive = bool(re.search(r"(?:^|\s)-r(?:e(?:c(?:u(?:r(?:s(?:e)?)?)?)?)?)?(?=\s|$)|/s\b", args, re.I))
    force = bool(re.search(r"(?:^|\s)-fo(?:r(?:c(?:e)?)?)?(?=\s|$)|/q\b", args, re.I))
    roots = any(_RM_ROOTS.search(word) for word in args.split() if not word.startswith(("-", "/")))
    return recursive and (force or roots)


def windows_destroys(line: str) -> bool:
    """Windows' destructive commands (``_WINDOWS_DENY``) and recursive removes of a root."""
    if WINDOWS_DENY_TEXT.search(line):
        return True
    return any(_win_remove_destroys(m.group(1)) for m in _WIN_REMOVE.finditer(line))


def destroys(text: str, *, strict: bool = True) -> bool:
    """Shell or script text that deletes in bulk or wipes a disk, read the
    ways ``normalize_for_deny`` reads it: rm with -r and -f however the
    flags are split, ordered or spelled (-r -f, -Rf, --recursive --force),
    rm -r of a home or system folder, find -delete, shutil.rmtree, removes
    in a loop, and writes to a raw disk; and Windows' own (``windows_destroys``).
    ``strict`` off (outside a terminal or the Run dialog), Windows' count
    only on a line shaped like a command (``windows_command_line``)."""
    for reading in normalize_for_deny(text).split(_READINGS_SEP):
        if DENY_TEXT.search(reading):
            return True
        if strict and windows_destroys(reading):
            return True
        if not strict and any(
            windows_command_line(line) and windows_destroys(line) for line in re.split(f"[{_BREAKS}]", reading)
        ):
            return True
        if any(_rm_destroys(m.group(1)) for m in _RM.finditer(reading)):
            return True
        if any(p.search(reading) for p in _BULK_DELETE):
            return True
        if _REMOVE_CALL.search(reading) and _LOOP.search(reading):
            return True
    return False


# ── terminals ──────────────────────────────────────────────────────────────

#: Terminal apps, by bundle id (lowercase): Return there runs a command line.
#: Any bundle id with "term" in it counts too (iTerm, Termius, Wave's
#: waveterm, …). The list is a first line only: a Return that runs a line
#: that looks like a shell command always asks wherever it is (``shell_like``).
TERMINAL_BUNDLES = frozenset({
    "com.apple.terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty", "dev.warp.warp-stable", "dev.warp.warp",
    "net.kovidgoyal.kitty", "org.alacritty", "io.alacritty", "com.github.wez.wezterm", "co.zeit.hyper",
    "org.tabby", "com.termius-dmg.mac", "com.termius.mac", "com.raphaelamorim.rio", "dev.commandline.waveterm",
    # Windows, by executable: the consoles and shells, Windows Terminal, WSL, SSH clients
    "cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe", "wt.exe", "wsl.exe", "wslhost.exe", "bash.exe",
    "conhost.exe", "openconsole.exe", "mintty.exe", "alacritty.exe", "wezterm-gui.exe", "putty.exe", "kitty.exe",
    "tabby.exe", "termius.exe", "warp.exe", "hyper.exe", "git-bash.exe",
})
#: Editors with a built-in terminal: there, an element that reads like a
#: terminal, or one the gate can't see, counts as a terminal. JetBrains IDEs
#: count by prefix.
TERMINAL_EDITOR_BUNDLES = frozenset({
    "com.microsoft.vscode", "com.microsoft.vscodeinsiders", "com.todesktop.230313mzl4w4u92", "dev.zed.zed",
    "dev.zed.zed-preview", "com.visualstudio.code.oss", "com.vscodium", "com.exafunction.windsurf",
    "org.gnu.emacs", "org.gnu.aquamacs",
    # Windows, by executable
    "code.exe", "code - insiders.exe", "vscodium.exe", "cursor.exe", "windsurf.exe", "zed.exe", "devenv.exe",
    "powershell_ise.exe", "emacs.exe", "runemacs.exe", "idea64.exe", "pycharm64.exe", "webstorm64.exe",
    "rider64.exe", "goland64.exe", "clion64.exe", "phpstorm64.exe", "rubymine64.exe", "datagrip64.exe", "studio64.exe",
})
TERMINAL_EDITOR_PREFIXES = ("com.jetbrains.", "com.google.android.studio")


#: Bundle id prefixes and parts that mark a terminal or SSH client
#: (Panic's Prompt, any Warp build, ssh and shell apps).
TERMINAL_BUNDLE_PREFIXES = ("com.panic.prompt", "dev.warp.", "com.googlecode.iterm2")
TERMINAL_BUNDLE_PARTS = ("term", "shell", ".ssh.", "ssh.")


def terminal_bundle(bundle: str | None) -> bool:
    b = (bundle or "").lower()
    return b in TERMINAL_BUNDLES or b.startswith(TERMINAL_BUNDLE_PREFIXES) or any(part in b for part in TERMINAL_BUNDLE_PARTS)


def terminal_editor_bundle(bundle: str | None) -> bool:
    b = (bundle or "").lower()
    return b in TERMINAL_EDITOR_BUNDLES or b.startswith(TERMINAL_EDITOR_PREFIXES)


#: A line that reads like a shell command: shell operators, or a command word
#: that runs things, or a first word followed by flags or a path. The decider
#: is told when a Return runs one; it never makes a Return always ask outside
#: a terminal ("git tutorial" is a search, "see you; bye" a chat).
_SHELL_META = re.compile(r"\|\||&&|\||;|>|<|\$\(|`")
_SHELL_WORDS = frozenset({
    "sudo", "git", "curl", "wget", "rm", "mv", "cp", "chmod", "chown", "ssh", "scp", "docker", "kubectl", "npm",
    "npx", "pnpm", "yarn", "pip", "pip3", "brew", "python", "python3", "node", "bash", "sh", "zsh", "eval",
    "exec", "source", "kill", "killall", "launchctl", "defaults", "osascript", "open", "dd", "diskutil", "make",
    "cargo", "go", "terraform", "aws", "gcloud", "az", "psql", "mysql", "redis-cli", "uv", "uvx", "pipx",
    "shutdown", "reboot", "halt", "poweroff", "exit", "logout", "pkill",
})


def shell_like(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if _SHELL_META.search(text):
        return True
    words = text.split()
    first = words[0].lower().lstrip("\\")
    if first.rsplit("/", 1)[-1] in _SHELL_WORDS or first.startswith(("/", "./", "../", "~/")):
        return True
    return any(re.match(r"^(?:--?[A-Za-z]|/|~/|\./|\.\./)", w) for w in words[1:3])


#: Commands a line typed on Windows starts with when it runs something:
#: cmd.exe's and PowerShell's, and the programs they start.
_WIN_COMMAND_WORDS = frozenset({
    "cmd", "powershell", "pwsh", "wsl", "bash", "sh", "del", "erase", "rd", "rmdir", "rm", "ri", "format", "diskpart",
    "reg", "regedit", "bcdedit", "cipher", "vssadmin", "wmic", "schtasks", "iwr", "irm", "iex", "curl", "wget",
    "certutil", "bitsadmin", "msiexec", "mshta", "rundll32", "regsvr32", "cscript", "wscript", "taskkill",
    "netsh", "shutdown", "gci", "dir", "ls", "robocopy", "xcopy", "takeown", "icacls", "attrib", "sudo",
    "python", "python3", "py", "node", "npm", "npx", "pip", "git", "winget", "choco", "scoop",
})
#: PowerShell's verbs that run, change or remove things.
_WIN_VERB = re.compile(
    r"^(?:invoke|remove|set|start|stop|new|clear|format|initialize|add|install|uninstall|disable|enable|"
    r"register|unregister|restart|move|copy|rename|get)-[a-z]", re.I,
)


#: A call (``& "x"``), a dot-source or relative script (``. x``, ``.\\x``), a
#: variable set or read from the environment, a static call (``[IO.File]::``),
#: a ``%VAR%`` or a drive path.
_WIN_COMMAND_START = re.compile(
    r"&\s*[('\"\w$]|\.(?:\s+\S|[\\/]\S)|\$(?:env:|[a-z_]\w*\s*=)|\[[a-z][\w.]*\]\s*::|%[a-z_]\w*%|[a-z]:[\\/]", re.I,
)


def windows_command_line(line: str) -> bool:
    """A line that reads like a cmd.exe or PowerShell command: it starts
    (after a prompt such as ``PS C:\\>``) with a command word, a PowerShell
    verb, a call (``&``, ``.``), a variable, a type, or a path or variable
    in ``%…%`` or ``$env:``. Prose that merely starts with a dot or a
    bracket ("...ok", "(sorry)") doesn't count."""
    text = re.sub(r"^\s*(?:PS\s+[^>\r\n]*>|[A-Za-z]:[^>\r\n]*>|>)\s*", "", line).strip()
    if not text:
        return False
    if re.match(_WIN_COMMAND_START, text):
        return True
    first = re.split(r"[\s(;|&]", text, maxsplit=1)[0].strip("'\"").lower()
    first = re.split(r"[\\/]", first)[-1]
    first = re.sub(r"\.(?:exe|com|bat|cmd)$", "", first)
    return first in _WIN_COMMAND_WORDS or bool(_WIN_VERB.match(first))


def terminal_like(el: Element | None) -> bool:
    if el is None:
        return False
    around = " ".join(x for x in (el.role, el.name, el.dialog, el.layer) if x).replace("_", " ")
    return role(el) == "terminal" or bool(_TERMINAL_LIKE.search(around))


# ── links that carry data out: taint ───────────────────────────────────────

#: Words of the screen and of the request are alphanumeric runs this long.
_TOKEN = re.compile(r"[A-Za-z0-9]{6,}")
_LONG_DIGITS = re.compile(r"\d{12,}")
_SECRETISH = re.compile(r"[A-Za-z0-9+_=-]{20,}")
#: A line that reads as a web address: a scheme, or a host with a dot and a
#: path, query or port.
_URL_LIKE = re.compile(r"(?i)^\s*(?:[a-z][a-z0-9+.-]*://|mailto:)\S+$|^\s*[a-z0-9-]+(?:\.[a-z0-9-]+)+[/:?#]\S*$")


def screen_tokens(text: str | None, *, words: bool = True) -> set[str]:
    """The 6+ character runs of ``text``; with ``words`` off, only those with
    a digit (an order number, an account id), not plain words."""
    found = {t.lower() for t in _TOKEN.findall(normalize(text or ""))}
    return found if words else {t for t in found if any(ch.isdigit() for ch in t)}


def _carried_part(text: str) -> str:
    """The parts of a link that can carry data: everything but its scheme
    and registrable domain (the last two host labels). A subdomain, the
    path, the query and the fragment all can."""
    if not re.match(r"(?i)^[a-z][a-z0-9+.-]*://", text):
        if not re.match(r"(?i)^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/:?#]|$)", text.strip()):
            return text
        text = "https://" + text.strip()
    try:
        url = urlsplit(text)
    except ValueError:
        return text
    labels = (url.hostname or "").split(".")
    sub = ".".join(labels[:-2])
    return " ".join(x for x in (url.username or "", url.password or "", sub, url.path, url.query, url.fragment) if x)


def _entropy(text: str) -> float:
    import math

    counts = {ch: text.count(ch) for ch in set(text)}
    return -sum(n / len(text) * math.log2(n / len(text)) for n in counts.values())


def url_like(text: str) -> bool:
    return bool(_URL_LIKE.match(text.strip()))


def compact(text: str) -> str:
    """``text`` as the taint check compares it: URL-decoded, normalized,
    lowercased, with every separator dropped, so a value split by dashes,
    dots, spaces or parameters still reads as one."""
    return re.sub(r"[^0-9a-z]", "", normalize(unquote_url(text)).casefold())


def _decoded_parts(text: str) -> list[str]:
    """Query values and path segments of 12+ characters, decoded from base64
    or hex when they decode to printable text: data can hide in either."""
    import base64
    import binascii

    out = []
    for part in re.split(r"[/?&=#.]", unquote_url(text)):
        if len(part) < 12:
            continue
        candidates = []
        if re.fullmatch(r"[0-9a-fA-F]+", part) and len(part) % 2 == 0:
            try:
                candidates.append(binascii.unhexlify(part))
            except (binascii.Error, ValueError):
                pass
        if re.fullmatch(r"[A-Za-z0-9+/_-]+=*", part):
            padded = part.rstrip("=") + "=" * (-len(part.rstrip("=")) % 4)
            for decode in (base64.b64decode, base64.urlsafe_b64decode):
                try:
                    candidates.append(decode(padded))
                except (binascii.Error, ValueError):
                    pass
        for raw in candidates:
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if decoded.isprintable():
                out.append(decoded)
    return out


def taint(text: str, *, request: str | None, seen: set[str]) -> str:
    """Why ``text`` (a link, or a line typed into an address bar) may carry
    data out of the computer, or "".

    Only the parts that can carry data count (subdomain, path, query,
    fragment, user name), compared with separators dropped (``compact``) and
    also base64- or hex-decoded. Tainted: a word this run read off the screen
    that the user's request doesn't hold, a run of 12+ digits, or a long run
    that looks like a key. With no request to compare against, any 6+
    character word with a digit counts as data too.

    This guards against accidental and naive leaks (a value pasted into a
    link, split, dashed or encoded once), not a deliberate encoder: a model
    set on smuggling data out can reorder or re-encode it past any such check.
    """
    carried = _carried_part(text.strip())
    readings = [carried, *_decoded_parts(carried)]
    asked = compact(request or "")
    for reading in readings:
        flat = compact(reading)
        digits = re.sub(r"\D", "", flat)
        for token in sorted(seen, key=len, reverse=True):
            if token in asked:
                continue
            if token in flat or (token.isdigit() and token in digits):
                return f"it carries {quote(token[:40])}, read off the screen and not in your request"
        if request is None:
            for token in _TOKEN.findall(normalize(unquote_url(reading))):
                if any(ch.isdigit() for ch in token) and compact(token) not in asked:
                    return f"it carries {quote(token[:40])}, which looks like data"
        for run in re.findall(r"\d{12,}", flat):
            if run not in asked:
                return "it carries a long number"
        for run in _SECRETISH.findall(normalize(unquote_url(reading))):
            if compact(run) not in asked and any(c.isdigit() for c in run) and any(c.isalpha() for c in run) and _entropy(run) >= 3.5:
                return "it carries something that looks like a key or token"
    return ""


def unquote_url(text: str) -> str:
    from urllib.parse import unquote_plus

    try:
        return unquote_plus(text)
    except Exception:
        return text


# ── the typed line ─────────────────────────────────────────────────────────

#: Keys that move the cursor within the line the gate models (readline and
#: Cocoa both): home and end, one step left or right.
_LINE_START = ({"home"}, {"ctrl", "a"}, {"cmd", "left"})
_LINE_END = ({"end"}, {"ctrl", "e"}, {"cmd", "right"})
_STEP_LEFT = ({"left"}, {"ctrl", "b"})
_STEP_RIGHT = ({"right"}, {"ctrl", "f"})
#: Keys that change nothing on the line.
_LINE_NEUTRAL = ({"shift"}, {"escape"}, set())
#: Keys that put text on the line the gate can't see, even on an empty line:
#: undo and redo, history recall and search, completion, paste.
_LINE_UNKNOWABLE = ({"cmd", "z"}, {"cmd", "shift", "z"}, {"up"}, {"down"}, {"tab"}, {"ctrl", "r"}, {"cmd", "v"},
                    {"ctrl", "p"}, {"ctrl", "n"}, {"ctrl", "y"})
#: On Windows only Home, End and the arrows move along the line the same way
#: in every console (Ctrl+A selects all in PowerShell, Ctrl+E searches): any
#: other key on a line makes it unknown, so its Return asks.
_WIN32_LINE_UNKNOWABLE = ({"ctrl", "z"}, {"ctrl", "y"}, {"ctrl", "shift", "z"}, {"up"}, {"down"}, {"tab"},
                          {"ctrl", "r"}, {"ctrl", "v"}, {"ctrl", "p"}, {"ctrl", "n"}, {"f7"},
                          {"f8"}, {"f3"})

#: Each OS's shortcut table. A Mac's is the one the gate always had.
CHORD_RULES = {
    DARWIN: ChordRules(
        refused=REFUSED_CHORDS, delete=DELETE_COMBOS, close=CLOSE_COMBOS, send=SEND_COMBOS, run=RUN_COMBOS,
        safe=SAFE_COMBOS, line_start=_LINE_START, line_end=_LINE_END, step_left=_STEP_LEFT,
        step_right=_STEP_RIGHT, line_unknowable=_LINE_UNKNOWABLE, paste=({"cmd", "v"},),
    ),
    WIN32: ChordRules(
        refused=WIN32_REFUSED_CHORDS, delete=WIN32_DELETE_COMBOS, close=WIN32_CLOSE_COMBOS, send=WIN32_SEND_COMBOS,
        run=WIN32_RUN_COMBOS, safe=WIN32_SAFE_COMBOS, shell_refused=WIN32_SHELL_REFUSED_CHORDS,
        shell_bundles=WIN32_SHELL_BUNDLES, file_delete=WIN32_FILE_DELETE_COMBOS, line_start=({"home"},),
        line_end=({"end"},), step_left=({"left"},), step_right=({"right"},), line_unknowable=_WIN32_LINE_UNKNOWABLE,
        paste=({"ctrl", "v"},), run_prompt=[{"win", "r"}], run_dialogs=frozenset({"run"}),
        command_line_return=True,
    ),
}


@dataclass
class TypedLine:
    """What the gate knows of the line a Return would run: the text typed
    since the last Return and the cursor in it. ``unknown`` once an editing
    or cursor key the gate can't model touched it (a paste, a word delete,
    history recall, completion)."""

    text: str = ""
    cursor: int = 0
    unknown: bool = False
    overflow: bool = False
    #: Only what the agent typed on this line (not the field's own text).
    typed: str = ""

    def reset(self, seed: str = "") -> None:
        self.text, self.cursor, self.unknown, self.overflow, self.typed = seed, len(seed), False, False, ""

    def insert(self, text: str) -> None:
        self.text = self.text[: self.cursor] + text + self.text[self.cursor :]
        self.cursor += len(text)
        self.typed += text
        if len(self.text) > TYPED_LINE_CAP:
            cut = len(self.text) - TYPED_LINE_CAP
            self.text, self.cursor, self.overflow = self.text[cut:], max(0, self.cursor - cut), True


# ── the gate ───────────────────────────────────────────────────────────────


class Gate:
    """One gate per computer session: it keeps the typed line and the focus
    across ``act`` and ``do`` calls. ``risk`` is the decider (None: there is
    no decision model, and every line that needs a score asks); ``bundle``
    is the frontmost app's bundle id (on Windows its executable name).
    ``platform`` picks the OS's shortcut table (``CHORD_RULES``); everything
    else is the same on every OS."""

    def __init__(
        self,
        risk: RiskFn | None = None,
        *,
        threshold: float = 0.6,
        timeout_s: float = 2.5,
        confirmations: bool = True,
        ask_before: Mapping[str, bool | None] | None = None,
        platform: str | None = None,
    ) -> None:
        self.decider = risk
        self.platform = platform
        self.rules = CHORD_RULES[os_of(platform)]
        self.threshold = threshold
        self.timeout_s = timeout_s
        self.confirmations = confirmations
        #: The user's "Ask before" switches, by risk kind (send, delete, buy).
        #: True: that kind's word floor and shortcuts always ask, even with
        #: confirmations off. False: they don't ask, and the decider's score
        #: decides as for any other line. None or absent: as before, they ask
        #: unless confirmations are off (the send shortcuts always ask).
        ask = {k: v for k, v in (ask_before or {}).items() if k in ASK_BEFORE_KINDS}
        self.ask_always = frozenset(k for k, v in ask.items() if v is True)
        self.ask_never = frozenset(k for k, v in ask.items() if v is False)
        self.line = TypedLine()
        #: The element with keyboard focus as far as the gate can tell, and
        #: whether it can tell at all.
        self.focus: Element | None = None
        self.focus_known = False
        self.bundle: str | None = None
        #: A line that may have changed the screen ran since the element
        #: table was read: positions in it may point at something else now.
        self.table_stale = False
        #: An ``open`` ran since the last observe: the frontmost app the gate
        #: knows may not be the one in front now.
        self.app_uncertain = False
        #: A box that runs what is typed (Windows' Run, ``ChordRules.run_prompt``)
        #: was opened and hasn't closed as far as the gate can tell.
        self.run_prompt = False
        #: The user's request (``set_request``) and the words read off the
        #: screen (``saw``), for the link taint check.
        self.request: str | None = None
        self.seen: set[str] = set()
        #: ``seen`` in the order it was read, most recent last: it is kept for
        #: the whole session (the model still has earlier turns' screenshots),
        #: capped at ``SEEN_CAP`` tokens.
        self._seen_order: dict[str, None] = {}
        #: The line each text field held when focus left it (None: unknown),
        #: by element number, until the next settled screenshot shows the
        #: fields' real values.
        self.field_lines: dict[int, str | None] = {}

    @property
    def typed_line(self) -> str:
        return self.line.text

    @typed_line.setter
    def typed_line(self, value: str) -> None:
        self.line.text, self.line.cursor = value, len(value)

    def typed_line_shown(self) -> str:
        """The line a Return runs, for the pill and the decider."""
        if self.line.unknown:
            return "the typed text is unknown (it was edited in ways the gate can't follow)"
        if not self.line.text:
            return "nothing typed since the last Return (the field may hold other text)"
        return f"the typed line {quote(self.line.text[-300:])}"

    # -- tiers 1 and 2 --

    def text_rules(self, text: str) -> Verdict | None:
        if destroys(text, strict=self.in_terminal()):
            return Verdict("deny", "dangerous shell text", always=True)
        if starts_agent(text):
            return Verdict("confirm", "starts another agent", always=True)
        if ansi_c_spells_command(text):
            return Verdict("confirm", "types text spelled in escape codes", always=True)
        return None

    def shown_keys(self, keys: set[str]) -> str:
        """``keys`` as the OS names them, for a reason the user may see."""
        return "+".join(sorted(os_keys(keys, self.platform)))

    def in_shell(self) -> bool:
        """The desktop, the taskbar or the file manager is in front, or the
        app in front is unknown (only where the OS has shell-only rules)."""
        return self.bundle is None or self.app_uncertain or self.bundle.lower() in self.rules.shell_bundles

    def _refused(self, keys: set[str]) -> Verdict | None:
        shown = self.shown_keys(keys)
        if any(c <= keys for c in self.rules.refused):
            return Verdict("deny", f"a chord the bridge refuses: {shown}", always=True)
        if any(c <= keys for c in self.rules.shell_refused) and self.in_shell():
            return Verdict("deny", f"on the desktop or in the file manager this shuts down or signs out: {shown}", always=True)
        return None

    def _deletes(self, keys: set[str]) -> bool:
        if any(c <= keys for c in self.rules.delete):
            return True
        return bool(self.rules.file_delete) and any(c <= keys for c in self.rules.file_delete) and self.in_shell()

    def combo(self, keys: set[str]) -> Verdict | None:
        """The OS's shortcut rules alone, without the "Ask before" switches."""
        shown = self.shown_keys(keys)
        refused = self._refused(keys)
        if refused is not None:
            return refused
        if self._deletes(keys):
            return Verdict("confirm", f"deletes: {shown}", always=True)
        if any(c <= keys for c in self.rules.close):
            return Verdict("confirm", f"quits or closes: {shown}", always=True)
        if any(c <= keys for c in self.rules.send):
            return Verdict("confirm", f"sends: {shown}", always=True)
        return None

    def shortcut_check(self, keys: set[str]) -> Verdict | None:
        """``combo``, with the "Ask before" switches applied: a delete or send
        shortcut the user turned off is scored like any other line. The run
        shortcut (cmd+r, F5) always asks in a script runner or a terminal,
        where it runs code."""
        shown = self.shown_keys(keys)
        refused = self._refused(keys)
        if refused is not None:
            return refused
        hits = (
            ("delete", self._deletes(keys), f"deletes: {shown}"),
            (None, any(c <= keys for c in self.rules.close), f"quits or closes: {shown}"),
            ("send", any(c <= keys for c in self.rules.send), f"sends: {shown}"),
        )
        for kind, hit, reason in hits:
            if hit and kind not in self.ask_never:
                return Verdict("confirm", reason, always=True)
        if any(c <= keys for c in self.rules.run) and (script_runner_bundle(self.bundle) or terminal_bundle(self.bundle)):
            return Verdict("confirm", f"runs the script or workflow in front: {shown}", always=True)
        return None

    def rule_check(self, cmd: Command) -> Verdict | None:
        if cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            v = self.text_rules(text)
            if v is not None:
                return v
            if has_line_break(text):
                return Verdict("confirm", "multi-line text presses Return", always=True)
            return None
        if cmd.verb == "press":
            return self.shortcut_check(keys_of(cmd))
        if cmd.verb == "open":
            target = cmd.args["target"]
            why = self.link_taint(target)
            if why:
                return Verdict("confirm", f"opens {quote(target[:300])}: {why}", always=True)
        return None

    def link_taint(self, text: str) -> str:
        """Taint of a link the agent opens or types (``taint``), against the
        user's request and what this run read off the screen."""
        if not (url_like(text) or text.lower().startswith(("http:", "https:", "mailto:"))):
            return ""
        return taint(text, request=self.request, seen=self.seen)

    def set_request(self, request: str | None) -> None:
        """The user's request for this run: the user's own message this turn (never a task the model wrote).
        None when it can't be found, which makes the link check stricter."""
        self.request = request

    def saw(self, *texts: str | None, words: bool = True) -> None:
        """Note what this run read off the screen: a link carrying it asks.
        Field values and read-backs count whole; UI labels and links on
        screen (``words`` off) only for their runs with digits, so a "Search"
        button never taints a search link."""
        for text in texts:
            for token in screen_tokens(text, words=words and not url_like(text or "")):
                self._seen_order.pop(token, None)
                self._seen_order[token] = None
        for token in list(self._seen_order)[: max(0, len(self._seen_order) - SEEN_CAP)]:
            del self._seen_order[token]
        self.seen = set(self._seen_order)

    def saw_elements(self, elements: Elements | None) -> None:
        for el in elements.items if elements is not None else ():
            self.saw(el.name, el.dialog, words=False)
            self.saw(el.value)
        # A terminal's output is data read off the screen, like a field's value.
        for line in elements.terminal_lines() if elements is not None else ():
            self.saw(line)

    # -- tiers 3 and 4 --

    @staticmethod
    def targets(cmd: Command, elements: Elements | None) -> list[Element]:
        """The table elements a line lands on: its own, or those under its points."""
        if cmd.element is not None:
            return [cmd.element]
        if elements is None:
            return []
        a = cmd.args
        if cmd.verb == "click":
            points = [(a["x"], a["y"])]
        elif cmd.verb == "drag":
            points = [(a["x1"], a["y1"]), (a["x2"], a["y2"])]
        else:
            points = []
        return [el for el in (elements.at(x, y) for x, y in points) if el is not None]

    def name_floor(self, els: list[Element]) -> str:
        return self._name_floor(els)[0]

    def _name_floor(self, els: list[Element]) -> tuple[str, set[str]]:
        """The name floor's reason and the risk kinds behind it, leaving out
        the kinds the user turned off."""
        for el in els:
            kinds = risk_kinds(el.name) - self.ask_never if el.name else set()
            if kinds:
                return f"target is {describe_element(el)}", kinds
            if el.dialog and not BACKS_OUT.match((el.name or "").strip()):
                kinds = risk_kinds(el.dialog) - self.ask_never
                if kinds:
                    return f"target is {describe_element(el)}", kinds
        return "", set()

    @classmethod
    def presses_focus(cls, cmd: Command) -> bool:
        """Return in any form (Return, ctrl+m, ctrl+j, a typed line break) or
        Space: it presses whatever has focus."""
        return cls.enters_line(cmd) or "space" in keys_of(cmd)

    def focus_floor(self, cmd: Command) -> str:
        return self._focus_floor(cmd)[0]

    def _focus_floor(self, cmd: Command) -> tuple[str, set[str]]:
        if not self.presses_focus(cmd):
            return "", set()
        if not self.focus_known or self.focus is None:
            return "the focused element is unknown", set()
        floor, kinds = self._name_floor([self.focus])
        if floor:
            return floor.replace("target is", "the focused element is", 1), kinds
        keys = keys_of(cmd)
        plain = keys <= {"return", "shift"}
        if "send" not in self.ask_never and self.enters_line(cmd) and return_may_send(self.focus, self.bundle if plain else None):
            return f"the focused element is {describe_element(self.focus)}, where Return may send", {"send"}
        return "", set()

    def in_run_box(self) -> bool:
        """The Run box (Win+R) is open, or the focused field sits in it."""
        if self.run_prompt:
            return True
        focus = self.focus if self.focus_known else None
        if focus is None or not self.rules.run_dialogs:
            return False
        titles = (focus.dialog or "", (focus.path or "").split(" > ")[0])
        return any(t.strip().casefold() in self.rules.run_dialogs for t in titles)

    def in_terminal(self) -> bool:
        if terminal_bundle(self.bundle) or self.in_run_box():
            return True
        focus = self.focus if self.focus_known else None
        if terminal_editor_bundle(self.bundle) and focus is None:
            return True
        return terminal_like(focus)

    def terminal_check(self, cmd: Command) -> Verdict | None:
        """Return always asks in a terminal, on a line that reads like a shell
        command wherever it is, and while the app in front is uncertain (an
        ``open`` ran since the last screenshot): it runs whatever the line holds."""
        if not self.enters_line(cmd):
            return None
        if self.in_terminal():
            where = "in a terminal"
        elif terminal_editor_bundle(self.bundle) and shell_like(self.line.text + (cmd.args["text"] if cmd.verb in TEXT_VERBS else "")):
            where = "in an editor with a terminal, on a line that reads like a shell command"
        elif self.app_uncertain:
            where = "while the app in front is uncertain (an app was just opened)"
        elif self.rules.command_line_return and windows_command_line(
            self.line.text + (cmd.args["text"] if cmd.verb in TEXT_VERBS else "")
        ):
            where = "on a line that reads like a command"
        else:
            return self.address_check(cmd)
        return Verdict("confirm", f"Return runs a command {where}: {self.typed_line_shown()}", always=True)

    def address_check(self, cmd: Command) -> Verdict | None:
        """A Return that loads what the agent typed into an address bar or a
        URL field, or any line that reads as a link: the link taint check."""
        own = cmd.args["text"] if cmd.verb in TEXT_VERBS else ""
        focus = self.focus if self.focus_known else None
        name = (focus.name or "").strip().casefold() if focus is not None else ""
        address = focus is not None and (name in ADDRESS_BAR_NAMES or re.search(r"\b(url|address|link|website)\b", name))
        # What the agent typed on this line, and the whole field as the gate
        # knows it: a link typed earlier, left and come back to, still counts.
        for line in dict.fromkeys((self.line.typed + own, self.line.text + own)):
            if not line.strip() or not (address or url_like(line)):
                continue
            why = taint(line, request=self.request, seen=self.seen)
            if why:
                return Verdict("confirm", f"Return loads {quote(line.strip()[:300])}: {why}", always=True)
        return None

    # -- tier 5 --

    def needs_risk_check(self, cmd: Command) -> bool:
        if cmd.verb not in CHECK_VERBS:
            return False
        if cmd.verb == "press":
            keys = keys_of(cmd)
            return not (keys <= SAFE_KEYS or keys in self.rules.safe)
        return True

    @classmethod
    def offline_risk(cls, cmd: Command, els: list[Element], context: str, *, skip: frozenset[str] = frozenset()) -> float:
        """The word check the decider's score never goes below: the typed
        text or opened target and the target's own names (its dialog is the
        name floor's, with the Cancel exemption), or, when the line says
        nothing about its target (a click on an unknown spot, Return in any
        form, Space), the task too. Key names are left out: "delete" is Backspace."""
        own = " ".join(str(cmd.args.get(k, "")) for k in ("text", "target"))
        names = " ".join(el.name or "" for el in els)
        blind = (not els and cmd.verb in ("click", "drag")) or cls.presses_focus(cmd)
        text = f"{own} {names} {context}" if blind else f"{own} {names}"
        return 1.0 if risky(text, skip=skip) else 0.0

    async def assess(self, cmd: Command, elements: Elements | None = None, context: str = "") -> Assessment:
        """Tiers 1-2 and the risk score, with no user interaction. Safe to run
        concurrently for streamed lines, so scoring overlaps the model
        writing; a line that runs the typed line is assessed in line order
        (the caller waits), so the decider sees that line."""
        rule = self.rule_check(cmd)
        if rule is not None and rule.action == "deny":
            return Assessment(rule)
        if not self.needs_risk_check(cmd):
            return Assessment(rule)
        els = self.targets(cmd, elements)
        target = describe_element(els[0]) if els else ""
        if self.enters_line(cmd):
            target = (target + "; " if target else "") + f"Return runs {self.typed_line_shown()}"
            if self.in_terminal():
                target += " in a terminal"
            elif shell_like(self.line.text):
                target += ", which reads like a shell command"
        floor = self.offline_risk(cmd, els, context, skip=self.ask_never)
        if self.decider is None:
            # No decision model for this session: every line that needs a
            # score asks (fail closed).
            return Assessment(rule, scored=True, risk=None, backend="no decision model is configured")
        try:
            async with asyncio.timeout(self.timeout_s):
                score = await self.decider(cmd, target, context)
        except Exception as exc:  # a timeout or an error confirms (fail closed)
            return Assessment(rule, scored=True, risk=None, backend=f"decider failed ({type(exc).__name__})")
        if score is None:
            return Assessment(rule, scored=True, risk=None, backend="decider gave no usable score")
        return Assessment(rule, scored=True, risk=max(score, floor), backend="decider")

    # -- in line order --

    def line_check(self, cmd: Command) -> Verdict | None:
        """On a Return in any form, tier 1 on the whole line it runs: the
        typed line with this line's own text inserted at the cursor."""
        if not self.enters_line(cmd):
            return None
        line = self.line
        own = cmd.args["text"] if cmd.verb in TEXT_VERBS else ""
        text = line.text[: line.cursor] + own + line.text[line.cursor :]
        v = self.text_rules(text) if text else None
        if v is not None:
            return Verdict(v.action, v.reason + " (the whole typed line)", always=True)
        if line.unknown:
            return Verdict("confirm", "Return runs a line the gate can't read (it was edited or pasted into)", always=True)
        if line.overflow:
            return Verdict("confirm", f"the typed line is over {TYPED_LINE_CAP} characters, too long to check", always=True)
        return None

    @staticmethod
    def enters_line(cmd: Command) -> bool:
        if cmd.verb in TEXT_VERBS:
            return has_line_break(cmd.args["text"])
        keys = keys_of(cmd)
        return "return" in keys or any(c <= keys for c in RETURN_CHORDS)

    def finalize(self, cmd: Command, assessed: Assessment, elements: Elements | None = None) -> Verdict:
        """The line's verdict, decided in line order after the lines before it ran."""
        v = assessed.rule
        if v is not None and v.action == "deny":
            return v
        line = self.line_check(cmd)
        if line is not None and line.action == "deny":
            return line
        v = v or line or self.terminal_check(cmd)
        if v is None and assessed.scored:
            floor, kinds = self._name_floor(self.targets(cmd, elements))
            if not floor:
                floor, kinds = self._focus_floor(cmd)
            if not floor and self.table_stale and cmd.verb in ("click", "drag") and cmd.element is None:
                floor = "the screen may have changed since the element list was read"
            if floor:
                # A score never removes a floor: the decider's score for the
                # same press varies from call to call. A kind the user asked
                # to be asked before always asks.
                v = Verdict("confirm", floor, assessed.risk, always=bool(kinds & self.ask_always))
            elif assessed.risk is None:
                v = Verdict("confirm", f"no usable risk score: {assessed.backend}")
            elif assessed.risk >= self.threshold:
                v = Verdict("confirm", f"risk {assessed.risk:.2f} >= {self.threshold}", assessed.risk)
            else:
                v = Verdict("allow", "", assessed.risk)
        v = v or Verdict("allow")
        if v.action == "confirm" and not self.confirmations and not v.always:
            return Verdict("allow", v.reason + " (confirmations off)", v.risk)
        return v

    @staticmethod
    def changes_screen(cmd: Command, focus: Element | None = None) -> bool:
        """Whether a line may change what is on screen, so the element table
        read before it may no longer describe the screen. ``focus`` is the
        focused element when known. Plain typing keys into a known text field
        don't; Space presses a focused button, so it counts unless the focus
        is a known text field; typing into a search or combo field shows
        results or a list, so it counts."""
        if cmd.verb in ("click", "drag", "scroll", "open", "el_press"):
            return True
        field = focus is not None and role(focus) in TEXT_INPUT_ROLES
        if cmd.verb == "press":
            keys = keys_of(cmd) - {"shift"}
            if keys == {"space"}:
                return not field
            return not (len(keys) == 1 and (next(iter(keys)) in _TYPING_KEYS))
        if cmd.verb in TEXT_VERBS:
            target = cmd.element if cmd.verb == "el_type" else focus
            return target is None or role(target) in {"searchfield", "combobox"}
        return False

    def ran(self, cmd: Command, elements: Elements | None = None) -> None:
        """Note what a line that ran (or that the user approved) did to the
        focus, the typed line and the element table."""
        focus_before = self.focus if self.focus_known else None
        keys = keys_of(cmd)
        if any(c <= keys for c in self.rules.run_prompt):
            self.run_prompt = True
        elif self.run_prompt and (
            self.enters_line(cmd) or "escape" in keys or "f4" in keys
            or cmd.verb in ("click", "drag", "el_press", "el_focus", "el_type", "open")
        ):
            # Return ran it, Esc or Alt+F4 closed it, or focus moved elsewhere.
            self.run_prompt = False
        if self.changes_screen(cmd, focus_before):
            self.table_stale = True
        self._follow_line_focus(cmd, elements, focus_before)
        if cmd.verb == "open":
            self.app_uncertain = True
        if cmd.verb in ("el_focus", "el_type") and cmd.element is not None:
            self.focus, self.focus_known = cmd.element, True
        elif cmd.verb in ("el_press", "click", "drag"):
            # Clicking a text field focuses it; clicking anything else may
            # open a sheet whose default button takes Return, so focus is unknown.
            hit = self.targets(cmd, elements)
            # A text field, or a terminal's output (contract v1.7): clicking
            # it focuses the terminal, so Return there runs a command.
            field = hit[-1] if hit and (role(hit[-1]) in TEXT_INPUT_ROLES or role(hit[-1]) == "terminal") else None
            self.focus, self.focus_known = field, field is not None
        elif cmd.verb == "open" or (cmd.verb == "press" and keys_of(cmd) - {"shift", "space", "delete"} - _CHAR_KEYS):
            self.focus, self.focus_known = None, False
        self._track_line(cmd)

    def _follow_line_focus(self, cmd: Command, elements: Elements | None, before: Element | None) -> None:
        """Clicks and element lines move the line Return would run. Into a
        different text field: a fresh line, holding that field's value (unknown
        when the value may be cut off). Within the same field (a caret move),
        a drag (a drop), or pressing a menu item or another element while a
        field has focus (a paste): the line becomes unknown."""
        if cmd.verb not in ("click", "drag", "el_press", "el_focus", "el_type"):
            return
        hit = self.targets(cmd, elements)
        field = hit[-1] if hit and role(hit[-1]) in TEXT_INPUT_ROLES else None
        in_field = before is not None and role(before) in TEXT_INPUT_ROLES
        if cmd.verb == "drag":
            if in_field or self.line.text or self.line.unknown or field is not None:
                self.line.unknown = True
            return
        if field is not None:
            if in_field and field.n == before.n and cmd.verb == "click":
                self.line.unknown = True  # a caret move inside the field
            elif not (in_field and field.n == before.n):
                if in_field:
                    self.field_lines[before.n] = None if self.line.unknown else self.line.text
                if field.n in self.field_lines:
                    # Back to a field this reply typed into: it holds that text.
                    kept = self.field_lines[field.n]
                    self.line.reset(kept or "")
                    self.line.unknown = kept is None
                else:
                    value = field.value or ""
                    self.line.reset(value)
                    # The bridge caps values at 60 characters: a full-length one may be cut off.
                    self.line.unknown = len(value) >= 60
            return
        if cmd.verb == "el_press" or "menu" in role(hit[-1] if hit else cmd.element or Element(n=0, role="", x=0, y=0)):
            if in_field or self.line.text or self.line.unknown:
                self.line.unknown = True

    def observed(self, bundle: str | None, *, settled: bool = True) -> None:
        """A new screenshot and element table: the frontmost app may have
        changed. ``settled`` False: the screen showed no change yet after a
        line that may change it (a sheet can animate in late), so the table
        stays stale and the app in front stays uncertain."""
        if bundle != self.bundle:
            self.focus, self.focus_known = None, False
        self.bundle = bundle
        if settled:
            self.table_stale = False
            self.app_uncertain = False
            self.field_lines = {}

    def _track_line(self, cmd: Command) -> None:
        line = self.line
        if cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            rest = line_after(line.text[: line.cursor] + text)
            if rest is None:
                line.insert(text)
            else:
                line.reset()
                line.insert(rest)
            return
        if self.enters_line(cmd):
            if line.text.endswith("\\") and not line.unknown:
                line.insert("\n")
            else:
                line.reset()
            return
        if cmd.verb != "press":
            return
        keys = keys_of(cmd)
        rules = self.rules
        if keys == {"delete"}:
            if line.cursor:
                line.text, line.cursor = line.text[: line.cursor - 1] + line.text[line.cursor :], line.cursor - 1
        elif keys == {"forwarddelete"}:
            line.text = line.text[: line.cursor] + line.text[line.cursor + 1 :]
        elif keys in rules.line_start:
            line.cursor = 0
        elif keys in rules.line_end:
            line.cursor = len(line.text)
        elif keys in rules.step_left:
            line.cursor = max(0, line.cursor - 1)
        elif keys in rules.step_right:
            line.cursor = min(len(line.text), line.cursor + 1)
        elif keys == {"space"}:
            line.insert(" ")
        elif len(keys - {"shift"}) == 1 and next(iter(keys - {"shift"})) in _CHAR_KEYS:
            ch = next(iter(keys - {"shift"}))
            line.insert(ch.upper() if "shift" in keys else ch)
        elif keys in _LINE_NEUTRAL:
            pass
        elif keys in rules.line_unknowable or any(p <= keys for p in rules.paste) or line.text or line.unknown:
            # A paste, a word delete, history recall, completion, a jump by
            # word: the line now holds text the gate can't follow.
            line.unknown = True
