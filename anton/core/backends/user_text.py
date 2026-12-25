"""Text a cell shows the user with `print_to_user()`, on the host's side.

The pad sends each call's text on a `USER_TEXT_MARKER` line. `UserTextReader`
turns those lines into `UserText`: cleaned, scrubbed and capped. `user_text_message`
is what the user sees, `shown_note` what the model is told about it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from anton.core.backends.wire import STDOUT_SCRUB_MARGIN, USER_TEXT_FORMATS, USER_TEXT_MARKER, USER_TEXT_MAX
from anton.utils.datasources import longest_exact_secret, redact_cut_exact_secrets, scrub_output

logger = logging.getLogger(__name__)

PRINT_TO_USER = "print_to_user"
# cowork-server reads this label (cowork/harnesses/anton_harness/stream_formatter.py),
# so renaming it needs the same change there.
SHOWN_LABEL = "[shown to user]"
# How much of the shown text the model reads back: all of it up to the sum, else its two ends.
_EXCERPT_HEAD, _EXCERPT_TAIL = 700, 300
# What joins the texts of calls in a row: lines, or markdown blocks kept apart.
_JOINTS = {"text": "\n", "md": "\n\n"}

# Whole sequences: without the text after ESC, "\x1b[31m" would leave "[31m".
# No payload may hold what starts or ends a sequence, so a match never rescans.
_ANSI_SEQUENCE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])[^\x00-\x08\x0a-\x1f\x80-\x9f]*(?:\x07|\x1b\\|\x9c)"
    r"|\x1b[ -/]*[0-~]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_SHOWN_LINE = re.compile(rf"^{re.escape(SHOWN_LABEL)}\n(.{{0,600}})", re.MULTILINE)


@dataclass(frozen=True)
class UserText:
    """One `print_to_user()` call. `total` is the length of the whole text; it
    is above `len(text)` only when the text was cut."""

    text: str
    format: str
    total: int

    @property
    def cut(self) -> bool:
        return self.total > len(self.text)


def clean_text(text: str) -> str:
    """`text` without terminal sequences and control characters other than line breaks and tabs."""
    text = _ANSI_SEQUENCE.sub("", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = _CONTROL.sub("", text)
    # A file name that is not UTF-8 holds these, and nothing can print them.
    return _SURROGATE.sub("\N{REPLACEMENT CHARACTER}", text)


class UserTextReader:
    """Reads one cell's `USER_TEXT_MARKER` lines and keeps the cell's limit.

    Each text is scrubbed on its own; `merge_user_texts` finds a secret that
    several calls hold in parts.
    """

    def __init__(self, token: str) -> None:
        self._prefix = f"{USER_TEXT_MARKER} {token} "
        self._left = USER_TEXT_MAX

    def read(self, line: str) -> UserText | None:
        """The text on `line`, or None when there is nothing to show or report."""
        if not line.startswith(self._prefix):
            # A thread an earlier cell left running sends the token that is current when
            # it calls, so its text reaches whichever cell is running then. A line with
            # any other token, such as one sent between cells, is dropped here.
            return None
        try:
            payload = json.loads(line[len(self._prefix):])
        except ValueError:
            payload = None
        raw = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(raw, str) or payload.get("format") not in USER_TEXT_FORMATS:
            # Length only: the line is raw cell output and may hold a secret.
            logger.warning("unreadable print_to_user line (%d chars)", len(line))
            return None
        total = payload.get("total")
        total = total if isinstance(total, int) and total > len(raw) else len(raw)
        if not self._left:
            # Nothing more can be shown, so a long loop skips the scrub.
            return UserText(text="", format=payload["format"], total=total)
        # Cleaned first: the scrub can't match a secret with a color code in it.
        text = scrub_output(clean_text(raw))
        if total > len(raw):
            # The pad cut the text, maybe inside a secret, so that end goes.
            text = text[: max(len(text) - max(STDOUT_SCRUB_MARGIN, longest_exact_secret()), 0)]
        elif not text.strip():
            return None
        else:
            total = len(text)
        shown = text[: self._left]
        self._left = max(self._left - len(shown) - len(_JOINTS[payload["format"]]), 0)
        return UserText(text=shown, format=payload["format"], total=total)


def merge_user_texts(texts: Sequence[UserText]) -> list[UserText]:
    """`texts` with calls in a row of one format joined, so a loop that shows
    line after line makes one message. A secret the calls hold in parts goes."""
    merged = []
    for format, group in groupby(texts, key=lambda shown: shown.format):
        run, joint = list(group), _JOINTS[format]
        parts = [shown.text for shown in run if shown.text]
        total = sum(shown.total for shown in run) + len(joint) * (len(run) - 1)
        text = joint.join(parts)
        # Joined as lines: a blank line between its parts would hide a secret.
        lines = "\n".join(parts)
        safe = redact_cut_exact_secrets(scrub_output(lines))
        if safe != lines:
            total += len(safe) - len(text)
            text = safe
        merged.append(UserText(text, format, total))
    return merged


def user_text_message(shown: UserText) -> str:
    """The chat message for `shown`, as markdown. `text` goes in a code block it can't close."""
    body = shown.text
    if shown.format == "text":
        longest = max((len(run) for run in re.findall(r"`+", body)), default=0)
        fence = "`" * max(3, longest + 1)
        body = f"{fence}text\n{body.rstrip(chr(10))}\n{fence}"
    if not shown.cut:
        return body
    # First, so an unclosed code block in the text can't take it in. cowork-server
    # and the Cowork client read this sentence, so rewording it needs a change there.
    return f"Showing the first {len(shown.text):,} of {shown.total:,} characters.\n\n{body}"


def shown_note(texts: Sequence[UserText], *, failed: bool) -> str:
    """What the model reads under `SHOWN_LABEL` about a cell's `texts`; "" for
    none. The first line says it all: the completion verifier keeps only that."""
    if not texts:
        return ""
    body = "\n".join(shown.text for shown in texts if shown.text)
    count, total = sum(len(shown.text) for shown in texts), sum(shown.total for shown in texts)
    if not body.strip():
        return "Nothing was shown to the user: the text could not be shown. Put what they need in your reply."
    lines = len(body.splitlines())
    note = (
        f"{lines:,} line{'s' if lines != 1 else ''}, {count:,} characters. The user sees this text above your reply, "
        "so don't repeat it."
    )
    if total > count:
        note += (
            f" It was cut: they see {count:,} of {total:,} characters. Say so, and offer the whole text as a file."
        )
    if failed:
        note += " If you run this cell again, leave out this call unless the text changes."
    if len(body) <= _EXCERPT_HEAD + _EXCERPT_TAIL:
        return f"{note} What they see:\n{body}"
    # Whole lines where there are any: a cut row could pass for another one.
    head, tail = body[:_EXCERPT_HEAD], body[-_EXCERPT_TAIL:]
    lines_of_head, lines_of_tail = head.rpartition("\n")[0], tail.partition("\n")[2]
    head = lines_of_head if lines_of_head.strip() else head
    tail = lines_of_tail if lines_of_tail.strip() else tail
    left_out = len(body) - len(head) - len(tail)
    return (
        f"{note} You get only the start and end of what they see:\n{head}\n"
        f"[... {left_out:,} characters left out here. The user sees them; "
        f"don't describe them unless you have read them ...]\n{tail}"
    )


def shown_line(result: str) -> str:
    """The label and first line of the `SHOWN_LABEL` part of a cell's `result`; "" without one."""
    match = _SHOWN_LINE.search(result)
    return f"{SHOWN_LABEL} {match[1]}" if match else ""
