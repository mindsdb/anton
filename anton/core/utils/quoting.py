"""Quote text that came from code, such as a path, so Markdown shows it as written."""

from __future__ import annotations

import re

_BACKTICK_RUN = re.compile("`+")


def code_span(text: str) -> str:
    """`text` in a code span longer than any run of backticks inside it."""
    ticks = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0) + 1
    pad = " " if text[:1] in ("`", " ") or text[-1:] in ("`", " ") else ""
    return "`" * ticks + pad + text + pad + "`" * ticks


def shown_path(path: str) -> str:
    """`path` as the card and the refusal name it: as written, or as Python
    writes it, in quotes, when it holds a character that doesn't show as
    itself (a line break, a tab, a text direction override, a zero-width
    space) or a backslash, or starts with a quote."""
    if path.isprintable() and "\\" not in path and not path.startswith(("'", '"')):
        return path
    return repr(path)
