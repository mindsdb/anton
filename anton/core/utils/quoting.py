"""Put text that came from code, such as a path, in a Markdown code span nothing inside can end."""

from __future__ import annotations

import re

_BACKTICK_RUN = re.compile("`+")


def code_span(text: str) -> str:
    """`text` in a code span longer than any run of backticks inside it."""
    ticks = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0) + 1
    pad = " " if text[:1] in ("`", " ") or text[-1:] in ("`", " ") else ""
    return "`" * ticks + pad + text + pad + "`" * ticks

