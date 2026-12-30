"""The data an html-app page reads at `window.ARTIFACT_DATA`, for both page
builders: the direct writer (`fast_static`) and the normal pipeline.

Gathering saves the data to `observed-data.json` and the host puts it into the
page (`observed_data.bind`), so no model retypes it. A gathering that read data
and saved none is sent back once; after that the run goes on, and its result
warns that the page's figures were not taken from saved data.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from anton.core.artifacts.internal_files import OBSERVED_DATA_FILENAME
from anton.core.backends.sandbox import read_policy_of
from anton.utils.nofollow import read_bytes_nofollow

from . import observed_data, static_gathering
from .discovery.notes import known_data_sources, source_key, web_verified_sources
from .state import known_data_usable, settled_artifact_type

READ_RULES = (
    "\nThe host inserts all observed JSON verbatim before your scripts run, at "
    "window.ARTIFACT_DATA. The source contracts name every stable data key and show "
    "the full shape and sample rows. Read the complete arrays from these keys to "
    "build the views. The contract shows actual runtime access expressions: an "
    "ARRAY is the array itself, not an object with a sample/array_length wrapper. "
    "Descriptive example elements are not extra fields on that runtime value. "
    "DO NOT transcribe or invent those arrays, include sample rows "
    "as substitutes, or create a script that assigns ARTIFACT_DATA. Generate only "
    "the presentation and interaction code around the host-provided values. "
    "Use compact CSS and DOM rendering rather than repeated row markup. "
    "For a map, window.ARTIFACT_PLACES[name] gives {lat, lon, name, country} for a place "
    "name exactly as in the data (a record's town and region joined as \"town, region\"), "
    "when it has one known match; list the names it lacks instead of guessing positions."
)
REPLACED_RULES = (
    "\nThe existing page read the previous build's data from window.ARTIFACT_DATA. This edit "
    "replaces that data with the caller-provided data, and the host inserts no "
    "window.ARTIFACT_DATA: embed the caller-provided data in the page and build every view from it."
)
MISSING_RULES = (
    "\nwindow.ARTIFACT_DATA does not hold what this run read from: {sources}. Any values it has for them are "
    "older. Take the newer ones from this run's observed output and write them into the page."
)
NOT_SAVED_WARNING = (
    "The data read for this page was not saved for it, so its figures may be copied by hand or come "
    "from the previous build. Check them against the source: "
)

_SCRATCHPAD_NAMED = re.compile(r"\bscratchpad\b|\bpad\s+`", re.IGNORECASE)
_JSON_RECORD = re.compile(r"[{\[]\s*[\"'\d-]")
_MIN_TABLE_LINES = 3
_UNNAMED_SOURCE = "the data read in scratchpad cells"


@dataclass(frozen=True)
class PageData:
    """What the host binds into one page. `replaced` is true when the page
    being edited binds data this build must not keep. `missing` names the
    sources this run read that `data` does not hold."""

    data: dict[str, Any] = field(default_factory=dict)
    contract: str = ""
    replaced: bool = False
    missing: tuple[str, ...] = ()

    @property
    def rules(self) -> str:
        """What the writer is told about the bound data, beside its contract."""
        if self.data:
            return READ_RULES
        return REPLACED_RULES if self.replaced else ""

    @property
    def must_be_read(self) -> bool:
        """Whether a page that never reads the data must show made-up values:
        the writer saw only a part of it, and nothing newer is missing."""
        return not self.missing and _shown_in_part(self.data, self.contract)


def _shown_in_part(data: dict, contract: str) -> bool:
    """Whether a key or value of `data` is not written out in `contract`."""
    pending: list[Any] = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif json.dumps(value, ensure_ascii=False) not in contract:
            return True
    return False


def existing_page(state, path) -> str:
    try:
        return read_bytes_nofollow(state.artifact_path, path, limit=8 * 1024 * 1024).decode("utf-8")
    except (OSError, UnicodeError):
        return ""


def saved_now(state) -> bool:
    """Whether this call wrote the hand-off file."""
    current = static_gathering.fingerprint(state.artifact_path)
    return current is not None and current != state.handoff_before


def handoff_id(state) -> str:
    """The identity of the hand-off this run may bind, or "". The checkpoint
    keeps it, so a call that continues the run binds the same file."""
    try:
        current = observed_data.identity(observed_data.read_handoff(state.artifact_path))
    except (OSError, ValueError, RecursionError):
        return ""
    return current if saved_now(state) or current == state.saved_handoff else ""


def _names_a_scratchpad(state) -> bool:
    """Whether `known_data` names a scratchpad, instead of the rows or next to
    them. Loose on purpose: text that does paste every row costs one extra
    round, while a pointer taken for the rows leaves the page without data."""
    return bool(_SCRATCHPAD_NAMED.search(state.known_data or ""))


def _holds_rows(text: str) -> bool:
    """Whether `text` contains a table: JSON records, or lines in a row that
    split into the same number of cells."""
    if len(_JSON_RECORD.findall(text)) >= _MIN_TABLE_LINES:
        return True
    lines = text.splitlines()
    for mark in ",|\t;":
        run = previous = 0
        for cells in (line.count(mark) for line in lines):
            run = run + 1 if cells and cells == previous else int(bool(cells))
            previous = cells
            if run >= _MIN_TABLE_LINES:
                return True
    return False


def _known_data_holds_values(state, *, final: bool) -> bool:
    """Whether a source marked `known_data` needs no file. A text that also
    names a scratchpad may hold only the first rows, so it counts only on the
    `final` finish, and only when it holds a table at all."""
    if not known_data_usable(state):
        return False
    return not _names_a_scratchpad(state) or (final and _holds_rows(state.known_data))


def unsaved_sources(state, inp: dict, *, final: bool) -> list[str]:
    """The declared sources of an html-app whose data should be in the
    hand-off file and is not. Empty when this call saved a valid file, when no
    cell ran and `known_data` holds the values itself, and for a source read
    from the web or marked as coming from such `known_data`. `final` is true
    when this finish stands, so gathering is not sent back again."""
    if settled_artifact_type(state) != "html-app":
        return []
    if not state.scratchpad_execs and (not _names_a_scratchpad(state) or handoff_id(state)):
        return []
    if saved_since(state, state.handoff_before):
        return []
    if not state.declared_sources:
        # Named by no source twice, the cells read nothing the page shows.
        return [] if state.data_save_requested else [_UNNAMED_SOURCE]
    elsewhere = known_data_sources(inp, usable=_known_data_holds_values(state, final=final))
    if state.web_calls:
        elsewhere |= web_verified_sources(inp)
    return [s for s in state.declared_sources if source_key(s) not in elsewhere]


def saved_since(state, before: "tuple | None") -> bool:
    """Whether a valid hand-off was written after `before` (`static_gathering.fingerprint`)."""
    try:
        static_gathering.validate_handoff(state.artifact_path, before)
    except (OSError, ValueError, RecursionError):
        return False
    return True


def save_request(state, sources: list[str]) -> str:
    path, problem = state.artifact_path / OBSERVED_DATA_FILENAME, ""
    if saved_now(state):
        try:
            observed_data.read_handoff(state.artifact_path)
        except (OSError, ValueError, RecursionError) as exc:
            problem = f" The file there cannot be used: {exc}"
    return (
        f"Not finished: the page takes its rows from `{path}`, and no valid data was saved there for: "
        f"{', '.join(sources)}.{problem} Run one cell that writes the complete rows and the calculated figures to "
        "that file (JSON, no credentials), then finish again. If every row and value the page shows is "
        "written out in the known data itself, or the page shows nothing your cells read, call "
        "finish_gathering again as it is."
    )


def collect(state, existing: str) -> PageData:
    """The data the page being built reads: this run's hand-off, or else what
    the `existing` page already binds."""
    # The normal pipeline collects again when the direct writer gave up.
    state.verify_warnings = [w for w in state.verify_warnings if not w.startswith(NOT_SAVED_WARNING)]
    handoff = None
    folder = state.artifact_path
    from_known_data = bool(state.known_data_verified)
    # The caller brought rows for every source since an earlier call saved the
    # file, so the file holds what those rows replace.
    superseded = from_known_data and set(state.declared_sources) <= set(state.known_data_verified)
    if saved_now(state) or (handoff_id(state) and not superseded):
        try:
            handoff = observed_data.read_handoff(folder)
            if OBSERVED_DATA_FILENAME not in state.internal_files:
                state.internal_files.append(OBSERVED_DATA_FILENAME)
            if observed_data.credential_bearing(handoff):
                handoff = None
                (folder / OBSERVED_DATA_FILENAME).unlink(missing_ok=True)
                state.verify_warnings.append(
                    "The structured source handoff contained credentials and was deleted, not embedded.")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, RecursionError):
            state.verify_warnings.append(
                "The structured source handoff could not be read; only observed tool output was used.")
    if state.unsaved_sources:
        state.verify_warnings.append(NOT_SAVED_WARNING + ", ".join(state.unsaved_sources))
    # A source the gathering verified by the caller's known data ran no cell
    # (`_complete_gathering`), so the data the existing page binds is the
    # previous build's: the edit binds none of it, and the writer builds the
    # page from the caller's rows.
    # Data refreshed by the dashboard refresh skill sits under the page's old key;
    # the unchanged hand-off vouches for it, so the rebuild keeps it.
    trusted = None
    if handoff is None:
        try:
            trusted = observed_data.read_handoff(folder)
        except (OSError, ValueError, RecursionError):
            pass
    # A page bound as files keeps its data in data/<name>.json; either form is read back.
    file_data = observed_data.read_bound_file(
        folder, existing, policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
    )
    replaced = from_known_data and bool(observed_data.previous_data(existing, trusted, file_data=file_data))
    data, contract = observed_data.collect(
        handoff, "" if from_known_data else existing, trusted, file_data=file_data,
    )
    missing = tuple(state.unsaved_sources)
    if data and missing:
        contract += MISSING_RULES.format(sources=", ".join(missing))
    return PageData(data=data, contract=contract, replaced=replaced, missing=missing)


def not_saved_warnings(state) -> tuple[str, ...]:
    """The warning about unsaved data, for a run whose page failed its browser check."""
    return tuple(w for w in state.verify_warnings if w.startswith(NOT_SAVED_WARNING))


def section(page: PageData) -> str:
    """The normal pipeline's `## Page data` kickoff section, or ""."""
    if page.data:
        return (
            f"## Page data\n{page.contract}\n{page.rules}\n"
            "The host embeds this data, so in the workflow's data step do not fetch, print or paste it."
        )
    return f"## Page data{page.rules}" if page.replaced else ""
