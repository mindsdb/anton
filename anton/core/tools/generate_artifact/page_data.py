"""The data an html-app page reads at `window.ARTIFACT_DATA`, for both page
builders: the direct writer (`fast_static`) and the normal pipeline.

Gathering saves the data to `observed-data.json` and the host puts it into the
page (`observed_data.bind`), so no model retypes it. A gathering that read data
and saved none is sent back once; after that the run goes on, and its result
names the sources the page has no saved data for.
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
from .discovery import checkpoint as cp
from .discovery.notes import known_data_sources, source_key, web_verified_sources
from .state import known_data_usable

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
OLDER_RULES = (
    "\nThis data may be older than what this run read or was given, or lack a part of it{sources}. Where the "
    "caller-provided data or the observed output shown to you holds newer or missing values, use those and "
    "write them into the page. Take everything else from this data."
)
NOT_SAVED_WARNING = (
    "The page builder did not get these sources as saved data, so the page's figures for them are only as "
    "complete as what it was shown. Check the page against the source: "
)

_SCRATCHPAD_NAMED = re.compile(r"\bscratchpad\b|\bpad\s+`", re.IGNORECASE)
_JSON_RECORD = re.compile(r"\{\s*[\"']|\[\s*\[")
# A bullet, or a name with a list behind it: "orders: id, date" or "orders (id, date)".
_LISTING = re.compile(r"\s*(?:[-*\u2022]\s|[\w ./`]*(?::\s|\())")
_MIN_ROWS = 3
UNNAMED_SOURCE = "the data read in scratchpad cells"
_LOST_FILE = "the data file an earlier call saved"
_UNREAD_WARNING = "The page does not read the data saved for it"


@dataclass(frozen=True)
class PageData:
    """What the host binds into one page. `replaced` is true when the page
    being edited binds data this build must not keep. `may_be_older` is true
    when this run read or was given something `data` may not hold."""

    data: dict[str, Any] = field(default_factory=dict)
    contract: str = ""
    replaced: bool = False
    may_be_older: bool = False

    @property
    def rules(self) -> str:
        """What the writer is told about the bound data, beside its contract."""
        if self.data:
            return READ_RULES
        return REPLACED_RULES if self.replaced else ""

    @property
    def must_be_read(self) -> bool:
        """Whether a page that never reads the data must show made-up values:
        the writer saw only a part of it, and has no other data to show."""
        return not self.may_be_older and _shown_in_part(self.data, self.contract)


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
    split into the same number of cells. A list of column names is no table."""
    if len(_JSON_RECORD.findall(text)) >= _MIN_ROWS:
        return True
    lines = [line for line in text.splitlines() if not _LISTING.match(line)]
    for mark in ",|\t;":
        cells = [line.count(mark) for line in lines]
        if any(cells[i] and len(set(cells[i:i + _MIN_ROWS])) == 1 for i in range(len(cells) - _MIN_ROWS + 1)):
            return True
    return False


def known_data_holds_values(state, *, final: bool = True) -> bool:
    """Whether a source marked `known_data` needs no file. A text that also
    names a scratchpad may hold only the first rows, so it counts only on the
    `final` finish, and only when it holds a table at all."""
    if not known_data_usable(state):
        return False
    return not _names_a_scratchpad(state) or (final and _holds_rows(state.known_data))


def unsaved_sources(state, inp: dict, *, ran: bool, final: bool) -> list[str]:
    """The declared sources of an html-app that are in no saved file, for a
    gathering that saved none itself. Without a cell that `ran` in it, these
    are the ones left from before, unless `known_data` only names a
    scratchpad. A source read from the web, or marked as coming from
    `known_data` that holds its values, needs no file. `final` is true when
    this finish stands, so gathering is not sent back again."""
    if not ran and (not _names_a_scratchpad(state) or handoff_id(state)):
        return [s for s in state.unsaved_sources if s in state.declared_sources]
    if not state.declared_sources:
        # Asked, and still no source named: the page shows nothing the cells read.
        return [] if state.data_save_requested else [UNNAMED_SOURCE]
    elsewhere = known_data_sources(inp, usable=known_data_holds_values(state, final=final))
    if state.web_calls:
        elsewhere |= web_verified_sources(inp)
    return [s for s in state.declared_sources if source_key(s) not in elsewhere]


def save_problem(state, before: "tuple | None") -> str:
    """Why no valid hand-off was written after `before`
    (`static_gathering.fingerprint`), or "" when one was."""
    try:
        static_gathering.validate_handoff(state.artifact_path, before)
    except (OSError, ValueError, RecursionError) as exc:
        return str(exc) or type(exc).__name__
    return ""


def save_request(state, sources: list[str], problem: str) -> str:
    return (
        f"Not finished: the page takes its rows from `{state.artifact_path / OBSERVED_DATA_FILENAME}`, and "
        f"no valid data was saved there for: {', '.join(sources)}. {problem} Run one cell that writes the "
        "complete rows and the calculated figures to that file (JSON, no credentials), then finish again. "
        "If every row and value the page shows is written out in the known data itself, finish again as "
        "before. If the page shows nothing your cells read from a source, finish without that source in "
        "`data_sources`."
    )


def collect(state, existing: str) -> PageData:
    """The data the page being built reads: this run's hand-off, or else what
    the `existing` page already binds."""
    # The normal pipeline collects again when the direct writer gave up.
    state.verify_warnings = [w for w in state.verify_warnings if not w.startswith(NOT_SAVED_WARNING)]
    folder, handoff = state.artifact_path, None
    saved = saved_now(state)
    restored = not saved and bool(handoff_id(state))
    has_values = known_data_holds_values(state)
    # The caller's rows stand for every source. Rows beside a scratchpad's
    # name may be only the first ones, so they replace nothing.
    replaces = (
        bool(state.known_data_verified) and has_values and not _names_a_scratchpad(state)
        and set(state.declared_sources) <= set(state.known_data_verified)
    )
    came_later = has_values and cp.fingerprint(state.known_data) != state.saved_known_data
    if saved or (restored and not (replaces and came_later)):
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
    missing = tuple(state.unsaved_sources)
    if state.saved_handoff and not saved and not restored:
        missing += (_LOST_FILE,)
    if missing:
        state.verify_warnings.append(NOT_SAVED_WARNING + ", ".join(missing))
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
    replaced = replaces and bool(observed_data.previous_data(existing, trusted, file_data=file_data))
    data, contract = observed_data.collect(
        handoff, "" if replaces else existing, trusted, file_data=file_data,
    )
    if handoff is not None:
        may_be_older = bool(missing) or (restored and bool(came_later or state.web_calls))
    else:
        # A new iteration still has the notes of the run before it.
        web = state.web_calls or (state.web_notes and state.entry != cp.ENTRY_NEW_ITERATION)
        may_be_older = bool(data) and bool(
            missing or state.scratchpad_execs or web or (state.known_data or "").strip()
        )
    if may_be_older:
        contract += OLDER_RULES.format(sources=": " + ", ".join(missing) if missing else "")
    return PageData(data=data, contract=contract, replaced=replaced, may_be_older=may_be_older)


def data_warnings(warnings) -> tuple[str, ...]:
    """The `warnings` about the page's data, for a run that ends with a page that failed its browser check."""
    return tuple(w for w in warnings if w.startswith((NOT_SAVED_WARNING, _UNREAD_WARNING)))


def section(page: PageData) -> str:
    """The normal pipeline's `## Page data` kickoff section, or ""."""
    if page.data:
        return (
            f"## Page data\n{page.contract}\n{page.rules}\n"
            "The host embeds this data, whatever the other instructions say about embedding data: run no cell "
            "for it and do not print or paste it."
        )
    return f"## Page data{page.rules}" if page.replaced else ""
