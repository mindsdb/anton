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

from anton.core.artifacts.data_files import data_paths
from anton.core.artifacts.internal_files import OBSERVED_DATA_FILENAME
from anton.core.backends.sandbox import read_policy_of
from anton.utils.nofollow import read_bytes_nofollow

from . import observed_data, static_gathering, sub_tools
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
OLDER_RULES = (
    "\nException: the data at window.ARTIFACT_DATA may be older than what this run read or was given, or lack a "
    "part of it{sources}. Where the caller-provided data or the observed output shown to you holds newer or "
    "missing values, write those into the page or program and take everything else from window.ARTIFACT_DATA. "
    "When they replace all of it, do not read window.ARTIFACT_DATA at all: the host then leaves it out of the page."
)
NOT_SAVED_WARNING = (
    "The page builder did not get these sources as saved data, so the page's figures for them are only as "
    "complete as what it was shown. Check the page against the source: "
)

# "scratchpad", "pad `x`", "variable `x`", "cell [3]" or "cell 3 of `x`", but not "battery cell 4".
_SCRATCHPAD_NAMED = re.compile(
    r"\bscratchpad|\bin pad\b|\b(?:pad|variables?)\s+`|\bcells?\s*(?:\[\d|\d+\s+(?:of|in)\s+`)", re.IGNORECASE)
UNNAMED_SOURCE = "the data read in scratchpad cells"
_PASTED_IN_FULL = ". A source whose rows `known_data` wrote out in full needs no check."
_LOST_FILE = "the data file an earlier call saved"
_UNREAD_WARNING = "The page does not read the data saved for it"


@dataclass(frozen=True)
class PageData:
    """What the host may bind into one page. `older_rules` is set when this run
    read or was given something `data` may not hold."""

    data: dict[str, Any] = field(default_factory=dict)
    contract: str = ""
    older_rules: str = ""

    @property
    def may_be_older(self) -> bool:
        return bool(self.older_rules)

    @property
    def rules(self) -> str:
        """What the writer is told about the bound data, beside its contract."""
        return READ_RULES + self.older_rules if self.data else ""

    def bound_in(self, code: str) -> dict[str, Any]:
        """The data that goes into the page written as `code`. A page that shows
        newer values and reads none of `data` goes without it: the next edit
        would take that data for what the page shows."""
        if self.may_be_older and not re.search("ARTIFACT_(?:DATA|PLACES)", observed_data.strip_binding(code)):
            return {}
        return self.data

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


def file_in_use(state) -> bool:
    """Whether `observed-data.json` holds data of this run or of the page being
    edited, so that a new save has to keep it. Otherwise it is left from
    before the page showed newer rows, and would bring the old ones back."""
    if not (state.artifact_path / OBSERVED_DATA_FILENAME).exists():
        return False
    page = existing_page(state, state.artifact_path / (state.primary or "index.html"))
    return bool(handoff_id(state)) or observed_data.strip_binding(page) != page


def file_is_current(state) -> bool:
    """Whether the run's hand-off was saved with this call's `known_data` at hand."""
    return bool(handoff_id(state)) and (
        saved_now(state) or cp.fingerprint(state.known_data) == state.saved_known_data
    )


def known_data_holds_values(state) -> bool:
    """Whether a source marked `known_data` needs no file. A text that names a
    scratchpad may hold only the first rows, or none, so its rows have to be
    saved. Loose on purpose: a full table costs one extra round, while a
    pointer taken for the rows leaves the page without data."""
    return known_data_usable(state) and not _SCRATCHPAD_NAMED.search(state.known_data)


def unsaved_sources(state, inp: dict, *, ran: bool) -> list[str]:
    """The declared sources of an html-app that are in no saved file, for a
    gathering that saved none itself. Without a cell that `ran` in it, these
    are the ones left from before, unless `known_data` points to rows the
    file was saved without. A source read from the web, or marked as coming
    from `known_data` that holds its values, needs no file."""
    holds_values = known_data_holds_values(state)
    pointed = known_data_usable(state) and not holds_values and not file_is_current(state)
    if not ran and not pointed:
        sources = [s for s in state.unsaved_sources if s in state.declared_sources]
    elif state.declared_sources:
        sources = state.declared_sources
    else:
        # Asked, and still no source named: the page shows nothing the cells read.
        return [] if state.data_save_requested else [UNNAMED_SOURCE]
    elsewhere = known_data_sources(inp, usable=holds_values)
    if state.web_calls:
        elsewhere |= web_verified_sources(inp)
    return [s for s in sources if source_key(s) not in elsewhere]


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
        + ("What you save replaces all the data the page has: keep the rows of the file that it still shows. "
           if file_in_use(state) else "")
        + "If every row and value the page shows is written out in the known data itself, finish again as "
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
    if saved or restored:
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
        state.verify_warnings.append(
            NOT_SAVED_WARNING + ", ".join(missing) + (_PASTED_IN_FULL if (state.known_data or "").strip() else ""))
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
    data, contract = observed_data.collect(handoff, existing, trusted, file_data=file_data)
    if handoff is not None:
        newer_values = known_data_holds_values(state) and not file_is_current(state)
        may_be_older = bool(missing) or (restored and bool(newer_values or state.web_calls))
    else:
        # A new iteration still has the notes of the run before it.
        web = state.web_calls or (state.web_notes and state.entry != cp.ENTRY_NEW_ITERATION)
        may_be_older = bool(data) and bool(
            missing or state.scratchpad_execs or web or (state.known_data or "").strip()
        )
    older_rules = OLDER_RULES.format(sources=": " + ", ".join(missing) if missing else "") if may_be_older else ""
    return PageData(data=data, contract=contract, older_rules=older_rules)


def drop_unread_files(state, page: PageData, code: str) -> None:
    """Delete the `data/observed.*` files of a page that goes without its data
    (`PageData.bound_in`). Only once the new page passed its checks: a failed
    build puts the old page back."""
    if not page.data or page.bound_in(code):
        return
    with state.page_lock:
        if state.abandoned.is_set():
            return
        for rel in data_paths(observed_data.DATA_FILE_NAME):
            if (path := sub_tools._sandboxed_path(state.artifact_path, rel)) is not None:
                path.unlink(missing_ok=True)
            if rel in state.files_written:
                state.files_written.remove(rel)


def data_warnings(warnings) -> tuple[str, ...]:
    """The `warnings` about the page's data, for a run that ends with a page that failed its browser check."""
    return tuple(w for w in warnings if w.startswith((NOT_SAVED_WARNING, _UNREAD_WARNING)))


def section(page: PageData) -> str:
    """The normal pipeline's `## Page data` kickoff section, or ""."""
    if not page.data:
        return ""
    return (
        f"## Page data\n{page.contract}\n{page.rules}\n"
        "The host embeds this data, whatever the other instructions say about embedding data: run no cell "
        "for it and do not print or paste it."
    )
