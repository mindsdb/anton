"""Cortex — Anton's executive memory coordinator.

Named for the Prefrontal Cortex (PFC), the brain's executive center that
orchestrates memory retrieval by sending top-down signals to the hippocampus
and other memory systems.

The dorsolateral PFC handles strategic retrieval — selecting which memories
to pull into working memory. The ventromedial PFC integrates across memory
systems to provide coherent context. The Cortex class mirrors both:

  - build_memory_context() → dlPFC: strategic retrieval for the system prompt
  - get_scratchpad_context() → vmPFC: integrating relevant knowledge for tools
  - encode() → executive decision to encode (directing the hippocampus)
  - encoding_gate() → encoding gate modulated by the memory mode

The Cortex coordinates two HippocampusProtocol instances (global + project scope),
like how the PFC coordinates retrieval from multiple brain memory systems. A host
can add a third, read-only one (`managed_hc`): rules and lessons an operator
manages, read ahead of the person's own and never written.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from anton.core.llm.tracing import tagged_trace
from anton.core.llm.structured import (
    generate_with_truncation_retry,
    no_preamble_instruction,
)
from anton.core.memory.base import (
    Engram,
    HippocampusProtocol,
    LearnedMemoryScope,
    MemoryPresence,
    MemoryRead,
)
from anton.core.memory.hippocampus import (
    Hippocampus,
    holds_entries,
    normalize_entry_text,
    normalize_prompt_line,
)

if TYPE_CHECKING:
    from anton.core.llm.client import LLMClient
    from anton.core.memory.episodes import EpisodicMemory

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Rule-retrieval observability (ENG-1390)
# ─────────────────────────────────────────────────────────────────────────────
# `_retrieve_relevant_rules` makes an LLM call during PROMPT ASSEMBLY, through
# the same `llm.code` entry point as the completion verifier and every other
# coding call — so it was indistinguishable from them in a trace, and its
# frequency was unknown. Measured retroactively before this shipped (ENG-1390):
# 1.77% of all LLM calls, 4 users, median 4.3k input tokens, p90 latency 23.9s
# added BEFORE the turn starts.
#
# Two sinks, because neither alone is sufficient:
#   * the trace tag isolates the call in Langfuse, but only for MindsHub-routed
#     traffic with a turn in flight;
#   * the analytics event works for every user and every provider, and is the
#     only way to observe the EXCEPTION outcome at all (a failed call leaves no
#     observation to count).
_RULE_RETRIEVAL_TAG = "rule-retrieval"
_RULE_RETRIEVAL_MAX_TOKENS = 256


def learned_memory_notice(
    scope: LearnedMemoryScope, presence: MemoryPresence = "unavailable"
) -> str:
    """Explain only the learned-memory state the host and store establish."""
    if scope == "off":
        status = "Learned memory is off. Stored memories are not read for this turn; their contents are unknown."
    elif scope == "unavailable":
        status = "Personal learned memory is unavailable for this turn. Do not claim that the user's saved memory is empty."
    elif scope == "shared":
        status = (
            "Learned memory is shared across people, not a private profile of this user. "
            "Do not attribute shared entries to this user without evidence. "
        )
        status += {
            "empty": "The shared store has no saved memories.",
            "present": "The shared store contains saved memories; retrieval may omit entries.",
            "unavailable": "The shared store's saved contents could not be verified.",
        }[presence]
    else:
        status = {
            "empty": "Personal learned memory is on. No personal memories are saved in the user's global or current project store yet.",
            "present": "Personal learned memory is on and contains saved memories. Retrieval may omit entries, so an empty context does not mean nothing is saved.",
            "unavailable": "Personal learned memory is on, but its saved contents could not be verified. Do not claim that nothing is saved.",
        }[presence]
    return (
        "## Learned memory status\n" + status + "\n"
        "Product instructions and operator-managed rules are not remembered user preferences. "
        "Do not present them as facts learned about the user."
    )


# Built once: `AntonSettings()` reads the environment, and while this call site
# is rare it sits on the latency-critical prompt-assembly path.
_analytics_settings = None


def _emit_rule_retrieval(**shape) -> None:
    """Report one rule-retrieval call's SHAPE to analytics.

    Counts, sizes and enums ONLY — never rule text and never the user message,
    both of which are user content (ENG-1390's security note, and the standing
    rule for this sink: numbers, names and IDs only).

    Every `extra` kwarg becomes a queryable PostHog property, so these parameter
    names are a published schema — renaming one breaks whatever reads it.
    Silent on failure: observability must never break prompt assembly.
    """
    global _analytics_settings
    try:
        if _analytics_settings is None:
            from anton.config.settings import AntonSettings

            _analytics_settings = AntonSettings()
        from anton.analytics import send_event

        send_event(
            _analytics_settings,
            "rule_retrieval",
            **{key: str(value) for key, value in shape.items()},
        )
    except Exception:
        logger.debug("rule_retrieval analytics event failed", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas — used by LLMClient.generate_object
# ─────────────────────────────────────────────────────────────────────────────


class _IdentityFacts(BaseModel):
    """Result of the identity-extraction LLM call.

    Each fact is a concise statement about who the user is (name, role,
    location, timezone, expertise, tools). Empty list when the messages
    say nothing about that.

    The facts land in the global profile, which every project reads, while
    the call sees only the user's messages and not the project they came
    from. So it saves no instruction on how to answer or work: the agent
    saves those as rules through `memorize`, where it can see the project
    and choose the scope.
    """

    facts: list[str] = Field(
        default_factory=list,
        description=(
            "Facts about who the user is, extracted from their messages. "
            "Each fact is a concise statement about the user. Examples: "
            "'Name: Jorge', 'Timezone: PST', 'Role: data engineer', "
            "'Works mostly in Python'. Never include an instruction or "
            "preference about how to answer or do the work, such as a "
            "currency, unit, format, tone or length, even when the user "
            "says 'always', and never include anything said about one "
            "project. Ignore transient conversation details. Return an "
            "empty list when the messages say nothing about who the user is."
        ),
    )


class _CompactionResult(BaseModel):
    """Result of the memory-compaction LLM call.

    Survivors are named by INDEX, never echoed back as text. Two reasons, and
    the first is why compaction was broken:

    - Echoing entries made the response scale with the whole file, so a file
      big enough to need compaction was also big enough to blow the output
      budget. Because a failed compaction leaves the file untouched, it then
      grew and failed again — once over the line, never compacted again.
    - Model text never reaches the file, so compaction can drop an entry but
      can never reword, truncate or corrupt one.

    The cost is that compaction selects, it does not rewrite: two entries that
    each hold a different detail can only both be kept, not combined.
    """

    keep: list[int] = Field(
        ...,
        description=(
            "Indices of the numbered entries to keep. Any index left out is "
            "deleted, so name every entry that should survive."
        ),
    )


_IDENTITY_EXTRACT_PROMPT = """\
Extract facts about who the user is from these messages: their name, role, team, location, time zone, language, expertise and the tools they use. The profile you write applies in every project the user has, and the messages come from one of them. So leave out every instruction or preference about how to answer or do the work, such as a currency, unit, format, tone or length, even when the user says "always": the agent saves those as rules, with their own scope. Leave out anything the user says about one project. Ignore transient conversation details. Return an empty list when the messages say nothing about who the user is.
"""

_COMPACTION_PROMPT = """\
You are a memory compaction system. The user message is a numbered list of memory entries. Report the indices of the entries to keep:
1. Of exact duplicates, keep one
2. Where several entries say the same thing differently, keep only the clearest of them — you cannot reword an entry, only choose between the ones you were given
3. Drop entries superseded by newer, more specific ones
4. Keep every unique, useful entry

An index you leave out is deleted. Be conservative — when in doubt, keep the entry: two overlapping entries cost less than losing what only one of them said.
"""

# The `## ` headings of `rules.md`, in file order. `_save_rules_unlocked`
# writes exactly these three and `get_rules` reads each entry's `kind` off them,
# so compaction has to round-trip the same set. First one doubles as the
# fallback heading.
# They are also the only sections the system prompt renders, so a rule under
# any other heading is neither shown nor counted in memory_read.
_RULE_SECTIONS = ("always", "never", "when")


def _rule_section(engram: Engram) -> str:
    """The section a rule engram renders under; a rule with no kind takes the
    fallback heading."""
    return (engram.kind or _RULE_SECTIONS[0]).lower()


# The headings a compaction rebuild writes itself, by file kind, lowercased.
_REBUILT_HEADINGS = {
    "rules": frozenset({"# rules", *(f"## {name}" for name in _RULE_SECTIONS)}),
    "lesson": frozenset({"# lessons"}),
}

# Where a typed line goes back (the keys of `CompactionInput.notes`), besides
# an entry's index (after that entry) and a section name (under its heading).
_TITLE = "title"
_TAIL = "tail"


def _read_memory_text(path: Path) -> str | None:
    """A memory file's text; None when it is gone."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def _parse_memory_entries(
    text: str, kind: Literal["rules", "lesson"]
) -> tuple[list[str], list[str], dict[int | str, list[str]]]:
    """A memory file's `- ` entries with the section each one sits under, and
    its other lines that a rebuild does not write itself, by where they sat.

    Entries above the first heading (a hand-edited file) are kept rather than
    dropped, under the same heading the keyword pass defaulted to. Headings
    outside `_RULE_SECTIONS` fold into the first one too. The other lines are
    text a person typed into the file; a rebuild puts each back after the
    entry or heading it followed.
    """
    rebuilt = _REBUILT_HEADINGS[kind]
    sections: list[str] = []
    entries: list[str] = []
    notes: dict[int | str, list[str]] = {}
    section = _RULE_SECTIONS[0]
    anchor: int | str = _TITLE
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            anchor = len(entries)
            sections.append(section)
            entries.append(stripped)
            continue
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered in rebuilt:
            if lowered.startswith("## "):
                section = anchor = lowered[3:]
            continue
        if kind == "rules" and lowered.startswith("## "):
            # get_rules files the rules below a heading under its name, and
            # shows none of an unknown one. At the end of the file the heading
            # cannot hide the rules that fold into the first section.
            section = _RULE_SECTIONS[0]
            anchor = _TAIL
        notes.setdefault(anchor, []).append(line.rstrip())
    return sections, entries, notes


# Rules + lessons in one tier above which that tier is due for compaction.
COMPACTION_THRESHOLD = 20

# A file with fewer entries is left alone: too short to be worth a model call.
COMPACTION_MIN_ENTRIES = 8


@dataclass(frozen=True)
class CompactionInput:
    """One memory file as read before the compaction model call."""

    kind: Literal["rules", "lesson"]
    # The whole file, None when it is missing: the apply compares against it.
    text: str | None
    sections: list[str]
    entries: list[str]
    # Typed lines that are not entries, by the entry index or section they
    # follow, or `_TITLE` / `_TAIL`.
    notes: dict[int | str, list[str]]


def read_compaction_input(path: Path, kind: Literal["rules", "lesson"]) -> CompactionInput:
    """Read a memory file for compaction. Plain file I/O, kept apart from the
    model call so a server can run it off its event loop."""
    if kind not in _REBUILT_HEADINGS:
        raise ValueError(f"cannot compact {kind!r} entries")
    text = _read_memory_text(path)
    sections, entries, notes = _parse_memory_entries(text or "", kind)
    return CompactionInput(kind=kind, text=text, sections=sections, entries=entries, notes=notes)


@dataclass(frozen=True)
class CompactionPlan:
    """The rebuilt file for one compaction, not yet written."""

    source: CompactionInput
    content: str
    kept: int

    def apply(self, hc: Hippocampus) -> bool:
        """Write the plan to `hc`'s file of the same kind; returns whether it was written."""
        path = hc.entry_file(self.source.kind)
        # The rebuild comes from the read before the model call. A memory
        # written meanwhile, by this session or another process sharing the
        # file, is on disk but not in that read, so a rewrite would erase it.
        # The whole text is compared, so an edit to a line that is not an entry
        # counts too. The check and the replace run under the file's writer
        # lock; compaction can wait for a later pass, the memory cannot be
        # recovered.
        if not hc.rewrite_if_unchanged(
            path, self.content, read=_read_memory_text, snapshot=self.source.text
        ):
            now = _read_memory_text(path)
            logger.info(
                "memory-compaction: %s changed during the model call "
                "(%d entries read, %d now), skipped",
                path.name,
                len(self.source.entries),
                len(_parse_memory_entries(now or "", self.source.kind)[1]),
            )
            return False

        # The only record that the file changed size, and the only pressure
        # against over-pruning: naming survivors by index makes dropping most
        # of the file a *shorter* answer than keeping it, so the call itself no
        # longer penalises it. Counts only — the entries are user content.
        logger.info(
            "memory-compaction: %s kept %d of %d entries",
            path.name,
            self.kept,
            len(self.source.entries),
        )
        return True


async def plan_compaction(llm: LLMClient, source: CompactionInput) -> CompactionPlan | None:
    """Ask the coding model which entries to keep and rebuild the file from them.

    Touches no file. None when there is nothing to do: a short file, a failed
    model call, or an answer that kept nothing.
    """
    sections, entries = source.sections, source.entries
    if len(entries) < COMPACTION_MIN_ENTRIES:
        return None

    # Numbers replace the `- ` marker so each line carries one, and the
    # `<!-- ... -->` comment stays: its `ts` is how the model can tell which
    # of two overlapping entries supersedes the other.
    numbered = "\n".join(
        f"{i}. {entry.removeprefix('- ')}" for i, entry in enumerate(entries, 1)
    )

    try:
        # The response is a list of integers, so it no longer scales with
        # the file. The ladder stays because the narration some models emit
        # before the forced tool call does not shrink with it.
        gen_fn = (
            llm.generate_object_router
            if callable(getattr(type(llm), "generate_object_router", None))
            else llm.generate_object_code
        )
        result: _CompactionResult = await generate_with_truncation_retry(
            gen_fn,
            _CompactionResult,
            system=_COMPACTION_PROMPT + no_preamble_instruction(_CompactionResult),
            messages=[{"role": "user", "content": numbered}],
            budgets=(4096, 8192),
            log=logger,
            subsystem="memory-compaction",
        )
        # Entries are copied from `entries`, never from the response, so a
        # bad index costs at most the entry it failed to name and can never
        # alter one. Walking the file also bounds the indices for free:
        # duplicates collapse into the set, invented ones never come up.
        keep = set(result.keep)
        kept = {i for i in range(len(entries)) if i + 1 in keep}
    except Exception as exc:
        # Don't corrupt memory on failure — but never silently: an
        # unlogged swallow made a dead memory subsystem indistinguishable
        # from a working one. Type name only; the message can
        # quote conversation-derived content.
        logger.warning(
            "memory-compaction failed (%s) — keeping the file as-is",
            type(exc).__name__,
        )
        return None

    # Nothing usable came back — a model that named no valid index gets to
    # leave memory alone, not to empty it.
    if not kept:
        return None

    # Rebuild the file. Every entry still carries the `- ` prefix it was
    # selected by, so nothing here has to re-add one. A typed line goes back
    # after the entry it followed, kept or dropped, so it stays in place.
    notes = source.notes
    if source.kind == "rules":
        # Each entry goes back under its own heading and no other, so the
        # rewrite is idempotent — a rule cannot be filed twice.
        lines = ["# Rules", ""]
        if _TITLE in notes:
            lines.extend([*notes[_TITLE], ""])
        for name in _RULE_SECTIONS:
            lines.append(f"## {name.capitalize()}")
            lines.extend(notes.get(name, []))
            for i, (section, entry) in enumerate(zip(sections, entries)):
                if section != name:
                    continue
                if i in kept:
                    lines.append(entry)
                lines.extend(notes.get(i, []))
            lines.append("")
        if _TAIL in notes:
            lines.extend([*notes[_TAIL], ""])
        content = "\n".join(lines[:-1]) + "\n"
    else:
        lines = ["# Lessons", *notes.get(_TITLE, [])]
        for i, entry in enumerate(entries):
            if i in kept:
                lines.append(entry)
            lines.extend(notes.get(i, []))
        content = "\n".join(lines) + "\n"
    return CompactionPlan(source=source, content=content, kept=len(kept))


class ForgetRequest(BaseModel):
    """One saved memory line the agent asks to remove, as the forget tool takes it.

    `text` is the line as the prompt shows it (normalize_prompt_line). `scope`
    names the tier to search: "global", "project", or "any" for both.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    scope: Literal["global", "project", "any"]

    @field_validator("text")
    @classmethod
    def _names_a_line(cls, text: str) -> str:
        if not normalize_prompt_line(text):
            raise ValueError("text names no saved line")
        return text


class MemoryMatch(NamedTuple):
    """A saved entry a forget request names: its tier, its slot and the entry."""

    tier: Literal["global", "project"]
    slot: Literal["rule", "lesson", "profile"]
    entry: Engram


@dataclass
class ForgetResult:
    """What Cortex.forget did with a list of requests.

    `removed` holds the entries it deleted. `pending` holds the entries it
    matched and left for the host to delete after the turn (a cloud turn's
    cortex). `cancelled` holds withdrawn saves from this turn. `failed`
    holds entries whose deletion failed. `not_found` holds unmatched requests.
    """

    removed: list[MemoryMatch]
    pending: list[MemoryMatch]
    not_found: list[ForgetRequest]
    cancelled: list[MemoryMatch] = field(default_factory=list)
    failed: list[MemoryMatch] = field(default_factory=list)


#: A learned tier's section heading in the preferences build_memory_context
#: renders, with the section's name; "Project Rules" shows the project tier
#: and the other two the global tier.
_LEARNED_PREFERENCE_HEADING = re.compile(
    r"## (?:Your|Shared) Memory — (Identity|Global Rules|Project Rules)"
)

#: A rule kind's subheading in a rules section, as _format_rules_engrams
#: renders it.
_RULE_KIND_HEADING = re.compile("## (?:" + "|".join(s.capitalize() for s in _RULE_SECTIONS) + ")")


def drop_forgotten_lines(preferences: str, matches: list[MemoryMatch]) -> str:
    """`preferences` (Cortex.prompt_preferences) without the lines that show `matches`.

    A line goes only from a section of its match's own tier. The operator's
    sections and the other tier's keep a line with the same text, since
    those entries are still saved. A learned section left with headings
    alone goes too, as build_memory_context leaves out a tier with nothing
    saved, and so does a rule kind's subheading whose rules all went.
    """
    dropped = {(match.tier, normalize_entry_text(match.entry.text)) for match in matches}
    kept: list[str] = []
    tier: str | None = None
    # Where the current learned section starts in `kept`, or None outside one.
    start: int | None = None

    def close_section() -> None:
        if start is None:
            return
        section = kept[start:]
        if not holds_entries("\n".join(section)):
            del kept[start:]
            return
        kept[start:] = [
            line
            for k, line in enumerate(section)
            if not (
                _RULE_KIND_HEADING.fullmatch(line.strip())
                and next((rest for rest in section[k + 1 :] if rest.strip()), "#").lstrip().startswith("#")
            )
        ]

    for line in preferences.splitlines():
        heading = _LEARNED_PREFERENCE_HEADING.fullmatch(line.strip())
        if heading or line.startswith("## Operator Memory"):
            close_section()
            start = len(kept) if heading else None
        if heading:
            tier = "project" if heading.group(1) == "Project Rules" else "global"
        elif line.startswith("## Operator Memory"):
            tier = None
        elif tier is not None and (tier, normalize_prompt_line(line)) in dropped:
            continue
        kept.append(line)
    close_section()
    return "\n".join(kept).rstrip()


class Cortex:
    """Executive coordinator for Anton's memory systems.

    Manages two HippocampusProtocol instances (global + project scope), decides what
    memories to load into working memory (the context window), and gates
    encoding based on the current memory mode (the neuromodulatory setting).

    An optional third store, `managed_hc`, is read-only: its rules, lessons and
    scratchpad wisdom are read ahead of the person's own, and nothing here writes
    it. `encode`, compaction, vacuum, identity extraction and the project-profile
    move name only `global_hc` and `project_hc`.
    """

    def __init__(
        self,
        global_hc: HippocampusProtocol,
        project_hc: HippocampusProtocol,
        mode: str = "autopilot",
        llm_client: LLMClient | None = None,
        episodic: EpisodicMemory | None = None,
        *,
        managed_hc: HippocampusProtocol | None = None,
    ) -> None:
        """Initialize the executive with the global and project stores, plus an optional read-only managed store.

        Args:
            global_hc: Memory store for cross-project memories (global scope)
            project_hc: Memory store for project-specific memories
            mode: Memory mode — autopilot|copilot|off (encoding gate)
            llm_client: For LLM-assisted operations (profile extraction, compaction)
            episodic: For logging memory_read/memory_write events per session
            managed_hc: Read-only store an operator manages. Its rules and
                lessons are read ahead of the person's own; its profile is
                never read, and nothing writes it.
        """
        self.global_hc = global_hc
        self.project_hc = project_hc
        self.managed_hc = managed_hc
        self.mode = mode
        self._llm = llm_client
        self._episodic = episodic
        self._seen_texts: set[str] = set()
        self._turn_count = 0
        # What the latest build_memory_context and get_scratchpad_context read
        # from the learned tiers; memory_read combines them.
        self._prompt_read: MemoryRead | None = None
        self._scratchpad_read = 0
        # The sections of the latest system prompt that say who the user is
        # and how to work; see prompt_preferences.
        self._prompt_preferences = ""

        # A comparison can read the user's stores but must never migrate
        # legacy data. Leave those entries for a subsequent writable turn.
        if self.mode != "off":
            self._move_project_identity()

    def pin_revision(self, *, read_learned: bool) -> tuple:
        stores = [self.managed_hc]
        if read_learned:
            stores.extend((self.global_hc, self.project_hc))
        return tuple(hc.pin_revision() if isinstance(hc, Hippocampus) else hc for hc in stores)

    @property
    def memory_read(self) -> MemoryRead | None:
        """The learned memory the latest system prompt and scratchpad
        description held, or None before build_memory_context has run."""
        if self._prompt_read is None:
            return None
        return replace(self._prompt_read, scratchpad=self._scratchpad_read)

    @property
    def prompt_preferences(self) -> str:
        """The rules and identity the latest build_memory_context rendered.

        These are the operator's rules, the user's identity, and the global and
        project rules, as the same sections the system prompt holds. Lessons
        and the datasource topic are left out: they record what happened
        before, not how the user wants the work done. With learned memory
        shared, the shared-memory notice leads them, as it leads the prompt's
        sections. Empty before build_memory_context has run and when no such
        section applied; with learned memory off or unavailable, only the
        operator's rules.
        """
        return self._prompt_preferences

    def _move_project_identity(self) -> None:
        """Move identity lines that landed in project scope up to `global_hc`.

        One-time migration: identity is singular and global. Any entries that
        landed in project scope from the old encode() bug are merged upward.
        Global wins on key conflicts — orphaned entries are likely stale
        (the bug wrote them; the user may have since corrected to global),
        so we only import keys that don't already exist globally.

        The target is always `global_hc`, never `managed_hc`. This runs on
        every construction, and a host builds a Cortex per turn, so a global
        tier that can't be written must not fail the turn: the move is logged
        and skipped, and the project lines stay for a later turn.
        """
        orphaned = [e.text for e in self.project_hc.get_identities()]
        if not orphaned:
            return
        existing_global_keys = {
            e.text.split(":", 1)[0].strip().lower()
            for e in self.global_hc.get_identities()
            if ":" in e.text
        }
        to_migrate = [
            fact
            for fact in orphaned
            if not (
                ":" in fact
                and fact.split(":", 1)[0].strip().lower() in existing_global_keys
            )
        ]
        try:
            if to_migrate:
                self.global_hc.rewrite_identity(to_migrate)
            self.project_hc.clear_identity()
        except (OSError, UnicodeError) as exc:
            # Type name only; the message can quote a path under the person's
            # memory folder.
            logger.warning("memory: project profile not moved (%s)", type(exc).__name__)

    # ~6000 chars ≈ ~1500 tokens — above this, use LLM to filter rules
    _RULES_BUDGET_CHARS = 6000

    # Each lesson tier — the operator's and each of the person's — gets this
    # budget, counted apart from the others.
    _LESSONS_BUDGET_TOKENS = 1000

    _RULES_RETRIEVAL_PROMPT = """\
Given the user's current message, select only the numbered conditional (When/If) rules \
below that are relevant. Return ONLY their rule numbers as a comma-separated list \
(for example: 1, 4, 7), or NONE if none apply. Do NOT repeat the rule text, explain, \
or invent numbers.
"""

    # Rendering first doesn't tell the model which tier wins, so the first
    # Operator Memory heading says it.
    _OPERATOR_PRECEDENCE = (
        "The operator's rules and lessons apply to everyone and win over Your Memory "
        "when the two conflict."
    )

    def _learned_memory_presence(self) -> MemoryPresence:
        """An older/custom store without an unfiltered read reports unknown."""
        try:
            states = [
                getattr(store, "memory_presence")()
                for store in (self.global_hc, self.project_hc)
            ]
        except Exception:
            return "unavailable"
        if any(state not in ("empty", "present") for state in states):
            return "unavailable"
        return "present" if "present" in states else "empty"

    async def build_memory_context(
        self, user_message: str = "", *, learned_memory_scope: LearnedMemoryScope | None = None
    ) -> str:
        """Assemble memories for the system prompt — the 'working memory' load.

        Like the dlPFC performing strategic retrieval: selects what enters
        the context window based on relevance and budget.

        Args:
            user_message: Current user message for cue-dependent retrieval.
                When rules exceed the token budget, only relevant rules are loaded.
            learned_memory_scope: Host-declared scope for a self-hosted turn.
                None preserves the existing prompt. Off or unavailable skips
                learned stores while still reading the operator's managed layer.
        """
        sections: list[str] = []
        # The rule and identity sections, also kept for prompt_preferences.
        preferences: list[str] = []
        read_learned = learned_memory_scope not in ("off", "unavailable")
        notice = ""
        if learned_memory_scope is not None:
            presence = self._learned_memory_presence() if read_learned else "unavailable"
            notice = learned_memory_notice(learned_memory_scope, presence)
            sections.append(notice)
        memory_label = "Shared Memory" if learned_memory_scope == "shared" else "Your Memory"
        operator_precedence = self._OPERATOR_PRECEDENCE.replace("Your Memory", memory_label)

        # Identity (global only — identity is singular). Read before the rule
        # filters below await, as it always has been; it renders after the
        # operator's sections. Its lines are counted here too, before the
        # await gives another turn the chance to rewrite profile.md.
        identity = self.global_hc.recall_identities() if read_learned else ""
        if not holds_entries(identity):
            # A profile left with its heading alone, as forgetting its last
            # fact leaves it, recalls nothing.
            identity = ""
        profile_lines = len(self.global_hc.get_identities()) if identity else 0

        # Rules (with smart retrieval) for the operator's layer, then global,
        # then project. get_rules(exclude_scratchpad_when=True) drops
        # scratchpad-related "when" rules — those are already injected into the
        # scratchpad tool description by get_scratchpad_context(), and showing
        # them here too would double their token cost. Each tier's filter can be
        # a model call, and the user waits on them before the first reply
        # token, so they run concurrently. An empty tier returns at once with
        # no model call.
        managed_rules = (
            self.managed_hc.get_rules(exclude_scratchpad_when=True)
            if self.managed_hc is not None
            else []
        )
        managed_engrams, global_engrams, project_engrams = await asyncio.gather(
            self._retrieve_relevant_rules(managed_rules, user_message),
            self._retrieve_relevant_rules(
                self.global_hc.get_rules(exclude_scratchpad_when=True) if read_learned else [],
                user_message,
            ),
            self._retrieve_relevant_rules(
                self.project_hc.get_rules(exclude_scratchpad_when=True) if read_learned else [],
                user_message,
            ),
        )

        # 1. Operator rules and lessons, ahead of everything the person's own
        # tiers hold. The first operator heading carries the precedence line.
        # The lessons get the same budget as each of the person's tiers,
        # counted apart from theirs. Deduplicate normalized duplicates within
        # each tier so repeated consolidation never bloats a tier's block.
        managed_engrams = self._dedupe_engrams(managed_engrams, set())
        if managed_engrams:
            preferences.append(
                f"## Operator Memory — Rules\n{operator_precedence}\n"
                f"{self._format_rules_engrams(managed_engrams)}"
            )
            sections.append(preferences[-1])
        if self.managed_hc is not None:
            managed_lessons = self._dedupe_lessons_text(
                self.managed_hc.recall_lessons(
                    token_budget=self._LESSONS_BUDGET_TOKENS, exclude_scratchpad=True
                ),
                set(),
            )
            if managed_lessons:
                precedence = "" if managed_engrams else f"{operator_precedence}\n"
                sections.append(f"## Operator Memory — Lessons\n{precedence}{managed_lessons}")

        if not read_learned:
            self._prompt_read = MemoryRead(learned=False)
            self._prompt_preferences = "\n\n".join(preferences)
            return "\n\n" + "\n\n".join(sections)

        # 2. Identity
        if identity:
            preferences.append(f"## {memory_label} — Identity\n{identity}")
            sections.append(preferences[-1])

        # 3. Global rules, then 4. project rules.
        global_engrams = self._dedupe_engrams(global_engrams, set())
        if global_engrams:
            preferences.append(
                f"## {memory_label} — Global Rules\n{self._format_rules_engrams(global_engrams)}"
            )
            sections.append(preferences[-1])
        project_engrams = self._dedupe_engrams(project_engrams, set())
        if project_engrams:
            preferences.append(
                f"## {memory_label} — Project Rules\n{self._format_rules_engrams(project_engrams)}"
            )
            sections.append(preferences[-1])
            for engram in project_engrams:
                self._log_read_engram(engram)

        # 5. Global lessons. recall_lessons() excludes scratchpad-related
        # entries internally — same reasoning as the rules exclusion above.
        global_lessons = self._dedupe_lessons_text(
            self.global_hc.recall_lessons(
                token_budget=self._LESSONS_BUDGET_TOKENS, exclude_scratchpad=True
            ),
            set(),
        )
        if global_lessons:
            sections.append(f"## {memory_label} — Global Lessons\n{global_lessons}")

        # 6. Project lessons — same scratchpad exclusion.
        project_lessons = self._dedupe_lessons_text(
            self.project_hc.recall_lessons(
                token_budget=self._LESSONS_BUDGET_TOKENS, exclude_scratchpad=True
            ),
            set(),
        )
        if project_lessons:
            sections.append(f"## {memory_label} — Project Lessons\n{project_lessons}")
            if self._episodic is not None:
                for engram in self.project_hc.get_lessons(
                    token_budget=self._LESSONS_BUDGET_TOKENS, exclude_scratchpad=True
                ):
                    self._log_read_engram(engram)

        # 7. Minds datasource context (auto-loaded if present)
        minds_topic = self.project_hc.recall_topic("minds-datasource")
        if minds_topic:
            sections.append(f"## Minds — Datasource Context\n{minds_topic}")

        # The entries the sections above hold. Rules are counted from the
        # engrams the sections rendered, and profile lines beside the identity
        # read. Lessons are read again: get_lessons with the arguments
        # recall_lessons took returns the entries it rendered.
        lessons = 0
        for text, hc in ((global_lessons, self.global_hc), (project_lessons, self.project_hc)):
            if text:
                lessons += len(hc.get_lessons(token_budget=self._LESSONS_BUDGET_TOKENS, exclude_scratchpad=True))
        self._prompt_read = MemoryRead(
            learned=True,
            rules=sum(
                1 for e in (*global_engrams, *project_engrams) if _rule_section(e) in _RULE_SECTIONS
            ),
            lessons=lessons,
            profile_lines=profile_lines,
        )
        if learned_memory_scope == "shared" and preferences:
            # Shared entries may be another person's. The page build reads
            # these sections too, so it gets the notice the agent gets.
            preferences.insert(0, notice)
        self._prompt_preferences = "\n\n".join(preferences)

        if not sections:
            return ""

        return "\n\n" + "\n\n".join(sections)

    @staticmethod
    def _norm_memory_text(text: str) -> str:
        """Normalize memory text for duplicate suppression across tiers."""
        return " ".join(text.strip().lower().rstrip(".").split())

    @classmethod
    def _dedupe_engrams(cls, engrams: list[Engram], seen: set[str]) -> list[Engram]:
        """Drop engrams whose normalized text was already rendered in this or an earlier tier."""
        out: list[Engram] = []
        for e in engrams:
            key = cls._norm_memory_text(e.text)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(e)
        return out

    @classmethod
    def _dedupe_lessons_text(cls, text: str, seen: set[str]) -> str:
        """Drop duplicate lesson bullet lines (case/whitespace/trailing-period normalized)."""
        if not text:
            return ""
        kept_lines: list[str] = []
        has_entry = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                body = re.sub(r"\s*<!--[\s\S]*?-->\s*$", "", stripped[2:]).strip()
                key = cls._norm_memory_text(body)
                if key in seen:
                    continue
                if key:
                    seen.add(key)
                has_entry = True
                kept_lines.append(line)
            else:
                kept_lines.append(line)
        if not has_entry:
            return ""
        return "\n".join(kept_lines) + ("\n" if text.endswith("\n") else "")

    @staticmethod
    def _format_rules_engrams(engrams: list[Engram]) -> str:
        """Format rule engrams to section display format (## Always / Never / When)."""
        by_kind: dict[str, list[Engram]] = {}
        for e in engrams:
            by_kind.setdefault(_rule_section(e), []).append(e)
        parts: list[str] = []
        for section in _RULE_SECTIONS:
            items = by_kind.get(section, [])
            if items:
                parts.append(f"## {section.capitalize()}")
                parts.extend(f"- {e.text}" for e in items)
        return "\n".join(parts)

    @staticmethod
    def _parse_retrieved_rules(result: str, when_engrams: list[Engram]) -> list[Engram]:
        """Parse either compact 1-based rule indices (`1, 4, 7`) or verbatim echoed lines."""
        body = result.strip()
        if body.startswith("```"):
            body = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", body).strip()
        body = body.strip("`").strip()
        body_no_prefix = re.sub(r"^(?:rules?\s*[:\-]\s*)", "", body, flags=re.I).strip()
        if body_no_prefix and re.fullmatch(r"(?:[\s,;\-\u2022\*#]*\d+\.?)+[\s,;\.]*", body_no_prefix):
            indices = {int(tok) for tok in re.findall(r"\d+", body_no_prefix)}
            return [e for i, e in enumerate(when_engrams, start=1) if i in indices]

        returned = {
            re.sub(r"^(?:-\s+|\d+\.\s+)", "", line.strip()).strip()
            for line in result.splitlines()
            if line.strip()
        }
        return [e for e in when_engrams if e.text in returned]

    async def _retrieve_relevant_rules(
        self, engrams: list[Engram], user_message: str
    ) -> list[Engram]:
        """Filter rule engrams to those relevant to the current user message.

        Brain analog: dlPFC cue-dependent recall — the prefrontal cortex
        selects which memories to activate based on current goals, rather
        than loading everything into working memory.

        Always/Never rules are behavioral constraints — always loaded in full.
        Only conditional (When/If) rules are filtered by relevance.
        If rules are under budget or no LLM is available, returns as-is.
        """
        if not user_message or self._llm is None:
            return engrams

        if len(self._format_rules_engrams(engrams)) <= self._RULES_BUDGET_CHARS:
            return engrams

        mandatory = [e for e in engrams if (e.kind or "").lower() in ("always", "never")]
        when_engrams = [e for e in engrams if (e.kind or "").lower() == "when"]

        if not when_engrams:
            return engrams

        when_text = "\n".join(f"- {e.text}" for e in when_engrams)
        if len(when_engrams) <= 5 and len(when_text) < 1200:
            return engrams

        # Static numbered rules sit in `system` so repeated turns and
        # conversations against the same rule set hit prompt cache, while the
        # per-turn `user_message` rides alone in `messages`.
        numbered_rules = "\n".join(
            f"{i}. {e.text}" for i, e in enumerate(when_engrams, start=1)
        )
        retrieval_system = f"{self._RULES_RETRIEVAL_PROMPT.rstrip()}\n\nRules:\n{numbered_rules}"

        # ENG-1390 instrumentation. Purely observational — every branch below
        # produces exactly the value it produced before. What is new is that the
        # branches are now DISTINGUISHABLE: `filtered_when = when_engrams` is
        # reached three different ways (no exact match, empty response, exception)
        # and all three are byte-identical in their effect on the prompt, so a
        # count of invocations could never tell a working filter from a broken one.
        # Measured shares before this shipped: 55.7% filtered, 30.2% dropped_all,
        # 14.2% kept_all_no_match, plus an exception rate that was unobservable.
        outcome = "error"
        kept = len(when_engrams)
        stop_reason = ""
        usage = None
        early: list[Engram] | None = None
        started = time.monotonic()
        try:
            # Prefer the lightweight router role (effort=none) when defined on
            # the client class; fall back to `code` for test doubles / older clients.
            filter_call = (
                self._llm.route
                if callable(getattr(type(self._llm), "route", None))
                else self._llm.code
            )
            # Isolate this call from every other auxiliary caller in the trace.
            with tagged_trace(_RULE_RETRIEVAL_TAG):
                response = await filter_call(
                    system=retrieval_system,
                    messages=[
                        {
                            "role": "user",
                            "content": f"User message: {user_message}",
                        }
                    ],
                    max_tokens=_RULE_RETRIEVAL_MAX_TOKENS,
                )
            usage = getattr(response, "usage", None)
            stop_reason = getattr(response, "stop_reason", None) or ""
            result = response.content.strip()
            cleaned = result.strip("`").strip().rstrip(".")
            if cleaned.upper() == "NONE":
                # A fourth outcome the ticket did not name: EVERY conditional rule
                # is discarded. The opposite of the permissive fallback, and ~30%
                # of calls.
                outcome, kept, early = "dropped_all", 0, mandatory
            elif result:
                filtered_when = self._parse_retrieved_rules(result, when_engrams)
                if not filtered_when:
                    # Neither valid rule indices nor exact verbatim lines
                    # matched — keep everything as the permissive fallback.
                    outcome, filtered_when = "kept_all_no_match", when_engrams
                else:
                    outcome, kept = "filtered", len(filtered_when)
            else:
                outcome, filtered_when = "kept_all_empty", when_engrams
        except asyncio.CancelledError:
            # A user pressing STOP, or an abandoned SSE stream, cancels the turn
            # mid-call. `CancelledError` is a BaseException, so `except Exception`
            # below does NOT catch it — but the `finally` still fires, and without
            # this branch every user abort was reported as `error`, inflating the
            # filter-failure rate in the one metric this instrumentation exists to
            # produce. Reported distinctly and re-raised: cancellation is not ours
            # to swallow. (`kept_rules` is meaningless here — no decision was
            # reached — which is why consumers must key on `outcome` first.)
            outcome = "cancelled"
            raise
        except Exception:
            filtered_when = when_engrams
            outcome = "error"
        finally:
            _emit_rule_retrieval(
                outcome=outcome,
                when_rules=len(when_engrams),
                kept_rules=kept,
                rules_chars=len(when_text),
                # `stop_reason`, not output_tokens == max_tokens: a truncated
                # verbatim echo is silently accepted as "the relevant rules", so
                # this is the difference between a real filter and one that just
                # ran out of room. The provider reason is authoritative where the
                # exact-cap heuristic gives false positives.
                stop_reason=stop_reason,
                input_tokens=getattr(usage, "input_tokens", 0) or 0,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
                duration_ms=int((time.monotonic() - started) * 1000),
            )

        if early is not None:
            return early
        return mandatory + filtered_when

    def get_scratchpad_context(self, *, learned_memory_scope: LearnedMemoryScope | None = None) -> str:
        """Retrieve procedural knowledge for scratchpad tool injection.

        Like the vmPFC integrating memories for action planning — combines
        the operator's, global and project scratchpad wisdom, in that order,
        into a coherent set of guidelines.

        When an operator layer contributes wisdom, its block is labeled so the
        agent can tell which lines win on conflict, and the person's own wisdom
        follows under its own label. With no operator wisdom the output is the
        person's lines alone, unlabeled.
        """
        managed_wisdom = (
            self.managed_hc.recall_scratchpad_wisdom()
            if self.managed_hc is not None
            else ""
        )
        person_tiers = [] if learned_memory_scope in ("off", "unavailable") else [
            self.global_hc,
            self.project_hc,
        ]
        person_parts = [hc.recall_scratchpad_wisdom() for hc in person_tiers]
        self._scratchpad_read = sum(len(hc.get_scratchpad_wisdom()) for hc in person_tiers)
        person_wisdom = "\n".join(p for p in person_parts if p)

        if not managed_wisdom:
            if person_wisdom and learned_memory_scope == "shared":
                return f"Shared learned memory:\n{person_wisdom}"
            return person_wisdom

        labeled = f"Operator (applies to everyone, wins on conflict):\n{managed_wisdom}"
        if person_wisdom:
            label = "Shared learned memory" if learned_memory_scope == "shared" else "Your own"
            labeled += f"\n{label}:\n{person_wisdom}"
        return labeled

    async def encode(self, engrams: list[Engram]) -> list[str]:
        """Direct the hippocampus to encode new memories.

        Routes each engram to the appropriate hippocampal store based on scope.
        Returns list of actions taken for logging.
        """
        if self.mode == "off":
            return ["Memory encoding is disabled."]

        actions: list[str] = []
        for engram in engrams:
            if engram.kind == "profile":
                hc = self.global_hc
            else:
                hc = self.global_hc if engram.scope == "global" else self.project_hc

            if engram.kind == "profile":
                hc.rewrite_identity([engram.text])

                actions.append(f"Updated identity: {engram.text}")

            elif engram.kind in ("always", "never", "when"):
                hc.encode_rule(
                    engram.text,
                    kind=engram.kind,
                    confidence=engram.confidence,
                    source=engram.source,
                )
                if engram.scope != "global":
                    self._log_write_engram(engram)
                actions.append(f"Encoded {engram.kind} rule: {engram.text}")

            elif engram.kind == "lesson":
                hc.encode_lesson(
                    engram.text,
                    topic=engram.topic,
                    source=engram.source,
                )
                if engram.scope != "global":
                    self._log_write_engram(engram)
                actions.append(f"Encoded lesson: {engram.text}")

        return actions

    def forget(self, requests: list[ForgetRequest]) -> ForgetResult:
        """Delete the saved entries `requests` name, by id, from the tiers each names.

        An entry matches a request when the request's line (normalize_prompt_line)
        and the entry's text (normalize_entry_text) normalize the same. Every
        match is found before any is deleted, so two requests that name one
        entry both report it. The operator's managed layer is never searched.
        The forget tool calls this only outside memory mode "off", as memorize
        encodes only outside it.
        """
        matches, not_found = self._find_saved(requests)
        result = ForgetResult(removed=[], pending=[], not_found=not_found)
        for match in matches:
            hc = self.global_hc if match.tier == "global" else self.project_hc
            try:
                if match.slot == "rule":
                    deleted = hc.del_rule(match.entry.id)
                elif match.slot == "lesson":
                    deleted = hc.del_lesson(match.entry.id)
                else:
                    deleted = hc.del_identity(match.entry.id)
            except (OSError, UnicodeError):
                result.failed.append(match)
            else:
                if deleted is False:
                    # Another writer removed this entry after the initial match.
                    result.not_found.append(ForgetRequest(text=f"- {match.entry.text}", scope=match.tier))
                else:
                    # Legacy stores return None after a successful mutation.
                    result.removed.append(match)
        return result

    def _find_saved(
        self, requests: list[ForgetRequest]
    ) -> tuple[list[MemoryMatch], list[ForgetRequest]]:
        """Each saved rule, lesson and profile fact the requests name, once, and
        the requests that name none. Each tier a request names is read once
        per call, however many requests there are."""
        if self.mode == "off":
            raise PermissionError("Saved memory is read-only in this conversation.")
        saved: dict[tuple[str, str], list[MemoryMatch]] = {}
        for tier, hc in (("global", self.global_hc), ("project", self.project_hc)):
            if not any(request.scope in (tier, "any") for request in requests):
                continue
            # File-backed prompt readers tolerate damaged files. Discovery for
            # a mutation must succeed in every requested tier before deleting.
            options = {"strict": True} if isinstance(hc, Hippocampus) else {}
            slots = (
                ("rule", hc.get_rules(**options)),
                ("lesson", hc.get_lessons(**options)),
                ("profile", hc.get_identities(**options)),
            )
            for slot, entries in slots:
                for entry in entries:
                    key = (tier, normalize_entry_text(entry.text))
                    saved.setdefault(key, []).append(MemoryMatch(tier, slot, entry))

        matches: dict[tuple[str, str, str], MemoryMatch] = {}
        not_found: list[ForgetRequest] = []
        for request in requests:
            target = normalize_prompt_line(request.text)
            tiers = ("global", "project") if request.scope == "any" else (request.scope,)
            found = [match for tier in tiers for match in saved.get((tier, target), [])]
            if not found:
                not_found.append(request)
            for match in found:
                matches.setdefault((match.tier, match.slot, match.entry.id), match)
        return list(matches.values()), not_found

    def _log_write_engram(self, engram: Engram) -> None:
        if self._episodic is None:
            return
        self._seen_texts.add(engram.text)
        self._episodic.log_turn(
            0, "memory_write", engram.text,
            kind=engram.kind or "lesson",
            topic=engram.topic or "",
        )

    def _log_read_engram(self, engram: Engram) -> None:
        if self._episodic is None or engram.text in self._seen_texts:
            return
        self._seen_texts.add(engram.text)
        self._episodic.log_turn(
            0, "memory_read", engram.text,
            kind=engram.kind or "lesson",
            topic=engram.topic or "",
        )

    def encoding_gate(self, engram: Engram) -> bool:
        """Whether this engram needs user confirmation before encoding.

        Brain analog: the Locus Coeruleus-NE system modulating encoding gain.
        - autopilot (high NE): encode everything → never confirm
        - copilot (moderate NE): auto-encode high-confidence, confirm ambiguous
        - off (suppressed ACh): never encode (but also never writes)

        Confirmations are always deferred until after the user has received
        their answer — never shown during scratchpad execution or mid-turn.
        """
        if self.mode == "autopilot":
            return False
        if self.mode == "off":
            return False  # Won't reach encoding anyway
        # copilot: auto-encode high confidence user-sourced, confirm rest
        return engram.confidence != "high"

    # --- Compaction: Systems Consolidation + Synaptic Homeostasis ---

    _VACUUM_INTERVAL = 10  # check compaction every N turns

    def needs_compaction(self) -> bool:
        """Check if memory files have grown beyond the compaction threshold.

        Brain analog: synaptic saturation — during waking hours, synapses
        strengthen indiscriminately. When the load exceeds a threshold,
        consolidation/pruning is triggered.
        """
        return (
            self.global_hc.entry_count() > COMPACTION_THRESHOLD
            or self.project_hc.entry_count() > COMPACTION_THRESHOLD
        )

    async def compact_all(self) -> None:
        """Run systems consolidation on all memory files.

        Brain analog: the Synaptic Homeostasis Hypothesis (Tononi-Cirelli).
        Uses the coding model for fast, cheap deduplication.
        """
        if self._llm is None:
            return

        for hc in (self.global_hc, self.project_hc):
            if not isinstance(hc, Hippocampus):
                continue  # compaction is file-specific; non-file backends skip
            if hc.entry_count() > COMPACTION_THRESHOLD:
                await self._compact_file(hc, hc._lessons_path, "lesson")
                await self._compact_file(hc, hc._rules_path, "rules")

    async def vacuum(self) -> None:
        """Run compaction unconditionally on all memory files.

        Public entry point for on-demand cleanup (e.g. after /connect).
        Unlike compact_all(), skips the threshold check — always runs.
        """
        if self._llm is None:
            return
        for hc in (self.global_hc, self.project_hc):
            if not isinstance(hc, Hippocampus):
                continue  # compaction is file-specific; non-file backends skip
            await self._compact_file(hc, hc._lessons_path, "lesson")
            await self._compact_file(hc, hc._rules_path, "rules")

    def maybe_vacuum(self) -> None:
        """Periodic vacuum check — call after each assistant turn.

        Every _VACUUM_INTERVAL turns, checks if compaction is needed and
        fires it in the background if so.
        """
        import asyncio

        self._turn_count += 1
        if self._turn_count % self._VACUUM_INTERVAL != 0:
            return
        if not self.needs_compaction():
            return
        asyncio.create_task(self.compact_all())

    async def _compact_file(
        self, hc: Hippocampus, path: Path, kind: Literal["rules", "lesson"]
    ) -> None:
        """Compact a single memory file using LLM-assisted deduplication."""
        if not path.is_file():
            return
        plan = await plan_compaction(self._llm, read_compaction_input(path, kind))
        if plan is not None:
            plan.apply(hc)

    async def maybe_update_identity(self, user_message: str) -> None:
        """Check if conversation reveals identity facts worth profiling.

        Brain analog: the Default Mode Network passively monitoring for
        self-relevant information. Runs infrequently (every ~5 turns)
        to avoid overhead. Uses fast coding model for classification.
        """
        if self._llm is None or self.mode == "off":
            return

        try:
            # 512 sat inside the measured narration range (245–1,654+), so
            # narrating models truncated on essentially every pass and the
            # silent except below hid it — confirmed live in prod in 2026-07 on
            # `mindshub_air`, which served Kimi K2.6 then and serves a GPT model
            # now (ENG-1084, ENG-1687).
            gen_fn = (
                self._llm.generate_object_router
                if callable(getattr(type(self._llm), "generate_object_router", None))
                else self._llm.generate_object_code
            )
            result: _IdentityFacts = await generate_with_truncation_retry(
                gen_fn,
                _IdentityFacts,
                system=_IDENTITY_EXTRACT_PROMPT + no_preamble_instruction(_IdentityFacts),
                messages=[{"role": "user", "content": user_message}],
                log=logger,
                subsystem="identity-extraction",
            )
            facts = result.facts
            if not facts:
                return
        except Exception as exc:
            logger.warning(
                "identity-extraction failed (%s) — no facts stored this pass",
                type(exc).__name__,
            )
            return

        self.global_hc.rewrite_identity(facts)
