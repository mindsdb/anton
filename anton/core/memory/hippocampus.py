"""Hippocampus — Anton's memory encoding and retrieval engine.

Named for the brain's hippocampus (CA3/CA1 subfields), which handles the
fundamental operations of memory: encoding new traces (writing) and
pattern-completing partial cues into full memories (reading).

The hippocampus doesn't decide *what* to remember — that's the cortex's job.
It simply executes storage and retrieval at a single scope (global or project),
like how the brain's hippocampus encodes at the level of individual memory traces
without executive judgment about importance.

Each Hippocampus instance manages one scope's files:
  - profile.md  → identity (mPFC / Default Mode Network analogy)
  - rules.md    → behavioral gates (Basal Ganglia / OFC analogy)
  - lessons.md  → semantic facts (Anterior Temporal Lobe analogy)
  - topics/*.md → domain expertise (Cortical Association Areas analogy)
"""

from __future__ import annotations

import datetime as dt
import errno
import os
import stat
from collections.abc import Callable
from contextlib import contextmanager
import re
import sys
import time
from pathlib import Path
from typing import Literal

from anton.core.memory.base import Engram, MemoryPresence
from anton.utils.nofollow import open_append_nofollow, open_nofollow, read_bytes_nofollow
from anton.utils.private_dir import left_unread, root_leftover_refused, write_text_with_umask_mode

# A malformed or unbounded slot must never turn a removal into a partial rewrite.
_MAX_SLOT_BYTES = 8 * 1024 * 1024


def _read_slot(path: Path) -> str:
    return read_bytes_nofollow(path.parent, path, limit=_MAX_SLOT_BYTES).decode("utf-8")


def entry_text(text: str) -> str:
    """Make `text` safe to store as one entry line, changing nothing else.

    Every slot file is line-per-entry with an optional trailing ``<!-- meta -->``,
    so raw text can forge structure: a newline starts a second entry (and could
    land it under a different ``## kind`` heading, turning a lesson into a rule),
    and a comment delimiter escapes or swallows the metadata. Only those two
    hazards are touched — runs of spaces and tabs inside a line are the user's
    formatting and survive. Idempotent, so ingest and serialization can both
    apply it.
    """
    text = str(text).replace("<!--", "<!-").replace("-->", "->")
    return " ".join(line.strip() for line in text.splitlines()).strip()


def _extract_metadata(text: str) -> tuple[str, dict]:
    """Find and remove the trailing metadata comment from an entry line.

    Parses <!-- key:value ... --> annotations and returns structured
    metadata as a dict whose keys match Engram fields. 'ts' maps to
    'updated_at' and is parsed into a datetime; all other keys are kept
    as strings.

    Returns:
        (clean_text, metadata_dict)
        metadata_dict is empty when no comment is present.
    """
    match = re.search(r"\s*<!--([^>]*)-->\s*$", text)
    if not match:
        return text.strip(), {}

    raw: dict[str, str] = dict(re.findall(r"(\w+):(\S+)", match.group(1)))
    clean_text = text[: match.start()].strip()

    meta: dict = {}

    ts = raw.pop("ts", None)
    if ts:
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
            try:
                meta["updated_at"] = dt.datetime.strptime(ts, fmt)
                break
            except ValueError:
                pass

    for key in ("topic", "kind", "confidence", "source"):
        if key in raw:
            if raw[key]:
                meta[key] = raw[key]

    return clean_text, meta


# The sentence punctuation a line's end may carry or drop without naming a
# different entry. cowork-server strips the same characters
# (_SENTENCE_END in cowork/services/memory.py).
_SENTENCE_END = ".!?;:"


def normalize_entry_text(text: str) -> str:
    """A saved entry's text in the form forgetting compares.

    The trailing ``<!-- ... -->`` metadata and the surrounding whitespace go,
    each run of whitespace inside becomes one space, case is folded, and the
    sentence punctuation (``. ! ? ; :``) that ends the text goes, since a
    model that copies a line often adds or drops its final period. A text
    that is only such punctuation keeps it, so it still names its entry, and
    so does one where the punctuation follows a ``-->``: without it, a second
    pass would drop that note as metadata, and cowork normalizes the form a
    cloud turn sends once more. An entry whose own text starts with ``- ``
    keeps it. cowork-server compares its saved entries in this same form
    (normalize_memory_line in cowork/services/memory.py), so a cloud turn
    sends each entry it matched in this form, and cowork removes exactly the
    entries that show it.
    """
    folded = " ".join(_extract_metadata(str(text))[0].split()).casefold()
    stripped = folded.rstrip(_SENTENCE_END + " ")
    if not stripped or stripped.endswith("-->"):
        return folded
    return stripped


def normalize_prompt_line(line: str) -> str:
    """A line copied from the prompt's memory sections, in the form
    normalize_entry_text gives the entry the line shows.

    The prompt shows each entry after a ``- `` list marker, so one leading
    ``- `` goes here as well as what normalize_entry_text drops. A line names
    an entry exactly when the two forms are equal; there is no substring or
    fuzzy match. Two saved entries that differ only in their ending
    punctuation are both named by one line. A lesson's line, metadata and
    list marker included, names its lesson, and an entry saved as ``- text``
    is named by the prompt's ``- - text``.
    """
    words = _extract_metadata(str(line))[0].split()
    if words[:1] == ["-"]:
        words = words[1:]
    return normalize_entry_text(" ".join(words))


def holds_entries(text: str) -> bool:
    """Whether `text`, a memory file or a prompt section rendered from one,
    holds an entry: a line that is neither blank nor a ``#`` heading.

    profile.md keeps its ``# Profile`` heading after its last fact is
    removed, and that heading alone recalls nothing.
    """
    return any(line.strip() and not line.lstrip().startswith("#") for line in text.splitlines())


# The metadata keys an entry line carries in its trailing comment, besides `ts`.
_META_KEYS = ("confidence", "source", "topic")


def _entry_line(entry: Engram) -> str:
    """`entry` as one ``- text <!-- key:value ... ts:... -->`` line.

    A field with no value is left out rather than written as ``key:None``,
    which would read back as the string "None".
    """
    parts = [
        f"{key}:{getattr(entry, key)}"
        for key in _META_KEYS
        if getattr(entry, key) not in (None, "")
    ]
    ts = entry.updated_at.strftime("%Y-%m-%d") if entry.updated_at else time.strftime("%Y-%m-%d")
    parts.append(f"ts:{ts}")
    return f"- {entry_text(entry.text)} <!-- {' '.join(parts)} -->\n"


def _rule_lines(content: str) -> list[tuple[str, Engram | None]]:
    """Each line of rules.md, line ending kept, with the rule it holds as
    get_rules reads it: None for a heading, a blank line, a note someone typed,
    or an entry above the first heading."""
    lines: list[tuple[str, Engram | None]] = []
    kind = None
    for line in content.splitlines(keepends=True):
        stripped = line.strip()
        entry = None
        if stripped.startswith("## "):
            kind = stripped[3:].lower()
        elif stripped.startswith("- ") and kind:
            text, meta = _extract_metadata(stripped[2:])
            # The "## " heading decides the kind, so drop a `kind:` key from
            # the trailing comment; passing both to Engram raises TypeError.
            meta.pop("kind", None)
            if text:
                entry = Engram(text=text, kind=kind, **meta)
        lines.append((line, entry))
    return lines


def _lesson_lines(content: str) -> list[tuple[str, Engram | None]]:
    """Each line of lessons.md, line ending kept, with the lesson it holds as
    get_lessons reads it: None for a heading, a blank line or a typed note.

    Leading whitespace on the file's first non-blank line is ignored, so an
    indented first bullet still reads as a lesson."""
    lines: list[tuple[str, Engram | None]] = []
    first = True
    for line in content.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if first and body.strip():
            body = body.lstrip()
            first = False
        entry = None
        if body.strip() and (body.startswith("- ") or body.startswith("  ")):
            text, meta = _extract_metadata(body)
            entry = Engram(text=text.removeprefix("- "), **meta)
        lines.append((line, entry))
    return lines


def _filter_by_token_budget(engrams: list[Engram], token_budget: int) -> list[Engram]:
    """Keep entries, in the given order, until token_budget is spent.

    Callers must pass entries already sorted by priority (most important
    first) — this stops at the first entry that would exceed the budget, it
    does not repack for a tighter fit. Budget enforced at ~4 chars/token.
    """
    char_budget = token_budget * 4
    used = 0
    kept: list[Engram] = []
    for engram in engrams:
        length = len(engram.text) + 1
        if used + length > char_budget:
            break
        kept.append(engram)
        used += length
    return kept


def _is_scratchpad_related(engram: Engram) -> bool:
    """Whether an engram's text or topic mentions "scratchpad".

    Used both to select entries INTO recall_scratchpad_wisdom() (the
    scratchpad tool description) and to exclude the same entries FROM
    get_rules()/get_lessons() when building the system prompt — keeping one
    definition avoids the two call sites drifting apart and double-injecting
    (or double-excluding) an entry.
    """
    if "scratchpad" in engram.text.lower():
        return True
    return bool(engram.topic and "scratchpad" in engram.topic.lower())


def writer_lock_name(file_name: str) -> str:
    """Name of the sibling file every writer of `file_name` flocks, so a host
    that writes memory files itself can take the same lock."""
    return file_name + ".lock"


def _open_lock_file(lock_path: Path) -> int:
    """Open the writer lock at `lock_path`, made if missing, as a descriptor; macOS and Linux only.

    A link at the name is refused, not followed (`open_nofollow`), and so is
    anything at the name but a regular file: a FIFO there fails the open at
    once (O_NONBLOCK) instead of waiting for a reader. A new lock file gets
    the mode any new file gets under the umask, as before, so every account
    a shared memory folder serves can still take the lock. Raises OSError,
    naming `lock_path`.
    """
    try:
        fd = open_nofollow(
            lock_path.parent, lock_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NONBLOCK", 0), 0o666
        )
    except OSError as exc:
        # The open runs in the folder's descriptor, so the kernel's error names only the lock's bare name.
        raise OSError(exc.errno, exc.strerror, str(lock_path)) from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "refused a writer lock that is not a regular file", str(lock_path))
    except BaseException:
        os.close(fd)
        raise
    return fd


@contextmanager
def file_lock(path: Path):
    """Hold the writer lock for `path`: a sibling `.lock` file, flocked.

    One lock for every writer of the file, append or rewrite, in every
    process that shares it, so a rewrite's check and replace and another
    session's append cannot interleave. Readers do not take it: a rewrite
    is an atomic replace, so a reader always sees one complete version.

    The lock file is opened without following a link, and only a regular
    file is locked (`_open_lock_file`), so a link another account planted
    at that name, in a folder a host left open to it, makes no file where
    the link points. No-op on Windows, where fcntl is unavailable, as the
    lock was before; no lock file is made there.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        yield
        return
    import fcntl

    fd = _open_lock_file(path.with_name(writer_lock_name(path.name)))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def rewrite_if_unchanged(
    path: Path, text: str, *, read: Callable[[Path], object], snapshot: object
) -> bool:
    """Replace `path` with `text` unless `read(path)` no longer equals `snapshot`.

    The writer lock is held across the check and the replace, so an append
    from another session waits and lands on the new file instead of being
    erased by it. Returns whether the file was written.
    """
    with file_lock(path):
        if read(path) != snapshot:
            return False
        write_atomic(path, text, mode="write")
        return True


def write_atomic(path: Path, text: str, mode: str) -> None:
    """Replace the file atomically (temp file + rename) or append; the
    caller holds the writer lock.

    The replacement goes through a temp file whose name is new for each
    write (`write_text_with_umask_mode`), so a link at a fixed temp name is
    never written through or moved over the memory file. The file keeps
    the mode any new file gets under the umask, as an append creates it.
    """
    if left_unread(path):
        raise root_leftover_refused(path=path)
    if mode == "write":
        write_text_with_umask_mode(path, text)
    else:
        fd = open_append_nofollow(path.parent, path, mode=0o666)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(text)


class Hippocampus:
    """Reads and writes memory traces at a single scope (global OR project).

    Like the hippocampal CA3 region (pattern completion for reads) and CA1
    region (pattern separation for writes), this class handles the low-level
    mechanics of memory storage without higher-order decisions about relevance
    or importance.
    """

    def __init__(self, base_dir: Path) -> None:
        """Initialize for a single scope.

        Args:
            base_dir: ~/.anton/memory/ (global) or <project>/.anton/memory/ (project)
        """
        self._dir = base_dir
        self._profile_path = base_dir / "profile.md"
        self._rules_path = base_dir / "rules.md"
        self._lessons_path = base_dir / "lessons.md"

    def pin_revision(self) -> tuple:
        """Include store identity and replacements, while allowing in-place appends.

        All three delete paths replace their file atomically under its writer
        lock. A different inode (or a missing file) means a cached entry may
        have disappeared, including when the writer was in another process.
        """
        revision = [self._dir]
        for path in (self._profile_path, self._rules_path, self._lessons_path):
            try:
                info = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                revision.append(None)
            except OSError:
                # Unverified access must never revive an earlier read.
                revision.append(object())
            else:
                revision.append((info.st_dev, info.st_ino, info.st_mode, info.st_nlink))
        return tuple(revision)

    def memory_presence(self) -> MemoryPresence:
        """Inspect saved content before retrieval filters, without hiding read errors.

        Headings and blank lines alone are empty. Any other saved text counts
        conservatively as present, including entries the normal parsers omit.
        Unlike recall methods, a failed read never answers empty. Topic-tagged
        lessons live in lessons.md; legacy topic files also prevent an empty
        claim even though recall_topic no longer reads them.
        """
        present = False
        try:
            paths = [self._profile_path, self._rules_path, self._lessons_path]
            topics = self._dir / "topics"
            try:
                paths.extend(
                    path for path in topics.iterdir() if path.suffix == ".md"
                )
            except FileNotFoundError:
                if topics.is_symlink():
                    return "unavailable"
            for path in paths:
                try:
                    content = _read_slot(path)
                except FileNotFoundError:
                    # A broken link is not an empty store whose absence we know.
                    if path.is_symlink():
                        return "unavailable"
                    continue
                present |= holds_entries(content)
        except (OSError, UnicodeDecodeError):
            return "unavailable"
        return "present" if present else "empty"

    def clear(self) -> None:
        for path in (self._profile_path, self._rules_path, self._lessons_path):
            if path.is_file():
                path.unlink()
        topics_dir = self._dir / "topics"
        if topics_dir.is_dir():
            for f in topics_dir.glob("*.md"):
                f.unlink()

    # ---------- identity -------------------

    def recall_identities(self) -> str:
        """Load the always-on self-model (profile.md).

        Brain analog: medial Prefrontal Cortex / Default Mode Network.
        This is the identity substrate — always active, never "looked up",
        it contextualizes all other processing. Global scope only.
        """
        if not self._profile_path.is_file():
            return ""
        try:
            return _read_slot(self._profile_path).strip()
        except (OSError, UnicodeDecodeError):
            return ""

    def get_identities(self, *, strict: bool = False) -> list[Engram]:
        """Load profile facts. A mutation must propagate a failed read."""
        if strict:
            try:
                content = _read_slot(self._profile_path)
            except FileNotFoundError:
                return []
        else:
            content = self.recall_identities()
        engrams = []
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                text = stripped[2:]
            elif stripped and not stripped.startswith("#"):
                text = stripped
            else:
                continue
            if text:
                engrams.append(Engram(text=text))
        return engrams

    def del_identity(self, id) -> bool:
        """Remove the identity fact with `id`, rewriting profile.md under its lock."""
        with self._file_lock(self._profile_path):
            # Prompt recall tolerates unreadable files. A mutation must read
            # every fact successfully before it replaces the profile.
            entries = self.get_identities(strict=True)
            remaining = [entry for entry in entries if entry.id != id]
            if len(remaining) < len(entries):
                self._save_identities_unlocked(remaining)
                return True
            return False

    def update_identity(self, id, text):
        """Replace the text of the identity fact with `id`; a no-op for an unknown id."""
        with self._file_lock(self._profile_path):
            entries = self.get_identities()

            for entry in entries:
                if entry.id != id:
                    continue
                entry.text = text
                entry.updated_at = dt.datetime.now()

                self._save_identities_unlocked(entries)
                return

    def rewrite_identity(self, entries: list[str]) -> None:
        """Merge new entries into the identity snapshot (profile.md) and rewrite.

        Deduplicates by exact text and by key prefix (e.g. "Name:" replaces
        any existing "Name: ..." entry). Unlike a pure append, identity stays
        a coherent snapshot rather than growing unboundedly.
        """

        with self._file_lock(self._profile_path):
            # An unreadable profile must never be mistaken for an empty one.
            existing_entries = [item.text for item in self.get_identities(strict=True)]

            for fact in entries:
                fact = entry_text(fact) if isinstance(fact, str) else fact
                if isinstance(fact, str) and fact and fact not in existing_entries:
                    # Check if this updates an existing fact (same key prefix)
                    key = fact.split(":")[0].strip().lower() if ":" in fact else ""
                    if key:
                        existing_entries = [
                            e
                            for e in existing_entries
                            if not e.lower().startswith(key + ":")
                        ]
                    existing_entries.append(fact)

            self._save_identities_unlocked([
                Engram(text)
                for text in existing_entries
            ])

    def save_identities(self, entries: list[Engram]) -> None:
        """Rewrite profile.md from `entries` under its writer lock. A caller that
        already holds the lock uses `_save_identities_unlocked` instead."""
        with self._file_lock(self._profile_path):
            self._save_identities_unlocked(entries)

    def _save_identities_unlocked(self, entries: list[Engram]) -> None:
        """Rewrite profile.md from `entries`; the caller holds its writer lock."""
        self._dir.mkdir(parents=True, exist_ok=True)
        content = "# Profile\n" + "\n".join(f"- {entry_text(e.text)}" for e in entries) + "\n"
        self._write_unlocked(self._profile_path, content, mode="write")

    def clear_identity(self) -> None:
        if self._profile_path.is_file():
            self._profile_path.unlink()


    # ---------  lessons --------------

    def recall_lessons(self, token_budget: int|None = 1000, exclude_scratchpad: bool = False) -> str:
        """Load semantic knowledge (lessons.md), most recent first, within budget.

        Brain analog: Anterior Temporal Lobe — the convergence hub for semantic
        facts distilled from many episodes. Budget enforced at ~4 chars/token.
        """
        return self._lessons_to_text(self.get_lessons(token_budget, exclude_scratchpad=exclude_scratchpad))


    def get_lessons(
        self, token_budget: int = None, exclude_scratchpad: bool = False, *, strict: bool = False
    ) -> list[Engram]:
        """Load semantic knowledge (lessons.md) as Engrams.

        When token_budget is None (default) returns all entries in file order.
        When token_budget is set, returns entries newest-first up to that limit
        (~4 chars/token).
        """
        try:
            content = _read_slot(self._lessons_path)
        except FileNotFoundError:
            return []
        except (OSError, UnicodeDecodeError):
            if strict:
                raise
            return []

        if not content.strip():
            return []

        # Parse the file as read, as the edit path does, so every lesson
        # returned here can be edited or deleted by its id.
        entries = [entry for _, entry in _lesson_lines(content) if entry is not None]

        if exclude_scratchpad:
            entries = [e for e in entries if not _is_scratchpad_related(e)]

        if token_budget is None:
            return entries

        # Reverse entries so most recent are first
        entries.reverse()

        return _filter_by_token_budget(entries, token_budget)

    def del_lesson(self, id) -> bool:
        """Remove the lesson with `id`, rewriting lessons.md under its lock."""
        with self._file_lock(self._lessons_path):
            if not any(entry.id == id for entry in self.get_lessons(strict=True)):
                return False
            self._edit_entries_unlocked(self._lessons_path, _lesson_lines, id, None)
            return True

    def update_lesson(self, id, text):
        """Replace the text of the lesson with `id`; a no-op for an unknown id."""
        with self._file_lock(self._lessons_path):
            if not any(entry.id == id for entry in self.get_lessons()):
                return
            self._edit_entries_unlocked(self._lessons_path, _lesson_lines, id, text)

    @staticmethod
    def _lessons_to_text(entries: list[Engram], header="Lessons") -> str:
        """Serialize a list of Engram objects back to lessons.md line format.

        Writes all non-None/non-empty Engram fields into a trailing
        <!-- key:value --> comment. 'updated_at' is serialised as 'ts'.
        """
        lines = [_entry_line(entry) for entry in entries]
        if len(lines) == 0:
            return ""
        return f"# {header}\n" + "".join(lines)

    def recall_topic(self, slug: str) -> str:
        """Load deep domain expertise on demand by given slug.

        Brain analog: Cortical Association Areas — specialized regions activated
        associatively when contextual cues indicate relevance.
        """
        slug = self._sanitize_slug(slug)

        items = []
        for item in self.get_lessons():
            if item.topic == slug:
                items.append(item)

        return self._lessons_to_text(items, header=slug)

    def recall_scratchpad_wisdom(self, token_budget: int = 2000) -> str:
        """Retrieve procedural knowledge relevant to scratchpad execution.

        The entries get_scratchpad_wisdom picks, one "- " line each. Injected
        into tool descriptions so the LLM sees them when composing code.
        """
        return "\n".join(f"- {engram.text}" for engram in self.get_scratchpad_wisdom(token_budget))

    def get_scratchpad_wisdom(self, token_budget: int = 2000) -> list[Engram]:
        """The scratchpad wisdom as Engrams: "when" rules + lessons whose text
        or topic mentions "scratchpad", ordered by confidence tier (high, then
        medium/unset, then low) and by recency within a tier, then trimmed to
        token_budget (~4 chars/token — same convention as get_lessons).
        """
        candidates: list[Engram] = []

        for rule in self.get_rules():
            if rule.kind == "when" and _is_scratchpad_related(rule):
                candidates.append(rule)

        for lesson in self.get_lessons():
            if _is_scratchpad_related(lesson):
                candidates.append(lesson)

        confidence_rank = {"high": 0, "medium": 1, "low": 2}

        def sort_key(engram: Engram) -> tuple[int, float]:
            rank = confidence_rank.get(engram.confidence, 1)
            recency = -engram.updated_at.timestamp() if engram.updated_at else float("inf")
            return (rank, recency)

        candidates.sort(key=sort_key)

        # Dedup by text, keeping the higher-priority copy from the sort above
        seen_texts: set[str] = set()
        deduped: list[Engram] = []
        for engram in candidates:
            if engram.text in seen_texts:
                continue
            seen_texts.add(engram.text)
            deduped.append(engram)

        return _filter_by_token_budget(deduped, token_budget)

    # ---------- rules -------------------

    def recall_rules(self) -> str:
        """Load behavioral gates (rules.md) as formatted always/never/when.

        Brain analog: Basal Ganglia (Go/No-Go pathways) + Orbitofrontal Cortex
        (conditional behavioral rules). These aren't memories to recall —
        they're constraints that shape action selection.
        """
        if not self._rules_path.is_file():
            return ""
        try:
            return _read_slot(self._rules_path).strip()
        except (OSError, UnicodeDecodeError):
            return ""

    def get_rules(self, exclude_scratchpad_when: bool = False, *, strict: bool = False) -> list[Engram]:
        """Load behavioral rules (rules.md) as Engrams, grouped by kind.

        exclude_scratchpad_when drops "when" rules that mention "scratchpad"
        — those are injected separately via recall_scratchpad_wisdom() into
        the scratchpad tool description; including them in the system prompt
        too would double their token cost. always/never rules are never
        affected — those aren't part of that injection.
        """
        try:
            content = _read_slot(self._rules_path)
        except FileNotFoundError:
            return []
        except (OSError, UnicodeDecodeError):
            if strict:
                raise
            return []

        entries = [entry for _, entry in _rule_lines(content) if entry is not None]
        entries.sort(key=lambda x: x.kind)

        if exclude_scratchpad_when:
            entries = [
                e for e in entries if not (e.kind == "when" and _is_scratchpad_related(e))
            ]

        return entries

    def del_rule(self, id) -> bool:
        """Remove the rule with `id`, rewriting rules.md under its lock."""
        with self._file_lock(self._rules_path):
            if not any(entry.id == id for entry in self.get_rules(strict=True)):
                return False
            self._edit_entries_unlocked(self._rules_path, _rule_lines, id, None)
            return True

    def update_rule(self, id, text):
        """Replace the text of the rule with `id`; a no-op for an unknown id."""
        with self._file_lock(self._rules_path):
            if not any(entry.id == id for entry in self.get_rules()):
                return
            self._edit_entries_unlocked(self._rules_path, _rule_lines, id, text)

    def save_rules(self, rules: list[Engram]) -> None:
        """Rewrite rules.md from `rules` under its writer lock. A caller that
        already holds the lock uses `_save_rules_unlocked` instead."""
        with self._file_lock(self._rules_path):
            self._save_rules_unlocked(rules)

    def _save_rules_unlocked(self, rules: list[Engram]) -> None:
        """Rewrite rules.md from `rules`; the caller holds its writer lock."""
        self._dir.mkdir(parents=True, exist_ok=True)
        sections: dict[str, list[Engram]] = {"always": [], "never": [], "when": []}
        for rule in rules:
            if rule.kind in sections:
                sections[rule.kind].append(rule)

        lines = ["# Rules\n"]
        for section, entries in sections.items():
            lines.append(f"\n## {section.capitalize()}\n")
            lines.extend(_entry_line(e) for e in entries)

        self._write_unlocked(self._rules_path, "".join(lines), mode="write")

    def encode_rule(
        self,
        text: str,
        kind: Literal["always", "never", "when"],
        confidence: str = "medium",
        source: str = "llm",
    ) -> None:
        """Write a new behavioral gate to rules.md.

        Appends under the correct section (Always/Never/When).
        Uses file locking for safety — like how the hippocampus
        prevents interference between overlapping encoding events.
        """
        self._dir.mkdir(parents=True, exist_ok=True)

        # Sanitize at ingest too, not just on write: the dedupe below compares
        # against text parsed back off disk, which is already sanitized.
        new_rule = Engram(
            text=entry_text(text),
            updated_at=dt.datetime.now(),
            confidence=confidence,
            kind=kind,
            source=source,
        )

        # The read, the dedupe and the rewrite share one lock, so a rule
        # another session saves in between is in the file this one rewrites.
        with self._file_lock(self._rules_path):
            rules = self.get_rules()

            # Check for duplicate (exact entry match, ignoring metadata)
            for rule in rules:
                if rule.text == new_rule.text:
                    return

            self._insert_rule_unlocked(new_rule)

    def _insert_rule_unlocked(self, rule: Engram) -> None:
        """Add `rule` at the end of its `## Kind` section, leaving every other
        line of rules.md as it is; the caller holds its writer lock.

        A section that is missing is added at the end of the file, and a
        missing or empty file is created with all three headings.
        """
        content = _read_slot(self._rules_path) if self._rules_path.is_file() else ""
        if not content.strip():
            self._save_rules_unlocked([rule])
            return

        lines = content.splitlines(keepends=True)
        if not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        heading = f"## {rule.kind}"
        at = None
        in_section = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("## "):
                if in_section:
                    break
                in_section = stripped.lower() == heading
                if in_section:
                    at = i + 1
            elif in_section and stripped:
                # After the section's last line, so a note typed below an
                # entry stays right below it.
                at = i + 1

        if at is None:
            gap = "" if not lines[-1].strip() else "\n"
            lines.append(f"{gap}## {rule.kind.capitalize()}\n{_entry_line(rule)}")
        else:
            lines.insert(at, _entry_line(rule))
        self._write_unlocked(self._rules_path, "".join(lines), mode="write")

    def _edit_entries_unlocked(
        self,
        path: Path,
        parse: Callable[[str], list[tuple[str, Engram | None]]],
        id: str,
        text: str | None,
    ) -> None:
        """Rewrite the entry with `id` in `path` to `text`, or remove every
        entry with `id` when `text` is None; the caller holds the writer lock.

        Only those lines change. Headings, blank lines and notes someone typed
        into the file are written back as they were.
        """
        out: list[str] = []
        updated = False
        for line, entry in parse(_read_slot(path)):
            if entry is None or entry.id != id or updated:
                out.append(line)
            elif text is not None:
                entry.text = entry_text(text)
                entry.updated_at = dt.datetime.now()
                out.append(_entry_line(entry))
                updated = True
        self._write_unlocked(path, "".join(out), mode="write")

    def encode_lesson(
        self,
        text: str,
        topic: str = "",
        source: str = "llm",
    ) -> None:
        """Append a semantic fact to lessons.md, tagged with optional topic metadata."""
        self._dir.mkdir(parents=True, exist_ok=True)

        # Sanitize before the dedupe check below, which compares against text
        # parsed back off disk.
        text = entry_text(text)
        if not text:
            return
        ts = time.strftime("%Y-%m-%d")
        # Same slugifier recall_topic() uses, so a tagged lesson stays findable.
        topic = self._sanitize_slug(topic) if topic else ""
        topic_tag = f" topic:{topic}" if topic else ""
        entry = f"- {text} <!--{topic_tag} ts:{ts} -->\n"

        # The existence check and the dedupe read sit under the writer lock,
        # so two sessions creating the file at once cannot replace each
        # other's first entry.
        with self._file_lock(self._lessons_path):
            if not self._lessons_path.is_file():
                self._write_unlocked(self._lessons_path, f"# Lessons\n{entry}", mode="write")
                return
            # Check for duplicate (exact entry match, ignoring metadata)
            existing = _read_slot(self._lessons_path)
            if text in self._extract_entry_texts(existing):
                return
            self._write_unlocked(self._lessons_path, entry, mode="append")


    def entry_file(self, kind: Literal["rules", "lesson"]) -> Path:
        """The file that holds entries of `kind`: rules.md or lessons.md."""
        if kind == "rules":
            return self._rules_path
        if kind == "lesson":
            return self._lessons_path
        raise ValueError(f"no memory file holds {kind!r} entries")

    def entry_count(self) -> int:
        """Count total entries across rules.md and lessons.md."""
        count = 0
        for path in (self._rules_path, self._lessons_path):
            if path.is_file():
                try:
                    content = _read_slot(path)
                    count += sum(
                        1 for ln in content.splitlines() if ln.strip().startswith("- ")
                    )
                except (OSError, UnicodeDecodeError):
                    continue
        return count

    def _file_lock(self, path: Path):
        return file_lock(path)

    def rewrite_if_unchanged(
        self, path: Path, text: str, *, read: Callable[[Path], object], snapshot: object
    ) -> bool:
        return rewrite_if_unchanged(path, text, read=read, snapshot=snapshot)

    @staticmethod
    def _write_unlocked(path: Path, text: str, mode: str) -> None:
        write_atomic(path, text, mode)

    @staticmethod
    def _extract_entry_texts(content: str) -> set[str]:
        """Extract the set of normalized entry texts from a markdown memory file.

        Strips the leading ``- ``, trailing metadata comments, and whitespace
        so that dedup comparisons are exact-match on the *meaning* line only.
        """
        texts: set[str] = set()
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped.startswith("- "):
                continue
            # Remove leading "- "
            entry = stripped[2:]
            # Remove trailing <!-- ... --> metadata
            entry = re.sub(r"\s*<!--[\s\S]*?-->\s*$", "", entry)
            entry = entry.strip()
            if entry:
                texts.add(entry)
        return texts

    @staticmethod
    def _sanitize_slug(name: str) -> str:
        """Sanitize a topic name into a safe file slug."""
        text = name.lower().strip()
        text = re.sub(r"[^a-z0-9\s_-]", "", text)
        text = re.sub(r"[\s]+", "-", text)
        text = re.sub(r"-+", "-", text)
        return text.strip("-") or "general"
