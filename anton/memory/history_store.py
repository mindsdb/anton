"""Chat history persistence — save/load full conversation history for resume.

Stores conversation history as JSON files alongside episodic JSONL files
in the `.anton/episodes/` directory.  Fire-and-forget writes (never raises).
"""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
import logging as _logging
from pathlib import Path

from typing import TYPE_CHECKING, NamedTuple

from anton.utils.private_dir import left_unread

if TYPE_CHECKING:
    from anton.core.memory.episodes import EpisodicMemory


def is_user_turn(message: dict) -> bool:
    """True for a genuine user turn.

    A user-role message whose content is only ``tool_result`` blocks is the
    reply to a tool call, not a new turn. Counting it would inflate turn
    totals once tool activity is replayed back into history.
    """
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if not isinstance(content, list):
        return True  # string / multimodal input is always a real turn
    return not any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


# The send-time stamp `anton.core.session._stamp_user_content` puts on user turns.
USER_STAMP_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\]\s*")


def strip_user_stamp(text: str) -> str:
    """Drop the leading send-time stamp from a user turn's text."""
    return USER_STAMP_RE.sub("", text, count=1)


def repair_replayed_tool_ids(history: list[dict]) -> tuple[list[dict], int]:
    """Re-key replayed tool blocks whose id never survived generation.

    Returns ``(history, repaired_block_count)``; the input list is never
    mutated (messages that need a change are copied first, so a host that
    holds the same dicts is not edited underneath it).

    ENG-2420 wrote `tool_use` blocks with ``id: ""`` into stored
    conversations. Replaying one makes the provider reject the entire request
    — ``400 Invalid 'input[N].call_id': empty string`` — so every later turn
    of that conversation fails and it never recovers. Guarding the readers
    stops NEW ones; this repairs the ones already in users' stored histories,
    which is why it runs at the single ingress every surface shares
    (`ChatSessionConfig.initial_history`) rather than in one host.

    **Count-preserving by contract, not by taste.** `ChatSession.last_compaction`
    reports ``covered_through`` as a positional count into `initial_history`,
    and the host maps that count onto its own message list (cowork-server's
    `_persist_history_compaction` does ``tail_start + covered - 1``). Dropping
    a message here would shift a saved compaction cutoff onto the wrong
    message and silently drop or duplicate real history on the next turn —
    a worse bug than the one being fixed, and one that would be blamed on
    compaction. So blocks are rewritten in place and no message is ever added
    or removed.

    A tool-reply user message also keeps at least one `tool_result` block, so
    `is_user_turn` still reads it as a reply rather than a new turn. Rewriting
    it to plain text would inflate the session's turn count and — in exactly
    the shape being repaired, where the poisoned turn died and the next
    message is a real user turn — leave two consecutive user messages, which
    `_seed_history` and `_validate_history_for_provider` both treat as a
    provider hazard.

    Pairing uses the adjacent (assistant, user) model because that is the only
    shape anton writes: a `tool_result` block is only ever built from the
    `tc.id` of a call in the immediately preceding assistant message. Anything
    that does not fit it is rewritten to text rather than guessed at.
    """
    from anton.core.llm.provider import UNNAMED_REPLAYED_TOOL, usable_call_id

    seen: dict[str, int] = {}

    def _mint(block: dict | None = None) -> str:
        """A DETERMINISTIC id, derived from what the block already says.

        Not `uuid4`, and that is the whole point. This repair is re-applied on
        every load and is never written back: cowork-server leaves
        `history_store` unset, and it persists only this turn's messages
        (`ChatSession.turn_messages()`), so the repaired seed never reaches the
        `messages` table. A random id would therefore differ on every turn,
        changing the replayed prefix each time and missing the prompt cache on
        the WHOLE conversation, forever, for exactly the conversations being
        healed. Byte-stability of the history prefix is an explicit design goal
        of the host that builds it (see `_stamp_message`, "cache-safe").

        Keyed on content rather than position so a compaction summary being
        prepended — which shifts every index — does not change the ids of the
        tail it kept. The occurrence counter disambiguates a conversation that
        made the identical call twice; note that counter IS positional in
        effect, so a compaction that drops one of two identical calls does
        renumber the survivor. That costs one cache miss on a prefix the
        compaction had already invalidated, so it is not worth engineering
        around — but the claim is "stable across repeated loads of the same
        history", not "stable across every edit of it" (review: pnewsam on
        #471, which correctly caught the earlier wording overstating this).
        """
        import hashlib
        import json as _json

        if block is None:
            basis = "orphan"
        else:
            basis = _json.dumps(
                [block.get("name") or "", block.get("input")],
                sort_keys=True, default=str,
            )
        seen[basis] = seen.get(basis, 0) + 1
        digest = hashlib.sha256(f"{basis}|{seen[basis]}".encode()).hexdigest()
        return f"call_repaired_{digest[:24]}"

    def _render(value) -> str:
        """The original payload as text, for a placeholder that replaces it.

        Never raises and never truncates: the value was already in history at
        this size, so carrying it costs nothing new, and a repair that throws
        away the only record of what a tool did is a worse trade than the
        unreplayable block it removes.
        """
        import json as _json

        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = [
                b.get("text", "") if isinstance(b, dict) and b.get("type") == "text"
                else _json.dumps(b, default=str)
                for b in value
            ]
            return "\n".join(p for p in parts if p)
        try:
            return _json.dumps(value, sort_keys=True, default=str)
        except Exception:  # pragma: no cover - defensive; json is total with default=str
            return repr(value)

    def _blocks(msg) -> list | None:
        content = msg.get("content") if isinstance(msg, dict) else None
        return content if isinstance(content, list) else None

    def _bad(block, field) -> bool:
        return isinstance(block, dict) and not usable_call_id(block.get(field))

    out = [m for m in history]
    repaired = 0

    # Names first, and separately: renaming never affects tool_use/tool_result
    # pairing, so it needs none of the pairing machinery below. Keeping it out
    # of the `broken` predicate is also what stops the two poisoned shapes from
    # being conflated — pre-fix anton could write a block with a perfectly
    # usable id and a blank name (a provider sending a good `call_id` with no
    # name), and selecting on the id alone let that shape through all three
    # layers untouched and onto the wire as `name: ''` (review: pnewsam on
    # anton#471).
    for i, msg in enumerate(out):
        blocks = _blocks(msg)
        if blocks is None or msg.get("role") != "assistant":
            continue
        if not any(isinstance(b, dict) and b.get("type") == "tool_use"
                   and not usable_call_id(b.get("name")) for b in blocks):
            continue
        new_blocks = [dict(b) if isinstance(b, dict) else b for b in blocks]
        for b in new_blocks:
            if isinstance(b, dict) and b.get("type") == "tool_use" and not usable_call_id(b.get("name")):
                b["name"] = UNNAMED_REPLAYED_TOOL
                repaired += 1
        out[i] = {**msg, "content": new_blocks}

    for i, msg in enumerate(out):
        blocks = _blocks(msg)
        if blocks is None or msg.get("role") != "assistant":
            continue
        broken = [b for b in blocks
                  if isinstance(b, dict) and b.get("type") == "tool_use" and _bad(b, "id")]
        if not broken:
            continue

        nxt = out[i + 1] if i + 1 < len(out) else None
        # isinstance BEFORE .get: every other message access in this function
        # goes through `_blocks`/`_bad`, which are guarded; this one was not,
        # and a non-dict message directly after a broken assistant message
        # raised AttributeError straight out of `ChatSession.__init__` —
        # strictly worse than the 400 being fixed (review: pnewsam on #471).
        reply_blocks = (
            _blocks(nxt)
            if isinstance(nxt, dict) and nxt.get("role") == "user"
            else None
        )
        pairable = reply_blocks is not None and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in reply_blocks
        )

        new_blocks = [dict(b) if isinstance(b, dict) else b for b in blocks]
        if not pairable:
            # Nothing to pair with, so a minted id would be an orphan
            # `tool_use` — which is its own 400 on Anthropic. Keep the message
            # and the block COUNT, drop only the call.
            for pos, b in enumerate(new_blocks):
                if isinstance(b, dict) and b.get("type") == "tool_use" and _bad(b, "id"):
                    # The call's name and arguments ride into the placeholder
                    # rather than being thrown away. On the CLI this is not a
                    # transient rewrite: both resume paths set `history_store`,
                    # so `_persist_history` saves the whole list on the next
                    # turn and the original block is gone for good. Carrying it
                    # also leaves the model the context of what that turn was
                    # doing (review: pnewsam on #471).
                    new_blocks[pos] = {
                        "type": "text",
                        "text": (
                            f"[a tool call to {b.get('name') or 'an unnamed tool'!r} was "
                            f"recorded without an id and could not be replayed: "
                            f"{_render(b.get('input'))}]"
                        ),
                    }
                    repaired += 1
            out[i] = {**msg, "content": new_blocks}
            continue

        minted: list[str] = []
        for b in new_blocks:
            if isinstance(b, dict) and b.get("type") == "tool_use" and _bad(b, "id"):
                b["id"] = _mint(b)
                minted.append(b["id"])
                repaired += 1
        out[i] = {**msg, "content": new_blocks}

        queue = list(minted)
        new_reply = [dict(b) if isinstance(b, dict) else b for b in reply_blocks]
        for b in new_reply:
            if not queue:
                break
            if isinstance(b, dict) and b.get("type") == "tool_result" and _bad(b, "tool_use_id"):
                b["tool_use_id"] = queue.pop(0)
                repaired += 1
        for orphan in queue:
            # A block, not a message: still count-preserving.
            new_reply.append({
                "type": "tool_result",
                "tool_use_id": orphan,
                "content": "[no result was recorded for this call]",
            })
            repaired += 1
        out[i + 1] = {**nxt, "content": new_reply}

    # A bad `tool_result` the pass above never claimed has no matching call in
    # the message before it. Re-keying it alone would orphan it, so it is
    # rewritten to text — the one case that can change `is_user_turn`, which is
    # why it is logged rather than done quietly.
    for i, msg in enumerate(out):
        blocks = _blocks(msg)
        if blocks is None or msg.get("role") != "user":
            continue
        if not any(isinstance(b, dict) and b.get("type") == "tool_result"
                   and _bad(b, "tool_use_id") for b in blocks):
            continue
        new_blocks = []
        rewritten = []
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "tool_result" and _bad(b, "tool_use_id"):
                # Content preserved: a tool result is often the only record of
                # what the data actually said, and on the CLI this rewrite is
                # written back to the session file (review: pnewsam on #471).
                #
                # Appended AFTER the surviving blocks rather than rewritten in
                # place: the chat-completions translator emits text blocks as a
                # `user` message and tool_results as `tool` messages, so a text
                # block ahead of a good sibling would produce
                # `[assistant, user, tool]` — a shape OpenAI rejects. Block
                # count is unchanged either way.
                rewritten.append({
                    "type": "text",
                    "text": (
                        "[a tool result with no matching call]\n"
                        f"{_render(b.get('content'))}"
                    ),
                })
                repaired += 1
            else:
                new_blocks.append(b)
        new_blocks.extend(rewritten)
        out[i] = {**msg, "content": new_blocks}
        _logging.getLogger(__name__).warning(
            "ENG-2420: replayed history had a tool_result with no pairable call "
            "at index %d; rewrote it as text (this message may now count as a "
            "user turn).", i,
        )

    if repaired:
        _logging.getLogger(__name__).warning(
            "ENG-2420: repaired %d unreplayable tool block(s) in replayed "
            "history; the conversation would otherwise have been rejected by "
            "the provider on every turn.", repaired,
        )
    return out, repaired


class HistoryStore:
    """Persist and retrieve full chat history for session resume.

    A history file the check of ``~/.anton`` passed over (`left_unread`),
    such as root's file that its group or others can write, as running
    anton with sudo can leave it, reads as missing and isn't listed, and a
    save leaves it as it is, since replacing it would drop what it holds.
    """

    def __init__(self, episodes_dir: Path) -> None:
        self._dir = episodes_dir

    @classmethod
    def for_workspace(cls, workspace_path: Path | str) -> "HistoryStore":
        """The store the CLI chat loop writes to for this workspace."""
        return cls(Path(workspace_path) / ".anton" / "episodes")

    def _path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}{_HISTORY_SUFFIX}"

    def save(self, session_id: str, history: list[dict]) -> None:
        """Atomically write history to ``{session_id}_history.json``.

        Fire-and-forget: silently ignores errors to avoid disrupting chat.
        """
        try:
            target = self._path(session_id)
            if left_unread(target):
                return
            self._dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=str(self._dir), suffix=".tmp", prefix=".hist_"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(history, f, ensure_ascii=False)
                os.replace(tmp, str(target))
            except Exception:
                # Clean up temp file on failure
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except Exception:
            pass  # Fire-and-forget

    def load(self, session_id: str) -> list[dict] | None:
        """Load history for *session_id*.  Returns ``None`` on missing/corrupt."""
        path = self._path(session_id)
        if left_unread(path) or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
            return None
        except Exception:
            return None

    @staticmethod
    def episodes_to_api_history(episodes: list[dict]) -> list[dict]:
        """Convert episodic episode list to Anthropic API message format for HistoryStore.

        Processes episodes sequentially:
          user -> {"role":"user","content":text}
          tool_call -> {"role":"assistant","content":[tool_use block]}  (generates id)
          scratchpad -> skipped (content captured in tool_result)
          tool_result -> {"role":"user","content":[tool_result block]}  (uses id from preceding tool_call)
          assistant -> {"role":"assistant","content":text}
        """
        history: list[dict] = []
        i = 0
        while i < len(episodes):
            ep = episodes[i]
            role = ep.get("role", "")

            if role == "user":
                history.append({"role": "user", "content": ep["content"]})
                i += 1

            elif role == "tool_call":
                tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
                tool_name = ep.get("meta", {}).get("tool", "unknown")
                content_str = ep.get("content", "{}")
                try:
                    tool_input = json.loads(content_str)
                except Exception:
                    try:
                        tool_input = ast.literal_eval(content_str)
                    except Exception:
                        tool_input = {"raw": content_str}

                history.append({
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": tool_id, "name": tool_name, "input": tool_input}],
                })
                i += 1

                # Skip optional scratchpad episode
                if i < len(episodes) and episodes[i].get("role") == "scratchpad":
                    i += 1

                # Consume matching tool_result
                if i < len(episodes) and episodes[i].get("role") == "tool_result":
                    history.append({
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": episodes[i]["content"]}],
                    })
                    i += 1

            elif role == "assistant":
                history.append({"role": "assistant", "content": ep["content"]})
                i += 1

            else:
                i += 1

        return history

    def rebuild_from_episodic(self, episodic: "EpisodicMemory") -> list[dict]:
        """Rebuild and persist API history from current episodic session.

        Reads episodes via get_conversation(), converts to API format,
        saves to HistoryStore, and returns the result.
        """
        from dataclasses import asdict
        episodes = [asdict(ep) for ep in episodic.get_conversation()]
        history = self.episodes_to_api_history(episodes)
        if episodic.session_id:
            self.save(episodic.session_id, history)
        return history

    def list_sessions(self, limit: int = 20) -> list[dict]:
        """List sessions with history, most recently active first.

        Each entry is the dict ``_describe`` returns plus ``preview``, the
        first message cut for the /resume picker. Sessions without a user
        turn and unreadable files are skipped.
        """
        if left_unread(self._dir) or not self._dir.is_dir():
            return []

        files = sorted(
            self._dir.glob(f"*{_HISTORY_SUFFIX}"),
            key=lambda p: (_mtime(p), p.name),
            reverse=True,
        )
        results: list[dict] = []
        for path in files:
            if len(results) >= limit:
                break
            info = self._describe(path)
            if info is None:
                continue
            info["preview"] = truncate(info["first_message"], _LIST_PREVIEW_CHARS)
            results.append(info)

        return results

    def get_session(self, session_id: str) -> dict | None:
        """Describe one session, or ``None`` if it is missing or has no turns."""
        # The id becomes part of a file name; anything but a plain token could
        # point outside the episodes directory.
        if not _SESSION_ID_RE.fullmatch(session_id):
            return None
        return self._describe(self._path(session_id))

    def count_sessions(self) -> int:
        """Number of stored history files, without reading them."""
        if left_unread(self._dir) or not self._dir.is_dir():
            return 0
        return sum(1 for path in self._dir.glob(f"*{_HISTORY_SUFFIX}") if not left_unread(path))

    @staticmethod
    def _describe(path: Path) -> dict | None:
        """Metadata of one history file.

        Keys: ``session_id``, ``date`` (local start time, parsed from the
        id), ``last_at`` (UTC file mtime: the file is rewritten after every
        turn), ``turns`` and ``first_message`` (one line, see ``_message_text``).

        ``turns`` and ``first_message`` come from the episodic log when there
        is one: the history file holds what the model sees, where compaction
        replaces early turns with a summary and completion-check notes are
        stored as user messages.
        """
        if left_unread(path):
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mtime = path.stat().st_mtime
        except Exception:
            return None
        if not isinstance(data, list):
            return None

        # tool_result replies are not turns
        user_turns = [m for m in data if isinstance(m, dict) and is_user_turn(m)]
        if not user_turns:
            return None

        session_id = path.name.removesuffix(_HISTORY_SUFFIX)
        try:
            started_at = datetime.strptime(session_id, "%Y%m%d_%H%M%S").replace(
                tzinfo=timezone.utc
            )
            date = format_local_time(started_at)
        except ValueError:
            date = session_id

        history_first = user_turns[0].get("content")
        logged = _logged_user_inputs(log_path=path.with_name(f"{session_id}.jsonl"))
        if logged is None:
            turns, first_content = len(user_turns), history_first
        else:
            turns, first_content = logged.count, logged.first
            if logged.kind is None:
                # Older logs stored block input only as the cut repr of its blocks. A list in the
                # history is that input itself. A history that still opens with a string was typed,
                # so its logged text stays; after compaction only the log is left to tell.
                if isinstance(history_first, list):
                    first_content = history_first
                elif (
                    isinstance(history_first, str)
                    and history_first.startswith(_COMPACTED_PREFIX)
                    and _is_logged_blocks(text=first_content)
                ):
                    first_content = ""

        return {
            "session_id": session_id,
            "date": date,
            "last_at": datetime.fromtimestamp(mtime, tz=timezone.utc),
            "turns": turns,
            "first_message": _message_text(
                content=first_content, stamped=logged is None and isinstance(first_content, str),
            ),
        }


_HISTORY_SUFFIX = "_history.json"
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]+")
_LIST_PREVIEW_CHARS = 60
# Enough for any display; a pasted file as the first message is not copied whole.
_FIRST_MESSAGE_CHARS = 1000
# The start of the summary `anton.core.session._COMPACTED_MARKER` that compaction leaves in
# place of the early turns.
_COMPACTED_PREFIX = "[COMPACTED CONTEXT"
# How `ChatSession._turn_stream_inner` logs block input: ``str()`` of its block list, cut at
# this length.
_LOGGED_INPUT_CHARS = 2000
# How that repr starts: each block names its type first.
_LOGGED_BLOCKS_PREFIX = "[{'type': "


class _LoggedInputs(NamedTuple):
    """The user turns an episodic log records."""

    count: int
    # The first input's text: the typed message, or for block input its first text block.
    first: str
    # ``"text"`` or ``"blocks"``; ``None`` in logs written before the kind was recorded.
    kind: str | None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _is_logged_blocks(*, text: str) -> bool:
    """Whether *text* is block input as an older episodic log stored it: the
    repr of a list of typed blocks, whole or cut at ``_LOGGED_INPUT_CHARS``.
    """
    if len(text) == _LOGGED_INPUT_CHARS:
        # Cut short, so it no longer parses.
        return text.startswith(_LOGGED_BLOCKS_PREFIX)
    if not text.startswith("["):
        return False
    try:
        blocks = ast.literal_eval(text)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return (
        isinstance(blocks, list)
        and bool(blocks)
        and all(isinstance(block, dict) and "type" in block for block in blocks)
    )


def _logged_user_inputs(*, log_path: Path) -> _LoggedInputs | None:
    """The count, first input and its recorded kind of the user turns in an episodic log.

    ``None`` when the log is missing (e.g. after ``/memory reset episodic``),
    unreadable, or has no user turn.
    """
    if left_unread(log_path):
        return None
    count, first, kind = 0, "", None
    try:
        with log_path.open(encoding="utf-8") as f:
            for line in f:
                # Cheap filter: tool results make up most of the log.
                if '"role": "user"' not in line:
                    continue
                try:
                    episode = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(episode, dict) or episode.get("role") != "user":
                    continue
                if count == 0:
                    meta = episode.get("meta") or {}
                    kind = meta.get("input_kind") if isinstance(meta, dict) else None
                    first = str((meta.get("input_preview") if kind == "blocks" else episode.get("content")) or "")
                count += 1
    except (OSError, ValueError):
        # ValueError: a line torn mid-character fails to decode.
        return None
    return _LoggedInputs(count=count, first=first, kind=kind) if count else None


def format_local_time(moment: datetime) -> str:
    """``YYYY-MM-DD HH:MM`` in the machine's local time zone."""
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


def truncate(text: str, limit: int) -> str:
    """*text* cut to *limit* characters, ending in ``...`` when cut."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _message_text(*, content: object, stamped: bool) -> str:
    """What the person typed: one line, no send-time stamp, at most
    ``_FIRST_MESSAGE_CHARS`` characters. Multimodal input gives its first
    text block.
    """
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                break
    text = str(text).lstrip()
    if stamped:
        text = strip_user_stamp(text)
    text = text[:_FIRST_MESSAGE_CHARS]
    return " ".join(text.split())
