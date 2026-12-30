"""Episodic memory — timestamped, searchable archive of conversations.

Brain analog: Medial Temporal Lobe episodic memory system.  Logs every
turn (user input, assistant response, tool calls, scratchpad cells) as
JSONL.  Fire-and-forget: never blocks anything.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from anton.utils.nofollow import open_append_nofollow
from anton.utils.private_dir import left_unread, write_text_with_umask_mode


@dataclass
class Episode:
    ts: str  # ISO 8601
    session: str  # Session ID (matches filename stem)
    turn: int
    role: str  # "user" | "assistant" | "tool_call" | "tool_result" | "scratchpad"
    content: str
    meta: dict = field(default_factory=dict)


def _split_lines(text: str, keepends: bool = False) -> list[str]:
    """Split a session file on the "\\n" that log() writes.

    str.splitlines() also breaks on U+0085, U+2028 and U+2029, which
    json.dumps(ensure_ascii=False) leaves raw inside content.  CRLF files are
    already normalised by read_text()'s universal newlines.
    """
    parts = text.split("\n")
    if not keepends:
        return parts
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _parse_utc(value: object) -> datetime | None:
    """Parse an ISO 8601 timestamp as an aware UTC datetime; None if unusable."""
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


class EpisodicMemory:
    """Append-only conversation archive stored as per-session JSONL files.

    A session file the check of ``~/.anton`` passed over (`left_unread`),
    such as root's file that its group or others can write, as running
    anton with sudo can leave it, reads as missing: recall and the session's
    items skip it, and neither a clear nor a turn's removal changes it.
    """

    def __init__(self, episodes_dir: Path, *, enabled: bool = True) -> None:
        self._dir = episodes_dir
        self._enabled = enabled
        self._session_id: str | None = None
        self._file: Path | None = None

    def clear(self) -> None:
        if not left_unread(self._dir) and self._dir.is_dir():
            for f in self._dir.glob("*.jsonl"):
                if not left_unread(f):
                    f.unlink()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def start_session(self) -> str:
        """Create a new JSONL file for this session and return the session ID."""
        return self.resume_session(datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))

    def resume_session(self, session_id: str) -> str:
        """Resume an existing session by reusing its session ID and file."""
        self._session_id = session_id
        self._file = None
        if not left_unread(self._dir) and Path(self._session_id).name == self._session_id:
            self._dir.mkdir(parents=True, exist_ok=True)
            self._file = self._dir / f"{self._session_id}.jsonl"
        return self._session_id

    def log(self, episode: Episode) -> None:
        """Append an episode to the current session file.  Never raises."""
        if not self._enabled or self._file is None:
            return
        try:
            import sys

            line = json.dumps(asdict(episode), ensure_ascii=False) + "\n"
            if left_unread(self._file) or self._file.is_symlink():
                return
            fd = open_append_nofollow(self._dir.parent, self._file, mode=0o666)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                if sys.platform != "win32":
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX)
                    f.write(line)
                    f.flush()
                    fcntl.flock(f, fcntl.LOCK_UN)
                else:
                    f.write(line)
        except Exception:
            pass  # Fire-and-forget

    def log_turn(
        self,
        turn: int,
        role: str,
        content: str,
        **meta: object,
    ) -> None:
        """Convenience wrapper around log()."""
        if not self._enabled or self._session_id is None:
            return
        self.log(
            Episode(
                ts=datetime.now(timezone.utc).isoformat(),
                session=self._session_id,
                turn=turn,
                role=role,
                content=content,
                meta=dict(meta),
            )
        )

    def recall(
        self,
        query: str,
        *,
        max_results: int = 20,
        days_back: int | None = None,
    ) -> list[Episode]:
        """Search episodes for *query* (case-insensitive substring match).

        When a user turn matches, returns the full episode context: the
        matching turn plus the assistant response, tool calls, and scratchpad
        results from the same turn. This mirrors real episodic recall — you
        remember the whole episode, not just the cue.

        Returns newest-first, capped at *max_results* episodes (each episode
        may include multiple turns).
        """
        if not self._dir.is_dir():
            return []

        cutoff: datetime | None = None
        if days_back is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)

        pattern = re.compile(re.escape(query), re.IGNORECASE)
        matches: list[Episode] = []
        seen_turns: set[tuple[str, int]] = set()  # (session, turn) dedup

        # Iterate files newest-first (filenames sort chronologically)
        for path in sorted(self._dir.glob("*.jsonl"), reverse=True):
            if left_unread(path):
                continue
            # Resumed sessions keep appending to the file named after the
            # session's start, so the cutoff is applied per message below.
            file_dt: datetime | None = None
            if cutoff is not None:
                try:
                    file_dt = datetime.strptime(path.stem, "%Y%m%d_%H%M%S").replace(
                        tzinfo=timezone.utc,
                    )
                except ValueError:
                    pass

            try:
                lines = _split_lines(path.read_text(encoding="utf-8").strip())
            except Exception:
                continue

            # Parse all episodes in this file for context lookups.
            # memory_read/memory_write are system events, not conversation turns.
            all_episodes: list[Episode] = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    ep = Episode(**json.loads(line))
                    if ep.role in ("memory_read", "memory_write"):
                        continue
                    if cutoff is not None:
                        # A message cannot predate its session, so the file
                        # name's time is a floor; it also stands in for a
                        # missing or malformed ts.
                        times = [t for t in (_parse_utc(ep.ts), file_dt) if t is not None]
                        if times and max(times) < cutoff:
                            continue
                    all_episodes.append(ep)
                except Exception:
                    continue

            # Build turn index: (session, turn) -> list of episodes
            turn_index: dict[tuple[str, int], list[Episode]] = {}
            for ep in all_episodes:
                key = (ep.session, ep.turn)
                turn_index.setdefault(key, []).append(ep)

            # Search newest-first
            for ep in reversed(all_episodes):
                if not pattern.search(ep.content):
                    continue

                key = (ep.session, ep.turn)
                if key in seen_turns:
                    continue
                seen_turns.add(key)

                # Include the matching turn's full context
                turn_episodes = turn_index.get(key, [ep])
                matches.extend(turn_episodes)

                # Also grab the next turn if it has an assistant response
                if ep.role == "user":
                    next_key = (ep.session, ep.turn + 1)
                    if next_key not in seen_turns:
                        next_eps = turn_index.get(next_key, [])
                        has_response = any(
                            e.role in ("assistant", "tool_result", "scratchpad")
                            for e in next_eps
                        )
                        if next_eps and has_response:
                            seen_turns.add(next_key)
                            matches.extend(next_eps)

                if len(seen_turns) >= max_results:
                    return matches

        return matches

    def get_conversation(self) -> list[Episode]:
        """Yield conversation episodes for the current session (excludes memory entries)."""
        for ep in self.get_items():
            if ep.role not in ["memory_write", "memory_read"]:
                yield ep

    def del_episode_entry(self, turn: int) -> bool:
        """Remove all episode lines for *turn* from the current session file."""
        if self._file is None or left_unread(self._file) or not self._file.is_file():
            return False
        kept = []
        removed = 0
        for line in _split_lines(self._file.read_text(encoding="utf-8"), keepends=True):
            if not line.strip():
                kept.append(line)
                continue
            try:
                ep = Episode(**json.loads(line))
                if ep.turn == turn:
                    removed += 1
                    continue
            except Exception:
                pass
            kept.append(line)
        if removed == 0:
            return False
        write_text_with_umask_mode(self._file, "".join(kept))
        return True

    def recall_formatted(
        self,
        query: str,
        **kwargs: object,
    ) -> str:
        """Return a human-readable string of matching episodes."""
        episodes = self.recall(query, **kwargs)  # type: ignore[arg-type]
        if not episodes:
            return f"No episodes found matching '{query}'."
        lines: list[str] = []
        for ep in episodes:
            max_len = (
                2000 if ep.role in ("assistant", "scratchpad", "tool_result", "tool_call") else 500
            )
            lines.append(f"[{ep.ts}] ({ep.role}) {ep.content[:max_len]}")
        return "\n".join(lines)

    def get_items(
        self,
    ) -> list[Episode]:
        """Return episodes for a session filtered by role, deduplicated by content.

        Used by /share export to collect the memory payload for a session.
        """
        if not self._dir.is_dir():
            return []
        path = self._dir / f"{self._session_id}.jsonl"
        if left_unread(path) or not path.is_file():
            return []
        result: list[Episode] = []
        try:
            for line in _split_lines(path.read_text(encoding="utf-8")):
                if not line.strip():
                    continue
                try:
                    result.append(Episode(**json.loads(line)))
                except Exception:
                    continue
        except Exception:
            pass
        return result

    def get_memory_usage(
        self,
    ) -> list[Episode]:
        """Return episodes for a session filtered by role, deduplicated by content.

        Used by /share export to collect the memory payload for a session.
        """
        seen: set[str] = set()
        result: list[Episode] = []
        for ep in self.get_items():
            if ep.role not in ["memory_write", "memory_read"]:
                continue
            if ep.content in seen:
                continue
            seen.add(ep.content)
            result.append(ep)
        return result

    def session_count(self) -> int:
        """Count the number of session files."""
        if not self._dir.is_dir():
            return 0
        return sum(1 for _ in self._dir.glob("*.jsonl"))
