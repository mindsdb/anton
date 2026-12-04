"""Reconsolidator — Migrates legacy memory formats to the new schema.

Named for memory reconsolidation (Nader et al., 2000): when a consolidated
memory is reactivated, it enters a labile state where it can be modified
before being re-stored. The memory content is preserved but the "format"
(synaptic organization, schema integration) changes.

The Reconsolidator does exactly this: reactivates old-format memories
(SelfAwarenessContext, LearningStore) and re-encodes them into the new
Hippocampus format. Like biological reconsolidation, this process:
  - Preserves content while updating structure
  - Risks corruption if interrupted (uses atomic writes)
  - Is necessary for long-term system health
  - Only runs once per memory (one-time migration)
"""

from __future__ import annotations

import json
from pathlib import Path

from anton.core.memory.hippocampus import Hippocampus, write_text_atomic

_IN_PROGRESS_MARKER = ".reconsolidating"
_COMPLETE_MARKER = ".reconsolidated"
# Attempts before an unfinished migration is committed anyway, so a legacy
# file that can never be migrated does not re-run the migration forever.
_MAX_ATTEMPTS = 3


def needs_reconsolidation(project_dir: Path) -> bool:
    """Check if legacy memory formats exist and need migration.

    Returns True if old-format files exist AND either:
      - an earlier migration crashed mid-way (`.reconsolidating` present without
        `.reconsolidated`), OR
      - no completion marker and no new-format files exist yet (preserving
        backwards compatibility with pre-marker migrated repos).
    """
    # Legacy directories
    legacy_context = project_dir / "context"
    legacy_learnings = project_dir / "learnings"

    # New memory directory
    new_memory = project_dir / "memory"

    has_legacy = (
        (legacy_context.is_dir() and any(legacy_context.iterdir()))
        or (legacy_learnings.is_dir() and any(legacy_learnings.iterdir()))
    )
    if not has_legacy:
        return False

    if (new_memory / _COMPLETE_MARKER).is_file():
        return False
    if (new_memory / _IN_PROGRESS_MARKER).is_file():
        return True

    has_new = new_memory.is_dir() and any(
        f for f in new_memory.iterdir()
        if f.name in ("rules.md", "lessons.md", "profile.md")
    )

    return not has_new


def _write_marker_atomic(path: Path, text: str) -> None:
    write_text_atomic(path, text, prefix=f"{path.name}.")


def _read_attempts(marker: Path) -> int:
    """Attempts recorded in the in-progress marker (0 when absent or unreadable)."""
    try:
        for line in marker.read_text(encoding="utf-8").splitlines():
            if line.startswith("attempts="):
                return max(0, int(line.split("=", 1)[1]))
    except (OSError, ValueError):
        pass
    return 0


def reconsolidate(project_dir: Path) -> list[str]:
    """One-time migration from legacy memory systems.

    Reactivates and re-encodes:
      .anton/context/*.md → project memory/rules.md + memory/lessons.md
      .anton/learnings/*.md → project memory/lessons.md + memory/topics/

    Writes an in-progress marker before encoding and atomically commits a
    completion marker only after all legacy files finish, so a mid-migration
    crash is safely resumed on the next startup.

    Returns list of actions taken for logging.
    """
    actions: list[str] = []

    memory_dir = project_dir / "memory"
    context_dir = project_dir / "context"
    learnings_dir = project_dir / "learnings"
    has_legacy = (
        (context_dir.is_dir() and any(context_dir.iterdir()))
        or (learnings_dir.is_dir() and any(learnings_dir.iterdir()))
    )
    if not has_legacy:
        return actions

    in_progress = memory_dir / _IN_PROGRESS_MARKER
    complete = memory_dir / _COMPLETE_MARKER
    attempts = _read_attempts(in_progress)
    if attempts >= _MAX_ATTEMPTS:
        # Give up on what cannot be migrated rather than re-run it every launch.
        _write_marker_atomic(complete, "complete\n")
        try:
            in_progress.unlink(missing_ok=True)
        except OSError:
            pass
        return actions
    _write_marker_atomic(in_progress, f"in_progress\nattempts={attempts + 1}\n")

    hc = Hippocampus(memory_dir)
    read_failed = False

    # --- Migrate .anton/context/*.md (SelfAwarenessContext files) ---
    if context_dir.is_dir():
        for path in sorted(context_dir.iterdir()):
            if path.name.startswith(".") or path.is_dir():
                continue
            if not path.suffix == ".md":
                continue

            try:
                content = path.read_text(encoding="utf-8").strip()
            except (FileNotFoundError, PermissionError, IsADirectoryError, UnicodeDecodeError):
                continue  # will not heal by retrying
            except OSError:
                # Possibly transient: leave the migration incomplete so the
                # next startup retries this file (bounded by _MAX_ATTEMPTS).
                read_failed = True
                continue

            if not content:
                continue

            # Each context file becomes a set of lessons
            # The filename gives us the topic
            topic = path.stem.replace("-", " ").replace("_", " ")
            slug = Hippocampus._sanitize_slug(topic)

            # Split content into individual facts/lines
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                # Strip bullet prefixes
                if line.startswith("- "):
                    line = line[2:]
                elif line.startswith("* "):
                    line = line[2:]

                if len(line) > 5:  # Skip very short fragments
                    hc.encode_lesson(line, topic=slug, source="user")

            actions.append(f"Migrated context/{path.name} → memory/lessons.md + topics/{slug}.md")

    # --- Migrate .anton/learnings/*.md (LearningStore files) ---
    if learnings_dir.is_dir():
        # Read index for topic metadata
        index_path = learnings_dir / "index.json"
        index: dict = {}
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        if not isinstance(index, dict):
            index = {}

        for path in sorted(learnings_dir.iterdir()):
            if path.name.startswith(".") or path.is_dir():
                continue
            if path.name == "index.json":
                continue
            if not path.suffix == ".md":
                continue

            try:
                content = path.read_text(encoding="utf-8").strip()
            except (FileNotFoundError, PermissionError, IsADirectoryError, UnicodeDecodeError):
                continue  # will not heal by retrying
            except OSError:
                # Possibly transient: leave the migration incomplete so the
                # next startup retries this file (bounded by _MAX_ATTEMPTS).
                read_failed = True
                continue

            if not content:
                continue

            slug = path.stem
            meta = index.get(slug)
            topic = meta.get("topic") if isinstance(meta, dict) else None
            topic = topic or slug.replace("_", " ")

            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line == "---":
                    continue

                if line.startswith("- "):
                    line = line[2:]
                elif line.startswith("* "):
                    line = line[2:]

                if len(line) > 5:
                    hc.encode_lesson(line, topic=slug, source="consolidation")

            actions.append(f"Migrated learnings/{path.name} → memory/lessons.md + topics/{slug}.md")

    if read_failed:
        # Keep the in-progress marker so needs_reconsolidation() stays True.
        return actions

    _write_marker_atomic(complete, "complete\n")
    try:
        in_progress.unlink(missing_ok=True)
    except OSError:
        pass

    if actions:
        actions.insert(0, f"Reconsolidated {len(actions)} legacy memory files into new format")

    return actions
