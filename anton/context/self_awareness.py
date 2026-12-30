from __future__ import annotations

from pathlib import Path

from anton.utils.private_dir import left_unread


class SelfAwarenessContext:
    """Reads and manages .anton/context/ files for LLM self-awareness."""

    def __init__(self, context_dir: Path) -> None:
        self._dir = context_dir

    def build(self) -> dict[str, str]:
        """Read all non-dotfiles from the context directory.

        A folder the check of ``~/.anton`` passed over (`left_unread`), such
        as root's folder that the user can't read or a link of root's that
        leads nowhere anton takes, as the project's folder from the home
        folder can be, reads as empty, and so does a file in it that the
        check passed over, such as root's file that its group or others can
        write: it is left out.

        Returns:
            Mapping of filename to file content.
        """
        result: dict[str, str] = {}
        if not self._dir.is_dir() or left_unread(self._dir):
            return result

        for path in sorted(self._dir.iterdir()):
            if path.name.startswith(".") or left_unread(path) or path.is_dir():
                continue
            try:
                result[path.name] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

        return result

    def build_prompt_section(self) -> str:
        """Format context files as a markdown section for system prompt injection."""
        files = self.build()
        if not files:
            return ""

        lines = ["\n## Self-Awareness Context"]
        for filename, content in files.items():
            heading = filename.rsplit(".", 1)[0].replace("-", " ").replace("_", " ").title()
            lines.append(f"\n### {heading}")
            lines.append(content.strip())

        return "\n".join(lines)
