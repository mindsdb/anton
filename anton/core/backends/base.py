"""ScratchpadRuntime ABC — pluggable scratchpad backend contract.

Core interface shared by LocalScratchpadRuntime (CLI) and
our cloud ScratchpadRuntime (Enterprise).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from anton.core.backends.send_guard import CellGuard
from anton.utils.datasources import scrub_output

if TYPE_CHECKING:
    from anton.core.artifacts.preview_policy import PreviewPolicy
    from anton.core.backends.sandbox import CellSandbox

# Returns the host's current coding API key, or None when it has none.
ApiKeySupplier = Callable[[], Awaitable["str | None"]]


# The code of the summary cell `_compact_cells` puts in place of older cells.
_COMPACTED_CELL_CODE = "# (compacted — see summary above)"


@dataclass
class Cell:
    """A single scratchpad execution unit — code in, outputs out.

    `stopped_at` is the line of its own code a cell that failed stopped at,
    as the boot read it from the traceback (`cell_stopped_at`); None where
    the runtime doesn't say. A cell whose process died, was killed or never
    got to run it says `wire.NOTHING_KEPT`: the namespace comes back as of
    the last cell that completed, so it kept nothing it bound. Such a cell
    also says `ended_process`: the pad starts a new process before the next
    cell runs, which runs the startup hooks a cell wrote. So does the cell a
    cancel records, with the code of the cell it stopped, a remote pad's
    cell whose service says it ended its process, and a remote pad's error,
    whose service may have started a new process. `ran_checked` says the
    pad ran the code the cell's write check handed it in place of `code`
    (`code_to_run`), so a later check may read a script the cell wrote and
    ran as the text that ran.
    """

    code: str
    stdout: str
    stderr: str
    error: str | None
    # Before `logs`, the field a host that cuts a saved result short cuts
    # most often, so a result cut there keeps them.
    stopped_at: int | None = None
    ended_process: bool = False
    ran_checked: bool = False
    description: str = ""
    estimated_time: str = ""
    logs: str = ""


@dataclass(frozen=True)
class CompactedCell:
    """The execution evidence the write check needs after outputs are folded."""

    code: str
    errored: bool
    stopped_at: int | None = None
    ended_process: bool = False
    ran_checked: bool = False


def stopped_line(value: object) -> int | None:
    """A cell result's `stopped_at` when it is a line of the cell's code; None
    for anything else, as from a runtime that doesn't send one."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def scrub_cell(cell: Cell) -> Cell:
    """Return a copy of ``cell`` with credentials scrubbed from its output.

    Scrubs ``stdout``, ``stderr``, ``error`` and ``logs``. ``code`` is the
    model's own text and stays as written.
    """
    return replace(
        cell,
        stdout=scrub_output(cell.stdout),
        stderr=scrub_output(cell.stderr),
        error=scrub_output(cell.error) if cell.error else cell.error,
        logs=scrub_output(cell.logs),
    )


class ScratchpadRuntime(ABC):
    """Abstract base class for scratchpad execution backends.

    Concrete implementations provide a specific execution environment
    (local venv, Docker container, etc.). The shared display, compaction,
    and timeout logic lives here so all backends benefit automatically.
    """

    # The code and outcome of every cell `_compact_cells` folded away, in
    # the order they ran. The process still holds what those cells imported
    # and bound, so the write check reads them too (`hold_unapproved_write`).
    compacted_cells: tuple[CompactedCell, ...] = ()
    # Whether this runtime runs the code `expect_run` hands it in place of a
    # cell's own (`code_to_run`), so the write check may read a script a cell
    # writes and runs as the text that runs (`find_cell_writes`, `swaps`).
    runs_checked_code: bool = False
    # Whether this runtime hands each cell its guard (`expect_guard`), so its
    # process refuses a send the write check missed (`send_guard`).
    guards_sends: bool = False
    _pending_run: tuple[str, str | None] | None = None
    _pending_guard: tuple[str, CellGuard | None] | None = None
    # The code of the cell `code_to_run` last ran the checked code of, until
    # `_record_cell` records that cell (`Cell.ran_checked`).
    _ran_checked_code: str | None = None

    def expect_run(self, code: str, run_code: str | None) -> None:
        """The code to run in place of the next cell's `code`, as its write
        check read it (`CellWrites.run_code`); None runs `code` as written."""
        self._pending_run = (code, run_code)

    def expect_guard(self, code: str, guard: CellGuard | None) -> None:
        """What the next cell, `code`, may send, as its check and its card
        decided (`send_guard.CellGuard`); None runs it with no guard."""
        self._pending_guard = (code, guard)

    def guard_for(self, code: str) -> CellGuard | None:
        """The guard `expect_guard` gave for this same code, once. Other code
        than the one it was given for may send nothing."""
        pending, self._pending_guard = self._pending_guard, None
        if pending is None or pending[1] is None:
            return None
        return pending[1] if pending[0] == code else CellGuard()

    def code_to_run(self, code: str) -> str:
        """`code` as this runtime runs it: what `expect_run` gave for this
        same code, once, else `code` itself."""
        pending, self._pending_run = self._pending_run, None
        self._ran_checked_code = None
        if pending is not None and pending[0] == code and pending[1] is not None:
            self._ran_checked_code = code
            return pending[1]
        return code

    def __init__(
        self,
        name: str,
        *,
        coding_provider: str,
        coding_model: str,
        coding_api_key: str,
        coding_base_url: str,
        cells: list[Cell] | None = None,
        workspace_path: Path | None = None,
    ) -> None:
        self.name = name
        self.usage_provider: str | None = None
        self._coding_provider = coding_provider
        self._coding_model = coding_model
        self._coding_api_key = coding_api_key
        self._coding_base_url = coding_base_url
        # Replayed cells can come from storage written before the scrub. Scrubbed
        # in place: the manager hands the same list to every pad it creates.
        if cells is not None:
            cells[:] = [scrub_cell(c) for c in cells]
        self.cells: list[Cell] = cells if cells is not None else []
        self._workspace_path = workspace_path or Path("~/.anton").expanduser()
        self._installed_packages: set[str] = set()

    @property
    def cell_sandbox(self) -> CellSandbox | None:
        """The sandbox policy this runtime's agent code runs under; None runs it unlocked.

        The manager refuses a runtime built for a policy that reports another.
        """
        return None

    @property
    def process_running(self) -> bool:
        """Whether the runtime's process is up now, so the next cell runs in
        it. False where the runtime starts a new process before the next
        cell (`execute_streaming`), as after a death between cells: that
        start runs the startup hooks a cell wrote, so the write check holds
        the cell (`hold_unapproved_write`). True here: a runtime that starts
        its own process again between cells says otherwise."""
        return True

    @abstractmethod
    async def start(self) -> None:
        """Launch the runtime environment."""

    @abstractmethod
    async def reset(self) -> None:
        """Kill the runtime, clear cells, and restart."""

    @abstractmethod
    async def close(self) -> None:
        """Shut down the runtime, preserving any persistent resources."""

    @abstractmethod
    async def cancel(self) -> None:
        """Cancel the currently running cell and restart the runtime."""

    @abstractmethod
    async def install_packages(self, packages: list[str]) -> str:
        """Install Python packages into the runtime environment."""

    @abstractmethod
    async def execute_streaming(
        self,
        code: str,
        *,
        description: str = "",
        estimated_time: str = "",
        estimated_seconds: int = 0,
    ):
        """Execute code and yield progress strings then a final Cell.

        A backend may end without a Cell when the task running the cell is
        cancelled: the local backend kills the cell, records it in ``cells``
        and re-raises the cancel. The CLI creates local runtimes with
        ``cancel_ends_turn=False`` to return the killed Cell and continue.
        """

    @abstractmethod
    async def cleanup(self) -> None:
        """Release all backend-specific resources (venv dir, containers, etc.).

        Called by ScratchpadManager.remove() to fully destroy this runtime.
        Unlike close(), cleanup() removes persistent storage too.
        """

    def venv_python(self) -> str | None:
        """Path to the runtime's Python interpreter, if locally accessible.

        Used by tools (e.g. launch_backend) that need to spawn auxiliary
        processes sharing the scratchpad's installed packages. Returns
        None for runtimes whose interpreter isn't reachable from the
        host process (e.g. remote / Lightsail backends).
        """
        return None

    def _record_cell(self, cell: Cell) -> Cell:
        """Scrub a finished cell, append it to ``cells``, and return the scrubbed copy.

        Backends record every cell through here, so the streamed result, the
        model's tool result, the episodic log and ``dump`` all read scrubbed
        output. A cell whose code `code_to_run` last swapped for its checked
        code says it ran that code (`Cell.ran_checked`).
        """
        checked, self._ran_checked_code = self._ran_checked_code, None
        scrubbed = scrub_cell(replace(cell, ran_checked=checked is not None and checked == cell.code))
        self.cells.append(scrubbed)
        return scrubbed

    def set_scratchpad_ds_env(self, ds_env: dict[str, str] | None) -> None:
        """Override this pad's DS_* env for its next start()/reset(); no-op unless a backend supports it."""

    async def execute(
        self,
        code: str,
        *,
        description: str = "",
        estimated_time: str = "",
        estimated_seconds: int = 0,
    ) -> Cell:
        """Drain execute_streaming() and return just the final Cell."""
        async for item in self.execute_streaming(
            code,
            description=description,
            estimated_time=estimated_time,
            estimated_seconds=estimated_seconds,
        ):
            if isinstance(item, Cell):
                return item
        return Cell(code=code, stdout="", stderr="", error="No result produced.")

    def view(self) -> str:
        """Format all cells with their outputs for LLM consumption."""
        if not self.cells:
            return f"Scratchpad '{self.name}' is empty."

        parts: list[str] = []
        for i, cell in enumerate(self.cells):
            header = f"--- Cell {i + 1}"
            if cell.description:
                header += f": {cell.description}"
            header += " ---"
            parts.append(header)
            parts.append(cell.code)
            if cell.stdout:
                parts.append(f"[output]\n{cell.stdout}")
            if cell.logs:
                parts.append(f"[logs]\n{cell.logs}")
            if cell.stderr:
                parts.append(f"[stderr]\n{cell.stderr}")
            if cell.error:
                parts.append(f"[error]\n{cell.error}")
            if not cell.stdout and not cell.logs and not cell.stderr and not cell.error:
                parts.append("(no output)")
        return "\n".join(parts)

    def render_notebook(self) -> str:
        """Return a clean markdown notebook-style summary of all cells."""
        numbered: list[tuple[int, Cell]] = []
        idx = 0
        for cell in self.cells:
            idx += 1
            if not cell.code.strip():
                continue
            numbered.append((idx, cell))

        if not numbered:
            return f"Scratchpad '{self.name}' has no cells."

        parts: list[str] = [f"## Scratchpad: {self.name} ({len(numbered)} cells)"]

        for i, (num, cell) in enumerate(numbered):
            header = f"\n### Cell {num}"
            if cell.description:
                header += f" \u2014 {cell.description}"
            parts.append(header)
            parts.append(f"```python\n{cell.code}\n```\n")

            if cell.error:
                from anton.core.utils.scratchpad import cell_error_headline

                parts.append(f"**Error:** `{cell_error_headline(cell.error)}`")
                if cell.stdout:
                    truncated = self._truncate_output(cell.stdout.rstrip("\n"))
                    parts.append(f"**Partial output:**\n```\n{truncated}\n```\n")
            elif cell.stdout:
                truncated = self._truncate_output(cell.stdout.rstrip("\n"))
                parts.append(f"**Output:**\n```\n{truncated}\n```\n")

            if cell.logs:
                truncated_logs = self._truncate_output(
                    cell.logs.rstrip("\n"), max_lines=10, max_chars=1000
                )
                parts.append(f"**Logs:**\n```\n{truncated_logs}\n```\n")

            if i < len(numbered) - 1:
                parts.append("---")

        return "\n".join(parts)

    @staticmethod
    def _truncate_output(text: str, max_lines: int = 20, max_chars: int = 2000) -> str:
        """Truncate output to max_lines / max_chars, whichever is shorter."""
        lines = text.split("\n")
        if len(lines) > max_lines:
            kept = "\n".join(lines[:max_lines])
            remaining = len(lines) - max_lines
            return kept + f"\n... ({remaining} more lines)"
        if len(text) > max_chars:
            total = 0
            kept_lines: list[str] = []
            for line in lines:
                if total + len(line) + 1 > max_chars and kept_lines:
                    break
                kept_lines.append(line)
                total += len(line) + 1
            return "\n".join(kept_lines) + "\n... (truncated)"
        return text

    def _compact_cells(self) -> bool:
        """Collapse old cells into a summary cell to reduce context size.

        Keeps the most recent settings.cell_keep_recent cells intact. Returns
        True if compaction actually happened.
        """
        from anton.core.settings import CoreSettings

        keep = CoreSettings().cell_keep_recent
        if len(self.cells) <= keep + 1:
            return False

        to_compact = self.cells[:-keep]
        recent = self.cells[-keep:]

        summary_lines: list[str] = []
        for i, cell in enumerate(to_compact, 1):
            status = "error" if cell.error else "ok"
            desc = cell.description or f"Cell {i}"
            first_line = ""
            output = cell.stdout or cell.error or ""
            if output:
                first_line = output.strip().split("\n")[0][:120]
            summary_lines.append(f"  [{status}] {desc}: {first_line}")

        summary_text = f"# Compacted {len(to_compact)} earlier cells:\n" + "\n".join(
            summary_lines
        )
        # A cell that gives the line it stopped at stopped on an error, whatever its `error` says.
        self.compacted_cells = (
            *self.compacted_cells,
            *(CompactedCell(code=cell.code, errored=bool(cell.error) or cell.stopped_at is not None,
                            stopped_at=cell.stopped_at, ended_process=cell.ended_process,
                            ran_checked=cell.ran_checked)
              for cell in to_compact if cell.code != _COMPACTED_CELL_CODE),
        )
        summary_cell = Cell(
            code=_COMPACTED_CELL_CODE,
            stdout=summary_text,
            stderr="",
            error=None,
            description=f"Summary of cells 1–{len(to_compact)}",
        )
        self.cells = [summary_cell] + recent
        return True


class ScratchpadRuntimeFactory(Protocol):
    def __call__(
        self,
        *,
        name: str,
        cells: list[Cell] | None,
        coding_provider: str,
        coding_model: str,
        coding_api_key: str,
        coding_base_url: str,
        workspace_path: Path | None,
        # Directory for cell I/O. Workspace still owns virtual environments and snapshots.
        cell_working_directory: Path | None = None,
        # The Workspace's artifacts folder, which cells outside the workspace find
        # through ARTIFACTS_ROOT_ENV. Passed with cell_working_directory.
        artifacts_dir: Path | None = None,
        # The session's output folder, absolute, which cells outside the workspace
        # find through OUTPUT_DIR_ENV. Passed with cell_working_directory.
        output_dir: Path | None = None,
        # Conversation/session identifier, when the host supplies one. Scopes the
        # namespace snapshot so two conversations in one workspace can reuse the same
        # pad name without reading each other's state (ENG-1124). Optional so hosts
        # and test doubles that predate it keep working.
        session_id: str | None = None,
        # Explicit DS_* env values for this pad, when the host has a data vault
        # to scope them from. Optional for hosts/test doubles that predate it.
        scratchpad_ds_env: dict[str, str] | None = None,
        # Explicit workspace .env values for this pad. Optional for hosts
        # and test doubles that predate it.
        workspace_env_overlay: dict[str, str] | None = None,
        # The Landlock policy the pad's agent code runs under. The manager
        # passes it only when set, and refuses a factory without it then.
        cell_sandbox: CellSandbox | None = None,
        # Returns the host's current coding API key, which can change after
        # the pad starts. Optional for factories that predate it.
        coding_api_key_supplier: ApiKeySupplier | None = None,
        # The OpenAI transport the agent's coding provider sends on, so the
        # pad's model calls use the same API. Optional for factories that
        # predate it, which leave the pad to infer it from the base URL.
        coding_flavor: str | None = None,
        # False makes the pad's web_search() raise instead of searching. The
        # manager passes it only when False.
        internet_research_enabled: bool = True,
        # False makes the pad's classify() and classify_yes_no() raise. The
        # manager passes it only when False.
        classify_enabled: bool = True,
        # False makes the pad's web_search() raise (zero data retention). The
        # manager passes it only when False.
        scratchpad_web_search_enabled: bool = True,
        # The model the pad's generate_image() asks for. The manager passes it
        # only when one is configured; without it the pad resolves its own.
        image_model: str | None = None,
        # The session's staging folder for new artifacts. The manager passes
        # it only when there is one; without it the pad reads the environment.
        artifact_staging_root: Path | None = None,
        # The hosts a page may load from, for the pad's report_tools.check().
        # The manager passes it only when it is not the default.
        preview_policy: PreviewPolicy | None = None,
    ) -> ScratchpadRuntime: ...
