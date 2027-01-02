"""What a page's own server would change outside this computer, read before it
starts. Nothing watches the server once it runs, so this is the one time a
person can be asked."""

from __future__ import annotations

import ast
import logging
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anton.core.tools.run_command import command_cell
from anton.core.utils.script_runs import parsed
from anton.core.utils.write_check import CellWrites, OutsideSend, find_cell_writes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppStart:
    """A server's code as the check reads it."""

    source: str
    #: What its code changes, as it starts or when a request asks for it; None when the check couldn't read it.
    writes: CellWrites | None
    #: Whether it changes something as it starts.
    at_start: bool = False

    @property
    def unread(self) -> bool:
        return self.writes is None or self.writes.unchecked

    def needs_card(self, connections: Sequence[str]) -> bool:
        """Whether a person is asked before it starts. A change that waits for
        a request counts only with a saved connection to make it with."""
        return self.unread or self.at_start or bool(connections) and self.writes is not None and self.writes.needs_approval()

    def covers(self, connections: Sequence[str]) -> frozenset[str]:
        """What a card about it covers, to tell whether a rewritten server does anything more."""
        writes = self.writes or CellWrites()
        return frozenset([
            *(f"connection {name}" for name in connections),
            *(["code the check couldn't read"] if self.unread else []),
            *(f"{send.route} {send.action} {send.target or send.call}" for send in writes.sends),
            *(write.statement for write in writes.sql),
            *(call.call for call in writes.calls),
        ])


def read_app_start(file: Path, *, folder: Path, extra_args: Sequence[str] = ()) -> AppStart:
    """Read a server three times, with the project files it imports: as the
    command that starts it, as code whose routes are called, since a request's
    own text may be the SQL or the address a route uses, and as a test client
    asks it, which reaches the routes that another file has. `extra_args` are
    the launch's own arguments after `--port`, so the start is read as run."""
    source = ""
    try:
        source = file.read_text(encoding="utf-8", errors="replace")
        writes = _check(_with_routes_called(source), folder)
        started = _check(_command(["python", os.path.relpath(file, folder), "--port", "8000", *map(str, extra_args)], folder), folder)
        answers = _check(f"import {file.stem}\nfrom starlette.testclient import TestClient\nTestClient({file.stem}).request(input(), '/')\n", folder)
        if answers.needs_approval():
            writes = _with_its_files(writes, file, folder)
    except (OSError, SyntaxError):
        return AppStart(source=source, writes=None)
    except Exception as exc:
        logger.warning("write approval: the check failed on an app's backend (%s)", type(exc).__name__)
        return AppStart(source=source, writes=None)
    if not writes.needs_approval() and (found := started if started.needs_approval() else answers).needs_approval():
        # Only its start or its files say so. The line is the one of the command, not of the app's code.
        writes = found.model_copy(update={"sends": tuple(s.model_copy(update={"line": 0}) for s in found.sends)})
    return AppStart(source=source, writes=writes, at_start=started.needs_approval())


def _with_its_files(writes: CellWrites, file: Path, folder: Path) -> CellWrites:
    """What a server changes with what each project file it imports does, by that file's name in place of its lines."""
    for path, text in _imported(file, folder).items():
        name = path.relative_to(folder).as_posix()
        found = _check(_with_routes_called(text), folder)
        if not found.needs_approval():
            continue
        # Calling into the file says less than what the file does, and what such a call sends is what the file's own code sends.
        done, own = set(map(_does, found.sends)), [s for s in writes.sends if not _calls_into(s, name)]
        sends = [s for s in own if _does(s) not in done or not s.named and any(not part.shown for part in s.parts)]
        sends += [s.model_copy(update={"line": 0, "script": s.script or name}) for s in found.sends if not _calls_into(s, name)]
        writes = writes.model_copy(update={
            "sends": tuple(sends),
            "sql": (*writes.sql, *(w.model_copy(update={"line": 0, "script": w.script or name}) for w in found.sql)),
            "calls": (*writes.calls, *(c.model_copy(update={"line": 0, "script": c.script or name}) for c in found.calls)),
        })
    return writes


def _calls_into(send: OutsideSend, name: str) -> bool:
    return send.route == "script" and send.target == name


def _does(send: OutsideSend) -> str:
    """What a send is, the same for a line that calls a function and for the function's own line."""
    return send.model_dump_json(exclude={"line", "end_line", "script", "call", "note", "named"})


def _imported(file: Path, folder: Path) -> dict[Path, str]:
    """The project's files that a file imports, and those that they import, each with its text."""
    out: dict[Path, str] = {}
    todo = [file]
    for at in todo:
        text = at.read_text(encoding="utf-8", errors="replace")
        if at != file:
            out[at] = text
        for node in ast.walk(parsed(text) or ast.Module([], [])):
            if isinstance(node, ast.Import):
                roots, names = (file.parent, folder), [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = (at.parents[node.level - 1],) if node.level else (file.parent, folder)
                names = [node.module or "", *(f"{node.module or ''}.{a.name}".strip(".") for a in node.names)]
            else:
                continue
            for name in filter(None, names):
                found = [p for root in roots for p in (root.joinpath(*name.split(".")).with_suffix(".py"), root.joinpath(*name.split("."), "__init__.py"))]
                todo += [p for p in found if p.is_file() and p.is_relative_to(folder) and p not in todo][:1]
    return out


def sends_as_imported(file: Path) -> bool:
    """Whether importing a server's code, which starts nothing, already
    changes something outside this computer, or can't be read."""
    try:
        return _check(_command(["python", "-c", f"import {file.stem}"], file.parent), file.parent).needs_approval()
    except Exception as exc:
        logger.warning("write approval: the check failed on an app's backend (%s)", type(exc).__name__)
        return True


def _command(words: Sequence[str], folder: Path) -> str:
    return command_cell(command=shlex.join(words), cwd=str(folder), timeout_s=60)


def _check(code: str, folder: Path) -> CellWrites:
    return find_cell_writes(code=code, earlier=(), snapshots=(), scope="outside", project_root=folder)


def _with_routes_called(source: str) -> str:
    """The code, with a call at its end of each function a decorator hands to
    the server, given values only the request knows."""
    calls = [
        f"{node.name}({', '.join(['input()'] * len([*node.args.posonlyargs, *node.args.args]))})"
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list
    ]
    return "\n".join([source, *calls, ""])
