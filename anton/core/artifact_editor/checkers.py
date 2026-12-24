"""Does the artifact still work? One result shape, several ways to find out.

The editor asks once the model says it is done (never after every edit), and a
failure goes back into the same conversation for repair. Every checker returns
a :class:`CheckResult`: ``passed``, ``failed`` or ``unverified``. Unverified
means nothing could load the page here, and it is never treated as passed:
Mochi soft-passes a check nobody answered, anton does not.

* :class:`StaticChecker`: what can be checked without a browser. JSON parses,
  ``backend.py`` compiles, an HTML page still has its document and its
  ``<script>`` tags balanced, and with ``node`` installed every inline script
  parses. Always first: a page whose script does not parse needs no browser to
  say so, and it costs milliseconds.
* :class:`PackageChecker`: a Word, Excel or PowerPoint document whose parts
  were edited still opens: the package is a sound zip, every edited part is
  well-formed XML, and python-docx / openpyxl / python-pptx load it when they
  are installed. A document has no page to load, so for an edit that touched
  only documents this is the whole check.
* :class:`BackendChecker`: a running app starts on the edited backend code, so
  the browser checks after it load the page against that code.
* :class:`RenderCheckChecker`: the render-check service (``POST /v1/check``),
  the headless Chromium that loads a page the way the app preview does. Static
  pages, in cowork-server and wherever ``ANTON_RENDER_CHECK_URL`` is set.
* :class:`RenderUrlChecker`: the same service's URL mode (``POST
  /v1/check-url``) for a fullstack app whose live address is known: the page is
  loaded from its running backend, so its API calls are real.
* :class:`ElectronChecker`: the desktop app's own browser (``html_lint``).
* :class:`PreviewChecker`: the user's open preview, through the host
  (``ChatSessionConfig.preview_checker``). No preview open → unverified.

:func:`select_checker` picks per environment and artifact kind.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from anton.core.artifact_editor.workspace import WorkspaceError
from anton.core.artifacts.live_data_guidance import data_service_in_page
from anton.core.artifacts.page_checker import (
    LocalBrowserChecker,
    PageChecker,
    PageCheckRequest,
    RenderServiceChecker,
    environment_checker,
)
from anton.core.artifacts.preview_policy import DEFAULT, PagePolicy, PreviewPolicy, no_host_but

if TYPE_CHECKING:
    from anton.core.artifact_editor.workspace import ArtifactWorkspace
    from anton.core.artifacts.backend_restart import AppBackend
    from anton.core.backends.sandbox import ReadPolicy

__all__ = [
    "CheckResult",
    "Checker",
    "BackendChecker",
    "ChainChecker",
    "ElectronChecker",
    "Finding",
    "PackageChecker",
    "PreviewChecker",
    "RenderCheckChecker",
    "RenderUrlChecker",
    "StaticChecker",
    "select_checker",
]

_log = logging.getLogger(__name__)

CheckStatus = Literal["passed", "failed", "unverified"]

# Findings shown to the model in one repair message; the rest are counted.
MAX_FINDINGS_SHOWN = 12
NODE_TIMEOUT_S = 10.0
FULLSTACK_KINDS = frozenset({"fullstack-stateless-app", "fullstack-stateful-app"})


def edited_page_policy(policy: PreviewPolicy, kind: str) -> PagePolicy:
    """What the page of an edited artifact may load: a fullstack app's own list where apps run live."""
    from anton.core.artifacts.live_app_slots import live_apps_enabled

    return policy.page(live_app=kind in FULLSTACK_KINDS and live_apps_enabled())


@dataclass
class Finding:
    kind: str
    message: str
    viewport: str | None = None
    stack: str | None = None
    source: str | None = None

    def line(self) -> str:
        where = f" [{self.viewport}]" if self.viewport else ""
        src = f" ({self.source})" if self.source else ""
        text = f"- {self.kind}{where}{src}: {self.message}"
        if self.stack:
            text += "\n  " + "\n  ".join(self.stack.strip().splitlines()[:6])
        return text


@dataclass
class CheckResult:
    status: CheckStatus
    channel: str  # "package" | "static" | "backend" | "render" | "render-url" | "preview" | "electron"
    findings: list[Finding] = field(default_factory=list)
    screenshot_b64: str | None = None
    ms: int = 0
    note: str = ""
    # The screenshot's media type, when there is one.
    screenshot_media_type: str = "image/png"
    # The render check's comparison with the page as it was before (a
    # `render_check.Comparison`), for the turn's page record. None elsewhere.
    comparison: object | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def describe(self) -> str:
        """The findings, worded for the model's repair message."""
        lines = [f"{self.channel} check: {self.status}"]
        if self.note:
            lines.append(self.note)
        shown = self.findings[:MAX_FINDINGS_SHOWN]
        lines += [one.line() for one in shown]
        if len(self.findings) > len(shown):
            lines.append(f"- and {len(self.findings) - len(shown)} more findings")
        return "\n".join(lines)


class Checker(Protocol):
    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult: ...


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _entry_page(ws: "ArtifactWorkspace", changed: Sequence[str]) -> str | None:
    pages = [p for p in changed if p.lower().endswith((".html", ".htm"))]
    if ws.primary and (ws.primary in pages or not pages):
        return ws.primary
    return pages[0] if pages else ws.primary


# ── static ────────────────────────────────────────────────────────────

_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.S | re.I)
_TYPE_RE = re.compile(r"""\btype\s*=\s*["']?([^"'\s>]+)""", re.I)
_SRC_RE = re.compile(r"\bsrc\s*=", re.I)
_JS_TYPES = frozenset({"", "text/javascript", "application/javascript", "module", "text/babel"})


def _inline_scripts(html: str) -> list[tuple[str, str, int]]:
    """(type, source, line number) of each inline script a browser would run or parse."""
    found = []
    for match in _SCRIPT_RE.finditer(html):
        attrs, body = match.group(1), match.group(2)
        if _SRC_RE.search(attrs) or not body.strip():
            continue
        kind = (_TYPE_RE.search(attrs).group(1).lower() if _TYPE_RE.search(attrs) else "")
        line = html.count("\n", 0, match.start(2)) + 1
        found.append((kind, body, line))
    return found


async def _node_check(source: str, *, module: bool, node: str) -> str | None:
    """`node --check` on SOURCE: the syntax error, or None when it parses (or node gave no answer)."""
    suffix = ".mjs" if module else ".js"
    with tempfile.TemporaryDirectory(prefix="anton-editor-check-") as tmp:
        path = Path(tmp) / f"script{suffix}"
        path.write_text(source, encoding="utf-8")
        try:
            proc = await asyncio.create_subprocess_exec(
                node, "--check", str(path),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
        except OSError:
            return None
        try:
            _, err = await asyncio.wait_for(proc.communicate(), NODE_TIMEOUT_S)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return None
        except asyncio.CancelledError:
            proc.kill()
            raise
        if proc.returncode == 0:
            return None
        text = err.decode("utf-8", "replace")
        for shown in {str(path), os.path.realpath(path)}:
            text = text.replace(shown, "script")
        # node prints the offending line, a caret line, then "SyntaxError: ...".
        lines = [line for line in text.splitlines() if line.strip() and not line.startswith("Node.js v")]
        return "\n".join(lines[:6]) or "the script does not parse"


class StaticChecker:
    """Checks that need no browser. Fails only on something certain."""

    channel = "static"

    def __init__(
        self, *, node: str | None | Literal["auto"] = "auto", cell_sandbox=None, read_policy=None,
        preview_policy: PreviewPolicy = DEFAULT,
    ) -> None:
        self._preview_policy = preview_policy
        # Under a sandbox policy no process is started on the agent's files:
        # the JSON, Python and HTML checks still run in this process.
        if cell_sandbox is not None:
            node = None
        self._read_policy = read_policy if read_policy is not None else cell_sandbox
        self._node = shutil.which("node") if node == "auto" else node

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        findings: list[Finding] = []
        for path in changed:
            lower = path.lower()
            if not lower.endswith((".json", ".py", ".html", ".htm", ".js", ".mjs")):
                continue
            try:
                text = ws.read_check_text(path, self._read_policy)
            except WorkspaceError as exc:
                findings.append(Finding("unreadable_file", str(exc), source=path))
                continue
            if text is None:
                continue
            if lower.endswith(".json"):
                try:
                    json.loads(text)
                except ValueError as exc:
                    findings.append(Finding("invalid_json", f"{path} is not valid JSON: {exc}", source=path))
            elif lower.endswith(".py"):
                try:
                    compile(text, path, "exec", dont_inherit=True)
                except SyntaxError as exc:
                    findings.append(Finding(
                        "syntax_error", f"{path} line {exc.lineno}: {exc.msg}: {(exc.text or '').strip()}",
                        source=path,
                    ))
            elif lower.endswith((".html", ".htm")):
                findings += await self._html(path, text, edited_page_policy(self._preview_policy, ws.kind).connect_hosts)
            elif lower.endswith((".js", ".mjs")) and self._node:
                error = await _node_check(text, module=lower.endswith(".mjs"), node=self._node)
                if error:
                    findings.append(Finding("syntax_error", f"{path}: {error}", source=path))
        status: CheckStatus = "failed" if findings else "passed"
        return CheckResult(status=status, channel=self.channel, findings=findings, ms=_ms(started))

    async def _html(self, path: str, text: str, connect_hosts: tuple[str, ...]) -> list[Finding]:
        findings: list[Finding] = []
        low = text.lower()
        if "<html" not in low and "<body" not in low:
            findings.append(Finding("broken_page", f"{path} has no <html> or <body>: the page lost its document",
                                    source=path))
        opened = len(re.findall(r"<script\b", text, re.I))
        closed = len(re.findall(r"</script\s*>", text, re.I))
        if opened != closed:
            findings.append(Finding(
                "broken_page", f"{path} has {opened} <script> tags but {closed} </script>: a script is not closed",
                source=path,
            ))
        # A page never calls a data service from the browser (ENG-5126): the
        # preview and a published page block it, and the page shows nothing.
        service = data_service_in_page(text, allowed_hosts=connect_hosts)
        if service:
            findings.append(Finding(
                "data_service",
                f"{path} calls a data service from the browser ({service[:80]}): the preview and a "
                f"published page reach {no_host_but(connect_hosts)}. Show the data the page already has, "
                "labelled with its time and source; only a fullstack app's own backend can fetch it live.",
                source=path,
            ))
        for kind, body, line in _inline_scripts(text):
            if kind in ("application/json", "application/ld+json", "importmap"):
                try:
                    json.loads(body)
                except ValueError as exc:
                    findings.append(Finding("invalid_json", f"{path} line {line}: a JSON script does not parse: {exc}",
                                            source=path))
                continue
            if kind not in _JS_TYPES or kind == "text/babel" or not self._node:
                continue
            error = await _node_check(body, module=kind == "module", node=self._node)
            if error:
                findings.append(Finding(
                    "syntax_error", f"{path}: the inline script starting on line {line} does not parse:\n{error}",
                    source=path,
                ))
        return findings


# ── document packages ─────────────────────────────────────────────────

# The library that opens each kind of package, and what to call the result.
_PACKAGE_LOADERS = {
    ".docx": ("docx", "Document", "a Word document"),
    ".xlsx": ("openpyxl", "load_workbook", "an Excel workbook"),
    ".pptx": ("pptx", "Presentation", "a PowerPoint presentation"),
}


def _load_with_library(package: str, data: bytes) -> Finding | None:
    """A finding when the package's own library refuses it; None when it loads or the library is absent.

    The libraries are feature-detected: cowork-server installs python-docx and
    openpyxl, anton itself does not need them, and an absent one only means
    this part of the check is skipped.
    """
    import importlib
    import os

    loader = _PACKAGE_LOADERS.get(os.path.splitext(package)[1].lower())
    if loader is None:
        return None
    module_name, function, what = loader
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    try:
        loaded = getattr(module, function)(io.BytesIO(data))
        close = getattr(loaded, "close", None)
        if callable(close) and module_name == "openpyxl":
            close()
    except Exception as exc:  # noqa: BLE001 — any refusal is the finding
        return Finding("broken_document", f"{package} no longer opens as {what}: {type(exc).__name__}: {exc}",
                       source=package)
    return None


def package_findings(package: str, data: bytes, parts: Sequence[str]) -> list[Finding]:
    """What is wrong with the document package DATA after PARTS of it were edited; [] when it opens."""
    import zipfile
    from xml.etree import ElementTree

    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        return [Finding("broken_document", f"{package} is no longer a valid zip package: {exc}", source=package)]
    findings: list[Finding] = []
    with zf:
        try:
            bad = zf.testzip()
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError, ValueError) as exc:
            bad = str(exc)
        if bad is not None:
            findings.append(Finding("broken_document", f"{package} has a damaged member: {bad}", source=package))
        names = {info.filename.lower(): info for info in zf.infolist()}
        if "[content_types].xml" not in names:
            findings.append(Finding("broken_document", f"{package} has lost [Content_Types].xml", source=package))
        for part in dict.fromkeys(parts):
            info = names.get(part.lower())
            if info is None:
                findings.append(Finding("broken_document", f"{package}/{part} is missing from the package",
                                        source=f"{package}/{part}"))
                continue
            try:
                ElementTree.fromstring(zf.read(info))
            except ElementTree.ParseError as exc:
                findings.append(Finding("invalid_xml", f"{package}/{part} is not well-formed XML: {exc}",
                                        source=f"{package}/{part}"))
            except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, ValueError) as exc:
                findings.append(Finding("broken_document", f"{package}/{part} cannot be unpacked: {exc}",
                                        source=f"{package}/{part}"))
    if findings:
        # A package that is not sound XML would only add the library's
        # version of the same complaint.
        return findings
    refused = _load_with_library(package, data)
    return [refused] if refused is not None else []


class PackageChecker:
    """Do the Word, Excel and PowerPoint documents an edit touched still open?

    Runs first in the chain. Its verdict on an edit that touched only document
    parts is final: ``passed`` ends the check, as there is no page for a
    browser to load. When the edit also changed other files, a sound package
    is ``unverified`` with no note, so the rest of the chain goes on to check
    those; an edit that touched no document is not this checker's business and
    is answered the same way.
    """

    channel = "package"

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:

        started = time.monotonic()
        packages: dict[str, list[str]] = {}
        others = False
        for path in changed:
            package = ws.package_of(path)
            if package is None:
                others = True
            else:
                packages.setdefault(package, []).append(path[len(package) + 1:])
        if not packages:
            return CheckResult("unverified", self.channel, ms=_ms(started))
        findings: list[Finding] = []
        for package, parts in packages.items():
            try:
                data = ws.read_package(package)
            except WorkspaceError as exc:
                findings.append(Finding("broken_document", str(exc), source=package))
                continue
            if data is None:
                findings.append(Finding("broken_document", f"{package} is gone", source=package))
                continue
            findings += await asyncio.to_thread(package_findings, package, data, parts)
        if findings:
            return CheckResult("failed", self.channel, findings, ms=_ms(started))
        if others:
            return CheckResult("unverified", self.channel, ms=_ms(started))
        return CheckResult("passed", self.channel, ms=_ms(started),
                           note="the edited document opens: valid package, well-formed parts")


# ── running backend ───────────────────────────────────────────────────


class BackendChecker:
    """Restarts an app that does not run its edited backend code. Fails when it doesn't start."""

    channel = "backend"

    def __init__(self, backend: "AppBackend") -> None:
        self._backend = backend

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        error = await self._backend.sync()
        if error is None:
            return CheckResult("unverified", self.channel, ms=_ms(started))
        return CheckResult("failed", self.channel, [Finding("backend_not_started", error)], ms=_ms(started))


# ── render check (service) ────────────────────────────────────────────


def _from_render_outcome(outcome, *, channel: str, started: float) -> CheckResult:
    """A render_check outcome as a CheckResult, with what the comparison says in `note`."""
    from anton.core.artifacts import render_check

    status: CheckStatus = outcome.status
    findings = [Finding(kind=f.kind, message=f.detail, viewport=f.viewport) for f in outcome.findings]
    notes: list[str] = []
    if status == "unverified":
        notes.append(f"not verified in a browser: {outcome.unverified_reason}")
    else:
        coverage = getattr(outcome, "coverage", None)
        if coverage is not None:
            notes.append(f"checked: {coverage.checked}")
            if coverage.unchecked:
                notes.append("tabs and toggles not pressed: " + "; ".join(coverage.unchecked))
        comparison = render_check.comparison_notes(outcome.comparison)
        if comparison.broke:
            notes.append(f"these views drew before this edit and fail now: {render_check.joined(comparison.broke)}")
        if comparison.blank:
            notes.append(f"these views showed a graphic before this edit and show none now: "
                         f"{render_check.joined(comparison.blank)}")
        if comparison.removed:
            notes.append(f"this edit removed these views: {render_check.joined(comparison.removed)}; put them back "
                         "unless the user asked for that")
    shot = outcome.screenshot
    return CheckResult(
        status=status, channel=channel, findings=findings,
        screenshot_b64=shot.data if shot is not None else None,
        screenshot_media_type=shot.media_type if shot is not None else "image/png",
        ms=_ms(started), note="\n".join(notes), comparison=outcome.comparison,
    )


class RenderCheckChecker:
    """The render-check service loads the entry page as the app preview does.

    ``previous_html`` is the page as it was before this edit (or this turn),
    so the service can say which views the edit broke, blanked or removed.
    """

    channel = "render"

    def __init__(
        self, *, previous_html: str | None = None, screenshot: bool = True, cell_sandbox=None,
        timeout_s: float | None = None, hosts: tuple[str, ...] = DEFAULT.static.hosts,
        page_checker: PageChecker | None = None, sandboxed: bool | None = None,
    ) -> None:
        self.page_checker = page_checker or RenderServiceChecker()
        self.hosts = hosts
        # Whether agent code runs under a cell sandbox. `cell_sandbox` may hold
        # the desktop's read policy instead, so a caller that knows says so.
        self.sandboxed = cell_sandbox is not None if sandboxed is None else sandboxed
        self.previous_html = previous_html
        self.screenshot = screenshot
        self.cell_sandbox = cell_sandbox
        self.timeout_s = timeout_s

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        from anton.core.artifacts import render_check

        started = time.monotonic()
        if not self.page_checker.can_load(sandboxed=self.sandboxed):
            return CheckResult("unverified", self.channel, note="no render-check service configured")
        page = _entry_page(ws, changed)
        if page is None:
            return CheckResult("unverified", self.channel, note="the artifact has no page to load")
        outcome = await asyncio.to_thread(
            self.page_checker.check, PageCheckRequest(
                path=Path(ws.folder) / page, read_policy=self.cell_sandbox,
                previous_html=self.previous_html, screenshot=self.screenshot,
                timeout=self.timeout_s or render_check.TIMEOUT_SECONDS, hosts=self.hosts,
            ),
        )
        return _from_render_outcome(outcome, channel=self.channel, started=started)


class RenderUrlChecker:
    """The render-check service loads a running app from its address (``POST /v1/check-url``).

    ``address`` is awaited at check time: a live app must be relaunched with
    the edited files before it is loaded, and the host knows how. None means
    no running app, so the page is unverified.
    """

    channel = "render-url"

    def __init__(
        self, address: Callable[[], Awaitable[str | None]], *, screenshot: bool = True, timeout_s: float = 35.0,
        page_checker: PageChecker | None = None,
    ) -> None:
        self.page_checker = page_checker or RenderServiceChecker()
        self.address = address
        self.screenshot = screenshot
        self.timeout_s = timeout_s

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        if not self.page_checker.can_load(sandboxed=False):
            return CheckResult("unverified", self.channel, note="no render-check service configured")
        try:
            url = await self.address()
        except Exception as exc:  # noqa: BLE001 — a relaunch failure is the page's verdict, not a crash
            _log.warning("could not get the live app's address for a check", exc_info=True)
            return CheckResult("unverified", self.channel, note=f"the live app could not be reached ({exc})",
                               ms=_ms(started))
        if not url:
            return CheckResult("unverified", self.channel, note="the live app is not running", ms=_ms(started))
        outcome = await asyncio.to_thread(
            self.page_checker.check, PageCheckRequest(url=url, screenshot=self.screenshot, timeout=self.timeout_s),
        )
        return _from_render_outcome(outcome, channel=self.channel, started=started)


# ── the desktop's browser ─────────────────────────────────────────────


class ElectronChecker:
    """Cowork desktop's Electron loads the page (``html_lint``)."""

    channel = "electron"

    def __init__(
        self, *, read_policy: ReadPolicy | None, url: Callable[[], Awaitable[str | None]] | None = None,
        hosts: tuple[str, ...] = DEFAULT.static.hosts, page_checker: PageChecker | None = None,
    ) -> None:
        self.page_checker = page_checker or LocalBrowserChecker()
        self.read_policy = read_policy
        self.url = url
        self.hosts = hosts

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        if not self.page_checker.can_load(sandboxed=False):
            return CheckResult("unverified", self.channel, note="no browser on this deployment")
        if self.url is not None:
            address = await self.url()
            if not address:
                return CheckResult("unverified", self.channel, note="the app is not running", ms=_ms(started))
            found = await asyncio.to_thread(
                self.page_checker.check, PageCheckRequest(url=address, read_policy=self.read_policy),
            )
        else:
            page = _entry_page(ws, changed)
            if page is None:
                return CheckResult("unverified", self.channel, note="the artifact has no page to load")
            found = await asyncio.to_thread(
                self.page_checker.check,
                PageCheckRequest(path=Path(ws.folder) / page, read_policy=self.read_policy, hosts=self.hosts),
            )
        if found is None:
            return CheckResult("unverified", self.channel, note="the local browser check gave no answer",
                               ms=_ms(started))
        findings = [Finding(kind=f.kind, message=f.detail) for f in found]
        return CheckResult("failed" if findings else "passed", self.channel, findings, ms=_ms(started))


# ── the user's preview ────────────────────────────────────────────────

PreviewCheckFn = Callable[[str, float], Awaitable["dict | None"]]


STAGED_PREVIEW_NOTE = "new artifact, visible after the turn"


class PreviewChecker:
    """Asks the host to reload the user's open preview and report its errors.

    ``preview_checker(slug, timeout_s)`` returns ``{"status": "passed" |
    "failed" | "unavailable", "errors": [{type, message, file, line, url}],
    "ms": int}`` or None. None or "unavailable" (nobody has the preview open,
    the turn ended, it timed out) is unverified.
    """

    channel = "preview"

    def __init__(
        self, preview_checker: PreviewCheckFn, *, slug: str, timeout_s: float = 20.0, staged: bool = False,
    ) -> None:
        self._ask = preview_checker
        self.slug = slug
        self.timeout_s = timeout_s
        # A new artifact waits in the conversation's staging folder until the
        # turn ends; the host cannot show it in a preview before then.
        self.staged = staged

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        if self.staged:
            return CheckResult("unverified", self.channel, note=STAGED_PREVIEW_NOTE, ms=_ms(started))
        try:
            answer = await asyncio.wait_for(self._ask(self.slug, self.timeout_s), self.timeout_s + 5)
        except TimeoutError:
            answer = None
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a host bridge failure is "nobody answered"
            _log.warning("the preview check bridge failed", exc_info=True)
            answer = None
        if not isinstance(answer, dict) or answer.get("status") not in ("passed", "failed"):
            return CheckResult("unverified", self.channel, note="no open preview answered the check", ms=_ms(started))
        findings = []
        for error in answer.get("errors") or []:
            if not isinstance(error, dict):
                continue
            where = error.get("file") or error.get("url") or ""
            if where and error.get("line"):
                where = f"{where}:{error['line']}"
            findings.append(Finding(
                kind=str(error.get("type") or "error"), message=str(error.get("message") or "")[:2000],
                source=where or None,
            ))
        status: CheckStatus = "failed" if answer["status"] == "failed" or findings else "passed"
        return CheckResult(status, self.channel, findings, ms=int(answer.get("ms") or _ms(started)))


# ── composition ───────────────────────────────────────────────────────


class ChainChecker:
    """Static first, then each browser channel in turn until one gives a verdict.

    The package check, when present, leads: it fails or passes only an edit to
    a document and is otherwise silent (unverified, no note). A static failure ends the check (no browser needed to say a script does not
    parse). A browser channel that comes back unverified hands over to the next
    one; when none can vouch for the page the result is unverified, with every
    reason in its note. A backend that started hands over silently.
    """

    def __init__(self, checkers: Sequence[Checker]) -> None:
        self.checkers = list(checkers)

    @property
    def channel(self) -> str:
        return "+".join(getattr(c, "channel", "?") for c in self.checkers)

    async def check(self, ws: "ArtifactWorkspace", changed: list[str]) -> CheckResult:
        started = time.monotonic()
        notes: list[str] = []
        last: CheckResult | None = None
        static_passed = False
        for checker in self.checkers:
            result = await checker.check(ws, changed)
            if result.status == "failed":
                return result
            if result.channel == "backend":
                continue  # it started, which says nothing about the page
            last = result
            if result.channel == "static":
                static_passed = result.status == "passed"
                continue
            if result.status == "passed":
                return result
            if result.note:
                notes.append(f"{result.channel}: {result.note}")
        if last is None:
            return CheckResult("unverified", "none", note="no checker configured")
        if last.channel == "static":
            # Only static checks ran: they never vouch for how a page renders.
            return CheckResult("unverified", "static", note="not loaded in a browser: no browser check is "
                               "available here" + ("; the static checks passed" if static_passed else ""),
                               ms=_ms(started))
        return CheckResult("unverified", last.channel, note="\n".join(notes) or last.note, ms=_ms(started),
                           findings=last.findings)


def select_checker(
    kind: str,
    *,
    slug: str = "",
    cell_sandbox=None,
    previous_html: str | None = None,
    screenshot: bool = True,
    preview_checker: PreviewCheckFn | None = None,
    read_policy=None,
    live_app_address: Callable[[], Awaitable[str | None]] | None = None,
    preview_staged: bool = False,
    backend: "AppBackend | None" = None,
    preview_policy: PreviewPolicy = DEFAULT,
    page_checker: PageChecker | None = None,
) -> ChainChecker:
    """The checks this environment can run for an artifact of ``kind``.

    * the document package check first (it answers only for edited documents);
    * static checks always;
    * a running ``backend`` is restarted when its code changed;
    * a static page: the render-check service when configured, else the
      desktop's Electron when present and agent code is not sandboxed;
    * a fullstack app: the service's URL mode when it is configured and a
      live-app address is known, else Electron against the running app;
    * then the user's preview, when the host can ask it.

    ``read_policy`` limits the page the render check reads in this process:
    the Landlock ``cell_sandbox`` when there is one, else the desktop's
    Seatbelt sandbox, which also limits files served to the local browser. ``cell_sandbox`` alone decides which checks run.
    ``page_checker`` loads the page in a browser; None uses the environment's.
    """
    page_checker = page_checker or environment_checker()
    local_browser = not page_checker.renders_preview and page_checker.can_load(sandboxed=cell_sandbox is not None)
    chain: list[Checker] = [PackageChecker(), StaticChecker(cell_sandbox=cell_sandbox, read_policy=read_policy, preview_policy=preview_policy)]
    if backend is not None:
        chain.append(BackendChecker(backend))
    service = page_checker.renders_preview
    if kind in FULLSTACK_KINDS:
        if service and live_app_address is not None:
            chain.append(RenderUrlChecker(live_app_address, screenshot=screenshot, page_checker=page_checker))
        elif live_app_address is not None and local_browser:
            chain.append(ElectronChecker(read_policy=read_policy, url=live_app_address, page_checker=page_checker))
    elif kind == "html-app":
        if service:
            chain.append(RenderCheckChecker(previous_html=previous_html, screenshot=screenshot,
                                            cell_sandbox=read_policy if read_policy is not None else cell_sandbox,
                                            hosts=preview_policy.static.hosts, page_checker=page_checker,
                                            sandboxed=cell_sandbox is not None))
        elif local_browser:
            chain.append(ElectronChecker(read_policy=read_policy, hosts=preview_policy.static.hosts,
                                         page_checker=page_checker))
    if preview_checker is not None and slug:
        chain.append(PreviewChecker(preview_checker, slug=slug, staged=preview_staged))
    return ChainChecker(chain)
