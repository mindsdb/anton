"""Headless-browser lint for `.html` artifacts.

Catches a page that throws on load, references a missing local script, or
draws text over other text — things nothing else in the pipeline checks. Reuses cowork's own
bundled Electron/Chromium via `ANTON_HTML_LINT_BROWSER` (set by cowork's
Electron main process to `process.execPath`) instead of a new dependency.
Desktop only; silently no-ops wherever the env var isn't set (cloud has no
browser to find).

Page load + network policy live in `_html_lint_runner.js` (checked in, not
agent-authored) — see that file for details.
"""

from __future__ import annotations

import http.server
import json
import logging
import mimetypes
import os
import secrets
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from anton.core.artifacts import render_check
from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.artifacts.preview_policy import DEFAULT
from anton.core.backends.sandbox import ReadPolicy, agent_env
from anton.core.backends.seatbelt import SeatbeltSandbox
from anton.utils.datasources import scrub_output
from anton.utils.nofollow import open_read_nofollow

_log = logging.getLogger(__name__)

_RUNNER_SCRIPT = Path(__file__).with_name("_html_lint_runner.js")
# Public: callers that treat `None` from `lint_html` as "could not check"
# read these to say WHY in their own diagnostics (generate_artifact's
# `verify_frontend` traces the reason a browser check was skipped).
BROWSER_ENV_VAR = "ANTON_HTML_LINT_BROWSER"
TIMEOUT_SECONDS = 8
_RESULT_START = "RESULT_JSON_START"
_RESULT_END = "RESULT_JSON_END"


@dataclass(frozen=True)
class HtmlFinding:
    """A console error, failed local-asset request, crash, empty-body render, or text drawn over text."""

    kind: str  # "console_error" | "failed_request" | "blocked_request" | "crashed" | "empty_page" | "overlap"
    detail: str

    def message(self) -> str:
        return f"{self.kind}: {self.detail}"


def lint_html(
    path: Path, *, cell_sandbox: ReadPolicy | None, hosts: tuple[str, ...] = DEFAULT.static.hosts
) -> list[HtmlFinding] | None:
    """Load the page headless and flag console errors + failed local assets.

    Returns `None` when the page could not actually be checked — no browser
    configured, a crash, a timeout, or malformed output — as distinct from
    `[]`, which means it loaded cleanly. Best-effort either way: none of
    this ever raises, so a checker failure can't fail the artifact
    read/cell that triggered it.

    A desktop Seatbelt session serves approved files from a temporary HTTP
    origin. The shared-server policy refuses the local browser. `hosts` are the
    only external hosts the page may reach, as in the app preview.
    """
    try:
        # Absolute on purpose: Electron's `loadFile` resolves a relative path
        # against its own app directory, not the cwd, and reports the page
        # itself as ERR_FILE_NOT_FOUND — which the runner then returns as an
        # empty page plus a failed request for the target.
        if isinstance(cell_sandbox, SeatbeltSandbox):
            with _page_origin(Path(path), cell_sandbox) as (url, scope):
                return _lint_target(url, policy=cell_sandbox, scope=scope, static_hosts=hosts)
        return _lint_target(str(Path(path).resolve()), policy=cell_sandbox, static_hosts=hosts)
    except Exception:
        return None


def lint_url(url: str, *, cell_sandbox: ReadPolicy | None) -> list[HtmlFinding] | None:
    """Load a page served over http(s) — the fullstack frontend from its own
    running backend — and flag the same things `lint_html` does (S-02).

    Same `None` / `[]` contract. Over http the runner also reports a 4xx/5xx
    response for the page's own origin as a failed request, so a missing
    asset in `static/` or a `fetch()` to a route the backend does not serve
    shows up the way a missing local file does under file://. Anything that
    is not an http(s) URL is refused as `None`: a file path belongs to
    `lint_html`, and nothing else is a page. The same host policy
    applies as for `lint_html`.
    """
    if not isinstance(url, str) or not url.lower().startswith(("http://", "https://")):
        return None
    try:
        return _lint_target(url, policy=cell_sandbox)
    except Exception:
        return None


def _listed_entry(base: Path, relative: Path) -> Path | None:
    """Find `relative` under `base`, taking each name from its directory's own listing.

    The returned path is built only from names the filesystem reports, never
    from the request string, so a request can name only a file that already
    exists under the served directory. `None` means no such entry.
    """
    current = base
    for name in relative.parts:
        try:
            entries = os.listdir(current)
        except OSError:
            return None
        listed = next((entry for entry in entries if entry == name), None)
        if listed is None:
            return None
        current = current / listed
    return current


@contextmanager
def _page_origin(page: Path, policy: SeatbeltSandbox):
    """Serve the project to one browser check using policy-checked, no-follow reads.

    The page sits at its own relative path under the prefix, so a `../style.css`
    from a nested page still resolves inside what is served. Yields the page's
    URL and the URL of its directory: the scope the runner counts failures in,
    as the page's own directory was under file://.
    """
    root, folder = artifact_io_paths(page.parent, policy)
    base = policy.project_dir
    page_dir = folder.relative_to(base)
    prefix = "/" + secrets.token_urlsafe(24) + "/"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(404)
                return
            path = unquote(urlsplit(self.path).path)
            relative = Path(path.removeprefix(prefix))
            if not path.startswith(prefix) or relative.is_absolute() or ".." in relative.parts or not relative.parts:
                self.send_error(404)
                return
            target = _listed_entry(base, relative)
            if target is None:
                self.send_error(404)
                return
            try:
                if not policy.allows_read(target):
                    raise PermissionError
                fd = open_read_nofollow(root, target)
            except (OSError, ValueError):
                self.send_error(404)
                return
            with os.fdopen(fd, "rb") as asset:
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(os.fstat(fd).st_size))
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(asset, self.wfile)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}{prefix}"
            scope = origin + (quote(page_dir.as_posix()) + "/" if page_dir.parts else "")
            yield origin + quote((page_dir / page.name).as_posix()), scope
        finally:
            server.shutdown()
            thread.join()


def _lint_target(
    target: str, *, policy: ReadPolicy | None, scope: str | None = None,
    static_hosts: tuple[str, ...] | None = None,
) -> list[HtmlFinding] | None:
    """Run the Electron runner on `target` (an absolute path or a URL).

    `scope` is the URL prefix the runner counts failures under, when it is not
    the target's whole origin. `static_hosts`, set for a static page, keeps it
    to those hosts, also when it is served over HTTP and looks like a running app."""
    if policy is not None and not isinstance(policy, SeatbeltSandbox):
        return None
    browser = discover_browser()
    if browser is None:
        return None

    # The runner goes through both argv and env on purpose:
    # - a bare `electron` binary loads argv[1] as the app to run;
    # - a packaged app ignores argv[1] (it always loads its own app.asar) and
    #   picks the runner up from the env instead, in its lint-mode entry point.
    env = os.environ if policy is None else agent_env(os.environ, host_basics=True)
    env = {
        **env,
        "ANTON_HTML_LINT_HTTP_ONLY": "1" if policy is not None else "0",
        "ANTON_HTML_LINT_TARGET": target,
        **({"ANTON_HTML_LINT_SCOPE": scope} if scope else {}),
        "ANTON_HTML_LINT_STATIC": "1" if static_hosts is not None else "0",
        "ANTON_HTML_LINT_HOSTS": ",".join(static_hosts or ()),
        "ANTON_HTML_LINT_RUNNER": str(_RUNNER_SCRIPT),
    }
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [
                browser,
                str(_RUNNER_SCRIPT),
                "--headless=new",
                "--disable-gpu",
                # Keeps Electron off X11, whose cursor code segfaults on a
                # long HOME; Chromium outside Linux ignores the switch.
                "--ozone-platform=headless",
            ],
            env=env,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
            text=True,
            # A stray non-UTF-8 byte in browser output must not discard a result.
            errors="replace",
        )
    except OSError as exc:
        _warn_no_result("spawn_failed", started, error_class=type(exc).__name__)
        return None
    except subprocess.TimeoutExpired:
        _warn_no_result("timeout", started)
        return None

    result = _extract_result(proc.stdout)
    if result is None:
        _warn_no_result("no_result", started, returncode=proc.returncode)
        return None
    try:
        return _findings_from_result(result)
    except Exception as exc:
        # A result block with the wrong shape (say a string where an entry
        # should be an object): log it instead of returning None silently.
        _warn_no_result("malformed_result", started, error_class=type(exc).__name__)
        return None


def _warn_no_result(
    reason: str,
    started: float,
    *,
    returncode: int | None = None,
    error_class: str | None = None,
) -> None:
    """Say why lint returned no result. Never the browser's output or env:
    stderr can hold user paths and page text, the env holds keys."""
    extra: dict[str, object] = {
        "event": "html_lint_failed",
        "reason": reason,
        "duration_ms": round((time.monotonic() - started) * 1000),
    }
    if error_class is not None:
        extra["error_class"] = error_class
    if returncode is None:
        _log.warning("HTML lint returned no result", extra=extra, stacklevel=2)
        return
    # The only argument is the exit code, so the formatter may keep it.
    extra["_diagnostic_safe_template"] = True
    _log.warning(
        "HTML lint returned no result: browser exit %s",
        _describe_exit(returncode),
        extra=extra,
        stacklevel=2,
    )


def _describe_exit(returncode: int) -> str:
    """The exit code, with the signal name when a negative code names one."""
    if returncode >= 0:
        return str(returncode)
    try:
        return f"{returncode} ({signal.Signals(-returncode).name})"
    except ValueError:
        return str(returncode)


def discover_browser() -> str | None:
    """The browser binary `lint_html` would run, or None when the env var is
    unset or names nothing executable (neither a file nor on PATH)."""
    browser = os.environ.get(BROWSER_ENV_VAR)
    if not browser:
        return None
    if os.path.isfile(browser) and os.access(browser, os.X_OK):
        return browser
    return shutil.which(browser)


def page_check_exists(*, sandboxed: bool) -> bool:
    """Whether this deployment has any browser to check a page with: the
    render-check service, or a configured local browser where agent code runs
    unlocked. A configured browser that fails still counts: that failure is
    news, while a deployment with neither (the cloud pod) has nothing to say.
    So it reads the setting, where `verifiers.browser_can_load` asks whether a
    load will start and needs the browser found."""
    if render_check.configured_url() is not None:
        return True
    return not sandboxed and bool(os.environ.get(BROWSER_ENV_VAR))


def _extract_result(stdout: str) -> dict | None:
    start = stdout.find(_RESULT_START)
    end = stdout.find(_RESULT_END)
    if start == -1 or end == -1 or end <= start:
        return None
    blob = stdout[start + len(_RESULT_START) : end].strip()
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _findings_from_result(result: dict) -> list[HtmlFinding]:
    findings: list[HtmlFinding] = []
    for err in result.get("consoleErrors") or []:
        message = err.get("message", "")
        line = err.get("line")
        detail = f"{message} (line {line})" if line else message
        findings.append(HtmlFinding(kind="console_error", detail=scrub_output(detail)))
    for req in result.get("failedRequests") or []:
        detail = f"{req.get('url', '?')} — {req.get('error', 'unknown error')}"
        findings.append(HtmlFinding(kind="failed_request", detail=scrub_output(detail)))
    for req in result.get("blockedRequests") or []:
        findings.append(HtmlFinding(kind="blocked_request", detail=scrub_output(req.get("url", "?"))))
    if result.get("crashed"):
        findings.append(
            HtmlFinding(kind="crashed", detail="renderer process crashed while loading the page")
        )
    for pair in (result.get("overlaps") or [])[:5]:
        if isinstance(pair, dict):
            detail = f"\"{pair.get('a', '?')}\" and \"{pair.get('b', '?')}\""
            findings.append(HtmlFinding(kind="overlap", detail=scrub_output(detail)))
    if result.get("emptyPage"):
        findings.append(
            HtmlFinding(
                kind="empty_page",
                detail=(
                    "page rendered with no visible text or elements — could be "
                    "intentional (content added later) or a sign the markup/script "
                    "is broken; worth opening to confirm"
                ),
            )
        )
    return findings
