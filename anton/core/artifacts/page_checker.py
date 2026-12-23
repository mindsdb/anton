"""Who loads a page in a browser, for every page check anton makes.

anton decides when a page is checked, what counts as a problem and what to do
about it. Loading the page is the host's part: `ChatSessionConfig.page_checker`
takes a `PageChecker`, and without one `environment_checker` picks from the
environment, the render-check service first, else the local browser.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts import html_lint, render_check
from anton.core.artifacts.preview_policy import DEFAULT

if TYPE_CHECKING:
    from anton.core.artifacts.html_lint import HtmlFinding
    from anton.core.artifacts.render_check import RenderCheckOutcome
    from anton.core.backends.sandbox import ReadPolicy

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageCheckRequest:
    """One page to load: a file (`path`) or a running app's address (`url`), never both."""

    path: Path | None = None
    url: str | None = None
    # Which files the checker may read for the page.
    read_policy: ReadPolicy | None = None
    # The external hosts a static page may reach.
    hosts: tuple[str, ...] = DEFAULT.static.hosts
    # The rest is for a checker with `renders_preview`; a plain browser ignores it.
    previous_html: str | None = None
    screenshot: bool = True
    timeout: float = render_check.TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if (self.path is None) == (self.url is None):
            raise ValueError("a page check needs either a path or a url")


class PageChecker(ABC):
    """Loads pages in a browser. `sandboxed` says whether agent code runs under a cell sandbox."""

    # True: `load` loads the page as the app preview does, compares it with
    # `previous_html` and answers a `RenderCheckOutcome`. False: it answers the
    # findings of a plain load, or None when it could not check the page.
    renders_preview: bool

    @abstractmethod
    def exists(self, *, sandboxed: bool) -> bool:
        """Whether this deployment has a browser check at all, working or not."""

    @abstractmethod
    def can_load(self, *, sandboxed: bool) -> bool:
        """Whether a check started now would try to load the page."""

    @abstractmethod
    def load(self, request: PageCheckRequest) -> RenderCheckOutcome | list[HtmlFinding] | None:
        """Load the page. Blocks for seconds. anton calls `check`, never this.

        Agent code wrote the file at `request.path`, so a checker with
        `renders_preview` reads it with `render_check.prepared_page`, never
        directly. A browser that runs beside agent code must refuse a request
        whose `read_policy` is a `CellSandbox`."""

    @abstractmethod
    def skip_reason(self, *, sandboxed: bool) -> str:
        """Why `check` had no answer, for the trace and the result's `checks_skipped`."""

    def check(self, request: PageCheckRequest) -> RenderCheckOutcome | list[HtmlFinding] | None:
        """`load`, never raising: a checker that fails or answers the wrong shape checked nothing."""
        try:
            outcome = self.load(request)
        except Exception as exc:  # noqa: BLE001 - a host's failure must not end the turn
            _log.warning("the page checker failed", exc_info=True)
            outcome, reason = None, f"the page checker failed ({type(exc).__name__})"
        else:
            reason = "the page checker gave no answer"
        if self.renders_preview:
            known = isinstance(outcome, (render_check.RenderCheckResult, render_check.RenderCheckUnavailable))
            return outcome if known else render_check.RenderCheckUnavailable(reason=reason)
        findings = isinstance(outcome, list) and all(isinstance(f, html_lint.HtmlFinding) for f in outcome)
        return outcome if findings else None


class RenderServiceChecker(PageChecker):
    """The render-check service at `ANTON_RENDER_CHECK_URL`, sandbox or not:
    only the page's text leaves this process."""

    renders_preview = True

    def exists(self, *, sandboxed: bool) -> bool:
        return render_check.configured_url() is not None

    def can_load(self, *, sandboxed: bool) -> bool:
        return render_check.configured_url() is not None

    def load(self, request: PageCheckRequest) -> RenderCheckOutcome:
        if request.url is not None:
            return render_check.check_url(request.url, screenshot=request.screenshot, timeout=request.timeout)
        return render_check.check_file(
            request.path, cell_sandbox=request.read_policy, previous_html=request.previous_html,
            screenshot=request.screenshot, timeout=request.timeout,
        )

    def skip_reason(self, *, sandboxed: bool) -> str:
        return "the render-check service gave no answer"


class LocalBrowserChecker(PageChecker):
    """The browser at `ANTON_HTML_LINT_BROWSER`, which runs only where agent code runs unlocked."""

    renders_preview = False

    def exists(self, *, sandboxed: bool) -> bool:
        # A configured browser that is missing still counts: its failure is
        # news, while a deployment with none (the cloud pod) has nothing to say.
        return not sandboxed and bool(os.environ.get(html_lint.BROWSER_ENV_VAR))

    def can_load(self, *, sandboxed: bool) -> bool:
        return not sandboxed and html_lint.discover_browser() is not None

    def load(self, request: PageCheckRequest) -> list[HtmlFinding] | None:
        if request.url is not None:
            return html_lint.lint_url(request.url, cell_sandbox=request.read_policy)
        return html_lint.lint_html(request.path, cell_sandbox=request.read_policy, hosts=request.hosts)

    def skip_reason(self, *, sandboxed: bool) -> str:
        """An unset variable, a wrong path and a failed run need different
        fixes, so each is named. Read after the check, from the environment."""
        if sandboxed:
            return "skipped: agent code runs in a sandbox on this deployment, which starts no browser"
        configured = os.environ.get(html_lint.BROWSER_ENV_VAR)
        if not configured:
            return f"no headless browser configured ({html_lint.BROWSER_ENV_VAR} unset)"
        if html_lint.discover_browser() is None:
            return (
                f"{html_lint.BROWSER_ENV_VAR} names no executable "
                f"(not a file, not on PATH): {configured!r}"
            )
        return (
            "browser configured but the check produced no result "
            f"(runner timeout of {html_lint.TIMEOUT_SECONDS}s, crash or malformed output)"
        )


def environment_checker() -> PageChecker:
    """The checker this process's environment names, read at each call."""
    return RenderServiceChecker() if render_check.configured_url() is not None else LocalBrowserChecker()


def page_checker_of(session: object) -> PageChecker:
    """The checker the session's host supplied, or the environment's."""
    checker = getattr(session, "page_checker", None)
    return checker if isinstance(checker, PageChecker) else environment_checker()


def app_checker(checker: PageChecker) -> PageChecker:
    """The checker for the generator's check of a running app, which reads only a
    plain browser's findings. Where the session's checker renders the preview, the
    local browser does it, as it did before checkers were replaceable."""
    return LocalBrowserChecker() if checker.renders_preview else checker
