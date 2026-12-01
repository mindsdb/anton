"""Coverage for the html structural lint."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from anton.core.artifacts.html_lint import _findings_from_result, lint_html, lint_url

requires_browser = pytest.mark.skipif(
    not os.environ.get("ANTON_HTML_LINT_BROWSER"),
    reason="ANTON_HTML_LINT_BROWSER not set to a real browser binary",
)

_BROKEN_HTML = """<!DOCTYPE html>
<html>
<head><script src="missing.js"></script></head>
<body>
<script>
console.error("intentional error for test");
undefinedFunctionCallXYZ();
</script>
</body>
</html>
"""

_CLEAN_HTML = """<!DOCTYPE html>
<html><body><h1>All good</h1><script>console.log("all good");</script></body></html>
"""

_EMPTY_BODY_HTML = """<!DOCTYPE html>
<html><body><script>a = 1 / 0;</script></body></html>
"""


@pytest.fixture
def broken_page(tmp_path: Path) -> Path:
    path = tmp_path / "broken.html"
    path.write_text(_BROKEN_HTML)
    return path


@pytest.fixture
def clean_page(tmp_path: Path) -> Path:
    path = tmp_path / "clean.html"
    path.write_text(_CLEAN_HTML)
    return path


@pytest.fixture
def empty_body_page(tmp_path: Path) -> Path:
    """No console error, no failed request — division by zero doesn't throw
    in JS — but nothing visible ever gets rendered either (a real case found
    manually: an agent-generated page with only a script, no markup)."""
    path = tmp_path / "empty_body.html"
    path.write_text(_EMPTY_BODY_HTML)
    return path


def test_no_browser_configured_yields_none(monkeypatch, broken_page: Path):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    assert lint_html(broken_page, cell_sandbox=None) is None


def test_browser_path_that_does_not_exist_yields_none(monkeypatch, broken_page: Path):
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "/no/such/binary-xyz")
    assert lint_html(broken_page, cell_sandbox=None) is None


def test_seatbelt_lint_serves_authorized_page_and_assets_over_http(tmp_path, monkeypatch):
    import subprocess
    from urllib.parse import urljoin
    from urllib.error import HTTPError, URLError
    from urllib.request import urlopen

    from anton.core.artifacts import html_lint
    from anton.core.backends.seatbelt import SeatbeltSandbox

    folder = tmp_path / "project"
    folder.mkdir()
    page = folder / "index.html"
    page.write_text('<html><script src="app.js"></script></html>')
    (folder / "app.js").write_text("console.log('ready')")
    policy = SeatbeltSandbox(project_dir=folder, private_dir=tmp_path / "private", denied_roots=(tmp_path / "denied",))

    visited = []

    def inspect(cmd, *, env, **kwargs):
        target = env["ANTON_HTML_LINT_TARGET"]
        visited.append(target)
        assert target.startswith("http://127.0.0.1:")
        assert env["ANTON_HTML_LINT_HTTP_ONLY"] == "1"
        assert "COWORK_AUTH_TOKEN" not in env
        with urlopen(target, timeout=2) as response:
            assert response.read() == page.read_bytes()
        with urlopen(urljoin(target, "app.js"), timeout=2) as response:
            assert response.read() == b"console.log('ready')"
        for outside in ("/index.html", "missing.js", "%2e%2e/outside.txt", "project/index.html"):
            with pytest.raises(HTTPError) as error:
                urlopen(urljoin(target, outside), timeout=2)
            assert error.value.code == 404, outside
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT_JSON_START\n{}\nRESULT_JSON_END\n")

    (tmp_path / "outside.txt").write_text("secret")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", "test-value")
    monkeypatch.setattr(html_lint, "discover_browser", lambda: "/test/electron")
    monkeypatch.setattr(html_lint.subprocess, "run", inspect)
    assert lint_html(page, cell_sandbox=policy) == []
    with pytest.raises(URLError):
        urlopen(visited[0], timeout=2)


@requires_browser
def test_flags_console_error_and_missing_local_asset(broken_page: Path):
    findings = lint_html(broken_page, cell_sandbox=None)
    kinds = {f.kind for f in findings}
    assert "console_error" in kinds
    assert "failed_request" in kinds
    messages = " ".join(f.message() for f in findings)
    assert "intentional error for test" in messages
    assert "missing.js" in messages


@requires_browser
def test_clean_page_has_no_findings(clean_page: Path):
    assert lint_html(clean_page, cell_sandbox=None) == []


@requires_browser
def test_flags_empty_body_with_no_other_signal(empty_body_page: Path):
    """Division by zero is not a JS error, and there's no missing asset —
    console_error/failed_request stay silent. empty_page is the only thing
    that can catch this shape of bug."""
    findings = lint_html(empty_body_page, cell_sandbox=None)
    kinds = {f.kind for f in findings}
    assert kinds == {"empty_page"}


@requires_browser
def test_message_format(broken_page: Path):
    findings = lint_html(broken_page, cell_sandbox=None)
    failed = next(f for f in findings if f.kind == "failed_request")
    assert failed.message().startswith("failed_request:")


# ── lint_url: the same runner over http (S-02) ──────────────────────────────

def test_lint_url_refuses_anything_that_is_not_an_http_url(tmp_path: Path, monkeypatch):
    """A file path belongs to lint_html; `None` means "not checked", never
    "clean", so a wrong argument cannot pass a page."""
    monkeypatch.setenv("ANTON_HTML_LINT_BROWSER", "/bin/true")
    assert lint_url(str(tmp_path / "index.html"), cell_sandbox=None) is None
    assert lint_url("file:///tmp/index.html", cell_sandbox=None) is None
    assert lint_url("", cell_sandbox=None) is None
    assert lint_url(None, cell_sandbox=None) is None  # type: ignore[arg-type]


def test_lint_url_without_a_browser_yields_none(monkeypatch):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    assert lint_url("http://127.0.0.1:1/", cell_sandbox=None) is None


def test_lint_url_hands_the_runner_the_url_as_target(monkeypatch):
    import subprocess

    from anton.core.artifacts import html_lint

    seen: dict = {}

    def fake_run(cmd, env, **kw):
        seen["target"] = env["ANTON_HTML_LINT_TARGET"]
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT_JSON_START\n{}\nRESULT_JSON_END\n", stderr="")
    monkeypatch.setattr(html_lint, "discover_browser", lambda: "/usr/bin/electron")
    monkeypatch.setattr(html_lint.subprocess, "run", fake_run)
    assert lint_url("http://127.0.0.1:5000", cell_sandbox=None) == []
    assert seen["target"] == "http://127.0.0.1:5000"


@pytest.fixture
def served_broken_page(tmp_path: Path):
    """The broken page over http, on a loopback port: the runner treats the
    origin as the page's own scope, and a 404 for `missing.js` is a failed
    request the way ERR_FILE_NOT_FOUND is under file://."""
    import functools
    import http.server
    import threading

    (tmp_path / "index.html").write_text(_BROKEN_HTML)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args, **kwargs):
            pass

    handler = functools.partial(Quiet, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/index.html"
    finally:
        server.shutdown()


@requires_browser
def test_lint_url_flags_console_error_and_http_404(served_broken_page: str):
    findings = lint_url(served_broken_page, cell_sandbox=None)
    assert findings is not None
    kinds = {f.kind for f in findings}
    assert "console_error" in kinds
    assert "failed_request" in kinds
    messages = " ".join(f.message() for f in findings)
    assert "intentional error for test" in messages
    assert "missing.js" in messages and "HTTP 404" in messages


def test_browser_findings_redact_tokens_in_messages_and_urls():
    """Console messages and failed request URLs reach the regeneration prompt,
    so a token in either is redacted and the rest stays readable."""
    token = "FAKE0tok3nZr1xK2mN4pL7vT9wY3sB6dF"
    findings = _findings_from_result({
        "consoleErrors": [{"message": f"auth failed: Bearer {token}", "line": 3}],
        "failedRequests": [
            {"url": f"https://api.example.com/v1/items?access_token={token}", "error": "net::ERR_FAILED"},
        ],
    })

    details = [f.detail for f in findings]
    assert details[0].startswith("auth failed: Bearer ") and details[0].endswith("(line 3)")
    assert "https://api.example.com/v1/items?access_token=" in details[1]
    assert not any(token in d for d in details)


def test_seatbelt_lint_serves_a_nested_pages_parent_assets_and_scopes_failures_to_its_folder(tmp_path, monkeypatch):
    import subprocess
    from urllib.parse import urljoin
    from urllib.request import urlopen

    from anton.core.artifacts import html_lint
    from anton.core.backends.seatbelt import SeatbeltSandbox

    project = tmp_path / "project"
    (project / "docs").mkdir(parents=True)
    page = project / "docs" / "guide.html"
    page.write_text('<html><link rel="stylesheet" href="../style.css"></html>')
    (project / "style.css").write_text("body{}")
    policy = SeatbeltSandbox(project_dir=project, private_dir=tmp_path / "private", denied_roots=(tmp_path / "denied",))

    def inspect(cmd, *, env, **kwargs):
        target = env["ANTON_HTML_LINT_TARGET"]
        assert target.endswith("/docs/guide.html")
        assert env["ANTON_HTML_LINT_SCOPE"] == target.rsplit("/", 1)[0] + "/"
        with urlopen(urljoin(target, "../style.css"), timeout=2) as response:
            assert response.read() == b"body{}"
        return subprocess.CompletedProcess(cmd, 0, stdout="RESULT_JSON_START\n{}\nRESULT_JSON_END\n")

    monkeypatch.setattr(html_lint, "discover_browser", lambda: "/test/electron")
    monkeypatch.setattr(html_lint.subprocess, "run", inspect)
    assert html_lint.lint_html(page, cell_sandbox=policy) == []
