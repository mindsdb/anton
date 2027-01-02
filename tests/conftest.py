from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator

from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.llm.provider import LLMResponse, ProviderConnectionInfo, ToolCall, Usage
from anton.core.session import _SHARED_VERIFIER_LATCHES

# Tests that drive full turns reach the turn-cost analytics sink (ENG-1288):
# _emit_turn_cost falls back to a fresh AntonSettings(), whose default sinks are
# the real collector and the real PostHog project. Kill analytics for the whole
# suite so no test run ever fires a real event. (CI is also dropped by
# send_event's own CI detection; this covers local dev runs.)
#
# Assignment, not setdefault (ENG-2055). setdefault writes only when the key is
# absent, so a developer with ANTON_ANALYTICS_ENABLED exported — which is exactly
# what someone working on an analytics ticket sets — cancelled this line without
# any warning, and the suite shipped real events to production for four months.
# Measured 2026-08-28 with the variable exported, counted at two different
# points, because they do not agree and the difference is the interesting part:
#
#   on the wire (local capture server)   260 requests, 13 event names, 5 families
#                                        tool_completed 149, ds_connect_* 89,
#                                        ask_user_* 16, turn_completed 5,
#                                        scratchpad_package_installed 1
#   at the emitter (send_event calls)    277 invocations, 16 event names
#
# Quote the wire number: 260 is what reached production. Do NOT subtract the two
# — they count different populations, in both directions. Some send_event calls
# never send (they die inside its own try/except), and some wire requests have no
# send_event call in this process at all: test_cloud_turn_process.py does
# `env = os.environ.copy()` and runs the real entrypoint as a child, which
# produced 5 wire events against 0 in-process calls when measured alone. The tell
# is that the wire shows MORE tool_completed than the emitter does (149 vs 148),
# which no amount of swallowed exceptions can explain.
#
# That child is also why this line must be an assignment rather than setdefault
# for a second reason: children inherit os.environ, so the write reaches them.
# Same file, measured before and after this fix: 5 events -> 0.
#
# Two traps live in that gap, and both cost a review round here.
#
# First, enumerating leakers by GREPPING THE EVENT NAME is unsound. For
# scratchpad_package_installed the grep finds only TestPackageInstallTelemetry,
# whose four tests monkeypatch send_event and fire nothing — but a fifth caller,
# test_scratchpad_observer_dispatch.py::TestHandleScratchpadObserverIntegration::
# test_non_exec_actions_do_not_fire_observers, reaches send_package_install_event
# through the dispatch path while containing no occurrence of send_event, patch(,
# monkeypatch, or the event name. It is structurally invisible to that method.
# Instrument the emitter instead.
#
# Second, reaching send_event is NOT sending, and the same event demonstrates
# both halves. Instrumenting send_event itself (not send_package_install_event —
# that is what made an earlier revision name the wrong culprit) shows THREE
# callers reaching it with scratchpad_package_installed, with three outcomes:
#
#   test_analytics.py::test_scratchpad_package_installed_goes_to_posthog_...
#       _PosthogSettings, host ph.example.test — body builds, goes nowhere real
#   test_chat_scratchpad.py::TestScratchpadInstallViaChat::
#       test_install_action_dispatch
#       real AntonSettings — reads the environment and SENDS. This is the 1
#       scratchpad_package_installed on the wire above
#   test_scratchpad_observer_dispatch.py::TestHandleScratchpadObserverIntegration::
#       test_non_exec_actions_do_not_fire_observers
#       MagicMock session, so send_event sails past both guards below (every
#       MagicMock attribute is truthy) and dies in _posthog_body with "Object of
#       type MagicMock is not JSON serializable", swallowed by send_event's own
#       `except Exception: pass`
#
# The MagicMock one is safe BY ACCIDENT — not by either guard in this file — and
# an earlier revision generalised that into "it never leaked". It does leak, from
# the middle caller, which needs no more realistic settings object because it
# already builds a real one.
#
# That middle caller fires only on a COLD workspace, and this is the thing to
# know before re-measuring. The event is gated on
# `install_call_installed_something(result)` (tool_handlers.py:719), and the
# `workspace` fixture is a PERSISTENT directory in the repo —
# `<repo>/.pytest-workspace` (test_chat_scratchpad.py:20), not tmp_path. So the
# first run on a machine really pip-installs cowsay and emits the event; every
# run after that gets "already satisfied", emits nothing, and reports 259/four
# forever. Both counts are correct, for different machine states:
#
#   cold (.pytest-workspace absent)    260 requests, 5 families
#   warm (cowsay already in the venv)  259 requests, 4 families
#
# To reproduce the 260: `rm -rf .pytest-workspace` first, or you will measure
# 259 and conclude this comment is wrong. It is not ordering — ordering within a
# run cannot change it, because the gate is the state of a directory that
# outlives the run.
#
# Both points stand and neither subsumes the other: a name-grep cannot find the
# third caller, and reaching send_event does not mean sending. The accidental
# safety of the third is still worth its own ticket — a caller that stopped
# passing a MagicMock would start sending, with nothing in this file catching it.
#
# ENG-1692's script-traffic guard does not cover this. It lives inside
# _emit_turn_cost alone, so four of those five families have no guard at all, and
# it only takes effect once a developer updates their installed build. This line
# is read from the checkout, so it takes effect on the next test run after a pull
# or rebase — cheaper than a reinstall, but a long-lived branch cut before this
# landed does not get it automatically.
#
# The escape hatch is removed deliberately. Nothing loses coverage: the tests that
# exercise the analytics layer build their own settings objects and never read the
# environment (test_analytics.py::_Settings and ::S, test_tool_completed.py::
# _PosthogSettings, test_tool_outcome_tracking.py's SimpleNamespace), and
# tests/e2e/harness.py sets the variable explicitly per subprocess rather than
# relying on inheritance. Same call cowork-server's own conftest already makes for
# the database: "Force isolation (assignment, not setdefault, never touch a real DB)."
os.environ["ANTON_ANALYTICS_ENABLED"] = "false"
#
# Belt and braces: blank the sinks too, so the suite is fail-safe rather than
# fail-open. The flag above is honoured by exactly one `if` in `send_event`, and
# this whole bug exists because ENG-1288 added an emitter that reached a real
# sink — the next one, or any refactor of that single check, reopens it, and the
# test below would not notice because it asserts on a resolved setting rather
# than on "no bytes left the process". Both of these are documented kill
# switches in analytics.py: blanking `analytics_url` has always stopped every
# event, and an empty `posthog_key` disables the direct PostHog sink. Measured
# with the enabled-check bypassed: flag alone still emitted, flag plus these two
# emitted nothing. Costs no coverage — the full suite passes unchanged.
os.environ["ANTON_ANALYTICS_URL"] = ""
os.environ["ANTON_POSTHOG_KEY"] = ""
#
# The live-app slot settings belong to a host deployment. A shell that exports
# them would turn live apps on for tests that expect them off; the tests that
# need them set them with monkeypatch.
for _name in ("ANTON_LIVE_APP_SLOTS", "ANTON_LIVE_APP_CONNECTIONS_FILE", "ANTON_LIVE_APP_ADDRESS"):
    os.environ.pop(_name, None)

@functools.cache
def _landlock_abi() -> int:
    from anton.core.backends.sandbox import landlock_abi

    return landlock_abi()


def _landlock_required() -> bool:
    """Whether a host without Landlock fails the `landlock` tests instead of skipping them.

    A Linux runner under GitHub Actions has Landlock, so a skip there would
    mean the real-Landlock tests silently stopped running. LANDLOCK_REQUIRED=1
    asks the same of any host.
    """
    if os.environ.get("LANDLOCK_REQUIRED") == "1":
        return True
    return sys.platform.startswith("linux") and os.environ.get("GITHUB_ACTIONS") == "true"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("CI shards")
    group.addoption("--shard-index", type=int, default=None, help="Zero-based CI shard index")
    group.addoption("--shard-count", type=int, default=None, help="Number of isolated CI shards")


def pytest_configure(config) -> None:
    index, count = config.getoption("shard_index"), config.getoption("shard_count")
    if (index is None) != (count is None):
        raise pytest.UsageError("--shard-index and --shard-count must be supplied together")
    if count is not None and (count < 1 or not 0 <= index < count):
        raise pytest.UsageError("Shards require --shard-count > 0 and 0 <= --shard-index < --shard-count")
    config.addinivalue_line(
        "markers",
        "landlock: locks a process with real Landlock; skipped without Landlock, failed instead on Linux "
        "under GitHub Actions or with LANDLOCK_REQUIRED=1",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    index, count = config.getoption("shard_index"), config.getoption("shard_count")
    if count is None:
        return
    selected, deselected = [], []
    for item in items:
        module = item.path.relative_to(config.rootpath).as_posix()
        shard = int(hashlib.sha256(module.encode()).hexdigest(), 16) % count
        (selected if shard == index else deselected).append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def pytest_report_header(config) -> str:
    required = "required" if _landlock_required() else "skipped where missing"
    return f"landlock: ABI {_landlock_abi()} ({required})"


def _landlock_missing(item) -> str | None:
    """Why a `landlock` test can't run here, or None when it can (or isn't one)."""
    if item.get_closest_marker("landlock") is None:
        return None
    from anton.core.backends.sandbox import MIN_LANDLOCK_ABI

    abi = _landlock_abi()
    if abi >= MIN_LANDLOCK_ABI:
        return None
    return f"needs Linux with Landlock ABI >= {MIN_LANDLOCK_ABI}; this host reports {abi}"


def pytest_runtest_setup(item) -> None:
    """Skip a `landlock` test where the kernel has no usable Landlock, unless one is required."""
    reason = _landlock_missing(item)
    if reason is not None and not _landlock_required():
        pytest.skip(reason)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item) -> None:
    """Fail a `landlock` test, without running it, where Landlock is required and missing."""
    reason = _landlock_missing(item)
    if reason is not None:
        pytest.fail(f"{reason}, and this run requires it (Linux under GitHub Actions, or LANDLOCK_REQUIRED=1)",
                    pytrace=False)


#: The developer's real home, captured at import — before `_no_real_home` below
#: redirects both `Path.home()` and `$HOME`. Tests that must prove the suite did
#: not touch the real machine compare against this; after the fixture is armed
#: there is no other way to name it.
REAL_HOME = os.path.expanduser("~")


async def run_turn(session, user_input) -> str:
    """Drive one turn through `turn_stream`, return all streamed text.

    Not equivalent to `turn()` (which returns only the last assistant
    message) except for single-round turns. Call `session.turn(...)`
    directly to test `turn()` itself.
    """
    from anton.core.llm.provider import StreamTextDelta

    parts: list[str] = []
    async for event in session.turn_stream(user_input):
        if isinstance(event, StreamTextDelta):
            parts.append(event.text)
    return "".join(parts)


def write_host_skill(root, label: str, body: str = "HOST SKILL BODY"):
    """Write a small skill `label` under `root`, as a host's own skills folder holds it."""
    folder = root / label
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {label}\ndescription: The host's {label} skill.\nmetadata:\n  provenance: host\n---\n{body}\n",
        encoding="utf-8",
    )
    return folder


def make_mock_llm() -> AsyncMock:
    """Return an AsyncMock LLM client with coding_provider configured for sync use.

    ``AsyncMock`` makes all child attributes ``AsyncMock`` too, which means
    methods we call synchronously on the provider would otherwise return
    coroutines.  This helper fixes that for both providers — ``coding_provider``
    (whose ``export_connection_info()`` is read in ``ChatSession.__init__``) and
    ``planning_provider`` (whose ``native_web_tools()`` is read in the same
    constructor to resolve the per-session web tool routing).
    """
    mock = AsyncMock()
    mock.coding_provider = MagicMock()
    mock.coding_provider.export_connection_info = MagicMock(
        return_value=ProviderConnectionInfo(provider="anthropic", api_key="test")
    )
    mock.coding_model = "claude-sonnet-4-6"
    # The real client defaults the router role to the coding model; mirror it,
    # and give the planning role the same id, so window-derived budgets read a
    # real model id, not a Mock.
    mock.router_model = "claude-sonnet-4-6"
    mock.planning_model = "claude-sonnet-4-6"
    mock.max_tokens = 8192  # LLMClient's own default output ceiling
    mock.planning_provider = MagicMock()
    # Default test posture: no native web tools — fallback tools also off
    # unless a specific test configures otherwise via ChatSessionConfig.
    mock.planning_provider.native_web_tools = MagicMock(return_value=set())
    # Streaming adapter: `turn_stream` calls `plan_stream`, but most session
    # tests configure `mock.plan` (a return_value or side_effect list). This
    # default delegates plan_stream -> plan, wrapping the response in the one
    # StreamComplete the loop needs, so a test's plan mock drives the
    # streaming path unchanged. Tests that exercise streaming specifics set
    # their own `plan_stream` and override this. Reads `mock.plan` at call
    # time, so a test re-assigning `.plan` after construction still routes.
    def _plan_stream_from_plan(**kw):
        async def gen():
            from anton.core.llm.provider import StreamComplete, StreamTextDelta

            resp = await mock.plan(**kw)
            if not isinstance(resp, LLMResponse):
                # Unconfigured `plan` (a bare AsyncMock return): normalise to a
                # clean one-round text turn rather than letting Mock objects
                # flow into the stream events.
                resp = LLMResponse(content="ok", stop_reason="end_turn")
            # Real providers stream the text before the final response event;
            # mirror that so consumers collecting deltas see the reply.
            if resp.content:
                yield StreamTextDelta(text=resp.content)
            yield StreamComplete(response=resp)
        return gen()

    mock.plan_stream = _plan_stream_from_plan
    return mock


def link_worktree(repository, checkout):
    """Make `checkout` a linked worktree of `repository` in the Git files
    anton reads, laid out as `git worktree add` lays them out:
    `<checkout>/.git` names `<repository>/.git/worktrees/<name>`, whose
    `commondir` names the repository's `.git` as `../..`."""
    gitdir = repository / ".git" / "worktrees" / checkout.name
    gitdir.mkdir(parents=True, exist_ok=True)
    (gitdir / "commondir").write_text("../..\n")
    checkout.mkdir(parents=True, exist_ok=True)
    (checkout / ".git").write_text(f"gitdir: {gitdir}\n")
    return checkout


@pytest.fixture()
def make_session():
    """A ChatSession with a mock LLM and no console — the minimum needed to
    exercise session-level wiring without touching a terminal or a provider.
    """

    def _factory(**over):
        from anton.core.session import ChatSession, ChatSessionConfig

        kwargs = dict(llm_client=make_mock_llm())
        kwargs.update(over)
        return ChatSession(ChatSessionConfig(**kwargs))

    return _factory


@pytest.fixture()
def make_llm_response():
    def _factory(
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
        input_tokens: int = 10,
        output_tokens: int = 20,
        stop_reason: str | None = "end_turn",
    ) -> LLMResponse:
        return LLMResponse(
            content=content,
            tool_calls=tool_calls or [],
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
            stop_reason=stop_reason,
        )

    return _factory


@pytest.fixture(autouse=True)
def _no_shared_memory_pins():
    """Memory pins live in the process by conversation id, and tests reuse ids."""
    from anton.core import session

    session._MEMORY_PINS.clear()


@pytest.fixture(autouse=True)
def _no_browser_windows(monkeypatch):
    """No test may pop a real browser window.

    Every /publish, /share and `anton setup` path ends in ``webbrowser.open``,
    and a stubbed prompt is all it takes to reach one: three tests in
    test_openai_setup.py answer ``Confirm.ask`` with a blanket ``False``, which
    the first prompt in ``_setup_minds`` reads as "no, I don't have an API key"
    and so opens the MindsHub signup page — three windows on every local run.

    Same *intent* as the analytics kill above — the suite never touches the
    world outside the process — but not the same mechanism, which matters for
    what it reaches: that one is a module-level env var, so it is live during
    collection and inherited by subprocesses, while this is per-test and
    parent-process only. Hence the one call site it cannot cover, the
    module-level ``webbrowser.open`` in demo_data/nvda_btc_scratchpad_backup.py
    that ``_agent_zero`` runs in a scratchpad subprocess (ENG-1453). No test
    goes near it today.

    Tests that assert on the call still patch it themselves. Deleting this
    fixture is caught by tests/test_suite_guards.py.
    """
    import webbrowser

    for name in ("open", "open_new", "open_new_tab"):
        monkeypatch.setattr(webbrowser, name, lambda *a, **kw: True)


@pytest.fixture(scope="session")
def _suite_home(tmp_path_factory):
    """One isolated home for the whole run.

    Session-scoped on purpose. A fresh directory per test gave every e2e
    subprocess a virgin home to first-run into and took the suite from 193s to
    425s; the e2e scenarios are the entire cost. Sharing one home is also no
    more coupled than what the suite did before, which was to share the
    developer's real home — it is the same sharing, minus the real credentials.
    """
    return tmp_path_factory.mktemp("suite-home")


@pytest.fixture(autouse=True)
def _no_real_home(_suite_home, monkeypatch):
    """No test may write to the developer's real home directory.

    Same intent as the analytics kill and ``_no_browser_windows`` above — the
    suite does not touch the world outside the process — for the last write
    path that still did. anton addresses its global config vault as
    ``Workspace(Path.home())`` (``~/.anton/.env``), and several tests reach a
    writer: ``_handle_publish`` persists the API key there after a successful
    publish, and onboarding writes ``ANTON_FIRST_RUN_DONE``. Measured on
    ``origin/staging`` before this fixture, a full run left this in the real
    ``~/.anton/.env``::

        ANTON_FIRST_RUN_DONE=true
        ANTON_MINDS_API_KEY=goodkey

    The suite passed while doing it, which is what made it survive: the tests
    mock the *project* workspace and assert on that mock, so nothing ever
    looked at the global vault. ``goodkey`` is a 7-character all-letters string
    — indistinguishable from a user typo once it starts returning 401, and
    ENG-1424's evidence table recorded exactly such a value on a developer
    machine as an unexplained invalid key.

    Covers both idioms and both process boundaries. `Path.home()` is patched
    for anton's `Workspace(Path.home())` form, and `$HOME` is redirected for
    the `Path("~/...").expanduser()` form — which is the more common one in
    this codebase (20+ call sites) and the one a `Path.home()`-only guard
    silently missed. Redirecting `$HOME` also reaches CHILD processes, which is
    what closes the last leak: `tests/e2e/scenarios/test_boot_config.py` boots
    anton through `tests/e2e/harness.py`, and that child was writing
    `ANTON_FIRST_RUN_DONE=true` to the real `~/.anton/.env`.

    `UV_CACHE_DIR` / `PIP_CACHE_DIR` / `XDG_CACHE_HOME` are pointed back at the
    real home so package caches survive the redirect. Not cosmetic: without the
    session-scoped home below the suite went 193s -> 425s, and the whole cost
    was e2e subprocesses first-running into a virgin home.

    It cannot cover `expanduser()` inside `config/settings.py::_build_env_files`,
    which is evaluated at import time, before any fixture exists.

    A test that isolated `$HOME` for itself still wins over this fixture.
    Several do (`test_chat_context.py::TestMindsSetupRecovery`) and then assert
    on files under *their* home; redirecting `Path.home()` somewhere else
    unconditionally broke them. Deferring is also the more honest rule — a test
    that named its own home meant it.

    Named `_no_real_home`, not `_isolated_home`: tests/test_build_chat_session_google_drive.py
    already defines a module-level autouse fixture with the latter name, and a
    module-level fixture SHADOWS a conftest one of the same name — this guard
    would have been silently switched off for that whole module, with
    test_suite_guards.py unable to see it (it asserts inside its own module,
    where no shadow exists).

    Deleting this fixture is caught by tests/test_suite_guards.py.
    """
    from pathlib import Path

    ambient = os.environ.get("HOME")
    fallback = _suite_home

    def _home(cls):
        current = os.environ.get("HOME")
        if current and current != ambient:
            # This test set $HOME deliberately — honour it.
            return Path(current)
        return fallback

    monkeypatch.setattr(Path, "home", classmethod(_home))
    monkeypatch.setenv("HOME", str(fallback))

    # Keep the package caches on the real home. Redirecting $HOME alone moved
    # uv and pip onto a cold cache for every scratchpad/venv subprocess test
    # and took the suite from 193s to 425s; these three put the caches back
    # without putting the credential files back. Only set when the developer
    # has not already chosen a location.
    for var, rel in (("UV_CACHE_DIR", ".cache/uv"),
                     ("PIP_CACHE_DIR", ".cache/pip"),
                     ("XDG_CACHE_HOME", ".cache")):
        if not os.environ.get(var) and ambient:
            monkeypatch.setenv(var, str(Path(ambient) / rel))

    return fallback


# The live e2e harness (tests/e2e/harness.py) snapshots these at import, before
# the fixture below strips them, so a real key set by CI still reaches the wheel.
CREDENTIAL_ENV_VARS = ("ANTON_MINDS_API_KEY", "ANTON_OPENAI_API_KEY", "ANTON_ANTHROPIC_API_KEY")


@pytest.fixture(autouse=True)
def _no_leaked_credentials(monkeypatch):
    """No test may leave a credential in `os.environ` for the next one.

    `Workspace.set_secret` writes `os.environ` as a side effect, and
    `monkeypatch.delenv(..., raising=False)` records nothing when the variable
    is absent — so a value a test body sets through `set_secret` survives for
    the rest of the session. `os.environ` outranks every `env_file`, so a later
    test building `AntonSettings()` resolves the leaked key and the suite
    becomes order-dependent. Touching the name first puts it on monkeypatch's
    undo list, whatever the test does with it afterwards.
    """
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.setenv(name, "__sentinel__")
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_builtin_skills(tmp_path_factory, monkeypatch):
    """Point the built-in skills root at an empty dir for all tests.

    Built-in skills (anton/core/memory/builtin_skills/) would otherwise appear
    in every SkillStore listing and break empty-store assumptions. Tests that
    exercise built-ins pass an explicit `builtin_root=` to SkillStore.
    """
    from anton.core.memory import skills as skills_mod

    empty = tmp_path_factory.mktemp("no-builtin-skills")
    monkeypatch.setattr(skills_mod, "_BUILTIN_SKILLS_ROOT", empty)


@pytest.fixture(autouse=True)
def _no_user_registry(tmp_path_factory, monkeypatch):
    """Keep the developer's ~/.anton/datasources.md out of DatasourceRegistry.

    `_USER_PATH` is bound when the module is imported, before `_no_real_home`
    redirects $HOME, so that fixture cannot cover it. Tests that exercise a
    user registry set `_USER_PATH` themselves.
    """
    from anton.core.datasources.datasource_registry import DatasourceRegistry

    empty = tmp_path_factory.mktemp("no-user-registry")
    monkeypatch.setattr(DatasourceRegistry, "_USER_PATH", empty / "datasources.md")


@pytest.fixture()
def skills_tmp(tmp_path_factory, monkeypatch):
    """Route a cloud turn's per-turn mkdtemp skills staging into pytest tmp.

    Outside `tmp_path`, which the cloud session tests use as the workspace
    mount, because the real staging lives outside the mount."""
    import tempfile

    root = tmp_path_factory.mktemp("skills-scratch")
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.fixture()
def usage_lines(caplog) -> Callable[[], list[dict]]:
    """Read back the `llm_usage` lines logged so far, parsed; the test sets ANTON_USAGE_LOG."""
    caplog.set_level("INFO", logger="anton.usage")

    def lines() -> list[dict]:
        messages = [r.getMessage() for r in caplog.records if r.name == "anton.usage"]
        return [json.loads(m.removeprefix("llm_usage ")) for m in messages if m.startswith("llm_usage ")]

    return lines


@pytest.fixture()
def yaml_parses(monkeypatch) -> Iterator[list[str]]:
    """Every text PyYAML actually parses during the test, from an empty parse cache.

    `safe_load_cached` keeps parses for the whole process, so a text an earlier
    test parsed would otherwise not be parsed, or counted, here.
    """
    from anton.core.utils import yaml_cache

    yaml_cache._parse.cache_clear()
    seen: list[str] = []
    real = yaml_cache._load

    def counting(text):
        seen.append(text)
        return real(text)

    monkeypatch.setattr(yaml_cache, "_load", counting)
    yield seen
    yaml_cache._parse.cache_clear()


@pytest.fixture(autouse=True)
def _no_shared_verifier_latches():
    """Start and end every test with no host-shared verifier latch.

    The registry is process state, so a latch one test leaves would otherwise
    skip or re-probe the verifier in whichever test next uses the same key.
    """
    _SHARED_VERIFIER_LATCHES.clear()
    yield
    _SHARED_VERIFIER_LATCHES.clear()


@pytest.fixture
def decline_fast_path(monkeypatch):
    """For tests of the full page pipeline, which a page takes when the fast path declines."""
    from anton.core.tools.generate_artifact import fast_static

    monkeypatch.setattr(fast_static, "prepare", AsyncMock(return_value=False))


@pytest.fixture(autouse=True)
def _no_private_home_request(monkeypatch):
    """Start every test as a host that asked nothing about ``~/.anton``.

    The CLI's start and `build_chat_session` record the host's choice in
    process state (`set_private_home`), which a writer into ``~/.anton`` then
    follows in whichever test runs next.
    """
    from anton.utils import private_dir

    monkeypatch.setattr(private_dir, "_private_home_requested", None)


@pytest.fixture(autouse=True)
def _no_host_account_directory(monkeypatch) -> Iterator[None]:
    """Read no account directory from the host: every test starts with one that can't be read.

    The checks of ``.anton`` read the system's groups and accounts to tell an
    administrator from another account (`anton.utils.account_directory`),
    and a host's own accounts would make a case pass on one machine and fail
    on another. With no directory only uid 0 counts as root, and every
    group-writable entry counts as open to another account. A case that
    needs a directory sets one (`account_directory`).
    """
    from anton.utils import account_directory

    monkeypatch.setattr(account_directory, "_read_directory", lambda: None)
    account_directory.directory.cache_clear()
    yield
    account_directory.directory.cache_clear()


@pytest.fixture
def account_directory(monkeypatch) -> Callable[..., None]:
    """Set the account directory the checks of ``.anton`` read for the rest of the test.

    ``account_directory(members={gid: {"name", ...}}, administrators={"name"},
    administrator_uids={uid})`` builds one in which the user is the current
    account's name, root and each name in ``administrators`` are the
    administrators, and only the groups in ``members`` can be listed, with
    those members. A member named ``USER`` is the current account.
    """
    import pwd

    from anton.utils import account_directory as module

    user = pwd.getpwuid(os.getuid()).pw_name

    def use(
        *,
        members: dict[int, set[str] | None],
        administrators: Iterable[str] = (),
        administrator_uids: Iterable[int] = (),
    ) -> None:
        def named(names: set[str] | None) -> frozenset[str] | None:
            return None if names is None else frozenset(user if name == "USER" else name for name in names)

        directory = module.AccountDirectory(
            user=user,
            members={gid: named(names) for gid, names in members.items()},
            administrators=frozenset({"root", *administrators}),
            administrator_uids=frozenset({0, *administrator_uids}),
        )
        monkeypatch.setattr(module, "_read_directory", lambda: directory)
        module.directory.cache_clear()

    return use


@pytest.fixture(autouse=True)
def _no_refused_anton_dirs() -> Iterator[None]:
    """Undo a `.anton` refusal a test made, and the `.env` chain it rebuilt.

    The CLI's start records a refused `.anton` in process state
    (`refuse_anton_dir_env`), which keeps that folder's `.env` out of every
    later settings read, and ``~/.anton`` out of every later use, in
    whichever test runs next. The entries of root's it left in ``~/.anton``
    (`root_leftovers`) are process state too, and an unreadable one keeps
    its readers away from it (`left_unread`), as are the folders whose walk
    passed over such an entry and so runs once per process
    (`_WALKED_PAST_UNREAD`), or kept a link of root's through a sticky
    folder (`_WALKED_THROUGH_STICKY`). So are the `.env` files the start's check read,
    which later settings reads take in place of the files
    (`anton.config.settings._CHECKED_ENV_FILES`), and the ones a check left
    out, which keep analytics off (`anton.config.settings._ENV_FILES_LEFT_OUT`).
    So is the folder that stands in for the home
    in the chat's vault while ``~/.anton/.env`` went unread
    (`anton.chat._global_vault`), and so are the folders that stand in for
    the scratchpad's venvs while root's entries there went unread
    (`anton.core.backends.local.default_venvs_base`).
    """
    import shutil

    from anton.config import settings
    from anton.utils import private_dir

    files = list(settings._ENV_FILES)
    yield
    settings._CHECKED_ENV_FILES = {}
    settings._ENV_CHAIN_CHECKED = False
    settings._ENV_FILES_LEFT_OUT.clear()
    private_dir._WALKED_PAST_UNREAD.clear()
    private_dir._WALKED_THROUGH_STICKY.clear()
    private_dir._ROOTS_LINKS_OUT.clear()
    if private_dir._REFUSED_ANTON_DIRS or private_dir._ROOT_LEFTOVERS:
        private_dir._REFUSED_ANTON_DIRS.clear()
        private_dir._ROOT_LEFTOVERS.clear()
        settings._ENV_FILES[:] = files
    chat = sys.modules.get("anton.chat")
    if chat is not None and chat._HOME_STAND_IN is not None:
        shutil.rmtree(chat._HOME_STAND_IN, ignore_errors=True)
        chat._HOME_STAND_IN = None
    local = sys.modules.get("anton.core.backends.local")
    if local is not None and local._STAND_IN_VENVS:
        for stand_in in local._STAND_IN_VENVS.values():
            shutil.rmtree(stand_in.parent, ignore_errors=True)
        local._STAND_IN_VENVS.clear()


def _passwordless_sudo(*, to: str) -> str:
    """The path of ``sudo``, which runs here without a password, for a case that needs root ``to`` do something.

    Skips when the process is root already, which owns past every owner
    check, and without passwordless sudo, except where ``CI`` is set, where
    it fails, so the case can't pass by not running.
    """
    import shutil
    import subprocess

    if os.geteuid() == 0:
        pytest.skip("root owns past every owner check")
    sudo = shutil.which("sudo")
    if not sudo or subprocess.run([sudo, "-n", "true"], capture_output=True).returncode != 0:
        if os.environ.get("CI"):
            pytest.fail(f"this case needs passwordless sudo to {to}")
        pytest.skip(f"needs passwordless sudo to {to}")
    return sudo


@pytest.fixture
def give_to_another_account() -> Iterator[Callable[..., int]]:
    """Hand a path to another account with ``sudo -n chown``, and take it back afterwards.

    A guard that reads an owner needs a real one: a stubbed ``os.getuid``
    leaves every file the process makes reporting the real uid, which a
    filesystem that records no owner also does. Returns the function that
    gives a path away, which returns the account's uid. Skips without
    passwordless sudo, except where ``CI`` is set, where it fails
    (`_passwordless_sudo`).
    """
    import pwd
    import subprocess

    if sys.platform == "win32":
        pytest.skip("POSIX owners")
    sudo = _passwordless_sudo(to="give a file to another account")
    other = pwd.getpwnam("nobody").pw_uid
    given: list[str] = []

    def give(path) -> int:
        # -h changes a link itself, never the file it leads to.
        subprocess.run([sudo, "-n", "chown", "-h", str(other), str(path)], check=True)
        given.append(str(path))
        return other

    yield give
    for path in reversed(given):
        subprocess.run([sudo, "-n", "chown", "-h", str(os.getuid()), path], capture_output=True)


@pytest.fixture
def give_to_root() -> Iterator[Callable[..., None]]:
    """Hand a path to root with ``sudo -n chown -h 0``, as running anton with sudo leaves it, and take it back afterwards.

    `seen_with` shows an entry as root's, but the kernel still treats it as
    the user's: the user can read, write and replace what it holds whatever
    its mode says. Only a real root owner shows what the root rule meets
    after ``sudo anton``: a file the user can't write in place, a folder the
    user can't list, and the kernel's own answer to ``os.access``. Skips
    without passwordless sudo, except where ``CI`` is set, where it fails
    (`_passwordless_sudo`). anton's CI runs it on Linux.
    """
    import subprocess

    if sys.platform == "win32":
        pytest.skip("POSIX owners")
    sudo = _passwordless_sudo(to="give a file to root")
    given: list[str] = []

    def give(path) -> None:
        # -h changes a link itself, never the file it leads to.
        subprocess.run([sudo, "-n", "chown", "-h", "0", str(path)], check=True)
        given.append(str(path))

    yield give
    for path in reversed(given):
        subprocess.run([sudo, "-n", "chown", "-h", str(os.getuid()), path], capture_output=True)


@pytest.fixture
def bind_mount() -> Iterator[Callable[..., None]]:
    """Bind-mount a folder onto another with ``sudo -n mount --bind``, and unmount it afterwards.

    A bind mount keeps the device of the filesystem it comes from, so only
    Linux's mount ID tells it apart, and only root can make one. With
    ``read_only=True`` the mount is then made read-only, which leaves the
    filesystem itself, and the folder at its own path, writable. Linux only.
    Skips without passwordless sudo, except where ``CI`` is set, where it
    fails (`_passwordless_sudo`).
    """
    import subprocess

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux bind mounts")
    sudo = _passwordless_sudo(to="bind-mount a folder")
    mounted: list[str] = []

    def mount(source, target, *, read_only: bool = False) -> None:
        subprocess.run([sudo, "-n", "mount", "--bind", str(source), str(target)], check=True)
        mounted.append(str(target))
        if read_only:
            subprocess.run([sudo, "-n", "mount", "-o", "remount,bind,ro", str(target)], check=True)

    yield mount
    for target in reversed(mounted):
        subprocess.run([sudo, "-n", "umount", target], capture_output=True)


#: The program root runs for `fuse_mount_of_another_account`. It opens
#: ``/dev/fuse`` and mounts it at its first argument for the account its
#: second names, with ``allow_other``, as fusermount mounts for an account
#: that ``user_allow_other`` lets mount for others. It prints ``mounted``,
#: then holds the descriptor without reading it until its input ends, or
#: for five minutes at most, so every request the mount gets waits, as on a
#: program that never answers.
_FUSE_HOLDER = """
import ctypes, os, signal, sys

target, uid = sys.argv[1], sys.argv[2]
signal.alarm(300)
fd = os.open("/dev/fuse", os.O_RDWR)
libc = ctypes.CDLL(None, use_errno=True)
options = f"fd={fd},rootmode=40000,user_id={uid},group_id={uid},allow_other".encode()
# MS_NOSUID | MS_NODEV, as fusermount mounts.
if libc.mount(b"theirs", os.fsencode(target), b"fuse.theirs", 6, options) != 0:
    sys.exit(f"mount: {os.strerror(ctypes.get_errno())}")
print("mounted", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def fuse_mount_of_another_account() -> Iterator[Callable[..., int]]:
    """Mount a FUSE filesystem that answers nothing on a folder, as another account's, with ``sudo``, and unmount it afterwards.

    Root runs `_FUSE_HOLDER`, which mounts it for ``nobody`` with
    ``allow_other``, so the kernel's mount table names that account as the
    mount's ``user_id``, and the user's processes reach it: a lookup there
    waits until the mount is gone. Returns the function that mounts, which
    returns the account's uid. Linux only. Skips without ``/dev/fuse`` or
    passwordless sudo, except where ``CI`` is set, where either fails the
    case (`_passwordless_sudo`), so the case can't pass by not running.
    """
    import pwd
    import subprocess

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux FUSE mounts")
    if not os.path.exists("/dev/fuse"):
        if os.environ.get("CI"):
            pytest.fail("this case needs /dev/fuse to mount a FUSE filesystem")
        pytest.skip("needs /dev/fuse")
    sudo = _passwordless_sudo(to="mount a FUSE filesystem")
    other = pwd.getpwnam("nobody").pw_uid
    held: list[tuple[subprocess.Popen[str], str]] = []

    def mount(target) -> int:
        holder = subprocess.Popen(
            [sudo, "-n", sys.executable, "-I", "-c", _FUSE_HOLDER, str(target), str(other)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        held.append((holder, str(target)))
        said = holder.stdout.readline() if holder.stdout else ""
        if said != "mounted\n":
            pytest.fail(f"could not mount a FUSE filesystem at {target!r}: {said}{holder.communicate()[1]}")
        return other

    yield mount
    for holder, target in reversed(held):
        # Its input's end ends the holder, and the mount's connection with it.
        if holder.stdin:
            holder.stdin.close()
        try:
            holder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            holder.kill()
        subprocess.run([sudo, "-n", "umount", "-l", target], capture_output=True)


@pytest.fixture
def image_mount(tmp_path) -> Iterator[Callable[..., None]]:
    """Mount an ext4 image file, made from a folder's entries, read-only onto another folder with ``sudo -n mount -o ro,loop``, and unmount it afterwards.

    The kernel reads such a filesystem through a loop device, and an
    account that can write the image file changes what it holds, whatever
    its superblock says. The entries keep their owners and modes. Linux
    only. Skips without ``mkfs.ext4`` or passwordless sudo, except where
    ``CI`` is set, where either fails the case (`_passwordless_sudo`), so
    the case can't pass by not running.
    """
    import shutil
    import subprocess

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux loop devices")
    mkfs = shutil.which("mkfs.ext4") or shutil.which("mkfs.ext4", path="/usr/sbin:/sbin")
    if mkfs is None:
        if os.environ.get("CI"):
            pytest.fail("this case needs mkfs.ext4 to make an image file")
        pytest.skip("needs mkfs.ext4")
    sudo = _passwordless_sudo(to="mount an image file")
    mounted: list[str] = []

    def mount(source, target) -> None:
        image = tmp_path / f"image-{len(mounted)}.ext4"
        subprocess.run([mkfs, "-q", "-F", "-d", str(source), str(image), "8M"], check=True)
        subprocess.run([sudo, "-n", "mount", "-o", "ro,loop", str(image), str(target)], check=True)
        mounted.append(str(target))

    yield mount
    for target in reversed(mounted):
        subprocess.run([sudo, "-n", "umount", target], capture_output=True)


@pytest.fixture
def seen_with(monkeypatch) -> Callable[..., None]:
    """Make an entry's lstat, stat and fstat report other values, however the entry is reached.

    ``seen_with(path, st_uid=1234)`` changes what every ``os.lstat``,
    ``os.stat`` and ``os.fstat`` of the entry at ``path`` returns: by its
    path, by its name in a folder descriptor, as the one-time walk reads
    entries on macOS and Linux, or through a descriptor open on it, as
    `OwnEntryCheck.read_file` compares what its open reached with what its
    lstat showed. The entry is told by its device and inode, read now. A value that
    is a callable gets the real value and returns the new one. Only
    ``st_uid``, ``st_gid`` and ``st_dev`` can change, the fields an owner, a
    group or a mount shows in. ``seen_with(path)`` with no values shows the
    entry as it is again.

    The values go with the entry's last name. Linux filesystems such as ext4
    give a freed inode to the next new file, such as an owner probe the
    check makes, which would otherwise show the values of an entry a test
    removed. So ``os.unlink``, ``os.remove`` and ``os.rmdir`` of that name,
    and ``os.replace`` or ``os.rename`` over it, forget them, however the
    test or the code under test reaches the name (``Path.unlink`` and
    ``shutil.rmtree`` call these too). An entry with another name keeps
    them.
    """
    import stat

    fields_by_entry: dict[tuple[int, int], dict[str, object]] = {}
    real_lstat, real_stat, real_fstat = os.lstat, os.stat, os.fstat
    real_unlink, real_rmdir, real_replace, real_rename = os.unlink, os.rmdir, os.replace, os.rename
    indexes = {"st_uid": stat.ST_UID, "st_gid": stat.ST_GID, "st_dev": stat.ST_DEV}
    # The fields past the first ten, such as st_mtime_ns, which only a name reads.
    extra = ("st_atime", "st_mtime", "st_ctime", "st_atime_ns", "st_mtime_ns", "st_ctime_ns")

    def changed(st: os.stat_result) -> os.stat_result:
        fields = fields_by_entry.get((st.st_dev, st.st_ino))
        if not fields:
            return st
        values = list(st[:10])
        for name, value in fields.items():
            index = indexes[name]
            values[index] = value(values[index]) if callable(value) else value
        return os.stat_result(values, {name: getattr(st, name) for name in extra})

    monkeypatch.setattr(os, "lstat", lambda *args, **kwargs: changed(real_lstat(*args, **kwargs)))
    monkeypatch.setattr(os, "stat", lambda *args, **kwargs: changed(real_stat(*args, **kwargs)))
    monkeypatch.setattr(os, "fstat", lambda fd: changed(real_fstat(fd)))

    def last_name_of(path, dir_fd: int | None) -> tuple[int, int] | None:
        """The faked entry whose last name ``path`` is, or None."""
        try:
            st = real_lstat(path, dir_fd=dir_fd)
        except OSError:
            return None
        key = (st.st_dev, st.st_ino)
        last = stat.S_ISDIR(st.st_mode) or st.st_nlink <= 1
        return key if last and key in fields_by_entry else None

    def removing(remove: Callable[..., None]) -> Callable[..., None]:
        def remove_and_forget(path, *, dir_fd: int | None = None) -> None:
            key = last_name_of(path, dir_fd)
            remove(path, dir_fd=dir_fd)
            if key is not None:
                fields_by_entry.pop(key, None)

        return remove_and_forget

    def renaming(rename: Callable[..., None]) -> Callable[..., None]:
        def rename_and_forget(src, dst, *, src_dir_fd: int | None = None, dst_dir_fd: int | None = None) -> None:
            key = last_name_of(dst, dst_dir_fd)
            moved = last_name_of(src, src_dir_fd)
            rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            if key is not None and key != moved:
                fields_by_entry.pop(key, None)

        return rename_and_forget

    unlink = removing(real_unlink)
    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(os, "remove", unlink)
    monkeypatch.setattr(os, "rmdir", removing(real_rmdir))
    monkeypatch.setattr(os, "replace", renaming(real_replace))
    monkeypatch.setattr(os, "rename", renaming(real_rename))

    def seen(path, **fields: object) -> None:
        st = real_lstat(path)
        fields_by_entry[(st.st_dev, st.st_ino)] = fields

    return seen
