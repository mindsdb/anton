"""The browser contract fixtures, held against the code that reads and writes them.

tests/fixtures/browser_contract pins what the browser tool sends, what both
browser hosts answer, the turn request's browser block and the cloud turn's
session line. The hosts' tests keep copies of the same files, so every
example here is read by the anton code it describes: answers by the models
the client parses them with, requests by the client calls that send them.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import httpx2 as httpx
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from anton.core.browser import client as client_module
from anton.core.browser import tool as browser_tool
from anton.core.browser.client import BrowserClient, BrowserError
from anton.core.browser.config import BrowserConfig
from anton.core.browser.models import (
    ActionResult,
    Control,
    Element,
    ErrorBody,
    Fragment,
    HeldStep,
    OpenedSession,
    Page,
    SavedTabAnswer,
    SavedTabsAnswer,
    SessionInfo,
    SiteAnswer,
    SitesAnswer,
    TabAnswer,
    TabsAnswer,
    WaitFor,
)
from anton.core.browser.page import PAGE_TEXT_HEADING, STOPPED_LINE, format_page, human_check

FIXTURES = Path(__file__).parent / "fixtures" / "browser_contract"
ROUTER = "https://app.example.test/browser"
PROFILE = "t-0123456789abcdef01234567"
PROJECT = "p-89abcdef0123456789abcdef"


class ContractExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    where: str
    kind: Literal["request", "response", "event", "turn_block", "constructor", "classification"]
    status: int | None = None
    refused: bool = False
    body: dict


class ContractFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    limits: dict[str, int] = {}
    examples: dict[str, ContractExample]


def _load(name: str) -> ContractFile:
    return ContractFile.model_validate_json((FIXTURES / f"{name}.json").read_text())


def _examples(kind: str) -> list[tuple[str, str, ContractExample]]:
    found = []
    for path in sorted(FIXTURES.glob("*.json")):
        for name, example in _load(path.stem).examples.items():
            if example.kind == kind:
                found.append((path.stem, name, example))
    return found


def test_the_contract_is_exactly_these_files():
    names = sorted(p.stem for p in FIXTURES.glob("*.json"))
    assert names == sorted([
        "action", "browser_config", "commit_steps", "control", "error", "inspect", "page", "saved_tabs",
        "session_event", "sessions", "sites", "tabs",
    ])
    for name in names:
        assert _load(name).examples, name


# ── answers ────────────────────────────────────────────────────────────────

class _OpenedSession(BaseModel):
    """``POST /sessions``'s answer. Anton reads only ``resumed``, so this pins
    the one shape both hosts give, url always present and null before a page loads."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    resumed: bool
    url: str | None


#: The model the client reads each route's answer with. A DELETE answer's
#: body is never read.
ANSWER_MODELS: dict[str, type[BaseModel]] = {
    "POST /sessions": _OpenedSession,
    "GET /sessions/{id}/page": Page,
    "POST /sessions/{id}/action": ActionResult,
    "POST /sessions/{id}/inspect": Fragment,
    "GET /sessions/{id}": SessionInfo,
    "POST /sessions/{id}/control": Control,
    "GET /sessions/{id}/tabs": TabsAnswer,
    "POST /sessions/{id}/tabs": TabAnswer,
    "POST /sessions/{id}/tabs/{tab}/activate": TabAnswer,
    "GET /sessions/{id}/sites": SitesAnswer,
    "POST /sessions/{id}/sites": SiteAnswer,
    "GET /saved-tabs?project={project}": SavedTabsAnswer,
    "POST /saved-tabs": SavedTabAnswer,
}


@pytest.mark.parametrize(
    "example", [e for _, _, e in _examples("response") if e.status is not None and e.status < 400],
    ids=lambda e: e.where,
)
def test_every_answer_parses_into_the_model_the_client_reads_it_with(example):
    created = example.where == "POST /sessions" and not example.body["resumed"]
    assert example.status == (201 if created else 200)
    if example.where.startswith("DELETE "):
        assert example.body == {"ok": True}
        return
    ANSWER_MODELS[example.where].model_validate(example.body)


def test_the_client_tells_a_resumed_session_from_a_new_one():
    answers = _load("sessions").examples
    assert OpenedSession.model_validate(answers["the session already open"].body).resumed is True
    assert OpenedSession.model_validate(answers["a new session"].body).resumed is False


def test_the_page_fixture_reads_as_the_model_sees_it():
    pages = _load("page").examples
    signin = Page.model_validate(pages["a sign-in page with a check frame"].body)
    cart = Page.model_validate(pages["a page with no check"].body)
    assert human_check(signin) == "Cloudflare"
    assert human_check(cart) == ""
    text = format_page(signin)
    assert '[3] textbox "Password" (password)' in text
    assert '[4] textbox "One-time code" (secret field)' in text
    assert '[2] textbox "Email" value="ada@example.test"' in text
    assert '[11] slider "Maximum layover duration" value="23h 40m" (1420 of 0–1420)' in text
    assert PAGE_TEXT_HEADING in text
    assert "Forgot password?" not in text
    assert "1 more element not visible" in text
    assert "At the top of the page (screen 1 of 3); scroll for more with" in text
    assert [el.id for el in signin.elements if el.secret] == [3, 4]
    assert "… more elements not shown" in format_page(cart)


def test_the_page_fixture_draws_a_date_picker_month_as_a_grid():
    month = Page.model_validate(_load("page").examples["a date picker month"].body)
    text = format_page(month)
    assert 'Grid "January 2027" of checkbox cells:' in text
    assert "[14]4 [15]5 [16]6 [17]7" in text
    assert "disabled: 1" in text


def test_the_page_fixture_places_elements_in_sections_and_cards():
    results = Page.model_validate(_load("page").examples["a results page with sections and cards"].body)
    sections = {section.id: section.title for section in results.sections}
    superb = next(el for el in results.elements if el.id == 7)
    assert (superb.y, sections[superb.section]) == (2300, "Review score")
    compare = [el for el in results.elements if el.name == "Compare"]
    assert [(el.card.group, el.card.item) for el in compare] == [(1, 0), (1, 1)]
    assert results.cards[0].titles == ["Hotel Sol", "Casa Luna", "Villa Mare"]
    assert sections[results.cards[0].section] == "Search results"
    # A page without them, from an older host, reads as before.
    month = Page.model_validate(_load("page").examples["a date picker month"].body)
    assert (month.sections, month.cards, month.elements[0].y) == ([], [], None)


def test_the_page_fixture_carries_boxes_on_screen_and_the_open_window():
    window = Page.model_validate(_load("page").examples["a page with an open window"].body)
    assert window.dialog is not None
    assert (window.dialog.title, window.dialog.modal) == ("New Message", True)
    trash = next(el for el in window.elements if el.id == 15)
    assert (trash.in_dialog, trash.in_window, trash.name, trash.box.x, trash.box.y) == (True, True, "", 1216, 706)
    assert not next(el for el in window.elements if el.id == 1).in_window
    archive = next(el for el in window.elements if el.id == 4)
    assert archive.offscreen and archive.box is None
    # A page without them, from an older host, reads as before.
    cart = Page.model_validate(_load("page").examples["a page with no check"].body)
    assert cart.dialog is None and all(el.box is None for el in cart.elements)


def test_the_page_fixture_says_which_controls_change_nothing():
    pages = _load("page").examples
    pull = Page.model_validate(pages["a page with a plain link, a menu opener and a form"].body)
    said = {el.id: (el.href, el.opens, el.in_form, el.searches, el.form) for el in pull.elements}
    nothing = (None, None, None, None, None)
    assert said == {
        1: ("https://code.example.test/ada/shop/pull/7/commits", None, None, None, None),
        2: nothing, 3: (None, True, None, None, None), 4: (None, None, True, None, None), 5: nothing, 6: nothing,
        # Enter only searches there, and its form is another than the refund's.
        7: (None, None, True, True, 1), 8: (None, None, None, None, 2), 9: (None, None, None, None, 2),
    }
    # A page without them, from an older host, vouches for nothing.
    cart = Page.model_validate(pages["a page with no check"].body)
    assert all((el.href, el.opens, el.in_form, el.searches, el.form) == nothing for el in cart.elements)


def test_the_page_fixture_says_when_the_browser_stopped_the_loading():
    pages = _load("page").examples
    stopped = Page.model_validate(pages["a page whose loading was stopped"].body)
    assert STOPPED_LINE in format_page(stopped)
    assert not Page.model_validate(pages["a page with no check"].body).stopped


def test_the_page_fixture_lists_a_hand_cursor_card_as_clickable():
    results = Page.model_validate(_load("page").examples["a results page with sections and cards"].body)
    card = next(el for el in results.elements if el.role == "clickable")
    assert (card.name, card.card.item) == ("Villa Mare €140 a night", 2)
    assert '[9] clickable "Villa Mare €140 a night"' in format_page(results)


def test_each_fragment_numbers_exactly_the_elements_it_lists():
    inspect = _load("inspect")
    assert inspect.limits == {"fragment_chars": 2000, "fragment_levels": 4}
    answers = {name: e for name, e in inspect.examples.items() if e.kind == "response" and e.status == 200}
    assert len(answers) == 3
    for name, example in answers.items():
        fragment = Fragment.model_validate(example.body)
        numbers = [int(n) for n in re.findall(r' n="(\d+)"', fragment.html)]
        assert numbers == [el.id for el in fragment.elements], name
        assert len(fragment.html) <= inspect.limits["fragment_chars"], name
        assert "value=" not in fragment.html.split('type="password"')[-1].split(">")[0], name
    cut = Fragment.model_validate(answers["the fragment under a point, cut"].body)
    assert cut.truncated and cut.elements[0].role == "clickable"
    secret = Fragment.model_validate(answers["a secret field in the fragment"].body)
    assert [el.id for el in secret.elements if el.secret] == [3]
    gone = inspect.examples["an element that is gone"]
    assert (gone.status, gone.body["error"]) == (409, "stale_element")


def test_the_control_fixture_tells_done_by_the_person_from_any_other_agent_record():
    controls = _load("control").examples
    fresh = SessionInfo.model_validate(controls["a session the agent holds"].body).control
    handed = Control.model_validate(controls["handed to the person"].body)
    done = SessionInfo.model_validate(controls["done by the person"].body).control
    assert (handed.holder, handed.by) == ("human", "agent")
    assert handed.watching is False
    # A host that doesn't say it watches isn't taken to watch.
    unsaid = {k: v for k, v in controls["handed to the person"].body.items() if k != "watching"}
    assert Control.model_validate(unsaid).watching is False
    assert Control.model_validate(controls["handed to the person, watching"].body).watching is True
    assert (done.holder, done.by) == ("agent", "person") and done.seq > handed.seq
    assert (fresh.holder, fresh.by) == ("agent", "agent") and fresh.seq < handed.seq
    # A hand-back the host made because the page changed untouched is still the person's.
    untouched = SessionInfo.model_validate(controls["handed back after the page changed untouched"].body).control
    assert (untouched.holder, untouched.by, untouched.untouched) == ("agent", "person", True)
    assert done.untouched is False and handed.untouched is False
    assert SessionInfo.model_validate(controls["a session before a page loads"].body).url is None


def test_a_project_keeps_at_most_the_pinned_number_of_saved_tabs():
    saved = _load("saved_tabs")
    assert saved.limits == {"saved_tabs_per_project": 100}
    assert "100" in _load("error").examples["too_many_saved_tabs"].body["message"]


def test_a_held_step_reads_what_the_browser_says_it_holds():
    body = _load("error").examples["approval_required"].body
    assert set(body["held"]) == set(HeldStep.model_fields)
    held = ErrorBody.model_validate(body).held
    assert held == HeldStep(kind="commit", action="click", names=["Pay $42.00"], url="https://shop.example.test/cart")


def _held(example: ContractExample) -> str | None:
    body = example.body
    element = Element.model_validate({"id": 7, **body["element"]}) if body["element"] is not None else None
    return browser_tool._classify(body["step"], url=body["url"], requested=body.get("requested"), element=element)


@pytest.mark.parametrize("name", sorted(_load("commit_steps").examples))
def test_the_commit_list_holds_what_the_fixture_says(name):
    example = _load("commit_steps").examples[name]
    assert example.kind == "classification"
    assert _held(example) == example.body["held"], name


def test_the_commit_list_covers_every_word_and_both_holds():
    held = [e.body["held"] for e in _load("commit_steps").examples.values()]
    assert {"commit", "position", None} <= set(held)
    names = " ".join(
        (e.body["element"] or {}).get("name", "") for e in _load("commit_steps").examples.values() if e.body["held"] == "commit"
    ).lower()
    for word in browser_tool.COMMIT_WORDS:
        assert word in names, word


# ── requests ───────────────────────────────────────────────────────────────


class _Recorder:
    """A host that records each request and answers with any fixture answer
    the client can read, so every client call completes."""

    def __init__(self):
        self.sent: list[tuple[str, str, dict | None]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path.removeprefix("/browser")
        self.sent.append((request.method, path, body))
        answers = {
            ("POST", f"/sessions/{PROFILE}/control"): _load("control").examples["handed to the person"].body,
            ("GET", f"/sessions/{PROFILE}"): _load("control").examples["a session the agent holds"].body,
            ("POST", f"/sessions/{PROFILE}/tabs"): _load("tabs").examples["the opened tab"].body,
            ("GET", f"/sessions/{PROFILE}/tabs"): _load("tabs").examples["the open tabs"].body,
            ("POST", f"/sessions/{PROFILE}/tabs/t2/activate"): _load("tabs").examples["the activated tab"].body,
            ("POST", f"/sessions/{PROFILE}/sites"): _load("sites").examples["the noted site"].body,
            ("GET", f"/sessions/{PROFILE}/sites"): _load("sites").examples["the sites on record"].body,
            ("POST", "/saved-tabs"): _load("saved_tabs").examples["the saved tab"].body,
            ("GET", "/saved-tabs"): _load("saved_tabs").examples["the project's saved tabs"].body,
            ("GET", f"/sessions/{PROFILE}/page"): _load("page").examples["a page with no check"].body,
            ("POST", f"/sessions/{PROFILE}/action"): _load("action").examples["the answer with the page after"].body,
            ("POST", f"/sessions/{PROFILE}/inspect"): _load("inspect").examples["the fragment around an element"].body,
        }
        answer = answers.get((request.method, path), {"ok": True})
        return httpx.Response(200, json=answer, headers={"x-image-width": "1024", "x-image-height": "640"})


async def _k():
    return "k"


def _client(recorder: _Recorder) -> BrowserClient:
    return BrowserClient(
        base_url=ROUTER, credential=_k, trust_env=True, first_call_timeout_s=45.0,
        http=httpx.AsyncClient(transport=httpx.MockTransport(recorder.handler)),
    )


async def _every_client_call(client: BrowserClient) -> None:
    await client.open_session(session_id=PROFILE, url="https://shop.example.test/")
    await client.page(session_id=PROFILE)
    await client.act(session_id=PROFILE, step={"action": "click", "element": 7, "include_page": True})
    await client.screenshot(session_id=PROFILE)
    await client.inspect(session_id=PROFILE, element=57)
    await client.inspect(session_id=PROFILE, x=412, y=230)
    await client.sites(session_id=PROFILE)
    await client.note_site(session_id=PROFILE, site="github.com", account_hint="ada")
    await client.control(session_id=PROFILE)
    await client.hand_to_person(session_id=PROFILE, reason="Please sign in to Example Shop")
    await client.tabs(session_id=PROFILE)
    await client.new_tab(session_id=PROFILE, url="https://docs.example.test/")
    await client.activate_tab(session_id=PROFILE, tab_id="t2")
    await client.close_tab(session_id=PROFILE, tab_id="t2")
    await client.saved_tabs(project=PROJECT)
    await client.save_tab(project=PROJECT, name="Q3 pipeline report", url="https://crm.example.test/reports/q3", notes="start here")
    await client.delete_saved_tab(project=PROJECT, name="Q3 pipeline report")
    await client.close_session(session_id=PROFILE)


#: The client call (or, for steps, the tool's step body) that sends each
#: request example. Every request example the hosts accept is here.
REQUESTS = {
    ("sessions", "open a session"): lambda c: c.open_session(session_id=PROFILE, url="https://shop.example.test/"),
    ("inspect", "inspect an element"): lambda c: c.inspect(session_id=PROFILE, element=57),
    ("inspect", "inspect an element with more of what is around it"): lambda c: c.inspect(
        session_id=PROFILE, element=57, levels=browser_tool.BESIDE_LEVELS,
    ),
    ("inspect", "inspect a point on the screenshot"): lambda c: c.inspect(session_id=PROFILE, x=412, y=230),
    ("control", "hand to the person"): lambda c: c.hand_to_person(session_id=PROFILE, reason="Please sign in to Example Shop"),
    ("control", "hand to the person, waiting for a box they check"): lambda c: c.hand_to_person(
        session_id=PROFILE, reason="Check the unaccompanied-minor policy box", wait_for=WaitFor(element=12, state="checked"),
    ),
    ("control", "hand to the person, waiting for the page to change"): lambda c: c.hand_to_person(
        session_id=PROFILE, reason="Please sign in to Example Shop", wait_for=WaitFor(page="changes"),
    ),
    ("control", "hand to the person, waiting for the page to change while they do nothing"): lambda c: c.hand_to_person(
        session_id=PROFILE, reason="Please sign in to Example Shop", wait_for=WaitFor(page="changes_untouched"),
    ),
    ("tabs", "open a tab"): lambda c: c.new_tab(session_id=PROFILE, url="https://docs.example.test/"),
    ("sites", "note a site"): lambda c: c.note_site(session_id=PROFILE, site="github.com", account_hint="ada"),
    ("saved_tabs", "save a tab"): lambda c: c.save_tab(
        project=PROJECT, name="Q3 pipeline report", url="https://crm.example.test/reports/q3", notes="start here",
    ),
}
#: The step the model writes for each action request example.
STEPS = {
    "click an element": {"action": "click", "element": 7},
    "type and submit": {"action": "type", "element": 1, "text": "MacBook Air", "submit": True},
    "click at a point on the screenshot": {"action": "click", "x": 412, "y": 230},
    "press Enter in an element": {"action": "press", "key": "Enter", "element": 2},
    "drag from an element to a point": {"action": "drag", "from": {"element": 5}, "to": {"x": 600, "y": 300}},
}


@pytest.mark.parametrize(("reason", "sent"), [
    ("a" * 299 + "\U0001F600", "a" * 299),
    ("\U0001F600" * 150, "\U0001F600" * 150),
    ("a" * 300 + "b", "a" * 300),
])
async def test_the_hand_over_reason_fits_the_hosts_utf16_limit(reason, sent):
    """The hosts count the reason in UTF-16 units and answer a longer one
    400, so an emoji counts 2 and the cut never splits one."""
    recorder = _Recorder()
    await _client(recorder).hand_to_person(session_id=PROFILE, reason=reason)
    body = recorder.sent[0][2]
    assert body["reason"] == sent
    assert len(body["reason"].encode("utf-16-le")) // 2 <= client_module.REASON_UNITS


def test_every_accepted_request_is_one_the_client_sends():
    accepted = {(f, n) for f, n, e in _examples("request") if not e.refused}
    assert accepted == set(REQUESTS) | {("action", n) for n in STEPS}
    for (file, name), call in REQUESTS.items():
        recorder = _Recorder()
        asyncio.run(call(_client(recorder)))
        assert recorder.sent[-1][2] == _load(file).examples[name].body, name
    for name, step in STEPS.items():
        assert browser_tool._step_body({"step": step}) == _load("action").examples[name].body, name


def test_every_wait_for_the_hosts_take_reads_as_the_model_the_client_sends():
    waits = [e.body["wait_for"] for _, _, e in _examples("request") if "wait_for" in e.body]
    assert len(waits) == 3
    for body in waits:
        assert WaitFor.model_validate(body, strict=True).model_dump(exclude_none=True) == body


@pytest.mark.parametrize("body", [
    {"element": 12}, {"state": "checked"}, {"element": 12, "state": "checked", "page": "changes"}, {"page": "loads"},
    {"element": 12, "state": "checked", "page": "changes_untouched"},
    {"element": 12, "state": "checked", "value": "x"}, {},
])
def test_a_wait_for_is_one_element_and_its_state_or_the_page_and_never_a_value(body):
    with pytest.raises(ValidationError):
        WaitFor.model_validate(body)


def test_the_client_never_sends_a_refused_request():
    refused = [e.body for _, _, e in _examples("request") if e.refused]
    assert refused == [
        {"holder": "agent", "reason": ""},
        {},
        {"element": 57, "x": 412, "y": 230, "coords": "screenshot"},
        {"element": 0},
    ]
    recorder = _Recorder()
    asyncio.run(_every_client_call(_client(recorder)))
    assert len(recorder.sent) == 18
    sent = [body for _, _, body in recorder.sent]
    for body in refused:
        assert body not in sent
    assert not any(isinstance(b, dict) and b.get("holder") == "agent" for b in sent)


# ── errors ─────────────────────────────────────────────────────────────────

#: The reason the tool answers each host error with. Each refusal has its
#: own, so none reads as a bad credential unless it is one.
ERROR_REASONS = {
    "unauthorized": "browser_unauthorized",
    "unscoped": "browser_unscoped",
    "not_entitled": "browser_not_entitled",
    "person_only": "browser_person_only",
    "password_field": "browser_secret_field",
    "bad_request": "browser_bad_input",
    "tab_not_found": "browser_error",
    "tab_limit": "browser_error",
    "human_in_control": "browser_human_in_control",
    "stale_element": "browser_stale_element",
    "page_blocked": "browser_page_blocked",
    "page_busy": "browser_page_blocked",
    "daily_limit": "browser_daily_limit",
    "browser_unavailable": "browser_unreachable",
    "entitlements_unavailable": "browser_entitlements_unavailable",
    "out_of_scope": "browser_out_of_scope",
    "forbidden": "browser_forbidden",
    "at_capacity": "browser_at_capacity",
    "approval_required": "browser_step_not_approved",
    "too_many_saved_tabs": "browser_error",
    "browser_starting": "browser_unreachable",
    "too_many_requests": "browser_at_capacity",
    "not_found": "browser_error",
}


def test_every_error_body_is_named_by_its_code_and_mapped():
    errors = _load("error").examples
    assert set(errors) == set(ERROR_REASONS)
    for name, example in errors.items():
        assert example.kind == "response" and example.status >= 400
        assert example.body["error"] == name and example.body["message"]


@pytest.mark.parametrize("code", sorted(ERROR_REASONS))
async def test_each_host_error_reaches_the_model_with_its_own_reason(code, monkeypatch):
    monkeypatch.setattr(client_module, "BUSY_RETRY_S", (0.0, 0.0, 0.0))
    example = _load("error").examples[code]
    client = BrowserClient(
        base_url=ROUTER, credential=_k, trust_env=True, first_call_timeout_s=45.0,
        http=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(example.status, json=example.body))),
    )
    with pytest.raises(BrowserError) as raised:
        await client.page(session_id=PROFILE)
    assert (raised.value.status, raised.value.code, raised.value.message) == (example.status, code, example.body["message"])

    session = SimpleNamespace(
        _browser_config=BrowserConfig(base_url=ROUTER, profile=PROFILE),
        _browser_state=browser_tool._BrowserState(client=client, session_id=PROFILE),
    )
    result = await browser_tool.handle_browser(session, {"action": "page"})
    assert result.ok is False and result.reason == ERROR_REASONS[code]
    if code not in ("unauthorized",):
        assert "reconnect MindsHub" not in result.content


# ── the session line and the browser block ─────────────────────────────────


def test_the_session_line_is_what_the_cloud_turn_writes():
    from anton.cloud_turn.__main__ import stream_turn
    from anton.core.llm.provider import StreamBrowserSession

    (example,) = _load("session_event").examples.values()

    class _Session:
        async def turn_stream(self, user_input, **kwargs):
            yield StreamBrowserSession(session_id=example.body["session_id"])

        def close(self):
            pass

    lines: list[dict] = []
    request = json.dumps({"protocol_version": 1, "conversation_id": "c", "input": "hi"})
    asyncio.run(stream_turn(request, lines.append, session_builder=lambda r: _Session()))
    assert [line for line in lines if line.get("kind") == "browser"] == [example.body]


@pytest.mark.parametrize(
    "name,example", [(n, e) for _, n, e in _examples("turn_block")], ids=lambda v: v if isinstance(v, str) else "",
)
def test_turn_blocks_read_back_as_the_block_written(name, example):
    config = BrowserConfig.from_dict(example.body)
    if example.refused:
        assert config is None, name
        return
    assert config is not None and config.to_dict() == example.body


@pytest.mark.parametrize(
    "name,example", [(n, e) for _, n, e in _examples("constructor")], ids=lambda v: v if isinstance(v, str) else "",
)
def test_constructor_arguments_build_only_the_two_forms(name, example):
    if example.refused:
        with pytest.raises(ValidationError):
            BrowserConfig(**example.body)
        return
    config = BrowserConfig(**example.body)
    assert config.in_app and "launch-key-example" not in repr(config)
    assert BrowserConfig.from_dict(example.body) is None
    with pytest.raises(ValueError):
        config.to_dict()
