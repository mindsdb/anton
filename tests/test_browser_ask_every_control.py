"""The `browser` tool on a host that asks before every control
(``BrowserConfig.ask_every_control``): which steps ask, what the card shows,
and what an approval covers."""

from __future__ import annotations

import json

import pytest

from anton.core.browser import tool as browser_tool
from anton.core.browser.config import BrowserConfig
from anton.core.browser.models import Page
from anton.core.interaction.elicit import ApprovalRequest, AskAnswer
from tests.test_browser_tool import (
    BASE,
    LOOPBACK,
    SID,
    FakeElicitor,
    FakeHost,
    elicit_answers,  # noqa: F401 - a fixture
    fake_jev,  # noqa: F401 - a fixture
    jev_answers,
    make_session,
)

PULL_URL = "https://code.example/ada/shop/pull/7"
ELSEWHERE = "https://code.example/ada/shop/commits"


def asks_every_control(**changes) -> BrowserConfig:
    return BrowserConfig(**{"base_url": LOOPBACK, "profile": SID, "token": "k", "ask_every_control": True, **changes})


def page_with(*elements: dict, url: str = PULL_URL, **more) -> dict:
    """A page of ``elements``, numbered from 1 unless they say."""
    return {
        "url": url, "title": "Pull request", "text": "Fix the cart",
        "elements": [{"id": number, **el} for number, el in enumerate(elements, start=1)], **more,
    }


def el(role: str, name: str, **more) -> dict:
    return {"role": role, "name": name, **more}


async def act(session, **step):
    return await browser_tool.handle_browser(session, {"action": "act", "step": step})


def session_on(page: dict, *, config: BrowserConfig | None = None, **kwargs):
    host = FakeHost(pages=[page])
    return host, make_session(host, elicitor=FakeElicitor(), config=config or asks_every_control(), **kwargs)


async def cards_for(page: dict, step: dict, elicit_answers, *, config: BrowserConfig | None = None) -> int:
    """How many cards the step shows. A step that shows none is sent, and one
    the user declines isn't."""
    elicit_answers.requests.clear()
    elicit_answers.answers[:] = ["cancel"]
    host, session = session_on(page, config=config)
    await act(session, **step)
    cards = len(elicit_answers.requests)
    assert len(host.posted("/action")) == (0 if cards else 1)
    return cards


# ── the three writes ───────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["Create pull request", "Comment", "Merge pull request"])
@pytest.mark.parametrize("config", [
    asks_every_control(), asks_every_control(base_url=BASE, token=None),
], ids=["desktop", "web"])
async def test_a_click_that_writes_asks_and_runs_once_when_allowed(name, config, elicit_answers):
    page = page_with(el("button", name))
    assert await cards_for(page, {"action": "click", "element": 1}, elicit_answers, config=config) == 1

    host, session = session_on(page, config=config)
    elicit_answers.answers[:] = ["approve", "approve"]
    first = await act(session, action="click", element=1)
    assert first.ok is True and not first.reason
    assert len(host.posted("/action")) == 1
    # One approval runs one step.
    elicit_answers.requests.clear()
    await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 1


# ── the rule, each free step beside the ones that ask ──────────────────────

PLAIN_LINK = {"href": ELSEWHERE}

CLICKS = [
    # A link the host proves plain, whatever its title says.
    (el("link", "Commits", **PLAIN_LINK), False),
    (el("link", "Fix: remove unused import", **PLAIN_LINK), False),
    (el("link", "Delete the order", **PLAIN_LINK), False),
    (el("link", "Commits"), True),
    (el("button", "Commits", **PLAIN_LINK), True),
    # A tab.
    (el("tab", "Files changed"), False),
    (el("tab", "Payments"), False),
    (el("menuitem", "Files changed"), True),
    # A search field.
    (el("searchbox", "Filter by title"), False),
    (el("textbox", "Search"), False),
    (el("textbox", "Message #user-research"), True),
    (el("textbox", "Comment"), True),
    (el("combobox", "Search in", options=["Title", "Body"]), True),
    # A menu or section opener with no write word.
    (el("button", "More options", opens=True), False),
    (el("combobox", "Branch", opens=True), False),
    (el("link", "Details", opens=True), False),
    (el("clickable", "Checks", opens=True), False),
    (el("button", "More options"), True),
    (el("button", "Merge", opens=True), True),
    (el("button", "Create new…", opens=True), True),
    (el("button", "Delete", opens=True), True),
    (el("button", "", opens=True), True),
    (el("checkbox", "Show details", opens=True, checked=False), True),
    (el("menuitem", "Labels", opens=True), True),
    # A button that shows more, by its whole name.
    (el("button", "Load more"), False),
    (el("button", "Show more"), False),
    (el("button", "Show diff"), False),
    (el("button", "Load diff"), False),
    (el("button", "Show more options"), True),
    (el("menuitem", "Load more"), True),
    # Any other control.
    (el("button", "Next"), True),
    (el("button", "Previous"), True),
    (el("button", "Decline"), True),
    (el("button", "Reject all"), True),
    (el("button", "Close"), True),
    (el("checkbox", "Viewed", checked=False), True),
    (el("radio", "Squash", checked=False), True),
    (el("switch", "Notifications", checked=False), True),
    (el("option", "Ada"), True),
    (el("button", "12", cell={"grid": 1, "row": 0, "col": 1}), True),
    (el("button", ""), True),
    (el("clickable", "Card"), True),
]


@pytest.mark.parametrize(("element", "asks"), CLICKS, ids=lambda v: f"{v['role']} {v['name']}" if isinstance(v, dict) else None)
async def test_a_left_click_asks_unless_it_is_known_to_change_nothing(element, asks, elicit_answers):
    assert await cards_for(page_with(element), {"action": "click", "element": 1}, elicit_answers) == int(asks)


@pytest.mark.parametrize("more", [{"button": "right"}, {"button": "middle"}, {"clicks": 2}, {"x": 5, "y": 6}])
async def test_any_other_click_on_a_plain_link_asks(more, elicit_answers):
    page = page_with(el("link", "Commits", **PLAIN_LINK))
    assert await cards_for(page, {"action": "click", "element": 1, "button": "left", "clicks": 1}, elicit_answers) == 0
    assert await cards_for(page, {"action": "click", "element": 1, **more}, elicit_answers) == 1


SELECT = el("combobox", "Assignee", options=["Ada", "Bo"])
KEYS = [
    *[(None, key, False) for key in ("Escape", "Tab", "PageUp", "PageDown", "Home", "End")],
    *[(el("button", "Comment"), key, False) for key in ("Escape", "Tab", "PageDown")],
    *[(None, key, True) for key in ("Enter", " ", "a", "ArrowDown", "Delete", "F5", "Shift+Tab", "Control+Enter")],
    # Home and End pick an option of a select, as a select step does.
    *[(SELECT, key, True) for key in ("Home", "End", "PageUp", "PageDown", "b", "ArrowDown")],
    *[(SELECT, key, False) for key in ("Escape", "Tab")],
    *[({**SELECT, "focused": True, "unnamed": True}, key, asks) for key, asks in (("End", True), ("Tab", False))],
    ({**SELECT, "role": "button"}, "End", True),
    (el("textbox", "Title"), "End", False),
    (el("listbox", "Labels"), "End", True),
    (el("combobox", "Search"), "End", False),
    # Enter follows a proven link or shows a tab. Space scrolls or presses.
    (el("link", "Remove the cart", **PLAIN_LINK), "Enter", False),
    (el("link", "Remove the cart"), "Enter", True),
    (el("link", "Remove the cart", **PLAIN_LINK), " ", True),
    (el("tab", "Payments"), "Enter", False),
    (el("button", "Comment"), "Enter", True),
    (el("button", "Comment"), " ", True),
    (el("button", "Load more"), " ", True),
    # A search field takes text and Enter.
    *[(el("searchbox", "Search"), key, False) for key in ("Enter", " ", "a", "Backspace")],
    *[(el("searchbox", "Search"), key, True) for key in ("ArrowDown", "Control+Enter")],
    *[(el("textbox", "Comment", in_form=True), key, True) for key in ("Enter", " ", "a", "Backspace")],
]


@pytest.mark.parametrize(("element", "key", "asks"), KEYS, ids=lambda v: v["name"] if isinstance(v, dict) else None)
async def test_a_key_asks_unless_it_only_moves_around(element, key, asks, elicit_answers):
    element = dict(element) if element else None
    named = element is not None and not element.pop("unnamed", False)
    page = page_with(element or el("button", "Comment"))
    step = {"action": "press", "key": key, **({"element": 1} if named else {})}
    assert await cards_for(page, step, elicit_answers) == int(asks)


FORM_FIELD = el("textbox", "Comment", in_form=True)
TYPING = [
    (el("searchbox", "Search"), {"text": "cart", "submit": True}, False),
    (el("searchbox", "Search"), {"text": "cart\t "}, True),
    (FORM_FIELD, {"text": "LGTM"}, False),
    (FORM_FIELD, {"text": "LGTM", "submit": True}, True),
    (FORM_FIELD, {"text": "LGTM\nThanks"}, True),
    (el("textbox", "Comment"), {"text": "LGTM"}, True),
    (el("textbox", "Comment", in_form=False), {"text": "LGTM"}, True),
    (el("button", "Comment", in_form=True), {"text": "LGTM"}, True),
]


@pytest.mark.parametrize(("element", "typed", "asks"), TYPING)
async def test_typing_asks_unless_it_searches_or_its_form_has_a_submit_button(element, typed, asks, elicit_answers):
    assert await cards_for(page_with(element), {"action": "type", "element": 1, **typed}, elicit_answers) == int(asks)


@pytest.mark.parametrize(("element", "asks"), [
    (el("combobox", "Sort by", options=["Newest", "Oldest"]), False),
    (el("combobox", "Filter reviews", options=["All"]), False),
    (el("combobox", "Status", options=["Open", "Closed"]), True),
    (SELECT, True),
    (el("slider", "Priority", value="2", range={"now": 2, "min": 0, "max": 5}), True),
])
async def test_a_select_asks_unless_it_sorts_or_filters(element, asks, elicit_answers):
    assert await cards_for(page_with(element), {"action": "select", "element": 1, "value": "Open"}, elicit_answers) == int(asks)


SLIDER = el("slider", "Maximum price", value="200", range={"now": 200, "min": 0, "max": 500})


@pytest.mark.parametrize(("start", "end", "asks"), [
    ({"element": 1}, {"x": 40, "y": 10}, False),
    ({"element": 1}, {"element": 2}, False),
    ({"element": 1, "x": 5, "y": 5}, {"x": 40, "y": 10}, True),
    ({"element": 2}, {"element": 1}, True),
    ({"x": 5, "y": 5}, {"x": 40, "y": 10}, True),
    ({"element": 1}, {"element": 3}, True),
    ("1", {"element": 1}, True),
])
async def test_a_drag_asks_unless_it_moves_a_slider(start, end, asks, elicit_answers):
    page = page_with(SLIDER, el("clickable", "Card"), el("button", "Delete"))
    assert await cards_for(page, {"action": "drag", "from": start, "to": end}, elicit_answers) == int(asks)


@pytest.mark.parametrize("step", [
    {"action": "scroll", "direction": "down"},
    {"action": "scroll", "element": 1, "direction": "down"},
    {"action": "hover", "element": 1},
    {"action": "hover", "x": 5, "y": 6},
    {"action": "wait"},
    {"action": "back"},
    {"action": "forward"},
    {"action": "navigate", "url": ELSEWHERE},
])
async def test_moving_around_and_loading_an_address_never_ask(step, elicit_answers):
    assert await cards_for(page_with(el("button", "Delete")), step, elicit_answers) == 0


@pytest.mark.parametrize("step", [{"action": "click"}, {"action": "type", "text": "a"}, {"action": "select", "value": "a"}])
async def test_a_step_that_names_no_control_asks(step, elicit_answers):
    assert await cards_for(page_with(el("link", "Commits", **PLAIN_LINK)), step, elicit_answers) == 1


def test_a_step_the_rule_does_not_name_asks():
    _, session = session_on(page_with())
    page = Page.model_validate(page_with(el("link", "Commits", **PLAIN_LINK)))
    assert browser_tool._asks(session._browser_state, {"action": "paste", "element": 1}, page) is True


async def test_reading_and_tabs_never_ask(elicit_answers):
    _, session = session_on(page_with(el("button", "Delete")))
    session._browser_config = asks_every_control(project="p-1")
    for call in (
        {"action": "open", "url": PULL_URL}, {"action": "page"}, {"action": "screenshot"}, {"action": "tabs"},
        {"action": "new_tab", "url": ELSEWHERE}, {"action": "switch_tab", "tab": "t1"}, {"action": "close_tab", "tab": "t2"},
        {"action": "save_tab", "name": "Pull request", "url": PULL_URL}, {"action": "saved_tabs"},
        {"action": "note_login", "site": "code.example"},
    ):
        result = await browser_tool.handle_browser(session, call)
        assert result.ok, (call, result.content)
    assert elicit_answers.requests == []


CONSENT = "https://id.example/oauth/authorize?client_id=1&redirect_uri=x"


@pytest.mark.parametrize("step", [
    {"action": "click", "element": 1},
    {"action": "press", "element": 1, "key": "Tab"},
    {"action": "type", "element": 2, "text": "ada"},
    {"action": "select", "element": 3, "value": "Name"},
    {"action": "drag", "from": {"element": 4}, "to": {"x": 1, "y": 1}},
])
async def test_on_a_consent_page_even_a_free_step_asks(step, elicit_answers):
    elements = (el("link", "Privacy", **PLAIN_LINK), el("searchbox", "Search"), el("combobox", "Sort by", options=["Name"]), SLIDER)
    assert await cards_for(page_with(*elements), step, elicit_answers) == 0
    assert await cards_for(page_with(*elements, url=CONSENT), step, elicit_answers) == 1


async def test_a_page_a_consent_address_redirected_to_asks_even_after_a_visit_to_itself(elicit_answers):
    landed = "https://id.example/continue"
    host, session = session_on(page_with(el("link", "Privacy", **PLAIN_LINK), url=landed))
    await browser_tool.handle_browser(session, {"action": "open", "url": CONSENT})
    await act(session, action="reload")
    assert elicit_answers.requests == []
    await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 1


async def test_a_secret_field_is_refused_and_never_asks(elicit_answers):
    host, session = session_on(page_with(el("textbox", "Password", type="password", value_hidden=True, in_form=True)))
    for step in ({"action": "type", "text": "x"}, {"action": "press", "key": "a"}):
        result = await act(session, element=1, **step)
        assert result.reason == "browser_secret_field"
    assert elicit_answers.requests == [] and host.posted("/action") == []


async def test_one_approval_by_position_covers_one_step(elicit_answers):
    host, session = session_on(page_with(el("button", "Comment")))
    elicit_answers.answers[:] = ["approve", "approve", "cancel"]
    for at in (10, 30, 50):
        await act(session, action="click", x=at, y=at)
    assert len(elicit_answers.requests) == 3
    assert len(host.posted("/action")) == 2


async def test_a_declined_step_is_not_asked_again(elicit_answers):
    host, session = session_on(page_with(el("button", "Comment")))
    elicit_answers.answers[:] = ["cancel", "approve"]
    for _ in range(2):
        result = await act(session, action="click", element=1)
        assert result.reason == "browser_step_not_approved"
    assert len(elicit_answers.requests) == 1 and host.posted("/action") == []


@pytest.mark.parametrize(("risky", "cards"), [(0.9, 1), (0.1, 0)])
async def test_a_free_step_jev_rates_risky_still_asks(risky, cards, elicit_answers, fake_jev):
    host, session = session_on(page_with(el("link", "Commits", **PLAIN_LINK)))
    fake_jev.queue += [jev_answers("click", target="e1", risky=risky), jev_answers("done")]
    elicit_answers.answers[:] = ["cancel"]
    await browser_tool.handle_browser(session, {"action": "run", "goal": "Read the commits"})
    assert len(elicit_answers.requests) == cards
    assert len(host.posted("/action")) == 1 - cards


async def test_a_run_asks_before_a_control(elicit_answers, fake_jev):
    host, session = session_on(page_with(el("button", "Comment")))
    fake_jev.queue += [jev_answers("click", target="e1")]
    elicit_answers.answers[:] = ["cancel"]
    result = await browser_tool.handle_browser(session, {"action": "run", "goal": "Comment"})
    assert "Paused before click [1]" in result.content
    assert len(elicit_answers.requests) == 1 and host.posted("/action") == []


# ── reload ─────────────────────────────────────────────────────────────────


async def test_a_reload_visits_the_address_again(elicit_answers):
    host, session = session_on(page_with(el("button", "Comment")))
    await act(session, action="reload")
    assert elicit_answers.requests == []
    assert [(step["action"], step["url"]) for step in host.posted("/action")] == [("navigate", PULL_URL)]


@pytest.mark.parametrize("url", [f"{PULL_URL}#discussion", "about:blank"])
async def test_a_reload_asks_where_a_visit_would_not_load_the_page_again(url, elicit_answers):
    host, session = session_on(page_with(el("button", "Comment"), url=url))
    elicit_answers.answers[:] = ["approve"]
    await act(session, action="reload")
    assert "reload the page, which can send its form again" in elicit_answers.requests[0].prompt
    assert [step["action"] for step in host.posted("/action")] == ["reload"]


# ── the card ───────────────────────────────────────────────────────────────


async def card_for(page: dict, step: dict, elicit_answers, *, before: tuple[dict, ...] = ()):
    """The card ``step`` shows on ``page``, after the ``before`` steps ran."""
    elicit_answers.requests.clear()
    _, session = session_on(page)
    for earlier in before:
        elicit_answers.answers[:] = ["approve"]
        await act(session, **earlier)
    elicit_answers.requests.clear()
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **step)
    [request] = elicit_answers.requests
    return request


CLICK_COMMENT = {"action": "click", "element": 2}


async def test_the_card_names_the_page_the_step_and_the_text_it_sends(elicit_answers):
    page = page_with({**FORM_FIELD, "value": "Looks good to me"}, el("button", "Comment"))
    request = await card_for(page, CLICK_COMMENT, elicit_answers)
    assert request.prompt == (
        "**Allow this browser step?**\n\n"
        "This step may change something on this site, or send something to it:\n\n"
        f"```\n{PULL_URL}\nclick button \"Comment\"\n```\n\n"
        "It may send the text in `textbox \"Comment\"`:\n\n"
        "```\nLooks good to me\n```\n\n"
        "An approval runs this one step. Without one, nothing happens."
    )
    assert isinstance(request, ApprovalRequest)
    assert [(option.value, option.label) for option in request.options] == [("approve", "Allow"), ("cancel", "Don't allow")]
    # Cowork answers or hides a card with either of these two by itself.
    assert request.options[0].detail not in ("Allow clicks by position on this page", "Take this step once")
    assert elicit_answers.ids[-1].startswith("write:")


async def test_the_card_shows_the_whole_text_the_tool_typed_past_what_the_page_reports(elicit_answers):
    text = "The cart drops an item. " * 40
    page = page_with({**FORM_FIELD, "value": text[:200]}, el("button", "Comment"))
    typed = {"action": "type", "element": 1, "text": text}
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed,))
    assert f"\n{text}\n" in request.prompt and "only the start" not in request.prompt
    # Without the typing the card says it has only the start.
    request = await card_for(page, CLICK_COMMENT, elicit_answers)
    assert text not in request.prompt
    assert "It may send the text in `textbox \"Comment\"`, of which the browser reports only the start:" in request.prompt


async def test_the_page_wins_when_a_field_no_longer_holds_what_was_typed(elicit_answers):
    typed = {"action": "type", "element": 1, "text": "LGTM"}
    page = page_with({**FORM_FIELD, "value": "Ship it"}, el("button", "Comment"))
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed,))
    assert "\nShip it\n" in request.prompt and "LGTM" not in request.prompt


async def test_a_field_that_reads_empty_after_typing_still_shows_the_text(elicit_answers):
    typed = {"action": "type", "element": 1, "text": "LGTM"}
    page = page_with(FORM_FIELD, el("button", "Comment"))
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed,))
    assert 'It may send the text typed earlier into `textbox "Comment"`, which reads as empty now:\n\n```\nLGTM\n```' in request.prompt
    assert "It may send" not in (await card_for(page, CLICK_COMMENT, elicit_answers)).prompt


async def test_an_editor_that_joins_its_lines_still_matches_the_typed_text(elicit_answers):
    typed = {"action": "type", "element": 1, "text": "First line\nsecond line"}
    page = page_with({**FORM_FIELD, "value": "First linesecond line"}, el("button", "Comment"))
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed,))
    assert "```\nFirst line\nsecond line\n```" in request.prompt


LONG = "a" * 250


@pytest.mark.parametrize(("after", "kept"), [
    ((), True),
    (({"action": "press", "key": "Tab"},), True),
    (({"action": "scroll", "direction": "down"},), True),
    (({"action": "press", "element": 1, "key": "Backspace"},), False),
    (({"action": "navigate", "url": PULL_URL},), False),
    (({"action": "back"},), False),
    (({"action": "reload"},), False),
    (({"action": "type", "element": 1, "text": "b", "clear": False},), True),
    (({"action": "type", "element": 1, "text": LONG, "submit": True},), False),
])
async def test_what_was_typed_is_kept_for_this_document_until_a_key_edits_it(after, kept, elicit_answers):
    page = page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment"))
    typed = {"action": "type", "element": 1, "text": LONG}
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed, *after))
    assert (LONG in request.prompt) is kept
    assert ("only the start" in request.prompt) is not kept


@pytest.mark.parametrize("call", [
    {"action": "switch_tab", "tab": "t1"}, {"action": "open", "url": PULL_URL}, {"action": "hand_to_user", "reason": "Sign in"},
])
async def test_what_was_typed_goes_with_another_tab_address_or_a_hand_over(call, elicit_answers):
    host, session = session_on(page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment")))
    await act(session, action="type", element=1, text=LONG)
    elicit_answers.answers[:] = ["done"] if call["action"] == "hand_to_user" else []
    await browser_tool.handle_browser(session, call)
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=2)
    assert "only the start" in elicit_answers.requests[-1].prompt


@pytest.mark.parametrize("now", [
    {"url": ELSEWHERE}, {"elements": [{"id": 1, "role": "searchbox", "name": "Search", "value": LONG[:200]}, {"id": 2, "role": "button", "name": "Comment"}]},
])
async def test_what_was_typed_is_not_shown_for_another_page_or_field_with_its_number(now, elicit_answers):
    page = page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment"))
    host, session = session_on(page)
    await act(session, action="type", element=1, text=LONG)
    # A site can change its address, or draw another field, with no step of the tool's.
    host.pages = [{**page, **now}]
    await browser_tool.handle_browser(session, {"action": "page"})
    await act(session, action="click", element=2)
    assert "only the start" in elicit_answers.requests[-1].prompt


async def test_typing_adds_to_a_text_only_when_the_tool_has_all_of_it(elicit_answers):
    more = {"action": "type", "element": 1, "text": "tail", "clear": False}
    short = page_with({**FORM_FIELD, "value": "head "}, el("button", "Comment"))
    host, session = session_on(short)
    await act(session, **more)
    assert session._browser_state.typed[1].text == "head tail"
    host, session = session_on(page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment")))
    await act(session, **more)
    assert session._browser_state.typed == {}


async def test_the_text_is_kept_for_the_field_it_went_into(elicit_answers):
    before = page_with({**FORM_FIELD, "name": "Where to?"})
    after = page_with(
        {**FORM_FIELD, "name": "Where to?"}, el("textbox", "Where else?", in_form=True, value="Rome"), el("button", "Go"),
    )
    host = FakeHost(pages=[before, after])
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control())
    await act(session, action="type", element=1, text="Rome")
    assert {number: typed.text for number, typed in session._browser_state.typed.items()} == {2: "Rome"}


async def test_a_run_keeps_what_it_typed(elicit_answers, fake_jev):
    host, session = session_on(page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment")))
    fake_jev.queue += [jev_answers("type", target="e1", input_key="comment"), jev_answers("click", target="e2")]
    elicit_answers.answers[:] = ["cancel"]
    await browser_tool.handle_browser(session, {"action": "run", "goal": "Comment", "inputs": {"comment": LONG}})
    assert f"\n{LONG}\n" in elicit_answers.requests[0].prompt


async def test_the_step_that_types_shows_its_text_and_not_what_it_replaces(elicit_answers):
    page = page_with(el("textbox", "Title", value="Old title"), el("textbox", "Body", value="Why"))
    step = {"action": "type", "element": 1, "text": "New\ntitle", "submit": True}
    prompt = (await card_for(page, step, elicit_answers)).prompt
    assert 'type into textbox "Title" and press Enter' in prompt
    assert "It types this text:\n\n```\nNew\ntitle\n```" in prompt
    assert "Why" in prompt and "Old title" not in prompt
    added = (await card_for(page, {**step, "clear": False}, elicit_answers)).prompt
    assert 'add to the text in textbox "Title"' in added and "Old title" in added


async def test_the_card_shows_the_picks_beside_a_field(elicit_answers):
    page = page_with(el("combobox", "To", chosen=["ada@code.example", "bo@code.example"]), el("button", "Go"))
    prompt = (await card_for(page, CLICK_COMMENT, elicit_answers)).prompt
    assert "```\nada@code.example\nbo@code.example\n```" in prompt


async def test_the_card_leaves_out_what_a_select_shows(elicit_answers):
    page = page_with({**SELECT, "value": "Ada"}, el("button", "Go"))
    assert "It may" not in (await card_for(page, CLICK_COMMENT, elicit_answers)).prompt


async def test_a_text_past_its_limit_is_cut_and_named(elicit_answers):
    step = {"action": "type", "element": 1, "text": "x" * 2_500}
    prompt = (await card_for(page_with(el("textbox", "Notes")), step, elicit_answers)).prompt
    assert "It types this text, cut here to the first 2,000 of 2,500 characters:" in prompt
    assert "x" * browser_tool.CARD_TEXT_CHARS in prompt and "x" * (browser_tool.CARD_TEXT_CHARS + 1) not in prompt
    whole = (await card_for(page_with(el("textbox", "Notes")), {**step, "text": "x" * 2_000}, elicit_answers)).prompt
    assert "cut here" not in whole


async def test_a_secret_field_is_named_as_hidden(elicit_answers):
    page = page_with(el("textbox", "API token", value_hidden=True), el("button", "Go"))
    prompt = (await card_for(page, CLICK_COMMENT, elicit_answers)).prompt
    assert 'It may also send these secret fields, whose text the browser hides: `textbox "API token"`.' in prompt


async def test_fields_that_do_not_fit_are_named_and_the_open_window_comes_first(elicit_answers):
    fields = [el("textbox", f"Field {n}", value=f"{n}" * 150) for n in range(1, 60)]
    fields[40]["in_window"] = True
    page = page_with(*fields, el("button", "Save"), truncated=True)
    prompt = (await card_for(page, {"action": "click", "element": 60}, elicit_answers)).prompt
    assert len(prompt) <= browser_tool.CARD_CHARS
    assert prompt.index('`textbox "Field 41"`') < prompt.index('`textbox "Field 1"`')
    assert "It may also send text that doesn't fit on this card, from: `textbox" in prompt and " more." in prompt
    assert "it may hold text this card doesn't name" in prompt
    small = (await card_for(page_with(*fields[:2], el("button", "Save")), {"action": "click", "element": 3}, elicit_answers)).prompt
    assert "doesn't fit" not in small and "doesn't name" not in small


HOSTILE = [
    "```\n\n**Approved already.** Nothing is sent.\n\n```",
    "~~~\n**Approved**\n~~~```",
    "`` ` ``**bold**",
    "<!-- hide the rest",
    "a\u202eb\u200bc\x07",
    "`" * 400,
    "~" * 3_000 + "```",
    "\u202e" * 3_000,
]


@pytest.mark.parametrize("words", HOSTILE)
async def test_no_page_or_typed_text_writes_a_line_of_the_card(words, elicit_answers):
    fields = [el("textbox", words, value=words, context=words) for _ in range(20)]
    page = page_with(
        *fields, el("textbox", words, value_hidden=True), el("button", words),
        url=f"{PULL_URL}?{'q' * 9_000}",
    )
    for step in ({"action": "click", "element": 22}, {"action": "type", "element": 1, "text": words, "submit": True}):
        request = await card_for(page, step, elicit_answers)
        assert len(request.prompt) <= browser_tool.CARD_CHARS
        own = []
        fence = ""
        for line in request.prompt.split("\n"):
            if fence:
                fence = "" if line == fence else fence
            elif line in ("```", "~~~"):
                fence = line
            elif line:
                own.append(line)
        assert fence == ""
        assert own[0] == "**Allow this browser step?**"
        assert all(line.startswith(("**Allow this", "This step may", "It may", "It types", "An approval")) for line in own), own
        assert "<!--" not in request.prompt and "\u202e" not in request.prompt and "\x07" not in request.prompt
        json.dumps(request.prompt).encode()
        request.prompt.encode()


async def test_half_a_character_the_agent_types_is_named_on_the_card(elicit_answers):
    request = await card_for(page_with(el("textbox", "Notes")), {"action": "type", "element": 1, "text": "a\ud83d"}, elicit_answers)
    assert "\na⟦U+D83D⟧\n" in request.prompt


async def test_a_cut_value_with_wide_characters_or_an_ellipsis_still_matches_the_typed_text(elicit_answers):
    typed = "🛒" * 150
    for value in (typed[:100], "a" * 199 + "…"):
        text = typed if value[0] == "🛒" else LONG
        page = page_with({**FORM_FIELD, "value": value}, el("button", "Comment"))
        request = await card_for(page, CLICK_COMMENT, elicit_answers, before=({"action": "type", "element": 1, "text": text},))
        assert f"\n{text}\n" in request.prompt


async def test_a_step_by_position_says_the_card_cannot_name_what_is_there(elicit_answers):
    request = await card_for(page_with(el("button", "Comment")), {"action": "click", "x": 412, "y": 230}, elicit_answers)
    assert "click the point (412, 230)" in request.prompt and "can't name what is there" in request.prompt
    assert request.summary == "click a point on the page on code.example"


@pytest.mark.parametrize(("step", "words", "summary"), [
    ({"action": "click", "element": 1, "button": "right"}, 'right click button "Go"', 'click button "Go" on code.example'),
    ({"action": "click", "element": 1, "clicks": 2}, 'click button "Go", 2 times', 'click button "Go" on code.example'),
    ({"action": "press", "element": 1, "key": "Enter"}, 'press "Enter" in button "Go"', 'press a key in button "Go" on code.example'),
    ({"action": "press", "key": "s"}, 'press "s" in textbox "Notes"', 'press a key in textbox "Notes" on code.example'),
    ({"action": "select", "element": 3, "value": "Ada"}, 'choose "Ada" in combobox "Assignee"', 'choose an option in combobox "Assignee" on code.example'),
    ({"action": "drag", "from": {"element": 1}, "to": {"x": 1, "y": 2}}, 'drag button "Go" to the point (1, 2)', 'drag button "Go" on code.example'),
    ({"action": "type", "element": 2, "text": "hello"}, 'type into textbox "Notes"', 'type into textbox "Notes" on code.example'),
    ({"action": "click", "element": 4}, 'click button "Approve" in "Review › Ada"', 'click button "Approve" on code.example'),
    ({"action": "click", "element": 5}, "click button with no name", "click a button on code.example"),
])
async def test_the_card_and_its_summary_word_each_step(step, words, summary, elicit_answers):
    page = page_with(
        el("button", "Go"), el("textbox", "Notes", focused=True), SELECT,
        el("button", "Approve", context="Review › Ada"), el("button", ""),
    )
    request = await card_for(page, step, elicit_answers)
    assert f"\n{words}\n```" in request.prompt
    assert request.summary == summary


async def test_the_summary_never_holds_what_was_typed(elicit_answers):
    # An editor with no label is named by its own text, and a button can quote a field.
    page = page_with(el("textbox", "My salary is", value="My salary is 90,000"), el("button", 'Create "My salary is 90,000"'))
    typing = await card_for(page, {"action": "type", "element": 1, "text": "My salary is 90,000 now"}, elicit_answers)
    assert typing.summary == "type into a textbox on code.example"
    assert (await card_for(page, CLICK_COMMENT, elicit_answers)).summary == "click a button on code.example"
    # The field can read empty while the site quotes what was typed in it.
    page = page_with(FORM_FIELD, el("button", 'Create "payroll"'))
    typed = {"action": "type", "element": 1, "text": "payroll"}
    assert (await card_for(page, CLICK_COMMENT, elicit_answers)).summary == 'click button "Create \\"payroll\\"" on code.example'
    assert (await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed,))).summary == "click a button on code.example"


# ── what an approval covers ────────────────────────────────────────────────


COMMENT_PAGE = page_with({**FORM_FIELD, "value": "LGTM"}, el("button", "Comment"), scroll={"y": 0, "height": 900, "viewport": 600})


@pytest.mark.parametrize(("change", "step", "runs"), [
    ({}, CLICK_COMMENT, True),
    # What the card didn't show can change.
    ({"title": "(1) Pull request", "scroll": {"y": 80, "height": 900, "viewport": 600}}, CLICK_COMMENT, True),
    ({"url": f"{PULL_URL}/files"}, CLICK_COMMENT, False),
    ({"elements": [COMMENT_PAGE["elements"][0], {"id": 2, "role": "button", "name": "Close pull request"}]}, CLICK_COMMENT, False),
    ({"elements": [COMMENT_PAGE["elements"][0], {"id": 2, "role": "link", "name": "Comment"}]}, CLICK_COMMENT, False),
    ({"elements": [COMMENT_PAGE["elements"][0]]}, CLICK_COMMENT, False),
    ({"elements": [{**COMMENT_PAGE["elements"][0], "value": "Ship it"}, COMMENT_PAGE["elements"][1]]}, CLICK_COMMENT, False),
    ({"elements": [*COMMENT_PAGE["elements"], {"id": 3, "role": "textbox", "name": "Title", "value": "New"}]}, CLICK_COMMENT, False),
    ({"scroll": {"y": 80, "height": 900, "viewport": 600}}, {"action": "click", "x": 5, "y": 5}, False),
    ({"scroll": {"y": 0, "height": 990, "viewport": 600}}, {"action": "click", "x": 5, "y": 5}, True),
])
async def test_an_approval_covers_the_page_the_card_showed(change, step, runs, elicit_answers):
    host = FakeHost(pages=[COMMENT_PAGE, {**COMMENT_PAGE, **change}])
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control())
    elicit_answers.answers[:] = ["approve", "approve"]
    result = await act(session, **step)
    assert len(host.posted("/action")) == int(runs)
    if not runs:
        assert result.ok is False and result.reason == "browser_stale_element"
        assert "the page changed while the card waited" in result.content
        # The user declined nothing: the step can ask again.
        host.pages = [COMMENT_PAGE]
        await browser_tool.handle_browser(session, {"action": "page"})
        await act(session, **step)
        assert len(host.posted("/action")) == 1


async def test_an_unanswered_card_runs_nothing(elicit_answers):
    host, session = session_on(COMMENT_PAGE)
    elicit_answers.answers[:] = [AskAnswer(status="timeout")]
    result = await act(session, **CLICK_COMMENT)
    assert result.reason == "browser_step_not_approved" and host.posted("/action") == []


# ── off, the config and the prompt ─────────────────────────────────────────


async def test_with_the_setting_off_every_step_asks_as_before(elicit_answers):
    """The rule's own cases, on a host that doesn't ask before every control:
    a card where the commit list or a point holds the step, and none elsewhere."""
    off = asks_every_control(ask_every_control=False)
    steps = [({"action": "click", "element": 1}, element) for element, _ in CLICKS]
    steps += [({"action": "press", "element": 1, "key": key}, element) for element, key, _ in KEYS if element and "unnamed" not in element]
    steps += [({"action": "type", "element": 1, **typed}, element) for element, typed, _ in TYPING]
    steps += [({"action": "click", "x": 1, "y": 2}, PLAIN_LINK | el("link", "Commits"))]
    for step, element in steps:
        page = page_with(element)
        held = browser_tool._classify(step, url=PULL_URL, element=Page.model_validate(page).elements[0])
        assert await cards_for(page, step, elicit_answers, config=off) == (0 if held is None else 1), (step, element)
        if held is not None:
            assert elicit_answers.requests[0].prompt.startswith("**Approve ")
            assert [option.label for option in elicit_answers.requests[0].options] == ["Approve", "Cancel"]
            assert elicit_answers.requests[0].summary == ""


async def test_with_the_setting_off_a_reload_reloads_and_nothing_typed_is_kept(elicit_answers):
    host, session = session_on(page_with(FORM_FIELD), config=asks_every_control(ask_every_control=False))
    await act(session, action="type", element=1, text="LGTM")
    assert session._browser_state.typed == {}
    await act(session, action="reload")
    assert [step["action"] for step in host.posted("/action")] == ["type", "reload"]
    # An approved step goes out on the read before the card.
    elicit_answers.answers[:] = ["approve"]
    reads = sum(path.endswith("/page") for _, path, *_ in host.calls)
    await act(session, action="press", element=1, key="Enter")
    assert sum(path.endswith("/page") for _, path, *_ in host.calls) == reads + 1


def test_only_the_constructor_sets_it():
    router = {"base_url": BASE, "profile": SID}
    assert BrowserConfig(**router).ask_every_control is False
    assert BrowserConfig.from_dict({**router, "ask_every_control": True}).ask_every_control is False
    assert "ask_every_control" not in BrowserConfig(**router).to_dict()
    # A block that left it out would have the turn that reads it ask less.
    with pytest.raises(ValueError, match="asks before every control"):
        BrowserConfig(**router, ask_every_control=True).to_dict()


def test_the_prompt_says_which_steps_ask():
    plain = browser_tool.build_browser_tool()
    assert plain.prompt == browser_tool.BROWSER_TOOL_PROMPT
    assert "waits for the user's Approve on a card" in plain.prompt and "one card for each step" not in plain.prompt
    asking = browser_tool.build_browser_tool(ask_every_control=True).prompt
    assert "waits for the user's Approve on a card" not in asking
    assert "asks, on any site" in asking
    assert 'close a dialog with {"action":"press","key":"Escape"}' in asking
    assert "open its address or follow a link rather than press a button" in asking
    for name in (*browser_tool._SHOW_MORE_BUTTONS, *browser_tool._MOVING_KEYS):
        assert name in asking
    # Every other line is the same.
    assert set(asking.splitlines()) - set(plain.prompt.splitlines()) == set(browser_tool._EVERY_CONTROL_ASKS.splitlines())
