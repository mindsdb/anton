"""The `browser` tool on a host that asks before every control
(``BrowserConfig.ask_every_control``): which steps ask, what the card shows,
and what an approval covers."""

from __future__ import annotations

import html
import json
from types import SimpleNamespace

import httpx2 as httpx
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
    (el("textbox", "Filter by title", searches=True), False),
    # A link or a tab whose own address says that it acts.
    (el("link", "Order 7", href="https://shop.example/orders/7/delete"), True),
    (el("link", "Order 7", href="https://shop.example/orders/7?action=approve"), True),
    (el("link", "Details", href="https://shop.example/orders/7/delete", opens=True), True),
    (el("link", "Order 7", href="https://[bad/7"), True),
    (el("link", "Order 7", href="https://shop.example/orders/7"), False),
    (el("tab", "Payments", href="https://shop.example/orders?action=approve"), True),
    (el("tab", "Payments", href="https://shop.example/orders?tab=payments"), False),
    # A menu or section opener with no write word.
    (el("button", "More options", opens=True), False),
    (el("combobox", "Branch", opens=True), False),
    (el("link", "Details", opens=True), False),
    (el("clickable", "Checks", opens=True), False),
    (el("button", "More options"), True),
    (el("button", "Merge", opens=True), True),
    *[(el("button", name, opens=True), True) for name in ("Upvote", "Unstar", "Re-run", "Log out", "Turn off")],
    # The name says nothing against an opener in a language the lists don't have.
    *[(el("button", name, opens=True), False) for name in ("Updates", "Weitere Optionen", "その他", "Ещё", "Starred")],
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
    # The desktop app clicks the element a press names first, so these ask as a click on it does.
    *[(el("button", "Comment"), key, True) for key in ("Escape", "Tab", "PageDown")],
    *[(None, key, True) for key in ("Enter", " ", "a", "ArrowDown", "Delete", "F5", "Shift+Tab", "Control+Enter")],
    # Home and End pick an option of a select, as a select step does.
    *[(SELECT, key, True) for key in ("Home", "End", "PageUp", "PageDown", "b", "ArrowDown")],
    *[(SELECT, key, False) for key in ("Escape", "Tab")],
    *[({**SELECT, "focused": True, "unnamed": True}, key, asks) for key, asks in (("End", True), ("Tab", False))],
    ({**SELECT, "role": "button"}, "End", True),
    # So do they on a slider, on an option of a list, and on a number field.
    *[(el(role, "Price"), key, True) for role in ("slider", "option", "spinbutton") for key in ("Home", "End", "PageUp", "PageDown")],
    *[(el("slider", "Price"), key, True) for key in ("Escape", "Tab")],
    *[(el("slider", "Price", focused=True, unnamed=True), key, asks) for key, asks in (("End", True), ("Tab", False))],
    (el("slider", "Price"), "ArrowRight", True),
    (el("textbox", "Title"), "End", False),
    (el("listbox", "Labels"), "End", True),
    (el("combobox", "Search"), "End", False),
    # Enter follows a proven link or shows a tab. Space scrolls or presses.
    (el("link", "Remove the cart", **PLAIN_LINK), "Enter", False),
    (el("link", "Remove the cart"), "Enter", True),
    (el("link", "Cart", href="https://shop.example/cart/7/delete"), "Enter", True),
    (el("link", "Remove the cart", **PLAIN_LINK), " ", True),
    (el("tab", "Payments"), "Enter", False),
    (el("button", "Comment"), "Enter", True),
    (el("button", "Comment"), " ", True),
    (el("button", "Load more"), " ", True),
    # A search field takes text, and Enter where the host says that it only searches.
    *[(el("searchbox", "Search"), key, False) for key in (" ", "a", "Backspace")],
    *[(el("searchbox", "Search"), key, True) for key in ("Enter", "ArrowDown", "Control+Enter")],
    *[(el("searchbox", "Search", searches=says), "Enter", True) for says in (False, None)],
    (el("textbox", "Search and add members"), "Enter", True),
    *[(el(role, "Titel", searches=True), "Enter", False) for role in ("searchbox", "textbox", "combobox")],
    (el("searchbox", "Search", searches=True), "Control+Enter", True),
    *[(el("textbox", "Comment", in_form=True), key, True) for key in ("Enter", " ", "a", "Backspace")],
]


@pytest.mark.parametrize(("element", "key", "asks"), KEYS, ids=lambda v: v["name"] if isinstance(v, dict) else None)
async def test_a_key_asks_unless_it_only_moves_around(element, key, asks, elicit_answers):
    element = dict(element) if element else None
    named = element is not None and not element.pop("unnamed", False)
    page = page_with(element or el("button", "Comment"))
    step = {"action": "press", "key": key, **({"element": 1} if named else {})}
    assert await cards_for(page, step, elicit_answers) == int(asks)


@pytest.mark.parametrize("key", ["Escape", "Tab", "PageDown"])
async def test_a_moving_key_on_a_named_control_is_free_on_the_web(key, elicit_answers):
    """The web pod presses the key without clicking the control first."""
    page = page_with(el("button", "Comment"))
    config = asks_every_control(base_url=BASE, token=None)
    step = {"action": "press", "key": key, "element": 1}
    assert await cards_for(page, step, elicit_answers, config=config) == 0


@pytest.mark.parametrize("key", ["Escape", "Tab"])
async def test_a_moving_key_on_a_plain_link_is_free_on_the_desktop(key, elicit_answers):
    page = page_with(el("link", "Commits", **PLAIN_LINK))
    assert await cards_for(page, {"action": "press", "key": key, "element": 1}, elicit_answers) == 0


FORM_FIELD = el("textbox", "Comment", in_form=True)
TYPING = [
    (el("searchbox", "Search"), {"text": "cart"}, False),
    (el("textbox", "Titel", searches=True), {"text": "cart"}, False),
    *[(el("searchbox", "Search"), typed, True) for typed in ({"text": "cart", "submit": True}, {"text": "cart\n"})],
    *[(el("searchbox", "Search", searches=True), typed, False) for typed in ({"text": "cart", "submit": True}, {"text": "cart\n"})],
    (el("textbox", "Search and add members"), {"text": "ada", "submit": True}, True),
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


@pytest.mark.parametrize("step", [{"action": "press", "key": "Enter"}, {"action": "type", "text": "ada", "submit": True}])
async def test_enter_asks_in_a_search_box_while_the_page_shows_its_options(step, elicit_answers):
    box, option = el("combobox", "Search people", searches=True), el("option", "Ada")
    assert await cards_for(page_with(box), {**step, "element": 1}, elicit_answers) == 0
    assert await cards_for(page_with(box, option), {**step, "element": 1}, elicit_answers) == 1
    # A plain search field picks nothing from what stands under it.
    assert await cards_for(page_with({**box, "role": "searchbox"}, option), {**step, "element": 1}, elicit_answers) == 0


@pytest.mark.parametrize(("element", "asks"), [
    *[(el("combobox", name, options=["Newest", "Oldest"]), False) for name in (
        "Sort", "Sort by", "Sort by:", "Sort by: Newest", "Sort: Newest", "Order by", "Order by date", "Group by status",
        "Filter", "Filter by status", "FILTER BY", "Sort order", "Sortieren nach", "Trier par", "排序方式", "並べ替え",
    )],
    *[(el("combobox", name, options=["All"]), True) for name in (
        "Filter reviews", "Filter action", "Filter action by type", "Sort out", "Order", "Order bypass", "Sorting", "Sorter",
        "Apply the filter", "Move by", "",
    )],
    (el("combobox", "Status", options=["Open", "Closed"]), True),
    (SELECT, True),
    (el("slider", "Priority", value="2", range={"now": 2, "min": 0, "max": 5}), True),
])
async def test_a_select_asks_unless_it_sorts_or_filters(element, asks, elicit_answers):
    assert await cards_for(page_with(element), {"action": "select", "element": 1, "value": "Open"}, elicit_answers) == int(asks)


SLIDER = el("slider", "Maximum price", value="200", range={"now": 200, "min": 0, "max": 500})


@pytest.mark.parametrize(("start", "end"), [
    ({"element": 1}, {"x": 40, "y": 10}),
    ({"element": 1}, {"element": 2}),
    ({"element": 2}, {"element": 1}),
    ({"x": 5, "y": 5}, {"x": 40, "y": 10}),
    ("1", {"element": 1}),
])
async def test_every_drag_asks(start, end, elicit_answers):
    page = page_with(SLIDER, el("clickable", "Card"))
    assert await cards_for(page, {"action": "drag", "from": start, "to": end}, elicit_answers) == 1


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
async def test_moving_around_and_loading_a_plain_address_never_ask(step, elicit_answers):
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
])
async def test_on_a_consent_page_even_a_free_step_asks(step, elicit_answers):
    elements = (el("link", "Privacy", **PLAIN_LINK), el("searchbox", "Search"), el("combobox", "Sort by", options=["Name"]))
    assert await cards_for(page_with(*elements), step, elicit_answers) == 0
    assert await cards_for(page_with(*elements, url=CONSENT), step, elicit_answers) == 1


ACTING = "https://shop.example/orders/7/delete"
OPENINGS = [
    lambda url: {"action": "act", "step": {"action": "navigate", "url": url}},
    lambda url: {"action": "open", "url": url},
    lambda url: {"action": "new_tab", "url": url},
    lambda url: {"action": "run", "goal": "Look", "url": url},
]


def opened(host: FakeHost) -> list[str]:
    """The addresses the browser was told to open, by whichever call."""
    bodies = [*host.posted("/action"), *host.posted("/sessions"), *host.posted("/tabs")]
    return [body["url"] for body in bodies if body.get("url")]


@pytest.mark.parametrize("opening", OPENINGS, ids=["navigate", "open", "new_tab", "run"])
@pytest.mark.parametrize("url", [
    ACTING, "https://shop.example/wp-admin/post.php?action=trash&_wpnonce=1", "https:\\\\shop.example\\orders",
    "https:shop.example/orders/7/delete", "https://shop.example/orders/7/de\nlete",
    "https://shop.example\\orders\\7\\delete", "http\ns:hooks.zapier.com/hooks/catch/1/abc",
    # The browser resolves these to an address that acts.
    f"{ACTING}/.", f"{ACTING}/%2e", f"{ACTING}/x/..", f"{ACTING}/x/%2E.", "https://api.example/docs/../bot1/sendMessage",
    "https://api.example/../docs/../../bot1/sendMessage", "https://shop.example/orders/7/%64elete",
])
async def test_an_address_that_says_it_changes_something_asks_however_it_is_opened(opening, url, elicit_answers, fake_jev):
    host, session = session_on(page_with(el("button", "Comment")))
    elicit_answers.answers[:] = ["cancel"]
    result = await browser_tool.handle_browser(session, opening(url))
    assert result.reason == "browser_step_not_approved" and opened(host) == []
    [request] = elicit_answers.requests
    assert "It opens this address, which says that it changes something:\n\n```\n" in request.prompt
    assert "It may" not in request.prompt and request.summary.startswith("open an address on ")
    # A declined address isn't asked again, however it is opened.
    for again in OPENINGS:
        assert (await browser_tool.handle_browser(session, again(url))).reason == "browser_step_not_approved"
    assert len(elicit_answers.requests) == 1 and opened(host) == []


@pytest.mark.parametrize("opening", OPENINGS, ids=["navigate", "open", "new_tab", "run"])
async def test_an_approved_address_opens_and_a_plain_one_never_asks(opening, elicit_answers, fake_jev):
    fake_jev.queue += [jev_answers("done"), jev_answers("done")]
    host, session = session_on(page_with(el("button", "Comment")))
    elicit_answers.answers[:] = ["approve"]
    await browser_tool.handle_browser(session, opening(ACTING))
    assert opened(host) == [ACTING] and len(elicit_answers.requests) == 1
    for plain in (
        ELSEWHERE, "https://docs.example/api/methods/sendMessage", "https://shop.example/orders?action=edit",
        "https://grep.example/search?q=\\d+", "https://shop.example/orders/7/delete/../..", "https://code.example/guide/../docs/sendMessage",
    ):
        host, session = session_on(page_with(el("button", "Comment")))
        await browser_tool.handle_browser(session, opening(plain))
        assert opened(host) == [plain] and len(elicit_answers.requests) == 1


async def test_with_the_setting_off_no_address_asks(elicit_answers, fake_jev):
    fake_jev.queue += [jev_answers("done")]
    for opening in OPENINGS:
        host, session = session_on(page_with(), config=asks_every_control(ask_every_control=False))
        await browser_tool.handle_browser(session, opening(ACTING))
        assert opened(host) == [ACTING] and elicit_answers.requests == []


async def test_a_reload_of_an_acting_address_asks(elicit_answers):
    assert await cards_for(page_with(url=ACTING), {"action": "reload"}, elicit_answers) == 1


async def test_a_link_that_acts_shows_its_whole_address(elicit_answers):
    page = page_with(el("link", "Order 7", href=ACTING), el("link", "Order 8", href=ELSEWHERE))
    prompt = (await card_for(page, {"action": "click", "element": 1}, elicit_answers)).prompt
    assert f"It opens this address, which says that it changes something:\n\n```\n{ACTING}\n```" in prompt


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


async def test_a_declined_step_is_remembered_by_what_it_acts_on_and_not_by_its_number(elicit_answers):
    host, session = session_on(page_with(el("button", "Close"), el("button", "Comment")))
    elicit_answers.answers[:] = ["cancel", "cancel"]
    await act(session, action="click", element=1)
    # The page loads again, and its numbers name other controls.
    host.pages = [page_with(el("button", "Next"), el("button", "Comment"), el("button", "Close"))]
    await browser_tool.handle_browser(session, {"action": "page"})
    result = await act(session, action="click", element=3)
    assert "when it was asked earlier in this turn" in result.content and len(elicit_answers.requests) == 1
    result = await act(session, action="click", element=1)
    assert "earlier in this turn" not in result.content and len(elicit_answers.requests) == 2
    assert host.posted("/action") == []


async def test_a_declined_step_says_nothing_about_the_same_button_of_another_item(elicit_answers):
    page = page_with(el("button", "Delete"), el("button", "Delete"))
    host, session = session_on(page)
    host.inspects = [beside_it("Ada", 1), beside_it("Bo", 2)]
    for number in (1, 2):
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=number)
    assert len(elicit_answers.requests) == 2
    # The next item of a queue has the same button in the same place.
    host, session = session_on(page_with(el("button", "Delete")))
    host.inspects = [beside_it("Ada", 1), beside_it("Bo", 1)]
    elicit_answers.requests.clear()
    for _ in range(2):
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 2
    # With no words to tell them apart, the page's own place for them does.
    sections = [{"id": 1, "title": "Invoices"}, {"id": 2, "title": "Refunds"}]
    host, session = session_on(page_with(el("button", "Delete", section=1), sections=sections))
    elicit_answers.requests.clear()
    for section in (1, 1, 2):
        host.pages = [page_with(el("button", "Delete", section=section), sections=sections)]
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 2
    # So does their order in its list.
    host, session = session_on(page)
    elicit_answers.requests.clear()
    for number in (1, 2):
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=number)
    assert len(elicit_answers.requests) == 2


def named_by_a_button(name: str) -> dict:
    """What inspect answers for a "Delete" in an item that a button names."""
    return {
        "url": PULL_URL, "html": f'<ul><li><button n="7">{name}</button><button n="1">Delete</button></li></ul>',
        "elements": [{"id": 7, **el("button", name)}, {"id": 1, **el("button", "Delete")}],
    }


async def test_a_declined_step_says_nothing_about_the_next_item_a_button_names(elicit_answers):
    host, session = session_on(page_with(el("button", "Delete")))
    host.inspects = [named_by_a_button(name) for name in ("Chat about taxes", "Wedding plans", "Chat about taxes")]
    for _ in range(3):
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 2


DELETES = [{"id": number, **el("button", "Delete")} for number in (1, 2, 3)]
#: The same after a scroll: what is on the screen comes first.
SCROLLED = [*DELETES[1:], {**DELETES[0], "offscreen": True}]


@pytest.mark.parametrize("words", [
    lambda number: beside_it(f"Invoice {number}", number),
    # The browser reads no words, or only another button's.
    lambda number: httpx.Response(404, json={"error": "not_found", "message": "no such route"}),
    lambda number: {
        "url": PULL_URL, "html": f'<div><button n="9">Edit</button><button n="{number}">Delete</button></div>',
        "elements": [{"id": 9, **el("button", "Edit")}, {"id": number, **el("button", "Delete")}],
    },
], ids=["named", "nothing", "a button"])
async def test_a_scroll_does_not_mix_up_declined_buttons_that_read_the_same(words, elicit_answers):
    host, session = session_on(page_with(*DELETES))
    host.inspects = [words(2), words(2), words(3)]
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=2)
    host.pages = [page_with(*SCROLLED)]
    result = await act(session, action="click", element=2)
    assert "earlier in this turn" in result.content and len(elicit_answers.requests) == 1
    elicit_answers.answers[:] = ["cancel"]
    result = await act(session, action="click", element=3)
    assert "earlier in this turn" not in result.content and len(elicit_answers.requests) == 2


@pytest.mark.parametrize("words", ["Untitled", "1"])
async def test_a_declined_button_says_nothing_about_another_row_with_the_same_words(words, elicit_answers):
    host, session = session_on(page_with(*DELETES[:2]))
    for number, cards in ((1, 1), (2, 2), (2, 2), (1, 2)):
        # The second read is of the other row, where it was declined: it still stands.
        host.inspects = [beside_it(words, number), beside_it(words, 3 - number)]
        elicit_answers.answers[:] = ["cancel"]
        await act(session, action="click", element=number)
        assert len(elicit_answers.requests) == cards
    # Where the browser can't read the declined row again, it still stands by its name.
    for rows, cards in ((DELETES[:2], 2), (DELETES[1:2], 1)):
        host, session = session_on(page_with(*DELETES[:1]))
        host.inspects = [beside_it(words, 1), beside_it(words, 2)]
        elicit_answers.requests.clear()
        for number, page in ((1, DELETES[:2]), (2, rows)):
            host.pages = [page_with(*page)]
            elicit_answers.answers[:] = ["cancel"]
            await act(session, action="click", element=number)
        # Once its number is gone, the words are all there is to tell it by.
        assert len(elicit_answers.requests) == cards


async def test_a_declined_row_that_a_reload_numbers_anew_stays_declined(elicit_answers):
    host, session = session_on(page_with(*DELETES[:2]))
    host.inspects = [beside_it("Invoice 2", 2), beside_it("Invoice 2", 3), beside_it("Invoice 1", 2)]
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=2)
    # A new row above it: its old number is another row's.
    host.pages = [page_with(*DELETES)]
    result = await act(session, action="click", element=3)
    assert "earlier in this turn" in result.content and len(elicit_answers.requests) == 1


async def test_a_declined_button_of_a_named_item_stays_declined_when_the_items_above_it_go(elicit_answers):
    host, session = session_on(page_with(*DELETES))
    host.inspects = [beside_it("Invoice 2", 2)] * 2
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=2)
    host.pages = [page_with(*DELETES[1:])]
    await act(session, action="click", element=2)
    assert len(elicit_answers.requests) == 1


async def test_a_declined_button_stays_declined_once_the_page_says_its_place(elicit_answers):
    # A host says it only while the button is off the screen.
    host, session = session_on(page_with(el("button", "Delete")))
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=1)
    host.pages = [page_with(el("button", "Delete", section=1), sections=[{"id": 1, "title": "Invoices"}])]
    await act(session, action="click", element=1)
    assert len(elicit_answers.requests) == 1


async def test_a_timer_beside_a_declined_button_does_not_make_it_another_step(elicit_answers, monkeypatch):
    monkeypatch.setattr(browser_tool, "COUNTS_AGAIN_S", 0)

    async def cards(*beside: str) -> int:
        host, session = session_on(page_with(el("button", "Place bid")))
        host.inspects = [beside_it(said, 1, name="Place bid") for said in beside]
        elicit_answers.requests.clear()
        while host.inspects:
            elicit_answers.answers[:] = ["cancel"]
            result = await act(session, action="click", element=1)
            assert result.reason == "browser_step_not_approved"
        assert host.posted("/action") == []
        return len(elicit_answers.requests)

    # Each later try reads the running timer twice.
    assert await cards("Lamp, ends in 1:10", "Lamp, ends in 1:04", "Lamp, ends in 1:03", "Lamp, ends in 0:58", "Lamp, ends in 0:57") == 1
    # The next item's number stands still, and each item keeps its own answer.
    assert await cards("Lot 41", "Lot 42", "Lot 42", "Lot 41", "Lot 42") == 2
    assert await cards("Lot 7, ends in 1:10", "Lot 8, ends in 1:04", "Lot 8, ends in 1:03") == 2


WEB = {"base_url": BASE, "token": None}


class WebHost(FakeHost):
    """A web browser that reads what a step lands on by itself: the element in
    focus for a key press that names none, and what is at a point, which is
    nothing it holds here."""

    def hold(self, body: dict) -> httpx.Response | None:
        if "x" in body:
            return None
        focused = next((it["id"] for it in self.shown["elements"] if it.get("focused")), None)
        names_none = body["action"] == "press" and body.get("element") is None and focused is not None
        return super().hold({**body, "element": focused} if names_none else body)


SUBMIT = el("button", "Submit order")


@pytest.mark.parametrize(("elements", "step", "held"), [
    ([el("combobox", "Search members", focused=True), el("option", "Ada")], {"action": "press", "key": "Enter"}, False),
    *[([el("textbox", "Status message", focused=True)], {"action": "press", "key": key}, False) for key in ("a", "Delete", "Backspace")],
    ([{**SUBMIT, "focused": True}], {"action": "press", "key": "Enter"}, True),
    # The point can be on another control than the element the step also names.
    ([SUBMIT], {"action": "click", "element": 1, "x": 5, "y": 6}, False),
])
async def test_a_step_the_web_browser_reads_for_itself_shows_one_card(elements, step, held, elicit_answers):
    for answer in ("cancel", "approve"):
        host = WebHost(pages=[page_with(*elements)])
        session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control(**WEB))
        elicit_answers.requests.clear()
        elicit_answers.answers[:] = [answer]
        await act(session, **step)
        assert len(elicit_answers.requests) == 1
        # The tool asks before it sends a step the browser doesn't hold.
        assert len(host.posted("/action")) == int(held) + int(answer == "approve")


def test_which_steps_the_web_browser_is_known_to_hold():
    _, session = session_on(page_with(), config=asks_every_control(**WEB))
    page = Page.model_validate(page_with(el("button", "Continue")))
    state = browser_tool._state(session)
    assert browser_tool._browser_asks(session, state, CLICK_DELETE, page) is False
    state.redirect = (CONSENT, page.url)
    assert browser_tool._browser_asks(session, state, CLICK_DELETE, page) is True
    # It reads fewer selects as an action than the list here does.
    page = Page.model_validate(page_with(el("combobox", "Delete messages", options=["All"])))
    pick = {"action": "select", "element": 1, "value": "All"}
    assert browser_tool._hold_of(state, pick, page) == "commit" and browser_tool._browser_asks(session, state, pick, page) is False


async def test_a_key_with_nothing_listed_in_focus_asks_before_it_goes_to_the_web_browser(elicit_answers):
    host = WebHost(pages=[page_with(el("button", "Comment"))])
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control(**WEB))
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="press", key="Enter")
    assert len(elicit_answers.requests) == 1 and host.posted("/action") == []


@pytest.mark.parametrize("step", [
    {"action": "click", "element": 1},
    {"action": "press", "element": 1, "key": "Enter"},
    {"action": "type", "element": 2, "text": "LGTM", "submit": True},
])
async def test_a_step_the_web_browser_holds_shows_one_card(step, elicit_answers):
    page = page_with(SUBMIT, el("textbox", "Note"))
    for answer, runs in (("approve", 1), ("cancel", 0)):
        host, session = session_on(page, config=asks_every_control(**WEB))
        assert host.holds
        elicit_answers.requests.clear()
        elicit_answers.answers[:] = [answer]
        await act(session, **step)
        [request] = elicit_answers.requests
        assert [option.label for option in request.options] == ["Allow", "Don't allow"]
        assert request.prompt.startswith("**Allow this browser step?**")
        # The web app records the approval by the held step's id.
        assert elicit_answers.ids[-1] == f"browser:approve:{SID}:pa-1"
        # The held step, and the one resend that carries its approval.
        assert [body.get("pending_id") for body in host.posted("/action")] == [None, "pa-1"][:1 + runs]
    result = await act(session, **step)
    assert result.reason == "browser_step_not_approved"
    assert len(elicit_answers.requests) == 1 and len(host.posted("/action")) == 1


async def test_a_declined_card_of_the_web_browsers_own_is_not_asked_again(elicit_answers):
    # It holds a click by position only once it runs, by what it lands on.
    host, session = session_on(page_with(el("button", "Submit order")), config=asks_every_control(**WEB))
    elicit_answers.answers[:] = ["approve", "cancel"]
    for _ in range(2):
        result = await act(session, action="click", x=5, y=5)
        assert result.reason == "browser_step_not_approved"
    assert len(elicit_answers.requests) == 2 and len(host.posted("/action")) == 1


async def test_the_card_for_a_held_step_says_what_the_web_browser_reads(elicit_answers):
    host, session = session_on(page_with(el("button", "Submit order")), config=asks_every_control(**WEB))
    for names, line in ((["Submit order"], False), (["Pay 42 euros"], True)):
        host.held = {"kind": "commit", "action": "click", "names": names, "url": ELSEWHERE}
        elicit_answers.answers[:] = ["approve"]
        await act(session, action="click", element=1)
        assert f"```\n{ELSEWHERE}\n" in elicit_answers.requests[-1].prompt
        assert ('which the browser reads as a step on "Pay 42 euros"' in elicit_answers.requests[-1].prompt) is line


async def test_an_approval_of_a_held_step_covers_the_page_its_card_showed(elicit_answers):
    page = page_with(el("button", "Submit order"), {**FORM_FIELD, "value": "LGTM"})
    changed = page_with(el("button", "Submit order"), {**FORM_FIELD, "value": "Ship it"})
    host = FakeHost(pages=[page, changed])
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control(**WEB))
    elicit_answers.answers[:] = ["approve"]
    result = await act(session, action="click", element=1)
    assert result.reason == "browser_stale_element"
    assert [body.get("pending_id") for body in host.posted("/action")] == [None]


@pytest.mark.parametrize(("risky", "cards"), [(0.9, 1), (0.1, 0)])
async def test_a_free_step_jev_rates_risky_still_asks(risky, cards, elicit_answers, fake_jev):
    host, session = session_on(page_with(el("link", "Commits", **PLAIN_LINK)))
    fake_jev.queue += [jev_answers("click", target="e1", risky=risky), jev_answers("done")]
    elicit_answers.answers[:] = ["cancel"]
    await browser_tool.handle_browser(session, {"action": "run", "goal": "Read the commits"})
    assert len(elicit_answers.requests) == cards
    assert len(host.posted("/action")) == 1 - cards


async def test_a_free_step_the_user_declined_stays_declined(elicit_answers, fake_jev):
    host, session = session_on(page_with(el("link", "Commits", **PLAIN_LINK), el("link", "Files", **PLAIN_LINK)))
    fake_jev.queue += [jev_answers("click", target="e1", risky=0.9)]
    elicit_answers.answers[:] = ["cancel"]
    await browser_tool.handle_browser(session, {"action": "run", "goal": "Read the commits"})
    result = await act(session, action="click", element=1)
    assert result.reason == "browser_step_not_approved" and host.posted("/action") == []
    # Another free step still runs with no card.
    await act(session, action="click", element=2)
    assert len(elicit_answers.requests) == 1 and len(host.posted("/action")) == 1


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


async def card_for(page: dict, step: dict, elicit_answers, *, before: tuple[dict, ...] = (), inspects: tuple = ()):
    """The card ``step`` shows on ``page``, after the ``before`` steps ran."""
    elicit_answers.requests.clear()
    host, session = session_on(page)
    host.inspects = list(inspects)
    for earlier in before:
        elicit_answers.answers[:] = ["approve"]
        await act(session, **earlier)
    elicit_answers.requests.clear()
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **step)
    [request] = elicit_answers.requests
    return request


def beside_it(words: str, number: int, *, role: str = "button", name: str = "Delete", **more) -> dict:
    """What inspect answers for a control in a row with ``words``, above
    another row with the same control."""
    rows = "".join(f'<tr><td>{said}</td><td><button n="{n}">{name}</button></td></tr>' for said, n in ((words, number), ("Zoe", 900)))
    return {
        "url": PULL_URL, "html": f"<table>{rows}</table>",
        "elements": [{"id": number, **el(role, name, **more)}, {"id": 900, **el(role, name)}],
    }


CLICK_COMMENT = {"action": "click", "element": 2}


async def test_the_card_names_the_page_the_step_and_the_text_it_sends(elicit_answers):
    page = page_with({**FORM_FIELD, "value": "Looks good to me"}, el("button", "Comment"))
    request = await card_for(page, CLICK_COMMENT, elicit_answers)
    assert request.prompt == (
        "**Allow this browser step?**\n\n"
        "This step may change something on this site, or send something to it:\n\n"
        f"```\n{PULL_URL}\nclick button \"Comment\"\n```\n\n"
        "This card can't name what is beside it on the page.\n\n"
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


PREVIEWED = {"id": 1, **FORM_FIELD, "value": "LGTM", "form": 1}


class StepHost(FakeHost):
    """A host whose page reads as the next of ``after`` once a step ran."""

    after: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/action") and len(self.after) > 0:
            self.pages = [self.after.pop(0)]
        return super().handler(request)


async def after_steps(pages: list[dict], elicit_answers, *steps: dict, later: dict | None = None) -> str:
    """The card of the last of ``steps``, each approved before it, where the
    page reads as ``pages`` say: one before the first step, one after each,
    and as ``later`` by the time of the last one."""
    host = StepHost(pages=pages[:1])
    host.after = pages[1:]
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control())
    for step in steps[:-1]:
        elicit_answers.answers[:] = ["approve"]
        await act(session, **step)
    assert host.after == []
    host.pages = [later or host.pages[0]]
    elicit_answers.requests.clear()
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **steps[-1])
    return elicit_answers.requests[-1].prompt


TYPE_COMMENT = {"action": "type", "element": 1, "text": "LGTM"}
UNLISTED = 'It may send the text typed earlier into `textbox "Comment"`, which the page doesn\'t list now:\n\n```\nLGTM\n```'


@pytest.mark.parametrize("preview", [
    el("tab", "Preview"), el("button", "Preview", form=1), el("button", "Preview"),
    # A name that acts, on something else than the text.
    el("button", "Edit labels"), el("button", "Set reviewers"),
])
async def test_a_text_the_page_hides_after_the_typing_is_on_the_card(preview, elicit_answers):
    comment = {"id": 3, **el("button", "Comment", form=1)}
    written = page_with(PREVIEWED, preview, comment)
    hidden = {**written, "elements": written["elements"][1:]}
    prompt = await after_steps([written, written, hidden], elicit_answers, TYPE_COMMENT, CLICK_COMMENT, {"action": "click", "element": 3})
    assert UNLISTED in prompt
    # A host that names no form says nothing against it either.
    formless = [{**page, "elements": [{k: v for k, v in it.items() if k != "form"} for it in page["elements"]]} for page in (written, hidden)]
    prompt = await after_steps([formless[0], *formless], elicit_answers, TYPE_COMMENT, CLICK_COMMENT, {"action": "click", "element": 3})
    assert UNLISTED in prompt
    # On another address it is another page's text.
    elsewhere = {**hidden, "url": ELSEWHERE}
    prompt = await after_steps([written, written, elsewhere], elicit_answers, TYPE_COMMENT, CLICK_COMMENT, {"action": "click", "element": 3})
    assert "LGTM" not in prompt


SEND = {"action": "click", "element": 2}
MERGE = {"action": "click", "element": 9}


@pytest.mark.parametrize(("send", "form"), [
    (SEND, {"form": 1}), ({"action": "press", "element": 2, "key": "Enter"}, {"form": 1}),
    ({"action": "press", "element": 1, "key": "Enter"}, {}), ({**TYPE_COMMENT, "submit": True}, {}),
])
@pytest.mark.parametrize("left", ["empty", "gone"])
async def test_a_text_a_step_sent_is_not_on_the_next_card(send, form, left, elicit_answers):
    field, comment, merge = {"id": 1, **FORM_FIELD, "value": "LGTM", **form}, {"id": 2, **el("button", "Comment", **form)}, {"id": 9, **el("button", "Merge")}
    written = page_with(field, comment, merge)
    sent = page_with({**field, "value": ""}, comment, merge) if left == "empty" else page_with(merge)
    assert "LGTM" not in await after_steps([written, written, sent], elicit_answers, TYPE_COMMENT, send, MERGE)
    # A site can empty the field, or close its window, some time after the step.
    assert "LGTM" not in await after_steps([written, written, written], elicit_answers, TYPE_COMMENT, send, MERGE, later=sent)
    for between in ({"action": "scroll", "direction": "down"}, {"action": "navigate", "url": f"{PULL_URL}#files"}):
        assert "LGTM" not in await after_steps([written, written, written, sent], elicit_answers, TYPE_COMMENT, send, between, MERGE)


async def test_with_no_form_a_text_stays_on_the_card_until_the_page_shows_its_field_empty(elicit_answers):
    comment, merge = {"id": 2, **el("button", "Comment")}, {"id": 9, **el("button", "Merge")}
    written, empty = (page_with({"id": 1, **FORM_FIELD, "value": value}, comment, merge) for value in ("LGTM", ""))
    assert "LGTM" not in await after_steps([written, written, empty], elicit_answers, TYPE_COMMENT, SEND, MERGE)
    assert UNLISTED in await after_steps([written, written, page_with(merge)], elicit_answers, TYPE_COMMENT, SEND, MERGE)


async def test_enter_in_one_field_sends_the_others_of_its_form(elicit_answers):
    title, merge = {"id": 2, **el("textbox", "Title", value="Cart", form=1)}, {"id": 9, **el("button", "Merge")}
    enter = {"action": "press", "element": 2, "key": "Enter"}
    for field, sent in ((PREVIEWED, True), ({**PREVIEWED, "form": 2}, False)):
        pages = [page_with(field, title, merge)] * 2 + [page_with(merge)]
        assert ("LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, enter, MERGE)) is sent


async def test_a_text_typed_before_a_link_left_the_page_is_not_on_its_cards_again(elicit_answers):
    link, merge = {"id": 2, **el("link", "Commits", **PLAIN_LINK)}, {"id": 9, **el("button", "Merge")}
    pages = [page_with(PREVIEWED, link, merge)] * 2 + [page_with(merge, url=ELSEWHERE)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, MERGE, later=page_with(merge))


async def test_a_text_the_site_cleared_is_gone_whatever_the_button_was_called(elicit_answers):
    go, merge = {"id": 2, **el("button", "Go", form=1)}, {"id": 9, **el("button", "Merge")}
    pages = [page_with({**PREVIEWED, "value": value}, go, merge) for value in ("LGTM", "LGTM", "")]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, MERGE, later=page_with(merge))


@pytest.mark.parametrize("form", [{"form": 2}, {}])
async def test_a_text_the_step_was_no_button_for_stays_on_the_card(form, elicit_answers):
    other = {"id": 2, **el("button", "Attach a file, then save", **form)}
    merge = {"id": 9, **el("button", "Merge")}
    written = page_with({**PREVIEWED}, other, merge)
    hidden = page_with(other, merge)
    assert UNLISTED in await after_steps([written, written, hidden], elicit_answers, TYPE_COMMENT, SEND, MERGE)


async def test_a_text_saved_and_then_hidden_is_on_the_card_again(elicit_answers):
    save, preview, merge = {"id": 2, **el("button", "Save draft", form=1)}, {"id": 3, **el("tab", "Preview")}, {"id": 9, **el("button", "Merge")}
    written = page_with(PREVIEWED, save, preview, merge)
    hidden = page_with(save, preview, merge)
    prompt = await after_steps([written, written, written, hidden], elicit_answers, TYPE_COMMENT, SEND, {"action": "click", "element": 3}, MERGE)
    assert UNLISTED in prompt


WIZARD_FIELD = {"id": 1, **el("textbox", "Message to the seller", in_form=True, form=1, value="LGTM")}
ADDRESS = {"id": 3, **el("textbox", "Address", in_form=True, form=1)}
PLACE_ORDER = {"id": 4, **el("button", "Place order", form=1)}
CLICK_PLACE_ORDER = {"action": "click", "element": 4}
EARLIER = 'It may send the text typed earlier into `textbox "Message to the seller"`, which the page doesn\'t list now:\n\n```\nLGTM\n```'


@pytest.mark.parametrize("button", ["Continue", "Save and continue", "Continue to payment", "Apply", "Speichern und weiter"])
@pytest.mark.parametrize("move_on", [
    SEND, {"action": "press", "element": 1, "key": "Enter"}, {"action": "type", "element": 1, "text": "LGTM", "submit": True},
], ids=["button", "enter", "submit"])
async def test_the_last_card_of_a_form_in_parts_lists_the_earlier_parts_text(move_on, button, elicit_answers):
    first = page_with(WIZARD_FIELD, {"id": 2, **el("button", button, form=1)}, {"id": 9, **el("tab", "Help")})
    last = page_with(ADDRESS, PLACE_ORDER, {"id": 9, **el("tab", "Help")})
    assert EARLIER in await after_steps([first, first, last], elicit_answers, TYPE_COMMENT, move_on, CLICK_PLACE_ORDER)
    # The site can draw the next part some time after the step, and other steps can come first.
    assert EARLIER in await after_steps([first] * 3, elicit_answers, TYPE_COMMENT, move_on, CLICK_PLACE_ORDER, later=last)
    fill = {"action": "type", "element": 3, "text": "Main St 1"}
    for between in (fill, {"action": "click", "element": 9}, {"action": "scroll", "direction": "down"}):
        assert EARLIER in await after_steps([first, first, last, last], elicit_answers, TYPE_COMMENT, move_on, between, CLICK_PLACE_ORDER)
    loading = page_with({"id": 9, **el("tab", "Help")})
    assert EARLIER in await after_steps([first, first, loading, last], elicit_answers, TYPE_COMMENT, move_on, {"action": "wait"}, CLICK_PLACE_ORDER)


async def test_a_text_is_still_listed_when_the_part_after_the_next_is_outside_the_form(elicit_answers):
    first = page_with(WIZARD_FIELD, {"id": 2, **el("button", "Save and continue", form=1)})
    second = page_with(ADDRESS, {"id": 5, **el("button", "Save and continue", form=1)})
    review = page_with({"id": 4, **el("button", "Place order")})
    pages, on = [first, first, second, review], {"action": "click", "element": 5}
    assert EARLIER in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, on, CLICK_PLACE_ORDER)


@pytest.mark.parametrize("move_on", [
    SEND, {"action": "press", "element": 1, "key": "Enter"}, {"action": "type", "element": 1, "text": "LGTM", "submit": True},
], ids=["button", "enter", "submit"])
async def test_a_part_of_a_form_the_browser_does_not_name_keeps_its_text_too(move_on, elicit_answers):
    def formless(*elements: dict) -> dict:
        return page_with(*({**element, "form": None} for element in elements))

    first = formless(WIZARD_FIELD, {"id": 2, **el("button", "Save and continue")}, {"id": 9, **el("button", "Merge")})
    last = formless(ADDRESS, PLACE_ORDER, {"id": 9, **el("button", "Merge")})
    assert EARLIER in await after_steps([first, first, last], elicit_answers, TYPE_COMMENT, move_on, CLICK_PLACE_ORDER)
    if move_on is not SEND:
        # Enter sent it, and a button that was there before is no next part.
        assert "LGTM" not in await after_steps([first, first, last], elicit_answers, TYPE_COMMENT, move_on, MERGE)


async def test_the_next_part_can_have_the_same_button_under_another_name(elicit_answers):
    first = page_with(WIZARD_FIELD, {"id": 4, **el("button", "Save and continue", form=1)})
    prompt = await after_steps([first, first, page_with(PLACE_ORDER)], elicit_answers, TYPE_COMMENT, CLICK_PLACE_ORDER, CLICK_PLACE_ORDER)
    assert EARLIER in prompt


@pytest.mark.parametrize("left", [
    # What the sent comment brought with it: a button outside a form, and one of a form that is another step's.
    [{"id": 9, **el("button", "Reply")}],
    [{"id": 7, **el("button", "Add a reaction", form=1)}, {"id": 9, **el("button", "Merge")}],
    # A form that was there all along.
    [{"id": 8, **el("button", "Merge", form=1)}],
])
async def test_a_sent_text_is_not_on_the_card_of_a_step_outside_its_form(left, elicit_answers):
    written = page_with(PREVIEWED, {"id": 2, **el("button", "Comment", form=1)}, {"id": 8, **el("button", "Merge", form=2)})
    step = {"action": "click", "element": left[-1]["id"]}
    assert "LGTM" not in await after_steps([written, written, page_with(*left)], elicit_answers, TYPE_COMMENT, SEND, step)


RESOLVE = {"id": 4, **el("button", "Resolve conversation", form=1)}
CLICK_RESOLVE = {"action": "click", "element": 4}
CONFIRM = {"id": 6, **el("button", "Confirm merge", form=2)}


async def test_a_sent_text_is_not_on_the_card_of_what_another_step_opened(elicit_answers):
    # The new thread brings a button in a form of its own, which stays on the page.
    merge = {"id": 9, **el("button", "Merge")}
    written = page_with(PREVIEWED, {"id": 2, **el("button", "Add comment", form=1)}, merge)
    posted, confirm = page_with(RESOLVE, merge), {"action": "click", "element": 6}
    pages = [written, written, posted, page_with(RESOLVE, CONFIRM)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, MERGE, confirm)
    # Once that button ran, only what the page draws then can be a next part.
    settled = page_with({**RESOLVE, "name": "Reopen"}, merge)
    assert "LGTM" not in await after_steps([written, written, posted, settled], elicit_answers, TYPE_COMMENT, SEND, CLICK_RESOLVE, MERGE)
    pages = [written, written, posted, page_with(merge), page_with(merge, CONFIRM)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, CLICK_RESOLVE, MERGE, confirm)
    # So it is where the browser names no form.
    pages = [{**page, "elements": [{**it, "form": None} for it in page["elements"]]} for page in (written, written, posted, settled)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, {**TYPE_COMMENT, "submit": True}, CLICK_RESOLVE, MERGE)


SAVE_AND_CONTINUE = {"id": 2, **el("button", "Save and continue", form=1)}


@pytest.mark.parametrize(("other", "after_sending", "between"), [
    # A step on something that was there before.
    ({"id": 9, **el("button", "Accept cookies")}, [ADDRESS, PLACE_ORDER], MERGE),
    # A tab that opens the next part.
    ({"id": 9, **el("tab", "Shipping")}, [{"id": 5, **el("button", "Back", form=1)}], MERGE),
    # A button of that part, which sends something else first.
    ({"id": 9, **el("tab", "Help")}, [ADDRESS, PLACE_ORDER, {"id": 5, **el("button", "Apply coupon", form=1)}], {"action": "click", "element": 5}),
    # Text for that part, whose button is in another form.
    ({"id": 9, **el("tab", "Help")}, [ADDRESS, {**PLACE_ORDER, "form": 2}], {"action": "type", "element": 3, "text": "Main St 1"}),
    # A click at a point can be on that part too.
    ({"id": 9, **el("tab", "Help")}, [ADDRESS, PLACE_ORDER], {"action": "click", "x": 5, "y": 5}),
])
async def test_the_next_part_still_lists_the_text_after_a_step_between(other, after_sending, between, elicit_answers):
    first, last = page_with(WIZARD_FIELD, SAVE_AND_CONTINUE, other), page_with(ADDRESS, PLACE_ORDER, other)
    pages = [first, first, page_with(*after_sending, other), last]
    assert EARLIER in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, between, CLICK_PLACE_ORDER)
    # So it does where the browser names no form.
    pages = [{**page, "elements": [{**it, "form": None} for it in page["elements"]]} for page in pages]
    assert EARLIER in await after_steps(pages, elicit_answers, TYPE_COMMENT, {**TYPE_COMMENT, "submit": True}, between, CLICK_PLACE_ORDER)


COUPON, APPLY = {"id": 5, **el("textbox", "Coupon", in_form=True, form=1)}, {"id": 6, **el("button", "Apply", form=1)}


@pytest.mark.parametrize("between", [
    {"action": "click", "element": 6}, {"action": "press", "element": 5, "key": "Enter"},
    {"action": "type", "element": 5, "text": "SAVE10", "submit": True},
])
async def test_another_form_of_the_next_part_can_be_sent_first(between, elicit_answers):
    # A coupon, a newsletter or the site's search has a form of its own beside the order's.
    first = page_with(WIZARD_FIELD, SAVE_AND_CONTINUE)
    second = page_with(COUPON, APPLY, {**PLACE_ORDER, "form": 2})
    assert EARLIER in await after_steps([first, first, second, second], elicit_answers, TYPE_COMMENT, SEND, between, CLICK_PLACE_ORDER)


def pay(number: int, total: str) -> dict:
    return {"id": number, **el("button", f"Pay {total}", form=1)}


BACK = {"id": 7, **el("button", "Back", form=1)}


@pytest.mark.parametrize(("after_sending", "after_the_step", "listed"), [
    # The step changed the total, the button's number, or both, or its name.
    ([pay(4, "$40")], [pay(4, "$45")], True),
    ([pay(4, "$40")], [pay(14, "$40")], True),
    ([pay(4, "$40")], [pay(14, "$45")], True),
    ([pay(4, "$40")], [pay(4, "in parts")], True),
    # It opened the rest of a part that was there.
    ([BACK], [BACK, pay(4, "$40")], True),
    ([BACK], [BACK, {**pay(4, "$40"), "form": 2}], False),
    ([BACK], [pay(4, "$40")], False),
])
async def test_the_next_part_is_the_same_one_after_a_step_that_changes_its_button(after_sending, after_the_step, listed, elicit_answers):
    add = {"id": 9, **el("button", "Add gift wrap")}
    first = page_with(WIZARD_FIELD, SAVE_AND_CONTINUE, add)
    pages = [first, first, page_with(*after_sending, add), page_with(*after_the_step, add)]
    number = next(it["id"] for it in after_the_step if it["name"].startswith("Pay"))
    click = {"action": "click", "element": number}
    assert (EARLIER in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, MERGE, click)) is listed
    # Where the browser names no form, a new button is of the part only when it reads as one that was there.
    pages = [{**page, "elements": [{**it, "form": None} for it in page["elements"]]} for page in pages]
    prompt = await after_steps(pages, elicit_answers, TYPE_COMMENT, {**TYPE_COMMENT, "submit": True}, MERGE, click)
    assert (EARLIER in prompt) is (after_sending != [BACK])


async def test_a_button_the_page_draws_after_the_typing_sends_the_text(elicit_answers):
    merge = {"id": 9, **el("button", "Merge")}
    written, drawn = page_with(PREVIEWED, merge), page_with(PREVIEWED, {"id": 2, **el("button", "Comment", form=1)}, merge)
    steps = (TYPE_COMMENT, {"action": "scroll", "direction": "down"}, SEND, MERGE)
    assert "LGTM" not in await after_steps([written, written, drawn, page_with(merge)], elicit_answers, *steps)


async def test_a_sent_text_is_not_on_the_card_of_a_form_opened_later(elicit_answers):
    edit, save = {"id": 8, **el("button", "Edit title")}, {"id": 9, **el("button", "Save", form=1)}
    written = page_with(PREVIEWED, {"id": 2, **el("button", "Comment", form=1)}, edit)
    pages = [written, written, page_with(edit), page_with(edit, save)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, {"action": "click", "element": 8}, MERGE)


async def test_a_text_sent_from_its_preview_is_not_on_the_next_card(elicit_answers):
    preview, comment, merge = {"id": 3, **el("tab", "Preview")}, {"id": 2, **el("button", "Comment", form=1)}, {"id": 9, **el("button", "Merge")}
    written, hidden = page_with(PREVIEWED, preview, comment, merge), page_with(preview, comment, merge)
    show = {"action": "click", "element": 3}
    pages = [written, written, hidden, page_with(merge)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, show, SEND, MERGE)
    # Nor on that of a button the preview brought.
    resolve = {"id": 7, **el("button", "Resolve thread", form=1)}
    pages = [written, written, page_with(*hidden["elements"], resolve), page_with(resolve)]
    assert "LGTM" not in await after_steps(pages, elicit_answers, TYPE_COMMENT, show, SEND, {"action": "click", "element": 7})
    # A button that wasn't in its form sent something else.
    other = {"id": 8, **el("button", "Save labels", form=2)}
    pages = [page_with(*page["elements"], other) for page in (written, written, hidden, hidden)]
    assert UNLISTED in await after_steps(pages, elicit_answers, TYPE_COMMENT, show, {"action": "click", "element": 8}, SEND)


REDRAWN = {**PREVIEWED, "id": 11}


async def test_a_field_drawn_again_says_by_itself_what_it_holds(elicit_answers):
    tab, comment = {"id": 2, **el("tab", "Preview")}, {"id": 3, **el("button", "Comment", form=1)}
    click = {"action": "click", "element": 3}
    written, hidden = page_with(PREVIEWED, tab, comment), page_with(tab, comment)

    def again(text: str, **more) -> dict:
        return page_with({**REDRAWN, "value": text, **more}, tab, comment)

    prompt = await after_steps([written, written, hidden, again("LGTM")], elicit_answers, TYPE_COMMENT, SEND, SEND, click)
    assert prompt.count("LGTM") == 1 and "doesn't list" not in prompt
    # Its text can be written anew since.
    write = {"action": "type", "element": 11, "text": "Ship it"}
    pages = [written, written, hidden, again("LGTM"), again("Ship it")]
    prompt = await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, SEND, write, click)
    assert "Ship it" in prompt and "LGTM" not in prompt
    # Another thread's field has the same name, and the text still waits in its own form.
    for other in ({"form": 2}, {"form": None}):
        pages = [written, written, hidden, again("Ship it", **other)]
        assert UNLISTED in await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, SEND, click)
    formless = page_with({**REDRAWN, "value": "Ship it", "form": None}, tab, {**comment, "form": None})
    assert UNLISTED in await after_steps([written, written, hidden, formless], elicit_answers, TYPE_COMMENT, SEND, SEND, click)
    both = [page_with(*page["elements"], {**REDRAWN, "value": ""}) for page in (written, written, hidden)]
    assert UNLISTED in await after_steps(both, elicit_answers, TYPE_COMMENT, SEND, click)


async def test_a_sent_text_is_not_beside_the_next_one_in_a_new_form(elicit_answers):
    comment = {"id": 2, **el("button", "Comment", form=1)}
    written, again = page_with(PREVIEWED, comment), page_with({**REDRAWN, "value": "Ship it"}, {**comment, "id": 12})
    empty = page_with({**REDRAWN, "value": ""}, {**comment, "id": 12})
    write, click = {"action": "type", "element": 11, "text": "Ship it"}, {"action": "click", "element": 12}
    for pages, steps in (([written, written, again], ()), ([written, written, empty, again], (write,))):
        prompt = await after_steps(pages, elicit_answers, TYPE_COMMENT, SEND, *steps, click)
        assert "Ship it" in prompt and "LGTM" not in prompt


async def test_a_long_text_a_key_edited_is_on_the_card_by_its_start_once_the_page_hides_it(elicit_answers):
    preview, comment = {"id": 2, **el("tab", "Preview")}, {"id": 3, **el("button", "Comment", form=1)}
    written = page_with({**PREVIEWED, "value": LONG[:200]}, preview, comment)
    hidden = page_with(preview, comment)
    start = (
        'It may send the text typed earlier into `textbox "Comment"`, which the page doesn\'t list now. '
        f"The browser reported only its start:\n\n```\n{LONG[:200]}\n```"
    )
    typed, click = {"action": "type", "element": 1, "text": LONG}, {"action": "click", "element": 3}
    prompt = await after_steps([written, written, written, hidden], elicit_answers, typed, {"action": "press", "element": 1, "key": "Backspace"}, SEND, click)
    assert start in prompt and LONG not in prompt
    more = {"action": "type", "element": 1, "text": " More", "clear": False}
    assert start in await after_steps([written, written, hidden], elicit_answers, more, SEND, click)
    emptied = page_with({**PREVIEWED, "value": ""}, preview, comment)
    prompt = await after_steps([written, emptied], elicit_answers, more, click)
    assert "which reads as empty now, of which the browser reports only the start:" in prompt
    # The whole of a short one is known.
    short = page_with({**PREVIEWED, "value": "LGTM!"}, preview, comment)
    pages = [written, short, short, hidden]
    prompt = await after_steps(pages, elicit_answers, TYPE_COMMENT, {"action": "press", "element": 1, "key": "!"}, SEND, click)
    assert "which the page doesn't list now:\n\n```\nLGTM!\n```" in prompt
    # So is what was typed into a field that shows nothing, but for the key.
    unread = page_with({**PREVIEWED, "value": ""}, preview, comment)
    pages = [unread, unread, unread]
    prompt = await after_steps(pages, elicit_answers, TYPE_COMMENT, {"action": "press", "element": 1, "key": "!"}, click)
    assert "which reads as empty now:\n\n```\nLGTM\n```" in prompt


async def test_a_field_that_goes_as_the_tool_types_in_it_keeps_its_text(elicit_answers):
    comment = {"id": 3, **el("button", "Comment", form=1)}
    prompt = await after_steps([page_with(PREVIEWED, comment), page_with(comment)], elicit_answers, TYPE_COMMENT, {"action": "click", "element": 3})
    assert UNLISTED in prompt


async def test_a_key_leaves_the_text_of_the_other_fields(elicit_answers):
    title, body = {"id": 1, **FORM_FIELD, "value": LONG[:200]}, {"id": 2, **el("textbox", "Body", in_form=True, value="b")}
    page = page_with(title, body, el("button", "Comment", id=3))
    typed = {"action": "type", "element": 1, "text": LONG}
    prompt = await after_steps([page, page, page], elicit_answers, typed, {"action": "press", "element": 2, "key": "Backspace"}, {"action": "click", "element": 3})
    assert LONG in prompt and "only the start" not in prompt


LONG = "a" * 250


@pytest.mark.parametrize(("after", "kept"), [
    ((), True),
    (({"action": "press", "key": "Tab"},), True),
    (({"action": "scroll", "direction": "down"},), True),
    (({"action": "press", "element": 1, "key": "Backspace"},), False),
    (({"action": "navigate", "url": PULL_URL},), False),
    # Nothing is behind it: the page has the controls it had.
    (({"action": "back"},), True),
    (({"action": "reload"},), False),
    (({"action": "type", "element": 1, "text": "b", "clear": False},), True),
    # Enter can be a line break there, since the field still shows the text.
    (({"action": "type", "element": 1, "text": LONG, "submit": True},), True),
])
async def test_what_was_typed_is_kept_for_this_document_until_a_key_edits_it(after, kept, elicit_answers):
    page = page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment"))
    typed = {"action": "type", "element": 1, "text": LONG}
    request = await card_for(page, CLICK_COMMENT, elicit_answers, before=(typed, *after))
    assert (LONG in request.prompt) is kept
    assert ("only the start" in request.prompt) is not kept


@pytest.mark.parametrize("call", [
    {"action": "new_tab", "url": PULL_URL}, {"action": "open", "url": PULL_URL}, {"action": "hand_to_user", "reason": "Sign in"},
])
async def test_what_was_typed_goes_with_another_tab_address_or_a_hand_over(call, elicit_answers):
    host, session = session_on(page_with({**FORM_FIELD, "value": LONG[:200]}, el("button", "Comment")))
    await act(session, action="type", element=1, text=LONG)
    elicit_answers.answers[:] = ["done"] if call["action"] == "hand_to_user" else []
    await browser_tool.handle_browser(session, call)
    elicit_answers.answers[:] = ["cancel"]
    await act(session, action="click", element=2)
    assert "only the start" in elicit_answers.requests[-1].prompt


PREVIEW_TAB, SEND_IT = {"id": 2, **el("tab", "Preview")}, {"id": 3, **el("button", "Comment", form=1)}
CLICK_SEND_IT = {"action": "click", "element": 3}


REFUSED = "https://refused.example/"


class TabHost(StepHost):
    """A host that refuses one address, and whose user can close the tab they
    got the browser in."""

    closes_the_tab = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/action") and json.loads(request.content).get("url") == REFUSED:
            return httpx.Response(400, json={"error": "bad_request", "message": "that address can't be opened"})
        if request.url.path.endswith("/control") and request.method == "POST" and self.closes_the_tab:
            self.tabs = [{**self.tabs[0], "active": True}]
        return super().handler(request)


async def previewed(elicit_answers) -> tuple[TabHost, SimpleNamespace]:
    """A session whose page hides the comment the tool typed in tab t1."""
    host = TabHost(pages=[page_with(PREVIEWED, PREVIEW_TAB, SEND_IT)])
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control())
    await act(session, **TYPE_COMMENT)
    host.pages = [page_with(PREVIEW_TAB, SEND_IT)]
    await act(session, action="click", element=2)
    assert elicit_answers.requests == []
    return host, session


async def last_card(session, elicit_answers, **step) -> str:
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **step)
    return elicit_answers.requests[-1].prompt


@pytest.mark.parametrize("call", [
    {"action": "act", "step": {"action": "navigate", "url": f"{PULL_URL}#files"}},
    {"action": "open", "url": f"{PULL_URL}#files"}, {"action": "run", "goal": "Read it", "url": f"{PULL_URL}#files"},
    # A download, or an address the browser refuses.
    {"action": "act", "step": {"action": "navigate", "url": f"{PULL_URL}.diff"}}, {"action": "open", "url": f"{PULL_URL}.diff"},
    {"action": "act", "step": {"action": "navigate", "url": REFUSED}}, {"action": "open", "url": REFUSED},
    {"action": "act", "step": {"action": "forward"}}, {"action": "act", "step": {"action": "back"}},
])
async def test_what_was_typed_stays_while_the_page_does(call, elicit_answers, fake_jev):
    host, session = await previewed(elicit_answers)
    fake_jev.queue += [jev_answers("done")]
    result = await browser_tool.handle_browser(session, call)
    assert result.ok is (REFUSED not in json.dumps(call)) and elicit_answers.requests == []
    assert UNLISTED in await last_card(session, elicit_answers, **CLICK_SEND_IT)


@pytest.mark.parametrize(("call", "lands"), [
    ({"action": "act", "step": {"action": "reload"}}, {}),
    ({"action": "act", "step": {"action": "navigate", "url": PULL_URL}}, {}),
    ({"action": "open", "url": PULL_URL}, {}), ({"action": "run", "goal": "Read it", "url": PULL_URL}, {}),
    ({"action": "act", "step": {"action": "navigate", "url": f"{ELSEWHERE}#top"}}, {"url": f"{ELSEWHERE}#top"}),
    # Another document at the same address, as after a form was sent.
    ({"action": "act", "step": {"action": "back"}}, {"elements": [{"id": 12, **el("tab", "Preview")}, {"id": 13, **el("button", "Comment", form=1)}]}),
])
async def test_what_was_typed_goes_with_its_page(call, lands, elicit_answers, fake_jev):
    host, session = await previewed(elicit_answers)
    hidden = host.pages[0]
    host.after = [{**hidden, **lands}]
    fake_jev.queue += [jev_answers("done")]
    assert (await browser_tool.handle_browser(session, call)).ok and host.after == []
    host.pages = [hidden]
    assert "LGTM" not in await last_card(session, elicit_answers, **CLICK_SEND_IT)


async def test_a_reload_that_stays_one_forgets_what_was_typed(elicit_answers):
    host, session = await previewed(elicit_answers)
    host.pages = [{**host.pages[0], "url": f"{PULL_URL}#files"}]
    elicit_answers.answers[:] = ["approve"]
    await act(session, action="reload")
    assert host.posted("/action")[-1]["action"] == "reload"
    assert "LGTM" not in await last_card(session, elicit_answers, **CLICK_SEND_IT)


NEW_TAB = {"action": "new_tab", "url": ELSEWHERE}
HAND_OVER = {"action": "hand_to_user", "reason": "Sign in"}
CLOSE_TAB = {"action": "close_tab", "tab": "t2"}


@pytest.mark.parametrize("calls", [
    (NEW_TAB, {"action": "close_tab", "tab": "t2"}),
    (NEW_TAB, {"action": "switch_tab", "tab": "t1"}),
    # The other tab's own document goes, and no other.
    (NEW_TAB, {"action": "open", "url": PULL_URL}, {"action": "switch_tab", "tab": "t1"}),
    (NEW_TAB, {"action": "act", "step": {"action": "navigate", "url": PULL_URL}}, {"action": "close_tab", "tab": "t2"}),
    ({"action": "switch_tab", "tab": "t1"},),
    # The user had the browser in the other tab.
    (NEW_TAB, HAND_OVER, CLOSE_TAB),
    (NEW_TAB, HAND_OVER, {"action": "switch_tab", "tab": "t1"}),
])
async def test_what_was_typed_comes_back_with_its_tab(calls, elicit_answers):
    host, session = await previewed(elicit_answers)
    for call in calls:
        elicit_answers.answers[:] = ["done"] if call is HAND_OVER else []
        assert (await browser_tool.handle_browser(session, call)).ok
    assert UNLISTED in await last_card(session, elicit_answers, **CLICK_SEND_IT)


async def test_a_human_check_in_another_tab_leaves_what_was_typed(elicit_answers):
    host, session = await previewed(elicit_answers)
    hidden = host.pages[0]
    host.pages = [{
        "url": ELSEWHERE, "title": "Just a moment...", "text": "Verify you are human", "elements": [],
        "challenges": [{"host": "challenges.cloudflare.com", "kind": "cloudflare"}],
    }]
    elicit_answers.answers[:] = ["done"]
    assert "human check" in (await browser_tool.handle_browser(session, NEW_TAB)).content
    host.pages = [hidden]
    await browser_tool.handle_browser(session, CLOSE_TAB)
    assert UNLISTED in await last_card(session, elicit_answers, **CLICK_SEND_IT)


async def test_a_sign_in_tab_that_closes_during_a_hand_over_leaves_what_was_typed(elicit_answers):
    host, session = await previewed(elicit_answers)
    await browser_tool.handle_browser(session, NEW_TAB)
    host.closes_the_tab = True
    elicit_answers.answers[:] = ["done"]
    await browser_tool.handle_browser(session, HAND_OVER)
    assert [tab["id"] for tab in host.tabs] == ["t1"]
    assert UNLISTED in await last_card(session, elicit_answers, **CLICK_SEND_IT)
    # In the text's own tab the user can have changed it.
    elicit_answers.answers[:] = ["done"]
    await browser_tool.handle_browser(session, HAND_OVER)
    assert "LGTM" not in await last_card(session, elicit_answers, action="click", element=3, clicks=2)


async def test_what_was_typed_stays_with_its_tab_when_the_user_changes_tabs(elicit_answers):
    host, session = await previewed(elicit_answers)
    one = host.tabs[0]
    other = {**one, "id": "t2"}
    # The other tab shows the same address, and the user goes there and back by hand.
    host.tabs = [{**one, "active": False}, other]
    assert "LGTM" not in await last_card(session, elicit_answers, **CLICK_SEND_IT)
    await act(session, action="type", element=1, text="Ship it")
    assert {tab: list(typed) for tab, typed in session._browser_state.typed_in_tabs.items()} == {"t1": [1]}
    host.tabs = [one, {**other, "active": False}]
    prompt = await last_card(session, elicit_answers, action="click", element=3, clicks=2)
    assert UNLISTED in prompt and "Ship it" not in prompt
    # A closed tab takes its texts with it.
    host.tabs = [one]
    await last_card(session, elicit_answers, action="click", element=3, button="right")
    host.tabs = [{**other, "id": "t3"}]
    assert "LGTM" not in await last_card(session, elicit_answers, action="click", element=3, clicks=3)
    assert session._browser_state.typed_in_tabs == {}


@pytest.mark.parametrize(("step", "listed"), [({"action": "click", "element": 4}, True), (CLICK_SEND_IT, False)])
async def test_a_step_that_opens_a_tab_leaves_the_texts_it_did_not_send(step, listed, elicit_answers):
    host, session = await previewed(elicit_answers)
    host.pages = [page_with(PREVIEW_TAB, SEND_IT, {"id": 4, **el("link", "Commits", **PLAIN_LINK)})]
    host.opens_tab = {"id": "t2", "url": ELSEWHERE, "title": "Commits"}
    elicit_answers.answers[:] = [] if listed else ["approve"]
    result = await act(session, **step)
    assert "It opened new tab t2" in result.content
    await browser_tool.handle_browser(session, {"action": "close_tab", "tab": "t2"})
    assert (UNLISTED in await last_card(session, elicit_answers, action="click", element=3, clicks=2)) is listed


async def test_a_run_lists_the_texts_of_the_tab_it_acts_in(elicit_answers, fake_jev):
    host, session = await previewed(elicit_answers)
    host.tabs = [{**host.tabs[0], "active": False}, {**host.tabs[0], "id": "t2"}]
    for active, listed in (("t2", False), ("t1", True)):
        host.tabs = [{**tab, "active": tab["id"] == active} for tab in host.tabs]
        fake_jev.queue += [jev_answers("click", target="e3")]
        elicit_answers.answers[:] = [AskAnswer(status="timeout")]
        session._browser_state.refused.clear()
        await browser_tool.handle_browser(session, {"action": "run", "goal": "Comment"})
        assert (UNLISTED in elicit_answers.requests[-1].prompt) is listed


async def test_closing_the_browser_forgets_what_was_typed(elicit_answers):
    # The next browser numbers its tabs from t1 again.
    host, session = await previewed(elicit_answers)
    await browser_tool.handle_browser(session, NEW_TAB)
    await act(session, **TYPE_COMMENT)
    await browser_tool.handle_browser(session, {"action": "close"})
    host.tabs = host.tabs[:1]
    host.tabs[0]["active"] = True
    assert "LGTM" not in await last_card(session, elicit_answers, **CLICK_SEND_IT)


async def test_no_other_host_reads_the_tabs_for_a_step(elicit_answers):
    host, session = session_on(page_with(PREVIEWED, PREVIEW_TAB, SEND_IT), config=asks_every_control(ask_every_control=False))
    await act(session, **TYPE_COMMENT)
    await browser_tool.handle_browser(session, {"action": "open", "url": PULL_URL})
    assert not any(path.endswith("/tabs") for _, path, *_ in host.calls)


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
    held = session._browser_state.typed[1]
    assert (held.text, held.partial) == (LONG[:200], True)
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **CLICK_COMMENT)
    assert 'in `textbox "Comment"`, of which the browser reports only the start:' in elicit_answers.requests[-1].prompt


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


async def test_a_select_is_a_choice_on_the_card_and_no_text(elicit_answers):
    page = page_with({**SELECT, "value": "Ada", "form": 1}, el("button", "Go", form=1))
    prompt = (await card_for(page, CLICK_COMMENT, elicit_answers)).prompt
    assert 'combobox "Assignee": "Ada"' in prompt and "It may send the text" not in prompt


CHOICES = [
    {"id": 2, **el("combobox", "Visibility", options=["Private", "Public"], value="Private", form=1)},
    {"id": 3, **el("checkbox", "Email the customer", checked=True, form=1)},
    {"id": 4, **el("switch", "Draft", checked=False, form=1)},
    {"id": 5, **el("radio", "Refund all", checked=True, form=1)},
    {"id": 6, **el("radio", "Refund a part", checked=False, form=1)},
    {"id": 7, **el("combobox", "Region: Europe", form=1)},
    {"id": 8, **el("checkbox", "Dark theme", checked=False, form=2)},
]
#: A select with nothing picked, a list box the site drew, and text fields with suggestions.
MORE_CHOICES = [
    {"id": 10, **el("listbox", "Labels", options=["Bug", "Docs"], form=1)},
    {"id": 11, **el("listbox", "Teams", form=1)},
    {"id": 12, **el("combobox", "Assignee", value="Ada", form=1)},
    {"id": 13, **el("combobox", "Reviewer", in_form=True, form=1)},
    {"id": 14, **el("combobox", "Watchers", chosen=["Bo"], form=1)},
    {"id": 15, **el("combobox", "Search", form=1)},
]
CREATE = {"id": 1, **el("button", "Create", form=1)}
CLICK_CREATE = {"action": "click", "element": 1}
CHOICE_LINES = (
    'combobox "Visibility": "Private"\ncheckbox "Email the customer": on\nswitch "Draft": off\n'
    'radio "Refund all": on\ncombobox "Region: Europe"'
)


async def test_the_card_lists_the_choices_of_the_form_it_sends(elicit_answers):
    prompt = (await card_for(page_with(CREATE, *CHOICES), CLICK_CREATE, elicit_answers)).prompt
    assert f"It may send the choices in its form:\n\n```\n{CHOICE_LINES}\n```" in prompt
    assert "Dark theme" not in prompt and "doesn't list" not in prompt


async def test_a_list_box_is_a_choice_and_a_text_field_with_suggestions_is_a_text(elicit_answers):
    prompt = (await card_for(page_with(CREATE, *MORE_CHOICES), CLICK_CREATE, elicit_answers)).prompt
    assert 'in its form:\n\n```\nlistbox "Labels": nothing\nlistbox "Teams"\n```' in prompt
    assert 'It may send the text in `combobox "Assignee"`:\n\n```\nAda\n```' in prompt and "Reviewer" not in prompt
    assert 'It may send the text in `combobox "Watchers"`:\n\n```\nBo\n```' in prompt and "Search" not in prompt


async def test_without_a_form_the_card_lists_the_open_windows_choices(elicit_answers):
    def in_window(it: dict) -> dict:
        return {**{key: value for key, value in it.items() if key != "form"}, "in_window": it.get("form") == 1}

    page = page_with(*(in_window(it) for it in (CREATE, *CHOICES)))
    prompt = (await card_for(page, CLICK_CREATE, elicit_answers)).prompt
    assert f"It may send the choices in the open window:\n\n```\n{CHOICE_LINES}\n```" in prompt and "Dark theme" not in prompt


UNKNOWN_CHOICES = "It may also send choices on the page that this card doesn't list."


async def test_an_open_windows_slider_is_not_listed_and_the_card_says_so(elicit_answers):
    # It can be a video's place in it, which moves by itself.
    publish, draft = el("button", "Publish", in_window=True), el("switch", "Draft", checked=False, in_window=True)

    def window(at: str, **form) -> dict:
        return page_with({**publish, **form}, {**draft, **form}, el("slider", "Seek", value=at, in_window=True, **form))

    prompt = (await card_for(window("0:13"), CLICK_CREATE, elicit_answers)).prompt
    assert 'in the open window:\n\n```\nswitch "Draft": off\n```' in prompt and UNKNOWN_CHOICES in prompt
    # In the button's own form it is a choice as any other.
    prompt = (await card_for(window("0:13", form=1), CLICK_CREATE, elicit_answers)).prompt
    assert 'slider "Seek": "0:13"' in prompt and UNKNOWN_CHOICES not in prompt
    assert UNKNOWN_CHOICES not in (await card_for(page_with(publish, draft), CLICK_CREATE, elicit_answers)).prompt
    assert await approved([window("0:13"), window("0:14")], CLICK_CREATE, elicit_answers) == 1
    assert await approved([window("0:13", form=1), window("0:14", form=1)], CLICK_CREATE, elicit_answers) == 0


async def test_with_neither_the_card_says_that_it_lists_no_choices(elicit_answers):
    bare = [{key: value for key, value in it.items() if key != "form"} for it in (CREATE, *CHOICES)]
    prompt = (await card_for(page_with(*bare), CLICK_CREATE, elicit_answers)).prompt
    assert UNKNOWN_CHOICES in prompt and "Visibility" not in prompt
    # So does a button outside the forms the host numbers, whose script can read them. A page with none needs no such line.
    assert UNKNOWN_CHOICES in (await card_for(page_with(bare[0], *CHOICES), CLICK_CREATE, elicit_answers)).prompt
    assert UNKNOWN_CHOICES not in (await card_for(page_with(bare[0]), CLICK_CREATE, elicit_answers)).prompt


@pytest.mark.parametrize(("step", "sends"), [
    ({"action": "press", "element": 1, "key": "Enter"}, True),
    ({"action": "press", "element": 1, "key": " "}, True),
    ({"action": "type", "element": 9, "text": "a", "submit": True}, True),
    ({"action": "press", "element": 9, "key": "Enter"}, True),
    # None of these sends the form.
    ({"action": "press", "element": 1, "key": "a"}, False),
    ({"action": "press", "element": 9, "key": " "}, False),
    ({"action": "click", "element": 3}, False),
    ({"action": "click", "element": 9}, False),
    ({"action": "select", "element": 2, "value": "Public"}, False),
])
async def test_only_a_step_that_can_send_the_form_lists_its_choices(step, sends, elicit_answers):
    page = page_with(CREATE, *CHOICES, {"id": 9, **el("textbox", "Reason", form=1)})
    assert ("the choices in its form" in (await card_for(page, step, elicit_answers)).prompt) is sends


async def test_a_click_on_an_option_sends_no_form(elicit_answers):
    page = page_with({"id": 1, **el("option", "Ada")}, *CHOICES)
    assert UNKNOWN_CHOICES not in (await card_for(page, CLICK_CREATE, elicit_answers)).prompt


async def test_choices_that_do_not_fit_are_named(elicit_answers):
    fields = [{"id": n, **el("textbox", f"Field {n}", value="x" * 180, form=1)} for n in range(20, 24)]
    many = [{"id": 100 + n, **el("checkbox", f"Label {n} " + "y" * 60, checked=True, form=1)} for n in range(60)]
    prompt = (await card_for(page_with(CREATE, *many, *fields), CLICK_CREATE, elicit_answers)).prompt
    assert "It may send the choices in its form, cut here to the first 2,000 of" in prompt
    assert len(prompt) <= browser_tool.CARD_CHARS


@pytest.mark.parametrize(("step", "words"), [
    ({"action": "click", "element": 1}, 'click checkbox "Viewed", which is on now'),
    ({"action": "click", "element": 2}, 'click switch "Draft", which is off now'),
    ({"action": "press", "element": 2, "key": " "}, 'press " " in switch "Draft", which is off now'),
])
async def test_the_card_says_whether_a_check_box_is_on(step, words, elicit_answers):
    page = page_with(el("checkbox", "Viewed", checked=True), el("switch", "Draft", checked=False))
    assert f"\n{words}\n```" in (await card_for(page, step, elicit_answers)).prompt


CANNOT_NAME = "This card can't name what is beside it"
CLICK_DELETE = {"action": "click", "element": 1}


async def test_the_card_shows_what_stands_beside_the_control(elicit_answers):
    request = await card_for(page_with(el("button", "Delete")), CLICK_DELETE, elicit_answers, inspects=(beside_it("Invoice 41 for Ada", 1),))
    assert "Beside it on the page:\n\n```\nInvoice 41 for Ada [Delete]\n```" in request.prompt
    assert CANNOT_NAME not in request.prompt and "Invoice 41" not in request.summary


@pytest.mark.parametrize("answer", [
    httpx.Response(404, json={"error": "not_found", "message": "no such route"}),
    httpx.Response(409, json={"error": "stale_element", "message": "gone"}),
    {"url": PULL_URL, "html": "", "elements": []},
])
async def test_without_the_words_beside_it_the_card_says_so_and_shows_its_place(answer, elicit_answers):
    placed = page_with(
        el("button", "Delete", section=1, card={"group": 1, "item": 1}),
        sections=[{"id": 1, "title": "Invoices"}], cards=[{"group": 1, "section": 1, "titles": ["Invoice 40", "Invoice 41"]}],
    )
    prompt = (await card_for(placed, CLICK_DELETE, elicit_answers, inspects=(answer,))).prompt
    assert f"{CANNOT_NAME}. The page lists it under:\n\n```\nInvoices › Invoice 41\n```" in prompt
    prompt = (await card_for(page_with(el("button", "Delete")), CLICK_DELETE, elicit_answers, inspects=(answer,))).prompt
    assert f"{CANNOT_NAME} on the page." in prompt


async def test_a_drag_shows_what_is_beside_each_end(elicit_answers):
    page = page_with(el("clickable", "Card 7"), el("clickable", "Done"))
    step = {"action": "drag", "from": {"element": 1}, "to": {"element": 2}}
    around = (beside_it("Ada", 1, role="clickable", name="Card 7"),)
    prompt = (await card_for(page, step, elicit_answers, inspects=around)).prompt
    assert 'Beside `clickable "Card 7"` on the page:\n\n```\nAda [Card 7]\n```' in prompt
    assert 'This card can\'t name what is beside `clickable "Done"` on the page.' in prompt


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
    assert "It may also send what doesn't fit on this card, from: `textbox" in prompt and " more." in prompt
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
    button = el("button", words, form=1, href=f"https://shop.example/delete/{words}")
    page = page_with(
        *fields, el("textbox", words, value_hidden=True), button, el("checkbox", words, checked=True, form=1),
        url=f"{PULL_URL}?{'q' * 9_000}",
    )
    for step in ({"action": "click", "element": 22}, {"action": "type", "element": 1, "text": words, "submit": True}):
        acted_on = page["elements"][step["element"] - 1]
        around = {"url": PULL_URL, "html": f'<article>Ada {html.escape(words)}<b n="{acted_on["id"]}">x</b></article>', "elements": [acted_on]}
        request = await card_for(page, step, elicit_answers, inspects=(around,))
        assert "Beside it on the page" in request.prompt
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
        assert all(line.startswith((
            "**Allow this", "This step may", "Beside it on the page", "It opens this address", "It may", "It types", "An approval",
        )) for line in own), own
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
    # A composer that now addresses someone else.
    ({"elements": [{**COMMENT_PAGE["elements"][0], "name": "Message Bo"}, COMMENT_PAGE["elements"][1]]}, CLICK_COMMENT, False),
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


async def approved(pages: list[dict], step: dict, elicit_answers, *, inspects: tuple = ()) -> int:
    """How many times an approved step ran, where the page reads as ``pages`` say."""
    host = FakeHost(pages=pages)
    host.inspects = list(inspects)
    session = make_session(host, elicitor=FakeElicitor(), config=asks_every_control())
    elicit_answers.requests.clear()
    elicit_answers.answers[:] = ["approve"]
    result = await act(session, **step)
    assert len(elicit_answers.requests) == 1 and result.ok is bool(host.posted("/action"))
    return len(host.posted("/action"))


DELETE_PAGE = page_with(el("button", "Delete"))


@pytest.mark.parametrize(("words", "runs"), [
    (("Invoice 41", "Invoice 41"), 1),
    (("Ada, 2 minutes ago", "Ada, 3 minutes ago"), 1),
    (("Ada", "Bo"), 0),
    (("Ada, 2 minutes ago", "Bo, 3 minutes ago"), 0),
    # A timer still runs a moment after, and another item's number doesn't.
    (("Lamp, ends in 1:10", "Lamp, ends in 1:04", "Lamp, ends in 1:03"), 1),
    (("Invoice 41", "Invoice 42", "Invoice 42"), 0),
    (("Lamp 7, ends in 1:10", "Lamp 8, ends in 1:04", "Lamp 8, ends in 1:03"), 0),
    # What the card showed can't be read again.
    (("Ada", None), 0),
])
async def test_an_approval_covers_the_item_beside_the_control(words, runs, elicit_answers, monkeypatch):
    monkeypatch.setattr(browser_tool, "COUNTS_AGAIN_S", 0)
    gone = httpx.Response(409, json={"error": "stale_element", "message": "gone"})
    inspects = tuple(gone if said is None else beside_it(said, 1) for said in words)
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=inspects) == runs


def button_bar(html: str) -> dict:
    """What inspect answers for a control in a bar of two buttons."""
    return {"url": PULL_URL, "html": html, "elements": [{"id": 1, **el("button", "Delete")}, {"id": 2, **el("button", "Edit")}]}


MAY_NOT_NAME = "These words stand beside it on the page, and may not name the item it acts on"


async def test_an_approval_covers_the_item_a_button_names(elicit_answers):
    taxes, wedding = named_by_a_button("Chat about taxes"), named_by_a_button("Wedding plans")
    prompt = (await card_for(DELETE_PAGE, CLICK_DELETE, elicit_answers, inspects=(taxes,))).prompt
    assert f"{MAY_NOT_NAME}:\n\n```\nChat about taxes [Delete]\n```" in prompt and CANNOT_NAME not in prompt
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(taxes, taxes)) == 1
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(taxes, wedding, wedding)) == 0


async def test_the_words_beside_a_control_can_come_from_far_above_it(elicit_answers):
    host, session = session_on(DELETE_PAGE)
    elicit_answers.answers[:] = ["cancel"]
    await act(session, **CLICK_DELETE)
    assert host.posted("/inspect") == [{"element": 1, "levels": browser_tool.BESIDE_LEVELS}]


async def test_an_approval_covers_the_item_a_list_of_buttons_belongs_to(elicit_answers):
    def bar(item: str) -> dict:
        return button_bar(f'<div><h3>{item}</h3><ul><li><button n="2">Edit</button><button n="1">Delete</button></li></ul></div>')

    prompt = (await card_for(DELETE_PAGE, CLICK_DELETE, elicit_answers, inspects=(bar("Invoice 41"),))).prompt
    assert "Beside it on the page:\n\n```\nInvoice 41 Edit [Delete]\n```" in prompt
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(bar("Invoice 41"), bar("Invoice 41"))) == 1
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(bar("Invoice 41"), *[bar("Invoice 97")] * 2)) == 0


#: A queue's item and a post whose buttons have a shortcut or a count beside them.
HINTED_ITEMS = {
    "a shortcut": '<article><h2>{}</h2><ul><li><button n="1">Delete</button> <kbd>D</kbd></li><li><button n="2">Edit</button> <kbd>E</kbd></li></ul></article>',
    "a count": '<article><p>{}</p><ul><li><button n="1">Delete</button><span>0</span></li><li><button n="2">Edit</button></li></ul></article>',
    "far away": '<main><h2>{}</h2><div><div><div><div><span>Press D</span><button n="1">Delete</button></div></div></div></div></main>',
}


@pytest.mark.parametrize("item", HINTED_ITEMS.values(), ids=HINTED_ITEMS)
async def test_a_hint_beside_the_control_does_not_stand_for_its_item(item, elicit_answers):
    ada, bo = (button_bar(item.format(name)) for name in ("Refund Ada 20 euros", "Refund Bo 9,000 euros"))
    prompt = (await card_for(DELETE_PAGE, CLICK_DELETE, elicit_answers, inspects=(ada,))).prompt
    assert "Beside it on the page:\n\n```\nRefund Ada 20 euros " in prompt
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(ada, ada)) == 1
    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(ada, bo, bo)) == 0
    # Nor does a decline for one item speak for the next.
    host, session = session_on(DELETE_PAGE)
    host.inspects = [ada, bo, ada]
    elicit_answers.requests.clear()
    for _ in range(3):
        elicit_answers.answers[:] = ["cancel"]
        await act(session, **CLICK_DELETE)
    assert len(elicit_answers.requests) == 2


def refunds(*names: str, foot: str = "<span>Pending</span>") -> tuple[dict, dict]:
    """A page of refund requests in plain blocks, and what inspect answers for
    the first one's button: each name stands far above its button."""
    buttons = [{"id": number, **el("button", "Approve")} for number in range(1, len(names) + 1)]
    cards = "".join(
        f'<div><div>{name}</div><div><div><div><span><button n="{number}">Approve</button></span></div>{foot}</div></div></div>'
        for number, name in enumerate(names, start=1)
    )
    html = f"<main><h1>Refund requests</h1><div>{cards}</div></main>"
    return page_with(*buttons), {"url": PULL_URL, "html": html, "elements": buttons}


@pytest.mark.parametrize("foot", ["", "<span>Pending</span>", "<span>3 comments</span>", "<kbd>Press A</kbd>"])
async def test_an_approval_covers_an_item_whose_name_is_far_from_its_button(foot, elicit_answers):
    (page, was), (later, now) = refunds("Ada 20 euros", "Bo 9,000 euros", "Cy 5 euros", foot=foot), refunds("Bo 9,000 euros", "Cy 5 euros", foot=foot)
    approve = {"action": "click", "element": 1}
    prompt = (await card_for(page, approve, elicit_answers, inspects=(was,))).prompt
    assert "Beside it on the page:\n\n```\nAda 20 euros [Approve]" in prompt
    assert await approved([page, page], approve, elicit_answers, inspects=(was, was)) == 1
    assert await approved([page, later], approve, elicit_answers, inspects=(was, now, now)) == 0


async def test_the_card_says_when_a_page_heading_stands_for_an_item_it_leaves_out(elicit_answers):
    page, found = refunds("Ada 20 euros")
    prompt = (await card_for(page, {"action": "click", "element": 1}, elicit_answers, inspects=(found,))).prompt
    assert f"{MAY_NOT_NAME}:\n\n```\nRefund requests [Approve] Pending\n```" in prompt


async def test_the_card_says_when_only_a_hint_stands_beside_the_control(elicit_answers):
    hint = button_bar('<div><div><p>Press D</p><button n="1">Delete</button></div></div>')
    prompt = (await card_for(DELETE_PAGE, CLICK_DELETE, elicit_answers, inspects=(hint,))).prompt
    assert f"{MAY_NOT_NAME}:\n\n```\nPress D [Delete]\n```" in prompt


async def test_the_card_says_when_only_other_buttons_stand_beside_the_control(elicit_answers):
    # The browser's fragment can end below the row that names the item.
    cell = button_bar('<td><div><span><button n="2">Edit</button></span></div><div><span><button n="1">Delete</button></span></div></td>')
    placed = page_with(el("button", "Delete", section=1), sections=[{"id": 1, "title": "Invoices"}])
    prompt = (await card_for(placed, CLICK_DELETE, elicit_answers, inspects=(cell,))).prompt
    assert f"{MAY_NOT_NAME}:\n\n```\nEdit [Delete]\n```\n\nThe page lists it under:\n\n```\nInvoices\n```" in prompt
    prompt = (await card_for(DELETE_PAGE, CLICK_DELETE, elicit_answers, inspects=(cell,))).prompt
    assert f"{MAY_NOT_NAME}:\n\n```\nEdit [Delete]\n```" in prompt and "The page lists" not in prompt
    # The place says which one it is, as long as the page says it.
    elsewhere = page_with(el("button", "Delete", section=2), sections=[{"id": 2, "title": "Refunds"}])
    assert await approved([placed, elsewhere], CLICK_DELETE, elicit_answers, inspects=(cell, cell)) == 0
    assert await approved([placed, placed], CLICK_DELETE, elicit_answers, inspects=(cell, cell)) == 1


@pytest.mark.parametrize(("was", "now", "waited", "runs"), [
    ("5m", "6m", 40, 1), ("5m", "35m", 1_800, 1), ("2m", "10m", 40, 0), ("30d", "90d", 40, 0),
])
async def test_a_short_time_beside_the_control_moves_with_the_time_the_card_waited(was, now, waited, runs, elicit_answers, monkeypatch):
    monkeypatch.setattr(browser_tool, "COUNTS_AGAIN_S", 0)
    clock = iter((1_000, 1_000 + waited, 1_001 + waited))
    monkeypatch.setattr(browser_tool, "time", SimpleNamespace(time=lambda: next(clock)))

    def row(label: str) -> dict:
        return beside_it(f"HDMI cable</td><td>{label}", 1)

    assert await approved([DELETE_PAGE], CLICK_DELETE, elicit_answers, inspects=(row(was), row(now), row(now))) == runs


@pytest.mark.parametrize(("before", "after", "step", "runs"), [
    ([el("checkbox", "Viewed", checked=False)], [el("checkbox", "Viewed", checked=True)], CLICK_DELETE, 0),
    ([el("checkbox", "Viewed", checked=False)], [el("checkbox", "Viewed", checked=False)], CLICK_DELETE, 1),
    # A key with no element goes to whatever has the focus.
    (
        [el("textbox", "To", focused=True), el("textbox", "Note")], [el("textbox", "To"), el("textbox", "Note", focused=True)],
        {"action": "press", "key": "Enter"}, 0,
    ),
    ([el("textbox", "To", focused=True)], [el("textbox", "To", focused=True)], {"action": "press", "key": "Enter"}, 1),
    ([el("textbox", "To", focused=True)], [el("textbox", "To")], {"action": "press", "key": "Enter"}, 0),
    # The choices of the form, and not those of another one.
    ([CREATE, CHOICES[0]], [CREATE, {**CHOICES[0], "value": "Public"}], CLICK_CREATE, 0),
    ([CREATE, *CHOICES[3:5]], [CREATE, {**CHOICES[3], "checked": False}, {**CHOICES[4], "checked": True}], CLICK_CREATE, 0),
    ([CREATE, CHOICES[6]], [CREATE, {**CHOICES[6], "checked": True}], CLICK_CREATE, 1),
    # A scroll while the card waits lists them in another order.
    ([CHOICES[0], CHOICES[1], CREATE], [CHOICES[1], CREATE, {**CHOICES[0], "offscreen": True}], CLICK_CREATE, 1),
    ([CHOICES[0], CHOICES[1], CREATE], [CHOICES[1], CREATE, {**CHOICES[0], "offscreen": True, "value": "Public"}], CLICK_CREATE, 0),
    # The page's own place for the control, while both reads say one.
    (
        [el("button", "Delete", section=1)], [el("button", "Delete", section=2)], CLICK_DELETE, 0,
    ),
    ([el("button", "Delete", section=1)], [el("button", "Delete")], CLICK_DELETE, 1),
    ([el("link", "Order", href="https://a.example/7/delete")], [el("link", "Order", href="https://a.example/8/delete")], CLICK_DELETE, 0),
])
async def test_an_approval_covers_what_the_card_said_of_the_controls(before, after, step, runs, elicit_answers):
    sections = [{"id": 1, "title": "Invoices"}, {"id": 2, "title": "Refunds"}]
    pages = [page_with(*elements, sections=sections) for elements in (before, after)]
    assert await approved(pages, step, elicit_answers) == runs


async def test_a_page_that_changes_while_a_timer_is_read_again_voids_the_approval(elicit_answers, monkeypatch):
    monkeypatch.setattr(browser_tool, "COUNTS_AGAIN_S", 0)

    def page(bid: str) -> dict:
        return page_with(el("button", "Place bid"), {**FORM_FIELD, "value": bid})

    timer = tuple(beside_it(f"Lamp, ends in {left}", 1, name="Place bid") for left in ("1:10", "1:04", "1:03"))
    assert await approved([page("10")], CLICK_DELETE, elicit_answers, inspects=timer) == 1
    assert await approved([page("10"), page("10"), page("9000")], CLICK_DELETE, elicit_answers, inspects=timer) == 0


async def test_an_approved_control_that_only_inspect_lists_runs(elicit_answers):
    # The page never lists it, so each read looks it up again.
    found = beside_it("Ada", 40)
    page = page_with(el("button", "Comment"))
    assert await approved([page], {"action": "click", "element": 40}, elicit_answers, inspects=(found,) * 4) == 1
    other = beside_it("Ada", 40, name="Delete all")
    assert await approved([page], {"action": "click", "element": 40}, elicit_answers, inspects=(found, found, other, other)) == 0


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
