"""The browser tool keeps each step of a turn with its outcome for the site
lessons, and the step log's pure helpers."""

from __future__ import annotations

import pytest

from anton.core.browser import tool as browser_tool
from anton.core.browser.config import SiteLessonsConfig
from anton.core.browser.step_log import PAGE_UNCHANGED, VALUE_NOT_APPLIED, StepRecord, site_key, user_texts
from tests.test_browser_tool import PAGE, FakeHost, _slider_page, fake_jev, jev_answers, make_session

RESULTS = {**PAGE, "url": "https://shop.example/s?k=lamp", "title": "Results"}


def _learning(host: FakeHost, tmp_path):
    session = make_session(host)
    session._browser_state.site_lessons = SiteLessonsConfig(dir=tmp_path)
    return session


async def test_a_step_is_recorded_with_the_element_it_acted_on(tmp_path):
    session = _learning(FakeHost(pages=[PAGE, PAGE, RESULTS]), tmp_path)
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "type", "element": 1, "text": "desk lamp", "submit": True}})
    [step] = session._browser_state.step_log
    assert (step.action, step.role, step.name, step.value) == ("type", "searchbox", "Search", "desk lamp")
    assert (step.url_before, step.url_after, step.result, step.site) == (PAGE["url"], RESULTS["url"], "ok", "shop.example")
    assert step.signals == ()


async def test_a_step_that_changed_nothing_is_flagged(tmp_path):
    session = _learning(FakeHost(pages=[PAGE]), tmp_path)
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "click", "element": 2}})
    assert session._browser_state.step_log[0].signals == (PAGE_UNCHANGED,)


async def test_a_slider_that_stopped_off_the_number_did_not_take_the_value(tmp_path):
    host = FakeHost(pages=[_slider_page(1420, "23h 40m"), _slider_page(1420, "23h 40m"), _slider_page(160, "2h 40m")])
    session = _learning(host, tmp_path)
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "select", "element": 1139, "value": "180"}})
    [step] = session._browser_state.step_log
    assert step.signals == (VALUE_NOT_APPLIED,) and step.value == "180"


async def test_a_step_the_tool_refused_keeps_its_reason(tmp_path):
    session = _learning(FakeHost(pages=[PAGE]), tmp_path)
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "click", "element": 77}})
    assert session._browser_state.step_log[0].result == "browser_stale_element"


async def test_run_steps_are_recorded_as_the_runs(tmp_path, fake_jev):
    session = _learning(FakeHost(), tmp_path)
    fake_jev.queue += [jev_answers("scroll_down"), jev_answers("done")]
    await browser_tool.handle_browser(session, {"action": "run", "goal": "find the footer"})
    [step] = session._browser_state.step_log
    assert step.action == "scroll" and step.from_run is True


async def test_open_with_an_address_is_recorded_as_a_navigate(tmp_path):
    session = _learning(FakeHost(pages=[RESULTS]), tmp_path)
    await browser_tool.handle_browser(session, {"action": "open", "url": RESULTS["url"]})
    [step] = session._browser_state.step_log
    assert (step.action, step.url_before, step.url_after) == ("navigate", "", RESULTS["url"])


async def test_nothing_is_recorded_without_site_lessons():
    session = make_session(FakeHost(pages=[PAGE]))
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "click", "element": 2}})
    assert session._browser_state.step_log == []


def test_the_typed_value_is_left_out_of_repr():
    step = StepRecord(action="type", url_before="https://a.example/", url_after="https://a.example/", value="ada@example.test")
    assert "ada@example.test" not in repr(step)


@pytest.mark.parametrize(("url", "key"), [
    ("https://www.Kayak.com/flights", "www.kayak.com"),
    ("https://kayak.nl/", "kayak.nl"),
    ("https://www.google.com/travel/flights/search?tfs=x", "google.com/travel/flights"),
    ("https://google.com/travel/flights", "google.com/travel/flights"),
    ("https://www.google.com/travel/flightsx", "www.google.com"),
    ("https://www.google.com/search?q=x", "www.google.com"),
    ("about:blank", None),
    ("file:///tmp/a.html", None),
    ("blob:https://a.example/123", None),
    ("http://localhost:3000/", None),
    ("http://127.0.0.1:8000/", None),
    ("http://[::1]/", None),
    ("", None),
])
def test_site_key(url, key):
    assert site_key(url) == key


def test_user_texts_leave_tool_results_out():
    history = [
        {"role": "user", "content": "Hotels in Rome"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "tool_result", "content": "page text"}, {"type": "text", "text": "9+ only"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": "page text"}]},
    ]
    assert user_texts(history) == ["Hotels in Rome", "9+ only"]
