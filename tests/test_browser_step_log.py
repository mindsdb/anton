"""The browser tool keeps each step of a turn with its outcome for the site
lessons, and the step log's pure helpers."""

from __future__ import annotations

import pytest

from anton.core.browser import tool as browser_tool
from anton.core.browser.config import SiteLessonsConfig
from anton.core.browser.step_log import (
    LOOP,
    PAGE_UNCHANGED,
    REPEAT,
    SEARCH_REDONE,
    UNDONE_CHOICE,
    VALUE_NOT_APPLIED,
    StepRecord,
    flag_wasted,
    host_visits,
    place,
    site_key,
    template_matches,
    user_texts,
)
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


@pytest.mark.parametrize(("shows", "signals"), [("Fri 9:30 AM", (VALUE_NOT_APPLIED,)), ("Fri 9:00 AM", ())])
async def test_a_slider_that_stopped_off_the_time_did_not_take_the_value(tmp_path, shows, signals):
    host = FakeHost(pages=[_slider_page(1420, "Fri 12:00 AM"), _slider_page(1420, "Fri 12:00 AM"), _slider_page(570, shows)])
    session = _learning(host, tmp_path)
    await browser_tool.handle_browser(session, {"action": "page"})
    await browser_tool.handle_browser(session, {"action": "act", "step": {"action": "select", "element": 1139, "value": "9:00"}})
    [step] = session._browser_state.step_log
    assert step.signals == signals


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


async def test_a_run_with_an_address_is_recorded_as_a_navigate(tmp_path, fake_jev):
    session = _learning(FakeHost(pages=[RESULTS]), tmp_path)
    fake_jev.queue.append(jev_answers("done"))
    await browser_tool.handle_browser(session, {"action": "run", "goal": "find a lamp", "url": RESULTS["url"]})
    [step] = session._browser_state.step_log
    assert (step.action, step.url_after) == ("navigate", RESULTS["url"])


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


def test_user_texts_leave_the_send_stamp_and_harness_notes_out():
    note = "[Automatic completion check, not written by the user]"
    history = [
        {"role": "user", "content": "[2026-12-28 18:30] Flights to Rome"},
        {"role": "user", "content": f"{note} The check judged the answer above unfinished."},
        {"role": "user", "content": [{"type": "text", "text": "SYSTEM: Automatic retry"}, {"type": "text", "text": "Direct only"}]},
    ]
    assert user_texts(history, ("SYSTEM:", note)) == ["Flights to Rome", "Direct only"]
    appended = [{"role": "user", "content": f"Hotels in Porto\n\n{note} This task ran long. When ready, go on."}]
    assert user_texts(appended, ("SYSTEM:", note)) == ["Hotels in Porto"]


def test_user_texts_keep_only_the_goal_of_a_compacted_record():
    marker = "[COMPACTED CONTEXT — REFERENCE ONLY]"
    record = f"{marker}\nCompacted record, for REFERENCE ONLY.\n\n## Goal\nHotels in Porto for 2 adults.\n\n## Blocked\n- URL gave ERR_FAILED."
    assert user_texts([{"role": "user", "content": record}], (), marker) == ["Hotels in Porto for 2 adults."]


# ── wasted stretches and visits ────────────────────────────────────────────

KAYAK = "https://www.kayak.com/flights/BER-PAR/2027-03-12?sort=price_a"
BOOKING = "https://www.booking.com/searchresults.html?ss=Rome"


def step(action="click", url=BOOKING, after=None, **kw) -> StepRecord:
    return StepRecord(action=action, url_before=url, url_after=after or url, **kw)


def signals(records):
    return [(s.signal, s.start, s.end) for s in flag_wasted(records)]


def test_kayak_slider_that_did_not_take_its_value_is_flagged():
    records = [step("select", KAYAK, role="slider", name="Maximum layover", value="180", signals=(VALUE_NOT_APPLIED,))]
    assert signals(records) == [(VALUE_NOT_APPLIED, 0, 0)]


def test_booking_enter_in_the_city_field_is_flagged_on_the_typing():
    form = "https://www.booking.com/"
    records = [
        step("type", form, role="combobox", name="Where are you going?", value="Rome", signals=(VALUE_NOT_APPLIED,)),
        step("press", form, after="https://www.booking.com/searchresults.html?ss=Yerevan", key="Enter"),
        step("navigate", "https://www.booking.com/searchresults.html?ss=Yerevan", after=form),
    ]
    assert signals(records) == [(VALUE_NOT_APPLIED, 0, 0)]


def test_booking_8_then_9_is_an_undone_choice():
    records = [
        step(role="checkbox", name="Very good: 8+", checked_before=False),
        step(role="checkbox", name="Very good: 8+", checked_before=True),
        step(role="checkbox", name="Wonderful: 9+", checked_before=False),
    ]
    assert signals(records) == [(UNDONE_CHOICE, 0, 1)]


def test_a_select_changed_on_the_same_page_is_an_undone_choice():
    records = [step("select", role="combobox", name="Sort by", value="Price"), step("select", role="combobox", name="Sort by", value="Rating")]
    assert signals(records) == [(UNDONE_CHOICE, 0, 1)]


def test_a_visit_ending_on_a_page_that_does_not_answer_did_not_end_well():
    results = "https://www.airbnb.com/s/Porto/homes?adults=2"
    records = [
        step(url="https://www.airbnb.com/", after=results, role="button", name="Search"),
        step("page", results, result="browser_page_blocked"),
    ]
    assert not host_visits(records, flag_wasted(records))["www.airbnb.com"].ended_well
    opened = [step(url="https://www.airbnb.com/", after=results, role="button", name="Search"),
              step("navigate", results, result="browser_bad_input")]
    assert not host_visits(opened, flag_wasted(opened))["www.airbnb.com"].ended_well
    assert host_visits(records[:1], [])["www.airbnb.com"].ended_well


def test_kayak_search_redone_after_a_kept_airport_is_flagged():
    form = "https://www.kayak.com/flights"
    wrong = "https://www.kayak.com/flights/PAR,LIS-ROM,BCN/2027-02-10?ucs=a1"
    right = "https://www.kayak.com/flights/LIS-BCN/2027-02-10?ucs=b2"
    records = [
        step("type", form, role="combobox", name="Origin location", value="Lisbon"),
        step(url=form, after=wrong, role="button", name="Search"),
        step(url=wrong, role="button", name="Remove value"),
        step("type", wrong, role="combobox", name="Origin location", value="Lisbon"),
        step(url=wrong, after=right, role="button", name="Search"),
        step(url=right, role="tab", name="Cheapest"),
    ]
    assert signals(records) == [(SEARCH_REDONE, 1, 3)]


def test_a_search_redone_by_picking_options_in_a_new_tab_is_flagged():
    form = "https://www.kayak.com/flights"
    kept = "https://www.kayak.com/flights/LIS-BCN/2027-02-10?ucs=a1"
    wrong = "https://www.kayak.com/flights/LIS,OPO-BCN,MAD/2027-03-12?ucs=b2"
    right = "https://www.kayak.com/flights/OPO-MAD/2027-03-12?ucs=c3"
    records = [
        step(url=form, after="", role="button", name="Search"),
        step(url=kept, role="button", name="Flight origin input Lisbon"),
        step(url=kept, role="option", name="Porto, Portugal"),
        step(url=kept, after="", role="button", name="Search"),
        step(url=wrong, role="button", name="Start a new search."),
        step(url=wrong, after=form, role="option", name="Porto, Portugal"),
        step(url=form, role="button", name="Remove value"),
        step(url=form, after="", role="button", name="Search"),
        step(url=right, role="combobox", name="Sort by:"),
    ]
    assert signals(records) == [(SEARCH_REDONE, 1, 3), (SEARCH_REDONE, 4, 7)]


def test_opening_two_items_of_one_kind_is_not_a_redone_search():
    records = [
        step(url="https://shop.example/s?k=lamp", after="https://shop.example/item/123", role="link", name="Lamp A"),
        step(url="https://shop.example/item/123", after="https://shop.example/s?k=lamp", role="link", name="Back to results"),
        step(url="https://shop.example/s?k=lamp", after="https://shop.example/item/456", role="link", name="Lamp B"),
    ]
    assert signals(records) == []


def test_filters_and_sort_on_the_results_page_are_not_a_redone_search():
    results = "https://www.booking.com/searchresults.html?ss=Rome"
    records = [
        step("type", role="combobox", name="Where are you going?", value="Rome"),
        step(after=results, role="button", name="Search"),
        step(url=results, after=results + "&nflt=9", role="checkbox", name="9+", checked_before=False),
        step(url=results + "&nflt=9", after=results + "&nflt=9&order=price", role="button", name="Price"),
    ]
    assert signals(records) == []


def test_gomail_form_filled_twice_is_a_loop():
    inbox = "https://gomail.example/inbox"
    chain = [step(url=inbox, role="button", name="Compose"), step("type", inbox, role="textbox", name="To", value="x"),
             step("type", inbox, role="textbox", name="Subject", value="y")]
    assert signals(chain + chain) == [(LOOP, 0, 5)]


def test_a_filter_set_and_taken_back_by_address_is_a_loop():
    base = "https://www.kayak.com/flights/BER-PAR/2027-03-12"
    records = [step(url=base, after=base + "?fs=stops=0", name="Nonstop"), step(url=base + "?fs=stops=0", after=base, name="Nonstop x")]
    assert signals(records) == [(LOOP, 0, 1)]


def test_a_loop_starts_at_the_step_that_left_the_good_address():
    sorted_ = "https://github.com/search?q=language:Rust&type=repositories&s=stars&o=desc"
    plain = "https://github.com/search?q=language:Rust&type=repositories"
    records = [
        step("navigate", "", after=sorted_),
        step(url=sorted_, after=plain, role="link", name="Repositories"),
        step(url=plain, after=sorted_, role="menuitemradio", name="Most stars"),
    ]
    assert signals(records) == [(LOOP, 1, 2)]


def test_a_detail_page_and_back_is_reading():
    records = [step(after="https://www.booking.com/hotel/it/sol.html", name="Hotel Sol"), step("back", "https://www.booking.com/hotel/it/sol.html", after=BOOKING)]
    assert signals(records) == []


def test_calendar_next_month_repeats_are_not_flagged():
    records = [step(role="button", name="Next month") for _ in range(3)]
    assert signals(records) == []


def test_details_toggled_open_and_closed_are_not_flagged():
    records = [step(role="button", name="Show details"), step(role="button", name="Hide details")] * 2
    assert signals(records) == []


def test_the_same_click_with_no_effect_is_a_repeat():
    records = [step(role="button", name="Apply", signals=(PAGE_UNCHANGED,)), step(role="button", name="Apply", signals=(PAGE_UNCHANGED,))]
    assert signals(records) == [(REPEAT, 0, 1)]


def test_scrolls_alone_are_not_flagged():
    records = [step("scroll", signals=(PAGE_UNCHANGED,)) for _ in range(3)]
    assert signals(records) == []


def test_tool_failures_never_count():
    records = [step(role="button", name="Apply", result="browser_stale_element") for _ in range(2)]
    assert signals(records) == []


def test_a_template_that_worked():
    template = "https://www.kayak.com/flights/{route}/{date}?sort=price_a"
    records = [step("navigate", "", after=KAYAK), step(url=KAYAK, after=KAYAK + "&fs=stops=0", role="checkbox", name="Nonstop", checked_before=False)]
    visit = host_visits(records, flag_wasted(records), {"www.kayak.com": [template]})["www.kayak.com"]
    assert visit.templates_used == {template} and not visit.templates_failed and visit.ended_well
    assert visit.passed_places == {"/flights checkbox Nonstop"}


def test_a_template_used_then_reset_to_the_form_failed():
    template = "https://www.kayak.com/flights/{route}/{date}?sort=price_a"
    records = [step("navigate", "", after=KAYAK), step("navigate", KAYAK, after="https://www.kayak.com/flights")]
    visit = host_visits(records, flag_wasted(records), {"www.kayak.com": [template]})["www.kayak.com"]
    assert visit.templates_used == visit.templates_failed == {template}


def test_opening_a_result_after_a_template_is_not_a_failure():
    template = "https://www.booking.com/searchresults.html?ss={ss}&checkin={checkin}&checkout={checkout}"
    results = "https://www.booking.com/searchresults.html?ss=Rome&checkin=a&checkout=b"
    records = [step("navigate", "", after=results), step(url=results, after="https://www.booking.com/hotel/it/roma.html?checkin=a", name="Hotel Roma")]
    visit = host_visits(records, flag_wasted(records), {"www.booking.com": [template]})["www.booking.com"]
    assert visit.templates_used == {template} and not visit.templates_failed


def test_only_the_shortcut_the_agent_opened_counts():
    used = "https://www.kayak.com/flights/{route}/{date}?sort=price_a"
    other = "https://www.kayak.com/hotels/{city}"
    records = [step("navigate", "", after=KAYAK), step("navigate", KAYAK, after="https://www.kayak.com/flights")]
    visit = host_visits(records, flag_wasted(records), {"www.kayak.com": [other, used]})["www.kayak.com"]
    assert visit.templates_used == visit.templates_failed == {used}


def test_a_visit_keeps_every_address_the_site_produced_once():
    """The agent's own navigate is not one: the agent built that address."""
    card = "https://www.booking.com/hotel/pt/x.html?checkin=a"
    records = [
        step("navigate", "", after=BOOKING),
        step(url=BOOKING, after=BOOKING + "&nflt=9", role="checkbox", name="9+", checked_before=False),
        step("scroll", BOOKING + "&nflt=9", after=BOOKING + "&nflt=9#top"),
        step(url=BOOKING + "&nflt=9", after=card, role="link", name="Hotel"),
        step(url=card, after=card + "#rooms", role="button", name="Rooms"),
        step(url=card, after="https://www.example.com/", role="link", name="Out", result="browser_bad_input"),
    ]
    visit = host_visits(records, flag_wasted(records))["www.booking.com"]
    assert visit.addresses == [(1, BOOKING + "&nflt=9"), (3, card)]


def test_an_address_the_agent_opened_or_went_back_to_is_never_one_the_site_produced():
    card = "https://www.booking.com/hotel/it/roma.html"
    records = [
        step("navigate", "", after=BOOKING),
        step(url=BOOKING, role="button", name="Accept"),
        step(url=BOOKING, after=card, role="link", name="Hotel Roma"),
        step("back", card, after=BOOKING),
        step(url=BOOKING, role="button", name="Map"),
    ]
    assert host_visits(records, flag_wasted(records))["www.booking.com"].addresses == [(2, card)]


def test_failed_places_and_a_visit_that_did_not_end_well():
    records = [
        step(role="checkbox", name="Very good: 8+", checked_before=False),
        step(role="checkbox", name="Very good: 8+", checked_before=True),
    ]
    visit = host_visits(records, flag_wasted(records))["www.booking.com"]
    assert visit.failed_places == {"/searchresults.html checkbox Very good: 8+"} and not visit.ended_well


def test_user_steps_end_a_visit_and_never_give_the_success_address():
    records = [step("navigate", "", after=BOOKING), StepRecord(action="hand_over", url_before=BOOKING, url_after=BOOKING + "&x=1", by_user=True)]
    visit = host_visits(records, flag_wasted(records))["www.booking.com"]
    assert not visit.ended_well


def test_template_matching():
    template = "https://www.kayak.com/flights/{route}/{date}?sort=price_a&fs={filters}"
    assert template_matches(template, "https://www.kayak.com/flights/BER-PAR/2027-03-12?fs=stops=0&sort=price_a")
    assert not template_matches(template, "https://www.kayak.com/flights/BER-PAR/2027-03-12?sort=price_a")
    assert not template_matches(template, "https://www.kayak.com/flights/BER-PAR?sort=price_a&fs=x")
    assert not template_matches(template, "https://www.kayak.nl/flights/BER-PAR/2027-03-12?sort=price_a&fs=x")
    assert not template_matches(template, "https://www.kayak.com/flights/BER-PAR/2027-03-12?sort=price_d&fs=x")


def test_place_is_the_first_path_section_and_the_element():
    assert place("https://www.booking.com/searchresults.html?ss=x", "checkbox", "9+") == "/searchresults.html checkbox 9+"
    assert place("https://a.example/", "button", "Go") == "/ button Go"
