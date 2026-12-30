"""Writing site lessons after a turn, with a fake model and an in-memory storage."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from anton.core.browser.config import SiteLessonsConfig
from anton.core.browser.lesson_store import Lesson, SiteLessons, parse, render
from anton.core.browser.lesson_writer import SiteLessonsDraft, write_site_lessons
from anton.core.browser.step_log import PAGE_UNCHANGED, LessonJob, StepRecord
from anton.core.session import ChatSession, ChatSessionConfig
from tests.conftest import make_mock_llm

TODAY = date(2026, 12, 25)
BOOKING = "www.booking.com"
RESULTS = "https://www.booking.com/searchresults.html?ss=Rome"
KAYAK_SITE = "www.kayak.com"
KAYAK = "https://www.kayak.com/flights/BER-PAR/2027-03-12?sort=price_a"
KAYAK_TEMPLATE = "https://www.kayak.com/flights/{route}/{date}?sort={sort}"


class MemoryStorage:
    def __init__(self, texts: dict[str, str] | None = None) -> None:
        self.texts = dict(texts or {})
        self.saves = 0

    def load(self, site: str) -> str | None:
        return self.texts.get(site)

    def save(self, site: str, text: str, *, expected: str | None) -> bool:
        self.saves += 1
        if self.texts.get(site) != expected:
            return False
        self.texts[site] = text
        return True


class FakeLLM:
    """Answers every lessons call with ``draft``; ``during`` runs inside the call."""

    def __init__(self, draft: SiteLessonsDraft | None = None, during=None, error: Exception | None = None) -> None:
        self.draft = draft or SiteLessonsDraft()
        self.during = during
        self.error = error
        self.prompts: list[str] = []

    async def generate_object_router(self, schema_class, *, system, messages, max_tokens=None):
        self.prompts.append(messages[0]["content"])
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return self.draft


def job(steps, user_texts=("Hotels in Rome, rating 9+",)) -> LessonJob:
    return LessonJob(steps=list(steps), user_texts=list(user_texts), config=SiteLessonsConfig(dir=Path("/unused")))


def lesson(text, days_ago=10, **kw) -> Lesson:
    day = TODAY - timedelta(days=days_ago)
    return Lesson(text=text, created=day, last_success=day, **kw)


def booking_8_then_9() -> list[StepRecord]:
    return [
        StepRecord(action="navigate", url_before="", url_after=RESULTS),
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS + "&nflt=8", role="checkbox", name="Very good: 8+", checked_before=False),
        StepRecord(action="click", url_before=RESULTS + "&nflt=8", url_after=RESULTS, role="checkbox", name="Very good: 8+", checked_before=True),
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS + "&nflt=9", role="checkbox", name="Wonderful: 9+", checked_before=False),
    ]


async def test_no_flags_and_the_stored_template_means_no_model_call():
    stored = SiteLessons(site=KAYAK_SITE, templates=[lesson(KAYAK_TEMPLATE)], pitfalls=[lesson("Use Apply", place="/flights button Apply")])
    storage = MemoryStorage({KAYAK_SITE: render(stored)})
    llm = FakeLLM()
    steps = [
        StepRecord(action="navigate", url_before="", url_after=KAYAK),
        StepRecord(action="click", url_before=KAYAK, url_after=KAYAK, role="button", name="Apply"),
    ]
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    assert llm.prompts == []
    saved = parse(KAYAK_SITE, storage.texts[KAYAK_SITE])
    # The template worked and the lesson's place was passed in a good visit.
    assert saved.templates[0].last_success == TODAY and saved.pitfalls[0].last_success == TODAY


async def test_a_flagged_booking_stretch_writes_a_pitfall_with_its_place():
    storage = MemoryStorage()
    llm = FakeLLM(SiteLessonsDraft(pitfalls=[{"text": 'Set 9+ under "Review score", not the 8+ chip', "step": 2}]))
    await write_site_lessons(job(booking_8_then_9()), storage, llm, today=TODAY)
    prompt = llm.prompts[0]
    assert "undone_choice" in prompt and "Rome" not in prompt and "ss={ss}" in prompt
    saved = parse(BOOKING, storage.texts[BOOKING])
    assert [p.text for p in saved.pitfalls] == ['Set 9+ under "Review score", not the 8+ chip']
    assert saved.pitfalls[0].place == "/searchresults.html checkbox Very good: 8+"


async def test_a_failed_lesson_is_replaced_when_the_visit_ends_well():
    stored = SiteLessons(site=BOOKING, paths=[
        lesson("Tick Very good 8+ for top rated", goal="rating filter", place="/searchresults.html checkbox Very good: 8+"),
        lesson("Old way", goal="sorting", place="/searchresults.html button Sort"),
    ])
    storage = MemoryStorage({BOOKING: render(stored)})
    llm = FakeLLM(SiteLessonsDraft(pitfalls=[{"text": "The 8+ chip is not the 9+ filter", "step": 2}], replace=["path2"]))
    await write_site_lessons(job(booking_8_then_9()), storage, llm, today=TODAY)
    saved = parse(BOOKING, storage.texts[BOOKING])
    assert saved.paths == [] and [p.text for p in saved.pitfalls] == ["The 8+ chip is not the 9+ filter"]


async def test_a_pitfall_stays_when_its_trap_is_hit_again():
    stored = SiteLessons(site=BOOKING, pitfalls=[
        lesson("The 8+ chip is not the 9+ filter", place="/searchresults.html checkbox Very good: 8+"),
    ])
    storage = MemoryStorage({BOOKING: render(stored)})
    await write_site_lessons(job(booking_8_then_9()), storage, FakeLLM(), today=TODAY)
    assert [p.text for p in parse(BOOKING, storage.texts[BOOKING]).pitfalls] == ["The 8+ chip is not the 9+ filter"]


async def test_a_place_with_the_users_data_is_not_stored():
    steps = [
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS, role="button", name="Signed in as ada@example.test", signals=(PAGE_UNCHANGED,)),
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS, role="button", name="Signed in as ada@example.test", signals=(PAGE_UNCHANGED,)),
    ]
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, FakeLLM(SiteLessonsDraft(pitfalls=[{"text": "The account button does nothing here", "step": 1}])), today=TODAY)
    assert "ada@" not in storage.texts[BOOKING]
    assert parse(BOOKING, storage.texts[BOOKING]).pitfalls[0].place == ""


async def test_a_place_with_a_name_the_user_wrote_in_lower_case_is_not_stored():
    steps = [
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS, role="button", name="Ann Lee (Genius level 2)", signals=(PAGE_UNCHANGED,)),
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS, role="button", name="Ann Lee (Genius level 2)", signals=(PAGE_UNCHANGED,)),
    ]
    storage = MemoryStorage()
    draft = SiteLessonsDraft(pitfalls=[{"text": "The account button does nothing here", "step": 1}])
    await write_site_lessons(job(steps, user_texts=("I'm ann lee, find hotels in Rome",)), storage, FakeLLM(draft), today=TODAY)
    saved = parse(BOOKING, storage.texts[BOOKING])
    assert "Ann Lee" not in storage.texts[BOOKING] and saved.pitfalls[0].place == ""


async def test_a_lesson_with_an_email_or_a_task_value_is_dropped():
    storage = MemoryStorage()
    llm = FakeLLM(SiteLessonsDraft(pitfalls=[
        {"text": "Sign in as ada@example.test first"},
        {"text": "Type Rome and pick the option"},
        {"text": "Pick the city by clicking its option"},
    ]))
    await write_site_lessons(job(booking_8_then_9()), storage, llm, today=TODAY)
    assert [p.text for p in parse(BOOKING, storage.texts[BOOKING]).pitfalls] == ["Pick the city by clicking its option"]


def shortcut(template, step, opens="results sorted by price"):
    return {"template": template, "step": step, "opens": opens}


async def test_a_template_is_kept_only_in_the_sites_own_words():
    steps = [StepRecord(action="click", url_before="https://www.kayak.com/", url_after=KAYAK + "&hl=en", role="button", name="Search")]
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(KAYAK_TEMPLATE + "&hl={hl}", 1)]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    saved = parse(KAYAK_SITE, storage.texts[KAYAK_SITE]).templates
    assert [(t.text, t.goal) for t in saved] == [(KAYAK_TEMPLATE, "results sorted by price")]

    bad = MemoryStorage()
    draft = SiteLessonsDraft(shortcuts=[
        shortcut("https://www.kayak.com/flights/BER-PAR/{date}?sort={sort}", 1),
    ])
    await write_site_lessons(job(steps), bad, FakeLLM(draft), today=TODAY)
    assert parse(KAYAK_SITE, bad.texts[KAYAK_SITE]).templates == []


async def test_a_visit_that_ends_on_a_card_keeps_the_results_shortcut():
    home, card = "https://www.booking.com/", "https://www.booking.com/hotel/it/roma.html?checkin=a"
    steps = [
        StepRecord(action="click", url_before=home, url_after=RESULTS, role="button", name="Search"),
        StepRecord(action="click", url_before=RESULTS, url_after=RESULTS + "&nflt=9", role="checkbox", name="9+", checked_before=False),
        StepRecord(action="click", url_before=RESULTS + "&nflt=9", url_after=card, role="link", name="Hotel Roma"),
        StepRecord(action="click", url_before=card, url_after=card, role="button", name="Rooms"),
    ]
    template = "https://www.booking.com/searchresults.html?ss={ss}&nflt={nflt}"
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 2, opens="results with filters set")]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    prompt = llm.prompts[0]
    shown = "2. https://www.booking.com/searchresults.html?ss={value1}&nflt={value2}"
    assert "Addresses this visit reached" in prompt and shown in prompt and "Rome" not in prompt
    assert [t.text for t in parse(BOOKING, storage.texts[BOOKING]).templates] == [template]


async def test_a_shortcut_from_a_flagged_step_or_no_address_is_dropped():
    flagged = "https://www.booking.com/searchresults.html?ss={ss}&nflt={nflt}"
    draft = SiteLessonsDraft(shortcuts=[shortcut(flagged, 2), shortcut(flagged, 9), shortcut(flagged, 4, opens="results with the rating filter")])
    storage = MemoryStorage()
    await write_site_lessons(job(booking_8_then_9()), storage, FakeLLM(draft), today=TODAY)
    saved = parse(BOOKING, storage.texts[BOOKING]).templates
    assert [(t.text, t.goal) for t in saved] == [(flagged, "results with the rating filter")]


async def test_no_shortcut_from_an_address_the_agent_opened_itself():
    template = "https://www.booking.com/searchresults.html?ss={ss}&nflt={nflt}"
    steps = [
        StepRecord(action="navigate", url_before="", url_after=RESULTS + "&nflt=9"),
        StepRecord(action="click", url_before=RESULTS + "&nflt=9", url_after=RESULTS + "&nflt=9", role="button", name="Map"),
    ]
    storage = MemoryStorage()
    # Step 2 only stays on the address step 1 opened.
    draft = SiteLessonsDraft(shortcuts=[shortcut(template, 1), shortcut(template, 2)])
    await write_site_lessons(job(steps), storage, FakeLLM(draft), today=TODAY)
    assert BOOKING not in storage.texts or parse(BOOKING, storage.texts[BOOKING]).templates == []


async def test_no_shortcut_from_a_visit_that_did_not_end_well():
    home = "https://www.booking.com/"
    template = "https://www.booking.com/searchresults.html?ss={ss}&nflt={nflt}"
    steps = [
        StepRecord(action="click", url_before=home, url_after=RESULTS + "&nflt=9", role="button", name="Search"),
        StepRecord(action="click", url_before=RESULTS + "&nflt=9", url_after=RESULTS + "&nflt=9", role="link", name="Next", result="browser_page_blocked"),
    ]
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 1)])), today=TODAY)
    assert BOOKING not in storage.texts or parse(BOOKING, storage.texts[BOOKING]).templates == []


async def test_no_path_from_a_visit_that_did_not_end_well():
    steps = booking_8_then_9() + [
        StepRecord(action="click", url_before=RESULTS + "&nflt=9", url_after=RESULTS + "&nflt=9", role="link", name="Next", result="browser_page_blocked"),
    ]
    draft = SiteLessonsDraft(
        paths=[{"text": 'Tick "Wonderful: 9+" under Review score', "goal": "rating filter", "step": 4}],
        pitfalls=[{"text": "The 8+ chip is not the 9+ filter", "step": 2}],
    )
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, FakeLLM(draft), today=TODAY)
    saved = parse(BOOKING, storage.texts[BOOKING])
    assert saved.paths == [] and [p.text for p in saved.pitfalls] == ["The 8+ chip is not the 9+ filter"]


def search_then_card(card: str, last_result: str = "ok") -> list[StepRecord]:
    return [
        StepRecord(action="click", url_before="https://www.booking.com/", url_after=RESULTS, role="button", name="Search"),
        StepRecord(action="click", url_before=RESULTS, url_after=card, role="link", name="Hotel", result=last_result),
    ]


async def test_a_clean_visit_to_another_card_of_a_known_kind_needs_no_model_call():
    storage, llm = MemoryStorage(), FakeLLM()
    await write_site_lessons(job(search_then_card("https://www.booking.com/hotel/pt/pestana-palace.html?checkin=a")), storage, llm, today=TODAY)
    await write_site_lessons(job(search_then_card("https://www.booking.com/hotel/pt/tivoli-oriente.html?checkin=b")), storage, llm, today=TODAY)
    assert len(llm.prompts) == 1


async def test_a_visit_that_ended_badly_without_flags_needs_no_model_call():
    llm = FakeLLM()
    await write_site_lessons(job(search_then_card("https://www.booking.com/hotel/pt/x.html", "browser_page_blocked")), MemoryStorage(), llm, today=TODAY)
    assert llm.prompts == []


async def test_a_value_the_agent_put_in_an_address_itself_stays_out_of_a_shortcut():
    opened = "https://www.booking.com/searchresults.html?ss=lisbon"
    steps = [
        StepRecord(action="navigate", url_before="", url_after=opened),
        StepRecord(action="click", url_before=opened, url_after=opened + "&nflt=9", role="checkbox", name="9+", checked_before=False),
    ]
    template = "https://www.booking.com/searchresults.html?ss=lisbon&nflt={nflt}"
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 2)]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps, ["find me a hotel in lisbon for two"]), storage, llm, today=TODAY)
    # Addresses carry the city as a placeholder; element names ("Lisbon Portugal") stay as the page shows them.
    assert "ss=lisbon" not in llm.prompts[0].casefold() and "ss={ss}" in llm.prompts[0]
    assert "lisbon" not in storage.texts[BOOKING]
    assert [t.text for t in parse(BOOKING, storage.texts[BOOKING]).templates] == ["https://www.booking.com/searchresults.html?nflt={nflt}"]


async def test_a_site_word_in_an_address_the_agent_opened_does_not_drop_a_pitfall():
    opened = "https://www.booking.com/searchresults.html?ss=Rome&order=price"
    steps = [StepRecord(action="navigate", url_before="", url_after=opened)] + [
        StepRecord(action="click", url_before=opened, url_after=opened, role="button", name="Sort", signals=(PAGE_UNCHANGED,))
        for _ in range(2)
    ]
    llm = FakeLLM(SiteLessonsDraft(pitfalls=[{"text": "The sort by price menu resets the rating filter", "step": 2}]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    assert [p.text for p in parse(BOOKING, storage.texts[BOOKING]).pitfalls] == ["The sort by price menu resets the rating filter"]


async def test_the_users_city_picked_from_a_suggestion_stays_out_of_a_shortcut():
    home, results = "https://www.booking.com/", "https://www.booking.com/searchresults.html?ss=lisbon"
    steps = [
        StepRecord(action="type", url_before=home, url_after=home, role="combobox", name="Where are you going?", value="Lis"),
        StepRecord(action="click", url_before=home, url_after=home, role="option", name="Lisbon Portugal"),
        StepRecord(action="click", url_before=home, url_after=results, role="button", name="Search"),
    ]
    template = "https://www.booking.com/searchresults.html?ss=lisbon"
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut("https://www.booking.com/searchresults.html?ss={ss}", 3), shortcut(template, 3, opens="x")]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps, ["find me a hotel in lisbon for two"]), storage, llm, today=TODAY)
    assert "lisbon" not in storage.texts[BOOKING]
    assert "lisbon" not in llm.prompts[0] and "ss={ss}" in llm.prompts[0]


async def test_a_visit_that_ended_badly_does_not_stop_a_later_one_from_learning_its_shortcut():
    template = "https://www.booking.com/searchresults.html?ss={ss}"
    storage, llm = MemoryStorage(), FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 1)]))
    def search(last_result: str) -> list[StepRecord]:
        return [
            StepRecord(action="click", url_before="https://www.booking.com/", url_after=RESULTS, role="button", name="Search"),
            StepRecord(action="click", url_before=RESULTS, url_after=RESULTS, role="link", name="Next", result=last_result),
        ]

    await write_site_lessons(job(search("browser_page_blocked")), storage, llm, today=TODAY)
    await write_site_lessons(job(search("ok")), storage, llm, today=TODAY)
    assert len(llm.prompts) == 1
    assert [t.text for t in parse(BOOKING, storage.texts[BOOKING]).templates] == [template]


async def test_the_same_template_again_keeps_its_failure_count():
    stored = SiteLessons(site=KAYAK_SITE, templates=[lesson(KAYAK_TEMPLATE, fails=1)])
    storage = MemoryStorage({KAYAK_SITE: render(stored)})
    steps = [
        StepRecord(action="navigate", url_before="", url_after=KAYAK),
        StepRecord(action="navigate", url_before=KAYAK, url_after="https://www.kayak.com/flights"),
        *[StepRecord(action="click", url_before="https://www.kayak.com/flights", url_after="https://www.kayak.com/flights", role="button", name="Swap", signals=(PAGE_UNCHANGED,)) for _ in range(2)],
        StepRecord(action="click", url_before="https://www.kayak.com/flights", url_after=KAYAK, role="button", name="Search"),
    ]
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(KAYAK_TEMPLATE, 5)]))
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    assert len(llm.prompts) == 1
    [template] = parse(KAYAK_SITE, storage.texts[KAYAK_SITE]).templates
    assert template.fails == 2 and template.until == TODAY + timedelta(days=30)


async def test_a_file_changed_during_the_model_call_is_merged_without_a_new_call():
    storage = MemoryStorage()

    def another_writer():
        storage.texts[BOOKING] = render(SiteLessons(site=BOOKING, pitfalls=[lesson("Close the map before filtering")]))

    llm = FakeLLM(SiteLessonsDraft(pitfalls=[{"text": "The 8+ chip is not the 9+ filter", "step": 2}]), during=another_writer)
    await write_site_lessons(job(booking_8_then_9()), storage, llm, today=TODAY)
    saved = parse(BOOKING, storage.texts[BOOKING])
    assert {p.text for p in saved.pitfalls} == {"Close the map before filtering", "The 8+ chip is not the 9+ filter"}
    assert len(llm.prompts) == 1 and storage.saves == 2


async def test_a_success_address_seen_before_calls_the_model_once():
    steps = [StepRecord(action="click", url_before="https://mail.example/", url_after="https://mail.example/inbox?id=7", role="link", name="Inbox")]
    storage = MemoryStorage()
    llm = FakeLLM()
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    assert len(llm.prompts) == 1
    assert "inbox" not in storage.texts["mail.example"]
    other = [StepRecord(action="click", url_before="https://mail.example/", url_after="https://mail.example/sent?page=2&q=x", role="link", name="Sent")]
    await write_site_lessons(job(other), storage, llm, today=TODAY)
    assert len(llm.prompts) == 2


async def test_a_template_that_failed_twice_is_paused():
    other = lesson("https://www.kayak.com/hotels/{city}", goal="hotel results")
    stored = SiteLessons(site=KAYAK_SITE, templates=[lesson(KAYAK_TEMPLATE, fails=1), other])
    storage = MemoryStorage({KAYAK_SITE: render(stored)})
    steps = [
        StepRecord(action="navigate", url_before="", url_after=KAYAK),
        StepRecord(action="navigate", url_before=KAYAK, url_after="https://www.kayak.com/flights"),
    ]
    await write_site_lessons(job(steps), storage, FakeLLM(), today=TODAY)
    paused, untouched = parse(KAYAK_SITE, storage.texts[KAYAK_SITE]).templates
    assert paused.until == TODAY + timedelta(days=30) and untouched == other


async def test_a_model_failure_is_logged_and_never_raises(caplog):
    storage = MemoryStorage()
    await write_site_lessons(job(booking_8_then_9()), storage, FakeLLM(error=RuntimeError("down at Rome")), today=TODAY)
    assert storage.texts == {} and "RuntimeError" in caplog.text
    # Where it failed is logged, its message is not: it can quote the task.
    assert "generate_object_router" in caplog.text and "Rome" not in caplog.text


async def test_steps_that_change_nothing_never_write_an_empty_file():
    steps = [StepRecord(action="scroll", url_before=RESULTS, url_after=RESULTS, signals=(PAGE_UNCHANGED,))]
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, FakeLLM(), today=TODAY)
    assert storage.texts == {}


@pytest.mark.parametrize("write", [True, False])
async def test_the_turn_schedules_the_writer_only_when_it_may_write(monkeypatch, tmp_path, write):
    import anton.core.session as session_module

    started = []

    async def fake_writer(job, storage, llm):
        started.append(job)

    monkeypatch.setattr(session_module, "write_site_lessons", fake_writer)
    session = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=MagicMock(base=tmp_path)))
    session._site_lessons_job = LessonJob(steps=[], user_texts=[], config=SiteLessonsConfig(dir=tmp_path, write=write))
    session._start_background_work("hi", trace=None)
    await session_module.asyncio.sleep(0)
    assert len(started) == (1 if write else 0) and session._site_lessons_job is None


async def test_the_model_sees_the_form_of_an_address_with_values_named_by_role():
    home = "https://www.kayak.com/flights"
    first = "https://www.kayak.com/flights/LIS-BCN/2027-02-10?fs=stops%3D~0&ucs=13ad15f"
    second = "https://www.kayak.com/flights/LIS-BCN/2027-02-10?fs=stops%3D~0&ucs=7mz1mf&sort=price_a"
    steps = [
        StepRecord(action="type", url_before=home, url_after=home, role="combobox", name="Origin location", value="Lisbon"),
        StepRecord(action="click", url_before=home, url_after=first, role="button", name="Search"),
        StepRecord(action="click", url_before=first, url_after=second, role="tab", name="Cheapest"),
    ]
    template = "https://www.kayak.com/flights/{from}-{to}/{date}?fs={fs}&sort={sort}"
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 3, opens="cheapest nonstop results for a route and date")]))
    storage = MemoryStorage()
    run_inputs = [("from", "Lisbon (LIS)"), ("to", "Barcelona (BCN)"), ("date", "2027-02-10")]
    kayak_job = LessonJob(
        steps=steps, user_texts=["Flights from Lisbon to Barcelona"], config=SiteLessonsConfig(dir=Path("/unused")),
        run_inputs=run_inputs,
    )
    await write_site_lessons(kayak_job, storage, llm, today=TODAY)
    prompt = llm.prompts[0]
    assert "3. https://www.kayak.com/flights/{from}-{to}/{date}?fs=stops=~0&ucs=7mz1mf&sort=price_a" in prompt
    assert "ucs=13ad15f" in prompt and "LIS" not in prompt and "2027" not in prompt
    assert [t.text for t in parse(KAYAK_SITE, storage.texts[KAYAK_SITE]).templates] == [template]


async def test_a_shortcut_whose_description_fails_is_kept_without_it():
    template = "https://www.booking.com/searchresults.html?ss={ss}"
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut(template, 1, opens="results for Rome")]))
    storage = MemoryStorage()
    steps = [StepRecord(action="click", url_before="https://www.booking.com/", url_after=RESULTS, role="button", name="Search")]
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    [saved] = parse(BOOKING, storage.texts[BOOKING]).templates
    assert (saved.text, saved.goal) == (template, "")


async def test_a_shortcut_loses_a_key_with_an_internal_id_and_is_kept():
    source = "https://www.booking.com/searchresults.html?ss=Rome&dest_id=-2167973&order=price"
    steps = [StepRecord(action="click", url_before="https://www.booking.com/", url_after=source, role="button", name="Search")]
    llm = FakeLLM(SiteLessonsDraft(shortcuts=[shortcut("https://www.booking.com/searchresults.html?ss={ss}&dest_id=-2167973&order=price", 1)]))
    storage = MemoryStorage()
    await write_site_lessons(job(steps), storage, llm, today=TODAY)
    [saved] = parse(BOOKING, storage.texts[BOOKING]).templates
    assert saved.text == "https://www.booking.com/searchresults.html?ss={ss}&order=price"
