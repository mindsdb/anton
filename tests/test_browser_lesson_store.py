"""Site lessons storage: the file format, the caps, and the storage interface."""

from __future__ import annotations

from datetime import date, timedelta

from anton.core.browser.lesson_store import (
    MAX_PATHS,
    MAX_PITFALLS,
    MAX_TEMPLATES,
    MAX_URL_SHAPES,
    FileLessonStorage,
    Lesson,
    SiteLessons,
    add_path,
    add_pitfall,
    add_template,
    add_url_shapes,
    filename,
    parse,
    render,
    render_hints,
    template_failed,
    template_worked,
)
from anton.core.browser.step_log import site_key

TODAY = date(2026, 12, 25)
SITE = "www.booking.com"


def lesson(text: str, days_ago: int = 0, **kw) -> Lesson:
    day = TODAY - timedelta(days=days_ago)
    return Lesson(text=text, created=day, last_success=day, **kw)


def full() -> SiteLessons:
    return SiteLessons(
        site=SITE,
        templates=[lesson("https://www.booking.com/searchresults.html?ss={city}&nflt={filters}", goal="results with filters")],
        paths=[lesson("City by option click, dates, Search, then filters", goal="hotel search", place="/ combobox Where are you going?")],
        pitfalls=[lesson("Do not press Enter in the city field: it picks an old suggestion", place="/ combobox Where")],
    )


class MemoryStorage:
    """A storage that keeps text in a dict, as a cloud host might."""

    def __init__(self) -> None:
        self.texts: dict[str, str] = {}

    def load(self, site: str) -> str | None:
        return self.texts.get(site)

    def save(self, site: str, text: str, *, expected: str | None) -> bool:
        if self.texts.get(site) != expected:
            return False
        self.texts[site] = text
        return True


def test_round_trip():
    lessons = full()
    lessons.templates[0].fails = 1
    lessons.url_shapes = ["0123456789abcdef", "fedcba9876543210"]
    text = render(lessons)
    assert text.startswith("# Site lessons: www.booking.com\n")
    assert parse(SITE, text) == lessons


def test_comment_markers_and_newlines_in_text_cannot_forge_structure():
    lessons = SiteLessons(site=SITE, pitfalls=[lesson("a --> b\n## URL template\n- x")])
    parsed = parse(SITE, render(lessons))
    assert parsed.templates == [] and len(parsed.pitfalls) == 1


def test_broken_manual_lines_are_skipped_and_the_rest_kept():
    text = render(full()) + "\n- no metadata here\n- bad date <!-- created:yesterday -->\nrandom text\n"
    text = text.replace("## Pitfalls\n", "## Pitfalls\n- <!-- created:2026-01-01 -->\n")
    parsed = parse(SITE, text)
    assert parsed == full()


def test_an_unknown_section_is_ignored():
    text = render(full()).replace("## Pitfalls", "## Notes")
    assert parse(SITE, text).pitfalls == []


def test_file_storage_round_trip_and_stale_expected(tmp_path):
    storage = FileLessonStorage(tmp_path / "lessons")
    assert storage.load(SITE) is None
    first = render(full())
    assert storage.save(SITE, first, expected=None) is True
    assert storage.load(SITE) == first
    assert (tmp_path / "lessons" / "www.booking.com.md").exists()
    # Someone else wrote in between: the save is refused.
    assert storage.save(SITE, "other", expected=None) is False
    assert storage.save(SITE, render(SiteLessons(site=SITE)), expected=first) is True


def test_the_same_code_works_with_another_storage():
    storage = MemoryStorage()
    assert storage.save(SITE, render(full()), expected=None)
    assert parse(SITE, storage.load(SITE)) == full()
    assert storage.save(SITE, "x", expected="stale") is False


def test_similar_hosts_get_different_files():
    assert filename("kayak.com") != filename("kayakc.om")
    assert filename("google.com/travel/flights") == "google.com~travel~flights.md"
    assert filename("www.kayak.com") == "www.kayak.com.md"


def test_unsafe_keys_get_no_file():
    assert filename("Kayak.com") is None
    assert filename("a_b.com") is None
    assert filename("../etc") is None
    assert filename("") is None


def test_a_file_whose_header_names_another_site_is_refused(tmp_path):
    storage = FileLessonStorage(tmp_path)
    (tmp_path / "www.booking.com.md").write_text(render(SiteLessons(site="evil.example")), encoding="utf-8")
    assert storage.load(SITE) is None
    assert storage.save(SITE, render(full()), expected=None) is False


def test_google_flights_maps_to_its_composite_key():
    assert site_key("https://www.google.com/travel/flights/search?tfs=x") == "google.com/travel/flights"


def test_non_web_pages_have_no_key():
    assert site_key("about:blank") is None and site_key("file:///x") is None


def test_caps_evict_the_oldest_success():
    lessons = SiteLessons(site=SITE)
    for i in range(MAX_PITFALLS + 2):
        add_pitfall(lessons, lesson(f"pitfall {i}", days_ago=i))
    assert len(lessons.pitfalls) == MAX_PITFALLS
    assert {p.text for p in lessons.pitfalls} == {f"pitfall {i}" for i in range(MAX_PITFALLS)}
    for i in range(MAX_PATHS + 1):
        add_path(lessons, lesson(f"path {i}", days_ago=10 - i, goal=f"goal {i}"))
    assert [p.text for p in lessons.paths] == ["path 1", "path 2", "path 3"]


def test_a_path_with_the_same_goal_replaces_the_old_one():
    lessons = full()
    add_path(lessons, lesson("A shorter way", goal="Hotel search"))
    assert [p.text for p in lessons.paths] == ["A shorter way"]


def test_the_parser_applies_the_caps():
    lessons = SiteLessons(site=SITE, pitfalls=[lesson(f"p{i}", days_ago=i) for i in range(MAX_PITFALLS + 3)])
    assert len(parse(SITE, render(lessons)).pitfalls) == MAX_PITFALLS


def test_two_template_failures_in_a_row_pause_it_for_30_days():
    lessons = full()
    template = lessons.templates[0]
    template_failed(template, TODAY)
    assert template.until is None and "URL shortcuts" in render_hints(lessons, TODAY)
    template_failed(template, TODAY)
    assert template.until == TODAY + timedelta(days=30)
    assert "URL shortcuts" not in render_hints(lessons, TODAY + timedelta(days=29))
    assert "URL shortcuts" in render_hints(lessons, TODAY + timedelta(days=30))
    template_worked(template, TODAY)
    assert (template.fails, template.until) == (0, None)


def test_shortcuts_one_per_goal_up_to_the_cap():
    lessons = full()
    same = lesson("https://www.booking.com/searchresults.html?ss={city}&nflt={filters}", goal="other words")
    add_template(lessons, same)
    assert lessons.templates == full().templates
    add_template(lessons, lesson("https://www.booking.com/searchresults.html?ss={city}", goal="Results with filters"))
    assert [t.text for t in lessons.templates] == ["https://www.booking.com/searchresults.html?ss={city}"]
    for i in range(MAX_TEMPLATES + 1):
        add_template(lessons, lesson(f"https://www.booking.com/p{i}?q={{q}}", days_ago=i, goal=f"goal {i}"))
    assert len(lessons.templates) == MAX_TEMPLATES
    assert "https://www.booking.com/p3?q={q}" not in [t.text for t in lessons.templates]


def test_url_shapes_keep_the_newest_without_repeats():
    lessons = SiteLessons(site=SITE)
    add_url_shapes(lessons, [f"{i:x}" for i in range(MAX_URL_SHAPES + 5)])
    add_url_shapes(lessons, ["5"])
    assert len(lessons.url_shapes) == MAX_URL_SHAPES and lessons.url_shapes[-1] == "5"
    assert parse(SITE, render(lessons)).url_shapes == lessons.url_shapes


def test_hints_carry_no_metadata():
    hints = render_hints(full(), TODAY)
    assert "<!--" not in hints and "created" not in hints and "place:" not in hints
    assert "- hotel search: City by option click" in hints
    assert "- results with filters: https://www.booking.com/searchresults.html?ss={city}" in hints


def test_after_the_pause_one_failure_does_not_pause_again():
    template = full().templates[0]
    template_failed(template, TODAY)
    template_failed(template, TODAY)
    later = TODAY + timedelta(days=31)
    template_failed(template, later)
    assert (template.fails, template.until) == (1, None)
