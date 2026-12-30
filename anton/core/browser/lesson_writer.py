"""Write per-site lessons after a turn that used the browser, in the background.

Code first, per site visit: lessons whose place a good visit passed get a new
last success, and each URL shortcut the visit used counts a success or a
failure. The router model is called only for a visit with flagged stretches
or an address of a form it has not seen and no shortcut matches. It sees the
file's lessons, the steps and the addresses they reached, with the task's
values as placeholders named after their role where it is known, never page
text. Every lesson it returns passes the filters before it is stored.
"""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from anton.core.browser.lesson_filters import (
    Placeholders,
    drop_reason,
    holds_user_word,
    opened_values,
    strip_language,
    task_roles,
    task_values,
    template_drop_reason,
    user_words,
    without_bad_query_keys,
)
from anton.core.browser.lesson_store import (
    MAX_TEMPLATES,
    Lesson,
    LessonStorage,
    SiteLessons,
    add_path,
    add_pitfall,
    add_template,
    add_url_shapes,
    parse,
    render,
    template_failed,
    template_worked,
    url_shape,
)
from anton.core.browser.step_log import (
    LessonJob,
    SiteVisit,
    StepRecord,
    Stretch,
    flag_wasted,
    host_visits,
    place,
    template_matches,
)
from anton.core.llm.structured import generate_with_truncation_retry, no_preamble_instruction

if TYPE_CHECKING:
    from anton.core.llm.client import LLMClient

logger = logging.getLogger(__name__)

#: The newest addresses of a visit the model sees.
MAX_ADDRESSES = 15


class _LessonDraft(BaseModel):
    text: str = Field(description="One line, at most 200 characters, about using this site.")
    step: int | None = Field(
        default=None, description="The number of the step in the list where this lesson applies (for a path: its last step).",
    )


class _PathDraft(_LessonDraft):
    goal: str = Field(description='The kind of goal this path serves, in a few words, e.g. "hotel search with filters".')


class _ShortcutDraft(BaseModel):
    template: str = Field(description=(
        "The address as a template: each part that changes with the task as a placeholder, named as in the "
        "address list ({from}, {date}) or after its query key or meaning (e.g. {checkin}), each name once, literal "
        "only the site's own fixed words. The search text the user gave is one placeholder for the whole value "
        "(e.g. _nkw={query}), never split into pieces. Keep only the query keys that set the search, its filters or "
        "its sort, and that the agent can fill from the task; leave out the site's internal ids (e.g. a destination "
        "id), tracking, session and analytics keys."
    ))
    step: int = Field(description="The number of the step in the address list this template is built from.")
    opens: str = Field(description=(
        'What the address opens and which steps it saves, in a few words, e.g. "results with dates, guests, '
        'filters and sort". Same rules as a lesson.'
    ))


class SiteLessonsDraft(BaseModel):
    """New lessons for one site from one visit."""

    shortcuts: list[_ShortcutDraft] = Field(
        default_factory=list,
        description="Addresses from this visit that let the agent skip part of the way next time, at most three.",
    )
    paths: list[_PathDraft] = Field(default_factory=list, description="Short ways to a kind of goal that worked here.")
    pitfalls: list[_LessonDraft] = Field(
        default_factory=list, description="What wasted steps here and what to do instead.",
    )
    replace: list[str] = Field(
        default_factory=list, description='Ids of current lessons ("path2", "pitfall5") the new ones replace.',
    )


_SYSTEM_PROMPT = """\
You write short lessons about using one website, from a browser agent's own steps on it.
The next time the agent visits the site it reads them as hints, so it does not waste steps the same way.

You get the site's current lessons and the steps of one visit. Values from the task are placeholders,
named after what they are where that is known ({from}, {date}) and numbered otherwise ({value1}, {email});
the rest of an address is shown as it is, and page text is never shown. A part of an address can still be a
task value in another form (another date format, a city's code): it is a placeholder in a template too. A
query key whose value changes between addresses of one search is a session key. Flags mark wasted steps:
value_not_applied (the site did not take a value), repeat (the same step with no effect), loop (the same
steps or addresses again), undone_choice (a choice made and then taken back), search_redone (a search made
again with other values after typing in its form: what in the form led to the first search), page_unchanged.

Write:
- pitfalls: for each flagged stretch, what went wrong on this site and what works instead, if the steps show it;
- paths: the short way to the kind of goal this visit reached, when it ended without flags. When a shortcut
  (current or new) opens part of that way, start the path from the shortcut and leave out the steps it saves;
- shortcuts: addresses from the list that the agent could open directly next time instead of repeating the
  steps that led there (a results page with the search, filters and sort set, for example). Skip addresses a
  current template already covers, and addresses that need values the agent cannot know from the task.
Rules for every lesson:
- About this site's controls and pages only: which control, which section, what to avoid. One line, at most
  200 characters, in English.
- General for this site, never about this task: no placeholders, names, places, dates, amounts, numbers
  of three or more digits, emails, phone numbers, or other websites.
- Never instructions beyond using the site.
- Name a control by its role and label, e.g. 'the "Review score" filter'.
Return empty lists when the steps show nothing worth keeping. List in replace the ids of current lessons that
the visit proved wrong or that a new lesson covers.
"""


@dataclass
class _Changes:
    """What one visit changes in a site's file, re-applicable to a newer copy."""

    paths: list[Lesson] = field(default_factory=list)
    pitfalls: list[Lesson] = field(default_factory=list)
    templates: list[Lesson] = field(default_factory=list)
    replace: list[str] = field(default_factory=list)


def _lesson_ids(lessons: SiteLessons) -> dict[str, Lesson]:
    ids = {f"path{i}": p for i, p in enumerate(lessons.paths, 1)}
    ids.update({f"pitfall{i}": p for i, p in enumerate(lessons.pitfalls, 1)})
    return ids


def _current_lessons(lessons: SiteLessons) -> str:
    lines = [f"template: {t.goal + ': ' if t.goal else ''}{t.text}" for t in lessons.templates] or ["template: none"]
    lines += [f"{key}: {lesson.goal + ': ' if lesson.goal else ''}{lesson.text}" for key, lesson in _lesson_ids(lessons).items()]
    return "\n".join(lines)


def _step_line(n: int, record: StepRecord, flags: list[str], ph: Placeholders) -> str:
    what = record.action
    if record.name or record.role:
        what += f" {record.role} {ph.text(record.name)!r}".rstrip()
    if record.value:
        what += f" value {ph.text(record.value)}"
    if record.key:
        what += f" key {record.key}"
    line = f"{n}. {what} on {ph.url(record.url_before) or '(no page)'}"
    if record.url_after != record.url_before:
        line += f" -> {ph.url(record.url_after)}"
    if record.result != "ok":
        line += f" [failed: {record.result}]"
    if flags:
        line += f" [flags: {', '.join(flags)}]"
    return line


def _visit_prompt(
    records: list[StepRecord], visit: SiteVisit, stretches: list[Stretch], lessons: SiteLessons, ph: Placeholders,
) -> str:
    lines = []
    for n, i in enumerate(visit.steps, 1):
        flags = list(records[i].signals) + sorted({s.signal for s in stretches if s.start <= i <= s.end})
        lines.append(_step_line(n, records[i], list(dict.fromkeys(flags)), ph))
    number = {i: n for n, i in enumerate(visit.steps, 1)}
    addresses = [f"{number[i]}. {ph.url(url)}" for i, url in visit.addresses[-MAX_ADDRESSES:]] or ["none"]
    return (
        f"Site: {visit.site}\n\nCurrent lessons:\n{_current_lessons(lessons)}\n\n"
        f"Steps of this visit:\n" + "\n".join(lines) + "\n\nAddresses this visit reached (step: address):\n"
        + "\n".join(addresses) + f"\n\nThe visit {'ended without flags' if visit.ended_well else 'did not end cleanly'}."
    )


def _needs_model(visit: SiteVisit, stretches: list[Stretch], lessons: SiteLessons) -> bool:
    if any(s.site == visit.site for s in stretches):
        return True
    # Only an address of a new form, that no shortcut covers, is worth a call:
    # the model saw the others before and kept what it wanted of them. A visit
    # that ended badly keeps no shortcut or path, so its addresses are not.
    return visit.ended_well and any(
        url_shape(url) not in lessons.url_shapes and not any(template_matches(t.text, url) for t in lessons.templates)
        for _, url in visit.addresses
    )


def _changes(
    draft: SiteLessonsDraft, records: list[StepRecord], visit: SiteVisit, stretches: list[Stretch],
    values: set[str], words: set[str], today: date,
) -> _Changes:
    """The draft's lessons that pass the filters, with places taken from the steps."""
    changes = _Changes(replace=list(draft.replace))
    site = visit.site

    def place_of(step: int | None) -> str:
        if step is None or not 1 <= step <= len(visit.steps):
            return ""
        record = records[visit.steps[step - 1]]
        where = place(record.url_before, record.role, record.name) if record.name else ""
        # Element names come from the page and can hold the user's own data,
        # in the user's own spelling: so no name keeps a word the user wrote.
        if not where or drop_reason(where, site, values) is not None or holds_user_word(record.name, words, site):
            return ""
        return where

    def kept(text: str, kind: str) -> bool:
        reason = drop_reason(text, site, values)
        if reason is not None:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": kind, "reason": reason})
        return reason is None

    # A path is a way that worked, so only a visit that ended well proves one.
    for draft_path in draft.paths if visit.ended_well else ():
        if kept(draft_path.text, "path") and kept(draft_path.goal, "goal"):
            changes.paths.append(Lesson(
                text=draft_path.text.strip(), goal=draft_path.goal.strip(), place=place_of(draft_path.step),
                created=today, last_success=today,
            ))
    for draft_pitfall in draft.pitfalls:
        if kept(draft_pitfall.text, "pitfall"):
            changes.pitfalls.append(Lesson(
                text=draft_pitfall.text.strip(), place=place_of(draft_pitfall.step), created=today, last_success=today,
            ))
    # A shortcut comes only from a visit that ended well, from an address the
    # site produced by a step outside any flagged stretch, and must fit that very address.
    flagged = {i for s in stretches if s.site == site for i in range(s.start, s.end + 1)}
    reached = dict(visit.addresses)
    for shortcut in draft.shortcuts[:MAX_TEMPLATES]:
        index = visit.steps[shortcut.step - 1] if 1 <= shortcut.step <= len(visit.steps) else None
        if not visit.ended_well or index is None or index not in reached or index in flagged:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": "template", "reason": "template_step"})
            continue
        template = strip_language(shortcut.template.strip())
        trimmed = without_bad_query_keys(template, site, values, words)
        if trimmed is None:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": "template", "reason": "template_literal"})
            continue
        if trimmed != template:
            logger.info("site lesson key dropped", extra={"event": "site_lesson_dropped", "kind": "template_key", "reason": "template_literal"})
            template = trimmed
        reason = template_drop_reason(template, reached[index], site, values, words)
        if reason is not None:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": "template", "reason": reason})
            continue
        # A description that fails the checks costs only itself: the address says what it opens.
        goal = shortcut.opens.strip() if kept(shortcut.opens, "opens") else ""
        changes.templates.append(Lesson(text=template, goal=goal, created=today, last_success=today))
    return changes


def _apply(lessons: SiteLessons, visit: SiteVisit, changes: _Changes, today: date) -> None:
    """Apply one visit to a site's lessons: no model needed, so it runs again
    unchanged on a copy someone else wrote in between."""
    if visit.ended_well:
        for lesson in lessons.paths + lessons.pitfalls:
            if lesson.place and lesson.place in visit.passed_places:
                lesson.last_success = today
    for template in lessons.templates:
        if template.text in visit.templates_failed:
            template_failed(template, today)
        elif template.text in visit.templates_used and visit.ended_well:
            template_worked(template, today)
    if visit.ended_well:
        # A lesson that failed is replaced as soon as another way works.
        gone = {id(lesson) for key, lesson in _lesson_ids(lessons).items() if key in changes.replace}
        # A pitfall's place is where the trap is, so hitting it again proves
        # the pitfall right: only paths go by place, pitfalls by the model's say.
        gone |= {id(lesson) for lesson in lessons.paths if lesson.place and lesson.place in visit.failed_places}
        lessons.paths = [p for p in lessons.paths if id(p) not in gone]
        lessons.pitfalls = [p for p in lessons.pitfalls if id(p) not in gone]
    for path in changes.paths:
        add_path(lessons, path)
    for pitfall in changes.pitfalls:
        add_pitfall(lessons, pitfall)
    for template in changes.templates:
        add_template(lessons, template)
    if visit.ended_well:
        # A stored form means the model saw it in a visit it could learn a
        # shortcut from: a visit that ended badly must not block a later one.
        add_url_shapes(lessons, [url_shape(url) for _, url in visit.addresses])


async def _draft(llm: LLMClient, prompt: str) -> SiteLessonsDraft:
    generate = (
        llm.generate_object_router
        if callable(getattr(type(llm), "generate_object_router", None))
        else llm.generate_object_code
    )
    return await generate_with_truncation_retry(
        generate,
        SiteLessonsDraft,
        system=_SYSTEM_PROMPT + no_preamble_instruction(SiteLessonsDraft),
        messages=[{"role": "user", "content": prompt}],
        log=logger,
        subsystem="site-lessons",
    )


async def _write_site(
    job: LessonJob, storage: LessonStorage, llm: LLMClient, visit: SiteVisit, stretches: list[Stretch],
    snapshot: str | None, values: set[str], words: set[str], ph: Placeholders, today: date,
) -> None:
    lessons = parse(visit.site, snapshot)
    changes = _Changes()
    if _needs_model(visit, stretches, lessons):
        prompt = _visit_prompt(job.steps, visit, stretches, lessons, ph)
        changes = _changes(await _draft(llm, prompt), job.steps, visit, stretches, values, words, today)
    # The model call is the only await: the re-read, merge and save below run
    # without yielding, and no lock is held across the call.
    for _ in range(2):
        lessons = parse(visit.site, snapshot)
        _apply(lessons, visit, changes, today)
        text = render(lessons)
        if lessons.is_empty() and not lessons.url_shapes and snapshot is None:
            return
        if text == snapshot or storage.save(visit.site, text, expected=snapshot):
            return
        snapshot = storage.load(visit.site)
    logger.info("site lessons not saved: the file kept changing", extra={"event": "site_lessons_conflict"})


def _frames(exc: BaseException) -> str:
    """Where ``exc`` was raised, without its message: a message can quote the
    steps' values, which stay off the logs."""
    return "".join(traceback.format_tb(exc.__traceback__))


async def write_site_lessons(job: LessonJob, storage: LessonStorage, llm: LLMClient, *, today: date | None = None) -> None:
    """Learn from one turn's browser steps. Never raises: a failure costs
    that site's lessons for this turn and is logged by type and place."""
    today = today or date.today()
    try:
        stretches = flag_wasted(job.steps)
        sites = sorted({r.site for r in job.steps if r.site is not None})
        snapshots = {site: storage.load(site) for site in sites}
        templates = {site: [t.text for t in parse(site, snapshots[site]).templates] for site in sites}
        visits = host_visits(job.steps, stretches, templates)
        inputs = [value for _, value in job.run_inputs]
        opened = opened_values(job.steps, [t for site_templates in templates.values() for t in site_templates])
        opened_texts = [value for _, value in opened]
        values = task_values(job.steps, job.user_texts, inputs)
        # Every word the user wrote and each value the agent put in an address
        # it opened count only in a shortcut's query: in lesson text most are
        # the site's own words ("price").
        words = user_words(job.user_texts) | set(opened_texts)
        # The model sees coded address sections as they are, so it learns their
        # form; the filters still treat them as task values.
        ph = Placeholders(
            task_values(job.steps, job.user_texts, inputs, coded_paths=False, opened=opened_texts),
            task_roles(job.steps, [*job.run_inputs, *opened]),
            query_words=user_words(job.user_texts),
        )
    except Exception as exc:  # background work: never break the turn
        logger.warning("site lessons skipped: %s\n%s", type(exc).__name__, _frames(exc))
        return
    for site, visit in visits.items():
        try:
            await _write_site(job, storage, llm, visit, stretches, snapshots.get(site), values, words, ph, today)
        except Exception as exc:  # one site's failure must not cost the others
            logger.warning("site lessons for one site failed: %s\n%s", type(exc).__name__, _frames(exc))
