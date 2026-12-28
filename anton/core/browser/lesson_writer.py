"""Write per-site lessons after a turn that used the browser, in the background.

Code first, per site visit: lessons whose place a good visit passed get a new
last success, and the URL template counts a success or a failure. The router
model is called only for a visit with flagged stretches or a success address
the stored template does not match. It sees the file's lessons and the steps
with the task's values as placeholders, never page text. Every lesson it
returns passes the filters before it is stored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from anton.core.browser.lesson_filters import (
    Placeholders,
    drop_reason,
    strip_language,
    task_values,
    template_drop_reason,
)
from anton.core.browser.lesson_store import (
    Lesson,
    LessonStorage,
    SiteLessons,
    add_path,
    add_pitfall,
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


class _LessonDraft(BaseModel):
    text: str = Field(description="One line, at most 200 characters, about using this site.")
    step: int | None = Field(
        default=None, description="The number of the step in the list where this lesson applies (for a path: its last step).",
    )


class _PathDraft(_LessonDraft):
    goal: str = Field(description='The kind of goal this path serves, in a few words, e.g. "hotel search with filters".')


class SiteLessonsDraft(BaseModel):
    """New lessons for one site from one visit."""

    url_template: str | None = Field(
        default=None,
        description=(
            "The results address as a template, built only from the success address in the steps: "
            "each part that changes with the task as a placeholder named after its query key or meaning "
            "(e.g. {checkin}), each name once, literal only the site's own fixed words. Keep only the query keys "
            "that set the search, its filters or its sort; leave out tracking, session and analytics keys. Null if none."
        ),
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

You get the site's current lessons and the steps of one visit. Values from the task are placeholders
({value1}, {email}, {ss}); page text is never shown. Flags mark wasted steps: value_not_applied (the site
did not take a value), repeat (the same step with no effect), loop (the same steps or addresses again),
undone_choice (a choice made and then taken back), page_unchanged.

Write:
- pitfalls: for each flagged stretch, what went wrong on this site and what works instead, if the steps show it;
- paths: the short way to the kind of goal this visit reached, when it ended without flags;
- url_template: only when the steps show a success address the current template does not match, with only the
  query keys that set the search, its filters or its sort.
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
    template: Lesson | None = None
    replace: list[str] = field(default_factory=list)


def _lesson_ids(lessons: SiteLessons) -> dict[str, Lesson]:
    ids = {f"path{i}": p for i, p in enumerate(lessons.paths, 1)}
    ids.update({f"pitfall{i}": p for i, p in enumerate(lessons.pitfalls, 1)})
    return ids


def _current_lessons(lessons: SiteLessons) -> str:
    lines = [f"template: {lessons.template.text}"] if lessons.template is not None else ["template: none"]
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
    success = ph.url(visit.success_url) if visit.success_url else "none"
    return (
        f"Site: {visit.site}\n\nCurrent lessons:\n{_current_lessons(lessons)}\n\n"
        f"Steps of this visit:\n" + "\n".join(lines) + f"\n\nSuccess address: {success}\n"
        f"The visit {'ended without flags' if visit.ended_well else 'did not end cleanly'}."
    )


def _needs_model(visit: SiteVisit, stretches: list[Stretch], lessons: SiteLessons) -> bool:
    if any(s.site == visit.site for s in stretches):
        return True
    if visit.success_url is None:
        return False
    if lessons.template is not None and template_matches(lessons.template.text, visit.success_url):
        return False
    # Without a template that matches, only a new kind of success address is
    # worth a call: the model saw this one before and kept no template.
    return url_shape(visit.success_url) != lessons.url_shape


def _changes(
    draft: SiteLessonsDraft, records: list[StepRecord], visit: SiteVisit, values: set[str], today: date,
) -> _Changes:
    """The draft's lessons that pass the filters, with places taken from the steps."""
    changes = _Changes(replace=list(draft.replace))
    site = visit.site

    def place_of(step: int | None) -> str:
        if step is None or not 1 <= step <= len(visit.steps):
            return ""
        record = records[visit.steps[step - 1]]
        where = place(record.url_before, record.role, record.name) if record.name else ""
        # Element names come from the page and can hold the user's own data.
        return where if where and drop_reason(where, site, values) is None else ""

    def kept(text: str, kind: str) -> bool:
        reason = drop_reason(text, site, values)
        if reason is not None:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": kind, "reason": reason})
        return reason is None

    for draft_path in draft.paths:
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
    # A template comes only from an address a clean visit reached.
    if draft.url_template and visit.success_url and visit.ended_well:
        template = strip_language(draft.url_template.strip())
        reason = template_drop_reason(template, visit.success_url, site, values)
        if reason is None:
            changes.template = Lesson(text=template, created=today, last_success=today)
        else:
            logger.info("site lesson dropped", extra={"event": "site_lesson_dropped", "kind": "template", "reason": reason})
    return changes


def _apply(lessons: SiteLessons, visit: SiteVisit, changes: _Changes, today: date) -> None:
    """Apply one visit to a site's lessons: no model needed, so it runs again
    unchanged on a copy someone else wrote in between."""
    if visit.ended_well:
        for lesson in lessons.paths + lessons.pitfalls:
            if lesson.place and lesson.place in visit.passed_places:
                lesson.last_success = today
    if visit.template_used:
        if visit.template_failed:
            template_failed(lessons, today)
        elif visit.ended_well:
            template_worked(lessons, today)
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
    same = lessons.template is not None and changes.template is not None and changes.template.text == lessons.template.text
    if changes.template is not None and not same:
        lessons.template = changes.template
    if visit.success_url:
        lessons.url_shape = url_shape(visit.success_url)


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
    snapshot: str | None, values: set[str], today: date,
) -> None:
    lessons = parse(visit.site, snapshot)
    changes = _Changes()
    if _needs_model(visit, stretches, lessons):
        prompt = _visit_prompt(job.steps, visit, stretches, lessons, Placeholders(values))
        changes = _changes(await _draft(llm, prompt), job.steps, visit, values, today)
    # The model call is the only await: the re-read, merge and save below run
    # without yielding, and no lock is held across the call.
    for _ in range(2):
        lessons = parse(visit.site, snapshot)
        _apply(lessons, visit, changes, today)
        text = render(lessons)
        if lessons.is_empty() and not lessons.url_shape and snapshot is None:
            return
        if text == snapshot or storage.save(visit.site, text, expected=snapshot):
            return
        snapshot = storage.load(visit.site)
    logger.info("site lessons not saved: the file kept changing", extra={"event": "site_lessons_conflict"})


async def write_site_lessons(job: LessonJob, storage: LessonStorage, llm: LLMClient, *, today: date | None = None) -> None:
    """Learn from one turn's browser steps. Never raises: a failure costs
    that site's lessons for this turn and is logged by type."""
    today = today or date.today()
    try:
        stretches = flag_wasted(job.steps)
        sites = sorted({r.site for r in job.steps if r.site is not None})
        snapshots = {site: storage.load(site) for site in sites}
        templates = {
            site: lessons.template.text
            for site in sites
            if (lessons := parse(site, snapshots[site])).template is not None
        }
        visits = host_visits(job.steps, stretches, templates)
        values = task_values(job.steps, job.user_texts, job.run_inputs)
    except Exception as exc:  # background work: never break the turn
        logger.warning("site lessons skipped: %s", type(exc).__name__)
        return
    for site, visit in visits.items():
        try:
            await _write_site(job, storage, llm, visit, stretches, snapshots.get(site), values, today)
        except Exception as exc:  # one site's failure must not cost the others
            logger.warning("site lessons for one site failed: %s", type(exc).__name__)
