"""Proactive mode (ENG-5349): one short next-step offer after real work.

Off unless the host turns it on; the host's facts about the person ride the
volatile tail, and malformed facts never reach the model.
"""
import pytest

from anton.config.settings import AntonSettings
from anton.core.llm.proactive import PROACTIVE_NEXT_STEPS, clean_user_progress, progress_line
from anton.core.llm.prompt_builder import VOLATILE_CONTEXT_MARKER, ChatSystemPromptBuilder, SystemPromptContext

NEW = {"artifacts_total": 0, "artifacts_in_conversation": 0, "schedules_total": 0,
       "connectors_total": 0, "first_conversation": True, "plan": "free"}


def _build(**over) -> str:
    kwargs = dict(conversation_started="Tuesday", system_prompt_context=SystemPromptContext(),
                  proactive_dashboards=False, output_dir="/tmp/out", volatile_marker=True)
    return ChatSystemPromptBuilder().build(**{**kwargs, **over})


def test_the_setting_is_off_unless_the_env_turns_it_on(monkeypatch):
    monkeypatch.delenv("ANTON_PROACTIVE_MODE", raising=False)
    assert AntonSettings(_env_file=None).proactive_mode is False
    monkeypatch.setenv("ANTON_PROACTIVE_MODE", "true")
    assert AntonSettings(_env_file=None).proactive_mode is True


def test_off_the_prompt_is_exactly_as_before():
    assert _build() == _build(proactive_mode=False, progress_context="")
    assert "PROACTIVE NEXT STEPS" not in _build()


@pytest.mark.parametrize("lean", [False, True])
def test_on_the_rules_sit_in_the_cached_part_and_the_facts_in_the_volatile_tail(lean):
    prompt = _build(proactive_mode=True, progress_context=progress_line(NEW), lean=lean)
    stable, _, volatile = prompt.partition(VOLATILE_CONTEXT_MARKER)

    assert PROACTIVE_NEXT_STEPS in stable
    assert "WHERE THIS PERSON IS (from" in volatile and "WHERE THIS PERSON IS (from" not in stable


def test_the_rules_keep_to_what_was_agreed():
    rules = PROACTIVE_NEXT_STEPS
    for must in ("ONE short sentence", "Answer fully first", "Never repeat",
                 "declined or", "Never suggest buying or upgrading", "free plan",
                 "person's language", "NEW PERSON"):
        assert must in rules, must


def test_a_new_person_is_named_as_one():
    line = progress_line(NEW)
    assert "has made an artifact: no" in line and "has a schedule: no" in line
    assert "first conversation: yes" in line and "plan: free" in line
    assert "NEW PERSON rule applies" in line


def test_someone_with_work_is_not_called_new():
    line = progress_line({**NEW, "artifacts_total": 3, "first_conversation": False})
    assert "has made an artifact: yes" in line and "NEW PERSON" not in line


def test_unknown_counts_never_make_someone_new():
    assert "NEW PERSON" not in progress_line({"artifacts_total": 0})


@pytest.mark.parametrize("raw", [None, "x", [], {}, {"artifacts_total": True},
                                 {"artifacts_total": -1}, {"plan": ""}, {"secret": "x"}])
def test_malformed_facts_are_dropped(raw):
    assert clean_user_progress(raw) is None
    assert progress_line(raw) == ""


def test_only_known_fields_survive():
    assert clean_user_progress({"schedules_total": 2, "email": "a@b.c", "plan": " Plus "}) == {
        "schedules_total": 2, "plan": "plus"}


@pytest.mark.asyncio
async def test_a_session_reads_the_facts_only_with_proactive_mode_on(make_session):
    on = make_session(proactive_mode=True, user_progress=NEW)
    off = make_session(proactive_mode=False, user_progress=NEW)

    on_prompt = await on._build_system_prompt("hi")
    off_prompt = await off._build_system_prompt("hi")
    assert "PROACTIVE NEXT STEPS" in on_prompt and "NEW PERSON rule applies" in on_prompt
    assert "PROACTIVE NEXT STEPS" not in off_prompt and "WHERE THIS PERSON IS (from" not in off_prompt


def test_the_line_holds_still_while_counts_grow_so_the_history_stays_cached():
    """On Claude the line sits ahead of the history: a change re-caches all of
    it. More artifacts, schedules or apps of the same kind change nothing."""
    some = {**NEW, "artifacts_total": 1, "artifacts_in_conversation": 1, "schedules_total": 1,
            "connectors_total": 1, "first_conversation": False}
    more = {**some, "artifacts_total": 9, "artifacts_in_conversation": 4, "schedules_total": 3,
            "connectors_total": 5}
    assert progress_line(some) == progress_line(more)
    assert progress_line(NEW) != progress_line(some)


def test_only_unshown_facts_say_nothing():
    assert progress_line({"artifacts_in_conversation": 2}) == ""
