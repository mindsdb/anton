"""Proactive mode (ENG-5349): one short, useful next step after real work.

Off by default (``AntonSettings.proactive_mode`` / ``ANTON_PROACTIVE_MODE``),
so standalone anton and benchmark runs see the agent as before. A host turns
it on per session (cowork-server does for Cowork) and may also say, each turn,
what the person has done so far (``ChatSessionConfig.user_progress``): the
facts come from the host's records, never from the agent's guesses.

The section is fixed for the session, so it sits in the cache-stable part of
the prompt; the progress line changes between turns, so it rides the
volatile tail.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PROACTIVE_NEXT_STEPS = """\
PROACTIVE NEXT STEPS (replaces next-step suggestion):
- Answer fully first. After real work, you MAY end with ONE short sentence in the person's language \
offering one clear next step (never mid-work, never a list). Never repeat an offer; stop after two \
declined or ignored offers.
- Never suggest buying or upgrading; on the free plan skip heavy/frequent offers. Skip after quick facts, \
greetings, or closure.
- NEW PERSON: if WHERE THIS PERSON IS shows no artifact/schedule yet, offer in one sentence to turn plain \
conversation into a doc, plan, dashboard, or schedule."""

_PROGRESS_FIELDS = (
    "artifacts_total",
    "artifacts_in_conversation",
    "schedules_total",
    "connectors_total",
)


def _count(progress: Mapping[str, Any], key: str) -> int | None:
    value = progress.get(key)
    # bool is an int subclass; a True here is a host bug, not a count.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def clean_user_progress(raw: Any) -> dict[str, Any] | None:
    """Keep only the known fields with well-formed values; None when nothing is left.

    Hosts send this over the wire, so anything malformed is dropped rather
    than shown to the model.
    """
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in _PROGRESS_FIELDS:
        count = _count(raw, key)
        if count is not None:
            out[key] = count
    if isinstance(raw.get("first_conversation"), bool):
        out["first_conversation"] = raw["first_conversation"]
    plan = raw.get("plan")
    if isinstance(plan, str) and plan.strip() and len(plan) <= 32:
        out["plan"] = plan.strip().lower()
    return out or None


def progress_line(progress: Mapping[str, Any] | None) -> str:
    """WHERE THIS PERSON IS, for the volatile tail; empty without facts.

    Yes/no states, never raw counts: the line sits in the system prompt ahead
    of the history, so on Claude every change re-caches the whole history on
    the next turn (the reason memory is pinned for the conversation). A count
    changes after every artifact; "has made an artifact" flips once in a
    person's life. What was made in this conversation the agent reads from
    the history, so ``artifacts_in_conversation`` is accepted but not shown.
    """
    progress = clean_user_progress(progress)
    if not progress:
        return ""

    def yes_no(value: bool) -> str:
        return "yes" if value else "no"

    parts: list[str] = []
    if "artifacts_total" in progress:
        parts.append(f"has made an artifact: {yes_no(progress['artifacts_total'] > 0)}")
    if "schedules_total" in progress:
        parts.append(f"has a schedule: {yes_no(progress['schedules_total'] > 0)}")
    if "connectors_total" in progress:
        parts.append(f"has connected an app: {yes_no(progress['connectors_total'] > 0)}")
    if "first_conversation" in progress:
        parts.append(f"first conversation: {yes_no(progress['first_conversation'])}")
    if "plan" in progress:
        parts.append(f"plan: {progress['plan']}")
    if not parts:
        return ""
    line = "WHERE THIS PERSON IS (from the host's records): " + "; ".join(parts) + "."
    if progress.get("artifacts_total") == 0 and progress.get("schedules_total") == 0:
        line += " They have no artifact and no schedule yet: the NEW PERSON rule applies."
    return f"\n\n{line}"


__all__ = ["PROACTIVE_NEXT_STEPS", "clean_user_progress", "progress_line"]
