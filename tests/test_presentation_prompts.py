"""Every page builder carries the craft rules, and slide presentations their own on top (ENG-5106)."""
import json
import re
from types import SimpleNamespace

import pytest

from anton.core.artifacts.presentation_guidance import CRAFT_GUIDANCE, PRESENTATION_GUIDANCE
from anton.core.llm.provider import LLMResponse, StreamComplete
from anton.core.tools.generate_artifact import component_page, fast_static, observed_data, prompts
from anton.core.tools.generate_artifact.state import BrowserCheck, GenState


@pytest.mark.parametrize("builder", [
    prompts.build_subagent_system_prompt,
    prompts.build_frontend_system_prompt,
])
def test_standard_page_builders_carry_the_craft_and_presentation_rules_once(builder, tmp_path):
    system = builder(tmp_path)
    assert system.count(CRAFT_GUIDANCE) == 1
    assert system.count(PRESENTATION_GUIDANCE) == 1
    # Craft comes first: the deck item builds on it.
    assert system.index(CRAFT_GUIDANCE) < system.index(PRESENTATION_GUIDANCE)


def test_the_rules_apply_to_decks_only_and_replace_the_app_defaults():
    head = PRESENTATION_GUIDANCE.split("\n", 4)[:4]
    assert "only when the request is a presentation" in " ".join(head)
    assert "skip this whole item otherwise" in " ".join(head)
    assert "replace the app defaults (the dark theme, the system sans, cards)" in PRESENTATION_GUIDANCE
    assert "replace CRAFT's screen scale and motion" in PRESENTATION_GUIDANCE
    assert "without the\n  'dark' theme on a light deck" in PRESENTATION_GUIDANCE


def test_the_rules_load_no_web_font_and_name_real_colours():
    # A published page may not load a web font (PREVIEW POLICY): system stacks only.
    for rules in (CRAFT_GUIDANCE, PRESENTATION_GUIDANCE):
        assert not re.search(r"fonts\.(googleapis|gstatic)\.com|@import|@font-face", rules)
    palettes = [line for line in PRESENTATION_GUIDANCE.splitlines() if line.count("#") >= 5]
    assert len(palettes) == 6
    for line in palettes:
        assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in re.findall(r"#\w+", line))


def test_the_rules_cover_the_deck_mechanics():
    for must in ("arrow keys", "counter", "full-screen", "URL hash", "@page", "Speaker notes"):
        assert must in PRESENTATION_GUIDANCE, must


def test_the_craft_rules_cover_every_page_and_keep_it_fast():
    for must in ("ONE accent", "4.5:1", "tabular-nums", "one spacing scale", "Never nest",
                 "reduced motion", "purple-blue", "FAST:", "no web font", "backdrop-filter",
                 "infinite animation"):
        assert must in CRAFT_GUIDANCE, must


async def test_the_fast_writer_hands_decks_to_the_html_writer_with_the_rules(tmp_path, monkeypatch):
    data = {"slides": [{"title": "Q3 results"}]}
    (tmp_path / "observed-data.json").write_text(json.dumps(data))
    html = ("<!doctype html><html lang=\"en\"><head><meta name=\"viewport\" "
            "content=\"width=device-width, initial-scale=1.0\"></head><body><main>Q3 results</main></body></html>")
    calls = []

    async def stream(**kwargs):
        calls.append(kwargs)
        yield StreamComplete(LLMResponse(content=component_page.FALLBACK if len(calls) == 1 else html))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live",
                        lambda *args, **kwargs: BrowserCheck(status="passed"))
    session = SimpleNamespace(history=[], _llm=SimpleNamespace(code_stream=stream))
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path,
                     slug="q3-deck", user_request="Make a presentation about Q3", act_first=True)

    result = await fast_static.run(state)

    assert result["status"] == "generated"
    assert "A slide presentation (deck, slides, pitch, talk) is never a CoworkPage" in calls[0]["system"]
    assert calls[-1]["system"].count(PRESENTATION_GUIDANCE) == 1
    assert calls[-1]["system"].count(CRAFT_GUIDANCE) == 1
    assert observed_data.strip_binding((tmp_path / "index.html").read_text()) == html
