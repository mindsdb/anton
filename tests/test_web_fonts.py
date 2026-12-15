"""The web fonts a page may load (ENG-5497): one list, which the verifier,
the report checker and the rules all read."""

from __future__ import annotations

import re

import pytest

from anton.core.artifacts import report_tools as rt
from anton.core.artifacts.presentation_guidance import PRESENTATION_GUIDANCE
from anton.core.artifacts.web_fonts import WEB_FONTS, WEB_FONTS_GUIDANCE, is_web_font_stylesheet
from anton.core.tools.generate_artifact import prompts
from anton.core.tools.generate_artifact.verifiers import verify_frontend

PREVIEW_WARNING = "External resource the app preview does not load: "
INTER = "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.2/index.css"


def test_each_font_is_a_fontsource_package_at_one_exact_version():
    # cowork-self-hosted's e2e test finds NAME@VERSION written whole and checks the
    # render check's lock carries it, so each spec stays one literal string.
    for font in WEB_FONTS:
        assert re.fullmatch(r"@fontsource(-variable)?/[a-z0-9-]+@\d+\.\d+\.\d+", font.spec), font
        assert font.role in {"display", "text", "mono"}
    assert len({f.spec.rpartition("@")[0] for f in WEB_FONTS}) == len(WEB_FONTS)
    assert len({f.family for f in WEB_FONTS}) == len(WEB_FONTS)


@pytest.mark.parametrize("url", [
    INTER,
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/fraunces@5.3.2/opsz-italic.css",
    "https://cdn.jsdelivr.net/npm/@fontsource/instrument-serif@5.3.1/index.css",
])
def test_a_listed_font_stylesheet_is_one(url):
    assert is_web_font_stylesheet(url)


@pytest.mark.parametrize("url", [
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5/index.css",  # floating
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.1/index.css",  # not the carried version
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter/index.css",
    "https://cdn.jsdelivr.net/npm/@fontsource/roboto@5.3.0/index.css",  # not listed
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.2/../leaflet@1.9.4/dist/leaflet.css",
    "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.2/files/inter-latin-wght-normal.woff2",
    "http://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.2/index.css",
    "//cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.3.2/index.css",
    "https://fonts.googleapis.com/css2?family=Inter",
    "", None,
])
def test_anything_else_is_not(url):
    assert not is_web_font_stylesheet(url)


_PAGE = (
    '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width">'
    "{link}<title>x</title></head><body><main id=\"m\"><h1>Hi</h1></main></body></html>"
)


def test_the_verifier_passes_a_listed_font_and_warns_on_any_other():
    listed = verify_frontend(_PAGE.format(link=f'<link rel="stylesheet" href="{INTER}">'), is_fullstack=False)
    assert not [w for w in listed.warnings if w.startswith(PREVIEW_WARNING)], listed.warnings

    google = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'
    other = verify_frontend(_PAGE.format(link=google), is_fullstack=False)
    assert [w for w in other.warnings if w.startswith(PREVIEW_WARNING)], other.warnings


def test_the_report_checker_passes_a_listed_font(tmp_path):
    page = tmp_path / "index.html"
    page.write_text(_PAGE.format(link=f'<link rel="stylesheet" href="{INTER}">'))
    rt.check(page)  # raises ValueError on any problem

    page.write_text(_PAGE.format(link='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'))
    with pytest.raises(ValueError, match="external resources"):
        rt.check(page)


def test_the_rules_list_every_font_and_the_deck_pairs_only_listed_ones(tmp_path):
    rules = prompts.build_subagent_system_prompt(tmp_path)
    assert WEB_FONTS_GUIDANCE in rules
    assert "no external\n  stylesheet or web font but those under WEB FONTS" in rules
    for font in WEB_FONTS:
        assert f"`{font.spec}`" in WEB_FONTS_GUIDANCE
    block = PRESENTATION_GUIDANCE.split("WEB FONT PAIRINGS", 1)[1].split("Write the stack whole", 1)[0]
    pairs = [line.strip().split(", after ")[0].split(" / ") for line in block.splitlines() if ", after " in line]
    assert len(pairs) == 7
    families = {f.family for f in WEB_FONTS}
    for pair in pairs:
        assert len(pair) == 2 and set(pair) <= families, pair
