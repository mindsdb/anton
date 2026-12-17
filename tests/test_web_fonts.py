"""The web fonts a page may load (ENG-5497, ENG-5738): one verified list
(`styles/fonts.json`), which the style section, the verifier, the report
checker and the rules all read."""

from __future__ import annotations

import re

import pytest

from anton.core.artifacts import report_tools as rt
from anton.core.artifacts import web_fonts
from anton.core.artifacts.web_fonts import WEB_FONTS_GUIDANCE, is_font_url, is_web_font_stylesheet
from anton.core.tools.generate_artifact import prompts
from anton.core.tools.generate_artifact.verifiers import verify_frontend

PREVIEW_WARNING = "External resource the app preview does not load: "
UNLISTED = "Font not in the verified list: "
PLEX = web_fonts.font_file("IBM Plex Mono", 400)


def test_the_list_is_44_families_pinned_with_hashes():
    assert len(web_fonts.families()) == 44
    for family in web_fonts.families():
        assert web_fonts.weights(family), family
        for weight in web_fonts.weights(family):
            f = web_fonts.font_file(family, weight)
            assert re.fullmatch(r"https://cdn\.jsdelivr\.net/npm/@fontsource(-variable)?/[a-z0-9-]+@\d+\.\d+\.\d+/"
                                r"latin-[\w-]+\.css", f.css), f
            assert f.woff2.startswith(f.css.rsplit("/", 1)[0] + "/files/"), f
            assert f.css_sri.startswith("sha384-") and f.woff2_sri.startswith("sha384-"), f


def test_a_link_tag_carries_its_hash_and_cors():
    tag = web_fonts.link_tag(PLEX)
    assert tag == (f'<link rel="stylesheet" href="{PLEX.css}" integrity="{PLEX.css_sri}" '
                   'crossorigin="anonymous">')


@pytest.mark.parametrize("url", [
    "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5/latin-400.css",  # floating
    "https://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.3.2/index.css",  # not a listed file
    "https://cdn.jsdelivr.net/npm/@fontsource/roboto@5.3.0/index.css",  # not listed
    "http://cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.3.2/latin-400.css",
    "//cdn.jsdelivr.net/npm/@fontsource/ibm-plex-mono@5.3.2/latin-400.css",
    "https://fonts.googleapis.com/css2?family=Inter",
    "", None,
])
def test_anything_else_is_not_a_listed_stylesheet(url):
    assert not is_web_font_stylesheet(url)


@pytest.mark.parametrize("url", [
    "https://fonts.googleapis.com/css2?family=Inter", "https://fonts.gstatic.com/s/inter/v1/x.woff2",
    "https://cdn.jsdelivr.net/npm/@fontsource/roboto@5.3.0/index.css", "https://example.com/brand.woff2",
])
def test_font_urls_are_recognised(url):
    assert is_font_url(url)


_PAGE = (
    '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width">'
    "{link}<title>x</title></head><body><main id=\"m\"><h1>Hi</h1></main></body></html>"
)


def test_the_verifier_passes_a_listed_font_and_refuses_any_other():
    listed = verify_frontend(_PAGE.format(link=web_fonts.link_tag(PLEX)), is_fullstack=False)
    assert not [w for w in listed.warnings if w.startswith(PREVIEW_WARNING)], listed.warnings
    assert not [e for e in listed.errors if e.startswith(UNLISTED)], listed.errors

    for link in (
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">',
        "<style>@import url('https://fonts.googleapis.com/css2?family=Inter');</style>",
        "<style>@font-face{font-family:x;src:url(https://example.com/x.woff2)}</style>",
        '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@fontsource/roboto@5.3.0/index.css">',
    ):
        other = verify_frontend(_PAGE.format(link=link), is_fullstack=False)
        assert [e for e in other.errors if e.startswith(UNLISTED)], (link, other.errors)


def test_the_report_checker_passes_a_listed_font(tmp_path):
    page = tmp_path / "index.html"
    page.write_text(_PAGE.format(link=f'<link rel="stylesheet" href="{PLEX.css}">'))
    rt.check(page)  # raises ValueError on any problem

    page.write_text(_PAGE.format(link='<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'))
    with pytest.raises(ValueError, match="external resources"):
        rt.check(page)


def test_the_rules_name_the_style_sections_tags(tmp_path):
    rules = prompts.build_subagent_system_prompt(tmp_path)
    assert WEB_FONTS_GUIDANCE in rules
    assert "no external\n  stylesheet or web font but those under WEB FONTS" in rules
    assert "STYLE" in WEB_FONTS_GUIDANCE and "integrity" in WEB_FONTS_GUIDANCE
