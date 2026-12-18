"""The preview policy: its default is today's rule, and a host added to it takes effect."""

from __future__ import annotations

from dataclasses import replace

import pytest

from anton.core.artifacts.preview_policy import (
    DEFAULT,
    JSDELIVR,
    PagePolicy,
    PreviewPolicy,
    host_names,
    no_host_but,
)
from anton.core.tools.generate_artifact.verifiers import verify_frontend

FONTS = "fonts.googleapis.com"
IMAGES = "images.example.test"
DATA = "data.example.test"

_STYLED_PAGE = (
    '<!doctype html><html><head><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'
    '</head><body><img src="https://images.example.test/logo.png"><div id="a">x</div></body></html>'
)


def _with_static(**hosts) -> PreviewPolicy:
    return replace(DEFAULT, static=replace(DEFAULT.static, **hosts))


def test_the_default_is_jsdelivr_for_scripts_and_data_and_a_live_apps_styles():
    assert DEFAULT.static == PagePolicy(script_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,))
    assert DEFAULT.live_app == PagePolicy(script_hosts=(JSDELIVR,), style_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,))
    assert DEFAULT.library_base == "https://cdn.jsdelivr.net/npm/"


def test_hosts_read_as_prose():
    assert host_names((JSDELIVR,)) == "jsDelivr"
    assert host_names((JSDELIVR, "a.test", "b.test")) == "jsDelivr, a.test and b.test"
    assert no_host_but(()) == "no other host"


def test_a_static_pages_external_stylesheet_and_image_warn_under_the_default():
    warnings = verify_frontend(_STYLED_PAGE, is_fullstack=False).warnings
    assert any("fonts.googleapis.com" in w and "images.example.test" in w for w in warnings)


def test_a_style_and_an_image_host_added_to_the_policy_are_allowed():
    policy = _with_static(style_hosts=(FONTS,), img_hosts=(IMAGES,))
    assert not any("does not load" in w for w in verify_frontend(_STYLED_PAGE, is_fullstack=False, policy=policy).warnings)


def test_the_warning_names_the_hosts_the_policy_allows():
    policy = _with_static(style_hosts=(FONTS,))
    warnings = verify_frontend(_STYLED_PAGE, is_fullstack=False, policy=policy).warnings
    message = next(w for w in warnings if "does not load" in w)
    assert "stylesheets only from https://fonts.googleapis.com/ and no external image" in message
    assert "put other styles in a <style> block and embed images as data: URIs" in message
    assert "logo.png" in message and "css2" not in message


def test_a_data_file_from_a_connect_host_is_allowed_and_jsdelivr_then_is_not():
    page = "<!doctype html><html><body><script>fetch('{url}')</script></body></html>"
    pinned = "https://{host}/npm/world-atlas@2.0.2/countries-110m.json"
    policy = _with_static(connect_hosts=(DATA,))

    ok = verify_frontend(page.format(url=pinned.format(host=DATA)), is_fullstack=False, policy=policy)
    refused = verify_frontend(page.format(url=pinned.format(host=JSDELIVR)), is_fullstack=False, policy=policy)

    assert not any("Absolute URL" in e for e in ok.errors)
    assert any(f"https://{DATA}/npm/<package>@<exact version>/..." in e for e in refused.errors)


def test_a_page_with_no_connect_host_is_told_to_embed_its_data():
    page = "<!doctype html><html><body><script>fetch('https://cdn.jsdelivr.net/npm/a@1.0.0/b.json')</script></body></html>"
    errors = verify_frontend(page, is_fullstack=False, policy=_with_static(connect_hosts=())).errors
    assert any(e.endswith("Embed the data in the page.") for e in errors)


def test_a_live_app_loads_scripts_only_from_its_script_hosts():
    page = '<!doctype html><html><head><script src="https://unpkg.com/x@1.0.0/x.js"></script></head><body></body></html>'
    policy = replace(DEFAULT, live_app=replace(DEFAULT.live_app, script_hosts=(JSDELIVR, "unpkg.com")))

    assert any("Script from a host a live app does not load" in e for e in verify_frontend(page, is_fullstack=True, live_app=True).errors)
    assert not any(
        "Script from a host" in e for e in verify_frontend(page, is_fullstack=True, live_app=True, policy=policy).errors
    )


def test_the_data_service_check_skips_only_the_policys_data_hosts():
    from anton.core.artifacts.live_data_guidance import data_service_in_page

    page = "<script>fetch('https://data.example.test/v1/prices')</script>"
    assert data_service_in_page(page) == "https://data.example.test/v1/prices"
    assert data_service_in_page(page, allowed_hosts=(DATA,)) is None


def test_the_report_check_allows_an_image_host_the_policy_allows(tmp_path):
    from anton.core.artifacts import report_tools

    page = tmp_path / "report.html"
    page.write_text(
        '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width"></head>'
        '<body><img src="https://images.example.test/logo.png"></body></html>'
    )
    with pytest.raises(ValueError, match="external resources"):
        report_tools.check(page)
    report_tools.check(page, policy=_with_static(img_hosts=(IMAGES,)))


def test_a_deck_loads_its_libraries_from_the_library_base():
    from anton.core.tools.generate_artifact import component_page

    runtime = (component_page.HERE / "presentation.js").read_text()
    moved = component_page._with_library_base(runtime, "https://cdn.example.test/npm/")

    assert "const base = 'https://cdn.example.test/npm/';" in moved
    assert "cdn.jsdelivr.net" not in moved
    assert component_page._with_library_base(runtime, DEFAULT.library_base) == runtime


def test_a_data_host_that_extends_another_is_not_taken_for_it():
    policy = _with_static(connect_hosts=("cdn.x.test", "cdn.x.test.cn"))
    page = "<!doctype html><html><body><script>fetch('https://cdn.x.test.cn/npm/a@1.0.0/f.json')</script></body></html>"
    assert not any("Absolute URL" in e for e in verify_frontend(page, is_fullstack=False, policy=policy).errors)
