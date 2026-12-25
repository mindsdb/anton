"""The preview policy: its default is today's rule, and a host added to it takes effect."""

from __future__ import annotations

import re
from dataclasses import replace
from urllib.parse import urlparse

import pytest

from anton.core.artifacts.preview_policy import (
    DEFAULT,
    JSDELIVR,
    PagePolicy,
    PreviewPolicy,
    host_names,
    no_host_but,
    pad_preview_policy,
    parse_preview_policy,
    preview_policy_json,
    preview_policy_of,
)
from anton.core.backends.wire import PREVIEW_POLICY_ENV
from anton.core.tools.generate_artifact.verifiers import verify_frontend

FONTS = "fonts.googleapis.com"
IMAGES = "images.example.test"
DATA = "data.example.test"

_STYLED_PAGE = (
    '<!doctype html><html><head><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">'
    '</head><body><img src="https://images.example.test/logo.png"><div id="a">x</div></body></html>'
)


def _urls(message: str) -> set[str]:
    """The URLs a warning names, each whole, so a check reads the host it names and not a substring."""
    return set(re.findall(r"https?://[^\s',]+", message))


def _hosts(message: str) -> set[str | None]:
    return {urlparse(url).hostname for url in _urls(message)}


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
    assert any({FONTS, IMAGES} <= _hosts(w) for w in warnings)


def test_a_style_and_an_image_host_added_to_the_policy_are_allowed():
    policy = _with_static(style_hosts=(FONTS,), img_hosts=(IMAGES,))
    assert not any("does not load" in w for w in verify_frontend(_STYLED_PAGE, is_fullstack=False, policy=policy).warnings)


def test_the_warning_names_the_hosts_the_policy_allows():
    policy = _with_static(style_hosts=(FONTS,))
    warnings = verify_frontend(_STYLED_PAGE, is_fullstack=False, policy=policy).warnings
    message = next(w for w in warnings if "does not load" in w)
    assert {"https://fonts.googleapis.com/"} <= _urls(message)
    assert "logo.png" in message and "css2" not in message


def test_the_warning_keeps_the_web_font_exception_under_the_default_and_a_custom_policy():
    for policy in (DEFAULT, _with_static(style_hosts=(FONTS,))):
        warnings = verify_frontend(_STYLED_PAGE, is_fullstack=False, policy=policy).warnings
        message = next(w for w in warnings if "does not load" in w)
        assert "a listed web font's" in message


def test_the_fast_static_prompt_names_the_extra_hosts_only_when_the_policy_has_them():
    from anton.core.tools.generate_artifact.fast_static import _external_hosts_sentence

    assert _external_hosts_sentence(DEFAULT) == (
        "The only external host is https://cdn.jsdelivr.net/npm/, "
        "for scripts, data files and WEB FONTS at pinned exact versions"
    )
    sentence = _external_hosts_sentence(_with_static(style_hosts=(FONTS,), img_hosts=(IMAGES,)))
    assert "only external host" not in sentence
    assert FONTS in sentence and IMAGES in sentence


def test_a_data_file_from_a_connect_host_is_allowed_and_jsdelivr_then_is_not():
    page = "<!doctype html><html><body><script>fetch('{url}')</script></body></html>"
    pinned = "https://{host}/npm/world-atlas@2.0.2/countries-110m.json"
    policy = _with_static(connect_hosts=(DATA,))

    ok = verify_frontend(page.format(url=pinned.format(host=DATA)), is_fullstack=False, policy=policy)
    refused = verify_frontend(page.format(url=pinned.format(host=JSDELIVR)), is_fullstack=False, policy=policy)

    assert not any("Absolute URL" in e for e in ok.errors)
    assert any(f"https://{DATA}/npm/" in e for e in refused.errors)


def test_a_page_with_no_connect_host_is_told_to_embed_its_data():
    page = "<!doctype html><html><body><script>fetch('https://cdn.jsdelivr.net/npm/a@1.0.0/b.json')</script></body></html>"
    errors = verify_frontend(page, is_fullstack=False, policy=_with_static(connect_hosts=())).errors
    absolute = next(e for e in errors if "Absolute URL" in e)
    assert "<package>@<exact version>" not in absolute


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


def test_the_report_check_reads_the_policy_its_runtime_passed(tmp_path, monkeypatch):
    from anton.core.artifacts import report_tools

    page = tmp_path / "report.html"
    page.write_text(
        '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width"></head>'
        '<body><img src="https://images.example.test/logo.png"></body></html>'
    )
    monkeypatch.setenv(PREVIEW_POLICY_ENV, preview_policy_json(_with_static(img_hosts=(IMAGES,))))
    report_tools.check(page)
    with pytest.raises(ValueError, match="external resources"):
        report_tools.check(page, policy=DEFAULT)


def test_a_policy_passed_to_a_pad_reads_back_as_it_was():
    policy = replace(_with_static(img_hosts=(IMAGES,)), live_app=replace(DEFAULT.live_app, style_hosts=(FONTS,)))
    assert pad_preview_policy({PREVIEW_POLICY_ENV: preview_policy_json(policy)}) == policy


@pytest.mark.parametrize("raw", [None, "", "not json", "[]", '{"version": 2}', '{"version": 1, "static": {}}'])
def test_a_pad_with_no_usable_policy_has_the_default(raw):
    assert pad_preview_policy({} if raw is None else {PREVIEW_POLICY_ENV: raw}) is DEFAULT


def test_a_data_host_that_extends_another_is_not_taken_for_it():
    policy = _with_static(connect_hosts=("cdn.x.test", "cdn.x.test.cn"))
    page = "<!doctype html><html><body><script>fetch('https://cdn.x.test.cn/npm/a@1.0.0/f.json')</script></body></html>"
    assert not any("Absolute URL" in e for e in verify_frontend(page, is_fullstack=False, policy=policy).errors)


_SENT = {
    "version": 1,
    "static": {"script_hosts": [JSDELIVR], "style_hosts": [FONTS], "connect_hosts": [JSDELIVR]},
    "live_app": {"script_hosts": [JSDELIVR], "style_hosts": [JSDELIVR], "connect_hosts": [JSDELIVR]},
}


def test_a_policy_the_host_sends_is_read():
    policy = parse_preview_policy(_SENT)
    assert policy.static.style_hosts == (FONTS,)
    assert policy.static.img_hosts == ()
    assert policy.live_app.img_hosts == ()


@pytest.mark.parametrize("sent", [
    None,
    "not an object",
    {**_SENT, "version": 2},
    {**_SENT, "version": True},
    {**_SENT, "static": None},
    {**_SENT, "static": {"script_hosts": []}},
    {**_SENT, "live_app": {"script_hosts": "cdn.jsdelivr.net"}},
    {**_SENT, "static": {"script_hosts": ["*.example.test"]}},
    {**_SENT, "static": {"script_hosts": ["CDN.example.test"]}},
    {**_SENT, "static": {"script_hosts": ["cdn.example.test:443"]}},
    {**_SENT, "static": {"script_hosts": ["https://cdn.example.test"]}},
    {**_SENT, "static": {"script_hosts": ["cdn.example.test'</script>"]}},
    {**_SENT, "static": {"script_hosts": ["localhost"]}},
    {**_SENT, "static": {"script_hosts": [JSDELIVR], "connect_hosts": [JSDELIVR],
                         "img_hosts": [f"h{i}.example.test" for i in range(17)]}},
    {**_SENT, "live_app": {"script_hosts": [JSDELIVR], "connect_hosts": ["data.example.test"]}},
])
def test_no_policy_or_one_that_does_not_parse_gives_the_default(sent):
    assert parse_preview_policy(sent) is DEFAULT


def test_a_session_without_a_policy_uses_the_default():
    class Session:
        preview_policy = parse_preview_policy(_SENT)

    assert preview_policy_of(object()) is DEFAULT
    assert preview_policy_of(Session()).static.style_hosts == (FONTS,)


@pytest.mark.parametrize("url", [
    "https://cdn.jsdelivr.net.evil.test/api/v1/prices",
    "https://cdn.jsdelivr.net@evil.test/api/v1/prices",
    "https://evil.test\\@cdn.jsdelivr.net/api/v1/prices",
    "http://cdn.jsdelivr.net/api/v1/prices",
])
def test_a_data_service_that_only_starts_like_an_allowed_host_is_caught(url):
    from anton.core.artifacts.live_data_guidance import data_service_in_page

    assert data_service_in_page(f"<script>fetch('{url}')</script>") == url


def test_a_session_keeps_the_policy_its_host_set_and_the_default_otherwise(make_session):
    policy = parse_preview_policy(_SENT)

    assert make_session(preview_policy=policy).preview_policy is policy
    assert make_session().preview_policy is DEFAULT
    assert make_session(preview_policy=_SENT).preview_policy is DEFAULT
