"""The preview policy: its default is today's rule."""

from __future__ import annotations

from anton.core.artifacts.preview_policy import (
    DEFAULT,
    JSDELIVR,
    PagePolicy,
    host_names,
    no_host_but,
)


def test_the_default_is_jsdelivr_for_scripts_and_data_and_a_live_apps_styles():
    assert DEFAULT.static == PagePolicy(script_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,))
    assert DEFAULT.live_app == PagePolicy(script_hosts=(JSDELIVR,), style_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,))
    assert DEFAULT.library_base == "https://cdn.jsdelivr.net/npm/"


def test_hosts_read_as_prose():
    assert host_names((JSDELIVR,)) == "jsDelivr"
    assert host_names((JSDELIVR, "a.test", "b.test")) == "jsDelivr, a.test and b.test"
    assert no_host_but(()) == "no other host"
