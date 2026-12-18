"""The hosts a web artifact may load from, in Cowork's preview and once published.

One value that anton writes pages to and checks them against. The default is the
rule every surface allows today: jsDelivr for scripts and pinned data files, and
for a live app's stylesheets too. Path shapes (the exact-version `/npm/` data
file, the Tailwind v4 rule) stay with the checks and take their host from here.
"""

from __future__ import annotations

from dataclasses import dataclass

JSDELIVR = "cdn.jsdelivr.net"
# How prose names a host; any other host is named as written.
_HOST_NAMES = {JSDELIVR: "jsDelivr"}


@dataclass(frozen=True)
class PagePolicy:
    """What one kind of page may load from other hosts, by resource type.

    Hosts are lower-case names without scheme or port. An empty tuple allows no
    external host for that type."""

    script_hosts: tuple[str, ...] = ()
    style_hosts: tuple[str, ...] = ()
    img_hosts: tuple[str, ...] = ()
    # Hosts a page may fetch a pinned data file from.
    connect_hosts: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreviewPolicy:
    """A static page (the app preview, a published page) and a live app's own address."""

    static: PagePolicy
    live_app: PagePolicy
    version: int = 1

    def page(self, *, live_app: bool) -> PagePolicy:
        return self.live_app if live_app else self.static

    @property
    def library_host(self) -> str:
        """The host anton names in the library and data-file URLs it writes."""
        return self.static.script_hosts[0]

    @property
    def library_base(self) -> str:
        return f"https://{self.library_host}/npm/"


DEFAULT = PreviewPolicy(
    static=PagePolicy(script_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,)),
    live_app=PagePolicy(script_hosts=(JSDELIVR,), style_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,)),
)


def host_url(host: str) -> str:
    """The address prose names for a host: jsDelivr's npm path, else the host's root."""
    return f"https://{host}/npm/" if host == JSDELIVR else f"https://{host}/"


def host_urls(hosts: tuple[str, ...]) -> str:
    return " or ".join(host_url(host) for host in hosts)


def host_names(hosts: tuple[str, ...]) -> str:
    """The hosts as prose: `jsDelivr`, or `a, b and c`."""
    names = [_HOST_NAMES.get(host, host) for host in hosts]
    if len(names) < 2:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def no_host_but(hosts: tuple[str, ...]) -> str:
    """`no host but jsDelivr`, or `no other host` when there is none."""
    return f"no host but {host_names(hosts)}" if hosts else "no other host"
