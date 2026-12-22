"""The hosts a web artifact may load from, in Cowork's preview and once published.

One value that anton writes pages to and checks them against. The default is the
rule every surface allows today: jsDelivr for scripts and pinned data files, and
for a live app's stylesheets too. Path shapes (the exact-version `/npm/` data
file, the Tailwind v4 rule) stay with the checks and take their host from here.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

_log = logging.getLogger(__name__)

JSDELIVR = "cdn.jsdelivr.net"
VERSION = 1
# A lower-case DNS name with at least one dot: no scheme, port, path or wildcard.
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]")
# Hosts per list: enough for any real policy, and it keeps prompts short.
_MAX_HOSTS = 16
_HOST_LISTS = ("script_hosts", "style_hosts", "img_hosts", "connect_hosts")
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

    @property
    def hosts(self) -> tuple[str, ...]:
        """Every host this page may reach, for a gate that does not tell resource types apart."""
        return tuple(dict.fromkeys(self.script_hosts + self.style_hosts + self.img_hosts + self.connect_hosts))

    @property
    def library_base(self) -> str:
        """The npm base anton names in the library URLs it writes for this page."""
        return f"https://{self.script_hosts[0]}/npm/"


@dataclass(frozen=True)
class PreviewPolicy:
    """A static page (the app preview, a published page) and a live app's own address."""

    static: PagePolicy
    live_app: PagePolicy

    def page(self, *, live_app: bool) -> PagePolicy:
        return self.live_app if live_app else self.static

    @property
    def library_base(self) -> str:
        """The npm base of a static page, which every prompt but a live app's names."""
        return self.static.library_base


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


def fill_hosts(text: str, policy: PreviewPolicy, *, live_app: bool = False) -> str:
    """Fill a prompt's host placeholders for one kind of page.

    The `{more_...}` ones name what the policy allows beyond the fixed text, so they are empty by default."""
    page = policy.page(live_app=live_app)
    library = page.script_hosts[0]
    # A live app's own prompt section already says its library host serves stylesheets.
    known = (library,) if live_app else ()
    more_scripts = _also_loads("a script", page.script_hosts, but=(library,))
    more_styles = _also_loads("a stylesheet", page.style_hosts, but=known)
    more_images = _also_loads("an image", page.img_hosts, but=known)
    data_files = f" and data files from {host_names(page.connect_hosts)}" if page.connect_hosts else ""
    data_bases = [f"https://{host}/npm/" for host in page.connect_hosts or (library,)]
    fills = {
        "{library_base}": page.library_base,
        "{data_files}": f"{more_styles}{data_files}{more_images}",
        "{data_bases}": " or ".join(f"`{base}`" for base in data_bases),
        "{data_packages}": " or ".join(f"`{base}<package>@<exact version>/...`" for base in data_bases),
        "{more_scripts}": more_scripts,
        "{more_styles}": more_styles,
        "{more_images}": more_images,
    }
    for placeholder, value in fills.items():
        text = text.replace(placeholder, value)
    return text


def _also_loads(what: str, hosts: tuple[str, ...], *, but: tuple[str, ...]) -> str:
    more = [f"`{host_url(host)}`" for host in hosts if host not in but]
    return f" ({what} from {' or '.join(more)} loads too)" if more else ""


def parse_preview_policy(value: object) -> PreviewPolicy:
    """The policy a host sent, or DEFAULT when it sent none or one that does not parse.

    Wire shape: `{"version": 1, "static": {...}, "live_app": {...}}`, each page
    kind holding lists of hosts under `script_hosts`, `style_hosts`, `img_hosts`
    and `connect_hosts`. A missing list allows nothing; other keys are ignored.
    A policy with any bad part is dropped whole, never applied in part."""
    if value is None:
        return DEFAULT
    try:
        if not isinstance(value, dict) or value.get("version") != VERSION or isinstance(value.get("version"), bool):
            raise ValueError("not a version 1 policy")
        policy = PreviewPolicy(static=_parse_page(value.get("static")), live_app=_parse_page(value.get("live_app")))
    except ValueError as error:
        _log.warning("preview policy ignored, using the default: %s", error)
        return DEFAULT
    return policy


def preview_policy_json(policy: PreviewPolicy) -> str:
    """The policy in the wire shape `parse_preview_policy` reads."""
    return json.dumps({"version": VERSION, **asdict(policy)})


def pad_preview_policy(environ: Mapping[str, str]) -> PreviewPolicy:
    """The session's policy as its scratchpad runtime passed it, or DEFAULT."""
    from anton.core.backends.wire import PREVIEW_POLICY_ENV

    raw = environ.get(PREVIEW_POLICY_ENV)
    if not raw:
        return DEFAULT
    try:
        return parse_preview_policy(json.loads(raw))
    except ValueError:
        _log.warning("preview policy ignored, using the default: not JSON")
        return DEFAULT


def _parse_page(value: object) -> PagePolicy:
    if not isinstance(value, dict):
        raise ValueError("a page kind is not an object")
    lists = {name: _parse_hosts(value.get(name, []), name) for name in _HOST_LISTS}
    if not lists["script_hosts"]:
        raise ValueError("a page kind has no script host")
    # Prompts and the page runtime fetch data files, such as the world atlas, from the library host.
    if lists["script_hosts"][0] not in lists["connect_hosts"]:
        raise ValueError("a page kind's first script host is not one of its data hosts")
    return PagePolicy(**lists)


def _parse_hosts(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > _MAX_HOSTS:
        raise ValueError(f"{name} is not a list of at most {_MAX_HOSTS} hosts")
    if not all(isinstance(host, str) and _HOST.fullmatch(host) for host in value):
        raise ValueError(f"{name} holds a value that is not a lower-case host name")
    return tuple(dict.fromkeys(value))


def preview_policy_of(session: object) -> PreviewPolicy:
    """The policy a session was built with, or DEFAULT for one that has none."""
    policy = getattr(session, "preview_policy", None)
    return policy if isinstance(policy, PreviewPolicy) else DEFAULT
