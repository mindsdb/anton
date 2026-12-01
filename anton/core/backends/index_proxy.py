"""Serves a private package index to one install, holding its credentials here.

A package install runs code the agent can reach: pip runs as the project venv's
own Python, and both pip and uv start package build backends that inherit
their environment and can read their arguments. So an index password must not
travel in either. ``IndexProxy`` listens on 127.0.0.1 for the length of one
install. The installer gets a URL that names the proxy, a random secret and an
index number; the proxy forwards each request to the real index and adds the
credentials itself. What the agent's code can learn is that URL, which reaches
the index only from this computer and only while the install runs.

Index pages and redirects return local links to specific upstream resources.
The proxy holds the full URL, including any signed query the index supplies
for a download on another origin. Only the index origin gets its own
credentials.
It reaches the index with the installer's own transport settings
(``Transport``: its CA bundle, client certificate and HTTP proxy), so a
corporate network keeps working. Standard library only.
"""

from __future__ import annotations

import base64
import hmac
import html
import http.server
import json
import re
import secrets
import ssl
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, quote, unquote, urljoin, urlsplit, urlunsplit

#: Response types whose text can carry absolute links to the index's host.
_PAGE_TYPES = ("text/html", "application/json", "application/vnd.pypi.simple")
_CHUNK = 1 << 16
_REDIRECTS = (301, 302, 303, 307, 308)


@dataclass(frozen=True)
class Transport:
    """How the installer itself would reach an index: the CA bundle (a file or
    a folder) it trusts, its client certificate, and its HTTP proxy. A field
    left None takes Python's default, which reads ``SSL_CERT_FILE`` and the
    ``*_proxy`` variables."""

    ca: str | None = None
    client_cert: str | None = None
    proxy: str | None = None
    #: Hosts the installer is told to trust without verification
    #: (``PIP_TRUSTED_HOST``, ``UV_INSECURE_HOST``): ``host`` or ``host:port``,
    #: possibly with a scheme.
    insecure_hosts: tuple[str, ...] = ()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hands every redirect back, so the proxy decides where credentials go."""

    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class _Upstream:
    scheme: str
    netloc: str  # host[:port], with no credentials
    authorization: str | None
    query: str  # a token the index takes in its query string, or ""

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self.netloc}"


class IndexProxy:
    """A credential-holding index proxy on 127.0.0.1, for ``with`` one install."""

    def __init__(self, transport: Transport | None = None) -> None:
        self._secret = secrets.token_urlsafe(24)
        self._upstreams: list[_Upstream] = []
        transport = transport or Transport()
        self._opener = _opener(transport)
        self._download_opener = _opener(replace(transport, client_cert=None)) if transport.client_cert else self._opener
        self._transport = transport
        self._lax_openers: dict[bool, urllib.request.OpenerDirector] = {}
        self._links: dict[str, tuple[_Upstream, str]] = {}
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> IndexProxy:
        proxy = self

        class Handler(_Handler):
            owner = proxy

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def opener_for(self, url: str, *, own_origin: bool) -> urllib.request.OpenerDirector:
        """The opener for ``url``: one that skips TLS verification only for a host
        the installer itself is told to trust unverified."""
        if not _is_insecure_host(url, self._transport.insecure_hosts):
            return self._opener if own_origin else self._download_opener
        if own_origin not in self._lax_openers:
            transport = self._transport if own_origin else replace(self._transport, client_cert=None)
            self._lax_openers[own_origin] = _opener(transport, verify=False)
        return self._lax_openers[own_origin]

    def _prefix(self, index: int) -> str:
        assert self._server is not None, "use IndexProxy in a with block"
        return f"http://127.0.0.1:{self._server.server_address[1]}/{self._secret}/{index}"

    def route(self, url: str, *, username: str | None = None, password: str | None = None) -> str:
        """The proxy URL standing for ``url``, with no credentials in it.

        Credentials come from the URL's userinfo, or from ``username`` and
        ``password`` (uv's ``UV_INDEX_<NAME>_USERNAME``/``_PASSWORD``). A
        query string travels to the index with every request, since indexes
        that take a token there want it on each one.
        """
        parts = urlsplit(url)
        host = parts.netloc.rpartition("@")[2]
        if parts.username is not None:
            username = unquote(parts.username)
            password = unquote(parts.password or "")
        if username and not password:
            # A user name alone: the installer would ask its .netrc or keyring
            # for the password, which only this side may hold.
            password = _stored_password(url, username)
        authorization = None
        if username is not None or password is not None:
            token = base64.b64encode(f"{username or ''}:{password or ''}".encode()).decode()
            authorization = f"Basic {token}"
        self._upstreams.append(
            _Upstream(scheme=parts.scheme, netloc=host, authorization=authorization, query=parts.query)
        )
        return self._prefix(len(self._upstreams) - 1) + parts.path

    def _link(
        self, upstream: _Upstream, base: str, reference: str, *, metadata: bool = False, filename: str | None = None
    ) -> str:
        """A local link for exactly the URL the registry announced, for this install."""
        target = urlsplit(urljoin(base, reference))
        if target.scheme not in {"http", "https"} or not target.hostname or target.username is not None:
            return "/unavailable"
        query = target.query
        if _same_origin(target.geturl(), upstream) and upstream.query:
            # Preserve signed URLs byte-for-byte. Only add parameters the index
            # did not already include when it supplied the link.
            keys = {key for key, _ in parse_qsl(query, keep_blank_values=True)}
            for field in upstream.query.split("&"):
                pairs = parse_qsl(field, keep_blank_values=True)
                if pairs and pairs[0][0] not in keys:
                    query = "&".join(filter(None, (query, field)))
        name = filename or unquote(target.path.rsplit("/", 1)[-1])
        # The client uses distribution filenames to identify packages. Other
        # paths, including signed storage object names, can stay entirely local.
        if "/" in name or not name.lower().endswith((".whl", ".zip", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz")):
            name = "resource"
        name = quote(name, safe="")
        path = f"/{self._secret}/links/{secrets.token_urlsafe(18)}/{name}"
        target = target._replace(query=query)
        fragment = target.fragment
        target = target._replace(fragment="")
        self._links[path] = upstream, target.geturl()
        if metadata:
            # PEP 658 clients append .metadata to the artifact's path.
            self._links[path + ".metadata"] = upstream, target._replace(path=target.path + ".metadata").geturl()
        if re.fullmatch(r"[A-Za-z0-9_-]+=[A-Fa-f0-9]+", fragment):
            return path + "#" + fragment
        return path

    def _upstream_for(self, path: str) -> tuple[_Upstream, str] | None:
        if path in self._links:
            return self._links[path]
        _, secret, index, rest = (path.split("/", 3) + ["", "", "", ""])[:4]
        if not hmac.compare_digest(secret, self._secret) or not index.isascii() or not index.isdecimal() or len(index) > 9:
            return None
        number = int(index)
        if number >= len(self._upstreams):
            return None
        upstream = self._upstreams[number]
        resource, _, query = rest.partition("?")
        query = "&".join(part for part in (query, upstream.query) if part)
        return upstream, urlunsplit((upstream.scheme, upstream.netloc, "/" + resource.lstrip("/"), query, ""))


class _IndexHTML(HTMLParser):
    """Locate actual start tags, including quoted, unquoted and entity-encoded attributes."""

    def __init__(self, source: str, base: str) -> None:
        super().__init__()
        self.base = base
        self._base_seen = False
        self._line_offsets = [0, *(match.end() for match in re.finditer("\n", source))]
        self.tags: list[tuple[int, int, str, list[tuple[str, str | None]]]] = []
        self.feed(source)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not any(key in {"href", "src", "data-provenance"} for key, _ in attrs):
            return
        if tag == "base" and not self._base_seen:
            value = dict(attrs).get("href")
            if value:
                self.base = urljoin(self.base, value)
                self._base_seen = True
        line, column = self.getpos()
        start = self._line_offsets[line - 1] + column
        self.tags.append((start, start + len(self.get_starttag_text()), tag, attrs))


def _rewritten(body: bytes, kind: str, base: str, link: Callable[..., str]) -> bytes:
    if "json" in kind:
        page = json.loads(body)
        if not isinstance(page, dict) or not isinstance(page.get("files"), list):
            return body
        for file in page["files"]:
            if not isinstance(file, dict):
                raise ValueError("Invalid package index entry")
            if isinstance(file.get("url"), str):
                metadata = bool(file.get("core-metadata") or file.get("dist-info-metadata"))
                filename = file.get("filename")
                file["url"] = link(base, file["url"], metadata=metadata, filename=filename if isinstance(filename, str) else None)
            if isinstance(file.get("provenance"), str):
                file["provenance"] = link(base, file["provenance"])
        return json.dumps(page).encode()
    source = body.decode("utf-8")
    parsed = _IndexHTML(source, base)
    chunks: list[str] = []
    end = 0
    for start, stop, tag, attrs in parsed.tags:
        chunks.append(source[end:start])
        chunks.append("<" + tag)
        metadata = any(key in {"data-core-metadata", "data-dist-info-metadata"} for key, _ in attrs)
        for key, value in attrs:
            if value is not None and key in {"href", "src", "data-provenance"}:
                value = "/" if tag == "base" else link(parsed.base, value, metadata=metadata and key == "href")
            chunks.append(" " + key)
            if value is not None:
                chunks.append('="' + html.escape(value, quote=True) + '"')
        chunks.append("/>" if source[start:stop].endswith("/>") else ">")
        end = stop
    chunks.append(source[end:])
    return "".join(chunks).encode()


def _stored_password(url: str, username: str) -> str:
    """The password the server's own ``.netrc`` or keyring holds for ``username``
    at the index ``url``, as an installer given a bare user name would look it up;
    empty when there is none (the user name then goes with an empty password, as
    pip sends it, which is how a token used as the user name is read)."""
    import netrc

    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        entry = netrc.netrc().authenticators(host)
    except (OSError, netrc.NetrcParseError):
        entry = None
    if entry and entry[0] == username and entry[2]:
        return entry[2]
    try:
        import keyring

        bare = parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()
        for service in (bare, parts.netloc.rpartition("@")[2]):
            password = keyring.get_password(service, username)
            if password:
                return password
    except Exception:  # noqa: BLE001 - no keyring, or no usable backend
        pass
    return ""


def _is_insecure_host(url: str, hosts: tuple[str, ...]) -> bool:
    """Whether one of ``hosts`` (``host``, ``host:port`` or a URL) names ``url``'s host,
    as pip's ``--trusted-host`` does: with no port, any port matches."""
    try:
        target = urlsplit(url)
        host, port = target.hostname, target.port or (443 if target.scheme == "https" else 80)
        for entry in hosts:
            entry = entry if "://" in entry else "//" + entry
            parts = urlsplit(entry)
            if host and host == parts.hostname and parts.port in (None, port):
                return True
    except ValueError:
        pass
    return False


def _opener(transport: Transport, *, verify: bool = True) -> urllib.request.OpenerDirector:
    # With no CA configured, the OS trust store, as minds_client does: a
    # corporate CA installed there (and in no file) verifies as it does for
    # pip's truststore and uv's native TLS. A configured CA is the installer's
    # only trust, so it is loaded into the default context instead.
    context: ssl.SSLContext | None = None
    if not transport.ca:
        try:
            import truststore

            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            pass
    if not verify:
        context = ssl._create_unverified_context()
    if context is None:
        context = ssl.create_default_context()
    if transport.ca and verify:
        if Path(transport.ca).is_dir():
            context.load_verify_locations(capath=transport.ca)
        else:
            context.load_verify_locations(cafile=transport.ca)
    if transport.client_cert:
        context.load_cert_chain(transport.client_cert)
    handlers: list[urllib.request.BaseHandler] = [_NoRedirect(), urllib.request.HTTPSHandler(context=context)]
    if transport.proxy:
        handlers.append(urllib.request.ProxyHandler({"http": transport.proxy, "https": transport.proxy}))
    return urllib.request.build_opener(*handlers)


def _same_origin(url: str, upstream: _Upstream) -> bool:
    parts = urlsplit(url)
    return parts.scheme == upstream.scheme and parts.netloc == upstream.netloc


class _Handler(http.server.BaseHTTPRequestHandler):
    owner: IndexProxy

    def log_message(self, *args: object) -> None:
        pass

    def do_HEAD(self) -> None:
        self._forward(head=True)

    def do_GET(self) -> None:
        self._forward(head=False)

    def _forward(self, *, head: bool) -> None:
        found = self.owner._upstream_for(self.path)
        if found is None:
            self.send_error(404)
            return
        upstream, url = found
        response = self._fetch(url, upstream, head=head)
        if response is None:
            self.send_error(502)
            return
        with response:
            location = response.headers.get("Location")
            if response.status in _REDIRECTS and location:
                target = self.owner._link(upstream, url, location)
                self.send_response(response.status)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            kind = response.headers.get("Content-Type", "")
            if kind.startswith(_PAGE_TYPES) and not head:
                try:
                    body = _rewritten(
                        response.read(), kind, url,
                        lambda base, ref, **kwargs: self.owner._link(upstream, base, ref, **kwargs),
                    )
                except (UnicodeError, ValueError):
                    self.send_error(502, "Invalid package index page")
                    return
            else:
                body = None
            self.send_response(response.status)
            if kind:
                self.send_header("Content-Type", kind)
            if body is not None:
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            for header in ("Accept-Ranges", "Content-Range"):
                if response.headers.get(header):
                    self.send_header(header, response.headers[header])
            length = response.headers.get("Content-Length")
            if length:
                self.send_header("Content-Length", length)
            self.end_headers()
            if head:
                return
            while chunk := response.read(_CHUNK):
                self.wfile.write(chunk)

    def _fetch(self, url: str, upstream: _Upstream, *, head: bool):
        """The index's answer for ``url``, or None when it can't be reached.

        Redirects are not followed here (``_NoRedirect``): the caller hands
        them back to the installer.
        """
        request = urllib.request.Request(url, method="HEAD" if head else "GET")
        request.add_header("Accept-Encoding", "identity")
        for name in ("Accept", "User-Agent", "Range"):
            if self.headers.get(name):
                request.add_header(name, self.headers[name])
        own_origin = _same_origin(url, upstream)
        opener = self.owner.opener_for(url, own_origin=own_origin)
        if own_origin and upstream.authorization is not None:
            request.add_header("Authorization", upstream.authorization)
        try:
            return opener.open(request, timeout=60)
        except urllib.error.HTTPError as error:
            return error
        except OSError:
            return None
