"""Serves a private package index to one install, holding its credentials here.

A package install runs code the agent can reach: pip runs as the project venv's
own Python, and both pip and uv start package build backends that inherit
their environment and can read their arguments. So an index password must not
travel in either. ``IndexProxy`` listens on 127.0.0.1 for the length of one
install. The installer gets a URL that names the proxy, a random secret and an
index number; the proxy forwards each request to the real index and adds the
credentials itself. What the agent's code can learn is that URL, which reaches
the index only from this computer and only while the install runs.

Index pages are rewritten so their absolute links to the index's own host
point back at the proxy; links to other hosts are left alone and fetched
without credentials. A redirect within the index's origin comes back as a
proxy URL, so the next request carries the credentials again; one that leaves
the origin is passed on as it is and fetched without them, as pip and uv do.
It reaches the index with the installer's own transport settings
(``Transport``: its CA bundle, client certificate and HTTP proxy), so a
corporate network keeps working. Standard library only.
"""

from __future__ import annotations

import base64
import hmac
import http.server
import re
import secrets
import ssl
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlencode, urljoin, urlsplit, urlunsplit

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
        self._opener = _opener(transport or Transport())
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
        authorization = None
        if username is not None or password is not None:
            token = base64.b64encode(f"{username or ''}:{password or ''}".encode()).decode()
            authorization = f"Basic {token}"
        self._upstreams.append(
            _Upstream(scheme=parts.scheme, netloc=host, authorization=authorization, query=parts.query)
        )
        return self._prefix(len(self._upstreams) - 1) + parts.path

    def _upstream_for(self, path: str) -> tuple[int, _Upstream, str] | None:
        _, secret, index, rest = (path.split("/", 3) + ["", "", "", ""])[:4]
        if not hmac.compare_digest(secret, self._secret) or not index.isdigit():
            return None
        number = int(index)
        if number >= len(self._upstreams):
            return None
        return number, self._upstreams[number], "/" + rest


#: A link relative to the host's root, in an HTML attribute or a PEP 691 "url".
_ROOT_RELATIVE = re.compile(rb'''((?:href|src)\s*=\s*["']|"url"\s*:\s*")/(?!/)''')


#: An absolute (or scheme-relative) URL in a page.
_ABSOLUTE_LINK = re.compile(rb"(?:https?:)?//[^\s\"'<>]+")


def _rewritten(body: bytes, origin: str, prefix: str, held_query: str = "") -> bytes:
    """An index page whose links to ``origin`` lead back through the proxy.

    Absolute links to the index's host take the proxy's prefix. Links relative
    to the host's root (``/files/...``) would resolve outside the prefix, so
    they take its path. Relative links already resolve under it. A query
    token the index takes (``held_query``) is removed from every link that
    leads through the proxy, as from a redirect: the proxy adds it to each
    request it forwards, and the installer must never see it. A link to
    another host keeps what the index wrote, since the installer follows it
    directly.
    """
    body = body.replace(origin.encode(), prefix.encode())
    prefix_path = urlsplit(prefix).path.encode()
    body = _ROOT_RELATIVE.sub(lambda m: m.group(1) + prefix_path + b"/", body)
    pairs = [pair for key, value in parse_qsl(held_query, keep_blank_values=True) for pair in _spellings(key, value)]
    if not pairs:
        return body

    def stripped(text: bytes) -> bytes:
        for pair in pairs:
            # The pair as a query parameter: first in the query (with the
            # separator after it), after another one, or alone.
            end = rb"(?=[\s\"'<>#&]|$)"
            pattern = re.escape(pair)
            text = re.sub(rb"(?<=\?)" + pattern + rb"(?:&amp;|&)(?!amp;)", b"", text)
            text = re.sub(rb"(?:&amp;|&)" + pattern + end, b"", text)
            text = re.sub(rb"(?<=\?)" + pattern + end, b"", text)
        return text

    # An absolute link to another host is the installer's own request, which
    # the proxy never sees or completes: it keeps the token the index put in it.
    out: list[bytes] = []
    position = 0
    for link in _ABSOLUTE_LINK.finditer(body):
        out.append(stripped(body[position:link.start()]))
        url = link.group(0)
        out.append(stripped(url) if url.startswith(prefix.encode()) else url)
        position = link.end()
    out.append(stripped(body[position:]))
    return b"".join(out)


def _spellings(key: str, value: str) -> set[bytes]:
    """``key=value`` as a page may write it: plain or percent-encoded."""
    return {
        f"{k}={v}".encode()
        for k in {key, quote(key, safe=""), quote_plus(key)}
        for v in {value, quote(value, safe=""), quote_plus(value)}
    }


def _opener(transport: Transport) -> urllib.request.OpenerDirector:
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
    if context is None:
        context = ssl.create_default_context()
    if transport.ca:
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
        number, upstream, rest = found
        path, _, query = rest.partition("?")
        query = "&".join(part for part in (query, upstream.query) if part)
        # Built from fixed parts: whatever the request path holds, the host is
        # the index's own (a path such as "/@elsewhere/x" stays a path).
        url = urlunsplit((upstream.scheme, upstream.netloc, "/" + path.lstrip("/"), query, ""))
        response = self._fetch(url, upstream, head=head)
        if response is None:
            self.send_error(502)
            return
        with response:
            location = response.headers.get("Location")
            if response.status in _REDIRECTS and location:
                target = urljoin(url, location)
                if _same_origin(target, upstream):
                    parts = urlsplit(target)
                    # The index's own token stays here, even if it echoes it.
                    held = {key for key, _ in parse_qsl(upstream.query, keep_blank_values=True)}
                    kept = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in held])
                    target = self.owner._prefix(number) + parts.path + ("?" + kept if kept else "")
                self.send_response(response.status)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            kind = response.headers.get("Content-Type", "")
            self.send_response(response.status)
            if kind:
                self.send_header("Content-Type", kind)
            if kind.startswith(_PAGE_TYPES) and not head:
                body = _rewritten(response.read(), upstream.origin, self.owner._prefix(number), upstream.query)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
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
        if upstream.authorization is not None:
            request.add_header("Authorization", upstream.authorization)
        try:
            return self.owner._opener.open(request, timeout=60)
        except urllib.error.HTTPError as error:
            return error
        except OSError:
            return None
