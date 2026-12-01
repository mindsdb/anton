"""Serves a private package index to one install, holding its credentials here.

A package install runs code the agent can reach: pip runs as the project venv's
own Python, and both pip and uv start package build backends that inherit
their environment and can read their arguments. So an index password must not
travel in either. ``IndexProxy`` listens on 127.0.0.1 for the length of one
install. The installer gets a URL that names the proxy and a short-lived local HTTP password; the proxy forwards each request to the real index and adds the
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
import errno
import hmac
import html
import http.server
import json
import os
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

    host_index: bool = False  # This endpoint may use host-held installer credentials.
    path: str = ""  # the routed index's own path; requests stay at or below it

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self.netloc}"


# Installer caches key indexes and artifacts by URL without Basic credentials.
# Keep that identity stable within this host process, even across project venvs.
# A keyed digest partitions indexes by upstream credentials and transport without
# disclosing them or providing an offline password-verification oracle.
_CACHE_KEY = secrets.token_bytes(32)


def _cache_id(*parts: str) -> str:
    message = json.dumps(parts, ensure_ascii=True).encode("ascii")
    return hmac.digest(_CACHE_KEY, message, "sha256").hex()


class _Loopback:
    """A shared port for active installs. Only their current passwords grant access."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, IndexProxy] = {}
        self._port = 0
        self._server: http.server.ThreadingHTTPServer | None = None

    def register(self, authorization: str, proxy: IndexProxy) -> int:
        with self._lock:
            if self._server is None:
                try:
                    server = http.server.ThreadingHTTPServer(("127.0.0.1", self._port), _Handler)
                except OSError as exc:
                    if exc.errno != errno.EADDRINUSE or not self._port:
                        raise
                    # Another process may have taken our last port while idle.
                    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
                self._server = server
                self._port = server.server_port
                threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
            self._active[authorization] = proxy
            return self._port

    def lookup(self, authorization: str) -> IndexProxy | None:
        with self._lock:
            return self._active.get(authorization)

    def unregister(self, authorization: str) -> None:
        with self._lock:
            self._active.pop(authorization)
            if not self._active and self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None


_LOOPBACK = _Loopback()


class IndexProxy:
    """A credential-holding index proxy on 127.0.0.1, for ``with`` one install."""

    def __init__(self, transport: Transport | None = None) -> None:
        self._secret = ""
        self._authorization = ""
        self._upstreams: dict[str, _Upstream] = {}
        transport = transport or Transport()
        self._opener = _opener(transport)
        self._download_opener = _opener(replace(transport, client_cert=None)) if transport.client_cert else self._opener
        self._transport = transport
        self._lax_openers: dict[bool, urllib.request.OpenerDirector] = {}
        self._links: dict[str, tuple[_Upstream, str]] = {}
        self._port: int | None = None

    def __enter__(self) -> IndexProxy:
        if self._port is not None:
            raise RuntimeError("index proxy already active")
        self._secret = secrets.token_urlsafe(24)
        self._authorization = "Basic " + base64.b64encode(f"installer:{self._secret}".encode()).decode()
        self._port = _LOOPBACK.register(self._authorization, self)
        return self

    def __exit__(self, *exc: object) -> None:
        _LOOPBACK.unregister(self._authorization)
        self._upstreams.clear()
        self._links.clear()
        self._port = None

    def opener_for(self, url: str, upstream: _Upstream) -> urllib.request.OpenerDirector:
        """The opener for ``url``: one that skips TLS verification only for a host
        the installer itself is told to trust unverified."""
        use_client_cert = upstream.host_index and _same_origin(url, upstream)
        if not _is_insecure_host(url, self._transport.insecure_hosts):
            return self._opener if use_client_cert else self._download_opener
        if use_client_cert not in self._lax_openers:
            transport = self._transport if use_client_cert else replace(self._transport, client_cert=None)
            self._lax_openers[use_client_cert] = _opener(transport, verify=False)
        return self._lax_openers[use_client_cert]

    def route(
        self, url: str, *, username: str | None = None, password: str | None = None, host_index: bool = False
    ) -> str:
        """The local URL for ``url``, with only a one-install relay password.

        Credentials come from the URL's userinfo, or from ``username`` and
        ``password`` (uv's ``UV_INDEX_<NAME>_USERNAME``/``_PASSWORD``). A
        query string travels to the index with every request, since indexes
        that take a token there want it on each one.
        """
        parts = urlsplit(url)
        host = parts.netloc.rpartition("@")[2]
        if parts.username is not None:
            username = unquote(parts.username)
            if parts.password is not None:
                password = unquote(parts.password)
        if host_index and username and password is None:
            password = _stored_password(url, username)
        authorization = None
        if username is not None or password is not None:
            token = base64.b64encode(f"{username or ''}:{password or ''}".encode()).decode()
            authorization = f"Basic {token}"
        assert self._port is not None, "use IndexProxy in a with block"
        key = _cache_id(url, authorization or "", repr(self._transport), str(host_index))
        self._upstreams[key] = _Upstream(parts.scheme, host, authorization, parts.query, host_index, parts.path.rstrip("/"))
        return f"http://installer:{self._secret}@127.0.0.1:{self._port}/{key}{parts.path}"

    def _link(
        self, upstream: _Upstream, base: str, reference: str, *, metadata: bool = False, filename: str | None = None, sha256: str | None = None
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
        if "/" in name or not name.lower().endswith(_ARCHIVE_SUFFIXES):
            name = "resource"
        name = quote(name, safe="")
        # Signed queries may rotate for the same immutable distribution. A
        # supplied content digest identifies it across signatures.
        identity = target.geturl()
        digest = sha256 or target.fragment.removeprefix("sha256=")
        if (sha256 or target.fragment.startswith("sha256=")) and re.fullmatch(r"[A-Fa-f0-9]{64}", digest):
            identity = target._replace(query="", fragment="sha256=" + digest.lower()).geturl()
        path = f"/links/{_cache_id(repr(upstream), repr(self._transport), identity)}/{name}"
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
        key, _, rest = path.removeprefix("/").partition("/")
        upstream = self._upstreams.get(key)
        if upstream is None:
            return None
        resource, _, query = rest.partition("?")
        resource = "/" + resource.lstrip("/")
        # The credentials are for the index, not for everything its host
        # serves: a path outside it, or one a server could normalise to
        # outside it, is not forwarded. Files the index links to elsewhere on
        # the host arrive as registered links above.
        decoded = unquote(resource)
        # Unregistered requests must have an unambiguous path. Upstreams may
        # discard path parameters, decode escapes again, or treat a backslash
        # as a separator. Registry-issued links use the exact lookup above.
        if any(c in decoded for c in (";", "%", "\\", "?", "#")) or any(ord(c) < 32 or ord(c) == 127 for c in decoded):
            return None
        segments = decoded.split("/")
        inside = resource == upstream.path or resource.startswith(upstream.path + "/")
        if not inside or ".." in segments or "." in segments:
            return None
        query = "&".join(part for part in (query, upstream.query) if part)
        return upstream, urlunsplit((upstream.scheme, upstream.netloc, resource, query, ""))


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
                hashes = file.get("hashes")
                digest = hashes.get("sha256") if isinstance(hashes, dict) else None
                file["url"] = link(
                    base, file["url"], metadata=metadata,
                    filename=filename if isinstance(filename, str) else None,
                    sha256=digest if isinstance(digest, str) else None,
                )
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


# Every archive type pip and uv take from a link's file name; any other name
# is replaced, since a signed storage path is not one of them.
_ARCHIVE_SUFFIXES = (
    ".whl", ".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz",
    ".tar.xz", ".txz", ".tlz", ".tar.lz", ".tar.lzma", ".tar.zst",
)


_KEYRING_ENV = {
    "PATH", "HOME", "USER", "LOGNAME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP",
    "LANG", "LC_ALL", "DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "XDG_CACHE_HOME", "XDG_CURRENT_DESKTOP", "PYTHON_KEYRING_BACKEND", "GOOGLE_APPLICATION_CREDENTIALS",
    "NO_PROXY", "no_proxy",
    # Settings the cloud keyring plugins read (CodeArtifact, Azure Artifacts, gcloud): locators, ids, modes and CA
    # paths, never a key, token or password. An explicit list, so a secret under any name stays out.
    "AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE", "AWS_REGION",
    "AWS_DEFAULT_REGION", "AWS_CA_BUNDLE", "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME", "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_STS_REGIONAL_ENDPOINTS", "AWS_SDK_LOAD_CONFIG", "AWS_EC2_METADATA_DISABLED",
    "AZURE_CONFIG_DIR", "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_AUTHORITY_HOST",
    "CLOUDSDK_CONFIG", "CLOUDSDK_ACTIVE_CONFIG_NAME", "CLOUDSDK_CORE_PROJECT", "CLOUDSDK_PYTHON",
    "VSS_NUGET_URI_PREFIXES", "ARTIFACTS_KEYRING_NONINTERACTIVE_MODE",
    "AWS_USE_FIPS_ENDPOINT", "AWS_USE_DUALSTACK_ENDPOINT",
    # Keyring backend properties that only say where its store is (keyring core reads KEYRING_PROPERTY_<NAME>).
    # Named one by one: a master password can sit under a name no word list would catch.
    "KEYRING_PROPERTY_FILENAME", "KEYRING_PROPERTY_FILE_PATH", "KEYRING_PROPERTY_KEYRING_PATH",
    "KEYRING_PROPERTY_KEYCHAIN", "KEYRING_PROPERTY_PREFERRED_COLLECTION", "KEYRING_PROPERTY_APPID",
}
# URL-valued settings join only when the URL carries no login of its own: a proxy, or an AWS endpoint override
# (a VPC endpoint for the CodeArtifact plugin).
_KEYRING_PROXY_ENV = (
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
    "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_CODEARTIFACT", "AWS_ENDPOINT_URL_STS",
)


def _keyring_cli_password(service: str, username: str) -> str:
    """``keyring get SERVICE USERNAME``, as uv's and pip's subprocess providers run it."""
    import shutil
    import subprocess

    # The command gets what a keyring backend needs to find its store, never
    # the rest of the server's environment (its tokens and data-source secrets).
    env = {k: v for k, v in os.environ.items() if k in _KEYRING_ENV}
    env.update({k: os.environ[k] for k in _KEYRING_PROXY_ENV if k in os.environ and "@" not in os.environ[k]})
    exe = shutil.which("keyring", path=env.get("PATH"))
    if not exe:
        return ""
    try:
        done = subprocess.run(
            [exe, "get", service, username],
            capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.rstrip("\r\n") if done.returncode == 0 else ""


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
    bare = parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()
    for service in (bare, parts.netloc.rpartition("@")[2]):
        try:
            import keyring

            password = keyring.get_password(service, username)
        except Exception:  # noqa: BLE001 - no keyring module, or no usable backend
            password = None
        password = password or _keyring_cli_password(service, username)
        if password:
            return password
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
    # only trust, so supply it when constructing the context.
    context: ssl.SSLContext | None = None
    if not transport.ca:
        try:
            import truststore

            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            pass
    if not verify:
        context = ssl._create_unverified_context()
    if context is None and transport.ca:
        if Path(transport.ca).is_dir():
            context = ssl.create_default_context(capath=transport.ca)
        else:
            context = ssl.create_default_context(cafile=transport.ca)
    if context is None:
        context = ssl.create_default_context()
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
        owner = _LOOPBACK.lookup(self.headers.get("Authorization", ""))
        if owner is None:
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="installer"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.owner = owner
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
                # A cached page could refer to signed links registered in an
                # earlier install. Refresh pages; the distributions keep their
                # stable cache keys.
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            for header in ("Accept-Ranges", "Content-Range", "Cache-Control", "ETag", "Last-Modified", "Expires"):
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
        for name in ("Accept", "User-Agent", "Range", "If-None-Match", "If-Modified-Since"):
            if self.headers.get(name):
                request.add_header(name, self.headers[name])
        opener = self.owner.opener_for(url, upstream)
        if _same_origin(url, upstream) and upstream.authorization is not None:
            request.add_header("Authorization", upstream.authorization)
        try:
            return opener.open(request, timeout=60)
        except urllib.error.HTTPError as error:
            return error
        except OSError:
            return None
