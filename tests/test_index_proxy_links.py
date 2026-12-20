"""A registry may issue a signed URL for a download on a different origin."""

import hashlib
import json
from contextlib import contextmanager
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urljoin, urlsplit

import pytest

from anton.core.backends.index_proxy import IndexProxy
from tests.windows.test_agent_code_spawn_env import open_relay_url


@contextmanager
def _server(answer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers, body = answer(self)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class _Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs)["href"]


@pytest.mark.parametrize("format", ["html", "json", "redirect"])
def test_signed_artifact_link_stays_in_the_relay(format):
    wheel = b"wheel fixture"
    digest = hashlib.sha256(wheel).hexdigest()
    filename = "example-1-py3-none-any.whl"
    signed_query = "signature=fixture%2Bsignature&expires=123"
    visited = []

    def download(request):
        visited.append((request.path, request.headers.get("Authorization")))
        return 200, {"Content-Type": "application/octet-stream"}, wheel

    with _server(download) as cdn:
        signed_url = f"{cdn}/storage/{filename}?{signed_query}#sha256={digest}"

        def index(request):
            assert request.headers.get("Authorization") is not None
            if format == "redirect":
                return 302, {"Location": signed_url}, b""
            if format == "json":
                page = {"meta": {"api-version": "1.0"}, "name": "example", "files": [
                    {"filename": filename, "url": signed_url, "hashes": {"sha256": digest}, "core-metadata": True}
                ]}
                return 200, {"Content-Type": "application/vnd.pypi.simple.v1+json"}, json.dumps(page).encode()
            page = f'<base href="{cdn}/storage/"><a href="{filename}?{signed_query.replace("&", "&amp;")}#sha256={digest}" data-core-metadata="true">{filename}</a>'
            return 200, {"Content-Type": "text/html"}, page.encode()

        with _server(index) as registry, IndexProxy() as proxy:
            local = proxy.route(registry + "/simple", username="fixture", password="private")
            with open_relay_url(local) as response:
                if format == "redirect":
                    link = response.geturl()
                    assert response.read() == wheel
                else:
                    body = response.read().decode()
                    assert "signature" not in body
                    if format == "json":
                        file = json.loads(body)["files"][0]
                        link = file["url"]
                        assert file["hashes"]["sha256"] == digest
                    else:
                        parser = _Links()
                        parser.feed(body)
                        link = parser.href
                    assert urlsplit(link).fragment == f"sha256={digest}"
                    with open_relay_url(urljoin(local, link)) as artifact:
                        assert artifact.read() == wheel
                    metadata = urljoin(local, link).partition("#")[0] + ".metadata"
                    with open_relay_url(metadata) as metadata_response:
                        assert metadata_response.read() == wheel
                assert "signature" not in link
                assert cdn not in link
    expected = [(f"/storage/{filename}?{signed_query}", None)]
    if format != "redirect":
        expected.append((f"/storage/{filename}.metadata?{signed_query}", None))
    assert visited == expected


@pytest.mark.parametrize("outside", [
    "api/v1/admin/users",
    "repo/team-a/simple/../../../api/secret",
    "repo/team-a/simple/%2e%2e/%2e%2e/api/secret",
    "repo/team-a/simple-other/pkg/",
])
def test_the_relay_keeps_the_index_credentials_to_the_index_path(outside):
    """The index password is not a login for everything else its host serves."""
    import urllib.error

    seen = []

    def answer(handler):
        seen.append((handler.path, handler.headers.get("Authorization")))
        return 200, {"Content-Type": "text/plain"}, b"ok"

    with _server(answer) as origin, IndexProxy() as relay:
        routed = relay.route(origin.replace("://", "://robot:hunter2@") + "/repo/team-a/simple/?tok=QQ")
        with open_relay_url(routed + "pkg/") as response:
            assert response.status == 200
        root = routed[: routed.index("/repo/team-a/simple/")]
        with pytest.raises(urllib.error.HTTPError) as refused:
            open_relay_url(f"{root}/{outside}")
    assert refused.value.code == 404
    assert [path for path, _ in seen] == ["/repo/team-a/simple/pkg/?tok=QQ"]
    assert seen[0][1] is not None


def test_unregistered_index_paths_refuse_server_specific_syntax():
    from anton.core.backends.index_proxy import _Upstream

    relay = IndexProxy()
    relay._upstreams["index"] = _Upstream("https", "registry.example", None, "", path="/simple")
    assert relay._upstream_for("/index/simple/example/") is not None
    for suffix in ("example;parameter", "example%3Bparameter", "example%2520name"):
        assert relay._upstream_for("/index/simple/" + suffix) is None
