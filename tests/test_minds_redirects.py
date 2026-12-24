"""Exercise the real MindsHub opener with in-memory HTTP responses."""

from email.message import Message
from io import BytesIO
import urllib.request
from urllib.response import addinfourl

import pytest

from anton.minds_client import MindsHTTPError, minds_request


HTTPS_ORIGIN = "https://gateway.example.test"


@pytest.mark.parametrize(("origin", "location", "allowed"), [
    (HTTPS_ORIGIN, "/ready", True),
    (HTTPS_ORIGIN, "https://GATEWAY.example.test:443/ready", True),
    (HTTPS_ORIGIN, "https://other.example.test/ready", False),
    (HTTPS_ORIGIN, "https://gateway.example.test:444/ready", False),
    (HTTPS_ORIGIN, "http://gateway.example.test/ready", False),
    (HTTPS_ORIGIN, "https://name@gateway.example.test/ready", False),
    ("http://gateway.example.test", "https://gateway.example.test/ready", False),
    ("http://gateway.example.test:8443", "https://gateway.example.test:8443/ready", False),
])
def test_minds_request_redirect_policy(monkeypatch, origin, location, allowed):
    original = f"{origin}/start"
    intermediate = f"{origin}/working"
    visited = []

    def answer(handler, request):
        visited.append(request.full_url)
        headers = Message()
        if request.full_url in (original, intermediate):
            headers["Location"] = "/working" if request.full_url == original else location
            code, reason, body = 302, "Found", b""
        else:
            code, reason, body = 200, "OK", b"ready"
        response = addinfourl(BytesIO(body), headers, request.full_url, code)
        response.msg = reason
        return response

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", answer)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", answer)
    if allowed:
        assert minds_request(original, "test-key") == b"ready"
        assert len(visited) == 3
    else:
        with pytest.raises(MindsHTTPError, match="different origin"):
            minds_request(original, "test-key")
        assert visited == [original, intermediate]
