"""The publish payload must carry `artifact_key` for static artifacts too.

A static artifact publishes its primary *file*, so the identity has to be read
from the metadata.json next to it. Without that the upload lambda locks the
report to the legacy `{user_dir}/{report_id}` key and the artifact loses the
key its draft, comment threads and access rule are grouped under.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock
from uuid import UUID

from anton import publisher
from anton.core.artifacts import ArtifactStore, artifact_key
from anton.publisher import publish


def _capture(target: Path, **kwargs) -> dict:
    captured: dict = {}

    def fake_request(url, api_key, *, method="POST", payload=None, verify=True, timeout=30):
        captured["payload"] = json.loads(payload.decode())
        return 200, json.dumps(
            {"user_prefix": "u", "report_id": "r", "md5": "m", "view_url": "url", "version": 1, "files": []}
        ).encode()

    with mock.patch.object(publisher, "minds_request_with_status", fake_request):
        publish(target, api_key="k", **kwargs)
    return captured["payload"]


def _static_artifact(tmp_path: Path) -> tuple[Path, str]:
    """A real html-app artifact; returns (primary file, artifact id)."""
    store = ArtifactStore(tmp_path / "artifacts")
    artifact = store.create(name="Sales report", description="x", type="html-app")
    folder = store.folder_for(artifact.slug)
    primary = folder / "index.html"
    primary.write_text("<html>hi</html>", encoding="utf-8")
    return primary, artifact.id


def test_static_publish_sends_the_artifact_key(tmp_path: Path):
    primary, artifact_id = _static_artifact(tmp_path)
    payload = _capture(primary)
    assert payload["artifact_key"] == artifact_key(artifact_id)
    assert payload["artifact_key"] == f"artifact/{UUID(artifact_id)}"


def test_explicit_key_wins_over_the_derived_one(tmp_path: Path):
    """cowork-server derives the key itself and passes it in; it must not be
    second-guessed by the folder anton happens to see."""
    primary, _artifact_id = _static_artifact(tmp_path)
    given = "artifact/11111111-1111-1111-1111-111111111111"
    assert _capture(primary, artifact_key=given)["artifact_key"] == given


def test_loose_file_publish_sends_no_key(tmp_path: Path):
    """A legacy loose file has no metadata — it keeps the service-generated key."""
    loose = tmp_path / "index.html"
    loose.write_text("<html>hi</html>", encoding="utf-8")
    assert "artifact_key" not in _capture(loose)


def test_page_inside_an_artifact_subfolder_sends_no_key(tmp_path: Path):
    """Only the artifact root is consulted. Publishing one nested page would
    otherwise mint a second report under the same key, and the auth rule the
    upload lambda upserts is per key — the two reports would fight over it."""
    primary, _artifact_id = _static_artifact(tmp_path)
    nested = primary.parent / "pages"
    nested.mkdir()
    page = nested / "detail.html"
    page.write_text("<html>detail</html>", encoding="utf-8")
    assert "artifact_key" not in _capture(page)


def test_publish_sends_a_title_only_when_given(tmp_path: Path):
    primary, _ = _static_artifact(tmp_path)
    assert "title" not in _capture(primary)
    assert _capture(primary, title="Usage deck")["title"] == "Usage deck"


def test_set_title_posts_to_the_artifact_title_route():
    seen = {}

    def fake_request(url, api_key, *, method="POST", payload=None, verify=True, timeout=30):
        seen.update(url=url, method=method, body=json.loads(payload.decode()), timeout=timeout)
        return 200, json.dumps({"report_id": "r1", "title": "New"}).encode()

    with mock.patch.object(publisher, "minds_request_with_status", fake_request):
        result = publisher.set_title(
            "r1", "New", artifact_key="artifact/x", api_key="k", publish_url="https://api.example/", timeout=7,
        )
        publisher.set_title("a/../b", "New", artifact_key=None, api_key="k", publish_url="https://api.example")

    assert result == {"report_id": "r1", "title": "New"}
    # The id is one path segment, whatever a record holds.
    assert seen["url"] == "https://api.example/a/a%2F..%2Fb/_title"
    assert seen["method"] == "POST"
    assert seen["body"] == {"title": "New", "artifact_key": None}


def test_set_title_passes_its_timeout():
    seen = {}

    def fake_request(url, api_key, *, method="POST", payload=None, verify=True, timeout=30):
        seen["timeout"] = timeout
        return 200, b"{}"

    with mock.patch.object(publisher, "minds_request_with_status", fake_request):
        publisher.set_title("r1", "New", artifact_key=None, api_key="k", publish_url="https://api.example", timeout=7)
    assert seen["timeout"] == 7


def test_published_artifact_name_is_the_primary_pages_name(tmp_path: Path):
    primary, _ = _static_artifact(tmp_path)
    (primary.parent / "other.html").write_text("<html></html>", encoding="utf-8")
    assert publisher.published_artifact_name(primary.parent, "index.html") == "Sales report"
    assert publisher.published_artifact_name(primary.parent, "other.html") is None
