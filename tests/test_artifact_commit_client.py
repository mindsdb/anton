"""Sending staged artifacts to the host mid-turn."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from anton.cloud_turn.artifact_commit import ArtifactCommitClient
from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.staging import StagingArea, commit_staged
from anton.core.tools.registry import ToolOutcome


class FakeBridge:
    """Answers `commit_artifacts` calls with scripted results and keeps the inputs."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[dict] = []

    async def call(self, tool, tool_input, timeout_s):
        assert tool == "commit_artifacts" and timeout_s == 60.0
        self.calls.append(json.loads(json.dumps(tool_input)))
        outcome = self.answer(tool_input) if callable(self.answer) else self.answer
        yield outcome


def _results(*rows) -> ToolOutcome:
    return ToolOutcome(content=json.dumps({"results": list(rows)}), ok=True)


def _row(slug, status, **extra):
    return {"slug": slug, "status": status, "reason": None, "owner": None, "detail": None, "skipped": [], **extra}


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def store(shared: Path, tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(shared, staging=StagingArea(tmp_path / "ws" / ".anton" / "artifact-staging"))


def _checked_out(store: ArtifactStore, shared: Path, name: str = "Sales") -> str:
    slug = ArtifactStore(shared).create(name=name, description="d", type="html-app").slug
    (shared / slug / "index.html").write_text("<p>v1</p>")
    folder = store.checkout(slug).folder
    (folder / "index.html").write_text("<p>v2</p>")
    return slug


@pytest.mark.parametrize("status", ["saved", "unchanged"])
async def test_saved_or_unchanged_moves_the_snapshot(store, shared, status):
    slug = _checked_out(store, shared)
    bridge = FakeBridge(lambda payload: _results(_row(slug, status)))
    client = ArtifactCommitClient(bridge)

    first = await client.commit(store, [slug])
    assert first.lines == [] and first.statuses == {slug: status}
    assert bridge.calls == [{"artifacts": [{"slug": slug, "changed": ["index.html"], "deleted": []}]}]

    second = await client.commit(store, [slug])
    assert second.statuses == {slug: "unchanged"}
    assert len(bridge.calls) == 1


async def test_a_failed_commit_keeps_the_snapshot_so_the_paths_go_again(store, shared):
    slug = _checked_out(store, shared)
    bridge = FakeBridge(lambda payload: _results(_row(slug, "failed")))
    client = ArtifactCommitClient(bridge)

    await client.commit(store, [slug])
    report = await client.commit(store, [slug])

    assert report.statuses == {slug: "failed"}
    assert [call["artifacts"][0]["changed"] for call in bridge.calls] == [["index.html"], ["index.html"]]


async def test_no_answer_counts_as_failed(store, shared):
    slug = _checked_out(store, shared)
    bridge = FakeBridge(ToolOutcome(content="The host did not answer.", ok=False, reason="host_no_answer"))

    report = await ArtifactCommitClient(bridge).commit(store, [slug])

    assert report.lines == [] and report.statuses == {slug: "failed"}
    assert store.staging.is_marked(slug)


@pytest.mark.parametrize("reason, extra, text", [
    ("not_owner", {"owner": "Ann Lee"}, "Not saved: 'Sales' belongs to Ann Lee. Nothing in it was changed."),
    ("no_owner", {}, "Not saved: 'Sales' has no owner, so it can't be changed here."),
    ("deleted", {}, "Not saved: 'Sales' was deleted while this turn was running."),
])
async def test_a_refusal_drops_the_staged_copy_and_tells_the_model(store, shared, reason, extra, text):
    slug = _checked_out(store, shared)
    bridge = FakeBridge(lambda payload: _results(_row(slug, "refused", reason=reason, **extra)))

    report = await ArtifactCommitClient(bridge).commit(store, [slug])

    assert report.lines == [text] and report.statuses == {slug: "refused"}
    assert not store.staging.is_marked(slug)
    assert store.folder_for(slug) == shared / slug
    assert (store.folder_for(slug) / "index.html").read_text() == "<p>v1</p>"


async def test_an_invalid_folder_keeps_the_copy_and_names_the_reason(store, shared):
    slug = _checked_out(store, shared)
    row = _row(slug, "refused", reason="invalid_staging", detail="too many files (limit 5000)")
    report = await ArtifactCommitClient(FakeBridge(_results(row))).commit(store, [slug])

    assert report.lines == ["Not saved: 'Sales' could not be saved (too many files (limit 5000))."]
    assert store.staging.is_marked(slug)


async def test_skipped_paths_are_named(store, shared):
    slug = _checked_out(store, shared)
    row = _row(slug, "saved", skipped=["latest.csv", "pipe"])
    report = await ArtifactCommitClient(FakeBridge(_results(row))).commit(store, [slug])

    assert report.lines == ["Not saved in 'Sales': latest.csv, pipe (links and special files are not saved)."]


async def test_paths_too_deep_to_send_are_named_once_as_not_saved(store, shared):
    from anton.core.artifacts.staging_contract import COMMIT_MAX_DEPTH

    slug = _checked_out(store, shared)
    deep = store.folder_for(slug).joinpath(*[f"d{i}" for i in range(COMMIT_MAX_DEPTH)])
    deep.mkdir(parents=True)
    (deep / "x.txt").write_text("x")
    bridge = FakeBridge(lambda payload: _results(_row(slug, "saved")))
    client = ArtifactCommitClient(bridge)

    first = await client.commit(store, [slug])
    second = await client.commit(store, [slug])

    path = "/".join([*(f"d{i}" for i in range(COMMIT_MAX_DEPTH)), "x.txt"])
    assert first.lines == [
        f"Not saved in 'Sales': {path} (folders nested deeper than {COMMIT_MAX_DEPTH} are not saved)."]
    assert bridge.calls[0]["artifacts"][0]["changed"] == ["index.html"]
    assert second.lines == [] and second.statuses == {slug: "unchanged"}


async def test_a_created_artifact_is_marked_saved_after_its_first_save(store):
    artifact = store.create(name="New", description="d", type="dataset")
    bridge = FakeBridge(lambda payload: _results(_row(artifact.slug, "saved")))

    await ArtifactCommitClient(bridge).commit(store, [artifact.slug])

    marker = store.staging.root / ".manifest" / artifact.slug
    assert marker.read_text() == "saved"
    assert bridge.calls[0]["artifacts"][0]["changed"] == ["README.md", "metadata.json"]


async def test_a_call_over_the_size_limit_sends_null_for_the_slugs_that_do_not_fit(store, shared, monkeypatch):
    from anton.cloud_turn import artifact_commit

    monkeypatch.setattr(artifact_commit, "COMMIT_MAX_CALL_BYTES", 600)
    small = _checked_out(store, shared, "Small")
    big = _checked_out(store, shared, "Big")
    for i in range(30):
        (store.folder_for(big) / f"file-{i:03d}-with-a-long-name.csv").write_text("x")
    bridge = FakeBridge(lambda payload: _results(*[_row(a["slug"], "saved") for a in payload["artifacts"]]))

    await ArtifactCommitClient(bridge).commit(store, sorted([small, big]))

    sent = {a["slug"]: a for call in bridge.calls for a in call["artifacts"]}
    assert sent[small]["changed"] == ["index.html"]
    assert sent[big]["changed"] is None and sent[big]["deleted"] == []
    assert all(artifact_commit._wire_size(call["artifacts"]) <= 600 for call in bridge.calls)


async def test_a_list_that_fits_a_call_of_its_own_goes_in_the_next_call(store, shared, monkeypatch):
    from anton.cloud_turn import artifact_commit

    first = _checked_out(store, shared, "First")
    second = _checked_out(store, shared, "Second")
    one = {"slug": first, "changed": ["index.html"], "deleted": []}
    monkeypatch.setattr(artifact_commit, "COMMIT_MAX_CALL_BYTES", artifact_commit._wire_size([one]) + 5)
    bridge = FakeBridge(lambda payload: _results(*[_row(a["slug"], "saved") for a in payload["artifacts"]]))

    await ArtifactCommitClient(bridge).commit(store, sorted([first, second]))

    assert [[a["changed"] for a in call["artifacts"]] for call in bridge.calls] == [[["index.html"]], [["index.html"]]]


def test_the_size_counts_the_line_the_pod_writes():
    from anton.cloud_turn.artifact_commit import _wire_size

    ascii_size = _wire_size([{"slug": "a", "changed": ["x.csv"], "deleted": []}])
    cyrillic_size = _wire_size([{"slug": "a", "changed": ["ж.csv"], "deleted": []}])

    assert cyrillic_size - ascii_size == len("\\u0436") - 1


async def test_one_call_carries_at_most_fifty_slugs(store, shared, monkeypatch):
    from anton.cloud_turn import artifact_commit

    monkeypatch.setattr(artifact_commit, "COMMIT_MAX_SLUGS", 2)
    slugs = sorted(_checked_out(store, shared, f"A{i}") for i in range(5))
    bridge = FakeBridge(lambda payload: _results(*[_row(a["slug"], "saved") for a in payload["artifacts"]]))

    await ArtifactCommitClient(bridge).commit(store, slugs)

    assert [len(call["artifacts"]) for call in bridge.calls] == [2, 2, 1]


async def test_a_bridge_that_raises_fails_that_call_and_the_next_call_still_goes(store, shared, monkeypatch, caplog):
    from anton.cloud_turn import artifact_commit

    monkeypatch.setattr(artifact_commit, "COMMIT_MAX_SLUGS", 1)
    slugs = sorted(_checked_out(store, shared, f"A{i}") for i in range(2))
    seen: list[str] = []

    class Bridge:
        async def call(self, tool, tool_input, timeout_s):
            seen.append(tool_input["artifacts"][0]["slug"])
            if len(seen) == 1:
                raise RuntimeError("stream closed")
            yield _results(_row(tool_input["artifacts"][0]["slug"], "saved"))

    with caplog.at_level("WARNING"):
        report = await ArtifactCommitClient(Bridge()).commit(store, slugs)

    assert seen == slugs
    assert report.statuses == {slugs[0]: "failed", slugs[1]: "saved"}
    assert any("commit_artifacts" in r.getMessage() for r in caplog.records)


async def test_an_error_reading_or_applying_one_slug_fails_that_slug_only(store, shared, monkeypatch):
    from anton.cloud_turn import artifact_commit

    monkeypatch.setattr(artifact_commit, "COMMIT_MAX_SLUGS", 2)
    slugs = sorted(_checked_out(store, shared, f"A{i}") for i in range(4))
    staging = store.staging
    real_changes, real_accept = staging.changes, staging.accept

    def changes(slug):
        if slug == slugs[0]:
            raise OSError("Input/output error")
        return real_changes(slug)

    def accept(slug, stamps):
        if slug == slugs[1]:
            raise OSError("Input/output error")
        real_accept(slug, stamps)

    monkeypatch.setattr(staging, "changes", changes)
    monkeypatch.setattr(staging, "accept", accept)
    bridge = FakeBridge(lambda payload: _results(
        *[_row(a["slug"], "saved", skipped=["pipe"]) for a in payload["artifacts"]]))

    report = await ArtifactCommitClient(bridge).commit(store, slugs)

    assert report.statuses == {slugs[0]: "failed", slugs[1]: "failed", slugs[2]: "saved", slugs[3]: "saved"}
    assert [[a["slug"] for a in call["artifacts"]] for call in bridge.calls] == [[slugs[1], slugs[2]], [slugs[3]]]
    assert report.lines == [
        f"Not saved in 'A{i}': pipe (links and special files are not saved)." for i in (2, 3)
    ]


async def test_commit_staged_is_a_no_op_without_a_committer_or_staging(shared):
    class Session:
        _artifact_committer = None

    assert (await commit_staged(Session(), ArtifactStore(shared))).lines == []


async def test_commit_staged_sends_every_marked_slug(store, shared):
    slug = _checked_out(store, shared)
    bridge = FakeBridge(lambda payload: _results(_row(slug, "refused", reason="no_owner")))

    class Session:
        _artifact_committer = ArtifactCommitClient(bridge)

    report = await commit_staged(Session(), store)

    assert report.lines == ["Not saved: 'Sales' has no owner, so it can't be changed here."]
    assert report.statuses == {slug: "refused"}


async def test_commit_staged_never_raises(store, shared):
    slug = _checked_out(store, shared)

    class Broken:
        async def commit(self, store, slugs):
            raise RuntimeError("boom")

    class Session:
        _artifact_committer = Broken()

    report = await commit_staged(Session(), store)

    assert report.lines == [] and report.statuses == {}
    assert store.staging.is_marked(slug)


@pytest.mark.parametrize("fields, with_bridge, expected", [
    ({"artifact_staging": True, "artifact_commit": True}, True, True),
    ({"artifact_staging": True, "artifact_commit": True}, False, False),
    ({"artifact_staging": True}, True, False),
    ({}, True, False),
])
async def test_the_cloud_session_gets_a_client_only_with_commit_and_a_bridge(
    tmp_path, monkeypatch, fields, with_bridge, expected,
):
    from anton.cloud_turn.host_tools import CloudHostTools
    from tests.test_artifact_staging_tools import _no_staging_env
    from tests.test_foreign_artifacts import _cloud_session

    _no_staging_env(monkeypatch)
    bridge = CloudHostTools(lambda line: None) if with_bridge else None
    built = _cloud_session(tmp_path, monkeypatch, host_tools=bridge, **fields)

    assert isinstance(built._artifact_committer, ArtifactCommitClient) is expected
