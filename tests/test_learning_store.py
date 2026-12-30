from __future__ import annotations

import json

import pytest

from anton.memory.learnings import LearningStore


@pytest.fixture()
def store(tmp_path):
    return LearningStore(tmp_path)


class TestRecord:
    async def test_creates_topic_file_and_updates_index(self, store, tmp_path):
        await store.record("file_ops", "Always check if file exists", "Check file existence")

        # Topic file created
        topic_file = tmp_path / "learnings" / "file_ops.md"
        assert topic_file.exists()
        assert "Always check if file exists" in topic_file.read_text()

        # Index updated
        index = json.loads((tmp_path / "learnings" / "index.json").read_text())
        assert "file_ops" in index
        assert index["file_ops"]["summary"] == "Check file existence"
        assert index["file_ops"]["updated_at"] > 0

    async def test_appends_to_existing_topic(self, store, tmp_path):
        await store.record("file_ops", "First learning", "Summary 1")
        await store.record("file_ops", "Second learning", "Summary 2")

        topic_file = tmp_path / "learnings" / "file_ops.md"
        content = topic_file.read_text()
        assert "First learning" in content
        assert "Second learning" in content

        # Index summary should be updated to latest
        index = json.loads((tmp_path / "learnings" / "index.json").read_text())
        assert index["file_ops"]["summary"] == "Summary 2"

    async def test_slugifies_topic_name(self, store, tmp_path):
        await store.record("File Operations!", "content", "summary")

        topic_file = tmp_path / "learnings" / "file_operations.md"
        assert topic_file.exists()


class TestListAll:
    async def test_returns_all_topics(self, store):
        await store.record("file_ops", "Content 1", "Summary 1")
        await store.record("network", "Content 2", "Summary 2")

        items = store.list_all()
        assert len(items) == 2
        topics = {item["topic"] for item in items}
        assert topics == {"file_ops", "network"}

    async def test_returns_empty_when_no_learnings(self, store):
        assert store.list_all() == []
