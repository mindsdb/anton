from __future__ import annotations


import pytest

from anton.context.self_awareness import SelfAwarenessContext


@pytest.fixture()
def ctx_dir(tmp_path):
    d = tmp_path / "context"
    d.mkdir()
    return d


@pytest.fixture()
def sa(ctx_dir):
    return SelfAwarenessContext(ctx_dir)


class TestBuild:
    def test_empty_dir_returns_empty_dict(self, sa):
        assert sa.build() == {}

    def test_reads_files(self, sa, ctx_dir):
        (ctx_dir / "project-overview.md").write_text("This is a Python project.")
        (ctx_dir / "conventions.md").write_text("Use black for formatting.")

        result = sa.build()
        assert len(result) == 2
        assert result["conventions.md"] == "Use black for formatting."
        assert result["project-overview.md"] == "This is a Python project."

    def test_skips_dotfiles(self, sa, ctx_dir):
        (ctx_dir / ".hidden").write_text("secret")
        (ctx_dir / "visible.md").write_text("content")

        result = sa.build()
        assert ".hidden" not in result
        assert "visible.md" in result

    def test_skips_subdirectories(self, sa, ctx_dir):
        sub = ctx_dir / "subdir"
        sub.mkdir()
        (sub / "nested.md").write_text("nested content")
        (ctx_dir / "top.md").write_text("top content")

        result = sa.build()
        assert len(result) == 1
        assert "top.md" in result

    def test_nonexistent_dir_returns_empty(self, tmp_path):
        sa = SelfAwarenessContext(tmp_path / "nonexistent")
        assert sa.build() == {}


class TestBuildPromptSection:
    def test_empty_returns_empty_string(self, sa):
        assert sa.build_prompt_section() == ""

    def test_formats_markdown(self, sa, ctx_dir):
        (ctx_dir / "project-overview.md").write_text("A Python CLI tool.")

        section = sa.build_prompt_section()
        assert "## Self-Awareness Context" in section
        assert "### Project Overview" in section
        assert "A Python CLI tool." in section

    def test_multiple_files(self, sa, ctx_dir):
        (ctx_dir / "conventions.md").write_text("Use pytest.")
        (ctx_dir / "stack.md").write_text("Python 3.11")

        section = sa.build_prompt_section()
        assert "### Conventions" in section
        assert "### Stack" in section
