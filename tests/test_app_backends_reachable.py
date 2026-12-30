"""`ChatSessionConfig.app_backends_reachable`: False where the user's browser
cannot open a backend the session starts (cloud turns), so full-stack apps
reach the user only through their published preview."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import anton.core.memory

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.backend_launcher import app_backends_reachable
from anton.core.settings import CoreSettings
from anton.core.tools.tool_handlers import handle_update_artifact_metadata
from anton.workspace import Workspace


def test_the_flag_defaults_to_reachable(make_session):
    assert make_session()._app_backends_reachable is True
    assert make_session(app_backends_reachable=False)._app_backends_reachable is False


def test_the_reader_treats_a_session_without_the_attribute_as_reachable():
    assert app_backends_reachable(SimpleNamespace()) is True
    assert app_backends_reachable(SimpleNamespace(_app_backends_reachable=True)) is True
    assert app_backends_reachable(SimpleNamespace(_app_backends_reachable=False)) is False


def _update_tool(session):
    session._build_tools()
    return next(t for t in session.tool_registry.get_tool_defs() if t.name == "update_artifact")


def test_update_artifact_offers_no_port_where_backends_are_unreachable(make_session, tmp_path):
    unreachable = make_session(workspace=Workspace(tmp_path), app_backends_reachable=False)
    reachable = make_session(workspace=Workspace(tmp_path))

    assert "port" not in _update_tool(unreachable).input_schema["properties"]
    assert "port" in _update_tool(reachable).input_schema["properties"]


async def test_update_artifact_refuses_a_port_where_backends_are_unreachable(tmp_path):
    """Providers do not always drop input fields the schema leaves out."""
    store = ArtifactStore(tmp_path / "artifacts")
    slug = store.create(name="Orders", description="d", type="fullstack-stateless-app").slug
    session = SimpleNamespace(
        _workspace=SimpleNamespace(artifacts_dir=tmp_path / "artifacts"), _app_backends_reachable=False,
    )

    outcome = await handle_update_artifact_metadata(session, {"slug": slug, "port": 5000})

    assert outcome.ok is False and outcome.reason == "port_not_allowed"
    assert store.open(slug).port is None


def test_an_allowlisted_editor_is_withheld_when_the_editor_is_off(make_session, tmp_path, monkeypatch):
    """An allowlist name that matches no registered tool is fatal; the editor
    setting decides whether core registers edit_artifact at all."""
    monkeypatch.delenv("ANTON_ARTIFACT_EDITOR", raising=False)
    session = make_session(
        workspace=Workspace(tmp_path), settings=CoreSettings(artifact_editor="off"),
        tool_allowlist=frozenset({"scratchpad", "edit_artifact"}),
    )

    session._build_tools()

    assert "edit_artifact" not in {t.name for t in session.tool_registry.get_tool_defs()}


# Without `launch_backend`, a hand-built app reaches the user only through its
# published preview. Text that names the missing tool made the model conclude
# it could not build the app at all and stop before writing a file.


def _generate_tool(session):
    session._build_tools()
    return next(t for t in session.tool_registry.get_tool_defs() if t.name == "generate_artifact")


def test_generate_artifact_names_no_launch_tool_where_backends_are_unreachable(make_session, tmp_path):
    unreachable = _generate_tool(make_session(workspace=Workspace(tmp_path), app_backends_reachable=False))
    reachable = _generate_tool(make_session(workspace=Workspace(tmp_path)))

    assert "launch_backend" not in unreachable.description + (unreachable.prompt or "")
    assert "artifact card's preview" in unreachable.description
    assert "launch_backend" in reachable.description


def test_the_published_prompt_variants_name_no_launch_tool():
    from anton.core.llm.prompts import (
        ARTIFACTS_PROMPT_PUBLISHED_APPS,
        BACKEND_GENERATION_PROMPT,
        BACKEND_GENERATION_PROMPT_PUBLISHED_APPS,
        NO_DIRECT_REPORTS_ARTIFACTS_PROMPT_PUBLISHED_APPS,
    )
    from anton.core.llm.static_artifact_prompt import ARTIFACTS_PUBLISHED_APPS

    for text in (ARTIFACTS_PROMPT_PUBLISHED_APPS, NO_DIRECT_REPORTS_ARTIFACTS_PROMPT_PUBLISHED_APPS,
                 ARTIFACTS_PUBLISHED_APPS, BACKEND_GENERATION_PROMPT_PUBLISHED_APPS):
        assert "launch_backend" not in text
    assert "never a reason to stop" in BACKEND_GENERATION_PROMPT_PUBLISHED_APPS
    assert "launch_backend" in BACKEND_GENERATION_PROMPT


async def _recall_backend_skill(store, *, reachable):
    from anton.core.tools.recall_skill import handle_recall_skill

    session = SimpleNamespace(_skill_store=store, _app_backends_reachable=reachable)
    outcome = await handle_recall_skill(session, {"label": "build-fullstack-backend"})
    return outcome.content


async def test_the_backend_skill_ends_in_file_checks_where_backends_are_unreachable(tmp_path):
    from anton.core.memory.skills import SkillStore

    builtin = Path(anton.core.memory.__file__).parent / "builtin_skills"
    published = await _recall_backend_skill(
        SkillStore(root=tmp_path / "a", builtin_root=builtin), reachable=False)
    stock = await _recall_backend_skill(SkillStore(root=tmp_path / "b", builtin_root=builtin), reachable=True)

    assert "launch_backend" not in published and "external_url" not in published
    assert "6. CHECK THE FILES" in published and "7. REPORT" in published
    assert "backend.py" in published and "/api/health" in published
    assert "6. LAUNCH THE BACKEND" in stock


async def test_a_customized_backend_skill_gets_a_preface_where_backends_are_unreachable(tmp_path):
    from anton.core.memory.skills import Skill, SkillStore
    from anton.core.tools.published_apps_skill import PUBLISHED_APPS_BACKEND_PREFACE

    store = SkillStore(root=tmp_path / "skills")
    store.save(Skill(
        label="build-fullstack-backend", name="Backend", description="d",
        declarative_md="1. Write backend.py.\n2. Call `launch_backend`.",
        created_at="2026-12-07T00:00:00+00:00", provenance="manual",
    ))

    text = await _recall_backend_skill(store, reachable=False)

    assert PUBLISHED_APPS_BACKEND_PREFACE in text
    assert text.index(PUBLISHED_APPS_BACKEND_PREFACE) < text.index("1. Write backend.py.")
