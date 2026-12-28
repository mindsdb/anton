"""State-store guidance (ENG-704).

The backend + STATE contract was moved out of BACKEND_GENERATION_PROMPT and into
the `build-fullstack-backend` built-in skill (recalled on demand). These tests
assert the STATE guidance survives in the skill body, which is where an agent
actually reads it.
"""

from pathlib import Path

import pytest

from anton.core.memory import skills as skills_mod
from anton.core.memory.skills import SkillStore

REAL_BUILTIN_ROOT = Path(skills_mod.__file__).parent / "builtin_skills"


@pytest.fixture(scope="module")
def T() -> str:
    """The build-fullstack-backend skill body (frontmatter stripped)."""
    store = SkillStore(root=REAL_BUILTIN_ROOT.parent / "_no_user_skills", builtin_root=REAL_BUILTIN_ROOT)
    skill = store.load("build-fullstack-backend")
    assert skill is not None and skill.provenance == "builtin"
    return skill.declarative_md


def test_template_declares_state_slot(T):
    assert "STATE = None" in T


def test_template_shows_open_store_usage(T):
    assert "from anton_state import open_store" in T
    assert "state_manifest.json" in T
    assert "Path(__file__).resolve().parent" in T


def test_rules_position_state_for_light_and_external_db_for_heavy(T):
    assert "For HEAVY/relational needs" in T
    assert "use an EXTERNAL database via a connected data source" in T


# --- shared-table API guidance (ENG-704) ---
def test_state_overlay_is_url_token_not_creds(T):
    # cloud overlay is now {url, token}, not the old STS {table, region, credentials}
    assert "url, token" in T
    assert "table, region" not in T


def test_store_api_mentions_collection_and_atomics(T):
    assert 'Collection(get_store(), "todos")' in T
    assert "store.increment(pk, sk=None, *, field, by=1)" in T
    assert "store.update(pk, sk=None, *, set_fields=None, add_fields=None, if_version=None)" in T


def test_store_api_drops_gsi_index_kwarg(T):
    # the query() signature no longer offers an index= argument in v1
    assert "index=None" not in T


def test_rules_warn_against_manual_mutation_retries(T):
    assert "Do NOT wrap a STATE mutation" in T
    assert "in your own retry loop" in T


def test_store_api_shows_versioned_read_modify_write(T):
    assert "todos.get(" in T
    assert 'if_version=game["_v"]' in T
    assert "ConditionalCheckFailed" in T
    assert 'games.put("current", new_game(), if_not_exists=True)' in T


def test_store_api_sends_pk_to_the_methods_not_the_constructor(T):
    assert "NEVER to the constructor" in T
    assert 'votes.list(pk="poll1")' in T


def test_store_api_shows_seeding_once(T):
    assert "RAISES `ConditionalCheckFailed` when the item exists" in T
    assert 'slots.put(t, {"time": t, "team": None}, if_not_exists=True)' in T


def test_store_api_answers_409_when_a_claimed_item_exists(T):
    assert "when a game already exists: catch it and answer 409" in T
    assert "`pass` is right ONLY for seeding" in T
    assert 'detail="already taken"' in T
