from __future__ import annotations

import re

import json
from pathlib import Path
from types import SimpleNamespace

from anton.core.artifacts.preview_policy import DEFAULT, fill_hosts
from anton.core.datasources.data_vault import LocalDataVault
from anton.core.tools.generate_artifact import engine, prompts, sub_tools
from anton.core.tools.generate_artifact.state import GenState
from anton.utils.datasources import DATASOURCES_HEADER, collect_datasource_catalog


def _state(**kw):
    base = dict(
        session=object(), artifact_type="fullstack-stateless-app",
        artifact_path=Path("/tmp/a"), slug="a", brief="Build X", is_fullstack=True,
    )
    base.update(kw)
    return GenState(**base)


def test_fsm_digraph_is_english_and_covers_nodes():
    g = prompts.FSM_DIGRAPH
    for node in [
        "data_verified", "define_required_data", "is_possible_to_fetch",
        "fetch_data_sample", "not_enough_data", "make_tech_spec",
        "is_fullstack", "make_api_spec", "generate_backend", "verify_backend",
        "generate_frontend", "verify_frontend", "run_app", "verify_fullstack",
    ]:
        assert node in g


def test_backend_rules_require_health_endpoint():
    assert "/api/health" in prompts._BACKEND_RULES


def test_decision_prompts_embed_the_graph_and_state():
    st = _state(data_notes="pad `a` cell 2 pulled 100 rows")
    system, user = prompts.build_required_data_prompt(st)
    assert "digraph" in system
    assert "Build X" in user
    assert "pad `a`" in user


def test_tech_spec_prompt_targets_spec_md():
    system, user = prompts.build_tech_spec_prompt(_state())
    assert "spec.md" in system or "spec.md" in user


def test_tech_spec_prompt_pins_the_stack():
    """The stack block lives in the step instruction now, so the hot path —
    which never saw the cold-start system prompt — gets it too."""
    system, user = prompts.build_tech_spec_prompt(_state())
    joined = system + user
    assert "FastAPI" in joined
    assert "Python >= 3.12" in joined
    assert "/api/*" in joined
    instruction = prompts.build_tech_spec_instruction(_state())
    assert prompts._TECH_SPEC_STACK in instruction
    assert "never mention a port number" in joined
    # The generator rules must state the target runtime too.
    assert "Python >= 3.12" in prompts._BACKEND_RULES


def test_fetch_data_prompts_exist():
    assert isinstance(prompts.build_fetch_data_system_prompt(Path("/tmp/a")), str)
    assert "scratchpad" in prompts.build_fetch_data_kickoff(_state()).lower()


def test_prompts_include_progress_journal():
    st = _state()
    _, user = prompts.build_required_data_prompt(st)
    assert "## Progress journal" not in user  # empty journal → no section
    st.record("data_check", "no", "need orders")
    _, user = prompts.build_required_data_prompt(st)
    assert "## Progress journal" in user
    assert "- data_check: no — need orders" in user


def test_backend_prompt_states_the_ds_env_var_convention():
    """Without the naming convention the generator guesses keys and fails _map_datasources."""
    for stateless in (True, False):
        system = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=stateless)
        assert "DS_<ENGINE>_<NAME>__<FIELD>" in system


def _catalog(tmp_path, connections, usage_notes=None):
    """A catalog from the real renderer over a vault holding `connections`
    (engine, name, fields)."""
    vault = LocalDataVault(tmp_path / "vault")
    for engine, name, fields in connections:
        vault.save(engine, name, fields)
    return collect_datasource_catalog(vault, usage_notes=usage_notes or {})


_TWO_DATABASES = [
    ("mysql", "df6b1140", {"host": "h"}),
    ("snowflake", "wh42", {"_user_label": "warehouse", "account": "a"}),
]


def test_backend_prompt_embeds_the_catalog_entries_the_artifact_declared(tmp_path):
    """Distinctive names — `_BACKEND_RULES` itself quotes DS_POSTGRES_PROD_DB__*
    and DS_HUBSPOT_MAIN__* as examples, so an assertion on those passes
    vacuously."""
    system = prompts.build_backend_system_prompt(
        Path("/tmp/a"), stateless=True, datasources=_catalog(tmp_path, _TWO_DATABASES),
        declared_sources=["sales rows from the warehouse (snowflake)"],
    )
    assert "DS_SNOWFLAKE_WH42__ACCOUNT" in system
    assert "DS_MYSQL_DF6B1140__HOST" not in system


def test_backend_prompt_replaces_the_catalog_with_a_note_when_no_source_is_declared(tmp_path):
    """Two databases and ten DS_* names once went into a backend whose spec
    said "no external data" — noise and a temptation."""
    system = prompts.build_backend_system_prompt(
        Path("/tmp/a"), stateless=True, datasources=_catalog(tmp_path, _TWO_DATABASES),
    )
    assert "None are used by this artifact" in system
    assert "DS_SNOWFLAKE_WH42__ACCOUNT" not in system
    assert "DS_MYSQL_DF6B1140__HOST" not in system


def test_datasource_section_keeps_the_whole_catalog_when_unsure(tmp_path):
    """Declared names are free text; a wrong drop costs a regeneration that
    the full catalog never does. Gathered cells reading `DS_*` count as a
    declaration the model forgot to make."""
    catalog = _catalog(tmp_path, _TWO_DATABASES)
    both = ("DS_MYSQL_DF6B1140__HOST", "DS_SNOWFLAKE_WH42__ACCOUNT")
    unsure = prompts._datasource_section(catalog, ["the article at http://x"], "")
    assert all(name in unsure for name in both)
    forgot = prompts._datasource_section(catalog, [], "cell: os.environ['DS_MYSQL_DF6B1140__HOST']")
    assert all(name in forgot for name in both)
    by_slug = prompts._datasource_section(catalog, ["mysql-df6b1140 orders"], "")
    assert "DS_MYSQL_DF6B1140__HOST" in by_slug and "DS_SNOWFLAKE" not in by_slug
    assert prompts._datasource_section(None, [], "") == ""


def test_datasource_section_matches_by_label_engine_id_and_engine_name(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            ("snowflake", "wh42", {"_user_label": "warehouse", "account": "a"}),
            ("postgres", "db", {"host": "h", "password": "p"}),
            ("optima-api", "x1", {"token": "t"}),
        ],
    )
    cases = {
        "the WAREHOUSE tables": "DS_SNOWFLAKE_WH42__ACCOUNT",  # label
        "postgres orders": "DS_POSTGRES_DB__HOST",  # engine id
        "WebArm Comarch Optima API invoices": "DS_OPTIMA_API_X1__TOKEN",  # engine name
    }
    for declared, expected in cases.items():
        section = prompts._datasource_section(catalog, [declared], "")
        assert [name for name in cases.values() if name in section] == [expected], declared


def _drive_and_postgres(tmp_path):
    """google_drive-work sorts before postgres-db, so both engines' notes
    come after the postgres block."""
    return _catalog(
        tmp_path,
        [
            ("google_drive", "work", {"auth_type": "oauth", "access_token": "t"}),
            ("postgres", "db", {"host": "h", "password": "p"}),
        ],
        usage_notes={"google_drive": "DRIVE-NOTE", "postgres": "PG-NOTE"},
    )


def test_datasource_section_keeps_notes_of_the_kept_engine_when_the_last_block_is_dropped(tmp_path):
    section = prompts._datasource_section(_drive_and_postgres(tmp_path), ["google_drive-work"], "")

    assert "DS_GOOGLE_DRIVE_WORK__ACCESS_TOKEN" in section
    assert "DS_POSTGRES_DB__HOST" not in section
    assert "DRIVE-NOTE" in section
    assert "(engine `google_drive`)" in section
    assert "Connected Google Drive accounts are available" in section


def test_datasource_section_drops_notes_of_a_filtered_out_engine(tmp_path):
    section = prompts._datasource_section(_drive_and_postgres(tmp_path), ["postgres-db"], "")

    assert "DS_POSTGRES_DB__HOST" in section
    assert "PG-NOTE" in section
    assert "DRIVE-NOTE" not in section
    assert "google_drive" not in section.replace("DS_GOOGLE_DRIVE", "")
    assert "Connected Google Drive accounts are available" not in section


def test_datasource_section_keeps_engines_apart_when_one_id_prefixes_another(tmp_path):
    catalog = _catalog(
        tmp_path,
        [
            ("optima", "ledger", {"_user_label": "ledger", "token": "t"}),
            ("optima-api", "billing", {"_user_label": "billing", "token": "t"}),
        ],
        usage_notes={"optima": "OPTIMA-NOTE", "optima-api": "OPTIMA-API-NOTE"},
    )

    section = prompts._datasource_section(catalog, ["billing"], "")

    assert "DS_OPTIMA_API_BILLING__TOKEN" in section
    assert "OPTIMA-API-NOTE" in section
    assert "DS_OPTIMA_LEDGER__TOKEN" not in section
    assert "OPTIMA-NOTE" not in section


def test_datasource_section_keeps_a_note_whose_code_quotes_a_notes_heading(tmp_path):
    note = "Run:\n```\n### Usage notes: x\nSELECT 1\n```\nAfter the fence."
    catalog = _catalog(
        tmp_path,
        [
            ("postgres", "db", {"host": "h", "password": "p"}),
            ("mysql", "df6b1140", {"host": "h"}),
        ],
        usage_notes={"postgres": note},
    )

    section = prompts._datasource_section(catalog, ["postgres-db"], "")

    assert note in section
    assert "DS_MYSQL" not in section


def test_fetch_prompt_embeds_the_datasource_catalog():
    catalog = "\n\n## Connected Data Sources\n- `hubspot-main` (hubspot) → DS_HUBSPOT_MAIN__ACCESS_TOKEN"
    system = prompts.build_fetch_data_system_prompt(
        Path("/tmp/a"), datasource_context=catalog
    )
    assert "DS_HUBSPOT_MAIN__ACCESS_TOKEN" in system


def test_backend_template_includes_secrets_block_and_os_import():
    """The verifier requires a module-level SECRETS dict (verifiers.py:171)."""
    rules = prompts._BACKEND_RULES
    assert "import os" in rules
    assert "SECRETS = {" in rules
    assert "os.environ.get(" in rules


def test_backend_rules_forbid_hoisting_secrets_to_module_level():
    """The AST check at verifiers.py:183 punishes copying a secret at import time."""
    rules = prompts._BACKEND_RULES.lower()
    # Case-insensitive: the prompt spells the phrase in caps ("AT ITS POINT OF
    # USE"), and the contract lock also compares via _squash — two tests about the
    # same thing must not disagree over letter case.
    assert "point of use" in rules
    assert "module-level" in rules


def test_backend_rules_explain_the_two_run_modes():
    """The SECRETS rule is followed better when the reason is stated."""
    rules = prompts._BACKEND_RULES
    assert "overlays" in rules.lower()


def test_stateless_and_stateful_rules_are_mutually_exclusive():
    stateless = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=True)
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)

    # stateless: no local storage at all, and no STATE SDK either
    assert "sqlite" in stateless.lower()
    assert "no local" in stateless.lower() or "must not persist" in stateless.lower()
    assert "state_manifest.json" not in stateless
    assert "Do NOT import `anton_state`" in stateless

    # stateful: durable state goes through the platform STATE store
    assert "STATE = None" in stateful
    assert "state_manifest.json" in stateful
    assert "open_store" in stateful
    # ...and the stateless branch's prohibition does not leak into it
    assert "assume read-only at runtime" not in stateful
    assert "Do NOT import `anton_state`" not in stateful


def test_shared_backend_rules_no_longer_hardcode_statelessness():
    """An unconditional STATELESS in _BACKEND_RULES broke fullstack-stateful-app."""
    rules = prompts._BACKEND_RULES
    assert "STATELESS:" not in rules
    assert "assume read-only at runtime" not in rules


def test_stateful_rules_carry_the_state_sdk_contract():
    """The STATE contract markers the verifier rules point at (contract lock)."""
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    # module-level slot + point-of-use store construction
    assert "STATE = None" in stateful
    assert "POINT OF USE" in stateful
    # manifest: flat object, never a CreateTable shape, collections registry
    assert "FLAT JSON object" in stateful
    assert "collections" in stateful
    # never in requirements.txt
    assert "NEVER list `anton_state`" in stateful
    # no scan / no secondary indexes, atomics, no manual retries on mutations
    assert "NO `scan()`" in stateful
    assert "increment" in stateful
    assert "retry loop" in stateful
    # heavy/relational data belongs in an external DB
    assert "EXTERNAL database" in stateful


def test_stateful_rules_show_versioned_read_modify_write():
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "todos.get(" in stateful
    assert 'if_version=game["_v"]' in stateful
    assert "ConditionalCheckFailed" in stateful
    assert 'games.put("current", new_game(), if_not_exists=True)' in stateful


def test_stateful_rules_send_pk_to_the_methods_not_the_constructor():
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "NEVER to the constructor" in " ".join(stateful.split())
    assert 'votes.list(pk="poll1")' in stateful


def test_stateful_rules_show_seeding_once():
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "RAISES `ConditionalCheckFailed` when the item exists" in " ".join(stateful.split())
    assert 'slots.put(t, {"time": t, "team": None}, if_not_exists=True)' in stateful


def test_stateful_rules_answer_409_when_a_claimed_item_exists():
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "when a game already exists: catch it and answer 409" in " ".join(stateful.split())
    assert "`pass` is right ONLY for seeding" in stateful
    assert 'detail="already taken"' in stateful


def test_stateful_rules_say_which_items_come_back_without_keys():
    """An app counted with `increment` and listed with `query`, read the option
    from `sk`, got None and showed every count as 0: the items those calls
    create carry no key attributes, locally and in the cloud broker."""
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "`increment`/`update` CREATES carries NO `pk`/`sk`" in stateful
    assert 'set_fields={"option": option}' in stateful
    # a put before each increment would reset the count every time
    assert "Never `put` a counter item before each" in stateful


def test_stateful_rules_keep_collection_data_behind_collection():
    """An app wrote through `Collection` (pk `_`, sk `<name>#<key>`) and read
    with raw `store.get`/`query` on its own keys, so it never found the vote."""
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert 'sk="<name>#<key>"' in stateful
    assert "read back ONLY through the same `Collection`" in stateful


def test_stateful_block_says_when_local_state_survives():
    """The STATE store must be described as working both locally and deployed."""
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    assert "Lambda" in stateful
    assert "locally" in stateful
    assert "SQLite" in stateful  # the local fallback driver


def test_api_spec_prompt_state_constraints_by_type():
    """Stateless and stateful each get their own persistence constraint block."""
    _, stateless_user = prompts.build_api_spec_prompt("ctx", stateless=True)
    _, stateful_user = prompts.build_api_spec_prompt("ctx", stateless=False)
    assert "## Stateless constraint" in stateless_user
    assert "## Durable state constraint" not in stateless_user
    assert "## Durable state constraint" in stateful_user
    assert "## Stateless constraint" not in stateful_user
    # key design guidance for the endpoint shapes
    assert "NO scan" in stateful_user
    assert "partition-key query" in stateful_user
    assert "atomic increment" in stateful_user


def test_api_spec_instruction_carries_the_rules_the_system_prompt_used_to():
    """On the hot path the node continues the shared history under the
    pipeline system prompt, so a system prompt of its own is never seen. The
    rules have to travel in the step message — kept elsewhere, they were not
    read, and the step produced a fenced OpenAPI 3.0 document with tags and
    header schemas."""
    instruction = prompts.build_api_spec_instruction(stateless=True)
    for marker in (
        "no markdown fence",
        "OpenAPI 3.1",
        "`## Backend`",
        "add none, drop none, rename none",
        "spelled exactly",
        "ONLY place the request and response shapes",
        "no invented",
        "`description` only where",
        "/api/...",
        "Compact",
        "no `tags`",
        "## Stateless constraint",
        "Write the OpenAPI JSON document now.",
    ):
        assert marker in instruction, marker
    assert "## Durable state constraint" in prompts.build_api_spec_instruction(stateless=False)


def test_both_kickoffs_carry_the_contract_as_one_line_of_json():
    """`openapi.json` is indented for people; indented it put 35.8 KB into
    each generator's kickoff where the compact form is 11.7 KB. Text that is
    not JSON passes through unchanged."""
    pretty = json.dumps({"openapi": "3.1.0", "paths": {"/api/t": {"get": {"responses": {"200": {}}}}}}, indent=2)
    compact = json.dumps(json.loads(pretty))
    assert "\n" in pretty and "\n" not in compact
    for kickoff in (
        prompts.build_backend_kickoff("ctx", pretty),
        prompts.build_frontend_kickoff("ctx", pretty),
    ):
        assert compact in kickoff
        assert pretty not in kickoff
    assert "{not json" in prompts.build_backend_kickoff("ctx", "{not json")


def test_cold_and_hot_api_spec_paths_ask_for_the_same_document():
    """The cold start prepends the assembled context; the instruction after
    it is byte-for-byte what the hot path sends on its own."""
    system, user = prompts.build_api_spec_prompt("## Product requirements\nX", stateless=True)
    assert user.startswith("## Requirements\n## Product requirements\nX")
    assert user.endswith(prompts.build_api_spec_instruction(stateless=True))
    assert "`make_api_spec` node" in system


def test_tech_spec_stack_pins_the_state_store():
    """Without this the spec writer invents sqlite and the generators build it."""
    stack = prompts._TECH_SPEC_STACK
    assert "STATE store" in stack
    assert "fullstack-stateful-app" in stack
    assert "Do NOT propose sqlite" in stack
    assert "EXTERNAL" in stack


def test_stateful_task_demands_the_manifest_file():
    """Stateful asks for three files (incl. state_manifest.json), stateless for two."""
    stateful = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=False)
    stateless = prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=True)
    assert "exactly three files" in stateful
    assert "state_manifest.json" in stateful
    assert "exactly two files" in stateless


def test_verifier_contract_reaches_both_frontend_prompts():
    """`_VERIFIER_CONTRACT` is quoted under `## Verifier contract` by the
    html-app builder and the fullstack frontend builder alike."""
    for rules in (
        prompts._VERIFIER_CONTRACT,
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
      for marker in (
        "explicit `<body>`",
        "absolute URL",
        "No root-relative path",
        "__antonCommentsLayer",
        "!important",
        "z-index",
        "stable `id`",
      ):
        assert marker in rules, marker


def test_frame_notes_follow_the_browser_gate_in_both_frontend_prompts():
    """BROWSER STORAGE and LINKS are not verifier checks. They sit after the
    browser-gate bullet under their own lead sentence, so neither they nor
    the browser gate read as the other kind."""
    assert "BROWSER STORAGE" not in prompts._VERIFIER_CONTRACT
    assert 'target="_blank"' not in prompts._VERIFIER_CONTRACT
    for text in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
        gate = text.index("Where a headless browser is available")
        notes = text.index("Not checked by the verifier, but the page breaks inside the frame")
        assert gate < notes < text.index("BROWSER STORAGE") < text.index('target="_blank"')


def test_verifier_contract_promises_the_browser_load_for_both_page_kinds():
    """S-02: the served fullstack page is loaded from its running backend
    after the launch. One bullet per page kind: the html-app prompt must not
    speak of a fullstack app, and each names the failure its own check can
    see (a local file under file://, a URL of the origin over http)."""
    assert "headless browser" not in prompts._VERIFIER_CONTRACT  # shared head only
    html = prompts.build_subagent_system_prompt(Path("/tmp/a"))
    front = prompts.build_frontend_system_prompt(Path("/tmp/a"))
    assert "the page is also loaded once right\n  after these checks" in html
    assert "local file that does not exist" in html
    assert "running backend" not in html
    assert "loaded once from\n  its running backend after the launch" in front
    assert "a URL that failed" in front and "route the backend does not serve" in front
    assert "local file that does not exist" not in front
    for text in (html, front):
        assert text.count("Where a headless browser is available") == 1
        assert "single-file" not in text


def test_design_rules_pick_the_chart_type_by_purpose():
    """S-04: the rules set every ECharts option but never said which chart
    fits which question; pie charts for comparisons and lines for categories
    are the result. Both frontend prompts carry the block."""
    rules = prompts._DESIGN_RULES
    assert "Chart type by purpose" in rules
    assert "line for change over time" in rules
    assert "bar for comparing" in rules
    assert "stacked bar for composition" in rules
    assert "scatter for the relation" in rules
    assert "donut ONLY for a simple part-of-a-whole" in rules
    assert "KPI\n  card, not a chart" in rules
    for text in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
        assert "Chart type by purpose" in text


def test_design_rules_require_units_and_formatters():
    """S-05: axis labels name the unit, every displayed number is formatted,
    one date format per page."""
    rules = prompts._DESIGN_RULES
    assert "Axes and units" in rules
    assert "names the measure AND its unit" in rules
    assert "`Revenue, USD`" in rules
    assert "goes through a `formatter`" in rules
    assert "never a raw float" in rules
    assert "One date format per page" in rules
    assert "estimated, sampled or converted" in rules


def test_design_rules_forbid_content_nobody_asked_for():
    """Pages gained invented brand names, status pills, marketing copy and
    footers that neither the request nor the PRD mentioned. Both page
    prompts carry the scope rule."""
    rules = prompts._DESIGN_RULES
    assert "render ONLY what the request, the PRD, `spec.md` and the API" in rules
    assert "invented brand" in rules
    assert "they never add other content" in rules
    # error states and the notes other design rules demand are not extras
    assert "functional states (loading, empty, error and API error messages)" in rules
    assert "chart subtitles, units, estimated or converted" in rules
    for text in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
        assert "render ONLY what the request, the PRD, `spec.md` and the API" in text


def test_design_rules_recommend_tailwind_but_keep_hand_written_css():
    """Tailwind via CDN is the recommended styling; a `<style>` block stays
    allowed, and no other library may be loaded. Both frontend prompts and
    the spec writer's stack block must agree, or the spec forbids what the
    frontend step is told to do."""
    rules = fill_hosts(prompts._DESIGN_RULES, DEFAULT)
    assert "https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4" in rules
    assert "recommended" in rules
    assert "Hand-written CSS" in rules
    assert "ONLY external resources" in rules
    # Both CDNs need network at view time: an offline requirement wins over
    # the recommendation, and the spec writer knows it too.
    assert "OFFLINE" in rules
    assert "offline" in prompts._TECH_SPEC_STACK
    for text in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
        prompts._TECH_SPEC_STACK,
    ):
        assert "Tailwind" in text
        assert "ECharts" in text
    # The spec block no longer says "inline CSS" as if a framework were banned.
    assert "inline CSS" not in prompts._TECH_SPEC_STACK


# ── backend prompt: same skeleton as the two frontend prompts ───────────────

def _backend_prompt(*, stateless: bool = True) -> str:
    return prompts.build_backend_system_prompt(
        Path("/tmp/artifact-prompt-probe"), stateless=stateless
    )


def test_backend_prompt_has_the_shared_skeleton_plus_its_own_rules():
    s = _backend_prompt()
    order = ["## Your task", "## What you receive", "## Workflow",
             "## Output protocol", "## Verifier contract", "## Backend rules",
             "## State rules", "## Tools"]
    positions = [s.index(h) for h in order]
    assert positions == sorted(positions), order
    assert "step is `generate_backend`" in s
    assert "one file per reply" in s
    assert "NOT part of the\njob" in s or "NOT part of the job" in s


def test_backend_prompt_carries_no_leftovers_from_the_role_block():
    s = _backend_prompt()
    for gone in (
        "SCRATCHPAD DISCIPLINE",
        "DATA INTO FILES",
        "HOW MUCH GOES IN ONE REPLY",
        "## Output folder",
        "/tmp/artifact-prompt-probe",
        "the brief's",
        "main agent",
        'write_file(path="index.html")',
        "</body></html>",
    ):
        assert gone not in s, gone
    # The python example replaces the html one in the output protocol.
    assert "uvicorn.run(app" in s.split("## Output protocol")[1].split("## Verifier")[0]


def test_backend_verifier_contract_names_what_verify_backend_checks():
    stateless = _backend_prompt(stateless=True)
    contract = stateless.split("## Verifier contract")[1].split("## Backend rules")[0]
    for marker in ("/api/health", 'Mangum(app, lifespan="off")', "SECRETS", "point of use",
                   "requirements.txt", "`anton_state`", "DS_*", "fails the step"):
        assert marker in contract, marker
    assert "`anton_state` is not imported" in contract
    stateful = _backend_prompt(stateless=False).split("## Verifier contract")[1].split("## Backend rules")[0]
    assert "STATE = None" in stateful and "state_manifest.json" in stateful


def test_backend_kickoff_does_not_open_with_a_scratchpad_invitation():
    kickoff = prompts.build_backend_kickoff("## Product requirements\nx", "{}")
    assert "confirm the schema/sample" not in kickoff
    assert "follow the workflow from your instructions" in kickoff
    assert 'write_file(path="backend.py", content=...)' in kickoff
    assert kickoff.index("## API Specification") < kickoff.index("follow the workflow")


def test_frontend_rules_pin_static_as_the_only_served_folder():
    assert "static/" in prompts._FRONTEND_RULES
    assert "only" in prompts._FRONTEND_RULES.lower()


def test_backend_rules_describe_requirements_line_format():
    rules = prompts._BACKEND_RULES
    assert "--index-url" in rules or "-r" in rules


def test_html_prompt_builder_takes_no_artifact_type():
    """One builder per artifact type. The type switch and its "unsupported"
    stub used to keep a third role block alive that no live prompt used (I-09);
    fullstack types go through `build_frontend_system_prompt`."""
    import inspect

    params = inspect.signature(prompts.build_subagent_system_prompt).parameters
    assert "artifact_type" not in params
    html = prompts.build_subagent_system_prompt(Path("/tmp/a"))
    assert "ONE self-contained HTML" in html or "single self-contained HTML file" in html
    assert "backend.py" not in html
    assert "Unsupported artifact type" not in html


def test_html_prompt_pins_the_registered_primary():
    """Otherwise the model writes the default name while metadata promises another."""
    system = prompts.build_subagent_system_prompt(
        Path("/tmp/a"), primary="report.html"
    )
    assert "report.html" in system


def test_html_prompt_falls_back_to_index_html():
    """primary is optional (Artifact.primary: str | None). The default is
    `index.html`, not the tool's dashboard-era `dashboard.html`, which a card
    game once got written under."""
    for primary in (None, ""):
        system = prompts.build_subagent_system_prompt(
            Path("/tmp/a"), primary=primary
        )
        assert "index.html" in system
        assert "dashboard.html" not in system


def test_size_rules_block_is_present_in_both_frontend_prompts():
    """Split writing is needed by html-app and the fullstack frontend alike;
    both quote the one `_GEN_SIZE_RULES` block."""
    assert "mode=\"a\"" in prompts._GEN_SIZE_RULES
    for system in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
        assert "mode=\"a\"" in system
        assert "Split ONLY" in system


def _generator_prompts() -> dict[str, str]:
    """The three prompts that write files, as the model receives them."""
    return {
        "html": prompts.build_subagent_system_prompt(Path("/tmp/a")),
        "frontend": prompts.build_frontend_system_prompt(Path("/tmp/a")),
        "backend": prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=True),
    }


def test_generator_prompts_no_longer_forbid_splitting_a_file():
    """The old HARD RULE outweighed any block below it — it must stay gone."""
    for name, system in _generator_prompts().items():
        assert "Do NOT split a single file across multiple calls" not in system, name
        assert "exactly once per file" not in system, name


def test_generator_prompts_document_the_content_argument():
    """The file travels in `content`; the tools line names it before `mode`."""
    for name, system in _generator_prompts().items():
        assert "write_file(path, content, mode" in system, name
        assert "write_file(path, mode" not in system, name


def test_generator_prompts_no_longer_demand_one_shot_embedding():
    """The old USING DATA paragraph told the model to embed data in one call."""
    for name, system in _generator_prompts().items():
        assert "EMBED the real data into the output file" not in system, name
        assert "mode=\"a\"" in system, name


def test_tech_spec_prompt_requires_an_insight_list_for_html_app():
    system, user = prompts.build_tech_spec_prompt(
        _state(artifact_type="html-app", is_fullstack=False)
    )
    joined = system + user
    assert "insight" in joined.lower()
    assert "one line each" in joined.lower()


def test_fetch_prompt_tells_the_node_to_reuse_the_named_pad():
    """A fresh pad name gives an isolated environment — variables and imports are lost."""
    system = prompts.build_fetch_data_system_prompt(Path("/tmp/a"))
    low = system.lower()
    assert "only what is missing" in low or "only the missing" in low
    assert "same scratchpad" in low


def test_fetch_prompt_embeds_the_public_sources_catalog():
    system = prompts.build_fetch_data_system_prompt(
        Path("/tmp/a"), public_sources="PUBLIC DATA:\n- Google News RSS: ..."
    )
    assert "Google News RSS" in system


def test_fetch_prompt_carries_the_scratchpad_discipline():
    """The rules from the main agent's system prompt never reached the
    pipeline's scratchpad user; `_ROLE_COMMON` is where they live now."""
    system = prompts.build_fetch_data_system_prompt(Path("/tmp/a"))
    for marker in (
        "clean namespace",   # nothing is pre-imported
        "120",               # the hard per-cell timeout
        "print(",            # output only via print
        "DS_",               # credentials arrive as env vars
        "data_vault",         # must not be read directly
        "change strategy",   # switch approach after a repeated failure
    ):
        assert marker in system, marker


def test_exec_field_requirement_is_stated_once_per_prompt():
    """`one_line_description` is required once — no second copy anywhere."""
    prompts_seen = _generator_prompts()
    prompts_seen["fetch"] = prompts.build_fetch_data_system_prompt(Path("/tmp/a"))
    for name, system in prompts_seen.items():
        assert system.count("one_line_description") == 1, name


def test_fetch_prompt_has_no_write_file_instructions():
    """The node writes no files — write_file instructions only get in its way."""
    system = prompts.build_fetch_data_system_prompt(Path("/tmp/a"))
    assert "Do NOT write any artifact files" in system
    assert "write_file" not in system
    assert "read_text_file" not in system
    assert "mode=\"a\"" not in system


def test_fetch_prompt_keeps_the_common_part():
    """The node still needs scratchpad, the discipline and finish."""
    system = prompts.build_fetch_data_system_prompt(Path("/tmp/a"))
    for marker in ("scratchpad(", "finish(", "clean namespace", "DS_"):
        assert marker in system, marker


def test_generator_prompts_still_get_the_write_part():
    for system in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
        prompts.build_backend_system_prompt(Path("/tmp/a"), stateless=True),
    ):
        assert "write_file" in system
        assert "finish(" in system


def test_tech_spec_instruction_refuses_to_restate_a_prd_it_has():
    """A full spec next to a confirmed PRD is near-pure duplication (measured
    2026-08-27: 190 s / 13k output tokens restating a 20 KB PRD; measured
    2026-09-16: a 5.5 KB spec for a 2.1 KB PRD, five of eight sections a
    retelling), and `_spec_context` carries both into every generation
    prompt. The rule is in the INSTRUCTION, because the hot path never saw
    the cold-start system prompt where it used to live."""
    instruction = prompts.build_tech_spec_instruction(
        _state(artifact_type="html-app", is_fullstack=False, prd="# PRD\nGoal: x")
    )
    assert "Do not restate the PRD" in instruction
    assert "Implementation notes" in instruction
    assert "No acceptance criteria" in instruction
    assert "Do not call any tool" in instruction


def test_tech_spec_instruction_drops_the_no_restate_rule_without_a_prd():
    """Nothing to restate — the rule would only confuse."""
    instruction = prompts.build_tech_spec_instruction(
        _state(artifact_type="html-app", is_fullstack=False)
    )
    assert "Do not restate the PRD" not in instruction
    assert "Implementation notes" in instruction


def test_tech_spec_instruction_names_the_user_language_and_keeps_headings():
    """spec.md is written in the user's language, but `## Backend` is read
    back by name (`engine._declared_api_paths`), so headings stay as listed."""
    instruction = prompts.build_tech_spec_instruction(
        _state(artifact_type="fullstack-stateless-app", user_language="Russian")
    )
    assert "Write the prose in Russian" in instruction
    assert (
        "`## Insights`, `## Implementation notes` and `## Backend` exactly as "
        "written, in English"
    ) in instruction
    html = prompts.build_tech_spec_instruction(
        _state(artifact_type="html-app", is_fullstack=False, user_language="Russian")
    )
    assert "`## Insights` and `## Implementation notes` exactly as written" in html


def test_tech_spec_instruction_falls_back_without_a_language():
    instruction = prompts.build_tech_spec_instruction(SimpleNamespace())
    assert "Write the prose in English" in instruction


def test_tech_spec_instruction_adds_a_backend_section_for_fullstack():
    """Fullstack specs feed the API design: they get a `## Backend` section
    on top of the shared rules, not a licence to retell the PRD."""
    fullstack = prompts.build_tech_spec_instruction(
        _state(artifact_type="fullstack-stateless-app", is_fullstack=True, prd="# PRD")
    )
    html = prompts.build_tech_spec_instruction(
        _state(artifact_type="html-app", is_fullstack=False, prd="# PRD")
    )
    assert "## Backend" in fullstack and "/api/*" in fullstack
    assert "## Backend" not in html
    assert "Do not restate the PRD" in fullstack
    # The section lists endpoints; the contract (shapes, fields, formats)
    # lives in openapi.json only — run 18 had the two disagree.
    assert "No request or response shapes" in fullstack
    assert "`openapi.json`" in fullstack


def test_tech_spec_instruction_leaves_the_frontends_design_rules_alone():
    """Seen live: the spec spent lines on palette, flip timing and a
    breakpoint the generator's own `_DESIGN_RULES` already decide."""
    instruction = prompts.build_tech_spec_instruction(_state(prd="# PRD"))
    assert "frontend's own design rules" in instruction
    assert "theme, fonts, chart library" in instruction


def test_cold_and_hot_tech_spec_paths_ask_for_the_same_document():
    """The cold-start prompt is the assembled context plus the very same
    instruction the hot path sends — one text, one set of rules."""
    st = _state(artifact_type="html-app", is_fullstack=False, prd="# PRD")
    _, user = prompts.build_tech_spec_prompt(st)
    assert user.endswith(prompts.build_tech_spec_instruction(st))


def test_generator_prompts_say_verification_is_not_the_models_job():
    """Nine of twenty rounds of a live run went to self-checks the
    deterministic verifier repeats anyway — and the round budget died of it.
    The rule lives in the workflow block of every generator prompt."""
    for name, system in _generator_prompts().items():
        # "file" for the two single-file pages, "files" for the backend.
        assert re.search(r"Do not read the files? back and do not run checks", system), name
        assert "deterministic verifier" in system, name


def test_role_forbids_new_scratchpad_names():
    assert "NEVER create a scratchpad with a new name" in prompts._ROLE_COMMON


def test_the_size_rules_no_longer_state_a_character_limit():
    """The limit was derived from how long a silent connection survives, and
    tool arguments stream now, so there is no silence to survive.

    Keeping the number would make the model split files that fit — and every
    needless split costs a whole round. The ceiling that remains is the reply's
    own output budget, which needs no number here.
    """
    d = prompts._GEN_SIZE_RULES
    assert "characters of `content`" not in d
    assert "HARD CHUNK LIMIT" not in d
    # The phrase that produced the opposite error: naming the first two chunks
    # as "where oversized calls fail" had the model keep exactly those small
    # and then send 19 819 characters in the one right after.
    assert "oversized calls fail" not in d
    assert "single `write_file`" in d


def test_the_size_guidance_is_a_number_the_model_can_check():
    """"When it fits in your output budget" is a condition the model cannot
    evaluate — it has no view of its remaining tokens.

    Measured 2026-09-15: asked that way, it followed the concrete splitting
    recipe underneath instead and cut a 33 687-character file that would have
    fit, costing a round. The figure is in CHARACTERS because that is what the
    model can compare against the file it is about to write, and it is quoted
    from the constant so the prompt and the budget cannot drift apart.
    """
    from anton.core.tools.generate_artifact.state import REPLY_BODY_CHARS

    d = prompts._GEN_SIZE_RULES
    assert f"{REPLY_BODY_CHARS:,} characters" in d
    assert "output budget" not in d


def test_splitting_is_described_as_the_exception_not_the_recipe():
    """The old text prescribed WHERE to split — head/style/body, then the data
    block, then the markup, then the scripts. That is a procedure the model can
    execute without ever weighing whether to split at all, and the one live
    split we measured fell exactly on the boundary it named.
    """
    d = prompts._GEN_SIZE_RULES

    # No structural recipe left.
    for gone in ("opening `<body>`", "then the scripts", "First part:"):
        assert gone not in d, gone

    # The whole-file case is stated before the split case.
    assert d.index("single `write_file`") < d.index("Split ONLY")


_OLD_PROTOCOL = ("ANTON_FILE", "between the markers", "closing marker", "marker lines",
                 "body of THIS reply", "plus one `write_file`", "one more body")


def test_no_prompt_or_kickoff_describes_the_marker_protocol(tmp_path: Path):
    surfaces = {
        **_generator_prompts(),
        "html kickoff": prompts.build_user_kickoff("## Brief\nx"),
        "frontend kickoff": prompts.build_frontend_kickoff("ctx", "{}"),
        "backend kickoff": prompts.build_backend_kickoff("ctx", "{}"),
        "write_file schema": sub_tools.WRITE_FILE_SCHEMA["description"],
        "wind-down": engine._WIND_DOWN_MSG,
        "write result": sub_tools.write_file(tmp_path, "a.html", "x")["message"],
    }
    for name, text in surfaces.items():
        for phrase in _OLD_PROTOCOL:
            assert phrase not in text, (name, phrase)


# ── The read surfaces must agree ────────────────────────────────────────────
#
# A live run found them disagreeing in the way that costs the most: the only
# place saying a whole-file read is expensive and must not be used to check
# finished work was the tool schema, while the system prompt promised the
# default read was "all you need". The model believed the promise and then
# escalated to a whole-file read anyway. The system prompt, the read tool's
# description and the size rules must say the same things.

def _write_loop_prompts() -> dict[str, str]:
    """Every system prompt a `_run_loop` write round can be sent.

    All three, not just the html-app one: they share the FILE TOOLS and chunk
    sections, so a fix applied to one surface and not the others is exactly the
    divergence these tests exist to catch.
    """
    return {
        "html-app": prompts.build_subagent_system_prompt(
            Path("/tmp/a"), primary="index.html"
        ),
        "frontend": prompts.build_frontend_system_prompt(Path("/tmp/a")),
        "backend": prompts.build_backend_system_prompt(Path("/tmp/a")),
    }


def test_every_surface_names_the_tail_read_and_the_whole_file_read():
    from anton.core.tools.generate_artifact.sub_tools import GEN_READ_TEXT_FILE_DESCRIPTION

    surfaces = {**_write_loop_prompts(), "tool": GEN_READ_TEXT_FILE_DESCRIPTION}
    for name, text in surfaces.items():
        assert "start_line=-20" in text, name
        assert "end_line=-1" in text, name
        assert "never to check finished work" in text, name


def test_no_surface_still_names_the_old_read_tool():
    for name, text in _write_loop_prompts().items():
        assert "read_file" not in text, name
        assert "full=true" not in text, name


def test_no_surface_still_claims_the_tail_is_all_you_need():
    """Falsified by the run: the tail says nothing about the middle of a file,
    so promising it is sufficient is what sends the model looking for a way
    around it."""
    for name, text in _write_loop_prompts().items():
        assert "which is all you need" not in text, name


def test_every_surface_says_write_file_reports_the_lines_of_each_part():
    from anton.core.tools.generate_artifact.sub_tools import GEN_READ_TEXT_FILE_DESCRIPTION

    for name, text in _write_loop_prompts().items():
        assert "the lines this part occupies" in text, name
        assert "without reading" in text, name
        assert "reports the lines each part occupies" in text, name
    assert "reports the lines each part occupies" in GEN_READ_TEXT_FILE_DESCRIPTION


# ── html-app generator prompt: structure ────────────────────────────────────
#
# The prompt was reordered so the model reads the task and its done-criterion
# first, then what its input carries, then the workflow, and only then the
# mechanics. Each rule is stated once. These locks hold the order, the input
# headings (which must match what `_spec_context` renders) and the removals.

def _html_prompt(primary: str = "index.html") -> str:
    return prompts.build_subagent_system_prompt(
        Path("/tmp/artifact-prompt-probe"), primary=primary
    )


def test_html_prompt_states_the_task_before_the_mechanics():
    s = _html_prompt()
    order = ["## Your task", "## What you receive", "## Workflow",
             "## Output protocol", "## Verifier contract", "## Tools"]
    positions = [s.index(h) for h in order]
    assert positions == sorted(positions), order


def test_html_prompt_names_the_input_sections_spec_context_renders():
    """The old text pointed at `## Data gathered so far`, a heading only the
    data-phase nodes ever see; the generator's kickoff renders `## Data`."""
    s = _html_prompt()
    for heading in (
        "`## Brief`",
        "`## Data`",
        "`### Sources read from the web`",
        "`## Technical specification`",
        "`## Progress journal`",
        prompts.PRD_SECTION_FOOTER,
    ):
        assert heading in s, heading
    assert "Data gathered so far" not in s


def test_html_prompt_carries_no_leftovers_from_other_builders():
    """Absolute folder path, fullstack wording and the two-tool-era 'main
    agent' all came from shared constants the html-app prompt no longer uses."""
    s = _html_prompt()
    assert "/tmp/artifact-prompt-probe" not in s
    assert "fullstack" not in s.lower()
    assert "main agent" not in s
    assert "api()" not in s
    assert "backend" not in s.lower()
    # The old DATA INTO FILES block told the model to append the data as its
    # own part — contradicting the whole-file-in-one-call default.
    assert "DATA INTO FILES" not in s
    assert "as its own\n  part" not in s


def test_html_prompt_states_each_rule_once():
    s = _html_prompt()
    assert s.count('name="viewport"') == 1
    assert s.count("VERIFICATION IS NOT YOUR JOB") == 0
    assert "NOT part of the job" in s


def test_html_prompt_names_the_ui_language():
    """Named, not "the language of the PRD": a step left to infer the
    language is where an English run turned Russian."""
    s = _html_prompt()
    assert "Write the UI text in English unless the PRD or the brief asks" in s
    assert "language of the PRD" not in s


def test_html_prompt_states_the_content_argument_and_the_size_from_the_constant():
    from anton.core.tools.generate_artifact.state import REPLY_BODY_CHARS

    s = _html_prompt()
    assert 'write_file(path="index.html", content=' in s
    assert f"{REPLY_BODY_CHARS:,} characters" in s
    assert s.index("single `write_file`") < s.index("Split ONLY")


def test_reply_body_chars_fits_the_least_dense_measured_model():
    """Measured through the gateway with the body in `content`: Claude wrote
    1.35-1.70 characters per output token, luna 2.93-3.10. The worst case times
    the write budget, with margin, is the ceiling."""
    from anton.core.tools.generate_artifact.state import GEN_WRITE_MAX_TOKENS, REPLY_BODY_CHARS

    assert REPLY_BODY_CHARS == 24_000
    assert REPLY_BODY_CHARS < GEN_WRITE_MAX_TOKENS * 1.35


def test_design_rules_do_not_restate_the_contract():
    """The two halves are quoted under their own headings by both frontend
    builders, so a rule must live in exactly one of them."""
    assert 'name="viewport"' not in prompts._DESIGN_RULES
    for system in (
        prompts.build_subagent_system_prompt(Path("/tmp/a")),
        prompts.build_frontend_system_prompt(Path("/tmp/a")),
    ):
        assert "## Verifier contract\n" in system
        assert "## Design rules\n" in system


# ── fullstack frontend prompt: same skeleton as html-app ────────────────────
#
# Live runs showed the html-app structure holding — one body, no self-check —
# so the fullstack frontend uses the same blocks, with the fullstack-only
# material in the task paragraph and a `## Fullstack rules` section.

def _fullstack_prompt() -> str:
    return prompts.build_frontend_system_prompt(Path("/tmp/artifact-prompt-probe"))


def test_fullstack_prompt_has_the_html_app_skeleton_plus_its_own_rules():
    s = _fullstack_prompt()
    order = ["## Your task", "## What you receive", "## Workflow",
             "## Output protocol", "## Verifier contract", "## Fullstack rules",
             "## Design rules", "## Tools"]
    positions = [s.index(h) for h in order]
    assert positions == sorted(positions), order
    assert s.count("static/index.html") >= 3  # task, workflow, output protocol


def test_fullstack_prompt_carries_no_leftovers_from_the_role_block():
    """Scratchpad discipline, the html-app data recipe, a second copy of the
    write protocol and the absolute folder path all came from `_ROLE`."""
    s = _fullstack_prompt()
    for gone in (
        "SCRATCHPAD DISCIPLINE",
        "DATA INTO FILES",
        "HOW MUCH GOES IN ONE REPLY",
        "## Output folder",
        "/tmp/artifact-prompt-probe",
        "main agent",
        "VERIFICATION IS NOT YOUR JOB",
        "the brief's",
    ):
        assert gone not in s, gone
    assert "NOT part of the job" in s
    assert s.count('name="viewport"') == 1
    assert s.count("Split ONLY") == 1


def test_fullstack_prompt_names_its_input_sections_and_the_api_spec():
    s = _fullstack_prompt()
    for heading in (
        "`## Data`",
        "`## Technical specification`",
        "`## Progress journal`",
        "`## API Specification`",
        prompts.PRD_SECTION_FOOTER,
    ):
        assert heading in s, heading
    assert "Write the UI text in English unless the PRD or the brief asks" in s
    # The two fullstack-only verifier failures are announced as such.
    assert 'name="api-base"' in s
    assert "fails the step" in s


def test_fullstack_prompt_and_kickoff_do_not_invite_a_data_step():
    """The page fetches from the backend; the old kickoff opened with "Use the
    scratchpad tool to inspect a data sample", an invitation to spend a round
    on data the page will never embed."""
    s = _fullstack_prompt()
    assert "Embed no data" in s
    kickoff = prompts.build_frontend_kickoff("## Product requirements\nx", "{}")
    assert "inspect a data sample" not in kickoff
    assert "follow the workflow from your instructions" in kickoff
    assert kickoff.index("## API Specification") < kickoff.index("follow the workflow")


def _slug_catalog(*slugs: str) -> SimpleNamespace:
    """A `DatasourceCatalog` stand-in: the slugs and the rendered section."""
    rendered = DATASOURCES_HEADER + "\n" + "\n".join(f"- {s} (REST API)" for s in slugs)
    return SimpleNamespace(
        connections=tuple(SimpleNamespace(slug=s) for s in slugs),
        render=lambda slugs=None: rendered,
    )


def _data_state(**kw):
    base = dict(
        artifact_type="html-app", is_fullstack=False,
        datasource_catalog=_slug_catalog("rest-gw"),
        public_sources="## Public data sources\n- open-meteo",
        scratchpads_context="## Scratchpads already in this session\n- main (3 cells)",
        known_data="site,lat\nToronto,43.7",
    )
    base.update(kw)
    return _state(**base)


def test_the_data_decisions_see_connections_public_sources_pads_and_known_data():
    st = _data_state()
    for _, user in (
        prompts.build_required_data_prompt(st),
        prompts.build_can_fetch_prompt(st, "- sites"),
    ):
        assert "- rest-gw (REST API)" in user
        assert "open-meteo" in user
        assert "main (3 cells)" in user
        assert "Toronto,43.7" in user


def test_the_data_decisions_say_so_when_nothing_is_connected():
    _, user = prompts.build_can_fetch_prompt(_data_state(datasource_catalog=None), "- sites")
    assert f"{DATASOURCES_HEADER}\n(none)" in user


def test_define_may_answer_that_nothing_is_missing_but_not_for_a_description():
    system, _ = prompts.build_required_data_prompt(_data_state())
    assert "Return an empty `items` list when nothing is missing" in system
    assert "without the values is not the data" in system


def test_can_fetch_counts_a_scratchpad_as_a_source():
    system, _ = prompts.build_can_fetch_prompt(_data_state(), "- sites")
    assert "connection, public source or scratchpad" in system
    assert "NOT possible only when none of them can" in system


def test_the_fetch_kickoff_carries_the_full_list_and_the_pads():
    required = "- sites — from rest-gw /sites (" + "needed for the map " * 30 + ")"
    kickoff = prompts.build_fetch_data_kickoff(_data_state(), required)
    assert f"## Data to fetch in this step\n{required}" in kickoff
    assert "## Scratchpads already in this session\n- main (3 cells)" in kickoff
    bare = prompts.build_fetch_data_kickoff(_data_state(scratchpads_context=""))
    assert "## Data to fetch in this step" not in bare
    assert "## Scratchpads already in this session" not in bare


def test_the_fetch_kickoff_carries_long_known_data_whole():
    rows = "\n".join(f"site-{i},{i}.0" for i in range(2000))
    kickoff = prompts.build_fetch_data_kickoff(_data_state(known_data=rows))
    assert rows in kickoff
    assert "(truncated" not in kickoff


def test_the_graph_shows_the_forced_fetch_and_the_loop_back():
    g = prompts.FSM_DIGRAPH
    assert 'is_possible_to_fetch -> fetch_data_sample    [label="no, once, when connections exist"]' in g
    assert "fetch_data_sample    -> define_required_data" in g
    assert 'fetch_data_sample    -> not_enough_data      [label="iterations exhausted"]' in g
