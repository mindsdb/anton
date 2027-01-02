from anton.core.tools.progress import ToolProgress as ToolProgress
from anton.core.tools.tool_handlers import (
    FORGET_MAX_ENTRIES,
    MEMORY_ENTRY_KINDS,
    handle_ask_user,
    handle_create_artifact,
    handle_forget,
    handle_generate_artifact,
    handle_generate_image,
    handle_inspect_artifact,
    handle_launch_backend,
    handle_list_artifacts,
    handle_memorize,
    handle_read_image,
    handle_read_text_file,
    handle_recall,
    handle_scratchpad,
    handle_select_path,
    handle_update_artifact_metadata,
)
from anton.core.artifacts.listing import FIELDS as ARTIFACT_LIST_FIELDS
from anton.core.llm.prompts import cut_spans
from anton.core.utils.scratchpad import SCRATCHPAD_ACTIONS
from anton.core.utils.write_hold import handle_approve_held_write
from anton.core.tools.text_file import DEFAULT_LINE_COUNT, MAX_OUTPUT_CHARS

from dataclasses import dataclass, replace
from typing import Callable, Optional


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict
    handler: Callable
    prompt: Optional[str] = None
    unlock_skill: Optional[str] = None


SCRATCHPAD_TOOL = ToolDef(
    name="scratchpad",
    description=(
        "Persistent Python pad (`exec`/`view`/`dump`/`install`/`reset`/`remove`; "
        "kept alive automatically; after a kill it restarts and restores everything else automatically — "
        "you do not need to reset; never print credentials). Output over 12,000 characters is cut to its first 6,000 and last 4,000 (only its start when lines are very long); "
        "`last_output` holds the whole text until other output is cut: search it or print a slice before you rely on cut output. Globals: get_llm(), agentic_loop(), "
        "classify(texts, categories) / classify_yes_no(texts, question), "
        "web_search(query), sample(var), progress(msg), search_pdfs(query, root='.', max_hits=30, max_seconds=20) (PDF docs only)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(SCRATCHPAD_ACTIONS)},
            "name": {"type": "string"},
            "code": {"type": "string"},
            "packages": {"type": "array", "items": {"type": "string"}},
            "one_line_description": {"type": "string"},
            "estimated_execution_time_seconds": {"type": "integer"},
            "confirm_new_scratchpad": {"type": "boolean"},
        },
        "required": ["action", "name"],
    },
    handler=handle_scratchpad,
)


def _without_web_search_description(text: str) -> str:
    return cut_spans(text, ("web_search(query), ", "sample(var)", ""))


NO_WEB_SEARCH_SCRATCHPAD_TOOL = replace(
    SCRATCHPAD_TOOL, description=_without_web_search_description(SCRATCHPAD_TOOL.description)
)
NO_INTERNET_SCRATCHPAD_TOOL = replace(
    SCRATCHPAD_TOOL, description=_without_web_search_description(SCRATCHPAD_TOOL.description)
)


_PRINT_TO_USER_HELPER = "print_to_user(text, format) (shows long output to the user)"


def _without_classify(tool: ToolDef) -> ToolDef:
    text = tool.description
    start = text.index("classify(texts, categories)")
    end = text.index("), ", start) + 3
    text = text[:start] + text[end:]
    return replace(tool, description=text)


NO_CLASSIFY_SCRATCHPAD_TOOL = _without_classify(SCRATCHPAD_TOOL)
NO_WEB_SEARCH_NO_CLASSIFY_SCRATCHPAD_TOOL = _without_classify(NO_WEB_SEARCH_SCRATCHPAD_TOOL)
NO_INTERNET_NO_CLASSIFY_SCRATCHPAD_TOOL = _without_classify(NO_INTERNET_SCRATCHPAD_TOOL)


def scratchpad_tool(
    *, internet_research: bool = True, classify: bool = True, web_search: bool = True, print_to_user: bool = False
) -> ToolDef:
    """The scratchpad tool for a session with or without internet research, classify(), web_search() and
    print_to_user()."""
    if print_to_user:
        tool = scratchpad_tool(internet_research=internet_research, classify=classify, web_search=web_search)
        return replace(tool, description=cut_spans(
            tool.description, ("progress(msg), ", "", f"progress(msg), {_PRINT_TO_USER_HELPER}, "),
        ))
    if not internet_research:
        return NO_INTERNET_SCRATCHPAD_TOOL if classify else NO_INTERNET_NO_CLASSIFY_SCRATCHPAD_TOOL
    if not web_search:
        return NO_WEB_SEARCH_SCRATCHPAD_TOOL if classify else NO_WEB_SEARCH_NO_CLASSIFY_SCRATCHPAD_TOOL
    return SCRATCHPAD_TOOL if classify else NO_CLASSIFY_SCRATCHPAD_TOOL


LEAN_TOOL_DESCRIPTIONS = {
    "recall_skill": "Load a skill from Procedural memory and follow it.",
    "read_image": "View an image file (PNG/JPG/GIF/WEBP/BMP) by path.",
    "read_text_file": "Read a text file (default 1000 lines; end_line=-1 = EOF; one call/file).",
    "select_path": (
        "Resolve a project path via candidates/glob (1 glob auto-resolves; else confirm). "
        "Files outside the project can't be reached: ask user to attach them."
    ),
    "memorize": (
        "Save a rule or lesson (project by default), or a global profile fact. "
        "A personal preference 'for my later chats' is a global always rule unless limited to this project."
    ),
    "list_artifacts": "List workspace artifacts, newest first (`match` for full record).",
    "launch_backend": "Start/restart a hand-built backend (`build-fullstack-backend`; not needed after generate_artifact).",
    "edit_artifact": (
        "Change an artifact’s layout or behavior (restyle/relabel/filter/sort/chart, figure-verification "
        "note, bug/browser fix). Use instead of scratchpad or generate_artifact (unless rebuilding). "
        "Rename with update_artifact(name=...). Not for data refreshes: use the `refresh-artifact-data` skill."
    ),
    "connect_new_datasource": "Save user-pasted credentials via known_variables; use via DS_<ENGINE>_<NAME>__<FIELD>.",
    "publish_or_preview": "Check/preview/publish an HTML artifact ('publish' publishes directly when asked).",
    "run_command": "Run one shell command line; get stdout+stderr, exit code and the scratchpad it ran in (`main` if you have none: use it for Python too). Not interactive.",
    "create_skill_draft": "Claim a skill staging folder and write SKILL.md to skill_file (never project skills/).",
}


def lean_tool_description(tool: dict, tools: dict[str, dict], *, dashboard_skill: bool = True) -> str | None:
    name, props = tool["name"], tool["input_schema"].get("properties", {})
    fullstack, editor = "launch_backend" in tools, "edit_artifact" in tools
    single = "name" in tools.get("generate_artifact", {}).get("input_schema", {}).get("properties", {})
    if name == "generate_artifact":
        kinds = "dashboard, report page or fullstack app" if fullstack else "dashboard or report page"
        if single:
            text = (f"Build a NEW web artifact ({kinds}) end to end: pass name, user_request (verbatim), "
                    "user_language and agent_understanding; omit slug.")
        else:
            text = (f"Build a web artifact ({kinds}) registered with create_artifact end to end: pass slug, "
                    "user_request (verbatim), user_language and agent_understanding.")
        text += (" It gathers data, writes/verifies code"
                 + (", and launches fullstack backends" if fullstack else "") + ". Do not fetch data first"
                 + (" or call create_artifact" if single else "") + ". Follow its returned instruction.")
        if editor:
            text += (" Pass existing slug only to rebuild (a whole-page redesign); for page edits use edit_artifact." if single
                     else " For page edits use edit_artifact; a whole-page redesign rebuilds here.")
        return text
    if name == "create_artifact":
        direct = "fully specified" in tool["description"]
        skills = " or ".join((["build-html-dashboard"] if dashboard_skill else [])
                             + (["build-fullstack-backend"] if fullstack else []))
        return ("Register an artifact folder before writing files manually: document, dataset, image, mixed"
                + (", or a fully specified report" if direct else "") + "."
                + (" For a new web page/app call generate_artifact directly." if single
                   else " For web pages/apps, register here then call generate_artifact.")
                + (f" Before hand-editing generator code, recall {skills}." if skills else ""))
    if name == "update_artifact":
        if "port" in props:
            return "Update artifact metadata: name (to rename), primary file, backend port, or backend datasources."
        return "Update artifact metadata: name (to rename), primary file, or datasources."
    if name == "select_path" and "Two modes" in tool["description"]:
        return ("Show user a file picker for an absolute path: BROWSE (`prompt`+`kind`) when location is unknown; "
                "PICK (`candidates` or glob `pattern`) inside project (1 pattern match auto-resolves).")
    if name == "connect_new_datasource" and "(b) Interactive" in tool["description"]:
        return None
    if name == "publish_or_preview" and "prompts the user to preview/publish/skip" in tool["description"]:
        return None
    return LEAN_TOOL_DESCRIPTIONS.get(name)


def lean_scratchpad_description(*, internet_research: bool = True, classify: bool = True,
                                web_search: bool = True, print_to_user: bool = False) -> str:
    helpers = ["get_llm() (system=, messages=)",
               "agentic_loop(system=, user_message=, tools=, handle_tool=)"]
    if classify:
        helpers.append("classify/classify_yes_no")
    if internet_research and web_search:
        helpers.append("web_search(query)")
    helpers.append("sample(var)")
    if print_to_user:
        helpers.append(_PRINT_TO_USER_HELPER)
    text = (
        "Persistent Python scratchpad (set estimated_execution_time_seconds). Printed output over "
        "12,000 chars is cut to its first 6,000 and last 4,000 (only its start when lines are very long); "
        "`last_output` holds all of it until other output is cut. "
        "Globals: " + ", ".join(helpers) + "."
    )
    if classify:
        text += " Use classify() to label texts."
    return text + " Never print credentials."


MEMORIZE_TOOL = ToolDef(
    name="memorize",
    description=(
        "Save reusable rules (`always`/`never`/`when`), `lesson`, `profile` (who user is), or what user "
        "asks to remember. Scope `'project'` unless all-projects/universal/`profile`; a personal preference "
        "'for my later chats' is an `always` rule with scope `'global'` unless limited to this project. "
        "Only adds: to remove or replace a saved entry, call `forget` with its line."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "entries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "kind": {"type": "string", "enum": list(MEMORY_ENTRY_KINDS)},
                        "scope": {"type": "string", "enum": ["global", "project"]},
                        "topic": {"type": "string"},
                    },
                    "required": ["text", "kind", "scope"],
                },
            },
        },
        "required": ["entries"],
    },
    handler=handle_memorize,
)


FORGET_TOOL = ToolDef(
    name="forget",
    description=(
        "Remove saved rules, lessons and profile facts from long-term memory, or "
        "ask the host that keeps memory to remove them. Use this when the user "
        "asks you to forget something, or to stop applying a saved rule or "
        "preference.\n\n"
        "Copy each entry's line exactly as it appears under a 'Your Memory' "
        "heading of your instructions, one entry per line to remove, at most "
        f"{FORGET_MAX_ENTRIES} per call. Case, extra spaces, the '- ' that starts "
        "the line, a trailing <!-- ... --> note and the line's final . ! ? ; or : "
        "don't matter; any other change, such as a paraphrase or part of a line, "
        "matches nothing. Lines "
        "under an Operator Memory heading can't be removed.\n\n"
        "The result says which entries were removed, which removals were only "
        "asked of the host (it decides after this turn, and keeps an entry the "
        "user may not change), and which lines matched nothing. Tell the user "
        "only what it says: an asked-for removal is a request, not a removal, "
        "and never say an entry is gone when the result doesn't say it was "
        "removed. The user can also remove saved memory where the host's memory "
        "settings allow it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "entries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The saved line, copied exactly from your instructions",
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["global", "project", "any"],
                            "description": (
                                "'global' for a line under an Identity or Global heading, "
                                "'project' for one under a Project heading, 'any' to "
                                "search both."
                            ),
                        },
                    },
                    "required": ["text", "scope"],
                },
            },
        },
        "required": ["entries"],
    },
    handler=handle_forget,
)


CREATE_ARTIFACT_TOOL = ToolDef(
    name="create_artifact",
    description=(
        "Register artifact folder (`html-app` incl. slide decks and presentations; "
        "`fullstack-stateless-app` default; `fullstack-stateful-app` light STATE): a report the user has "
        "fully specified you build yourself (DIRECT REPORTS); else `generate_artifact(...)`. "
        "For `document` (.pptx only when the user asks for PowerPoint or .pptx), `dataset`, `image`, "
        "`mixed`, write the files yourself. "
        "Pass `display` (`html-app` only: `widget` = input/no Share; `inline` = shareable). "
        "To MODIFY an existing artifact, use `list_artifacts`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "description": {"type": "string"},
            "type": {
                "type": "string",
                "enum": [
                    "html-app",
                    "document",
                    "dataset",
                    "image",
                    "mixed",
                    "fullstack-stateless-app",
                    "fullstack-stateful-app",
                ],
            },
            "primary": {"type": "string", "description": "Entry file relative to folder."},
            "display": {"type": "string", "enum": ["inline", "widget"]},
        },
        "required": ["name", "description", "type"],
    },
    handler=handle_create_artifact,
)


UPDATE_ARTIFACT_METADATA_TOOL = ToolDef(
    name="update_artifact",
    description=(
        "Update artifact metadata: `name` (display name — slug and link stay; set this to rename), "
        "`primary` ('' clears), `port`, `datasources` (`[]` clears), "
        "`display` (`inline`/`widget`/`card`; `inline` to keep or share a widget)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string"},
            "name": {"type": "string", "description": "New display name (slug and link stay)."},
            "primary": {"type": "string"},
            "port": {"type": "integer"},
            "datasources": {"type": "array", "items": {"type": "string"}},
            "display": {"type": "string", "enum": ["inline", "widget", "card"]},
        },
        "required": ["slug"],
    },
    handler=handle_update_artifact_metadata,
)


LIST_ARTIFACTS_TOOL = ToolDef(
    name="list_artifacts",
    description="List workspace artifacts, newest first (incl. `display`/`state.json` for inline/widget; `match` for full record).",
    input_schema={
        "type": "object",
        "properties": {
            "fields": {"type": "array", "items": {"type": "string", "enum": list(ARTIFACT_LIST_FIELDS)}},
            "match": {"type": "array", "items": {"type": "string"}, "description": "Slugs, ids, or titles."},
        },
    },
    handler=handle_list_artifacts,
)


INSPECT_ARTIFACT_TOOL = ToolDef(
    name="inspect_artifact",
    description="Read user state/controls in an inline/widget html-app (`state.json`/`snapshot.json`).",
    input_schema={
        "type": "object",
        "properties": {"slug": {"type": "string"}},
        "required": ["slug"],
    },
    handler=handle_inspect_artifact,
)


LAUNCH_BACKEND_TOOL = ToolDef(
    name="launch_backend",
    description="Start/restart hand-built backend (`build-fullstack-backend`; not needed after `generate_artifact`).",
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string"},
            "path": {"type": "string"},
            "extra_args": {"type": "array", "items": {"type": "string"}},
            "health_path": {"type": "string"},
            "health_timeout": {"type": "number"},
        },
        "required": ["slug"],
    },
    handler=handle_launch_backend,
)


GENERATE_ARTIFACT_TOOL = ToolDef(
    name="generate_artifact",
    description=(
        "Build web artifact (`html-app`, `fullstack-stateless-app`, `fullstack-stateful-app`) end to end "
        "(a report the user has fully specified is built directly — DIRECT REPORTS): gathers data, writes/verifies "
        "code, launches fullstack apps (do NOT pre-fetch data or call `launch_backend`). "
        "Pass `user_language` (the language the user writes to you in), short `agent_understanding` (Do NOT add "
        "features), `user_preferences` (Never infer a preference), optional `known_data` (recalled source notes or "
        "observed rows; NAME THE SCRATCHPAD if fetched; Pass it on every call that needs it), `attachments` (optional). "
        "Pass `known_data` only for rows or values already fetched (never pre-fetch) or recalled source notes. Relay `warnings`/`checks_skipped`; follow non-`generated` `instruction` (The one exception is `browser_check_failed`: repair that page in place)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string"},
            "user_request": {"type": "string", "description": "Verbatim request."},
            "user_language": {"type": "string", "maxLength": 40, "description": "User's language (English name)."},
            "agent_understanding": {"type": "string", "description": "1-2 sentences of intent (only what they said; Do not add features; a site's look goes in `style_reference`)."},
            "known_data": {"type": "string", "description": "Optional: ONLY rows or values already fetched earlier (a few hundred rows at most; name the scratchpad; never pre-fetch; a new request does not inherit it) or recalled source notes."},
            "user_preferences": {"type": "string", "description": "Only preferences the user stated themselves. Never infer a preference from an artifact you built before."},
            "attachments": {"type": "array", "items": {"type": "string"}, "description": "Only files the user actually provided (never paths outside the workspace, `.anton/`, or images you generated)."},
            "style_reference": {"type": "string", "description": "Id from `capture_site_style` when the user wants a site's look. Pass it on every call of this build."},
            "style": {
                "type": "string",
                "description": (
                    "Catalog style slug the user picked on the style cards or named (\"make it Bauhaus\"). "
                    "Omit to let the build choose."
                ),
            },
        },
        "required": ["slug", "user_request", "user_language", "agent_understanding"],
    },
    handler=handle_generate_artifact,
    prompt=None,
)


STATIC_CREATE_ARTIFACT_TOOL = replace(
    CREATE_ARTIFACT_TOOL,
    description=cut_spans(
        CREATE_ARTIFACT_TOOL.description,
        ("; `fullstack-stateless-app`", "): a report", ""),
    ),
    input_schema={
        **CREATE_ARTIFACT_TOOL.input_schema,
        "properties": {
            **CREATE_ARTIFACT_TOOL.input_schema["properties"],
            "type": {
                "type": "string",
                "enum": [
                    t for t in CREATE_ARTIFACT_TOOL.input_schema["properties"]["type"]["enum"]
                    if not t.startswith("fullstack-")
                ],
            },
        },
    },
)

STATIC_GENERATE_ARTIFACT_TOOL = replace(
    GENERATE_ARTIFACT_TOOL,
    description=cut_spans(
        GENERATE_ARTIFACT_TOOL.description,
        (", `fullstack-stateless-app`, `fullstack-stateful-app`", ") end to end", ""),
        (", launches fullstack apps (do NOT pre-fetch data or call `launch_backend`)", ".", " (do NOT pre-fetch data)"),
    ),
    prompt=None,
)

STATIC_UPDATE_ARTIFACT_METADATA_TOOL = replace(
    UPDATE_ARTIFACT_METADATA_TOOL,
    description=cut_spans(
        UPDATE_ARTIFACT_METADATA_TOOL.description,
        ("`port`, ", "`datasources`", ""),
    ),
    input_schema={
        **UPDATE_ARTIFACT_METADATA_TOOL.input_schema,
        "properties": {
            name: spec for name, spec in UPDATE_ARTIFACT_METADATA_TOOL.input_schema["properties"].items()
            if name != "port"
        },
    },
)


def _without_direct_reports(tool: ToolDef) -> ToolDef:
    if tool.name == "create_artifact":
        return replace(tool, description=cut_spans(
            tool.description,
            (
                ": a report the user has fully specified you build yourself "
                "(DIRECT REPORTS); else",
                " `generate_artifact(",
                ": use",
            ),
        ))
    return replace(
        tool,
        description=cut_spans(
            tool.description,
            (
                " (a report the user has fully specified is built directly — DIRECT REPORTS)",
                ":",
                "",
            ),
        ),
        prompt=None,
    )


CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(CREATE_ARTIFACT_TOOL)
STATIC_CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(STATIC_CREATE_ARTIFACT_TOOL)
GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(GENERATE_ARTIFACT_TOOL)
STATIC_GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(STATIC_GENERATE_ARTIFACT_TOOL)

_single_call_instructions = (
    "NEW web artifact (page, dashboard, chart, map, globe, diagram): call `generate_artifact(name, user_request, user_language, agent_understanding)` "
    "immediately (omit `slug`; no `create_artifact` and no prior scratchpad data-fetching or geocoding). "
    "For an EDIT, pass the existing slug instead of name so the existing artifact is updated."
)


def _single_call(tool: ToolDef) -> ToolDef:
    return replace(
        tool,
        description=_single_call_instructions + " " + tool.description,
        input_schema={
            **tool.input_schema,
            "properties": {
                **tool.input_schema["properties"],
                "name": {"type": "string", "description": "New artifact name (omit if editing slug)."},
            },
            "required": [key for key in tool.input_schema["required"] if key != "slug"],
        },
        prompt=None,
    )


def _registration_only(tool: ToolDef) -> ToolDef:
    return replace(
        tool,
        description="Prefer `generate_artifact(name=...)` for new web pages; use this for manual files. " + tool.description,
    )


GENERATE_ARTIFACT_TOOL = _single_call(GENERATE_ARTIFACT_TOOL)
STATIC_GENERATE_ARTIFACT_TOOL = _single_call(STATIC_GENERATE_ARTIFACT_TOOL)
CREATE_ARTIFACT_TOOL = _registration_only(CREATE_ARTIFACT_TOOL)
STATIC_CREATE_ARTIFACT_TOOL = _registration_only(STATIC_CREATE_ARTIFACT_TOOL)

_NO_LAUNCH_AFTER_GENERATE = "\nDo NOT call `launch_backend`"


def published_apps_generate_tool(tool: ToolDef) -> ToolDef:
    """A fullstack `generate_artifact` variant where the user cannot open a backend the session
    starts (`ChatSessionConfig.app_backends_reachable` is False): `launch_backend` is not offered
    there, so no text names it, and the app reaches the user through its published preview."""
    prompt = tool.prompt
    if prompt and _NO_LAUNCH_AFTER_GENERATE in prompt:
        prompt = cut_spans(prompt, (_NO_LAUNCH_AFTER_GENERATE, None, ""))
    return replace(
        tool,
        description=cut_spans(
            tool.description,
            (
                ", launches fullstack apps (do NOT pre-fetch data or call `launch_backend`)",
                ".",
                ", checks that the backend answers `/api/health` (do NOT pre-fetch data); the user opens the app in the "
                "artifact card's preview once it is published after the turn",
            ),
        ),
        prompt=prompt,
    )


def without_display(tool: ToolDef) -> ToolDef:
    """`tool` with `display` (inline artifacts and widgets) left out (ENG-4684)."""
    if tool.name == "create_artifact":
        description = cut_spans(tool.description, ("Pass `display` ", "To MODIFY", ""))
    elif tool.name == "update_artifact":
        description = cut_spans(tool.description, (", `display` ", None, "."))
    elif tool.name == "list_artifacts":
        return replace(tool, description=cut_spans(
            tool.description, ("incl. `display`/`state.json` for inline/widget; ", "`match`", "")
        ))
    else:
        raise ValueError(f"{tool.name} has no `display` to leave out")
    return replace(tool, description=description, input_schema={
        **tool.input_schema,
        "properties": {k: v for k, v in tool.input_schema["properties"].items() if k != "display"},
    })


RECALL_TOOL = ToolDef(
    name="recall",
    description="Search past conversations (episodic memory only — never for workspace files/data).",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer"},
            "days_back": {"type": "integer"},
        },
        "required": ["query"],
    },
    handler=handle_recall,
)


READ_IMAGE_TOOL = ToolDef(
    name="read_image",
    description="Load disk image (PNG/JPG/GIF/WEBP/BMP) for vision.",
    input_schema={
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
    },
    handler=handle_read_image,
)


_IMAGES_PROMPT_HEAD = (
    "Generate/edit image (photos/illustrations/icons/logos; never fake with SVG; "
    "auto-registers or saves to `filename`; pass `absolute_path` in `attachments`)."
)
_IMAGES_PROMPT_PAD_HELPER = (
    " For multiple images use scratchpad `generate_image()` (shares this turn's image allowance; "
    "returns the saved file's path for later cells)."
)
_IMAGES_PROMPT_TAIL = " Generate only requested; relay failures."


GENERATE_IMAGE_TOOL = ToolDef(
    name="generate_image",
    description=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_PAD_HELPER + _IMAGES_PROMPT_TAIL,
    prompt=None,
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "reference_images": {"type": "array", "items": {"type": "string"}},
            "size": {"type": "string", "description": "1024x1024|1536x1024|1024x1536|auto."},
            "quality": {"type": "string", "enum": ["auto", "low", "medium", "high"]},
            "filename": {"type": "string"},
        },
        "required": ["prompt"],
    },
    handler=handle_generate_image,
)

GENERATE_IMAGE_TOOL_NO_PAD_HELPER = replace(
    GENERATE_IMAGE_TOOL, description=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_TAIL, prompt=None
)


READ_TEXT_FILE_TOOL = ToolDef(
    name="read_text_file",
    description=(
        f"Read UTF-8 text file (default {DEFAULT_LINE_COUNT} lines; `end_line=-1` = EOF; max {MAX_OUTPUT_CHARS:,} chars; batch parallel)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "description": "1-based (neg from end)."},
            "end_line": {"type": "integer", "description": "Inclusive (-1 = EOF)."},
            "line_numbers": {"type": "boolean"},
        },
        "required": ["path"],
    },
    handler=handle_read_text_file,
)


SELECT_PATH_TOOL = ToolDef(
    name="select_path",
    description=(
        "Resolve path via picker. Two modes: BROWSE (`prompt`+`kind`, opt `start_dir`) or PICK (`candidates`/glob "
        "`pattern`; 1 pattern match auto-resolves; 1 candidate -> `needs_confirmation`). On `picker_unavailable`: ask or ask user to attach."
    ),
    prompt=None,
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "kind": {"type": "string", "enum": ["file", "folder", "any"]},
            "start_dir": {"type": "string"},
            "candidates": {"type": "array", "items": {"type": "string"}},
            "pattern": {"type": "string"},
            "base_dir": {"type": "string"},
        },
        "required": ["prompt"],
    },
    handler=handle_select_path,
)


SELECT_PATH_TOOL_PICK_ONLY = replace(
    SELECT_PATH_TOOL,
    description=(
        "Disambiguate project paths via `candidates`/glob `pattern` (1 pattern match auto-resolves; "
        "1 candidate -> `needs_confirmation`; multiple -> `picker_unavailable`). No BROWSE mode: "
        "for files outside project, ask user to attach (never substitute a project path)."
    ),
    prompt=None,
    input_schema={
        **SELECT_PATH_TOOL.input_schema,
        "properties": {
            key: value
            for key, value in SELECT_PATH_TOOL.input_schema["properties"].items()
            if key != "start_dir"
        },
    },
)


ASK_USER_TOOL = ToolDef(
    name="ask_user",
    description=(
        "Ask one closed-option question (2–20 options) in the SAME turn. On cancelled/timeout/error, end turn (on error, ask in text)."
    ),
    prompt=None,
    input_schema={
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "options": {
                "type": "array",
                "minItems": 2,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string"},
                        "label": {"type": "string"},
                        "detail": {"type": "string"},
                    },
                    "required": ["value"],
                },
            },
            "select": {"type": "string", "enum": ["one", "many"]},
            "allow_custom": {"type": "boolean"},
        },
        "required": ["question", "options"],
    },
    handler=handle_ask_user,
)


ASK_USER_ACT_FIRST_DESCRIPTION = (
    "Conversation discipline governs whether to ask — act on a stated default first; when warranted, put your default first."
)
ASK_USER_ACT_FIRST_PROMPT = ""


def ask_user_tool(act_first: bool) -> ToolDef:
    if not act_first:
        return ASK_USER_TOOL
    return replace(
        ASK_USER_TOOL,
        description=ASK_USER_TOOL.description + " " + ASK_USER_ACT_FIRST_DESCRIPTION,
        prompt=None,
    )


APPROVE_HELD_WRITE_TOOL = ToolDef(
    name="approve_held_write",
    description="Request approval for HTTP 428 `held_for_approval` write (nothing was written; only user Approve sends it; call once per `pending_id`; never retry/bypass).",
    input_schema={
        "type": "object",
        "properties": {"pending_id": {"type": "string"}},
        "required": ["pending_id"],
    },
    handler=handle_approve_held_write,
)
