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
    # async (session, tc_input) -> str | list[dict]. May instead be an async
    # generator yielding ToolProgress markers followed by one final
    # str | list[dict] — see anton/core/tools/progress.py and
    # ToolRegistry.dispatch_tool_stream (anton/core/tools/registry.py).
    handler: Callable
    prompt: Optional[str] = (
        None  # Optional prompt relevant to the tool to be injected into the system prompt.
    )
    # If set, the tool is deferred: not registered up front, but
    # unlocked when the model recalls the skill with this label. Lets hosts
    # tag their own tools as on-demand without a separate config map.
    unlock_skill: Optional[str] = None


SCRATCHPAD_TOOL = ToolDef(
    name="scratchpad",
    description=(
        "Run Python in a persistent scratchpad (variables/imports persist; reuse one name "
        "per task). Actions: `exec`, `view`, `dump`, `install`, `reset`, `remove`. Use "
        "`print()`; output over 12,000 characters is cut to its first 6,000 and last 4,000 "
        "(only its start when lines are very long), and `last_output` holds the whole text until "
        "other output is cut: search it or print a slice before you rely on cut output. "
        "Use `read_text_file` for text files. Cells are kept "
        "alive automatically (sleeps/blocking calls safe); pass "
        "`estimated_execution_time_seconds` (budget ~= 2x), `one_line_description`, and "
        "`packages` for extra PyPI libs (persists across resets). After a kill (if session "
        "persistence is on), it restarts and restores everything else automatically — you "
        "do not need to reset. Call `progress(msg)` for status. Never print credentials or "
        "token responses.\n"
        "Globals (no import): get_llm(), agentic_loop(), "
        "classify(texts, categories) / classify_yes_no(texts, question) (use instead of "
        "get_llm() to label texts; re-check only borderline p<0.9), "
        "web_search(query), sample(var), progress(msg)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(SCRATCHPAD_ACTIONS),
                "description": "`exec` runs `code`; also `view`|`dump`|`install`|`reset`|`remove`.",
            },
            "name": {"type": "string", "description": "Scratchpad name."},
            "code": {
                "type": "string",
                "description": "Python code (`exec`). Use `print()` for output.",
            },
            "packages": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PyPI packages (`exec`/`install`).",
            },
            "one_line_description": {
                "type": "string",
                "description": "Short summary (required for `exec`).",
            },
            "estimated_execution_time_seconds": {
                "type": "integer",
                "description": "Estimated runtime in seconds (~2x budget).",
            },
            "confirm_new_scratchpad": {
                "type": "boolean",
                "description": "True only to create a second isolated pad.",
            },
        },
        "required": ["action", "name"],
    },
    handler=handle_scratchpad,
)

def _without_web_search_description(text: str) -> str:
    """``text`` (the scratchpad description) with web_search() left out."""
    return cut_spans(
        text,
        ("web_search(query), ", "sample(var)", ""),
    )


# Without web_search() (zero data retention) the pad's helper only raises, so
# the description doesn't offer it. Internet research stays on here.
NO_WEB_SEARCH_SCRATCHPAD_TOOL = replace(
    SCRATCHPAD_TOOL, description=_without_web_search_description(SCRATCHPAD_TOOL.description)
)

# With internet research off the pad's web_search() only raises as well. This
# is its own variant, so wording added for "no internet" never reaches a
# zero-data-retention session, which still has internet access.
NO_INTERNET_SCRATCHPAD_TOOL = replace(
    SCRATCHPAD_TOOL, description=_without_web_search_description(SCRATCHPAD_TOOL.description)
)



_PRINT_TO_USER_HELPER = "print_to_user(text, format) (shows long output to the user)"


def _without_classify(tool: ToolDef) -> ToolDef:
    """``tool`` with classify() and classify_yes_no() left out of its description."""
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
            tool.description, ("progress(msg).", "", f"progress(msg), {_PRINT_TO_USER_HELPER}."),
        ))
    if not internet_research:
        return NO_INTERNET_SCRATCHPAD_TOOL if classify else NO_INTERNET_NO_CLASSIFY_SCRATCHPAD_TOOL
    if not web_search:
        return NO_WEB_SEARCH_SCRATCHPAD_TOOL if classify else NO_WEB_SEARCH_NO_CLASSIFY_SCRATCHPAD_TOOL
    return SCRATCHPAD_TOOL if classify else NO_CLASSIFY_SCRATCHPAD_TOOL


# The lean prompt (`lean_prompt` setting): every tool and schema stays, with these
# top-level descriptions in place of the long ones.
LEAN_TOOL_DESCRIPTIONS = {
    "recall_skill": "Load a skill from Procedural memory and follow it.",
    "read_image": "View an image file (PNG/JPG/GIF/WEBP/BMP) by path.",
    "read_text_file": "Read a text file (default 1000 lines; end_line=-1 = EOF; one call/file).",
    # select_path has two registered variants (see `lean_tool_description`); this is the pick-only one.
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


def lean_tool_description(tool: dict, tools: dict[str, dict]) -> str | None:
    """The lean description for `tool`, a dumped tool among the session's `tools` by name; None keeps
    its full text. The artifact tools' texts follow the variant registered, as their full texts do."""
    name, props = tool["name"], tool["input_schema"].get("properties", {})
    fullstack, editor = "launch_backend" in tools, "edit_artifact" in tools
    single = "name" in tools.get("generate_artifact", {}).get("input_schema", {}).get("properties", {})
    if name == "generate_artifact":
        kinds = "dashboard, report page or fullstack app" if fullstack else "dashboard or report page"
        if single:
            text = (f"Build a NEW web artifact ({kinds}) end to end: pass name, user_request (the user's "
                    "words verbatim), user_language and agent_understanding, and omit slug.")
        else:
            text = (f"Build a web artifact ({kinds}) registered with create_artifact end to end: pass its "
                    "slug, user_request (the user's words verbatim), user_language and agent_understanding.")
        text += (" It gathers the data itself, asks the user what is still unclear, writes and verifies the code"
                 + (", and launches fullstack backends" if fullstack else "") + ". Do not fetch its data first"
                 + (" or call create_artifact" if single else "") + ". Follow the instruction in its result.")
        if editor:
            text += (" Pass an existing slug only to rebuild (a whole-page redesign); for page edits use "
                     "edit_artifact." if single
                     else " For page edits to an existing artifact use edit_artifact; a whole-page redesign "
                     "rebuilds here.")
        return text
    if name == "create_artifact":
        direct = "fully specified" in tool["description"]
        dashboard = ["build-html-dashboard"] if "build-html-dashboard" in tool["description"] else []
        skills = " or ".join(dashboard + (["build-fullstack-backend"] if fullstack else []))
        return ("Register an artifact folder before writing its files by hand: a document, dataset, image or "
                "mixed output" + (", or a report the user fully specified" if direct else "") + "."
                + (" For a new web page or app call generate_artifact directly instead." if single
                   else " For a web page or app, register it here, then build it with generate_artifact.")
                + (f" Before hand-editing generator-made code, recall {skills}." if skills else ""))
    if name == "update_artifact":
        if "port" in props:
            return ("Change an artifact's metadata: its name (to rename it), primary file, backend port, or the "
                    "datasources its backend reads (required for a fullstack app whose backend uses DS_ variables).")
        return "Change an artifact's metadata: its name (to rename it), primary file, or the datasources it reads."
    if name == "select_path" and "Two modes, chosen by what you pass" in tool["description"]:
        return ("Show the user a file picker and get back an absolute path. Call with just `prompt` and "
                "`kind` (BROWSE) when the location is unknown or vague, instead of asking the user to type a "
                "path. To pick among matches you already found inside the project, pass `candidates` or a glob "
                "`pattern` (optionally under `base_dir`): one pattern match resolves at once, and a single "
                "guessed candidate needs the user's confirmation.")
    # These two have a console variant here with an interactive mode the short text does not describe.
    if name == "connect_new_datasource" and "(b) Interactive" in tool["description"]:
        return None
    if name == "publish_or_preview" and "prompts the user to preview/publish/skip" in tool["description"]:
        return None
    return LEAN_TOOL_DESCRIPTIONS.get(name)


def lean_scratchpad_description(*, internet_research: bool = True, classify: bool = True,
                                web_search: bool = True, print_to_user: bool = False) -> str:
    """The scratchpad's short description for the lean prompt; it offers only the helpers the session has."""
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
        "Save reusable rules, facts, or profile info to memory, and anything the user "
        "asks you to remember. Kinds: `always`/`never`/`when` (rules), `lesson` (fact), "
        "`profile` (who the user is). An instruction on how to answer or work is a rule, "
        "not a profile entry. Scope: a rule in a project is 'project', even when it says "
        "'always' ('Always show amounts in EUR' is 'project'). Choose 'global' only when "
        "the user says it applies to all their projects, asks for a personal preference "
        "'for my later chats' (kind='always', scope='global' unless limited to this project), "
        "or for universal knowledge or `profile` (always global). Unless the user asks "
        "you to remember them, never store one-off "
        "answers, specific numbers, or stale results.\n"
        "memorize only adds. To remove or replace a saved entry, call forget "
        "with its line; a new rule that contradicts an old one leaves both saved."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "entries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Memory text."},
                        "kind": {
                            "type": "string",
                            "enum": list(MEMORY_ENTRY_KINDS),
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["global", "project"],
                            "description": (
                                "'project' by default. Use 'global' for profile, universal knowledge, "
                                "and rules for all projects. A personal preference 'for my later chats' "
                                "is kind='always', scope='global' unless limited to this project."
                            ),
                        },
                        "topic": {
                            "type": "string",
                            "description": "Topic slug for lessons.",
                        },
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
        "Register a folder for a user-facing artifact (HTML page, document, dataset, "
        "image, fullstack app, etc.) and write `metadata.json` + `README.md`.\n"
        "Web artifacts (html-app, fullstack-stateless-app, fullstack-stateful-app): a "
        "report the user has fully specified you build yourself (DIRECT REPORTS in the "
        "ARTIFACTS section); anything else goes to `generate_artifact(...)`. For "
        "`document`, `dataset`, `image`, `mixed`, write the files yourself. If building "
        "a generator-made artifact BY HAND, call `recall_skill(\"build-html-dashboard\")` "
        "for an html-app or `recall_skill(\"build-fullstack-backend\")` first.\n"
        "Types: `html-app` (self-contained HTML; slide decks and presentations are web "
        "presentations unless a file is asked), `document` (report; .pptx only when the "
        "user asks for PowerPoint or .pptx; user-named project files go in the project "
        "folder), `dataset` (CSV/JSON/parquet), `image`, `mixed`, "
        "`fullstack-stateless-app` (default fullstack, external data), "
        "`fullstack-stateful-app` (light app-owned STATE store).\n"
        "Pass `display` (html-app only) for live chat: `widget` (user input; no Share, "
        "not in Artifacts list) or `inline` (shareable); recall `inline-pages` + "
        "`build-html-dashboard` and write yourself. "
        "To MODIFY an existing artifact, find it via `list_artifacts`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Artifact name."},
            "description": {"type": "string", "description": "Short description."},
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
            "primary": {
                "type": "string",
                "description": "Entry-point file path relative to folder (e.g. `index.html`, `static/index.html`, `report.pdf`).",
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget"],
                "description": "Live chat display (`widget` = input, no Share; `inline` = shareable). Omit for card.",
            },
        },
        "required": ["name", "description", "type"],
    },
    handler=handle_create_artifact,
)


UPDATE_ARTIFACT_METADATA_TOOL = ToolDef(
    name="update_artifact",
    description=(
        "Update artifact metadata (pass only changed fields): `name` (display name in the Artifacts "
        "list and on shared links; the slug and link stay; to rename an artifact set this, editing "
        "the page `<title>` does not rename it), `primary` ('' clears), "
        "`port` (fullstack TCP port), `datasources` (full list of `DS_*` vault slugs; "
        "`[]` clears), `display` (`inline`/`widget`/`card`; to keep or share a widget, set `inline`)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Artifact slug."},
            "name": {"type": "string", "description": "New display name (slug and link stay)."},
            "primary": {"type": "string", "description": "Entry-point path ('' clears)."},
            "port": {"type": "integer", "description": "Backend port."},
            "datasources": {
                "type": "array",
                "description": "Vault slugs read by backend (`[]` clears).",
                "items": {"type": "string"},
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget", "card"],
                "description": "Chat display mode.",
            },
        },
        "required": ["slug"],
    },
    handler=handle_update_artifact_metadata,
)


LIST_ARTIFACTS_TOOL = ToolDef(
    name="list_artifacts",
    description=(
        "List workspace artifacts, newest first. Without `match`: summary (name, type, "
        "updatedAt, description, primary, plus display and saved `state.json` for "
        "inline/widget artifacts); with `match`: full record including id and files."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(ARTIFACT_LIST_FIELDS)},
                "description": "Fields to return.",
            },
            "match": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Slugs, ids or titles to filter (titles ignore case; a title names every artifact it "
                    "could mean, so pick among them)."
                ),
            },
        },
    },
    handler=handle_list_artifacts,
)


# Cowork only (ENG-4684): the pages it reads exist only where the chat shows
# inline artifacts, so the session registers it only with `inline_visuals` on.
INSPECT_ARTIFACT_TOOL = ToolDef(
    name="inspect_artifact",
    description=(
        "Read user state/controls in an inline/widget html-app (`state.json` + "
        "`snapshot.json`). Call before answering what the user picked/edited."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Artifact slug."},
        },
        "required": ["slug"],
    },
    handler=handle_inspect_artifact,
)


LAUNCH_BACKEND_TOOL = ToolDef(
    name="launch_backend",
    description=(
        "Start/restart a hand-built or edited backend (`--port`, `/api/*`, `SECRETS`; "
        "follow `recall_skill(\"build-fullstack-backend\")`). Not needed after "
        "`generate_artifact`. Installs `requirements.txt`, inherits `DS_*`, logs to "
        "`backend.log`, returns `external_url`/pid."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Artifact slug."},
            "path": {"type": "string", "description": "Script path (default 'backend.py')."},
            "extra_args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Extra CLI args.",
            },
            "health_path": {"type": "string", "description": "Health URL path (default '/')."},
            "health_timeout": {"type": "number", "description": "Timeout seconds (default 10)."},
        },
        "required": ["slug"],
    },
    handler=handle_launch_backend,
)


GENERATE_ARTIFACT_TOOL = ToolDef(
    name="generate_artifact",
    description=(
        "Build a web artifact end to end: fullstack apps, and dashboards or reports "
        "whose requirements still need agreeing (a report the user has fully specified "
        "is built directly — see DIRECT REPORTS). Reads `type` (`html-app`, "
        "`fullstack-stateless-app`, or `fullstack-stateful-app`) from metadata.\n"
        "Runs discovery, brief/questions, PRD, spec, code, static/browser checks, and "
        "for fullstack apps launches and health-checks `/api/health` (do NOT call "
        "`launch_backend` afterwards). Use instead of hand-writing files.\n"
        "Inputs: `user_language` = the language the user writes to you in; in "
        "`agent_understanding`, Do NOT add features; in `user_preferences`, Never infer a "
        "preference; in `known_data`, paste observed rows or values (a few hundred rows at "
        "most — a description alone does not count), NAME THE SCRATCHPAD if fetched, and "
        "Pass it on every call that needs it; `attachments` (optional) = user/image files.\n"
        "Statuses: `generated` (report `files_written`, relay `warnings`/`checks_skipped`, "
        "omit `internal_files`), `needs_confirmation` (show `brief_summary`; on agreement "
        "call again with SAME `user_request` and `user_language`), `cancelled`, "
        "`browser_check_failed`, `stopped_over_budget`. Follow every non-`generated` "
        "`instruction`; never fall back to hand-building. The one exception is "
        "`browser_check_failed`: repair that page in place, never rebuild it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "description": "Existing artifact slug.",
            },
            "user_request": {
                "type": "string",
                "description": "User's request verbatim (same resumes; different restarts).",
            },
            "user_language": {
                "type": "string",
                "maxLength": 40,
                "description": (
                    "English name of the language the user writes in (e.g. 'Russian'), "
                    "judged from user messages only (not data/attachments/system text)."
                ),
            },
            "agent_understanding": {
                "type": "string",
                "description": (
                    "1-2 sentences covering only what they said or implied. Do not add "
                    "features/styling (put brief corrections here with `user_request` unchanged; "
                    "a site's look the user pointed at goes in `style_reference`)."
                ),
            },
            "known_data": {
                "type": "string",
                "description": (
                    "Paste observed rows or values (a few hundred rows at most; a "
                    "description alone does not count) or recalled source access details; "
                    "name the scratchpad/cell if fetched. Every value comes from the user or "
                    "a tool's output: compute a derived figure (total, difference, share) in a "
                    "scratchpad cell, never in your head. A new request does not reuse "
                    "it: pass it again."
                ),
            },
            "user_preferences": {
                "type": "string",
                "description": (
                    "Preferences the user stated themselves. Never infer a preference "
                    "from an artifact you built before."
                ),
            },
            "attachments": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Only files the user actually provided (`.cowork/files/...`, "
                    "`.anton/uploads/...`) or `generate_image` outputs; paths outside "
                    "the workspace or under `.anton/` other than uploads/artifacts refused."
                ),
            },
            "style_reference": {
                "type": "string",
                "description": (
                    "Id from `capture_site_style` when the user wants the look of a site: its "
                    "fonts, logo and CSS go to the builder. Pass it on every call of this build."
                ),
            },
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
    prompt=(
        "ARTIFACT GENERATION:\n"
        "Use `generate_artifact` for fullstack apps and web artifacts whose requirements "
        "still need agreeing instead of writing them in scratchpad; a report the user has "
        "fully specified is built directly (DIRECT REPORTS).\n"
        "1. `create_artifact` (html-app, fullstack-stateless-app, or fullstack-stateful-app).\n"
        "2. `generate_artifact(slug, user_request, user_language, agent_understanding, ...)`; "
        "reply in `user_language`, no pre-interview.\n"
        "3. Follow `instruction` (`needs_confirmation`: show `brief_summary`, then call "
        "again with SAME `user_request` and `user_language`; corrections in `agent_understanding`).\n"
        "Do NOT call `launch_backend` after `generate_artifact`."
    ),
)


# `create_artifact`, `generate_artifact` and `update_artifact` where nothing
# starts an app backend (`live_app_slots.fullstack_offered` is False): html-app
# is the one web type, and no text offers a fullstack app or `launch_backend`.
STATIC_CREATE_ARTIFACT_TOOL = replace(
    CREATE_ARTIFACT_TOOL,
    description=cut_spans(
        CREATE_ARTIFACT_TOOL.description,
        (" image, fullstack app,", " etc.)", " image,"),
        (" (html-app, fullstack-stateless-app,", ": a report the user", " (html-app)"),
        (" for an html-app or `recall_skill(\"build-fullstack-backend\")`", " first", ""),
        (
            ", `fullstack-stateless-app`",
            "\nPass `display`",
            ". No fullstack type here: interactive apps/demos use `html-app`.",
        ),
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
            "primary": {
                "type": "string",
                "description": "Entry-point file path relative to folder (e.g. `index.html`, `report.pdf`).",
            },
        },
    },
)

STATIC_GENERATE_ARTIFACT_TOOL = replace(
    GENERATE_ARTIFACT_TOOL,
    description=cut_spans(
        GENERATE_ARTIFACT_TOOL.description,
        (" fullstack apps, and dashboards", " or reports whose", " dashboards"),
        (", `fullstack-stateless-app`, or", ")", ""),
        (", and for fullstack apps launches and health-checks `/api/health` (do NOT call `launch_backend` afterwards)", ".", ""),
    ),
    prompt=cut_spans(
        GENERATE_ARTIFACT_TOOL.prompt,
        (" fullstack apps and web artifacts", " whose requirements", " web artifacts"),
        (", fullstack-stateless-app, or fullstack-stateful-app)", ".", ")"),
        ("\nDo NOT call `launch_backend`", None, ""),
    ),
)

STATIC_UPDATE_ARTIFACT_METADATA_TOOL = replace(
    UPDATE_ARTIFACT_METADATA_TOOL,
    description=cut_spans(
        UPDATE_ARTIFACT_METADATA_TOOL.description,
        ("`port` (fullstack TCP port), ", "`datasources`", ""),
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
    """`tool` with the DIRECT REPORTS routing dropped from its texts."""
    if tool.name == "create_artifact":
        return replace(tool, description=cut_spans(
            tool.description,
            (
                ": a report the user has fully specified you build yourself "
                "(DIRECT REPORTS in the ARTIFACTS section); anything else goes to",
                " `generate_artifact(",
                ": it goes to",
            ),
        ))
    return replace(
        tool,
        description=cut_spans(
            tool.description,
            (
                " whose requirements still need agreeing (a report the user has fully "
                "specified is built directly — see DIRECT REPORTS)",
                ".",
                "",
            ),
        ),
        prompt=cut_spans(
            tool.prompt,
            ("; a report the user has fully specified is built directly (DIRECT REPORTS)", ".\n", ""),
        ),
    )


CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(CREATE_ARTIFACT_TOOL)
STATIC_CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(STATIC_CREATE_ARTIFACT_TOOL)
GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(GENERATE_ARTIFACT_TOOL)
STATIC_GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS = _without_direct_reports(STATIC_GENERATE_ARTIFACT_TOOL)

_single_call_instructions = (
    "For a NEW web artifact, call generate_artifact(name, user_request, user_language, "
    "agent_understanding) (verbatim `user_request`, omit `slug`) — registers, "
    "discovers, builds, and verifies in one call (no `create_artifact`/pre-fetching). "
    "For an EDIT, pass the existing slug instead of name so the existing artifact is updated."
)


# No top-level anyOf: providers reject it in tool schemas. The handler requires slug or name.
def _single_call(tool: ToolDef) -> ToolDef:
    return replace(
        tool,
        description=_single_call_instructions + "\n\n" + tool.description,
        input_schema={
            **tool.input_schema,
            "properties": {**tool.input_schema["properties"],
                           "name": {"type": "string", "description": "Name of a NEW artifact; omit when editing an existing slug."}},
            "required": [key for key in tool.input_schema["required"] if key != "slug"],
        },
        prompt="ARTIFACT GENERATION:\n" + _single_call_instructions +
               "\n`user_language` is the user's language; talk to the user in that language. "
               "On `needs_confirmation`, show `brief_summary`, then call again with SAME "
               "`user_request` and `user_language`. Follow `instruction`.",
    )


def _registration_only(tool: ToolDef) -> ToolDef:
    return replace(tool, description="Prefer `generate_artifact(name=...)` directly for new web pages; "
                                     "use this only when writing files manually.\n\n" + tool.description)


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
                " launches and health-checks `/api/health` (do NOT call `launch_backend` afterwards)",
                ".",
                " checks that the backend answers `/api/health`; the user opens the app in the "
                "artifact card's preview once it is published after the turn",
            ),
        ),
        prompt=prompt,
    )


def without_display(tool: ToolDef) -> ToolDef:
    """`tool` with `display` (inline artifacts and widgets) left out (ENG-4684).

    For a chat that does not draw pages inside a reply (the CLI, or a host
    that did not declare `inline_visuals`), where `renders_chart_blocks` is False. Applies
    to any variant of create_artifact, update_artifact and list_artifacts.
    """
    if tool.name == "create_artifact":
        description = cut_spans(tool.description, ("Pass `display` (html-app only)", "To MODIFY", ""))
    elif tool.name == "update_artifact":
        description = cut_spans(tool.description, (", `display` ", None, "."))
    elif tool.name == "list_artifacts":
        return replace(tool, description=cut_spans(
            tool.description, (", plus display and saved `state.json`", "); ", "")
        ))
    else:
        raise ValueError(f"{tool.name} has no `display` to leave out")
    return replace(tool, description=description, input_schema={
        **tool.input_schema,
        "properties": {k: v for k, v in tool.input_schema["properties"].items() if k != "display"},
    })


def without_inline_pages_skill(tool: ToolDef) -> ToolDef:
    """A create_artifact variant for a session with no `inline-pages` skill to recall."""
    return replace(tool, description=cut_spans(
        tool.description, ("`inline-pages` + ", "`build-html-dashboard`", "")
    ))


def without_dashboard_skill(tool: ToolDef) -> ToolDef:
    """A create_artifact variant for a session with no `build-html-dashboard` skill to recall.

    Applied last: it fits any variant, with or without `display`, fullstack types and `inline-pages`."""
    text = tool.description
    by_hand = " If building a generator-made artifact BY HAND, call `recall_skill("
    if "`recall_skill(\"build-fullstack-backend\")`" in text:
        text = cut_spans(text, (by_hand, "`recall_skill(\"build-fullstack-backend\")`",
                                " If building a generator-made fullstack app BY HAND, call "))
    else:
        text = cut_spans(text, (by_hand, "\n", ""))
    if "`inline-pages` + `build-html-dashboard`" in text:
        text = cut_spans(text, (" + `build-html-dashboard`", " and write", ""))
    elif "recall `build-html-dashboard` and " in text:
        text = cut_spans(text, ("recall `build-html-dashboard` and ", "write", ""))
    return replace(tool, description=text)


RECALL_TOOL = ToolDef(
    name="recall",
    description=(
        "Search past conversations (episodic memory). Use ONLY when the user explicitly "
        "references a past conversation — NOT for workspace files/code/data."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {"type": "integer", "description": "Max episodes (default 20)."},
            "days_back": {"type": "integer", "description": "Limit to last N days."},
        },
        "required": ["query"],
    },
    handler=handle_recall,
)


READ_IMAGE_TOOL = ToolDef(
    name="read_image",
    description=(
        "Load a disk image (PNG/JPG/GIF/WEBP/BMP) as vision input in the next turn. Do "
        "not repeat for the same path in one turn."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Image path."},
        },
        "required": ["file_path"],
    },
    handler=handle_read_image,
)


_IMAGES_PROMPT_HEAD = (
    "IMAGES:\n"
    "- Use `generate_image` for photos, illustrations, banners, icons, logos (never fake "
    "with code/SVG/CSS; charts/data diagrams still use code). Edit via `reference_images`.\n"
    "- Standalone images auto-register (no `create_artifact`). For artifact images pass "
    "`filename` in the artifact folder; pass `absolute_path` in `attachments` for "
    "`generate_artifact`; embed as `data:` URI in hand-written HTML.\n"
)
# The scratchpad's generate_image(), offered only where it can work (see
# GENERATE_IMAGE_TOOL_NO_PAD_HELPER).
_IMAGES_PROMPT_PAD_HELPER = (
    "- For multiple images (e.g. deck), call global `generate_image(prompt, size=None, "
    "quality=None, reference_images=None, path=None)` in the scratchpad instead. It uses the "
    "user's configured image model, shares this turn's image allowance, and returns the saved "
    "file's path for later cells (e.g. video title cards, backgrounds, stickers, thumbnails).\n"
)
_IMAGES_PROMPT_TAIL = (
    "- Images cost money: generate only what was requested."
)


GENERATE_IMAGE_TOOL = ToolDef(
    name="generate_image",
    description=(
        "Generate or edit one image (`reference_images` to edit). Write a detailed prompt. "
        "Saves as `image` artifact or at `filename`; returns JSON metadata (no pixels). "
        "Relay failures to the user."
    ),
    prompt=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_PAD_HELPER + _IMAGES_PROMPT_TAIL,
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Visual description (or edit changes to make/keep).",
            },
            "reference_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PNG/JPEG/WebP paths to edit/reference.",
            },
            "size": {
                "type": "string",
                "description": "1024x1024, 1536x1024, 1024x1536, or auto.",
            },
            "quality": {
                "type": "string",
                "enum": ["auto", "low", "medium", "high"],
                "description": "Quality (default auto).",
            },
            "filename": {
                "type": "string",
                "description": "Output filename or project-relative path (.png/.jpg/.webp).",
            },
        },
        "required": ["prompt"],
    },
    handler=handle_generate_image,
)

# Where the scratchpad's model provider has no images API (an Anthropic coding
# model), its generate_image() only raises, so the prompt does not offer it.
GENERATE_IMAGE_TOOL_NO_PAD_HELPER = replace(
    GENERATE_IMAGE_TOOL, prompt=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_TAIL
)


READ_TEXT_FILE_TOOL = ToolDef(
    name="read_text_file",
    description=(
        f"Read UTF-8 text file (no dotfiles/binaries/outside paths). Default first "
        f"{DEFAULT_LINE_COUNT} lines (`end_line=-1` = EOF; max {MAX_OUTPUT_CHARS:,} chars). "
        "Batch independent files in parallel."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute or project-relative path."},
            "start_line": {
                "type": "integer",
                "description": "1-based start (negative from end; default 1).",
            },
            "end_line": {
                "type": "integer",
                "description": f"Inclusive end (-1 = EOF; default +{DEFAULT_LINE_COUNT - 1}).",
            },
            "line_numbers": {
                "type": "boolean",
                "description": "Prefix line numbers (default false).",
            },
        },
        "required": ["path"],
    },
    handler=handle_read_text_file,
)


SELECT_PATH_TOOL = ToolDef(
    name="select_path",
    description=(
        "Let the user choose a file/folder and return its absolute path. Two modes, "
        "chosen by what you pass: BROWSE (`prompt` + `kind`, optional `start_dir`) for "
        "unknown locations; PICK (`candidates` or glob `pattern` + optional `base_dir`, "
        "one pattern match auto-resolves; single explicit candidate needs confirmation). "
        "Statuses: `resolved` (use directly), `cancelled`, `no_matches`, `invalid`, "
        "`needs_confirmation`, `picker_unavailable` (in PICK ask which; in BROWSE ask user to attach)."
    ),
    # Injected into the system prompt: bias the model toward the picker over a
    # type-the-path request, which is the whole point of the tool.
    prompt=(
        "For unresolved file/folder paths, call `select_path` (Browse mode if unknown) "
        "instead of guessing or asking the user to type a path."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Short pick prompt."},
            "kind": {
                "type": "string",
                "enum": ["file", "folder", "any"],
                "description": "Target kind (default 'any').",
            },
            "start_dir": {
                "type": "string",
                "description": "BROWSE start dir (default project root).",
            },
            "candidates": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PICK candidate paths in project.",
            },
            "pattern": {
                "type": "string",
                "description": "PICK glob pattern when `candidates` omitted.",
            },
            "base_dir": {
                "type": "string",
                "description": "PICK base dir for `pattern`.",
            },
        },
        "required": ["prompt"],
    },
    handler=handle_select_path,
)


# Variant registered when no elicitor on this host supports `kind="path"`
# (cowork-server injects none, so this is every cowork session today).
SELECT_PATH_TOOL_PICK_ONLY = replace(
    SELECT_PATH_TOOL,
    description=(
        "Disambiguate project paths via `candidates` or glob `pattern` (one `pattern` "
        "match auto-resolves; single candidate returns `needs_confirmation`; multiple "
        "return `picker_unavailable`). No file browser here, so there is no BROWSE mode: "
        "for files outside the project, ask the user to attach them (never substitute a "
        "project path). Statuses: `resolved`, `no_matches`, `invalid`, `cancelled`, "
        "`needs_confirmation`, `picker_unavailable`."
    ),
    prompt=(
        "For unresolved project paths, search first and use `select_path` to disambiguate. "
        "No file browser here: if outside the project, ask the user to attach it (never "
        "ask to type a path or substitute a project path)."
    ),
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
        "Ask one question with 2-20 options (`select='many'` for multi-select) and get "
        "the answer in the same turn. Returns `answered` (`values`/`text`), `cancelled`, "
        "`timeout`, or `error`. On cancelled/timeout, do not re-ask or assume: end your "
        "turn and note it is open. On error, ask in text and end your turn."
    ),
    prompt=(
        "HOW to ask: use `ask_user` for short closed option sets so the answer returns in "
        "the SAME turn; ask open-ended questions in text and stop. One question at a time. "
        "On cancelled/timeout/error, do not re-ask or assume — end your turn."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Short question."},
            "options": {
                "type": "array",
                "minItems": 2,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string", "description": "Returned value."},
                        "label": {"type": "string", "description": "Shown label (default `value`)."},
                        "detail": {"type": "string", "description": "Optional detail."},
                    },
                    "required": ["value"],
                },
                "description": "2-20 choices.",
            },
            "select": {
                "type": "string",
                "enum": ["one", "many"],
                "description": "'one' (default) or 'many'.",
            },
            "allow_custom": {
                "type": "boolean",
                "description": "Allow free-form answer (default true).",
            },
        },
        "required": ["question", "options"],
    },
    handler=handle_ask_user,
)


# Under act_first, "use this whenever the answers form a short closed set" reads as
# a licence to ask, so the card defers WHETHER to ask to the conversation discipline
# and carries the agent's default. Ask-first sessions keep the card as it was.
ASK_USER_ACT_FIRST_DESCRIPTION = (
    "Conversation discipline governs whether to ask — short options alone don't warrant a card."
)
ASK_USER_ACT_FIRST_PROMPT = (
    "WHETHER to ask comes before HOW: act on a stated default rather than showing a "
    "blocking card. When asking is warranted (deleting/spending/sending/account actions), "
    "put your labelled default first and state what it will do."
)


def ask_user_tool(act_first: bool) -> ToolDef:
    """`ASK_USER_TOOL` as a session with this "Act first, ask later" setting gets it."""
    if not act_first:
        return ASK_USER_TOOL
    return replace(
        ASK_USER_TOOL,
        description=ASK_USER_TOOL.description + "\n\n" + ASK_USER_ACT_FIRST_DESCRIPTION,
        prompt=ASK_USER_ACT_FIRST_PROMPT + "\n\n" + ASK_USER_TOOL.prompt,
    )


APPROVE_HELD_WRITE_TOOL = ToolDef(
    name="approve_held_write",
    description=(
        "Request user approval for an HTTP 428 `held_for_approval` write (get `pending_id` "
        "from body/`Write-Relay-Pending-Id`/status — nothing was written; only user Approve "
        "sends the request). Call once per `pending_id`; never retry, alter, or bypass the hold."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pending_id": {
                "type": "string",
                "description": "32-char hex `pending_id` from 428 reply.",
            },
        },
        "required": ["pending_id"],
    },
    handler=handle_approve_held_write,
)
