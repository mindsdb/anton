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
        "Run Python code in a persistent scratchpad for computation, parsing, math, "
        "file transforms, and analysis (variables/imports persist across cells; reuse one "
        "name per task). Actions: `exec`, `view`, `dump`, `install`, `reset`, `remove`. "
        "Use `print()` for output (10,000-char cap; read text files with `read_text_file`).\n\n"
        "Lifecycle: cells are kept alive automatically while working (deliberate sleeps and "
        "blocking calls are safe in one cell). Always pass `estimated_execution_time_seconds` "
        "(total budget ~= 2x estimate) and `one_line_description`. Call `progress(msg)` "
        "for user status. If session persistence is enabled, after a kill the scratchpad "
        "restarts and restores everything else automatically — you do not need to reset "
        "(use `reset` only to clear state deliberately). Background processes stop when "
        "the scratchpad stops. Packages in `packages` install into the scratchpad venv "
        "(already-installed packages are skipped and survive resets; external programs need "
        "their own venv).\n\n"
        "Preloaded globals (do not import): get_llm() (`llm.complete(system=, messages=)` and "
        "`llm.generate_object(Model, system=, messages=)`), "
        "agentic_loop(system=, user_message=, tools=, handle_tool=), "
        "classify(texts, categories) labels each text -> [{'label','p','probabilities'}]; "
        "classify_yes_no(texts, question) -> [{'yes','p_yes'}]; use instead of get_llm() to "
        "label texts, describe categories, and re-check only borderline p<0.9, not the whole set.\n"
        "web_search(query) routes queries via native LLM web search, "
        "sample(var) inspects variables (mode='preview'|'full'). "
        "get_llm, agentic_loop, classify, classify_yes_no, web_search, sample, and progress "
        "are already available as globals. `.anton/.env` secrets are in `os.environ`; "
        "never print credentials or token responses."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(SCRATCHPAD_ACTIONS),
                "description": (
                    "`exec` runs `code`, `view` lists cells, `dump` renders notebook summary, "
                    "`install` installs `packages`, `reset` clears state, `remove` deletes pad."
                ),
            },
            "name": {"type": "string", "description": "Scratchpad name"},
            "code": {
                "type": "string",
                "description": "Python code (`exec` only). Use `print()` for output.",
            },
            "packages": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PyPI packages needed (`exec` or `install`; already-installed skipped).",
            },
            "one_line_description": {
                "type": "string",
                "description": "Short cell summary (required for `exec`).",
            },
            "estimated_execution_time_seconds": {
                "type": "integer",
                "description": "Estimated runtime in seconds (budget ~= 2x).",
            },
            "confirm_new_scratchpad": {
                "type": "boolean",
                "description": "True only to intentionally create a second isolated scratchpad.",
            },
        },
        "required": ["action", "name"],
    },
    handler=handle_scratchpad,
)

# With internet research off the pad's web_search() only raises, so the
# description doesn't offer it.
NO_INTERNET_SCRATCHPAD_TOOL = replace(SCRATCHPAD_TOOL, description=cut_spans(
    SCRATCHPAD_TOOL.description,
    ("web_search(query) routes", "sample(var) inspects", ""),
    (
        "get_llm, agentic_loop, classify, classify_yes_no, web_search, sample, and progress",
        " are already",
        "get_llm, agentic_loop, classify, classify_yes_no, sample, and progress",
    ),
))



def _without_classify(tool: ToolDef) -> ToolDef:
    """``tool`` with classify() and classify_yes_no() left out of its description."""
    text = tool.description
    start = text.index("classify(texts, categories) labels each text")
    end = text.index("\n", text.index("not the whole set.", start)) + 1
    text = text[:start] + text[end:]
    if text.count("classify, classify_yes_no, ") != 1:
        raise ValueError("the scratchpad globals list no longer names classify()")
    return replace(tool, description=text.replace("classify, classify_yes_no, ", ""))


NO_CLASSIFY_SCRATCHPAD_TOOL = _without_classify(SCRATCHPAD_TOOL)
NO_INTERNET_NO_CLASSIFY_SCRATCHPAD_TOOL = _without_classify(NO_INTERNET_SCRATCHPAD_TOOL)


def scratchpad_tool(*, internet_research: bool = True, classify: bool = True) -> ToolDef:
    """The scratchpad tool for a session with or without internet research and classify()."""
    if internet_research:
        return SCRATCHPAD_TOOL if classify else NO_CLASSIFY_SCRATCHPAD_TOOL
    return NO_INTERNET_SCRATCHPAD_TOOL if classify else NO_INTERNET_NO_CLASSIFY_SCRATCHPAD_TOOL


# The lean prompt (`lean_prompt` setting): every tool and schema stays, with these
# top-level descriptions in place of the long ones.
LEAN_TOOL_DESCRIPTIONS = {
    "recall_skill": "Load the full text of a skill listed under Procedural memory, and follow it.",
    "read_image": "Look at an image file (PNG, JPG, GIF, WEBP, BMP) by path; it appears in your next turn.",
    "read_text_file": (
        "Read a text file: an artifact's source, a project file or an attachment. Returns the first "
        "1000 lines unless you pass a range; end_line=-1 reads to the end. One call per file."
    ),
    # select_path has two registered variants (see `lean_tool_description`); this is the pick-only one.
    "select_path": (
        "Resolve a file or folder already inside the project from candidates or a glob pattern. One "
        "match returns it; several matches, or a single guess, need the user's confirmation. Files "
        "outside the project cannot be reached: ask the user to attach them."
    ),
    "memorize": (
        "Save a rule (always, never, when), a lesson (a fact) or a profile fact (who the user is) to "
        "long-term memory. Use 'global' for profile facts. Rules default to 'project' unless the "
        "user says they apply to all projects."
    ),
    "list_artifacts": "List this workspace's artifacts, newest first; pass match for one artifact's full record and files.",
    "launch_backend": (
        "Start or restart a hand-built artifact backend; it must follow the build-fullstack-backend "
        "skill. Not needed after generate_artifact, which launches the backend itself."
    ),
    "edit_artifact": (
        "Change an existing artifact: restyle, relabel, add or change a filter, sort, column or chart, "
        "add a visible note stating a figure was verified against source data (even if unchanged), or fix a "
        "reported bug or failed browser check. Pass its slug (or exact name) and a task with every "
        "concrete requirement. Use it instead of patching files in the scratchpad, and instead of "
        "generate_artifact for any change short of a rebuild."
    ),
    "connect_new_datasource": (
        "Save credentials the user pasted in chat to the vault, passing every value as known_variables. "
        "Do not call it without real values. Use the saved connection through its "
        "DS_<ENGINE>_<NAME>__<FIELD> variables."
    ),
    "publish_or_preview": (
        "Check or publish an HTML artifact: 'ask' or 'preview' return the public URL if it is already "
        "published; 'publish' publishes it and returns the URL. Publish directly when the user asks to "
        "share or publish."
    ),
    "create_skill_draft": (
        "Claim a staging folder for a skill you are writing for the user, then write SKILL.md to the "
        "returned skill_file. The user saves it from a card; never write skills into the project "
        "skills/ folder."
    ),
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
            text += (" Pass an existing slug only to rebuild; for changes use edit_artifact." if single
                     else " For changes to an existing artifact use edit_artifact.")
        return text
    if name == "create_artifact":
        direct = "fully specified" in tool["description"]
        return ("Register an artifact folder before writing its files by hand: a document, dataset, image or "
                "mixed output" + (", or a report the user fully specified" if direct else "") + "."
                + (" For a new web page or app call generate_artifact directly instead." if single
                   else " For a web page or app, register it here, then build it with generate_artifact.")
                + " Before hand-editing generator-made code, recall build-html-dashboard"
                + (" or build-fullstack-backend" if fullstack else "") + ".")
    if name == "update_artifact":
        if "port" in props:
            return ("Change an artifact's metadata: its primary file, backend port, or the datasources its "
                    "backend reads (required for a fullstack app whose backend uses DS_ variables).")
        return "Change an artifact's metadata: its primary file, or the datasources it reads."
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


def lean_scratchpad_description(*, internet_research: bool = True, classify: bool = True) -> str:
    """The scratchpad's short description for the lean prompt; it offers only the helpers the session has."""
    helpers = ["get_llm() (llm.complete and llm.generate_object take keyword arguments system= and messages=)",
               "agentic_loop(system=, user_message=, tools=, handle_tool=)"]
    if classify:
        helpers.append("classify(texts, categories) and classify_yes_no(texts, question)")
    if internet_research:
        helpers.append("web_search(query)")
    helpers.append("sample(var)")
    text = (
        "Run Python in a persistent scratchpad. Variables persist across cells; import what each "
        "cell uses. print() output stops at 10,000 characters, so read text files with "
        "read_text_file. Give estimated_execution_time_seconds on every exec: a cell running past "
        "about twice the estimate is killed. " + ", ".join(helpers[:-1]) + " and " + helpers[-1]
        + " are preloaded globals."
    )
    if classify:
        text += " Use classify() and classify_yes_no(), not get_llm(), to label texts."
    return text + " Never print a credential or a token response."

MEMORIZE_TOOL = ToolDef(
    name="memorize",
    description=(
        "Save reusable rules, facts, or user profile info to long-term memory.\n"
        "Kinds: `always` (do always), `never` (do never), `when` (conditional rule), "
        "`lesson` (factual knowledge), `profile` (who the user is). An instruction on how to "
        "answer or work is a rule, not a profile entry.\n"
        "Scope: a rule given in a project is 'project', even when it says 'always' "
        "(e.g. 'Always show amounts in EUR' is 'project'). Choose 'global' only when the user "
        "says it applies to all their projects, for general knowledge that holds in any project "
        "(such as a library quirk), or for `profile` (always global). Never store "
        "point-in-time query answers, specific numbers, or one-off results that can go stale.\n"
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
                        "text": {"type": "string", "description": "Memory text"},
                        "kind": {
                            "type": "string",
                            "enum": list(MEMORY_ENTRY_KINDS),
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["global", "project"],
                            "description": "'project' unless the user says it applies to all their projects, it is general knowledge that holds in any project, or kind is 'profile'.",
                        },
                        "topic": {
                            "type": "string",
                            "description": "Topic slug for lessons (e.g. 'api-coingecko')",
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
        "image, fullstack app, etc.) and write `metadata.json` + `README.md`. Returns the "
        "folder path to write into.\n\n"
        "After registering a web artifact (html-app, fullstack-stateless-app, or "
        "fullstack-stateful-app): a report the user has fully specified you build yourself "
        "(DIRECT REPORTS in the ARTIFACTS section); anything else goes to "
        "`generate_artifact(slug, user_request, user_language, agent_understanding, ...)`. "
        "For `document`, `dataset`, `image`, and `mixed`, write the files yourself.\n\n"
        "If building a generator-made artifact BY HAND, first call "
        "`recall_skill(\"build-html-dashboard\")` for an html-app or "
        "`recall_skill(\"build-fullstack-backend\")` for a fullstack app before writing.\n\n"
        "Types: `html-app` (self-contained HTML; slide decks and presentations: a presentation "
        "is a web presentation unless the user asks for a file), `document` (report to read; "
        "a presentation is a .pptx only when the user asks for PowerPoint or .pptx (a .pptx they "
        "give you to edit is changed where it is); a user-named project file is not an artifact — "
        "write it to the project folder), `dataset` "
        "(CSV/JSON/parquet), `image`, `mixed`, `fullstack-stateless-app` (default fullstack "
        "app using external data sources, no local state), `fullstack-stateful-app` (only "
        "for light app-owned STATE store data via `state_manifest.json`).\n\n"
        "Pass `primary` when known (e.g. `\"index.html\"`, `\"static/index.html\"`, "
        "`\"report.pdf\"`).\n\n"
        "Pass `display` (html-app only) to render live in chat: `\"widget\"` (user input "
        "in this conversation — no Share, not in Artifacts list) or `\"inline\"` (small "
        "interactive view worth keeping/sharing); recall `inline-pages` and "
        "`build-html-dashboard` and write it yourself.\n\n"
        "To MODIFY an existing artifact, find it via `list_artifacts` (folder `<root>/<slug>`)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Artifact name (derives folder slug)."},
            "description": {"type": "string", "description": "Short artifact description."},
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
                "description": "Entry-point file path relative to folder (optional).",
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget"],
                "description": "Show html-app live in chat (`widget` = input, no Share; `inline` = shareable). Omit for card.",
            },
        },
        "required": ["name", "description", "type"],
    },
    handler=handle_create_artifact,
)


UPDATE_ARTIFACT_METADATA_TOOL = ToolDef(
    name="update_artifact",
    description=(
        "Update mutable metadata on an existing artifact (pass only fields to change).\n"
        "- `primary`: entry-point file path (empty string clears).\n"
        "- `port`: backend TCP port (fullstack only; normally set by `launch_backend`).\n"
        "- `datasources`: full list of vault-connection slugs read by `backend.py` "
        "(required when backend uses `DS_*` vars; `[]` clears).\n"
        "- `display`: `\"inline\"` or `\"widget\"` for live chat display; `\"card\"` for "
        "usual card. To keep or share a widget, set `\"inline\"`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Artifact slug."},
            "primary": {"type": "string", "description": "Entry-point file path ('' to clear)."},
            "port": {"type": "integer", "description": "Backend port."},
            "datasources": {
                "type": "array",
                "description": "Full list of vault-connection slugs (replaces existing; `[]` clears).",
                "items": {"type": "string"},
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget", "card"],
                "description": "`inline` or `widget` for chat display; `card` for usual card.",
            },
        },
        "required": ["slug"],
    },
    handler=handle_update_artifact_metadata,
)


LIST_ARTIFACTS_TOOL = ToolDef(
    name="list_artifacts",
    description=(
        "List workspace artifacts, newest first (folder `<root>/<slug>`). Without `match`: "
        "summary (name, type, updatedAt, description, primary, and, for an artifact shown "
        "inline or as a widget, display and saved state from `state.json`); with `match`: "
        "full record including id, files, and service_files."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(ARTIFACT_LIST_FIELDS)},
                "description": "Fields to return instead of defaults.",
            },
            "match": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Slugs or ids to filter to (default: all).",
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
        "Read the user's current state and form controls in an inline/widget html-app "
        "(`state.json` from `anton.setState`, `snapshot.json` form controls + visible text, "
        "and save time). Call before answering about what the user picked or edited."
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
        "Start/restart an artifact backend subprocess on a free `--port`, wait for "
        "`health_path`, record port in `metadata.json`, and return `external_url`/pid/log.\n"
        "Normally not needed: `generate_artifact` launches backends itself. Use for "
        "hand-built or edited backends; must follow `recall_skill(\"build-fullstack-backend\")` "
        "contract (`--port`, `/api/*`, `SECRETS`). Runs in scratchpad `<slug>`, installs "
        "`requirements.txt`, inherits `DS_*` env vars, logs to `<artifact>/backend.log`, "
        "and replaces any prior instance for the same slug."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "Artifact slug."},
            "path": {"type": "string", "description": "Backend script path (default 'backend.py')."},
            "extra_args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Extra CLI args after `--port <port>`.",
            },
            "health_path": {"type": "string", "description": "Readiness URL path (default '/')."},
            "health_timeout": {"type": "number", "description": "Readiness timeout seconds (default 10)."},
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
        "Runs data gathering, brief/questions, PRD, tech spec, code, static/browser "
        "checks, and for fullstack apps launches and health-checks `/api/health` (do NOT "
        "call `launch_backend` afterwards). Use instead of hand-writing files.\n"
        "Key inputs: `user_language` is the language the user writes to you in; in "
        "`agent_understanding`, Do NOT add features of your own; in `user_preferences`, "
        "Never infer a preference from prior artifacts; in `known_data`, paste observed "
        "rows or values (a few hundred rows at most — a description without values does "
        "not count), NAME THE SCRATCHPAD if already fetched, and Pass it on every call "
        "that needs it; `attachments` (optional) holds only user-provided or "
        "`generate_image` paths.\n"
        "Statuses: `generated` (report `files_written`, relay `warnings`/`checks_skipped`, "
        "omit `internal_files`), `needs_confirmation` (show `brief_summary`; on agreement "
        "call again with SAME `user_request` and `user_language`), `cancelled` (do not "
        "build by hand), `browser_check_failed` (on disk; repair as instructed), "
        "`stopped_over_budget`. Follow every non-`generated` `instruction`; never fall "
        "back to hand-building on technical failure. The one exception is "
        "`browser_check_failed`: repair that page in place, never rebuild it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "description": "Slug of an existing artifact.",
            },
            "user_request": {
                "type": "string",
                "description": (
                    "User's request verbatim (same request resumes; different starts over)."
                ),
            },
            "user_language": {
                "type": "string",
                "maxLength": 40,
                "description": (
                    "English name of the language the user writes to you in (e.g. \"Russian\"). "
                    "Judge it by the user's own messages, not by the data, the attachments or "
                    "this conversation's system text; drives brief/PRD/spec/UI text."
                ),
            },
            "agent_understanding": {
                "type": "string",
                "description": (
                    "1-2 sentences covering only what they said or plainly implied. Do not add "
                    "features or styling (put brief corrections here with `user_request` unchanged)."
                ),
            },
            "known_data": {
                "type": "string",
                "description": (
                    "Paste observed rows or values (a few hundred rows at most; a description alone "
                    "does not count) or recalled source access details; also name the scratchpad "
                    "(and cell) if already fetched. A new request does not reuse it: pass it again."
                ),
            },
            "user_preferences": {
                "type": "string",
                "description": (
                    "Preferences the user stated themselves. Never infer a preference from an "
                    "artifact you built before."
                ),
            },
            "attachments": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Only files the user actually provided (`.cowork/files/...`, `.anton/uploads/...`) "
                    "or `generate_image` outputs; paths outside the workspace or under `.anton/` "
                    "other than uploads/artifacts are refused."
                ),
            },
        },
        "required": ["slug", "user_request", "user_language", "agent_understanding"],
    },
    handler=handle_generate_artifact,
    prompt=(
        "ARTIFACT GENERATION:\n"
        "Use `generate_artifact` for fullstack apps and web artifacts whose requirements "
        "still need agreeing instead of writing them in the scratchpad; a report the user "
        "has fully specified is built directly (DIRECT REPORTS).\n"
        "1. Call `create_artifact` (html-app, fullstack-stateless-app, or fullstack-stateful-app).\n"
        "2. Call `generate_artifact(slug, user_request, user_language, agent_understanding, ...)`. "
        "Reply to the user in `user_language`; do not pre-interview.\n"
        "3. Follow returned `instruction` (`needs_confirmation`: show `brief_summary`, then "
        "call again with SAME `user_request` and `user_language`; put corrections in "
        "`agent_understanding`).\n"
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
        (" for an html-app or `recall_skill(\"build-fullstack-backend\")`", " before writing", ""),
        (
            ", `fullstack-stateless-app`",
            "\n\nPass `primary`",
            ". No fullstack type here: interactive apps/demos use `html-app`.",
        ),
        (", `\"static/index.html\"`", ", `\"report.pdf\"`", ""),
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
        ("- `port`: ", "- `datasources`", ""),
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
    "For a NEW web artifact, call `generate_artifact` directly with `name`, `user_request` "
    "(verbatim), `user_language`, and `agent_understanding` (omit `slug`) — registers, "
    "discovers, builds, and verifies in one call without `create_artifact` or pre-fetching. "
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
               "\n`user_language` is the user's language; talk to the user in that language "
               "while building and reporting. On `needs_confirmation`, show `brief_summary` "
               "and on agreement call again with SAME `user_request` and `user_language`. "
               "Follow returned `instruction`.",
    )


def _registration_only(tool: ToolDef) -> ToolDef:
    return replace(tool, description="For end-to-end generation, prefer generate_artifact(name=...) directly. "
                                     "Use this registration-only tool when writing the files manually.\n\n" + tool.description)


GENERATE_ARTIFACT_TOOL = _single_call(GENERATE_ARTIFACT_TOOL)
STATIC_GENERATE_ARTIFACT_TOOL = _single_call(STATIC_GENERATE_ARTIFACT_TOOL)
CREATE_ARTIFACT_TOOL = _registration_only(CREATE_ARTIFACT_TOOL)
STATIC_CREATE_ARTIFACT_TOOL = _registration_only(STATIC_CREATE_ARTIFACT_TOOL)


def without_display(tool: ToolDef) -> ToolDef:
    """`tool` with `display` (inline artifacts and widgets) left out (ENG-4684).

    For a chat that does not draw pages inside a reply (the CLI, or a host
    that did not declare `inline_visuals`), where `renders_chart_blocks` is False. Applies
    to any variant of create_artifact, update_artifact and list_artifacts.
    """
    if tool.name == "create_artifact":
        description = cut_spans(tool.description, ("Pass `display` (html-app only)", "To MODIFY", ""))
    elif tool.name == "update_artifact":
        description = cut_spans(tool.description, ("\n- `display`: ", None, ""))
    elif tool.name == "list_artifacts":
        return replace(tool, description=cut_spans(
            tool.description, (", and, for an artifact shown inline or as a widget,", "); ", "")
        ))
    else:
        raise ValueError(f"{tool.name} has no `display` to leave out")
    return replace(tool, description=description, input_schema={
        **tool.input_schema,
        "properties": {k: v for k, v in tool.input_schema["properties"].items() if k != "display"},
    })


RECALL_TOOL = ToolDef(
    name="recall",
    description=(
        "Search episodic memory (past conversations). Use ONLY when the user explicitly "
        "references a past conversation/session — NOT for workspace files/code/data "
        "(use `read_text_file` or scratchpad). Returns newest matches first; one call suffices."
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
        "Load a disk image (PNG, JPG, JPEG, GIF, WEBP, BMP) into your next turn as vision "
        "input. Pass absolute or workspace-relative `file_path`; do not repeat for the same "
        "path in one turn."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Image file path."},
        },
        "required": ["file_path"],
    },
    handler=handle_read_image,
)


_IMAGES_PROMPT_HEAD = (
    "IMAGES:\n"
    "- Use `generate_image` for illustrations, photos, banners, icons, or logo concepts "
    "(never fake them with matplotlib/PIL/SVG/canvas/CSS; charts/data diagrams still use code).\n"
    "- Edit an image via `reference_images` (say what to change and keep). Standalone images "
    "auto-register as `image` artifacts (do not call `create_artifact`); use `read_image` on "
    "`absolute_path` only if you must inspect it.\n"
    "- For an artifact image, pass `filename` inside that artifact's folder (`.anton/artifacts/"
    "<slug>/...`, or `static/...` for fullstack); for `generate_artifact` pages pass "
    "`absolute_path` in `attachments`; for hand-written single-file HTML embed as `data:` URI.\n"
)
# The scratchpad's generate_image(), offered only where it can work (see
# GENERATE_IMAGE_TOOL_NO_PAD_HELPER).
_IMAGES_PROMPT_PAD_HELPER = (
    "- For multiple images in one job (e.g. slide deck), call global `generate_image(prompt, "
    "size=None, quality=None, reference_images=None, path=None)` in the scratchpad instead "
    "(do not import); returns saved `absolute_path` and counts against the turn limit.\n"
)
_IMAGES_PROMPT_TAIL = (
    "- Each image costs money: generate only what was requested."
)


GENERATE_IMAGE_TOOL = ToolDef(
    name="generate_image",
    description=(
        "Generate or edit one real image (pass `reference_images` to edit). Write a full "
        "prompt (subject, composition, style, lighting, text, what to change/keep). Saves as "
        "an `image` artifact or at `filename`; returns JSON metadata (`path`, `absolute_path`, "
        "`artifact_slug`, dimensions, `usage`) — never image pixels. Relay failures (safety, "
        "rate limit, credits, provider error) to the user."
    ),
    prompt=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_PAD_HELPER + _IMAGES_PROMPT_TAIL,
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Full visual description (or changes to make/keep for an edit).",
            },
            "reference_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PNG/JPEG/WebP paths to edit or reference.",
            },
            "size": {
                "type": "string",
                "description": "1024x1024, 1536x1024, 1024x1536, or auto (default).",
            },
            "quality": {
                "type": "string",
                "enum": ["auto", "low", "medium", "high"],
                "description": "Quality level (default auto).",
            },
            "filename": {
                "type": "string",
                "description": "Filename (new image artifact) or project-relative path (e.g. '.anton/artifacts/<slug>/hero.png'); .png/.jpg/.webp.",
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
        "Read a UTF-8 text file (artifact source, project file, attachment; dot-files, "
        f"outside paths, and binaries refused). Returns first {DEFAULT_LINE_COUNT} lines by "
        f"default (`end_line=-1` reads to end; max {MAX_OUTPUT_CHARS:,} chars) with a line-range "
        "header. Batch multiple independent files in parallel calls."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute or project-relative path."},
            "start_line": {
                "type": "integer",
                "description": "1-based start line (negative counts from end). Default 1.",
            },
            "end_line": {
                "type": "integer",
                "description": f"Inclusive end line (-1 = EOF). Default start_line + {DEFAULT_LINE_COUNT - 1}.",
            },
            "line_numbers": {
                "type": "boolean",
                "description": "Prefix lines with line numbers (default false).",
            },
        },
        "required": ["path"],
    },
    handler=handle_read_text_file,
)


SELECT_PATH_TOOL = ToolDef(
    name="select_path",
    description=(
        "Let the user choose a file or folder and return its absolute path. Two modes, "
        "chosen by what you pass:\n"
        "• BROWSE (unknown location): pass `prompt` (and `kind`, optional `start_dir`) "
        "instead of asking the user to type a path.\n"
        "• PICK (disambiguate): pass `candidates` or glob `pattern` (optional `base_dir`). "
        "One `pattern` match auto-resolves; a single explicit candidate requires user "
        "confirmation.\n"
        'Returns `{"status":"resolved","path":"..."}` (use directly; never re-ask), or '
        "`cancelled`, `no_matches`, `invalid`, `needs_confirmation` (confirm before using), "
        "`picker_unavailable` (in PICK ask which candidate; in BROWSE ask user to attach)."
    ),
    # Injected into the system prompt: bias the model toward the picker over a
    # type-the-path request, which is the whole point of the tool.
    prompt=(
        "When the user refers to an unresolved file/folder path, call `select_path` "
        "(Browse mode if unknown) instead of asking them to type a path or guessing."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Short prompt telling the user what to pick."},
            "kind": {
                "type": "string",
                "enum": ["file", "folder", "any"],
                "description": "Target kind (default 'any').",
            },
            "start_dir": {
                "type": "string",
                "description": "BROWSE only: starting directory (default project root).",
            },
            "candidates": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PICK: candidate paths already found in the project.",
            },
            "pattern": {
                "type": "string",
                "description": "PICK: glob pattern within project when `candidates` is omitted.",
            },
            "base_dir": {
                "type": "string",
                "description": "PICK: base directory for `pattern` (default project root).",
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
        "Disambiguate file/folder paths already found inside the project via `candidates` "
        "or glob `pattern` (optional `base_dir`). One `pattern` match auto-resolves; "
        "multiple return `picker_unavailable` with candidates (ask which); a single explicit "
        "candidate requires confirmation (`needs_confirmation`).\n"
        "This host has no file browser, so there is no BROWSE mode: if the file is not in "
        "the project, ask the user to attach it — never offer a project path as a substitute "
        "for an external path. Statuses: `resolved` (use directly, never re-ask), `no_matches`, "
        "`invalid`, `cancelled`, `needs_confirmation`, `picker_unavailable`."
    ),
    prompt=(
        "For an unresolved file/folder reference, search the project first and use "
        "`select_path` (`candidates`/`pattern`) to disambiguate — never guess. This host "
        "has no file browser: if the file is outside the project, ask the user to attach "
        "it (never ask them to type a path or offer a project path as a substitute)."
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
        "Ask the user to pick from 2-10 concrete options (`value` returned, `label` shown; "
        "`select='many'` for multi-select) and receive their answer in the same turn. "
        'Returns `{"status":"answered","values":[...]}` (and/or `"text"`), or '
        "`cancelled`/`timeout`/`error`. On cancelled/timeout, do not re-ask or act on an "
        "assumed answer: end your turn and note the question is open. On error, ask in "
        "plain text and end your turn. Ask one question at a time."
    ),
    prompt=(
        "HOW to ask: for a short closed set of options, call `ask_user` instead of writing "
        "options as text so the answer returns in the SAME turn (the stop-after-asking "
        "discipline rule applies to text questions). Ask open-ended questions in text and "
        "stop. Ask one question at a time. If `ask_user` returns cancelled/timeout/error, "
        "do not re-ask or act on an assumed answer; end your turn and say it is still open."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Short question line."},
            "options": {
                "type": "array",
                "minItems": 2,
                "maxItems": 10,
                "items": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string", "description": "Unique returned value."},
                        "label": {"type": "string", "description": "User-visible label (default `value`)."},
                        "detail": {"type": "string", "description": "Optional context line."},
                    },
                    "required": ["value"],
                },
                "description": "2-10 choices.",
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
    "Whether to ask is governed by conversation discipline, not this tool: having "
    "short options is not itself a reason to ask."
)
ASK_USER_ACT_FIRST_PROMPT = (
    "WHETHER to ask comes before HOW: a choice card still blocks the user. When a task "
    "can start on a stated default (OS, brand, budget), act now and offer options after "
    "rather than showing a card. When asking is warranted (deleting, spending, sending, "
    "account actions), put your default option first, label it as default, and state what "
    "it will do so one click confirms."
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
        "Request user approval for an HTTP write held by a write relay (HTTP 428 "
        "`held_for_approval`; read `pending_id` from JSON body, `Write-Relay-Pending-Id` "
        "header, or error status text — nothing was written). Call once per `pending_id`: "
        "only user Approve sends the request. Never retry, alter, or bypass the hold; if "
        "not approved, tell the user what it would change."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pending_id": {
                "type": "string",
                "description": "32-char lowercase hex `pending_id` from the 428 reply.",
            },
        },
        "required": ["pending_id"],
    },
    handler=handle_approve_held_write,
)
