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
        "Run Python code in a persistent scratchpad. Use this whenever you need to "
        "count characters, do math, parse data, transform text, or any task that "
        "benefits from precise computation rather than guessing. Variables, imports, "
        "and data persist across cells — like a notebook you drive programmatically.\n\n"
        "Actions:\n"
        "- exec: Run code in the scratchpad (creates it if needed)\n"
        "- view: See all cells and their outputs\n"
        "- reset: Restart the process, clearing all state (installed packages survive)\n"
        "- remove: Kill the scratchpad and delete its environment\n"
        "- dump: Show a clean notebook-style summary of cells (code + truncated output)\n"
        "- install: Install Python packages into the scratchpad's environment. "
        "Packages persist across resets.\n\n"
        "IMPORTANT: Cells are kept alive automatically while the worker is running — "
        "deliberate sleeps and blocking calls (e.g. a throttled batch loop with "
        "time.sleep between sends) are safe in a single cell and are the preferred "
        "shape for batch work. A cell is killed only when its total time budget runs "
        "out or the worker itself dies or wedges; a kill loses the cell's state. "
        "If session persistence is enabled for this run, the scratchpad restarts "
        "and restores everything else automatically on your next call — you do not "
        "need to reset for that; reset is only for when you want to deliberately "
        "clear all state yourself. "
        "Processes a cell starts, including with `&` or nohup, are stopped when the "
        "scratchpad stops: on reset, when a cell times out or is cancelled, and, "
        "depending on the host, at the end of your turn. "
        "Packages installed here go into the scratchpad's own environment, so programs "
        "run outside the scratchpad do not see them; install what those need into that "
        "program's own virtual environment (`<its python> -m pip install ...`). "
        "You MUST provide estimated_execution_time_seconds for every exec call — it "
        "sizes the total budget (roughly 2x the estimate; without one the default "
        "budget is small). Call progress(message) to narrate long phases — it is "
        "user-visible status, not a survival requirement.\n\n"
        "Use print() to produce output; printed output stops at 10,000 characters, so read "
        "text files with read_text_file rather than printing them. Host Python packages are "
        "available by default. "
        "Include a 'packages' array on exec calls for any libraries your code needs — "
        "they'll be auto-installed before the cell runs (already-installed ones are skipped).\n"
        "get_llm() returns a pre-configured LLM client (sync) — call "
        "llm.complete(system=..., messages=[...]) for AI-powered computation.\n"
        "llm.generate_object(MyModel, system=..., messages=[...]) extracts structured "
        "data into Pydantic models. Supports single models and list[Model].\n"
        "agentic_loop(system=..., user_message=..., tools=[...], handle_tool=fn) "
        "runs a tool-call loop where the LLM reasons and calls your tools iteratively. "
        "handle_tool(name, inputs) -> str is a plain sync function.\n"
        "classify(texts, categories) labels each text with one of the categories and "
        "returns [{'label', 'p', 'probabilities'}, ...]; classify_yes_no(texts, question) "
        "returns [{'yes', 'p_yes'}, ...]. Use them, not get_llm(), to classify texts. "
        "They run on a dedicated decision model, thousands of texts a minute; describe each "
        "category rather than passing bare names. Take their labels as the result; re-check "
        "only borderline texts (p below about 0.9), not the whole set.\n"
        "web_search(query) routes a natural-language query (e.g. 'latest SpaceX IPO "
        "news') through the configured LLM's native web search and returns the "
        "model's narrative answer with source links, as a string.\n"
        "sample(var) inspects any variable with type-aware formatting — DataFrames get "
        "shape/dtypes/head, dicts get keys/values, lists get length/items. "
        "Defaults to 'preview' mode (compact); use sample(var, mode='full') for complete dump.\n"
        "get_llm, agentic_loop, classify, classify_yes_no, web_search, sample, and progress "
        "are already available "
        "as globals in the scratchpad — do not import them.\n"
        "All .anton/.env secrets are available as environment variables (os.environ).\n"
        "Never print a credential or a token endpoint's response: keep the token in a "
        "variable and print only its status and expiry."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(SCRATCHPAD_ACTIONS),
                "description": (
                    "What to do: `exec` runs `code` in the scratchpad, `view` shows its "
                    "cells, `dump` renders them as a notebook, `install` installs "
                    "`packages`, `reset` clears its state and `remove` deletes it."
                ),
            },
            "name": {"type": "string", "description": "Scratchpad name"},
            "code": {
                "type": "string",
                "description": "Python code (exec only). Use print() for output.",
            },
            "packages": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Package names needed by this cell (exec or install). "
                "Listed after code so you know exactly what to include. "
                "Already-installed packages are skipped automatically.",
            },
            "one_line_description": {
                "type": "string",
                "description": "Brief description of what this cell does (e.g. 'Scrape listing prices'). Required for exec.",
            },
            "estimated_execution_time_seconds": {
                "type": "integer",
                "description": "Estimated execution time in seconds. Drives the total time budget (roughly 2x estimate).",
            },
            "confirm_new_scratchpad": {
                "type": "boolean",
                "description": "Set true only to deliberately create a SECOND scratchpad while one is already in use this task. Normally reuse one scratchpad name for the whole task — each name is a separate isolated environment, so a new one loses all existing state. Leave unset/false unless you truly need isolation.",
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
        "or fix a reported bug or a failed browser check. Pass its slug (or exact name) and a task with "
        "every concrete requirement. Use it instead of patching files in the scratchpad, and instead of "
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
        "Encode a rule or lesson into long-term memory for future sessions. "
        "Use this when you learn something important, discover a useful pattern, "
        "or the user asks you to remember something.\n\n"
        "Entry kinds:\n"
        "- always: Something to always do ('Use httpx instead of requests')\n"
        "- never: Something to never do ('Never use time.sleep() in scratchpad')\n"
        "- when: Conditional rule ('If paginated API → use async + progress()')\n"
        "- lesson: Factual knowledge ('CoinGecko rate-limits at 50/min')\n"
        "- profile: Fact about who the user is ('Name: Jorge', 'Timezone: PST'). "
        "An instruction on how to answer or work is a rule, not a profile entry.\n\n"
        "Scope: 'project' by default. A rule or preference the user gives in this "
        "conversation is 'project', even when it says 'always': 'Always show "
        "amounts in EUR' is 'project'. Choose 'global' only when the user says it "
        "applies to all their projects or everywhere ('In every project, answer in "
        "English'), or for general knowledge that holds in any project, such as a "
        "library quirk. Use scope 'global' for personal profile facts. Save project-only "
        "preferences as rules with scope 'project'.\n\n"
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
                        "text": {
                            "type": "string",
                            "description": "The memory to encode",
                        },
                        "kind": {
                            "type": "string",
                            "enum": list(MEMORY_ENTRY_KINDS),
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["global", "project"],
                            "description": (
                                "'project' unless the user says the entry applies to "
                                "all their projects, or it is general knowledge that "
                                "holds in any project. Personal profile facts require 'global'."
                            ),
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
        "Claim a folder for a user-facing output (HTML dashboard, document, "
        "dataset, image, fullstack app, etc.). Call this BEFORE writing the "
        "files — the tool returns the absolute folder path you should write "
        "into. Each artifact gets its own folder, "
        "with a `metadata.json` + `README.md` written automatically.\n\n"
        "AFTER REGISTERING a web artifact (html-app, fullstack-stateless-app, "
        "or fullstack-stateful-app): a report the user has fully specified you "
        "build yourself (DIRECT REPORTS in the ARTIFACTS section); anything else "
        "goes to `generate_artifact(slug, user_request, user_language, "
        "agent_understanding, ...)`, "
        "which works out the requirements with the user, writes every file, and "
        "verifies its own output. For `document`, "
        "`dataset`, `image` and `mixed` there is no generator: write the "
        "files yourself into the returned path.\n\n"
        "If you do end up building a generator-made artifact BY "
        "HAND (rewriting its code, or `generate_artifact` failed and "
        "the user asked you to continue), the output contract lives in a skill: "
        "call `recall_skill(\"build-html-dashboard\")` for an html-app or "
        "`recall_skill(\"build-fullstack-backend\")` for a fullstack app before "
        "writing anything. Hand-written code that skips it breaks "
        "rendering/launch.\n\n"
        "Pick `type` from the closed enum:\n"
        "- html-app: a single self-contained HTML page (charts, dashboards, demos)\n"
        "- document: a report you write for the user to read. A file the user names or asks "
        "you to save in the project is not an artifact: write it into the project folder\n"
        "- dataset: data files (CSV, JSON, parquet) the user downloads or feeds elsewhere\n"
        "- image: a generated image (PNG, SVG, etc.)\n"
        "- mixed: multi-modal output that doesn't fit the above\n"
        "- fullstack-stateless-app: fullstack web app (backend + frontend) that keeps "
        "no local state between requests; all persistence goes to external data sources. "
        "Reading from or writing to an external database (Postgres, MySQL, etc.) is "
        "stateless — the external DB is a data source, not local state. PREFER this type: "
        "use it for anything that just queries/serves external data.\n"
        "- fullstack-stateful-app: fullstack web app (backend + frontend) that owns "
        "durable state of its own, persisted through the platform STATE store (a "
        "document/key-value store declared via state_manifest.json; works both locally "
        "and deployed). Choose this ONLY for LIGHT app-owned state — counters, settings, "
        "sessions, user-created documents keyed by id. Heavy or relational data (joins, "
        "transactions, analytics) belongs in an external database, which usually means "
        "fullstack-stateless-app; when in doubt, prefer stateless.\n\n"
        "Pass `primary` (optional) when you already know the entry-point "
        "filename you'll write — e.g. `\"index.html\"` for an html-app, "
        "`\"static/index.html\"` for a fullstack app, `\"report.pdf\"` for a "
        "document. The renderer uses it to decide what to open by default. "
        "Skip when you don't know yet — the renderer falls back to a "
        "heuristic, and you can set it later via `update_artifact`.\n\n"
        "Pass `display` (html-app only) for a small page that shows live inside "
        "your chat reply instead of as a card. `\"widget\"`: its point is the "
        "user's input in this conversation (pick, confirm, approve, rank, fill "
        "in, choose between options); it is not a deliverable, so it gets no "
        "Share and stays out of the Artifacts list. `\"inline\"`: an interactive "
        "view worth keeping or sharing (a chart with range tabs, toggles or "
        "linked views that a chart block cannot do), on data that fits in a "
        "message. You write either page yourself: call "
        "`recall_skill(\"inline-pages\")` and `recall_skill(\"build-html-dashboard\")`. "
        "Omit it for anything the user opens as a page or that holds a lot of data.\n\n"
        "To MODIFY an existing artifact instead of creating a new one, call "
        "`list_artifacts` to find it; its folder is `<root>/<slug>`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Human-readable artifact name. The folder slug is derived from this.",
            },
            "description": {
                "type": "string",
                "description": "Short description of what the artifact is. Shown in the UI and in the README.",
            },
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
                "description": "Relative path of the entry-point file you'll write (e.g. \"index.html\"). Optional — skip if you don't know yet.",
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget"],
                "description": (
                    "Shows this html-app live inside the chat reply. \"widget\": it "
                    "collects the user's input in this conversation (no Share, not in "
                    "the Artifacts list). \"inline\": an interactive view worth keeping "
                    "or sharing. Omit for the usual artifact card."
                ),
            },
        },
        "required": ["name", "description", "type"],
    },
    handler=handle_create_artifact,
)


UPDATE_ARTIFACT_METADATA_TOOL = ToolDef(
    name="update_artifact",
    description=(
        "Update mutable fields on an existing artifact. Pass only the fields you want to change.\n\n"
        "- `primary`: relative path of the entry-point file (e.g. \"index.html\"). "
        "Pass empty string to clear (renderer reverts to heuristic: "
        "`index.html` → newest `.html` → newest non-housekeeping file).\n"
        "- `port`: port the backend process is listening on (fullstack apps only). "
        "Normally written automatically by `launch_backend` — set manually only "
        "if you started the server some other way.\n"
        "- `datasources`: list of vault-connection slugs the artifact's backend "
        "reads from (e.g. `[\"postgres-prod_db\", \"hubspot-main\"]`). REQUIRED "
        "for fullstack apps whose `backend.py` references any "
        "`DS_<ENGINE>_<NAME>__<FIELD>` env var — declare it right after writing "
        "`backend.py` so metadata.json "
        "captures which connections the deployable depends on. Slugs must match "
        "existing vault connections (see `Connected Data Sources` in the system "
        "prompt). Pass `[]` to clear.\n"
        "- `display`: `\"inline\"` or `\"widget\"` shows an html-app live inside "
        "the chat reply; `\"card\"` goes back to the usual card. When the user "
        "asks to keep or share a widget, set `\"inline\"`: same slug and files."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "description": "Folder slug of the artifact to update.",
            },
            "primary": {
                "type": "string",
                "description": "Relative path of the entry-point file. Empty string to clear.",
            },
            "port": {
                "type": "integer",
                "description": "Port number the backend process is listening on.",
            },
            "datasources": {
                "type": "array",
                "description": (
                    "Vault-connection slugs the backend reads from. Replaces "
                    "the existing list — pass the full set every time. Use "
                    "`[]` to clear."
                ),
                "items": {
                    "type": "string",
                    "description": "Connection slug, e.g. \"postgres-prod_db\".",
                },
            },
            "display": {
                "type": "string",
                "enum": ["inline", "widget", "card"],
                "description": (
                    "\"inline\" (worth keeping or sharing) or \"widget\" (the user's "
                    "input in this conversation) to show an html-app inside the chat "
                    "reply; \"card\" for the usual card."
                ),
            },
        },
        "required": ["slug"],
    },
    handler=handle_update_artifact_metadata,
)


LIST_ARTIFACTS_TOOL = ToolDef(
    name="list_artifacts",
    description=(
        "List the artifacts in this workspace, newest first. An artifact's folder "
        "is `<root>/<slug>`, and paths in the result are relative to it. Without "
        "`match` you get a summary (name, type, updatedAt, description, primary, "
        "and, for an artifact shown inline or as a widget, display and its saved state: the "
        "user's latest edits in the page, from `state.json` in its folder); "
        "with `match` the full record, including id, files and service_files "
        "(housekeeping and generation files, not what was built)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": list(ARTIFACT_LIST_FIELDS)},
                "description": (
                    "Fields to return instead of the default set. Every artifact is "
                    "headed by its slug whatever you ask for, so the slug needs no field."
                ),
            },
            "match": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Slugs or ids of the artifacts to return. Default: all.",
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
        "See what the user did in an html-app page shown in the chat (an inline "
        "artifact or widget): its saved page state (`state.json`, from "
        "anton.setState), its form controls with their current values and its "
        "visible text (`snapshot.json`, captured by the app), and when they were "
        "last saved. Call it before answering when the user refers to something "
        "they did or picked in the page (\"what did I pick\", \"use these "
        "settings\")."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {"type": "string", "description": "The html-app artifact's slug."},
        },
        "required": ["slug"],
    },
    handler=handle_inspect_artifact,
)


LAUNCH_BACKEND_TOOL = ToolDef(
    name="launch_backend",
    description=(
        "Start an artifact's backend script as a standalone subprocess. "
        "Picks a free TCP port, runs the script with `--port <port>` "
        "(plus any `extra_args`), waits until the server is reachable, "
        "records the port in the artifact's `metadata.json`, and returns a "
        "structured result carrying the backend's `url` (as `external_url`), "
        "plus `pid`/`port`/log path in the message.\n\n"
        "You normally do NOT call this: `generate_artifact` launches the backend "
        "itself and records the port. Use this tool for a hand-built backend, or "
        "to restart one after editing its code.\n\n"
        "The backend MUST follow the contract in the `build-fullstack-backend` "
        "skill (template, `--port`, `/api/*` prefix, SECRETS) — a hand-written "
        "backend that skips it will not start.\n\n"
        "The spawned process inherits Anton's environment, including the "
        "`DS_<ENGINE>_<NAME>__<FIELD>` variables of connected data sources.\n\n"
        "Runs in a scratchpad named exactly `<slug>` (created on first call). "
        "If `<artifact_folder>/requirements.txt` exists, its package lines are "
        "installed into that scratchpad's venv before spawn — install output "
        "appended to `backend.log`, install failures abort the launch and are "
        "returned as a failure result. Only simple lines are supported "
        "(`pkg` / `pkg==1.2`); blank lines, `#` comments, and `-`-prefixed "
        "flags (`-r`, `-e`, `--index-url`) are ignored.\n\n"
        "Idempotent: a second call with the same slug terminates the "
        "previously-launched backend before starting a new one.\n\n"
        "Requirements on the backend script:\n"
        "- MUST accept `--port` via argparse (or equivalent) and bind to it.\n"
        "- MUST be reachable at `health_path` (default `/`) within "
        "`health_timeout` seconds.\n"
        "- stdout/stderr stream to `<artifact>/backend.log`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "description": "Folder slug of the artifact whose backend to launch.",
            },
            "path": {
                "type": "string",
                "description": "Backend script path relative to the artifact folder. Default: \"backend.py\".",
            },
            "extra_args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Additional CLI arguments appended after `--port <port>`.",
            },
            "health_path": {
                "type": "string",
                "description": "URL path for the readiness probe. Default: \"/\". Any HTTP response (including 4xx) counts as ready.",
            },
            "health_timeout": {
                "type": "number",
                "description": "Seconds to wait for readiness before failing. Default: 10.",
            },
        },
        "required": ["slug"],
    },
    handler=handle_launch_backend,
)


GENERATE_ARTIFACT_TOOL = ToolDef(
    name="generate_artifact",
    description=(
        "Build an already-registered web artifact end to end: fullstack apps, "
        "and dashboards or reports whose requirements still need agreeing (a "
        "report the user has fully specified is built directly — see DIRECT "
        "REPORTS). Use it INSTEAD OF writing those files yourself in the "
        "scratchpad. Reads `type` from the "
        "artifact's metadata (must be `html-app`, `fullstack-stateless-app`, "
        "or `fullstack-stateful-app`).\n\n"
        "It runs the whole thing itself: gathers the data it needs (it can "
        "use the scratchpad, web search and web fetch), asks the user "
        "whatever is still unclear, shows them a short brief (and asks them to "
        "confirm it when the agent is set to ask first), writes "
        "the requirements down as `prd.md`, then a technical spec, then the "
        "code — with static verification, and for fullstack apps a launch "
        "and a health check on `/api/health`. There is no separate PRD step "
        "to call first, and you do NOT call `launch_backend` afterwards.\n\n"
        "Inputs:\n"
        "- `slug`: the artifact slug from a prior `create_artifact` call.\n"
        "- `user_request`: the user's request, as close to their original "
        "wording as possible.\n"
        "- `user_language`: the language the user writes to you in, by its "
        "English name (\"English\", \"Russian\", \"Spanish\"). Judge it by "
        "the user's own messages, not by the data, the attachments or this "
        "conversation's system text. The pipeline asks its questions and "
        "writes the brief, `prd.md`, `spec.md` and the page's text in this "
        "language. If the user wants the page in another language, say so in "
        "`agent_understanding`.\n"
        "- `agent_understanding`: what the user asked for, in your words — "
        "only what they said or what plainly follows from it. Do NOT add "
        "features, screens, mechanics or styling of your own: the pipeline "
        "proposes those to the user itself, and anything you put here is "
        "shown to them in the brief as something decided for them. One or "
        "two sentences is the normal size.\n"
        "- `known_data` (optional): the data you already have for it. When "
        "you already read the rows or values the artifact shows and they "
        "are small (a few hundred rows at most), paste them here: an "
        "html-app is then built from them without fetching them again. A "
        "description of the data without its values does not count. If you "
        "already fetched something, also NAME THE SCRATCHPAD it lives in "
        "(and the cell): the tool runs its own checks in that pad and "
        "cannot find it otherwise. Pass it on every call that needs it: a "
        "new request on an artifact that was already built does not reuse "
        "the earlier call's `known_data`.\n"
        "- `user_preferences` (optional): preferences the user stated "
        "themselves, in this or an earlier conversation (language, style, "
        "preferred APIs). Never infer a preference from an artifact you "
        "built before — its features were your choices, not theirs.\n"
        "- `attachments` (optional): absolute paths of files the user "
        "attached or pasted for this artifact, exactly as the conversation "
        "shows them. Data files (csv, json, xlsx, ...) are read by the "
        "pipeline's own data step; images and other assets are copied into "
        "the artifact and referenced by name. Only files the user provided, or "
        "images `generate_image` made — never a path you guessed or another "
        "file you produced.\n\n"
        "Returns a `status`:\n"
        '- `generated` — done. `files_written` are the artifact\'s own files '
        "(report those), `internal_files` are generation inputs like "
        "`spec.md` (do NOT present them as deliverables), `trace` lists the "
        "steps and their outcomes, `warnings` what the verifier flagged "
        "without failing, `checks_skipped` which checks could not run — "
        "relay both to the user when non-empty.\n"
        "- `needs_confirmation` — a brief was drafted but the user could not "
        "be asked. Show `brief_summary`; if they agree, call again with the "
        "SAME `user_request` and `user_language`.\n"
        "- `cancelled` — the user declined. Do not build the artifact by "
        "hand.\n"
        "- `browser_check_failed` — the page passed the static checks but "
        "failed its browser check; it is on disk. Repair it yourself in a "
        "scratchpad cell, as its `instruction` says.\n"
        "- `stopped_over_budget` — the turn ran out of tokens and the "
        "pipeline stopped cleanly; what it finished is on disk.\n\n"
        "Every status but `generated` carries an `instruction` saying what to "
        "do next — follow it. On a technical failure, report it to the user "
        "and ask how to proceed; NEVER fall back to building the artifact "
        "yourself. The one exception is `browser_check_failed`: repair that "
        "page in place, never rebuild it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "slug": {
                "type": "string",
                "description": "Slug of an already-registered artifact.",
            },
            "user_request": {
                "type": "string",
                "description": (
                    "The user's request, as close to their original wording "
                    "as possible. This identifies the work: a repeat call "
                    "carrying the same request continues where the previous "
                    "one stopped, a different one starts over."
                ),
            },
            "user_language": {
                "type": "string",
                "maxLength": 40,
                "description": (
                    "English name of the language the user writes to you "
                    "in, e.g. \"Russian\"."
                ),
            },
            "agent_understanding": {
                "type": "string",
                "description": (
                    "What the user asked for, in your words: only what they "
                    "said or what plainly follows from it, one or two "
                    "sentences. Do not add features, mechanics or styling of "
                    "your own — the pipeline proposes those to the user. If "
                    "the user asked for a change after seeing the brief, put "
                    "the change here and keep `user_request` unchanged."
                ),
            },
            "known_data": {
                "type": "string",
                "description": (
                    "The data already known for this artifact. Paste the "
                    "rows or values themselves when you already read them "
                    "and they are small (a few hundred rows at most): an "
                    "html-app is built from them without fetching them "
                    "again, and a description without the values does not "
                    "count. If you already fetched something, also name the "
                    "scratchpad it lives in (and the cell) — the tool reuses "
                    "that pad for its own checks and cannot find it "
                    "otherwise. A new request on a built artifact does not "
                    "reuse the earlier call's value: pass it again."
                ),
            },
            "user_preferences": {
                "type": "string",
                "description": (
                    "Preferences the user stated themselves, in this or an "
                    "earlier conversation (language, style, preferred APIs). "
                    "Never infer a preference from an artifact you built "
                    "before — its features were your choices, not theirs."
                ),
            },
            "attachments": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Absolute paths of files the user attached or pasted for "
                    "this artifact, as they appear in the conversation "
                    "(`.cowork/files/<uuid>/<name>`, `.anton/uploads/...`). "
                    "Data files are read by the pipeline; images and other "
                    "assets are copied into the artifact and referenced by "
                    "name. Only files the user actually provided, or images "
                    "`generate_image` saved: a path outside the workspace, "
                    "or under a dot-directory such as `.anton/`, is refused "
                    "unless it is one of those upload locations or a file "
                    "of an artifact."
                ),
            },
        },
        "required": ["slug", "user_request", "user_language", "agent_understanding"],
    },
    handler=handle_generate_artifact,
    prompt=(
        "ARTIFACT GENERATION:\n"
        "`generate_artifact` builds an already-registered artifact end to "
        "end — gathering data, showing the user a brief, writing the "
        "requirements, the technical spec and the code, with verification "
        "and (for fullstack) a launch and health check. Use it for fullstack "
        "apps and for web artifacts whose requirements still need agreeing, "
        "INSTEAD of writing their files yourself in the scratchpad; a report "
        "the user has fully specified is built directly (DIRECT REPORTS).\n"
        "  1. Call `create_artifact` to register the slug and pick the type "
        "(one of html-app, fullstack-stateless-app, fullstack-stateful-app).\n"
        "  2. Call `generate_artifact(slug=<slug>, user_request=..., "
        "user_language=..., agent_understanding=..., known_data?, "
        "user_preferences?, attachments?)`. It asks "
        "the user anything it still needs, so do not pre-interview them for "
        "it. `user_language` is the language the user writes to you in; "
        "talk to the user in that language while the artifact is built and "
        "when you report the result.\n"
        "  3. Follow the `instruction` in the result. `needs_confirmation` "
        "means show `brief_summary` and, if the user agrees, call again with "
        "the SAME `user_request` and `user_language` — that repeat call IS "
        "the confirmation. A "
        "correction goes in `agent_understanding`, with `user_request` left "
        "as it was.\n"
        "Do NOT call `launch_backend` for a fullstack artifact built this "
        "way — the tool launches and health-checks it itself."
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
            "- fullstack-stateless-app: fullstack web app",
            "\n\nPass `primary`",
            "There is no fullstack type: this deployment starts no app backends, so "
            "an interactive app or demo is an html-app.",
        ),
        (" `\"static/index.html\"` for a fullstack app,", " `\"report.pdf\"`", ""),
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
        (", `fullstack-stateless-app`, or", ").", ""),
        (", and for fullstack apps a launch", ". There is no separate PRD", ""),
        (", and you do NOT call `launch_backend` afterwards", ".", ""),
    ),
    prompt=cut_spans(
        GENERATE_ARTIFACT_TOOL.prompt,
        (" and (for fullstack) a launch and health check", ". Use it for", ""),
        (" fullstack apps and for web artifacts", " whose requirements", " web artifacts"),
        (" and pick the type (one of html-app,", ".\n  2. Call", " with type `html-app`"),
        ("\nDo NOT call `launch_backend` for a fullstack", None, ""),
    ),
)

STATIC_UPDATE_ARTIFACT_METADATA_TOOL = replace(
    UPDATE_ARTIFACT_METADATA_TOOL,
    description=cut_spans(
        UPDATE_ARTIFACT_METADATA_TOOL.description,
        ("- `port`: port the backend process", "- `datasources`", ""),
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
    "For a NEW web artifact, call generate_artifact directly with name, user_request, "
    "user_language and agent_understanding; omit slug. It registers the artifact and "
    "runs source discovery, generation and the normal verifiers in one operation. "
    "Do not make a separate create_artifact call or pre-fetch data solely for this "
    "handoff. Preserve the user's request verbatim. For an EDIT, pass the existing "
    "slug instead of name so the existing artifact is updated."
)


# No top-level anyOf: providers reject it in tool schemas. The handler requires slug or name.
def _single_call(tool: ToolDef) -> ToolDef:
    return replace(
        tool,
        description=_single_call_instructions + "\n\n" + tool.description,
        input_schema={
            **tool.input_schema,
            "properties": {**tool.input_schema["properties"],
                           "name": {"type": "string", "description": "Name of a NEW artifact; omit for an existing-slug edit."}},
            "required": [key for key in tool.input_schema["required"] if key != "slug"],
        },
        prompt="ARTIFACT GENERATION:\n" + _single_call_instructions +
               "\n`user_language` is the language the user writes to you in; talk to the user in that "
               "language while the artifact is built and when you report the result. "
               "`needs_confirmation` means show `brief_summary` and, if the user agrees, call again "
               "with the SAME `user_request` and `user_language`."
               "\nFollow the returned instruction; the existing approval and verification rules still apply.",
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
        "Search your episodic memory — an archive of past conversations. "
        "ONLY use this when the user explicitly asks about a previous conversation "
        "or session (e.g. 'what did we talk about last time?', 'remember when we...', "
        "'have we discussed X before?'). Do NOT use this for questions about code, "
        "files, or data in the workspace — use `read_text_file` or the "
        "scratchpad to explore those directly.\n\n"
        "Returns timestamped episodes matching the query (newest first). "
        "A single call is enough — do not call multiple times with different queries."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search term to find in past conversations.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum episodes to return (default 20).",
            },
            "days_back": {
                "type": "integer",
                "description": "Only search episodes from the last N days.",
            },
        },
        "required": ["query"],
    },
    handler=handle_recall,
)


READ_IMAGE_TOOL = ToolDef(
    name="read_image",
    description=(
        "Read an image file from disk so you can see its contents. Use this "
        "whenever the user references a path to an image file (PNG, JPG, "
        "JPEG, GIF, WEBP, BMP) and you need to actually view the picture to "
        "answer. Pass `file_path` as an absolute path or a path relative to "
        "the current working directory. The image will appear in your next "
        "turn as a vision input — do not call this tool again for the same "
        "path within one turn."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Absolute or relative path to the image file.",
            },
        },
        "required": ["file_path"],
    },
    handler=handle_read_image,
)


_IMAGES_PROMPT_HEAD = (
    "IMAGES:\n"
    "- When the user wants a picture — an illustration, a photo, a hero or banner image, "
    "slide or page images, an icon or a logo concept — make a real one with "
    "`generate_image`. Never fake it by drawing with matplotlib, PIL, SVG, HTML canvas or "
    "CSS shapes, and never say you cannot make images. Charts, plots and diagrams of data "
    "are still drawn with code.\n"
    "- To change an image (the user's upload, or one you made), pass its path in "
    "`reference_images` and say what to change and what to keep.\n"
    "- A picture the user asked for on its own: `generate_image` registers it as an "
    "`image` artifact itself, so do not call `create_artifact` for it. The picture is not "
    "in your context: describe it from your prompt, or `read_image` its `absolute_path` "
    "if you must check it.\n"
    "- A picture for an artifact (a slide, a document, an app page): an artifact reads "
    "only files inside its own folder, so save the image there by passing `filename` as a "
    "path in that folder — `.anton/artifacts/<slug>/hero.png`, or under `static/` for a "
    "fullstack app — and reference it from the artifact by its path inside the folder. "
    "For a page `generate_artifact` builds, pass the image's `absolute_path` in its "
    "`attachments` instead; for a single-file HTML page you write, embed it as a "
    "`data:` URI.\n"
)
# The scratchpad's generate_image(), offered only where it can work (see
# GENERATE_IMAGE_TOOL_NO_PAD_HELPER).
_IMAGES_PROMPT_PAD_HELPER = (
    "- For several images that are parts of one piece of work (a deck's slide images), "
    "call `generate_image(prompt, size=None, quality=None, reference_images=None, "
    "path=None)` in the scratchpad instead — a global there, do not import it. It saves "
    "each image to `path` (relative to the project, or absolute, such as a file in the "
    "folder `create_artifact` returned), else as an image artifact of its own, returns "
    "the saved file's absolute path, and counts against the turn's image limit.\n"
)
_IMAGES_PROMPT_TAIL = (
    "- Each image costs the user money: make the images asked for, not unrequested "
    "variations."
)


GENERATE_IMAGE_TOOL = ToolDef(
    name="generate_image",
    description=(
        "Make a real image from a text prompt: an illustration, a photo-like picture, a hero "
        "or banner image, a slide or page image, an icon or a logo concept. Pass "
        "`reference_images` to edit images or work from them instead (the user's upload, or "
        "an image you made). One image per call.\n\n"
        "Write the prompt as a full description: the subject, composition, style, lighting "
        "and colors, any text that must appear in the image, and what to avoid. For an edit, "
        "say what to change and what to keep.\n\n"
        "The image is saved as a new `image` artifact, or where `filename` says. Returns JSON "
        "with `status: generated`, `path` (relative to the project), `absolute_path`, "
        "`artifact_slug`, `width`, `height`, `mime_type`, `model` and `usage` — never the "
        "image itself. On failure it returns a message to "
        "relay to the user: a safety refusal, a rate limit, no credits, a provider error. A "
        "turn may make a limited number of images; the tool says when that is reached."
    ),
    prompt=_IMAGES_PROMPT_HEAD + _IMAGES_PROMPT_PAD_HELPER + _IMAGES_PROMPT_TAIL,
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "What the image shows, in full; for an edit, what to change and what to keep.",
            },
            "reference_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Images to edit or work from: PNG, JPEG or WebP paths, absolute or "
                    "relative to the project. Given, the call is an edit."
                ),
            },
            "size": {
                "type": "string",
                "description": (
                    "WIDTHxHEIGHT: 1024x1024 (square), 1536x1024 (landscape), 1024x1536 "
                    "(portrait), or auto (the default) to let the model choose."
                ),
            },
            "quality": {
                "type": "string",
                "enum": ["auto", "low", "medium", "high"],
                "description": "low is fastest and cheapest, for drafts; high for final, detailed work. Default auto.",
            },
            "filename": {
                "type": "string",
                "description": (
                    "A file name, such as 'hero-banner.png', saves the image as a new image "
                    "artifact. A path relative to the project saves it there instead: in an "
                    "artifact's folder ('.anton/artifacts/<slug>/hero.png') to use it in that "
                    "artifact, or elsewhere in the project ('images/fox.png'). A taken name "
                    "gets -2, -3, ...; nothing is overwritten. The extension picks the format: "
                    ".png (the default), .jpg or .webp."
                ),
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
        "Read a text file: an artifact's source, a project file or a conversation "
        "attachment. Files elsewhere, dot-files, and binary or non-UTF-8 files are "
        "refused.\n\n"
        f"Returns the first {DEFAULT_LINE_COUNT} lines unless you pass a range; "
        f"`end_line=-1` reads to the end. One call returns at most {MAX_OUTPUT_CHARS:,} "
        "characters. The first line of the result is a header naming the lines "
        "returned and where to continue; the file's text starts on the next line. To read "
        "several files, call it once per file in the same response."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute, or relative to the project root.",
            },
            "start_line": {
                "type": "integer",
                "description": "First line, from 1; negative counts from the end (-20: the last 20 lines). Default: 1.",
            },
            "end_line": {
                "type": "integer",
                "description": f"Last line, inclusive; -1 is the last line. Default: start_line + {DEFAULT_LINE_COUNT - 1}.",
            },
            "line_numbers": {
                "type": "boolean",
                "description": "Prefix each line with its number and a tab, which are not part of the file. Default: false.",
            },
        },
        "required": ["path"],
    },
    handler=handle_read_text_file,
)


SELECT_PATH_TOOL = ToolDef(
    name="select_path",
    description=(
        "Show the user an inline picker to choose a file or folder, and get back "
        "the absolute path. Two modes, chosen by what you pass:\n\n"
        "• BROWSE — the location is unknown or the user only referred to it vaguely "
        "(e.g. 'a folder somewhere', 'my downloads', 'the project I mentioned'). Call "
        "with just a `prompt` (and `kind`); the user navigates a picker to locate it. "
        "Use this INSTEAD of asking the user to type or paste a path. Optionally set "
        "`start_dir` to seed the starting folder.\n"
        "• PICK — you already found several matches and need the user to disambiguate. "
        "Pass an explicit `candidates` list, OR a glob `pattern` (optionally under "
        "`base_dir`) to find matches within the project. Exactly one `pattern` match "
        "resolves immediately with no prompt; zero matches tells you to refine. A "
        "single explicit candidate is NOT accepted silently — it is your guess, not "
        "the user's choice, so the user is asked to confirm it first.\n\n"
        'On selection the tool returns {"status":"resolved","path":"<absolute path>"} '
        "— use that path directly and keep going. Other statuses: 'cancelled' (user "
        "dismissed or declined), 'no_matches', 'invalid', 'needs_confirmation' (confirm "
        "the named candidate with the user before using it — never present it as "
        "chosen until they agree), and 'picker_unavailable' (this host "
        "cannot render a picker). On 'picker_unavailable' follow the `message` in the "
        "result: in PICK mode it carries the `candidates` it found, so ask which of "
        "those the user meant; in BROWSE mode the file is somewhere you cannot reach, "
        "so ask the user to attach it to the conversation. Never re-ask in plain text "
        "after a resolved selection."
    ),
    # Injected into the system prompt: bias the model toward the picker over a
    # type-the-path request, which is the whole point of the tool.
    prompt=(
        "When the user refers to a file or folder without giving a path you can "
        "confidently resolve, call the `select_path` tool to let them pick it — do "
        "NOT ask them to paste or type a path, and do not guess. Browse mode (no "
        "candidates/pattern) is the right choice when you don't know where it is."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "One short line telling the user what to choose, "
                "e.g. 'Pick the folder to check' or 'Which \"report.csv\" did you mean?'.",
            },
            "kind": {
                "type": "string",
                "enum": ["file", "folder", "any"],
                "description": "What the user should choose. Default 'any'.",
            },
            "start_dir": {
                "type": "string",
                "description": "BROWSE mode only: directory to open the picker at "
                "(absolute, or relative to the project root). Defaults to the project root.",
            },
            "candidates": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PICK mode: explicit candidate paths (absolute, or "
                "relative to the project root) you have already identified.",
            },
            "pattern": {
                "type": "string",
                "description": "PICK mode: glob to find candidates within the project "
                "(e.g. '**/config.json'). Used when `candidates` is omitted.",
            },
            "base_dir": {
                "type": "string",
                "description": "PICK mode: directory to resolve `pattern` against, "
                "relative to the project root. Defaults to the project root.",
            },
        },
        "required": ["prompt"],
    },
    handler=handle_select_path,
)


# Variant registered when no elicitor on this host supports `kind="path"`
# (cowork-server injects none, so this is every cowork session today).
#
# BROWSE mode is physically impossible there — handle_select_path returns
# picker_unavailable before it ever reaches the elicitor — yet the full
# definition above advertises browse as the right move for an unknown location
# AND injects a system-prompt rule forbidding the alternatives. That
# combination is what routed a user who said "I have my sales data" into a dead
# end with no legitimate exit: picker can't render, asking for a path is
# forbidden here and by the harness file-access policy, guessing is forbidden.
# The model resolved it by inventing the data (ENG-1357).
#
# PICK mode still earns its place without an elicitor: a lone pattern match
# auto-resolves with no user interaction, and ≥2 returns the candidate list so
# the agent can ask in plain text — legitimate, because those paths are ones it
# already found inside the project, not a path the user must type from memory.
# A lone *explicit* candidate is the exception (ENG-1852): it is the model's
# own guess echoed back, so it needs the user's confirmation (a choice card
# where one renders, else 'needs_confirmation').
SELECT_PATH_TOOL_PICK_ONLY = replace(
    SELECT_PATH_TOOL,
    description=(
        "Disambiguate between file/folder paths you have ALREADY located inside "
        "the project. Pass an explicit `candidates` list, OR a glob `pattern` "
        "(optionally under `base_dir`).\n\n"
        "Exactly one `pattern` match resolves immediately and you get the path "
        "back. Zero matches tells you to refine. Two or more comes back as "
        "'picker_unavailable' WITH the candidates it found — ask the user which "
        "of those they meant. A single explicit candidate is NOT accepted "
        "silently: it is your guess, not the user's choice, so the user is shown "
        "a confirmation card first (or you get 'needs_confirmation' back — "
        "confirm with the user before using it).\n\n"
        "This host cannot render an interactive file browser, so there is no "
        "BROWSE mode: you cannot ask the user to navigate to a file whose "
        "location you do not know. If the file is not in the project, ask the "
        "user to attach it to the conversation. Never offer a path inside the "
        "project as a substitute for a file or folder the user asked for "
        "outside it — say plainly that this host cannot reach it, and ask them "
        "to attach the files instead.\n\n"
        'Returns {"status":"resolved","path":"<absolute path>"} on success. '
        "Other statuses: 'no_matches', 'invalid', 'cancelled' (the user declined "
        "or dismissed the confirmation), 'needs_confirmation', "
        "'picker_unavailable'. Never re-ask in plain text after a resolved "
        "selection."
    ),
    prompt=(
        "When the user refers to a file or folder without giving a path you can "
        "confidently resolve, first look for it inside the project — then call "
        "`select_path` with `candidates` or a `pattern` to have the user pick "
        "between the matches. Do not guess which one they meant. If the file is "
        "not in the project at all, ask the user to attach it to the "
        "conversation; this host has no file browser, so do not ask them to "
        "navigate to it and do not ask them to type or paste a path. Never "
        "offer a folder inside the project as a substitute for one the user "
        "asked for outside it."
    ),
    # `replace()` copies input_schema by reference, so the schema must be
    # overridden too — otherwise the model is told two different things by the
    # two channels it reads: prose saying "there is no BROWSE mode" and a
    # function-calling schema still offering `start_dir`, whose own description
    # reads "BROWSE mode only". Dropping it is the point of the variant.
    #
    # Rebuilt rather than mutated, for the same reason the ToolDef itself is
    # copied: `SELECT_PATH_TOOL.input_schema` is a module-level dict shared by
    # every session in the process. The inner property dicts are shared but
    # never written, so a one-level rebuild is enough.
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
        "Ask the user to choose between concrete options, and get their answer "
        "back as the tool result within this same turn. Use this INSTEAD of "
        "writing the question as text and ending your turn, whenever the "
        "answers form a short closed set (which database, which table, which "
        "of these three approaches).\n\n"
        "Give 2-10 options with unique `value`s. `value` is what comes back to "
        "you; `label` is what the user sees. Set `select` to 'many' when more "
        "than one answer makes sense.\n\n"
        'Returns {"status":"answered","values":["<value>"]} — or "text" when the '
        'user typed their own answer instead of picking, possibly alongside '
        '"values". Other statuses: "cancelled" (the user declined to answer), '
        '"timeout", "error". On cancelled/timeout do NOT call this tool again '
        "and do NOT act on an assumed answer: end your turn and say the "
        "question is still waiting for them. Their answer arrives as their "
        "next message. On error, ask in plain text and end your turn.\n\n"
        "Ask one question at a time."
    ),
    # This is where the carve-out from CONVERSATION DISCIPLINE's "never ask and
    # act in the same turn" rule lives. It belongs here rather than in the
    # discipline text because that text is injected unconditionally, while
    # `ask_user` is registered only when an elicitor advertises "choice" —
    # headless runs, the telegram adapter and goal mode have no such tool, and
    # a prompt commanding a tool that is not in the tool list is worse than no
    # prompt. `ToolDef.prompt` is emitted only for registered tools, which is
    # exactly the condition needed.
    prompt=(
        "HOW to ask depends on the shape of the answer. When the answers form a "
        "short closed set (which database, which table, which of these three "
        "approaches), call the `ask_user` tool instead of writing the options as "
        "text and stopping: the answer comes back as the tool result, so you keep "
        "working in the SAME turn. The conversation-discipline rule about stopping "
        "after you ask applies to questions you write as TEXT — an `ask_user` "
        "answer arrives inside the current turn, so continue with it immediately. "
        "Open-ended questions still go in plain text with the turn ended. Ask one "
        "question at a time either way. If `ask_user` comes back cancelled, "
        "timeout or error, do not re-ask and do not act on an assumed answer — "
        "for an approval, that assumption is the approval. End your turn and "
        "say the question is still open."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "One short line asking what to choose, e.g. "
                "'Which database should I read from?'.",
            },
            "options": {
                "type": "array",
                "minItems": 2,
                "maxItems": 10,
                "items": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "string",
                            "description": "What is returned to you on selection. Unique.",
                        },
                        "label": {
                            "type": "string",
                            "description": "What the user sees. Defaults to `value`.",
                        },
                        "detail": {
                            "type": "string",
                            "description": "Optional second line of context.",
                        },
                    },
                    "required": ["value"],
                },
                "description": "The choices, 2-10 of them.",
            },
            "select": {
                "type": "string",
                "enum": ["one", "many"],
                "description": "Whether the user picks one option or several. Default 'one'.",
            },
            "allow_custom": {
                "type": "boolean",
                "description": "Whether a free-form answer is useful here. Default true.",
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
    "Whether to ask at all is decided by the conversation discipline, not by this "
    "tool: a short list of possible answers is not by itself a reason to ask."
)
ASK_USER_ACT_FIRST_PROMPT = (
    "WHETHER to ask comes before HOW. A choice card is still a question that stops the "
    "work until the user answers, and a new user who sees only a question usually "
    "leaves. When the task can start on a stated assumption (which operating system, "
    "which brand, what budget), do the work now and offer the other options after it; "
    "do not show a card for that. When asking first is warranted (deleting, spending, "
    "sending, acting on the user's accounts), put the option you would choose first, "
    "say in its label that it is your default, and say in the question what you would "
    "do with it, so one click is enough to go ahead."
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
        "Ask the user to approve one HTTP request a host held for approval. Some hosts sit "
        "behind a write relay: a GET or HEAD reaches them, but any other request is held, and "
        "the host answers HTTP 428 with JSON such as "
        '{"error": "held_for_approval", "pending_id": "<32 hex characters>", "sha256": "..."}. '
        "The reply's Write-Relay-Pending-Id header and its status text carry the same pending_id, "
        "so an error raised for the reply, such as raise_for_status()'s, names it too: read it "
        "there rather than sending the request again. "
        "A 428 held_for_approval reply means nothing was written. Call this tool with its "
        "pending_id: the user sees the exact request and picks Approve or Cancel, and only "
        "their Approve sends it, once. The result gives the host's answer, or says why nothing "
        "was sent.\n\n"
        "A person must approve: don't send the request again, change it to get past the hold, "
        "or reach the host another way. Call it once per held request. When it isn't approved, "
        "tell the user what the request would change and that it needs their approval."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pending_id": {
                "type": "string",
                "description": "The pending_id from the host's 428 held_for_approval reply, in its "
                "JSON, its Write-Relay-Pending-Id header or its status text: 32 lowercase hex characters.",
            },
        },
        "required": ["pending_id"],
    },
    handler=handle_approve_held_write,
)
