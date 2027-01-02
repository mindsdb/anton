from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings

from anton.core.llm.jev import JEV_MODEL

# The values of `write_approval_unchecked`.
UncheckedMode = Literal["all", "own", "off"]
# The values of `write_approval_scope`.
WriteScope = Literal["all", "outside"]


#
class CoreSettings(BaseSettings):
    model_config = {"env_prefix": "ANTON_", "extra": "ignore"}

    # Output-token budget per planning/coding LLM call. Was a hardcoded
    # fallback in LLMClient.from_settings (always 8192, because this field
    # didn't exist — ENG-1042 Fix 4); now configurable via ANTON_MAX_TOKENS
    # or a host overlay (cowork-server). Reasoning models spend internal
    # thinking from this same budget, so raising it is the blunt mitigation
    # for answers that die at the cap; the session's truncation recovery
    # retries one-off at double this value.
    max_tokens: int = 8192

    # How long one model call may send nothing before LLMClient stops it with
    # ModelCallTimeoutError and the turn ends (ANTON_MODEL_CALL_IDLE_TIMEOUT_S).
    # It restarts with every piece of text, thinking or tool-call arguments a
    # streamed call sends; a non-streamed call is bounded over its whole
    # duration, across the SDK's retries. 0 or less turns it off, and then a
    # model call that never answers keeps the turn alive until the SDK, the
    # gateway or a Stop ends it. Above LONGEST_SILENCE_S (1280 s), also raise
    # the SDKs' read timeout, which the providers set to it: on an endpoint with
    # no keepalives, a streamed call that goes quiet after its response starts
    # ends at 1280 s with a read-timeout error instead. Must be a finite number.
    model_call_idle_timeout_s: float = Field(600.0, allow_inf_nan=False)

    # How long each HTTP attempt of a streamed model call may wait for its
    # response headers (ANTON_MODEL_RESPONSE_HEADERS_TIMEOUT_S). Providers send
    # them before the model starts thinking, so an attempt with none after this
    # long went into a dead connection: it is dropped and the SDK sends it
    # again on a new one. Raise it for a gateway that holds its headers until
    # the first token. 0 or less turns it off. Must be a finite number.
    model_response_headers_timeout_s: float = Field(90.0, allow_inf_nan=False)

    # Session orchestration tuning. These and `max_turn_tokens` are safety limits
    # for a turn that never finishes, not budgets for normal work: 30 days of
    # production (2026-10-14) had no runaway turn, and the largest legitimate one
    # used 34.4M tokens, 171 tool rounds and 6 continuations. Hosts that want a
    # tighter limit set their own. `max_tool_rounds` counts across the whole
    # turn, continuations included.
    # The artifact editor (ENG-4207): `edit_artifact` changes an existing
    # artifact with one patch-writing model conversation and checks it in a
    # browser, instead of scratchpad surgery or a generate_artifact rebuild.
    # ANTON_ARTIFACT_EDITOR=off removes the tool and its routing prompts.
    artifact_editor: Literal["off", "on"] = "on"
    # Which of the client's models edits: "planning" (the agent's own) or
    # "coding" (ANTON_ARTIFACT_EDITOR_ROLE).
    artifact_editor_role: Literal["planning", "coding"] = "planning"
    # Multi-file HTML artifacts (ENG-5509, ANTON_MULTI_FILE_ARTIFACTS): an
    # html-app may be a folder (its page plus assets/, data/, styles/ files,
    # see `anton.core.artifacts.bundle`). On, the builder writes attachments
    # into `assets/` and links them, bound data goes to `data/<name>.json` and
    # `.js`, the editor may write the folder's text files, and the publisher
    # sends the bundle. Off, anton builds single-file pages as before; the
    # render check and the publisher still handle a folder that has siblings.
    multi_file_artifacts: bool = False
    # The decisions model (MindsHub's /v1/decisions) that routes a message typed
    # in the artifact viewer's quick-edit bar (ENG-4227): ANTON_DECISIONS_MODEL.
    # Unset (None) means automatic: JEV_MODEL when the LLM is MindsHub
    # (api.mindshub.ai), otherwise none. An explicit empty value turns it off.
    # With none, the bar never edits directly: every message goes to the agent
    # (whose edit_artifact tool does not need it).
    decisions_model: str | None = None
    max_tool_rounds: int = 250
    max_continuations: int = 10
    # Skip the completion verifier when a turn used fewer than this many tool
    # rounds. At 2, pure Q&A and single-tool-round turns skip it: prod data showed
    # it sent back fewer than 2.5% of single-round turns, so the call rarely pays.
    verify_min_tool_rounds: int = 2
    # Jev settles confident COMPLETE/WAITING verdicts on MindsHub; everything else,
    # and every BYOK setup, uses the LLM verifier as before. "off" is the kill switch.
    verifier_jev: Literal["on", "off"] = "on"
    verifier_jev_model: str = JEV_MODEL
    # "off": the scratchpad's classify() and classify_yes_no() are not offered,
    # and the prompt leaves them out. They also need the coding model on MindsHub.
    classify_jev: Literal["on", "off"] = "on"
    # "off": the scratchpad's web_search() is not offered (zero data retention drops
    # native web search), and the prompt leaves it out.
    scratchpad_web_search: Literal["on", "off"] = "on"
    verifier_jev_timeout_s: float = 2.0
    # Minimum probability of Jev's COMPLETE/WAITING for it to decide without the LLM.
    verifier_jev_min_p: float = 0.8
    # The `browser` tool. Where the browser is comes only from the host
    # (ChatSessionConfig.browser), never from settings. These tune the tool:
    # whether Jev steers it ("on" takes its confident steps, "off" never asks;
    # the retired "shadow" reads as off), the bar a Jev step must clear, Jev's
    # time limit, and the most steps one `run` takes.
    browser_jev: Literal["on", "off", "shadow"] = "on"
    browser_jev_min_p: float = 0.8
    browser_jev_timeout_s: float = 4.0
    browser_max_steps: int = 15
    # Hold a scratchpad cell that changes a database; deletes, renames, moves
    # or overwrites a file that existed when the turn began; or sends an HTTP
    # PUT, PATCH or DELETE, until the user picks Approve; anything else
    # refuses the cell. ANTON_WRITE_APPROVAL. Off by default: the host that
    # needs it turns it on.
    write_approval: bool = False
    # Which changes `write_approval` holds a cell for (ANTON_WRITE_APPROVAL_SCOPE).
    # "all": the database, file and HTTP changes named above. "outside": only
    # what leaves this computer, and all of it: a POST as well as a PUT, a
    # message, an email, a library's write, a change to a server's data, and a
    # program that sends, such as `gh pr comment`. A file changed here, a test,
    # an install, git and a server on this computer never hold a cell, and
    # each card waits on its own, whether or not an earlier one was answered.
    # The scratchpad then also refuses a send that no allowed card lists, and
    # withholds the saved connections' credentials (`DS_*`) from a program the
    # check didn't clear (`send_guard`). A step the check can't read always
    # asks: `write_approval_http`, `write_approval_unchecked` and the write
    # relay belong to "all" alone.
    write_approval_scope: WriteScope = "all"
    # HTTP endpoints that count as writes under `write_approval`, whatever
    # their method, so a POST that changes data is held too
    # (ANTON_WRITE_APPROVAL_HTTP). Entries separated by newlines or commas,
    # each a method (or * for any) and a URL glob, as in
    # "POST https://planner.example.com/api/*/orders/*". In the glob, * is any
    # text within one path segment, ** any text and ? one character other
    # than /; it is matched, ignoring case, against the request's URL without
    # its query string or fragment. A part of the
    # URL the code picks when it runs matches whatever it could fill. A bad
    # entry is skipped with a WARNING.
    write_approval_http: str = ""
    # Which cells that run code the write check can't read wait on a card
    # (ANTON_WRITE_APPROVAL_UNCHECKED). "all": the cell that runs it, a later
    # cell that may call what it defined, and the first cell after a restart
    # once a cell may have written a startup hook. "own": only the cell that
    # runs it. "off": none. Under both, a cell the check stopped short on (a
    # depth limit, a cell too deep to parse, a check that failed) or that
    # writes a startup hook still waits, and a cell held for a write the
    # check reads shows its whole card. Literal code past the check's exec limits
    # (`write_check._EXEC_LIMIT`, `_LITERAL_CODE_LIMIT`) counts as code it
    # can't read, not as a stop. So a write inside code the check can't
    # read gets no card of its own: under "own", one a later cell makes
    # through what such code defined, or a startup hook makes as the pad
    # starts again; under "off", any. The write relay holds such a write
    # only when it sends a method other than GET or HEAD to a host the
    # relay holds, and nothing holds any other, such as a file change or a
    # request to an https:// host. So "own" and "off" apply only while the
    # relay holds every listed write:
    # `write_relay_url` set, `write_relay_hosts` naming a host, and each
    # `write_approval_http` rule an http:// rule to one of those hosts for
    # one method other than GET or HEAD (not *, which takes in GET and HEAD).
    # Otherwise anton uses "all" and logs a WARNING (`write_hold.unchecked_mode`).
    write_approval_unchecked: UncheckedMode = "all"
    # The write relay's control address, where anton reads and cancels the
    # requests it holds (ANTON_WRITE_RELAY_URL, as in
    # "http://write-relay:8090"). When set, a session that can ask the user
    # offers the `approve_held_write` tool. Unset by default: only a stack
    # that runs the relay sets it.
    write_relay_url: str | None = None
    # The hosts the write relay holds writes for (ANTON_WRITE_RELAY_HOSTS):
    # `host:port` entries separated by newlines or commas, an entry without
    # a port meaning port 80. Under `write_approval`, with `write_relay_url`
    # set, a request other than a GET or HEAD whose method and `http://` URL
    # the code writes out to one of them raises no card from the cell's
    # check: the relay holds it and `approve_held_write` asks
    # (`write_hold.held_by_relay`). A bad entry is skipped with a WARNING.
    write_relay_hosts: str = ""
    # Per-turn spend ceiling in RAW tokens — input + output + cache_read +
    # cache_creation, plus an image call's image tokens, i.e.
    # `TurnCost.total_tokens` (ENG-1286). 0 disables it.
    #
    # RAW is deliberate, and the instinct to discount cache reads here is wrong:
    # they bill at ~a tenth, but they draw the user's included-token allowance at
    # full 1:1 weight (`auth/entitlements/services/included_usage.py` sums
    # input + output + cached_input). This ceiling protects the user's allowance,
    # so it counts the unit that allowance drains in. The TPM limiter's identical
    # weighting IS a defect (ENG-1132) because it guards money — same arithmetic,
    # opposite verdict, because they protect different things.
    #
    # 25M stopped 6 of 9,145 production turns in 30 days (2026-10-14), all
    # legitimate long work that a user can continue past.
    max_turn_tokens: int = 25_000_000
    # Wall-clock limit per turn, in seconds, asked about like the other limits
    # and ended with a summary. 0 is no limit: desktop has none. The cloud pod
    # sets it from the request, since a web turn otherwise meets the hosting
    # side's hard cut-off with no summary.
    max_turn_seconds: int = 0
    # Images one turn may make (ANTON_MAX_IMAGES_PER_TURN), the `generate_image`
    # tool and the scratchpad's `generate_image()` together; a call past it is
    # refused before any request is sent.
    max_images_per_turn: int = 8
    # Clips and seconds of video one turn may generate with the scratchpad's
    # `generate_video()` (ANTON_MAX_VIDEO_CLIPS_PER_TURN,
    # ANTON_MAX_VIDEO_SECONDS_PER_TURN); a call past either is refused before
    # any request is sent. Video is billed by the second.
    max_video_clips_per_turn: int = 3
    max_video_seconds_per_turn: int = 30
    # Audio calls (music, sound effects and speech together) one turn may make
    # with the scratchpad's helpers (ANTON_MAX_AUDIO_CALLS_PER_TURN).
    max_audio_calls_per_turn: int = 20
    context_pressure_threshold: float = 0.7
    # Prompt size (ANTON_CONTEXT_COMPACTION_MAX_TOKENS) at which history is
    # compacted whatever the window. On a 1M window 0.7 is 700k tokens, so a
    # long turn re-sent its whole history every call and never compacted.
    # Off (0) until measured on Cowork; the benchmark adapter sets it.
    context_compaction_max_tokens: int = 0
    max_consecutive_errors: int = 5
    resilience_nudge_at: int = 2
    token_status_cache_ttl: float = 60.0

    # Scratchpad execution tuning
    cell_timeout_default: int = 120  # Total timeout when no estimate given (s)
    cell_inactivity_timeout: int = 30  # Max silence between output lines (s)
    cell_inactivity_after_progress: int = 60  # Grace window after progress() call (s)
    cell_inactivity_max: int = 60  # Ceiling on the silence window even when a large estimate scales it up (s)
    # Absolute ceiling on total cell runtime (s); 0 = off. Non-zero since the
    # liveness heartbeat (ENG-578): a userland deadlock or infinite loop beats
    # like a working cell, so this is the only bound that ends it. 1h is
    # generous enough for a throttled batch campaign (50 sends x 30s ≈ 25min)
    # while capping how long an agent-supplied estimate can extend a hang.
    cell_total_max: int = 3600
    cell_install_timeout: int = 120  # pip/uv install timeout (s)
    cell_keep_recent: int = 5  # Recent cells preserved during compaction

