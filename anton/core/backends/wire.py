"""Wire protocol constants shared between LocalScratchpadRuntime and scratchpad_boot.py.

These delimiter strings must be identical on both sides of the subprocess pipe.
Neither side should redefine them — import from here.
"""

from __future__ import annotations

from types import CodeType, TracebackType

CELL_DELIM = "__ANTON_CELL_END__"
# Optional first line of a cell: the running turn's trace context as JSON, so
# the cell's model calls carry the same session and question ids. Per cell,
# not at spawn, because a pad outlives its turn on long-lived hosts.
# Per-cell accounting configuration and the two child-to-host notifications.
CELL_ACCOUNTING_MARKER = "__ANTON_CELL_ACCOUNTING__"
CALL_RECORD_MARKER = "__ANTON_CALL_RECORD__"
CALL_RECORD_PART_MARKER = "__ANTON_CALL_RECORD_PART__"
GATEWAY_REQUEST_MARKER = "__ANTON_GATEWAY_REQUEST__"
GATEWAY_ATTEMPT_MARKER = "__ANTON_GATEWAY_ATTEMPT__"
CELL_TRACE_MARKER = "__ANTON_CELL_TRACE__"
CALL_RECORD_CHUNK_CHARS = 8192
CALL_RECORD_MAX_PARTS = 128
RESULT_START = "__ANTON_RESULT__"
RESULT_END = "__ANTON_RESULT_END__"
# Optional first line of a cell, host to pad: a token the host makes for the
# cell, which the pad writes after the start and end lines of the cell's
# result (`result_markers`). A child process the cell starts writes to the
# pad's stdout too, so the host reads only the result block that carries
# the cell's token: a block a child prints, or the one the pad wrote for an
# earlier cell, can't end the cell's read early or stand in for its result,
# whose error and `stopped_at` the write check reads. Code that reads the
# token out of the pad's own process can still write one.
CELL_TOKEN_MARKER = "__ANTON_CELL_TOKEN__"
# Optional line of a cell, right before its code: what it may send and which
# saved credentials its programs may read, as JSON (`send_guard.CellGuard`).
# With no such line the cell runs with no guard.
CELL_GUARD_MARKER = "__ANTON_CELL_GUARD__"
PROGRESS_MARKER = "__ANTON_PROGRESS__"
HEARTBEAT_MARKER = "__ANTON_HEARTBEAT__"
STDOUT_CHUNK_MARKER = "__ANTON_STDOUT_CHUNK__"
# One line per model call a cell makes, carrying its usage record as JSON, so
# the host logs it: the pad's own log is cell output the model reads. Sent only
# when the host sets USAGE_MARKER_ENV in the pad's environment.
USAGE_MARKER = "__ANTON_USAGE__"
USAGE_MARKER_ENV = "ANTON_SCRATCHPAD_USAGE"
# "off" when the session has internet research turned off: the pad's
# web_search() then raises instead of searching.
INTERNET_RESEARCH_ENV = "ANTON_SCRATCHPAD_INTERNET_RESEARCH"
# "off" when the session does not label texts with Jev: the pad's classify()
# and classify_yes_no() then raise instead of calling it.
CLASSIFY_ENV = "ANTON_SCRATCHPAD_CLASSIFY"
# "off" when the organization has zero data retention: the pad's web_search()
# then raises. Other internet access from the pad stays allowed. Named apart from
# the `scratchpad_web_search` setting's env, which a nested Anton would inherit.
WEB_SEARCH_ENV = "ANTON_SCRATCHPAD_WEB_SEARCH_HELPER"
# The search provider the host configured for a model without native web
# search (ENG-6076): "exa" or "brave", its key, and an Exa-compatible base URL.
# Set only when one is configured; the pad's web_search() then searches there.
SEARCH_PROVIDER_ENV = "ANTON_SCRATCHPAD_SEARCH_PROVIDER"
SEARCH_API_KEY_ENV = "ANTON_SCRATCHPAD_SEARCH_API_KEY"
SEARCH_BASE_URL_ENV = "ANTON_SCRATCHPAD_SEARCH_BASE_URL"
# "allowed" when that base URL may be a private or local address (the person's
# own machine); otherwise the pad checks it as the host's fallback tool does.
SEARCH_PRIVATE_ENV = "ANTON_SCRATCHPAD_SEARCH_PRIVATE"
# The image model the pad's generate_image() asks for (ENG-4024). Unset: the
# pad resolves it itself, from ANTON_IMAGE_MODEL or the MindsHub catalogue.
IMAGE_MODEL_ENV = "ANTON_SCRATCHPAD_IMAGE_MODEL"
# Optional cell line, host to pad: {"allowed": n}, the images generate_image()
# may still make this turn. Absent, the helper is not offered for the cell.
CELL_IMAGES_MARKER = "__ANTON_CELL_IMAGES__"
# Pad to host, one line per image call: {"event": "sent"} as its request goes
# out, then {"event": "usage", "model", ...counts} once it is billed.
IMAGE_MARKER = "__ANTON_IMAGE__"
# The video model the pad's generate_video() asks for (ENG-6075). Unset: the
# helper is not offered; a clip is billed by the second, so there is no default.
VIDEO_MODEL_ENV = "ANTON_SCRATCHPAD_VIDEO_MODEL"
# Optional cell line, host to pad: {"clips": n, "seconds": s}, what
# generate_video() may still make this turn. Absent, the helper is not offered.
CELL_VIDEOS_MARKER = "__ANTON_CELL_VIDEOS__"
# Pad to host, one line per accepted video job: {"event": "sent", "seconds": s}.
VIDEO_MARKER = "__ANTON_VIDEO__"
# Optional cell line, host to pad (ENG-6108): {"calls": n, "cell_seconds": s}, the
# audio calls generate_music(), generate_sfx() and speak() may still make this
# turn. Absent, those helpers are not offered. Their models come in as
# ANTON_SCRATCHPAD_AUDIO_*_MODEL (anton.core.llm.audio.PROFILE_KEYS).
CELL_AUDIO_MARKER = "__ANTON_CELL_AUDIO__"
# Pad to host, one line per audio call spent (it made audio, or reached the provider and
# may be billed): {"event": "sent", "kind": k}.
AUDIO_MARKER = "__ANTON_AUDIO__"
# Pad to host, one line per web_search() call that found pages (ENG-6076):
# {"query", "sources": [{"url", "title", "snippet", "published_date"}],
# "cited_urls"}. The host shows them as the cell's sources; the model never
# reads the line.
WEB_SOURCES_MARKER = "__ANTON_WEB_SOURCES__"
# Optional cell line, host to pad: {"allowed": true} when the text a cell passes
# to print_to_user() reaches the user. Absent, the helper prints it instead.
CELL_USER_TEXT_MARKER = "__ANTON_CELL_USER_TEXT__"
# Pad to host, one line per print_to_user() call: the cell's token, then
# {"text", "format", "total"}, `total` being the length before the pad's cut.
USER_TEXT_MARKER = "__ANTON_USER_TEXT__"
USER_TEXT_FORMATS = ("text", "md")
# The characters one cell can show. Below the 65,536 where the cloud pod and
# cowork-server cut a message.
USER_TEXT_MAX = 50_000
# The project's artifacts folder when it is not <workspace>/.anton/artifacts
# (a cloud pod's mount), where generate_image() saves an image by default.
ARTIFACTS_ROOT_ENV = "ANTON_SCRATCHPAD_ARTIFACTS_ROOT"
# The project's .anton/output folder when the cells run outside the project
# (a checkout the host assigned), where the reading-files skill saves text.
OUTPUT_DIR_ENV = "ANTON_SCRATCHPAD_OUTPUT_DIR"

# The conversation's staging folder when a cloud turn creates new artifacts
# there: `.anton/artifacts/<slug>` of a slug staged there maps into it.
ARTIFACTS_STAGING_ENV = "ANTON_SCRATCHPAD_ARTIFACTS_STAGING"
# The session's preview policy as JSON, for the pad's report_tools.check().
# Unset: the session has the default policy.
PREVIEW_POLICY_ENV = "ANTON_SCRATCHPAD_PREVIEW_POLICY"
# Cell stdout up to this length is shown whole. It is above `MAX_OUTPUT` so that
# output barely over the limit is not cut, and so that a printed slice of
# `MAX_OUTPUT` characters and its line break never is.
WHOLE_OUTPUT_MAX = 12_000
# What is left of longer stdout. The end often holds the traceback or the test
# summary, so it is kept too.
MAX_OUTPUT = 10_000
TAIL_OUTPUT = 4_000
# How much more than it keeps the worker sends for the parent to scrub before it
# cuts, so a secret across a cut can still match whole.
STDOUT_SCRUB_MARGIN = 4_096
# The cell variable that holds the whole text of the last stdout that was cut.
LAST_OUTPUT_NAME = "last_output"


def call_record_lines(token: str, payload: str):
    """Keep every UTF-8 line below the pipe reader's limit, including four-byte characters."""
    for offset in range(0, len(payload), CALL_RECORD_CHUNK_CHARS):
        end = offset + CALL_RECORD_CHUNK_CHARS
        marker = CALL_RECORD_MARKER if end >= len(payload) else CALL_RECORD_PART_MARKER
        yield f"{marker} {token} {payload[offset:end]}\n"


# How the note at a cut and the one after the kept end start. cowork-server
# drops both notes from what a cell printed by this text, and links a slice back
# to its query by "available in the variable `last_output`" in the pointer
# `cut_output` writes and in `SAVED_WHOLE_NOTE`, so rewording that phrase breaks
# the link (cowork/harnesses/anton_harness/figure_sources.py).
TRUNCATION_PREFIX = "Attention! The output has been truncated because it reached the "
TRUNCATION_END_PREFIX = "Attention! The output was truncated because it reached the "
# After output the pad saved by its length that the scrub then shortened to
# within `WHOLE_OUTPUT_MAX`: it is shown whole, but `LAST_OUTPUT_NAME` changed.
SAVED_WHOLE_NOTE = (
    f"(This output is also saved and available in the variable `{LAST_OUTPUT_NAME}` until other output is cut.)\n"
)


def cut_output(head: str, tail: str, *, omitted: int, rest: tuple[int, int] | None, partial: bool = False) -> str:
    """Join the kept start and end of stdout, with a note at the gap and another after the end.

    `omitted` is how many characters are left out. `rest` is the slice of
    `LAST_OUTPUT_NAME` that shows them, or their start when there are many;
    None when the pad did not save the output, because the agent's code keeps
    a value of its own under that name. `partial` says that slice ends before
    the omitted text does.
    """
    if rest is not None:
        pointer = (
            f"The full output is saved and available in the variable `{LAST_OUTPUT_NAME}` until other output is "
            f"cut: search it or print a slice, e.g. print({LAST_OUTPUT_NAME}[{rest[0]}:{rest[1]}])"
        )
        if partial:
            pointer += f"; that slice shows only part of the omitted text, so go on from {rest[1]}"
    else:
        pointer = (
            f"The full output is not saved: `{LAST_OUTPUT_NAME}` holds a value your code set. "
            "Filter the data or print it in parts."
        )
    limit = f"{MAX_OUTPUT:,}-character limit."
    if not tail:
        return (
            f"{head}\n...\n{TRUNCATION_PREFIX}{limit} Only the first {len(head):,} characters are shown above "
            f"this message. {omitted:,} characters after them have been omitted. {pointer}\n"
        )
    return (
        f"{head}\n...\n{TRUNCATION_PREFIX}{limit} The first {len(head):,} characters are shown above this "
        f"message, and the last {len(tail):,} characters are below it. {omitted:,} characters between them "
        f"have been omitted. {pointer}\n...\n{tail}\n\n"
        f"{TRUNCATION_END_PREFIX}{limit} Only the first {len(head):,} characters and the last {len(tail):,} "
        f"characters are shown. {omitted:,} characters between them have been omitted. {pointer}\n"
    )


# Dead: the worker no longer auto-installs on a missing import, so nothing
# emits these anymore. local.py still parses for them defensively.
INSTALL_START_MARKER = "__ANTON_INSTALL_START__"
INSTALL_END_MARKER = "__ANTON_INSTALL_END__"

# The hint the worker prepends to a ModuleNotFoundError traceback (ENG-1635).
# Lives here so the session side (nudge tests, and anything that needs the
# exact shape) shares one definition with the boot script. Deliberately does
# NOT tell the model to declare the failed name in 'packages' — that would
# route the same hallucinated package through the surviving install path one
# turn later, which is the attack this ticket closes.
MISSING_MODULE_HINT = (
    "'{name}' is not installed, and imports never install anything. Check "
    "the import itself first — a missing module is often a wrong or invented "
    "name, not a missing package. Only a real PyPI distribution this task "
    "genuinely needs should ever be installed.\n"
)

# The helpers scratchpad_boot.py injects into the cell namespace before any
# cell runs, by name. The host's write check reads a call to one as a call
# to a name the pad binds.
INJECTED_HELPER_NAMES = frozenset(
    {
        "get_llm", "agentic_loop", "classify", "classify_yes_no", "web_search",
        "generate_image", "generate_video", "generate_music", "generate_sfx", "speak", "list_voices",
        "query_minds_data", "list_minds_schema", "call_minds_api", "progress",
        "sample", "print_to_user",
    }
)
# The list the boot binds in the cell namespace for the data helpers to
# record their queries in.
EXPLAINABILITY_QUERIES_NAME = "_anton_explainability_queries"
# The file name the boot compiles each cell under, which a cell's traceback
# names its own frames by.
CELL_FILENAME = "<scratchpad>"
# The top-level packages scratchpad_boot.py imports before any cell runs. A
# cell's import of one gets the module the boot loaded, whatever folder a
# cell puts on `sys.path`, so the host's write check reads it as no module
# a cell wrote.
BOOT_IMPORTS = frozenset({"anton", "contextlib", "dill", "io", "json", "logging", "os", "sys", "threading", "traceback"})


# The `stopped_at` of a cell that kept nothing it bound, as one whose process
# died, was killed or never got to run it: no statement ends before the first
# line, so the host's write check (`_Reader.ran_before_stop`) reads none of
# its names as bound, nor those of a cell that doesn't compile.
NOTHING_KEPT = 1


def result_markers(token: str | None) -> tuple[str, str]:
    """The start and end lines of a cell's result block: each with the
    cell's `token` after it (`CELL_TOKEN_MARKER`), or bare for a cell sent
    without one."""
    if not token:
        return RESULT_START, RESULT_END
    return f"{RESULT_START} {token}", f"{RESULT_END} {token}"


def cell_stopped_at(tb: TracebackType | None, code: CodeType | None) -> int | None:
    """The line of a cell's own code an error stopped it at: the line of
    the frame that runs `code`, the cell's compiled code, in the traceback
    `tb`. Read from the traceback itself, not its text, which the error's
    message, or the hint put before it, can shape. A failure inside a
    function the cell defines stops it at the line that called it. None
    when the cell's code never ran, as for a cell that doesn't compile.

    The boot sends it beside the error (`stopped_at`), and the host's write
    check reads what the cell bound before that line as bound.
    """
    while tb is not None:
        if tb.tb_frame.f_code is code:
            return tb.tb_lineno
        tb = tb.tb_next
    return None


def heal_surrogate_source(code: str) -> str:
    """Return ``code`` with any lone surrogates resolved to valid UTF-8.

    Cell source can arrive carrying lone surrogates (``\\udcXX``): a non-ASCII
    Windows path byte (e.g. from ``Área de Trabalho`` or an emoji filename) is
    surrogate-escaped upstream on a non-UTF-8 host and passed through the
    scratchpad's lenient ``surrogateescape`` stdin. ``compile()`` strict-encodes
    the source to UTF-8 and rejects a lone surrogate ("surrogates not allowed"),
    crashing the cell before any user code runs (ENG-981). UTF-8 mode never
    makes ``compile()`` lenient, so we must clean the source ourselves.

    Strategy, in two steps so a single unrecoverable surrogate can't take down
    the recoverable ones elsewhere in the same cell (mixed-cell data loss):

    1. ``surrogateescape`` only maps the ``DC80..DCFF`` byte-escape range. Any
       *other* surrogate (a high/unpaired one) would make the ``surrogateescape``
       encode raise and force the whole cell down a lossy path — so replace those
       up front with U+FFFD.
    2. Re-encode the rest via ``surrogateescape`` to recover the original bytes,
       then decode UTF-8 with ``errors="replace"``. Byte-escaped halves of a real
       multibyte character (the common path case) reassemble exactly — the cell
       compiles *and* references the correct path — while any leftover stray byte
       becomes U+FFFD in the same pass. Never raises. A no-op for clean source.
    """
    if not any("\ud800" <= ch <= "\udfff" for ch in code):
        return code
    # Step 1: scrub surrogates outside the escapable DC80..DCFF range.
    code = "".join(
        ch if not ("\ud800" <= ch <= "\udfff") or ("\udc80" <= ch <= "\udcff")
        else "�"
        for ch in code
    )
    # Step 2: recover DC80..DCFF byte-escapes; replace anything still invalid.
    return code.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
