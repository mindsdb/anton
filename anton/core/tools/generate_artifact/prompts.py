"""System + kickoff prompts for the inner generation LLM.

All prompt text lives here as dedicated constants — we do NOT re-use the
main-agent's ``BACKEND_GENERATION_PROMPT`` or ``VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT``
verbatim because those are written for the *outer* agent's workflow (they include
artifact registration, scratchpad-cell discipline, ``launch_backend``, etc.
that are irrelevant and confusing to the sub-agent).

Instead we extract only the technical rules relevant to the sub-agent's job:
write the files, nothing else.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts.geography_guidance import GEOGRAPHY_TEMPLATE, geography_guidance
from anton.core.artifacts.internal_files import OBSERVED_DATA_FILENAME
from anton.core.artifacts.live_data_guidance import LIVE_DATA_BACKEND, LIVE_DATA_PAGE, LIVE_DATA_POLLING
from anton.core.artifacts.presentation_guidance import CRAFT_GUIDANCE, PRESENTATION_GUIDANCE
from anton.core.artifacts.preview_policy import DEFAULT, PreviewPolicy, fill_hosts, preview_policy_of
from anton.core.artifacts.styles.select import PAGE_KINDS
from anton.core.artifacts.web_fonts import WEB_FONTS_GUIDANCE
from anton.core.llm.prompt_builder import with_session_context
from anton.utils.datasources import DATASOURCES_HEADER

from .discovery.notes import EXEC_OUTPUT_MAX

# How much file content fits in one reply, in characters — the unit the model
# can compare against what it is about to write. Derived from the output budget
# in state.py; quoted from the constant so the two cannot drift.
from .state import REPLY_BODY_CHARS, language_name

if TYPE_CHECKING:
    from anton.core.memory.skills import Skill
    from anton.utils.datasources import CatalogConnection, DatasourceCatalog


# ---------------------------------------------------------------------------
# Canonical FSM graph — embedded in decision/generation prompts so every LLM
# call understands the whole pipeline and where its step sits. English only.
# ---------------------------------------------------------------------------

FSM_DIGRAPH = """\
digraph artifact_generation {
    rankdir=TB;
    data_verified        [shape=diamond, label="Did gathering verify every declared source?"];
    define_required_data [shape=box,     label="Determine the data still missing"];
    is_possible_to_fetch [shape=diamond, label="Is it possible to fetch the data?"];
    fetch_data_sample    [shape=box,     label="Fetch a data sample"];
    not_enough_data      [shape=ellipse, label="Error: not enough data"];
    make_tech_spec       [shape=box,     label="Write a detailed technical specification (spec.md)"];
    is_fullstack         [shape=diamond, label="Is a backend required? (derived from artifact type)"];
    make_api_spec        [shape=box,     label="Design the REST API specification (openapi.json)"];
    generate_backend     [shape=box,     label="Generate backend in a subagent"];
    verify_backend       [shape=box,     label="Verify and unit-test the backend"];
    generate_frontend    [shape=box,     label="Generate frontend in a subagent"];
    verify_frontend      [shape=box,     label="Verify the frontend"];
    run_app              [shape=box,     label="Launch the application"];
    verify_fullstack     [shape=box,     label="Verify the application is running"];

    // entry node = data_verified
    data_verified        -> make_tech_spec       [label="yes"];
    data_verified        -> define_required_data [label="no"];
    define_required_data -> make_tech_spec       [label="nothing missing"];
    define_required_data -> is_possible_to_fetch [label="data missing"];
    is_possible_to_fetch -> fetch_data_sample    [label="yes"];
    is_possible_to_fetch -> not_enough_data      [label="no"];
    is_possible_to_fetch -> fetch_data_sample    [label="no, once, when connections exist"];
    fetch_data_sample    -> make_tech_spec       [label="data fetched"];
    fetch_data_sample    -> define_required_data [label="fetch failed, or after the forced fetch"];
    fetch_data_sample    -> not_enough_data      [label="iterations exhausted"];
    make_tech_spec       -> is_fullstack;
    is_fullstack         -> make_api_spec        [label="yes"];
    is_fullstack         -> generate_frontend    [label="no"];
    make_api_spec        -> generate_backend;
    make_api_spec        -> generate_frontend;
    generate_backend     -> verify_backend;
    generate_frontend    -> verify_frontend;
    verify_backend       -> run_app;
    verify_frontend      -> run_app;
    run_app              -> verify_fullstack;
}
"""


# ---------------------------------------------------------------------------
# Role / tool contract (shared across all artifact types)
# ---------------------------------------------------------------------------

# The role of the one node that writes no files: `fetch_data_sample`. The
# three generators build their prompts from the `_gen_html_*` blocks below
# and carry the write protocol in `_gen_html_output_protocol`; the write half
# that used to be stacked on top of this block (`_ROLE_WRITE`, `_ROLE`)
# reached no live prompt and was removed.
_ROLE_COMMON = """\
You are a focused, single-purpose worker inside an artifact-generation pipeline.
You do exactly the job your task section describes, then call `finish`.

ALWAYS-AVAILABLE TOOLS:
- `scratchpad(action, name, ...)` — drive a persistent Python scratchpad
  (`exec`, `view`, `dump`, `install`). Use it to reach the real data described
  in the brief's `## Data` section.
- `finish(summary)` — terminate with a one-line summary.

SCRATCHPAD DISCIPLINE (the same rules the main agent works under):
- The scratchpad starts with a clean namespace — nothing is pre-imported. Put
  every import the cell needs at the top of THAT cell. Re-importing is free and
  makes the cell work even if an earlier one failed.
- Each cell has a hard timeout of 120 seconds. On timeout the process is killed
  and ALL state is lost — variables, imports, loaded data. Keep cells small;
  split anything heavier across cells.
- Always `print(...)` what you want to see: the tool captures stdout, and a bare
  expression at the end of a cell returns nothing.
- Connected data-source credentials arrive as environment variables named
  `DS_<ENGINE>_<NAME>__<FIELD>` — read them from `os.environ`. NEVER read the
  `data_vault` files directly.
- If a cell fails the same way twice, change strategy instead of re-running it:
  different library, different query shape, a smaller batch. Repeating an
  identical failing cell only burns the round budget.

USING DATA:
- The brief's `## Data` section names the scratchpads and cells the main agent
  already used, and what was done in them. `## Data gathered so far`, when
  present, already contains those cells — read it before running anything.
- Use `scratchpad(action="exec", name="<pad>", code=...)` to pull or rebuild the
  data you need (re-query, aggregate, reshape). Provide
  `one_line_description` and `estimated_execution_time_seconds` on every `exec`.
  NEVER create a scratchpad with a new name: reuse the pad named in the brief
  or the PRD — a new name is an isolated empty environment with none of the
  existing variables, imports or connection code, and the call may be rejected.\
"""


# ---------------------------------------------------------------------------
# Visual design rules (used in every type that has a frontend)
# ---------------------------------------------------------------------------

# Two halves, quoted under their own headings by both frontend builders
# (html-app and the fullstack `static/index.html`).
_DESIGN_RULES = """\
VISUAL DESIGN (for every HTML file you produce):
- SCOPE: render ONLY what the request, the PRD, `spec.md` and the API
  specification ask for. No invented brand or company names, logos,
  taglines, marketing copy or intro paragraphs, status pills or badges,
  footers or disclaimers unless asked. Requested content includes the
  functional states (loading, empty, error and API error messages) and what
  the rules below require: chart subtitles, units, estimated or converted
  notes. The layout rules arrange that content; they never add other content.
- DIRECTION: the STYLE section after these rules sets the look: its
  tokens, fonts, grammar, signature moves and the translation for this
  page kind. A BRAND block, when there is one, is the organization's: its
  colours, type, radius and logo win over the style's and are already folded
  into the STYLE tokens. A brand, logo, reference site, template or colours
  the user gives in this request (`spec.md`'s `## Design`) win over both.
  The page kind still sets the job (`spec.md`'s `Page kind` line, when
  there is one): a dashboard or data tool is scanned, dense and quiet, the
  data leads; a report reads top to bottom in one column of about 72
  characters; a landing page persuades in sections that each do one job
  (hero, proof, how it works, call to action), with a real product visual
  instead of KPI cards and never the dashboard look.
- LAYOUT SAFETY: text never lands on other text, at any width. Text sits in
  normal flow (flex or grid) inside boxes that grow with it: no
  `position: absolute`, fixed `height` or negative margin on a box that
  holds text (absolute is for decoration, and for overlays with their own
  opaque background). Never place an element by assuming a heading fits on
  one line; display type keeps `line-height` at 1.05 or more. A fixed or
  sticky bar either has an opaque background or the content reserves room
  for it with padding.
- STYLING: Tailwind CSS is the recommended way to style the page. Load it
  once in `<head>` via CDN:
  `<script src="{library_base}@tailwindcss/browser@4.3.3"></script>`
  and use utility classes for layout, spacing, typography and colour
  (`bg-[var(--bg)] text-[var(--fg)]` with the STYLE tokens). Hand-written CSS in a
  `<style>` block stays allowed wherever utilities fall short — keyframes,
  chart containers, complex selectors — or when the page is too small to
  need a framework. No other CSS or JS library: the two CDN scripts named in
  these rules (Tailwind, ECharts) and, for a map or globe, the recipe
  packages under MAPS AND GLOBES, each at exactly the version shown, are the
  ONLY external resources a page may load, besides the WEB FONTS
  stylesheets{more_styles} and data files from
  {data_packages}{more_scripts}{more_images}; a request to
  any other host fails once the page is published. Scripts are fetched every
  time the page opens, so a page that must work OFFLINE or without external
  resources (brief or PRD says so) skips Tailwind and styles itself with
  hand-written CSS.
- ALWAYS use Apache ECharts for interactive charts via CDN:
  `<script src="{library_base}echarts@5.5.1/dist/echarts.min.js"></script>`
  On a dark page initialise with `echarts.init(dom, 'dark')`; on a light page
  with `echarts.init(dom)`. Either way a transparent background and the
  page's own palette and type.
  NEVER use Plotly, matplotlib, or other chart libraries unless explicitly asked.
""" + GEOGRAPHY_TEMPLATE + "\n" + CRAFT_GUIDANCE + """
- PREVIEW POLICY: the web app preview runs the page in a sandboxed frame
  under a content security policy that blocks what it does not allow. Build
  to that policy so the page renders on every deployment: no external
  stylesheet or web font but those under WEB FONTS{more_styles}, no external image or map
  tile (embed an image as a `data:` URI){more_images}, no `eval` or `new Function`, and no
  web workers.
""" + WEB_FONTS_GUIDANCE + """
- Chart type by purpose: line for change over time, bar for comparing
  categories (horizontal when labels are long), stacked bar for composition
  across categories, scatter for the relation between two measures. Pie or
  donut ONLY for a simple part-of-a-whole with few slices — never for
  comparison or change over time. Show a value with no dimension as a KPI
  card, not a chart. Titles, legends and axis labels name what the data IS;
  no chart junk (3D, gradients, decorative markers).
- Axes and units: every axis label names the measure AND its unit
  (`Revenue, USD`, `Latency, ms`, `Share, %`); every number in a tooltip,
  axis or KPI goes through a `formatter` — thousands separators, fixed
  decimals, currency or percent sign, unit suffix — never a raw float.
  One date format per page, consistent between axes and tooltips. Say when
  a value is estimated, sampled or converted, and from which unit.
- Line smoothing: `smooth: false` on ALL line series by default.
  Use `smooth: true` ONLY for cumulative / monotonic series (running totals, growth curves).
  Line widths: 2.5 for primary, 1.5 for comparisons, 1 for reference lines.
- Chart readability:
  - `axisLabel: { rotate: -45 }` on crowded axes.
  - `grid: { containLabel: true }` so labels never clip.
  - `legend: { type: 'scroll', bottom: 0 }` for many series.
  - Pie/donut: `label: { show: true, position: 'outside' }` + `labelLayout: { hideOverlap: true }`.
  - Rich `tooltip` with `formatter` functions for precise hover values.
  - `dataZoom` on time series so users can zoom.
- Multi-tab dashboards: NEVER call `echarts.init()` on a hidden container.
  Use lazy init — initialise charts only on first tab visibility.
  Pattern: `const _rendered = new Set(['overview']); function showPage(name) { if (!_rendered.has(name)) { _rendered.add(name); initChartsFor(name); } }`
  `initChartsFor(name)` starts each view on that tab by its title with
  `runView(title, el)`, the helper in the verifier contract, so a view whose
  script fails on a tab fails alone and the tab's other views still draw.
- Layout composition:
  - KPI cards at the top only when a few numbers are the point (large
    numbers, colour-coded ±, delta arrows); otherwise the main chart leads.
  - Main narrative chart immediately below any KPIs.
  - Supporting charts below, each with a subtitle explaining what it reveals.
  - Use ECharts `markLine` for thresholds, `markPoint` for outliers,
    `markArea` for highlighted regions.
- Responsive (the page must read well on a 390 px phone, not only fit it):
  - Multi-card grid: `grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr))`
  - Chart containers: `width: 100%; height: min(420px, 60vh)`
  - Register `window.addEventListener('resize', () => chart.resize())` on every ECharts instance.
  - A table of more than 4 columns shows each row as a card below 640 px:
    every `td` carries `data-label="<column name>"`, and a media query hides
    the `thead` and sets `display: block` on `table`, `tbody`, `tr` and `td`
    (keep `tr[hidden]` hidden), with `td::before { content: attr(data-label) }`.
    A narrower table sits in `<div style="overflow-x: auto;">`. Never fixed table widths.
  - Numbers, ids and dates never break inside a value: `white-space: nowrap` on
    those cells. Never `overflow-wrap: anywhere` or `word-break: break-all` on
    table cells: they squeeze every column to a letter or two.
  - A map fits its projection to the plotted points (with a margin), not the
    whole world, when they sit in one region. At phone width its labels and
    legend stay inside the view and no smaller than 11 px: shorten or drop
    labels that would overlap.
- SECURITY: NEVER embed API keys, tokens, passwords, or connection strings in HTML/JS.
  Credentials were already used server-side; serialise only the resulting data.\
"""


_VERIFIER_CONTRACT = """\
A static verifier checks each of these after `finish`; a violation fails the
step and costs a regeneration, unless the item says it is only a warning:
- A complete HTML document with an explicit `<body>`...`</body>`.
- `<meta name="viewport" content="width=device-width, initial-scale=1.0">`.
- No absolute URL in any `fetch()` or `new EventSource()` call, quoted or in
  a template literal, except a data file from {data_bases},
  and no data service in any script: no `ws://`/`wss://` address and no URL
  of an `api.` host or with an `/api/` or `/v1/`-style path on another host
  (a data service is called from the browser otherwise).
- No root-relative path in `src`, `href`, `fetch()` or `new EventSource()`
  (a value that starts with a single `/`, `/api/...` included): the page is
  served under a path prefix, in the app preview and once published, and
  such a path drops it, so the file, link or call fails. Use a relative
  path for files and links (`logo.png`, or the relative name listed under
  `## Attached files`); `https://`, `//`, `data:`, `blob:`, `#` and
  `mailto:` values are fine. Moving the same root-relative path into a JS
  string does not fix it.
- The global name `window.__antonCommentsLayer` is never used; the host app
  reserves it.
- Every opened `<script>` block must be closed with `</script>`.
- No HTML tag shown as text: escaped markup such as `&lt;div&gt;` outside
  `<pre>`, `<code>` or `<textarea>`.
- No universal `* { ... !important }` rule.
- Every `z-index` is 1000 or below.
- Significant block containers (`div`, `section`, `table`, `main`,
  `article`) carry stable `id` attributes — the host app attaches comments
  to them. A missing `id` is only a warning.
- A script from any host but `{library_base}`{more_scripts}, an external
  stylesheet other than a WEB FONTS one{more_styles}, or an external image{more_images} is only a
  warning, but the app preview does not load it: keep styles in `<style>`
  and embed images as `data:` URIs.\
"""

# The browser gate, one bullet per page kind: the html-app page is loaded
# from disk right after the static checks (`verify_frontend_live`), the
# fullstack page from its running backend after the launch
# (`verify_app_live`, S-02). Two texts because the html-app prompt must not
# speak of a fullstack app, and the failure it can see differs (a local file
# under file://, a URL of the page's own origin over http).
_BROWSER_GATE_HTML = """\
- Where a headless browser is available, the page is also loaded once right
  after these checks, on a deployment that supports it the way the app
  preview loads it: in a sandboxed frame under the preview's content security
  policy, at a desktop and a phone width. A console error, an uncaught
  exception, a
  crashed renderer, a request for a local file that does not exist, a load
  the preview's content security policy blocks, a separate file the page asks
  for (the preview serves only the page itself), a chart, map or canvas that
  stays blank, a loading message that still shows over a view that has
  drawn (hide or remove it once the view draws), text drawn over other
  text (a heading's second line over the subtitle, controls over a footer),
  or a page wider than the screen fails the step; a page with no
  visible text or elements is a warning. A library the check cannot load
  leaves the page unverified, which does not fail the step. A page with
  many findings gets the first ones listed and a count of more distinct
  problems: fix the listed ones first.\
"""

_BROWSER_GATE_SERVED = """\
- Where a headless browser is available, the page is also loaded once from
  its running backend after the launch: a console error, a crashed
  renderer, a request for a URL that failed (a missing asset in `static/`,
  a `fetch()` to a route the backend does not serve) or text drawn over
  other text fails the step; a page with no visible text or elements is a
  warning.\
"""


# The one helper every view goes through, here and, word for word, in the
# host's build-html-dashboard skill. Each view's own script registers its setup with
# `defineView`, and the page starts it by name with `runView`. A browser parses
# each `<script>` element as a whole, so a syntax error in one view's script
# stops only that script: its `defineView` never runs, and `runView` finds no
# setup under that name. A missing setup, a throw or a rejected promise stays
# in its view: the view shows a plain-text message and carries
# `data-view-failed`, which the render check reports as a blank view whatever
# the message says. The message names the view first in both channels:
# `console.error`, which the render check counts, and `reportError`, which
# fires the window `error` event the app preview's error list is built from.
# A `Map` keeps a view titled like an `Object` property ("constructor") from
# finding a setup it never registered. A title two scripts register fails
# every view under it, instead of drawing the second view's setup in both.
# `el` may be missing, and `fail` must not throw from inside the `catch`, or
# the error escapes the view.
VIEW_HELPER_JS = (
    "const viewSetups = new Map(); "
    "function defineView(name, setup) { viewSetups.set(name, viewSetups.has(name) ? () => { throw new Error('two scripts defined this view'); } : setup); } "
    "function runView(name, el) { const fail = (err) => { "
    "const why = err && err.message ? err.message : String(err); "
    "if (el) { el.setAttribute('data-view-failed', name); el.textContent = name + ' could not load.'; } "
    "console.error(name + ' failed: ' + why); "
    "if (typeof reportError === 'function') reportError(new Error(name + ': ' + why)); }; "
    "const setup = viewSetups.get(name); "
    "if (typeof setup !== 'function') { fail(new Error('no script defined this view')); return; } "
    "try { const done = setup(el); if (done && typeof done.then === 'function') done.catch(fail); } "
    "catch (err) { fail(err); } }"
)


# Follows either browser-gate bullet. The browser check counts console errors,
# so an error a view catches and only writes into the page never reaches it,
# and an expected failure that logs one fails a page that works.
_CAUGHT_ERRORS = """\
- Start every view through this one helper: each chart, map, globe or other
  view that runs setup code, on load or on its tab's first visit. Put the
  helper alone in the page's first inline `<script>`:
  `""" + VIEW_HELPER_JS + """`
  Give each view an inline `<script>` of its own that holds only its setup,
  registered under the view's title as the page shows it. Give each view a
  title no other view on the page uses: two scripts that register one title
  fail both views. The setup takes the view's element and may be `async`:
  `<script>defineView('Shipment map', (el) => { /* draw the map */ });</script>`.
  Declare nothing else at a view script's top level: every function and
  constant the view uses goes inside its setup. A page's scripts share one
  global scope, so two views' top-level `function render` silently swap, and
  one view draws the other's chart with no error.
  Shared code, such as the data and formatters, goes in scripts before the
  views'. The page's last script starts each view by its title once the
  page has parsed, on load or on its tab's first visit:
  `addEventListener('DOMContentLoaded', () => { runView('Shipment map', document.getElementById('world-map')); });`.
  A `<script type="module">` runs after every classic script, so a view it
  registers exists only by then. Keep the functions the page's HTML calls,
  such as a tab's `showPage`, outside that listener, where an `onclick`
  attribute finds them.
  The browser parses each `<script>` on its own, so a syntax error in one
  view's script stops only that view: it shows a plain-text message in its
  place, and every other view still draws. A view whose setup throws or
  whose promise rejects fails alone the same way. Never put two views' code
  in one script, and never pass a setup function to `runView`.
  Await or return every promise the setup starts, such as the atlas's
  `d3.json(...)`. Don't end it with a `.catch` of your own: the helper must
  see the failure to name and mark the view.
  Keep the helper as written: its `console.error` and `reportError` name the
  failed view to the browser check and to the preview's error list, and
  `data-view-failed` lets the check find the failed view whatever its
  message says. A view's own `try`/`catch` that only writes a message hides
  the error from the check. Log with `console.error` only a view that failed
  to draw. An expected failure stays silent or uses `console.warn`: the
  guarded storage helper the browser storage note below asks for catches a
  throw on every load in the preview frame, and a `console.error` there
  fails the check.\
"""


# Rules the verifier does not check, kept after the browser-gate bullet so the
# list above holds only what is checked.
_FRAME_NOTES = """\
Not checked by the verifier, but the page breaks inside the frame without them:
- BROWSER STORAGE (critical): `localStorage` / `sessionStorage` / `indexedDB`
  / `document.cookie` may be unavailable — the in-app preview runs the page
  in a sandboxed frame. Never touch them directly during top-level
  initialisation: a throw there aborts the script before any listener is
  bound, and the page renders with every control dead. Go through one
  guarded helper with an in-memory fallback.
- LINKS: the page runs inside a frame, in the app preview and on the
  published link alike. `target="_top"` and `target="_parent"` do not work;
  give a link to another artifact or an external site `target="_blank"`,
  or it opens inside the frame.\
"""


def _verifier_contract(*, served: bool) -> str:
    return "## Verifier contract\n" + _VERIFIER_CONTRACT + "\n" + (
        _BROWSER_GATE_SERVED if served else _BROWSER_GATE_HTML
    ) + "\n" + _CAUGHT_ERRORS + "\n\n" + _FRAME_NOTES


# ---------------------------------------------------------------------------
# Backend rules (fullstack types only)
# ---------------------------------------------------------------------------

_BACKEND_RULES = """\
BACKEND — `backend.py` (FastAPI, runs locally AND as AWS Lambda):

Use this canonical skeleton verbatim, add routes inside `# === API routes ===`:

```python
import argparse
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from mangum import Mangum

app = FastAPI()

# === Secrets ===
# Keys are the canonical DS_<ENGINE>_<NAME>__<FIELD> names from the
# `## Connected Data Sources` section. Locally each value comes from
# os.environ; in the cloud the shared runner overlays the decrypted values
# onto this dict before every request. READ a secret AT ITS POINT OF USE
# inside the route — never copy it into a module-level variable at import
# time. Leave SECRETS empty if the backend uses none.
SECRETS = {
    # "DS_POSTGRES_PROD_DB__PASSWORD": os.environ.get("DS_POSTGRES_PROD_DB__PASSWORD"),
}

# === API routes ===
@app.get("/api/health")
async def health():
    return {"status": "ok"}

@app.get("/api/hello")
async def hello():
    # Example secret use (read at point of use, not at import):
    #   pw = SECRETS["DS_POSTGRES_PROD_DB__PASSWORD"]
    return {"hello": "world"}

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

handler = Mangum(app, lifespan="off")

if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
```

CRITICAL RULES:
- Target Python >= 3.12 — that is the runtime the artifact is launched with.
- File MUST be named `backend.py`. The `handler` attribute MUST stay `handler`.
- ALL API endpoints MUST use the `/api/*` prefix (e.g. `/api/items`, `/api/search`).
  Never expose routes at the root — they collide with the `StaticFiles` mount.
- MUST expose a health-check endpoint `GET /api/health` returning
  `200 {"status": "ok"}`. The launcher uses it as the readiness probe.
- API routes MUST be registered BEFORE `app.mount("/", StaticFiles(...))`.
- Do NOT add `CORSMiddleware` or `Access-Control-*` headers. The page and its
  API share one origin locally, in the app preview and once published, so the
  app needs none, and `allow_origins=["*"]` lets any other page the user opens
  read the app's data. If the user asks for another site to call this API,
  allow that exact origin, never `*`.
- The backend MUST accept `--port` via argparse. NEVER hardcode a port.
- Keep `Mangum(app, lifespan="off")`. Required for Lambda cold-start.
- SECRETS: expose a module-level `SECRETS` dict keyed by the canonical
  `DS_<ENGINE>_<NAME>__<FIELD>` name, each entry initialised from
  `os.environ.get(...)`. Read a secret AT ITS POINT OF USE — `SECRETS["DS_..."]`
  inside the route — and NEVER hoist it into a module-level variable at import
  time: the import runs before the cloud overlay, so the value would be missed.
  If a credential-backed resource is needed (DB pool, API client), build it
  LAZILY on first request, never at module level.
- Use `async def` for I/O-bound routes (DB queries, external HTTP).
""" + LIVE_DATA_BACKEND + """- LOGGING: `print()` and `logging.getLogger(__name__).info(...)` work everywhere.
- DATA SOURCE CREDENTIALS: the user's connected data sources are exposed as
  environment variables named `DS_<ENGINE>_<NAME>__<FIELD>` (uppercase), e.g.
  `DS_POSTGRES_PROD_DB__HOST`, `DS_SHOPIFY_MAIN__CLIENT_SECRET`. Do NOT derive
  these names yourself — the `## Connected Data Sources` section below lists the
  full variable names verbatim (it writes the same pattern as
  `DS_<ENGINE_NAME>__<FIELD>`; both describe the names printed there). Copy them
  exactly. An invented `DS_*` key fails verification and cannot be recovered.
  If no such section is present, the backend must not read any `DS_*` variable.

`requirements.txt` — always include at minimum:
```
fastapi
mangum
uvicorn
```
Add any other packages the backend imports, one per line. Extras and version
specifiers are fine (`uvicorn[standard]`, `fastapi>=0.100`). Only simple
requirement lines are supported — `-r`, `-e`, `--index-url`, blank lines and
`#` comments are ignored by the installer.

DEPLOYMENT — why the SECRETS rules are shaped this way:
- LOCAL: `python backend.py --port=NNN`. uvicorn serves the app and the
  `static/` mount; secrets come from the `DS_*` env vars in SECRETS' defaults.
- CLOUD: a shared runner overlays the decrypted secrets onto `backend.SECRETS`
  and invokes `backend.handler` per request. The overlay happens AFTER import,
  which is exactly why an import-time copy of a secret is empty in the cloud.
  Statics are served separately, so the StaticFiles mount sits unused there.\
"""


# The ONE rule that differs between the two fullstack types. Selected by
# `stateless` in build_backend_system_prompt — never both, never neither.
_STATELESS_RULES = """\
LOCAL STATE — this app MUST NOT persist anything between requests:
- No local database (no sqlite), no local files used as storage, no on-disk
  caches, no module-level mutable store carried across requests (one
  exception: LIVE DATA's 10-30 s copy of an outside source's answer). In Lambda,
  module globals may or may not survive an invocation — never rely on them.
- Treat the filesystem as read-only and non-persistent. NEVER write into the
  artifact folder at runtime. If a request genuinely needs scratch space, use
  the OS temp dir via `tempfile` and treat it as ephemeral — gone the moment the
  request ends.
- Connecting to an EXTERNAL database or API to read/write data IS allowed — that
  is a data source, not local state. Open a fresh connection per request and do
  not cache results in memory across requests, beyond LIVE DATA's short copy.
- Do NOT import `anton_state` — the platform STATE store belongs to
  `fullstack-stateful-app` backends only; this app persists nothing of its own.\
"""

_STATEFUL_RULES = """\
DURABLE STATE — this app persists data through the platform `STATE` store:
- Declare a module-level `STATE = None` right after `SECRETS`. It mirrors
  SECRETS: in the cloud a shared runner overlays `{url, token}` (a short-lived
  capability for the trusted state broker) onto `backend.STATE` before each
  request; run locally the value stays `None` and the SDK falls back to a
  SQLite file next to `backend.py`. One code path serves both — never branch
  on the environment yourself.
- Build the store AT POINT OF USE, inside a route — NEVER at import time (the
  import runs before the cloud overlay, so a module-level store would bind to
  the wrong driver, exactly like an import-time SECRETS copy). Use this helper:
  ```python
  from anton_state import open_store, Collection
  _STATE_DIR = Path(__file__).resolve().parent

  def get_store():
      return open_store(
          state=STATE,
          manifest_path=str(_STATE_DIR / "state_manifest.json"),
          local_path=str(_STATE_DIR / ".anton_state.db"),
      )
  ```
- `anton_state` is an internal SDK injected at runtime. NEVER list `anton_state`
  in `requirements.txt` — it is not a published package, so the dependency
  install FAILS on it. The SDK needs pydantic v2, which the mandatory `fastapi`
  line already provides. `from anton_state import open_store` just works.
- STATE is a document/key-value store keyed by `(pk, sk)` — use it for LIGHT
  state: counters, settings, sessions, simple documents keyed by id. For HEAVY
  or relational needs (joins, transactions, analytics, large datasets) use an
  EXTERNAL database via a connected data source instead — do not force it
  into STATE.
- Write `state_manifest.json` into the artifact root, next to `backend.py`.
  It declares ONLY the key schema and the collection registry — never data
  fields — as one FLAT JSON object:
  ```json
  {"version": 1,
   "pk": {"name": "pk", "type": "S"},
   "sk": {"name": "sk", "type": "S"},
   "collections": ["todos", "counters"]}
  ```
  List EVERY `Collection(store, "<name>")` name used in the code under
  `collections`. Keys are strings (`"type": "S"`) in v1. Do NOT wrap the
  object in a DynamoDB-CreateTable shape (`entities`, `attributes`,
  `partition_key` — all fail validation) and do NOT declare item fields:
  values passed to `store.put({...})` need no schema entry.
- PREFER the `Collection` helper for light state — it manages the keys:
  ```python
  todos = Collection(get_store(), "todos")   # built inside the route
  await todos.put("id1", {"text": "buy milk"})
  item = await todos.get("id1")    # None if missing; an item written by put also carries pk, sk, _key, _v
  items = await todos.list()
  n = await Collection(get_store(), "counters").increment("visits", field="n")
  ```
  `Collection` stores its items under ITS OWN keys: `pk="_"` and
  `sk="<name>#<key>"`. For another partition pass `pk=` to EVERY method
  call, NEVER to the constructor (`TypeError`):
  `await votes.put("ann", {"option": "pizza"}, pk="poll1")`,
  `await votes.list(pk="poll1")`. Data written through a `Collection`
  is read back ONLY through the same `Collection` (`get`/`list`) — never
  with raw `store.get(...)`/`store.query(...)` on your own pk/sk, which
  finds nothing. Pick one style per piece of data and stick to it.
- CHANGE A STORED DOCUMENT by reading it, modifying it and putting it back
  with the `_v` it was read with. If another request wrote in between, the
  put raises `ConditionalCheckFailed` and writes nothing, instead of
  silently overwriting that write; answer 409. Handle a missing document
  first, and make sure some endpoint creates it, e.g. a "new game" route
  calling `await games.put("current", new_game(), if_not_exists=True)`
  (it raises `ConditionalCheckFailed` when a game already exists: catch it
  and answer 409); until then this route answers 404:
  ```python
  from fastapi import HTTPException
  from anton_state import ConditionalCheckFailed

  games = Collection(get_store(), "games")
  game = await games.get("current")
  if game is None:
      raise HTTPException(status_code=404, detail="no game")
  game["moves"].append(cell)
  try:
      await games.put("current", game, if_version=game["_v"])
  except ConditionalCheckFailed:
      raise HTTPException(status_code=409, detail="state changed, reload")
  ```
- SEED DATA (defaults, a fixed set of items): read first, and `put` with
  `if_not_exists=True` only what is missing. That `put` RAISES
  `ConditionalCheckFailed` when the item exists (it does NOT skip), so catch
  it too:
  ```python
  from anton_state import ConditionalCheckFailed

  async def load_slots():  # call it from every route that needs the slots
      slots = Collection(get_store(), "slots")
      items = await slots.list()
      have = {item.get("_key") for item in items}
      missing = [t for t in SLOT_TIMES if t not in have]
      for t in missing:
          try:
              await slots.put(t, {"time": t, "team": None}, if_not_exists=True)
          except ConditionalCheckFailed:
              pass  # another request created it first
      return await slots.list() if missing else items
  ```
  For one document use `get` instead of `list`. If users can delete seeded
  items, record in a separate document that seeding was done and check that
  instead, or the deleted items come back.
  `pass` is right ONLY for seeding. When creating the item IS a user's claim
  (a new booking, a taken name), answer 409 instead:
  `raise HTTPException(status_code=409, detail="already taken")`. An already
  seeded slot is booked by changing it with `if_version`, as above.
- Low-level `store` methods (all async; there is NO `scan()` and NO secondary
  indexes — `query` has no `index=` argument):
  * `await store.get(pk, sk=None)` → one item or `None`
  * `await store.put(item)` — the dict MUST include `pk` (and `sk` if the
    schema declares one); `_v` is set by the store, never set it yourself
  * `await store.delete(pk, sk=None)`
  * `await store.query(pk, *, sk_prefix=None, filters=None, limit=None)`
  * `await store.increment(pk, sk=None, *, field, by=1)` — atomic counter;
    never read-modify-write a counter by hand
  * `await store.update(pk, sk=None, *, set_fields=None, add_fields=None,
    if_version=None)` — atomic partial update
- An item that `increment`/`update` CREATES carries NO `pk`/`sk` attributes
  (and no `_key` via `Collection`): `query`/`list` return it without them,
  so a listing must never read the key from such items. When a listing needs
  the key, keep it as a plain field in the same atomic call —
  `await store.update("counts", option, set_fields={"option": option},
  add_fields={"count": 1})`. Never `put` a counter item before each
  increment: `put` replaces the whole item and resets the count.
- DESIGN KEYS AROUND ACCESS PATTERNS: every "list" endpoint must map to ONE
  `query(pk=...)` call (or `Collection.list()`). Never call the store in a
  loop to assemble a listing.
- Do NOT wrap a STATE mutation (`put`/`delete`/`increment`/`update`) in your
  own retry loop: on a timeout the outcome is unknown and a retry can
  double-apply — surface the error instead.
- Never keep state ONLY in module-level Python variables, and never invent
  your own on-disk persistence (sqlite files, JSON files in the artifact
  folder): the STATE store is the single durable layer, working both locally
  and in AWS Lambda.\
"""


# ---------------------------------------------------------------------------
# Frontend rules for fullstack types
# ---------------------------------------------------------------------------

_FRONTEND_RULES = """\
Four of these are verifier checks as well: a page without the api-base meta
tag, one that calls the backend outside `/api/*`, one that calls it with a
root-relative path instead of `api()`, or one whose `fetch()` names a path
`openapi.json` does not define, fails the step.

- Single self-contained HTML file: your own CSS in `<style>`, your own JS in
  inline `<script>` elements, each view's code in a script of its own (see
  the verifier contract). The only external resources are the CDN scripts
  named in the design rules (Tailwind, ECharts) and, for a map or globe, the
  recipe packages and world atlas named there, plus the WEB FONTS
  stylesheets{data_files}.
- Include the api-base meta tag in `<head>`:
  ```html
  <meta name="api-base" content="">
  ```
  Empty `content` is the local default: `api('/api/items')` is then
  `/api/items` on the same FastAPI process. The publisher and the host
  rewrite it.
- Read the meta tag ONCE at startup and use the `api()` helper everywhere:
  ```js
  const API_BASE = document.querySelector('meta[name="api-base"]')?.content || "";
  const api = (path) => `${API_BASE}${path}`;
  // usage: fetch(api('/api/items'))
  ```
- API addresses go ONLY through `api()`, with the path's leading `/` kept:
  `api('/api/items')`. When one is needed in an attribute (a download link,
  an `<img>`), set it from JS: `a.href = api('/api/export')`. Never write
  `href="/api/export"` in the markup: a root-relative path fails the step
  (see the verifier contract).
- NEVER hardcode the backend's address in the source.
- Call ALL backend endpoints under the `/api/*` prefix. Never use bare paths.
- Call ONLY the paths listed under `## API Specification`, spelled as the
  document spells them; a `fetch()` to a path `openapi.json` does not define
  fails the step.
- `static/` is the ONLY folder the backend serves. ANY additional frontend asset
  (separate CSS, JS, images, fonts, large data payloads) MUST live under
  `static/` too — never at the artifact root, or it will 404 at runtime.
  The page itself is in `static/`, so reference such a file by its name
  there: `app.js`, not `static/app.js` or `/static/app.js`.\
""" + "\n" + LIVE_DATA_POLLING


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------

# The entry-point filename for an html-app whose `create_artifact` call set no
# `primary`. `index.html`, not the tool's dashboard-era "dashboard.html": it is
# what a browser, a static host and a reader expect.
HTML_APP_DEFAULT_PRIMARY = "index.html"


# ---------------------------------------------------------------------------
# html-app generator prompt (`generate_frontend`, non-fullstack branch)
#
# Ordered the way the model needs it: the task and its done-criterion first,
# then what the kickoff message carries, then the workflow, and only then the
# mechanics. Each rule is stated once. The section names below quote the
# headings `_spec_context` actually renders, so the model is never pointed at
# a section that does not exist in its input.
# ---------------------------------------------------------------------------

_GEN_HTML_INPUTS = """\
## What you receive
The user message carries these sections, in this order (some may be absent):
- `## Product requirements` (prd.md) — written from the latest brief.
  This is the authoritative source; where anything else disagrees with it,
  the PRD wins. It ends at `{prd_footer}`.
- `## Brief` — only when there is no PRD: the request as the calling agent
  understood it.
- `## Data` — scratchpad cells already run earlier in this pipeline: pad
  name, code, printed output. The schema and samples you need are here.
- `### Sources read from the web` — notes and quotes from web pages, when the
  task used any.
- `## Attached files` — files the user provided, when any: assets already
  copied next to the page (reference them by the relative name listed) and
  data files whose content arrived as `## Data`.
- `## Technical specification` — `spec.md`: insights and implementation notes
  that complement the PRD rather than repeat it.
- `## Progress journal` — one line per pipeline step done so far.\
"""

# Appended for the fullstack frontend: `build_frontend_kickoff` renders this
# section after the shared context.
_GEN_API_SPEC_INPUT = """\
- `## API Specification` — the backend's `openapi.json`, generated just
  before this step: the exact paths and response shapes {consumer}.\
"""


def _gen_html_inputs(*, fullstack: bool = False, backend: bool = False) -> str:
    text = _GEN_HTML_INPUTS.format(prd_footer=PRD_SECTION_FOOTER)
    if not fullstack:
        return text
    consumer = "your routes must serve" if backend else "your `fetch` calls must match"
    return text + "\n" + _GEN_API_SPEC_INPUT.format(consumer=consumer)


def _gen_html_task(target: str, *, fullstack: bool = False) -> str:
    if fullstack:
        body = f"""\
Produce ONE self-contained HTML file named exactly `{target}`: the
complete frontend of a fullstack app. Inline your own CSS and all JS, each
view's code in a `<script>` of its own as the verifier contract says; the
only external resources allowed are the Tailwind and ECharts `<script>` tags
from the CDNs named in the design rules and, for a map or globe, the recipe
packages and world atlas named there, plus the WEB FONTS stylesheets{{data_files}}. The backend is generated in parallel
and serves the endpoints listed under `## API Specification`: take exact
paths and response shapes from there and call every one of them through the
`api()` helper (see Fullstack rules). Embed no data — the page fetches it
from the backend at run time — except the snapshot of a live view (LIVE DATA
in the design rules): the data handed over under known data, embedded as the
view's first state so it shows numbers before the first answer and in a
preview that has no backend. The only local files the page may reference
are the assets listed under `## Attached files`, already in `static/`, by
the relative name given there."""
    else:
        body = f"""\
Produce ONE self-contained HTML file named exactly `{target}`, at the root
of the artifact folder. Inline your own CSS and all JS, each view's code in a
`<script>` of its own as the verifier contract says, and embed all data in
the file. Do not reference any other file of the artifact, except the assets
listed under `## Attached files`, by the relative name given there in quotes
(`<img src="logo.png">`): once you have written the page, the pipeline
replaces each such reference with the asset itself as a `data:` URI, since
the app preview shows only the page. The only external resources allowed
are the Tailwind and ECharts `<script>` tags from the CDNs named in the
design rules and, for a map or globe, the recipe packages and world atlas
named there, plus the WEB FONTS stylesheets{{data_files}}."""
    return f"""\
You are a single-purpose worker inside an artifact-generation pipeline. This
step is `generate_frontend`.

## Your task
{body}

You are done when the file is written and closed (`</body></html>`) and you
have called `finish(summary="<one line>")`. A deterministic verifier then
checks the file; on failure you get another attempt with the exact errors.
Checking your own output is NOT part of the job.\
"""


PROJECT_RULES_HEADER = "## Project rules (follow, don't display)"

# Said in both sections: the fixed blocks before them name one chart library,
# a dark theme and the only scripts a page loads, and a project's rule or
# skill asking otherwise must not be left for the model to weigh.
OVER_DEFAULTS = (
    "Where they ask for something other than this prompt's defaults, such as "
    "a chart library, colours, fonts or layout, they win over those defaults; "
    "the checks on what this step writes still apply."
)


def project_rules_section(anton_md: str) -> str:
    """The project's anton.md as a system-prompt section, or "" when blank.

    A system-prompt section on purpose, never kickoff content: rules that
    reached the page writer only inside the brief or the PRD were read as
    content and printed on the page as text.
    """
    text = anton_md.strip()
    if not text:
        return ""
    return (
        f"{PROJECT_RULES_HEADER}\n"
        "The project's own instructions, written by its users in "
        "`.anton/anton.md`. Follow "
        f"them in everything this step produces. {OVER_DEFAULTS} They are "
        "instructions to you, not content: do what they ask, but never print, quote or "
        "summarize the rules themselves on the page, in a file, or in text "
        "the user sees.\n\n"
        f"{text}"
    )


ARTIFACT_SKILLS_HEADER = "## Artifact skills (follow, don't display)"


def artifact_skills_section(skills: "list[Skill]") -> str:
    """The skills marked for artifact builds as one system-prompt section,
    or "" when there are none. Each body sits under its label."""
    bodies = [
        f"### {skill.label}\n{skill.declarative_md.strip()}"
        for skill in skills
        if skill.declarative_md.strip()
    ]
    if not bodies:
        return ""
    return (
        f"{ARTIFACT_SKILLS_HEADER}\n"
        "Skills this project marked for every artifact build. Follow them in "
        f"everything this step produces, as you would the project rules. {OVER_DEFAULTS} "
        "Do what they ask, but never print, quote or summarize the skills "
        "themselves on the page, in a file, or in text the user sees.\n\n"
        + "\n\n".join(bodies)
    )


def with_project_rules(system: str, project_rules: str) -> str:
    """`system` with the run's `Project rules` section at its end, if any."""
    return f"{system}\n\n{project_rules}" if project_rules else system


def _ui_language(user_language: str, *, backend: bool = False) -> str:
    """The page's language, by name. Last in the system prompt: the blocks
    before it are the same for every run, so they stay one shared prefix."""
    language = language_name(user_language)
    if backend:
        return (
            "## UI language\n"
            f"Text the backend returns for the page to show (error messages, "
            f"labels, seeded records) is in {language} unless the PRD or the "
            "brief asks for another language for the page."
        )
    return (
        "## UI language\n"
        f"Write the UI text in {language} unless the PRD or the brief asks "
        "for another language for the page, and set the `<html lang>` "
        "attribute to the language of the UI text."
    )


def _gen_html_workflow(target: str, *, fullstack: bool = False) -> str:
    if fullstack:
        data_step = """\
2. Data: none to embed — the page fetches it from the backend. A scratchpad
   cell is warranted only when the API Specification leaves a response
   shape unclear and `## Data` holds no sample of it; otherwise skip."""
    else:
        data_step = """\
2. Data, only if needed: when the dataset to embed is not already printed
   under `## Data` in a usable shape, run ONE scratchpad cell that
   aggregates it and prints it as JSON (a dashboard almost never needs raw
   rows). Skip this step when the data is already visible or the artifact
   needs none."""
    return f"""\
## Workflow
A typical run takes one or two rounds.
1. Read the PRD, `## Data` and the specification. Plan the page.
{data_step}
3. Write the whole file in one reply: one
   `write_file(path="{target}", content=...)` call — see Output protocol.
4. Call `finish`. Do not read the file back and do not run checks.\
"""


_HTML_BODY_EXAMPLE = """\
<!DOCTYPE html>
<html lang="…">
…the entire file…
</html>"""

_PYTHON_BODY_EXAMPLE = """\
import argparse
…the entire file…
    uvicorn.run(app, host="127.0.0.1", port=args.port)"""


def _gen_html_output_protocol(target: str, example: str = _HTML_BODY_EXAMPLE) -> str:
    return f"""\
## Output protocol
A file is written with ONE `write_file` call whose `content` argument is the
complete file text (or, when splitting, one part — see Size and splitting),
written verbatim:

write_file(path="{target}", content=<the entire file>)

`content` starts and ends like this:

{example}

Rules:
- `content` is the file itself: no Markdown fences, no prose before or after.
- All paths are relative to the artifact root. Never write outside it.\
"""


def _gen_size_rules(last_part_rule: str) -> str:
    return f"""\
### Size and splitting
One reply holds about {REPLY_BODY_CHARS:,} characters of file content. Almost
every artifact fits, so the default is the whole file in a single `write_file`
call with `mode="w"`. Split ONLY a file that will clearly exceed it:
- Each part costs a round; splitting a file that would have fit wastes it.
- Continue exactly where the file now ends and append with `mode="a"`.
  The `write_file` result reports the characters added,
  the lines this part occupies and the file's new totals, so you know where
  the part landed without reading.
- If a reply is cut off, nothing is written and the tool result tells you
  what to send next. Follow it; never re-emit the whole file to "fix"
  something.
- {last_part_rule}\
"""


_GEN_SIZE_RULES = _gen_size_rules(
    "The last part must close every open tag, `</body></html>` included."
)
_GEN_SIZE_RULES_PYTHON = _gen_size_rules(
    "The last part must leave the module complete: every block closed, "
    "`handler = Mangum(...)` and the `__main__` block at the end."
)


_GEN_TOOLS = """\
## Tools
- `scratchpad(action="exec", name="<pad>", code=...)` — a persistent Python
  pad; needed only for step 2 of the workflow. Reuse the pad named in
  `## Data`; NEVER create a scratchpad with a new name — it is an empty,
  isolated environment and the call may be rejected. Provide
  `one_line_description` and `estimated_execution_time_seconds` on every
  `exec`. The namespace starts clean: put every import at the top of the
  cell. A cell has a hard 120-second timeout; on timeout all state is lost,
  so keep cells small. Always `print(...)` what you want to see. Data-source
  credentials are environment variables `DS_<ENGINE>_<NAME>__<FIELD>`; read
  them from `os.environ`, never from `data_vault` files. If a cell fails the
  same way twice, change strategy instead of re-running it.
- `write_file(path, content, mode="w"|"a")` — writes `content` to the file.
- `read_text_file(path, start_line?, end_line?)` — read a file you wrote,
  only when you must see it to keep writing; never to check finished work.
  `path` is relative to the artifact folder. To see where your last part
  ended, read the end: `start_line=-20`. To see one section, pass its line
  range; `write_file` reports the lines each part occupies. `end_line=-1`
  pulls the whole file into your context and keeps it there for every
  remaining round.
- `finish(summary)` — call exactly once, after the file is written.

Python → JS: if you ever build file text inside a scratchpad cell, escape
sequences resolve in Python first, so `'\\n'` breaks a JS string literal; use
raw strings. Writing the text directly in `content` avoids this.\
"""


def build_subagent_system_prompt(
    artifact_path: Path,
    *,
    primary: str | None = None,
    user_language: str = "",
    project_rules: str = "",
    artifact_skills: str = "",
    recalled_preferences: str = "",
    stated_preferences: str = "",
    presentation: bool = False,
    design: str = "",
    policy: PreviewPolicy = DEFAULT,
) -> str:
    """System prompt for the single-generator path — the `html-app` page.

    `presentation` adds the deck mechanics to the static rules, so every
    deck's build shares one cached prefix and no other build pays for them
    (`presentation_guidance.is_presentation_request`). `design` is the
    BRAND block and the STYLE section (`styles.render`), after the marker.

    Serves one artifact type, so it takes none: `orchestrator._gen_verify_frontend`
    calls this only in its non-fullstack branch, and fullstack generation uses
    `build_backend_system_prompt` / `build_frontend_system_prompt`. The type
    switch and its "unsupported" stub that used to sit here served no caller
    (I-09).

    `primary` is the filename the artifact was registered with. It may be None
    (`Artifact.primary: str | None`, `artifacts/models.py:153`) — then the shared
    default applies, the same one the orchestrator's cleanup step uses, so the
    two never disagree about which file is the entry point.

    `recalled_preferences` is the text the conversation recalled from memory
    (`GenState.recalled_preferences`) and `stated_preferences` the calling
    agent's (`GenState.user_preferences`), rendered together by
    `recalled_preferences_section`.
    """
    target = primary or HTML_APP_DEFAULT_PRIMARY
    # `artifact_path` is deliberately not quoted: every path the model writes
    # is relative to the artifact root, and an absolute path in the prompt is
    # only something to misuse. The parameter stays for signature stability.
    static = [
        _gen_html_task(target),
        _gen_html_inputs(),
        _gen_html_workflow(target),
        _gen_html_output_protocol(target),
        _GEN_SIZE_RULES,
        _verifier_contract(served=False),
        "## Design rules\n" + _DESIGN_RULES + "\n" + LIVE_DATA_PAGE,
        _GEN_TOOLS,
        ("## Slide presentation\n" + PRESENTATION_GUIDANCE) if presentation else "",
    ]
    return with_session_context(
        fill_hosts("\n\n".join(part for part in static if part), policy),
        project_rules, artifact_skills, design,
        recalled_preferences_section(recalled_preferences, stated_preferences), _ui_language(user_language),
    )


def _kickoff_closing(*, fullstack: bool) -> str:
    data_clause = (
        "the page fetches its data from the backend, so a scratchpad cell is "
        "warranted only for a response shape the API Specification leaves "
        "unclear"
        if fullstack
        else "run a scratchpad cell only if the data to embed is not already "
        "usable under `## Data`"
    )
    return (
        "Read the sections above, then follow the workflow from your "
        f"instructions: {data_clause}; write the file with one "
        "`write_file(path, content)` call; then call `finish`."
    )


def build_user_kickoff(context: str) -> str:
    # The context renders its own section headers (`## Product requirements`,
    # or `## Brief` when there is no PRD) — see `orchestrator._spec_context`.
    return "\n\n".join([context.strip(), _kickoff_closing(fullstack=False)])


# ---------------------------------------------------------------------------
# API spec generation (planning call, no tools)
#
# Like `make_tech_spec`, the step's rules travel in the step message: on the
# hot path the node continues the shared history under the pipeline system
# prompt, so a system prompt of its own is never seen there. Rules kept only
# in `_API_SPEC_SYSTEM` produced a fenced OpenAPI 3.0 document with tags,
# header schemas and two examples per operation — 4 000 characters for one
# endpoint — plus the PRD and spec.md restated although both were already in
# the history as the model's own replies.
# ---------------------------------------------------------------------------

_API_SPEC_STATELESS = (
    "## Stateless constraint\n"
    "The backend implementing this spec MUST NOT persist any state between "
    "requests: no local storage (sqlite, local files, on-disk caches) and no "
    "in-memory store carried across requests (a 10-30 s copy of an outside "
    "source's answer for a polled live view is the one exception). Connecting to an EXTERNAL "
    "database or API to read/write data IS allowed. Design endpoints "
    "accordingly — do NOT assume server-side sessions or mutable persisted "
    "collections."
)

_API_SPEC_STATEFUL = (
    "## Durable state constraint\n"
    "The backend implementing this spec persists its own data through the "
    "platform STATE store — a document/key-value store keyed by "
    "(partition key, sort key), organised into named collections. It has "
    "NO scan operation and NO secondary indexes, so design every listing "
    "endpoint to map onto ONE partition-key query (one collection = one "
    "listing); an endpoint that would need to read \"everything across "
    "partitions\" cannot be implemented. Counters must be served by an "
    "atomic increment, not read-modify-write. Keep the stored shapes to "
    "LIGHT state: settings, sessions, counters, simple documents keyed by "
    "id. If the requirements need joins, transactions or analytics over "
    "large data, design those endpoints against an EXTERNAL connected "
    "database instead of the STATE store."
)


def build_api_spec_instruction(*, stateless: bool) -> str:
    """The step message for `make_api_spec`, complete in itself.

    On the hot path this is the ONLY step-specific text the model sees;
    `build_api_spec_prompt` prepends the assembled context for the cold
    start, where there is no history to have seen it.
    """
    return (
        "## Your task\n"
        "Write the API contract (`openapi.json`) that the backend and frontend "
        "generators build from, independently and in parallel. Do not call any "
        "tool. Reply with ONE OpenAPI 3.1 JSON document and nothing else: no "
        "markdown fence, no preamble, no commentary.\n\n"
        "## Content\n"
        "- The endpoints are the ones `spec.md` lists under `## Backend`: "
        "formalise exactly those, every path under `/api/...` spelled exactly "
        "as `spec.md` writes it — same segments, same parameter names; add "
        "none, drop none, rename none (the paths are checked against "
        "`spec.md` and a document that differs is sent back). Where `spec.md` "
        "lists none, derive them from the PRD's functional requirements. "
        "`/api/health` is added by the backend generator on its own and may "
        "be left out.\n"
        "- This document is the ONLY place the request and response shapes "
        "live: `spec.md` names the endpoints, you decide their fields. Give "
        "each operation the fields the PRD's requirements and the frontend "
        "behaviour in `spec.md` need — no more — with the format of every "
        "value fixed (a string's pattern in words, a number's unit).\n"
        "- For every operation: a one-line `summary`, its path/query "
        "`parameters`, a `requestBody` schema for POST/PUT/PATCH, the `200` "
        "response schema, and any non-200 status the frontend must handle.\n"
        "- A response `example` only where the requirements carry `### Sample` "
        "data for that operation — taken from there, one at most; no invented "
        "examples anywhere else.\n"
        "- Compact: no `tags`, no `info.description`, no header schemas, no "
        "per-field `pattern` or `example` where the type already says it. A "
        "`description` only where the name and type do not already say it, "
        "and then one short clause, not a sentence. No prose the generators "
        "do not need: every line is context both generators carry on every "
        "round.\n\n"
        + (_API_SPEC_STATELESS if stateless else _API_SPEC_STATEFUL)
        + "\n\nWrite the OpenAPI JSON document now."
    )


def build_api_spec_prompt(
    context: str,
    *,
    stateless: bool = False,
    project_rules: str = "",
) -> tuple[str, str]:
    """Cold-start form: the assembled context plus the same instruction the
    hot path sends, so both paths ask for the same document."""
    system = with_project_rules(
        _DATA_CONTEXT_HEADER
        + "You are the `make_api_spec` node. Your document is saved to "
        "`openapi.json` and handed to the backend and frontend generators "
        "next to the material below; the instruction at the end of the user "
        "message says what goes into it.",
        project_rules,
    )
    user = "## Requirements\n" + context.strip() + "\n\n" + build_api_spec_instruction(
        stateless=stateless
    )
    return system, user


# ---------------------------------------------------------------------------
# Backend-only system prompt and kickoff (parallel fullstack-stateful-app)
# ---------------------------------------------------------------------------

def _gen_backend_task(*, stateless: bool) -> str:
    if stateless:
        files = """\
Produce exactly two files, one per reply, in this order:
1. `backend.py` — the FastAPI backend implementing every operation of the
   `## API Specification` you receive, exactly as specified: paths, methods,
   request and response shapes.
2. `requirements.txt` — every package `backend.py` imports, one per line."""
    else:
        files = """\
Produce exactly three files, one per reply, in this order:
1. `backend.py` — the FastAPI backend implementing every operation of the
   `## API Specification` you receive, exactly as specified: paths, methods,
   request and response shapes.
2. `state_manifest.json` — the STATE key schema and collection registry (see
   the State rules).
3. `requirements.txt` — every package `backend.py` imports, one per line."""
    return f"""\
You are a single-purpose worker inside an artifact-generation pipeline. This
step is `generate_backend`.

## Your task
{files}
The frontend is generated in parallel from the same specification and calls
exactly what it says, so the backend must serve exactly that — nothing
renamed, nothing added, nothing left out.

You are done when every file is written and you have called
`finish(summary="<one line>")`. A deterministic verifier then installs the
requirements, imports the module and checks it; on failure you get another
attempt with the exact errors. Checking your own output is NOT part of the
job.\
"""


def _gen_backend_workflow(*, stateless: bool) -> str:
    if stateless:
        tail = """\
4. Write `requirements.txt` in its own reply.
5. Call `finish`. Do not read the files back and do not run checks."""
        rounds = "three rounds"
    else:
        tail = """\
4. Write `state_manifest.json` in its own reply.
5. Write `requirements.txt` in its own reply.
6. Call `finish`. Do not read the files back and do not run checks."""
        rounds = "four rounds"
    return f"""\
## Workflow
A typical run takes {rounds}: one file per reply, then `finish`.
1. Read the PRD, the specification and `## API Specification`. Plan the
   routes.
2. Data, only if needed: when `## Data` shows a source the backend queries
   and its schema or a sample is unclear, run ONE scratchpad cell against
   it. Skip this step when the backend reads no external data.
3. Write `backend.py` in one reply: the canonical skeleton from the Backend
   rules with your routes inside `# === API routes ===` — see Output
   protocol. The tool result then asks for the next file.
{tail}\
"""


def _gen_backend_verifier_contract(*, stateless: bool) -> str:
    state_rule = (
        "- `anton_state` is not imported: this app persists nothing of its own."
        if stateless
        else "- A module-level `STATE = None` slot, a valid `state_manifest.json` "
        "next to `backend.py`, and no STATE store built at import time."
    )
    return f"""\
## Verifier contract
After `finish`, `requirements.txt` is installed into the launch venv and
`backend.py` is compiled and imported there; each of these fails the step
and costs a regeneration:
- The module imports without error and defines `app` as a FastAPI instance
  and `handler = Mangum(app, lifespan="off")`.
- A module-level `SECRETS` dict exists, and no secret is copied into a
  module-level variable at import time — read `SECRETS[...]` at point of use.
- Every route lives under `/api/*` and `GET /api/health` exists; a route at
  the root fails the step.
- Every operation of `openapi.json` has a route with the same method and
  path segments (parameter names may differ); a missing one fails the step,
  a route the document does not list is reported as a warning.
- `requirements.txt` lists `fastapi`, `mangum` and `uvicorn`, and never
  `anton_state`.
- Every `DS_*` key the code reads names a connection listed under
  `## Connected Data Sources`; an invented key fails the step and cannot be
  recovered.
{state_rule}\
"""


_NO_DATASOURCES_NOTE = (
    f"{DATASOURCES_HEADER}\n"
    "None are used by this artifact: leave `SECRETS` empty and read no `DS_*`\n"
    "variable."
)


def _datasource_section(
    catalog: "DatasourceCatalog | None",
    declared_sources: list[str] | tuple[str, ...],
    data_notes: str,
) -> str:
    """The `## Connected Data Sources` section for the backend prompt.

    The full catalog lists every connection the user has, whether or not the
    artifact reads it — seen live: two databases with ten `DS_*` names went
    into a backend whose spec said "no external data". The gathering step
    records which sources the artifact
    uses (`data_sources` → `state.declared_sources`), so:
    - no declared source and no `DS_*` in the gathered data → a one-line note
      instead of the catalog;
    - declared sources naming (by slug, label, engine id or engine name) some
      of the connections → the catalog rendered for only those connections,
      with only their engines' usage notes;
    - declared sources matching nothing → the full catalog, since the names
      are free text ("orders table") and a wrong drop would cost a
      regeneration that the full catalog never does.
    """
    if catalog is None or not catalog.connections:
        return ""
    declared = [str(d).lower() for d in declared_sources if str(d).strip()]
    if not declared:
        # Gathered cells that read a `DS_*` variable are evidence of a source
        # the model forgot to declare: keep the catalog then.
        return catalog.render().strip() if "DS_" in data_notes else _NO_DATASOURCES_NOTE
    kept = [c.slug for c in catalog.connections if is_declared(c, declared)]
    return catalog.render(kept or None).strip()


def is_declared(connection: "CatalogConnection", declared: list[str]) -> bool:
    """Whether a lowercased declared source names `connection`: its slug,
    label, engine id or engine name occurs in it."""
    names = (
        connection.slug,
        connection.label.strip("\"'"),
        connection.engine,
        connection.engine_name,
    )
    # Shorter names would match inside unrelated words.
    tokens = [n.lower() for n in names if len(n) >= 3]
    return any(tok in d for d in declared for tok in tokens)


# A live app's backend runs in an app slot that installs nothing, so the
# verifier checks only that each package the file names is installed here.
_LIVE_APP_PACKAGES = (
    "## Live app packages\n"
    "This app runs as a live app, in an app slot that installs nothing: it runs only the "
    "packages already installed here, `fastapi`, `mangum` and `uvicorn` among them. So "
    "`requirements.txt` is not installed. A package it names that isn't installed here "
    "fails the step, and `fastapi`, `mangum` and `uvicorn` need no line."
)


def build_backend_system_prompt(
    artifact_path: Path,
    *,
    stateless: bool = False,
    datasources: "DatasourceCatalog | None" = None,
    declared_sources: list[str] | tuple[str, ...] = (),
    data_notes: str = "",
    user_language: str = "",
    live_app: bool = False,
    project_rules: str = "",
    artifact_skills: str = "",
) -> str:
    """System prompt for `generate_backend`.

    Same skeleton as the two frontend prompts (task → inputs → workflow →
    output protocol → size → verifier contract → rules → tools), and only
    the declared data sources. `artifact_path` is not quoted: every path the
    model writes is relative to the artifact root.
    """
    target = "backend.py"
    contract = _gen_backend_verifier_contract(stateless=stateless)
    parts = [
        _gen_backend_task(stateless=stateless),
        _gen_html_inputs(fullstack=True, backend=True),
        _gen_backend_workflow(stateless=stateless),
        _gen_html_output_protocol(target, example=_PYTHON_BODY_EXAMPLE),
        _GEN_SIZE_RULES_PYTHON,
        contract,
        "## Backend rules\n" + _BACKEND_RULES,
        "## State rules\n" + (_STATELESS_RULES if stateless else _STATEFUL_RULES),
    ]
    if live_app:
        # Right after the contract, whose requirements line it replaces.
        # Without live apps the prompt is as it was, byte for byte.
        parts.insert(parts.index(contract) + 1, _LIVE_APP_PACKAGES)
    section = _datasource_section(datasources, declared_sources, data_notes)
    if section:
        parts.append(section)
    parts.append(_GEN_TOOLS)
    parts.extend(p for p in (project_rules, artifact_skills) if p)
    parts.append(_ui_language(user_language, backend=True))
    return "\n\n".join(parts)


def _compact_api_spec(api_spec: str) -> str:
    """The contract as ONE line of JSON for the kickoff.

    `openapi.json` is written indented for people; the generators read the
    same document as prose, and the indentation is dead weight on every
    round of both of them — measured live: 35.8 KB
    indented against 11.7 KB compact, i.e. ~6k tokens per generator per
    round. Text that is not JSON is passed through unchanged.
    """
    try:
        return json.dumps(json.loads(api_spec), ensure_ascii=False)
    except (TypeError, ValueError):
        return api_spec


def build_backend_kickoff(
    context: str,
    api_spec: str,
) -> str:
    parts = [context.strip()]
    parts.append("## API Specification\n" + _compact_api_spec(api_spec))
    parts.append(
        "Read the sections above, then follow the workflow from your "
        "instructions: a scratchpad cell only when `## Data` shows a source "
        "the backend queries and its shape is unclear; write `backend.py` "
        "first, with one `write_file(path=\"backend.py\", content=...)` "
        "call — the tool result then asks for the next file; then call "
        "`finish`."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Fullstack frontend (`static/index.html`) — system prompt and kickoff
#
# Built from the same blocks as the html-app prompt, in the same order, with
# the fullstack-only material in two places: the task paragraph and a
# `## Fullstack rules` section. One set of blocks, so every protocol fix is
# made once and both pages get the same workflow, input map and UI-language
# rule.
# ---------------------------------------------------------------------------

FULLSTACK_FRONTEND_TARGET = "static/index.html"


def _only_from(hosts: tuple[str, ...]) -> str:
    return "only from " + (" or ".join(f"`https://{h}`" for h in hosts) if hosts else "the page itself")


# A live app's page opens at its own address, whose content security policy
# loads scripts only from its script hosts, so the verifier fails any other script.
def _live_app_scripts(policy: PreviewPolicy) -> str:
    page = policy.live_app
    if page.style_hosts == page.script_hosts:
        scripts = f"scripts and stylesheets {_only_from(page.script_hosts)}"
    else:
        scripts = f"scripts {_only_from(page.script_hosts)}, stylesheets {_only_from(page.style_hosts)}"
    return (
        "## Live app scripts\n"
        f"This app runs as a live app, whose content security policy loads {scripts}, "
        "fonts only from the page itself and the WEB FONTS packages there, "
        f"and images {_only_from(page.img_hosts)}. A script from any other host, or one "
        f"written as `//{page.script_hosts[0]}/...`, fails the step instead of warning, "
        "in a `<script src>`, an import or an import map alike: load every library as "
        f"`{page.library_base}<package>@<version>/...`."
    )


def build_frontend_system_prompt(
    artifact_path: Path,
    *,
    live_app: bool = False,
    user_language: str = "",
    project_rules: str = "",
    artifact_skills: str = "",
    recalled_preferences: str = "",
    stated_preferences: str = "",
    design: str = "",
    policy: PreviewPolicy = DEFAULT,
) -> str:
    # `artifact_path` is not quoted, for the same reason as in the html-app
    # builder: every path the model writes is relative to the artifact root.
    target = FULLSTACK_FRONTEND_TARGET
    contract = fill_hosts(_verifier_contract(served=True), policy, live_app=live_app)
    sections = [
        *(fill_hosts(part, policy, live_app=live_app) for part in (
            _gen_html_task(target, fullstack=True),
            _gen_html_inputs(fullstack=True),
            _gen_html_workflow(target, fullstack=True),
            _gen_html_output_protocol(target),
            _GEN_SIZE_RULES,
        )),
        contract,
        fill_hosts("## Fullstack rules\n" + _FRONTEND_RULES, policy, live_app=live_app),
        fill_hosts("## Design rules\n" + _DESIGN_RULES, policy, live_app=live_app),
        _GEN_TOOLS,
    ]
    if live_app:
        # Right after the contract it tightens. Without live apps the prompt
        # is as it was, byte for byte.
        sections.insert(sections.index(contract) + 1, _live_app_scripts(policy))
    return with_session_context(
        "\n\n".join(sections), project_rules, artifact_skills, design,
        recalled_preferences_section(recalled_preferences, stated_preferences), _ui_language(user_language),
    )


def build_frontend_kickoff(
    context: str,
    api_spec: str,
) -> str:
    parts = [context.strip()]
    parts.append(
        "## API Specification\n"
        "(Call these endpoints with `fetch(api('/api/...'))` — "
        "the backend serves them.)\n\n"
        + _compact_api_spec(api_spec)
    )
    parts.append(_kickoff_closing(fullstack=True))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Data-phase prompts (decisions + fetch loop)
# ---------------------------------------------------------------------------

_DATA_CONTEXT_HEADER = (
    "You are one step of a strict artifact-generation state machine. The full "
    "pipeline is this graph:\n\n"
    f"{FSM_DIGRAPH}\n"
)


PRD_SECTION_HEADER = (
    "## Product requirements (prd.md — written from the latest brief; "
    "this is the authoritative requirements source)"
)
PRD_SECTION_FOOTER = "--- end of prd.md ---"


def prd_section(state) -> str:
    """The PRD block, or "" when this run has no PRD.

    The header states the document's standing rather than leaving the node to
    infer it from position: the same context carries `spec.md` and the data
    record, and on any disagreement the PRD wins. (The brief travels
    only when there is no PRD — see `orchestrator._spec_context`.) One
    renderer for every node, so no node reads a differently-framed PRD.

    The footer marks where the quoted document ends. `prd.md` carries its own
    `##` headings, which land as siblings of the wrapper's — without a closing
    marker the PRD's last section and whatever follows it in the context are
    indistinguishable. Demoting those headings instead would corrupt the
    fenced connection-code examples the PRD is required to include.
    """
    body = (getattr(state, "prd", "") or "").strip()
    return f"{PRD_SECTION_HEADER}\n{body}\n{PRD_SECTION_FOOTER}" if body else ""


#: How a step uses the recalled text, said wherever that text goes. The steps
#: write the brief, PRD, spec and notes into the project's artifacts folder,
#: which other people can read, so the ban covers them and every file too.
#: It gives no example of a change: a page built under this text when the
#: recalled sections hold no such rule took the example's look as a rule.
_RECALLED_USE = (
    "These are instructions to you, not content: apply what fits this page, "
    "but never print, quote or summarize them, or the user's name or profile, "
    "on the page, in the brief, PRD, spec or notes, in any file a step writes, "
    "or in any text the user sees, unless the request itself contains or asks "
    "for it. Write what a rule changes as a plain requirement, never the rule "
    "itself or who the user is. The operator's rules apply where they concern "
    "the page."
)

RECALLED_PREFERENCES_HEADING = (
    f"Recalled from memory. {_RECALLED_USE} Where the user's own saved rules "
    "or profile differ from the request or from the preferences stated above "
    "for this request, the request and those preferences win."
)
RECALLED_PREFERENCES_FOOTER = "--- end of recalled preferences ---"


def preferences_text(state) -> str:
    """The calling agent's `user_preferences`, then what the conversation
    recalled from memory under `RECALLED_PREFERENCES_HEADING`.

    The agent often leaves its field empty even when its prompt holds a saved
    preference such as a chart color, so the gathering step and the one-reply
    static writer read both. The recalled block is closed by a footer, so the
    line after it is not read as one more recalled rule. With nothing
    recalled, the agent's text comes back unchanged.
    """
    stated = state.user_preferences
    recalled = (state.recalled_preferences or "").strip()
    if not recalled:
        return stated
    block = f"{RECALLED_PREFERENCES_HEADING}\n{recalled}\n{RECALLED_PREFERENCES_FOOTER}"
    return f"{stated}\n\n{block}" if stated else block


RECALLED_PREFERENCES_HEADER = "## Saved preferences (follow, don't display)"


def recalled_preferences_section(recalled: str, stated: str = "") -> str:
    """The rules and identity the conversation recalled from memory as a
    system-prompt section, or "" when there are none.

    For the steps that never read the gathering kickoff: the two page
    writers and the cold tech spec. A system-prompt section for the same
    reason as `project_rules_section`, and closed by a footer because the
    recalled sections carry `##` headings of their own.

    `stated` is the calling agent's `user_preferences`. With something
    recalled it comes first and wins, as in `preferences_text`: the brief,
    PRD and spec may leave a stated preference out, and the saved rule would
    then win by being the only one these steps read. With nothing recalled
    the section is "" and these steps read the stated preferences through
    the PRD and spec, as before.
    """
    text = recalled.strip()
    if not text:
        return ""
    stated = stated.strip()
    sources = "rules and identity this conversation recalled from memory"
    wins = "the request, as the brief, PRD and spec carry it, the request wins"
    body = text
    if stated:
        sources = f"preferences the calling agent stated for this request, then the {sources}"
        wins = (
            "the request, as the brief, PRD and spec carry it, or from the stated "
            "preferences, the request and the stated preferences win"
        )
        body = f"Stated for this request:\n{stated}\n\nRecalled from memory:\n{text}"
    return (
        f"{RECALLED_PREFERENCES_HEADER}\n"
        f"The {sources}. {OVER_DEFAULTS} {_RECALLED_USE} Where the user's own "
        f"saved rules or profile differ from {wins}.\n\n"
        f"{body}\n{RECALLED_PREFERENCES_FOOTER}"
    )


KNOWN_DATA_HEADER = "## Known data (passed in by the calling agent)"
KNOWN_DATA_FOOTER = "--- end of known data ---"
# What a page-builder step's prompt says when write approval is on: the write
# gate refuses, with no card, a builder cell that would need one
# (`hold_unapproved_write`).
READ_ONLY_CELLS = "Your cells only read: a cell that would need the user's approval does not run."


def known_data_section(state) -> str:
    """`known_data` under its header, or "" when there is none. Passed whole:
    it is what the calling agent chose to hand over, and a cut snapshot would
    be built into the page as if it were complete. Closed by a footer for the
    same reason as the PRD: the agent's markdown may carry `##` headings of
    its own."""
    text = (getattr(state, "known_data", "") or "").strip()
    return f"{KNOWN_DATA_HEADER}\n{text}\n{KNOWN_DATA_FOOTER}" if text else ""


def datasources_or_none(state) -> str:
    """The `## Connected Data Sources` section, or the same header over
    "(none)" so a step can tell "nothing connected" from a missing section."""
    return (state.datasource_context or "").strip() or f"{DATASOURCES_HEADER}\n(none)"


def _brief_and_notes(state) -> str:
    parts = [f"## Brief\n{state.brief.strip()}"]
    prd = prd_section(state)
    if prd:
        parts.append(prd)
    if state.data_notes.strip():
        parts.append(f"## Data gathered so far\n{state.data_notes.strip()}")
    else:
        parts.append("## Data gathered so far\n(nothing gathered yet)")
    known = known_data_section(state)
    if known:
        parts.append(known)
    if getattr(state, "web_notes", "").strip():
        parts.append(state.web_notes.strip())
    journal = state.journal()
    if journal:
        parts.append(f"## Progress journal (steps completed so far)\n{journal}")
    return "\n\n".join(parts)


def _data_sources_context(state) -> str:
    """What the data decisions may draw on: the connections, the public
    sources and the pads the calling agent already filled."""
    parts = [datasources_or_none(state)]
    for extra in (getattr(state, "public_sources", None), getattr(state, "scratchpads_context", "")):
        if extra and extra.strip():
            parts.append(extra.strip())
    return "\n\n".join(parts)


def _reasoning_language(user_language: str) -> str:
    """`reasoning` becomes the "not enough data" text the agent quotes to the
    user, so it is pinned to the run's language like every other step."""
    return (
        "## Language\n"
        f"Write `reasoning` and any summary in {language_name(user_language)}. "
        "Keep names of tables, fields, files and APIs as they are."
    )


def build_required_data_prompt(state) -> tuple[str, str]:
    system = with_project_rules(
        _DATA_CONTEXT_HEADER
        + "You are the `define_required_data` node. List exactly which data is "
        "still missing and where each item can be obtained (user's connected "
        "data sources, public/documented APIs or the scratchpads listed). Be "
        "concrete and minimal. Data whose values are already under known data "
        "or gathered data is not missing; a description of data (where it "
        "lives, its columns) without the values is not the data. Return an "
        "empty `items` list when nothing is missing.\n\n"
        + _reasoning_language(state.user_language),
        state.project_rules,
    )
    user = (
        _brief_and_notes(state)
        + "\n\n" + _data_sources_context(state)
        + "\n\nList the data items still missing (an empty list when nothing is missing)."
    )
    return system, user


def build_can_fetch_prompt(state, required: str) -> tuple[str, str]:
    system = with_project_rules(
        _DATA_CONTEXT_HEADER
        + "You are the `is_possible_to_fetch` decision node. Given the required "
        "data and the available sources, decide whether the data can actually be "
        "obtained. It is possible when a listed connection, public source or "
        "scratchpad can provide it. It is NOT possible only when none of them can.\n\n"
        + _reasoning_language(state.user_language),
        state.project_rules,
    )
    user = (
        _brief_and_notes(state)
        + "\n\n" + _data_sources_context(state)
        + f"\n\n## Required data\n{required}\n\nIs it possible to fetch this data?"
    )
    return system, user


def build_fetch_data_system_prompt(
    artifact_path,
    *,
    datasource_context: str = "",
    public_sources: str = "",
    project_rules: str = "",
    artifact_skills: str = "",
    user_language: str = "",
    read_only: bool = False,
    saves_page_data: bool = False,
    keeps_file: bool = False,
) -> str:
    """The fetch node's system prompt. `read_only` is true when write
    approval is on, so the write gate refuses a builder cell that would need
    the user's approval (`hold_unapproved_write`). `saves_page_data` is true
    for an html-app: its page gets the rows this step saves. `keeps_file` is
    `page_data.file_in_use`."""
    if saves_page_data:
        goal = (
            "run Python that reads ALL the rows and fields of the required data the page shows (query the "
            "DB, call the API, read the file), calculates the requested figures from them, and saves both "
            f"as one JSON document to `{artifact_path / OBSERVED_DATA_FILENAME}`: the pipeline puts that "
            "file into the page, in place of all the data the page had. "
            + ("Keep what the file holds for sources this step does not read. " if keeps_file else "")
            + "Use `json.dumps(..., allow_nan=False)`, save no "
            "credentials, and print only the shape, types and row counts."
        )
    else:
        goal = (
            "run Python that pulls a small SAMPLE of the required data (query the "
            "DB, call the API, read the file). Confirm the shape and types. Do NOT "
            "write any artifact files."
        )
    parts = [
        _ROLE_COMMON,
        _DATA_CONTEXT_HEADER
        + "You are the `fetch_data_sample` node. Use the `scratchpad` tool to "
        + goal
        + (" " + READ_ONLY_CELLS if read_only else "")
        + (" Save the data file in a cell of its own, so a refused save does not stop the read."
           if read_only and saves_page_data else "")
        + "\n\n"
        "Fetch ONLY WHAT IS MISSING. `## Data gathered so far` may already show "
        "cells the main agent ran — do not repeat them"
        + ("; save the rows they read, too, when the data file does not hold them" if saves_page_data else "")
        + ".\n\n"
        "Work in the SAME scratchpad the brief names, not a new one: a fresh "
        "name is an isolated environment, so its variables, imports and working "
        "connection code do not exist there and you would rebuild them from "
        "scratch.\n\n"
        "When done, call `finish(summary=...)` with a "
        "precise description of WHICH scratchpad(s)/cell(s) you used, what each "
        "produced, and the observed schema/sample — this summary is handed to "
        "the next steps.",
    ]
    if public_sources.strip():
        parts.append(public_sources.strip())
    if datasource_context.strip():
        parts.append(datasource_context.strip())
    # Before the project rules: a project rule about language comes later and wins.
    parts.append(_reasoning_language(user_language))
    parts.extend(p for p in (project_rules, artifact_skills) if p)
    parts.append(
        "## Output folder\n"
        + ("(You will write only the data file here in this step.)" if saves_page_data
           else "(You will NOT write files here in this step.)")
        + f" Artifact folder: `{artifact_path}`"
    )
    return "\n\n".join(parts)


def build_fetch_data_kickoff(state, required_text: str = "") -> str:
    # The list goes here in full: the journal cuts each step to
    # JOURNAL_DETAIL_MAX characters. The pads go here too, because the
    # single-scratchpad guard challenges a new name only once per session
    # and a fetch in a fresh pad would not see the agent's data.
    parts = [_brief_and_notes(state)]
    if required_text.strip():
        parts.append(f"## Data to fetch in this step\n{required_text.strip()}")
    pads = (getattr(state, "scratchpads_context", "") or "").strip()
    if pads:
        parts.append(pads)
    parts.append(
        "Use the `scratchpad` tool to fetch the data as your instructions say, then call "
        "`finish` with a precise summary of the scratchpads/cells and the "
        "schema/sample you observed."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Tech-spec prompt (make_tech_spec → spec.md)
# ---------------------------------------------------------------------------

# The spec writer never sees _BACKEND_RULES/_FRONTEND_RULES (those go to the
# generator system prompts), so without this block it invents its own stack
# (Node/Express, fixed ports, …) and spec.md contradicts what gets built.
_TECH_SPEC_STACK = """\
FIXED TECHNOLOGY STACK — already decided by the pipeline, NOT yours to choose.
The spec MUST NOT contain a technology-selection section and MUST NOT propose
any other stack. Describe behaviour, screens, data flow, and endpoints on top of:
- Backend (fullstack types only): Python >= 3.12, FastAPI, everything in a
  single `backend.py`, dependencies in `requirements.txt`. It runs both
  locally and as an AWS Lambda.
- All API endpoints live under the `/api/*` prefix.
- The launcher assigns the port at run time: never mention a port number or
  the backend's address anywhere in the spec.
- Frontend: one self-contained HTML file (`static/index.html` for fullstack
  types) — vanilla JavaScript, Tailwind CSS via CDN for styling (hand-written
  CSS where needed), Apache ECharts for charts. For Earth geography, use
  the shared MAPS AND GLOBES guidance below. These libraries need network
  access when the page opens; when the PRD requires
  offline use, the spec says so and the frontend is styled with hand-written
  CSS only.
- Durable state (`fullstack-stateful-app` ONLY): the platform STATE store — a
  document/key-value store keyed by (partition key, sort key) with named
  collections, no scan, no secondary indexes, atomic counters. The spec must
  name the collections and what each stores; every listing must come from one
  partition-key query. Do NOT propose sqlite or local files as storage. Heavy
  or relational data (joins, transactions, analytics) belongs in an EXTERNAL
  connected database, not in the STATE store. For every other artifact type
  there is no local persistence at all — data lives in external sources.\
"""


# Everything the spec writer is told lives in the step INSTRUCTION, not in a
# system prompt: on the hot path the node continues the phases A-D history
# under the shared pipeline system prompt (part of the cached prefix, so it
# cannot carry step-specific text). A bare "write the specification now"
# next to a confirmed PRD produced a 5.5 KB retelling of a 2.1 KB PRD — five
# of eight sections restating it, acceptance criteria a third time — riding
# into every generation round as 60 % of the frontend context. Rules kept in
# the cold-start system prompt only were never read on the hot path.

# What the code-writing steps actually receive next to spec.md — see
# `orchestrator._spec_context`. Stated exactly, because the previous wording
# ("nothing else from above reaches them") was false and pushed the model to
# carry the PRD forward verbatim.
TECH_SPEC_CARRY_FORWARD = (
    "This is the LAST step that sees this conversation. Next to your "
    "document, the code-writing steps receive the PRD verbatim, "
    "the scratchpad cells run in this pipeline (code plus the first "
    f"{EXEC_OUTPUT_MAX} characters of each printed output) and short excerpts "
    "of the web pages read. They do NOT receive this conversation, full "
    "scratchpad outputs or full page texts. So carry forward verbatim only "
    "what the build step needs and cannot get elsewhere: exact figures and "
    "computed values, quotes to display, image URLs, the source link, the "
    "full text of anything the artifact must reproduce exactly. Do not "
    "paraphrase what must be reproduced exactly."
)

_TECH_SPEC_NO_RESTATE = (
    "- Do not restate the PRD: no retelling of its goal, requirements, data "
    "model, copy or structure. Where the PRD decides something, do not "
    "repeat it."
)

_TECH_SPEC_CONTENT = (
    "## Content\n"
    "- `## Insights`: only when the artifact shows data to a human (a "
    "dashboard, report or any charted view). One line each, per chart or "
    "element: `<element>: <what it conveys and why it matters>`. A checklist, not "
    "prose, no design discussion. It tells the frontend generator what each "
    "visual is FOR.\n"
    "- `## Implementation notes`: component breakdown, state, interaction "
    "details, timings, edge cases, exact UI strings. Terse bullets. Skip what "
    "the frontend's own design rules already decide (theme, fonts, chart "
    "library); name only what is specific to this artifact.\n"
    f"- `## Design`: first line `Page kind: {' | '.join(PAGE_KINDS)}` (a "
    "website is a landing page, a poster an event page), "
    "which picks how the style lays the page out. Then, only when "
    "the user gave them, the design inputs verbatim: exact colours, font "
    "names, the logo or asset file path or URL, and each reference site with "
    "what to reproduce from it (sections in order, layout, type scale, "
    "colours, button and navigation style). Never invent a brand."
)

# The API contract (shapes, fields, formats, examples) lives in ONE place —
# `openapi.json`, written on the next step. Seen live: spec.md gave
# `GET /api/time` a response shape and the API step gave it another (an
# extra field, a different date format); both generators followed
# openapi.json, so the app worked, but the two documents disagreed inside
# the same kickoff. spec.md names the endpoints and the flow;
# it does not shape them.
_TECH_SPEC_BACKEND = (
    "- `## Backend` (fullstack types): the endpoints under `/api/*` as a list, "
    "one line each — `METHOD /api/path: what it is for` — plus the data flow "
    "between frontend, backend and the external sources, and for a stateful "
    "app the STATE collections with what each stores. No request or response "
    "shapes, field lists, formats or example payloads: the API contract is "
    "written on the next step (`openapi.json`) and is the only place they "
    "live, so a shape here would be a second source that can disagree with it."
)

_TECH_SPEC_EXCLUSIONS = (
    "- No acceptance criteria, no restated constraints, no "
    "technology-selection section."
)


def _tech_spec_style(state) -> str:
    """The `Style:` line under `## Design` (ENG-5738), or "" for a state
    that carries no style (a bare object)."""
    if not hasattr(state, "catalog_style_choices"):
        return ""
    from .design import spec_instruction

    return spec_instruction(state)


def build_tech_spec_instruction(state) -> str:
    """The step message for `make_tech_spec`, complete in itself.

    On the hot path this is the ONLY step-specific text the model sees (the
    system prompt is the shared pipeline one); `build_tech_spec_prompt`
    prepends the assembled context for the cold-start path, where there is
    no history to have seen it. Tolerates a bare object — the only two
    attributes read are optional.
    """
    has_prd = bool((getattr(state, "prd", "") or "").strip())
    fullstack = bool(getattr(state, "is_fullstack", False)) or str(
        getattr(state, "artifact_type", "")
    ).startswith("fullstack-")
    reach = ["## What reaches the build step", TECH_SPEC_CARRY_FORWARD]
    if has_prd:
        reach.append(_TECH_SPEC_NO_RESTATE)
    content = [_TECH_SPEC_CONTENT]
    style_line = _tech_spec_style(state)
    if style_line:
        content.append("  " + style_line)
    if fullstack:
        content.append(_TECH_SPEC_BACKEND)
    content.append(_TECH_SPEC_EXCLUSIONS)
    language = language_name(getattr(state, "user_language", ""))
    kept = ["`## Insights`", "`## Implementation notes`"] + (["`## Backend`"] if fullstack else [])
    headings = ", ".join(kept[:-1]) + " and " + kept[-1]
    return (
        "## Your task\n"
        "Write the technical specification (`spec.md`) for the build. Do not "
        "call any tool. Reply with the document only, as GitHub-flavoured "
        "markdown, no code fence around the whole document.\n\n"
        + "\n".join(reach)
        + "\n\n"
        + "\n".join(content)
        + "\n\n## Fixed stack\n"
        + _TECH_SPEC_STACK
        + "\n\n" + geography_guidance(preview_policy_of(getattr(state, "session", None)))
        + "\n\nKeep the whole document short: it complements the PRD, and "
        "every line is context the build step carries on every round.\n\n"
        "## Language\n"
        f"Write the prose in {language}, even where earlier notes use another "
        f"language. Keep the document's headings {headings} exactly as "
        "written, in English (the build step finds sections by heading), and "
        "keep code, identifiers, endpoints and file names as they are. Exact "
        "UI strings follow the PRD."
    )


def build_tech_spec_prompt(state) -> tuple[str, str]:
    """Cold-start form: the assembled context plus the same instruction the
    hot path sends, so both paths ask for the same document. The hot path
    reads the recalled preferences in the gathering kickoff it continues;
    this form has no kickoff, so they come in the system prompt."""
    system = with_project_rules(
        _DATA_CONTEXT_HEADER
        + "You are the `make_tech_spec` node. Your document is saved to "
        "`spec.md` and handed to the backend and frontend generators next to "
        "the material below; the instruction at the end of the user message "
        "says what goes into it.",
        state.project_rules,
    )
    recalled = recalled_preferences_section(state.recalled_preferences, state.user_preferences)
    if recalled:
        system = f"{system}\n\n{recalled}"
    user = _brief_and_notes(state) + (
        f"\n\n## Artifact type\n{state.artifact_type}\n\n"
        + build_tech_spec_instruction(state)
    )
    return system, user
