---
name: build-fullstack-backend
description: 'ONLY for writing backend/fullstack code BY HAND. NOT needed with
  generate_artifact. FastAPI+Mangum template, SECRETS, /api/*, static/,
  requirements.txt, launch contract.'
metadata:
  display_name: Backend & fullstack app generation
  provenance: builtin
---
BACKEND & FULLSTACK APPLICATION GENERATION:

When the user asks to build a backend service, web application with a backend, or API-driven system, follow this workflow. It covers BOTH fullstack artifact types — the steps are identical; only the LOCAL STATE rule (see RULES) differs.

HARD CONTRACT (violating ANY of these breaks launch or deployment — full explanations in the RULES of step 4):
- The backend file is `<artifact_path>/backend.py`; the `handler` attribute and the `SECRETS` dict keep exactly those names.
- `handler = Mangum(app, lifespan="off")`.
- ALL API routes live under `/api/*` and are registered BEFORE `app.mount("/", StaticFiles(...))`.
- The script accepts `--port` via argparse and binds to it — never hardcode a port.
- The entire frontend lives in `<artifact_path>/static/`, entry-point `static/index.html`.
- `GET /api/health` exists and returns `200 {"status": "ok"}` — the readiness probe of the launcher and the cloud runner.
- `<artifact_path>/requirements.txt` exists and lists at least `fastapi`, `mangum`, `uvicorn` — and never `anton_state`.
- Secrets are read from `SECRETS[...]` at their point of use inside routes — never copied into module-level variables at import time.
- Every `DS_*` name the code reads is copied verbatim from the `Connected Data Sources` section of the prompt; an invented name cannot be resolved at deploy time.
- Target Python >= 3.12 — the runtime the artifact is launched with.
- `fullstack-stateless-app` never imports `anton_state`; `fullstack-stateful-app` declares `STATE = None` and ships a valid `state_manifest.json`.

These are the same checks `generate_artifact` runs on its own output (see the `## Verifier contract` of its backend generator); a hand-built backend gets no automatic check, so verify each item yourself before `launch_backend`.

1. REGISTER THE ARTIFACT: Follow the universal artifact contract from the ARTIFACTS section. For backend apps specifically:
  - `type`: pick between the two fullstack types:
    * `"fullstack-stateless-app"` — the DEFAULT. Always start here. The app keeps NO local state between requests (the deployment target is stateless: AWS Lambda with a read-only filesystem, see RULES and DEPLOYMENT NOTES below); all persistence goes through external data sources.
    * `"fullstack-stateful-app"` — ONLY when the app genuinely requires local on-disk state between requests (e.g. a SQLite DB) AND that state cannot live in an external connected data source. When in doubt, choose stateless.
  - `primary`: set to `"static/index.html"` — the frontend ALWAYS lives in a `static/` subfolder of the artifact (see steps 4 and 5 below).
  Use the returned `<artifact_path>` for ALL subsequent writes — `backend.py` and `requirements.txt` go directly in `<artifact_path>/`; ALL frontend files (HTML, CSS, JS, images, fonts) go into `<artifact_path>/static/`.

2. TECHNICAL SPECIFICATION (as a system analyst): Create a brief technical specification for the application. The specification MUST include:
  - Brief description of what the application does (keep it concise)
  - Core features and requirements
  - REST API specification in markdown format with:
    * Endpoints and HTTP methods
    * Request/response schemas (JSON examples)
    * Error handling
  - Framework: ALWAYS use FastAPI. No other framework is supported here —     every backend MUST be FastAPI so it can be invoked both locally and as     an AWS Lambda function via the canonical template in step 4.
  - Key dependencies and libraries needed (in addition to the mandatory     `fastapi`, `mangum`, `uvicorn` — see step 4)

3. FETCH & VALIDATE SAMPLE DATA: Using the scratchpad tool:
  - Fetch representative sample data from the user's data source (API, database, file)
  - Get enough data to understand: structure, data types, volume, and shape
  - Answer these questions:
    * Is the fetched data sufficient for building the application per the spec?
    * Can this data type be used to implement the API as designed?
    * Do we need different/more data, or should the spec be revised?
  - If the answer to any question is "no" — go back to step 2 and revise the technical     specification based on what you learned about the actual data

4. IMPLEMENT BACKEND: In a scratchpad **named exactly the artifact slug** (use the `slug` returned by `create_artifact` or listed by `list_artifacts` as the scratchpad name), implement the backend code. `launch_backend` runs the backend in this same scratchpad's venv, so any packages you install or imports you test here will be present at launch.

  CANONICAL TEMPLATE (use this skeleton verbatim, add your routes inside the `# === API routes ===` block). It runs unchanged both locally (`python backend.py --port=NNN`) and on AWS Lambda (handler = `backend.handler`):

  ```python
  import argparse
  import os
  from pathlib import Path
  from fastapi import FastAPI
  from fastapi.staticfiles import StaticFiles
  from mangum import Mangum

  app = FastAPI()

  # === Secrets ===
  # Keys are the canonical DS_<ENGINE>_<NAME>__<FIELD> env-var names. Locally
  # each value comes from os.environ (the data vault injected it into Anton's
  # env, which `launch_backend` inherits). In the cloud, the shared runner
  # overlays the decrypted values onto this dict before each request. Leave
  # SECRETS empty if the backend uses none. READ a secret by key AT ITS POINT
  # OF USE (inside the route) — never copy a SECRETS value into a module-level
  # variable at import time.
  SECRETS = {
      # "DS_POSTGRES_PROD_DB__PASSWORD": os.environ.get("DS_POSTGRES_PROD_DB__PASSWORD"),
  }

  # === State (durable storage) — INCLUDE THIS BLOCK ONLY FOR
  # `fullstack-stateful-app`; OMIT it entirely for `fullstack-stateless-app`.
  # STATE mirrors SECRETS: the cloud runner overlays {url, token} (a short-lived
  # capability for the trusted state broker) before each request; locally it stays
  # None and the SQLite driver is used. Declare the state KEY schema in
  # `state_manifest.json` next to this file — generate it from the anton_state
  # model, do NOT hand-write the JSON (see STATE MANIFEST below). Build the store
  # AT POINT OF USE (inside a route), reading the current STATE — never at import time.
  STATE = None

  from anton_state import open_store
  _STATE_DIR = Path(__file__).resolve().parent

  def get_store():
      return open_store(
          state=STATE,
          manifest_path=str(_STATE_DIR / "state_manifest.json"),
          local_path=str(_STATE_DIR / ".anton_state.db"),
      )

  # === API routes ===
  @app.get("/api/health")
  async def health():
      return {"status": "ok"}

  @app.get("/api/hello")
  async def hello():
      # Example secret use (read at point of use, not at import):
      #   pw = SECRETS["DS_POSTGRES_PROD_DB__PASSWORD"]
      # Example STATE use (stateful only; build the store at point of use):
      #   store = get_store()
      #   await store.put({"pk": user_id, "sk": "profile", "name": name})
      #   item = await store.get(user_id, "profile")
      return {"hello": "world"}

  # Static mount MUST come AFTER all API routes (mount at "/" catches every
  # remaining path). Used locally; once published, the gateway serves the
  # statics on the same host as the API, so this mount sits unused there.
  STATIC_DIR = Path(__file__).parent / "static"
  if STATIC_DIR.exists():
      app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

  # CLOUD entry-point. lifespan="off" is REQUIRED — there is no 
  # long-lived process for FastAPI startup/shutdown.
  # (Locally, `uvicorn.run(app, ...)` below serves the app directly.)
  handler = Mangum(app, lifespan="off")

  if __name__ == "__main__":
      import uvicorn
      parser = argparse.ArgumentParser()
      parser.add_argument("--port", type=int, required=True)
      args = parser.parse_args()
      uvicorn.run(app, host="127.0.0.1", port=args.port)
  ```

  RULES (critical):
  - Save the file as `<artifact_path>/backend.py` — the filename, the `handler` attribute, and the `SECRETS` dict are load-bearing (the cloud runner overlays secrets onto `backend.SECRETS` and invokes `backend.handler`). Do NOT rename any of them.
  - Keep `Mangum(app, lifespan="off")`. Without `lifespan="off"` Mangum warns and may fail cold start.
  - SECRETS: expose `SECRETS` as a module-level dict, keyed by the canonical `DS_<ENGINE>_<NAME>__<FIELD>` name, with each entry initialized from `os.environ.get(...)` (the local default). The cloud runner overlays the decrypted values onto this same dict before each request. Read a secret AT ITS POINT OF USE — `SECRETS["DS_..."]` inside the route — and NEVER hoist it into a module-level variable at import time: the import runs before the overlay, so the cloud value would be missed. If a credential-backed resource (DB pool, API client) is needed, build it LAZILY on first request, never at module level.
  - ALL API endpoints MUST live under the `/api/*` path prefix (e.g. `/api/items`, `/api/users/{user_id}`, `/api/search`). This is a hard contract between backend and frontend: it separates API traffic from the static mount at `/`, and lets the gateway send `/api/*` to the backend and serve everything else from `static/` once published. NEVER expose routes at the root (e.g. `/items`, `/login`) — they will collide with the static mount and break in deployment.
  - MUST expose `GET /api/health` returning `200 {"status": "ok"}`. The `generate_artifact` launcher and the cloud runner use it as the readiness probe; pass `health_path="/api/health"` to `launch_backend` (step 6) so the hand-built launch waits for the same signal.
  - API routes MUST be registered BEFORE `app.mount("/", StaticFiles(...))`. FastAPI matches in registration order — a mount at `/` swallows everything after it.
  - Target Python >= 3.12 — that is the runtime the artifact is launched with locally and in the cloud.
  - Do NOT add `CORSMiddleware` or `Access-Control-*` headers. The page and its API share one origin locally, in the app preview and once published, so the app needs none, and `allow_origins=["*"]` lets any other page the user opens read the app's data. If the user asks for another site to call this API, allow that exact origin, never `*`.
  - The backend MUST accept `--port` via argparse and bind to that port. NEVER hardcode the port — `launch_backend` picks a free one and passes it in.
  - Prefer `async def` for I/O-bound routes (DB queries, external HTTP calls via `httpx.AsyncClient`). Sync `def` is fine for trivial CPU work, but sync blocking I/O inside an async app stalls the event loop.
  - LOCAL STATE (the ONE rule that differs between the two fullstack types):
    * `fullstack-stateless-app`: no local state of any kind survives a request. No module-level mutable caches that matter across requests (`USERS = {}`, `SESSIONS = []`) — in Lambda these globals may or may not survive between invocations, never rely on them. Treat the filesystem as read-only and non-persistent: anything written is lost between requests and may fail outright depending on the host (Linux, Windows, or a read-only cloud sandbox). NEVER write to `<artifact_path>` at runtime, and never rely on a file surviving to a later request. If a request genuinely needs scratch space, use the OS temp dir via `tempfile` and treat it as ephemeral (gone the moment the request ends). ALL persistence goes through external data sources: connecting to an EXTERNAL database or API to read/write data IS allowed — open a fresh connection per request and do not cache results in memory across requests, except a short-lived copy (10-30 seconds) of an outside source's answer that a polling page asks for again and again, to stay within its rate limits. Do NOT import `anton_state` — the platform STATE store belongs to `fullstack-stateful-app` backends only.
    * `fullstack-stateful-app`: durable state goes through the platform `STATE` store (module-level `STATE`, built via `get_store()`), which is a document/key-value model — suitable for LIGHT state (counters, settings, sessions, simple documents keyed by id). Declare the state KEY schema in `state_manifest.json` next to `backend.py` (see STATE MANIFEST below for the exact format — do NOT hand-invent it). For HEAVY/relational needs (joins, transactions, analytics, large data) use an EXTERNAL database via a connected data source instead — do not force it into `STATE`. The `anton_state` SDK is injected at runtime (do NOT add it to `requirements.txt` — see REQUIREMENTS below) and needs pydantic v2, which the mandatory `fastapi` dependency provides — always keep `fastapi` in `requirements.txt`. Every other rule in this list still applies.
  - LOGGING: `print()` and `logging.getLogger(__name__).info(...)` both go to CloudWatch in Lambda and to `backend.log` locally — no extra setup needed.
  - REQUIREMENTS: always save a `<artifact_path>/requirements.txt` with at minimum:
    ```
    fastapi
    mangum
    uvicorn
    ```
    Add any other libraries the backend imports, one per line. Extras and version specifiers are fine (`uvicorn[standard]`, `fastapi>=0.100`). `launch_backend` reads this file and installs everything into the slug-named scratchpad's venv before spawning the process. Only simple lines are supported — `-r`, `-e`, `--index-url`, blank lines and `#` comments are ignored.
    NEVER list `anton_state` in `requirements.txt` — it is NOT a published package and the install will FAIL to resolve it (`anton-state was not found in the package registry`), aborting the launch. The STATE SDK is provided to the backend automatically at runtime, so `from anton_state import open_store` just works without any dependency line. This is the ONLY import you leave out of `requirements.txt`.
  - Do NOT start the server inside the scratchpad — use `launch_backend` in step 6.
  - DATA SOURCE CREDENTIALS: the `Connected Data Sources` section of this prompt lists every `DS_<ENGINE>_<NAME>__<FIELD>` variable verbatim. Copy the names exactly — never derive or invent a `DS_*` key: a name that matches no connected source cannot be resolved at deploy time and the artifact fails there. If no data source is connected, leave `SECRETS` empty and read no `DS_*` variable.
  - DECLARE DATASOURCES: if `backend.py` reads any `DS_<ENGINE>_<NAME>__<FIELD>` env var, call `update_artifact(slug=<slug>, datasources=[...])` immediately after writing the file. Pass a flat list of connection slugs (e.g. `["postgres-prod_db", "hubspot-main"]`); each slug MUST match a connection from the `Connected Data Sources` section of this prompt. This records the deployable's credential dependencies in `metadata.json` so the artifact can be redeployed with the right env vars later. Skip this call only when the backend uses no `DS_*` vars at all.
  - STATE MANIFEST (`fullstack-stateful-app` ONLY): `state_manifest.json` is a SINGLE universal contract read by the local SQLite driver AND (client-side) by the cloud HTTP driver — the trusted broker is schema-agnostic. GENERATE it from the `anton_state` model instead of hand-writing JSON (this makes a malformed manifest impossible):
    ```python
    from anton_state.schema import StateSchema, Attr
    StateSchema(
        pk=Attr(name="pk"),            # partition key (always type "S")
        sk=Attr(name="sk"),            # sort key — omit entirely if unused
        collections=["comments", "users"],  # every Collection(store, "<name>") you use
    ).to_manifest(f"{artifact_path}/state_manifest.json")
    ```
    The manifest is validated with the same `StateSchema` model at launch and on publish, so a shape it rejects fails the artifact. The manifest describes ONLY the KEY schema, never data fields. The resulting JSON is a FLAT object `{version, pk, sk?, gsis?, ttl_attribute?, collections?}` where `pk`/`sk` are `{"name": ..., "type": "S"}` — string keys only in v1. Do NOT wrap it in `entities`/`attributes`/`partition_key`/`sort_key` (a DynamoDB-CreateTable-style shape) and do NOT declare non-key attributes: those fail validation (`StateSchema ... pk Field required`) at the first request. Store the actual values freely via `store.put({...})` at runtime — they need no schema entry. List every `Collection(store, "<name>")` name in `collections` (this is NOT declaring data fields — it is the collection registry). Removing a name here when UPDATING an already-published artifact BLOCKS the publish (its stored data would be orphaned) — to change the set you must /unpublish first and publish again.
  - STATE STORE API (`fullstack-stateful-app` ONLY): the `store` from `get_store()` is a key-value store keyed by `(pk, sk)`. PREFER the `Collection` helper for light state — it manages the sort key and defaults the partition:
    ```python
    from anton_state import Collection
    todos = Collection(get_store(), "todos")
    await todos.put("id1", {"text": "buy milk"})     # pk defaults to one partition
    item = await todos.get("id1")                       # None if missing; an item written by put also carries pk, sk, _key, _v
    items = await todos.list()                          # all items in the collection
    n = await Collection(get_store(), "counters").increment("visits", field="n")
    ```
    For another partition pass `pk=` to EVERY method call, NEVER to the constructor (`TypeError`): `await votes.put("ann", {"option": "pizza"}, pk="poll1")`, `await votes.list(pk="poll1")`.
    CHANGE A STORED DOCUMENT by reading it, modifying it and putting it back with the `_v` it was read with. If another request wrote in between, the put raises `ConditionalCheckFailed` and writes nothing, instead of silently overwriting that write; answer 409. Handle a missing document first, and make sure some endpoint creates it, e.g. a "new game" route calling `await games.put("current", new_game(), if_not_exists=True)` (it raises `ConditionalCheckFailed` when a game already exists: catch it and answer 409); until then this route answers 404:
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
    SEED DATA (defaults, a fixed set of items): read first, and `put` with `if_not_exists=True` only what is missing. That `put` RAISES `ConditionalCheckFailed` when the item exists (it does NOT skip), so catch it too:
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
    For one document use `get` instead of `list`. If users can delete seeded items, record in a separate document that seeding was done and check that instead, or the deleted items come back.
    `pass` is right ONLY for seeding. When creating the item IS a user's claim (a new booking, a taken name), answer 409 instead: `raise HTTPException(status_code=409, detail="already taken")`. An already seeded slot is booked by changing it with `if_version`, as above.
    Low-level `store` methods (all async; NO `scan()` / "list everything"):
    * `await store.get(pk, sk=None)` → one item or `None`
    * `await store.put(item)` → write (dict MUST include `pk` and, if the schema has a sort key, `sk`); `_v` is set by the store — never set it yourself
    * `await store.delete(pk, sk=None)`
    * `await store.query(pk, *, sk_prefix=None, filters=None, limit=None)` → items sharing partition key `pk` (NO secondary indexes in v1 — there is no `index=` argument)
    * `await store.increment(pk, sk=None, *, field, by=1)` → atomic counter (use this for counters; never read-modify-write a counter by hand)
    * `await store.update(pk, sk=None, *, set_fields=None, add_fields=None, if_version=None)` → atomic partial update
    DESIGN KEYS AROUND ACCESS PATTERNS: every "list" must map to a single `query(pk=...)` (or `Collection.list()`). Do NOT call the store in a loop to assemble a listing — collect with one `query`. Do NOT wrap a STATE mutation (`put`/`delete`/`increment`/`update`) in your own retry loop: on a timeout the outcome is unknown and a retry can double-apply — surface the error instead.

5. BUILD FRONTEND (if needed): In a separate scratchpad:
  - Build a single-file HTML dashboard or web interface
  - Include all CSS and JS inlined (no external file references)
  - MANDATORY: call `recall_skill("build-html-dashboard")` and apply its full HTML output contract to the frontend — it is the single source of truth for dashboard/chart HTML, including the HOST CONTRACT list of static checks (explicit `<body>`, viewport meta, no root-relative `src`/`href`/`fetch()`/`new EventSource()`, closed `<script>` blocks, no `window.__antonCommentsLayer`, no universal `* { !important }`, `z-index` <= 1000, stable `id` attributes on significant blocks, only the Tailwind and ECharts CDNs). Only if that skill cannot be recalled, fall back to these defaults: single self-contained HTML file; Tailwind CSS and Apache ECharts via CDN; the STYLE tokens when given, else neutral tokens; responsive layout with a viewport meta tag.
  - The frontend calls ONLY the endpoints of the technical specification from step 2, spelled exactly as the backend registers them (same method, same path segments). Keep the two in sync: a `fetch()` to a path the backend does not serve is a 404 at runtime that no static check catches on this path.
  - UI text and the `<html lang>` attribute follow the language the user writes in, unless they ask for another language for the page.
  - Save the entry-point to `<artifact_path>/static/index.html` (create the `static/` subfolder if needed). ANY additional frontend assets that don't end up inlined into `index.html` (separate CSS, JS, images, fonts, large data .js payloads, and any file the user uploaded or pasted that you bring into the artifact) MUST live under `<artifact_path>/static/` — never at the artifact root, since the backend only serves files from `static/` and publishing bundles nothing else. The page itself is in `static/`, so reference such a file by its name there: `app.js`, not `static/app.js` or `/static/app.js`.
  - All backend endpoints MUST be called under the `/api/*` prefix (matches the backend route convention from step 4). The frontend never calls bare paths like `/items` — always `api('/api/items')`.
  - API base URL is supplied via a `<meta>` tag so the same HTML works locally AND under the path prefix the app is served at in the app preview and once published. Include this line in `<head>`:
    ```html
    <meta name="api-base" content="">
    ```
    Empty `content` is the local default: `api('/api/items')` is then `/api/items` on the same FastAPI process that serves the page. The publisher and the host rewrite `content=""` to the path prefix the app is served under (e.g. `content="/_t/<token>"`), so the same call becomes `/_t/<token>/api/items`. Never build or parse this value yourself.
  - Read the meta tag once at startup and prepend it to every API call. Use this exact pattern (or an equivalent helper) — do NOT scatter `document.querySelector` calls across the codebase:
    ```js
    const API_BASE = document.querySelector('meta[name="api-base"]')?.content || "";
    const api = (path) => `${API_BASE}${path}`;
    // usage: fetch(api('/api/items'))
    ```
  - NEVER hardcode the backend's address in the source — no `fetch('http://localhost:PORT/...')`, no `fetch('https://api.example.com/...')`, no `const API_BASE = 'http://...'`. The meta tag is the ONLY place the base URL is configured. CDN addresses (scripts and data files from `{library_base}`) are not the backend and stay as written.
  - API addresses go ONLY through `api()`, with the path's leading `/` kept: `api('/api/items')`. When one is needed in an attribute (a download link, an `<img>`), set it from JS — `a.href = api('/api/export')` — and never write `href="/api/export"` in the markup: a root-relative path drops the path prefix the page is served under, in the app preview and once published, and the request fails.

6. LAUNCH THE BACKEND: Call the `launch_backend` tool with the artifact's slug:
  - `launch_backend(slug=<slug>, health_path="/api/health")` — the tool keeps the app's previous port when it is available, otherwise picks a free one, spawns `python backend.py --port <port>` as a standalone process with `<artifact_path>` as cwd, waits for readiness, writes the port into `metadata.json`, and returns a JSON envelope: the URL in `external_url` and `{slug, port, pid, log_path}` under `details`.
  - Uses the scratchpad named `<slug>` — created automatically on first call. If `<artifact_path>/requirements.txt` exists, its packages are installed into that scratchpad's venv before spawn (install output is appended to `backend.log` with a banner). An install failure aborts the launch and is returned as an error string — fix `requirements.txt` and retry.
  - Backend stdout/stderr stream to `<artifact_path>/backend.log` — read it if the launch fails or the API misbehaves.
  - Do NOT call `update_artifact(port=...)` manually — `launch_backend` does it.
  - The launched process outlives the scratchpad cell and is reaped automatically when the Anton session ends.
  - Calling `launch_backend` again for the same slug terminates the previous process and starts a fresh one — use this for hot reloads after code changes. The address normally stays the same; give the user the `external_url` the tool returns, since it changes only when the old port is no longer available.

7. PREVIEW THE APPLICATION: Direct the user to the `external_url` returned by `launch_backend` (e.g. http://127.0.0.1:54321):
  - CRITICAL: Open that URL, NOT the HTML file from disk (file://...). The backend serves the frontend at `/`, so opening the URL loads the page and its `fetch()` calls land on the same origin.
  - If the user opens the HTML file directly from disk, `fetch()` calls fail because no server stands behind a `file://` page.

DEPLOYMENT NOTES:
- Same `backend.py` runs in two modes:
  - LOCAL: `python backend.py --port=NNN` (used by `launch_backend`). uvicorn serves the FastAPI app and the `static/` mount, frontend reachable at `/`. Secrets come from the `DS_*` env vars in `SECRETS`' defaults.
  - CLOUD: a shared runner overlays the decrypted secrets onto `backend.SECRETS` and invokes `backend.handler` (the Mangum ASGI app) per request. Statics are served separately (the gateway reads `static/` from object storage), so the `StaticFiles` mount sits unused there — the runner only sees `/api/*` traffic.
- Secrets ride in the backend module's `SECRETS` dict, not `os.environ` — the shared cloud runner injects them per request without polluting the process env.
- The local backend process shuts down when the Anton CLI session ends (per MVP constraints).

PUBLISH OR SHARE:
- After building, offer to preview the frontend by directing the user to the `external_url` returned by `launch_backend`
- The backend must be running for the frontend to work