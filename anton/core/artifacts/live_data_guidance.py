"""What "live", "real-time" and "auto-refreshing" can mean for a web artifact.

A page in the app preview, and once published, loads scripts and data from
jsDelivr only and nothing next to it (PREVIEW POLICY): it cannot call a market
data API or any other host, and no sibling data file reaches it. So a page
that promised live prices and fetched them from the browser showed nothing,
in the preview and published alike, and one that faked ticks with timers
showed numbers that were never real.

Live data is only real through a backend: a fullstack app whose `backend.py`
fetches the source and that the page polls through `api()`. Where no app
backend can start, the honest artifact is a snapshot that says when it was
taken. These blocks say so to the agent, to the generator's planning step and
to its page writers.
"""

# The main agent, folded into its artifacts section (prompt_builder), one
# variant per deployment. Says nothing of fetching beforehand: with
# direct generation the generator gathers the data itself.
LIVE_DATA_AGENT = (
    "LIVE DATA: a page cannot call outside services from the browser. A request for live, "
    "real-time or auto-refreshing data gets `type=\"fullstack-stateless-app\"`: its backend "
    "fetches the source and the page polls it. Pass any current values you already have in "
    "`known_data` with their time and source, so the page shows them first. Never present a "
    "snapshot as live, and never fake updates."
)

# Where a fullstack app runs only once published (the cloud).
LIVE_DATA_AGENT_PUBLISHED = LIVE_DATA_AGENT + (
    " Here it runs once published, a few minutes after your turn: until then its preview "
    "shows those values. Say so."
)

# Where nothing starts an app backend.
LIVE_DATA_AGENT_STATIC = (
    "LIVE DATA: this deployment runs no app backends, and a page cannot call outside services "
    "from the browser, so a request for live, real-time or auto-refreshing data becomes a "
    "snapshot: the data goes in with its time and source, the page labels it, and you tell the "
    "user it isn't live (asking again or a scheduled task refreshes it). Never fake updates."
)

# Every gathering step (ENG-5126): a page starts from what was fetched now.
# Without it a live page, a deck or a fullstack frontend before it is
# published had nothing to show: a BTC deck opened on blank numbers.
LIVE_DATA_GATHER = (
    " Live data: when the request asks for live, real-time or auto-refreshing "
    "data, fetch the current values once now and keep them with `fetched_at` "
    "(ISO 8601, timezone) and `source`: the page starts from them, labelled "
    "as of that time, whatever else refreshes them later."
)

# The generator's gathering step, choosing the artifact type.
LIVE_DATA_CHOICE = (
    "\n\nLive data: when the request asks for live, real-time or "
    "auto-refreshing data and `fullstack-stateless-app` is offered, choose it: "
    "only a backend can fetch the source while the page is open. An `html-app` "
    "shows the data gathered now, as a snapshot."
)

# The html-app writer: a page with no server of its own. Its prompt names no
# server, and the browser check enforces the hosts, so this says only what
# the page shows.
LIVE_DATA_PAGE = """\
- LIVE DATA: the page never calls an outside data service from the browser
  and never makes up numbers with timers or random values. Data gathered into
  it is a snapshot: when the request asks for live or real-time data, label
  it "Data as of <date, time and timezone> from <source>".
"""

# The fullstack frontend writer: the page polls its own backend.
LIVE_DATA_POLLING = """\
- LIVE DATA: the page never calls outside hosts itself; it polls its own
  backend. A view of live or real-time data starts from the data gathered
  at build time when there is any, labelled "As of <time>", so it shows
  numbers at once, then loads through `fetch(api('/api/...'))` and every
  15-60 seconds with `setTimeout` (never overlapping
  requests, paused while the tab is hidden), shows "Updated <time>" after each
  success, and on a failed refresh keeps the last data with a quiet "Couldn't
  refresh, showing data from <time>". Charts update in place with
  `setOption`, not rebuilt.
"""

# The backend writer of a fullstack app.
LIVE_DATA_BACKEND = """\
- LIVE DATA: a route that serves data from an outside source the page polls
  (prices, metrics) may keep the last answer in memory for 10-30 seconds per
  query, so polling pages don't hit the source's rate limits, and returns
  `fetched_at` (ISO 8601, UTC) and `source` with the data. When the source
  fails, it answers an error with a clear message instead of stale data
  presented as fresh.
"""
