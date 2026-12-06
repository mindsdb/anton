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

# The main agent, where a fullstack app can start (`fullstack_offered`).
LIVE_DATA_AGENT = """\
LIVE DATA IN ARTIFACTS: a page cannot fetch prices, metrics or any other data
from the browser: the preview and a published page reach no host but jsDelivr.
When the user wants live, real-time or auto-refreshing data (stock prices,
metrics, a feed), register `type="fullstack-stateless-app"`: its backend
fetches the source and the page polls it. Fetch the current values in the
scratchpad too and pass them as `known_data` with their time and source: the
page shows them first, including in a preview before the app is published. Anything else is a snapshot: fetch
the data in the scratchpad, hand it to `generate_artifact` as `known_data` with the time you fetched it
(timezone included) and the source, and tell the user the page shows data as of the time you fetched it and how
to get fresh numbers (ask again, or a scheduled task). Never present a
snapshot as live, and never fake updates.\
"""

# The main agent where a fullstack app runs only once published (the cloud:
# the user's browser cannot reach a backend in the agent's pod).
LIVE_DATA_AGENT_PUBLISHED = LIVE_DATA_AGENT + """
Here a fullstack app runs once it is published, a few minutes after your
turn ends: until then its preview shows the page with the values you passed,
and the live data starts once it is published. Say so.\
"""

# The main agent, where nothing starts an app backend.
LIVE_DATA_AGENT_STATIC = """\
LIVE DATA IN ARTIFACTS: this deployment runs no app backends, and a page cannot
fetch data from the browser (the preview and a published page reach no host
but jsDelivr). A request for live, real-time or auto-refreshing data (stock
prices, metrics, a feed) becomes a snapshot: fetch the data in the scratchpad,
hand it to `generate_artifact` as `known_data` with the time you fetched it
(timezone included) and the source, and say plainly in your reply
that the page shows data as of the time you fetched it, not live, and that
asking again or a scheduled task refreshes it. Never present a snapshot as
live, and never fake updates.\
"""

# The generator's gathering step, choosing the artifact type.
LIVE_DATA_CHOICE = (
    "\n\nLive data: when the request asks for live, real-time or "
    "auto-refreshing data and `fullstack-stateless-app` is offered, choose it: "
    "only a backend can fetch the source while the page is open. An `html-app` "
    "shows the data gathered now, as a snapshot."
)

# Every page writer: what the page itself may not do, and the snapshot it
# shows when the data was gathered into it. Says nothing of servers: the
# html-app writer's prompt carries no fullstack wording.
LIVE_DATA_PAGE = """\
- LIVE DATA: the page itself never calls an outside data service (a market
  feed, a metrics or weather API), directly or through a URL held in a
  variable: the preview and a published page reach no host but jsDelivr.
  It never makes up numbers with timers or random values either. A page
  that only shows the data gathered into it shows a snapshot: when the
  request asks for live or real-time data, say so on the page, "Data as of
  <date and time with timezone> from <source>", taken from the gathered data.
"""

# The fullstack frontend writer: the page polls its own backend.
LIVE_DATA_POLLING = """\
- LIVE DATA: a view of live or real-time data starts from the data gathered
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
