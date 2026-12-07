"""The `build-fullstack-backend` skill where the user cannot open a backend
this session starts (`ChatSessionConfig.app_backends_reachable` is False).

There `launch_backend` is not offered and a hand-built app reaches the user
only through its published preview. The stock procedure ends in
`launch_backend` and its `external_url`; a model that reads those steps with
no such tool concludes it cannot build the app at all and stops before
writing a file. This variant keeps the build contract and ends the
procedure with checks the scratchpad can run and the publish hand-off.
"""

from __future__ import annotations

from anton.core.llm.prompts import cut_spans

BACKEND_SKILL_LABEL = "build-fullstack-backend"

_CHECK_AND_REPORT = """\
6. CHECK THE FILES: No tool here starts the backend, and the user's browser cannot reach a process in this workspace. That is not a blocker: the files are the deliverable, and a hand-built app is published like a generated one. In the scratchpad named `<slug>`:
  - parse `backend.py` with `ast.parse` and check every HARD CONTRACT item;
  - when its packages import there, import `backend` and list `app.routes`; otherwise read the route decorators in the source;
  - check that every `api('/api/...')` call in `static/index.html` matches a route the backend registers, with the same method;
  - for `fullstack-stateful-app`, validate `state_manifest.json` with `StateSchema`.
  Fix what fails and check again.

7. REPORT: The app is published after the turn ends and opens in the artifact card's preview a few minutes later; an app that uses saved connections is published only after the user approves them. Tell the user that, say the app was not run in this turn, and ask them to try it in the preview. Never call it working, tested or production-ready, and give no URL or file path.

"""

_PUBLISH = """\
PUBLISH OR SHARE:
- Publishing happens on its own after the turn (step 7); there is no preview address to hand out.
"""

#: Said before the stock procedure when a customized copy of the skill no
#: longer matches the spans `published_apps_backend_skill` cuts.
PUBLISHED_APPS_BACKEND_PREFACE = (
    "On this surface `launch_backend` does not exist: skip steps that launch or preview the "
    "backend. Write the files, check them in the scratchpad named after the slug (syntax, the "
    "HARD CONTRACT, frontend calls against backend routes), and tell the user the app opens in "
    "the artifact card's preview once it is published after the turn, and that it was not run "
    "in this turn. A missing launch tool is never a reason to stop before writing the files."
)


def published_apps_backend_skill(body: str) -> str:
    """`body` (the stock skill procedure) without `launch_backend`.

    Raises ValueError when `body` no longer has one of the spans it cuts.
    """
    return cut_spans(
        body,
        (
            "so verify each item yourself before `launch_backend`.",
            "\n",
            "so verify each item yourself before you end the turn (step 6).",
        ),
        (" `launch_backend` runs the backend in this same scratchpad's venv", "\n", ""),
        ("`launch_backend` inherits", ")", "a local launch inherits"),
        ("; pass `health_path=\"/api/health\"` to `launch_backend`", "\n", "."),
        (" — `launch_backend` picks a free one and passes it in.", "\n", " — the runner passes it in."),
        (
            "`launch_backend` reads this file and installs everything",
            " Only simple lines",
            "Publishing installs everything listed here.",
        ),
        (
            " — use `launch_backend` in step 6.",
            "\n",
            ": nothing outside this workspace can reach it.",
        ),
        ("6. LAUNCH THE BACKEND:", "DEPLOYMENT NOTES:", _CHECK_AND_REPORT),
        (" (used by `launch_backend`)", ". uvicorn", ""),
        ("PUBLISH OR SHARE:\n", None, _PUBLISH),
    )
