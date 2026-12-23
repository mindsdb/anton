---
title: Contributing
description: How to contribute to Anton — workflow, branch targets, running tests, issues, review process, and community channels.
---

# Contributing

Anton is open source (repo: [mindsdb/anton](https://github.com/mindsdb/anton)),
and contributions are welcome from anyone — whether that's reporting bugs,
improving documentation, testing, or contributing code.

## Ways to help

- Reporting bugs
- Improving documentation
- Testing Anton and sharing feedback
- Discussing implementation ideas
- Submitting bug fixes
- Proposing new features
- Improving examples, tests, or developer experience

## Code contributions: fork-and-pull

The standard workflow, per `CONTRIBUTING.md`:

1. Fork the Anton repository.
2. Clone your fork locally.
3. Create a new branch for your changes.
4. Make your changes.
5. Add or update tests when needed.
6. Run the tests locally.
7. Commit with a clear commit message.
8. Push your branch to your fork.
9. Open a pull request.
10. Make sure all CI checks pass.

Before opening a pull request, sync your fork with the latest upstream changes.

### Which branch do PRs target?

There is a known inconsistency between the two documents in the repo:
`CONTRIBUTING.md` says to open PRs against `main`, while the root README's
branch policy routes all non-hotfix feature work through `dev`
(`dev → staging → main`, with `main` reserved for promotions and hotfixes).
**When in doubt, follow the branch policy in
[Release & versioning](/developer/release-and-versioning)** — open feature PRs
against `dev`, and reserve `main` for production hotfixes.

## Running the tests locally

The test suite uses pytest with `asyncio_mode = "auto"` (configured in
`pyproject.toml`, under `[tool.pytest.ini_options]`). From a clone:

```bash
uv sync --group dev     # installs pytest + pytest-asyncio
uv run pytest tests/
```

Useful subsets while developing:

```bash
uv run pytest tests/test_acc.py     # one module
uv run pytest -k cerebellum         # by keyword
```

Some tests are marked `stub_only` (they require the stub server and are
skipped when `--live` is passed). New behavior should come with tests — see
the existing patterns under `tests/` (pure-function tests, session-faking
wiring tests, JSON-fixture replays in `tests/fixtures/`).

## How CI runs the tests

Two jobs run the cases that the Linux shards skip, and a skipped case fails either job. The `native-browser` job runs on macOS: it runs the HTML lint tests with a pinned Electron binary, the launcher's refusal on a host without Landlock, and the cases that need a file system that ignores letter case. The `sandbox-packages` job installs the `scratchpad` and `app-backend` dependency groups and LibreOffice, then runs the tests that need them.

Three test files call live providers, and each skips its cases when its key is missing:

- `tests/test_verifier_verdict_live.py` and `tests/test_finish_authorization_live.py` run in the [verifier eval workflow](https://github.com/mindsdb/anton/blob/main/.github/workflows/verifier-eval.yml) with the repository's `MINDSHUB_API_KEY`. They run on pull requests that change the verifier, the finish-authorization check, or either eval.
- `tests/test_web_tools_live.py` runs by hand. CI holds no Anthropic, Exa, or Brave key. Its one OpenAI key, `ANTON_OPENAI_API_KEY`, goes only to the release workflow's live E2E run. That run gates publishing, so a web-search outage there would block a release, and a pull-request workflow would hand the key to code from pull requests. Run the file with `uv run --locked --group dev pytest tests/test_web_tools_live.py -v -rs` before you change a provider's web-tool wire format. Each class runs when its key is set in the environment or the repository-root `.env`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `EXA_API_KEY`, or `BRAVE_API_KEY`. `TestMindsPassthroughLive` stays skipped until the mdb.ai passthrough agent translates web tools, as its skip mark says. `TestWebFetchLive` needs no key and runs in the unit shards.

CI runs four unit-test shards on separate runners while stub E2E runs alongside them. Each shard collects the full unit suite, then selects whole files using a stable hash of their repository-relative paths. Separate checkouts keep the shared scratchpad workspaces isolated. The `run-tests` check requires every shard, stub E2E, the `sandbox-packages` job, the `native-browser` job, and the Windows installer tests to succeed; failed or skipped jobs cannot pass the gate. Test durations are printed for the slowest 20 cases.

The [PR workflow](https://github.com/mindsdb/anton/blob/main/.github/workflows/pr-tests.yml) starts a fresh suite when a PR into `staging` or `main` opens, reopens, or receives a commit. A new revision cancels older PR tests. The older commit then shows failed `run-tests` checks whose errors name the cancellation. Dependency labels and scratchpad image builds use their own workflows.

On a same-repository `staging` to `main` promotion, the check can link to the complete passing [staging suite](https://github.com/mindsdb/anton/blob/main/.github/workflows/publish-staging.yml) for the same Git tree and runner classes. CI waits up to six minutes while a matching staging test group is queued or running. A group that is still incomplete after six minutes falls back to a fresh run against the PR merge commit. The fresh run starts at once if no staging run matches, if a selected staging test job failed or was canceled, if the merge tree changed, or if the PR comes from a fork. It also starts two minutes into the wait if the matching staging run has created no jobs yet, because an earlier staging run still holds the queue. The PR also runs fresh tests when the staging tests started more than seven days ago. A release, publish, or image job that fails or is canceled after the selected staging tests passed does not void them. Each selected test job must still pass.

Without shard options, pytest still runs the full selected suite. To reproduce one CI shard:

```sh
uv run --locked --group dev pytest tests/ --ignore=tests/e2e --shard-index 0 --shard-count 4 --durations=20
```

Run indices 0 through 3 in separate checkouts to reproduce all shards concurrently. Stub E2E uses `uv run --locked --group dev pytest tests/e2e/ --durations=20`.

## Stub model endpoint

`tests/e2e/stub_server.py` is an OpenAI-compatible endpoint that answers from a script. You can hold a call silent, stream tool arguments slowly, or cut a reply at its budget. The e2e tests use it, and you can run it on its own to try Cowork or the CLI against a slow model:

```bash
uv run --group dev python -m tests.e2e.stub_server --port 8765 --streamed 'hold:360:done' --keepalive-s 15
```

That holds every streamed call for 6 minutes, sending `: keepalive` every 15 seconds, then answers "done". Non-streamed calls answer at once. Point a client at `http://127.0.0.1:8765/v1` with any API key and the model `stub-model`.

Repeat `--streamed` to give a sequence of steps; the last one repeats. The steps are `text:<s>`, `hold:<secs>[:<s>]`, `slow_args:<secs>[:<tool>[:<json>]]`, `silent_args:<secs>[:<tool>[:<json>]]`, `length_cut` and `trickle:<secs>:<every>`. The module docstring says what each one sends. To change the script while the stub runs, post `{"streamed": [...], "keepalive_s": 15}` to `/_stub/script`. `GET /_stub/requests` lists each request's path, stream flag, token budget and `tool_choice`.

## Updating dependencies

`uv.lock` selects the dependencies used by CI and release checks. Docker uses `uv sync --locked --no-dev --group scratchpad`; the scratchpad group includes `boto3` and its dependencies in that same lock. Its initial SDK selection matches the successful image build on October 21, 2026. Existing runtime selections are unchanged.

`anton/release-requirements.txt` is generated from the runtime lock with markers and artifact hashes. Both release archives include it. CI rejects a stale export or an archive with a different export. Wheel, source and Git smoke installs install the hashed registry requirements first, then Anton without resolving dependencies again.

The shell and PowerShell installers and the CLI auto-updater resolve one release tag to a commit and use that commit's requirements as constraints. They refuse missing or empty exports before replacing the installation. Rerun the installer to select a newer release; a generic `uv tool upgrade` does not apply this contract. These tool installs constrain versions; the release smoke tests additionally enforce artifact hashes.

To update a dependency deliberately:

```sh
# Advance tool.uv.exclude-newer in pyproject.toml to the reviewed cutoff first.
uv lock --upgrade-package <package-name>
python scripts/release_contract.py
uv sync --locked --group dev
uv run --locked --group dev pytest
```

Review the lock and export diffs together, then publish through the normal release checks. Changing a source file does not update dependency versions. Public `Requires-Dist` keeps compatibility ranges for library consumers; an independent `pip install anton-agent` resolves those ranges. Python, build backends and operating-system packages remain separate image inputs. Packages an agent explicitly installs during a task remain runtime user work.

## Feature requests and bug reports

GitHub Issues track bugs, feature requests, and improvements. Before opening a
new one, check whether a similar issue already exists; if not, open a
[new issue](https://github.com/mindsdb/anton/issues) and fill out the required
information.

When reporting a bug, include:

- What you expected to happen
- What actually happened
- Steps to reproduce
- Relevant logs, screenshots, or environment details, if available

## Pull request review process

Pull requests are reviewed regularly by the maintainers. Keep your PR focused,
easy to review, and include enough context about the change. If reviewers leave
feedback or questions, respond so the review can move forward.

Two ownership notes from the repo's dev guidelines:

- Anything under `.github/` (workflows, actions, release configuration) is
  owned by `@mindsdb/infrastructure` through an organization ruleset and
  needs their review.
- Version bumps (`__version__` in `anton/__init__.py`) only happen in
  dedicated bump PRs as part of the release flow — don't include them in
  feature PRs. See [Release & versioning](/developer/release-and-versioning).

## Community

- [Slack community](https://mindsdb.com/joincommunity) — questions and
  discussion with the MindsDB team
- [GitHub Discussions](https://github.com/mindsdb/mindsdb/discussions)
- [MindsDB Monthly Community Newsletter](https://mindsdb.com/newsletter/?utm_medium=community&utm_source=github&utm_campaign=mindsdb%20repo) —
  announcements, releases, and events

## Code of Conduct

This project follows the
[Contributor Code of Conduct](https://github.com/mindsdb/anton/blob/main/CODE_OF_CONDUCT.md).
By participating, you agree to follow its terms.

## Where to start reading code

New to the codebase? Start with the
[Architecture overview](/developer/architecture) for the map, then
[Brain mapping](/developer/brain-mapping) for the naming. If you want a
well-scoped first contribution, adding a
[data source definition](/developer/adding-a-datasource) is markdown-only and
touches no Python.
