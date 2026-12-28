---
title: Release & versioning
description: Branch policy (staging → main), the weekly release, hotfix rules, the CalVer scheme, and the automated release workflow.
---

# Release & versioning

## Branches

Anton uses two long-lived branches: `staging` and `main`.

```
feature/*, bugfix/*  ──▶  staging  ──(weekly release PR)──▶  main
hotfix               ─────────────────────────────────────▶  main  (synced back to staging)
```

### Branch policy

- **Open PRs against `staging`.** It is the integration branch, and every push
  to it publishes a release candidate (see below).
- `main` is the release branch. Only the weekly release PR and hotfixes land
  there, and every push to it publishes a stable release.

### Weekly release

1. On Friday, the `Staging Freeze` workflow blocks merges to `staging` so the
   queued changes can be tested.
2. A `staging → main` release PR, opened automatically, lists what is queued.
   It stays a draft until the freeze.
3. Merging that PR publishes the stable release and unfreezes `staging`.

### Hotfixes

Production-only fixes target `main` directly. The `Sync main to staging`
workflow brings them back to `staging`.

## Versioning: calendar-derived

The version is **derived from the release git tag**, not written by hand:
`pyproject.toml` sets `[tool.hatch.version] source = "vcs"`, so hatch-vcs reads
it off the tag at build time and `anton/__init__.py` re-exports it at runtime
via `importlib.metadata`. The scheme:

```
<MAJOR>.<YY>.<MONTH>.<DAY>.<PATCH>
```

| Field | Meaning | When it bumps |
|---|---|---|
| `MAJOR` | Milestone or breaking-change signal | Only on an announced milestone (a launch, a major rewrite, a public "X.0" event) **or** a breaking change. Intentional and announced — never automatic |
| `YY` | Last two digits of the calendar year | Auto-bumps on the first release of each January |
| `MONTH` | Month of the release (1–12) | Each release. No zero-padding |
| `DAY` | Day of the release (1–31) | Each release. No zero-padding |
| `PATCH` | Sequence number within the day | Starts at `1` each day; a second release on the same day gets `2` |

Rules:

- Nothing to write by hand — the release workflows mint the tag and hatch-vcs
  builds the wheel from it. There is
  no version file to edit.
- The version is set when the tag is cut, so the version *is* the UTC ship date.

**Worked example:**

```
2026-12-20   2.26.12.20.1    ← the day's first release
2026-12-20   2.26.12.20.2    ← a second release the same day
2027-01-05   2.27.1.5.1      ← YY changes with the year; MAJOR stays
```

**Cutover note.** Anton was on `2.0.4` under the old SemVer scheme. The first
CalVer release is `2.26.4.30.0` — keeping `MAJOR=2` (no milestone or break
warranted a bump) and letting `YY=26` carry the year. PEP 440 sees
`2.0.4 < 2.26.4.30.0`, so nothing rolls backward.

## The automated release flow

Anton publishes two streams: **stable** from `main` and **release candidates**
from `staging`.

How to ship a stable version:

1. Merge the weekly `staging → main` release PR (reviewed as usual). No
   version file to touch — the tag carries the version.
2. That's it. On merge, `.github/workflows/release.yml` automatically:
   - computes today's CalVer version and creates the matching git tag,
   - builds the wheel (hatch-vcs derives the version from that tag) and
     publishes it to PyPI,
   - publishes a GitHub release with auto-generated notes,
   - triggers `tests_e2e_release.yml` to run live e2e tests against the
     released version.

### Staging release candidates

Every push to `staging` publishes a release candidate through
`.github/workflows/publish-staging.yml`: it cuts a PEP 440 pre-release tag
(`v2.YY.M.DD.SEQrcN`), publishes a GitHub pre-release, and uploads the wheel to
PyPI, so cowork-server staging installs an immutable, versioned Anton instead of
a mutable branch or hand-pinned commit (ENG-1159). These never reach production:
resolvers ignore pre-releases unless a specifier names one, and PyPI's
`info.version` (read by the prod desktop updater) excludes them.

### What you should NOT do

- **Don't create GitHub releases manually.** The `v*` tag namespace is locked
  via a repo ruleset — only the release workflow can create them. Manual
  attempts are rejected by GitHub.
- **Don't push `v*` tags directly.** Same protection.
- **Don't hand-edit a version.** There's no version file to bump — the tag is
  the source of truth, and both publishers derive the wheel version from it.

### Out-of-band releases

If you genuinely need to release outside the normal flow (an admin hotfix),
coordinate with `@mindsdb/infrastructure` to bypass the tag ruleset. The e2e
workflow's version-match guard still verifies the release tag matches
`anton.__version__` and fails loudly on mismatch.

## Review of CI changes

Everything under `.github/` is owned by `@mindsdb/infrastructure` through an
organization ruleset. PRs touching workflows, actions, or release configuration
require their review before merge.

For the contribution workflow itself (forks, PRs, review), see
[Contributing](/developer/contributing). For how users receive updates, see
[Updating](/start/updating).
