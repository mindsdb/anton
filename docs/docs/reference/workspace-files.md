---
title: Workspace files
description: Every file and directory Anton keeps under the project .anton/ folder and the global ~/.anton/ folder.
---

# Workspace files

Anton keeps its state in two places: a `.anton/` folder inside each workspace (project scope) and `~/.anton/` in your home directory (global scope). Almost everything is plain text — and most of it is safe to open and edit.

## Project scope — `.anton/` in each workspace

| Path | What it is | Safe to edit by hand? |
|---|---|---|
| `.anton/.env` | Workspace configuration variables and local secrets (memory mode, toggles, keys scoped to this workspace) | Yes — standard `KEY=value` lines |
| `.anton/anton.md` | Your project context — instructions Anton reads at conversation start. Anton never writes to it. See [Project context](/teach/project-context) | Yes — it's yours by design |
| `.anton/memory/rules.md` | Project-specific behavioral rules under `## Always`, `## Never`, `## When` sections | Yes — keep the section headings and one bullet per entry |
| `.anton/memory/lessons.md` | Project-specific facts Anton learned while working here | Yes — one bullet per entry |
| `.anton/memory/topics/*.md` | Deeper project notes organized per subject, loaded on demand | Yes |
| `.anton/episodes/*.jsonl` | Session archive — one file per session, named `YYYYMMDD_HHMMSS.jsonl`. See [Episodes and recall](/teach/episodes-and-recall) | Better not — delete whole files if needed, or use `/memory episodes delete <n>` |
| `.anton/artifacts/` | User-facing outputs (HTML apps, docs, datasets). One subfolder per artifact, each carrying a `metadata.json` and a `README.md` rendered from it | The outputs are yours to use; avoid hand-editing `metadata.json` |
| `.anton/scratchpad-venvs/` | Isolated Python environments for Anton's code execution, one per scratchpad | No — managed automatically; safe to delete to reclaim space (rebuilt on demand) |
| `.anton/context/`, `.anton/learnings/` | Legacy formats from older versions, migrated automatically into `memory/` on first run after upgrading (originals preserved). See [The learnings command](/teach/learnings-cli) | Leave as-is |

## Global scope — `~/.anton/`

| Path | What it is | Safe to edit by hand? |
|---|---|---|
| `~/.anton/.env` | Global configuration — LLM provider and API keys, search-provider key, terms consent. Shared across all workspaces; workspace `.env` values win on conflict | Yes — standard `KEY=value` lines |
| `~/.anton/memory/profile.md` | Your identity profile — name, timezone, preferences. Global only; there is no project profile | Yes |
| `~/.anton/memory/rules.md` | Global rules that apply in every workspace | Yes |
| `~/.anton/memory/lessons.md` | Global lessons — knowledge useful across any project | Yes |
| `~/.anton/memory/topics/*.md` | Global per-subject notes | Yes |
| `~/.anton/skills/<label>/` | The skill library — one directory per saved skill, shared across all projects. See [Skills](/teach/skills) | Procedure yes, metadata carefully (below) |
| `~/.anton/skills/<label>/meta.json` | Skill metadata — label, name, when-to-use cue | Carefully — keep it valid JSON |
| `~/.anton/skills/<label>/declarative.md` | The step-by-step procedure Anton follows | Yes — hand-tuning the procedure is encouraged |
| `~/.anton/skills/<label>/chunks.md` | Optional higher-level recipes (present in later-stage skills) | Yes, if present |
| `~/.anton/skills/<label>/code/` | Optional runnable helper modules (present in later-stage skills) | Yes, if present |
| `~/.anton/skills/<label>/requirements.txt` | Optional dependencies for a skill's helper code | Yes, if present |
| `~/.anton/skills/<label>/stats.json` | Per-skill usage counters | No — let Anton track usage |
| `~/.anton/datasources.md` | Your custom data-source engine definitions — Anton appends here when it builds a custom integration, and you can add your own. See [Custom integrations](/connect/custom-integrations) | Yes |
| `~/.anton/scratchpad-venvs/` | Fallback location for scratchpad environments when no workspace path applies | No — managed automatically; safe to delete |

## Folder permissions and recovery

The CLI checks the project's `.anton/` and the global `~/.anton/` before loading their settings. It refuses a linked project folder. You can still link your global folder to another directory you own, including a dotfiles setup. Anton tightens that directory. A linked data vault must already prevent other accounts from writing to it.

### macOS and Linux

Anton creates or tightens both directories to `0700` and the home settings file to `0600`. A migration also removes group and other permissions from project subdirectories. It leaves the modes of existing home subdirectories alone. Ordinary new files still follow the process umask.

On Linux, Anton checks the mount table before accessing private folders. A FUSE mount belonging to another account can control what a file lookup returns. If Anton reports one, ask an administrator to verify and unmount it before retrying. If a missing private folder makes the path ambiguous, create the exact directory with mode `0700` in a trusted parent. A question mark can stand for an unprintable character in a displayed path. Verify the actual name before making changes.

### Windows

The project directory must belong to you, SYSTEM or Administrators. Anton disables inheritance from the parent and replaces the directory's access list with inheritable full control for those three principals. It preserves plain deny entries, removes conditional and object-specific denies and replaces existing grants, including OWNER RIGHTS. Explicit grants on children remain. Anton checks the list again after changing it and refuses a list it cannot read in full or verify.

The global directory keeps its Windows profile permissions. A linked global directory outside the profile receives the project access list. On drives that cannot preserve read-only attributes when splitting a hard link, Anton refuses the operation. Close programs using the file or move your workspace to a supported drive.

### What an upgrade changes

Anton checks names it uses on each startup. It also walks older folders once, without following links or crossing detected filesystem boundaries, and separates files with other names when another account might have created those names. It records completion in `.private-tree-checked` in a project or `.hard-links-cut` at home, with a `.done` fallback if the name is occupied. A Windows home inside the profile needs no walk. A folder restored with wider access is checked again. An unfinished migration is retried.

**Back up important scratchpad work before upgrading.** Anton removes both `scratchpad-sessions` and `scratchpad-venvs` when another account could have changed the saved state. A group write bit counts when a non-administrator other than you belongs to the group or membership cannot be determined. A group containing only you and administrators does not count. An unreadable entry alone produces a warning. On Windows, replacing the project access list triggers this cleanup. The scratchpad recreates its folders. Avoid restoring executable snapshots from untrusted storage.

### If a folder or file is refused

- **Project unavailable.** Verify the owner, permissions and named entry. A disk or permissions error stops the affected operation. Fix the underlying error and retry, or choose a different workspace with `--folder`.
- **Home unavailable.** You can use a separate project without global memory, connections or skills. Setup uses temporary storage for the current run when it cannot use the home settings.
- **Entries left by an elevated run.** In `~/.anton` only, Anton keeps readable, trusted root-owned entries and can copy a readable file into a user-owned file before saving. It skips inaccessible or writable-by-others leftovers individually and names them. A link controlled by another account still refuses the folder. Ask an administrator to verify each listed entry before repairing its ownership. Avoid recursive changes, mounted folders and links. Changing a hard link affects every name of the same file.
- **Settings omitted.** The CLI checks the files it reads, including `~/.cowork/.env` and the working folder's settings inside Cowork storage. Review any file another account could have changed before restricting write access. Analytics and automatic updates stay off for the process if an omitted file might contain an opt-out. A later session checks repaired inputs again.
- **Read-only or limited filesystems.** Anton still checks ownership where supported and warns when it cannot enforce private modes or access lists. Use a local filesystem that supports permissions to keep other accounts out.

Managed hosts can retain the operator's workspace and home permissions. All sessions in one process must use the same `private_workspace` policy.

## Rules of thumb

- **Markdown files are yours.** Memory, topics, profile, skills' procedures, `anton.md`, `datasources.md` — open and edit freely. Anton picks up changes in the next conversation.
- **JSON and JSONL files are Anton's bookkeeping.** Prefer the chat commands (`/memory`, `/skill`) over hand-editing them.
- **Environments are disposable.** Anything under `scratchpad-venvs/` can be deleted; Anton rebuilds what it needs.
