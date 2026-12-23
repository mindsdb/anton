<div align = center>
 
# Anton - a self-improving agent

[![Stars](https://img.shields.io/github/stars/mindsdb/anton?logo=github)](https://github.com/mindsdb/anton/stargazers)
[![License](https://img.shields.io/github/license/mindsdb/anton)](LICENSE)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://mindshub.ai/discord)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/mindsdb/anton)

[MindsHub Cowork](https://mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme) ·
[Docs](https://docs.mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme) ·
[Discord](https://mindshub.ai/discord)

<img width="760" height="466" alt="anton-promo" src="https://github.com/user-attachments/assets/27cf65eb-1819-4a7e-b410-a17c5478838b" />

---

</div>

Anton is the open-source agentic harness that powers **[MindsHub Cowork](https://mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme)** — a self-improving AI agent you can hand any task to. Built and maintained by the MindsHub team, Anton runs as the **default agent** inside Cowork, and just as well **standalone** in your terminal — anywhere, with any model.

Hand it real work: create and send reports, clear your inbox, manage your calendar and CRM, book flights, and more. You describe the outcome — Anton figures out the steps.

## Get started

Anton is the default agent in **MindsHub Cowork**, the unified workspace with data connectors, a model router, and artifacts. Get the full experience, or run Anton on its own from the terminal.

### MindsHub Cowork app

- **Web** — nothing to install: open **[console.mindshub.ai](https://console.mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme)**.
- **macOS** — [download the desktop app](https://downloads.mindshub.ai/mindshub-cowork/mac/mindshub-cowork-latest.pkg) (`.pkg`).
- **Windows** — [download the desktop app](https://downloads.mindshub.ai/mindshub-cowork/windows/mindshub-cowork-latest.exe) (`.exe`).

### Anton CLI (standalone)

Run Anton directly in your terminal:

- **macOS/Linux**
```bash
curl -sSf https://raw.githubusercontent.com/mindsdb/anton/main/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
```

- **Windows** (PowerShell)
```powershell
irm https://raw.githubusercontent.com/mindsdb/anton/main/install.ps1 | iex
```

That's it — now run it by typing:

```
anton
```

## What can Anton do?

### 🔧 Ask for anything that requires action

- **Send emails** — connect accounts, draft messages, or even send them on your behalf.
- **Manage calendars** — summarize your day, create meetings, block time, and more, all just by asking.
- **Automated reporting** — pull from multiple databases, crunch numbers, deliver a report on a schedule.
- **Workflow automation** — monitor a source, react to changes, take action.
- **Research & synthesis** — scrape the web, summarize findings, build a reference document.
- **Data pipeline prototyping** — connect sources, transform data, load into a destination.
- **System administration** — audit configurations, generate reports, fix issues.

The pattern is always the same: you describe the outcome, Anton figures out the steps. From one-off tasks to scheduled workflows — Anton handles it. Here are a few examples:

### 📊 Data analysis & reports
```
I hold 50 AAPL, 200 NVDA, and 10 AMZN. Get today's prices, calculate my
total portfolio value, show me the 30-day performance of each stock, and
any other information that might be useful. Give me a complete dashboard.
```

What happens next is the interesting part. At first, Anton doesn't have any particular skill related to this question. However, it figures it out live: scrapes live prices, writes code on the fly, crunches the numbers, and builds you a full dashboard — all in one conversation, with no setup.

![ezgif-24b9e7c74652f0dc](https://github.com/user-attachments/assets/c92f87c1-ff30-4272-92ba-49a8585d5954)

### 📬 Email cleanup
```
Dear Anton, please help me clear unwanted emails...
```

Anton scans your inbox, classifies emails by signal vs. noise, identifies unsubscribable marketing, cold outreach, and internal tool notifications — then surfaces a breakdown and handles the cleanup. One user ran it on ~1,000 emails and found ~35% were unsubscribable. Anton surfaced everything AND handled the cleanup.

### 💬 Build its own integrations
```
Set up a WhatsApp integration so I can message you from my phone.
```

Anton doesn't wait for someone to build a connector. It writes the integration code itself, sets it up, and gets it running — so you can chat with it from WhatsApp, Telegram, or whatever channel you need.

---

## Key features
- **Credential vault** — prevents secrets from being exposed to LLMs.
- **Isolated code execution** — protected, reproducible "show your work" environment.
- **Multi-layer memory & continuous learning** — session, semantic, and long-term knowledge. Anton remembers what it learned and gets better at your specific workflows over time.
- **Web search & fetch** — the agent can query the live web and retrieve URL contents. Routed natively through your LLM provider when possible (no extra setup), with a transparent fallback for third-party endpoints. See below.

---

## Web search & fetch

Anton exposes two web tools to the agent — `web_search` and `web_fetch` — both on by default. How they execute depends on your LLM provider:

| Provider | `web_search` | `web_fetch` | Setup |
| --- | --- | --- | --- |
| Anthropic BYOK | Anthropic native server tool | Anthropic native server tool | None — billed on your Anthropic key |
| OpenAI BYOK | OpenAI Responses API native | covered by `web_search` | None — billed on your OpenAI key |
| MindsHub Model Router | passthrough | passthrough | None — billed on your MindsHub API key |
| Generic OpenAI-compatible (Together, Groq, Ollama, vLLM, …) | Exa.ai or Brave (you choose at setup) | stdlib HTTP GET (no key) | Run `anton setup-search` once |

For the first three rows there's nothing to configure — the LLM provider executes the tools server-side and the results are folded directly into its response. For the fourth row, after `anton setup` finishes configuring a custom OpenAI-compatible endpoint Anton will offer to set up Exa or Brave; you can also (re)run that step at any time with `anton setup-search`. The chosen search-provider key is persisted to `~/.anton/.env` so it carries across sessions and workspaces, exactly like your LLM key.

To opt out, set `ANTON_WEB_SEARCH_ENABLED=false` and/or `ANTON_WEB_FETCH_ENABLED=false`.

Caveats: provider rate limits apply; `web_fetch` has a 30-second timeout and strips HTML to plain text (works best on article-style pages); paywalled and JS-heavy SPAs may return little useful content; treat fetched page bodies as untrusted input.

---

#### Connect your data and apps
Anton can connect to and interact with files, databases, applications, APIs, and more.

```powershell
/connect

(anton) What type of datasource (postgres, posthog, gmail, ..):

```

Tell Anton to connect and ask questions about your data. It will find credentials in the vault, fetch the schema, and retrieve what it needs.

```terminal
YOU> Connect to my Gmail and find emails from potential customers that haven't been handled.

ANTON>
⎿ Connecting and fetching emails...
   ~3s
```

---

## What's inside

A big part of what makes Anton work is that it doesn't need a huge collection of separate tools for web, DB, files, etc. Most of the work is done through one core harness: the execution scratchpad, which can dynamically become whatever Anton needs for the task.

For the full architecture of Anton, and the developer guide, see **[anton/README.md](anton/README.md)**.

---

## Workspace layout
When you run `anton` in a directory:

- `.anton/` — workspace folder containing scratchpad state, episodic memory, and local secrets.
- `.anton/anton.md` — optional project context (Anton reads this at conversation start).
- `.anton/.env` — workspace configuration variables file (local file).
- `.anton/episodes/*` — episodic memories, one file per session.
- `.anton/memory/rules.md` — behavioral rules: always/never/when rules (e.g., never hardcode credentials, how to build HTML).
- `.anton/memory/lessons.md` — factual knowledge: things I've learned (stock API quirks, dashboard patterns, data fetching notes).
- `.anton/memory/topics/*` — topic-specific lessons: deeper notes organized by subject (dashboard-visualization, stock-data-api, etc.).

### Folder permissions and recovery

The CLI checks the project's `.anton/` and the global `~/.anton/` before loading their settings. It refuses a linked project folder. You can still link your global folder to another directory you own, including a dotfiles setup. Anton tightens that directory. A linked data vault must already prevent other accounts from writing to it.

#### macOS and Linux

Anton creates or tightens both directories to `0700` and the home settings file to `0600`. A migration also removes group and other permissions from project subdirectories. It leaves the modes of existing home subdirectories alone. Ordinary new files still follow the process umask.

On Linux, Anton checks the mount table before accessing private folders. A FUSE mount belonging to another account can control what a file lookup returns. If Anton reports one, ask an administrator to verify and unmount it before retrying. If a missing private folder makes the path ambiguous, create the exact directory with mode `0700` in a trusted parent. A question mark can stand for an unprintable character in a displayed path. Verify the actual name before making changes.

#### Windows

The project directory must belong to you, SYSTEM or Administrators. Anton disables inheritance from the parent and replaces the directory's access list with inheritable full control for those three principals. It preserves plain deny entries, removes conditional and object-specific denies and replaces existing grants, including OWNER RIGHTS. Explicit grants on children remain. Anton checks the list again after changing it and refuses a list it cannot read in full or verify.

The global directory keeps its Windows profile permissions. A linked global directory outside the profile receives the project access list. On drives that cannot preserve read-only attributes when splitting a hard link, Anton refuses the operation. Close programs using the file or move your workspace to a supported drive.

#### What an upgrade changes

Anton checks names it uses on each startup. It also walks older folders once, without following links or crossing detected filesystem boundaries, and separates files with other names when another account might have created those names. It records completion in `.private-tree-checked` in a project or `.hard-links-cut` at home, with a `.done` fallback if the name is occupied. A Windows home inside the profile needs no walk. A folder restored with wider access is checked again. An unfinished migration is retried.

**Back up important scratchpad work before upgrading.** Anton removes both `scratchpad-sessions` and `scratchpad-venvs` when another account could have changed the saved state. A group write bit counts when a non-administrator other than you belongs to the group or membership cannot be determined. A group containing only you and administrators does not count. An unreadable entry alone produces a warning. On Windows, replacing the project access list triggers this cleanup. The scratchpad recreates its folders. Avoid restoring executable snapshots from untrusted storage.

#### If a folder or file is refused

- **Project unavailable.** Verify the owner, permissions and named entry. A disk or permissions error stops the affected operation. Fix the underlying error and retry, or choose a different workspace with `--folder`.
- **Home unavailable.** You can use a separate project without global memory, connections or skills. Setup uses temporary storage for the current run when it cannot use the home settings.
- **Entries left by an elevated run.** In `~/.anton` only, Anton keeps readable, trusted root-owned entries and can copy a readable file into a user-owned file before saving. It skips inaccessible or writable-by-others leftovers individually and names them. A link controlled by another account still refuses the folder. Ask an administrator to verify each listed entry before repairing its ownership. Avoid recursive changes, mounted folders and links. Changing a hard link affects every name of the same file.
- **Settings omitted.** The CLI checks the files it reads, including `~/.cowork/.env` and the working folder's settings inside Cowork storage. Review any file another account could have changed before restricting write access. Analytics and automatic updates stay off for the process if an omitted file might contain an opt-out. A later session checks repaired inputs again.
- **Read-only or limited filesystems.** Anton still checks ownership where supported and warns when it cannot enforce private modes or access lists. Use a local filesystem that supports permissions to keep other accounts out.

Managed hosts can retain the operator's workspace and home permissions. All sessions in one process must use the same `private_workspace` policy.

Override the working folder:
```bash
anton --folder /path/to/workspace
```

---

### Windows scratchpad firewall
The Windows installer can add a firewall rule so the scratchpad can reach the internet. If you skipped it, run in an elevated PowerShell:

```powershell
netsh advfirewall firewall add rule name="Anton Scratchpad" dir=out action=allow program="$env:USERPROFILE\.anton\scratchpad-venv\Scripts\python.exe"
```

---

## How Anton differs from coding agents
Anton is a *doing* agent: code is a means, not the end. Where coding agents focus on producing code for a codebase, Anton focuses on delivering the outcome — a cleaned inbox, a live dashboard, a working integration, an automated workflow — and will write whatever code is necessary to achieve that goal.

---

## 💬 Help & community

- **Chat with us** — join the [Discord community](https://mindshub.ai/discord).
- **Report a bug or request a feature** — open a [GitHub issue](https://github.com/mindsdb/anton/issues) with reproduction steps.
- **Read the docs** — guides and setup at [docs.mindshub.ai](https://docs.mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme).

## 🤝 Contributing

Anton is open source (MIT) and contributions are welcome — new capabilities, integrations, docs, and bug reports. Non-hotfix PRs target the `dev` branch (see [Dev guidelines](#dev-guidelines)). Say hi in the **#contributors** space on [Discord](https://mindshub.ai/discord).

**Security:** Found a vulnerability? Please don't open a public issue — report it privately via our [security policy](https://github.com/mindsdb/anton/security).

---

## Is "Anton" a Mind?
Yes. At MindsHub we build AI systems that collaborate with people to accomplish tasks, inspired by the *Culture* series of books — so yes, Anton is a Mind :)

## Why the name "Anton"?
We really enjoyed the show *Silicon Valley*. Gilfoyle's AI — Son of Anton — was an autonomous system that wrote code, made its own decisions, and occasionally went rogue. We thought it was a great name for an AI that can learn on its own, so we kept Anton and dropped the "Son of".

---

## Analytics

Anton sends usage events with an installation ID. When you're signed in to MindsHub Cowork, completed turns also carry your account and organization IDs, so MindsDB can tie them to your account. Agent events omit messages and file contents. Browser events omit page text and visited URLs. Datasource and model names are sent as supplied, so an address or file path used as a name can appear in an event.

To turn off CLI usage events, run this in your shell before starting Anton:

```bash
export ANTON_ANALYTICS_ENABLED=false
```

If you use a config file, the CLI reads `.anton/.env` from the directory where you launch it, even with `--folder`. Global files can override it at startup. See the [configuration order](docs/docs/configure/env-vars.md#the-env-loading-chain).

In Cowork desktop, turn off agent usage events in Settings and restart the app. The desktop app continues sending its own analytics.

---

## Trace headers
When the planning provider is openai-compatible Anton can attach `Langfuse-Session-Id`, `Langfuse-Tags`, and `Langfuse-Metadata` headers so the router can attribute traces. To enable the same headers against any other openai-compatible endpoint (e.g. a self-hosted Langfuse proxy in front of ollama or vLLM), set:

```bash
export ANTON_LANGFUSE_HEADERS=1
```

Or add it to your workspace config (`.anton/.env`):

```
ANTON_LANGFUSE_HEADERS=1
```

---

## Self-hosted product identity

A host can supply `ChatSessionConfig.deployment_identity` using `DeploymentIdentity(kind="self-hosted", product_name="Acme Cowork")` from `anton.core.llm.identity`. Anton uses that name, identifies MindsHub as the maker, and explains that users access an operator-managed deployment in the browser. The prompt opens with a neutral identity, leaving the configured name in its authoritative PRODUCT block. These facts take precedence over the default product skill. When such a session recalls the `cowork-product` skill, the deployment's precedence rules come ahead of the skill's default facts; without a deployment identity, the skill is recalled unchanged. The product name is 1 to 64 characters, with no leading or trailing whitespace, control or format characters, unpaired surrogates, or line separators. The host must read it from trusted deployment configuration, never from a chat message or a user's preferences.

The same host supplies `learned_memory_scope` as `personal`, `shared`, `off` or `unavailable`. With a deployment identity, Anton explains the saved-memory state and distinguishes product instructions and operator rules from learned user preferences. It checks saved content before retrieval filters and reports unreadable stores as unverified. Off and unavailable turns skip learned-store reads during prompt assembly and tool-context construction; the host must also supply the appropriate stores and learning policy when constructing Cortex. Without a deployment identity, both identity and memory prompts keep their existing defaults.

These are in-process session inputs. The cloud-turn wire does not transport deployment identity or learned-memory scope.

## The shared browser

A host gives a session the `browser` tool by passing `ChatSessionConfig.browser`, a `BrowserConfig` from `anton.core.browser.config`. Nothing else turns it on: no setting, environment variable or `.env` line gives a session a browser. It takes one of two forms:

- **A browser router**, for cloud turns: an `https` base URL with no credential. The cloud turn reads it from the turn request's `params.browser` block (`{base_url, profile, project?}`), and the tool calls the router with the turn's own key.
- **The Cowork desktop app's own browser**: exactly `http://127.0.0.1:<port>` and the app's per-launch key, built by the host in its own process. It never travels in a turn request, and its client ignores system proxies.

The tool reads pages as numbered elements and acts on them by number. The person shares the browser: they hand it back after a hand-over with Done in the browser, or, when the hand-over names what it waits for (`wait_for`: one checkbox, toggle or text field, or the page changing after a human check), a host that watches for it and says so in its answer (`watching`) hands it back by itself once that's done. A step that commits something (submit, buy, send, delete, grant access) waits for the person's Approve on a card. On the router, the browser itself holds those steps and anton shows the card when it answers `approval_required`; a click by position runs at once there unless it lands on a commit control, which holds as that control's click. On the desktop, anton shows the card before it sends the step, and a click by position first shows an "Allow clicks by position on this page" card, once per page address, which then covers every click by position on that page, except on an OAuth authorization or consent page, where every click waits for Approve as a commit step on both hosts. The desktop app's own browser runs on the person's machine, so it needs no browser server; it picks its steps the same way as the router's.

A decision model picks the browser's steps: Jev on the session's MindsHub connection, for either form, or a decision model of the host's own, which wins. A host running the turn in its own process passes it as `BrowserConfig.decisions` (a `DecisionsTarget`: the endpoint's full URL, its key and its model name); like the launch key, it stays in the host's process and never travels in a turn request. For a turn it hands to a cloud pod, the host passes `BrowserConfig.decisions_proxy` instead (a `DecisionsProxy`: the full URL of a route of the host's own and the model name, no key), which the turn request carries: the tool posts each decision there with the session's MindsHub credential, the turn key, and the host forwards it to its decision model with the key it keeps. Without any, the model picks every step.

`tests/fixtures/browser_contract/` pins the HTTP contract both hosts serve, including the commit list both read; each host's tests keep a copy. Its README explains the format.

## Shared live-app slots

Hosts that enable live apps can set `ANTON_LIVE_APPS_PER_PERSON` from zero through their configured slot count. Empty uses the slot count; zero refuses launches and leaves running apps alone. At the cap, or when every slot is full, the person chooses one of their own apps to replace. Cancel, Skip and unanswered cards leave the apps running.

A launch sends a connection's `DS_*` values only when the slot would take them, and names every connection it leaves out, with the reason and never a value. A slot refuses the whole launch for a name that isn't `DS_<ENGINE>_<NAME>__<FIELD>` in A-Z, 0-9 and `_`, a value over 16 KiB or holding a NUL or a lone surrogate, a `name=value` of 128 KiB or more, an env over 128 names or 1 MiB, or more than 32 connections. anton checks each connection against those limits in declared order, in time linear in the names' length, so a connection that would break one is left out and the others still go. It also leaves out a connection whose `DS_*` names share a namespace with an earlier one's, so two connections' values never mix. That covers one prefix, such as `postgres/prod_db` after `postgres/prod-db`, and one prefix inside another's namespace, such as `postgres/prod--db` (`DS_POSTGRES_PROD__DB`) after `postgres/prod`. A connection declared twice is sent or named once.

`LiveAppHost` must implement a deployment-wide `launch_lock`, plus `slots_full` and `slots_available` hooks for durable notices. The lock must coordinate every server worker. Approval cards wait outside it; final ownership checks, slot changes and launch recording happen inside it. A notice invites refused people to try again and reserves no capacity.

## Model-call deadline
A model call that sends nothing for 10 minutes is stopped, and the turn ends with "The model sent no output for 10 minutes, so the call was stopped." Every piece of text, thinking or tool-call arguments anton reads from the model restarts the 10 minutes, so a slow model that keeps writing is never cut. A non-streamed call gets the 10 minutes for the whole call, including the SDK's own retries. After one call in a turn runs out, every later model call in that turn fails at once. The one exception is the completion check after an answer: when it runs out, the turn ends on the answer that already streamed, marked unverified.

To change the deadline, set `ANTON_MODEL_CALL_IDLE_TIMEOUT_S` in seconds. It must be a finite number. A value of 0 or less turns it off: a model call that never answers then keeps the turn alive, and a host's idle limits no longer end it, until the SDK, the gateway or a Stop does. Above 600, also raise the OpenAI and Anthropic SDKs' default 600-second read timeout. On an endpoint that sends no keepalives, a streamed call that goes quiet after its response starts ends at 600 seconds with a read-timeout error instead of the deadline. anton sets no timeout of its own on those clients.

```bash
export ANTON_MODEL_CALL_IDLE_TIMEOUT_S=600
```

While a model call is silent, hosts can show that the turn is still working. `ChatSession.model_calls` is `None` before the first turn. Its `snapshot()` returns the oldest call waiting on the model, or `None` when nothing is waiting, a question is open, or the turn has ended. The cloud turn entrypoint uses it: when a call is waiting and nothing else has gone out for 20 seconds, it writes a progress line with phase `model_wait`, such as "Waiting for the model (2m 40s)". A hung tool or cell reports no wait, so it still goes quiet and the host's idle limits still end it.

## Artifacts a turn touched

`ChatSession.artifacts_touched` names the artifact folders the current turn created or updated through its artifact tools, or edited from a scratchpad cell. Anton finds a cell's edits by reading every artifact folder's files just before and just after the cell, on a worker thread, so a slow mount does not hold up the turn. A process a cell starts that writes into an artifact after the cell returns goes unlisted. An entry in the artifacts folder that one of those reads cannot stat is skipped, so the cell still runs, and `ChatSession.artifacts_touched_complete` turns false for the rest of the turn. When the artifacts folder itself cannot be read, that read counts as empty: the cell still runs, without lint, live-app relaunch or edit tracking for that cell, and `ChatSession.artifacts_touched_complete` turns false. An artifact is named by its folder, even when its `metadata.json` holds an older `slug`, so every write goes back to the folder it was read from.

The cloud turn entrypoint sends the list as `artifacts_touched` on `turn_completed`. It leaves the key out when the record is incomplete or would name more than 1,000 folders, and the host then reads the whole artifacts folder. `anton/cloud_turn/contract.py` holds the key and the cap.

## Cloud turn skills

A cloud turn's request (`TurnRequestV1` in `anton/cloud_turn/contract.py`) can carry a `skills` block: the skills cowork-server resolved for that turn's person and project. Each key is a skill's slug. Each entry holds the skill's files, by their path inside the skill's folder, and `always_on`, which cowork-server leaves out or sets to false for a skill the agent recalls on demand:

```json
{"skills": {"sql-style": {"files": {"SKILL.md": "---\nname: sql-style\ndescription: How we write SQL\n---\nUppercase keywords.", "references/examples.md": "..."}, "always_on": true}}}
```

When the block is present, even as `{}`, it is the complete set of skills the turn may recall or list. Anton's built-in skills resolve either way. The pod treats the block as untrusted input, and nothing in it fails the turn. `parse_turn_skills` reads each entry into a `TurnSkillEntry` (`files: dict[str, str]`, `always_on: bool = False`). It drops an entry whose slug isn't a valid skill name (lowercase letters, digits and single hyphens, at most 64 characters) or whose value isn't an object, and a file whose path or text isn't a string. Only a JSON `true` turns `always_on` on. Staging then drops any file whose path escapes its skill's folder.

Each turn writes its skills into a fresh folder in the system temp dir, outside the workspace, and the folder's name carries the turn's process id. The entrypoint deletes that folder when the turn ends, including a turn that fails. The next turn's staging also deletes any folder a killed turn left behind. It keeps a folder whose process id belongs to another running process, since that turn may still be reading it.

`always_on: true` keeps the skill staged for recall and also puts its SKILL.md body into every turn's prompt. The bodies follow an "Organization and team skills (always apply)" heading, each inside `<org_skill>` tags, in the order the block lists them. cowork-server sets `always_on` for organization and team skills marked always on. The section has a budget, set in `anton/core/memory/always_on_skills.py`:

| Constant | Value | Past it |
|---|---|---|
| `ALWAYS_ON_SKILL_MAX_CHARS` | 6,000 characters of one skill's body | The body is cut at a line boundary, an open code fence is closed, and a marker says the full skill is available on demand. |
| `ALWAYS_ON_TOTAL_MAX_CHARS` | 24,000 characters for the section after its heading and opening paragraph: every skill's heading, tags, body and marker, plus the closing line | The first skill that no longer fits, and every skill after it, is left out of the prompt and named on a closing "Also available on demand" line instead. When that line itself doesn't fit, the last skills shown move onto it. A skill left out stays staged for recall. |
| `ALWAYS_ON_OMITTED_MAX_NAMES` | 20 names on the closing line | The rest are counted as "and N more". |

A request with no `skills` block at all stages no skills, with one rollout fallback. On a pod whose controller mounts the organization's whole skills tree and names it in `ANTON_CLOUD_SKILLS_ROOT`, such a request reads that mount instead, and the pod logs a warning. The mount holds every member's skills, so a request that carries a block never reads it.

## Write-check card budget

The write check asks the person to approve a cell before it changes a database, a listed endpoint or an existing file. A card on a cell that writes nothing costs a click, or an unattended answer the whole card timeout, so the check is measured both ways: what it catches and what it asks about for no reason.

With write approval enabled under `all`, a chat cell that runs code the check can't read gets the "This step can't be checked" card. The check can read an eligible Python script that the same step saves or binds from a literal and runs. The check reads its text, and a local pad runs only that text (`CellWrites.run_code`). A Python subprocess runs the file through a prelude, which stops the run unless the file holds that text, in a folder the check read, and the script's own folder is the one it read. Unlike a file run, `__file__` and `__cached__` are unset, `__loader__` is `BuiltinImporter`, a traceback starts with a `<string>` frame, and `sys.path[0]` is the script's own folder, as in a file run. A direct, one-argument `runpy.run_path(path)` on a supported saved Python file runs the checked text in a fresh module namespace inside the pad and returns its globals. An eligible print-only script runs without a card.

The step stays unchecked when:

- the text isn't one literal the step saved or bound before the run;
- an earlier step ran unread code, or a script as written;
- a cell rebinds what the run calls, such as `subprocess.run`, `sys` or `exec`, or sets `PATH` for a bare `python`;
- the run passes more words, `env=` or `shell=`;
- the path lies in a temp folder or is picked at run time, or it or `cwd=` is a link;
- the step runs or reads a saved file, and a cell calls `os.chdir` or sets a start-up setting such as `PYTHONPATH`;
- the script defines a class, names `chdir`, writes to its own file, writes a path the check can't place, imports `multiprocessing` or `concurrent.futures`, or uses a dynamic import the check can't resolve;
- `exec()` gets a namespace other than `globals()` or a dict literal with string keys.

A shell file such as `bash run.sh` stays unchecked because the checker cannot read its contents. A direct call or callback can also stay unchecked when an earlier unread `exec` could have replaced the function. The check retains its usual limits for dynamic Python behavior. Under `write_approval_unchecked: all`, an unchecked step runs as written on Approve.

With write approval on (`ANTON_WRITE_APPROVAL`, off by default), the page builder (`generate_artifact`) never shows a write card. Its cells go through the same check, but where the check would show a card, the builder's cell doesn't run: the builder gets a "Not run:" result, and no card appears. A builder cell the check lets run still runs, as a chat cell would: one that `write_approval_unchecked` frees, and a change the check doesn't hold, such as an append or a new file. The builder works from the data it could read and the data the chat already has, and its result names each step it skipped. Whatever the setting, the builder never resets or removes a scratchpad: it works in the chat's scratchpads, and a reset would clear the chat's variables and the earlier cells the check reads. A cell the chat agent runs keeps its card.

`scripts/write_check_replay.py` replays `tests/fixtures/write_check_replay_corpus.yaml` through one anton tree's write check, cell by cell with each chat's earlier cells. The corpus holds about 130 synthetic analysis chats. They mix pandas, SQL reads, helper modules, restarts between turns, page builds and real writes, and each cell is labeled by hand. Each must-hold cell is paired with must-stay-free cells that share its `pair` id. The replay prints cards per 100 cells and per 100 questions by kind, real writes carded, cards on cells that write nothing, each pair's result, and the causes the cards name. It takes a few seconds:

```bash
uv run python -I scripts/write_check_replay.py                         # this tree
uv run python -I scripts/write_check_replay.py --tree /path/to/other/anton --commit <sha> --out other.json
uv run python -I scripts/write_check_replay.py --tree . --compare other.json   # exit 1 on a lost hold or more noise
```

It runs any anton commit's write check, the older `earlier_code=` form included. It exits 2 when it refuses to score: Python imported the check from anywhere but `--tree`, it can't import one there, or `--compare` got a scorecard of another corpus. A failed `--compare` exits 1. `--accept <yaml>` maps cells that write nothing and may newly ask to the reason each must, under `no_write_cards`; `--compare` doesn't count those cards against the base. A lost real-write card can't be accepted. A check that raises counts as a card, as it does in a session. `--code-root` passes the project folder as a local pad's `code_root` on a tree that takes it. A tree whose check takes `swaps` gets it, as a local pad runs the code the check hands it.

Every cell has an `id`, its key in scorecards and the budget: the chat's code and a number. A new cell takes its chat's next free number, so no other key moves.

`tests/test_write_check_replay.py` holds this tree to `tests/fixtures/write_check_replay_budget.yaml`. Its lists are exact: the real writes carded on a rule of their own, those carded only by the "can't be checked" card, the known misses, the cells that write nothing but get a card, and the broken pairs. The test fails when the scorecard differs from any list in either direction, and names the cells. So a change that frees five cells and cards five others fails too. A change that frees cells or starts catching a write updates the lists. A change that adds cards says in its PR which cells gained one and why each must ask, and a change that narrows the "can't be checked" card says what holds each write it frees.

---

## Dev guidelines

We use three long-lived branches: `dev` → `staging` → `main`.

```
feature/*  ──▶  dev  ──▶  staging  ──(soak ~1 day)──▶  main
                                                        ▲
                            hotfix/*  ──────────────────┘  (and back-merged to dev)
```

### Branch policy

- Anything you're working on that you feel is ready for production gets merged into `dev`. That's the integration line.
- **All non-hotfix PRs target `dev`.** Don't open feature PRs against `staging` or `main`.
- `staging` is for soak — never merge feature branches into it directly. It only receives the scheduled `dev → staging` promotion.
- `main` is the release line. The only things that land on `main` are the scheduled `staging → main` promotion and hotfixes.

### Hotfixes

- Production-only fixes target `main` directly.
- Every hotfix that lands on `main` **must** also be merged back into `dev` so the branches don't drift. If `staging` is mid-soak when the hotfix ships, bring it into `staging` too — otherwise the next promotion will overwrite it.

### Promotion cadence

Twice a week, on a fixed schedule:

1. Bump the version in `dev`, then merge `dev → staging`. Leave it for ~1 day for soak tests.
2. The day after the soak, merge `staging → main`. The release workflow tags and publishes from `main` automatically (see [Releasing](#releasing)).

Net rhythm: two `dev → staging` promotions and two `staging → main` promotions per week, each promotion offset by a soak day.

### Stub model endpoint

`tests/e2e/stub_server.py` is an OpenAI-compatible endpoint that answers from a script. You can hold a call silent, stream tool arguments slowly, or cut a reply at its budget. The e2e tests use it, and you can run it on its own to try Cowork or the CLI against a slow model:

```bash
uv run --group dev python -m tests.e2e.stub_server --port 8765 --streamed 'hold:360:done' --keepalive-s 15
```

That holds every streamed call for 6 minutes, sending `: keepalive` every 15 seconds, then answers "done". Non-streamed calls answer at once. Point a client at `http://127.0.0.1:8765/v1` with any API key and the model `stub-model`.

Repeat `--streamed` to give a sequence of steps; the last one repeats. The steps are `text:<s>`, `hold:<secs>[:<s>]`, `slow_args:<secs>[:<tool>[:<json>]]`, `silent_args:<secs>[:<tool>[:<json>]]`, `length_cut` and `trickle:<secs>:<every>`. The module docstring says what each one sends. To change the script while the stub runs, post `{"streamed": [...], "keepalive_s": 15}` to `/_stub/script`. `GET /_stub/requests` lists each request's path, stream flag, token budget and `tool_choice`.

---

## Versioning

Anton versions follow a calendar-derived scheme:

```
<MAJOR>.<YY>.<MONTH>.<DAY>.<PATCH>
```

| Field | Meaning | When it bumps |
| --- | --- | --- |
| `MAJOR` | Milestone or breaking-change signal | Only when we hit an announced milestone (e.g. a launch, a major rewrite, a public "X.0" event) **or** ship a breaking change. Intentional and announced — never bumped automatically. |
| `YY` | Last two digits of the calendar year | Auto-bumps on the first release of each January. |
| `MONTH` | Month of the release (1–12) | Each release. No zero-padding. |
| `DAY` | Day of the release (1–31) | Each release. No zero-padding. |
| `PATCH` | Hotfix counter for the specific dated release | `0` for scheduled releases. `1`, `2`, … for hotfixes patching that release. |

**Rules**

- The package version is **derived from the release git tag**, not written by hand. `pyproject.toml` sets `[tool.hatch.version] source = "vcs"`, so hatch-vcs reads the version off the tag at build time; [`anton/__init__.py`](anton/__init__.py) re-exports it at runtime via `importlib.metadata`. There is no `__version__` literal to edit.
- The tag is minted automatically on release — you never push it or bump a version file. The release workflows fill `YY`/`MONTH`/`DAY` from the ship date and derive `PATCH`; the version *is* the actual ship date.
- Hotfix back-merges to `dev`/`staging` carry the fix only — there's no version file for them to touch.

**Worked example**

```
2026-04-30   2.26.4.30.0     ← cutover release
2026-07-15   3.26.7.15.0     ← announced milestone or breaking change → MAJOR bumps
2026-12-20   3.26.12.20.0
2027-01-05   3.27.1.5.0      ← YY auto-bumps; MAJOR stays
hotfix       3.26.7.15.1     ← patches the 3.26.7.15.0 release
```

**Cutover note.** Anton was on `2.0.4` under the old SemVer scheme. The first CalVer release is `2.26.4.30.0` — keeping `MAJOR=2` (no announced milestone or break warrants a bump) and letting `YY=26` carry the year. PEP 440 sees `2.0.4 < 2.26.4.30.0` so nothing rolls backward.

---

## Releasing

Anton uses an automated release flow with two publish streams — **stable** from `main` and **release candidates** from `staging`. The package version is derived from the git tag by hatch-vcs (see [Versioning](#versioning)), so there is nothing to bump by hand.

### How to ship a new version

1. Merge the scheduled `staging → main` promotion (reviewed as usual). No version file to touch — the tag carries the version.
2. That's it. On merge, [`.github/workflows/release.yml`](.github/workflows/release.yml) automatically:
   - Computes today's CalVer version and creates the matching git tag (e.g. `v2.26.7.24.1`).
   - Builds the wheel (hatch-vcs derives the version from that tag) and publishes it to PyPI.
   - Publishes a GitHub release with auto-generated notes.
   - Triggers [`tests_e2e_release.yml`](.github/workflows/tests_e2e_release.yml) to run live e2e tests against the released version.

The version computation, tag push, and release creation are shared with the other
service repos through the `calver-release.yml` reusable workflow in
[mindsdb/github-actions](https://github.com/mindsdb/github-actions); this repo's
workflow supplies the major component and consumes the resulting `tag`/`version` outputs.

### Reviewed dependency updates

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

### Staging release candidates

Every push to `staging` publishes a **release candidate** through [`.github/workflows/publish-staging.yml`](.github/workflows/publish-staging.yml): it cuts a PEP 440 pre-release tag (`v2.YY.M.DD.SEQrcN`), publishes a GitHub pre-release, and uploads the wheel to PyPI — so a reviewed cowork-server lock can select an immutable, versioned Anton. These never reach production: resolvers ignore pre-releases unless a specifier names one, and PyPI's `info.version` (read by the prod desktop updater) excludes them.

### What you should NOT do

- **Don't create GitHub releases manually.** The `v*` tag namespace is locked via a repo ruleset — only the release workflow can create them. Manual attempts will be rejected by GitHub.
- **Don't push `v*` tags directly.** Same protection applies.
- **Don't hand-edit a version.** There's no version file to bump — the tag is the source of truth, and both publishers derive the wheel version from it.

### Running the test suite

The Windows job also checks private project folders on Python 3.11 and 3.12. It verifies the resulting Windows access list under a standard account, including the user, SYSTEM and Administrators.

Two jobs run the cases that the Linux shards skip, and a skipped case fails either job. The `native-browser` job runs on macOS: it runs the HTML lint tests with a pinned Electron binary, the launcher's refusal on a host without Landlock, and the cases that need a file system that ignores letter case. The `sandbox-packages` job installs the `scratchpad` and `app-backend` dependency groups and LibreOffice, then runs the tests that need them.

Three test files call live providers, and each skips its cases when its key is missing:

- `tests/test_verifier_verdict_live.py` and `tests/test_finish_authorization_live.py` run in the [verifier eval workflow](.github/workflows/verifier-eval.yml) with the repository's `MINDSHUB_API_KEY`. They run on pull requests that change the verifier, the finish-authorization check, or either eval.
- `tests/test_web_tools_live.py` runs by hand. CI holds no Anthropic, Exa, or Brave key. Its one OpenAI key, `ANTON_OPENAI_API_KEY`, goes only to the release workflow's live E2E run. That run gates publishing, so a web-search outage there would block a release, and a pull-request workflow would hand the key to code from pull requests. Run the file with `uv run --locked --group dev pytest tests/test_web_tools_live.py -v -rs` before you change a provider's web-tool wire format. Each class runs when its key is set in the environment or the repository-root `.env`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `EXA_API_KEY`, or `BRAVE_API_KEY`. `TestMindsPassthroughLive` stays skipped until the mdb.ai passthrough agent translates web tools, as its skip mark says. `TestWebFetchLive` needs no key and runs in the unit shards.

CI runs four unit-test shards on separate runners while stub E2E runs alongside them. Each shard collects the full unit suite, then selects whole files using a stable hash of their repository-relative paths. Separate checkouts keep the shared scratchpad workspaces isolated. The `run-tests` check requires every shard, stub E2E, the `sandbox-packages` job, the `native-browser` job, and the Windows installer tests to succeed; failed or skipped jobs cannot pass the gate. Test durations are printed for the slowest 20 cases.

The [PR workflow](.github/workflows/pr-tests.yml) starts a fresh suite when a PR into `staging` or `main` opens, reopens, or receives a commit. A new revision cancels older PR tests. The older commit then shows failed `run-tests` checks whose errors name the cancellation. Dependency labels and scratchpad image builds use their own workflows.

On a same-repository `staging` to `main` promotion, the check can link to the complete passing [staging suite](.github/workflows/publish-staging.yml) for the same Git tree and runner classes. CI waits up to six minutes while a matching staging test group is queued or running. A group that is still incomplete after six minutes falls back to a fresh run against the PR merge commit. The fresh run starts at once if no staging run matches, if a selected staging test job failed or was canceled, if the merge tree changed, or if the PR comes from a fork. It also starts two minutes into the wait if the matching staging run has created no jobs yet, because an earlier staging run still holds the queue. The PR also runs fresh tests when the staging tests started more than seven days ago. A release, publish, or image job that fails or is canceled after the selected staging tests passed does not void them. Each selected test job must still pass.

Without shard options, pytest still runs the full selected suite. To reproduce one CI shard:

```sh
uv run --locked --group dev pytest tests/ --ignore=tests/e2e --shard-index 0 --shard-count 4 --durations=20
```

Run indices 0 through 3 in separate checkouts to reproduce all shards concurrently. Stub E2E uses `uv run --locked --group dev pytest tests/e2e/ --durations=20`.

### Editing CI / workflows

Anything under [`.github/`](.github/) is owned by `@mindsdb/infrastructure` through an organization ruleset. PRs touching workflows, actions, or release configuration require their review before merge.

### Hotfixes / out-of-band releases

If you genuinely need to release outside the normal flow (e.g. an admin hotfix), coordinate with `@mindsdb/infrastructure` to bypass the tag ruleset. The e2e workflow's version-match guard will still verify the release tag matches `anton.__version__` and fail loudly on mismatch.

## Diagnostics

The CLI, cloud-turn, and resident launcher share safe diagnostic settings.
See [structured logging](docs/structured-logging.md) for defaults, troubleshooting
overrides, retained evidence streams and rollout requirements.
