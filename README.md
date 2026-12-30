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

Open it on the web at **[console.mindshub.ai](https://console.mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme)**, or download the desktop app for [macOS](https://downloads.mindshub.ai/mindshub-cowork/mac/mindshub-cowork-latest.pkg) or [Windows](https://downloads.mindshub.ai/mindshub-cowork/windows/mindshub-cowork-latest.exe).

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
- **Web search & fetch** — the agent can query the live web and retrieve URL contents. Routed natively through your LLM provider when possible (no extra setup), with a transparent fallback for third-party endpoints.

---

## Web search & fetch

The agent gets two web tools, `web_search` and `web_fetch`, both on by default. With an Anthropic, OpenAI or MindsHub key there is nothing to set up. On any other OpenAI-compatible endpoint, run `anton setup-search` once to pick Exa or Brave for search.

To opt out, set `ANTON_WEB_SEARCH_ENABLED=false` or `ANTON_WEB_FETCH_ENABLED=false`. See [web search](docs/docs/connect/web-search.md) and [web fetch](docs/docs/connect/web-fetch.md).

---

## Connect your data and apps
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

Anton keeps its state for a project in an `.anton/` folder where you run it: settings and local secrets, session history, and the rules and lessons it has learned. Add your own project context in `.anton/anton.md`. See [workspace files](docs/docs/reference/workspace-files.md) for every file, and for how Anton keeps other accounts out of these folders.

To use another folder:

```bash
anton --folder /path/to/workspace
```

Hosts can run a chat's local scratchpad cells in a separate worktree by setting `ChatSessionConfig.cell_working_directory` to its absolute path. Relative paths and restored cell modules use that worktree. Anton keeps its memory, artifacts, output (`.anton/output`, which cells find in `ANTON_SCRATCHPAD_OUTPUT_DIR`), virtual environments, and conversation snapshots in the original workspace. By default, cells run in the workspace. `ChatSessionConfig.worktree_dirs` lists the chat's other checkouts.

In a worktree chat, the file tools narrow too. `read_text_file` and `read_image` resolve relative paths in the worktree. In the original workspace they read only its artifacts, skill drafts, uploads and output folder. They refuse any other file there with an answer that names the same file in the worktree, or as hidden when the path has a dot-folder or dot-file in it. Outside the original workspace, `read_image` reads any file an ordinary chat's `read_image` reads, while `read_text_file` reads only the worktrees, those folders and the conversation's attachments. `select_path` searches only the chat's checkouts. `generate_image` saves only in the chat's checkouts or an artifact's folder, and it reads reference images by `read_image`'s rules. `generate_artifact` takes attachments from the folders `read_text_file` reads. On a confined desktop, the host also grants the cells the chat's checkouts through the sandbox's `worktree_dirs`.

---

## How Anton differs from coding agents
Anton is a *doing* agent: code is a means, not the end. Where coding agents focus on producing code for a codebase, Anton focuses on delivering the outcome — a cleaned inbox, a live dashboard, a working integration, an automated workflow — and will write whatever code is necessary to achieve that goal.

---

## 💬 Help & community

- **Chat with us** — join the [Discord community](https://mindshub.ai/discord).
- **Report a bug or request a feature** — open a [GitHub issue](https://github.com/mindsdb/anton/issues) with reproduction steps.
- **Read the docs** — guides and setup at [docs.mindshub.ai](https://docs.mindshub.ai/?utm_source=github&utm_medium=repo-readme&utm_campaign=anton-readme).

## 🤝 Contributing

Anton is open source (MIT) and contributions are welcome — new capabilities, integrations, docs, and bug reports. Open PRs against `staging`; `main` takes only releases and hotfixes. Say hi in the **#contributors** space on [Discord](https://mindshub.ai/discord).

- [CONTRIBUTING.md](CONTRIBUTING.md): how to send a change
- [Contributing guide](docs/docs/developer/contributing.md): running the tests, how CI runs them, updating dependencies
- [Release & versioning](docs/docs/developer/release-and-versioning.md): branches, the weekly release, version numbers
- [Host integration](docs/docs/developer/host-integration.md): running Anton as a library or in cloud turns
- [Write check](docs/docs/developer/write-check.md): how Anton decides when to ask before a write
- [Structured logging](docs/structured-logging.md): diagnostic settings and troubleshooting

**Security:** Found a vulnerability? Please don't open a public issue — report it privately via our [security policy](https://github.com/mindsdb/anton/security).

---

## Is "Anton" a Mind?
Yes. At MindsHub we build AI systems that collaborate with people to accomplish tasks, inspired by the *Culture* series of books — so yes, Anton is a Mind :)

## Why the name "Anton"?
We really enjoyed the show *Silicon Valley*. Gilfoyle's AI — Son of Anton — was an autonomous system that wrote code, made its own decisions, and occasionally went rogue. We thought it was a great name for an AI that can learn on its own, so we kept Anton and dropped the "Son of".

---

## Analytics

Anton sends usage events with an installation ID. When you're signed in to MindsHub Cowork, completed turns also carry your account and organization IDs, so MindsDB can tie them to your account. Agent events omit messages and file contents, and browser events omit page text and visited URLs. Datasource and model names are sent as supplied, so an address or file path used as a name can appear in an event.

To turn off CLI usage events, run this in your shell before starting Anton:

```bash
export ANTON_ANALYTICS_ENABLED=false
```

See [Analytics](docs/docs/configure/analytics.md) for what is sent, config files and the Cowork desktop setting.
