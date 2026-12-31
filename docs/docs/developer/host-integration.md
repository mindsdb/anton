---
title: Host integration
description: What a host such as cowork-server passes to an Anton session, and what Anton sends back.
---

# Host integration

This page is for developers of a program that runs Anton as a library or through `anton.cloud_turn`. The standalone CLI needs none of it.

## Skills the host supplies

Anton's prompts and tools name three skills it does not ship: `cowork-product` (facts about the product), `inline-pages` (how to write a page shown inside a reply) and `build-html-dashboard` (how to write any page by hand). A host puts them in a folder listed in the `skills_extra_roots` setting, or in the turn's skills block for a cloud turn. Where one is missing, Anton's prompts and tools never name it. The built-in `build-fullstack-backend` skill does name `build-html-dashboard`, with short defaults to use when it is missing. `inline-pages` also needs the host to set `inline_visuals`; without it, the skill stays hidden.

## Self-hosted product identity

A host can supply `ChatSessionConfig.deployment_identity` using `DeploymentIdentity(kind="self-hosted", product_name="Acme Cowork")` from `anton.core.llm.identity`. Anton uses that name, identifies MindsHub as the maker, and explains that users access an operator-managed deployment in the browser. The prompt opens with a neutral identity, leaving the configured name in its authoritative PRODUCT block. These facts take precedence over the default product skill. When such a session recalls the `cowork-product` skill, the deployment's precedence rules come ahead of the skill's default facts; without a deployment identity, the skill is recalled unchanged. The product name is 1 to 64 characters, with no leading or trailing whitespace, control or format characters, unpaired surrogates, or line separators. The host must read it from trusted deployment configuration, never from a chat message or a user's preferences.

The same host supplies `learned_memory_scope` as `personal`, `shared`, `off` or `unavailable`. With a deployment identity, Anton explains the saved-memory state and distinguishes product instructions and operator rules from learned user preferences. It checks saved content before retrieval filters and reports unreadable stores as unverified. Off and unavailable turns skip learned-store reads during prompt assembly and tool-context construction; the host must also supply the appropriate stores and learning policy when constructing Cortex. Without a deployment identity, both identity and memory prompts keep their existing defaults.

These are in-process session inputs. The cloud-turn wire does not transport deployment identity or learned-memory scope.

## The shared browser

A host gives a session the `browser` tool by passing `ChatSessionConfig.browser`, a `BrowserConfig` from `anton.core.browser.config`. Nothing else turns it on: no setting, environment variable or `.env` line gives a session a browser. It takes one of two forms:

- **A browser router**, for cloud turns: an `https` base URL with no credential. The cloud turn reads it from the turn request's `params.browser` block (`{base_url, profile, project?}`), and the tool calls the router with the turn's own key.
- **The Cowork desktop app's own browser**: exactly `http://127.0.0.1:<port>` and the app's per-launch key, built by the host in its own process. It never travels in a turn request, and its client ignores system proxies.

The tool reads pages as numbered elements and acts on them by number. The person shares the browser: they hand it back after a hand-over with Done in the browser, or, when the hand-over names what it waits for (`wait_for`: one checkbox, toggle or text field, or the page changing after a human check), a host that watches for it and says so in its answer (`watching`) hands it back by itself once that's done. Every other hand-over asks the host to hand back if the page changes before the person acts (`{"page": "changes_untouched"}`), which recovers one the agent made on a page still loading. Their first click or key ends that watch, so its answer says `watching: false`, and its hand-back carries `untouched: true`. A step that commits something (submit, buy, send, delete, grant access) waits for the person's Approve on a card. On the router, the browser itself holds those steps and anton shows the card when it answers `approval_required`; a click by position runs at once there unless it lands on a commit control, which holds as that control's click. On the desktop, anton shows the card before it sends the step, and a click by position first shows an "Allow clicks by position on this page" card, once per page address, which then covers every click by position on that page, except on an OAuth authorization or consent page, where every click waits for Approve as a commit step on both hosts. The desktop app's own browser runs on the person's machine, so it needs no browser server; it picks its steps the same way as the router's.

A decision model picks the browser's steps: Jev on the session's MindsHub connection, for either form, or a decision model of the host's own, which wins. A host running the turn in its own process passes it as `BrowserConfig.decisions` (a `DecisionsTarget`: the endpoint's full URL, its key and its model name); like the launch key, it stays in the host's process and never travels in a turn request. For a turn it hands to a cloud pod, the host passes `BrowserConfig.decisions_proxy` instead (a `DecisionsProxy`: the full URL of a route of the host's own and the model name, no key), which the turn request carries: the tool posts each decision there with the session's MindsHub credential, the turn key, and the host forwards it to its decision model with the key it keeps. Without any, the model picks every step.

`tests/fixtures/browser_contract/` pins the HTTP contract both hosts serve, including the commit list both read; each host's tests keep a copy. Its README explains the format.

## Shared live-app slots

Hosts that enable live apps can set `ANTON_LIVE_APPS_PER_PERSON` from zero through their configured slot count. Empty uses the slot count; zero refuses launches and leaves running apps alone. At the cap, or when every slot is full, the person chooses one of their own apps to replace. Cancel, Skip and unanswered cards leave the apps running.

A launch sends a connection's `DS_*` values only when the slot would take them, and names every connection it leaves out, with the reason and never a value. A slot refuses the whole launch for a name that isn't `DS_<ENGINE>_<NAME>__<FIELD>` in A-Z, 0-9 and `_`, a value over 16 KiB or holding a NUL or a lone surrogate, a `name=value` of 128 KiB or more, an env over 128 names or 1 MiB, or more than 32 connections. anton checks each connection against those limits in declared order, in time linear in the names' length, so a connection that would break one is left out and the others still go. It also leaves out a connection whose `DS_*` names share a namespace with an earlier one's, so two connections' values never mix. That covers one prefix, such as `postgres/prod_db` after `postgres/prod-db`, and one prefix inside another's namespace, such as `postgres/prod--db` (`DS_POSTGRES_PROD__DB`) after `postgres/prod`. A connection declared twice is sent or named once.

`LiveAppHost` must implement a deployment-wide `launch_lock`, plus `slots_full` and `slots_available` hooks for durable notices. The lock must coordinate every server worker. Approval cards wait outside it; final ownership checks, slot changes and launch recording happen inside it. A notice invites refused people to try again and reserves no capacity.

## Model-call deadline

A model call that sends nothing for 10 minutes is stopped, and the turn ends with "The model sent no output for 10 minutes, so the call was stopped." A call with an output budget above 60,000 tokens gets longer, one second per 100 tokens: 1,280 seconds at 128,000. Every piece of text, thinking or tool-call arguments anton reads from the model restarts the 10 minutes, so a slow model that keeps writing is never cut. A non-streamed call gets the 10 minutes for the whole call, including the SDK's own retries. A streamed call that goes quiet after it has started producing output is retried as a dropped connection instead of ending the turn. After any other call in a turn runs out, every later model call in that turn fails at once. The exceptions come after an answer. When the completion check after an answer runs out its deadline, or fails on a provider error such as a rate limit, an overload or a dropped connection, the turn ends on the answer that already streamed, marked unverified, with no follow-up message.

A follow-up message anton asks the model for after an answer, such as the note it writes when the check can't confirm the task, is dropped when the provider's content filter stops it or its call fails, a run-out deadline included. The turn then ends on the answer. An error the person has to act on (a billing stop, a model or endpoint that isn't available, a view-only workspace or a refused credential) still ends the turn with that error. A turn ends as `content_filter` only when the filter stopped its reply, or a follow-up message with no answer before it.

To change the deadline, set `ANTON_MODEL_CALL_IDLE_TIMEOUT_S` in seconds. It must be a finite number. A value of 0 or less turns it off: a model call that never answers then keeps the turn alive, and a host's idle limits no longer end it, until the SDK, the gateway or a Stop does. Anton sets the OpenAI and Anthropic SDKs' read timeout to 1,280 seconds, so a deadline above that also needs a change to the read timeout in code. Otherwise, on an endpoint that sends no keepalives, a streamed call that goes quiet after its response starts ends at 1,280 seconds with a read-timeout error.

```bash
export ANTON_MODEL_CALL_IDLE_TIMEOUT_S=600
```

While a model call is silent, hosts can show that the turn is still working. `ChatSession.model_calls` is `None` before the first turn. Its `snapshot()` returns the oldest call waiting on the model, or `None` when nothing is waiting, a question is open, or the turn has ended. The cloud turn entrypoint uses it: when a call is waiting and nothing else has gone out for 20 seconds, it writes a progress line with phase `model_wait`, such as "Waiting for the model (2m 40s)". A hung tool or cell reports no wait, so it still goes quiet and the host's idle limits still end it.

## Artifacts a turn touched

`ChatSession.artifacts_touched` names the artifact folders the current turn created or updated through its artifact tools, or edited from a scratchpad cell. Anton finds a cell's edits by reading every artifact folder's files just before and just after the cell, on a worker thread, so a slow mount does not hold up the turn. A process a cell starts that writes into an artifact after the cell returns goes unlisted. An entry in the artifacts folder that one of those reads cannot stat is skipped, so the cell still runs, and `ChatSession.artifacts_touched_complete` turns false for the rest of the turn. When the artifacts folder itself cannot be read, that read counts as empty: the cell still runs, without lint, live-app relaunch or edit tracking for that cell, and `ChatSession.artifacts_touched_complete` turns false. An artifact is named by its folder, even when its `metadata.json` holds an older `slug`, so every write goes back to the folder it was read from.

The cloud turn entrypoint sends the list as `artifacts_touched` on `turn_completed`. It leaves the key out when the record is incomplete or would name more than 1,000 folders, and the host then reads the whole artifacts folder. `anton/cloud_turn/contract.py` holds the key and the cap.

## Files in a cloud turn

Each cloud turn lists absolute paths for the conversation's attachments and the project's shared files. Cowork-server copies shared files to `project-files/` before each turn and replaces edits to these copies. The message names files omitted by copy limits and summarizes excluded types such as hidden files, links, pipes and devices. Each list names up to 100 files in 32,000 characters and counts the rest. An image shown inline always keeps its line. Treat names as untrusted data.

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

## Local cells in a separate worktree

Hosts can run a chat's local scratchpad cells in a separate worktree by setting `ChatSessionConfig.cell_working_directory` to its absolute path. Relative paths and restored cell modules use that worktree. Anton keeps its memory, artifacts, output (`.anton/output`, which cells find in `ANTON_SCRATCHPAD_OUTPUT_DIR`), virtual environments, and conversation snapshots in the original workspace. By default, cells run in the workspace. `ChatSessionConfig.worktree_dirs` lists the chat's other checkouts.

In a worktree chat, the file tools narrow too. `read_text_file` and `read_image` resolve relative paths in the worktree. In the original workspace they read only its artifacts, skill drafts, uploads and output folder. They refuse any other file there with an answer that names the same file in the worktree, or as hidden when the path has a dot-folder or dot-file in it. Outside the original workspace, `read_image` reads any file an ordinary chat's `read_image` reads, while `read_text_file` reads only the worktrees, those folders and the conversation's attachments. `select_path` searches only the chat's checkouts. `generate_image` saves only in the chat's checkouts or an artifact's folder, and it reads reference images by `read_image`'s rules. `generate_artifact` takes attachments from the folders `read_text_file` reads. On a confined desktop, the host also grants the cells the chat's checkouts through the sandbox's `worktree_dirs`.

## Observe a turn's model usage

A host can wrap a turn in `observe_usage(sink)` from `anton.core.llm.provider`. Each `ProviderUsageRecord` carries the attempt ID, provider reply ID when available, timestamp, latency, provider, role, requested model, served model when reported, and token counts. Two attempts can share a provider reply ID. Use `attempt_id` to deduplicate a redelivered receipt. A host can opt into Factory's model failover policy with `disable_model_failover=True`.

Local scratchpad helpers report SDK usage through the cell process. The host assigns the `scratchpad` role, payer and turn. Local cells wait for in-flight observed helper calls before returning. The transport preserves long IDs across multiple frames. For receipts exceeding one million characters, oversized upstream IDs are represented by their SHA-256 digest and oversized model names are recorded as unknown. The remote scratchpad transport forwards trace context only.

Artifact planning and coding receipts share an invocation ID, and memory tasks retain the originating observer after the turn ends. An accepted reply with incomplete usage produces an unpriced `error` receipt. A reply with complete usage keeps its `ok` receipt even if Anton later rejects the content. Records contain no prompts or reply text. [Usage record and observer](anton/core/llm/call_usage.py)
