---
title: Analytics
description: What Anton's usage events contain, how MindsDB can tie them to your account, and how to turn them off.
---

# Analytics

Anton sends usage events so MindsDB can understand how people use the agent. For example, Anton reports when a session starts or a tool finishes.

## What is sent

Each event includes the action name, a timestamp, and an installation ID. Some events include details about the action, such as a datasource engine, package name, model name, duration, or token count. Agent events exclude prompts, messages, tool output, file contents and paths, credentials, page text, web addresses, hostnames, and email addresses.

**When you're signed in to MindsHub Cowork**, the completed-turn event also carries your account and organization IDs. MindsDB uses your account ID to associate the turn with the analytics profile that Cowork uses for your account. Cowork desktop also includes the installation ID on its own signed-in events, so MindsDB can link events from the same installation even when an agent event carries only the installation ID. Standalone Anton CLI turns omit the account and organization IDs.

Anton normally derives the installation ID from the machine's network adapter address, using the first 16 hexadecimal characters of its unsalted SHA-256 hash. The raw adapter address stays on the machine. If Python can't find a hardware address, Anton stores a randomly generated ID locally and reuses it.

Operators can set `ANTON_DEPLOYMENT_ENV` to label a deployment, for example `staging`. Events sent directly to PostHog include the label as `environment`, or an empty string when unset.

Anton sends events in the background. When it exits, it waits up to one second for pending sends. Failures on the direct PostHog transport appear in Anton's debug log.

## Where it goes

Anton posts these events directly to PostHog Inc., a US analytics processor. The default host is `us.i.posthog.com`.

- `turn_completed` reports a turn's outcome and cost.
- `tool_completed` reports a tool call's name, outcome, and duration. Its `turn_attempt_id` links the call to the turn attempt.
- `rule_retrieval` reports how the agent retrieved rules while assembling a prompt.
- `scratchpad_package_installed` reports a package installed in a scratchpad.
- `browser_jev_step`, `browser_human_check`, and `browser_hand_over_waits` report browser steps, human checks, and handoffs. Their properties describe the actions, such as which step the agent took and the kind of check a site showed.

Anton sends other events by HTTP GET to the MindsDB-operated collector at `ANTON_ANALYTICS_URL`, which forwards supported events to PostHog. Events sent directly to PostHog use an HTTPS POST body, keeping their properties out of the URL.

## Opting out

Set the environment variable:

```bash
export ANTON_ANALYTICS_ENABLED=false
```

Or add it to your workspace config (`.anton/.env`):

```text
ANTON_ANALYTICS_ENABLED=false
```

Restart Anton for the setting to take effect. In Cowork desktop, turn off agent usage events in Settings and restart the app. This stops all agent events, including browser tool events. The desktop app continues sending its own analytics.

### Turning off one transport only

An empty `ANTON_ANALYTICS_URL` stops every agent event. Changing it to another collector URL redirects only collector events. To stop events sent directly to PostHog, set an empty key:

```text
ANTON_POSTHOG_KEY=
```

To turn off agent events across workspaces, put `ANTON_ANALYTICS_ENABLED=false` in the
global `~/.anton/.env`.
See [Environment variables](/configure/env-vars) for how the config files are
loaded, and [Security model](/configure/security) for the full picture of
what leaves your machine.
