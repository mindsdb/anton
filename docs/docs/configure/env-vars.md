---
title: Environment variables
description: The authoritative reference for ANTON_* configuration variables and the .env loading chain.
---

# Environment variables

Every Anton setting can be set as an environment variable with the `ANTON_`
prefix. Most users never touch these directly — the `anton setup` and
`anton setup-search` flows write them to the right `.env` file for you — but
they are all available for scripting and overrides.

## The .env loading chain

At startup, Anton reads the following files in order. A later file overrides an earlier one when both set the same variable.

1. `.env` in the directory where you launch Anton
2. `.anton/.env` in that same directory
3. `~/.anton/.env`
4. `~/.cowork/.env`

Shell environment variables take precedence over all four files. With `anton --folder`, the CLI ignores the selected workspace's `ANTON_ANALYTICS_ENABLED` for most usage events. To stop usage events with any launch directory, export `ANTON_ANALYTICS_ENABLED=false` in your shell before running Anton, or set it in the launch directory's `.anton/.env`.

Setup flows save LLM and search provider keys globally so you can use them across workspaces. Workspace-specific settings go in the local file.

## Providers and models

| Variable | Default | What it does |
| --- | --- | --- |
| `ANTON_PLANNING_PROVIDER` | `anthropic` | Provider for the planning model (`anthropic`, `openai`, `openai-compatible`) |
| `ANTON_PLANNING_MODEL` | `claude-sonnet-4-6` | Model used for planning and conversation |
| `ANTON_CODING_PROVIDER` | `anthropic` | Provider for the coding model |
| `ANTON_CODING_MODEL` | `claude-haiku-4-5-20251001` | Model used for code generation in the scratchpad |
| `ANTON_IMAGE_MODEL` | unset | Model the `generate_image` tool and the scratchpad's `generate_image()` use. Unset: on MindsHub, its default image model, and the tool is offered only when MindsHub lists an image model; elsewhere `gpt-image-2.6-flare`. Images need a MindsHub or OpenAI connection |
| `ANTON_VIDEO_MODEL` | unset | Model the scratchpad's `generate_video()` uses, on the MindsHub videos API of the coding connection. No default: unset, the helper is not offered. Never offered under zero data retention (`ANTON_SCRATCHPAD_WEB_SEARCH=off`), which video generation is not covered by |
| `ANTON_VIDEO_DURATION` | unset (10) | Seconds of a generated clip (4-30) when the `generate_video()` call names none |
| `ANTON_VIDEO_RATIO` | unset (`16:9`) | Shape of a generated clip when the call names none: `16:9`, `9:16`, `4:3`, `3:4`, `1:1` or `21:9` |
| `ANTON_VIDEO_RESOLUTION` | unset | Resolution sent with a clip request when the call names none (`720p`) |
| `ANTON_VIDEO_MODERATION` | unset | Moderation sent with a clip request when the call names none: `auto` or `low` |
| `ANTON_MAX_TOKENS` | `8192` | Max output tokens per LLM call |
| `ANTON_ANTHROPIC_API_KEY` | unset | Anthropic API key |
| `ANTON_OPENAI_API_KEY` | unset | OpenAI (or OpenAI-compatible endpoint) API key |
| `ANTON_OPENAI_BASE_URL` | unset | Base URL for an OpenAI-compatible endpoint |
| `ANTON_OPENAI_API_VERSION` | unset | Azure OpenAI `api-version` query parameter |
| `ANTON_MINDS_ENABLED` | `true` | Allow using a Minds server as LLM provider |
| `ANTON_MINDS_API_KEY` | unset | Minds API key |
| `ANTON_MINDS_URL` | Minds cloud URL | Minds server URL |
| `ANTON_MINDS_MIND_NAME` | unset | Mind name to use on the Minds server |
| `ANTON_MINDS_SSL_VERIFY` | `true` | Verify SSL certificates when talking to the Minds server |

## Web tools

| Variable | Default | What it does |
| --- | --- | --- |
| `ANTON_WEB_SEARCH_ENABLED` | `true` | Enable the `web_search` tool — see [Web search](/connect/web-search) |
| `ANTON_WEB_FETCH_ENABLED` | `true` | Enable the `web_fetch` tool — see [Web fetch](/connect/web-fetch) |
| `ANTON_EXTERNAL_SEARCH_PROVIDER` | unset | External search provider for generic endpoints: `exa` or `brave` |
| `ANTON_EXA_API_KEY` | unset | Exa.ai API key |
| `ANTON_BRAVE_API_KEY` | unset | Brave Search API key |

The search provider variables are normally written by `anton setup-search` —
see [Search providers](/configure/search-providers).

## Memory

| Variable | Default | What it does |
| --- | --- | --- |
| `ANTON_MEMORY_ENABLED` | `true` | Master switch for the memory system |
| `ANTON_MEMORY_MODE` | `autopilot` | How lessons are saved: `autopilot`, `copilot`, or `off` — see [Memory overview](/teach/memory-overview) |
| `ANTON_EPISODIC_MEMORY` | `true` | Keep an episode archive of past sessions — see [Episodes and recall](/teach/episodes-and-recall) |

## Behavior

| Variable | Default | What it does |
| --- | --- | --- |
| `ANTON_THEME` | `auto` | Terminal color theme |
| `ANTON_DISABLE_AUTOUPDATES` | `false` | Skip automatic update checks — see [Updating](/start/updating) |
| `ANTON_ANALYTICS_ENABLED` | `true` | Set to `false` to stop all of Anton's usage events. See [Analytics](/configure/analytics). |
| `ANTON_ANALYTICS_URL` | MindsDB collector | Set an empty URL to stop all agent events. A different URL redirects only events Anton sends through the collector. |
| `ANTON_POSTHOG_HOST` | `https://us.i.posthog.com` | Destination for events Anton sends directly to PostHog. |
| `ANTON_POSTHOG_KEY` | built-in | Project key for events sent directly to PostHog. Set an empty key to disable those events. |
| `ANTON_DEPLOYMENT_ENV` | unset | A short deployment label, such as `staging`, sent as `environment` on direct PostHog events. See [Analytics](/configure/analytics). |
| `ANTON_MODEL_CALL_IDLE_TIMEOUT_S` | `600` | Seconds a model call may send nothing before Anton stops it. `0` or less turns the limit off. See [Model-call deadline](/developer/host-integration#model-call-deadline) |
| `ANTON_LANGFUSE_HEADERS` | unset | Set to `1` to attach Langfuse trace headers on any OpenAI-compatible endpoint — see [Trace headers](/configure/trace-headers) |
| `ANTON_PROACTIVE_DASHBOARDS` | `false` | When `true`, Anton builds HTML dashboards proactively; when `false`, CLI output only |
| `ANTON_MAX_IMAGES_PER_TURN` | `8` | Most images one turn makes, the `generate_image` tool and the scratchpad's `generate_image()` together |
| `ANTON_MAX_VIDEO_CLIPS_PER_TURN` | `3` | Most clips one turn's `generate_video()` calls make; a call past it is refused before any request |
| `ANTON_MAX_VIDEO_SECONDS_PER_TURN` | `30` | Most seconds of video one turn generates (video is billed per second of output) |
| `ANTON_AUDIO_MUSIC_MODEL`, `ANTON_AUDIO_SFX_MODEL`, `ANTON_AUDIO_VOICEOVER_MODEL` | unset | Models the scratchpad's `generate_music()`, `generate_sfx()` and `speak()` use, on the MindsHub audio API of the coding connection (settings `music_model`, `sound_effects_model`, `voiceover_model`). No defaults: each helper is offered only with its model, never under zero data retention |
| `ANTON_VOICEOVER_VOICE`, `ANTON_VOICEOVER_VOICE_NAME` | unset | The remembered voice's id and name, `speak()`'s default (settings `voiceover_voice`, `voiceover_voice_name`) |
| `ANTON_MAX_AUDIO_CALLS_PER_TURN` | `20` | Most audio calls (music, effects and speech together) one turn makes; a call past it is refused before any request |
| `ANTON_BACKEND` | `local` | Scratchpad backend: `local` or `remote` (remote requires Minds URL and API key) |
| `ANTON_PUBLISH_URL` | `https://4nton.ai` | Publish service used when sharing artifacts |
| `ANTON_MULTI_FILE_ARTIFACTS` | `false` | When `true`, a web page artifact can be a folder: attached images are copied into `assets/` and linked instead of embedded, a page's data is written to `data/observed.json` with a `data/observed.js` loader, the artifact editor can create text files (CSS, JS, JSON, SVG...) next to the page, and publishing sends the page with all its files. When `false`, pages are built as single files; pages that already have files next to them still check and publish correctly |
| `ANTON_TERMS_CONSENT` | `false` | Records that you accepted the terms screen (set by the first-run flow) |
| `ANTON_FIRST_RUN_DONE` | `false` | Records that first-run onboarding completed (set by the setup flow) |

A few additional internal tuning variables exist (tool-round limits, cell
timeouts); they are intentionally undocumented here as they are not meant for
everyday configuration.
