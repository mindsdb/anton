# Browser contract fixtures

These files pin the HTTP contract between Anton's `browser` tool and the two hosts that serve it: the MindsHub browser router (with the browser it starts for each person) and the Cowork desktop app's own browser. They also pin the turn request's browser block, `BrowserConfig`, and the session event the cloud turn writes.

Anton owns them. `tests/test_browser_contract.py` reads every file through typed models, parses each answer into the model in `anton/core/browser/models.py` that the client reads it with, and checks each request against what the client sends. Each host's tests keep a copy of these files and check their own routes against them, so a change here is a contract change for both hosts.

## Format

Each file is one JSON object:

- `description`: what the file covers, in a sentence or two.
- `limits` (optional): named numbers both hosts hold the same, such as `saved_tabs_per_project`. Each host compares its own constant with it.
- `examples`: named examples. Each one has:
  - `where`: the route (`GET /sessions/{id}/page`), or where the value goes (`params.browser`, `cloud turn stdout`).
  - `kind`: `request` (what Anton sends), `response` (what a host answers), `event` (what the cloud turn writes), `turn_block` (a turn request's `params.browser`) `constructor` (the arguments a host passes to `BrowserConfig` in its own process) or `classification` (a step on a page, and whether it waits for the person's approval).
  - `status`: the HTTP status, for a response.
  - `refused`: `true` when the receiver must refuse this body. A host answers a refused request with an error, and Anton never sends one. `BrowserConfig.from_dict` returns None for a refused turn block, and the constructor raises for refused arguments.
  - `body`: the JSON value itself.

## Files

| File | Covers |
|---|---|
| `sessions.json` | Opening a conversation's session, and the one answer shape both hosts give |
| `page.json` | The page snapshot: elements, `value_hidden` on secret fields, `challenges` for visible check frames, element `box`, `href`, `opens` and `in_form`, the open `dialog` and `in_window`, and the screenshot's `element` close-up |
| `action.json` | Step requests and the action answer |
| `control.json` | The control record (`holder`, `reason`, `since`, `seq`, `by`), the hand-over request and its answer's `watching`, and the refused take-back |
| `tabs.json` | Tab list, open, activate and close |
| `sites.json` | Signed-in sites the browser records |
| `saved_tabs.json` | A project's saved tabs, and the most a project keeps |
| `commit_steps.json` | The commit list: which steps wait for the person's approval, by commit or by position |
| `error.json` | Every error body, named by its code; status and code are the contract, the messages are examples |
| `session_event.json` | The cloud turn's `{"kind": "browser", "session_id"}` line |
| `browser_config.json` | Router turn blocks, the in-app browser's constructor arguments, and the forms both refuse |

## Screenshot close-up

`GET /sessions/{id}/screenshot?element=N` asks for a close-up of element N from the latest page: its `box` plus a margin, enlarged, with no labels, and with secret fields masked as in a full screenshot. The host answers the image with the header `x-image-element: N`. The host scrolls the page to an element that is not wholly on the screen first, as a step on it does. An element still not on the screen after that (hidden, or cut off by a panel) answers 400 `bad_request`. A host that does not know the query answers a normal screenshot without the header, and Anton labels it as one. No file pins this request, because the request harnesses compare JSON bodies and a screenshot has none.
