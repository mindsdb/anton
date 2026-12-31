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
| `page.json` | The page snapshot: elements, `value_hidden` on secret fields, `challenges` for visible check frames, element `box`, `href`, `opens`, `in_form`, `searches` and `form`, the open `dialog` and `in_window`, and the screenshot's `element` close-up |
| `action.json` | Step requests and the action answer |
| `control.json` | The control record (`holder`, `reason`, `since`, `seq`, `by`), the hand-over request and its answer's `watching`, and the refused take-back |
| `tabs.json` | Tab list, open, activate and close |
| `sites.json` | Signed-in sites the browser records |
| `saved_tabs.json` | A project's saved tabs, and the most a project keeps |
| `inspect.json` | The cleaned HTML fragment of one place on the page, by element or by point, its numbered elements and its size limits |
| `commit_steps.json` | The commit list: which steps wait for the person's approval, by commit or by position |
| `error.json` | Every error body, named by its code; status and code are the contract, the messages are examples |
| `session_event.json` | The cloud turn's `{"kind": "browser", "session_id"}` line |
| `browser_config.json` | Router turn blocks, the in-app browser's constructor arguments, and the forms both refuse |

## Screenshot close-up

`GET /sessions/{id}/screenshot?element=N` asks for a close-up of element N from the latest page: its `box` plus a margin, enlarged, with no labels, and with secret fields masked as in a full screenshot. The host answers the image with the header `x-image-element: N`. The host scrolls the page to an element that is not wholly on the screen first, as a step on it does. An element still not on the screen after that (hidden, or cut off by a panel) answers 400 `bad_request`. A host that does not know the query answers a normal screenshot without the header, and Anton labels it as one. No file pins this request, because the request harnesses compare JSON bodies and a screenshot has none.

## Inspect

`POST /sessions/{id}/inspect` takes one target: `element`, or `x` and `y` with `coords: "screenshot"`. Both hosts build the fragment by the same rules:

- Root: the element itself, or by point the deepest node under it, crossing open shadow roots. A node under the point that the visibility rule hides (an `aria-hidden` icon) stands for the nearest shown node around it, and a node inside a link, a button, a menu item, a tab or an option starts from it, so a link larger than the limit keeps its number. Any other listed element around the point (a scrolling list with a `tabindex`) is no single target, and the root stays the node under the point. The host then climbs parents while the fragment stays under `fragment_chars`, at most `fragment_levels` levels. A request by `element` can name `levels`, which takes the place of `fragment_levels`, so a button deep inside its row comes with the words that name the row. A host that doesn't know `levels` climbs `fragment_levels`. A root larger than the limit is cut at node boundaries: whole child nodes are kept in order until the next would pass the limit, and `truncated` is true.
- Shown: the host's own page list visibility rule. `visibility:hidden`, `display:none`, `hidden`, `aria-hidden="true"` and `inert` drop a node. `opacity:0` drops it too, except a range input, as in the page list. A node with no height or width that cuts what overflows it (a collapsed panel) drops with all inside it.
- Kept, on shown nodes only: the tag, `role`, `aria-*`, `type`, `min`, `max`, `step`, `name`, the node's own text (each text node cut to 80 characters), an image's `alt`, `href` as its path only (no query, no fragment), and `value` only on a field that is not secret. A void element (`input`, `img`, `br`) has no closing tag. A secret field (a password, a one-time code, a card number, a field ever seen as a password) gets no `value`, and its element carries `value_hidden`.
- Dropped: every node not shown, `<input type="hidden">`, `<script>`, `<style>`, `<noscript>`, `<template>`, comments, `data-*`, `on*` handlers, every other attribute (`class`, `id`, `style`, `src`), and the children of an `svg`.
- Numbered: a shown node the page list would list (by the role rule or the hand cursor rule), and the root: by element with its own number, by point with role `clickable` when nothing lists it. A numbered node carries `n="<number>"`, and `elements` holds its page list element. Numbers come from the host's page list counter, so the next step resolves them like any number.

An old host answers 404 `not_found`. Anton reads that from the code only: the pod's 404 `session_not_found` is another case.

## Search fields and forms

Two facts on a page's elements say what a step on them would send. A host leaves out what it can't tell, and Anton then asks.

- `searches` is `true` on a text field where Enter only searches. The field isn't secret. No element from the field up to its form carries an attribute that writes (`hx-post`, `hx-put`, `hx-patch` or `hx-delete`, with or without `data-`, `data-turbo-method`, `data-method`), and no submit button of the form has a `formmethod` other than GET. The field is also one of these two:
  - It is inside a search landmark (`role="search"` or a `<search>` element), and its form, if it has one, isn't `method="post"` or `method="dialog"`.
  - It is a search field (`type="search"`, `role="searchbox"`, or a name that starts with the word "search") in a form that says `method="get"`, or that has an `action` and no `method`. A form with neither is a script's own and can save anything.
- `form` is a number on a text field, a select, a check box, a radio, a switch, a slider and a submit button whose form has a submit button. Controls with the same number are in the same form. Numbers start at 1 in document order on each page read, and mean nothing across reads. A control's form is its `form` property, so `form="id"` counts, else the closest `<form>`.

## Hand cursor elements

The page list also lists, with role `clickable`, blocks the page reacts to that no tag or role names, found by the hand cursor the page shows over them. The host adds a node after its role pass when all of these hold:

1. The role rule doesn't list it, and no listed element is around it.
2. Its computed cursor is `pointer` and its parent's is not, so only the outermost node of a hand area counts.
3. The host's visibility rule shows it.
4. It is not a `label`, not inside one, and holds no checkbox, radio or switch.
5. It holds no listed link.
6. It is no duplicate by position. On screen: the host's hit test at its center finds no listed element. Off screen: its center lies inside the box of no listed element outside it.
7. Listed elements inside it cover less than half its area.

The pass walks at most 20,000 elements. The name is the host's usual name of a generic clickable. Hand cursor nodes take only the places left under the page list's element limit after the role pass, so no element the role rule lists drops out.
