# Computer control contract, v1 (ENG-5748)

This contract is shared by **mindsdb/anton**, **mindsdb/cowork-server** and **mindsdb/cowork** (desktop). Each repo keeps a copy of it.

If you change a shape here, change it in all three repos. The fixtures under `computer-contract/` are byte-identical in every repo, and each repo's tests load them.

**v1.7, terminals and running apps (ENG-5770, additive, bridge version stays `1`):** the helper request `windows` adds `running`, and its `frontmost` is the app in front as it is now (see `windows` below). A terminal's output is the one field value a read carries. For a terminal app alone (macOS: Terminal, iTerm2, Warp, kitty, WezTerm, Alacritty, Ghostty; Windows: Windows Terminal, the console host and OpenConsole), the element table lists its output area as one read-only element with `role: "terminal"`, `name: "Terminal output"` and its last line as `value`, and `text: true` puts its last lines first in `elements.text`, each with `path: "terminal"` (at most 80 lines and 4000 characters, the newest kept; `cut` is `true` when the buffer holds more). The lines end where the view does, so a terminal scrolled back reads what it shows. Secret-shaped values in them (`NAME_KEY=…`, `token: …`, `--password …`, `Bearer …`, `sk-…`, `ghp_…`, `AKIA…`, a long mixed-case key) read `[redacted]`: the desktop masks them before the answer leaves it. `el_press`, `el_focus` and `el_type` on it fail with `element_disabled`. Every other field's value stays unread. See `observe-terminal.json`. A read walks the app's window the person is in (the focused one, else the main one; on Windows the foreground window) and what floats on the app (menus, sheets, dialogs, popovers), never the app's other windows: two Chrome windows, each with a form, no longer read as one. `elements.other_windows` lists the other windows' titles (at most 10, capped like `name`, untitled ones left out), only when there are any. See `observe-other-windows.json`.

**v1.6, Windows (ENG-5822, additive, bridge version stays `1`; nothing changes on a Mac):** the desktop registers `"platform": "win32"` when its helper is the Windows one (native/computer-helper-windows, UI Automation). Everything below holds on both, except the key names, which are per OS (see `press`): on Windows the desktop and the helper press a stray `cmd` as Ctrl, drop `fn`, and refuse Ctrl+Shift+Esc, Ctrl+Alt+Delete and Win+L on top of the list below. `bundle` on Windows is the app's lowercased .exe file name (`chrome.exe`; `explorer.exe` is the desktop, the taskbar and File Explorer). On Windows `permissions.screen` and `permissions.accessibility` are always `true` (Windows asks for neither), and an app running as administrator can't be read or acted on. `/act` fails with `permission_missing` and the helper's message says so. A read of it carries `elements.blocked: "elevated"`. A frame held because such an app is in front has `frames_held.reason: "elevated"` (v1.6; Windows only). Global coordinates are the helper's own: Quartz points on a Mac, physical pixels on Windows; `/act` maps frame pixels with the frame's own `geometry` either way.

**v1.1 (additive, bridge version stays `1`):** element items carry `path`; `/observe` takes `frame: false` (elements only, no capture) and `window: true` (the target app's window alone, long edge at most 768). A client that sends neither sees v1 unchanged, apart from the extra `path` field.

The reference implementation is Freefall (https://github.com/walidboulanouar/freefall, MIT, commit 8fc22dd). Any file ported or adapted from it carries this header:

```
Adapted from Freefall (https://github.com/walidboulanouar/freefall), MIT License,
Copyright (c) 2026 Freefall contributors.
```

## 0. Names

| Thing | Name |
|---|---|
| User setting (server) | `computer_control_enabled` (bool, default **false**) |
| Hold-to-talk shortcut setting (desktop) | `computer.talkShortcut`, default `ctrl+space` |
| Runtime credential kind | `computer` |
| Server health capability | `computer_control` |
| Preload capability flag | `supportsComputerControl` |
| anton tool name | `computer` |
| Turn request flag (POST /api/v1/responses body) | `computer: true` |
| Voice session mode | `mode: "computer"` (push-to-talk transcript only, same as dictation) |
| Bridge protocol version | `1` |

## 1. Desktop bridge (Electron main, loopback HTTP)

The hardening is the same as `src/main/browser-bridge.ts`:

- It binds to 127.0.0.1 on a random port.
- Each launch generates a fresh 32-byte random bearer key. Requests must send `Authorization: Bearer <key>`, which is checked in constant time.
- `Host` is pinned to `127.0.0.1:<port>`.
- A request carrying `Origin` or any `Sec-Fetch-*` header is refused with 403.
- JSON bodies are capped at 256 KB.

All requests are JSON in and JSON out.

Every error response looks like this:

```json
{"ok": false, "error": "<code>", "message": "<human text>"}
```

### GET /healthz

```json
{"ok": true, "version": 1,
 "helper": "ready" | "starting" | "missing" | "crashed",
 "permissions": {"screen": true, "accessibility": true, "microphone": true},
 "displays": [{"id": 1, "x": 0, "y": 0, "width_pt": 1512, "height_pt": 982, "scale": 2, "main": true}],
 "busy": false,
 "stop_controls": true}
```

`stop_controls` tells you whether the listen-only tap is running, which is what makes Esc twice and takeover work. While it is `false`, `/act` is refused with `permission_missing`.

### POST /observe

Request (every field is optional):

```json
{"display": 1, "target_app": "Safari",
 "elements": true, "max_edge": 1280,
 "after_seq": 41, "timeout_ms": 1500,
 "frame": true, "window": false}
```

- `after_seq`: wait up to `timeout_ms` for a frame whose `seq` is greater than this. If none arrives, return the newest frame with `"changed": false`.
- `target_app`: when set, the element table is that app's. Otherwise it is the frontmost app's.
- `frame` (contract v1.1, default `true`): `false` reads the element table alone. Nothing is captured and Screen Recording is not needed (Accessibility is). The answer's `frame` has the target window's display in its own points (`width`/`height` are points, so the items' `x`/`y` are too), a fresh `seq` that `/act` maps like any other, `changed_rect: null` and `"jpeg_b64": null`. Without Accessibility, `frame` and `elements` are null and `frames_held` is `{"reason": "accessibility_off"}`. `after_seq` is ignored. With no frame to keep fresh, the table may take up to 2 s to read (a frame's table stops at 0.8 s). See `observe-elements-only.json`.
- `window` (contract v1.1, default `false`): `true` captures the target app's frontmost window alone, never the rest of the screen, one shot, long edge at most 768 (or `max_edge` if smaller), JPEG, password fields blacked out or the frame held as above. The frame's pixels map to that window's bounds, so `/act` coordinates on its `seq` land in the window. `elements` follows the `elements` field as usual, mapped to the same window frame. If the app has no window on screen the call fails with `element_missing`. `frame: false` with `window: true` is refused (`bad_request`). macOS 14 or later; earlier systems fail with `helper_unavailable`. See `observe-window.json`.
- `skip_own` (contract v1.2, default `false`): `true` reads the frontmost app that isn't the helper's owner: when Cowork is in front, the regular app owning the topmost normal window below it. For a read of the person's screen, not for a task's target.
- `keep_stop` (contract v1.3, default `false`): `true` reports a pending stop in `stopped` and leaves it pending, so the next `/act` is still refused. For reads between a task's steps and reads of the screen, which must never clear a stop the person made. Without it, the answering `/observe` takes the stop as before.
- `text` (contract v1.5, default `false`): `true` adds `elements.text`, what the app's windows say, for a task that reads ("read my latest messages"): `{"lines": [{"text": "...", "path": "..."}], "cut": false}`. Static text only, never a field's value, in reading order, on screen only, each line with its `path`, whitespace collapsed, a repeat of the line before skipped. At most 250 lines, 6000 characters in all and 300 a line; `cut` is `true` when more didn't fit. The walk reads further for it (at most 900 elements instead of 450). It goes to the decision only, never into a recorded step. A terminal's output comes first in it (v1.7, above).

Response:

```json
{"ok": true,
 "frame": {"seq": 42, "captured_at": 1734450000.123, "width": 1280, "height": 832,
           "display": 1, "changed": true, "changed_rect": [x, y, w, h] | null,
           "jpeg_b64": "..."},
 "elements": {"table_id": "t42", "truncated": false, "app": "Safari", "bundle": "com.apple.Safari", "pid": 123,
              "items": [{"n": 1, "role": "button", "name": "Reply", "value": null, "enabled": true,
                         "layer": "sheet" | null, "dialog": "Delete Report?" | null,
                         "x": 734, "y": 144, "w": 60, "h": 24, "secure": false,
                         "path": "Inbox > Toolbar"}]} | null,
 "frontmost": {"app": "Safari", "bundle": "com.apple.Safari", "pid": 123},
 "pointer": {"x": 600, "y": 400},
 "frames_held": null | {"reason": "password_field_unbounded" | "accessibility_off" | "ax_read_failed" | "mask_scan_incomplete" | "elevated", "since": 1734450000.0},
 "stopped": null | "escape" | "user_input" | "stop_request"}
```

`stopped` (contract v1, review fix): the stop state that was pending when this observe began. This observe clears it. When it is non-null, anton MUST end the current `do` run or `act` and report "stopped by you". It must not keep acting.

Rules for `frame` and `elements`:

- `frame` coordinates are frame pixels, origin top-left, long edge at most `max_edge`.
- `items[].x` and `items[].y` are the element's **centre** in frame pixels.
- At most 150 items. Open menus, sheets and dialogs come first, then enabled actionable elements, then the rest, in reading order.
- A tab group's tabs (contract v1.5): at most 10 a group, the selected one and those nearest it, with `role` `"tab"`. A browser with hundreds of tabs no longer fills the table. The desktop lists a browser's every tab another way.
- Web content (contract v1.5): before the first read of an app the helper turns its page's tree on, once: `AXEnhancedUserInterface` for a Chromium browser (Chrome, Edge, Brave, Arc, Vivaldi, Opera), `AXManualAccessibility` (Electron's) for any other. That first read waits for the page, up to 3 s for a browser and 0.3 s for an Electron app. When the helper exits it sets back what it turned on; a browser that had it on already is left as it was.
- `name` and `value` are capped at 60 characters.
- `path` (contract v1.1): where the element sits, the names of the containers above it (window, sheet, group, toolbar, tab group, split group, scroll area, outline, list, table, browser, web area) outermost first, the last three joined by `" > "`. `""` when no container above it is named. Capped like `name`, per container.
- `role` is the lowercased AX role without `AX` (`button`, `textfield`, `searchfield`, `checkbox`, `menuitem`, `row`...). Clients map roles in one place of their own.
- A terminal's output area (v1.7) is listed once, with `role: "terminal"`, and is read only.
- Only the window the person is in and what floats on the app are read (v1.7); the app's other windows are named in `other_windows`.
- Secure (password) fields are never listed, and neither is anything inside them.
- Password fields are blacked out in the JPEG.
- If the helper cannot prove there is no unmasked password field on screen, `frame` is `null` and `frames_held` is set.

### POST /act

Request:

```json
{"frame_seq": 42, "table_id": "t42",
 "commands": [ <Command>, ... ],   // at most 12
 "confirmed": [0, 3]}              // indexes the gate already confirmed (informational)
```

Coordinates are frame pixels of `frame_seq`. The bridge maps them to global points using that frame's display geometry:

```
gx = display.x + (cx + 0.5) * width_pt / frame.width
```

The bridge must keep the geometry of its last 8 frames. If it no longer has the geometry for `frame_seq`, it fails with `no_frame_mapping`. Element commands resolve `n` against `table_id`; the client keeps its last 8 tables.

Commands (`op`):

| op | fields | notes |
|---|---|---|
| `move` | `x, y` | |
| `click` | `x, y, button?: left\|right\|middle, count?: 1-3` | |
| `drag` | `x1, y1, x2, y2` | down, 8 interpolated steps, up |
| `scroll` | `x, y, dx, dy` | pixels; lines = -round(d/40), at least ±1 |
| `type` | `text` (≤2000 chars) | Unicode events in chunks of 20 UTF-16 units; independent of keyboard layout |
| `press` | `keys: ["cmd","shift","t"]` | per OS. **macOS**: modifiers `cmd ctrl alt shift fn`; `delete` is Backspace, `forwarddelete` is Delete. **Windows** (v1.6): modifiers `ctrl alt shift win`; `delete` and `del` are Delete, `backspace` is Backspace; a stray `cmd` is Ctrl, `fn` is dropped. Both: letters, digits, punctuation, `return tab space escape home end pageup pagedown left right up down f1`–`f12` |
| `wait` | `ms` (≤10000) | |
| `open` | `target` (app name, bundle id, folder name, `https://` / `mailto:` URL; ≤200 chars) | |
| `el_press` | `n` | AX press, falling back to a click at the centre |
| `el_focus` | `n` | AX focus |
| `el_type` | `n, text` | AX insert (selected text, then value) with read-back; falls back to focus plus `type` |

Before an `el_*` command runs, the client re-reads the element. If its pid, role or name changed, or its frame moved by more than 1 pt, the command fails with `stale_target` and is **not** acted on.

**Hard client-side refusals.** These apply even if anton asks for them:

- `press`, or `type` built from held keys, matching any of: ctrl+cmd+q, cmd+shift+q, cmd+opt+shift+q, cmd+opt+esc, cmd+opt+shift+esc, cmd+ctrl+power, ctrl+opt+cmd+eject. These fail with `refused_chord`.
- Typing while cmd or ctrl is held fails with `refused_chord`.
- Clicks or typing into the Cowork app's own windows, or into the widget, fail with `self_target`.

**The app in front.** Before a batch on an element table that clicks, presses or types, the client brings the table's app to the front (to its Space) and waits for it, at most 1.5 s. When it won't come up, the batch fails with `not_front` and nothing is acted on.

**Execution.** Commands run strictly in order, one at a time. The first failure stops the batch, and the remaining commands are reported as `skipped`. Every injected CGEvent carries `eventSourceUserData = 0x434F574B` ("COWK"), so the tap can ignore our own input.

Response:

```json
{"ok": true,
 "results": [{"i": 0, "ok": true, "via": "ax-press" | "ax-focus" | "ax-insert" | "hid-events" | "open" | "wait",
              "observed": {"value": "..."} | null, "at": 1734450001.2},
             {"i": 1, "ok": false, "error": "stale_target", "message": "..."},
             {"i": 2, "ok": false, "error": "skipped"}],
 "stopped": null | "escape" | "user_input" | "stop_request",
 "last_seq": 43}
```

Error codes: `stale_target`, `element_missing`, `element_disabled`, `no_frame_mapping`, `refused_chord`, `self_target`, `off_screen`, `not_front`, `open_not_found`, `permission_missing`, `helper_unavailable`, `stopped`, `skipped`, `bad_command`, `timeout`.

### POST /confirm

Shows the confirmation pill in the floating widget and **blocks until the user answers**.

```json
{"id": "c-uuid", "summary": "Send email to Ana?", "detail": "Clicks \"Send\" in Mail",
 "target": {"x": 700, "y": 120, "frame_seq": 42} | null, "countdown_s": 10}
→ {"ok": true, "approved": false, "reason": "timeout" | "cancel" | "approve" | "escape" | "no_widget"}
```

- Running out the clock counts as **no**.
- There is no Return-key shortcut.
- A click in the first 0.5 s is ignored.
- Clicks produced by our own tagged events are ignored.
- Hovering over the pill pauses the countdown.
- If no widget is open, the answer is `approved: false` with `reason: no_widget`.

### POST /overlay

These calls are fire-and-forget and only change what the user sees.

```json
{"op": "state", "state": "idle|listening|thinking|working|waiting|done|error|stopped", "label": "Clicking Reply…"}
{"op": "preview", "x": 700, "y": 120, "frame_seq": 42, "label": "Reply"}   // widget flies there
{"op": "cancel_preview"}
{"op": "answer", "text": "Done — sent to Ana."}
```

### POST /stop

```json
→ {"ok": true}
```

It clears the queue, releases any held keys or mouse buttons, and the current `/act` call returns `stopped: "stop_request"`.

### Helper request `windows` (contract v1.4, the desktop only)

Not a bridge route: Electron main asks its helper directly, to describe the person's screen to the voice operator. It is never used to choose what to act on.

```json
→ {"frontmost": {"app": "Slack", "bundle": "com.tinyspeck.slackmacgap", "pid": 812, "own": false},
   "pointer": {"x": 640.0, "y": 410.0},
   "windows": [{"pid": 812, "app": "Slack", "title": "general", "own": false, "x": 0.0, "y": 25.0, "width": 1200.0, "height": 800.0}],
   "running": [{"app": "Slack", "bundle": "com.tinyspeck.slackmacgap", "pid": 812, "hidden": false},
               {"app": "Notes", "bundle": "com.apple.Notes", "pid": 901, "hidden": false}]}
```

- `frontmost`: the frontmost app, Cowork included (`own`: one of the helper's owner apps). As it is now (v1.7): on a Mac the app Accessibility says has focus, else the owner of the topmost normal window, else NSWorkspace's frontmost app, which lags an activation by up to seconds; on Windows the foreground window's app. Every read of the front app (`observe`, the front check before an act) uses the same answer.
- `running` (v1.7): every regular app that runs, wherever its windows are (another Space or virtual desktop, full screen, minimised, hidden), each once, the front one first, then those with a window in `windows`, then the rest. Never one of the helper's owner apps. On a Mac, the regular apps NSWorkspace lists and the owners of normal windows on any Space; on Windows, the apps with a top-level window of their own, cloaked or minimised included. `hidden` is always `false` on Windows. A helper before v1.7 leaves it out.
- `windows`: the normal windows on screen, front to back, in global points: layer 0, not transparent, at least 50 pt each way. A minimised window, or one on another Space, isn't listed. `title` is empty without Screen Recording.
- `pointer`: the mouse, in global points.

### Stop and pause, detected by the helper

The helper runs a listen-only event tap at session level.

- **Esc twice within 1.0 s** sets the stop state to `escape`.
- **Takeover.** While `busy`, real user input other than our tagged events sets the stop state to `user_input`. Real input means any of: a key down, a mouse down, a scroll, a changed modifier state, or 3 mouse moves within 0.25 s.

Either one stops the current `/act`. The next `/act` call is refused with `stopped` until anton calls `/observe` again. That `/observe` clears the stop state and **reports it in its `stopped` field**, so a stop can never be lost silently. Anton ends the run when it sees a stopped value.

## 2. Runtime credential: desktop to server

Desktop main registers the bridge on startup, and again on every server restart:

```
PUT    /api/v1/runtime-credential/computer   (requires X-Cowork-Window-Proof, like browser)
       {"url": "http://127.0.0.1:<port>", "key": "<bearer>", "version": 1,
        "platform": "darwin" | "win32", "permissions": {...same as healthz...}}
DELETE /api/v1/runtime-credential/computer
```

The server keeps this in memory only, and never logs `key`.

## 3. Server

- `GET /api/v1/computer/status` returns:

  ```json
  {"available": bool, "enabled": bool,
   "reason": null | "not_desktop" | "not_registered" | "disabled" | "zdr_restricted" | "agent_unsupported" | "org_disabled",
   "permissions": {...}}
  ```

- A turn gets the computer tool only if all of these hold:
  - the request body has `computer: true`;
  - `computer_control_enabled` is true;
  - a credential is registered;
  - the account is not zero data retention.

  The harness then builds `ComputerConfig(url, key, version)` and passes it to anton the same way `_browser_config` does.
- The server health capabilities include `computer_control`.
- `POST /api/v1/voice/session` accepts `mode: "computer"`. It behaves the same as dictation (transcript only), with a prompt hint that speech is a command for the computer.

## 4. anton `computer` tool

The tool is registered only when the host supplies a `ComputerConfig`.

The model calls `computer` with these actions:

- **`observe`**: returns the screenshot as an image block, plus the element table as text lines:

  ```
  #2 button "Search" @734,144
  #5 textfield "Query" = "jev" (in open sheet) @…
  ```

  The table is wrapped in an untrusted-data fence.
- **`act`** with `lines: str`: one command per line, using the grammar below. The lines are parsed and gated, then sent to `/act` in order. The result reports per-line `ok`/`error` and includes a fresh observe.
- **`do`** with `task: str`: the fast inner loop. A fast model streams command lines. Each complete line is parsed and gated (the risk check starts while the model is still streaming) and dispatched in order. The loop then settles (waits for a changed frame, ≤1.5 s) and repeats, up to 6 turns or 120 s. It checks `step_done` through the decider, and returns a summary.
- **`stop`**: calls `/stop`.

Line grammar, adapted from Freefall `commands.py`:

```
move X Y | click X Y [left|right|middle] [xN] | double X Y | drag X1 Y1 X2 Y2 | scroll X Y DX DY
type "text" | press KEY[+KEY] | wait MS | open "Safari"|"https://…" | say "…" | done "summary"
press #N | click #N | focus #N | type #N "text"
```

Parsing:

- Bullets, backticks, smart quotes and call syntax are cleaned up before parsing.
- Aliases (`doubleclick`, `hotkey`, `key`, `sleep`, `finish`, `write`) map to the canonical verbs.
- A line that is prose and not a command is kept as prose, not treated as an error.
- Coordinates out of bounds for the frame are **rejected**, not clamped.

The gate runs in this order (adapted from Freefall `safety/gate.py`):

1. **Deny typed text.** Shell-destroying text and remote-script piping (`rm -rf`, `sudo`, `mkfs`, `dd if=`, fork bomb, `diskutil erase`, `csrutil disable`, `curl … | sh` and its variants) is denied. Text is normalized first: lookalike letters, zero-width characters, and ANSI-C quoting.
2. **Always confirm.** These ask even if the user turned confirmations off:
   - cmd+q, cmd+w, cmd+delete variants
   - cmd+return and cmd+shift+d
   - multi-line `type`
   - starting another agent (`anton`, `cowork`, `claude`, `codex` typed at a command position)
3. **Name floor.** The target element's name, or the text of the dialog it sits in, matches the RISKY word list (send, delete, pay, purchase, buy, password, sign in, unsubscribe, cancel subscription… in en, es, fr, de, pt, it, ja, ko, zh). Buttons that back out (Cancel, No, Not now…) are excluded.
4. **Focus floor.** Return or Space with an unknown focused element, or Return in a text field that may send, triggers a confirm.
5. **Decider risk.** The decider is asked a 5-level risk question about send/delete/pay/credentials, through `/v1/decisions`, with a 2.5 s timeout. A score of 0.6 or more triggers a confirm. A malformed answer, timeout or error falls back to confirm. A score **never** removes a floor.
6. **Typed-line accumulation.** Text typed since the last Return is checked again with rule 1 when Return is pressed.

A confirm goes to the bridge's `/confirm`, so the widget pill shows it. A "no" stops the current reply and tells the model it was declined. A "yes" covers only that one line; it is never reused.

## 5. Fixtures (computer-contract/)

- `observe.json`: a sample `/observe` response with 3 elements.
- `observe-elements-only.json`: a sample `/observe` response to `{"frame": false}` (contract v1.1).
- `observe-window.json`: a sample `/observe` response to `{"window": true, "elements": false}` (contract v1.1).
- `observe-terminal.json`: a sample `/observe` response to `{"frame": false, "text": true}` on a terminal (contract v1.7): its output element and its last lines, one masked.
- `observe-other-windows.json`: a sample `/observe` response to `{"frame": false}` on an app with other windows (contract v1.7): they are named in `other_windows`, never read.
- `windows.json`: a sample answer to the helper request `windows` (contract v1.7): the one app on this Space, and the apps that run on others in `running`.
- `act-request.json` and `act-response.json`
- `confirm-request.json` and `confirm-response.json`
- `healthz.json`
- `runtime-credential.json`
- `lines.txt` paired with `lines.expected.json`: model lines and the structured commands each one parses to, including rejects. Tests in anton run against these pairs. The TypeScript tests in cowork use `act-request.json` to validate commands.
