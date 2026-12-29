---
title: Write check
description: What the write check can read, when it asks for approval, and how the replay test holds it to a card budget.
---

# Write check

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

## The replay

`scripts/write_check_replay.py` replays `tests/fixtures/write_check_replay_corpus.yaml` through one anton tree's write check, cell by cell with each chat's earlier cells. The corpus holds about 130 synthetic analysis chats. They mix pandas, SQL reads, helper modules, restarts between turns, page builds and real writes, and each cell is labeled by hand. Each must-hold cell is paired with must-stay-free cells that share its `pair` id. The replay prints cards per 100 cells and per 100 questions by kind, real writes carded, cards on cells that write nothing, each pair's result, and the causes the cards name. It takes a few seconds:

```bash
uv run python -I scripts/write_check_replay.py                         # this tree
uv run python -I scripts/write_check_replay.py --tree /path/to/other/anton --commit <sha> --out other.json
uv run python -I scripts/write_check_replay.py --tree . --compare other.json   # exit 1 on a lost hold or more noise
```

It runs any anton commit's write check, the older `earlier_code=` form included. It exits 2 when it refuses to score: Python imported the check from anywhere but `--tree`, it can't import one there, or `--compare` got a scorecard of another corpus. A failed `--compare` exits 1. `--accept <yaml>` maps cells that write nothing and may newly ask to the reason each must, under `no_write_cards`; `--compare` doesn't count those cards against the base. A lost real-write card can't be accepted. A check that raises counts as a card, as it does in a session. `--code-root` passes the project folder as a local pad's `code_root` on a tree that takes it. A tree whose check takes `swaps` gets it, as a local pad runs the code the check hands it.

Every cell has an `id`, its key in scorecards and the budget: the chat's code and a number. A new cell takes its chat's next free number, so no other key moves.

`tests/test_write_check_replay.py` holds this tree to `tests/fixtures/write_check_replay_budget.yaml`. Its lists are exact: the real writes carded on a rule of their own, those carded only by the "can't be checked" card, the known misses, the cells that write nothing but get a card, and the broken pairs. The test fails when the scorecard differs from any list in either direction, and names the cells. So a change that frees five cells and cards five others fails too. A change that frees cells or starts catching a write updates the lists. A change that adds cards says in its PR which cells gained one and why each must ask, and a change that narrows the "can't be checked" card says what holds each write it frees.

## The outside scope

`ANTON_WRITE_APPROVAL_SCOPE` says what the check holds. `all`, the default, is everything above. Under `outside`, the check asks about what a step sends from this computer, and leaves the project's own files, local databases, tests, installs, git and requests to `localhost` alone. A host that already shows a person every file change, and wants every message and record change approved, sets it.

A step is held when the check reads that it:

- sends an HTTP request that isn't known to only read, whichever library makes it;
- sends an email, or opens a network connection of its own to another computer;
- calls a service client's method whose name writes, or a client the check doesn't know with a saved connection's credential;
- changes data in a database that isn't on this computer, or runs SQL the check can't read;
- writes a file to a remote address, such as `s3://`;
- clicks or types in a browser that isn't on a local page;
- runs a program that does one of these: `curl -X POST`, `gh pr comment`, `kubectl apply`, `npm publish`, a script or a `make` target that sends;
- runs code the check can't read.

`anton/core/utils/known_reads.py` lists the POST requests that only read, such as a Notion search or a GraphQL query, and `sender_programs.py` the programs that send. A request to an address the lists don't name asks.

A project script or module is read where the step runs it, with what it runs, sources and imports in turn. Any send in it that its run can reach asks, whichever words the command gives, so `python sync.py pull` asks when `sync.py` can also push. `script_runs.py` leaves out only what the command proves:

- a branch that waits for an on/off flag, where `argparse` or `click` alone sets the flag and every word of the command is known. `python labels.py` doesn't ask when the changes wait for `--apply`;
- a function that nothing the script runs mentions;
- a send to an address on this computer that the command sets, as `BASE_URL=http://localhost:8000 python seed.py` does.

A flag the script may set some other way, such as from a config file or a module it imports, proves nothing, so the branch stays.

`project_reach.py` follows a Python script. It starts at the code that runs, reaches each function and class that code names, in any of the project's files, and reads a file once however many others import it. A name is enough: `Thread(target=push)` and a table `{"a": push}` both reach `push`. A request function that several methods share, as `_request(method, path)` is, sends only where a call of it does, so `client.items()` doesn't ask when only `client.add()` posts.

`linked_names.py` gives a file what it imports from the project's other files: a client, a database handle, an address or a function that returns one. So `slack.chat_postMessage(...)` asks when `clients.py` makes `slack`, and a post to `settings.API` doesn't when `settings.py` says `http://localhost:8000`. Python's own rules say where a module is found: the folder the command runs in, `PYTHONPATH`, what the script adds to `sys.path`, and the other packages of a repository that has several.

A function a web server runs for an address, `@app.post("/pay")` or Express's `app.post("/pay", ...)`, doesn't count when the step only starts the server. A test client that asks the server in place reaches it, whether a test file or the step itself makes the client: `TestClient(app).post("/pay")` asks when the project's `pay` sends, and `.get("/orders")` doesn't.

`task_files.py` finds the commands behind a name: a make target, a package script in any of a repository's packages, a `just` recipe, a task for Taskfile, `poe`, `nox`, `invoke`, `rake`, `deno` or `mise`, and a script `pyproject.toml` names. A program the check doesn't know that starts one it does, as `doppler run -- python sync.py` does, is read from there on. A flask or django command of the project's own is read as the function behind it.

`other_code.py` reads Node, Ruby, PHP and Perl scripts by their words, not as code. A script counts as sending when its text has a request that writes, a client that signs in and is told to write, or a command that sends. It follows a chain of calls, `db.from("users").insert(row)`, to each method it names. It stays quiet for this computer only when every request it makes goes to a `localhost` address it writes out itself, so `process.env.API || "http://localhost:3000"` asks. A client counts as local when every address it is made with, as `baseURL` or `host`, is on this computer. A few packages whose methods say nothing by their names, such as Redis and Knex, have lists of their own. Prisma's client counts as local when the project's schema says `sqlite`.

A notebook's own lines are read as the calls that do the same: `!cmd`, `%run`, `%%bash` and `%sql`. A cell in another language counts as code the check can't read.

These ask because the check can't tell what runs:

- a script the check can't name or find, such as `python "$file"`;
- Python it can't parse, such as Python 2;
- a chain of scripts more than 12 deep, or a project it can't finish reading in four seconds.

A client the check doesn't know is judged by its methods' names, and so is what it reads: `item = client.items.get("a")` doesn't ask, and `item.delete()` after it does. A database's own function goes by its name too, so `db.rpc("close_month")` asks and `db.rpc("get_totals")` doesn't.

A helper is read with what each call passes it: `ask("query { me { id } }")` doesn't ask, whatever `ask` posts, and one call of it with a mutation does.

What a step runs on another computer, through `ssh`, `paramiko`, `fabric` or `kubectl exec`, asks unless every command of it only looks, such as `tail` or `psql -c "select ..."`. Opening a way to another computer's server, with `kubectl port-forward`, `ssh -L` or a database proxy, asks too, because what goes through it later is addressed to `localhost`.

A server on this computer is local work whatever its kind: a client made with a `localhost` address, `aws --endpoint-url http://localhost:4566`, a dbt target on DuckDB. An address the check can't read, such as `os.getenv("DATABASE_URL", "postgresql://localhost/app")`, isn't one. In a command, a variable the script itself sets once is filled in, so `API=https://api.example.com; curl -X DELETE "$API/items/4"` is read whole.

The card shows each send: its method and address or its command, then each part of what it sends. A part the step makes as it runs is marked so, and the card then shows the step's code too. Its buttons are Allow and Don't allow, and one card nobody answers doesn't refuse the next.

### The guard in the scratchpad

Reading code can miss a send. So under `outside`, a local pad runs each step under a guard (`anton/core/backends/send_guard.py`), which sees each HTTP request, email and connection as it leaves and refuses one that isn't known to only read, unless the step's card was allowed. It judges a request by the same list as the check. It only refuses: it never asks, and never runs a step again, since a step that ran twice could send its first message twice. The refusal tells the agent to write the request out in the step's own code, where the card can show it.

Because a guarded pad refuses what gets past the check, a few steps that most likely send nothing raise no card there (`ScratchpadRuntime.guards_sends`): a request under a library that answers it in the process (`responses`, `respx`, `moto`, `httpx.MockTransport`), a sender the step defines and never calls, a `requests.Request` it never sends, and a method whose name says nothing on a client whose requests the guard sees. A pad without the guard asks about each of these.

The guard also keeps saved connections' variables (`DS_*`) from the programs a step starts. A program gets the ones its command names when the check knows it only reads, and all of them once the card is allowed. The step's own Python reads every one.

An app's backend started with `launch_backend`, or by the page builder, asks first when it declares saved connections, since it can send with them for as long as it runs.

### What it can't hold

- A program the check doesn't know, sending with a login of its own, where its words don't say so. `acmecli issue create` asks and `acme-sync --all` doesn't.
- A library that opens its connection in C, such as `pycurl`, gRPC or `libpq`, where the check can't read the call.
- An address that changes something on a `GET`, where its name doesn't say so. `/sendMessage` asks, and so do the known ones, such as a Jenkins `/build` or a deploy hook.
- `git push`, which never asks.
- Code written to get around the check.
- A server the step starts, which sends later, when something asks it to.

`tests/outside_send_cells.py` holds the cells both ways by the shape of a step, `tests/outside_send_pairs.py` by client and program, `tests/outside_send_clients.py` the everyday reads and writes of popular services' clients, in Python and Node, `tests/test_other_code.py` what a Node script's words say, `tests/script_run_projects.py` by how a command runs a script, `tests/task_and_node_projects.py` by the tool that runs it and for scripts in other languages, `tests/test_project_reach.py` by what a script's run can reach, `tests/test_linked_names.py` by what a file gets from the project's others, `tests/sending_scripts.py` the scripts that are easy to read wrong, and `tests/fixtures/write_check_replay_outside_budget.yaml` the replay's exact lists under this scope (`scripts/write_check_replay.py --scope outside`).
