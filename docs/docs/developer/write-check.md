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

`ANTON_WRITE_APPROVAL_SCOPE` says what the check holds. `all`, the default, is everything above. Under `outside`, the check asks about what a step sends from this computer, and leaves the project's own files, local databases, tests, installs, git and requests to `localhost` alone. A host that already shows a person every file change, and wants every message and record change approved, sets it. `ANTON_WRITE_APPROVAL_UNCHECKED` has no effect under `outside`: a step the check can't read always asks.

Three parts work together:

1. The check reads a step before it runs and lists every send it finds.
2. The card shows that list, and the person allows it or doesn't.
3. The guard in the scratchpad watches the step run. It lets out what the card named and refuses anything else, before and after Allow.

A step is held when the check reads that it:

- sends an HTTP request that isn't known to only read, whichever library makes it;
- sends an email, or sends data over a network connection of its own to another computer;
- calls a service client's method that isn't known to only read, or a client the check doesn't know with a saved connection's credential;
- runs a statement on a database on another computer that isn't known to only read, or SQL the check can't read;
- writes a file to a remote address, such as `s3://`, `gs://` or `sftp://`, whichever library writes it;
- clicks or types in a browser that isn't on a local page;
- runs a program that does one of these: `curl -X POST`, `gh pr comment`, `kubectl apply`, `npm publish`, a script or a `make` target that sends;
- runs code the check can't read.

### What the check reads

`anton/core/utils/known_reads.py` lists the POST requests that only read, such as a Notion search or a GraphQL query. A request to an address the lists don't name asks. `known_clients.py` lists the clients whose messages don't say what they change, such as database drivers, with the methods of each that only read. Every other method of those clients asks. So does a method that the code picks as it runs, such as `getattr(client, name)(...)`, unless the client is on this computer. To add a client, add its reading methods there. Any other client is judged by its methods' names, and so is what it reads: `item = client.items.get("a")` doesn't ask, and `item.delete()` after it does. The check follows a client or a record through the names, lists, dicts, functions, generators, context managers and objects that hold it. Sorting, splitting or changing the data a client gave back doesn't ask.

A statement on another computer's database only reads when it is a `SELECT`, `WITH ... SELECT`, `SHOW`, `DESCRIBE`, `PRAGMA` or an `EXPLAIN` of a read, or when what it changes ends with the session, such as `SET` or `CREATE TEMP TABLE`. `CALL`, `UNLOAD`, `COPY INTO`, `EXPORT DATA` and a `SELECT` that calls a function known to act all ask, and so does a `SELECT` that calls a function whose name says that it acts, such as `purge_old_rows()`. Where T-SQL runs several statements on one line, each of them is judged.

`sender_programs.py` lists the programs that can send. The check looks past the programs that start another one, such as `sudo`, `env`, `npx`, `uv run`, `doppler run --`, `xargs` and `docker run`. A program it knows asks unless the command's words are a known read or the command stays on this computer, so a word it doesn't recognize asks. A command is read in the folder it runs in: the one `cwd=`, `os.chdir` or `cd` names, until the subshell that changed it ends. A program it doesn't know asks only when its own words say that it writes, as `tool issue create` does, or when the command hands it a saved connection's credential. Text that is piped into a shell asks when the check can't read it, but for an install script that `curl` or `wget` fetches.

A test run asks when its command, or an address setting it is started with, names a server on another computer. `kubectl port-forward`, `ssh -L` and a database proxy ask, unless a later command in the same step goes through them, every later command is a known read, and the tunnel ends with the step. What a step runs on another computer, through `ssh`, `paramiko`, `fabric` or `kubectl exec`, asks unless every command of it only looks.

A server on this computer is local work whatever its kind: a client made with a `localhost` address, `aws --endpoint-url http://localhost:4566`, a dbt target on DuckDB. An address the check can't read, such as `os.getenv("DATABASE_URL", "postgresql://localhost/app")`, isn't one. A database program that is told of no server, such as `psql app`, talks to this computer too. It asks when `PGHOST`, `PGSERVICE` or `MYSQL_HOST` names another computer, or when a file the step sources or a store of secrets may set one of them. A Redis, MongoDB or MySQL client made with nothing that may name a server connects to this computer, so it's free. A Postgres client with no host asks, because `PGHOST` may name one.

A helper is read with what each call passes it: `ask("query { me { id } }")` doesn't ask, whatever `ask` posts, and one call of it with a mutation does. A command is followed the same way through a helper, a loop, `pool.map` or `pool.submit`. A helper that is handed to code the check can't follow, as in `retry(run)`, counts as called with something it can't read. A test library, a `patch`, or a function or `Mock` put in place of a library's method makes a call free while it is on: from its `start()` or assignment until `stop()`, `undo()` or the line that puts the method back, and inside its `with` or decorated function. A test library that is only imported makes nothing free.

On Windows, the check reads `cmd` and PowerShell lines and the project's `.bat`, `.cmd` and `.ps1` files by their commands. It doesn't follow PowerShell's own functions and loops, and an encoded PowerShell command asks.

### Project code

A project script or module is read where the step runs it, with what it runs, sources and imports in turn. Any send in it that its run can reach asks. `script_runs.py` leaves out only what the command proves:

- a branch that the command's flags or subcommand turn off, where `argparse`, `click` or `typer` alone sets them and every word of the command is known. `python labels.py` doesn't ask when the changes wait for `--apply`, and `python labels.py --no-send` doesn't when that flag stops them;
- a function that nothing the script runs mentions or, in a shell script, that no command calls. When a shell script starts a program by a variable the check can't fill in, such as `$step`, any of its functions may run;
- a send to an address on this computer that the command sets, as `BASE_URL=http://localhost:8000 python seed.py` does.

A flag the script may set some other way, such as from a config file or a module it imports, proves nothing, so the branch stays. A file that the step writes, copies, moves or edits before it runs is read as the step leaves it.

`project_reach.py` follows a Python script. It starts at the code that runs, reaches each function and class that code names, in any of the project's files, and reads a file once however many others import it. A name is enough: `Thread(target=push)` and a table `{"a": push}` both reach `push`. A request function that several methods share, as `_request(method, path)` is, sends only where a call of it does, so `client.items()` doesn't ask when only `client.add()` posts. A call that leaves the method out has the function's default, so `ask("/items")` doesn't ask where `ask` has `method="GET"`.

`linked_names.py` gives a file what it imports from the project's other files: a client, a database handle, an address or a function that returns one. So `slack.chat_postMessage(...)` asks when `clients.py` makes `slack`, and a post to `settings.API` doesn't when `settings.py` says `http://localhost:8000`. Python's own rules say where a module is found: the folder the command runs in, `PYTHONPATH`, what the script adds to `sys.path`, and the other packages of a repository that has several. An address that the step sets itself, `settings.API = url`, counts as one the check can't read.

For a step's own code, `linked_names.py` writes out the project's classes and functions too, and the check reads the step again with them. So `save(table, item)` is judged by the table that the step hands it, and `push(rows, dry_run=True)` doesn't ask when `push` returns before it sends. What is too long or too deep to write out is judged by name. Where a project function makes a change whose content the card can't show, the card names that function.

`project_settings.py` finds the server that a project's own settings name, for Django, Flask, Alembic, Rails, Laravel, Prisma, Knex, Drizzle, Sequelize, Entity Framework, Ecto and Doctrine. A migration, and a write or an email through the framework, asks when that server isn't on this computer, or when the settings don't say which one it is. Settings that load a `.env` file don't say, unless the command sets the variable itself, because the check never reads that file.

A function a web server runs for an address doesn't count when the step only starts the server, whether a decorator names it (`@app.post("/pay")`), a call does (`app.add_url_rule("/pay", view_func=pay)`, Express's `app.post("/pay", ...)`), or it is a handler class's `do_POST`. A test client that asks the server in place reaches it, whether a test file or the step itself makes the client: `TestClient(app).post("/pay")` asks when the project's `pay` sends, and `.get("/orders")` doesn't.

`task_files.py` finds the commands behind a name: a make target, a package script in any of a repository's packages, a `just` recipe, a Procfile's process, a task for Taskfile, `poe`, `tox`, `nox`, `invoke`, `rake`, `deno` or `mise`, and a script `pyproject.toml` names. It reads every task the line names, with the arguments, folder, settings and dependencies of each. Where only the run knows the folder, as in `cd "$dir" && npm run send`, it reads the task by that name in every folder of the project that has one, and asks when none does. A project's build, lint, type check and tests stay free.

`other_code.py` reads Node, Ruby, PHP and Perl scripts by their words, not as code. A script counts as sending when its text, or a file it loads, has a request that writes, a client that signs in and is told to write, or a command that sends. It follows a chain of calls, `db.from("users").insert(row)`, to each method it names. It reads a script together with the project files it loads, so a client that `api.js` makes counts where another file posts with it, and a function of a loaded Node file that nothing names doesn't count. It stays quiet for this computer only when every request it makes goes to a `localhost` address it writes out itself, so `process.env.API || "http://localhost:3000"` asks. `go run`, `cargo run`, `Rscript`, `swift run`, `java X.java` and `dotnet run` on the project's own source ask when the same search finds a send in it.

A notebook's own lines are read as the calls that do the same: `!cmd`, `%run`, `%%bash` and `%sql`. A cell in another language counts as code the check can't read.

These ask because the check can't tell what runs:

- a script the check can't name, find or read to its end, such as `python "$file"`. A loop over up to 24 names that the command writes out, or that a pattern finds in the project, is read once for each;
- a script in a folder the check can't tell, such as `cd "$DIR" && python main.py`;
- a shell script that calls its own functions more than about 240 times, fewer when they are long;
- a project file it can't read: Python over 1,000,000 characters, another script over 400,000, or one in an encoding it doesn't name. The card names the file;
- Python it can't parse, such as Python 2;
- a chain of scripts more than 12 deep, or a project it can't finish reading in four seconds.

### The card

The card first lists everything the step would change outside this computer, one line each, in the order of the code: what it does, where it goes, and to whom, with an email's recipients and subject or a message's channel. The texts follow while there is room, and the card names each one that is cut or left out. Where the step makes a part as it runs, the card shows the code that makes it and names the pieces that only the run knows. For a script, it shows the project file that sends, and of a long one only the functions that do. It shows the step's code where a request sets something the list doesn't say, such as a header of its own, a cookie or a proxy, and where the step changes a body after writing it. The whole card stays under 8,000 characters. Characters that don't show, or that change the direction of the text, are written as their code points.

Allow covers what the card lists. When the check couldn't read the step, the card says so, and Allow then covers everything that step does. A step with more changes than one card can list gets no card: it doesn't run, and the agent is told to split it. One card nobody answers doesn't refuse the next.

`web_fetch` asks before it opens an address that changes something when it is opened, by the same list as a step's `GET`.

An app's backend started with `launch_backend`, or by the page builder, is read before it starts, with the project files it imports. It asks when it changes something as it starts, when it has saved connections and a route in any of its files changes something, and when the check can't read it. Allow covers everything the app does while it runs, since nothing watches it. A backend that only reads starts with no card. Opening an app's preview starts its backend with no card too, since only a person can open it.

### The guard in the scratchpad

Reading code can miss a send. So under `outside`, a local pad runs every step under a guard (`anton/core/backends/send_guard.py`), which sees each request, email and connection as it leaves. It never asks, and never runs a step again, since a step that ran twice could send its first message twice. The refusal says what works for that kind of send. A request, an email or a command is written out in the step's own code, where the card can show it, and a message to a server goes through that server's plain client. A usage report that a library sends in the background, or as it is imported, needs nothing more, and one sent at import fails like a lost connection, so the step can go on. A pad without a guard loads none of the guard's code.

After Allow, the guard lets out what the card named. An HTTP request must have the named method and fit the named address. When the server answers it with a redirect to another path of its own, the guard lets that request through too, and no other. A library's send must come from that library and from the named lines, or from the library's own thread. A thread that outlives its step may go on sending only to an address the card showed. An AWS call must be the named operation. A card that covers the whole step turns the guard off for that step.

A connection by itself is free, so port checks, TLS handshakes and a server's greeting go through, and so does anything on this computer. Name lookups are free, by UDP and by TCP. A `multiprocessing` connection to another computer is judged as it opens. The guard judges what the step says on the connection: a request by the same list as the check, and any other message by the library that sends it. It lets the clients in `known_clients.py` through where the step itself calls them, since the check reads those calls. It also lets a library through on the lines where the check knows that its call only reads, and where the step loops over what such a call gave it. The pad's own model, search and image helpers go through too, and the rest of anton's package doesn't.

Each program a step starts is judged by its command. One that the card or the check named starts as it is. Any other program starts without the saved connections' variables (`DS_*`), and a start whose arguments or input hold one of them is refused. A process of `multiprocessing` or `joblib` runs the step's own functions, so it gets the variables and the guard, and a program that it starts doesn't get them. When a shell line starts several programs, a credential reaches them only when the check cleared each one, so a command that needs it goes in a step of its own when the line also starts `pytest`.

Each Python a step starts runs the guard too, through a start-up file in `anton/core/backends/child_guard`. A refusal there looks like a failed connection to that program, is printed to its error output, and reaches the agent even when the step keeps that output to itself. An installed tool whose command the check cleared, such as `dbt debug`, may send what that command needs, while the project's own code that it runs stays judged. `python -m` with a tool's name doesn't count as such a tool. A Python that can't load the guard reaches only this computer. Programs in other languages have no guard, so only the check judges them.

Because a guarded pad refuses what gets past the check, a few steps that most likely send nothing raise no card there (`ScratchpadRuntime.guards_sends`): a request under a library that answers it in the process (`responses`, `respx`, `moto`, `httpx.MockTransport`), a sender the step defines and never calls, a `requests.Request` it never sends, and a method whose name says nothing on a client whose requests the guard sees. A pad without the guard asks about each of these.

### What it can't hold

- A program the check doesn't know, sending with a login of its own, where its words don't say so. `acmecli issue create` asks and `acme-sync --all` doesn't.
- An unknown program that reads a saved credential from a file the step wrote, or from text the step encoded first.
- A Node, Ruby, PHP, Perl, Go, Rust, R, Swift, Java or .NET program that sends through an installed package's wrapper whose name doesn't say so, or with a method it makes as it runs. In Node and Ruby, a client or a request function in the project's own files is followed.
- A library that opens its connection in C, such as `pycurl`, gRPC or `libpq`, where the check can't read the call. Under `uvloop` and `gevent`, the guard sees requests only.
- `python -I`, `-S` and `-E`, and a command that clears or replaces `PYTHONPATH`, start Python without the guard. The check then asks when it can't read the script to its end.
- A client in `known_clients.py` that a program uses, where no check read the call. Once a card names one of a library's sends, that library's messages in its own protocol go through for the whole step.
- An address that changes something on a `GET`, where its name doesn't say so. `/sendMessage` asks, and so do the known ones, such as a Jenkins `/build` or a deploy hook. A name that a code library has too, such as `/createOrder`, asks only at an API's address or with a query. A plain address that redirects to one that changes something is followed with no card.
- What an installed tool sends by itself, such as a usage report, once the check cleared its command.
- `git push`, which never asks.
- A route that sends only when a request asks for it, in an app with no saved connection.
- A server the step starts, which sends later, when something asks it to.
- Code written to get around the check.

### The cells that hold it

`scripts/write_check_replay.py --scope outside` replays the analysis chats and then the terminal commands in `tests/fixtures/write_check_replay_commands.yaml`. `write_check_replay_outside_budget.yaml` and `write_check_replay_commands_budget.yaml`, beside it, hold the exact lists under this scope.

| Tests | What they hold |
|---|---|
| `tests/outside_send_cells.py` | the shape of a step |
| `tests/outside_send_pairs.py` | clients and programs, each send beside a read that must stay free |
| `tests/outside_send_clients.py` | the everyday reads and writes of popular services' clients, in Python and Node |
| `tests/test_call_sends.py`, `tests/call_send_cells.py` | a step's own calls, how it comes to hold a client or a record, what it gets from the project, its SQL, and what the card says of each part |
| `tests/test_program_sends.py` | what a command starts, and the saved credentials it hands on |
| `tests/test_program_tables.py` | what the program tables say of a command's words, and what a server's SQL changes |
| `tests/script_run_projects.py`, `tests/python_projects.py`, `tests/sending_scripts.py` | how a command runs a script, and the scripts that are easy to read wrong |
| `tests/task_and_node_projects.py`, `tests/test_other_code.py` | the tools that run tasks, and scripts in other languages |
| `tests/test_project_reach.py`, `tests/test_linked_names.py`, `tests/test_project_settings.py` | what a script's run can reach, and what a file gets from the project's others |
| `tests/test_send_card.py` | the card |
| `tests/test_send_guard.py`, `tests/test_child_guard.py` | the guard, in the pad and in the Pythons it starts |
