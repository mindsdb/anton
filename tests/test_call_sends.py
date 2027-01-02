"""What the "outside" scope says of a cell's calls: the statements it sends a
database, the methods of each client, its requests and the files it writes
elsewhere. Every write sits beside a harmless neighbor that stays free."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from tests.call_send_cells import (
    ANSWERS_CHANGED_HERE,
    CLIENT_LOCAL,
    CLIENT_READING,
    CLIENT_WRITING,
    CLIENTS_MADE,
    INSIDE_A_DOUBLE,
    LIBRARY_READS,
    OUTSIDE_A_DOUBLE,
    PICKED_METHODS,
    PICKED_READS,
    PROJECT_HELPERS,
    PROJECT_STEPS,
    QUIET,
    RECORDS,
    RECORDS_CHANGED_THERE,
    SENDS,
    TWO_CLASSES,
    TWO_CLASSES_ONE_WITH_A_PROPERTY,
    WAYS_TO_A_CLIENT,
    WAYS_TO_A_RECORD,
)

from anton.core.utils import outside_sends
from anton.core.utils.known_clients import CLIENT_PARTS, CLIENT_READS, CLIENT_STATEMENTS
from anton.core.utils.server_statements import changing_statements, only_reads
from anton.core.utils.write_check import CellWrites, EarlierCell, SentPart, find_cell_writes

# ── Statements ──────────────────────────────────────────────────────────────

READING_STATEMENTS = [
    "SELECT 1",
    "select * from t where a = 'delete'",
    "SELECT * FROM t FOR UPDATE",
    "WITH a AS (SELECT 1) SELECT * FROM a",
    "with recursive a(n) as (select 1 union all select n + 1 from a) select * from a",
    "(SELECT 1) UNION (SELECT 2)",
    "FROM t SELECT a",
    "VALUES (1), (2)",
    "SHOW TABLES",
    "DESCRIBE TABLE t",
    "EXPLAIN SELECT * FROM t",
    "EXPLAIN\nDELETE FROM t",
    "EXPLAIN (FORMAT JSON) UPDATE t SET a = 1",
    "EXPLAIN ANALYZE SELECT 1",
    "PRAGMA table_info('t')",
    "SET search_path TO x",
    "SET LOCAL statement_timeout = 5",
    "USE WAREHOUSE w; SELECT 1",
    "BEGIN; SELECT 1; COMMIT",
    "CREATE TEMP TABLE a AS SELECT 1",
    "CREATE OR REPLACE TEMPORARY TABLE a (b int)",
    "DROP TABLE IF EXISTS #tmp",
    "SAVEPOINT a",
    "RESET ALL",
    "LISTEN x",
    "PREPARE p AS SELECT 1",
    "CLOSE c",
    "ALTER SESSION SET QUERY_TAG = 'x'",
    "DECLARE c CURSOR FOR SELECT 1",
    "DECLARE @x INT = 5\nSELECT @x",
    "FETCH 10 FROM c",
    "COPY (SELECT 1) TO STDOUT WITH CSV",
    "LIST @stage",
    "GET @stage/x file:///tmp",
    "SELECT NET.HOST('https://a.b/c')",
    "SELECT net.http_get('https://a.b/c')",
    "SELECT * FROM pgmq.metrics('q')",
    "SELECT * FROM pgmq.list_queues()",
    "SELECT * FROM cron.job",
    "SELECT SYSTEM$TYPEOF(1)",
    "SELECT SYSTEM$CLUSTERING_INFORMATION('t')",
    "EXEC sp_help 't'",
    "IF EXISTS (SELECT 1 FROM t) SELECT 1",
    "CALL db.labels()",
    "SELECT a\nFROM t\nWHERE b = 1\nORDER BY a",
    "-- the week's orders\nSELECT count(*) FROM orders",
]
CHANGING_STATEMENTS = [
    "UNLOAD ('select 1') TO 's3://b/k' IAM_ROLE 'x'",
    "COPY INTO 's3://b/k' FROM t",
    "COPY INTO @stage/x FROM (SELECT 1)",
    "COPY INTO t FROM @stage",
    "COPY t TO 's3://b/k' (FORMAT parquet)",
    "EXPORT DATA OPTIONS(uri='gs://b/*') AS SELECT 1",
    "EXPORT DATABASE 's3://b/k'",
    "PUT file:///tmp/x @stage",
    "REMOVE @stage/x",
    "KILL 45",
    "KILL QUERY 4",
    "NOTIFY chan, 'x'",
    "ALTER SYSTEM SET a = 1",
    "ALTER TASK t RESUME",
    "EXECUTE TASK t",
    "UNDROP TABLE t",
    "OPTIMIZE TABLE t",
    "OPTIMIZE t ZORDER BY a",
    "VACUUM FULL t",
    "VACUUM",
    "CALL SYSTEM$SEND_EMAIL('a', 'b', 'c', 'd')",
    "CALL refresh_all()",
    "SET GLOBAL x = 1",
    "SET PERSIST x = 1",
    "SET PASSWORD = 'x'",
    "SELECT SYSTEM$CANCEL_QUERY('x')",
    "SELECT SYSTEM$CANCEL_ALL_QUERIES(5)",
    "SELECT SYSTEM$ABORT_SESSION(5)",
    "SELECT * FROM (SELECT net.http_post('https://a.b/c')) x",
    "WITH a AS (SELECT pgmq.send('q', '{}')) SELECT * FROM a",
    "SELECT cron.unschedule('x')",
    "SELECT cron.schedule('x', '* * * * *', 'select 1')",
    "SELECT pg_notify('a', 'b')",
    "select net.http_post('https://a.b/c')",
    "USE w; COPY INTO 's3://b/k' FROM t",
    "WITH a AS (SELECT 1) INSERT INTO t SELECT * FROM a",
    "WITH a AS (DELETE FROM t RETURNING *) SELECT * FROM a",
    "EXPLAIN ANALYZE DELETE FROM t",
    "IF 1 = 1 DROP TABLE t",
    "CREATE TASK t AS SELECT 1",
    "CREATE TABLE temp (a int)",
    "SECURITY LABEL ON TABLE t IS 'x'",
    "EXECUTE IMMEDIATE 'DROP TABLE t'",
    "EXECUTE IMMEDIATE 'KILL 4'",
    "BACKUP DATABASE x TO DISK = 'y'",
    "LOCK TABLE t IN EXCLUSIVE MODE",
    "DELETE FROM t",
]
#: Text a reader takes for no statement, though its first word is a verb of one.
NO_STATEMENTS = ["put > 5", "remove == 1 and kill < 3", "OPTIMIZE SPEND", "lock == 1", "Export the data", "vacuum == 'on'"]


@pytest.mark.parametrize("text", READING_STATEMENTS)
def test_a_statement_that_only_reads_is_known(text):
    assert only_reads(text)
    assert changing_statements(text, prose=False) == ()


@pytest.mark.parametrize("text", CHANGING_STATEMENTS)
def test_a_statement_not_known_to_read_is_held(text):
    assert not only_reads(text)
    assert changing_statements(text, prose=False)


@pytest.mark.parametrize("text", NO_STATEMENTS)
def test_text_that_only_starts_like_a_statement_is_no_statement(text):
    assert changing_statements(text, prose=False) == () or changing_statements(text, prose=True) == ()
    assert changing_statements(text, prose=True) == ()


# ── Clients judged by their calls ───────────────────────────────────────────


@pytest.fixture(autouse=True)
def _in_a_folder_of_its_own(tmp_path, monkeypatch):
    """So that a step's imports aren't found in this repository."""
    monkeypatch.chdir(tmp_path)


def _check(code: str, *earlier: str, guarded: bool = True, **given) -> CellWrites:
    return find_cell_writes(code=code, earlier=[EarlierCell(code=c) for c in earlier], snapshots=(), scope="outside",
                            guarded=guarded, **given)


def _steps(table: dict[str, tuple[str, list[str]]]):
    return [pytest.param(setup, step, id=f"{name}-{i}") for name, (setup, steps) in table.items() for i, step in enumerate(steps)]


@pytest.mark.parametrize(("setup", "step"), _steps(CLIENT_READING))
def test_a_clients_read_is_free(setup, step):
    found = _check(setup + step)
    assert not found.needs_approval(), (step, found.sql, found.calls, found.sends)


@pytest.mark.parametrize(("setup", "step"), _steps(CLIENT_WRITING))
def test_a_clients_write_is_listed(setup, step):
    found = _check(setup + step)
    assert found.sql or found.calls or found.sends, step


@pytest.mark.parametrize("code", CLIENT_LOCAL)
def test_a_client_of_a_server_on_this_computer_is_free(code):
    found = _check(code)
    assert not found.needs_approval(), (code, found.sql, found.calls, found.sends)


# ── Every other library ───────────────────────────────────────────────────

def _named(writes: CellWrites) -> str:
    """What a card names, in the step's order: a send's action, a data change's kind, or `sql` for a statement."""
    found = [(s.line, s.action) for s in writes.sends] + [(c.line, c.via) for c in writes.calls] + [(s.line, "sql") for s in writes.sql]
    return ", ".join(name for _, name in sorted(found, key=lambda pair: pair[0]))


@pytest.mark.parametrize(("code", "named"), SENDS, ids=[code.split("\n")[-1][-70:] for code, _ in SENDS])
def test_a_card_names_each_send(code: str, named: str):
    writes = _check(code)
    assert (_named(writes), writes.unchecked) == (named, False), writes.sends


@pytest.mark.parametrize("code", QUIET, ids=[code.split("\n")[-1][-70:] for code in QUIET])
def test_its_harmless_neighbor_is_free(code: str):
    writes = _check(code)
    assert not writes.needs_approval(), (_named(writes), writes.causes)


# ── Where a value comes from ────────────────────────────────────────────────

def _filled(way: str, use: str, **given: str) -> str:
    """A way's code with its `{use}` written in, each line as far in as the place it takes."""
    lines = [line for text in way.split("\n") for line in (
        [text.replace("{use}", part) for part in use.split("\n")] if text.strip() == "{use}" else [text])]
    code = "\n".join(lines)
    for name, value in given.items():
        code = code.replace(f"{{{name}}}", value)
    return code


@pytest.mark.parametrize("client", CLIENTS_MADE)
@pytest.mark.parametrize("way", WAYS_TO_A_CLIENT)
def test_a_client_is_known_however_the_step_comes_to_hold_it(way: str, client: str):
    needs, make, sends, reads = CLIENTS_MADE[client]
    assert _check(needs + _filled(WAYS_TO_A_CLIENT[way], sends, make=make)).needs_approval()
    read = _check(needs + _filled(WAYS_TO_A_CLIENT[way], reads, make=make))
    assert not read.needs_approval(), _named(read)


@pytest.mark.parametrize("way", WAYS_TO_A_RECORD)
def test_a_record_is_known_however_the_step_comes_to_hold_it(way: str):
    assert _named(_check(RECORDS + _filled(WAYS_TO_A_RECORD[way], 'issue.edit(state="closed")'))) == "edit"
    assert not _check(RECORDS + _filled(WAYS_TO_A_RECORD[way], "print(issue.title.strip())")).needs_approval()


def test_each_classs_own_client_is_told_from_anothers_of_the_same_name():
    assert [send.line for send in _check(_filled(TWO_CLASSES, 'self.client.set("a", 1)')).sends] == [11]
    assert not _check(_filled(TWO_CLASSES, 'print(self.client.get("a"))')).needs_approval()
    assert not _check(TWO_CLASSES_ONE_WITH_A_PROPERTY).needs_approval()


def test_a_record_kept_by_an_earlier_step_is_known():
    kept = RECORDS + "stale = [i for i in repo.get_issues() if i.comments == 0]"
    assert _named(_check("for issue in stale:\n    issue.create_comment('Still?')", kept)) == "create_comment"
    assert not _check("for issue in stale:\n    print(issue.title)", kept).needs_approval()


def test_what_an_earlier_steps_class_sends_as_a_with_ends_is_read():
    made = "import requests\nclass Timer:\n    def __enter__(self):\n        return self\n    def __exit__(self, *a):\n        requests.{}('https://api.example.com/a')"
    assert _named(_check("with Timer() as t:\n    print(t)", made.format("post"))) == "POST"
    assert not _check("with Timer() as t:\n    print(t)", made.format("get")).needs_approval()


@pytest.mark.parametrize("code", ANSWERS_CHANGED_HERE, ids=lambda code: code.split("\n")[-1][:60])
def test_changing_what_a_client_gave_back_is_free(code: str):
    writes = _check(code)
    assert not writes.needs_approval(), _named(writes)


@pytest.mark.parametrize(("code", "named"), RECORDS_CHANGED_THERE, ids=lambda text: text.split("\n")[-1][:60])
def test_changing_a_record_that_the_server_keeps_is_listed(code: str, named: str):
    assert _named(_check(code)) == named


@pytest.mark.parametrize(("code", "named"), PICKED_METHODS, ids=lambda text: text.split("\n")[-1][:60])
def test_a_method_picked_as_the_code_runs_asks(code: str, named: str):
    assert _named(_check(code)) == named


@pytest.mark.parametrize("code", PICKED_READS, ids=lambda text: text.split("\n")[-1][:60])
def test_a_picked_method_that_reads_or_acts_here_is_free(code: str):
    assert not _check(code).needs_approval()


@pytest.mark.parametrize(("code", "line"), OUTSIDE_A_DOUBLE)
def test_a_request_that_no_double_stands_in_for_is_listed(code: str, line: int):
    assert [send.line for send in _check(code).sends] == [line]


@pytest.mark.parametrize("code", INSIDE_A_DOUBLE)
def test_a_request_that_a_double_stands_in_for_is_free(code: str):
    assert not _check(code).needs_approval()


@pytest.mark.parametrize(("code", "reads"), LIBRARY_READS, ids=lambda one: one.split("\n")[-1][:60] if isinstance(one, str) else "")
def test_the_pads_guard_is_told_the_library_calls_that_only_read(code: str, reads: list[tuple[int, int, str]]):
    found = [(read.line, read.end_line, read.library) for read in _check(code).reads]
    # A library's name goes as far as the check follows it: the pad's guard asks for its package.
    assert [(line, end, library.startswith(name)) for (line, end, library), (_, _, name) in zip(found, reads, strict=True)] == [
        (line, end, True) for line, end, _ in reads]


# ── What the project gives a step ───────────────────────────────────────────

def _in_a_project(root: Path, files: dict[str, str], code: str) -> CellWrites:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return _check(code, project_root=root)


def test_the_pads_guard_is_told_a_read_through_the_projects_client(tmp_path):
    files = {"crm.py": "import acme, os\nclient = acme.Client(os.environ['DS_ACME__TOKEN'])\n"}
    for code, read in {
        "from crm import client\nprint(client.get_deal(1))": True, "from crm import client\nclient.frobnicate(1)": False,
        'import subprocess\nsubprocess.run(["python", "-c", "from crm import client; print(client.get_deal(1))"])': True,
    }.items():
        assert [(r.line, r.library) for r in _in_a_project(tmp_path, files, code).reads] == ([(2, "acme.Client")] if read else [])


@pytest.mark.parametrize(("body", "made", "called", "named"), PROJECT_HELPERS, ids=[called.split("(")[0] for _, _, called, _ in PROJECT_HELPERS])
def test_a_projects_function_is_read_with_the_client_it_is_handed(tmp_path, body: str, made: str, called: str, named: str):
    uses = f"import os\nfrom tools import {called.split('(')[0]}\n"
    writes = _in_a_project(tmp_path, {"tools.py": body}, f"{uses}{made}\n{called}")
    assert _named(writes) == named and "__" not in str(writes)
    here = made.replace('os.environ["DATABASE_URL"]', '"postgresql://localhost/app"').replace("cache.example.com", "localhost")
    here = here.replace('MongoClient(os.environ["M"])', "MongoClient()").replace('resource("dynamodb")', 'resource("dynamodb", endpoint_url="http://localhost:8000")')
    assert here != made and not _check(f"{uses}{here}\n{called}", project_root=tmp_path).needs_approval()


@pytest.mark.parametrize(("files", "code", "named"), PROJECT_STEPS, ids=[code.split("\n")[-1][:70] for _, code, _ in PROJECT_STEPS])
def test_a_step_that_uses_the_project_is_judged_by_its_own_lines(tmp_path, files: dict[str, str], code: str, named: str):
    writes = _in_a_project(tmp_path, files, code)
    assert _named(writes) == named and "__" not in "".join(send.target + send.library for send in writes.sends)


def test_a_step_that_adds_a_row_names_it_whichever_step_commits():
    models = "from sqlalchemy import create_engine\nfrom sqlalchemy.orm import Session\nfrom app.models import User\nimport os\n"
    made = models + "s = Session(create_engine(os.environ['DATABASE_URL']))"
    assert _named(_check("s.add(User(name='a'))", made)) == "add"
    scope = (models + "from contextlib import contextmanager\nengine = create_engine(os.environ['DATABASE_URL'])\n@contextmanager\n"
             "def session_scope():\n    s = Session(engine)\n    yield s\n    s.commit()\n")
    assert _named(_check("with session_scope() as s:\n    s.add(User(name='a'))", scope)) == "add"
    assert not _check("with session_scope() as s:\n    print(s.get(User, 1))", scope).needs_approval()


def test_a_client_a_project_module_holds_is_judged_by_its_calls(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "cache.py").write_text("import os\nimport redis\n\nclient = redis.Redis(host=os.environ['CACHE_HOST'])\n")
    assert _named(_check("from app.cache import client\nclient.setex('k', 60, 'v')", project_root=tmp_path)) == "setex"
    assert not _check("from app.cache import client\nprint(client.get('k'))", project_root=tmp_path).needs_approval()


def test_a_frame_read_from_a_server_here_is_still_written_to_one_elsewhere():
    step = ("import pandas as pd, os\nfrom sqlalchemy import create_engine\ne = create_engine(os.environ['DATABASE_URL'])\n"
            "df = pd.read_sql('select 1', 'postgresql://localhost/a')\n")
    assert _named(_check(step + "df.to_sql('t', e)")) == "sql"
    for here in ("'sqlite:///a.db'", "create_engine('postgresql://localhost/b')", "con=create_engine('postgresql://localhost/b')"):
        assert not _check(step + f"df.to_sql('t', {here})").needs_approval(), here


def test_a_file_psql_runs_is_read_past_the_settings_psql_keeps(tmp_path):
    (tmp_path / "q.sql").write_text("\\set ON_ERROR_STOP on\n\\timing\nselect 1;\n")
    (tmp_path / "w.sql").write_text("\\set ON_ERROR_STOP on\ndrop table t;\n")
    step = "import subprocess\nsubprocess.run(['psql', '-h', 'db.example.com', '-f', '{}'])"
    assert not _check(step.format("q.sql"), project_root=tmp_path).needs_approval()
    assert _check(step.format("w.sql"), project_root=tmp_path).needs_approval()


def test_alembic_run_from_python_on_a_database_here_is_free():
    step = ("from alembic import command\nfrom alembic.config import Config\ncfg = Config()\n"
            "cfg.set_main_option('sqlalchemy.url', {url!r})\ncommand.upgrade(cfg, 'head')")
    assert not _check(step.format(url="sqlite:///app.db")).needs_approval()
    assert not _check(step.format(url="postgresql://localhost/app")).needs_approval()
    assert _named(_check(step.format(url="postgresql://db.example.com/app"))) == "alembic"


def test_dbt_run_from_python_is_free_where_its_profile_names_a_database_here(tmp_path):
    dbt = "from dbt.cli.main import dbtRunner\ndbtRunner().invoke(['run'])"
    profile = "app:\n  target: dev\n  outputs:\n    dev:\n      type: {}\n"
    (tmp_path / "profiles.yml").write_text(profile.format("duckdb\n      path: app.duckdb"))
    assert not _check(dbt, project_root=tmp_path).needs_approval()
    (tmp_path / "profiles.yml").write_text(profile.format("postgres\n      host: db.example.com"))
    assert _named(_check(dbt, project_root=tmp_path)) == "dbt"


def test_alembic_run_from_python_is_named_with_the_settings_it_reads():
    step = "from alembic import command\nfrom alembic.config import Config\ncommand.{}(Config('ops/prod.ini'){})"
    (send,) = _check(step.format("upgrade", ", 'head'")).sends
    assert send.target == "alembic upgrade head -c ops/prod.ini"
    assert not _check(step.format("history", "")).needs_approval()


def test_a_step_the_pads_guard_would_refuse_is_named_with_its_library_and_method():
    (post, stop) = _check("import requests, boto3\nrequests.post('https://slack.com/api/chat.postMessage', json={'text': 'Restarting'})\n"
                          "ec2 = boto3.client('ec2')\nec2.stop_instances(InstanceIds=['i-0abc'])").sends
    assert (post.library, post.target) == ("requests.post", "https://slack.com/api/chat.postMessage")
    assert (stop.library, stop.action, stop.line) == ("boto3.client", "stop_instances", 4)


# ── The clients the pad's guard leaves to the check ─────────────────────────

@pytest.mark.parametrize("client", sorted(CLIENT_READS))
def test_every_client_the_guard_lets_through_has_a_rule(client: str):
    """The guard lets such a client's connection through, so a method the check has no rule for must ask."""
    made = f"import {client}\nc = {client}.Client(host='db.example.com')\n"
    assert _named(_check(f"{made}c.frobnicate('x')")) == "frobnicate"
    assert _check(f"{made}rows = c.frobnicate('x')\nprint(rows)").needs_approval()
    assert not _check(f"{made}c.close()").needs_approval()
    assert not _check(f"import {client}\nc = {client}.Client(host='localhost')\nc.frobnicate('x')").needs_approval()


def test_the_methods_that_take_a_statement_are_of_clients_in_the_table():
    assert set(CLIENT_STATEMENTS) <= set(CLIENT_READS)


# ── What the card shows of what a step makes ────────────────────────────────

def _parts(code: str) -> dict[str, SentPart]:
    (send,) = _check(code).sends
    return {part.name: part for part in send.parts}


def test_a_text_the_code_puts_together_shows_the_code_and_names_what_only_the_run_knows():
    body = _parts('import requests\ntotal = sum(rows)\nbody = f"Total: {total}"\n'
                  'requests.post("https://api.example.com/a", json={"channel": "C1", "text": body})')["json"]
    assert body.text == "total = sum(rows)\n{'channel': 'C1', 'text': f'Total: {total}'}"
    assert (body.shown, body.run_time) == (False, ("total",))


def test_a_text_built_line_by_line_shows_each_line_that_builds_it():
    body = _parts('import requests\nlines = ["Weekly report"]\nfor r in rows:\n    lines.append(f"{r.name}: {r.n}")\n'
                  'body = "\\n".join(lines)\nbody += footer\nrequests.post("https://api.example.com/a", data=body)')["data"]
    assert body.text.split("\n") == [
        "lines = ['Weekly report']", "for r in rows:", "lines.append(f'{r.name}: {r.n}')", "body = '\\n'.join(lines)", "body += footer"]
    assert body.run_time == ("r.name", "r.n", "footer")


def test_a_body_a_helper_is_handed_shows_where_it_came_from():
    body = _parts('import requests\ndef post(text):\n    requests.post("https://api.example.com/a", json={"text": text})\n'
                  'post(open("notes.md").read())')["json"]
    assert body.text == "text = open('notes.md').read()\n{'text': text}" and not body.shown


def test_a_text_written_out_is_shown_whole_through_the_names_that_hold_it():
    body = _parts('import requests\nname = "Ann"\nbody = f"Hi {name}"\nrequests.post("https://api.example.com/a", json={"text": body})')["json"]
    assert (body.text, body.shown, body.run_time) == ("{'text': 'Hi Ann'}", True, ())


def test_a_long_text_hides_no_other_field():
    parts = _parts(f'import requests\nrequests.post("https://api.example.com/a", json={{"text": "{"x" * 3000}", "channel": "C1"}})')
    assert parts["json: channel"].text == "C1" and len(parts["json: text"].text) == 3000


def test_a_mail_shows_whom_it_goes_to_and_its_text():
    code = ('import smtplib\nfrom email.message import EmailMessage\nbody = """Hello\nthere"""\nmsg = EmailMessage()\nmsg["To"] = "bob@example.com"\n'
            'msg["Subject"] = f"Report {day}"\nmsg.set_content(body)\nwith smtplib.SMTP_SSL("smtp.example.com") as s:\n    s.send_message(msg)')
    parts = _parts(code)
    assert {name: part.text for name, part in parts.items()} == {
        "To": "bob@example.com", "Subject": "f'Report {day}'", "text": "Hello\nthere"}
    assert parts["Subject"].run_time == ("day",)


def test_a_place_the_run_fills_in_is_named_by_its_code():
    (send,) = _check('import pandas as pd\ndf.to_parquet(f"s3://reports/{day}.parquet")').sends
    assert send.target == "s3://reports/{day}.parquet"


@pytest.mark.parametrize("code", [code for code, _ in SENDS])
def test_no_part_is_only_a_placeholder(code: str):
    for send in _check(code).sends:
        assert "{...}" not in [send.target, *(part.text for part in send.parts)]


# ── Steps that failed before ────────────────────────────────────────────────

FAILED_STEPS = [
    "from sqlalchemy import create_engine\ne = create_engine(url)\ndef rows():\n    with e.connect() as c:\n        return c.execute('select 1').all()\nrows()",
    "import asyncio\nfrom aiohttp import ClientSession\nasync def main():\n    async with ClientSession() as s:\n        async with s.get(url) as r:\n"
    "            print(await r.text())\nasyncio.run(main())",
]


@pytest.mark.parametrize("scope", ["all", "outside"])
@pytest.mark.parametrize("code", FAILED_STEPS, ids=["with", "async-with"])
def test_a_step_after_two_that_failed_is_still_read(code: str, scope: str):
    """A step tried twice defines its function again, around a `with` whose class the pad may have made."""
    failed = EarlierCell(code=code, errored=True, stopped_at=len(code.split("\n")))
    given = {"earlier": [failed, failed], "snapshots": (), "scope": scope}
    assert not find_cell_writes(code="print(1)", **given).needs_approval()
    assert find_cell_writes(code="import os, psycopg2\npsycopg2.connect(os.environ['DB']).cursor().execute('DELETE FROM t')", **given).sql


# ── The ordinary scope ──────────────────────────────────────────────────────

@pytest.mark.parametrize(("statement", "held"), [
    ("SELECT NET.HOST('https://a.example.com/b')", False), ("SELECT * FROM pgmq.metrics('q')", False),
    ("SELECT net.http_post('https://a.example.com/b')", False), ("SELECT pg_notify('jobs', 'x')", False),
    ("UNLOAD ('select 1') TO 's3://b/k'", False), ("NOTIFY jobs, 'x'", False), ("DELETE FROM t", True),
])
def test_the_rules_of_the_outside_scope_apply_there_alone(statement: str, held: bool):
    step = f'import os, psycopg2\ncur = psycopg2.connect(os.environ["DB"]).cursor()\ncur.execute("""{statement}""")'
    assert find_cell_writes(code=step, earlier=(), snapshots=()).needs_approval() is held


def test_the_outside_scope_alone_reads_two_names_set_at_once_as_two():
    step = "import boto3, os, redis\nr, sqs = redis.Redis(host=os.environ['HOST']), boto3.client('sqs')\n"
    assert _named(_check(step + "sqs.send_message(QueueUrl=u, MessageBody='a')")) == "send_message"
    assert not _check(step + "print(sqs.list_queues())").needs_approval()
    assert _check(step + "r.delete('k')").calls
    assert not find_cell_writes(code=step + "r.delete('k')", earlier=(), snapshots=()).needs_approval()


# ── Time ────────────────────────────────────────────────────────────────────

_LONG = 100_000


@pytest.mark.parametrize("text", [
    "SELECT " + "a" * _LONG, "SELECT " + "(" * _LONG, "a." * (_LONG // 2), "COPY " + "TO " * (_LONG // 3), "'" * _LONG, "--" * (_LONG // 2),
    "/*" * (_LONG // 2), "\\set " * (_LONG // 5), "ATTACH " * (_LONG // 7), "CALL " * (_LONG // 5), "with a as (" * (_LONG // 11),
    "`" * _LONG, "list_" * (_LONG // 5), " \n" * (_LONG // 2), "$$" * (_LONG // 2),
], ids=lambda text: repr(text[:12]))
def test_a_long_text_is_read_in_a_time_that_grows_with_its_length(text: str):
    names = [*CLIENT_READS.values(), *CLIENT_STATEMENTS.values(), CLIENT_PARTS]
    names += [getattr(outside_sends, name) for name in (
        "_READS_A_TABLE", "_AWS_HELPERS", "_AWS_COMPUTES", "_GIVES_MANY", "_CHANGES_A_RECORD", "_SHAPES", "_DATA_HAS", "_MAKES_A_MAIL",
        "_WRITES_A_PLACE", "_CHANGES_A_PLACE", "_MONGO_COMMANDS_THAT_READ", "_ANSWERS_ALL", "_DOUBLES",
        "_WRAPS_A_FUNCTION")]
    names += [p for name in ("_LIBRARY_READS", "_LIBRARY_WRITES", "_TABLE_CHANGES", "_COMMANDS_THAT_READ") for p in getattr(outside_sends, name).values()]
    searched = [getattr(outside_sends, name) for name in ("_ATTACHES", "_CYPHER_QUOTED", "_CYPHER_WRITES", "_SQL_FILE_WRITTEN")]
    began = time.monotonic()
    for prose in (False, True):
        changing_statements(text, prose=prose)
    only_reads(text)
    for pattern in names:
        pattern.fullmatch(text)
    for pattern in searched:
        for _ in pattern.finditer(text):
            pass
    assert time.monotonic() - began < 5


def test_a_body_put_together_from_many_lists_is_read_in_a_time_that_grows_with_its_length():
    """Each list is added to thirty times with the next one, so a walk that followed each use again would never end."""
    lists = [f"l{i} = []" for i in range(8)] + [f"l{i}.append(l{i + 1})" for i in range(7) for _ in range(30)] + ["l7.append(total)"]
    began = time.monotonic()
    body = _parts("import requests\n" + "\n".join(lists) + '\nrequests.post("https://api.example.com/a", json=l0)')["json"]
    assert not body.shown and body.run_time
    assert time.monotonic() - began < 5


def test_a_long_conversation_is_read_in_a_time_that_grows_with_its_length():
    lines = [line for i in range(300) for line in (
        f"r{i} = requests.get('https://api.example.com/{i}')", f"def f{i}(a, b):\n    return a.get(b)", f"v{i} = f{i}(r{i}, 'k')",
        f"cur.execute('select {i} from t where a = %s', (v{i},))", f"o{i} = s3.get_object(Bucket='b', Key=str(v{i}))", f"obj.attr{i} = v{i}")]
    code = "import requests, psycopg2, boto3\ncur = psycopg2.connect(host).cursor()\ns3 = boto3.client('s3')\n" + "\n".join(lines)
    began = time.monotonic()
    writes = _check(code)
    assert not writes.needs_approval()
    assert time.monotonic() - began < 8


def test_a_long_module_of_the_project_is_read_in_a_time_that_grows_with_its_uses(tmp_path):
    kit = "class Kit:\n" + "".join(f"    def m{i}(self, x):\n        return x + {i} + len(str(x))\n" for i in range(1500)) + "kit = Kit()\n"
    used = "from kit import kit\n" + "".join(f"a{i} = kit.m{i}(1)\n" for i in range(300))
    began = time.monotonic()
    assert not _in_a_project(tmp_path, {"kit.py": kit}, used).needs_approval()
    assert time.monotonic() - began < 15


def test_a_name_given_its_own_value_again_is_read_in_a_time_that_grows_with_its_uses():
    taken = "".join(f"r = r.get('{i}')\n" for i in range(200))
    began = time.monotonic()
    assert not _check(RECORDS + "r = repo.raw_data\n" + taken + "print(r.strip())").needs_approval()
    assert time.monotonic() - began < 8
