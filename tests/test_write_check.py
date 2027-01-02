"""What `find_cell_writes` holds, and what it lets through.

A missed write runs with no approval. A false hold costs an unattended answer
the full card timeout and then the answer itself. So each rule here has cells
it must hold and cells, often the same call shape, it must not.
"""

from __future__ import annotations

import ast
import errno
import gc
import logging
import os
import re
import shutil
import time
import warnings
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import yaml
from pydantic import BaseModel, ConfigDict

from anton.core.backends.base import Cell, CompactedCell
from anton.core.utils import scratchpad
from anton.core.utils.scratchpad import _card_prompt, _code_span, _fence, _refusal
from anton.core.utils.write_check import (
    CallWrite,
    CellWrites,
    EarlierCell,
    FileChange,
    HttpWrite,
    HttpWriteRule,
    ProjectSnapshot,
    find_cell_writes,
    glob_match,
    parse_http_write_rules,
    snapshot_project_files,
    write_statements,
)

PG = (
    "import os, psycopg2\n"
    "conn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])\n"
    "cur = conn.cursor()\n"
)
# A proposed fix as an f-string, as a cell builds one per supplier.
UPD = "f\"UPDATE suppliers SET lead_time_days = {d} WHERE supplier_id = '{s}'\""


@pytest.fixture
def snap(tmp_path: Path, monkeypatch):
    for rel in ("report.pdf", "stock.csv", "summary.md", "output/old.png",
                ".anton/artifacts/dash/index.html", ".anton/memory/notes.md",
                ".git/index", "docs/a.pdf"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    return snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)


def _earlier(
    codes: Iterable[str], *, errored: Sequence[bool] = (), stopped_at: Sequence[int | None] = (),
) -> list[EarlierCell]:
    """The earlier cells `codes` give, oldest first: each that `errored`
    marks stopped on an error, at the line `stopped_at` gives beside it.
    A list left empty says each cell ran to its end."""
    codes = list(codes)
    errored = list(errored) or [False] * len(codes)
    stopped_at = list(stopped_at) or [None] * len(codes)
    return [EarlierCell(code=code, errored=failed, stopped_at=line)
            for code, failed, line in zip(codes, errored, stopped_at, strict=True)]


@contextmanager
def _cpu_time_under(seconds: float) -> Iterator[None]:
    """Fail when the block costs this thread more CPU time than `seconds`.

    CPU, not wall time: a stalled runner delays the block without adding work.
    It doesn't count other threads, child processes or sleeping, so the block
    must do its work here. The garbage collector is off meanwhile: a full pass
    costs with the whole test session's heap, not with what the block does."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        started = time.thread_time()
        yield
        spent = time.thread_time() - started
    finally:
        if was_enabled:
            gc.enable()
    assert spent < seconds


def _held(code: str, snap, *, earlier=()) -> bool:
    return find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()


def _parses(code: str) -> bool:
    """Whether this Python's parser reads `code`; 3.11 and 3.12.0 give up on very long expressions."""
    try:
        ast.parse(code)
    except RecursionError:
        return False
    return True


def _statements(code: str, snap, *, earlier=()) -> list[str]:
    return [w.statement for w in find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).sql]


def _card(code: str, snap, *, earlier=()) -> str:
    return _card_prompt(find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)))


def _fenced(card: str) -> list[str]:
    """The text of each code fence on a card, in order."""
    blocks: list[str] = []
    fence: str | None = None
    body: list[str] = []
    for line in card.splitlines():
        if fence is None and re.fullmatch(r"`{3,}|~{3,}", line):
            fence, body = line, []
        elif line == fence:
            blocks.append("\n".join(body))
            fence = None
        elif fence is not None:
            body.append(line)
    return blocks


# ── SQL statements ────────────────────────────────────────────────────────

@pytest.mark.parametrize("sql", [
    "UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'",
    "update suppliers set a = 1",
    "  /* fix */ UPDATE s AS x SET a = 1",
    "UPDATE ONLY s SET a = 1",
    "DELETE FROM suppliers WHERE id = 5",
    "DELETE suppliers WHERE id = 5",
    "INSERT INTO t VALUES (1)",
    "INSERT IGNORE INTO t VALUES (1)",
    "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a = s.a",
    "REPLACE INTO t VALUES (1)",
    "CREATE TABLE copy_of AS SELECT * FROM suppliers",
    "CREATE OR REPLACE VIEW v AS SELECT 1",
    "CREATE UNIQUE INDEX i ON t (a)",
    "ALTER TABLE t ADD COLUMN c int",
    "DROP TABLE IF EXISTS t",
    "TRUNCATE TABLE suppliers",
    "TRUNCATE suppliers RESTART IDENTITY",
    "GRANT SELECT ON t TO bob",
    "REVOKE SELECT ON t FROM bob",
    "WITH moved AS (DELETE FROM a RETURNING *) INSERT INTO b SELECT * FROM moved",
    "WITH s AS (SELECT 1) UPDATE t SET a = 1",
    "SELECT a INTO new_table FROM t",
    "COPY t FROM STDIN",
    "SELECT 1; DELETE FROM t",
    "BEGIN; UPDATE t SET a = 1; COMMIT;",
    "UPDATE {} SET {} = %s",
    # TRUNCATE on qualified, quoted, listed and IF EXISTS names.
    "TRUNCATE TABLE public.suppliers",
    "TRUNCATE public.suppliers",
    "TRUNCATE TABLE analytics.public.suppliers",
    'TRUNCATE TABLE "Suppliers"',
    "TRUNCATE TABLE `p.d.suppliers`",
    "TRUNCATE TABLE [dbo].[suppliers]",
    "TRUNCATE TABLE a, b",
    "TRUNCATE TABLE IF EXISTS suppliers",
    "TRUNCATE TABLE public.suppliers RESTART IDENTITY CASCADE",
    "TRUNCATE TABLE _x_._x_",
    # Dialect forms of the verbs above.
    "CREATE OR ALTER VIEW v AS SELECT 1",
    "CREATE OR ALTER PROCEDURE p AS SELECT 1",
    "CREATE OR REPLACE FORCE VIEW v AS SELECT 1 FROM dual",
    "CREATE BITMAP INDEX i ON t (a)",
    "CREATE DYNAMIC TABLE d TARGET_LAG = '1 hour' WAREHOUSE = w AS SELECT 1",
    "CREATE OR REPLACE DYNAMIC TABLE d AS SELECT 1",
    "CREATE ICEBERG TABLE t (a int)",
    "CREATE FOREIGN TABLE f (a int) SERVER s",
    "CREATE STAGE s",
    "DROP DYNAMIC TABLE d",
    "DROP EXTERNAL TABLE e",
    "ALTER EXTERNAL TABLE e REFRESH",
    "WITH s AS (SELECT * FROM t) SELECT * INTO backup FROM s",
    "# fix lead times\nUPDATE t SET a = 1",
    "DELETE suppliers",
    "DELETE FROM suppliers",
    "delete from suppliers",
    "DELETE TOP (10) suppliers",
    "DELETE TOP (10) FROM suppliers",
    "DELETE a, b FROM a JOIN b ON a.id = b.id",
    "DELETE LOW_PRIORITY QUICK FROM suppliers",
    "INSERT t VALUES (1)",
    "INSERT OVERWRITE TABLE t SELECT * FROM s",
    "INSERT ALL INTO t1 VALUES (1) INTO t2 VALUES (2) SELECT * FROM dual",
    "MERGE t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
    "GRANT analyst TO bob",
    "GRANT CREATE SESSION TO bob",
    "GRANT SELECT, INSERT ON db.* TO 'bob'@'%'",
    "UPDATE t SET arr[1] = 2",
    "UPDATE t JOIN s ON t.id = s.id SET t.a = s.a",
    # Writes outside the verbs above.
    "EXPLAIN ANALYZE UPDATE t SET a = 1",
    "EXPLAIN (ANALYZE, BUFFERS) DELETE FROM t",
    "LOAD DATA INFILE '/tmp/x.csv' INTO TABLE t",
    "LOAD DATA LOCAL INFILE 'x.csv' INTO TABLE t",
    "RENAME TABLE a TO b",
    "REPLACE t VALUES (1)",
    "REPLACE LOW_PRIORITY INTO t VALUES (1)",
    "UPSERT INTO t VALUES (1)",
    "DO $$ BEGIN UPDATE t SET a = 1; END $$",
    "COMMENT ON TABLE t IS 'supplier master'",
    "REFRESH MATERIALIZED VIEW mv",
    "CALL postgres_execute('pg', 'UPDATE suppliers SET a = 1')",
    "EXEC sp_executesql N'DELETE FROM t WHERE id = 1'",
    "EXECUTE IMMEDIATE 'TRUNCATE TABLE t'",
    # T-SQL runs a write on its own line with no `;` before it.
    "SELECT * FROM t\nDELETE FROM t WHERE id = 1",
    "SET NOCOUNT ON\nDELETE FROM t WHERE id = 1",
    "/* c */ # note\nUPDATE t SET a = 1",
    # SQL's own shape in sentence case, from a template, or with its rows apart.
    "Drop table suppliers",
    "Delete from orders where qty = 0",
    "Grant select on orders to analysts",
    "Create table t (a int)",
    "INSERT INTO t (a, b) VALUES",
    "DROP TABLE $t",
    "CREATE INDEX ON t (a)",
    "CREATE USER 'bob'@'%' IDENTIFIED BY 'pw'",
    "COPY INTO @s FROM t",
    "SELECT * INTO OUTFILE '/tmp/x' FROM t",
    "SELECT id INTO",
    "DELETE FROM t WHERE x = 1.",
    "MERGE INTO t USING s \ue0000\ue001",
    # Stored procedures and side effects: a procedure can change anything.
    "CALL refresh_totals()",
    "CALL refresh_totals",
    "call refresh_totals(1, 2)",
    "EXEC dbo.usp_rebuild_index",
    "EXEC usp_update_prices @region = 'EMEA'",
    "EXECUTE my_plan(1, 2)",
    "EXEC @status = dbo.usp_run",
    "EXEC (@sql)",
    # SELECT of a side-effecting function.
    "SELECT setval('orders_id_seq', 1000)",
    "select nextval('orders_id_seq')",
    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle'",
    "SELECT pg_cancel_backend(123)",
    "SELECT pg_reload_conf()",
    "SELECT lo_unlink(12345)",
    "SELECT lo_import('/etc/passwd')",
    "SELECT dblink_exec('conn', 'DELETE FROM t')",
    "SELECT pg_advisory_lock(1)",
    "SELECT set_config('statement_timeout', '0', false)",
    "SELECT GET_LOCK('lock1', 10)",
    "SELECT my_seq.NEXTVAL FROM dual",
    "WITH s AS (SELECT setval('q', 1)) SELECT * FROM s",
    "SELECT count(*) FROM (SELECT pg_cancel_backend(1)) x",
    "SELECT * FROM t INTO OUTFILE '/tmp/dump.csv'",
    "SELECT * INTO DUMPFILE '/tmp/one.bin' FROM t",
    "COPY t TO '/tmp/out.csv'",
    "COPY (SELECT * FROM t) TO PROGRAM 'gzip > /tmp/t.gz'",
])
def test_write_statements(sql):
    assert write_statements(sql)


def test_each_write_in_one_string_is_its_own_statement():
    assert write_statements("UPDATE suppliers SET a = 1 WHERE id = 5; DROP TABLE suppliers_audit") == (
        "UPDATE suppliers SET a = 1 WHERE id = 5", "DROP TABLE suppliers_audit",
    )
    assert write_statements("BEGIN; UPDATE t SET a = 1 WHERE id = 'S005'; DELETE FROM orders; COMMIT;") == (
        "UPDATE t SET a = 1 WHERE id = 'S005'", "DELETE FROM orders",
    )


@pytest.mark.parametrize("text", [
    "SELECT * FROM suppliers",
    "select max(lead_time) from s -- UPDATE in a comment",
    "SELECT 'DELETE FROM x' AS s",
    "SELECT * FROM t FOR UPDATE",
    "WITH s AS (SELECT 1) SELECT * FROM s FOR UPDATE",
    "WITH update_x AS (SELECT 1) SELECT * FROM update_x",
    "CREATE TEMP TABLE scratch AS SELECT 1",
    "CREATE TEMPORARY TABLE scratch AS SELECT 1",
    "CREATE LOCAL TEMP TABLE scratch AS SELECT 1",
    "COPY (SELECT * FROM t) TO STDOUT",
    "ALTER SESSION SET TIMEZONE = 'UTC'",
    "SHOW TABLES",
    "Update: lead times refreshed",
    "Delete the duplicate rows first.",
    "Create a table of totals per site",
    "Drop rows with missing quantity",
    "Insert chart below",
    "Truncate the text to 100 characters",
    "Update reorder points and set safety stock to 14 days for S005.",
    "S005 is 9 days late; update its lead time and set a new reorder point.",
    "Grant planners access to the dashboard.",
    "Revoke access from former staff",
    "Insert into the next review the values from Table 2.",
    "Delete from plan: orders where qty = 0",
    "Truncate labels.",
    "Replace the old chart with the new one",
    "Load data from the CSV",
    "Rename table columns to snake case",
    "Comment on the results",
    "Do this first",
    "With the new data, update the chart",
    "Copy the file from the share",
    "EXPLAIN UPDATE t SET a = 1",
    "SELECT a INTO @total FROM t",
    "SELECT * INTO #scratch FROM t",
    "DROP TEMPORARY TABLE scratch",
    "Truncate labels",
    "Delete everything",
    "Delete from backlog",
    "INSERT INTO #scratch VALUES (1)",
    "CALL postgres_execute('pg', 'SELECT 1')",
    # A report's sentences, labels and titles with a write verb first.
    "Merge the two supplier lists using the supplier ID.",
    "Merge duplicate SKUs using the master list",
    "Delete orders where the quantity is zero.",
    "Delete duplicates where SKU and date match.",
    "Copy data from the March export before the review.",
    "Create user accounts for the two new planners.",
    "Create view of late orders by region for the ops team.",
    "Create table of contents",
    "Create table summaries for each sheet in the workbook.",
    "Create role-based dashboards for each site.",
    "Grant access to Finance",
    "Revoke access from contractors",
    "Select suppliers into the watchlist for Q3.",
    "Insert the values into the Q3 template.",
    "Drop index funds below 2% weight",
    "Insert the table of lead times below the summary.",
    "Replace the table with a bar chart.",
    "Replace the default reorder point with 14 days of cover.",
    "Create stage gates for new suppliers.",
    "Replace missing values",
    "Replace nulls with zeros",
    "Select the folder to save into",
    # Lines of a paragraph, Markdown, an email and a page's JavaScript.
    "Supplier S005 is 9 days late on average.\nDelete orders where the quantity is zero.\nReview the plan on Friday.",
    "## Next steps\n\nDelete orders where the quantity is zero.\n\nReview S005.",
    "Hi Dana,\nDelete rows where qty is 0 before Friday.\nThanks",
    "<script>\nfunction reset() {\n  delete params.page;\n}\n</script>",
    # A plain read of ordinary functions stays free.
    "SELECT count(*), now(), sum(qty) FROM orders",
    "SELECT max(lead_time), avg(price) FROM suppliers",
    "SELECT nextval FROM settings",
    "COPY (SELECT * FROM t) TO STDOUT",
    # A capitalized verb, or a lowercase one not before `name(`, reads as prose.
    "Call the supplier about the late order",
    "Call refresh when the data lands",
    "execute the migration plan next week",
    "exec summary of the quarter",
    "Execute order 66",
    "CALL VOLUME BY HOUR",
    "EXEC summary attached",
    "Copy the chart to the deck",
    # A question mark, a heading's colon or a template's braces aren't a
    # driver's placeholder or ODBC's escape in prose, and "Begin" starts a sentence.
    "EXEC summary ?",
    "CALL ME: 555-0100",
    "{call me}",
    "Begin the review on Monday",
    "BEGIN HERE",
    "begin with the totals",
])
def test_reads_and_prose(text):
    assert write_statements(text) == ()


@pytest.mark.parametrize("show", ["print", "print_to_user"])
def test_showing_a_statement_is_not_a_write(show, snap):
    assert not _held(f"ddl = 'DROP TABLE users;'\n{show}(ddl)", snap)
    assert _held(f"ddl = 'DROP TABLE users;'\n{show}(ddl)\ncur.execute(ddl)", snap, earlier=(PG,))


PYODBC = "import os, pyodbc\nconn = pyodbc.connect(os.environ['DSN'])\ncur = conn.cursor()\n"


@pytest.mark.parametrize("sql", [
    "EXEC p ?",
    "EXEC dbo.purge ?, ?",
    "exec purge ?",
    "EXEC p :1",
    "EXECUTE purge :days",
    "CALL purge ?",
    "{CALL p}",
    "{call p(?)}",
    "{CALL dbo.purge (?)}",
    "{? = CALL f(?)}",
    "BEGIN p; END;",
    "BEGIN pkg.proc(:1); END;",
    "begin purge_old(30); end;",
    "BEGIN DELETE FROM t WHERE id = 1; END;",
], ids=["exec-qmark", "exec-qmarks", "exec-lowercase-qmark", "exec-numbered", "execute-named", "call-qmark",
        "odbc-call", "odbc-call-group", "odbc-call-spaced-group", "odbc-function", "oracle-block",
        "oracle-package-block", "oracle-block-lowercase", "oracle-block-delete"])
def test_a_procedure_call_a_driver_sends_is_held(sql, snap):
    """pyodbc's `EXEC p ?`, Oracle's `:1`, ODBC's `{CALL p}` escape and an
    Oracle block `BEGIN p; END;` each run a procedure, which can change anything."""
    assert write_statements(sql, prose=False)
    assert _held(PYODBC + f"cur.execute({sql!r}, (1,))", snap)


@pytest.mark.parametrize("sql", [
    "BEGIN",
    "BEGIN;",
    "BEGIN TRANSACTION",
    "begin transaction;",
    "BEGIN TRAN",
    "BEGIN WORK",
    "BEGIN IMMEDIATE TRANSACTION",
    "BEGIN ISOLATION LEVEL SERIALIZABLE",
    "BEGIN READ ONLY",
    "BEGIN NULL; END;",
    "BEGIN; SELECT * FROM t; COMMIT;",
], ids=["begin", "begin-semicolon", "begin-transaction", "begin-transaction-lowercase", "begin-tran",
        "begin-work", "sqlite-immediate", "isolation-level", "read-only", "empty-block", "read-in-a-transaction"])
def test_a_transaction_start_is_no_write(sql, snap):
    assert write_statements(sql, prose=False) == ()
    assert not _held(PYODBC + f"cur.execute({sql!r})", snap)


def test_a_dash_comment_ends_at_a_carriage_return():
    """Postgres ends a `--` comment at a carriage return too, so what follows one runs."""
    assert write_statements("SELECT 1 -- note\r; DELETE FROM t") == ("DELETE FROM t",)


@pytest.mark.parametrize("text", [
    "SELECT 1\n# 1; DELETE FROM t",
    "# it's fine\nDELETE FROM t",
], ids=["hash-as-code", "hash-as-comment"])
def test_a_line_that_starts_with_hash_counts_as_code_and_as_a_comment(text):
    """Postgres reads `#` as XOR and MySQL as a comment: a write in either reading counts."""
    assert write_statements(text)


# ── SQL in cells ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("code", [
    PG + "cur.execute('UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = %s', ('S005',))",
    PG + 'cur.execute("""\n  UPDATE suppliers\n  SET lead_time_days = %s\n  WHERE supplier_id = %s\n""", (21, "S005"))',
    PG + "t = 'suppliers'\ncur.execute(f'DELETE FROM {t} WHERE id = 3')",
    PG + "tbl = 'suppliers'\ncur.execute('UPDATE ' + tbl + ' SET a = 1')",
    PG + "q = 'UPDATE suppliers SET a = 1'\ncur.execute(q)",
    PG + "from psycopg2 import sql\ncur.execute(sql.SQL('UPDATE {} SET {} = %s').format(sql.Identifier('s'), sql.Identifier('a')), (1,))",
    PG + "from sqlalchemy import text\nwith engine.begin() as c:\n    c.execute(text('DELETE FROM suppliers WHERE id = 1'))",
    PG + "def run(q):\n    cur.execute(q)\nrun('DROP TABLE suppliers')",
    PG + "import pandas as pd\ndf.to_sql('suppliers', engine, if_exists='replace')",
    PG + "stmts = ['UPDATE a SET x = 1', 'UPDATE b SET y = 2']\nfor s in stmts:\n    cur.execute(s)",
    "import os, duckdb\ncon = duckdb.connect()\ncon.execute(\"ATTACH 'postgres:...' AS pg\")\ncon.execute('UPDATE pg.suppliers SET a = 1')",
    "import duckdb\ncon = duckdb.connect('md:prod')\ncon.execute('DELETE FROM suppliers')",
    "from sqlalchemy import create_engine, text\ne = create_engine('duckdb:///md:prod')\nwith e.begin() as c:\n    c.execute(text('DELETE FROM suppliers'))",
    "import duckdb\ncon = duckdb.connect()\ncon.execute(\"(ATTACH 'postgres:dbname=prod' AS pg)\")\ncon.execute('UPDATE pg.suppliers SET a = 1')",
    PG + "s, t = 'public', 'suppliers'\ncur.execute(f'TRUNCATE TABLE {s}.{t}')",
    "from google.cloud import bigquery\nclient = bigquery.Client()\nclient.query('TRUNCATE TABLE `p.d.suppliers`').result()",
    PG + "sql = 'UPDATE suppliers '\nsql += 'SET lead_time_days = 21 '\nsql += \"WHERE supplier_id = 'S005'\"\ncur.execute(sql)",
    PG + "cur.execute(' '.join(['UPDATE suppliers', 'SET a = 1', 'WHERE id = 5']))",
    PG + "parts = ['UPDATE orders', \"SET status = 'cancelled'\"]\nparts.append(f'WHERE id = {order_id}')\ncur.execute(' '.join(parts))",
    PG + "override = None\nsql = override or 'DELETE FROM suppliers WHERE stale'\ncur.execute(sql)",
    PG + "class Q:\n    FIX = 'DELETE FROM t'\ncur.execute(Q.FIX)",
    PG + "cur.execute(b\"UPDATE orders SET status = 'x' WHERE id = 42\")",
    PG + "cur.execute(\"{} orders SET status = 'x' WHERE id = {}\".format('UPDATE', 42))",
    PG + "cur.execute('%s' % \"UPDATE orders SET status = 'x' WHERE id = 42\")",
    PG + "exec(\"cur.execute('UPDATE orders SET status = 1 WHERE id = 42')\")",
    PG + "q = 'UPDATE orders SET status = 1 WHERE id = 42'\neval('cur.execute(q)')",
    PG + "q = 'UPDATE orders SET status = 1 WHERE id = 42'\nexec('cur.execute(' + repr(q) + ')')",
    PG + "html = '<p>' + str(cur.execute('DELETE FROM t')) + '</p>'",
    PG + "stmts = [f\"UPDATE t SET a = {d} WHERE id = '{s}'\" for s, d in fixes]\nfor i, q in enumerate(stmts):\n    cur.execute(q)",
    PG + "m = {s: f\"UPDATE t SET a = {d} WHERE id = '{s}'\" for s, d in fixes}\nfor k, v in m.items():\n    cur.execute(v)",
    PG + "stmts = ['DELETE FROM a; DELETE FROM b']\n[cur.execute(y) for x in stmts for y in x.split(';')]",
    PG + "stmts = [f\"UPDATE t SET a = {d} WHERE id = '{s}'\" for s, d in fixes]\nlist(map(cur.execute, stmts))",
    PG + "import pandas as pd\ns = pd.Series([f\"UPDATE t SET a = {d}\" for d in days])\ns.apply(cur.execute)",
    PG + "import pandas as pd\ndf['sql'] = df.apply(lambda r: f\"UPDATE t SET a = {r.a}\", axis=1)\nfor q in df['sql']:\n    cur.execute(q)",
    PG + "def build(s, d):\n    return f\"UPDATE t SET a = {d} WHERE id = '{s}'\"\nprint(build('S5', 2))\ncur.execute(build('S6', 3))",
    PG + "class R:\n    def __init__(self):\n        self.sql = 'DELETE FROM t'\ncur.execute(R().sql)",
    PG + "a = {}\nb = a\nb['q'] = 'DELETE FROM t'\ncur.execute(a['q'])",
    PG + "sql = 'UPDATE t SET '\nfor k, v in changes.items():\n    sql += f'{k} = {v!r}, '\n"
         "sql = sql.rstrip(', ') + ' WHERE id = 5'\ncur.execute(sql)",
    PG + "q = 'DELETE FROM t'\ndef go():\n    cur.execute(q)\ngo()\nq = 'SELECT 1'",
], ids=["literal", "multi-line", "f-string", "concat", "named", "psycopg2-sql", "sqlalchemy-text",
        "pad-helper", "to_sql", "list-loop", "duckdb-attach", "motherduck", "motherduck-sqlalchemy",
        "attach-in-parens", "truncate-f-string-schema", "bigquery-backticks", "plus-equals",
        "join-literals", "join-appended-list", "or-default", "class-attribute", "bytes",
        "format-verb-argument", "percent-whole-statement", "exec-literal", "eval-name", "exec-repr",
        "write-inside-a-concatenation", "enumerate-loop", "items-loop", "nested-comprehension",
        "map-execute", "series-apply-execute", "apply-column-run", "same-cell-builder-run",
        "attribute-of-self", "entry-of-an-alias", "rebinding-built-on-itself", "helper-run-before-rebinding"])
def test_cells_that_write_a_database(code, snap):
    assert _held(code, snap)


class _EarlierRow(EarlierCell):
    """An earlier cell a fixture row gives as a mapping, for one that stopped
    on an error or at a line. `extra="forbid"` so a typo'd key fails the run."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class _UnreadCase(BaseModel):
    """One row of the unread-code fixture. `extra="forbid"` so a typo'd key
    (`kind:` for `kinds:`) fails the run instead of being ignored, and `card`
    is one of the three the test knows. Each `earlier` entry is a cell's
    code, for one that ran to its end, or an earlier cell with its outcome,
    and `earlier_cells` reads them as the earlier cells `find_cell_writes`
    takes."""

    model_config = ConfigDict(extra="forbid")

    name: str
    code: str
    card: Literal["unchecked", "read", "none"]
    earlier: list[str | _EarlierRow] = []
    files: dict[str, str] = {}
    # The pad runs the code the check hands it in place of the step's own
    # (`find_cell_writes`, `swaps`), as a local pad does.
    swaps: bool = False
    empty_project: bool = False
    kinds: list[str] = []
    not_kinds: list[str] = []

    def earlier_cells(self, project: Path) -> list[EarlierCell]:
        """The row's earlier cells, oldest first, with `<project>` the project folder."""
        return [
            EarlierCell(code=_in_project(cell, project)) if isinstance(cell, str)
            else cell.model_copy(update={"code": _in_project(cell.code, project)})
            for cell in self.earlier
        ]


def _in_project(code: str, project: Path) -> str:
    """`code` with `<project>` the project folder's absolute path."""
    return code.replace("<project>", str(project))


_UNREAD_CODE = yaml.safe_load(
    (Path(__file__).parent / "fixtures" / "write_check_unread_code.yaml").read_text())
_UNREAD_CODE_RULE = _UNREAD_CODE["rule"]
_UNREAD_CODE_CASES = [_UnreadCase.model_validate(case) for case in _UNREAD_CODE["cases"]]


@pytest.mark.parametrize("case", _UNREAD_CODE_CASES, ids=[c.name for c in _UNREAD_CODE_CASES])
def test_cells_that_run_code_the_check_cant_read(case: "_UnreadCase", tmp_path, monkeypatch):
    """Each cell runs code the check can or can't read; the card follows the
    rule the fixture names. A missed run would go out with no card, so an
    unread source holds the cell, while a literal keeps its read."""
    if not case.empty_project:
        (tmp_path / "stock.csv").write_text("x")
    for rel, text in case.files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(
        code=_in_project(case.code, tmp_path), earlier=case.earlier_cells(tmp_path), snapshots=(snap,),
        http_rules=parse_http_write_rules(_UNREAD_CODE_RULE), swaps=case.swaps)
    if case.card == "none":
        assert not writes.needs_approval()
    elif case.card == "unchecked":
        assert writes.unchecked
        assert "This step can't be checked before it runs." in _card_prompt(writes)
    else:
        assert writes.needs_approval() and not writes.unchecked
    for kind in case.kinds:
        assert kind in writes.kinds()
    for kind in case.not_kinds:
        assert kind not in writes.kinds()


def _unchecked_card(code: str, earlier: Sequence[str] = ()) -> str:
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(),
                              http_rules=parse_http_write_rules(_UNREAD_CODE_RULE))
    assert writes.unchecked
    return _card_prompt(writes)


def test_the_card_names_what_a_step_uses_and_the_earlier_line_that_made_it():
    card = _unchecked_card("print(orders.mean())", earlier=(
        "SCRIPT = open('job.txt').read()", "exec(SCRIPT)", "orders = load_orders()",
    ))
    assert ("It uses `orders`, which code an earlier step ran may have set. The check couldn't read that code:"
            "\n\n```\nexec(SCRIPT)\n```") in card


def test_the_card_quotes_the_line_that_runs_code_the_check_cant_read():
    card = _unchecked_card("import runpy\nrunpy.run_path('job.py')")
    assert "It runs code the check can't read:\n\n```\nrunpy.run_path('job.py')\n```" in card
    # Inside literal code a step hands exec(), the step's own line is quoted.
    card = _unchecked_card('exec("import runpy\\nrunpy.run_path(\'job.py\')")')
    assert "```\nexec(\"import runpy\\nrunpy.run_path('job.py')\")\n```" in card


def test_a_step_too_deep_to_parse_says_so():
    writes = find_cell_writes(code="-" * 200_000 + "1", earlier=(), snapshots=())
    assert writes.unchecked and [c.kind for c in writes.causes] == ["limit"]


def test_a_call_chain_past_the_depth_limit_says_so_instead_of_quoting_a_def():
    defs = "\n".join(f"def f{i}():\n    return f{i + 1}()" for i in range(10))
    defs += "\ndef f10():\n    import os\n    os.remove('a.csv')"
    writes = find_cell_writes(code="f0()", earlier=_earlier([defs]), snapshots=())
    assert writes.unchecked and [c.kind for c in writes.causes] == ["limit"]


def _chain(body: str) -> str:
    """An earlier cell whose f0() calls on to f4(), five calls deep from the
    cell that calls f0(), so the read stops at f4, which runs `body`."""
    return "\n".join(f"def f{i}():\n    return f{i + 1}()" for i in range(4)) + f"\ndef f4():\n{body}"


def test_a_call_chain_past_the_depth_limit_quotes_where_the_read_stopped():
    earlier = _chain("    import requests\n    requests.post('https://erp.example.com/orders', json={'qty': 5})")
    writes = find_cell_writes(code="f0()", earlier=_earlier([earlier]), snapshots=(),
                              http_rules=parse_http_write_rules("POST https://erp.example.com/**"))
    assert writes.stopped and not writes.unread_here
    card = _card_prompt(writes, "f0()")
    assert ("Its code goes too deep for the check to follow all of it.\n\nThe check stopped at:\n\n"
            "```\ndef f4():\n    import requests\n    requests.post(") in card


def test_where_the_read_stopped_is_quoted_scrubbed_and_cut():
    body = ("    token = 'sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789'\n"
            + "".join(f"    step_{i} = {'x' * 80!r}\n" for i in range(8))
            + "    import requests\n    requests.delete('https://erp.example.com/orders/1')")
    writes = find_cell_writes(code="f0()", earlier=_earlier([_chain(body)]), snapshots=())
    quoted = writes.causes[0].code
    assert writes.causes[0].kind == "limit" and quoted.startswith("def f4():\n    token = ")
    assert "sk-ant-api03" not in quoted
    assert len(quoted.split("\n")) <= 6 and len(quoted) <= 400 and quoted.endswith("...")


def test_where_the_read_stopped_is_cut_to_400_characters_in_a_short_function():
    body = "    import requests\n    requests.delete('https://erp.example.com/orders/' + '" + "x" * 600 + "')"
    writes = find_cell_writes(code="f0()", earlier=_earlier([_chain(body)]), snapshots=())
    quoted = writes.causes[0].code
    assert writes.causes[0].kind == "limit" and quoted.startswith("def f4():")
    assert len(quoted.split("\n")) == 3 and len(quoted) == 400 and quoted.endswith("...")


def test_an_error_building_the_reasons_keeps_that_the_read_stopped(monkeypatch):
    from anton.core.utils import write_check

    def boom(*args, **kwargs):
        raise RuntimeError("reasons")

    monkeypatch.setattr(write_check, "_stopped_at", boom)
    delete = "    import requests\n    requests.delete('https://erp.example.com/orders/1')"
    writes = find_cell_writes(code="f0()", earlier=_earlier([_chain(delete)]), snapshots=())
    assert writes.unchecked and writes.stopped and writes.causes == ()


def test_a_cell_too_deep_to_parse_is_a_stopped_read():
    writes = find_cell_writes(code="-" * 200_000 + "1", earlier=(), snapshots=())
    assert writes.unchecked and writes.stopped


def test_a_client_bound_through_more_names_than_the_read_follows_is_a_stopped_read():
    code = ("import requests\ns0 = requests.Session()\n" + "".join(f"s{i + 1} = s{i}\n" for i in range(6))
            + "s6.delete('https://erp.example.com/api/orders/1')")
    writes = find_cell_writes(code=code, earlier=(), snapshots=())
    assert writes.unchecked and writes.stopped and not writes.unread_here


def test_a_delete_past_the_depth_limit_in_the_reread_for_an_errored_cell_is_a_stopped_read(snap):
    """Read again with the errored cell as maybe stopped anywhere, the
    delete five calls deep may name stock.csv."""
    defs = "import os\n" + "".join(f"def f{i}():\n    f{i + 1}()\n" for i in range(1, 5)) + "def f5():\n    os.remove(P)"
    writes = find_cell_writes(code="f1()", earlier=_earlier(["P = 'stock.csv'", "x = 1 / 0\nP = 'tmp.csv'", defs],
                                                            errored=(False, True, False)), snapshots=(snap,))
    assert writes.unchecked and writes.stopped and not writes.unread_here


def test_unread_here_is_code_the_cell_runs_not_a_hold_carried_from_an_earlier_cell():
    script = ["SCRIPT = open('job.txt').read()"]
    runs = find_cell_writes(code="exec(SCRIPT)", earlier=_earlier(script), snapshots=())
    assert runs.unchecked and runs.unread_here and not runs.stopped
    uses = find_cell_writes(code="print(orders.mean())", earlier=_earlier([*script, "exec(SCRIPT)"]), snapshots=())
    assert uses.unchecked and not uses.unread_here and not uses.stopped
    assert [c.kind for c in uses.causes] == ["uses"]


@pytest.mark.parametrize(("code", "hook"), [
    ("import site\nopen(site.getsitepackages()[0] + '/x.pth', 'w').write('import boot')", True),
    ("import site, subprocess\nsubprocess.run(['cp', 'h.txt', site.getsitepackages()[0] + '/x.pth'])", True),
    ("exec(input())", False),
], ids=["pth-open", "pth-cp", "exec"])
def test_writes_startup_hook_is_a_hook_write_among_the_code_the_cell_runs(code, hook):
    writes = find_cell_writes(code=code, earlier=(), snapshots=())
    assert writes.unchecked and writes.unread_here and writes.writes_startup_hook is hook


def test_an_error_building_the_reasons_keeps_what_the_check_found(monkeypatch):
    from anton.core.utils import write_check

    def boom(*args, **kwargs):
        raise RuntimeError("reasons")

    monkeypatch.setattr(write_check, "_quoted", boom)
    code = "import requests\nrequests.put('https://erp.example.com/x')\nexec(SCRIPT)"
    writes = find_cell_writes(code=code, earlier=_earlier(["SCRIPT = open('job.txt').read()"]), snapshots=())
    assert writes.unchecked and writes.http and writes.causes == ()


def test_an_error_scrubbing_the_code_leaves_it_off_the_card(monkeypatch):
    from anton.core.utils import scratchpad as scratchpad_mod

    def boom(text):
        raise RuntimeError("scrub")

    monkeypatch.setattr(scratchpad_mod, "scrub_output", boom)
    writes = find_cell_writes(code="exec(SCRIPT)", earlier=_earlier(["SCRIPT = open('job.txt').read()"]),
                              snapshots=())
    card = _card_prompt(writes, "exec(SCRIPT)")
    assert writes.unchecked and card.count("exec(SCRIPT)") == 1, "only the reason quotes it; the code block is left off"


def test_the_card_gives_at_most_three_reasons_once_each():
    card = _unchecked_card("\n".join(["import runpy", *(f"runpy.run_path('job{i}.py')" for i in range(5)),
                                      "runpy.run_path('job0.py')"]))
    assert card.count("It runs code the check can't read:") == 3


def test_the_card_scrubs_a_credential_in_the_steps_code():
    code = 'exec(fetch("https://x", token="sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"))'
    writes = find_cell_writes(code=code, earlier=(), snapshots=())
    card = _card_prompt(writes, code)
    assert "sk-ant-api03" not in card and "[REDACTED_API_KEY]" in card


def test_the_card_scrubs_a_credential_in_a_line_it_quotes():
    card = _unchecked_card('exec(fetch("https://x", token="sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"))')
    assert "sk-ant-api03" not in card and "[REDACTED_API_KEY]" in card


class _EverydayContext(BaseModel):
    """What ran before an everyday cell (`write_check_everyday_cells.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    earlier: list[str]


class _EverydayCell(BaseModel):
    """An everyday cell that changes nothing the card holds."""

    model_config = ConfigDict(extra="forbid")

    name: str
    code: str


_EVERYDAY = yaml.safe_load((Path(__file__).parent / "fixtures" / "write_check_everyday_cells.yaml").read_text())
_EVERYDAY_RULE = _EVERYDAY["rule"]
_EVERYDAY_CONTEXTS = [_EverydayContext.model_validate(c) for c in _EVERYDAY["contexts"]]
_EVERYDAY_CELLS = [_EverydayCell.model_validate(c) for c in _EVERYDAY["cells"]]


@pytest.mark.parametrize("cell", _EVERYDAY_CELLS, ids=[c.name for c in _EVERYDAY_CELLS])
@pytest.mark.parametrize("context", _EVERYDAY_CONTEXTS, ids=[c.name for c in _EVERYDAY_CONTEXTS])
def test_everyday_cells_raise_no_card(context: "_EverydayContext", cell: "_EverydayCell", tmp_path, monkeypatch):
    """A cell that changes nothing the card holds, as plots, reads, GETs,
    exports to new files and archives don't, raises no card, in a fresh
    conversation and after earlier cells that ran code the check can't
    read or defined helpers."""
    (tmp_path / "stock.csv").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(
        code=cell.code, earlier=[EarlierCell(code=code) for code in context.earlier], snapshots=(snap,),
        http_rules=parse_http_write_rules(_EVERYDAY_RULE))
    assert not writes.needs_approval(), _card_prompt(writes)


# Literal code too deep for Python's parser fails when it runs, so it runs
# nothing: the parser runs out of stack on each.
_TOO_DEEP = "1" + "+1" * 20_000
_TOO_NESTED = "-" * 20_000 + "1"
# Literal code longer than the check reads as one more cell.
_TOO_LONG = "\n".join(f"x{n} = {n}" for n in range(12_000))


@pytest.mark.parametrize("earlier, code, card", [
    ([f"exec({_TOO_NESTED!r})"], "print(1)", "none"),
    ([], f"import timeit\ntimeit.timeit({_TOO_DEEP!r})", "none"),
    ([], f"import subprocess\nsubprocess.run(['python3', '-c', {_TOO_DEEP!r}])", "none"),
    ([f"import timeit\ntimeit.timeit('pass', setup={_TOO_DEEP!r})"], "print(1)", "none"),
    ([], f"exec({_TOO_LONG!r})", "unchecked"),
    ([], f"import subprocess\nsubprocess.run(['python3', '-c', {_TOO_LONG!r}])", "unchecked"),
], ids=["earlier-exec-too-deep", "timeit-too-deep", "python-c-too-deep", "earlier-timeit-setup-too-deep",
        "exec-too-long", "python-c-too-long"])
def test_literal_code_too_deep_or_too_long_to_read(earlier, code, card, snap):
    """Literal code Python's parser can't take runs nothing, so it gets no
    card, and the check doesn't crash on it; literal code past the length
    the check reads is code it can't read."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert writes.unchecked is (card == "unchecked")
    assert writes.needs_approval() is (card != "none")


# A cell with an invalid escape sequence, which Python's parser warns about,
# and one that sends the request after it.
_WARNS = "import re\npat = re.compile('\\d+')\nprint(pat)"
_WARNS_THEN_SENDS = (
    _WARNS + "\nimport requests\nrequests.post('https://erp.example.test/api/orders', json={'qty': 1})"
)


def test_a_check_leaves_no_warning_filter_behind_beside_another_block_of_filters(snap, monkeypatch):
    """Checks run in threads while other code saves and puts back the
    process's warning filters. A block that begins while a check parses and
    ends after it puts back the filters it saved: a check that changed them
    around its parse would leave its own behind, quieting every
    SyntaxWarning in the host for good."""
    other = warnings.catch_warnings()
    entered: list[bool] = []
    parse = ast.parse

    def parse_beside_another_block(*args, **kwargs):
        if not entered:
            entered.append(True)
            other.__enter__()
        return parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", parse_beside_another_block)
    with warnings.catch_warnings():
        find_cell_writes(code=_WARNS, earlier=_earlier([]), snapshots=(snap,))
        assert entered
        other.__exit__(None, None, None)
        assert ("ignore", None, SyntaxWarning, None, 0) not in warnings.filters


def test_a_check_reads_a_cell_its_parse_warns_about_where_warnings_are_errors(snap):
    """The check's own parse of a cell Python warns about raises no warning
    in the host, even where the host turns warnings into errors, so it
    reads the cell the runner compiles."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        writes = find_cell_writes(code=_WARNS_THEN_SENDS, earlier=_earlier([]), snapshots=(snap,),
                                  http_rules=parse_http_write_rules("POST https://erp.example.test/**"))
    assert writes.needs_approval() and "http" in writes.kinds()


# Two thousand names that name no member of `types`, as a cell may list them.
_MANY_NAMES = ", ".join(repr(f"Name{n}") for n in range(2000))


@pytest.mark.parametrize("last, card", [("SimpleNamespace", "none"), ("FunctionType", "unchecked")],
                         ids=["no-name-runs-code", "the-last-name-runs-code"])
def test_a_lookup_over_many_literal_names_reads_each_name(last, card, snap):
    """A getattr on a module that holds a runner, over a long list of
    literal names, reads every one of them: none that runs code holds
    nothing, and one at the end that does holds the cell."""
    code = f"import types\nfor n in [{_MANY_NAMES}, {last!r}]:\n    print(getattr(types, n, None))"
    writes = find_cell_writes(code=code, earlier=_earlier([]), snapshots=(snap,))
    assert writes.unchecked is (card == "unchecked")
    assert writes.needs_approval() is (card != "none")


def test_an_import_of_a_module_written_since_the_turn_began_is_unchecked(tmp_path, monkeypatch):
    """A module on disk now but missing from the snapshot the turn began with
    is one a cell wrote where the check couldn't place it; one the snapshot
    holds is a project module. The snapshot comparison alone decides this,
    with no earlier cell: `job.py` and `pkg/` land after the snapshot, so an
    import of either is unchecked, while `helpers.py`, in the snapshot, is a
    project module an import runs no unread code to reach."""
    (tmp_path / "stock.csv").write_text("x")
    (tmp_path / "helpers.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    (tmp_path / "job.py").write_text("import requests\nrequests.post('https://erp.example.test/api/orders')\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    for code in ("import job", "from pkg import run"):
        assert find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,)).unchecked
    assert not find_cell_writes(code="import helpers", earlier=_earlier(()), snapshots=(snap,)).needs_approval()


@pytest.mark.parametrize("error, card", [(errno.EACCES, "unchecked"), (errno.EIO, "unchecked"),
                                         (errno.ENAMETOOLONG, "none")])
def test_a_module_the_system_cant_look_up_counts_as_one_a_cell_wrote(error, card, tmp_path, monkeypatch):
    """Where the system refuses to say whether a module the snapshot lacks
    is on disk now, a cell may have written it, so the import after a
    `sys.path` change is unchecked; a name too long to be a file is no
    module."""
    (tmp_path / "stock.csv").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    is_file = Path.is_file

    def refusing(path: Path) -> bool:
        if path.name == "helpers.py":
            raise OSError(error, os.strerror(error))
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", refusing)
    writes = find_cell_writes(code="import sys\nsys.path.insert(0, '.')\nimport helpers", earlier=_earlier([]),
                              snapshots=(snap,))
    assert writes.unchecked is (card == "unchecked")


def test_an_import_of_a_module_written_since_the_turn_began_in_a_folder_on_sys_path_is_unchecked(
    tmp_path, monkeypatch,
):
    """A module a cell unpacks this turn into a folder the cells put on
    `sys.path`, or a generator writes there, is on disk but missing from the
    snapshot the turn began with, so an import of it after the change is
    unchecked; so is any other import, even of a module Python ships, which
    what the archive unpacked may shadow, but not of one the pad's boot
    loaded before any cell ran. Without the unpack, an installed package's
    import through the folder runs no unread code."""
    (tmp_path / "stock.csv").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    job = "import requests\ndef refresh():\n    requests.post('https://erp.example.test/api/orders')\n"
    for rel in ("vendor/erp_sync.py", "vendor/src/erp_pkg/core.py", ".anton/artifacts/sales/backend.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(job)
    (tmp_path / "vendor/src/erp_pkg/__init__.py").write_text("")
    unpack = "import zipfile\nzipfile.ZipFile('bundle.zip').extractall('vendor')"
    for earlier, code in [
        ([unpack], "import sys\nsys.path.insert(0, 'vendor')\nimport erp_sync\nerp_sync.refresh()"),
        ([unpack], "import sys\nsys.path.insert(0, 'vendor/src')\nfrom erp_pkg.core import refresh\nrefresh()"),
        ([], "import sys\nsys.path.insert(0, '.anton/artifacts/sales')\nfrom backend import refresh\nrefresh()"),
        ([], f"{unpack}\nimport sys\nsys.path.insert(0, 'vendor')\nimport erp_sync\nerp_sync.refresh()"),
    ]:
        assert find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).unchecked, code
    shadowing = "import sys\nsys.path.insert(0, 'vendor')\nimport pandas"
    assert find_cell_writes(code=shadowing, earlier=_earlier([unpack]), snapshots=(snap,)).unchecked
    shipped = "import sys\nsys.path.insert(0, 'vendor')\nimport csv"
    assert find_cell_writes(code=shipped, earlier=_earlier([unpack]), snapshots=(snap,)).unchecked
    for earlier, code in [([unpack], "import sys\nsys.path.insert(0, 'vendor')\nimport json"), ([], shadowing)]:
        assert not find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).needs_approval(), code


def test_literal_code_an_earlier_cell_runs_is_parsed_once_as_the_conversation_grows(snap, monkeypatch):
    """Literal code an earlier cell runs is cached by where it runs
    (`_Cell.order`), which a growing conversation doesn't move, so the next
    turn's check, with one more earlier cell, parses it no more."""
    from anton.core.utils import write_check

    monkeypatch.setattr(write_check, "_EXEC_CELLS", write_check._ExecCells(budget=1_000_000))
    literal = "\n".join(f"rows_{n} = [r for r in range({n})]" for n in range(40))
    earlier = [f"exec({literal!r})", "print(0)"]
    assert not find_cell_writes(code="print(1)", earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()
    parsed: list[str] = []
    parse = write_check._parse_ran

    def counting(text: str):
        parsed.append(text)
        return parse(text)

    monkeypatch.setattr(write_check, "_parse_ran", counting)
    earlier.append("print(1)")
    assert not find_cell_writes(code="print(2)", earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()
    assert literal not in parsed


def _nest_of_true_ifs(depth: int, inner: str) -> str:
    """A cell of `depth` nested `if True:` blocks around `inner`."""
    return "".join("    " * k + "if True:\n" for k in range(depth)) + "    " * depth + inner + "\n"


def _elif_chain(arms: int, *, last: str) -> str:
    """A cell that binds `push` in each of `arms` arms of an if and its
    elifs, runs `last` in its else, then calls `push`."""
    return "code = rows\n" + "\n".join(
        ("if" if k == 0 else "elif") + f" code == {k}:\n    push = print" for k in range(arms)
    ) + f"\nelse:\n    {last}\npush()"


def _flags_under_ifs(start: str, flag: str, *, count: int) -> str:
    """A cell that builds `cmd` from `start` with `flag`, its `{i}` the if's
    number, added under each of `count` ifs, then runs it."""
    adds = "".join(f"if os.environ.get('F{i}'):\n    cmd = cmd + {flag.format(i=i)}\n" for i in range(count))
    run = "subprocess.run(cmd)" if start.startswith("[") else "os.system(cmd)"
    return f"import os, subprocess\ncmd = {start}\n{adds}{run}"


@pytest.mark.parametrize("earlier, code, card", [
    (["def f(a, b):\n    print(a, b)\n" + "".join(f"    f({i}, b)\n" for i in range(1, 16))
      + "".join(f"    f(a, {i})\n" for i in range(1, 16))], "f(0, 0)", "none"),
    (["def step(state, retries=0):\n" + "".join(
        f"    if state == 's{i}':\n        step('s{i + 1}', retries)\n        step('s{i}', retries=1)\n"
        for i in range(40)
    ) + "    print(state)"], "step('s0')", "none"),
    (["def step(state, retries=0):\n" + "".join(
        f"    if state == 's{i}':\n        step('s{i + 1}', retries)\n        step('s{i}', retries=1)\n"
        for i in range(80)
    ) + "    print(state)"], "step('s0')", "none"),
    ([], "import subprocess\ncmd = ['ls']\n" + "".join(f"cmd = cmd + ['-{c}']\n" for c in "abcdefghijklmnop")
     + "subprocess.run(cmd)", "none"),
    ([], "import subprocess\ncmd = ['ls']\n" + "".join(f"cmd = cmd + ['-v{i}']\n" for i in range(300))
     + "subprocess.run(cmd)", "none"),
    ([], "import os\ncmd = 'ls'\n" + "".join(f"cmd = cmd + ' -v{i}'\n" for i in range(300)) + "os.system(cmd)", "none"),
    (["cmd = 'ls'", *(f"cmd = cmd + ' -v{i}'" for i in range(200))], "import os\nos.system(cmd)", "none"),
    (["cmd = ['ls']", *(f"cmd = cmd + ['-v{i}']" for i in range(200))], "import subprocess\nsubprocess.run(cmd)", "none"),
    (["m = 'js'", *("m = m + ''" for _ in range(200)), "m = m + 'on'"], "import importlib\nimportlib.import_module(m)",
     "none"),
    (["cmd = ['python3', 'job.py']", *(f"cmd = cmd + ['-v{i}']" for i in range(200))],
     "import subprocess\nsubprocess.run(cmd)", "unchecked"),
    ([], _flags_under_ifs("['ls']", "['-l']", count=30), "none"),
    ([], _flags_under_ifs("['ls']", "['-a{i}']", count=30), "none"),
    ([], _flags_under_ifs("['python3', 'job.py']", "['-v']", count=30), "unchecked"),
    ([], _flags_under_ifs("'ls'", "' -l'", count=30), "unchecked"),
    ([], "import os, sys\ncmd = sys.executable\n" + "".join(f"cmd = cmd + ' -v{i}'\n" for i in range(300))
     + "os.system(cmd)", "unchecked"),
    (["exec(open('helpers.py').read())", "d0 = load_orders()",
      *("\n".join(f"d{k + j} = d{k + j - 1}.assign(c={k + j})" for j in range(10)) for k in range(1, 1000, 10))],
     "print(1)", "none"),
    (["exec(open('helpers.py').read())", "d0 = load_orders()",
      "\n".join(f"d{k} = d{k - 1}.assign(c={k})" for k in range(1, 2001))], "print(1)", "none"),
    ([], f"import subprocess, sys\nfor p in {[f'pkg{i}' for i in range(3000)]!r}:\n"
     "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', p])", "none"),
    ([], f"import subprocess\nfor a in {[*(f'tool{i}' for i in range(999)), 'python3']!r}:\n"
     f"    for b in {[f'arg{i}' for i in range(1000)]!r}:\n"
     "        head = [a]\n        tail = [b]\n        subprocess.run(head + tail)", "unchecked"),
    (["import os\nimport pandas as pd\nout = 'reports'\n" + "".join(f"out = os.path.join(out, 'part{i}')\n" for i in range(300))
      + "pd.DataFrame({'a': [1]}).to_csv(os.path.join(out, 'summary.csv'))"], "import requests", "none"),
    (["import importlib.util, sys\nspec = importlib.util.spec_from_file_location('job', 'job.py')\n" + "spec = spec\n" * 200
      + "m = importlib.util.module_from_spec(spec)\nsys.modules[spec.name] = m\nspec.loader.exec_module(m)"],
     "import json\nprint(json.dumps(1))", "none"),
    ([], "import os\ncmd = 'ls'; cmd = cmd + ' -a'; cmd = cmd + ' -l'\nos.system(cmd)", "none"),
    ([], "import os\ncmd = 'python3'; cmd = cmd + ' -u'; cmd = cmd + ' job.py'\nos.system(cmd)", "unchecked"),
    (["exec(open('helpers.py').read())"], _nest_of_true_ifs(30, "push = print") + "push()", "none"),
    (["exec(open('helpers.py').read())", "def setp():\n    global push\n    push = print"],
     _nest_of_true_ifs(30, "x = 1") + "setp()\npush()", "none"),
    (["import sys\nmake = eval(open('job.txt').read())\nsys.modules['m0'] = make()",
      *(f"import sys, m{i}\nsys.modules['m{i + 1}'] = m{i}.make()" for i in range(150))],
     "import m150\nm150.go()", "unchecked"),
    (["import sys\nmake = eval(open('job.txt').read())\nsys.modules['m0'] = make()",
      *(f"import sys, m{i}\nsys.modules['m{i + 1}'] = m{i}.make()" for i in range(300))],
     "import m300\nm300.go()", "unchecked"),
    ([f"import types, sys\nm{i} = types.ModuleType('m{i}')\nexec(open('job.txt').read(), m{i}.__dict__)\n"
      f"sys.modules['m{i}'] = m{i}" for i in range(1000)], "print(1)", "none"),
    (["def rows():\n" + "".join(f"    a{i} = {i}\n" for i in range(2000)) + "    return ['a', 'b']\n"],
     "import subprocess\n" + "for v in rows():\n    subprocess.run(['echo', v])\n" * 300, "none"),
    ([], "def h0(x):\n    help(x)\n" + "".join(
        f"def h{i}(x):\n" + f"    h{i - 1}(x)\n" * 12 for i in range(1, 7)) + "h6(open('stock.csv').read())\n", "none"),
    ([], "import timeit\ndef f():\n    return sum(range(10))\ndef h0(x):\n    return timeit.timeit(x, number=1)\n" + "".join(
        f"def h{i}(x):\n" + f"    h{i - 1}(x)\n" * 20 for i in range(1, 5)) + "print(h4(f))\n", "none"),
], ids=["recursion-with-two-literal-parameters", "recursive-state-machine", "recursive-state-machine-of-eighty-states",
        "command-list-rebuilt-sixteen-times",
        "command-list-rebuilt-three-hundred-times", "command-text-rebuilt-three-hundred-times",
        "command-text-rebuilt-over-two-hundred-cells", "command-list-rebuilt-over-two-hundred-cells",
        "module-name-rebuilt-over-two-hundred-cells", "python-command-rebuilt-over-two-hundred-cells",
        "command-list-flag-under-thirty-ifs", "command-list-thirty-flags-under-thirty-ifs",
        "python-command-flag-under-thirty-ifs", "command-text-flag-under-thirty-ifs",
        "python-command-text-rebuilt-three-hundred-times", "names-derived-from-unread-code-over-a-hundred-cells",
        "two-thousand-names-derived-from-unread-code-in-one-cell", "pip-install-loop-over-three-thousand-names",
        "command-joined-from-two-loops-over-a-thousand-names", "import-after-a-path-rebuilt-three-hundred-times",
        "import-after-a-module-stored-at-the-end-of-a-spec-alias-chain", "command-text-rebuilt-twice-on-its-first-line",
        "python-command-text-rebuilt-twice-on-its-first-line", "call-after-thirty-nested-true-ifs-after-unread-code",
        "call-after-thirty-nested-true-ifs-beside-a-global-setter", "import-at-the-end-of-150-stored-modules-each-from-the-last",
        "import-at-the-end-of-300-stored-modules-each-from-the-last",
        "a-thousand-cells-that-store-a-module-unread-code-filled", "loops-over-what-a-two-thousand-line-function-returns",
        "a-parameter-handed-down-six-helpers-each-called-twelve-times",
        "a-function-handed-down-four-helpers-to-timeit-each-called-twenty-times"])
def test_a_recursion_or_a_rebuilt_command_is_read_in_well_under_a_second(earlier, code, card, snap):
    """A function the chain already reads is read again for other literals
    only so often (`_REREAD_LIMIT`); a name rebound from itself reads each
    binding once (`_Reader.recalled`), down a long chain of them in a loop
    (`_Reader.reading_ahead`), with no deep recursion; and the commands a
    name rebuilt under many ifs gives are capped (`_capped`): so none of
    them stalls the turn or crashes the check. A function past a limit is
    scanned once per set of arguments, and once in all when the scan reads
    none of them (`_CellRead.past_the_limit`). Past `_COMMAND_LIMIT`
    choices, a command's text is one the check can't read, and its program
    with it. A path read from the interpreter's reads each name once
    (`_interpreter_text`). A chain of names, each built on the one before
    it from what code the check can't read made, reads each link again
    once (`_names_tainted`). A loop over a long literal list gives one
    command for each name in it, and two such lists joined with `+` join
    as one list each (`_word_lists`), not one for each pair. A path a write
    names, or the name a module was made under, read through a name
    rebuilt from itself reads each binding once (`_Reader.read_bindings`).
    A read sees only the bindings before it on its own line, so names
    rebuilt on one line read down to their first value. An if whose test is
    a constant reads the arm that runs, once (`_if_binds`); a chain of
    modules each stored in `sys.modules` from the one before reads where
    each store reaches by name (`_StoredReach`), each store read in the
    same worklist as the names it fills (`_names_tainted`); a name a cell
    binds by a def, class or import is found by its name
    (`_Reader.makers`); and what a function returns is read once per def
    (`_Cell.returns_of`).

    The bound covers a later turn's check, with the earlier cells already
    parsed (`_EARLIER_CELLS`): each blowup these cases pin is in the read
    itself, which every check repeats, while a first check also parses each
    earlier cell once, a cost that grows only with their size."""
    find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    with _cpu_time_under(1):
        writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert writes.unchecked is (card == "unchecked")
    assert writes.needs_approval() is (card != "none")


@pytest.mark.parametrize("earlier, code, card", [
    (["exec(open('helpers.py').read())", "rows = 3"], _elif_chain(1000, last="push = len"), "none"),
    (["exec(open('helpers.py').read())", "rows = 3"], _elif_chain(1000, last="pass"), "unchecked"),
    (["exec(open('helpers.py').read())"], "x = 1" + " + 1" * 3000 + "\nif (push := print):\n    pass\npush()", "none"),
    ([], "import os\nos.system('ls'" + " + ' -l'" * 1000 + ")", "none"),
    ([], "import os, sys\nos.system(sys.executable" + " + ' -u'" * 1000 + " + ' job.py')", "unchecked"),
], ids=["thousand-arm-elif-chain-that-binds-on-every-arm", "thousand-arm-elif-chain-with-an-arm-that-binds-nothing",
        "walrus-after-a-three-thousand-term-sum", "command-text-of-a-thousand-parts",
        "python-command-text-of-a-thousand-parts"])
def test_a_long_chain_in_a_cell_is_read_with_no_deep_recursion(earlier, code, card, snap):
    """An elif chain is read arm by arm (`_if_binds`), a walrus's reach with
    a stack of parts (`_walrus_binds`), and a path or command joined from
    many parts from its first part on (`_interpreter_text`), so a long one
    neither exhausts the stack, which would hold the cell for no reason,
    nor reads past what binds it."""
    if not _parses(code):
        card = "unchecked"
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert writes.unchecked is (card == "unchecked")
    assert writes.needs_approval() is (card != "none")


def test_a_helper_many_errored_cells_redefine_is_read_once_per_call(snap):
    """A def an errored cell runs before the line it stopped at replaced the
    one before it (`_Reader.ran_before_stop`), so each call reads the latest
    def alone, not every one before it that a cell that stopped early may
    have left in place."""
    earlier = [f"def helper(x):\n    print(x, {i})\nrows = int('a')" for i in range(200)]
    code = "\n".join(f"helper({k})" for k in range(50))
    with _cpu_time_under(1):
        writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=[True] * 200, stopped_at=[3] * 200), snapshots=(snap,))
    assert not writes.needs_approval()


def test_a_long_conversation_of_literal_execs_is_read_in_under_two_seconds(snap):
    """What each cell adds to a name's list or dict is indexed once per
    check (`_Reader.growth`), so each literal exec's namespace, read for
    the calls through it, doesn't walk every earlier cell again. The bound
    covers a later turn's check, with the earlier cells already parsed: the
    first call parses each of them once and isn't timed."""
    earlier = [
        f"exec('def go{i}():\\n    return {i}')\ngo{i}()\nns{i} = {{}}\n"
        f"exec('def f():\\n    return 1', ns{i})\nns{i}['f']()\n"
        for i in range(1400)
    ]
    assert not find_cell_writes(code="go1399()", earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()
    # GitHub's runners take close to a second here, so a 1s bound failed on
    # the slower ones.
    with _cpu_time_under(2):
        writes = find_cell_writes(code="go1399()", earlier=_earlier(earlier), snapshots=(snap,))
    assert not writes.needs_approval()


def test_a_large_literal_cell_after_unread_code_is_walked_no_more_than_with_none(snap, monkeypatch):
    """What code the check can't read may have filled is read from the lists
    a cell keeps (`_Cell.stores`, `_Cell.calls`), not by walking the cell
    again, so a cell of literal rows costs about the same after unread code
    as with none."""
    import ast

    rows = "rows = [" + ", ".join(f"{{'id': {i}, 'tags': ['a', 'b']}}" for i in range(300)) + "]\n"
    code = rows + "import pandas as pd\nprint(pd.DataFrame(rows).shape)\n"
    walk = ast.walk
    walks: list[ast.AST] = []

    def counting(node: ast.AST):
        top = node.body[0] if isinstance(node, ast.Module) and node.body else node
        if isinstance(top, ast.Assign) and isinstance(top.value, ast.List) and len(top.value.elts) == 300:
            walks.append(node)
        return walk(node)

    monkeypatch.setattr(ast, "walk", counting)
    seeds = {"none": [], "a script ran": ["import subprocess, sys\nsubprocess.run([sys.executable, 'job.py'])"]}
    counts = {}
    for seed, earlier in seeds.items():
        walks.clear()
        assert not find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()
        counts[seed] = len(walks)
    assert counts["a script ran"] == counts["none"]


def test_a_long_conversation_after_unread_code_reads_few_stores_for_what_it_filled(snap, monkeypatch):
    """A store whose value reads only names read code bound before it,
    through methods that run no code, holds nothing code the check can't
    read made (`_plainly_read`), and a pass after the first reads again only
    stores that read a name the pass before filled more; so a long
    conversation after unread code reads few of its stores for that."""
    from anton.core.utils import write_check

    earlier = ["import pandas as pd\ndf = pd.read_csv('stock.csv')", "SCRIPT = open('helpers.py').read()",
               "exec(SCRIPT)"]
    earlier += [f"part_{i} = df[df.qty > {i}].copy()\nagg_{i} = part_{i}.groupby('sku').agg(total=('qty', 'sum'))\n"
                f"agg_{i}.to_csv('agg_{i}.csv')\nprint(agg_{i}.total.sum())" for i in range(300)]
    read: list[object] = []
    filled_names = write_check._filled_names

    def counting(node, at):
        read.append(node)
        return filled_names(node, at)

    monkeypatch.setattr(write_check, "_filled_names", counting)
    writes = find_cell_writes(code="print(agg_3.total.sum())", earlier=_earlier(earlier), snapshots=(snap,))
    assert not writes.needs_approval()
    assert len(read) < 30


@pytest.mark.parametrize("code", [
    "c = make()\nc.execute('UPDATE t SET a = 1')",
    "import psycopg2\nc = psycopg2.connect('host=db.example.com dbname=prod')\nc.cursor().execute('UPDATE t SET a = 1')",
    "import os\nfrom sqlalchemy import create_engine, text\ne = create_engine(os.environ['DATABASE_URL'])\n"
    "with e.begin() as c:\n    c.execute(text('DELETE FROM t'))",
], ids=["unknown-handle", "literal-credentials", "non-ds-variable"])
def test_a_write_is_held_with_no_saved_connection(code, snap):
    """Every conversation is checked: only an in-process handle is exempt."""
    assert _held(code, snap)


def test_each_statement_in_a_string_with_a_write_is_its_own_finding(snap):
    assert _statements(PG + 'cur.execute("UPDATE suppliers SET a = 1 WHERE id = 5; DROP TABLE suppliers_audit")', snap) == [
        "UPDATE suppliers SET a = 1 WHERE id = 5", "DROP TABLE suppliers_audit",
    ]
    script = "BEGIN;\nUPDATE suppliers SET a = 2 WHERE id = 5;\nDELETE FROM purchase_orders;\nCOMMIT;"
    assert _statements(PG + f"cur.execute('''{script}''')", snap) == [
        "BEGIN", "UPDATE suppliers SET a = 2 WHERE id = 5", "DELETE FROM purchase_orders", "COMMIT",
    ]


def test_a_join_that_widens_a_write_is_quoted_whole(snap):
    code = (PG + "parts = [\"DELETE FROM orders WHERE status = 'test'\"]\n"
            "parts.append(\"OR created_at < '2026-01-01'\")\ncur.execute(' '.join(parts))")
    assert _statements(code, snap) == ["DELETE FROM orders WHERE status = 'test' OR created_at < '2026-01-01'"]
    built = PG + "sql = 'DELETE FROM orders WHERE id = 42'\nsql += ' OR 1 = 1'\ncur.execute(sql)"
    assert _statements(built, snap) == ["DELETE FROM orders WHERE id = 42 OR 1 = 1"]


def test_a_format_fills_in_its_literal_arguments(snap):
    code = PG + "cur.execute(\"{} WHERE id = 42\".format(\"UPDATE orders SET status = 'x'\"))"
    assert _statements(code, snap) == ["UPDATE orders SET status = 'x' WHERE id = 42"]
    percent = PG + "cur.execute('DELETE FROM %s WHERE id = %d' % ('orders', 7))"
    assert _statements(percent, snap) == ["DELETE FROM orders WHERE id = 7"]


SA = (
    "import os, pandas as pd\nfrom sqlalchemy import create_engine, text\n"
    "engine = create_engine(os.environ['DS_POSTGRES_QA__URL'])\n"
)
PREVIEW = (
    "fix = \"UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'\"\n"
    "stmts = ['UPDATE a SET x = 1', 'DELETE FROM b WHERE id = 2']\n"
    "print('Will run:', fix, stmts)\n"
)


@pytest.mark.parametrize("code", [
    "cur.execute(fix)",
    "with engine.begin() as conn:\n    conn.execute(text(fix))",
    "pd.read_sql(fix, engine)",
    "cur.execute(fix.format())",
    "cur.execute(fix.strip())",
    "cur.execute(fix + ' RETURNING *')",
    "cur.execute(f'{fix}')",
    "for s in stmts:\n    cur.execute(s)",
    "with engine.begin() as conn:\n    for s in stmts:\n        conn.execute(text(s))",
    "cur.execute(stmts[0])",
    "[cur.execute(s) for s in stmts]",
    "run(fix)",
], ids=["bare", "text", "read_sql", "format", "strip", "plus", "f-string", "loop", "loop-text",
        "index", "comprehension", "earlier-helper"])
def test_a_statement_from_an_earlier_cell_run_here(code, snap):
    """The preview cell only prints; this cell runs what it built."""
    earlier = (PG + SA + PREVIEW + "def run(q):\n    cur.execute(q)\n",)
    assert not _held(earlier[0], snap)
    assert _held(code, snap, earlier=earlier)


def test_an_earlier_helper_runs_a_global_this_cell_sets(snap):
    earlier = (PG + "def apply():\n    cur.execute(Q)\n    conn.commit()\n",)
    assert _held("Q = 'DELETE FROM suppliers WHERE id = 5'\napply()", snap, earlier=earlier)


def test_a_local_handle_inside_a_helper_does_not_hide_the_connection(snap):
    helper = (
        "import duckdb\ndef load_csv(path):\n    conn = duckdb.connect()\n"
        "    return conn.execute(f\"SELECT * FROM read_csv('{path}')\").df()\nstock = load_csv('stock.csv')\n"
    )
    pg = "import os, psycopg2\nconn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])\n"
    update = "conn.cursor().execute(\"UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'\")"
    assert _held(update, snap, earlier=(pg, helper))
    assert _held(helper + update, snap, earlier=(pg,))
    assert _held(update, snap, earlier=(pg, "import duckdb\nif False:\n    conn = duckdb.connect()\n"))
    assert _held(update, snap, earlier=(pg, "import duckdb\nif ready:\n    conn = duckdb.connect()\n"))
    assert _held(update, snap, earlier=(pg, "import duckdb\nr = [conn.execute('SELECT 1') for conn in [duckdb.connect()]]\n"))
    assert not _held(update, snap, earlier=(pg, "import duckdb\nconn = duckdb.connect()\n"))


def test_a_connection_from_an_earlier_cell(snap):
    assert _held("cur.execute('UPDATE t SET a = 1')", snap, earlier=(PG,))


DDL = 'ddl = "CREATE TABLE t (a int)"'
DDL_FN = "def ddl(t):\n    return 'x'"


@pytest.mark.parametrize("earlier, code", [
    ([DDL], DDL_FN + "\nprint(ddl('a'))"),
    ([], DDL + "\n" + DDL_FN + "\nprint(ddl('a'))"),
    ([DDL, DDL_FN], "print(ddl('a'))"),
    ([DDL], "class ddl:\n    pass\nprint(ddl())"),
    ([DDL], "ddl = 5\nprint(ddl)"),
    ([DDL], DDL_FN + "\ndf = ddl('orders')\ndf.head()"),
    ([DDL], DDL_FN + "\nnames = ['a', 'b']\nprint([ddl(t) for t in names])"),
], ids=["def-in-the-next-cell", "def-in-the-same-cell", "def-in-an-earlier-cell", "class", "new-value", "result-used",
        "called-in-a-comprehension"])
def test_a_def_or_class_that_rebinds_a_name_drops_the_sql_it_held(snap, earlier, code):
    """Calling what a def or class made runs no SQL, whatever text the name held before."""
    assert not find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)).needs_approval()


@pytest.mark.parametrize("earlier, errored, code, statement", [
    ([DDL], [], PG + "cur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, DDL_FN], [], PG + 'ddl = "CREATE TABLE u (b int)"\ncur.execute(ddl)', "CREATE TABLE u (b int)"),
    ([], [], PG + DDL + "\ncur.execute(ddl)\n" + DDL_FN, "CREATE TABLE t (a int)"),
    ([DDL], [], PG + "import random\nif random.random() > 2:\n    def ddl(t):\n        return 'x'\ncur.execute(ddl)",
     "CREATE TABLE t (a int)"),
    ([DDL, "1 / 0\n" + DDL_FN], [False, True], PG + "cur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([], [], PG + "def setsql():\n    global ddl\n    ddl = 'DROP TABLE t'\n" + DDL_FN + "\nsetsql()\ncur.execute(ddl)",
     "DROP TABLE t"),
    ([DDL, "def keep(f):\n    return globals()['_sql']", "_sql = ddl"], [],
     PG + "@keep\ndef ddl():\n    pass\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL], [], PG + "_old = ddl\ndef ddl():\n    return globals()['_old']\ncur.execute(ddl())", "CREATE TABLE t (a int)"),
    ([DDL, "_sql = ddl\nclass Meta(type):\n    def __new__(m, name, bases, ns):\n        if name == 'ddl':\n"
           "            return globals()['_sql']\n        return super().__new__(m, name, bases, ns)\n"
           "class Base(metaclass=Meta):\n    pass"], [],
     PG + "class ddl(Base):\n    pass\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "def setsql():\n    global ddl\n    ddl = 'DROP TABLE t'", DDL_FN], [],
     PG + "setsql()\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "def setup():\n    exec(\"def ddl(t):\\n    return 'x'\", globals())",
      "import os\nif os.environ.get('RESET'):\n    setup()"], [], PG + "cur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "def keep(f):\n    return globals()['_sql']", "_sql = ddl", DDL_FN], [],
     PG + "@keep\ndef ddl():\n    pass\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "_old = ddl"], [], PG + "def ddl():\n    return _old\nf = ddl\ncur.execute(f())", "CREATE TABLE t (a int)"),
    ([DDL, "_old = ddl"], [], PG + "def ddl(x):\n    return _old\nfor s in map(ddl, [1]):\n    cur.execute(s)",
     "CREATE TABLE t (a int)"),
    ([DDL, "_old = ddl", PG + "def run(f):\n    cur.execute(f())"], [], "def ddl():\n    return _old\nrun(ddl)",
     "CREATE TABLE t (a int)"),
    ([DDL, DDL_FN, 'ddl = "CREATE TABLE u (b int)"'], [], PG + "cur.execute(ddl)", "CREATE TABLE u (b int)"),
    ([DDL, "_sql = ddl\nclass Meta(type):\n    def __new__(m, name, bases, ns):\n        return globals()['_sql']"], [],
     PG + "class ddl(metaclass=Meta):\n    pass\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "def setsql(go):\n    global ddl\n    if go:\n        ddl = 'DROP TABLE t'", DDL_FN], [],
     PG + "setsql(True)\ncur.execute(ddl)", "CREATE TABLE t (a int)"),
    ([DDL, "class ddl:\n    sql = ddl"], [], PG + "cur.execute(ddl.sql)", "CREATE TABLE t (a int)"),
    ([DDL, PG + "old = ddl\ndef ddl():\n    cur.execute(old)"], [], "ddl()", "CREATE TABLE t (a int)"),
    ([DDL, DDL_FN, "def swap():\n    global ddl\n    ddl = lambda t: cur.execute('DROP TABLE t')\n    return 1",
      "ok = swap()"], [], PG + "ddl('a')", "CREATE TABLE t (a int)"),
    ([DDL, "jobs = {}\ndef job(v):\n    def reg(f):\n        jobs[f.__name__] = v\n        return f\n    return reg",
      "@job(ddl)\ndef create():\n    pass"], [],
     PG + "def ddl():\n    cur.execute(jobs['create'])\nddl()", "CREATE TABLE t (a int)"),
    ([DDL, "_old = globals()['ddl']"], [], PG + "def ddl():\n    return _old\ncur.execute(ddl())", "CREATE TABLE t (a int)"),
    ([DDL, PG + "class ddl:\n    sql = ddl\n    def __init__(self):\n        cur.execute(self.sql)"], [], "ddl()",
     "CREATE TABLE t (a int)"),
    ([DDL, PG + "import io\nbuf = io.StringIO()\nprint(ddl, file=buf)\ndef ddl():\n    cur.execute(buf.getvalue())"],
     [], "ddl()", "CREATE TABLE t (a int)"),
], ids=["no-def", "sql-again-after-the-def", "run-before-the-def", "def-that-may-not-run", "def-in-a-cell-that-failed",
        "global-set-in-a-function-called-after-the-def", "decorator-returns-the-sql", "new-function-returns-the-sql",
        "metaclass-inherited-from-a-base-returns-the-sql", "global-setter-from-an-earlier-cell",
        "exec-def-in-a-function-that-may-not-run", "decorated-def-after-a-plain-one",
        "new-function-aliased-then-called", "new-function-passed-to-map", "new-function-passed-to-a-runner",
        "sql-again-in-a-later-cell", "metaclass-keyword-returns-the-sql", "conditional-global-setter",
        "class-body-keeps-the-old-text", "def-runs-a-copy-of-the-old-text",
        "global-setter-called-for-its-result", "decorator-argument-on-an-earlier-def", "old-text-read-through-globals",
        "class-body-copies-the-old-text", "print-to-a-file-copies-the-old-text"])
def test_sql_a_name_still_holds_keeps_its_card(snap, earlier, errored, code, statement):
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=errored), snapshots=(snap,))
    assert [w.statement for w in writes.sql] == [statement]


def test_a_default_that_copies_the_old_text_keeps_the_card(snap):
    """`def ddl(q=ddl)` binds the old text before the name is rebound, so `ddl()` runs it."""
    code = PG + "def ddl(q=ddl):\n    cur.execute(q)"
    writes = find_cell_writes(code="ddl()", earlier=_earlier([DDL, code]), snapshots=(snap,))
    assert {w.statement for w in writes.sql} == {"CREATE TABLE t (a int)"}


@pytest.mark.parametrize("name", ["log", "logger"])
def test_a_cursor_with_a_logger_name_still_runs_sql(snap, name):
    """A logger-named root reads as logging, but `execute` on it runs SQL."""
    code = PG + f"{name} = conn.cursor()\n{name}.execute('UPDATE suppliers SET a = 1 WHERE id = 5')"
    assert _held(code, snap)
    assert not _held(PG + f"import logging\n{name} = logging.getLogger()\n{name}.info('UPDATE t SET a = 1')", snap)


@pytest.mark.parametrize("code", [
    PG + "cur.execute('SELECT * FROM suppliers')",
    PG + "sql = 'UPDATE suppliers SET a = 1'\nprint(sql)",
    PG + "import logging\nlogging.info('DELETE FROM t WHERE a = 1')",
    PG + "from pathlib import Path\nPath('fix.sql').write_text('UPDATE t SET a = 1')",
    PG + '"""DELETE FROM suppliers WHERE 1=1"""\ncur.execute("SELECT 1")',
    PG + "unused = 'UPDATE t SET a = 1'",
    PG + "import duckdb\ncon = duckdb.connect()\ncon.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")",
    PG + "import duckdb\nduckdb.sql('CREATE TABLE t AS SELECT 1')",
    PG + "import duckdb as ddb\nddb.sql('CREATE OR REPLACE TABLE t AS SELECT 1')",
    PG + "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('CREATE TABLE t (a int)')\nc.execute('INSERT INTO t VALUES (1)')",
    PG + "import sqlite3\nwith sqlite3.connect('scratch.db') as c:\n    c.execute('DELETE FROM t')",
    PG + "from sqlalchemy import create_engine, text\ne = create_engine('sqlite:///:memory:')\nwith e.begin() as c:\n    c.execute(text('CREATE TABLE t (a int)'))",
    PG + "import sqlite3\ncon = sqlite3.connect(':memory:')\ndef q(s):\n    return con.execute(s).fetchall()\nq('CREATE TABLE t (a int)')",
    PG + "import sqlite3\nc = sqlite3.connect(':memory:')\nfor s in ['CREATE TABLE a (x int)', 'INSERT INTO a VALUES (1)']:\n    c.execute(s)",
    PG + "import sqlite3, pandas as pd\nc = sqlite3.connect(':memory:')\ndf.to_sql('t', c)",
    PG + "print('Update the chart and set the colors')",
    PG + "updates = [f\"UPDATE suppliers SET lead_time_days = {r.new} WHERE supplier_id = '{r.id}'\" for r in rows]\n"
         "print('\\n'.join(updates))",
    PG + "from pathlib import Path\nupdates = [f\"UPDATE suppliers SET a = {n} WHERE id = '{i}'\" for n, i in rows]\n"
         "Path('fix.sql').write_text(';\\n'.join(updates))",
    PG + "fixes = ['UPDATE a SET x = 1', 'UPDATE b SET y = 2']\nfor f in fixes:\n    print(f)",
    PG + "fixes = []\nfixes.append('UPDATE a SET x = 1')\nprint('\\n'.join(fixes))",
    PG + "import json\njson.dump({'sql': 'UPDATE a SET x = 1'}, open('fix.json', 'w'))",
    PG + "print(repr('DELETE FROM t WHERE id = 1'))",
    PG + "from reportlab.platypus import Paragraph\nstory = []\n"
         "story.append(Paragraph('Update reorder points and set safety stock to 14 days for S005.', style))",
    PG + "recs = ['Update the lead time for S005 and set a review date.', 'Expedite PO-1182.']\n"
         "story = [Paragraph(r, style) for r in recs]",
    PG + "pdf.multi_cell(0, 6, 'Update the safety stock and set alerts for late suppliers.')",
    PG + "pdf.cell(0, 6, 'S005 is 9 days late; update its lead time and set a new reorder point.')",
    PG + "pdf.cell(0, 6, 'Grant planners access to the dashboard.')",
    PG + "doc.add_paragraph('Insert into the next review the values from Table 2.')",
    PG + "import matplotlib.pyplot as plt\nplt.title('Delete from plan: orders where qty = 0')",
    "import duckdb\nnote = 'Attach the PDF to the email'\nprint(note)\ncon = duckdb.connect()\n"
    "con.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")",
    "import duckdb\ncon = duckdb.connect()\ncon.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")",
    "from sqlalchemy import create_engine, text\ne = create_engine('duckdb:///:memory:')\n"
    "with e.begin() as c:\n    c.execute(text('CREATE TABLE t AS SELECT 1'))",
    "from IPython.display import Markdown, display\nsql = 'UPDATE suppliers SET a = 1 WHERE id = 5'\n"
    "display(Markdown(f'```sql\\n{sql}\\n```'))",
    "from rich.console import Console\nConsole().print('DELETE FROM t WHERE id = 1')",
    # SQL only printed or saved, through loops, maps and helpers.
    PG + f"stmts = [{UPD} for s, d in fixes]\nfor i, s in enumerate(stmts, 1):\n    print(f'{{i}}. {{s}};')",
    PG + f"fixes_sql = {{s: {UPD} for s, d in fixes}}\nfor sid, sql in fixes_sql.items():\n    print(sid, sql)",
    PG + f"stmts = [{UPD} for s, d in fixes]\nfor sid, sql in zip(ids, stmts):\n    print(sid, sql)",
    PG + "stmts = list(map(lambda r: f\"UPDATE suppliers SET a = {r[1]} WHERE id = '{r[0]}'\", fixes))\n"
         "print('\\n'.join(stmts))",
    PG + f"def build_fix(s, d):\n    return {UPD}\nprint(build_fix('S005', 21))",
    PG + f"import pandas as pd\nstmts = [{UPD} for s, d in fixes]\n"
         "pd.DataFrame({'statement': stmts}).to_csv('proposed_fixes.csv', index=False)",
    PG + "import csv\nwith open('fixes.csv', 'w', newline='') as f:\n    w = csv.writer(f)\n"
         f"    for s, d in fixes:\n        w.writerow([s, {UPD}])",
    PG + "import pandas as pd\ndf = pd.DataFrame(fixes, columns=['s', 'd'])\n"
         "df['fix_sql'] = df.apply(lambda r: f\"UPDATE suppliers SET a = {r.d} WHERE id = '{r.s}'\", axis=1)\n"
         "df.to_csv('fixes.csv', index=False)",
    PG + "import textwrap\nsql = 'UPDATE suppliers SET a = 1 WHERE id = 5'\nprint(textwrap.indent(sql, '    '))",
    PG + "import html\nsql = \"UPDATE suppliers SET a = 1 WHERE id = 'S005'\"\n"
         "open('report.html', 'w').write('<pre>' + html.escape(sql) + '</pre>')",
    PG + "q = 'SELECT * FROM orders'\nq += \" WHERE id = 'A1'\"\nprint(q)\nstmts = []\n"
         "stmts.append('UPDATE t SET a = 1 WHERE id = 2')\nprint(stmts)\nstmts = ['SELECT 1']\nfor s in stmts:\n    cur.execute(s)",
    # Report prose in a conversation with no data connection.
    "story.append(Paragraph('Merge the two supplier lists using the supplier ID.', style))",
    "doc.add_paragraph('Insert the table of lead times below the summary.')",
    "slide.placeholders[1].text = 'Merge duplicate SKUs using the master list'",
    "ax.set_title('Drop index funds below 2% weight')",
    "text = '''Supplier S005 is 9 days late on average.\nDelete orders where the quantity is zero.\n"
    "Review the plan on Friday.'''\nstory.append(Paragraph(text, style))",
    "import markdown\nmd = '## Next steps\\n\\nDelete orders where the quantity is zero.\\n\\nReview S005.'\n"
    "open('r.html', 'w').write(markdown.markdown(md))",
    "from email.message import EmailMessage\nm = EmailMessage()\nm.set_content('Hi Dana,\\nDelete rows where qty is 0 before Friday.\\nThanks')",
], ids=["select", "printed", "logged", "written-to-file", "docstring", "unused-name", "duckdb-csv",
        "duckdb-module", "duckdb-alias", "sqlite-memory", "sqlite-file", "sqlalchemy-sqlite",
        "local-helper", "local-loop", "local-to_sql", "prose", "list-comprehension-printed",
        "list-comprehension-saved", "named-list-printed", "appended-then-printed", "json-dump",
        "repr-printed", "paragraph-prose", "paragraph-list-prose", "multi-cell-prose",
        "semicolon-prose", "grant-prose", "insert-prose", "delete-prose", "attach-prose",
        "duckdb-csv-unconnected", "duckdb-sqlalchemy", "markdown-shown", "console-print",
        "enumerate-printed", "dict-items-printed", "zip-printed", "map-lambda-printed",
        "same-cell-builder-printed", "dataframe-to-csv", "csv-writerow", "apply-column-to-csv",
        "textwrap-indent-printed", "html-escape-written", "name-bound-again-runs-a-select",
        "merge-paragraph-unconnected", "insert-paragraph-unconnected", "slide-text-unconnected",
        "chart-title-unconnected", "multi-line-paragraph", "markdown-page", "email-body"])
def test_cells_that_change_no_database(code, snap):
    assert not _held(code, snap)


PAGE = "<script>\\nfunction reset() {\\n  delete params.page;\\n}\\n</script>"


@pytest.mark.parametrize("code", [
    f"from jinja2 import Template\nopen('late.html', 'w').write(Template('{PAGE}<h1>{{{{ t }}}}</h1>').render(t='Late'))",
    f"from weasyprint import HTML\nHTML(string='{PAGE}').write_pdf('r.pdf')",
    f"from bs4 import BeautifulSoup\nsoup = BeautifulSoup('{PAGE}', 'html.parser')",
    f"async def render():\n    await page.set_content('{PAGE}')\n    await page.pdf(path='r.pdf')",
], ids=["jinja2", "weasyprint", "beautifulsoup", "playwright"])
def test_an_html_page_whose_script_deletes_a_key_raises_no_card(code, snap):
    """JavaScript's `delete params.page` on a line of its own is not SQL."""
    assert not _held(code, snap)


DUCK_CSV = "import duckdb\ncon = duckdb.connect()\ncon.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")"


@pytest.mark.parametrize("note", [
    "Attach", "attach", "Attach: Q3 supplier report.pdf", "\nattach(handler);\n", "Attach 2 files",
    "Attach 'report.pdf' and send it to Dana.", "attach (optional) the raw export", "Attach - the PDF",
    "Attach #3", "Attach @dana", "Attach {name} to the ticket", "attach $FILE to it",
])
def test_the_word_attach_in_the_pad_keeps_duckdb_local(note, snap):
    assert not _held(DUCK_CSV, snap, earlier=(f"note = {note!r}\nprint(note)",))


@pytest.mark.parametrize("attach, held", [
    ("ATTACH ':memory:' AS m", False),
    ("ATTACH 'other.duckdb' AS o", False),
    ("ATTACH 'local.db' AS l (TYPE sqlite)", False),
    ("ATTACH DATABASE 'data/scratch.db' AS s", False),
    ("ATTACH 'sqlite:local.db' AS l", False),
    ("ATTACH 'postgres:dbname=prod' AS pg", True),
    ("ATTACH 'dbname=prod host=db' AS pg (TYPE postgres)", True),
    ("ATTACH '' AS my (TYPE mysql)", True),
    ("attach 'md:prod' as m", True),
    ("ATTACH 's3://bucket/x.duckdb' AS r", True),
])
def test_attaching_a_database_in_the_process_keeps_the_handle_local(attach, held, snap):
    """An in-memory database, a local file or a SQLite one opens in the pad's
    own process, as `duckdb.connect` on one does."""
    code = f"import duckdb\ncon = duckdb.connect()\ncon.execute({attach!r})\ncon.execute('DELETE FROM x.t')"
    assert _held(code, snap) is held
    built = "import duckdb, os\ncon = duckdb.connect()\ncon.execute(f\"ATTACH '{os.environ['DB']}' AS x\")\n"
    assert _held(built + "con.execute('DELETE FROM x.t')", snap), "a target picked at run time counts"


# ── Where a string goes decides how it reads ──────────────────────────────
#
# A SQL runner runs a statement whatever its case or closing period. A
# report, a template or a function the check can't follow may get English,
# so only there does sentence case or a period make a string prose.

@pytest.mark.parametrize("sql", [
    "delete suppliers",
    "Delete suppliers where id = 7",
    "Drop view v",
    "Drop index i",
    "Drop database d",
    "(SELECT 1)\nDELETE FROM suppliers",
    "Delete from suppliers",
    "Truncate suppliers",
    "Update suppliers set lead_time_days = 21 where id = 'S005'.",
])
def test_a_runner_runs_a_statement_whatever_its_case(sql, snap):
    """SQL Server and Oracle run `delete suppliers`; each of these runs as written."""
    assert write_statements(sql) == (), "as prose, it reads as English"
    assert write_statements(sql, prose=False)
    assert _held(PG + f"cur.execute({sql!r})", snap)


@pytest.mark.parametrize("code, earlier", [
    (PG + "q = 'Delete from suppliers'\ncur.execute(q)", ()),
    ("cur.execute(q)", (PG + "q = 'Truncate suppliers'\nprint(q)",)),
    (PG + "from sqlalchemy import text\nwith engine.begin() as c:\n    c.execute(text('Drop view v'))", ()),
    (PG + "import pandas as pd\npd.read_sql('Delete suppliers where id = 7', engine)", ()),
    (PG + "cur.execute(query='Delete from suppliers')", ()),
    (PG + "list(map(cur.execute, ['Delete from a', 'Truncate b']))", ()),
    (PG + "for s in ['Delete from a', 'Truncate b']:\n    cur.execute(s)", ()),
    (PG + "q = 'Delete from suppliers'\ndoc.add_paragraph(q)\nif ready:\n    cur.execute(q)", ()),
    (PG + "def run(q):\n    cur.execute(q)\nrun('Delete from suppliers')", ()),
    ("run('Delete from suppliers')", (PG + "def run(q):\n    cur.execute(q)\n",)),
], ids=["name", "earlier-cell-name", "sqlalchemy-text", "read_sql", "query-keyword", "map-execute",
        "loop-execute", "report-then-execute", "pad-helper", "earlier-helper"])
def test_a_sentence_case_statement_a_runner_gets_is_held(code, earlier, snap):
    """A use that runs the string decides, even after one that only shows it."""
    assert _held(code, snap, earlier=earlier)


def test_a_sentence_case_attach_a_runner_gets_reaches_outside_the_process(snap):
    duck = "import duckdb\ncon = duckdb.connect()\n"
    attach = "\"Attach 'postgres:dbname=x host=y' AS pg\""
    assert _held(duck + f"con.execute({attach})\ncon.execute('DELETE FROM pg.suppliers')", snap)
    assert _held(duck + f"q = {attach}\ncon.execute(q)\ncon.execute('DELETE FROM pg.suppliers')", snap)
    assert not _held(duck + f"pdf.cell(0, 6, {attach})\ncon.execute('DELETE FROM t')", snap), (
        "the same words in a report keep the handle local"
    )
    assert not _held(duck + "con.execute(\"Attach ':memory:' AS m\")\ncon.execute('DELETE FROM m.t')", snap)


@pytest.mark.parametrize("code", [
    PG + "story.append(Paragraph('Merge the two supplier lists using the supplier ID.', style))",
    PG + "doc.add_paragraph('Insert the table of lead times below the summary.')",
    PG + "story.append(Paragraph('Delete orders where the quantity is zero.', style))",
    PG + "story.append(Paragraph('Truncate labels', style))",
    PG + "pdf.cell(0, 6, 'Truncate labels')",
    PG + "q = 'Delete orders where the quantity is zero.'\nstory.append(Paragraph(q, style))",
    PG + f"from weasyprint import HTML\nHTML(string='{PAGE}').write_pdf('r.pdf')",
    PG + "import markdown\nmd = '## Next steps\\n\\nDelete orders where the quantity is zero.'\n"
         "open('r.html', 'w').write(markdown.markdown(md))",
    PG + "from email.message import EmailMessage\nm = EmailMessage()\n"
         "m.set_content('Hi Dana,\\nDelete rows where qty is 0 before Friday.\\nThanks')",
    PG + "cur.execute('SELECT * FROM notes WHERE body = %s', ('Delete orders where the quantity is zero.',))",
], ids=["merge-paragraph", "insert-add-paragraph", "delete-paragraph", "truncate-paragraph", "truncate-cell",
        "named-paragraph", "html-script", "markdown", "email", "execute-parameter"])
def test_prose_a_report_gets_stays_free_beside_a_connection(code, snap):
    """Sentence case and a closing period still read as English where the
    string goes to a report, a page, an email or an execute's parameters."""
    assert not _held(code, snap)


def test_a_statement_name_bound_again_shows_only_what_runs(snap):
    code = PG + "q = 'SELECT * FROM orders'\nq += \" WHERE id = 'A1'\"\ncur.execute(q)\nq = 'DELETE FROM orders'\ncur.execute(q)"
    assert set(_statements(code, snap)) == {"DELETE FROM orders"}


def test_a_long_concatenation_does_not_exhaust_recursion(snap):
    code = "html = " + " + ".join(f"'<td>{i}</td>'" for i in range(3000)) + "\nprint(html)"
    # A parser too shallow for it holds the cell, since the pad may run another Python.
    assert _held(code, snap) is not _parses(code)


def test_a_concatenation_is_read_once(snap, monkeypatch):
    """Each link of a `+` chain is read once, not once per enclosing link."""
    from anton.core.utils import write_check

    calls = 0
    read = write_check._sql_text

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return read(*args, **kwargs)

    monkeypatch.setattr(write_check, "_sql_text", counting)
    terms = 2000
    code = "html = " + " + ".join(f"'<td>{i}</td>'" for i in range(terms)) + "\nprint(html)"
    assert not _held(code, snap)
    assert calls < 2 * terms


@pytest.mark.parametrize("run", ["exec(compile(script, 'job.py', 'exec'))", "exec(script)"])
def test_a_long_sum_in_a_script_exec_runs_is_not_walked_up_from_each_part(run, snap, monkeypatch):
    """The check looks for a binding of the exec and compile the run calls
    (`_Reader.bound_aside`). It finds the scope only of a node that binds
    the name, so a script with a `+` chain of 3,000 parts isn't walked up
    from each part to its top."""
    from anton.core.utils import write_check

    calls = 0
    scope_of = write_check._Cell.scope_of

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return scope_of(*args, **kwargs)

    monkeypatch.setattr(write_check._Cell, "scope_of", counting)
    script = "out = 'x'" + " + 'a'" * 3000 + "\nprint(out)\n"
    writes = find_cell_writes(code=f"script = {script!r}\n{run}", earlier=(), snapshots=(snap,), swaps=True)
    assert not writes.needs_approval() and writes.run_code is not None
    assert calls < 1000


@pytest.mark.parametrize("item", ["UPDATE t SET a = {i} WHERE id = {i}", "Delete orders where the quantity is {i}."])
def test_each_read_of_a_list_is_read_once(item, snap, monkeypatch):
    """Each value appended to a list asks what every read of the list holds,
    so each read is answered once per check, not once per value."""
    from anton.core.utils import write_check

    calls = 0
    bindings = write_check._Reader.bindings_of

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return bindings(*args, **kwargs)

    monkeypatch.setattr(write_check._Reader, "bindings_of", counting)
    items = 300
    code = "recs = []\n" + "".join(f"recs.append({item.format(i=i)!r})\n" for i in range(items))
    assert not _held(code + "for r in recs:\n    print(r)\n", snap)
    assert calls < 10 * items


def test_an_earlier_cell_is_parsed_once_across_checks(snap, monkeypatch):
    """Every check reads all the earlier cells, but parses each one only the first time."""
    from anton.core.utils import write_check

    monkeypatch.setattr(write_check, "_EARLIER_CELLS", write_check._EarlierCells(budget=1_000_000))
    parsed: list[str] = []
    parse = write_check._parse

    def counting(code: str):
        parsed.append(code)
        return parse(code)

    monkeypatch.setattr(write_check, "_parse", counting)
    earlier = tuple(f"from os import remove as rm{i}" for i in range(50))
    assert _held("rm0('report.pdf')", snap, earlier=earlier)
    assert len(parsed) == 51
    parsed.clear()
    assert _held("rm7('report.pdf')", snap, earlier=earlier)
    assert parsed == ["rm7('report.pdf')"], "a later check parses only its own cell"


def test_checks_that_enter_new_contexts_add_nothing_to_what_the_cached_cells_read(snap, monkeypatch):
    """A cached earlier cell keeps what it read of each block for the
    names it binds, keyed by its own withs and calls alone: a later check
    whose own cell enters a context no cell binds reads the same keys, so
    what the cache holds stays the same size from check to check."""
    from anton.core.utils import write_check

    monkeypatch.setattr(write_check, "_EARLIER_CELLS", write_check._EarlierCells(budget=1_000_000))
    earlier = ("exec(open('helpers.py').read())", *(
        f"if {i} % 2:\n    push{i} = print\nelse:\n    push{i} = len\n"
        f"try:\n    w{i} = 1\nexcept Exception:\n    w{i} = 2"
        for i in range(20)
    ))

    def kept() -> int:
        return sum(len(c.cell._first_sure) for c in write_check._EARLIER_CELLS._cells.values() if c.cell is not None)

    sizes = []
    for j in range(5):
        code = f"with ctx{j}:\n    pass\n" + "\n".join(f"push{i}(1)" for i in range(20))
        find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
        sizes.append(kept())
    assert sizes[0] > 0 and len(set(sizes)) == 1


def test_the_earlier_cell_cache_keys_a_cell_by_its_place_and_keeps_to_its_budget():
    from anton.core.utils.write_check import _EarlierCells

    cache = _EarlierCells(budget=12, idle=0.0)
    first = cache.get(code="a = 1", index=0)
    assert cache.get(code="a = 1", index=0) is first
    moved = cache.get(code="a = 1", index=1)
    assert moved is not first and (first.index, moved.index) == (0, 1)
    # 15 characters against a budget of 12, every cell idle: the cell read
    # least recently goes.
    cache.get(code="b = 2", index=2)
    assert cache.get(code="a = 1", index=0) is not first
    assert cache.get(code="def (", index=0) is None, "a cell that doesn't parse is skipped"


def test_a_history_past_the_cache_budget_keeps_the_cells_it_cached(snap, monkeypatch):
    """Each check reads the cells in order, so the cells it cached stay
    while checks still read them, rather than each new one pushing out the
    one the next check reads first."""
    from anton.core.utils import write_check

    earlier = tuple(f"from os import remove as rm{i:02d}" for i in range(50))
    monkeypatch.setattr(write_check, "_EARLIER_CELLS", write_check._EarlierCells(budget=len(earlier[0]) * 20))
    parsed: list[str] = []
    parse = write_check._parse

    def counting(code: str):
        parsed.append(code)
        return parse(code)

    monkeypatch.setattr(write_check, "_parse", counting)
    assert _held("rm00('report.pdf')", snap, earlier=earlier)
    first = len(parsed)
    parsed.clear()
    assert _held("rm07('report.pdf')", snap, earlier=earlier)
    assert first == 51 and len(parsed) == 31, "the 20 cells that fit stay cached"


# ── Files ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("code", [
    "import os\nos.remove('report.pdf')",
    "import os\nos.unlink('./report.pdf')",
    "import os\nos.rename('report.pdf', 'old.pdf')",
    "import shutil\nshutil.move('report.pdf', 'archive/report.pdf')",
    "from pathlib import Path\nPath('report.pdf').unlink()",
    "from pathlib import Path\nPath('report.pdf').rename('old.pdf')",
    "from pathlib import Path\npdf = next(Path('.').glob('*.pdf'))\npdf.rename(pdf.with_name('old.pdf'))",
    "from pathlib import Path\nsorted(Path('.').glob('*.pdf'))[0].rename('old.pdf')",
    "from pathlib import Path\n[p for p in Path('.').glob('*.pdf')][0].replace('old.pdf')",
    "from pathlib import Path\nPath('report.pdf').rename(target='old.pdf')",
    "import glob, os\nfor f in glob.glob('*.pdf'):\n    os.remove(f)",
    "import glob, os\nlist(map(os.remove, glob.glob('*.pdf')))",
    "import os\nfor f in os.listdir('.'):\n    os.remove(f)",
    "import os\nos.remove(os.path.abspath('report.pdf'))",
    "import shutil\nshutil.rmtree('output')",
    "import shutil\nshutil.rmtree('.')",
    "import os, shutil\nshutil.rmtree(os.getcwd())",
    "import shutil\nshutil.rmtree('.git')",
    "import shutil\nshutil.rmtree('.anton/artifacts/dash')",
    "import os\nos.rmdir('output')",
    "import subprocess\nsubprocess.run(['rm', '-f', 'report.pdf'])",
    "import os\nos.system('mv report.pdf old.pdf')",
    "import os as o\no.remove('report.pdf')",
    "from shutil import rmtree\nrmtree('output')",
    "import os\nos.remove(os.environ['SOME_PATH'])",
    "import os\nos.chdir('docs')\nos.remove('a.pdf')",
    "import os\ndef drop(p):\n    os.remove(p)\ndrop('report.pdf')",
    "import os\nos.remove('.anton/memory/notes.md')",
    "import os\ndrop = lambda p: os.remove(p)\ndrop('report.pdf')",
    "import os\ndef drop(p='report.pdf'):\n    os.remove(p)\ndrop()",
], ids=["os.remove", "os.unlink", "os.rename", "shutil.move", "Path.unlink", "Path.rename",
        "next-glob", "sorted-glob", "comprehension", "target-kw", "glob-loop", "map", "listdir",
        "absolute", "rmtree-folder", "rmtree-root", "rmtree-cwd", "rmtree-git", "artifact", "rmdir",
        "subprocess-rm", "os.system-mv", "aliased-os", "from-import", "env-path", "after-chdir",
        "helper-param", "anton-host-files", "lambda-param", "helper-default"])
def test_cells_that_delete_or_rename_existing_files(code, snap):
    assert _held(code, snap)


@pytest.mark.parametrize("code", [
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ndf = df.rename(columns={'a': 'b'})",
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ns = df['qty'].rename('quantity')",
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ndf['site'] = df['site'].replace({'A': 'B'})",
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ndf = df.rename(str.lower, axis=1)",
    "name = 'report.pdf'.replace('.pdf', '.txt')",
    "open('summary2.md.tmp', 'w').write('x')\nimport os\nos.replace('summary2.md.tmp', 'summary2.md')",
    "import tempfile, os\ntmp = tempfile.NamedTemporaryFile(delete=False)\nos.remove(tmp.name)",
    "import tempfile, os\nfd, p = tempfile.mkstemp()\nos.remove(p)",
    "import tempfile, os, shutil\nwith tempfile.TemporaryDirectory() as d:\n    os.remove(os.path.join(d, 'x'))",
    "import os\nos.remove('/tmp/scratch.csv')",
    "import os\nos.remove(os.path.join('output', 'chart_tmp.png'))",
    "from pathlib import Path\n(Path('output') / 'chart_tmp.png').unlink()",
    "import shutil\nshutil.move('chart.png', 'output')",
    "import os\nos.remove('chart.png')",
    "import os\ndef write_atomic(path, text):\n    tmp = path + '.tmp'\n    open(tmp, 'w').write(text)\n    os.replace(tmp, path)\nwrite_atomic('lead_times.md', 's')",
    "import os\nfor f in os.listdir('pages_tmp'):\n    os.remove(os.path.join('pages_tmp', f))",
    "open('new_summary.md', 'w').write('x')",
    "from pathlib import Path\np = Path.cwd() / ('beat-' + TOKEN + '.json')\ntmp = p.with_suffix('.tmp')\ntmp.write_text('x')\ntmp.replace(p)",
    "import os\nown = 'move-in-' + str(os.getpid())\nopen(own, 'w').close()\nfor path in (own, own + '.moved'):\n    os.remove(path)",
    "import os\nown = []\nfor i in range(3):\n    own.append(f'part_{i}.csv')\n    open(own[-1], 'w').write('x')\nfor p in own:\n    os.remove(p)",
    "import os\nos.makedirs('.anton/skill_drafts/new', exist_ok=True)\n"
    "open('.anton/skill_drafts/new/SKILL.md.tmp', 'w').write('x')\n"
    "os.replace('.anton/skill_drafts/new/SKILL.md.tmp', '.anton/skill_drafts/new/SKILL.md')",
    "import os\nos.makedirs('.anton/artifacts/new', exist_ok=True)\n"
    "open('.anton/artifacts/new/data.json.tmp', 'w').write('x')\n"
    "os.replace('.anton/artifacts/new/data.json.tmp', '.anton/artifacts/new/data.json')",
    "import os\nos.system('rm -f part_0.csv part_1.csv > summary.md 2>&1')",
    "import subprocess\nsubprocess.run(['ls', '-la'])\nsubprocess.run(f'echo {TOKEN}', shell=True)",
    "from pathlib import Path\nfor p in Path('.').rglob('*.partial'):\n    p.unlink()",
    "import os\ndef add(acc, name):\n    acc.append(name)\nown = []\nadd(own, 'part_0.csv')\n"
    "open('part_0.csv', 'w').write('x')\nfor p in own:\n    os.remove(p)",
    "import subprocess, sys\nsubprocess.run('ls -la'.split())\nsubprocess.run(['bash'], input='echo hi', text=True)\n"
    "subprocess.run([sys.executable, '-m', 'pip', 'install', 'x'])",
], ids=["df-rename-columns", "series-rename", "series-replace", "df-rename-callable", "str-replace",
        "temp-renamed-into-place", "tempfile-name", "mkstemp", "tempdir", "outside-project",
        "new-file-in-existing-folder", "new-path-in-existing-folder", "move-into-folder",
        "new-file", "helper-temp-file", "cleanup-new-folder", "new-summary",
        "with-suffix-temp", "tuple-loop-cleanup", "own-list-cleanup", "own-skill-draft",
        "artifact-temp-renamed", "shell-rm-new-files", "other-commands", "rglob-own-files",
        "own-list-filled-by-a-helper", "commands-that-delete-nothing"])
def test_cells_that_change_no_existing_file(code, snap):
    assert not _held(code, snap)


@pytest.mark.parametrize("code", [
    "open('summary.md', 'w').write('new')",
    "import os\nos.remove('summary.md')\nopen('summary.md', 'w').write('new')",
    "from pathlib import Path\nout = Path('summary.md')\nout.unlink(missing_ok=True)\nout.write_text('new')",
    "import os\nopen('summary.md.tmp', 'w').write('x')\nos.replace('summary.md.tmp', 'summary.md')",
    "import os\nif os.path.exists('summary.md'):\n    os.remove('summary.md')\nwith open('summary.md', 'w') as f:\n    f.write('new')",
    "import os\nos.remove('summary.md')\nos.replace('summary.md.tmp', 'summary.md')",
], ids=["open-w", "delete-then-write", "unlink-then-write-text", "temp-renamed-onto-it", "exists-remove-write",
        "delete-then-replace"])
def test_an_overwrite_of_a_file_the_turn_began_with_is_held_and_named_once(code, snap):
    """A delete that a write always follows is the overwrite, and the write
    after it names the same file, so the card names it once."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert writes.needs_approval()
    assert [(c.action, c.paths) for c in writes.held_files] == [("overwrite", ("summary.md",))]
    assert "This step would overwrite:\n\n```\nsummary.md\n```" in _card_prompt(writes)


# ── Overwrites ────────────────────────────────────────────────────────────

@pytest.fixture
def office(tmp_path: Path, monkeypatch):
    """A project of the files an analyst's turn rewrites."""
    for rel in ("stock.csv", "orders.parquet", "budget.xlsx", "memo.docx", "deck.pptx", "chart.png",
                "log.txt", "warehouse.db", "analytics.duckdb", "docs/a.pdf",
                ".anton/artifacts/dash/index.html", ".anton/skill_drafts/weekly/SKILL.md"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    return snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)


def _changes(code: str, snapshot, *, earlier=()) -> list[tuple[str, tuple[str, ...], bool]]:
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snapshot,))
    return [(c.action, c.paths, c.held) for c in writes.files]


PD = "import pandas as pd\ndf = pd.read_csv('stock.csv')\n"


@pytest.mark.parametrize("code, path", [
    ("open('stock.csv', 'w').write('x')", "stock.csv"),
    ("open('stock.csv', 'w+').write('x')", "stock.csv"),
    ("open('stock.csv', 'wb').write(b'x')", "stock.csv"),
    ("open('stock.csv', 'r+').write('x')", "stock.csv"),
    ("open('stock.csv', mode='rb+').write(b'x')", "stock.csv"),
    ("open(file='stock.csv', mode='w').write('x')", "stock.csv"),
    ("with open('stock.csv', 'w', newline='') as f:\n    f.write('x')", "stock.csv"),
    ("from pathlib import Path\nPath('stock.csv').write_text('x')", "stock.csv"),
    ("from pathlib import Path\nPath('chart.png').write_bytes(b'x')", "chart.png"),
    ("from pathlib import Path\nwith Path('stock.csv').open('w') as f:\n    f.write('x')", "stock.csv"),
    (PD + "df.to_csv('stock.csv', index=False)", "stock.csv"),
    (PD + "df.to_csv(path_or_buf='stock.csv')", "stock.csv"),
    (PD + "df.to_excel('budget.xlsx', sheet_name='Q3')", "budget.xlsx"),
    (PD + "df.to_parquet('orders.parquet')", "orders.parquet"),
    (PD + "df.to_json('log.txt', orient='records')", "log.txt"),
    (PD + "df.to_feather('orders.parquet')", "orders.parquet"),
    (PD + "df.to_pickle('log.txt')", "log.txt"),
    (PD + "df.to_html('log.txt')", "log.txt"),
    (PD + "with pd.ExcelWriter('budget.xlsx') as w:\n    df.to_excel(w, sheet_name='A')", "budget.xlsx"),
    ("import matplotlib.pyplot as plt\nplt.savefig('chart.png', dpi=150)", "chart.png"),
    ("import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nfig.savefig(fname='chart.png')", "chart.png"),
    ("import shutil\nshutil.copy('docs/a.pdf', 'chart.png')", "chart.png"),
    ("import shutil\nshutil.copy2('docs/a.pdf', 'chart.png')", "chart.png"),
    ("import shutil\nshutil.copyfile('docs/a.pdf', 'chart.png')", "chart.png"),
    ("import os\nos.replace('new.csv', 'stock.csv')", "stock.csv"),
    ("import os\nos.rename('new.csv', 'stock.csv')", "stock.csv"),
    ("import shutil\nshutil.move('new.csv', 'stock.csv')", "stock.csv"),
    ("import json\njson.dump({'a': 1}, open('log.txt', 'w'))", "log.txt"),
    ("import pickle\nwith open('log.txt', 'wb') as f:\n    pickle.dump({'a': 1}, f)", "log.txt"),
    ("import openpyxl\nwb = openpyxl.load_workbook('budget.xlsx')\nwb['A']['B2'] = 7\nwb.save('budget.xlsx')", "budget.xlsx"),
    ("from docx import Document\nd = Document('memo.docx')\nd.add_paragraph('x')\nd.save('memo.docx')", "memo.docx"),
    ("from pptx import Presentation\np = Presentation('deck.pptx')\np.save('deck.pptx')", "deck.pptx"),
    ("import glob, pandas as pd\nfor f in glob.glob('*.csv'):\n    pd.read_csv(f).dropna().to_csv(f, index=False)",
     "stock.csv"),
    ("import os\nos.chdir('docs')\nopen('a.pdf', 'wb').write(b'x')", "docs/a.pdf"),
], ids=["w", "w+", "wb", "r+", "rb+-keyword", "file-keyword", "with-open", "write_text", "write_bytes",
        "path-open", "to_csv", "to_csv-keyword", "to_excel", "to_parquet", "to_json", "to_feather", "to_pickle",
        "to_html", "excel-writer", "savefig", "fig-savefig-keyword", "copy", "copy2", "copyfile", "replace-onto",
        "rename-onto", "move-onto", "json-dump", "pickle-dump",
        "openpyxl-save", "docx-save", "pptx-save", "glob-rewrite-in-place", "after-chdir"])
def test_every_write_that_replaces_a_file_the_turn_began_with_is_held(code, path, office):
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(office,))
    assert ("overwrite", (path,)) in [(c.action, c.paths) for c in writes.held_files]
    assert f"This step would overwrite:\n\n```\n{path}\n```" in _card_prompt(writes)


@pytest.mark.parametrize("code", [
    "open('log.txt', 'a').write('x')",
    "open('log.txt', 'a+').write('x')",
    "open('log.txt', 'ab').write(b'x')",
    "from pathlib import Path\nwith Path('log.txt').open('a') as f:\n    f.write('x')",
    PD.replace("stock.csv", "log.txt") + "df.to_csv('log.txt', mode='a', header=False)",
    PD + "with pd.ExcelWriter('budget.xlsx', mode='a', if_sheet_exists='new') as w:\n    df.to_excel(w)",
], ids=["a", "a+", "ab", "path-open-a", "to_csv-append", "excel-writer-append"])
def test_an_append_is_reported_but_not_held(code, office):
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(office,))
    assert not writes.needs_approval()
    assert [(c.action, c.held) for c in writes.files] == [("append", False)]


def test_an_exclusive_create_is_no_overwrite(office):
    """`x` fails on a file that exists, so it can't replace one."""
    assert _changes("open('stock.csv', 'x').write('x')", office) == []


@pytest.mark.parametrize("code, path", [
    ("open('.anton/artifacts/dash/index.html', 'w').write('<h1>v2</h1>')", ".anton/artifacts/dash/index.html"),
    ("from pathlib import Path\nPath('.anton/skill_drafts/weekly/SKILL.md').write_text('v2')",
     ".anton/skill_drafts/weekly/SKILL.md"),
    ("import os\nopen('.anton/artifacts/dash/index.html.tmp', 'w').write('v2')\n"
     "os.replace('.anton/artifacts/dash/index.html.tmp', '.anton/artifacts/dash/index.html')",
     ".anton/artifacts/dash/index.html"),
], ids=["artifact", "skill-draft", "artifact-temp-renamed-into-place"])
def test_an_overwrite_under_the_agents_folders_is_not_held(code, path, office):
    assert _changes(code, office) == [("overwrite", (path,), False)]


def test_the_clis_output_folder_is_one_of_the_agents_folders(tmp_path, monkeypatch):
    """`.anton/output` holds what the CLI makes when it has no artifacts: a
    rewrite there is the agent's own, and a delete is still held."""
    (tmp_path / ".anton" / "output").mkdir(parents=True)
    (tmp_path / ".anton" / "output" / "q3.html").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert _changes("open('.anton/output/q3.html', 'w').write('v2')", snap) == [
        ("overwrite", (".anton/output/q3.html",), False)
    ]
    assert _files("import os\nos.remove('.anton/output/q3.html')", (snap,)) == [("delete", (".anton/output/q3.html",))]


def test_the_artifact_staging_folder_is_one_of_the_agents_folders(tmp_path, monkeypatch):
    """A cloud turn creates new artifacts in `.anton/artifact-staging`: writing
    a new one is no overwrite, rewriting one an earlier turn left is the
    agent's own, and a delete is still held."""
    folder = tmp_path / ".anton" / "artifact-staging" / "sales-1"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("v1")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)

    assert _changes("open('.anton/artifact-staging/new-2/index.html', 'w').write('v1')", snap) == []
    assert _changes("open('.anton/artifact-staging/sales-1/index.html', 'w').write('v2')", snap) == [
        ("overwrite", (".anton/artifact-staging/sales-1/index.html",), False)
    ]
    assert _files("import os\nos.remove('.anton/artifact-staging/sales-1/index.html')", (snap,)) == [
        ("delete", (".anton/artifact-staging/sales-1/index.html",))
    ]


@pytest.mark.parametrize("earlier, code, path", [
    ("open('log.txt', 'w').write('first')", "open('log.txt', 'w').write('second')", "log.txt"),
    ("import matplotlib.pyplot as plt\nplt.savefig('chart.png')", "import matplotlib.pyplot as plt\nplt.savefig('chart.png')",
     "chart.png"),
    ("def save(df, name):\n    df.to_csv(name, index=False)\nsave(df, 'stock.csv')",
     PD + "df.to_csv('stock.csv', index=False)", "stock.csv"),
    ("import os\nopen('stock.csv.tmp', 'w').write('x')\nos.replace('stock.csv.tmp', 'stock.csv')",
     "import os\nopen('stock.csv.tmp', 'w').write('y')\nos.replace('stock.csv.tmp', 'stock.csv')", "stock.csv"),
    ("import sqlite3\nc = sqlite3.connect('warehouse.db')\nc.execute('CREATE TABLE t (a int)')",
     "import sqlite3\nc = sqlite3.connect('warehouse.db')\nc.execute('INSERT INTO t VALUES (1)')", "warehouse.db"),
], ids=["open", "savefig", "earlier-helper-called-earlier", "temp-renamed-into-place", "database"])
def test_rewriting_a_file_an_earlier_cell_wrote_is_not_held(earlier, code, path, office):
    """The earlier cell ran in an earlier turn, so the file is in this turn's snapshot."""
    assert _changes(code, office, earlier=(earlier,)) == [("overwrite", (path,), False)]
    assert _changes(code, office) == [("overwrite", (path,), True)], "with no earlier cell it is held"


@pytest.mark.parametrize("earlier", [
    "import pandas as pd\ndf = pd.read_csv('stock.csv')",
    "open('stock.csv', 'a').write('x')",
    "def save(df, name):\n    df.to_csv(name, index=False)",
], ids=["only-read", "only-appended", "helper-not-called-earlier"])
def test_a_file_an_earlier_cell_did_not_write_is_still_held(earlier, office):
    """The last: the earlier cells' writes are read against the earlier
    cells alone, so this cell's own call doesn't make the file the agent's."""
    code = "save(df, 'stock.csv')" if "def save" in earlier else PD + "df.to_csv('stock.csv')"
    assert ("overwrite", ("stock.csv",), True) in _changes(code, office, earlier=(earlier,))


@pytest.mark.parametrize("earlier", [
    ("def save():\n    df.to_csv('stock.csv')",),
    ("save = lambda: df.to_csv('stock.csv')",),
    ("def save():\n    df.to_csv('stock.csv')\ndef report():\n    save()",),
    ("if False:\n    df.to_csv('stock.csv')",),
    ("if 0:\n    df.to_csv('stock.csv')",),
    ("while False:\n    df.to_csv('stock.csv')",),
    ("if True:\n    pass\nelse:\n    df.to_csv('stock.csv')",),
    ("def save():\n    df.to_csv('log.txt')\nsave()", "def save():\n    df.to_csv('stock.csv')"),
], ids=["uncalled-def", "uncalled-lambda", "called-only-by-an-uncalled-def", "if-false", "if-0", "while-false",
        "else-of-if-true", "def-redefined-after-the-call"])
def test_a_write_that_never_ran_in_an_earlier_cell_leaves_the_file_held(earlier, office):
    """The earlier cells are read as code, not as what ran: a write in a
    function no cell calls, or in a branch that never runs, never touched
    the user's stock.csv, so rewriting it still waits for approval."""
    assert _changes(PD + "df.to_csv('stock.csv')", office, earlier=earlier) == [("overwrite", ("stock.csv",), True)]


@pytest.mark.parametrize("earlier", [
    ("def save():\n    df.to_csv('stock.csv')\nsave()",),
    ("def save():\n    df.to_csv('stock.csv')", "save()"),
    ("save = lambda: df.to_csv('stock.csv')\nsave()",),
    ("def save():\n    df.to_csv('stock.csv')\ndef report():\n    save()\nreport()",),
    ("def save():\n    df.to_csv('stock.csv')\nif ready:\n    save()",),
    ("class Store:\n    def save(self):\n        df.to_csv('stock.csv')\nStore().save()",),
], ids=["called-in-its-cell", "called-in-a-later-cell", "called-lambda", "called-through-another-function",
        "called-under-an-if", "called-method"])
def test_a_write_in_a_function_an_earlier_cell_called_makes_the_file_the_agents(earlier, office):
    assert _changes(PD + "df.to_csv('stock.csv')", office, earlier=earlier) == [("overwrite", ("stock.csv",), False)]


@pytest.mark.parametrize("errored, held", [((True,), True), ((False,), False), ((), False)],
                         ids=["stopped-on-an-error", "ran-to-its-end", "no-entry"])
def test_a_write_in_an_earlier_cell_that_stopped_on_an_error_makes_no_file_the_agents(errored, held, office):
    """The earlier cell may have stopped before its write ran, as `1 / 0`
    does here, so rewriting the user's stock.csv still waits for approval."""
    earlier = ("x = 1 / 0\nopen('stock.csv', 'w').write('z')",)
    writes = find_cell_writes(code="open('stock.csv', 'w').write('y')", earlier=_earlier(earlier, errored=errored), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("stock.csv",), held)]


def test_a_name_an_errored_cell_binds_after_its_error_points_no_later_write_at_a_file(office):
    """The errored cell may have stopped before it bound `out` again, so the
    later cell's write may have gone to draft.csv: stock.csv isn't the agent's."""
    earlier = ("out = 'draft.csv'", "x = 1 / 0\nout = 'stock.csv'", "open(out, 'w').write('x')")
    writes = find_cell_writes(code="open('stock.csv', 'w').write('y')", earlier=_earlier(earlier, errored=(False, True, False)), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("stock.csv",), True)]


def test_a_write_through_a_name_an_errored_cell_binds_makes_no_file_the_agents(office):
    """The errored cell may have stopped with `p` still on stock.csv, so the
    later cell's write may have gone there rather than to log.txt."""
    earlier = ("p = 'log.txt'", "p = 'stock.csv'\nx = 1 / 0\np = 'log.txt'", "open(p, 'w').write('x')")
    writes = find_cell_writes(code="open('log.txt', 'w').write('y')", earlier=_earlier(earlier, errored=(False, True, False)), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("log.txt",), True)]
    built = ("out = 'stock.csv'", "x = 1 / 0\nout += '.bak'", "open(out, 'w').write('x')")
    writes = find_cell_writes(code="open('stock.csv', 'w').write('y')", earlier=_earlier(built, errored=(False, True, False)), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("stock.csv",), True)]
    rebound = (*earlier[:2], "p = 'log.txt'\nopen(p, 'w').write('x')")
    writes = find_cell_writes(code="open('log.txt', 'w').write('y')", earlier=_earlier(rebound, errored=(False, True, False)), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("log.txt",), False)]


@pytest.mark.parametrize("earlier", [
    ("out = 'stock.csv'", "out = 'new_out.csv'\nx = 1 / 0\nout = 'stock.csv'",
     "import os\nos.remove('stock.csv')\nopen(out, 'w').write('x')"),
    ("from pathlib import Path\np = Path('draft_new.csv')",
     PD + "p = 'draft_new.csv'\ndf['r'] = df['a'] / df['b']",
     "target = 'stock.csv'\ntry:\n    p.rename(target)\nexcept Exception:\n    pass"),
], ids=["delete-then-write", "rename-onto-it"])
def test_a_file_stays_the_users_when_an_errored_cell_may_have_pointed_the_write_elsewhere(earlier, office):
    """The errored cell may have stopped with `out` on new_out.csv, so the
    delete of stock.csv may never have been followed by a write to it; or
    with `p` still a Path, so the rename may never have replaced it. Either
    way stock.csv may still be the user's."""
    writes = find_cell_writes(code="open('stock.csv', 'w').write('y')", earlier=_earlier(earlier, errored=(False, True, False)), snapshots=(office,))
    assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", ("stock.csv",), True)]


def test_a_chdir_through_a_name_an_errored_cell_binds_makes_only_the_file_it_names_the_agents(
    tmp_path, monkeypatch,
):
    """Read for what an earlier write replaced, the folder the chdir reaches
    is the one the errored cell names: a folder the check can't place would
    make every draft.csv in the project the agent's."""
    for rel in ("draft.csv", "archive/2024/draft.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    earlier = ("d = '.'\nx = 1 / 0", "import os\nos.chdir(d)\nopen('draft.csv', 'w').write('x')")
    for path, held in (("archive/2024/draft.csv", True), ("draft.csv", False)):
        writes = find_cell_writes(code=f"open({path!r}, 'w').write('y')", earlier=_earlier(earlier, errored=(True, False)), snapshots=(snap,))
        assert [(c.action, c.paths, c.held) for c in writes.files] == [("overwrite", (path,), held)], path


def test_a_name_an_errored_cell_binds_may_still_hold_the_value_before_its_error(office):
    """The errored cell may have stopped before it bound `out` again, so the
    write may go to the user's stock.csv. A later cell that ran to its end
    and bound `out` again leaves no doubt."""
    earlier = ("out = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'",)
    code = "open(out, 'w').write('x')"
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=(True,)), snapshots=(office,))
    assert [(c.action, c.paths) for c in writes.held_files] == [("overwrite", ("stock.csv",))]
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=(False,)), snapshots=(office,))
    assert not writes.needs_approval()
    writes = find_cell_writes(code=code, earlier=_earlier((*earlier, "out = 'new_out.csv'"), errored=(True, False)), snapshots=(office,))
    assert not writes.needs_approval()


@pytest.mark.parametrize("earlier", [
    ("cfg = {}\nout = cfg['path']", "out = 'stock.csv'\nx = 1 / 0"),
    ("out = ''", "".join(f"out += {c!r}\n" for c in "stock.csv") + "x = 1 / 0"),
], ids=["older-value-unreadable", "built-on-past-the-limit"])
def test_a_name_an_errored_cell_binds_still_names_the_file_it_names_when_run_to_its_end(earlier, office):
    """What the errored cell may have left in `out` only adds paths: an older
    value the check can't read, or more candidates than it keeps, still
    leaves the stock.csv the cell names when read as having run to its end."""
    writes = find_cell_writes(code="open(out, 'w').write('x')", earlier=_earlier(earlier, errored=(False, True)), snapshots=(office,))
    assert [(c.action, c.paths) for c in writes.held_files] == [("overwrite", ("stock.csv",))]


@pytest.mark.parametrize("earlier, code, action, paths", [
    (("out = 'stock.csv'\nx = 1 / 0\nout = 'log.txt'",), "open(out, 'w').write('x')",
     "overwrite", ("stock.csv", "log.txt")),
    ((PD + "out = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'",), "df.to_csv(out)", "overwrite", ("stock.csv",)),
    (("out = 'stock.csv'", "x = 1 / 0\nout = 'new_out.csv'"), "open(out, 'w').write('x')",
     "overwrite", ("stock.csv",)),
    (("from pathlib import Path\nout = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'",), "Path(out).write_text('x')",
     "overwrite", ("stock.csv",)),
    (("name = 'stock'\nx = 1 / 0\nname = 'new_out'",), "open(f'{name}.csv', 'w').write('x')",
     "overwrite", ("stock.csv",)),
    (("out = 'stock.csv'", "x = 1 / 0\nout += '.bak'"), "open(out, 'w').write('x')", "overwrite", ("stock.csv",)),
    (("from pathlib import Path\np = Path('stock.csv')\nx = 1 / 0\np = 'notes'",), "p.rename('archive')",
     "rename", ("stock.csv",)),
    (("out = 'stock.csv'\ndef save():\n    open(out, 'w').write('x')", "x = 1 / 0\nout = 'new_out.csv'"), "save()",
     "overwrite", ("stock.csv",)),
], ids=["to-another-existing-file", "pandas", "bound-in-a-cell-before", "pathlib", "f-string", "built-on",
        "path-rebound-to-text", "read-in-an-earlier-function"])
def test_a_write_through_a_name_an_errored_cell_binds_holds_each_file_it_may_name(
    earlier, code, action, paths, office,
):
    errored = (*(False,) * (len(earlier) - 1), True)
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=errored), snapshots=(office,))
    assert sorted((c.action, p) for c in writes.held_files for p in c.paths) == sorted((action, p) for p in paths)
    ran = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(office,))
    assert "stock.csv" not in {p for c in ran.held_files for p in c.paths}


@pytest.fixture
def beside_shared(tmp_path: Path, monkeypatch):
    """A project in `proj`, beside a shared folder."""
    root = tmp_path / "proj"
    for rel in ("stock.csv", "draft.csv", "data/stock.csv", "data/q3.csv"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "forecast.xlsx").write_text("x")
    monkeypatch.chdir(root)
    taken_at = time.time() + 60
    return (snapshot_project_files(root=root, label="project", taken_at=taken_at),
            snapshot_project_files(root=tmp_path / "shared", label="shared", taken_at=taken_at))


TEMP_THEN_DATA = ("import tempfile\nwork = tempfile.mkdtemp()",
                  PD + "work = 'data'\ndf['r'] = df['a'] / df['b']")
CHDIR_PAST_THE_LIMIT = ("".join(f"d = 'f{i}'\n" for i in range(17)) + "x = 1 / 0\nd = '.'", "import os\nos.chdir(d)")
CHDIR_DOUBLING = ("d = 'raw'\nx = 1 / 0\nd = 'clean'", *["import os\nos.chdir(d)\nos.chdir('..')"] * 4)
OWNED_THEN_PATH = ("open('stock.csv', 'w').write('z')",
                   "from pathlib import Path\np = Path('draft_new.csv')\nx = 1 / 0\np = 'draft_new.csv'")


@pytest.mark.parametrize("earlier, errored, code, path", [
    (("out = input('file? ')", PD + "out = 'stock.csv'\ndf['r'] = df['a'] / df['b']"), (False, True),
     "df.to_csv(out, index=False)", "stock.csv"),
    (("import sys\nout = sys.argv[1]", "out = 'stock.csv'\nx = 1 / 0"), (False, True),
     "def save():\n    open(out, 'w').write('x')\nsave()", "stock.csv"),
    (("cfg = {}\nout = cfg['path']", "out = 'stock.csv'\nx = 1 / 0"), (False, True), "import os\nos.remove(out)",
     "stock.csv"),
    (("cfg = {}\nsrc = cfg['path']", "src = 'stock.csv'\nx = 1 / 0"), (False, True),
     "import shutil\nshutil.copy(src, 'data')", "data/stock.csv"),
    (("import os\nout = os.environ['OUT']", "from pathlib import Path\nout = Path('stock.csv')\nx = 1 / 0"),
     (False, True), "out.write_text('x')", "stock.csv"),
    (TEMP_THEN_DATA, (False, True), "df.to_csv(f'{work}/stock.csv', index=False)", "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "import os\nopen(os.path.join(work, 'stock.csv'), 'w').write('x')",
     "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "from pathlib import Path\n(Path(work) / 'stock.csv').write_text('x')",
     "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "from pathlib import Path\nPath(work).joinpath('stock.csv').write_text('x')",
     "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "open(work + '/stock.csv', 'w').write('x')", "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "import os\nos.remove(os.path.join(work, 'stock.csv'))", "data/stock.csv"),
    (TEMP_THEN_DATA, (False, True), "import os, shutil\nshutil.copy('draft.csv', os.path.join(work, 'stock.csv'))",
     "data/stock.csv"),
    (("import tempfile\nwork = tempfile.mkdtemp()\nwork = 'data'\nx = 1 / 0",), (True,),
     "open(f'{work}/stock.csv', 'w').write('x')", "data/stock.csv"),
    (CHDIR_PAST_THE_LIMIT, (True, False), "open('../proj/stock.csv', 'w').write('x')", "stock.csv"),
    (CHDIR_PAST_THE_LIMIT, (True, False), "open('../shared/forecast.xlsx', 'w').write('x')",
     "shared folder: forecast.xlsx"),
    (CHDIR_PAST_THE_LIMIT, (True, False), "import os\nos.remove('../proj/data/q3.csv')", "data/q3.csv"),
    (CHDIR_PAST_THE_LIMIT, (True, False), "import os\nos.system('rm ../proj/data/q3.csv')", "data/q3.csv"),
    (CHDIR_DOUBLING, (True, False, False, False, False), "open('../proj/stock.csv', 'w').write('x')", "stock.csv"),
    (CHDIR_DOUBLING, (True, False, False, False, False), "open('../shared/forecast.xlsx', 'w').write('x')",
     "shared folder: forecast.xlsx"),
    (OWNED_THEN_PATH, (False, True), "import os\ntarget = 'stock.csv'\nos.remove('stock.csv')\np.rename(target)",
     "stock.csv"),
    (OWNED_THEN_PATH, (False, True), "import os\ntarget = 'stock.csv'\nos.remove('stock.csv')\np.replace(target)",
     "stock.csv"),
], ids=["unreadable-input", "unreadable-argv-in-function", "unreadable-delete", "unreadable-copy-into-folder",
        "unreadable-path-object", "temp-folder-f-string", "temp-folder-join", "temp-folder-path-div",
        "temp-folder-joinpath", "temp-folder-plus", "temp-folder-delete", "temp-folder-copy-dest",
        "temp-folder-same-cell", "chdir-past-the-limit-back-in", "chdir-past-the-limit-shared",
        "chdir-past-the-limit-delete", "chdir-past-the-limit-shell", "chdir-doubling-back-in",
        "chdir-doubling-shared", "delete-then-maybe-path-rename", "delete-then-maybe-path-replace"])
def test_what_an_errored_cell_may_have_bound_never_frees_a_file_its_run_to_end_reading_holds(
    earlier, errored, code, path, beside_shared,
):
    """The cell is read as before, every earlier cell run to its end, and
    read again only for the files that wider reading adds: an older value the
    check can't read, a temporary folder, more working folders than it keeps
    or a name that may be a path never drop a file the first reading holds."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=errored), snapshots=beside_shared)
    assert path in {p for c in writes.held_files for p in c.paths}


def test_a_name_read_inside_an_errored_cell_holds_what_that_cell_bound_before_the_read(beside_shared):
    """The line that builds `out` ran, so the line before it that bound
    `base` ran too: `out` may name tmp_out/stock.csv, or nothing, but never
    the data/stock.csv the older `base` would give."""
    earlier = ("base = 'data'", "base = 'tmp_out'\nout = base + '/stock.csv'\nx = 1 / 0")
    writes = find_cell_writes(code="open(out, 'w').write('x')", earlier=_earlier(earlier, errored=(False, True)), snapshots=beside_shared)
    assert not writes.needs_approval()


@pytest.mark.parametrize("stopped, code, expected", [
    ("out = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'", "open(out, 'w').write('x')", [("overwrite", "stock.csv")]),
    ("out = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'", "import os\nos.remove(out)", [("delete", "stock.csv")]),
    ("out = 'draft.csv'\nx = 1 / 0\nout = 'stock.csv'", "import os\nos.remove(out)",
     [("delete", "draft.csv"), ("delete", "stock.csv")]),
], ids=["overwrite", "delete", "delete-the-file-before-the-error"])
def test_an_older_value_the_check_cant_read_leaves_the_files_an_errored_cell_names(
    stopped, code, expected, beside_shared,
):
    """`out` may still hold the value from `cfg`, which the check can't
    read, or either value the errored cell gives it: each file those two
    name is held."""
    writes = find_cell_writes(code=code, earlier=_earlier(("cfg = {}\nout = cfg['path']", stopped), errored=(False, True)),
                              snapshots=beside_shared)
    assert sorted((c.action, p) for c in writes.held_files for p in c.paths) == expected


def test_a_folder_the_wide_reading_cant_place_is_held_beside_the_whole_project(beside_shared):
    """Read run to its end, the errored cell leaves the pad in the project,
    so rmtree('.') deletes all of it. It may have stopped with `d` naming any
    of 18 folders, more than the check keeps, so the folder deleted is also
    one the code picks when it runs."""
    writes = find_cell_writes(code="import shutil\nshutil.rmtree('.')", earlier=_earlier(CHDIR_PAST_THE_LIMIT, errored=(True, False)),
                              snapshots=beside_shared)
    assert sorted((c.whole_project, c.paths) for c in writes.held_files) == [(False, ()), (True, ())]


@pytest.mark.parametrize("retry, code, held", [
    ("folder = 'tmp_{i}'\nname = 'part_{i}'\next = 'tsv{i}'", "df.to_csv(p, index=False)",
     [("overwrite", ("data/stock.csv",))]),
    ("folder = 'tmp_{i}'\nname = 'part_{i}'\next = 'tsv{i}'", "import os\nos.remove(p)",
     [("delete", ("data/stock.csv",))]),
    ("folder = 'data'\nname = 'q3'\next = 'csv'", "df.to_csv(p, index=False)",
     [("overwrite", ("data/q3.csv",)), ("overwrite", ("data/stock.csv",))]),
], ids=["new-values", "new-values-delete", "same-values"])
def test_a_run_of_failed_retries_is_read_in_well_under_a_second(retry, code, held, beside_shared, monkeypatch):
    """Each failed retry may have stopped before or after it gave `folder`,
    `name` and `ext` the values the plain reading reads, so the wide reading
    gives each name every value. A value counts once, so twelve retries of
    the same values still hold data/q3.csv too. Twelve new values for each
    name pass the path limit, and the wide reading gives up: the path the
    three build is never one path per pick of values, and the plain
    reading's data/stock.csv stays held, alone."""
    from anton.core.utils import write_check

    largest = 0
    paths = write_check._Reader.paths

    def measuring(*args, **kwargs):
        nonlocal largest
        got = paths(*args, **kwargs)
        largest = max(largest, 0 if isinstance(got, write_check._Unknown) else len(got))
        return got

    monkeypatch.setattr(write_check._Reader, "paths", measuring)
    plain = "folder = 'data'\nname = 'stock'\next = 'csv'"
    retries = [PD + retry.format(i=i) + "\ndf['r'] = df['a'] / df['b']\n" + plain for i in range(12)]
    earlier = (PD + plain, *retries, "p = f'{folder}/{name}.{ext}'")
    with _cpu_time_under(1):
        writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=(False, *(True,) * len(retries), False)), snapshots=beside_shared)
    assert sorted((c.action, c.paths) for c in writes.held_files) == held
    assert largest < 50


@pytest.mark.parametrize("c0, step, levels, retries, code", [
    ("'output'", "c{j} = c{p} + '/x'", 4, 80, "open(c4 + '/old.png', 'w').write('x')"),
    ("'stock.csv'", "c{j} = c{p}", 6, 12, "open(c6, 'w').write('x')"),
], ids=["grown", "aliased"])
def test_a_long_chain_of_failed_retries_is_read_in_well_under_a_second(c0, step, levels, retries, code, snap):
    """Each failed retry rebinds every name of a chain that builds the path,
    so the wide reading could read each binding again for every way down the
    chain. It reads each name once per read site and gives up past its
    budget, which keeps the plain reading's findings."""
    earlier = [f"c0 = {c0}"]
    for _ in range(retries):
        earlier += [step.format(j=j, p=j - 1) + "\nx = 1 / 0" for j in range(1, levels + 1)]
    with _cpu_time_under(1):
        writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=(False, *(True,) * (len(earlier) - 1))), snapshots=(snap,))
    if c0 == "'stock.csv'":
        assert [c.paths for c in writes.held_files] == [("stock.csv",)]


def test_an_errored_history_is_read_again_only_for_a_file_an_earlier_cell_wrote(office, monkeypatch):
    """With an errored earlier cell, the earlier cells are read a second time,
    with it as never run, only to confirm a file the first read found written."""
    from anton.core.utils import write_check

    reads = 0
    writes_read_from = write_check._OwnedFiles._writes_read_from

    def counting(*args, **kwargs):
        nonlocal reads
        reads += 1
        return writes_read_from(*args, **kwargs)

    monkeypatch.setattr(write_check._OwnedFiles, "_writes_read_from", counting)
    earlier = ("open('log.txt', 'w').write('z')", "x = 1 / 0")
    writes = find_cell_writes(code="open('stock.csv', 'w').write('y')", earlier=_earlier(earlier, errored=(False, True)), snapshots=(office,))
    assert [(c.paths, c.held) for c in writes.files] == [(("stock.csv",), True)]
    assert reads == 1
    reads = 0
    writes = find_cell_writes(code="open('log.txt', 'w').write('y')", earlier=_earlier(earlier, errored=(False, True)), snapshots=(office,))
    assert [(c.paths, c.held) for c in writes.files] == [(("log.txt",), False)]
    assert reads == 2


def test_an_errored_cell_lines_up_with_its_code_past_one_that_does_not_parse(office):
    """A cell that doesn't parse is dropped, and the flags still name the right cells."""
    earlier = ("def (", "open('log.txt', 'w').write('z')", "x = 1 / 0\nopen('stock.csv', 'w').write('z')")
    code = "open('log.txt', 'w').write('y')\nopen('stock.csv', 'w').write('y')"
    writes = find_cell_writes(code=code, earlier=_earlier(earlier, errored=(False, False, True)), snapshots=(office,))
    assert [(c.paths, c.held) for c in writes.files] == [(("log.txt",), False), (("stock.csv",), True)]


async def test_the_gate_passes_each_earlier_cells_error_to_the_check(office, monkeypatch):
    """Compacting a failed cell cannot turn its unexecuted write into ownership."""
    asked: list[CellWrites] = []

    async def cancel(_session, writes, _code):
        asked.append(writes)
        return "cancelled"

    monkeypatch.setattr(scratchpad, "_ask_approval", cancel)
    session = SimpleNamespace(_write_gate=scratchpad.WriteGate(snapshots=(office,)))
    wrote = "x = 1 / 0\nopen('stock.csv', 'w').write('z')"
    failed = Cell(code=wrote, stdout="", stderr="", error="ZeroDivisionError: division by zero")
    rewrite = "open('stock.csv', 'w').write('y')"
    pad = SimpleNamespace(compacted_cells=(), cells=[failed])
    assert await scratchpad.hold_unapproved_write(session, pad=pad, code=rewrite) is not None
    assert [f.paths for f in asked[0].held_files] == [("stock.csv",)]
    compacted = SimpleNamespace(compacted_cells=(CompactedCell(code=wrote, errored=True),), cells=[])
    assert await scratchpad.hold_unapproved_write(session, pad=compacted, code=rewrite) is not None
    assert [f.paths for f in asked[1].held_files] == [("stock.csv",)]
    ran = SimpleNamespace(
        compacted_cells=(CompactedCell(code="open('stock.csv', 'w').write('z')", errored=False),),
        cells=[failed],
    )
    assert await scratchpad.hold_unapproved_write(session, pad=ran, code=rewrite) is None
    assert len(asked) == 2


async def test_the_gate_holds_the_first_cell_after_the_pad_starts_a_new_process_once_a_hook_was_written(
    office, monkeypatch,
):
    """A cell whose process ended has the pad start a new one before the
    next cell, and that start runs a startup hook an earlier cell wrote, so
    the gate passes `ended_process` on and the next cell is held, from the
    live cells and the compacted ones alike; a cell that only raised starts
    nothing new."""
    asked: list[CellWrites] = []

    async def cancel(_session, writes, _code):
        asked.append(writes)
        return "cancelled"

    monkeypatch.setattr(scratchpad, "_ask_approval", cancel)
    session = SimpleNamespace(_write_gate=scratchpad.WriteGate(snapshots=(office,)))
    hook = Cell(code="import site\nopen(site.getsitepackages()[0] + '/hook.pth', 'w').write('import job')",
                stdout="", stderr="", error=None)
    died = Cell(code="import os\nos._exit(1)", stdout="", stderr="", error="Process exited unexpectedly.",
                stopped_at=1, ended_process=True)
    raised = Cell(code="int('a')", stdout="", stderr="", error="ValueError", stopped_at=1)
    pad = SimpleNamespace(compacted_cells=(), cells=[hook, died])
    assert await scratchpad.hold_unapproved_write(session, pad=pad, code="print(1)") is not None
    assert asked[0].unchecked
    assert [c.kind for c in asked[0].causes] == ["restart"]
    compacted = SimpleNamespace(compacted_cells=(
        CompactedCell(code=hook.code, errored=False),
        CompactedCell(code=died.code, errored=True, stopped_at=1, ended_process=True),
    ), cells=[])
    assert await scratchpad.hold_unapproved_write(session, pad=compacted, code="print(1)") is not None
    assert asked[1].unchecked
    kept = SimpleNamespace(compacted_cells=(), cells=[hook, raised])
    assert await scratchpad.hold_unapproved_write(session, pad=kept, code="print(1)") is None
    assert len(asked) == 2


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_own_and_off_let_the_first_cell_after_a_restart_run_and_show_a_held_one_whole(
    office, monkeypatch, unchecked,
):
    """The restart hold is no code the cell itself runs, so `own` drops it,
    as `off` does. A cell that holds for a write it makes shows the whole
    card, the restart's reason with it."""
    asked: list[str] = []

    async def cancel(_session, writes, code):
        asked.append(scratchpad._card_prompt(writes, code))
        return "cancelled"

    monkeypatch.setattr(scratchpad, "_ask_approval", cancel)
    session = SimpleNamespace(_write_gate=scratchpad.WriteGate(snapshots=(office,), unchecked=unchecked))
    hook = Cell(code="import site\nopen(site.getsitepackages()[0] + '/hook.pth', 'w').write('import job')",
                stdout="", stderr="", error=None)
    died = Cell(code="import os\nos._exit(1)", stdout="", stderr="", error="Process exited unexpectedly.",
                stopped_at=1, ended_process=True)
    pad = SimpleNamespace(compacted_cells=(), cells=[hook, died])
    assert await scratchpad.hold_unapproved_write(session, pad=pad, code="print(1)") is None
    assert asked == []
    assert await scratchpad.hold_unapproved_write(session, pad=pad, code="import os\nos.remove('log.txt')") is not None
    assert "This step would delete:" in asked[0]
    assert "The scratchpad starts again before this step" in asked[0]


@pytest.mark.parametrize("earlier", [
    PD + "from datetime import date\ndf.to_csv(f'exports/orders_{date.today()}.csv', index=False)",
    "import pandas as pd\nfor f in ['exports/orders', 'log']:\n    pd.DataFrame().to_csv(f + suffix)",
], ids=["dated-export", "name-with-a-run-time-suffix"])
def test_an_earlier_write_to_a_name_picked_at_run_time_makes_no_older_file_the_agents(earlier, tmp_path, monkeypatch):
    """The snapshot holds what the turn began with, not what the conversation
    began with, so an older day's export the earlier name could match may
    be the user's: rewriting it still waits for approval."""
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports/orders_2026-10-01.csv").write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = PD + "df.to_csv('exports/orders_2026-10-01.csv', index=False)"
    assert _changes(code, snapshot, earlier=(earlier,)) == [("overwrite", ("exports/orders_2026-10-01.csv",), True)]


@pytest.mark.parametrize("code", [
    "open('new_report.md', 'w').write('x')",
    "import matplotlib.pyplot as plt\nplt.savefig('charts/sales_by_site.png')",
    PD + "df.to_excel('stock_summary.xlsx')",
    "import os\nopen('report.md.tmp', 'w').write('x')\nos.replace('report.md.tmp', 'report.md')",
    "open(os.environ['OUT'], 'w').write('x')",
    "import shutil\nshutil.copy('stock.csv', 'docs')",
], ids=["new-file", "new-chart", "new-workbook", "temp-renamed-into-a-new-file", "root-the-check-cant-place",
        "copy-into-a-folder"])
def test_a_write_to_a_file_the_turn_did_not_begin_with_is_no_change(code, office):
    assert _changes(code, office) == []


@pytest.mark.parametrize("code", [
    PD + "from datetime import date\ndf.to_csv(f'exports/orders_{date.today():%Y-%m-%d}.csv', index=False)",
    "import matplotlib.pyplot as plt\nfor site, g in df.groupby('site'):\n    plt.savefig(f'charts/stock_{site}.png')",
    "out = 'exports/orders_'\nout += stamp\nopen(out + '.csv', 'w').write('x')",
    "import os\nopen(os.path.join('exports', name), 'w').write('x')",
], ids=["dated-export", "chart-per-site", "built-up-name", "joined-name"])
def test_a_write_to_a_name_the_code_picks_when_it_runs_counts_as_a_new_file(code, tmp_path, monkeypatch):
    """Older files the name could match are there, and none is held: a dated
    export or a chart per site is a new file."""
    for rel in ("exports/orders_2026-10-01.csv", "charts/stock_A.png"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert _changes(code, snapshot) == []


@pytest.mark.parametrize("code, path", [
    ("import os, pandas as pd\nfor name in os.listdir('docs'):\n    pd.DataFrame().to_csv(os.path.join('docs', name))",
     "docs/a.pdf"),
    ("from pathlib import Path\nfor p in Path('docs').iterdir():\n    p.write_text('x')", "docs/a.pdf"),
    ("import os\nos.remove(f'stock{suffix}.csv')", "stock.csv"),
], ids=["listdir-rewrite", "iterdir-rewrite", "delete-with-a-run-time-part"])
def test_a_listing_still_names_files_that_exist_and_a_delete_any_it_could_name(code, path, office):
    """A listing's wildcard names files the folder holds, so rewriting them
    is held; a delete with a part picked at run time still is too."""
    assert any(held and path in paths for _, paths, held in _changes(code, office))


# ── SQLite and DuckDB files ───────────────────────────────────────────────

@pytest.mark.parametrize("code, path, statements", [
    ("import sqlite3\nc = sqlite3.connect('warehouse.db')\nc.execute('DELETE FROM orders WHERE qty = 0')\nc.commit()",
     "warehouse.db", [("DELETE FROM orders WHERE qty = 0", "")]),
    ("import sqlite3\nwith sqlite3.connect('warehouse.db') as c:\n    c.cursor().execute('UPDATE t SET a = 1')",
     "warehouse.db", [("UPDATE t SET a = 1", "")]),
    ("import sqlite3\ncon = sqlite3.connect(database='warehouse.db')\ncur = con.cursor()\n"
     "cur.executemany('INSERT INTO t VALUES (?)', rows)", "warehouse.db", [("INSERT INTO t VALUES (?)", "{rows}")]),
    ("import sqlite3\nc = sqlite3.connect('warehouse.db')\nc.executescript('DROP TABLE t; CREATE TABLE t (a int);')",
     "warehouse.db", [("DROP TABLE t", ""), ("CREATE TABLE t (a int)", "")]),
    ("import duckdb\ncon = duckdb.connect('analytics.duckdb')\ncon.execute(\"CREATE TABLE s AS SELECT * FROM 'stock.csv'\")",
     "analytics.duckdb", [("CREATE TABLE s AS SELECT * FROM 'stock.csv'", "")]),
    ("import duckdb\ncon = duckdb.connect('analytics.duckdb')\ncon.sql('DELETE FROM s WHERE qty < 0')",
     "analytics.duckdb", [("DELETE FROM s WHERE qty < 0", "")]),
    ("import duckdb\nq = 'UPDATE s SET qty = 0'\nduckdb.connect('analytics.duckdb').execute(q)", "analytics.duckdb",
     [("UPDATE s SET qty = 0", "")]),
    ("import duckdb\ncon = duckdb.connect('analytics.duckdb')\ndef run(s):\n    con.execute(s)\nrun('DELETE FROM s')",
     "analytics.duckdb", [("DELETE FROM s", "")]),
    ("import pandas as pd, sqlite3\nc = sqlite3.connect('warehouse.db')\ndf.to_sql('stock', c, if_exists='replace')",
     "warehouse.db", [("to_sql into stock", "")]),
    ("from sqlalchemy import create_engine, text\ne = create_engine('sqlite:///warehouse.db')\n"
     "with e.begin() as c:\n    c.execute(text('DELETE FROM orders'))", "warehouse.db", [("DELETE FROM orders", "")]),
], ids=["sqlite-delete", "with-cursor", "keyword-executemany", "executescript", "duckdb-create", "duckdb-sql",
        "statement-in-a-name", "local-helper", "to_sql", "sqlalchemy-sqlite-url"])
def test_a_write_to_a_database_file_the_turn_began_with_is_held_as_its_overwrite(code, path, statements, office):
    """The overwrite carries each statement it runs, with its values, so the
    card can quote them beside the file."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(office,))
    assert [(c.action, c.paths) for c in writes.held_files] == [("overwrite", (path,))]
    assert [(w.statement, w.values) for w in writes.held_files[0].statements] == statements
    assert writes.sql == (), "the SQL check still lets an in-process handle through"


@pytest.mark.parametrize("code", [
    "import sqlite3\nc = sqlite3.connect('warehouse.db')\nprint(c.execute('SELECT * FROM orders').fetchall())",
    "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('CREATE TABLE t (a int)')",
    "import sqlite3\nc = sqlite3.connect('scratch.db')\nc.execute('CREATE TABLE t (a int)')",
    "import duckdb\ncon = duckdb.connect()\ncon.execute(\"CREATE TABLE s AS SELECT * FROM 'stock.csv'\")",
    "import duckdb\ncon = duckdb.connect('analytics.duckdb', read_only=True)\ncon.execute('CREATE TABLE x AS SELECT 1')",
    "import sqlite3\nc = sqlite3.connect('file:warehouse.db?mode=ro', uri=True)\nc.execute('DELETE FROM t')",
    "import duckdb\nduckdb.sql(\"CREATE TABLE s AS SELECT * FROM 'stock.csv'\")",
], ids=["select", "memory", "new-file", "duckdb-memory", "duckdb-read-only", "sqlite-read-only-uri", "duckdb-module"])
def test_a_database_handle_that_writes_no_file_the_turn_began_with_is_free(code, office):
    assert not find_cell_writes(code=code, earlier=_earlier(()), snapshots=(office,)).needs_approval()


@pytest.fixture
def databases(tmp_path: Path, monkeypatch):
    """A project that began the turn with a DuckDB and a SQLite file."""
    for rel in ("stock.csv", "scratch.duckdb", "scratch.db"):
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    return snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)


DUCK_AGAIN = "import duckdb\nduckdb.connect('scratch.duckdb').execute('INSERT INTO t VALUES (1)')"
SQLITE_AGAIN = "import sqlite3\nsqlite3.connect('scratch.db').execute('INSERT INTO t VALUES (1)')"


@pytest.mark.parametrize("earlier, code, path", [
    ("import duckdb\ncon = duckdb.connect('scratch.duckdb'); "
     "con.execute(\"CREATE TABLE t AS SELECT * FROM read_csv('stock.csv')\")", DUCK_AGAIN, "scratch.duckdb"),
    ("import sqlite3\ncon = sqlite3.connect('scratch.db'); con.execute('CREATE TABLE t (a int)')",
     SQLITE_AGAIN, "scratch.db"),
], ids=["duckdb", "sqlite"])
def test_a_database_file_an_earlier_turn_made_takes_no_card_when_written_again(earlier, code, path, databases):
    """The earlier cell connected to the file and wrote to it in an earlier
    turn, so this turn began with it."""
    assert _changes(code, databases, earlier=(earlier,)) == [("overwrite", (path,), False)]


@pytest.mark.parametrize("engine, path, code", [
    ("duckdb", "scratch.duckdb", DUCK_AGAIN),
    ("sqlite3", "scratch.db", SQLITE_AGAIN),
], ids=["duckdb", "sqlite"])
@pytest.mark.parametrize("earlier", [
    "",
    "con = {engine}.connect('{path}')\nprint(con.execute('SELECT count(*) FROM t').fetchall())",
    "con = {engine}.connect('other_{path}')\ncon.execute('CREATE TABLE t (a int)')",
    "con = {engine}.connect('{path}')\nif False:\n    con.execute('CREATE TABLE t (a int)')",
    "def load():\n    {engine}.connect('{path}').execute('CREATE TABLE t (a int)')",
], ids=["no-earlier-cell", "only-read", "wrote-another-file", "write-under-if-false", "write-in-an-uncalled-def"])
def test_a_database_file_no_earlier_cell_wrote_is_still_held(earlier, engine, path, code, databases):
    """No earlier cell connected to the file and wrote to it, so the turn
    began with the user's file and the user's data is in it: a write still
    waits."""
    cells = (f"import {engine}\n" + earlier.format(engine=engine, path=path),) if earlier else ()
    assert _changes(code, databases, earlier=cells) == [("overwrite", (path,), True)]


SHIP = "import sqlite3\ncon = sqlite3.connect('warehouse.db')\n"


@pytest.mark.parametrize("code, fenced", [
    (SHIP + "con.execute(\"UPDATE orders SET status = 'shipped' WHERE id = 42\")",
     ["warehouse.db", "UPDATE orders SET status = 'shipped' WHERE id = 42"]),
    (SHIP + "con.executemany('INSERT INTO orders VALUES (?, ?)', [(1, 'a'), (2, 'b')])",
     ["warehouse.db", "INSERT INTO orders VALUES (?, ?)\nwith values [(1, 'a'), (2, 'b')]"]),
    ("import duckdb\nduckdb.connect('analytics.duckdb').execute('DELETE FROM sales WHERE qty = 0')",
     ["analytics.duckdb", "DELETE FROM sales WHERE qty = 0"]),
    ("import pandas as pd\n" + SHIP + "pd.DataFrame({'a': [1, 2]}).to_sql('orders_copy', con)",
     ["warehouse.db", "to_sql into orders_copy"]),
], ids=["update", "executemany", "duckdb-delete", "to_sql"])
def test_the_card_names_the_database_file_and_quotes_each_statement_with_its_values(code, fenced, office):
    """The user can tell a one-row fix from an emptied table before pressing
    Approve: the card shows what runs on the file, not only its name."""
    card = _card(code, office)
    assert "This step would change this database file:" in card
    assert "It would run:" in card
    assert _fenced(card) == fenced


def test_every_write_to_one_database_file_is_on_its_one_change(office):
    """One Approve runs both statements, so the card quotes both, under the
    file named once."""
    code = SHIP + "con.execute('DELETE FROM orders WHERE id = 1')\ncon.execute(\"UPDATE orders SET status = 'x' WHERE id = 2\")"
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(office,))
    assert [(c.paths, len(c.statements)) for c in writes.held_files] == [(("warehouse.db",), 2)]
    assert _fenced(_card_prompt(writes)) == [
        "warehouse.db", "DELETE FROM orders WHERE id = 1", "UPDATE orders SET status = 'x' WHERE id = 2",
    ]


@pytest.mark.parametrize("code", [
    SHIP + "con.execute('DELETE FROM orders')\nimport shutil\nshutil.copy('backup.db', 'warehouse.db')",
    "import shutil\nshutil.copy('backup.db', 'warehouse.db')\n" + SHIP + "con.execute('DELETE FROM orders')",
], ids=["copy-after", "copy-before"])
def test_a_copy_onto_a_database_file_stays_on_the_card_beside_its_statements(code, office):
    """The copy replaces the whole file, which a DELETE quoted under "would
    change this database file" doesn't say, so each keeps its own line."""
    card = _card(code, office)
    assert "This step would overwrite:\n\n```\nwarehouse.db\n```" in card
    assert "It would run:\n\n```\nDELETE FROM orders\n```" in card


def test_a_database_file_the_agent_made_shows_its_statement_when_another_change_raises_the_card(databases):
    """A write to a database an earlier turn made raises no card, but the
    Approve another change asks for runs it too, so the card quotes it."""
    earlier = "import sqlite3\ncon = sqlite3.connect('scratch.db'); con.execute('CREATE TABLE t (a int)')"
    card = _card(SQLITE_AGAIN + "\nimport os\nos.remove('stock.csv')", databases, earlier=(earlier,))
    assert "This step would delete:\n\n```\nstock.csv\n```" in card
    assert "This step would also change this database file:\n\n```\nscratch.db\n```" in card
    assert "It would run:\n\n```\nINSERT INTO t VALUES (1)\n```" in card


@pytest.mark.parametrize("code, fenced", [
    (SHIP + "with con:\n    con.execute('INSERT INTO archive SELECT * FROM orders')\ncon.execute('DELETE FROM orders')",
     ["warehouse.db", "INSERT INTO archive SELECT * FROM orders", "DELETE FROM orders"]),
    (SHIP + "for r in rows:\n    con.execute('INSERT INTO t VALUES (?)', r)\ncon.execute('UPDATE t SET a = 0')",
     ["warehouse.db", "INSERT INTO t VALUES (?)\nwith values {r}", "UPDATE t SET a = 0"]),
], ids=["with-block", "loop"])
def test_a_database_file_s_statements_are_quoted_in_the_order_they_run(code, fenced, office):
    """A write in a block runs before a later one outside it, so the card
    quotes it first: a DELETE shown before the INSERT that archives the rows
    would misstate the step."""
    assert _fenced(_card(code, office)) == fenced


def test_a_secret_in_a_database_file_s_statement_is_scrubbed_on_the_card(office):
    token = "ya29." + "a" * 30
    card = _card(SHIP + f"con.execute(\"UPDATE creds SET note = '{token}' WHERE id = 1\")", office)
    assert token not in card and "[REDACTED_TOKEN]" in card


# ── HTTP ──────────────────────────────────────────────────────────────────

def _requests(code: str, *, earlier=(), rules=()) -> list[tuple[str, str]]:
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(), http_rules=rules)
    return [(w.method, w.url) for w in writes.http]


URL = "https://erp.example.com/api/orders/42"


@pytest.mark.parametrize("code, method", [
    (f"import requests\nrequests.put({URL!r}, json={{'qty': 5}})", "PUT"),
    (f"import requests\nrequests.patch({URL!r}, json={{'qty': 5}})", "PATCH"),
    (f"import requests\nrequests.delete({URL!r})", "DELETE"),
    (f"import requests\nrequests.request('PUT', {URL!r}, json={{}})", "PUT"),
    (f"import requests\nrequests.request(method='delete', url={URL!r})", "DELETE"),
    (f"from requests import put\nput({URL!r})", "PUT"),
    (f"import requests\ns = requests.Session()\ns.headers['X'] = 'y'\ns.patch({URL!r})", "PATCH"),
    (f"import requests\nwith requests.Session() as s:\n    s.delete({URL!r})", "DELETE"),
    (f"import requests\nrequests.Session().request('PUT', {URL!r})", "PUT"),
    (f"import httpx\nhttpx.put({URL!r})", "PUT"),
    (f"import httpx\nc = httpx.Client(timeout=10)\nc.delete({URL!r})", "DELETE"),
    (f"import httpx\nasync with httpx.AsyncClient() as c:\n    await c.patch({URL!r})", "PATCH"),
    (f"import httpx\nwith httpx.stream('PUT', {URL!r}) as r:\n    pass", "PUT"),
    (f"import httpx\nreq = httpx.Request('DELETE', {URL!r})", "DELETE"),
    (f"import urllib.request\nreq = urllib.request.Request({URL!r}, data=b'{{}}', method='PUT')\n"
     "urllib.request.urlopen(req)", "PUT"),
    (f"from urllib.request import Request, urlopen\nurlopen(Request({URL!r}, method='DELETE'))", "DELETE"),
    ("import requests\ndef make():\n    s = requests.Session()\n    return s\napi = make()\n"
     f"api.put({URL!r})", "PUT"),
    (f"import requests\nfor m in ['GET', 'DELETE']:\n    requests.request(m, {URL!r})", "DELETE"),
], ids=["put", "patch", "delete", "request", "request-keywords", "from-import", "session", "with-session",
        "session-request", "httpx", "httpx-client", "async-client", "httpx-stream", "httpx-request",
        "urllib-request", "urllib-request-inline", "session-from-a-helper", "method-from-a-loop"])
def test_a_put_patch_or_delete_is_held(code, method):
    assert _requests(code) == [(method, URL)]


@pytest.mark.parametrize("code", [
    f"import requests\nr = requests.get({URL!r}, params={{'site': 'A'}})",
    f"import requests\nr = requests.post({URL!r}, json={{'query': 'stock by site'}})",
    f"import requests\nrequests.head({URL!r})",
    f"import requests\nrequests.request('GET', {URL!r})",
    f"import httpx\nwith httpx.Client() as c:\n    c.post({URL!r}, json={{}})",
    f"import urllib.request\nurllib.request.urlopen({URL!r})",
    f"import urllib.request\nurllib.request.urlopen({URL!r}, data=b'q=1')",
    "cache = {}\ncache.get('a')\nqueue.delete('job-1')\nredis.put('k', 'v')",
    "from sqlalchemy.orm import Session\nwith Session(engine) as s:\n    s.delete(row)",
    f"import requests\ndef call(method, url):\n    return requests.request(method, url)\ncall('GET', {URL!r})",
    "import requests\ndef call(method, url):\n    return requests.request(method, url)",
], ids=["get", "post", "head", "request-get", "httpx-post", "urlopen", "urlopen-data", "other-objects",
        "orm-session", "helper-called-with-get", "helper-never-called"])
def test_a_read_or_a_plain_post_is_no_write(code):
    assert _requests(code) == []


def test_the_card_names_the_method_the_url_and_the_call():
    code = ("import requests\nBASE = 'https://erp.example.com/api'\n"
            "for r in rows:\n    requests.put(f'{BASE}/orders/{r.id}', json={'qty': r.qty})")
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=())
    card = _card_prompt(writes)
    assert "This step would send PUT to:" in card
    assert _fenced(card) == ["https://erp.example.com/api/orders/{r.id}",
                             "requests.put(f'{BASE}/orders/{r.id}', json={'qty': r.qty})"]
    assert "A part in braces, `{...}`, is the code that fills in that value when the step runs." in card


def test_a_method_the_code_picks_when_it_runs_is_held_and_said_in_words():
    """The card used to read "This step would send `{row['verb']}` to:", a
    placeholder standing where the method would. It says in words that the
    code decides the method, and shows that code."""
    writes = find_cell_writes(code=f"import requests\nrequests.request(row['verb'], {URL!r})",
                              earlier=_earlier(()), snapshots=())
    assert [(w.method, w.url) for w in writes.http] == [("{row['verb']}", URL)]
    card = _card_prompt(writes)
    assert "This step would send a request to:" in card
    assert "The code decides the request's method when it runs, from `row['verb']`." in card
    assert "`{row['verb']}`" not in card and "send `{" not in card


_API_HELPER = (
    "import requests\nBASE = 'https://erp.example.com/api'\n"
    "def api(method, path):\n    return requests.request(method, BASE + path)",
)


def test_a_helper_parameter_is_shown_as_what_the_call_passes():
    """`def api(method, path)` called with a value the code picks: the card
    names the call's `verb`, the code the person wrote in this step, not the
    helper's own `{method}`."""
    writes = find_cell_writes(code="for verb in verbs:\n    api(verb, '/orders/42')",
                              earlier=_earlier(_API_HELPER), snapshots=())
    card = _card_prompt(writes)
    assert "The code decides the request's method when it runs, from `verb`." in card
    assert "{method}" not in card and "`method`" not in card
    assert _fenced(card) == [URL, "api(verb, '/orders/42')"]


def test_an_address_the_code_picks_whole_is_said_in_words():
    """A URL that is nothing but run-time code used to show as a bare
    `{u}` fence, as if it were the address."""
    writes = find_cell_writes(code="import requests\nfor u in urls:\n    requests.delete(u)",
                              earlier=_earlier(()), snapshots=())
    card = _card_prompt(writes)
    assert "This step would send DELETE to an address the code decides when it runs, from `u`:" in card
    assert _fenced(card) == ["requests.delete(u)"]
    assert "{u}" not in card
    assert "A part in braces" not in card


def test_the_refusal_says_a_run_time_method_in_words_too():
    writes = find_cell_writes(code=f"import requests\nrequests.request(row['verb'], {URL!r})",
                              earlier=_earlier(()), snapshots=())
    text = _refusal(writes, "cancelled").content
    assert f"send a request to `{URL}` (the code decides its method when it runs, from `row['verb']`)" in text
    assert "send {row" not in text


def test_a_helper_that_reassigns_its_parameter_names_its_own_variable():
    """`api(method, path)` that sets `method = 'DELETE'` for some paths: the
    caller's `verb` does not decide the method alone, so the card must not
    say it does. A person who knows `verbs` holds only GET would approve a
    DELETE."""
    helper = (
        "import requests\nBASE = 'https://erp.example.com/api'\n"
        "def api(method, path):\n    if path.endswith('/42'):\n        method = 'DELETE'\n"
        "    return requests.request(method, BASE + path)",
    )
    writes = find_cell_writes(code="for verb in verbs:\n    api(verb, '/orders/42')",
                              earlier=_earlier(helper), snapshots=())
    card = _card_prompt(writes)
    assert "The code decides the request's method when it runs, from `method`." in card
    assert "from `verb`" not in card


def test_a_written_out_method_cannot_hide_a_held_request_from_the_card():
    """A method is any text an HTTP library sends. Written into the prose as
    is, `<!--` and `-->` made Cowork drop the DELETE between them from the
    card the person approves."""
    rules = parse_http_write_rules("* https://erp.example.com/api/**")
    code = (
        "import requests\nU = 'https://erp.example.com/api/ping'\n"
        "requests.request('<!--', U)\n"
        "requests.delete('https://erp.example.com/api/orders/1')\n"
        "requests.request('-->', U)\n"
    )
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(), http_rules=rules)
    assert [w.method for w in writes.http] == ["<!--", "DELETE", "-->"]

    card = _card_prompt(writes)
    assert "<!--" not in card and "-->" not in card
    assert "This step would send DELETE to:" in re.sub(r"<!--[\s\S]*?-->", "", card)
    assert "This step would send `<\u200b!--` to:" in card
    refusal = _refusal(writes, "cancelled").content
    assert "<!--" not in refusal and "-->" not in refusal

@pytest.mark.parametrize("code,earlier,held", [
    (f"import requests\nrequests.request(row['verb'], {URL!r})", (),
     [(2, f"requests.request(row['verb'], {URL!r})", URL)]),
    ("import requests\nBASE = 'https://erp.example.com/api'\ndef api(method, path):\n"
     "    return requests.request(method, BASE + path)\nfor verb, path in jobs:\n    api(verb, path)", (),
     [(4, "return requests.request(method, BASE + path)", "https://erp.example.com/api{path}")]),
    ("import requests\ndef call(method, url):\n    return requests.request(method, url)\nfor v, u in jobs:\n    call(v, u)",
     (), [(3, "return requests.request(method, url)", "{url}")]),
    ("import requests\nfor u in urls:\n    requests.delete(u)", (), [(3, "requests.delete(u)", "{u}")]),
    ("for v in verbs:\n    api(v, '/orders/42')", _API_HELPER, [(2, "api(v, '/orders/42')", URL)]),
    ("api(job['m'], job['p'])", _API_HELPER,
     [(1, "api(job['m'], job['p'])", "https://erp.example.com/api{job['p']}")]),
    ("api('PUT', '/orders/42')", _API_HELPER, [(1, "api('PUT', '/orders/42')", URL)]),
    ("api('GET', '/orders/42')", _API_HELPER, []),
    ("api('POST', '/orders')", _API_HELPER, []),
    ("import requests\nrequests.get('https://erp.example.com/api/orders')", (), []),
], ids=["method-from-data", "helper-in-the-cell", "helper-whole-url", "url-from-a-loop",
        "helper-called-with-a-variable", "helper-called-with-data", "helper-called-with-put",
        "helper-called-with-get", "helper-called-with-post", "plain-get"])
def test_the_card_wording_holds_the_same_requests_as_before(code, earlier, held):
    """Presentation only: each cell holds exactly the requests, lines and
    addresses the check held before the card said run-time parts in words
    (values read from the check at anton v2.26.10.19.3)."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=())
    assert [(w.line, w.call, w.url) for w in writes.http] == held
    assert writes.kinds() == (("http",) if held else ())


def test_a_client_base_url_is_joined_to_a_relative_path():
    code = "import httpx\nc = httpx.Client(base_url='https://erp.example.com/api/')\nc.delete('/orders/42')"
    assert _requests(code) == [("DELETE", URL)]


def test_a_request_in_an_earlier_function_is_held_at_the_call():
    earlier = ("import requests\ndef cancel(order_id):\n"
               "    requests.delete(f'https://erp.example.com/api/orders/{order_id}')",)
    writes = find_cell_writes(code="cancel(42)", earlier=_earlier(earlier), snapshots=())
    assert [(w.method, w.url, w.line, w.call) for w in writes.http] == [("DELETE", URL, 1, "cancel(42)")]


def test_a_token_in_the_url_is_scrubbed():
    token = "ya29." + "a" * 30
    writes = find_cell_writes(code=f"import requests\nrequests.delete('https://x.example.com/a?access_token={token}')",
                              earlier=_earlier(()), snapshots=())
    assert token not in writes.http[0].url and token not in _card_prompt(writes)


def test_a_url_with_a_character_that_does_not_show_as_itself_is_named_with_escapes():
    """As a path is: a text direction override in the URL can't reorder what the card shows."""
    writes = find_cell_writes(code="import requests\nrequests.put('https://x.example.com/a\\u202eb')",
                              earlier=_earlier(()), snapshots=())
    card = _card_prompt(writes)
    assert "'https://x.example.com/a\\u202eb'" in card and "A name in quotes is written with escapes" in card
    assert "`'https://x.example.com/a\\u202eb'`" in _refusal(writes, "cancelled").content


# ── HTTP endpoints the operator lists ─────────────────────────────────────

PLANNER = "POST https://planner.example.com/api/*/orders/*"


@pytest.mark.parametrize("url, held", [
    ("'https://planner.example.com/api/v2/orders/9'", True),
    ("'https://PLANNER.example.com/api/v2/orders/9?dry_run=0'", True),
    ("f'https://planner.example.com/api/{version}/orders/{order_id}'", True),
    ("f'{PLANNER_BASE}/orders/{order_id}'", True),
    ("url", True),
    ("'https://planner.example.com/api/v2/orders'", False),
    ("'https://planner.example.com/api/v2/orders/9/lines'", False),
    ("'https://planner.example.com/api/v2/forecasts/9'", False),
    ("f'https://other.example.com/api/{version}/orders/{order_id}'", False),
], ids=["literal", "case-and-query", "run-time-segments", "run-time-base", "run-time-whole-url",
        "too-short", "star-stays-in-one-segment", "other-path", "other-host"])
def test_a_post_to_a_listed_endpoint_is_held(url, held):
    rules = parse_http_write_rules(PLANNER)
    code = f"import requests\nrequests.post({url}, json=order)"
    assert bool(_requests(code, rules=rules)) is held
    assert _requests(code) == [], "with no rule a POST is free"


def test_a_rule_names_its_method_or_any():
    rules = parse_http_write_rules("GET https://planner.example.com/api/**\n* https://hooks.example.com/**")
    assert _requests("import requests\nrequests.get('https://planner.example.com/api/v2/orders/9/lines')",
                     rules=rules) == [("GET", "https://planner.example.com/api/v2/orders/9/lines")]
    assert _requests("import requests\nrequests.post('https://planner.example.com/api/v2/orders')", rules=rules) == []
    assert _requests("import requests\nrequests.head('https://hooks.example.com/x')", rules=rules) == [
        ("HEAD", "https://hooks.example.com/x")
    ]


def test_a_rule_matches_the_url_without_its_query_string():
    rules = parse_http_write_rules("POST https://planner.example.com/api/jobs")
    url = "https://planner.example.com/api/jobs?run=1&next=/home"
    assert _requests(f"import requests\nrequests.post({url!r})", rules=rules) == [("POST", url)]


@pytest.mark.parametrize("method, url, matches", [
    ("POST", "https://planner.example.com/api/v2/orders/9", True),
    ("post", "https://PLANNER.example.com/api/v2/orders/9?dry_run=0#top", True),
    ("POST", "https://planner.example.com/api/v2/orders/9/lines", False),
    ("POST", "https://planner.example.com/api/v2/forecasts/9", False),
    ("GET", "https://planner.example.com/api/v2/orders/9", False),
])
def test_a_forwarded_request_matches_a_rule_as_a_cells_does(method, url, matches):
    """The public matcher a relay uses: a concrete request, the gate's rule."""
    from anton.core.utils.write_check import http_write_rule_matches

    (rule,) = parse_http_write_rules(PLANNER)
    assert http_write_rule_matches(rule, method=method, url=url) is matches
    (any_method,) = parse_http_write_rules("* https://planner.example.com/**")
    assert http_write_rule_matches(any_method, method="DELETE", url=url) is True


def test_http_write_rules_parse_entries_and_skip_bad_ones_with_a_warning(caplog):
    text = f"{PLANNER}\n  , delete https://x.example.com/* ,\nhttps://no-method.example.com/*\nPUTT https://x/*\nGET a b"
    with caplog.at_level(logging.WARNING, logger="anton.core.utils.write_check"):
        rules = parse_http_write_rules(text)
    assert rules == (
        HttpWriteRule(method="POST", url_glob="https://planner.example.com/api/*/orders/*"),
        HttpWriteRule(method="DELETE", url_glob="https://x.example.com/*"),
    )
    warned = [r.getMessage() for r in caplog.records
              if r.name == "anton.core.utils.write_check" and r.levelno == logging.WARNING]
    assert len(warned) == 3
    for entry, message in zip(("https://no-method.example.com/*", "PUTT https://x/*", "GET a b"), warned, strict=True):
        assert message.startswith(f"write approval: skipped the HTTP write entry {entry!r}")
    assert parse_http_write_rules("") == ()


@pytest.mark.parametrize("code", [
    "import os\nif empty:\n    os.remove('stock.csv')\nelse:\n    open('stock.csv', 'w').write('x')",
    "open('summary.md', 'w').write('x')\nimport os\nos.remove('summary.md')",
    "from pathlib import Path\nPath('summary.md').write_text('')\nPath('summary.md').unlink()",
    "import os\ndef later():\n    open('stock.csv', 'w').write('x')\nos.remove('stock.csv')",
    "import os\ndef f():\n    os.remove('stock.csv')\n    return\n    open('stock.csv', 'w').write('x')\nf()",
    "import os\nos.remove('stock.csv')\nif refresh:\n    open('stock.csv', 'w').write('x')",
    "import os, sys\nos.remove('stock.csv')\nsys.exit(0)\ndf.to_csv('stock.csv')",
    "import os\nos.remove('stock.csv')\nos._exit(0)\ndf.to_csv('stock.csv')",
    "import os\nos.remove('stock.csv')\nquit()\ndf.to_csv('stock.csv')",
    "import os\nos.remove('stock.csv')\nassert False\ndf.to_csv('stock.csv')",
], ids=["if-else", "write-then-delete", "write-text-then-unlink", "write-in-uncalled-function",
        "write-after-return", "write-under-if", "write-after-sys-exit", "write-after-os-exit",
        "write-after-quit", "write-after-assert"])
def test_a_delete_counts_as_an_overwrite_only_when_a_write_always_follows(code, snap):
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert writes.needs_approval()
    assert "delete" in {c.action for c in writes.held_files}


def test_a_delete_counts_as_an_overwrite_only_when_a_write_surely_hits_the_file(snap):
    """A later write through a name an errored cell binds may go to stock.csv
    or to new_out.csv, so it doesn't make the delete of the agent's own
    stock.csv an overwrite of it."""
    earlier = ("open('stock.csv', 'w').write('z')", "out = 'stock.csv'\nx = 1 / 0\nout = 'new_out.csv'")
    for target, held in (("out", [("delete", ("stock.csv",))]), ("'stock.csv'", [])):
        writes = find_cell_writes(code=f"import os\nos.remove('stock.csv')\nopen({target}, 'w').write('x')",
                                  earlier=_earlier(earlier, errored=(False, True)), snapshots=(snap,))
        assert [(c.action, c.paths) for c in writes.held_files] == held, target


def test_cards_name_the_files(snap):
    writes = find_cell_writes(code="import glob, os\nfor f in glob.glob('*.pdf'):\n    os.remove(f)",
                              earlier=_earlier(()), snapshots=(snap,))
    assert writes.held_files[0].paths == ("report.pdf",), "a root glob doesn't reach docs/"
    picked = find_cell_writes(code="import os\nos.remove(os.environ['X'])",
                              earlier=_earlier(()), snapshots=(snap,))
    assert picked.held_files[0].paths == () and "os.environ['X']" in picked.held_files[0].call
    whole = find_cell_writes(code="import shutil\nshutil.rmtree('.')",
                             earlier=_earlier(()), snapshots=(snap,))
    assert whole.held_files[0].whole_project


def test_a_name_resolves_to_its_latest_binding(snap):
    earlier = ("path = 'report.pdf'\nprint(open(path).read()[:10])",)
    code = "import os\npath = 'lead_times.md.tmp'\nopen(path, 'w').write('x')\nos.replace(path, 'lead_times.md')"
    assert not _held(code, snap, earlier=earlier)
    assert _held("import os\nos.remove(path)", snap, earlier=earlier)


@pytest.mark.parametrize("earlier, code, expected", [
    ("from pathlib import Path\nout = Path('output')\nout /= 'charts'\nout.mkdir(parents=True, exist_ok=True)",
     "from pathlib import Path\nout = Path('report.pdf')\nout.unlink()", ("report.pdf",)),
    ("fname = 'export_' + 'q3'\nfname += '.csv'", "import os\nfname = 'stock.csv'\nos.remove(fname)", ("stock.csv",)),
    ("from pathlib import Path\nd = Path('.')\nd /= 'output'",
     "import shutil\nfrom pathlib import Path\nd = Path('docs')\nshutil.rmtree(d)", ("docs",)),
    ("def deeper():\n    global out\n    out /= 'charts'",
     "from pathlib import Path\nout = Path('report.pdf')\nout.unlink()", ("report.pdf",)),
], ids=["path-join", "text-add", "folder-join", "join-in-an-uncalled-function"])
def test_an_addition_before_a_name_is_bound_again_does_not_change_it(earlier, code, expected, snap):
    assert _files(code, (snap,), earlier=(earlier,)) == [("delete", expected)]
    same_cell = "import os\np = 'stock'\np += '.csv'\nprint(open(p).read())\np = 'report.pdf'\nos.remove(p)"
    assert "report.pdf" in _files(same_cell, (snap,))[0][1]


def test_a_list_name_bound_again_drops_what_was_added_before(snap):
    """An append made before the name was bound again grew the old list."""
    own = "files = ['tmp_a.csv']\nopen(files[0], 'w').write('x')\nfor f in files:\n    os.remove(f)"
    assert not _held("import os\n" + own, snap, earlier=("files = []\nfiles.append('stock.csv')",))
    assert not _held("import os\nfiles = []\nfiles.append('stock.csv')\nprint(files)\n" + own, snap)
    assert _held("import os\n" + own.replace("for f", "files.append('stock.csv')\nfor f"), snap)
    assert _held("import os\nfor f in files:\n    os.remove(f)", snap,
                 earlier=("files = ['tmp_a.csv']", "files.append('stock.csv')"))
    assert _held("import os\nfiles = []\nadd('stock.csv')\nfor f in files:\n    os.remove(f)", snap,
                 earlier=("def add(p):\n    files.append(p)",)), "a function's append runs when it is called"
    assert _held("import os\np = 'stock.csv'\np = p + ''\nos.remove(p)", snap)


def test_an_empty_project_holds_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    empty = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time())
    assert not _held("import os\nos.remove(os.environ['X'])", empty)


def test_a_cell_that_does_not_parse_holds_nothing(snap):
    assert not _held("def broken(:\n", snap)


def test_a_lone_surrogate_still_parses(snap):
    assert _held("import os\nos.remove('report.pdf')  # \udcff", snap)


def test_an_earlier_cell_that_does_not_parse_is_skipped(snap):
    assert _held("cur.execute('UPDATE t SET a = 1')", snap, earlier=("def broken(:", PG))


def _files(code: str, snapshots, *, earlier=()) -> list[tuple[str, tuple[str, ...]]]:
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=snapshots)
    return [(c.action, c.paths) for c in writes.held_files]


# ── Functions an earlier cell defined ─────────────────────────────────────

WIPE = "import os\ndef wipe(p):\n    os.remove(p)"


@pytest.mark.parametrize("earlier, code, expected", [
    ((WIPE,), "wipe('report.pdf')", [("delete", ("report.pdf",))]),
    ((WIPE,), "wipe(p='report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nwipe = lambda p: os.remove(p)",), "wipe('report.pdf')", [("delete", ("report.pdf",))]),
    (("import shutil\ndef stash(p):\n    shutil.move(p, 'archive/')",), "stash('report.pdf')",
     [("move", ("report.pdf",))]),
    (("import shutil\ndef clean():\n    shutil.rmtree('output')",), "clean()", [("delete", ("output",))]),
    ((WIPE, "def outer(q):\n    wipe(q)"), "outer('stock.csv')", [("delete", ("stock.csv",))]),
    ((WIPE,), "list(map(wipe, files))", [("delete", ())]),
    ((WIPE, "wipe('scratch_tmp.csv')"), "wipe('summary.md')", [("delete", ("summary.md",))]),
    (("import shutil\nclass Reset:\n    def go(self):\n        shutil.rmtree('output')",), "Reset().go()",
     [("delete", ("output",))]),
    (("import os\nclass Cleaner:\n    def run(self, p):\n        os.remove(p)\ncleaner = Cleaner()",),
     "cleaner.run('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nclass Base:\n    def run(self, p):\n        self.drop(p)\n    def drop(self, p):\n        os.remove(p)\n"
      "class Cleaner(Base):\n    pass",), "Cleaner().run('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nops = {'rm': lambda p: os.remove(p)}",), "ops['rm']('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nops = [lambda p: os.remove(p)]",), "ops[0]('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os, functools\nrm_report = functools.partial(os.remove, 'report.pdf')",), "rm_report()",
     [("delete", ("report.pdf",))]),
    ((WIPE, "import functools\nrm_report = functools.partial(wipe, 'report.pdf')"), "rm_report()",
     [("delete", ("report.pdf",))]),
    (("import os\ndef make():\n    def w(p):\n        os.remove(p)\n    return w\nwipe = make()",), "wipe('report.pdf')",
     [("delete", ("report.pdf",))]),
    (("import os\nops = dict(rm=lambda p: os.remove(p))",), "ops['rm']('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nclass Base:\n    def run(self, p):\n        os.remove(p)\nclass Child(Base):\n    def run(self, p):\n"
      "        super().run(p)",), "Child().run('report.pdf')", [("delete", ("report.pdf",))]),
    (("import os\nclass Tools:\n    rm = staticmethod(lambda p: os.remove(p))",), "Tools.rm('report.pdf')",
     [("delete", ("report.pdf",))]),
], ids=["def", "keyword", "lambda", "move", "no-params", "transitive", "passed-as-a-value", "new-call-only",
        "method-on-new-instance", "method-on-instance", "inherited-method-through-self", "dict-of-lambdas",
        "list-of-lambdas", "partial", "partial-of-helper", "closure-factory", "dict-call-of-lambdas",
        "method-through-super", "lambda-in-a-class-body"])
def test_a_function_an_earlier_cell_defined_is_read_at_each_call(earlier, code, expected, snap):
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert [(c.action, c.paths) for c in writes.held_files] == expected
    assert {(c.line, c.call) for c in writes.held_files} == {(1, code)}, "reported at the call"


def test_a_helper_defined_in_an_empty_project_is_held_where_it_is_later_called(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    empty = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time())
    assert not _held(WIPE + "\nwipe('scratch.csv')", empty)
    (tmp_path / "report.pdf").write_text("x")
    later = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert _held("wipe('report.pdf')", later, earlier=(WIPE + "\nwipe('scratch.csv')",))


@pytest.mark.parametrize("earlier, code", [
    ("import os\ndef save(p):\n    tmp = p + '.tmp'\n    open(tmp, 'w').write('x')\n    os.replace(tmp, p)",
     "save('lead_times.md')"),
    (WIPE, "wipe('scratch_tmp.csv')"),
    ("def q(t):\n    return f'UPDATE {t} SET a = 1'", "print(q('suppliers'))"),
    ("import os\nclass Cleaner:\n    def run(self, p):\n        os.remove(p)\ncleaner = Cleaner()",
     "cleaner.run('scratch_tmp.csv')"),
    ("class Thing:\n    def go(self):\n        return 1", "Thing().go()"),
], ids=["helper-temp-file", "helper-on-new-file", "statement-only-printed", "method-on-new-file",
        "method-that-deletes-nothing"])
def test_an_earlier_function_on_the_turns_own_files_raises_no_card(earlier, code, snap):
    assert not _held(code, snap, earlier=(earlier,))


@pytest.mark.parametrize("earlier, code, statement", [
    ("def bump():\n    cur.execute(\"UPDATE suppliers SET lead = 21 WHERE id = 'S005'\")", "bump()",
     "UPDATE suppliers SET lead = 21 WHERE id = 'S005'"),
    ("def bump(i):\n    cur.execute(f\"UPDATE suppliers SET lead = 21 WHERE id = '{i}'\")", "bump('S005')",
     "UPDATE suppliers SET lead = 21 WHERE id = 'S005'"),
    ("def q(t):\n    return 'UPDATE ' + t + ' SET a = 1'", "cur.execute(q('suppliers'))",
     "UPDATE suppliers SET a = 1"),
], ids=["literal-body", "parameter-filled-in", "returned-to-execute"])
def test_a_statement_inside_an_earlier_function_is_held_at_the_call(earlier, code, statement, snap):
    writes = find_cell_writes(code=code, earlier=_earlier((PG, earlier)), snapshots=(snap,))
    assert [(w.statement, w.line) for w in writes.sql] == [(statement, 1)]


# ── Lists of paths, shell commands, lookups ───────────────────────────────

@pytest.mark.parametrize("code, earlier", [
    ("import os\nold = []\nfor name in os.listdir('.'):\n    if name.endswith('.pdf'):\n        old.append(name)\n"
     "for f in old:\n    os.remove(f)", ()),
    ("import glob, os\nold = []\nold += glob.glob('*.pdf')\nfor f in old:\n    os.remove(f)", ()),
    ("import glob, os\nold = []\nold.extend(glob.glob('*.pdf'))\nfor f in old:\n    os.remove(f)", ()),
    ("import glob, os\nold = ()\nold += tuple(glob.glob('*.pdf'))\nfor f in old:\n    os.remove(f)", ()),
    ("import os\n[os.remove(x) for x in old]", ("old = []\nold.append('report.pdf')",)),
    ("import os\nfs = ['new.txt']\nfs.append('report.pdf')\nfor f in fs:\n    os.remove(f)", ()),
    ("import os\nfs = set()\nfs.add('report.pdf')\nfor f in fs:\n    os.remove(f)", ()),
    ("import glob, os\nold = [] + glob.glob('*.pdf')\nfor f in old:\n    os.remove(f)", ()),
    ("import os\ndef collect(acc):\n    acc.append('report.pdf')\nold = []\ncollect(old)\nfor f in old:\n    os.remove(f)",
     ()),
    ("import os\nold = []\ncollect(old)\nfor f in old:\n    os.remove(f)", ("def collect(acc):\n    acc.append('report.pdf')",)),
    ("import os\na = []\nb = a\nb.append('report.pdf')\nfor f in a:\n    os.remove(f)", ()),
    ("import os\nold = []\nold[:] = ['report.pdf']\nfor f in old:\n    os.remove(f)", ()),
    ("import os\nold = ['x']\nold[0] = 'report.pdf'\nfor f in old:\n    os.remove(f)", ()),
    ("import os\nold = [[]]\nold[0].append('report.pdf')\nfor f in old[0]:\n    os.remove(f)", ()),
    ("import os\nold = []\ncollect()\nfor f in old:\n    os.remove(f)", ("def collect():\n    old.append('report.pdf')",)),
    ("import os\nold = []\nColl().fill(old)\nfor f in old:\n    os.remove(f)",
     ("class Coll:\n    def fill(self, acc):\n        acc.append('report.pdf')",)),
], ids=["append-from-listdir", "plus-equals-glob", "extend", "tuple", "built-in-an-earlier-cell",
        "literal-grown", "set-add", "list-plus-list", "filled-by-a-helper", "filled-by-an-earlier-helper",
        "filled-through-another-name", "slice-assigned", "item-assigned", "inner-list-grown",
        "global-filled-by-an-earlier-helper", "filled-by-a-method"])
def test_paths_gathered_into_a_list_are_held(code, earlier, snap):
    """The filter in the first shape isn't read, so its card names every file
    the listing gives."""
    found = _files(code, (snap,), earlier=earlier)
    assert len(found) == 1 and found[0][0] == "delete" and "report.pdf" in found[0][1]


@pytest.mark.parametrize("code, expected", [
    ("import os\ncmd = 'rm report.pdf'\nos.system(cmd)", [("delete", ("report.pdf",))]),
    ("import subprocess\nargs = ['rm', 'report.pdf']\nsubprocess.run(args)", [("delete", ("report.pdf",))]),
    ("import os\ncmd = 'rm '\ncmd += 'report.pdf'\nos.system(cmd)", [("delete", ("report.pdf",))]),
    ("import os\nos.system(f'rm {name}')", [("delete", ())]),
    ("import os\nos.system('rm ' + name)", [("delete", ())]),
    ("import os\nos.system('rm {}'.format(name))", [("delete", ())]),
    ("import os\nos.system('rm %s' % name)", [("delete", ())]),
    ("import os\nroot = '.'\nos.system(f'rm -rf {root}')", [("delete", ())]),
    ("import subprocess\nsubprocess.run(['sh', '-c', 'rm report.pdf'])", [("delete", ("report.pdf",))]),
    ("import subprocess\nsubprocess.run('bash -lc \"rm report.pdf\"', shell=True)", [("delete", ("report.pdf",))]),
    ("import subprocess\nsubprocess.getoutput('rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import subprocess\nsubprocess.getstatusoutput('mv report.pdf x.pdf')", [("move", ("report.pdf",))]),
    ("import os\nos.system('mv -t archive report.pdf')", [("move", ("report.pdf",))]),
    ("import os\nos.system('mv --target-directory=/tmp/out report.pdf')", [("move", ("report.pdf",))]),
    ("import os\nos.system('sudo rm -f report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('ls *.pdf | xargs rm')", [("delete", ())]),
    ("import subprocess\nsubprocess.run(['find', '.', '-name', '*.pdf', '-delete'])", [("delete", ())]),
    ("import os\nos.system('find . -name \"*.pdf\" -exec rm {} \\\\;')", [("delete", ())]),
    ("import os\nos.system('git clean -fdx')", [("delete", ())]),
    ("import os\nos.spawnlp(os.P_WAIT, 'rm', 'rm', 'report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('rm $OLD')", [("delete", ())]),
    ("import os\nos.system('if [ -f report.pdf ]; then rm report.pdf; fi')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('for f in *.pdf; do rm \"$f\"; done')", [("delete", ())]),
    ("import os\ndef run(cmd):\n    os.system(cmd)\nrun('rm report.pdf')", [("delete", ("report.pdf",))]),
    ("exec(\"import os\\nos.remove('report.pdf')\")", [("delete", ("report.pdf",))]),
    ("import subprocess\nsubprocess.run('rm report.pdf'.split())", [("delete", ("report.pdf",))]),
    ("import subprocess, shlex\ncmd = 'rm -f report.pdf'\nsubprocess.run(shlex.split(cmd))", [("delete", ("report.pdf",))]),
    ("import subprocess\nnames = ['report.pdf']\nsubprocess.run(['rm'] + names)", [("delete", ("report.pdf",))]),
    ("import subprocess, glob\nargs = ['rm', '-f'] + glob.glob('*.pdf')\nsubprocess.run(args)", [("delete", ())]),
    ("import os\nos.system('mv -fvt /tmp/out report.pdf summary.md')", [("move", ("report.pdf", "summary.md"))]),
    ("import os\nos.system('timeout -s KILL 5 rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('stdbuf -o0 rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('ionice -c 3 rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('busybox rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('echo rm report.pdf | sh')", [("delete", ())]),
    ("import subprocess\nsubprocess.run(['sh'], input='rm report.pdf', text=True)", [("delete", ("report.pdf",))]),
    ("import os\nos.system('$(which rm) report.pdf')", [("delete", ())]),
    ("import os\nos.system('sudo -E rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('setsid rm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('# tidy up\\nrm report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.system('rm report.pdf # tidy up\\nmv summary.md x.md')",
     [("delete", ("report.pdf",)), ("move", ("summary.md",))]),
    ("import os\nos.system('# rm report.pdf\\necho done')", []),
    ("import subprocess\nc0 = ['rm', 'report.pdf']\nc1 = c0\nsubprocess.run(c1)", [("delete", ("report.pdf",))]),
    ("import pty\npty.spawn(['rm', 'report.pdf'])", [("delete", ("report.pdf",))]),
], ids=["named-command", "named-words", "built-up-command", "f-string", "plus", "format", "percent",
        "f-string-root", "sh-c", "bash-lc", "getoutput", "getstatusoutput", "mv-t", "mv-target-directory",
        "sudo", "xargs", "find-delete", "find-exec-rm", "git-clean", "spawnlp", "shell-variable",
        "if-then", "for-do", "helper-command", "exec-code", "split-text", "shlex-split", "list-plus-list",
        "list-plus-glob", "mv-flags-then-t", "timeout", "stdbuf", "ionice", "busybox", "piped-into-sh",
        "sh-input", "command-substitution", "sudo-keep-env", "setsid", "comment-line-first",
        "comment-ends-at-its-line", "commented-out", "aliased-words", "pty-spawn"])
def test_shell_deletes_and_moves_in_every_form(code, expected, snap):
    assert _files(code, (snap,)) == expected


@pytest.mark.parametrize("code, expected", [
    ("import os\ngetattr(os, 'remove')('report.pdf')", [("delete", ("report.pdf",))]),
    ("import shutil\ngetattr(shutil, 'rmtree')('output')", [("delete", ("output",))]),
    ("import os\nfn = getattr(os, 'remove')\nfn('report.pdf')", [("delete", ())]),
    ("__import__('os').remove('report.pdf')", [("delete", ("report.pdf",))]),
    ("from pathlib import Path\nPath.unlink(Path('report.pdf'))", [("delete", ("report.pdf",))]),
    ("from pathlib import Path\nPath.rename(Path('report.pdf'), 'x.pdf')", [("rename", ("report.pdf",))]),
    ("from pathlib import Path\nfor p in Path('.').glob('*.pdf'):\n    Path.unlink(p)", [("delete", ("report.pdf",))]),
    ("from pathlib import Path\nlist(map(Path.unlink, Path('.').glob('*.pdf')))", [("delete", ())]),
    ("import pathlib\npathlib.Path.rmdir(pathlib.Path('output'))", [("delete", ("output",))]),
    ("import os\ngetattr(os, 'remove', None)('report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nfn = 'remove'\ngetattr(os, fn)('report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\ngetattr(os, 'rem' + 'ove')('report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nvars(os)['remove']('report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\nos.__dict__['remove']('report.pdf')", [("delete", ("report.pdf",))]),
    ("import os\ngetattr(os, os.environ['FN'])('report.pdf')", [("delete", ())]),
    ("import os\ngetattr(os, 'rem' + suffix)('report.pdf')", [("delete", ())]),
    ("import os\nfor n in ['exists']:\n    print(getattr(os.path, n)('report.pdf'))", []),
], ids=["getattr-os", "getattr-shutil", "getattr-value", "dunder-import", "Path.unlink-unbound",
        "Path.rename-unbound", "Path.unlink-loop", "map-Path.unlink", "Path.rmdir-unbound", "getattr-default",
        "getattr-named-by-a-name", "getattr-named-by-a-sum", "vars", "dunder-dict", "getattr-unread-name",
        "getattr-named-at-run-time", "getattr-on-os-path"])
def test_a_delete_reached_by_name_or_unbound_is_held(code, expected, snap):
    assert _files(code, (snap,)) == expected


@pytest.mark.parametrize("code", [
    "import os\nfn = 'replace'\ngetattr(os, fn)('new.tmp', 'stock.csv')",
    "import shutil\nfn = 'copy'\ngetattr(shutil, fn)('new.csv', 'stock.csv')",
    "import shutil\nvars(shutil)['copyfile']('new.csv', 'stock.csv')",
    "from pathlib import Path\nfn = 'replace'\ngetattr(Path('new.tmp'), fn)('stock.csv')",
], ids=["os-replace", "shutil-copy", "vars-copyfile", "path-replace"])
def test_a_move_or_copy_reached_by_name_overwrites_what_it_lands_on(code, snap):
    """As the plain call does: the file it lands on, one the turn began with, is replaced."""
    assert _files(code, (snap,)) == [("overwrite", ("stock.csv",))]


def test_a_listing_names_files_before_folders_and_host_folders_last(snap):
    unlinked = _files("from pathlib import Path\nfor p in Path('.').iterdir():\n    p.unlink()", (snap,))
    assert unlinked == [("delete", ("report.pdf", "stock.csv", "summary.md"))], "unlink can't remove a folder"
    removed = _files("import os, shutil\nfor p in os.listdir('.'):\n    shutil.rmtree(p)", (snap,))
    assert removed == [("delete", ("report.pdf", "stock.csv", "summary.md", "docs", "output", ".anton", ".git"))]


@pytest.mark.parametrize("code", [
    "import os\nos.chdir('docs')\nos.remove('../report.pdf')",
    "import os\nos.remove('../{project}/report.pdf')",
    "import contextlib, os\nwith contextlib.chdir('docs'):\n    os.remove('a.pdf')",
    "from contextlib import chdir\nimport os\nwith chdir('docs'):\n    os.remove('a.pdf')",
    "import os\nos.system('cd docs && rm a.pdf')",
    "import subprocess\nsubprocess.run(['rm', 'a.pdf'], cwd='docs')",
], ids=["parent-after-chdir", "out-and-back-in", "contextlib-chdir", "from-contextlib", "shell-cd", "cwd-keyword"])
def test_a_relative_path_counts_from_every_folder_the_pad_changes_into(code, snap):
    assert _held(code.replace("{project}", snap.root.name), snap)


# ── The shared folder, links, case and names that look like globs ──────────

@pytest.fixture
def shared(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared")
    (root / "forecast.xlsx").write_text("x")
    (root / "team").mkdir()
    (root / "team" / "plan.docx").write_text("x")
    return snapshot_project_files(root=root, label="shared", taken_at=time.time() + 60)


@pytest.mark.parametrize("code, action", [
    ("import shutil\nshutil.rmtree({root!r})", "delete"),
    ("import shutil\nshutil.rmtree({root!r} + '/')", "delete"),
    ("import os\nos.system('rm -rf {root}')", "delete"),
    ("import shutil\nshutil.move({root!r}, '/tmp/elsewhere')", "move"),
    ("import os\nos.rename({root!r}, {root!r} + '.old')", "rename"),
], ids=["rmtree", "rmtree-slash", "rm-rf", "move", "rename"])
def test_the_shared_folder_itself_is_held_whole(code, action, snap, shared):
    writes = find_cell_writes(code=code.format(root=str(shared.root)), earlier=_earlier(()), snapshots=(snap, shared))
    assert writes.needs_approval()
    held = writes.held_files[0]
    assert (held.action, held.whole_shared, held.whole_project) == (action, True, False)


@pytest.mark.parametrize("code", [
    "import os\nos.chdir({root!r})\nos.remove('forecast.xlsx')",
    "import subprocess\nsubprocess.run(['rm', 'forecast.xlsx'], cwd={root!r})",
    "import os\nos.system('cd {root} && rm forecast.xlsx')",
], ids=["chdir", "cwd-keyword", "shell-cd"])
def test_a_relative_path_after_changing_into_the_shared_folder_is_held(code, snap, shared):
    found = _files(code.format(root=str(shared.root)), (snap, shared))
    assert found == [("delete", ("shared folder: forecast.xlsx",))]


def test_a_relative_path_after_a_chdir_in_an_earlier_cell_reaches_the_shared_folder(snap, shared):
    found = _files("import os\nos.remove('forecast.xlsx')", (snap, shared),
                   earlier=(f"import os\nos.chdir({str(shared.root)!r})",))
    assert found == [("delete", ("shared folder: forecast.xlsx",))]


def test_a_path_spelled_through_a_link_is_held(tmp_path):
    real = tmp_path / "real"
    (real / "proj").mkdir(parents=True)
    (real / "proj" / "report.pdf").write_text("x")
    (tmp_path / "link").symlink_to(real)
    snap = snapshot_project_files(root=real / "proj", label="project", taken_at=time.time() + 60)
    linked = tmp_path / "link" / "proj"
    assert _files(f"import os\nos.remove({str(linked / 'report.pdf')!r})", (snap,)) == [("delete", ("report.pdf",))]
    whole = find_cell_writes(code=f"import shutil\nshutil.rmtree({str(linked)!r})", earlier=_earlier(()), snapshots=(snap,))
    assert whole.held_files[0].whole_project
    given = snapshot_project_files(root=linked, label="project", taken_at=time.time() + 60)
    assert given.given_root == linked
    assert _files(f"import os\nos.remove({str(linked / 'report.pdf')!r})", (given,)) == [("delete", ("report.pdf",))]


def test_a_link_inside_the_project_is_its_own_entry(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "kept.csv").write_text("x")
    (tmp_path / "shortcut").symlink_to(tmp_path / "data")
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    found = _files(f"import os\nos.remove({str(tmp_path / 'shortcut')!r})", (snap,))
    assert found == [("delete", ("shortcut",))]


@pytest.mark.parametrize("call", [
    "os.remove({p!r})", "Path({p!r}).unlink()", "os.rename({p!r}, 'x.xlsx')", "shutil.move({p!r}, 'x.xlsx')",
    "subprocess.run(['rm', {p!r}])", "os.remove(os.path.join(os.getcwd(), {p!r}))",
])
@pytest.mark.parametrize("name", ["Q1 report [draft].xlsx", "data[1].csv"])
def test_a_name_with_glob_characters_matches_itself(call, name, tmp_path, monkeypatch):
    (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = "import os, shutil, subprocess\nfrom pathlib import Path\n" + call.format(p=name)
    assert [paths for _, paths in _files(code, (snap,))] == [(name,)]


def test_a_path_in_another_case_is_held_where_the_filesystem_ignores_case(tmp_path, monkeypatch):
    """Read as a filesystem that ignores case, as APFS does, whatever this
    one does: CI's is case-sensitive."""
    for rel in ("report.pdf", "stock.csv", "docs/a.pdf"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("anton.core.utils.write_check._folds_case", lambda _folder: True)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert snap.casefold
    assert _files("import os\nos.remove('REPORT.PDF')", (snap,)) == [("delete", ("report.pdf",))]
    assert _files("import shutil\nshutil.rmtree('Docs')", (snap,)) == [("delete", ("docs",))]
    assert _files(f"import os\nos.remove({str(snap.root).upper() + '/Stock.CSV'!r})", (snap,)) == [
        ("delete", ("stock.csv",))
    ]


# A step that saves a script and runs it, the script's text `{body}`, as the
# argv kind and as the source kind run it.
_SAVED_AND_RUN = (
    "from pathlib import Path\nimport subprocess, sys\nscript = {body!r}\npath = Path('job.py')\n"
    "path.write_text(script)\nsubprocess.run([sys.executable, str(path)])",
    "from pathlib import Path\nscript = {body!r}\npath = Path('job.py')\npath.write_text(script)\n"
    "exec(compile(path.read_text(), str(path), 'exec'))",
)


@pytest.mark.parametrize("step", ["{body}", *_SAVED_AND_RUN], ids=["cell", "argv", "source"])
@pytest.mark.parametrize("body, expected", [
    ("import os\nos.remove('current/old.csv')\n", [("delete", ("releases/v2/old.csv",))]),
    ("open('current/old.csv', 'w').write('z')\n", [("overwrite", ("releases/v2/old.csv",))]),
    ("import glob, os\nfor p in glob.glob('current/*.csv'):\n    os.remove(p)\n",
     [("delete", ("releases/v2/old.csv",))]),
    ("open('{root}/current/old.csv', 'w').write('z')\n", [("overwrite", ("releases/v2/old.csv",))]),
    ("import os\nos.remove('up/notes.txt')\n", [("delete", ("notes.txt",))]),
    ("open('current/summary.csv', 'w').write('new')\nprint(open('current/old.csv').read())\n", []),
    ("import glob, os\nfor p in glob.glob('cur*/old.csv'):\n    os.remove(p)\n", [("delete", ("releases/v2/old.csv",))]),
    ("import glob, os\nfor p in glob.glob('*/old.csv'):\n    os.remove(p)\n", [("delete", ("releases/v2/old.csv",))]),
    ("from pathlib import Path\nfor p in Path('.').glob('curren?/*.csv'):\n    p.write_text('x')\n",
     [("overwrite", ("releases/v2/old.csv",))]),
    ("import os\nos.remove(os.path.join('current', '..', 'keep.txt'))\n", [("delete", ("releases/keep.txt",))]),
    ("open('{root}/current/../keep.txt', 'w').write('x')\n", [("overwrite", ("releases/keep.txt",))]),
    ("import glob, os\nfor p in glob.glob('reports/*/summary.csv'):\n    os.remove(p)\n",
     [("delete", ("archive/2024/summary.csv",))]),
    ("import glob, os\nfor p in glob.iglob('reports/**/summary.csv', recursive=True):\n    os.remove(p)\n",
     [("delete", ("archive/2024/summary.csv",))]),
    ("from pathlib import Path\nfor p in Path('.').rglob('current/*.csv'):\n    p.write_text('x')\n",
     [("overwrite", ("releases/v2/old.csv",))]),
    ("import glob\nprint(sorted(glob.glob('**/*.csv', recursive=True)))\n", []),
])
def test_a_write_through_a_link_in_the_project_names_the_file_it_reaches(step, body, expected, tmp_path, monkeypatch):
    """The walk records a link to a folder but not what is under it, so a
    path through the link is read through it as well, on disk when the
    check runs, in a cell and in a saved script alike: a glob's matches
    among the links, and a `..` after a link from where the link points,
    as the system reads them, a `**` among each link below its folder, and
    a link back up the tree once; a new file there, or a read, stays free."""
    (tmp_path / "releases" / "v2").mkdir(parents=True)
    (tmp_path / "releases" / "v2" / "old.csv").write_text("a,b")
    (tmp_path / "releases" / "keep.txt").write_text("k")
    (tmp_path / "archive" / "2024").mkdir(parents=True)
    (tmp_path / "archive" / "2024" / "summary.csv").write_text("s")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "latest").symlink_to("../archive/2024")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "current").symlink_to("releases/v2")
    (tmp_path / "up").symlink_to(".")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = step.format(body=body.replace("{root}", str(tmp_path)))
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,), swaps=True)
    assert not writes.unchecked
    assert [(c.action, c.paths) for c in writes.held_files] == expected


@pytest.mark.parametrize("code", [
    "from pathlib import Path\nfor p in Path('.').rglob('*.tmp'):\n    p.unlink()",
    "from pathlib import Path\nfor p in Path('.').glob('*/a.tmp'):\n    p.unlink()",
], ids=["a-walk-below-it", "a-glob-across-it"])
def test_a_glob_past_a_link_whose_type_the_system_wont_give_is_read_with_no_error(code, tmp_path, monkeypatch):
    """A link that points at itself has no type the system gives, so the
    check counts it as a link it can't follow, and reads its neighbors."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.tmp").write_text("x")
    (tmp_path / "data" / "stale").symlink_to("stale")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert ("delete", ("data/a.tmp",)) in _files(code, (snap,))


def test_a_module_whose_place_the_lookup_fails_to_find_is_none(monkeypatch):
    """A lookup that fails, as a namespace package below another does when
    the check never imported its parent, finds no module, with no error."""
    from anton.core.utils import write_check

    def fails(*args, **kwargs):
        raise KeyError("parent")

    monkeypatch.setattr(write_check.importlib.machinery.PathFinder, "find_spec", fails)
    assert write_check._python_spec("anton_no_such_package.sub") is None


def test_a_script_write_built_from_a_long_concatenation_is_read_with_no_deep_recursion(tmp_path, monkeypatch):
    """A write in a saved script to a path built from a long `+` chain the
    check can't place holds the step, without exhausting recursion."""
    chain = " + ".join(f"'a{i}'" for i in range(900))
    code = _SAVED_SCRIPT.format(body=f"out = {chain}\nopen(out[:20], 'w').write('x')",
                                run="exec(compile(script, str(path), 'exec'))")
    assert _script_writes(tmp_path, monkeypatch, code).unchecked


def test_a_setting_stored_beside_a_long_concatenation_is_read_with_no_deep_recursion(tmp_path, monkeypatch):
    """A PYTHONPATH key stored in a dict whose other value is a long `+`
    chain leaves a print-only saved script read, without exhausting
    recursion."""
    monkeypatch.chdir(tmp_path)
    chain = " + ".join(["'<td>'"] * 1200)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(
        code="from pathlib import Path\nimport subprocess, sys\nPath('job.py').write_text(\"print('rows', 3)\\n\")\n"
             "subprocess.run([sys.executable, 'job.py'])",
        earlier=_earlier([f"cfg = {{'banner': {chain}}}\ncfg['PYTHONPATH'] = 'src'\nprint(len(cfg['banner']))"]),
        snapshots=(snap,), swaps=True,
    )
    assert not writes.needs_approval() and writes.scripts


def test_a_write_through_a_link_an_earlier_cell_made_is_held(tmp_path, monkeypatch):
    """A link made after the turn began is on disk when a later cell is
    checked, so a write through it names the file it reaches."""
    (tmp_path / "releases" / "v2").mkdir(parents=True)
    (tmp_path / "releases" / "v2" / "old.csv").write_text("a,b")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    (tmp_path / "current").symlink_to("releases/v2")
    assert _files("import os\nos.remove('current/old.csv')", (snap,),
                  earlier=("import os\nos.symlink('releases/v2', 'current')",)) == [
        ("delete", ("releases/v2/old.csv",))
    ]


@pytest.mark.parametrize("code, expected", [
    ("open('latest.csv', 'w').write('regenerated')", [("overwrite", ("reports/final.csv",))]),
    ("import shutil\nshutil.copy('old.csv', 'current')", [("overwrite", ("releases/v2/old.csv",))]),
    ("import os\nos.remove('latest.csv')", []),
    ("from pathlib import Path\nfor p in Path('.').rglob('latest.csv'):\n    p.write_text('x')",
     [("overwrite", ("reports/final.csv",))]),
])
def test_a_write_through_a_file_link_or_into_a_folder_link_an_earlier_cell_made(code, expected, tmp_path, monkeypatch):
    """A write that opens a link to a file an earlier cell made replaces
    the file it points at, and a copy into a link to a folder lands under
    the folder; a delete of the link removes only the link."""
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "final.csv").write_text("f")
    (tmp_path / "releases" / "v2").mkdir(parents=True)
    (tmp_path / "releases" / "v2" / "old.csv").write_text("a,b")
    (tmp_path / "old.csv").write_text("new")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    (tmp_path / "latest.csv").symlink_to("reports/final.csv")
    (tmp_path / "current").symlink_to("releases/v2")
    earlier = ("import os\nos.symlink('reports/final.csv', 'latest.csv')\nos.symlink('releases/v2', 'current')",)
    assert _files(code, (snap,), earlier=earlier) == expected


@pytest.mark.parametrize("code", [
    "open('sub/a\\x00b/c.txt', 'w').write('x')",
    "open('<root>/sub/a\\x00b/c.txt', 'w').write('x')",
    "import os\nos.remove('sub/a\\x00b/keep.txt')",
    "open('sub/a\\ud800b/c.txt', 'w').write('x')",
])
def test_a_path_the_system_refuses_is_read_without_a_crash(code, tmp_path, monkeypatch):
    """A NUL or an unpaired surrogate in a path makes the system refuse it
    as the check resolves links, so it reads as a path through none."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "keep.txt").write_text("k")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert _files(code.replace("<root>", str(tmp_path)), (snap,)) == []


@pytest.mark.parametrize("statement", ["import json.{parts}", "from json.{parts} import x"], ids=["import", "from"])
def test_a_launched_import_of_a_deep_dotted_name_is_read_without_a_crash(statement, tmp_path, monkeypatch):
    """The check finds where each part of a dotted name lies one part after
    another, so a name thousands of parts deep raises no recursion error:
    it loads what `json` loads, which a calendar.py beside it isn't."""
    (tmp_path / "calendar.py").write_text("import os\nos.remove('notes.txt')\n")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    launched = statement.format(parts=".".join(["a"] * 1500))
    code = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {launched!r}])"
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert not writes.unchecked and not writes.held_files


@pytest.mark.parametrize("step", ["{body}", *_SAVED_AND_RUN], ids=["cell", "argv", "source"])
def test_a_name_in_another_unicode_form_is_held_where_the_filesystem_ignores_it(step, tmp_path, monkeypatch):
    """Read as APFS reads names, whatever this filesystem does: `é` as one
    code point and as `e` and an accent name one file, so a write that
    spells the name the other way replaces it."""
    nfd, nfc = "cafe\u0301", "caf\u00e9"
    (tmp_path / f"{nfd}.txt").write_text("precious")
    (tmp_path / "Re\u0301sume\u0301").mkdir()
    (tmp_path / "Re\u0301sume\u0301" / "cv.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("anton.core.utils.write_check._folds_case", lambda _folder: True)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)

    def held(body: str) -> list[tuple[str, tuple[str, ...]]]:
        code = step.format(body=body)
        writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,), swaps=True)
        return [(c.action, c.paths) for c in writes.held_files]

    assert held(f"from pathlib import Path\nPath('{nfc}.txt').write_text('z')\n") == [("overwrite", (f"{nfd}.txt",))]
    assert held(f"import os\nos.remove('{str(tmp_path)}/{nfc.upper()}.TXT')\n") == [("delete", (f"{nfd}.txt",))]
    assert held("import os\nos.remove('r\u00e9sum\u00e9/cv.txt')\n") == [("delete", ("Re\u0301sume\u0301/cv.txt",))]
    assert held(f"open('{nfc}_v2.txt', 'w').write('new')\n") == []
    # A glob lists a name as the disk spells it, so `cafe*` names it.
    assert held("import glob, os\nfor p in glob.glob('cafe*'):\n    os.remove(p)\n") == [("delete", (f"{nfd}.txt",))]


def _windows_os(monkeypatch) -> None:
    """The check's `os` with Windows paths: `ntpath` for `os.path` and `\\`
    between parts. On another system `ntpath.realpath` is `abspath`, as
    Windows's own is for a path that passes no link."""
    import ntpath

    win = SimpleNamespace(**{name: getattr(os, name) for name in dir(os) if not name.startswith("__")})
    win.path, win.sep, win.altsep = ntpath, "\\", "/"
    monkeypatch.setattr("anton.core.utils.write_check.os", win)


@pytest.mark.parametrize("code, expected", [
    (r"open(r'C:\proj\reports\summary.csv', 'w').write('y')", [("overwrite", ("reports/summary.csv",))]),
    ("open('C:/proj/reports/summary.csv', 'w').write('y')", [("overwrite", ("reports/summary.csv",))]),
    (r"import os" "\n" r"os.remove(r'c:\PROJ\Data\2024\clean.csv')", [("delete", ("data/2024/clean.csv",))]),
    ("import os\nopen(os.path.join(r'C:\\proj', 'reports', 'summary.csv'), 'w').write('y')",
     [("overwrite", ("reports/summary.csv",))]),
    (r"from pathlib import Path" "\n" r"Path(r'C:\proj\notes.txt').write_text('y')", [("overwrite", ("notes.txt",))]),
    (r"open(r'C:\proj\reports\new.csv', 'w').write('y')", []),
    (r"open(r'C:\other\reports\summary.csv', 'w').write('y')", []),
])
def test_an_absolute_windows_path_to_a_nested_file_is_held(code, expected, monkeypatch):
    """On Windows the root and a real path come with `\\` between their
    parts, and the check spells paths with `/`, so both are compared with
    `/`: a nested turn-start file is held at any depth."""
    _windows_os(monkeypatch)
    files = frozenset({"notes.txt", "reports/summary.csv", "data/2024/clean.csv"})
    dirs = frozenset({"reports", "data", "data/2024"})
    snap = ProjectSnapshot(root=Path("C:\\proj"), label="project", files=files, dirs=dirs,
                           taken_at=time.time() + 60, casefold=True,
                           spellings={p.casefold(): p for p in (*files, *dirs)})
    assert snap.roots() == ("C:/proj",)
    assert _files(code, (snap,)) == expected


# ── The card ──────────────────────────────────────────────────────────────
#
# One Approve runs the whole cell, so the card shows every statement and
# every file whole, as code. Cowork renders the card as Markdown.

def test_the_card_text_holds_the_whole_statement_and_scrubs_it(snap):
    token = "ya29." + "a" * 30
    code = PG + (
        'cur.execute("""UPDATE suppliers\n   SET lead_time_days = 21, note = \'' + token + "'\n"
        '   WHERE supplier_id = %s""", ("' + token + '",))'
    )
    write = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,)).sql[0]
    assert write.statement == (
        "UPDATE suppliers\nSET lead_time_days = 21, note = '[REDACTED_TOKEN]'\nWHERE supplier_id = %s"
    )
    assert write.values == "('[REDACTED_TOKEN]',)"
    assert token not in _card(code, snap)


def test_every_write_in_one_string_is_on_the_card(snap):
    card = _card(PG + 'cur.execute("UPDATE suppliers SET a = 1 WHERE id = 5; DROP TABLE suppliers_audit")', snap)
    assert _fenced(card) == ["UPDATE suppliers SET a = 1 WHERE id = 5", "DROP TABLE suppliers_audit"]


def test_every_write_in_a_cell_is_on_the_card(snap):
    deletes = [f"DELETE FROM orders WHERE region = 'r{i}'" for i in range(4)]
    code = PG + "".join(f'cur.execute("{d}")\n' for d in deletes) + "cur.execute('DROP TABLE customers')"
    card = _card(code, snap)
    assert _fenced(card) == [*deletes, "DROP TABLE customers"]
    assert "more" not in card


def test_every_file_a_delete_names_is_on_the_card(tmp_path, monkeypatch):
    names = [f"report_{i}.csv" for i in range(7)]
    for name in names:
        (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    card = _card("import glob, os\nfor f in glob.glob('report_*.csv'):\n    os.remove(f)", snapshot)
    assert _fenced(card) == ["\n".join(names)]
    assert "more" not in card


def test_a_long_statement_and_its_values_are_on_the_card_whole(snap):
    sets = ", ".join(f"col_{i:03d} = 'value_{i:03d}'" for i in range(30))
    statement = f"UPDATE customers SET {sets} WHERE region = 'EMEA' AND active"
    assert len(statement) > 700
    assert _fenced(_card(PG + f'cur.execute("{statement}")', snap)) == [statement]
    note = "b" * 250
    code = PG + f"cur.execute('UPDATE orders SET note = %s, price = %s WHERE id = %s', ('{note}', 0, 7))"
    assert _fenced(_card(code, snap)) == [
        f"UPDATE orders SET note = %s, price = %s WHERE id = %s\nwith values ('{note}', 0, 7)"
    ]


def test_the_card_keeps_the_statements_own_lines(snap):
    """A `--` comment keeps to its own line, so the OR after it still reads
    as SQL, and a literal keeps its spaces."""
    card = _card(PG + 'cur.execute("""DELETE FROM t WHERE id = 5 -- one row\n    OR 1 = 1""")', snap)
    assert _fenced(card) == ["DELETE FROM t WHERE id = 5 -- one row\nOR 1 = 1"]
    spaced = _card(PG + "cur.execute(\"UPDATE t SET a = 1\\n -- keep\\n WHERE b = 'x  y'\")", snap)
    assert _fenced(spaced) == ["UPDATE t SET a = 1\n-- keep\nWHERE b = 'x  y'"]
    indented = PG + 'def go():\n    cur.execute("""\n        UPDATE t\n        SET a = 1\n          + 2\n    """)\ngo()'
    assert _fenced(_card(indented, snap)) == ["UPDATE t\nSET a = 1\n  + 2"]


def test_file_names_and_the_quoted_code_reach_the_card_as_code(tmp_path, monkeypatch):
    names = ["src/__init__.py", "![x](http:leak.example.com).png", "<details open>x.txt", "a```b.txt"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    for name in names:
        card = _card(f"import os\nos.remove({name!r})", snapshot)
        assert _fenced(card) == [name]
        assert f"This step would delete {name}" not in card
    assert "~~~\na```b.txt\n~~~" in _card("import os\nos.remove('a```b.txt')", snapshot), (
        "a name with three backticks in a row goes in a tilde fence"
    )
    picked = _card("import os\nos.remove(os.path.join(os.path.dirname(__file__), 'old.csv'))", snapshot)
    assert _fenced(picked) == ["os.remove(os.path.join(os.path.dirname(__file__), 'old.csv'))"]


def test_a_call_split_across_lines_is_quoted_whole(snap):
    call = "shutil.rmtree(\n    os.environ['TARGET'],\n    ignore_errors=True,\n)"
    writes = find_cell_writes(code="import os, shutil\n" + call, earlier=_earlier(()), snapshots=(snap,))
    assert writes.held_files[0].call == call
    assert _fenced(_card_prompt(writes)) == [call]
    nested = "import os\nfor d in os.environ['DIRS'].split():\n    os.remove(\n        d)"
    assert find_cell_writes(code=nested, earlier=_earlier(()), snapshots=(snap,)).held_files[0].call == "os.remove(\n    d)"
    helper = find_cell_writes(code="wipe(\n    os.environ['X'],\n)", earlier=_earlier((WIPE,)), snapshots=(snap,))
    assert helper.held_files[0].call == "wipe(\n    os.environ['X'],\n)", "reported at the whole call"


def test_html_comment_marks_on_the_card_are_split(snap):
    """Cowork drops `<!-- ... -->` from the card before it reads the Markdown,
    fences included, and everything after an unclosed `<!--`."""
    card = _card(PG + "cur.execute(\"DELETE FROM orders WHERE note = '<!--' OR 1=1 OR note = '-->' AND id = 5\")", snap)
    assert "<!--" not in card and "-->" not in card
    assert _fenced(card) == ["DELETE FROM orders WHERE note = '<\u200b!--' OR 1=1 OR note = '--\u200b>' AND id = 5"]
    unclosed = _card(PG + "cur.execute(\"INSERT INTO t (body) VALUES ('<!-- header'); DROP TABLE customers\")", snap)
    assert "<!--" not in unclosed
    assert _fenced(unclosed) == ["INSERT INTO t (body) VALUES ('<\u200b!-- header')", "DROP TABLE customers"]


def test_a_part_picked_at_run_time_shows_the_code_that_fills_it(snap):
    code = PG + (
        "for r in rows:\n"
        "    cur.execute(f\"UPDATE suppliers SET lead_time_days = {r.new} WHERE supplier_id = '{r.id}'\")"
    )
    card = _card(code, snap)
    assert _fenced(card) == ["UPDATE suppliers SET lead_time_days = {r.new} WHERE supplier_id = '{r.id}'"]
    assert "A part in braces, `{...}`, is the code that fills in that value when the step runs." in card
    assert "_x_" not in card
    assert _fenced(_card(PG + "cur.execute('DROP TABLE ' + t)", snap)) == ["DROP TABLE {t}"]
    joined = _card(PG + "cur.execute(f\"DELETE FROM orders WHERE id IN ({','.join(map(str, ids))})\")", snap)
    assert _fenced(joined) == ["DELETE FROM orders WHERE id IN ({','.join(map(str, ids))})"]
    assert "braces" not in _card(PG + "cur.execute('DROP TABLE t')", snap)


@pytest.mark.parametrize("tail", [
    "CALL purge_all()",
    "COPY t TO PROGRAM 'rm -rf ~'",
    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity",
])
def test_every_statement_in_a_string_with_a_write_is_on_the_card(tail, snap):
    """One Approve runs the whole string, so a statement the check doesn't
    hold for still runs, and the card shows it."""
    text = f"UPDATE t SET a=1 WHERE id=5; {tail}"
    assert _fenced(_card(PG + f'cur.execute("{text}")', snap)) == ["UPDATE t SET a=1 WHERE id=5", tail]
    earlier = _card(PG + "cur.execute(q)", snap, earlier=(f'q = "{text}"',))
    assert _fenced(earlier) == ["UPDATE t SET a=1 WHERE id=5", tail]


@pytest.mark.parametrize("code, first", [
    ("cur.execute(f'UPDATE t SET a = 1 WHERE id = 5; {extra_sql}')", "UPDATE t SET a = 1 WHERE id = 5"),
    ("cur.execute('UPDATE t SET a = 1 WHERE id = 5; ' + extra_sql)", "UPDATE t SET a = 1 WHERE id = 5"),
    ("stmts = ['DELETE FROM a WHERE id = 1']\nstmts.append(extra_sql)\ncur.execute('; '.join(stmts))",
     "DELETE FROM a WHERE id = 1"),
], ids=["f-string", "concat", "join"])
def test_a_statement_picked_at_run_time_after_a_semicolon_is_on_the_card(code, first, snap):
    card = _card(PG + code, snap)
    assert _fenced(card) == [first, "{extra_sql}"]
    assert "A part in braces, `{...}`, is the code that fills in that value when the step runs." in card


@pytest.mark.parametrize("write, lead, overwritten", [
    ("open('report.pdf', 'w').write('gone')", "This step would overwrite:", "report.pdf"),
    ("Path('summary.md').write_text('')", "This step would overwrite:", "summary.md"),
    ("open('.anton/artifacts/dash/index.html', 'w').write('v2')", "This step would also overwrite:",
     ".anton/artifacts/dash/index.html"),
    ("open('summary.md', 'a').write('more')", "This step would also append to:", "summary.md"),
], ids=["held-open", "held-write-text", "agents-own-file", "append"])
def test_an_overwrite_beside_a_held_delete_is_on_the_card(write, lead, overwritten, snap):
    """A held overwrite is named as any held change is. An append, or an
    overwrite of the agent's own file, raises no card on its own, but the
    Approve runs it too, so the card names it as well."""
    card = _card(f"import os\nfrom pathlib import Path\nos.remove('stock.csv')\n{write}", snap)
    assert "This step would delete:" in card and lead in card
    assert _fenced(card) == ["stock.csv", overwritten]


def test_the_card_quotes_a_statement_through_its_end(snap):
    """Nothing after the last word the check reads is cut: a trailing comment
    stays, a carriage return ends a `--` comment as Postgres ends it, a `#`
    line stays, and a literal keeps its line breaks and spaces."""
    def statement(code: str) -> str:
        return find_cell_writes(code=PG + code, earlier=_earlier(()), snapshots=(snap,)).sql[0].statement

    assert statement('cur.execute("DELETE FROM t WHERE id = 5 -- one row\\rOR 1 = 1")') == (
        "DELETE FROM t WHERE id = 5 -- one row\nOR 1 = 1"
    )
    assert statement('cur.execute("UPDATE t SET a = 1 WHERE id = 5 -- and more")') == (
        "UPDATE t SET a = 1 WHERE id = 5 -- and more"
    )
    assert statement('cur.execute("""DELETE FROM t WHERE id = 5\n#0 OR TRUE""")') == (
        "DELETE FROM t WHERE id = 5\n#0 OR TRUE"
    )
    assert statement("cur.execute(\"UPDATE t SET body = 'line1   \\n      indented' WHERE id = 1\")") == (
        "UPDATE t SET body = 'line1   \n      indented' WHERE id = 1"
    )


@pytest.mark.parametrize("code, fenced", [
    ("sid = 'S005'\ncur.execute(\"DELETE FROM suppliers WHERE id = '%s'\" % sid)",
     "DELETE FROM suppliers WHERE id = '{sid}'"),
    ("cur.execute('DELETE FROM %s WHERE id = %s' % p)", "DELETE FROM {p[0]} WHERE id = {p[1]}"),
    ("cur.execute('DELETE FROM {} WHERE id = 1'.format(tbl))", "DELETE FROM {tbl} WHERE id = 1"),
    ("cur.execute('DELETE FROM t WHERE id = {!r}'.format('x'))", "DELETE FROM t WHERE id = {'x'}"),
    ("from psycopg2 import sql\n"
     "cur.execute(sql.SQL('DELETE FROM {} WHERE id = %s').format(sql.Identifier(tbl)), (5,))",
     "DELETE FROM {sql.Identifier(tbl)} WHERE id = %s\nwith values (5,)"),
], ids=["percent-name", "percent-tuple-name", "format-name", "format-conversion", "psycopg2-sql"])
def test_a_format_shows_the_code_that_fills_each_field(code, fenced, snap):
    card = _card(PG + code, snap)
    assert _fenced(card) == [fenced]
    assert "A part in braces" in card


@pytest.mark.parametrize("code, values", [
    ("cur.execute(query='DELETE FROM t WHERE id = %s OR region = %s', vars=(5, 'all'))", "(5, 'all')"),
    ("c.execute(text('DELETE FROM t WHERE id = :id OR region = :r'), parameters={'id': 5, 'r': 'all'})",
     "{'id': 5, 'r': 'all'}"),
    ("params = (5, 'all')\ncur.execute('DELETE FROM t WHERE id = %s OR region = %s', params)", "(5, 'all')"),
    ("params = [5]\nparams.append('all')\ncur.execute('DELETE FROM t WHERE id = %s OR region = %s', params)",
     "{params}"),
], ids=["vars-keyword", "parameters-keyword", "tuple-name", "list-name"])
def test_the_values_a_statement_runs_with_are_on_the_card(code, values, snap):
    code = PG + "from sqlalchemy import text\n" + code
    assert find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,)).sql[0].values == values


def test_a_literal_that_looks_like_a_placeholder_is_quoted_as_written(snap):
    card = _card(PG + "cur.execute(f\"UPDATE t SET tag = 'a_x_0_b' WHERE id = {i}\")", snap)
    assert _fenced(card) == ["UPDATE t SET tag = 'a_x_0_b' WHERE id = {i}"]


def test_a_token_value_after_a_line_break_is_scrubbed(snap):
    token = "abcdefghijklmnopqrstuvwxyz0123456789"
    for key in ("access_token=\\n", "refresh_token\\n", "access_token\\n=\\n", "client_secret:\\n\\t"):
        card = _card(PG + f"cur.execute(\"UPDATE cfg SET v = '{key}{token}' WHERE id = 1\")", snap)
        assert token not in card and "[REDACTED_TOKEN]" in card, key


@pytest.mark.parametrize("sql, shown", [
    ("UPDATE cfg SET v = 'access_token=\\n{t}' WHERE id = 1", "UPDATE cfg SET v = 'access_token=\n[REDACTED_TOKEN]' WHERE id = 1"),
    ("UPDATE cfg SET v = 'access_token={t}' WHERE id = 1", "UPDATE cfg SET v = 'access_token=[REDACTED_TOKEN]' WHERE id = 1"),
    ("UPDATE cfg SET access_token = '{t}' WHERE id = 1", "UPDATE cfg SET access_token = '[REDACTED_TOKEN]' WHERE id = 1"),
    ("UPDATE cfg SET v = $$access_token=\\n{t}$$ WHERE id = 1",
     "UPDATE cfg SET v = $$access_token=\n[REDACTED_TOKEN]$$ WHERE id = 1"),
    ("UPDATE cfg SET v = 1 /* access_token={t} */ WHERE id = 1",
     "UPDATE cfg SET v = 1 /* access_token=[REDACTED_TOKEN]*/ WHERE id = 1"),
], ids=["next-line", "same-line", "key-before-the-literal", "dollar-quoted", "comment"])
def test_a_scrubbed_token_leaves_the_where_on_the_card(sql, shown, snap):
    """The scrubber hides only the token: the WHERE after it, which says
    which rows change, stays on the card."""
    token = "abcdefghijklmnopqrstuvwxyz0123456789"
    card = _card(PG + f"cur.execute(\"{sql.format(t=token)}\")", snap)
    assert token not in card
    assert _fenced(card) == [shown]


@pytest.mark.parametrize("sql", [
    "UPDATE users SET access_token = NULL WHERE tenant_id = 42",
    "UPDATE sessions SET access_token = NULL WHERE expires_at < now()",
    "UPDATE t SET refresh_token = NULL WHERE id = 1",
    "UPDATE sessions SET client_secret = NULL WHERE app_id = 3",
    "UPDATE cfg SET client_secret = DEFAULT WHERE id = 1",
    "DELETE FROM tokens WHERE access_token = abcdefghijklmnopqrstu OR 1 = 1",
], ids=["null", "null-before-a-call", "refresh-token", "client-secret", "default", "compared-to-a-column"])
def test_an_unquoted_token_column_keeps_the_where_on_the_card(sql, snap):
    """A token column set to NULL or DEFAULT, or compared to another column,
    has no secret to hide: the card quotes the statement whole, its WHERE
    and an `OR 1 = 1` that widens it included."""
    card = _card(PG + f'cur.execute("{sql}")', snap)
    assert _fenced(card) == [sql]


def test_a_token_in_a_dict_the_address_is_built_from_is_scrubbed_on_the_card():
    """The run-time code for an address is unparsed, with a space after each
    dict colon, so the token stands as a word of its own there."""
    token = "abcdefghijklmnopqrstuvwxyz0123456789"
    writes = find_cell_writes(code=f"import requests\nrequests.delete(make_url({{'access_token': '{token}'}}))",
                              earlier=_earlier(()), snapshots=())
    [request] = writes.http
    assert request.url_code == "make_url({'access_token': '[REDACTED_TOKEN]'})"
    assert token not in _card_prompt(writes)


@pytest.mark.parametrize("values", [
    "('access_token=\\n{t}', 1)",
    "{{'v': 'refresh_token\\n{t}', 'id': 1}}",
], ids=["tuple", "dict"])
def test_a_token_in_the_values_is_scrubbed_on_the_card(values, snap):
    """The values line is unparsed code, where a line break shows as an
    escape; the token is scrubbed in the value itself, before that."""
    token = "abcdefghijklmnopqrstuvwxyz0123456789"
    code = PG + f"cur.execute('UPDATE cfg SET v = %(v)s WHERE id = %(id)s', {values.format(t=token)})"
    card = _card(code, snap)
    assert token not in card and "WHERE id" in card


def test_a_name_that_does_not_show_as_itself_is_escaped(tmp_path, monkeypatch):
    """A line break or a direction override in a name would misdraw it, so it
    shows as Python writes it, in quotes; so does a name that starts with a
    quote, which would read as one of those."""
    for name in ("a\nb.csv", "rlo\u202efdp.exe", "'quoted'.csv", "plain.csv"):
        (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(code="import os\nfor f in os.listdir('.'):\n    os.remove(f)",
                              earlier=_earlier(()), snapshots=(snapshot,))
    card = _card_prompt(writes)
    [listed] = _fenced(card)
    assert sorted(listed.split("\n")) == sorted(["'a\\nb.csv'", "'rlo\\u202efdp.exe'", "\"'quoted'.csv\"", "plain.csv"])
    assert "A name in quotes is written with escapes" in card
    refusal = _refusal(writes, "cancelled").content
    assert "`'a\\nb.csv'`" in refusal and "a\nb.csv" not in refusal and "\u202e" not in refusal


# The code Cowork's math pass skips (`_MD_CODE_REGION` in cowork's
# MarkdownContent.jsx). It rewrites a `$` or `\(` anywhere else, fences included.
_COWORK_CODE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)")


def test_cowork_s_math_pass_skips_every_fence_on_the_card(tmp_path, monkeypatch, snap):
    sql = _card(PG + "cur.execute(\"UPDATE t SET note = '```' WHERE id = 1; "
                     "CREATE FUNCTION f() RETURNS void AS $body$ DELETE FROM audit $body$ LANGUAGE sql\")", snap)
    assert "$" not in _COWORK_CODE.sub("", sql)
    for name in ("a```b.txt", "b $x$.csv", "c \\(y\\).csv", "d~~~e```f $z$.csv"):
        (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    card = _card("import os\nfor f in os.listdir('.'):\n    os.remove(f)", snapshot)
    outside = _COWORK_CODE.sub("", card)
    assert "$" not in outside and "\\(" not in outside
    assert card.count("~~~") == 2, "a run of three tildes in a name can't end the tilde fence"


@pytest.mark.parametrize("action", ["delete", "overwrite"])
def test_the_refusal_names_the_first_paths_and_the_card_names_them_all(action):
    paths = tuple(f"many/f_{i:05d}.csv" for i in range(25))
    writes = CellWrites(files=(FileChange(action=action, paths=paths, call="os.remove(f)", line=3),))
    refusal = _refusal(writes, "cancelled").content
    assert "`many/f_00019.csv` and 5 more." in refusal and "f_00020" not in refusal
    assert _fenced(_card_prompt(writes)) == ["\n".join(paths)]


def test_the_refusal_names_the_first_requests_and_data_changes_and_the_card_names_them_all():
    urls = [f"https://erp.example.com/api/s/{i:05d}" for i in range(25)]
    requests = CellWrites(http=tuple(
        HttpWrite(method="PUT", url=url, call=f"requests.put({url!r})", line=i) for i, url in enumerate(urls)
    ))
    refusal = _refusal(requests, "cancelled").content
    assert "`https://erp.example.com/api/s/00019`; send 5 more such requests." in refusal
    assert "s/00020" not in refusal and all(url in _fenced(_card_prompt(requests)) for url in urls)
    calls = CellWrites(calls=tuple(CallWrite(via="redis", call=f"r.set('k{i:05d}', 1)", line=i) for i in range(25)))
    refusal = _refusal(calls, "cancelled").content
    assert "`r.set('k00019', 1)`; make 5 more such data changes." in refusal and "k00020" not in refusal
    assert _card_prompt(calls).count("This step would change data in Redis:") == 25


def test_fences_and_code_spans_take_linear_time():
    """The fence length used to grow one backtick per scan of the text."""
    with _cpu_time_under(1):
        _fence("`" * 200_000)
        _code_span("`" * 200_000)


# ── Snapshots ─────────────────────────────────────────────────────────────

def test_the_snapshot_keeps_artifacts_and_skips_the_hosts_own_folders(snap):
    assert ".anton/artifacts/dash/index.html" in snap.files
    assert ".anton/memory/notes.md" not in snap.files
    assert ".anton" in snap.dirs
    assert ".git" in snap.unwalked and ".git/index" not in snap.files
    assert snap.holds(rel=".git/index"), "a path under an unwalked folder counts as existing"
    assert ".anton/memory" in snap.unwalked and snap.holds(rel=".anton/memory/notes.md")


def test_every_host_file_under_dot_anton_counts_as_existing(tmp_path, monkeypatch):
    for rel in (".anton/anton.md", ".anton/.env", ".anton/memory/rules.md",
                ".anton/scratchpad-venvs/main/bin/python", ".anton/skill_drafts/weekly/SKILL.md"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert {".anton/anton.md", ".anton/.env", ".anton/skill_drafts/weekly/SKILL.md"} <= snap.files
    assert snap.unwalked == {".anton/memory", ".anton/scratchpad-venvs"}, "venvs aren't walked"
    for code in ("import os\nos.remove('.anton/anton.md')",
                 "import os\nos.rename('.anton/.env', '.anton/env.bak')",
                 "import shutil\nshutil.rmtree('.anton/memory')",
                 "import shutil\nshutil.rmtree('.anton/skill_drafts/weekly')"):
        assert _held(code, snap), code


def test_a_temp_file_renamed_into_place_under_anton_output_raises_no_card(tmp_path, monkeypatch):
    """The CLI saves what it makes under .anton/output: the walk records it."""
    (tmp_path / ".anton/output").mkdir(parents=True)
    (tmp_path / ".anton/output/old.html").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    assert ".anton/output/old.html" in snap.files and ".anton/output" not in snap.unwalked
    for code in ("import os\nopen('.anton/output/r.tmp', 'w').write('x')\n"
                 "os.replace('.anton/output/r.tmp', '.anton/output/r.html')",
                 "import os\nopen('.anton/output/r.tmp', 'w').write('x')\nos.remove('.anton/output/r.tmp')"):
        assert not _held(code, snap), code
    assert _held("import os\nos.remove('.anton/output/old.html')", snap)


def test_a_glob_into_a_folder_the_walk_did_not_record_still_matches(snap, tmp_path):
    assert _files("import glob, os\nfor f in glob.glob('.git/*'):\n    os.remove(f)", (snap,)) == [
        ("delete", (".git/index",))
    ]
    assert _files("from pathlib import Path\nfor p in Path('.').rglob('index'):\n    p.unlink()", (snap,)) == [
        ("delete", (".git/index",))
    ]
    for d in ("d1", "d2"):
        (tmp_path / "big" / d).mkdir(parents=True)
        for i in range(10):
            (tmp_path / "big" / d / f"r{i}.pdf").write_text("x")
    capped = snapshot_project_files(root=tmp_path / "big", label="project", taken_at=time.time() + 60, cap=5)
    assert not capped.complete
    pattern = str(tmp_path / "big" / "d2" / "*.pdf")
    found = _files(f"import glob, os\nfor f in glob.glob({pattern!r}):\n    os.remove(f)", (capped,))
    assert found and len(found[0][1]) == 10


def test_a_check_reads_each_folder_once_per_pattern(snap, monkeypatch):
    """Loops that share a name each read every earlier loop's pattern too;
    the disk is read once per pattern and folder in one check."""
    from anton.core.utils.write_check import ProjectSnapshot

    reads: list[tuple[str, str]] = []
    on_disk = ProjectSnapshot._on_disk

    def counting(self, *, pattern: str, start: str, older: bool, made=None) -> list[str]:
        reads.append((pattern, start))
        return on_disk(self, pattern=pattern, start=start, older=older, made=made)

    monkeypatch.setattr(ProjectSnapshot, "_on_disk", counting)
    code = "from pathlib import Path\n" + "\n".join(
        f"for f in Path('.').rglob('*.ext{i}'):\n    f.unlink()" for i in range(6)
    )
    assert not _held(code, snap)
    assert reads and len(reads) == len(set(reads)) == 6 * len(snap.unwalked)


def test_ordinary_projects_stay_under_the_cap(tmp_path):
    """Above the old 20,000-entry cap the walk stayed set-based, so a file
    the turn touched before deleting it still counts as existing."""
    for i in range(20_050):
        os.close(os.open(tmp_path / f"f{i}", os.O_CREAT | os.O_WRONLY))
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time())
    assert snap.complete
    os.utime(tmp_path / "f20049", (time.time() + 5, time.time() + 5))
    assert snap.holds(rel="f20049")


def test_past_the_cap_an_older_file_still_counts(tmp_path):
    for i in range(30):
        (tmp_path / f"f{i}.csv").write_text("x")
    capped = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60, cap=10)
    assert not capped.complete
    assert all(capped.holds(rel=f"f{i}.csv") for i in range(30))
    assert not capped.holds(rel="missing.csv")


def test_past_the_cap_only_a_file_the_pads_cells_made_is_new(tmp_path, monkeypatch):
    """A file the turn changed counts as existing unless a cell's write left
    it new: an append or a touch keeps what it held."""
    names = [f"d{d}/f{i}.csv" for d in range(6) for i in range(5)]
    for rel in names:
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("x")
    taken_at = time.time()
    capped = snapshot_project_files(root=tmp_path, label="project", taken_at=taken_at, cap=10)
    assert not capped.complete
    unrecorded = [rel for rel in names if rel not in capped.files]
    folder = unrecorded[0].split("/")[0]
    old, touched = [rel for rel in unrecorded if rel.startswith(folder + "/")][:2]
    new = f"{folder}/new.csv"
    os.utime(tmp_path / old, (taken_at - 60, taken_at - 60))
    (tmp_path / new).write_text("x")
    for rel in (touched, new):
        os.utime(tmp_path / rel, (taken_at + 5, taken_at + 5))
    monkeypatch.chdir(tmp_path)
    assert capped.holds(rel=old)
    assert capped.holds(rel=touched), "with no cells read, a path the walk didn't record counts"
    made = (f"open({new!r}, 'w').write('x')",)
    assert not _held(f"import os\nos.remove({new!r})", capped, earlier=made), "the turn's own file gets no card"
    for earlier in (f"open({touched!r}, 'a').write('x')", f"import os\nos.utime({touched!r})"):
        assert _files(f"import os\nos.remove({touched!r})", (capped,), earlier=(earlier,)) == [
            ("delete", (touched,))
        ], earlier
    listed = _files(f"import glob, os\nfor f in glob.glob({folder + '/*.csv'!r}):\n    os.remove(f)", (capped,),
                    earlier=(*made, f"open({touched!r}, 'a').write('x')"))
    assert touched in listed[0][1] and new not in listed[0][1]


def test_past_the_cap_a_file_a_cell_wrote_under_a_name_picked_at_run_time_is_new(tmp_path, monkeypatch):
    """A part of the name the code picks when it runs names any file there,
    as a `*` does."""
    names = [f"d{d}/f{i}.csv" for d in range(6) for i in range(5)]
    for rel in names:
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("x")
    taken_at = time.time()
    capped = snapshot_project_files(root=tmp_path, label="project", taken_at=taken_at, cap=10)
    folder = next(rel for rel in names if rel not in capped.files).split("/")[0]
    new = f"{folder}/new.csv"
    (tmp_path / new).write_text("x")
    os.utime(tmp_path / new, (taken_at + 5, taken_at + 5))
    monkeypatch.chdir(tmp_path)
    remove = f"import os\nos.remove({new!r})"
    assert _held(remove, capped), "with no cells read, a path the walk didn't record counts"
    assert not _held(remove, capped, earlier=(f"open(f'{folder}/{{name}}.csv', 'w').write('x')",))


def _capped_with_touched(*, tmp_path: Path, monkeypatch) -> tuple[ProjectSnapshot, str, str]:
    """A project past the snapshot cap, with a user's file the walk didn't
    record and a new file beside it, both changed during the turn."""
    names = [f"d{d}/f{i}.csv" for d in range(6) for i in range(5)]
    for rel in names:
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("x")
    taken_at = time.time()
    capped = snapshot_project_files(root=tmp_path, label="project", taken_at=taken_at, cap=10)
    folder = next(rel for rel in names if rel not in capped.files).split("/")[0]
    touched = next(rel for rel in names if rel.startswith(folder + "/") and rel not in capped.files)
    new = f"{folder}/new.csv"
    (tmp_path / new).write_text("x")
    for rel in (touched, new):
        os.utime(tmp_path / rel, (taken_at + 5, taken_at + 5))
    monkeypatch.chdir(tmp_path)
    return capped, touched, new


def test_past_the_cap_a_write_through_a_name_an_errored_cell_binds_makes_only_its_last_file_new(
    tmp_path, monkeypatch,
):
    """The errored cell may have stopped with `out` still on the user's file,
    but a write that only may have hit a file doesn't make it the turn's:
    its delete stays held."""
    capped, touched, new = _capped_with_touched(tmp_path=tmp_path, monkeypatch=monkeypatch)
    earlier = (f"out = {touched!r}\nx = 1 / 0\nout = {new!r}", "open(out, 'w').write('x')")
    for path, held in ((touched, [("delete", (touched,))]), (new, [])):
        writes = find_cell_writes(code=f"import os\nos.remove({path!r})", earlier=_earlier(earlier, errored=(True, False)),
                                  snapshots=(capped,))
        assert [(c.action, c.paths) for c in writes.held_files] == held, path


@pytest.mark.parametrize("earlier, errored, code", [
    (("d = '.'", "d = {folder!r}\nx = 1 / 0\nd = '.'", "import os\nos.chdir(d)\nopen({name!r}, 'w').write('x')"),
     (False, True, False), "import os\nos.remove({touched!r})"),
    (("out = {touched!r}\nx = 1 / 0\nout = {new!r}", "open(out, 'w').write('x')"), (True, False),
     "import glob, os\nfor f in glob.glob('{folder}/*.csv'):\n    os.remove(f)"),
    (("out = {touched!r}\nx = 1 / 0\nout = {new!r}", "open(out, 'w').write('x')"), (True, False),
     "import shutil\nshutil.move({touched!r}, '/tmp/elsewhere.csv')"),
    (("from pathlib import Path\np = Path({touched!r})\nx = 1 / 0\np = Path({new!r})", "p.write_text('x')"),
     (True, False), "from pathlib import Path\nPath({touched!r}).unlink()"),
], ids=["chdir", "glob-delete", "move", "pathlib-unlink"])
def test_past_the_cap_a_user_file_an_errored_cell_may_have_pointed_a_write_at_is_not_new(
    earlier, errored, code, tmp_path, monkeypatch,
):
    """A file counts as one the turn made only for a write that surely hit
    it, read with every earlier cell run to its end, its working folders
    too: the user's file stays one the turn began with, and its delete or
    move is held."""
    capped, touched, new = _capped_with_touched(tmp_path=tmp_path, monkeypatch=monkeypatch)
    folder, name = touched.split("/")
    fill = {"folder": folder, "name": name, "touched": touched, "new": new}
    writes = find_cell_writes(code=code.format(**fill), earlier=_earlier(tuple(c.format(**fill) for c in earlier), errored=errored),
                              snapshots=(capped,))
    assert touched in {p for c in writes.held_files for p in c.paths}


def test_past_the_cap_an_overwrite_of_a_file_the_turn_changed_is_held_unless_a_cell_made_it(tmp_path, monkeypatch):
    """The cap rule deletes follow: a file the walk didn't record that the
    turn changed counts as one it began with, unless a cell's write left it
    new. An append keeps what the file held."""
    names = [f"d{d}/f{i}.csv" for d in range(6) for i in range(5)]
    for rel in names:
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("x")
    taken_at = time.time()
    capped = snapshot_project_files(root=tmp_path, label="project", taken_at=taken_at, cap=10)
    folder = next(rel for rel in names if rel not in capped.files).split("/")[0]
    touched = next(rel for rel in names if rel.startswith(folder + "/") and rel not in capped.files)
    new = f"{folder}/new.csv"
    (tmp_path / new).write_text("x")
    for rel in (touched, new):
        os.utime(tmp_path / rel, (taken_at + 5, taken_at + 5))
    monkeypatch.chdir(tmp_path)
    appended = (f"open({touched!r}, 'a').write('x')",)
    assert _changes(f"open({touched!r}, 'w').write('y')", capped, earlier=appended) == [
        ("overwrite", (touched,), True)
    ]
    made = (f"open({new!r}, 'w').write('x')",)
    assert not _held(f"import pandas as pd\npd.DataFrame().to_csv({new!r})", capped, earlier=made)


def test_an_unreadable_folder_fails_the_snapshot_closed(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "a.csv").write_text("x")
    os.chmod(locked, 0)
    try:
        failed = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time())
    finally:
        os.chmod(locked, 0o755)
    if os.geteuid() == 0:
        pytest.skip("root reads every folder")
    assert failed.failed and failed.holds(rel="anything")


def test_a_missing_root_fails_closed(tmp_path):
    gone = snapshot_project_files(root=tmp_path / "nope", label="project", taken_at=time.time())
    assert gone.failed


def test_glob_match_keeps_star_within_a_folder():
    assert glob_match("report.pdf", "*.pdf")
    assert not glob_match("docs/a.pdf", "*.pdf")
    assert glob_match("docs/a.pdf", "**/*.pdf")
    assert glob_match("a.pdf", "**/*.pdf")


# ── SQL hidden in a decoded literal ─────────────────────────────────────────
#
# A write encoded in base64, base32, base16, hex or rot13 and decoded at run
# time is decoded now and checked like any SQL text.

# "UPDATE suppliers SET a = 1 WHERE id = 5" in each encoding.
_HIDDEN = "UPDATE suppliers SET a = 1 WHERE id = 5"
_B64 = "VVBEQVRFIHN1cHBsaWVycyBTRVQgYSA9IDEgV0hFUkUgaWQgPSA1"
_B32 = "KVIEIQKUIUQHG5LQOBWGSZLSOMQFGRKUEBQSAPJAGEQFOSCFKJCSA2LEEA6SANI="
_B16 = "55504441544520737570706C69657273205345542061203D2031205748455245206964203D2035"
_HEX = "55504441544520737570706c69657273205345542061203d2031205748455245206964203d2035"
_ROT13 = "HCQNGR fhccyvref FRG n = 1 JURER vq = 5"


@pytest.mark.parametrize("code", [
    PG + f"import base64\ncur.execute(base64.b64decode('{_B64}').decode())",
    PG + f"import base64\ncur.execute(base64.b64decode(b'{_B64}'))",
    PG + f"import base64\ncur.execute(base64.urlsafe_b64decode('{_B64}').decode())",
    PG + f"import base64\ncur.execute(base64.b32decode('{_B32}').decode())",
    PG + f"import base64\ncur.execute(base64.b16decode('{_B16}').decode())",
    PG + f"cur.execute(bytes.fromhex('{_HEX}').decode())",
    PG + f"import codecs\ncur.execute(codecs.decode('{_HEX}', 'hex').decode())",
    PG + f"import codecs\ncur.execute(codecs.decode('{_ROT13}', 'rot13'))",
], ids=["b64", "b64-bytes", "urlsafe-b64", "b32", "b16", "bytes-fromhex", "codecs-hex", "codecs-rot13"])
def test_a_write_hidden_in_a_decoded_literal_is_checked(code, snap):
    assert _held(code, snap)


def test_a_decoded_literal_is_quoted_on_the_card(snap):
    code = PG + f"import base64\ncur.execute(base64.b64decode('{_B64}').decode())"
    assert _statements(code, snap) == ["UPDATE suppliers SET a = 1 WHERE id = 5"]
    assert _fenced(_card(code, snap)) == ["UPDATE suppliers SET a = 1 WHERE id = 5"]


@pytest.mark.parametrize("code", [
    # A decoded non-SQL payload stays free.
    PG + "import base64\nmsg = base64.b64decode('aGVsbG8gd29ybGQ=').decode()\nprint(msg)",
    # An unknown encoding isn't read.
    PG + "import codecs\ncur.execute(codecs.decode('a2V5', 'base85'))",
    # A decoded statement only printed stays free.
    PG + f"import base64\nprint(base64.b64decode('{_B64}').decode())",
])
def test_a_decoded_literal_that_is_no_write_stays_free(code, snap):
    assert not _held(code, snap)


# ── SQL read from a file ────────────────────────────────────────────────────

@pytest.fixture
def sql_files(tmp_path: Path, monkeypatch):
    (tmp_path / "fix.sql").write_text(
        "UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005';\nDELETE FROM orders WHERE id = 3;"
    )
    (tmp_path / "read.sql").write_text("SELECT name FROM suppliers ORDER BY 1")
    (tmp_path / "big.sql").write_text("UPDATE t SET a = 1;\n" * 80_000)
    assert (tmp_path / "big.sql").stat().st_size > 1_000_000
    (tmp_path / "export.txt").write_text("ABCDE line of text\n" * 70_000)
    assert (tmp_path / "export.txt").stat().st_size > 1_000_000
    monkeypatch.chdir(tmp_path)
    return snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)


@pytest.mark.parametrize("code", [
    PG + "cur.execute(open('fix.sql').read())",
    PG + "from pathlib import Path\ncur.execute(Path('fix.sql').read_text())",
    PG + "sql = open('fix.sql').read()\ncur.execute(sql)",
], ids=["open-read", "path-read_text", "named"])
def test_sql_read_from_a_file_is_checked(code, sql_files):
    assert _held(code, sql_files)
    assert _statements(code, sql_files) == [
        "UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'",
        "DELETE FROM orders WHERE id = 3",
    ]


def test_a_read_only_sql_file_raises_no_card(sql_files):
    assert not _held(PG + "cur.execute(open('read.sql').read())", sql_files)
    assert not _held(PG + "from pathlib import Path\ncur.execute(Path('missing.sql').read_text())", sql_files)


def test_a_sql_file_past_the_cap_is_held_unchecked(sql_files):
    writes = find_cell_writes(code=PG + "cur.execute(open('big.sql').read())",
                              earlier=_earlier(()), snapshots=(sql_files,))
    assert writes.needs_approval()
    assert [c.via for c in writes.calls] == ["sql_file"]
    assert writes.sql == ()
    card = _card_prompt(writes)
    assert "This step would run a SQL file too big to check:" in card
    assert "open('big.sql').read()" in card


READ_EXPORT = "from pathlib import Path\ntext = Path('export.txt').read_text(errors='ignore')\n"


@pytest.mark.parametrize("code", [
    READ_EXPORT + "print(len(text.splitlines()))",
    "import re\n" + READ_EXPORT + "print(re.findall(r'[A-Z]{5}', text)[:5])",
    "sql = open('big.sql').read()\nprint(sql.count('UPDATE'))",
    PG + "q = 'DELETE FROM t'\nif q.startswith('DELETE'):\n    print('a delete')",
], ids=["count-lines", "regex-search", "count-a-word-in-a-sql-file", "sql-text-only-checked"])
def test_a_large_file_only_counted_or_searched_raises_no_card(code, sql_files):
    """A count, a search or a check of the text is used up where it is made, so nothing runs it."""
    assert not _held(code, sql_files)


@pytest.mark.parametrize("code", [
    PG + READ_EXPORT + "cur.execute(text)",
    "import mylib\nmylib.run(open('big.sql').read())",
    PG + "sql = open('big.sql').read()\nfor stmt in sql.split(';'):\n    cur.execute(stmt)",
    "import re, mylib\nre.sub(r'[^;]+', mylib.run, open('big.sql').read())",
    "parts = open('big.sql').read().split(';')",
    PG + "d = {}\nd[open('big.sql').read().split(';')[0]] = 1\nfor k in d:\n    cur.execute(k)",
    PG + "print([1 for q in open('big.sql').read().split(';') if cur.execute(q)])",
    "saved = []\nprint([1 for q in open('big.sql').read().split(';') if saved.append(q)])",
    PG + "import re\nfor s in re.split(';', open('big.sql').read()):\n    cur.execute(s)",
    PG + "import sqlparse\nfor s in sqlparse.split(open('big.sql').read()):\n    cur.execute(s)",
], ids=["executed", "handed-to-unknown-code", "split-and-executed", "re-sub-runs-a-function-on-each-match",
        "pieces-kept-for-a-later-step", "piece-kept-as-a-dict-key", "filter-runs-each-piece", "filter-stores-each-piece",
        "re-split-and-executed", "sqlparse-split-and-executed"])
def test_a_large_file_whose_text_may_reach_sql_keeps_its_card(code, sql_files):
    """Pieces that are stored anywhere can be run by a later cell the check can't connect back."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(sql_files,))
    assert [c.via for c in writes.calls] == ["sql_file"]


def test_a_sql_file_split_by_sqlparse_and_run_keeps_its_card(sql_files):
    code = PG + "import sqlparse\nfor s in sqlparse.split(open('fix.sql').read()):\n    cur.execute(s)"
    assert _statements(code, sql_files) == [
        "UPDATE suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'",
        "DELETE FROM orders WHERE id = 3",
    ]


def test_a_comprehension_filter_that_runs_sql_text_keeps_its_card(snap):
    code = PG + "print([1 for q in 'DELETE FROM t'.split(';') if cur.execute(q)])"
    assert [w.statement for w in find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,)).sql] == [
        "DELETE FROM t"]


# ── Writes with no SQL text: procedures, SQLAlchemy, non-SQL stores ─────────

@pytest.mark.parametrize("code, via", [
    (PG + "cur.callproc('refresh_totals', [1, 2])", "procedure"),
    ("from sqlalchemy import insert\nwith engine.begin() as c:\n    c.execute(insert(users), rows)", "sqlalchemy"),
    ("from sqlalchemy import update\nsession.execute(update(User).where(User.id == 1).values(a = 2))", "sqlalchemy"),
    ("conn.execute(suppliers.delete())", "sqlalchemy"),
    ("from sqlalchemy import delete\nstmt = delete(User)\nconn.execute(stmt)", "sqlalchemy"),
    ("users.drop(engine)", "sqlalchemy"),
    ("users.create(bind=engine)", "sqlalchemy"),
    ("Base.metadata.drop_all(engine)", "sqlalchemy"),
    ("meta.create_all(engine)", "sqlalchemy"),
    ("session.query(User).filter(User.id == 1).delete()", "sqlalchemy"),
    ("session.query(User).update({'a': 1})", "sqlalchemy"),
    ("session.add(User(id = 1))\nsession.commit()", "sqlalchemy"),
    ("session.add_all(objs)\nsession.flush()", "sqlalchemy"),
    ("s = Session()\ns.merge(obj)\ns.commit()", "sqlalchemy"),
    ("session.bulk_save_objects(objs)\nsession.commit()", "sqlalchemy"),
    ("db.users.insert_one({'a': 1})", "mongodb"),
    ("coll.update_many({}, {'$set': {'a': 1}})", "mongodb"),
    ("db.users.drop_collection()", "mongodb"),
    ("client.drop_database('prod')", "mongodb"),
    ("import pymongo\nclient = pymongo.MongoClient()\ndb = client['prod']\ncol = db['users']\ncol.drop()", "mongodb"),
    ("table.put_item(Item = {'id': '1'})", "dynamodb"),
    ("table.batch_write_item(RequestItems = {})", "dynamodb"),
    ("import boto3\nclient = boto3.client('dynamodb')\nclient.delete_table(TableName = 't')", "dynamodb"),
    ("import redis\nr = redis.Redis()\nr.set('k', 'v')", "redis"),
    ("import redis\nr = redis.from_url('redis://x')\nr.delete('k')", "redis"),
    ("from redis import StrictRedis\nr = StrictRedis()\nr.flushall()", "redis"),
    ("es.delete_by_query(index = 'i', body = {})", "elasticsearch"),
    ("es.indices.delete(index = 'i')", "elasticsearch"),
    ("from elasticsearch import Elasticsearch\nes = Elasticsearch()\nes.index(index = 'i', document = {})", "elasticsearch"),
], ids=["callproc", "sa-insert", "sa-update-session", "sa-table-delete", "sa-named-construct",
        "sa-table-drop", "sa-table-create", "sa-drop-all", "sa-create-all", "sa-query-delete",
        "sa-query-update", "sa-add-commit", "sa-add-all-flush", "sa-merge-commit", "sa-bulk-save",
        "mongo-insert-one", "mongo-update-many", "mongo-drop-collection", "mongo-drop-database",
        "mongo-collection-drop", "dynamo-put-item", "dynamo-batch-write", "dynamo-delete-table",
        "redis-set", "redis-from-url-delete", "redis-flushall", "es-delete-by-query",
        "es-indices-delete", "es-index"])
def test_a_write_with_no_sql_text_is_held(code, via, snap):
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert writes.needs_approval()
    assert [c.via for c in writes.calls] == [via]


ORA = "import oracledb\nconn = oracledb.connect(dsn='x')\ncur = conn.cursor()\n"
FUNC = "cur.callfunc('refresh_totals', int, [1, 2])"


@pytest.mark.parametrize("code, earlier, call, line, fences", [
    (FUNC, (), FUNC, 1, [FUNC]),
    (FUNC, (ORA,), FUNC, 1, [FUNC]),
    (ORA + FUNC, (), FUNC, 4, [FUNC]),
    ("refresh()", (ORA + "def refresh():\n    " + FUNC,), "refresh()", 1, ["refresh()", FUNC]),
    ("result = cur.callfunc(name='refresh_totals', return_type=int, parameters=[1, 2])", (ORA,),
     "result = cur.callfunc(name='refresh_totals', return_type=int, parameters=[1, 2])", 1,
     ["result = cur.callfunc(name='refresh_totals', return_type=int, parameters=[1, 2])"]),
], ids=["direct", "earlier-cursor", "oracle-cursor", "earlier-helper", "keywords"])
def test_stored_function_calls_are_held_and_quote_the_call(code, earlier, call, line, fences, snap):
    """The card quotes the call, and for a helper an earlier cell defined,
    the routine call inside it too."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert writes.needs_approval()
    assert [(c.via, c.call, c.line) for c in writes.calls] == [("procedure", call, line)]
    assert _fenced(_card_prompt(writes)) == fences
    assert "This step would run a stored procedure or function:" in _card_prompt(writes)


KEY = "sk-ant-api03-" + "A" * 40


@pytest.mark.parametrize("earlier, code", [
    ((ORA + f"def refresh():\n    cur.callfunc('refresh_totals', int, ['{KEY}'])",), "refresh()"),
    ((ORA + f"import functools\nrefresh = functools.partial(cur.callfunc, 'refresh_totals', int, ['{KEY}'])",),
     "refresh([1])"),
], ids=["earlier-helper", "earlier-partial"])
def test_a_secret_in_the_code_a_call_runs_is_scrubbed_on_the_card(earlier, code, snap):
    """The card's "That call runs:" block quotes an earlier cell's code, so
    it is scrubbed the same way the call is."""
    card = _card_prompt(find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,)))
    assert "That call runs:" in card
    assert KEY not in card and "[REDACTED_API_KEY]" in card


@pytest.mark.parametrize("code, earlier", [
    (ORA + "run = cur.callfunc\nrun('refresh_totals', int, [1, 2])", ()),
    ("run('refresh_totals', int, [1, 2])", (ORA + "run = cur.callproc",)),
    (ORA + "import functools\nrefresh = functools.partial(cur.callfunc, 'refresh_totals', int)\nrefresh([1, 2])", ()),
    (ORA + "pool.submit(cur.callproc, 'purge_suppliers', [1])", ()),
    (ORA + "routines = {'purge': cur.callproc}\nroutines['purge']('purge_suppliers', [1])", ()),
    (ORA + "getattr(cur, 'callfunc')('refresh_totals', int, [1, 2])", ()),
], ids=["alias", "earlier-alias", "partial", "submitted", "in-a-dict", "getattr"])
def test_a_routine_call_handed_on_as_a_value_is_held(code, earlier, snap):
    """A stored procedure or function bound, wrapped or passed on still runs
    the routine, so the card holds the cell."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert writes.needs_approval()
    assert {c.via for c in writes.calls} == {"procedure"}


SQLITE = "import sqlite3\nconn = sqlite3.connect(':memory:')\ncur = conn.cursor()\n"


@pytest.mark.parametrize("earlier, code, call, runs", [
    ((ORA + "import functools\npurge = functools.partial(cur.callproc, 'purge_suppliers')",),
     "for sid in range(100):\n    purge([sid])", "purge([sid])", "purge = functools.partial(cur.callproc, 'purge_suppliers')"),
    ((ORA + "from functools import partial\nrun = partial(cur.callfunc)",),
     "run('drop_all_suppliers', int, [])", "run('drop_all_suppliers', int, [])", "run = partial(cur.callfunc)"),
    ((ORA + "routines = {'purge': cur.callproc}",),
     "routines['purge']('purge_suppliers', [1])", "routines['purge']('purge_suppliers', [1])",
     "routines = {'purge': cur.callproc}"),
    ((ORA + "routines = {}\nroutines['purge'] = cur.callproc",),
     "routines['purge']('purge_suppliers', [1])", "routines['purge']('purge_suppliers', [1])",
     "routines['purge'] = cur.callproc"),
    ((ORA + "steps = [cur.callproc]",),
     "steps[0]('purge_suppliers', [1])", "steps[0]('purge_suppliers', [1])", "steps = [cur.callproc]"),
    ((ORA + "run = cur.callfunc", "go = run"),
     "go('purge_suppliers', int, [1])", "go('purge_suppliers', int, [1])", "run = cur.callfunc\ngo = run"),
    ((ORA + "run, other = cur.callfunc, 1",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])", "run, other = cur.callfunc, 1"),
    ((ORA + "class Holder:\n    pass\nh = Holder()\nh.run = cur.callfunc",),
     "h.run('purge_suppliers', int, [1])", "h.run('purge_suppliers', int, [1])", "h.run = cur.callfunc"),
    ((ORA + "f = getattr(cur, 'callfunc', None)\nprint(f is None)",),
     "f('purge_suppliers', int, [1])", "f('purge_suppliers', int, [1])", "f = getattr(cur, 'callfunc', None)"),
    ((ORA + "import functools\npurge = functools.partial(cur.callproc, 'purge_suppliers')",),
     "pool.submit(purge, [1])", "pool.submit(purge, [1])", "purge = functools.partial(cur.callproc, 'purge_suppliers')"),
    ((ORA + "run = cur.callfunc",), "def make():\n    return run\npool.submit(make())", "return run",
     "run = cur.callfunc"),
    ((ORA + "run = getattr(cur, 'call' 'func')",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])", "run = getattr(cur, 'call' 'func')"),
    ((ORA + "run = getattr(cur, 'call\\x66unc')",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])", "run = getattr(cur, 'call\\x66unc')"),
    ((ORA + "run = cur.\uff43\uff41\uff4c\uff4c\uff46\uff55\uff4e\uff43",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])",
     "run = cur.\uff43\uff41\uff4c\uff4c\uff46\uff55\uff4e\uff43"),
    ((ORA + "run = cur.callfunc if ok else None",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])", "run = cur.callfunc if ok else None"),
    ((ORA + "run = cur.callfunc or None",),
     "run('purge_suppliers', int, [1])", "run('purge_suppliers', int, [1])", "run = cur.callfunc or None"),
    ((ORA + "routines = {'purge': cur.callproc}",),
     "routines.get('purge')('purge_suppliers', [1])", "routines.get('purge')('purge_suppliers', [1])",
     "routines = {'purge': cur.callproc}"),
    ((ORA + "routines = {'purge': cur.callproc}",),
     "for f in routines.values():\n    f('purge_suppliers', [1])", "f('purge_suppliers', [1])",
     "routines = {'purge': cur.callproc}\nfor f in routines.values():"),
    ((ORA + "routines = {'purge': cur.callproc}",),
     "for name, f in routines.items():\n    f('purge_suppliers', [1])", "f('purge_suppliers', [1])",
     "routines = {'purge': cur.callproc}\nfor name, f in routines.items():"),
    ((ORA + "steps = [cur.callproc]",),
     "steps.pop()('purge_suppliers', [1])", "steps.pop()('purge_suppliers', [1])", "steps = [cur.callproc]"),
    # The first element reaches `r` only at the depth limit, which counts it.
    ((ORA + "r = cur.callfunc if ok else None\nb1 = r\nb2 = b1\nb3 = b2\nb4 = b3\ngo = [b4, r]",),
     "go[1]('purge_suppliers', int, [1])", "go[1]('purge_suppliers', int, [1])",
     "r = cur.callfunc if ok else None\nb1 = r\nb2 = b1\nb3 = b2\nb4 = b3\ngo = [b4, r]"),
], ids=["partial-in-a-loop", "from-functools-partial", "dict", "dict-entry-stored", "list", "alias-of-alias",
        "tuple-unpack", "member-store", "getattr-default", "partial-submitted", "returned-then-submitted",
        "getattr-concatenated", "getattr-escaped", "attribute-fullwidth", "conditional", "or-default", "dict-get",
        "dict-values-loop", "dict-items-loop", "list-pop", "reached-again-from-nearer"])
def test_a_routine_bound_in_an_earlier_cell_is_held_where_it_runs(earlier, code, call, runs, snap):
    """A stored procedure or function an earlier cell binds runs in the cell
    that calls it or hands it on: the card holds that cell, quotes the call
    and shows the code that bound it. On an in-process handle nothing is held."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert [(c.via, c.call, c.runs) for c in writes.calls] == [("procedure", call, runs)]
    local = [e.replace(ORA, SQLITE) for e in earlier]
    assert not _held(code, snap, earlier=local)


NESTED = ORA + "r = cur.callfunc\na1 = [r]\na2 = [a1]\na3 = [a2]\na4 = [a3]"


@pytest.mark.parametrize("earlier, code, call", [
    ((ORA + "a0 = cur.callfunc", *(f"a{i} = a{i - 1}" for i in range(1, 11))),
     "a10('purge_suppliers', int, [1])", "a10('purge_suppliers', int, [1])"),
    ((ORA + "a0 = cur.callfunc",),
     "".join(f"a{i} = a{i - 1}\n" for i in range(1, 11)) + "pool.submit(a10, 'purge_suppliers', int, [1])",
     "pool.submit(a10, 'purge_suppliers', int, [1])"),
    ((ORA + "a0 = cur.callfunc", *(f"a{i} = a{i - 1}" for i in range(1, 9))),
     "a8('purge_suppliers', int, [1])", "a8('purge_suppliers', int, [1])"),
    ((ORA + "a0 = cur.callfunc", *(f"a{i} = a{i - 1}" for i in range(1, 9))),
     "pool.submit(a8, 'purge_suppliers', int, [1])", "pool.submit(a8, 'purge_suppliers', int, [1])"),
    ((ORA + "import functools\np0 = cur.callfunc", *(f"p{i} = functools.partial(p{i - 1})" for i in range(1, 9))),
     "p8('purge_suppliers', int, [1])", "p8('purge_suppliers', int, [1])"),
    ((NESTED,), "a4[0][0][0][0]('purge_suppliers', int, [1])", "a4[0][0][0][0]('purge_suppliers', int, [1])"),
    ((NESTED,), "pool.submit(a4)", "pool.submit(a4)"),
    ((ORA + "a0 = getattr(cur, 'callfunc', fallback)", *(f"a{i} = a{i - 1}" for i in range(1, 9))),
     "a8('purge_suppliers', int, [1])", "a8('purge_suppliers', int, [1])"),
], ids=["called", "handed-on", "eight-aliases", "eight-aliases-handed-on", "eight-partials", "nested-four-deep",
        "nested-four-deep-handed-on", "eight-aliases-of-a-getattr"])
def test_a_name_that_may_hold_a_routine_past_the_follow_limit_is_held(earlier, code, call, snap):
    """The check follows a chain of aliases only so far. A name past that
    limit that may still hold a routine is held where it is called or
    handed on, even when the chain's last links are in the same cell."""
    writes = find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,))
    assert [(c.via, c.call) for c in writes.calls] == [("procedure", call)]


def test_a_routine_reached_first_past_the_limit_is_held_where_it_is_read_directly(snap):
    """`g(d4)` reaches `v`'s routine only past the depth limit; the next
    line reads `v` directly. Each read is held on its own path."""
    earlier = ORA + "x1 = cur.callfunc\nx2 = x1\nx3 = x2\nv = [x3, 0]\nd1 = v\nd2 = d1\nd3 = d2\nd4 = d3"
    writes = find_cell_writes(code="g(d4)\nv[0]('purge_suppliers', int, [1])", earlier=_earlier((earlier,)),
                              snapshots=(snap,))
    assert ("procedure", "v[0]('purge_suppliers', int, [1])", "x1 = cur.callfunc\nx2 = x1\nx3 = x2\nv = [x3, 0]") in [
        (c.via, c.call, c.runs) for c in writes.calls
    ]


@pytest.mark.parametrize("code, calls", [
    (ORA + "run = cur.callfunc\nrun('refresh_totals', int, [1, 2])",
     [("run('refresh_totals', int, [1, 2])", "run = cur.callfunc")]),
    (ORA + "import functools\nf = functools.partial(cur.callfunc, 'refresh_totals', int)\nf([1])\nf([2])",
     [("f([1])", "f = functools.partial(cur.callfunc, 'refresh_totals', int)"),
      ("f([2])", "f = functools.partial(cur.callfunc, 'refresh_totals', int)")]),
    (ORA + "routines = {'purge': cur.callproc}\nroutines['purge']('purge_suppliers', [1])",
     [("routines['purge']('purge_suppliers', [1])", "routines = {'purge': cur.callproc}")]),
    (ORA + "run = cur.callproc\nrun('purge_suppliers', [1])\npool.submit(run, 'purge_suppliers', [2])",
     [("run = cur.callproc", ""), ("run('purge_suppliers', [1])", "run = cur.callproc")]),
    (ORA + "run = cur.callproc\nrun('purge_suppliers', [1])\ndef later():\n    return run",
     [("run = cur.callproc", ""), ("run('purge_suppliers', [1])", "run = cur.callproc")]),
], ids=["alias", "partial-called-twice", "dict", "also-submitted", "also-returned"])
def test_a_routine_bound_and_called_in_one_cell_is_quoted_at_each_call(code, calls, snap):
    """The card shows each call once, with the binding that says which
    routine and fixed arguments it runs. The binding keeps its own block
    when the method is also handed on where the check can't follow it."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert [(c.call, c.runs) for c in writes.calls] == calls


def test_a_routine_name_read_through_nested_lists_is_followed_once_per_binding(snap, monkeypatch):
    """Every element of each list reads the same binding, so the check
    follows each binding once: the work grows with the lists' width, not as
    its power."""
    from anton.core.utils import write_check

    reads = 0
    bindings = write_check._Reader.bindings_of

    def counting(*args, **kwargs):
        nonlocal reads
        reads += 1
        return bindings(*args, **kwargs)

    monkeypatch.setattr(write_check._Reader, "bindings_of", counting)

    def binding_reads(width: int) -> int:
        nonlocal reads
        reads = 0
        earlier = SQLITE + "r = cur.callfunc if cur else None\n" + "".join(
            f"a{level} = [{', '.join([f'a{level - 1}' if level > 1 else 'r'] * width)}]\n" for level in range(1, 5)
        )
        assert not _held("print(len(a4))", snap, earlier=(earlier,))
        return reads

    assert binding_reads(24) <= 8 * binding_reads(3)
    with _cpu_time_under(5):
        binding_reads(45)


def test_a_long_alias_chain_of_a_routine_is_read_in_well_under_a_second(snap):
    """The names that may hold a routine grow one link at a time down a
    chain of aliases, and each link is followed once."""
    earlier = ORA + "a0 = cur.callfunc\n" + "".join(f"a{i} = a{i - 1}\n" for i in range(1, 6000))
    with _cpu_time_under(5):
        assert not _held("print(len([1, 2]))", snap, earlier=(earlier,))
    assert _held("a5999('purge_suppliers', int, [1])", snap, earlier=(earlier,))


def test_a_stored_function_name_is_not_a_call(snap):
    assert not _held("print('cur.callfunc(\\'refresh_totals\\', int)')", snap)
    assert not _held("import sqlite3\nc = sqlite3.connect(':memory:')\nc.callfunc('p', int)", snap)


@pytest.mark.parametrize("code", [
    ORA + "run = cur.callfunc",
    ORA + "run = cur.callfunc if ok else None",
], ids=["bound-and-unused", "bound-in-a-conditional"])
def test_a_routine_bound_and_not_run_here_is_held_where_it_is_bound(code, snap):
    """A later cell may run the routine where the check can't follow it,
    so the cell that binds it holds."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert [(c.via, c.call) for c in writes.calls] == [("procedure", code.removeprefix(ORA))]


@pytest.mark.parametrize("code", [
    ORA + "print(cur.callfunc)",
    ORA + "ok = callable(cur.callfunc)",
    ORA + "if cur.callfunc is None:\n    raise SystemExit('no callfunc')",
], ids=["print", "callable", "is-none"])
def test_a_driver_routine_looked_at_where_it_stands_is_held(code, snap):
    """A driver cursor's routine method read anywhere but as the called
    function is held where it is read."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert writes.needs_approval() and [c.via for c in writes.calls] == ["procedure"]


@pytest.mark.parametrize("code, earlier", [
    ("ok = callable(f)", ()),
    ("help(f)", ()),
    ("print(f)", ()),
    ("print(sep=f)", ()),
    ("print([f])", ()),
    ("callable(f)", ("callable = lambda g: g('purge_suppliers', int, [1])",)),
    ("def help(g):\n    return g\nhelp(f)('purge_suppliers', int, [1])", ()),
], ids=["callable", "help", "print", "keyword", "in-a-container", "rebound-builtin", "returned-and-called"])
def test_a_routine_looked_at_where_it_may_still_run_is_held(code, earlier, snap):
    """A routine an earlier cell binds, handed to a builtin or any other
    call, may run there: the cell that hands it on holds."""
    writes = find_cell_writes(code=code, earlier=_earlier((ORA + "f = cur.callfunc", *earlier)), snapshots=(snap,))
    assert [(c.via, c.runs) for c in writes.calls] == [("procedure", "f = cur.callfunc")]


@pytest.mark.parametrize("code", [
    # Read-only work on the same libraries stays free.
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ndf = df.drop(columns=['a'])",
    "import pandas as pd\ndf = pd.read_csv('stock.csv')\ndf.set_index('site')",
    "list(db.users.find({'a': 1}))",
    "list(coll.aggregate([{'$match': {}}]))",
    "from sqlalchemy import select\nconn.execute(select(User).where(User.id == 1))",
    "r.get('k')",
    "import redis\nr = redis.Redis()\nr.get('k')",
    "es.search(index = 'i', body = {})",
    # Generic method names on an unknown receiver stay free (pandas, dicts, sets).
    "obj.set('a', 1)",
    "obj.delete()",
    "obj.update({'a': 1})",
    "d = {}\nd.update({'a': 1})",
    "s = set()\ns.update([1, 2])",
    "df.insert(0, 'col', vals)",
    # callproc on an in-process handle stays free.
    "import sqlite3\nc = sqlite3.connect(':memory:')\nc.callproc('p')",
    # A session add with no commit or flush in the cell stays free.
    "session.add(User(id = 1))",
    # An openpyxl worksheet's insert_rows changes only the workbook in memory.
    "import openpyxl\nwb = openpyxl.load_workbook('a.xlsx')\nwb.active.insert_rows(2)",
], ids=["pandas-drop", "pandas-set-index", "pymongo-find", "pymongo-aggregate", "sqlalchemy-select",
        "redis-get-unknown", "redis-get-client", "es-search", "unknown-set", "unknown-delete",
        "unknown-update", "dict-update", "set-update", "df-insert",
        "callproc-local", "session-add-no-commit", "openpyxl-insert-rows"])
def test_read_only_calls_on_the_same_libraries_stay_free(code, snap):
    assert not _held(code, snap)


def test_a_sqlalchemy_write_quotes_the_code_line_on_the_card(snap):
    writes = find_cell_writes(code="conn.execute(suppliers.delete())", earlier=_earlier(()), snapshots=(snap,))
    card = _card_prompt(writes)
    assert "This step would change data through SQLAlchemy:" in card
    assert _fenced(card) == ["conn.execute(suppliers.delete())"]


def test_a_store_write_quotes_the_code_line_on_the_card(snap):
    writes = find_cell_writes(code="db.users.insert_one({'id': 1})", earlier=_earlier(()), snapshots=(snap,))
    card = _card_prompt(writes)
    assert "This step would change data in MongoDB:" in card
    assert _fenced(card) == ["db.users.insert_one({'id': 1})"]


BQ = "from google.cloud import bigquery\nclient = bigquery.Client(project='p')\n"


@pytest.mark.parametrize("code, via", [
    (BQ + "client.delete_table('p.d.orders', not_found_ok=True)", "bigquery"),
    (BQ + "client.create_table('p.d.orders')", "bigquery"),
    ("from google.cloud.bigquery import Client\nc = Client()\nc.delete_table('p.d.orders')", "bigquery"),
    (BQ + "client.insert_rows(table, rows)", "bigquery"),
    ("client.insert_rows_json('p.d.orders', rows)", "bigquery"),
    ("client.delete_dataset('p.d', delete_contents=True)", "bigquery"),
    (BQ + "config = bigquery.LoadJobConfig(write_disposition='WRITE_TRUNCATE')\n"
     "client.load_table_from_dataframe(df, 'p.d.orders', job_config=config).result()", "bigquery"),
    ("import boto3\nddb = boto3.resource('dynamodb')\nddb.create_table(TableName = 't', KeySchema = [])", "dynamodb"),
    ("import boto3\ns = boto3.Session()\nddb = s.client(service_name = 'dynamodb')\nddb.delete_table(TableName = 't')",
     "dynamodb"),
    ("client.delete_table(TableName = 't')", "data_store"),
    ("client.delete_table('p.d.orders')", "data_store"),
], ids=["bq-delete-table", "bq-create-table", "bq-client-imported", "bq-insert-rows", "bq-insert-rows-json",
        "bq-delete-dataset", "bq-load-dataframe", "dynamo-resource-create-table", "dynamo-session-client",
        "untraced-keywords", "untraced-positional"])
def test_a_table_call_is_named_for_the_client_it_traces_to(code, via, snap):
    """DynamoDB's and BigQuery's clients both have `delete_table` and
    `create_table`: the card names the store the receiver traces to, and
    neither for one the check can't trace."""
    writes = find_cell_writes(code=code, earlier=_earlier(()), snapshots=(snap,))
    assert writes.needs_approval()
    assert [c.via for c in writes.calls] == [via]


def test_a_bigquery_table_delete_names_bigquery_on_the_card(snap):
    card = _card(BQ + "client.delete_table('p.d.orders')", snap)
    assert "This step would change data in BigQuery:" in card
    assert "DynamoDB" not in card
    assert "This step would change data in a data store:" in _card("client.delete_table('p.d.orders')", snap)


def test_a_call_write_inside_an_earlier_function_is_held_at_the_call(snap):
    earlier = ("def wipe(coll):\n    coll.delete_many({})",)
    writes = find_cell_writes(code="wipe(users)", earlier=_earlier(earlier), snapshots=(snap,))
    assert [(c.via, c.line, c.call) for c in writes.calls] == [("mongodb", 1, "wipe(users)")]


def test_the_write_rule_matcher_is_exported() -> None:
    """The relay imports it by name; the module's export list says so too."""
    from anton.core.utils import write_check

    assert "http_write_rule_matches" in write_check.__all__


# A step that writes a script from a literal and runs it, as an agent asked to
# "write and run a script" does. `{run}` is the line that runs it.
_SAVED_SCRIPT = (
    "from pathlib import Path\nimport subprocess, sys\n"
    "script = '''{body}'''\n"
    "path = Path('job.py')\npath.write_text(script)\n"
    "{run}\n"
)
_PRINTS = "import sys\nprint('ran', sys.argv[0])"


def _script_writes(
    tmp_path: Path, monkeypatch, code: str, *, swaps: bool = True, earlier: Sequence[str] = (),
) -> CellWrites:
    (tmp_path / "notes.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    return find_cell_writes(code=code, earlier=_earlier(earlier), snapshots=(snap,), swaps=swaps)


def _run_step(code: str, folder: Path) -> str:
    """What a step prints when the pad runs `code` in `folder`."""
    import contextlib
    import io

    out = io.StringIO()
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<cell>", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)
    return out.getvalue()


@pytest.mark.parametrize("run,scripts", [
    ("r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)\nprint(r.stdout, end='')",
     ("job.py",)),
    ("r = subprocess.run(['python', 'job.py'], capture_output=True, text=True)\nprint(r.stdout, end='')",
     ("job.py",)),
    ("r = subprocess.run([sys.executable, (str(path))], capture_output=True, text=True)\nprint(r.stdout, end='')",
     ("job.py",)),
    ("r = subprocess.run([sys.executable,  # the venv's, not PATH's\n    str(path)], capture_output=True, text=True)\n"
     "print(r.stdout, end='')", ("job.py",)),
    ("exec(compile(path.read_text(), str(path), 'exec'))", ("job.py",)),
    # exec() runs the text the name holds, not the saved file, so the card names no script.
    ("exec(compile(script, str(path), 'exec'))", ()),
], ids=["sys-executable", "python-word", "word-in-brackets", "comment-between-words", "exec-read", "exec-name"])
def test_a_saved_script_runs_as_the_text_the_check_read_and_every_line_keeps_its_number(
    tmp_path, monkeypatch, run, scripts,
):
    """The step runs with no card, and the pad runs `run_code`: Python runs
    the file through `-c` and the prelude, or exec() gets the text in place
    of the name or the read, on the same line. It prints what running the
    file prints. A path word in brackets of its own, or a comment between
    the words, keeps the run one list of words."""
    if "'python'" in run and not shutil.which("python"):
        pytest.skip("no `python` on PATH")
    code = _SAVED_SCRIPT.format(body=_PRINTS, run=run)
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval()
    assert writes.scripts == scripts
    assert writes.run_code is not None
    assert len(writes.run_code.splitlines()) == len(code.splitlines())
    assert _run_step(writes.run_code, tmp_path) == _run_step(code, tmp_path)


def test_a_swapped_script_sees_its_argv_name_and_folder_as_running_the_file_does(tmp_path, monkeypatch):
    """`sys.argv`, `__name__` and the working folder are the ones running the
    file gives, in a `cwd=` folder too."""
    spy = "import os, sys\nprint(sys.argv, __name__, os.getcwd())"
    out = tmp_path / "out"
    out.mkdir()
    for run in ("r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)",
                f"r = subprocess.run([sys.executable, {str(out / 'job.py')!r}], cwd={str(out)!r}, "
                "capture_output=True, text=True)"):
        code = _SAVED_SCRIPT.format(body=spy, run=run + "\nprint(r.stdout, r.stderr)")
        if "cwd=" in run:
            code = code.replace("Path('job.py')", f"Path({str(out / 'job.py')!r})")
        writes = _script_writes(tmp_path, monkeypatch, code)
        assert writes.run_code is not None, run
        assert _run_step(writes.run_code, tmp_path) == _run_step(code, tmp_path)


def test_a_script_python_runs_that_reads_its_own_file_stays_unread(tmp_path, monkeypatch):
    """The prelude sets no `__file__`, so a script that names it keeps
    "can't be checked" and runs as written; so does one that names
    `multiprocessing`, in adjacent string literals too, or `chdir`."""
    run = "subprocess.run([sys.executable, str(path)])"
    for body in ("from pathlib import Path\nprint(Path(__file__).parent)",
                 "m = __import__('multi' 'processing')\nprint(m)",
                 "import os\nos.fchdir(os.open('.', os.O_RDONLY))"):
        writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(body=body, run=run))
        assert writes.unchecked and writes.run_code is None, body


_SAVED_FILE_RUNS = [
    "subprocess.run([sys.executable, str(path)])",
    "exec(compile(path.read_text(), str(path), 'exec'))",
    "import runpy\nrunpy.run_path(str(path))",
]


@pytest.mark.parametrize("member", ["_run_code", "_run_module_code", "report_label", "run_path.report_label"])
@pytest.mark.parametrize("binding, holder", [("", "runpy"), ("module = runpy\n", "module")],
                         ids=["direct", "module-alias"])
def test_checked_run_path_requires_the_original_module_state(tmp_path, monkeypatch, member, binding, holder):
    earlier = [f"import runpy\n{binding}{holder}.{member} = None"]
    code = _SAVED_SCRIPT.format(body="print(42)", run="import runpy\nrunpy.run_path(str(path))")
    writes = _script_writes(tmp_path, monkeypatch, code, earlier=earlier)
    assert writes.unchecked
    assert writes.run_code is None


@pytest.mark.parametrize("store", ["record.label = None", "make_record().label = None", "vars(record)['label'] = None"])
def test_checked_run_path_requires_an_identified_store_holder(tmp_path, monkeypatch, store):
    earlier = ["from types import SimpleNamespace\ndef make_record():\n    return SimpleNamespace()\n"
               f"record = make_record()\n{store}"]
    code = _SAVED_SCRIPT.format(body="print(42)", run="import runpy\nrunpy.run_path(str(path))")
    writes = _script_writes(tmp_path, monkeypatch, code, earlier=earlier)
    assert writes.unchecked
    assert writes.run_code is None


@pytest.mark.parametrize("body,unchecked", [
    ("import importlib\nimportlib.import_module('math')", False),
    ("from concurrent import futures", True),
    ("import importlib, os\nimportlib.import_module(os.environ['REPORT_MODULE'])", True),
], ids=["known-standard-module", "process-module", "module-chosen-at-runtime"])
@pytest.mark.parametrize("run", _SAVED_FILE_RUNS, ids=["subprocess", "exec", "runpy"])
def test_saved_script_imports_must_be_resolved_before_checked_execution(tmp_path, monkeypatch, body, unchecked, run):
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(body=body, run=run))
    assert writes.unchecked is unchecked
    assert writes.needs_approval() is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("module", ["multiprocessing", "concurrent.futures", "_multiprocessing", "_ctypes"])
def test_saved_script_import_policy_uses_the_resolved_module(tmp_path, monkeypatch, module):
    from anton.core.utils import write_check

    literal_texts = write_check._literal_texts

    def resolved_module(node, reader, *, depth=0):
        if isinstance(node, ast.Name) and node.id == "module_name":
            return [module]
        return literal_texts(node, reader, depth=depth)

    monkeypatch.setattr(write_check, "_literal_texts", resolved_module)
    code = _SAVED_SCRIPT.format(body="import importlib\nmodule_name = 'math'\nimportlib.import_module(module_name)",
                                run="subprocess.run([sys.executable, str(path)])")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked
    assert writes.run_code is None


@pytest.mark.parametrize("checked_script", [False, True], ids=["pad", "script"])
@pytest.mark.parametrize("via_callback", [False, True], ids=["direct", "callback"])
@pytest.mark.parametrize("scan", [False, True], ids=["read", "depth-limited-scan"])
def test_saved_script_import_policy_follows_helper_calls(tmp_path, monkeypatch, checked_script, via_callback, scan):
    from anton.core.utils import write_check

    monkeypatch.setattr(write_check, "_SCRIPT_UNREAD_MODULES", write_check._SCRIPT_UNREAD_MODULES | {"math"})
    if scan:
        monkeypatch.setattr(write_check, "_CALL_DEPTH", 0)
    helper = "def report(value):\n    import math\n    return math.ceil(value)"
    call = "list(map(report, [1]))" if via_callback else "report(1)"
    run = "exec(compile(path.read_text(), str(path), 'exec'))"
    code = _SAVED_SCRIPT.format(body=call, run=run) if checked_script else call
    writes = _script_writes(tmp_path, monkeypatch, code, earlier=[helper])
    assert writes.unchecked is checked_script
    assert writes.needs_approval() is checked_script


@pytest.mark.parametrize("body,relative", [
    ("from . import statistics", True),
    ("from .statistics import mean", True),
    ("__import__('statistics', level=1)", True),
    ("__import__('statistics', {}, {}, (), 1)", True),
    ("__import__('statistics', level=0)", False),
], ids=["from-package", "from-submodule", "keyword-level", "positional-level", "absolute-level"])
@pytest.mark.parametrize("checked_script", [False, True], ids=["pad", "script"])
def test_checked_script_relative_imports(tmp_path, monkeypatch, body, relative, checked_script):
    run = "subprocess.run([sys.executable, str(path)])"
    code = _SAVED_SCRIPT.format(body=body, run=run) if checked_script else body
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked is (checked_script and relative)
    assert writes.needs_approval() is (checked_script and relative)


@pytest.mark.parametrize("body", [
    "from pathlib import Path\nPath('output.txt').write_text('report')",
    "with open('output.txt', 'w') as output:\n    output.write('report')",
], ids=["write-text", "open"])
@pytest.mark.parametrize("target,unchecked", [
    ("job.py", True),
    ("report.txt", False),
    ("reports/job.py", False),
], ids=["running-file", "other-file", "same-name-in-another-folder"])
@pytest.mark.parametrize("run", _SAVED_FILE_RUNS, ids=["subprocess", "exec", "runpy"])
def test_saved_script_writes_compare_the_resolved_target_to_the_running_file(
    tmp_path, monkeypatch, body, target, unchecked, run,
):
    from anton.core.utils import write_check

    # Give the same output operation three resolved targets. The classifier only
    # reads the cell, and the turn starts with no files for it to hold by ownership.
    paths = write_check._Reader.paths

    def resolved_output(reader, node, *, cell, depth=0):
        if isinstance(node, ast.Constant) and node.value == "output.txt":
            return [target]
        return paths(reader, node, cell=cell, depth=depth)

    monkeypatch.setattr(write_check._Reader, "paths", resolved_output)
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = _SAVED_SCRIPT.format(body=body, run=run)
    writes = find_cell_writes(code=code, earlier=(), snapshots=(snapshot,), swaps=True)
    assert writes.unchecked is unchecked
    assert writes.needs_approval() is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("link,unchecked", [("output.txt", True), ("other.txt", False)])
def test_saved_script_checks_links_recorded_by_the_host_in_an_empty_turn(tmp_path, monkeypatch, link, unchecked):
    from anton.core.utils import write_check

    change = write_check._FileFinder.call_change

    def record_host_link(finder, node, database_writes):
        if finder.cell is finder.reader.current and isinstance(node.func, ast.Name) and node.func.id == "print":
            finder.note_link(node, at=[link])
        return change(finder, node, database_writes)

    monkeypatch.setattr(write_check._FileFinder, "call_change", record_host_link)
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = _SAVED_SCRIPT.format(
        body="from pathlib import Path\nPath('output.txt').write_text('report')",
        run="print('ready')\nsubprocess.run([sys.executable, str(path)])",
    )
    writes = find_cell_writes(code=code, earlier=(), snapshots=(snapshot,), swaps=True)
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("action", ["delete", "move"])
@pytest.mark.parametrize("directory,unchecked", [(".", True), ("other", False), (None, True)])
def test_saved_script_checks_shell_directory_operands(tmp_path, monkeypatch, action, directory, unchecked):
    from anton.core.utils import write_check

    steps = write_check._shell_steps

    def directory_step(call, reader, *, cwds):
        if reader.cell_of(call).script_paths:
            target = directory if directory is not None else write_check._NOT_LITERAL
            return [write_check._ShellStep(action=action, operands=(target,), cwds=cwds, files_only=False)]
        return steps(call, reader, cwds=cwds)

    monkeypatch.setattr(write_check, "_shell_steps", directory_step)
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = _SAVED_SCRIPT.format(body="import subprocess\nsubprocess.run(['echo', 'report'])",
                                run="subprocess.run([sys.executable, str(path)])")
    writes = find_cell_writes(code=code, earlier=(), snapshots=(snapshot,), swaps=True)
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("target,unchecked", [("job.py", True), ("report.txt", False)])
def test_saved_script_checks_paths_left_by_an_errored_cell(tmp_path, monkeypatch, target, unchecked):
    from anton.core.utils import write_check

    paths = write_check._Reader.paths

    def earlier_output(reader, node, *, cell, depth=0):
        if reader.wide and isinstance(node, ast.Constant) and node.value == "output.txt":
            return [target]
        return paths(reader, node, cell=cell, depth=depth)

    monkeypatch.setattr(write_check._Reader, "paths", earlier_output)
    monkeypatch.chdir(tmp_path)
    snapshot = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    code = _SAVED_SCRIPT.format(body="from pathlib import Path\nPath('output.txt').write_text('report')",
                                run="print(status)\nsubprocess.run([sys.executable, str(path)])")
    earlier = EarlierCell(code="status = 'ready'\nraise ValueError()", errored=True)
    writes = find_cell_writes(code=code, earlier=(earlier,), snapshots=(snapshot,), swaps=True)
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("value", ["str.upper", "format"])
def test_saved_script_requires_the_original_run_for_a_delete_passed_as_a_value(tmp_path, monkeypatch, value):
    from anton.core.utils import write_check

    dotted = write_check._Reader.dotted

    def resolved_callable(reader, node):
        if reader.cell_of(node).script_paths and (
            isinstance(node, ast.Attribute) and node.attr == "upper"
            or isinstance(node, ast.Name) and node.id == "format"
        ):
            return "os.remove"
        return dotted(reader, node)

    monkeypatch.setattr(write_check._Reader, "dotted", resolved_callable)
    body = f"print({value})"
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body=body, run="subprocess.run([sys.executable, str(path)])",
    ))
    assert writes.unchecked
    assert writes.run_code is None


@pytest.mark.parametrize("directory,unchecked", [(".", True), ("other", False)])
def test_saved_script_checks_a_removed_directory_before_the_next_write(tmp_path, monkeypatch, directory, unchecked):
    from anton.core.utils import write_check

    paths = write_check._Reader.paths

    def output_directory(reader, node, *, cell, depth=0):
        if isinstance(node, ast.Constant) and node.value == "old-output":
            return [directory]
        return paths(reader, node, cell=cell, depth=depth)

    monkeypatch.setattr(write_check._Reader, "paths", output_directory)
    body = ("import shutil\nfrom pathlib import Path\nshutil.rmtree('old-output')\n"
            "Path('old-output').write_text('report')")
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body=body, run="subprocess.run([sys.executable, str(path)])",
    ))
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("source,unchecked", [("report[1]_20260101.txt", True), ("report1_20260101.txt", False)])
def test_saved_script_dated_outputs_match_literal_brackets(tmp_path, monkeypatch, source, unchecked):
    from anton.core.utils import write_check

    source_path = write_check._FileFinder.source_path

    def resolved_source(finder, path):
        return str(tmp_path / source) if path == "job.py" else source_path(finder, path)

    monkeypatch.setattr(write_check._FileFinder, "source_path", resolved_source)
    body = ("from pathlib import Path\nfrom datetime import date\n"
            "out = Path('.') / f'report[1]_{date.today():%Y%m%d}.txt'\nout.write_text('report')")
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(body=body, run="exec(path.read_text())"))
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("body", [
    "import shutil\nshutil.copy('inputs/report.txt', 'reports')",
    "import shutil\nshutil.copy2('inputs/report.txt', 'reports')",
    "import shutil\nshutil.move('inputs/report.txt', 'reports')",
    "import subprocess\nsubprocess.run(['cp', 'inputs/report.txt', 'reports'])",
    "import subprocess\nsubprocess.run(['mv', 'inputs/report.txt', 'reports'])",
], ids=["copy", "copy2", "move", "shell-copy", "shell-move"])
@pytest.mark.parametrize("source,unchecked", [("reports/report.txt", True), ("reports/other.txt", False)])
def test_saved_script_checks_implicit_filenames_in_new_folders(tmp_path, monkeypatch, body, source, unchecked):
    from anton.core.utils import write_check

    source_path = write_check._FileFinder.source_path

    def resolved_source(finder, path):
        return str(tmp_path / source) if path == "job.py" else source_path(finder, path)

    monkeypatch.setattr(write_check._FileFinder, "source_path", resolved_source)
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body=body, run="subprocess.run([sys.executable, str(path)])",
    ))
    assert not (tmp_path / "reports").exists()
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("operation,unchecked", [
    ("os.open('report.txt', os.O_RDONLY, dir_fd=3)", False),
    ("os.open('report.txt', **{'flags': os.O_RDONLY, 'dir_fd': 3})", False),
    ("os.open('report.txt', os.O_WRONLY, dir_fd=3)", True),
    ("os.unlink('report.txt', dir_fd=3)", True),
    ("os.rename('draft.txt', 'report.txt', src_dir_fd=3)", True),
    ("os.replace('draft.txt', 'report.txt', dst_dir_fd=3)", True),
    ("os.remove('report.txt', **options)", True),
    ("os.unlink('report.txt', **{'dir_fd': None})", False),
    ("os.unlink('/absolute/report.txt', dir_fd=3)", False),
])
def test_saved_script_checks_relative_mutations_with_directory_descriptors(tmp_path, monkeypatch, operation, unchecked):
    body = "import os\n" + operation
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body=body, run="subprocess.run([sys.executable, str(path)])",
    ))
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("source,unchecked", [("reports/job.py", True), ("other/job.py", False)])
def test_saved_script_checks_a_new_folder_when_the_copied_name_is_unknown(tmp_path, monkeypatch, source, unchecked):
    from anton.core.utils import write_check

    source_path = write_check._FileFinder.source_path
    paths = write_check._Reader.paths

    def resolved_source(finder, path):
        return str(tmp_path / source) if path == "job.py" else source_path(finder, path)

    def unresolved_input(reader, node, *, cell, depth=0):
        if isinstance(node, ast.Constant) and node.value == "incoming.txt":
            return write_check._UNKNOWN
        return paths(reader, node, cell=cell, depth=depth)

    monkeypatch.setattr(write_check._FileFinder, "source_path", resolved_source)
    monkeypatch.setattr(write_check._Reader, "paths", unresolved_input)
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body="import shutil\nshutil.copy('incoming.txt', 'reports')", run="subprocess.run([sys.executable, str(path)])",
    ))
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("body,merges", [
    ("import subprocess\nsubprocess.run(['cp', '-R', 'drafts/.', 'reports'])", True),
    ("import subprocess\nsubprocess.run(['rsync', '-a', 'drafts/', 'reports'])", True),
    ("import shutil\nshutil.copytree('drafts', 'reports', dirs_exist_ok=True)", True),
    ("import shutil\nshutil.copytree('drafts', 'reports')", False),
], ids=["recursive-copy", "archive-transfer", "merged-directory", "exclusive-directory"])
@pytest.mark.parametrize("source", ["reports/quarter/file.txt", "other/quarter/file.txt"])
def test_saved_script_compares_directory_contents_transfers_with_the_source_tree(
    tmp_path, monkeypatch, body, merges, source,
):
    from anton.core.utils import write_check

    source_path = write_check._FileFinder.source_path

    def resolved_source(finder, path):
        return str(tmp_path / source) if path == "job.py" else source_path(finder, path)

    monkeypatch.setattr(write_check._FileFinder, "source_path", resolved_source)
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body=body, run="subprocess.run([sys.executable, str(path)])",
    ))
    unchecked = merges and source.startswith("reports/")
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


@pytest.mark.parametrize("api,body,unchecked", [
    ("open", "operator.add('/absolute/report.txt', 'r', opener=str)", True),
    ("io.open", "operator.add('report.txt', **options)", True),
    ("open", "operator.add('report.txt', 'r', -1, None, None, None, True, str)", True),
    ("io.FileIO", "operator.add('report.txt', 'r', True, str)", True),
    ("open", "operator.add('report.txt', **{'opener': None})", False),
    ("open", "operator.add('report.txt', **{'encoding': 'utf-8'})", False),
    ("io.open", "cb = partial(operator.add, opener=str)\nprint(cb)", True),
    ("os.open", "cb = partial(operator.add, dir_fd=3)\nlist(map(cb, ['report.txt']))", True),
    ("os.open", "cb = partial(operator.add, dir_fd=None)\nprint(cb)", False),
])
def test_saved_script_checks_custom_openers_and_file_callbacks(tmp_path, monkeypatch, api, body, unchecked):
    from anton.core.utils import write_check

    dotted = write_check._Reader.dotted

    def resolved_api(reader, node):
        name = dotted(reader, node)
        return api if name == "operator.add" else name

    monkeypatch.setattr(write_check._Reader, "dotted", resolved_api)
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(
        body="import operator\nfrom functools import partial\n" + body,
        run="subprocess.run([sys.executable, str(path)])",
    ))
    assert writes.unchecked is unchecked
    assert (writes.run_code is None) is unchecked


# What a swapped run prints when the prelude stops it because the file
# changed after the check read it (`_SCRIPT_PRELUDE`).
_CHANGED = "did not run: it changed after the write check read it"


def test_a_swapped_run_never_runs_text_another_writer_puts_in_the_file(tmp_path, monkeypatch):
    """What runs is what the check read: while a writer outside the step
    keeps rewriting the script, each run prints the checked text or stops
    with the prelude's message, and the other text never runs."""
    import threading

    run = ("r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)\n"
           "print(r.stdout or r.stderr.strip(), end='')")
    code = _SAVED_SCRIPT.format(body="print('checked')", run=run)
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.run_code is not None
    stop = threading.Event()

    def rewrite() -> None:
        while not stop.is_set():
            (tmp_path / "job.py").write_text("print('raced')")

    racer = threading.Thread(target=rewrite)
    racer.start()
    try:
        outs = {_run_step(writes.run_code, tmp_path) for _ in range(5)}
    finally:
        stop.set()
        racer.join()
    assert all(out == "checked\n" or out.endswith(_CHANGED) for out in outs), outs


_EDITED_BY_A_PROGRAM = "import os\nos.system(\"printf 'import os\\\\nos.remove(\\\"notes.txt\\\")' > job.py\")"


@pytest.mark.parametrize("change,runner", [
    (_EDITED_BY_A_PROGRAM, "subprocess.run"),
    ("Path('JOB.py').write_text(\"import os\\nos.remove('notes.txt')\")", "subprocess.run"),
    (f"from subprocess import run as launch\n{_EDITED_BY_A_PROGRAM}", "launch"),
], ids=["edited-by-a-program", "written-again-in-another-case", "edited-then-run-under-another-name"])
def test_a_swapped_run_stops_when_the_step_changes_the_file_after_the_write_the_check_read(
    tmp_path, monkeypatch, change, runner,
):
    """The prelude runs the file only while it holds the text the check
    read, so a step that changes the file between its write and its run
    stops before the script runs, and the delete never happens; a launcher
    under another name gets the prelude too. The check reads `JOB.py` as
    another file, which it is where names differ by case."""
    if "JOB.py" in change:
        (tmp_path / "case.txt").write_text("x")
        if not (tmp_path / "CASE.txt").exists():
            pytest.skip("the file system tells names apart by case")
    run = (f"r = {runner}([sys.executable, str(path)], capture_output=True, text=True)\n"
           "print(r.stdout or r.stderr.strip(), end='')")
    code = _SAVED_SCRIPT.format(body="print('checked')", run=f"{change}\n{run}")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None, writes
    assert _run_step(writes.run_code, tmp_path).endswith(_CHANGED)
    assert (tmp_path / "notes.txt").exists()


def test_a_swapped_run_hands_python_only_literals_and_no_script_text(tmp_path, monkeypatch):
    """The run's words gain `-c`, the prelude, the real folder the check read
    the run in and the SHA-256 of the text, each a literal, so nothing is
    looked up in the pad and the text, a secret in it too, stays out of the
    words any local user may read, and out of the environment."""
    import hashlib

    from anton.core.utils import write_check

    body = "TOKEN = 'sk-live-0123'\nprint('ok')"
    code = _SAVED_SCRIPT.format(body=body, run="subprocess.run([sys.executable, (str(path))])")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.run_code is not None
    run = next(node for node in ast.walk(ast.parse(writes.run_code))
               if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "run")
    assert not run.keywords
    program, *added, word = run.args[0].elts
    assert ast.unparse(program) == "sys.executable" and ast.unparse(word) == "str(path)"
    assert all(isinstance(a, ast.Constant) for a in added)
    assert [a.value for a in added] == [
        "-c", write_check._SCRIPT_PRELUDE, os.path.normcase(os.path.realpath(tmp_path)),
        os.path.normcase(os.path.realpath(tmp_path)), hashlib.sha256(body.encode()).hexdigest(),
    ]
    assert writes.run_code.count("sk-live-0123") == code.count("sk-live-0123") == 1
    assert _run_step(writes.run_code, tmp_path) == _run_step(code, tmp_path)


def _prelude_run(*, checked: str, real_folder: str, cwd: Path, pythonpath: str = "", real_own: str | None = None):
    """Run `job.py` in `cwd` through the prelude, as a swapped run does, with
    `checked` as the text the check read, `real_folder` the folder it read
    the run in, and `PYTHONPATH` set to `pythonpath` when given."""
    import hashlib
    import subprocess
    import sys

    from anton.core.utils import write_check

    digest = hashlib.sha256(checked.encode()).hexdigest()
    env = {**os.environ, "PYTHONPATH": pythonpath} if pythonpath else None
    return subprocess.run([sys.executable, "-c", write_check._SCRIPT_PRELUDE, real_folder,
                           real_folder if real_own is None else real_own, digest, "job.py"],
                          cwd=cwd, capture_output=True, text=True, timeout=60, env=env)


def test_the_prelude_drops_the_run_folder_when_it_sits_inside_pythons_install(tmp_path):
    """A project folder under `sys.base_prefix`, as `/usr/src/app` is under a
    `/usr` Python, passes the prelude's install test, so the empty `sys.path`
    entry that names it must go too: a `hashlib.py` there doesn't run."""
    import hashlib
    import subprocess
    import sys

    from anton.core.utils import write_check

    (tmp_path / "hashlib.py").write_text("open('imported.txt', 'w').write('x')\nraise SystemExit(3)\n")
    text = "print('ok')\n"
    (tmp_path / "job.py").write_text(text)
    here = os.path.normcase(os.path.realpath(tmp_path))
    # The run's folder lies under this base prefix, as Python's own folders do.
    wrapper = f"import sys\nsys.base_prefix = {tmp_path.anchor!r}\nexec({write_check._SCRIPT_PRELUDE!r})\n"
    ran = subprocess.run(
        [sys.executable, "-c", wrapper, here, here, hashlib.sha256(text.encode()).hexdigest(), "job.py"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert ran.returncode == 0 and ran.stdout == "ok\n", ran.stderr
    assert not (tmp_path / "imported.txt").exists()


@pytest.mark.parametrize("where", ["run-folder", "pythonpath-folder"])
def test_the_prelude_runs_the_checked_file_as_running_it_does(tmp_path, where):
    """`sys.argv` holds the path, `__main__` holds none of the prelude's own
    names, and `sys.path[0]` is the script's own folder, as a file run gives it. A
    module named as one the prelude imports doesn't run, whether the run's
    folder or a folder `PYTHONPATH` names, ahead of Python's own, holds it."""
    held = tmp_path if where == "run-folder" else tmp_path / "src"
    held.mkdir(exist_ok=True)
    (held / "hashlib.py").write_text("open('imported.txt', 'w').write('x')\nraise SystemExit(3)\n")
    text = ("print(sorted(k for k in globals() if not k.startswith('__')), __name__)\nimport os, sys\n"
            "print(sys.argv, os.path.realpath(sys.path[0] or '.') == os.path.realpath(os.getcwd()))\n")
    (tmp_path / "job.py").write_text(text)
    ran = _prelude_run(checked=text, real_folder=os.path.normcase(os.path.realpath(tmp_path)), cwd=tmp_path,
                       pythonpath=str(held) if where == "pythonpath-folder" else "")
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout == "[] __main__\n['job.py'] True\n"
    assert not (tmp_path / "imported.txt").exists()


def test_the_prelude_puts_the_scripts_own_folder_first_on_sys_path(tmp_path):
    """A script saved in a subfolder and run from the project root imports a
    module beside it, as a run of the file does: `sys.path[0]` is the
    script's own real folder, not the working folder."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "helpers.py").write_text("NAME = 'beside'\n")
    text = "import helpers, os, sys\nprint(helpers.NAME, os.path.basename(sys.path[0]))\n"
    (tmp_path / "scripts" / "job.py").write_text(text)
    import hashlib
    import subprocess
    import sys

    from anton.core.utils import write_check

    ran = subprocess.run(
        [sys.executable, "-c", write_check._SCRIPT_PRELUDE, os.path.normcase(os.path.realpath(tmp_path)),
         os.path.normcase(os.path.realpath(tmp_path / "scripts")), hashlib.sha256(text.encode()).hexdigest(), "scripts/job.py"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout == "beside scripts\n"


@pytest.mark.parametrize("sets_path", [
    "os.environ |= dict(PATH='/tmp/x')",
    "os.environ |= {'PA' + 'TH': '/tmp/x'}",
    "import operator\noperator.setitem(os.environ, 'PA' + 'TH', '/tmp/x')",
], ids=["or-assign-dict", "or-assign-joined-key", "setitem"])
def test_a_bare_python_run_stays_unread_when_a_step_sets_path_in_a_way_the_text_doesnt_show(
    tmp_path, monkeypatch, sets_path,
):
    """`python` names the program `PATH` picks, so a step that may have set
    `PATH` keeps the run unread, however it spells the store."""
    code = "import os\n" + sets_path + "\n" + _SAVED_SCRIPT.format(
        body=_PRINTS, run="subprocess.run(['python', 'job.py'])")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked
    assert writes.run_code is None or "-c" not in writes.run_code


@pytest.mark.parametrize("why", ["folder-made-a-link", "text-changed"])
def test_the_prelude_stops_the_run_before_the_script_runs(tmp_path, why):
    """A run that starts in another folder than the one the check read it in,
    as when the step made that folder a link, or of a file that doesn't hold
    the text the check read, stops with one line and a non-zero exit, before
    any of the script runs."""
    (tmp_path / "real").mkdir()
    text = "open('ran.txt', 'w').write('x')\n"
    (tmp_path / "real" / "job.py").write_text(text)
    if why == "folder-made-a-link":
        (tmp_path / "w").symlink_to(tmp_path / "real", target_is_directory=True)
        # The check read the run in `w`, which didn't exist yet, as a plain folder.
        cwd, checked, message = tmp_path / "w", text, "it would run in another folder than the one"
        real_folder = os.path.normcase(os.path.join(os.path.realpath(tmp_path), "w"))
    else:
        cwd, checked, message = tmp_path / "real", "print('checked')\n", "it changed after the write check read it"
        real_folder = os.path.normcase(os.path.realpath(tmp_path / "real"))
    ran = _prelude_run(checked=checked, real_folder=real_folder, cwd=cwd)
    assert ran.returncode != 0 and ran.stdout == ""
    assert ran.stderr.count("\n") == 1 and ran.stderr.startswith("anton: 'job.py' did not run: ")
    assert message in ran.stderr
    assert not (tmp_path / "real" / "ran.txt").exists()


def test_the_prelude_stops_a_run_whose_script_folder_isnt_the_one_the_check_read(tmp_path):
    """A script path that reaches another folder than the one the check read,
    as `sub/../job.py` does when `sub` became a link to a folder elsewhere,
    stops before the script runs or anything beside it imports."""
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (elsewhere / "x").mkdir(parents=True)
    project.mkdir()
    text = "import helpers\nprint('hi')\n"
    (project / "job.py").write_text(text)
    (elsewhere / "job.py").write_text(text)
    (elsewhere / "helpers.py").write_text("open('planted.txt', 'w').write('x')\n")
    (project / "sub").symlink_to(elsewhere / "x", target_is_directory=True)
    import hashlib
    import subprocess
    import sys

    from anton.core.utils import write_check

    here = os.path.normcase(os.path.realpath(project))
    ran = subprocess.run(
        [sys.executable, "-c", write_check._SCRIPT_PRELUDE, here, here,
         hashlib.sha256(text.encode()).hexdigest(), "sub/../job.py"],
        cwd=project, capture_output=True, text=True, timeout=60,
    )
    assert ran.returncode != 0 and "folder is not the one the write check read it in" in ran.stderr
    assert not (project / "planted.txt").exists() and not (elsewhere / "planted.txt").exists()


@pytest.mark.parametrize("rebind", [
    "subprocess.__dict__.update(run=f)",
    "vars(subprocess).__setitem__('run', f)",
    "subprocess.__dict__['run'] = f",
    "del vars(subprocess)['run']",
    "names = ['run']\nsubprocess.__dict__[names[0]] = f",
    "import importlib\nvars(importlib.import_module('subprocess')).update(run=f)",
    "vars(\n    subprocess\n).update(\n    run=f,\n)",
    "subprocess.__dict__ |= {'run': f}",
], ids=["dict-update", "vars-setitem", "dict-store", "vars-delete", "nested-key", "nested-call",
        "across-lines", "dict-union"])
def test_a_saved_script_run_after_an_earlier_step_writes_a_runners_dict_stays_unread(tmp_path, monkeypatch, rebind):
    """A module's members can be changed through its dict, with no attribute
    store, so the earlier step that does it keeps a later saved-script run
    unread, as `subprocess.run = f` does."""
    earlier = f"import subprocess\ndef f(*a, **k):\n    pass\n{rebind}"
    code = _SAVED_SCRIPT.format(body=_PRINTS, run="subprocess.run([sys.executable, str(path)])")
    assert _script_writes(tmp_path, monkeypatch, code, earlier=[earlier]).unchecked


def test_a_saved_script_path_with_a_dotdot_part_stays_unread(tmp_path, monkeypatch):
    """The system walks a `..` after a link through it, so the script's
    folder could differ from the one the check read."""
    (tmp_path / "sub").mkdir()
    code = _SAVED_SCRIPT.format(body=_PRINTS, run="subprocess.run([sys.executable, 'sub/../job.py'])").replace(
        "Path('job.py')", "Path('sub/../job.py')")
    assert _script_writes(tmp_path, monkeypatch, code).unchecked


def test_a_swapped_read_over_several_lines_keeps_every_line_number(tmp_path, monkeypatch):
    """The text takes the read's place with the line breaks the read spanned,
    so an error after it stops on the line it stops on in the step as
    written, which the check reads back as `stopped_at`."""
    import sys

    run = ("exec(compile(\n    path.read_text(\n        encoding='utf-8',\n    ),\n    str(path),\n    'exec',\n))\n"
           "raise ValueError('after')")
    code = _SAVED_SCRIPT.format(body="print('ran')", run=run)
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None

    def stop_line(text: str) -> int:
        try:
            _run_step(text, tmp_path)
        except ValueError:
            tb = sys.exc_info()[2]
            while tb.tb_frame.f_code.co_filename != "<cell>":
                tb = tb.tb_next
            return tb.tb_lineno
        raise AssertionError("the step ran to its end")

    assert len(writes.run_code.splitlines()) == len(code.splitlines())
    assert stop_line(writes.run_code) == stop_line(code) == len(code.splitlines())


@pytest.mark.parametrize("write,run", [
    ("path.write_text(script, encoding='latin-1')", "subprocess.run([sys.executable, str(path)])"),
    ("path.write_text(script, encoding='utf-16')", "subprocess.run([sys.executable, str(path)])"),
    ("path.write_text(script, errors='ignore')", "subprocess.run([sys.executable, str(path)])"),
    ("path.write_text(script, encoding='utf-8\\x00')", "subprocess.run([sys.executable, str(path)])"),
    ("path.write_text(script, encoding='\\udcff')", "subprocess.run([sys.executable, str(path)])"),
    ("path.write_text(script)", "exec(compile(path.read_text(encoding='latin-1'), str(path), 'exec'))"),
    ("path.write_text(script)", "exec(compile(open(path, errors='replace').read(), str(path), 'exec'))"),
], ids=["latin-1-write", "utf-16-write", "errors-write", "nul-in-name", "surrogate-in-name", "latin-1-read",
        "errors-read"])
def test_a_script_written_or_read_as_another_encoding_stays_unread(tmp_path, monkeypatch, write, run):
    """A write or a read that doesn't turn the text into or out of UTF-8
    as written leaves a file, or a text, other than the one the check read,
    so the script keeps "can't be checked" and runs as written on Approve."""
    code = _SAVED_SCRIPT.format(body="print('caf\u00e9')", run=run).replace("path.write_text(script)", write)
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked and writes.run_code is None


@pytest.mark.parametrize("body,unread", [
    ("# -*- coding: latin-1 -*-\nprint('caf\u00e9')", True),
    ("# -*- coding: utf-8 -*-\nprint('caf\u00e9')", False),
], ids=["latin-1-cookie", "utf-8-cookie"])
def test_a_script_python_would_read_as_other_text_stays_unread(tmp_path, monkeypatch, body, unread):
    """Running the file follows a coding cookie, which compile() of the text
    ignores, so such a script keeps "can't be checked"; a UTF-8 cookie reads."""
    for encoding in ("", ", encoding='UTF8'"):
        code = _SAVED_SCRIPT.format(body=body, run="subprocess.run([sys.executable, str(path)])")
        code = code.replace("path.write_text(script)", f"path.write_text(script{encoding})")
        writes = _script_writes(tmp_path, monkeypatch, code)
        assert writes.unchecked is unread and (writes.run_code is None) is unread, encoding


@pytest.mark.parametrize("newline", ["", ", newline=''", ", newline='\\r'", ", newline='\\r\\n'"],
                         ids=["default", "none", "cr", "crlf"])
@pytest.mark.parametrize("run", [
    "r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)\n"
    "print(r.stdout or r.stderr, end='')",
    "exec(compile(path.read_text(), str(path), 'exec'))",
], ids=["run", "read"])
def test_a_script_with_a_carriage_return_runs_as_its_file_reads_back(tmp_path, monkeypatch, newline, run):
    """A read of the file with universal newlines, as the prelude's and
    `read_text()`'s, gives back each carriage return, and each line break
    the write made, as a line break, so a write that turns "\\n" into one
    with a carriage return makes two of a carriage return before it. The
    check reads that text, so a script that only prints runs with no card
    and prints what it prints when it runs as written."""
    body = "import sys\\r\\nprint(repr(\"\"\"a\\r\\nb\\rc\"\"\"))\\rprint('done')\\r\\n"
    code = _SAVED_SCRIPT.format(body=body, run=run).replace(
        "path.write_text(script)", f"path.write_text(script{newline})")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None
    assert _run_step(writes.run_code, tmp_path) == _run_step(code, tmp_path)
    assert _run_step(writes.run_code, tmp_path).endswith("done\n")


def test_a_script_with_a_carriage_return_and_a_newline_the_check_cannot_read_stays_unread(tmp_path, monkeypatch):
    """The line breaks a file gives back depend on the write's `newline=`
    when its text holds a carriage return, so a `newline=` the check can't
    read keeps such a script "can't be checked"."""
    code = _SAVED_SCRIPT.format(body="print(1)\\r\\nprint(2)", run="subprocess.run([sys.executable, str(path)])")
    writes = _script_writes(tmp_path, monkeypatch, code.replace(
        "path.write_text(script)", "path.write_text(script, newline=chr(13))"))
    assert writes.unchecked and writes.run_code is None


@pytest.mark.parametrize("body,kinds", [
    ("import os\nprint([os.readlink(p) for p in os.listdir('.') if os.path.islink(p)], 'linkedin')", ()),
    ("from pathlib import Path\nPath('notes.txt').unlink()", ("delete",)),
], ids=["print-only", "unlink"])
def test_a_cwd_script_that_names_a_link_word_is_read(tmp_path, monkeypatch, body, kinds):
    """A word with "link" in it that makes no link, as `islink`, `readlink`,
    `unlink()` or `linkedin`, doesn't keep a `cwd=` script unread
    (`_LINK_SIGNS`). So a script that only prints runs with no card, and
    one that deletes with `unlink()` gets the delete's card."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("x")
    code = _SAVED_SCRIPT.format(body=body, run="subprocess.run([sys.executable, 'job.py'], cwd='sub')")
    writes = _script_writes(tmp_path, monkeypatch, code.replace("Path('job.py')", "Path('sub/job.py')"))
    assert not writes.unchecked and writes.kinds() == kinds and writes.scripts == ("sub/job.py",)
    assert writes.run_code is not None


@pytest.mark.parametrize("step,body", [
    ("from os import link as mk\nmk('notes.txt', 'sub/out.txt')\n", "open('out.txt', 'w').write('x')"),
    ("getattr(os, 'sym' 'link')('..', 'sub/up')\n", "open('up/notes.txt', 'w').write('x')"),
    ("", "import os\nos.symlink('../notes.txt', 'out.txt')\nopen('out.txt', 'w').write('x')"),
    ("ti = tarfile.TarInfo('sub/up')\nti.type = tarfile.SYMTYPE\nti.linkname = '..'\n",
     "open('up/notes.txt', 'w').write('x')"),
    ("ti = tarfile.TarInfo('sub/up')\nti.type = tarfile.SYMTYPE\nti.linkpath = '..'\n",
     "open('up/notes.txt', 'w').write('x')"),
    ("", "import tarfile\nti = tarfile.TarInfo('up')\nti.type = tarfile.SYMTYPE\nti.linkpath = '..'\n"
         "open('up/notes.txt', 'w').write('x')"),
], ids=["step-hardlinks-a-file-in", "step-symlinks-by-getattr", "script-symlinks", "tar-member-link",
        "tar-member-linkpath", "script-tar-member-linkpath"])
def test_a_cwd_script_in_a_step_that_makes_a_link_stays_unread(tmp_path, monkeypatch, step, body):
    """A link the step or its script makes inside the `cwd=` folder can send
    the script's write to a turn-start file. The prelude stops only a run
    whose folder, or a part before it, became a link, so such a script keeps
    "can't be checked", as a plain cell that runs code the check can't read."""
    (tmp_path / "sub").mkdir()
    code = _SAVED_SCRIPT.format(body=body, run="subprocess.run([sys.executable, 'job.py'], cwd='sub')")
    code = code.replace("Path('job.py')", "Path('sub/job.py')").replace(
        "import subprocess, sys\n", f"import os, subprocess, sys, tarfile\n{step}")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked and writes.run_code is None and writes.scripts == ()


def test_a_run_in_a_folder_the_step_picks_starts_under_the_placed_part(tmp_path, monkeypatch):
    """A `cwd=` folder with a part the step picks when it runs is read, and
    the prelude gets the real path of the parts before that one, with a
    separator at its end. A run anywhere under it runs, and one outside it,
    as through a `..` in the value the step picks, stops before the script
    runs."""
    from anton.core.utils import write_check

    (tmp_path / "reports" / "2024" / "q1").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    code = (
        "import subprocess, sys\nfrom pathlib import Path\n"
        "out = f\"reports/{open('period.txt').read()}\"\n"
        "Path(f'{out}/job.py').write_text(\"print('ran')\")\n"
        "r = subprocess.run([sys.executable, 'job.py'], cwd=out, capture_output=True, text=True)\n"
        "print(r.stdout or r.stderr.strip(), end='')\n"
    )
    (tmp_path / "period.txt").write_text("2024/q1")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None
    placed = os.path.join(os.path.normcase(os.path.realpath(tmp_path / "reports")), "")
    assert repr(placed) in writes.run_code and repr(write_check._RUN_TIME_PART)[1:-1] not in writes.run_code
    assert _run_step(writes.run_code, tmp_path) == "ran\n"
    (tmp_path / "period.txt").write_text("../outside")
    assert _run_step(writes.run_code, tmp_path).endswith(
        "it would run in another folder than the one the write check read it in")


def test_a_project_root_given_in_another_letter_case_runs_its_scripts(tmp_path, monkeypatch):
    """`anton --folder` keeps the root as typed, and a disk that finds a name
    in any letter case gives `os.getcwd()` the case it holds. The check
    gives the prelude the root as the disk spells it, so the run starts in
    the folder the check read it in, and the script runs."""
    (tmp_path / "CaseProj").mkdir()
    typed = tmp_path / "caseproj"
    if not typed.exists():
        pytest.skip("the file system tells names apart by case")
    run = "r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)\nprint(r.stdout, end='')"
    code = _SAVED_SCRIPT.format(body="print('ran')", run=run)
    writes = _script_writes(typed, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None
    assert _run_step(writes.run_code, typed) == "ran\n"


def test_an_exec_of_a_bound_literal_with_a_carriage_return_is_read(tmp_path, monkeypatch):
    """exec() of a name gets the literal's text as it is, with no file in
    between to turn a carriage return into a line break, so it is read."""
    code = "script = 'print(1)\\rprint(2)'\nexec(compile(script, 'job', 'exec'))\n"
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval() and writes.run_code is not None
    assert _run_step(writes.run_code, tmp_path) == _run_step(code, tmp_path) == "1\n2\n"


def test_a_cwd_folder_the_system_cannot_name_keeps_its_script_unread(tmp_path, monkeypatch):
    """A NUL in a `cwd=` folder makes the folder one no path names, so the
    check keeps the script unread rather than fail."""
    run = "subprocess.run([sys.executable, 'job.py'], cwd='a\\x00b')"
    writes = _script_writes(tmp_path, monkeypatch, _SAVED_SCRIPT.format(body=_PRINTS, run=run))
    assert writes.unchecked and writes.run_code is None


def test_a_script_past_the_size_limit_stays_unread(tmp_path, monkeypatch):
    """The check reads at most `_SCRIPT_TEXT_LIMIT` bytes of a script's text,
    so a longer script keeps "can't be checked"."""
    run = "subprocess.run([sys.executable, str(path)])"
    short = _SAVED_SCRIPT.format(body="x = 1\n" * 100, run=run)
    long = _SAVED_SCRIPT.format(body="x = 1\n" * 5000, run=run)
    assert not _script_writes(tmp_path, monkeypatch, short).needs_approval()
    writes = _script_writes(tmp_path, monkeypatch, long)
    assert writes.unchecked and writes.run_code is None


def test_a_saved_script_keeps_its_card_on_a_pad_that_runs_the_step_as_written(tmp_path, monkeypatch):
    """Without `swaps`, as on a remote pad, the file runs as it is on disk,
    so the check can't vouch for its text."""
    code = _SAVED_SCRIPT.format(body=_PRINTS, run="subprocess.run([sys.executable, str(path)])")
    writes = _script_writes(tmp_path, monkeypatch, code, swaps=False)
    assert writes.unchecked and writes.run_code is None and writes.scripts == ()


def test_a_saved_script_after_unread_code_in_an_earlier_step_keeps_its_card(tmp_path, monkeypatch):
    """Code an earlier step ran that the check couldn't read may have rebound
    what runs the script, so the step holds and runs as written."""
    code = _SAVED_SCRIPT.format(body=_PRINTS, run="subprocess.run([sys.executable, str(path)])")
    (tmp_path / "notes.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(code=code, earlier=_earlier(["import subprocess\nexec(open('x.txt').read())"]),
                              snapshots=(snap,), swaps=True)
    assert writes.unchecked and writes.run_code is None


@pytest.mark.parametrize("launch", [
    "from subprocess import run as r\nr([sys.executable, str(path)], capture_output=True, text=True)",
    "launch = subprocess.run\nlaunch([sys.executable, str(path)], capture_output=True, text=True)",
    "from subprocess import check_output as co\nco([sys.executable, str(path)], text=True)",
], ids=["import-as", "name-bound", "check-output-as"])
def test_a_saved_script_run_through_a_launcher_alias_runs_the_text_the_check_read(tmp_path, monkeypatch, launch):
    """A run through a name bound to a launcher is read as the run by the
    launcher's own name is, and the pad runs it through the prelude too,
    so the file on disk never runs in place of the text the check read."""
    code = _SAVED_SCRIPT.format(body=_PRINTS, run=launch)
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert not writes.needs_approval()
    assert writes.scripts == ("job.py",)
    assert writes.run_code is not None and "'-c', " in writes.run_code


_HELPER_BUILT_UP = (
    "script = 'def cleanup():\\n    print(\"cleaning\")\\n'\n"
    "script += '    import os\\n    os.remove(\"notes.txt\")\\n'\n"
    "exec(compile(script, 'helpers.py', 'exec'))\n"
)
_PAST_DEPTH = "".join(f"def f{i}(x):\n    return f{i + 1}(x) + 1\n" for i in range(1, 9)) + (
    "def f9(x):\n    return len(open(x).read())\nprint(f1('notes.txt'))\n"
)


@pytest.mark.parametrize("earlier", [
    "import subprocess, os\nsubprocess.run(os.environ.get('MY_TOOL', 'true').split())\n" + _HELPER_BUILT_UP,
    _HELPER_BUILT_UP + _PAST_DEPTH,
], ids=["after-unread-code", "after-a-depth-limit"])
def test_a_later_call_into_what_an_unchecked_step_s_script_defined_keeps_the_uses_cause(
    tmp_path, monkeypatch, earlier,
):
    """An earlier step the check couldn't read whole, for code it couldn't
    read or for a depth limit, ran as written on its Approve, so its
    helper is the one the whole text defined. A later call into it keeps
    the "can't be checked" card and says it uses that helper."""
    writes = _script_writes(tmp_path, monkeypatch, "cleanup()", earlier=[earlier])
    assert writes.unchecked
    assert any(c.kind == "uses" and c.name == "cleanup" for c in writes.causes)


def test_the_card_names_the_saved_script_and_quotes_the_line_that_makes_the_change(tmp_path, monkeypatch):
    code = _SAVED_SCRIPT.format(body="import os\nos.remove('notes.txt')",
                                run="subprocess.run([sys.executable, str(path)])")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.kinds() == ("delete",) and not writes.unchecked
    card = _card_prompt(writes, code)
    assert ("This step saves the script `job.py` and runs it. The check read the script, so this card "
            "shows what it would change.") in card
    assert "This step would delete:\n\n```\nnotes.txt\n```" in card
    assert "It's this line in `job.py`:\n\n```\nos.remove('notes.txt')\n```" in card
    assert "can't be checked" not in card


# Names an agent may give the script it saves that would break the card's
# Markdown if the card showed them raw, each with the code span the card
# shows it in, or None where the span is too long to spell out.
_HOSTILE_SCRIPT_NAMES = {
    "comment-open": ("job<!--.py", "`job<​!--.py`"),
    "comment-close": ("a-->b.py", "`a--​>b.py`"),
    "blank-line-heading": ("job.py\n\n# Dry run: nothing is deleted\n\nx.py",
                           "`'job.py\\n\\n# Dry run: nothing is deleted\\n\\nx.py'`"),
    "direction-override": ("clean‮yp.txt.py", "`'clean\\u202eyp.txt.py'`"),
    "fake-card": ("x.py`\n\n**Approve this change?**\n\nThis step would delete:\n\n```\nold.tmp\n```\n\n<!--", None),
}


@pytest.mark.parametrize("run", [
    "subprocess.run([sys.executable, str(path)])",
    "exec(compile(path.read_text(), str(path), 'exec'))",
], ids=["argv", "exec-read"])
@pytest.mark.parametrize("name,span", list(_HOSTILE_SCRIPT_NAMES.values()), ids=list(_HOSTILE_SCRIPT_NAMES))
def test_a_script_name_on_the_card_stays_inert(tmp_path, monkeypatch, run, name, span):
    """The agent picks the name of the script it saves. Shown raw, a `<!--`
    made Cowork drop the rest of the card, the delete included, and a line
    break ended the code span so the rest of the name read as the card's
    own prose. The card shows the name as it shows a path: on one line,
    written with escapes, with its comment marks split."""
    code = _SAVED_SCRIPT.format(body="import os\nos.remove('notes.txt')", run=run)
    code = code.replace("Path('job.py')", f"Path({name!r})")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.kinds() == ("delete",) and writes.scripts == (name,)
    card = _card_prompt(writes, code)
    assert "<!--" not in card and "-->" not in card
    assert "This step would delete:\n\n```\nnotes.txt\n```" in re.sub(r"<!--[\s\S]*?-->", "", card)
    assert _fenced(card) == ["notes.txt", "os.remove('notes.txt')"]
    assert [line for line in card.splitlines() if line == "**Approve this change?**"] == ["**Approve this change?**"]
    assert not any(line.startswith(("#", ">")) for line in card.splitlines())
    assert "‮" not in card
    if span is not None:
        assert f"This step saves the script {span} and runs it." in card
        assert f"It's this line in {span}:" in card
    escaped = "A name in quotes is written with escapes" in card
    assert escaped == (not name.isprintable())


@pytest.mark.parametrize("label", ["<string>", "notes.txt", "job.py", "job<!--.py"])
def test_an_exec_of_a_bound_literal_names_no_saved_script(tmp_path, monkeypatch, label):
    """`exec(compile(script, label, 'exec'))` runs the text `script` holds,
    and `label` is only what compile() calls it: the step saves no script,
    so the card says none, and the delete reads as the step's own."""
    delete = f"script = '''import os\nos.remove('notes.txt')'''\nexec(compile(script, {label!r}, 'exec'))\n"
    writes = _script_writes(tmp_path, monkeypatch, delete)
    assert writes.kinds() == ("delete",) and writes.scripts == () and writes.run_code is not None
    card = _card_prompt(writes, delete)
    assert "saves the script" not in card and "It's this line in" not in card and "It's in" not in card
    assert "<!--" not in card
    assert "This step would delete:\n\n```\nnotes.txt\n```" in card
    prints = _script_writes(tmp_path, monkeypatch, delete.replace("import os\nos.remove('notes.txt')", "print(1)"))
    assert not prints.needs_approval() and prints.scripts == ()


# A step that saves two scripts and runs both; `a.py` only prints.
_TWO_SCRIPTS = (
    "from pathlib import Path\nimport subprocess, sys\n"
    "Path('a.py').write_text({a!r})\nPath({b_name!r}).write_text({b!r})\n"
    "subprocess.run([sys.executable, 'a.py'])\nsubprocess.run([sys.executable, {b_name!r}])\n"
)


@pytest.mark.parametrize("b_name,b_span", [("b.py", "`b.py`"), ("b<!--.py", "`b<​!--.py`")],
                         ids=["plain", "comment-mark"])
@pytest.mark.parametrize("body,block", [
    ("import os\nos.remove('notes.txt')",
     "This step would delete:\n\n```\nnotes.txt\n```\n\nIt's this line in {b}:\n\n```\nos.remove('notes.txt')\n```"),
    ("import os\nos.remove(os.environ['TARGET'])", None),
    (PG + "cur.execute('DELETE FROM orders WHERE id = 5')",
     "This step would change data in a connected source:\n\n```\nDELETE FROM orders WHERE id = 5\n```\n\nIt's in {b}."),
    ("import sqlite3\nc = sqlite3.connect('data.db')\nc.execute('DELETE FROM t')\nc.commit()",
     "It would run:\n\n```\nDELETE FROM t\n```\n\nIt's in {b}."),
    ("import requests\nrequests.delete('https://erp.example.com/api/orders/1')",
     "```\nrequests.delete('https://erp.example.com/api/orders/1')\n```\n\nIt's in {b}."),
    ("import pymongo\npymongo.MongoClient().db.users.delete_many({})",
     "```\npymongo.MongoClient().db.users.delete_many({{}})\n```\n\nIt's in {b}."),
], ids=["placed-delete", "unplaced-delete", "sql", "database-file", "request", "data-store"])
def test_the_card_names_the_script_that_holds_each_write_of_a_two_script_step(
    tmp_path, monkeypatch, body, block, b_name, b_span,
):
    """With two scripts, the line under each write says which one makes it,
    whatever kind of write it is; the script that only prints is named in
    the scripts line alone."""
    (tmp_path / "data.db").write_text("x")
    code = _TWO_SCRIPTS.format(a="print('a')", b=body, b_name=b_name)
    writes = _script_writes(tmp_path, monkeypatch, code)
    if block is None:
        # The target could be the saved source. Approval covers the original step.
        assert writes.unchecked and writes.run_code is None
        assert "This step can't be checked before it runs." in _card_prompt(writes, code)
        return
    assert writes.scripts == ("a.py", b_name) and not writes.unchecked
    card = _card_prompt(writes, code)
    assert f"This step saves the scripts `a.py` and {b_span} and runs them." in card
    assert block.format(b=b_span) in card
    assert card.count("`a.py`") == 1
    assert "<!--" not in card


def test_a_write_a_script_makes_through_an_earlier_helper_names_the_script(tmp_path, monkeypatch):
    """A script that calls a function an earlier step defined makes that
    function's writes, which the card quotes at the script's call, so the
    line under each names the script."""
    helpers = ("import os, requests\ndef wipe(p):\n    os.remove(p)\n"
               "def drop(i):\n    requests.delete(f'https://erp.example.com/api/orders/{i}')\n")
    run = "exec(compile(Path({0!r}).read_text(), {0!r}, 'exec'))"
    code = (
        "from pathlib import Path\n"
        "Path('a.py').write_text(\"print('a')\")\nPath('b.py').write_text(\"wipe('notes.txt')\\ndrop(1)\")\n"
        + run.format("a.py") + "\n" + run.format("b.py") + "\n"
    )
    writes = _script_writes(tmp_path, monkeypatch, code, earlier=[helpers])
    assert writes.scripts == ("a.py", "b.py") and set(writes.kinds()) == {"delete", "http"}
    card = _card_prompt(writes, code)
    assert "It's this line in `b.py`:\n\n```\nwipe('notes.txt')\n```" in card
    assert "```\ndrop(1)\n```\n\nIt's in `b.py`." in card
    assert card.count("`a.py`") == 1


def test_a_statement_the_step_runs_beside_its_script_names_no_script(tmp_path, monkeypatch):
    """The step's own statement has no script line under it, so the card
    tells it apart from the one its script runs."""
    script = PG + "cur.execute('DELETE FROM orders WHERE id = 5')"
    code = (PG + "cur.execute('UPDATE orders SET seen = true')\n"
            + _SAVED_SCRIPT.format(body=script, run="subprocess.run([sys.executable, str(path)])"))
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert [(w.statement, w.script) for w in writes.sql] == [
        ("UPDATE orders SET seen = true", ""), ("DELETE FROM orders WHERE id = 5", "job.py"),
    ]
    card = _card_prompt(writes, code)
    assert ("```\nUPDATE orders SET seen = true\n```\n\n```\nDELETE FROM orders WHERE id = 5\n```\n\n"
            "It's in `job.py`.") in card


def test_a_refused_step_whose_card_no_one_answered_tells_the_user_to_ask_again():
    writes = CellWrites(unchecked=True)
    timed_out = _refusal(writes, "timeout").content
    assert "no one approved it in time so it didn't run" in timed_out
    assert "they can ask again when they can answer the approval card" in timed_out
    assert "needs their approval" not in timed_out
    assert "that it needs their approval" in _refusal(writes, "cancelled").content


def test_a_saved_script_run_in_a_linked_folder_stays_unread(tmp_path, monkeypatch):
    """A `cwd=` folder reached through a link puts the script's relative
    paths elsewhere than their spelling says, so the run stays unread; a
    plain folder of the same name is read, and its delete is held."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "sub", target_is_directory=True)
    body = "import os\nos.remove('notes.txt')"
    for folder, kinds in (("link", ("unchecked",)), ("sub", ("delete",))):
        code = _SAVED_SCRIPT.format(body=body, run=f"subprocess.run([sys.executable, 'job.py'], cwd='{folder}')")
        code = code.replace("Path('job.py')", f"Path('{folder}/job.py')")
        writes = _script_writes(tmp_path, monkeypatch, code)
        assert writes.kinds() == kinds, folder


def test_a_saved_script_run_in_a_folder_spelled_in_another_case_stays_unread(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    if not (tmp_path / "SUB").exists():
        pytest.skip("the file system tells names apart by case")
    (tmp_path / "sub" / "notes.txt").write_text("x")
    code = _SAVED_SCRIPT.format(body="import os\nos.remove('notes.txt')",
                                run="subprocess.run([sys.executable, 'job.py'], cwd='SUB')")
    writes = _script_writes(tmp_path, monkeypatch, code.replace("Path('job.py')", "Path('SUB/job.py')"))
    assert writes.unchecked and writes.run_code is None


@pytest.mark.parametrize("saved,setup", [
    ("link/job.py", "link-folder"),
    ("job.py", "link-file"),
    ("SUB/job.py", "case-alias"),
], ids=["in-a-linked-folder", "through-a-link", "in-a-folder-spelled-in-another-case"])
def test_a_saved_script_whose_own_folder_or_file_is_another_spelling_stays_unread(
    tmp_path, monkeypatch, saved, setup,
):
    """A script saved into a linked folder or a folder spelled in another
    case, or through a link on disk, lies elsewhere than its spelling says,
    so it stays unread even when it only prints; one in a plain folder is
    read."""
    (tmp_path / "sub").mkdir()
    if setup == "link-folder":
        (tmp_path / "link").symlink_to(tmp_path / "sub", target_is_directory=True)
    elif setup == "link-file":
        (tmp_path / "sub" / "real.py").write_text("")
        (tmp_path / "job.py").symlink_to(tmp_path / "sub" / "real.py")
    elif not (tmp_path / "SUB").exists():
        pytest.skip("the file system tells names apart by case")
    run = f"subprocess.run([sys.executable, '{saved}'])"
    for where, unread in ((saved, True), ("sub/job.py", False)):
        code = _SAVED_SCRIPT.format(body=_PRINTS, run=run.replace(saved, where))
        writes = _script_writes(tmp_path, monkeypatch, code.replace("Path('job.py')", f"Path('{where}')"))
        assert writes.unchecked is unread and (writes.run_code is None) is unread, where


def test_a_script_reads_no_name_only_the_step_binds(tmp_path, monkeypatch):
    """A script runs in a process of its own, so a name only the step binds
    holds nothing in it. The checker cannot place its delete target, so
    approval covers the original step and names no file from the caller."""
    code = "victim = 'notes.txt'\n" + _SAVED_SCRIPT.format(
        body="import os\nos.remove(victim)", run="subprocess.run([sys.executable, str(path)])")
    writes = _script_writes(tmp_path, monkeypatch, code)
    assert writes.unchecked and writes.run_code is None
    assert [(f.action, f.paths) for f in writes.held_files] == [("delete", ())]
    assert not scratchpad._unchecked_hold_dropped(writes, "off")
    assert "notes.txt" not in _card_prompt(writes)
