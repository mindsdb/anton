"""Which SQL statements may change a server, as the "outside" scope asks it.

`write_check.write_statements` names the statements it knows to change data,
which is what the ordinary scope holds. Under the "outside" scope a statement
sent to a server asks unless it is known to only read, or to change nothing
past its own session: `UNLOAD`, `COPY INTO 's3://...'` and `CALL` ask, and
`CREATE TEMP TABLE` and `SET` don't. This module reads statements with
`write_check`'s tokenizer and adds nothing to that module's own rules, so the
ordinary scope reads as it did.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence

from anton.core.utils import write_check as wc

#: Statements that read, by their first word.
_READS = frozenset({
    "SELECT", "SHOW", "DESCRIBE", "DESC", "PRAGMA", "VALUES", "TABLE", "FROM", "SUMMARIZE", "PIVOT", "UNPIVOT",
    "LIST", "LS", "HELP", "GET",
})
#: Statements whose effect ends with the session, or that open, close or steer it.
_SESSION = frozenset({
    "START", "COMMIT", "ROLLBACK", "END", "SAVEPOINT", "RELEASE", "ABORT", "RESET", "UNSET", "USE", "DECLARE",
    "FETCH", "MOVE", "OPEN", "CLOSE", "DEALLOCATE", "PREPARE", "LISTEN", "UNLISTEN", "DISCARD", "SAVE", "PRINT", "GO",
    "RETURN", "THROW", "RAISERROR", "WAITFOR", "BREAK", "CONTINUE", "ATTACH", "INSTALL", "CACHE", "UNCACHE",
})
#: Those of them that change the server where one of these words follows: `RESET MASTER`, `PREPARE TRANSACTION 'a'`.
_CHANGES_BY_NEXT: dict[str, frozenset[str]] = {
    "START": frozenset({"REPLICA", "SLAVE", "GROUP_REPLICATION"}),
    "RESET": frozenset({"MASTER", "REPLICA", "SLAVE", "PERSIST", "BINARY", "QUERY"}),
    "INSTALL": frozenset({"PLUGIN", "COMPONENT", "SONAME"}), "PREPARE": frozenset({"TRANSACTION"}),
    "ATTACH": frozenset({"TABLE", "PARTITION", "VIEW", "DICTIONARY"}),
}
#: Where T-SQL runs a second statement with no `;` before it: `SET NOCOUNT ON DELETE FROM t`.
_RUNS_ON = _SESSION | {"SET", "BEGIN", "SELECT"}
#: The words another names something after, so a verb there is a name or a part of the first statement: `FOR UPDATE`.
_BEFORE_A_NAME = frozenset({
    "SELECT", "DISTINCT", "ALL", "TOP", "AS", "BY", "FOR", "DO", "THEN", "WHEN", "FROM", "JOIN", "WHERE", "AND", "OR", "NOT", "TO", "IN",
    "LISTEN", "UNLISTEN",
})
#: What T-SQL and the scripting dialects run another statement after, on the same line.
_CONTROLS = frozenset({"IF", "ELSE", "WHILE"})
#: Where the main statement of a `WITH` starts.
_MAIN = frozenset({
    "SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "VALUES", "TABLE", "FROM", "CREATE", "REPLACE", "CALL", "PIVOT", "UNPIVOT",
})
#: Procedures that describe a database.
_READING_PROCEDURES = re.compile(
    r"SP_(HELP\w*|COLUMNS\w*|TABLES\w*|WHO2?|SPACEUSED|DATABASES|F?PKEYS\w*|FKEYS\w*|STATISTICS\w*|DESCRIBE_\w+|STORED_PROCEDURES)"
    r"|PRAGMA_\w+|DUCKDB_\w+|LABELS|RELATIONSHIPTYPES|PROPERTYKEYS")
#: Functions a `SELECT` acts by, by their schema: they schedule a job, send a message or reach another server.
_ACTING_FUNCTIONS: dict[str, re.Pattern[str]] = {
    "NET": re.compile(r"HTTP_(POST|DELETE|PUT|PATCH)"),
    "CRON": re.compile(r"(UN)?SCHEDULE\w*|ALTER_JOB"),
    "PGMQ": re.compile(r"SEND\w*|DELETE|ARCHIVE|POP|PURGE\w*|(CREATE|DROP|DETACH)\w*|SET_VT|CONVERT_\w+|(READ|POP)_\w*DELETE\w*"),
    "GRAPHILE_WORKER": re.compile(r"ADD_JOBS?|(COMPLETE|RESCHEDULE|REMOVE|PERMANENTLY_FAIL|FORCE_UNLOCK)\w*"),
    "AWS_S3": re.compile(r"QUERY_EXPORT_TO_S3|TABLE_IMPORT_FROM_S3"),
    "AWS_LAMBDA": re.compile(r"INVOKE"),
    # Snowflake writes `SYSTEM$SEND_EMAIL(...)`, which reads as `SYSTEM`, `$` and the rest.
    "SYSTEM": re.compile(
        r"(CANCEL|ABORT|SEND|SET|ENABLE|DISABLE|CREATE|DROP|START|STOP|RESUME|SUSPEND|GRANT|REVOKE|ADD|REMOVE|COMMIT|PIPE_FORCE"
        r"|USER_TASK_CANCEL|TASK_DEPENDENTS|CONVERT|MIGRATE|REGISTER|UNREGISTER|TRIGGER|INITIATE|PROVISION|DEPROVISION|UNLINK"
        r"|LINK|AUTHORIZE)\w*"),
}
_ACTING_ALONE = frozenset({"PG_NOTIFY", "HTTP_POST", "HTTP_PUT", "HTTP_PATCH", "HTTP_DELETE"})
#: The names of a database's own functions that say they act, by their first word: `purge_old_rows()`.
_SAYS_IT_ACTS = re.compile(
    r"(ALTER|ARCHIVE|CANCEL|DELETE|DISABLE|DROP|ENABLE|ENQUEUE|GRANT|INSERT|NOTIFY|PUBLISH|PURGE|REFRESH|REVOKE|SCHEDULE|SEND|TRUNCATE"
    r"|UPDATE|UPSERT)_\w+")
#: The same where the statement does nothing but call it. `add_tax(price)` over a table's rows works something out.
_ACTS_WHEN_CALLED_ALONE = re.compile(
    r"(ADD(?!_\w*(DAY|WEEK|MONTH|QUARTER|YEAR|HOUR|MINUTE|SECOND)S)|APPLY|APPROVE|ASSIGN|ATTACH|CLEAN|CLEANUP|CLEAR|CLOSE|COMPRESS|COPY"
    r"|CREATE|DETACH|EXPIRE|IMPORT|LOAD(?!_FILE)|MERGE|MIGRATE|MOVE|PROCESS|REBUILD|REGISTER|REMOVE|RENAME|RESET|RESTORE|RUN"
    r"|SET(?!_(BIT|BYTE|MASKLEN|LIMIT))|START|STOP|SYNC|TRIGGER)_\w+")
#: The shapes of the statements that change a server and that `write_check` has no rule for. A text whose
#: runner the check can't place, such as a table's `query("put > 5")`, is a statement only in one of these.
_CHANGES = re.compile(
    r"UNLOAD\s*\(|EXPORT\s+(DATA|DATABASE|TABLE|MODEL)\b|COPY\s+INTO\s+['@]|PUT\s+'?file:|(REMOVE|RM)\s+@"
    r"|KILL\s+(\d|'|QUERY\b|CONNECTION\b|HARD\b|SOFT\b|\ue000)|NOTIFY\s+[\w\"]+\s*(,|\Z)"
    r"|OPTIMIZE\s+(TABLE\s|[\w`\"]+\.[\w.`\"]+|\S+\s+(WHERE|ZORDER|FINAL|REWRITE)\b)"
    r"|VACUUM(\s+(FULL|FREEZE|ANALYZE|VERBOSE|TABLE)\b|\s+[\w`\"]+(\.[\w.`\"]+)?\s*(\Z|RETAIN\b)|\s*\(|\s*\Z)"
    r"|UNDROP\s+(TABLE|SCHEMA|DATABASE|VIEW)\b|REINDEX\s+(TABLE|INDEX|SCHEMA|DATABASE|SYSTEM)\b|LOCK\s+TABLES?\s"
    r"|IMPORT\s+(DATA|DATABASE|TABLE|FOREIGN\s+SCHEMA)\b|(BACKUP|RESTORE)\s+(DATABASE|LOG|TABLE)\b"
    r"|FLUSH\s+(PRIVILEGES|TABLES?|LOGS|HOSTS|STATUS)\b|PURGE\s+(BINARY|TABLE|INDEX|RECYCLEBIN)\b|MSCK\s+REPAIR\b"
    r"|(DETACH|ATTACH)\s+(TABLE|PARTITION|VIEW)\b|DETACH\s+DATABASE\b|(START|RESET)\s+(REPLICA|SLAVE|MASTER|GROUP_REPLICATION|PERSIST|BINARY\s+LOGS|QUERY\s+CACHE)\b"
    r"|INSTALL\s+(PLUGIN|COMPONENT|SONAME)\b|PREPARE\s+TRANSACTION\b|SYSTEM\s+(RELOAD|START|STOP|FLUSH|DROP|SYNC|RESTART)\b|SECURITY\s+LABEL\b"
    r"|REASSIGN\s+OWNED\b|SET\s+(GLOBAL|PERSIST|PERSIST_ONLY|PASSWORD|DEFAULT\s+ROLE)\b|SHUTDOWN\s*\Z|CHECKPOINT\s*\Z"
    r"|EXECUTE\s+(TASK|IMMEDIATE)\b|CALL\s+[\w.$]+\s*\("
    r"|(CREATE|ALTER|DROP)\s+(OR\s+REPLACE\s+)?(TASK|EVENT|ALERT|SHARE|SYSTEM|DEFAULT\s+PRIVILEGES|ACCOUNT|LOGIN|SECRET|SERVER"
    r"|MODEL|SNAPSHOT|CATALOG|KEYSPACE|POLICY|RULE|DOMAIN|AGGREGATE|FILE\s+FORMAT|(\w+\s+)?INTEGRATION|(\w+\s+){1,2}POLICY|TAG"
    r"|CONNECTION|APPLICATION|SERVICE|NOTEBOOK|RESOURCE\s+\w+|COMPUTE\s+POOL|SEARCH\s+INDEX|EVENT\s+TABLE)\s",
    re.I,
)


def _acts_by_function(tokens: Sequence[wc._Token]) -> bool:
    """Whether a statement calls a function that acts, at its top level or in any parenthesized part."""
    words: list[str] = []
    for token in tokens:
        if token.kind == "word":
            words.append(token.text)
        elif token.kind == "group":
            words += ["(", *token.words]
    if any(name.fullmatch(token.text) for name in _names_that_act(tokens) for token, after in itertools.pairwise(tokens)
           if token.kind == "word" and after.kind == "group" and after.glued):
        return True
    return any(word in _ACTING_ALONE or i > 0 and words[i - 1] in _ACTING_FUNCTIONS
               and _ACTING_FUNCTIONS[words[i - 1]].fullmatch(word) is not None for i, word in enumerate(words))


def _names_that_act(tokens: Sequence[wc._Token]) -> tuple[re.Pattern[str], ...]:
    """The names a function of the statement acts by: more of them say so where it reads no table, as in
    `SELECT add_job('x')` and `SELECT * FROM add_job('x')`."""
    at = next((i for i in range(len(tokens)) if wc._word(tokens, i) == "FROM"), None)
    end = wc._name_end(tokens, at + 1) if at is not None else None
    alone = at is None or end is not None and end < len(tokens) and tokens[end].kind == "group" and tokens[end].glued
    return (_SAYS_IT_ACTS, _ACTS_WHEN_CALLED_ALONE) if alone else (_SAYS_IT_ACTS,)


def _with_reads(tokens: Sequence[wc._Token]) -> bool:
    if any(t.kind == "group" and t.text in wc._DML for t in tokens):
        return False  # `WITH gone AS (DELETE FROM t RETURNING *) SELECT ...`
    main = next((i for i, t in enumerate(tokens) if t.kind == "word" and t.text in _MAIN), None)
    return main is not None and _reads(tokens[main:])


def _explain_reads(tokens: Sequence[wc._Token]) -> bool:
    """`EXPLAIN` runs what it explains only with `ANALYZE`."""
    explained = wc._EXPLAINED | {"CALL", "EXECUTE", "DECLARE", "VALUES", "TABLE"}
    at = next((i for i in range(1, len(tokens)) if wc._word(tokens, i) in explained), None)
    options = {w for t in tokens[1:at] for w in (t.words if t.kind == "group" else (t.text,))}
    return at is None or not options & {"ANALYZE", "ANALYSE"} or _reads(tokens[at:])


def _call_reads(tokens: Sequence[wc._Token]) -> bool:
    """A procedure can change anything. One that runs SQL it is handed is judged by that SQL."""
    at = 4 if wc._punct(tokens, 1, "@") and wc._punct(tokens, 3, "=") else 1
    end = at if at < len(tokens) and tokens[at].kind == "group" else wc._name_end(tokens, at)
    if end is None:
        return False
    name = tokens[end - 1].text.upper() if end > at else ""
    if _READING_PROCEDURES.fullmatch(name):
        return True
    if name and name not in wc._SQL_RUNNERS:
        return False
    given = [t.text for t in tokens[end:] if t.kind == "text"] + [s for t in tokens[end:] for s in t.texts]
    return bool(given) and all(only_reads(wc._unquoted(text)) for text in given)


def _is_temporary(tokens: Sequence[wc._Token]) -> bool:
    """Whether `CREATE` or `DROP` names an object that ends with the session: `TEMP TABLE t`, or T-SQL's `#t`."""
    i = 1
    while wc._word(tokens, i) in wc._CREATE_MODIFIERS | {"MULTISET", "SET"}:
        i += 1
    if wc._word(tokens, i) in wc._TEMP:
        return True
    i += 1
    while wc._word(tokens, i) in ("IF", "NOT", "EXISTS"):
        i += 1
    return wc._punct(tokens, i, "#")


def _reads(tokens: Sequence[wc._Token]) -> bool:
    """Whether a statement is known to change nothing past its own session."""
    tokens = wc._unescaped(tokens)
    if not tokens:
        return True
    if _acts_by_function(tokens):
        return False
    lead = wc._word(tokens, 0)
    if tokens[0].kind == "group":
        return tokens[0].text in _READS | {"WITH"}  # `(SELECT ...) UNION (SELECT ...)`
    if lead in _READS:
        changes = lead == "FROM" and any(wc._word(tokens, i) == "INSERT" for i in range(len(tokens)))
        return not changes and not wc._writes(tokens, prose=False)
    if lead in _SESSION:
        return wc._word(tokens, 1) not in _CHANGES_BY_NEXT.get(lead, ())
    if lead == "WITH":
        return _with_reads(tokens)
    if lead == "EXPLAIN":
        return _explain_reads(tokens)
    if lead in ("CALL", "EXEC", "EXECUTE"):
        return _call_reads(tokens)
    if lead == "SET":
        return not any(wc._word(tokens, i) in ("GLOBAL", "PERSIST", "PERSIST_ONLY", "PASSWORD") for i in range(1, 4)) and not (
            wc._word(tokens, 1) == "DEFAULT" and wc._word(tokens, 2) == "ROLE")
    if lead == "BEGIN":
        return not wc._writes(tokens, prose=False) and (len(tokens) == 1 or wc._word(tokens, 1) not in _VERBS or _reads(tokens[1:]))
    if lead in _CONTROLS:
        return not any(wc._word(tokens, i) in _VERBS and not _reads(tokens[i:]) for i in range(1, len(tokens)))
    if lead in ("CREATE", "DROP"):
        return _is_temporary(tokens)
    if lead == "ALTER":
        return wc._word(tokens, 1) == "SESSION"
    if lead == "COPY":
        return any(wc._word(tokens, i) == "TO" and wc._word(tokens, i + 1) == "STDOUT" for i in range(1, len(tokens)))
    if lead == "DETACH":
        return wc._word(tokens, 1) not in ("TABLE", "PARTITION", "VIEW")
    if lead == "LOAD":
        return wc._word(tokens, 1) not in ("DATA", "XML", "TABLE")  # DuckDB's and Postgres's `LOAD httpfs`.
    return lead == "REFRESH" and wc._word(tokens, 1) == "TABLE"  # Spark reads the table's files again.


#: The words a statement that changes something starts with, where one may follow another with no `;` between them.
_VERBS = frozenset(wc._RULES) - {"SELECT", "WITH", "BEGIN", "COMMENT", "REPLACE"}


def _runs_a_write(tokens: Sequence[wc._Token]) -> bool:
    """Whether a statement that changes something follows the first with no `;` between them, as T-SQL has it: at a
    line's start, or on the first's own line."""
    runs_on = wc._word(tokens, 0) in _RUNS_ON
    return any(
        after.kind == "word" and (after.line_start and after.text in wc._RULES or runs_on and after.text in _VERBS
                                  and (before.kind != "punct" or before.text.isdigit()) and before.text not in _BEFORE_A_NAME)
        and wc._writes(tokens[i:], prose=False) and not _reads(tokens[i:]) for i, (before, after) in enumerate(itertools.pairwise(tokens), 1))


def _statement_reads(statement: wc._Statement) -> bool:
    """Whether every statement of a `;`-separated part reads."""
    # What `EXPLAIN` explains may start its own line.
    return _reads(statement.tokens) and (wc._word(statement.tokens, 0) == "EXPLAIN" or not _runs_a_write(statement.tokens))


def _split(text: str) -> list[wc._Statement]:
    """The statements of a text, by the reading of a `#` line, as code or as a comment, that has more that change something."""
    plain = list(wc._statements(text))
    if not wc._HASH_LINE.search(text):
        return plain
    hashed = list(wc._statements(text, hash_comments=True))
    return max(plain, hashed, key=lambda found: sum(not _statement_reads(s) for s in found))


#: How many `/*` a text may hold that nothing closes. The tokenizer looks for the end of each, which takes
#: too long for more, and no statement that only reads has them.
_MOST_OPEN_COMMENTS = 100


def only_reads(text: str) -> bool:
    """Whether every statement of a text sent to a server is known to change nothing past its session."""
    return text.count("/*", max(text.rfind("*/"), 0)) <= _MOST_OPEN_COMMENTS and all(_statement_reads(s) for s in _split(text))


def changing_statements(text: str, *, prose: bool) -> tuple[str, ...]:
    """Each statement of `text` that may change a server, for a text that may be no SQL at all: one
    `write_statements` holds, or one of the shapes in `_CHANGES`. `prose` is as `write_statements` takes it."""

    def changes(statement: wc._Statement) -> bool:
        said = text[statement.start:statement.end]
        head = statement.tokens[0]
        shaped = _CHANGES.match(said) is not None and not (
            prose and (not head.raw.isupper() or wc._ends_a_sentence(statement.tokens)))
        acts = head.text in ("SELECT", "WITH") and _acts_by_function(statement.tokens) or not prose and (
            head.text in _CONTROLS or _runs_a_write(statement.tokens))
        return shaped or acts or wc._statement_writes(statement, prose=prose)

    return tuple(text[s.start:s.end] for s in _split(text) if not _statement_reads(s) and changes(s))
