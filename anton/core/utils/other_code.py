"""What a script in a language the check doesn't parse says it does: Node
above all, and Ruby, PHP and Perl.

It reads words, not code. So it says a script sends when its text has a
request that writes, a client that signs in and is told to write, or a program
it starts that sends. A send that is commented out counts too. What makes a
script quiet, such as an address on this computer, has to be written out where
the request uses it.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterator, Sequence

from anton.core.utils.sender_programs import names_this_computer

NameSays = Callable[[str], str]

#: A string, or one that never closes, up to the end of its line or of the file. Taken whole, so no part is read twice.
_STRING = r"(?:'(?:\\.|[^'\\\n])*+(?:'|\\?$|(?=\n))|\"(?:\\.|[^\"\\\n])*+(?:\"|\\?$|(?=\n))|`(?:\\.|[^`\\])*+(?:`|\\?$))"
_COMMENT = re.compile(rf"({_STRING})|//[^\n]*|/\*.*?\*/", re.S)
_LOGS = re.compile(rf"\bconsole\.\w+\(\s*(?:{_STRING}|[^()\n])*\)")

# ── Requests ──────────────────────────────────────────────────────────────

_CLIENTS = r"axios|got|ky|superagent|needle|wretch|ofetch|undici|unirest|request|fetcher|\$fetch|\$http"
#: A verb a request is given: `method: "POST"`, `method: id ? "PUT" : "POST"`, `opts.method = "POST"`, `call("POST", path)`.
_VERB = re.compile(r"(['\"`])(POST|PUT|PATCH|DELETE)\1|\bmethod\s*:\s*(['\"`])(post|put|patch|delete)\3", re.I)
#: A server's own test of the request it got, which sends nothing.
_TESTS_A_VERB = re.compile(r"(?:\bmethod\s*[!=]==?\s*['\"`]\w+['\"`]|['\"`]\w+['\"`]\s*[!=]==?\s*[\w$.]*\bmethod\b|\bcase\s+['\"`]\w+['\"`]\s*:)")
_MAKES_REQUESTS = re.compile(rf"\bfetch\s*\(|\brequest\s*\(|\b(?:{_CLIENTS})\b|\bXMLHttpRequest\b")
_INSTANCE = re.compile(r"\b([\w$]+)\s*(?::[^=\n]{1,200})?=\s*(?:axios\.create|got\.extend|ky\.(?:create|extend)|ofetch\.create|wretch)\s*\(")
_SAYS_IT_SENDS = re.compile(
    r"\bhttps?\.request\(|ENV\[.DS_|sendMail\("
    r"|\btell application \"(?:Mail|Messages|Microsoft Outlook|Slack)\"[\s\S]*\bsend\b"
    # Ruby, PHP and Perl.
    r"|\bNet::HTTP(?:::|\.)(?:Post|Put|Patch|Delete)|\b(?:HTTParty|Faraday|RestClient|Excon|Typhoeus|HTTP)\.(?:post|put|patch|delete)\b"
    r"|\bCURLOPT_(?:POST|POSTFIELDS|CUSTOMREQUEST|UPLOAD)\b|['\"]method['\"]\s*=>\s*['\"](?:POST|PUT|PATCH|DELETE)"
    r"|\bHTTP::Request(?:->new\(\s*['\"]?|::Common\b.*)(?:POST|PUT|PATCH|DELETE)", re.I)
_SAYS_IT_SENDS_IN_PERL = re.compile(r"->(?:post|put|patch|delete)\w*\(", re.I)
_PERL_CLIENT = re.compile(r"LWP::|HTTP::Tiny|Mojo::UserAgent|GuzzleHttp|\bHttp::", re.I)

_ASKED = re.compile(r"(?<![\w$.])([\w$]+)(?:\.(\w+))?\s*\(")
_ADDRESS = re.compile(r"\bhttps?://[^\s'\"`]+")
_INTROSPECTION = re.compile(r"getIntrospectionQuery|__schema\b|__type\b")
_QUERY = re.compile(r"[`'\"]\s*(query\b|\{)")

# ── Clients that sign in ──────────────────────────────────────────────────

#: What shows that a script signs in somewhere: a setting that holds a key or a server's address, or Prisma's client.
_KEY = r"(?:KEY|TOKEN|SECRET|PASSWORD|_URL|_URI|DSN)"
_ENV = r"(?:(?:process|Bun|import\.meta)\.env(?:\.|\[['\"])|\bDeno\.env\.get\(\s*['\"])"
_SIGNS_IN = re.compile(
    rf"{_ENV}(?:\w*{_KEY}|DS_)|\{{[^{{}}=]*{_KEY}[^{{}}=]*\}}\s*=\s*(?:process|Bun)\.env\b|\bnew PrismaClient\(")
#: The settings handed on whole, to code that picks a key out of them: `schema.parse(process.env)`.
_WHOLE_ENV = re.compile(r"\b(?:parse|safeParse|cleanEnv|envsafe|from|(?:load|read|get|make|create)\w*)\(\s*process\.env\s*[,)]|\bruntimeEnv\w*\s*:\s*process\.env\b")
_NAMES_A_KEY = re.compile(r"\b[A-Z][A-Z0-9_]*_(?:KEY|TOKEN|SECRET|PASSWORD|URL|URI|DSN)\b")
_PRISMA_CLIENT = re.compile(r"\b([\w$]+)\s*(?::[^=\n]{1,200})?=[^;\n]*\bnew PrismaClient\(")
_PRISMA_ADAPTER = re.compile(r"['\"]@prisma/(?:adapter-(?!better-sqlite3)[\w-]+|extension-accelerate)['\"]")
#: Packages that find their own login, and those that reach a database by the settings of its own program.
_OWN_LOGIN = re.compile(r"['\"](?:npm:)?(?:@aws-sdk/|@google-cloud/|firebase-admin|googleapis|@vercel/(?:postgres|kv|blob|edge-config))")
_DATABASE = re.compile(r"['\"](?:npm:)?(?:pg|pg-promise|postgres|mysql2?(?:/promise)?|mongodb|mongoose|ioredis|redis|mssql|@neondatabase/serverless)['\"]")
_FILE_DATABASE = re.compile(r"['\"](?:better-sqlite3|node:sqlite|bun:sqlite|sqlite3?|sql\.js|@duckdb/[\w-]+|duckdb)['\"]")
_HERE = re.compile(r"\blocalhost\b|\b127\.0\.0\.1\b")
#: Where a script waits for a client: `await supabase.from("users").insert(row)`.
_WAITED = re.compile(r"\bawait\s+([\w$]+)(?=\s*[!?.(])")
#: A method a script calls and handles later: `client.push(x).then(`.
_LATER_CALL = re.compile(r"(?<![\w$.])([\w$]+(?:\.[\w$]+)+)\([^;\n]*\)\s*\.then\(")
#: A request whose verb is in its address, as GitHub's client takes it, and a GraphQL change with what sends one.
_VERB_IN_ADDRESS = re.compile(r"\brequest\s*\(\s*['\"`](?:POST|PUT|PATCH|DELETE)\s+/")
_MUTATION = re.compile(r"['\"`]\s*mutation\b(?:\s+[\w$]+)?\s*[({]")
_ASKS_GRAPHQL = re.compile(r"\bGraphQLClient\b|['\"]graphql-request['\"]|\.(?:mutate|graphql)\s*\(")
#: A client made with a key or an address: `const slack = new WebClient(process.env.SLACK_TOKEN)`.
_MADE = re.compile(r"\b(?:const|let|var)\s+([\w$]+)\s*(?::[^=\n]{1,200})?=\s*(?:await\s+)?(?:new\s+)?([\w$]+)(?:\.[\w$]+)*\s*\(")
_GIVEN_A_KEY = re.compile(r"\b(?:(?:process|Bun)\.env\.|Deno\.env\.)|\b\w*(?:token|key|secret|auth|password|dsn)\w*\b", re.I)
#: Where a client connects, as its first argument or by a name that says so, `baseURL: "http://localhost:3000"`. Not where a sign-in returns to.
_CONNECTS_TO = re.compile(
    rf"(?:^\s*|(?<![\w$])(?!\w*(?:redirect|callback))\w*(?:url|uri|host|endpoint|server|address)\w*['\"]?\s*:\s*)(?:({_STRING})|([\w$]+))\s*(?=[,}}\n]|$)", re.I)
#: Linear's client reads by plain nouns: `await linear.issues()`, `await linear.team("ENG")`.
_NOUN_CLIENT = re.compile(r"\b([\w$]+)\s*(?::[^=\n]{1,200})?=\s*new\s+LinearClient\s*\(")
#: What a call's answer is kept in, right before it.
_KEPT = re.compile(r"[\w$\]}]\s*=\s*$")
_SAVES = re.compile(r"(?!saveAs$)(?:save|finalize|void)[A-Z]\w*")
_FILLS_A_COLLECTION = re.compile(r"\$(?:out|merge)['\"]?\s*:")
#: A model provider's client, whose calls write nothing but through the parts that keep files and jobs.
_MODEL_CLIENT = re.compile(
    r"\b([\w$]+)\s*(?::[^=\n]{1,200})?=\s*new\s+(?:(?:Azure)?OpenAI|Anthropic\w*|GoogleGenAI|GoogleGenerativeAI|Groq|Mistral|Together|CohereClient\w*)\s*\(")
_MODEL_STORES = re.compile(r"(?:\s*\.\s*beta)?\s*\.\s*(?:files|uploads|batches|fineTuning|vectorStores|containers)\b|\s*\.\s*messages\s*\.\s*batches\b")
_REDIS = re.compile(r"['\"](?:ioredis|redis|@redis/client|@upstash/redis)['\"]")
#: Methods a package's own objects read by, or close their connection by, whose names say nothing elsewhere.
_PACKAGE_READS = (
    (_REDIS, re.compile(
        r"h(?:get|len|keys|vals|exists|scan|strlen|mget)\w*|[lz](?:range|len|index|pos|score|rank|card|count)\w*|zrev\w+|p?ttl|dbsize|strlen"
        r"|s(?:members|card|m?ismember|rand\w+|inter|union|diff)|x(?:range|revrange|read|len|info)|type|getbit|bitcount|exists|keys", re.I)),
    (re.compile(r"['\"](?:knex|typeorm)['\"]"), re.compile(r"destroy")),
)
#: Methods a package's own objects write by, whose names say nothing elsewhere.
_PACKAGE_WRITES = (
    (_REDIS, re.compile(
        r"del|flush(?:all|db)|(?:set|p?set)(?:ex|nx|range|bit)|m(?:sub)?set(?:nx)?|h(?:m?set|del|incrby)\w*|(?:in|de)cr(?:by)?|p?expire(?:at)?"
        r"|persist|[lr](?:push|pop|rem|trim|set|insert)x?|s(?:add|rem|pop|move)|z(?:add|rem|incrby|popm\w+)\w*|x(?:add|del|trim|ack)|getdel"
        r"|rename(?:nx)?", re.I)),
    (re.compile(r"['\"](?:mongoose|typeorm)['\"]"), re.compile(r"save")),
    (re.compile(r"['\"](?:sequelize|airtable)['\"]"), re.compile(r"save|destroy")),
    (re.compile(r"['\"]knex['\"]"), re.compile(r"del|truncate|increment|decrement")),
)
#: A function of the database's that a client calls by name: `db.rpc("close_month")`.
_DATABASE_FUNCTION = re.compile(r"\brpc\s*\(\s*['\"`]([\w$.-]+)['\"`]")
_AWS_COMMAND = re.compile(r"\bnew\s+([A-Z]\w+)Command\s*\(")
_BUILT_IN = re.compile(
    r"\bimport\s+(?:\*\s+as\s+)?(\w+)\s+from\s+['\"](?:node:|fs|path|os|util|crypto|readline)"
    r"|\b(?:const|let|var)\s+(\w+)\s*=\s*require\(['\"](?:node:|fs|path|os|util|crypto|readline)")
#: The names of a script's own, whose methods stay in it, and the packages that make a server or a program of it.
_LOCAL = frozenset({"console", "JSON", "Object", "Array", "Math", "Promise", "process", "Buffer", "Bun", "Deno"})
_SERVES = frozenset({"express", "fastify", "Fastify", "Hono", "Koa", "Router", "Elysia", "Command", "createServer", "Map", "Set"})
_QUIET_METHODS = frozenset({
    "json", "text", "close", "end", "all", "then", "listen", "parse", "parseAsync", "mkdir", "readFile", "writeFile", "appendFile",
    "newPage", "goto", "launch", "screenshot", "waitForSelector", "connect", "disconnect", "$connect", "$disconnect",
})
_STRINGS = re.compile(_STRING, re.S)

# ── Servers ───────────────────────────────────────────────────────────────

_SERVER = re.compile(
    r"\b([\w$]+)\s*(?::[^=\n]{1,200})?=\s*(?:await\s+)?(?:new\s+)?(?:express(?:\.Router)?|[fF]astify|Hono|OpenAPIHono|Koa|Router|Elysia)\s*[<(]")
#: A function that is given a request, which runs only when one comes.
_GIVEN_A_REQUEST = re.compile(r"\(\s*_?req(?:uest)?\b[^(){}]{0,300}\)\s*(?::[^{}=;]{0,200})?(?:=>\s*)?\{")
#: What asks a server for one of its addresses with no server running.
_ASKS_IN_PLACE = re.compile(r"['\"](?:supertest|light-my-request)['\"]|\.inject\(|\b\w*[aA]pp\.request\(")

# ── What it starts and loads ──────────────────────────────────────────────

_LAUNCHERS = r"run|exec|execSync|execFile|execFileSync|spawn|spawnSync|execa|execaSync|execaCommand|execaCommandSync"
_PROMISIFIED = re.compile(rf"\b([\w$]+)\s*=\s*(?:[\w$]+\.)?promisify\(\s*(?:[\w$]+\.)?(?:{_LAUNCHERS})\s*\)")
_TAGGED = re.compile(r"(?<![\w$])\$(?:\([^()]*\)|\.\w+)?`((?:\\.|[^`\\])*)`", re.S)
#: A command Ruby, PHP or Perl runs: `system("curl ...")`, `sh 'python x.py'`.
_RUNS_TEXT = re.compile(r"(?<![\w$.>-])(?:system|sh|shell_exec|passthru)\s*\(?\s*(['\"])((?:\\.|(?!\1).){0,4000})\1")
_IMPORT = re.compile(r"(?:\bfrom|\bimport|\b(?:require|import)\s*\()\s*(['\"`])([^'\"`\n]+)\1")
_IMPORT_JOINED = re.compile(r"\b(?:require|import)\s*\(\s*(?:[\w$.]+\.)?(?:join|resolve)\(\s*(?:__dirname|import\.meta\.\w+)\s*,([^()]*)")
_THREAD = re.compile(r"\b(?:fork|new\s+Worker)\s*\(\s*(?:new\s+URL\s*\(\s*)?(['\"`])([^'\"`\n]+)\1")
_SHELL_HOLE = "x"
_CALLED = re.compile(r"(?<![\w$.])([\w$]+)((?:\??\.[\w$]+)+)\s*\(")
_SET_TO = re.compile(r"(?<![\w$.])([\w$]+)\s*(?::\s*\w+\s*)?=(?![=>])\s*([^\n;]*)")
#: How much of a call's arguments is read, and of one that never closes.
_ARGUMENT_CHARS = 4000
#: The next part of a chain of calls: a method's name, or the parenthesis that calls it. An item and a type between are passed over.
_LINK = re.compile(r"\s*(?:!?\s*\??\.\s*([\w$]+)|(?:<[^<>()]{0,200}>)?(?:\?\.)?(\()|\[[^\[\]\n]{0,200}\])")
_CHAIN = 40
_UNCLOSED_CHARS = 400


def commands(text: str) -> Iterator[str]:
    """The commands a script starts, as a shell would read them, with `x` for a part it makes as it runs."""
    names = "|".join([_LAUNCHERS, *map(re.escape, _PROMISIFIED.findall(text))])
    read = _Text(text)
    for found in re.finditer(rf"(?<![\w$])(?:Bun\.)?(?:{names})\s*\(", text):
        given = read.arguments(found.end())
        first = re.match(r"\s*(?:([\w$]+)\s*(?=[,)]|$)|process\.execPath\b)", given)
        words = [re.sub(r"\$\{[^}]*\}", _SHELL_HOLE, s[1:-1]) for s in re.findall(_STRING, given)]
        if first is not None and first.group(1) is None:
            words.insert(0, "node")
        elif first is not None and (held := read.constant(first.group(1))) is not None:
            words.insert(0, held)
        if words:
            yield " ".join(words)
    for found in _TAGGED.finditer(text):
        yield re.sub(r"\$\{[^}]*\}", _SHELL_HOLE, found.group(1))
    for found in _RUNS_TEXT.finditer(text):
        yield found.group(2)


def loads(text: str) -> Iterator[str]:
    """The files a script loads, by the names it gives them. A part it makes as it runs is `*`."""
    for found in (*_IMPORT.finditer(text), *_THREAD.finditer(text)):
        yield re.sub(r"\$\{[^}]*\}", "*", found.group(2))
    for found in _IMPORT_JOINED.finditer(text):
        parts = [p.strip() for p in found.group(1).split(",") if p.strip()]
        yield "./" + "/".join(p[1:-1] if p[:1] in "'\"`" else "*" for p in parts)


class _Text:
    """A script's text, with where each parenthesis closes and what each variable is set to, found in one pass."""

    def __init__(self, text: str) -> None:
        self.text = text

    @functools.cached_property
    def closes(self) -> dict[int, int]:
        """Where each parenthesis and brace closes, by the place just past where it opens."""
        out: dict[int, int] = {}
        opened: dict[str, list[int]] = {"(": [], "{": []}
        for found in re.finditer(rf"{_STRING}|[(){{}}]", self.text, re.S):
            mark = found.group()
            if mark in opened:
                opened[mark].append(found.end())
            elif mark in (")", "}") and (held := opened["(" if mark == ")" else "{"]):
                out[held.pop()] = found.start()
        return out

    def chain(self, at: int) -> Iterator[str]:
        """The methods a chain of calls names from a place on: `from` and `insert` in `db.from("x").insert(y)`."""
        name = ""
        for _ in range(_CHAIN):
            found = _LINK.match(self.text, at)
            if found is None:
                return
            at = found.end()
            if found.group(1):
                name = found.group(1)
            elif found.group(2):
                if name:
                    yield name
                name = ""
                if at not in self.closes:
                    return
                at = self.closes[at] + 1

    def arguments(self, at: int) -> str:
        """A call's arguments, from just past its parenthesis to the one that closes it."""
        return self.text[at:min(self.closes.get(at, at + _UNCLOSED_CHARS), at + _ARGUMENT_CHARS)]

    @functools.cached_property
    def _set_to(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for found in _SET_TO.finditer(self.text):
            out.setdefault(found.group(1), []).append(found.group(2))
        return out

    def constant(self, name: str) -> str | None:
        """The text a variable holds, when the script sets it once and writes it out."""
        set_to = self._set_to.get(name, [])
        if len(set_to) != 1:
            return None
        whole = re.fullmatch(rf"({_STRING})(?:\s+as\s+const)?\s*,?\s*", set_to[0]) or re.match(rf"new URL\(\s*({_STRING})\s*\)", set_to[0])
        held = whole.group(1) if whole is not None else ""
        return held[1:-1] if len(held) > 1 and held[-1] == held[0] else None


# ── Whether it sends ──────────────────────────────────────────────────────

def sends(
    texts: Sequence[str], *, name_says: NameSays, writes_sql: Callable[[str], bool], credential: bool, prisma_here: bool = False,
) -> bool:
    """Whether a script, with the project files it loads, says it sends.
    `name_says` gives what a method's name says it does. With `credential`,
    its command hands it a saved connection's. `prisma_here` says Prisma's
    database is a file of the project's."""
    if prisma_here and not any(_PRISMA_ADAPTER.search(text) for text in texts):
        names = "|".join({re.escape(name) for text in texts for name in _PRISMA_CLIENT.findall(text)} or {"prisma"})
        texts = [re.sub(rf"\bnew PrismaClient\(|\bawait\s+(?:{names})(?=\.)", "here(", text) for text in texts]
    if not any(_ASKS_IN_PLACE.search(text) for text in texts):
        texts = [_without_handlers(text) for text in texts]
    signed_in = credential or any(_signs_in(text) for text in texts)
    clients = [client for text in texts for client in _clients_made(text)]
    made = {name for name, here in clients if not here}
    local = {name for name, here in clients if here} - made
    mutates = any(_MUTATION.search(text) for text in texts)
    return any(_one_sends(text, made=made, local=local, signed_in=signed_in, name_says=name_says, writes_sql=writes_sql,
                          saved=credential or "DS_" in text, mutates=mutates) for text in texts)


def _signs_in(text: str) -> bool:
    return bool(_SIGNS_IN.search(text) or _OWN_LOGIN.search(text) or _DATABASE.search(text) and not _HERE.search(text)
                or _WHOLE_ENV.search(text) and _NAMES_A_KEY.search(text))


def _clients_made(text: str) -> Iterator[tuple[str, bool]]:
    """The clients a script makes with a key, and whether each connects to this computer."""
    read = _Text(text)
    for found in _MADE.finditer(text):
        given = read.arguments(found.end())
        if _GIVEN_A_KEY.search(given) and found.group(2) not in _SERVES and not re.fullmatch(_LAUNCHERS, found.group(2)):
            places = [m.group(1)[1:-1] if m.group(1) else read.constant(m.group(2)) or "" for m in _CONNECTS_TO.finditer(given)]
            yield found.group(1), bool(places) and all(map(names_this_computer, places))


def _without_handlers(text: str) -> str:
    """A script's text less the functions its web server runs when a request comes."""
    read, cut = _Text(text), list[tuple[int, int]]()
    if servers := "|".join(re.escape(name) for name in set(_SERVER.findall(text))):
        for found in re.finditer(rf"(?<![\w$.])(?:{servers})\s*\.\s*(?:get|post|put|patch|delete|all|options|head)\s*(?:<[^<>()]*>)?\(\s*(?=['\"`]/)", text):
            cut.append((found.end(), read.closes.get(re.compile(r"\(").search(text, found.start()).end(), found.end())))  # type: ignore[union-attr]
    cut += [(m.end(), read.closes.get(m.end(), m.end())) for m in _GIVEN_A_REQUEST.finditer(text)]
    out, at = [], 0
    for start, end in sorted(cut):
        if start >= at:
            out.append(text[at:start])
            at = end
    return "".join([*out, text[at:]])


def _one_sends(
    text: str, *, made: set[str], local: set[str], signed_in: bool, saved: bool, mutates: bool, name_says: NameSays, writes_sql: Callable[[str], bool],
) -> bool:
    here = not saved and _only_asks_this_computer(text)
    if signed_in and _client_writes(text, made=made, local=local, saved=saved, only_made=here, name_says=name_says, writes_sql=writes_sql):
        return True
    if here:
        return False
    if _SAYS_IT_SENDS.search(text) or _PERL_CLIENT.search(text) and _SAYS_IT_SENDS_IN_PERL.search(text):
        return True
    if _VERB_IN_ADDRESS.search(text) or mutates and _ASKS_GRAPHQL.search(text):
        return True
    instances = "|".join([_CLIENTS, *map(re.escape, _INSTANCE.findall(text))])
    verbs = {m.upper() for m in re.findall(rf"(?<![\w$.])(?:{instances})\.(post|put|patch|delete|del)\b", text, re.I)}
    if _MAKES_REQUESTS.search(text) and re.search(r"\bmethod\b", text):
        verbs |= {(m.group(2) or m.group(4)).upper() for m in _VERB.finditer(_TESTS_A_VERB.sub("", text))}
    if verbs != {"POST"} or re.search(r"\bmutation\b", text):
        return bool(verbs)
    addresses = _ADDRESS.findall(text)
    queries = bool(addresses) and all("graphql" in a for a in addresses) and _QUERY.search(text)
    return not (queries or _INTROSPECTION.search(text))


def database_function_reads(name: str, name_says: NameSays) -> bool:
    """Whether a database's own function only reads, by its name: `get_totals`, or `match_documents`, as vector searches are called."""
    return name.startswith("match_") or name_says(name) == "read"


def _client_writes(
    text: str, *, made: set[str], local: set[str], saved: bool, only_made: bool, name_says: NameSays, writes_sql: Callable[[str], bool],
) -> bool:
    """Whether a script that signs in calls a client's method that writes, one
    of its `local` clients aside. One whose name doesn't say counts when it has
    a saved connection's credential. With `only_made`, only the clients it made
    with a key count."""
    built_in = {name for m in _BUILT_IN.finditer(text) for name in m.groups() if name} | _LOCAL | local
    aws = [name_says(name[:1].lower() + name[1:]) for name in _AWS_COMMAND.findall(text)] if "@aws-sdk/" in text else []
    if "write" in aws or saved and "unknown" in aws or "@aws-sdk/lib-storage" in text and re.search(r"\bnew\s+Upload\s*\(", text):
        return True
    read = _Text(text)
    # Each chain of calls, with whether it is only kept: `const index = client.index("docs")` gives a part of the client.
    called = [(m.group(1), list(read.chain(m.end())), False) for m in _WAITED.finditer(text)]
    called += [(m.group(1).partition(".")[0], [m.group(1).rpartition(".")[2]], False) for m in _LATER_CALL.finditer(text)]
    called += [(m.group(1), list(read.chain(m.end(1))), _KEPT.search(text, max(0, m.start() - 200), m.start()) is not None)
               for m in _CALLED.finditer(text) if m.group(1) in made]
    names_reads = {m.group(1) for m in _NOUN_CLIENT.finditer(text)}
    models = {name for m in _MODEL_CLIENT.finditer(text) if not re.search(rf"\b{re.escape(name := m.group(1))}{_MODEL_STORES.pattern}", text)}
    reads = [words for package, words in _PACKAGE_READS if package.search(text)]
    writes = [words for package, words in _PACKAGE_WRITES if package.search(text)]

    def says(method: str) -> str:
        if method == "rpc" and (functions := _DATABASE_FUNCTION.findall(text)):
            return "read" if all(database_function_reads(name, name_says) for name in functions) else "write"
        if method == "aggregate" and _FILLS_A_COLLECTION.search(text) or any(words.fullmatch(method) for words in writes):
            return "write"
        if any(words.fullmatch(method) for words in reads):
            return "read"
        return "write" if _SAVES.fullmatch(method) else name_says(method)

    for root, methods, kept in called:
        if root in built_in or root in models or only_made and root not in made:
            continue
        sorts = "select" in methods  # `db.from("t").select("id").order("id")`: a query's `order` sorts it.
        verdicts = {says(m) for m in methods if not (
            m in _QUIET_METHODS or aws and m == "send" or sorts and m == "order" or m == "exec" and len(methods) > 1)}
        if "write" in verdicts or saved and verdicts == {"unknown"} and not kept and root not in names_reads:
            return True
    if only_made or _FILE_DATABASE.search(text) and not (saved or _DATABASE.search(text)):
        return False
    return any(writes_sql(held) for m in _STRINGS.finditer(text) if " " in (held := m.group()[1:-1].strip()))


def _only_asks_this_computer(text: str) -> bool:
    """Whether each request a script makes goes to an address on this computer
    that it writes out itself. One it falls back on, as in
    `process.env.API || "http://localhost:3000"`, isn't."""
    bare = _LOGS.sub("", _COMMENT.sub(lambda m: m.group(1) or " ", text))
    addresses = _ADDRESS.findall(bare)
    if not addresses or not all(names_this_computer(a) for a in addresses):
        return False
    read = _Text(bare)
    made = {m.group(1): read.arguments(m.end()) for m in _INSTANCE.finditer(bare)}
    clients = {*_CLIENTS.replace("\\", "").split("|"), "fetch", *made}
    asked = [m for m in _ASKED.finditer(bare) if m.group(1) in clients]
    if not asked:
        return re.search(r"(?:\|\||\?\?|[?:])\s*['\"`]https?://", bare) is None or "process." not in bare
    for found in asked:
        if found.group(2) in ("create", "extend"):
            continue
        base = made.get(found.group(1))
        if not _names_this_computer(base if base is not None else read.arguments(found.end()), read, in_settings=base is not None):
            return False
    return True


def _names_this_computer(given: str, read: _Text, *, in_settings: bool) -> bool:
    """Whether a request's address, the first thing it is given or its settings' `url`, is written out and is this computer's."""
    given = given.strip()
    if in_settings or given.startswith("{"):
        found = re.search(rf"\b(?:url|baseURL|prefixUrl)\s*:\s*({_STRING}|[\w$]+)", given)
        given = found.group(1) if found else ""
    if (whole := re.match(_STRING, given)) is not None:
        address = whole.group()[1:-1]
        named = re.match(r"\$\{\s*([\w$]+)\s*\}", address)
        address = read.constant(named.group(1)) if named else address
    else:
        named = re.match(r"(?:new URL\([^,()]*,\s*)?([\w$]+)\s*(?=[,)+]|$)", given)
        address = read.constant(named.group(1)) if named else None
    return address is not None and names_this_computer(address)
