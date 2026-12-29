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
_SIGNS_IN = re.compile(
    r"process\.env(?:\.|\[['\"])\w*(?:KEY|TOKEN|SECRET|PASSWORD|_URL|_URI|DSN)\w*|\bnew PrismaClient\(|process\.env(?:\.|\[['\"])DS_")
#: A method a script calls and waits for: `await resend.emails.send(`, `client.push(x).then(`.
_WAITED_CALL = re.compile(
    r"\bawait\s+([\w$]+(?:\??\.[\w$]+)+)\s*\(|(?<![\w$.])([\w$]+(?:\.[\w$]+)+)\([^;\n]*\)\s*\.then\(")
#: A client made with a key or an address: `const slack = new WebClient(process.env.SLACK_TOKEN)`.
_MADE_SIGNED_IN = re.compile(
    r"\b(?:const|let|var)\s+([\w$]+)\s*(?::[^=\n]{1,200})?=\s*(?:await\s+)?(?:new\s+)?([\w$]+)(?:\.[\w$]+)*\s*\("
    r"(?=[^;]{0,300}?(?:process\.env|\b\w*(?:token|key|secret|auth|password|dsn)\w*\b))", re.I)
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
    def _closes(self) -> dict[int, int]:
        out: dict[int, int] = {}
        opened: list[int] = []
        for found in re.finditer(rf"{_STRING}|[()]", self.text, re.S):
            if found.group() == "(":
                opened.append(found.end())
            elif found.group() == ")" and opened:
                out[opened.pop()] = found.start()
        return out

    def arguments(self, at: int) -> str:
        """A call's arguments, from just past its parenthesis to the one that closes it."""
        return self.text[at:min(self._closes.get(at, at + _UNCLOSED_CHARS), at + _ARGUMENT_CHARS)]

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

def sends(texts: Sequence[str], *, name_says: NameSays, writes_sql: Callable[[str], bool], credential: bool) -> bool:
    """Whether a script, with the project files it loads, says it sends.
    `name_says` gives what a method's name says it does. With `credential`,
    its command hands it a saved connection's."""
    # Amazon's client finds its own key.
    signed_in = credential or any(_SIGNS_IN.search(text) or "@aws-sdk/" in text for text in texts)
    made = {m.group(1) for text in texts for m in _MADE_SIGNED_IN.finditer(text) if m.group(2) not in _SERVES}
    return any(_one_sends(text, made=made, signed_in=signed_in, name_says=name_says, writes_sql=writes_sql,
                          saved=credential or "DS_" in text) for text in texts)


def _one_sends(
    text: str, *, made: set[str], signed_in: bool, saved: bool, name_says: NameSays, writes_sql: Callable[[str], bool],
) -> bool:
    if not saved and _only_asks_this_computer(text):
        return False
    if signed_in and _client_writes(text, made=made, saved=saved, name_says=name_says, writes_sql=writes_sql):
        return True
    if _SAYS_IT_SENDS.search(text) or _PERL_CLIENT.search(text) and _SAYS_IT_SENDS_IN_PERL.search(text):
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


def _client_writes(
    text: str, *, made: set[str], saved: bool, name_says: NameSays, writes_sql: Callable[[str], bool],
) -> bool:
    """Whether a script that signs in calls a client's method that writes. One
    whose name doesn't say counts when it has a saved connection's credential."""
    built_in = {name for m in _BUILT_IN.finditer(text) for name in m.groups() if name} | _LOCAL
    aws = [name_says(name[:1].lower() + name[1:]) for name in _AWS_COMMAND.findall(text)] if "@aws-sdk/" in text else []
    if "write" in aws or saved and "unknown" in aws:
        return True
    called = [found.group(1) or found.group(2) for found in _WAITED_CALL.finditer(text)]
    called += [found.group(1) + found.group(2) for found in _CALLED.finditer(text) if found.group(1) in made]
    for call in called:
        root, _, rest = call.replace("?", "").partition(".")
        last = rest.rpartition(".")[2]
        if root in built_in or last in _QUIET_METHODS or aws and last == "send":
            continue
        verdict = name_says(last)
        if verdict == "write" or saved and verdict == "unknown":
            return True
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
