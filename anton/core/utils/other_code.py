"""What a script in a language the check doesn't parse says it does: Node
above all, Ruby, PHP and Perl, and the source of a compiled program.

It reads words, not code. So it says a script sends when its text has a
request that writes, a client that signs in and is told to write, or a program
it starts that sends. A send that is commented out counts too. What makes a
script quiet, such as an address on this computer, has to be written out where
the request uses it.

Each pattern matches a character in one way only, so a long text takes time in
proportion to its length.
"""

from __future__ import annotations

import functools
import itertools
import posixpath
import re
import shlex
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from anton.core.utils.sender_programs import KNOWN_PROGRAMS, SERVICE_PROGRAMS, names_this_computer

NameSays = Callable[[str], str]

#: A string, or one that never closes, up to the end of its line or of the file. Taken whole, so no part is read twice.
_STRING = r"(?:'(?:\\.|[^'\\\n])*+(?:'|\\?$|(?=\n))|\"(?:\\.|[^\"\\\n])*+(?:\"|\\?$|(?=\n))|`(?:\\.|[^`\\])*+(?:`|\\?$))"
_COMMENT = re.compile(rf"({_STRING})|//[^\n]*|/\*[^*]*+(?:\*(?!/)[^*]*+)*+(?:\*/|\Z)", re.S)
_LOGS = re.compile(rf"\bconsole\.\w+\(\s*+(?:{_STRING}|[^()\n'\"`])*+\)")
#: What stands between a variable's name and its value: `: Client = `.
_IS_SET_TO = r"\s*+(?::[^=\n]{1,200}+)?=\s*+"
_NAME = r"(?<![\w$])([\w$]++)"

# ── Requests ──────────────────────────────────────────────────────────────

_CLIENTS = r"axios|got|ky|superagent|needle|wretch|ofetch|undici|unirest|request|fetcher|\$fetch|\$http"
#: A verb a request is given: `method: "POST"`, `method: id ? "PUT" : "POST"`, `opts.method = "POST"`, `call("POST", path)`.
_VERB = re.compile(r"(['\"`])(POST|PUT|PATCH|DELETE)\1|\bmethod\s*:\s*(['\"`])(post|put|patch|delete)\3", re.I)
#: A server's own test of the request it got, which sends nothing.
_TESTS_A_VERB = re.compile(r"(?:\bmethod\s*[!=]==?\s*['\"`]\w+['\"`]|['\"`]\w+['\"`]\s*[!=]==?\s*[\w$.]*\bmethod\b|\bcase\s+['\"`]\w+['\"`]\s*:)")
_MAKES_REQUESTS = re.compile(rf"\bfetch\s*\(|\brequest\s*\(|\b(?:{_CLIENTS})\b|\bXMLHttpRequest\b")
_MAKES_AN_INSTANCE = (
    r"(?:axios\.create|got\.extend|ky\.(?:create|extend)|ofetch\.create|wretch"
    r"|Faraday\.new|Excon\.new|RestClient::Resource\.new|HTTP\.(?:auth|headers|basic_auth|persistent))\s*\(")
_INSTANCE = re.compile(rf"{_NAME}{_IS_SET_TO}{_MAKES_AN_INSTANCE}")
#: An app a script tells to do something, and the word that has it send.
_TELLS_AN_APP = re.compile(r"\btell application \"(?:Mail|Messages|Microsoft Outlook|Slack)\"", re.I)
_SEND_WORD = re.compile(r"\bsend\b", re.I)
#: Node's own request, which a script gives its verb in many ways. In Ruby, `http.request(req)` says nothing: what makes `req` does.
_NODE_REQUEST = re.compile(r"\bhttps?\.request\(")
_SAYS_IT_SENDS = re.compile(
    r"ENV\[.DS_|sendMail\("
    # Ruby, PHP and Perl.
    r"|\bNet::HTTP(?:::|\.)(?:Post|Put|Patch|Delete|const_get)|\bHTTPGenericRequest\b|\bsend_request\s*\(\s*['\"](?:POST|PUT|PATCH|DELETE)|\b(?:HTTParty|Faraday|RestClient|Excon|Typhoeus|HTTP)\.(?:post|put|patch|delete)\b"
    r"|\bCURLOPT_(?:POST|POSTFIELDS|CUSTOMREQUEST|UPLOAD)\b|['\"]method['\"]\s*=>\s*['\"](?:POST|PUT|PATCH|DELETE)"
    r"|\bHTTP::Request(?:->new\(\s*['\"]?|::Common\b[^\n]{0,200}?)(?:POST|PUT|PATCH|DELETE)"
    r"|\bNet::SMTP\b|\bPony\.mail\b|\bMail\.deliver\b|\.deliver_(?:now|later)\b|(?<![\w$>:.])(?:wp_)?mail\s*\(\s*['\"$]|\bsendmail\s*\(|\|\s*/usr/s?bin/sendmail", re.I)
_SAYS_IT_SENDS_IN_PERL = re.compile(r"->(?:post|put|patch|delete)\w*\(|->request\(\s*['\"](?:POST|PUT|PATCH|DELETE)", re.I)
#: The same words but for `delete`, which many an object of the script's own has, for one whose client another file makes.
_ASKS_IN_PERL = re.compile(r"->(?:post|put|patch)\w*\(|->request\(\s*['\"](?:POST|PUT|PATCH|DELETE)", re.I)
_PERL_CLIENT = re.compile(r"LWP::|HTTP::Tiny|Mojo::UserAgent|GuzzleHttp|\bHttp::", re.I)
_PHP_MAILER = re.compile(r"\b(?:PHPMailer|Swift_Mailer|Symfony\\Component\\Mailer)\b")

_ASKED = re.compile(r"(?<![\w$.])([\w$]+)(?:\.(\w+))?\s*\(")
_ADDRESS = re.compile(r"\bhttps?://[^\s'\"`]+")
_INTROSPECTION = re.compile(r"getIntrospectionQuery|__schema\b|__type\b")
_QUERY = re.compile(r"[`'\"]\s*(query\b|\{)")

# ── Clients that sign in ──────────────────────────────────────────────────

#: What shows that a script signs in somewhere: a setting that holds a key or a server's address, or Prisma's client.
_KEY = r"(?:KEY|TOKEN|SECRET|PASSWORD|_URL|_URI|DSN)"
_ENV = r"(?:(?:process|Bun|import\.meta)\.env(?:\.|\[['\"])|\bDeno\.env\.get\(\s*['\"])"
_SIGNS_IN = re.compile(
    rf"{_ENV}(?:\w*{_KEY}|DS_)|\{{(?=[^{{}}=]*{_KEY})[^{{}}=]*+\}}\s*=\s*(?:process|Bun)\.env\b|\bnew PrismaClient\("
    # Ruby, PHP and Perl.
    rf"|(?:\bENV\[|\bENV\.fetch\(|\bgetenv\(|\$_ENV\[|\$ENV\{{)\s*['\"]?\w*{_KEY}")
#: The settings handed on whole, to code that picks a key out of them: `schema.parse(process.env)`.
_WHOLE_ENV = re.compile(r"\b(?:parse|safeParse|cleanEnv|envsafe|from|(?:load|read|get|make|create)\w*)\(\s*process\.env\s*[,)]|\bruntimeEnv\w*\s*:\s*process\.env\b")
_NAMES_A_KEY = re.compile(r"\b[A-Z][A-Z0-9_]*_(?:KEY|TOKEN|SECRET|PASSWORD|URL|URI|DSN)\b")
_PRISMA_CLIENT = re.compile(rf"{_NAME}\s*(?::[^=\n]{{1,200}})?=[^;\n]{{0,300}}\bnew PrismaClient\(")
_PRISMA_ADAPTER = re.compile(r"['\"]@prisma/(?:adapter-(?!better-sqlite3)[\w-]+|extension-accelerate)['\"]")
#: Packages that find their own login, and those that reach a server by the settings of its own program: a database, a search index, a queue.
_OWN_LOGIN = re.compile(r"['\"](?:npm:)?(?:@aws-sdk/|@google-cloud/|firebase-admin|googleapis|@vercel/(?:postgres|kv|blob|edge-config))")
_DATABASE = re.compile(r"['\"](?:npm:)?(?:pg|pg-promise|postgres|mysql2?(?:/promise)?|mongodb|mongoose|ioredis|redis|mssql|@neondatabase/serverless"
                       r"|@(?:elastic|opensearch-project)/\w+|kafkajs|bullmq?|amqplib(?:/callback_api)?|mqtt|nats)['\"]")
_QUEUE = re.compile(r"['\"](?:npm:)?(?:kafkajs|bullmq?|amqplib(?:/callback_api)?|mqtt|nats)['\"]")
_FILE_DATABASE = re.compile(r"['\"](?:better-sqlite3|node:sqlite|bun:sqlite|sqlite3?|sql\.js|@duckdb/[\w-]+|duckdb)['\"]")
_HERE = re.compile(r"\blocalhost\b|\b127\.0\.0\.1\b")
#: Where a script waits for a client: `await supabase.from("users").insert(row)`, `await new PubSub().topic("a").publishMessage(x)`.
_WAITED = re.compile(r"\bawait\s+(?:new\s+)?([\w$]+)(?=\s*[!?.(])")
#: What a script does with a call's answer once it comes: `client.push(x).then(`.
_LATER = frozenset({"then", "catch", "finally"})
#: A request whose verb is in its address, as GitHub's client takes it, and a GraphQL change with what sends one.
_VERB_IN_ADDRESS = re.compile(r"\brequest\s*\(\s*['\"`](?:POST|PUT|PATCH|DELETE)\s+/")
_MUTATION = re.compile(r"['\"`]\s*mutation\b(?:\s+[\w$]+)?\s*[({]")
_ASKS_GRAPHQL = re.compile(r"\bGraphQLClient\b|['\"]graphql-request['\"]|\.(?:mutate|graphql)\s*\(")
#: A client made with a key or an address: `const slack = new WebClient(process.env.SLACK_TOKEN)`.
_MADE = re.compile(rf"\b(?:const|let|var|this\s*\.)\s*([\w$]+){_IS_SET_TO}(?:await\s+)?(?:new\s+)?([\w$]+)(?:\.[\w$]+)*\s*\(")
#: The same in Ruby, PHP and Perl: `client = Slack::Web::Client.new(token: x)`, `$stripe = new StripeClient($key)`.
_MADE_IN_RUBY = re.compile(
    rf"(?<![\w$.@])[@$]*+([a-z_]\w*+)\s*+=\s*+(?:([A-Z][\w:]*)(?:\.|->)new\b\s*(\()?|new\s+\\?([\w\\]+)\s*(\())")
#: Classes of Ruby's own, whose methods stay in the script.
_RUBYS_OWN = re.compile(r"(?:File|Dir|IO|Time|Date\w*|Set|Hash|Array|String\w*|Struct|OpenStruct|Logger|CSV|ERB|Mutex|Thread|Queue|OptionParser|URI|Tempfile|Pathname)\b|Net::HTTP\b")
_RUBY_CALLED = re.compile(r"(?<![\w$.@:])[@$]*([a-z_]\w*)((?:(?:&?\.|->)\w+(?:\(\))?)+)[!?]?")
#: A class whose own methods reach its service: `Stripe::Customer.create(...)`.
_RUBY_SERVICE_CALLED = re.compile(r"(?<![\w$.:])(?!Net::|File::|Process::|OpenSSL::|Digest::|ActiveRecord::|RbConfig::)[A-Z]\w*(?:::[A-Z]\w*)+\.([a-z_]\w*)")
_GIVEN_A_KEY = re.compile(r"\b(?:(?:process|Bun)\.env\.|Deno\.env\.)|(?i:token|key|secret|auth|password|dsn)")
#: What a package's own object is handed a key by: `sgMail.setApiKey(process.env.SENDGRID_API_KEY)`.
_HANDED_A_KEY = re.compile(r"(?<![\w$.])([\w$]+)\s*\.\s*(?:set|auth|config|init|login)\w*\s*\(")
#: A line that stays open to another computer: `new WebSocket("wss://...")`.
_SOCKET_MADE = re.compile(rf"{_NAME}{_IS_SET_TO}new\s+WebSocket\s*\(")
#: Where a client connects, as its first argument or by a name that says so, `baseURL: "http://localhost:3000"`. Not where a sign-in returns to.
_CONNECTS_TO = re.compile(
    rf"(?:^\s*|(?<![\w$])(?!\w*(?:redirect|callback))(?=\w*(?:url|uri|host|endpoint|server|address))\w++['\"]?\s*:\s*)"
    rf"(?:({_STRING})|([\w$]+))\s*(?=[,}}\n]|$)", re.I)
#: Linear's client reads by plain nouns: `await linear.issues()`, `await linear.team("ENG")`.
_NOUN_CLIENT = re.compile(rf"{_NAME}{_IS_SET_TO}new\s+LinearClient\s*\(")
#: What a call's answer is kept in, right before it.
_KEPT = re.compile(r"[\w$\]}]\s*=\s*$")
_SAVES = re.compile(r"(?!saveAs$)(?:save|finalize|void)[A-Z]\w*")
_FILLS_A_COLLECTION = re.compile(r"\$(?:out|merge)['\"]?\s*:")
#: A model provider's client, whose calls write nothing but through the parts that keep files and jobs.
_MODEL_CLIENT = re.compile(
    rf"{_NAME}{_IS_SET_TO}new\s+(?:(?:Azure)?OpenAI|Anthropic\w*|GoogleGenAI|GoogleGenerativeAI|Groq|Mistral|Together|CohereClient\w*)\s*\(")
_MODEL_STORES = re.compile(r"\s*+\.\s*+(?:beta\s*+\.\s*+)?(?:(?:files|uploads|batches|fineTuning|vectorStores|containers)\b|messages\s*+\.\s*+batches\b)")
_REDIS = re.compile(r"['\"](?:ioredis|redis|@redis/client|@upstash/redis)['\"]")
#: Methods a package's own objects read by, or close their connection by, whose names say nothing elsewhere.
_PACKAGE_READS = (
    (_REDIS, re.compile(
        r"h(?:get|len|keys|vals|exists|scan|strlen|mget)\w*|[lz](?:range|len|index|pos|score|rank|card|count)\w*|zrev\w+|p?ttl|dbsize|strlen"
        r"|s(?:members|card|m?ismember|rand\w+|inter|union|diff)|x(?:range|revrange|read|len|info)|type|getbit|bitcount|exists|keys", re.I)),
    (re.compile(r"['\"](?:knex|typeorm)['\"]"), re.compile(r"destroy")),
    (_QUEUE, re.compile(r"p?subscribe\w*|createChannel")),
)
#: Methods a package's own objects write by, whose names say nothing elsewhere.
_PACKAGE_WRITES = (
    (_REDIS, re.compile(
        r"del|flush(?:all|db)|(?:set|p?set)(?:ex|nx|range|bit)|m(?:sub)?set(?:nx)?|h(?:m?set|del|incrby)\w*|(?:in|de)cr(?:by(?:float)?)?|p?expire(?:at)?"
        r"|persist|[lr](?:push|pop|rem|trim|set|insert)x?|s(?:add|rem|pop|move)|z(?:add|rem|incrby|popm\w+)\w*|x(?:add|del|trim|ack)|get(?:del|set)"
        r"|rename(?:nx)?|b[lr]pop|b?(?:rpopl|lmpop|zpop|zmpop)\w*|b?lmove|[sz](?:inter|union|diff|range)store|append|unlink|eval(?:sha)?|pfadd|geoadd|restore|publish"
        r"|swapdb|x(?:group\w*|claim|autoclaim)", re.I)),
    (re.compile(r"['\"](?:mongoose|typeorm)['\"]"), re.compile(r"save")),
    (re.compile(r"['\"](?:sequelize|airtable)['\"]"), re.compile(r"save|destroy")),
    (re.compile(r"['\"]knex['\"]"), re.compile(r"del|truncate|increment|decrement")),
    (_QUEUE, re.compile(r"drain|obliterate|pause|resume")),
    (re.compile(r"['\"](?:npm:)?@(?:elastic|opensearch-project)/\w+['\"]"), re.compile(r"index|reindex")),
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
    rf"{_NAME}{_IS_SET_TO}(?:await\s+)?(?:new\s+)?(?:express(?:\.Router)?|[fF]astify|Hono|OpenAPIHono|Koa|Router|Elysia)\s*[<(]")
#: What takes a function to run when a request comes.
_TAKES_A_HANDLER = re.compile(r"(?<![\w$])(?:createServer|createSecureServer|(?:Bun|Deno)\.serve)\s*\(|\bserver\s*\.\s*on\s*\(\s*['\"`]request['\"`]\s*,")
#: What asks a server for one of its addresses with no server running.
_ASKS_IN_PLACE = re.compile(r"['\"](?:supertest|light-my-request)['\"]|\.inject\(|\b\w*[aA]pp\.request\(")

def less_comments(text: str) -> str:
    """A text without its `//` and `/* */` comments, those inside its strings kept."""
    return _COMMENT.sub(lambda m: m.group(1) or " ", text)


# ── What it starts and loads ──────────────────────────────────────────────

#: What tells one language from another, by a file's ending or the program its first line names.
_LANGUAGES = {".rb": "ruby", ".rake": "ruby", ".pl": "perl", ".pm": "perl", ".php": "php", ".applescript": "osascript", ".scpt": "osascript"}
_NAMED_FIRST = re.compile(r"#!.*\b(ruby|perl|php|osascript)\b")

_LAUNCHERS = r"run|exec|execSync|execFile|execFileSync|spawn|spawn\.sync|spawnSync|execa|execaSync|execaCommand|execaCommandSync|Deno\.Command"
#: Those a script in another language starts a program with, `do shell script` and `Open3.capture2e` among them.
_OTHER_LAUNCHERS = r"system|sh|shell_exec|passthru|proc_open|popen|IO\.popen|Open3\.\w+|Process\.spawn|do shell script"
_PROMISIFIED = re.compile(rf"\b([\w$]+)\s*=\s*(?:[\w$]+\.)?promisify\(\s*(?:[\w$]+\.)?(?:{_LAUNCHERS})\s*\)")
_TAGGED = re.compile(r"(?<![\w$])(?:Bun\.)?(?:\$|execa(?:Sync)?)(?:\([^()]*\)|\.\w+)?`((?:\\.|[^`\\])*+)`", re.S)
#: A command Ruby, Perl or PHP writes between backticks or in `%x(...)` and `qx(...)`.
_QUOTED_COMMAND = re.compile(r"`((?:\\.|[^`\\])*+)`|(?:%x|\bqx)\s*(?:\(([^()]*)\)|\{([^{}]*)\}|\[([^\[\]]*)\]|/([^/\n]*)/)", re.S)
#: What says that a script starts programs at all.
_STARTS_PROGRAMS = re.compile(r"child_process|\b(?:execa|zx|cross-spawn|shelljs)\b|\bBun\.spawn|\bDeno\.Command")
_IMPORT = re.compile(r"(?:\bfrom|\bimport|\b(?:require|import)\s*\()\s*(['\"`])([^'\"`\n]+)\1(\s*\+)?")
#: A file loaded by a name the script makes: `import(path.join(dir, name))`, `require("./jobs/" + name)`.
_IMPORT_MADE = re.compile(r"\b(?:require|import)\s*\(\s*(?=[^\s'\"`)]|['\"`][^'\"`\n]*['\"`]\s*\+)")
_LISTS_A_FOLDER = re.compile(r"\breaddir(?:Sync)?\s*\(\s*")
_THREAD = re.compile(r"\b(?:fork|new\s+Worker)\s*\(\s*(?:new\s+URL\s*\(\s*)?(['\"`])([^'\"`\n]+)\1")
#: The same in Ruby, PHP and Perl: `require_relative "lib/push"`, `require __DIR__ . "/push.php"`, `use lib "lib"`.
_LOADS_BESIDE = re.compile(
    r"\brequire_relative\s*+(?:\(\s*+)?['\"]([^'\"\n]++)['\"]|\b(?:require|include)(?:_once)?\s*+(?:\(\s*+)?__DIR__\s*+\.\s*+['\"]/?([^'\"\n]++)['\"]"
    r"|\b(?:require|include|load|do)(?:_once)?\s*+(?:\(\s*+)?['\"]([^'\"\n./]*+[./][^'\"\n]*+)['\"]")
_PERL_FOLDER = re.compile(r"\buse\s+lib\s+(?:qw\(|['\"])([\w./-]+)")
_PERL_MODULE = re.compile(r"^\s*use\s+([A-Z]\w*(?:::\w+)*)\b", re.M)
_SHELL_HOLE = "x"
#: Words a script hands a program that the check can't work out.
MADE_THERE = "$MADE_THERE"
#: A chain of names that is called, with its `(`, which one that isn't called lacks.
_CALLED = re.compile(r"(?<![\w$.])([\w$]++)((?:\s*+\??\.\s*+[\w$]++)++)(\s*+\()?")
_SET_TO = re.compile(r"(?<![\w$.])([\w$]+)\s*(?::\s*\w+\s*)?=(?![=>])\s*([^\n;]*)")
#: How much of a call's arguments is read, and of one that never closes.
_ARGUMENT_CHARS = 4000
#: The next part of a chain of calls: a method's name, or the parenthesis that calls it. An item and a type between are passed over.
_LINK = re.compile(r"\s*+(?:!\s*+)?(?:\??\.\s*+([\w$]++)|(?:<[^<>()]{0,200}>)?(?:\?\.)?(\()|\[[^\[\]\n]{0,200}\])")
_CHAIN = 40
_UNCLOSED_CHARS = 400
_TOKENS = re.compile(rf"{_STRING}|[()\[\]{{}},+;\n]", re.S)
#: A function by its name, up to where its parameters open: `function gh(`, `const gh = async (`, or a class's `gh(`.
_FUNCTION = re.compile(
    r"\bfunction\b\s*+(?:\*\s*+)?([\w$]++)\s*+(?:<[^<>()]{0,200}>\s*+)?\(|"
    rf"{_NAME}{_IS_SET_TO}(?:async\b\s*+)?(?:function\b\s*+(?:[\w$]++\s*+)?)?(?:<[^<>()]{{0,200}}>)?\(|"
    r"^[ \t]*+(?:(?:public|private|protected|static|async)\s++)*+([\w$]++)\s*+\(", re.M)
#: The same with one parameter and no parenthesis: `const gh = c => ...`.
_SHORT_FUNCTION = re.compile(rf"{_NAME}{_IS_SET_TO}(?:async\s+)?([\w$]+)\s*=>")
_BODY = re.compile(r"\s*(?::[^{}=;\n]{0,200})?(?:=>\s*)?(\{)?")
_LOOPS_OVER = re.compile(r"\bfor\s*(?:await\s*)?\(\s*(?:const|let|var)\s+([\w$]+)\s+of\s+")
_NOT_FUNCTIONS = frozenset({"if", "for", "while", "switch", "catch", "with", "return", "await", "function"})
#: How deep a value is followed through the names and lists it is made of, how many calls of a function are read, and
#: how many functions deep a request's verb is followed as one hands it to the next.
_VALUE_DEPTH = 6
_PASSES = 4
_MOST_CALLS = 60

#: The most functions of a script that are looked through.
_MOST_FUNCTIONS = 2000

#: A text, or a list of words, that a script writes out.
Value = str | list[str]


def language(path: str, text: str) -> str:
    """The language a script is in: Node's unless its name or its first line says another."""
    found = _NAMED_FIRST.match(text)
    return _LANGUAGES.get(posixpath.splitext(path)[1], found.group(1) if found else "node")


def commands(text: str, *, written_in: str = "node", beside: Sequence[str] = ()) -> Iterator[str]:
    """The commands a script starts, as a shell would read them, with `x` for
    a part it makes as it runs and `MADE_THERE` for words it can't tell.
    `beside` holds the other files it runs with, which may call its functions."""
    node = written_in == "node"
    names = "|".join([_LAUNCHERS, _OTHER_LAUNCHERS, *map(re.escape, _PROMISIFIED.findall(text))])
    read, unnamed = _read(text), False
    defined = {f.at for f in read.functions}
    called = r"\s*\(" if node else r"(?:\s*\(|[ \t]+(?=['\"]))"
    for found in re.finditer(rf"(?<![\w$])(?<!->)(?:Bun\.)?({names}){called}", text):
        name, of_an_object = found.group(1), text[found.start() - 1:found.start()] == "."
        if found.start(1) in defined or of_an_object and name in ("system", "sh"):
            continue
        given = read.arguments(found.end()) if found.group().endswith("(") else text[found.end():found.end() + _ARGUMENT_CHARS].partition("\n")[0]
        made = list(_started(read, _split(given), at=found.start(), node=node and name != "run", beside=beside))
        unnamed |= not made and not (of_an_object and name in ("run", "exec"))  # `pattern.exec(text)` starts nothing.
        yield from made
    for found in _TAGGED.finditer(text):
        yield _as_line(read.value(f"`{found.group(1)}`", {}))
    for found in _QUOTED_COMMAND.finditer(text) if not node else ():
        yield re.sub(r"#\{[^{}]*\}|\$\{?\w+\}?", _SHELL_HOLE, next(g for g in found.groups() if g is not None))
    if unnamed and (not node or _STARTS_PROGRAMS.search(text)):
        yield from read.commands_written()


def is_unread(command: str) -> bool:
    """Whether a command starts a service's own program with none of its words known: `gh $MADE_THERE`."""
    program, _, words = command.partition(" ")
    return words == MADE_THERE and program in SERVICE_PROGRAMS


def _started(read: _Text, parts: Sequence[str], *, at: int, node: bool, beside: Sequence[str]) -> Iterator[str]:
    """The commands one call starts: a whole line, or a program and its list
    of words, once for each call of the function around it when that hands them on."""
    if not parts:
        return
    options = next((p for p in parts[:2] if p.lstrip().startswith("{")), "")
    listed = re.search(r"\b(?:cmd|args)\s*:\s*", options)
    if listed is not None:  # `Bun.spawn({ cmd: [...] })`, `new Deno.Command("gh", { args: [...] })`.
        parts = [*(p for p in parts[:1] if p is not options), next(iter(_split(options[listed.end():].rstrip().removesuffix("}"))), "")]
    for known in read.given_at(at, " ".join(parts[:2]), beside=beside):
        first = "node" if re.fullmatch(r"\s*process\.(?:execPath|argv\[0\])\s*", parts[0]) else read.value(parts[0], known)
        if first is None:
            continue
        more = parts[1] if len(parts) > 1 else ""
        words = read.value(more, known) if more else None
        if isinstance(first, list):
            yield _as_line(first)
        elif isinstance(words, list):
            yield _as_line([first, *words], bare_first=True)
        elif not node:
            rest = [v for p in parts[1:] if (v := MADE_THERE if p.lstrip().startswith("*") else read.value(p, known)) and re.match(r"\s*['\"*]", p)]
            yield _as_line([first, *map(str, rest)], bare_first=True)
        elif more and not re.match(r"\s*(?:\{|async\b|function\b)", more) and "=>" not in more and " " not in first.strip():
            yield f"{first} {MADE_THERE}"
        else:
            yield first


def _as_line(value: Value | None, *, bare_first: bool = False) -> str:
    """A command's words as a shell reads them. With `bare_first`, the first may be a line of its own."""
    if not isinstance(value, list):
        return value or ""
    words = [w if w == MADE_THERE else shlex.quote(w) for w in value]
    return " ".join([value[0], *words[1:]] if bare_first and value else words)


def _split(text: str, mark: str = ",") -> list[str]:
    """What commas, or another mark, separate in a call's arguments or a list, whatever is inside brackets or quotes."""
    out, depth, start = list[str](), 0, 0
    for found in _TOKENS.finditer(text):
        at = found.group()
        if at in ("(", "[", "{"):
            depth += 1
        elif at in (")", "]", "}"):
            depth -= 1
            if depth < 0:
                return [*out, text[start:found.start()]] if text[start:found.start()].strip() else out
        elif at == mark and depth == 0:
            out.append(text[start:found.start()])
            start = found.end()
    return [*out, text[start:]] if text[start:].strip() else out


def loads(text: str, *, written_in: str = "node") -> Iterator[str]:
    """The files a script loads, by the names it gives them. A part it makes as it runs is `*`."""
    if written_in != "node":
        for found in _LOADS_BESIDE.finditer(text):
            yield "./" + next(g for g in found.groups() if g).removeprefix("./")
        for folder in ("lib", *_PERL_FOLDER.findall(text)) if written_in == "perl" else ():
            yield from (f"./{folder}/{name.replace('::', '/')}" for name in _PERL_MODULE.findall(text))
        return
    for found in (*_IMPORT.finditer(text), *_THREAD.finditer(text)):
        if found.re is _THREAD or not found.group(3):
            yield re.sub(r"\$\{[^}]*\}", "*", found.group(2))
    read = _read(text)
    for found in _IMPORT_MADE.finditer(text):
        yield from read.places(read.arguments(text.index("(", found.start()) + 1))


@dataclass(frozen=True)
class _Function:
    """A function a script defines: its name with where that stands, its parameters, and where its code starts and ends."""

    name: str
    at: int
    parameters: tuple[str, ...]
    start: int
    end: int


class _Text:
    """A script's text, with where each bracket closes, what each variable is set to and its functions, each found in one pass."""

    def __init__(self, text: str) -> None:
        self.text = text

    @functools.cached_property
    def closes(self) -> dict[int, int]:
        """Where each parenthesis, brace and square bracket closes, by the place just past where it opens."""
        out: dict[int, int] = {}
        opened: dict[str, list[int]] = {"(": [], "{": [], "[": []}
        for found in re.finditer(rf"{_STRING}|[(){{}}\[\]]", self.text, re.S):
            mark = found.group()
            if mark in opened:
                opened[mark].append(found.end())
            elif mark in (")", "}", "]") and (held := opened[{")": "(", "}": "{", "]": "["}[mark]]):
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
    def _set_to(self) -> dict[str, list[tuple[int, str]]]:
        """What each variable is set to: where its value starts, and that line of it."""
        out: dict[str, list[tuple[int, str]]] = {}
        for found in _SET_TO.finditer(self.text):
            out.setdefault(found.group(1), []).append((found.start(2), found.group(2)))
        return out

    def constant(self, name: str) -> str | None:
        """The text a variable holds, when the script sets it once and writes it out."""
        set_to = self._set_to.get(name, [])
        if len(set_to) != 1:
            return None
        line = set_to[0][1]
        whole = re.fullmatch(rf"({_STRING})(?:\s++as\s++const)?\s*+,?\s*+", line) or re.match(rf"new URL\(\s*({_STRING})\s*\)", line)
        held = whole.group(1) if whole is not None else ""
        return held[1:-1] if len(held) > 1 and held[-1] == held[0] else None

    def set_once(self, name: str) -> str | None:
        """The value that a variable the script sets once is set to."""
        set_to = self._set_to.get(name, [])
        return self._statement(set_to[0][0]) if len(set_to) == 1 else None

    @functools.cached_property
    def kept_functions(self) -> list[_Function]:
        """The functions the script keeps in an object, by their names there."""
        out: list[_Function] = []
        for found in itertools.islice(_PROPERTY.finditer(self.text), _MOST_FUNCTIONS):
            close = self.closes.get(found.end())
            body = _BODY.match(self.text, close + 1) if close is not None else None
            if close is not None and body is not None and (body.group(1) or "=>" in body.group()):
                given = tuple(_split(self.text[found.end():min(close, found.end() + _ARGUMENT_CHARS)]))
                out.append(self._function(found.group(1), found.start(1), given, body))
        return out

    @functools.cached_property
    def functions(self) -> list[_Function]:
        """The functions the script defines by a name."""
        out: list[_Function] = []
        for found in _FUNCTION.finditer(self.text):
            if len(out) >= _MOST_FUNCTIONS:
                break
            which = next(i for i in (1, 2, 3) if found.group(i))
            close = self.closes.get(found.end())
            body = _BODY.match(self.text, close + 1) if close is not None and found.group(which) not in _NOT_FUNCTIONS else None
            if close is None or body is None or not body.group(1) and "=>" not in body.group():
                continue
            given = tuple(p.partition("=")[0].partition(":")[0].strip() for p in _split(self.text[found.end():min(close, found.end() + _ARGUMENT_CHARS)]))
            out.append(self._function(found.group(which), found.start(which), given, body))
        for found in itertools.islice(_SHORT_FUNCTION.finditer(self.text), _MOST_FUNCTIONS):
            if (body := re.compile(r"\s*(\{)?").match(self.text, found.end())) is not None:
                out.append(self._function(found.group(1), found.start(1), (found.group(2),), body))
        return out

    def _function(self, name: str, at: int, given: tuple[str, ...], body: re.Match[str]) -> _Function:
        end = self.closes.get(body.end(), len(self.text)) if body.group(1) else body.end() + len(self._statement(body.end()))
        return _Function(name, at, given, body.end(), end)

    def _statement(self, at: int) -> str:
        """A value from a place to where its statement ends, over as many lines as it goes on for."""
        end, place = min(len(self.text), at + _ARGUMENT_CHARS), at
        while (found := _TOKENS.search(self.text, place, end)) is not None:
            mark, place = found.group(), found.end()
            if mark in ("(", "[", "{"):
                place = min(self.closes.get(place, end) + 1, end)
            elif mark in (")", "]", "}", ";", ","):
                return self.text[at:found.start()]
            elif mark == "\n" and self.text[at:found.start()].strip() and not re.search(r"[+=(,?:|&.]\s*$", self.text[max(at, found.start() - 80):found.start()]) and (
                not re.match(r"\s*(?:[+?:|&]|\.\w)", self.text[place:place + 80])
            ):
                return self.text[at:found.start()]
        return self.text[at:end]

    def value(self, given: str, known: Mapping[str, Value | None], *, depth: int = 0) -> Value | None:
        """The text or the list of words an expression comes to, with `x` for a
        part it makes as it runs, or None. `known` holds a function's parameters."""
        given = re.sub(r"\s+as\s+(?:const|string(?:\[\])?)\s*$", "", given.strip())
        if depth > _VALUE_DEPTH or not given:
            return None
        inner = functools.partial(self.value, known=known, depth=depth + 1)
        if (whole := re.fullmatch(_STRING, given, re.S)) is not None and len(given) > 1 and given[-1] == given[0]:
            if given[0] != "`":
                return re.sub(r"#\{[^{}]*\}", _SHELL_HOLE, given[1:-1])
            return re.sub(r"\$\{([^{}]*)\}", lambda m: _as_line(v) if (v := inner(m.group(1))) is not None else _SHELL_HOLE, whole.group()[1:-1])
        if (joined := re.search(rf"\.\s*join\(\s*(?:{_STRING})?\s*\)\Z", given)) is not None:
            held = inner(given[:joined.start()])
            return " ".join(held) if isinstance(held, list) else None
        if given[0] == "[" and given[-1] == "]":
            return self._list(given[1:-1], known, depth=depth)
        if len(parts := _split(given, "+")) > 1:
            made = [inner(p) for p in parts]
            return "".join(m if isinstance(m, str) else _SHELL_HOLE for m in made) if any(isinstance(m, str) for m in made) else None
        if re.fullmatch(r"[\w$]+", given) is None:
            return None
        if given in known:
            return known[given]
        set_to = self._set_to.get(given, [])
        if len(set_to) != 1:
            return None
        held = self.value(self._statement(set_to[0][0]), {}, depth=depth + 1)
        if isinstance(held, list):
            for more in re.finditer(rf"(?<![\w$.]){re.escape(given)}\s*\.\s*push\s*\(", self.text):
                held = [*held, *(self._list(self.arguments(more.end()), known, depth=depth) or [])]
        return held

    def _list(self, given: str, known: Mapping[str, Value | None], *, depth: int) -> list[str]:
        """The words of a list, with `MADE_THERE` for one that holds others it can't tell."""
        out: list[str] = []
        for item in _split(given):
            spread = item.strip().startswith("...")
            held = self.value(item.strip().removeprefix("..."), known, depth=depth + 1)
            out += held if isinstance(held, list) else [held] if held is not None else [MADE_THERE if spread else _SHELL_HOLE]
        return out

    @functools.cached_property
    def _loops(self) -> dict[str, int]:
        """The variable of each `for (const x of ...)`, with where what it goes over starts."""
        return {m.group(1): m.end() for m in _LOOPS_OVER.finditer(self.text)}

    @functools.cached_property
    def _calls(self) -> dict[str, list[int]]:
        """Where the arguments of each call start, by the name it calls, less where a function is defined."""
        out: dict[str, list[int]] = {}
        own = {f.at for f in self.functions}
        for found in re.finditer(r"(?<![\w$])([\w$]+)\s*\(", self.text):
            if found.start() not in own:
                out.setdefault(found.group(1), []).append(found.end())
        return out

    def given_at(self, at: int, names: str, *, beside: Sequence[str] = ()) -> list[dict[str, Value | None]]:
        """What the parameters and loop variables that a place's words name may hold there: one set
        for each call of the function around it, or for each item of the loop."""
        used = set(re.findall(r"[\w$]+", names))
        for name in used & self._loops.keys():
            items = self.value(self._statement(self._loops[name]), {})
            if isinstance(items, list):
                return [{name: item} for item in items[:_MOST_CALLS]]
        inside = [f for f in self.functions if f.start <= at < f.end and used & {p.lstrip(".") for p in f.parameters}]
        if not inside:
            return [{}]
        function = max(inside, key=lambda f: f.start)
        out: list[dict[str, Value | None]] = []
        for text in dict.fromkeys((self.text, *beside)):
            read = _read(text)
            for call in read._calls.get(function.name, ())[:_MOST_CALLS]:
                given, values = _split(read.arguments(call)), dict[str, Value | None]()
                for i, name in enumerate(function.parameters):
                    whole = read._list(", ".join(given[i:]), {}, depth=1) if name.startswith("...") else None
                    values[name.lstrip(".")] = whole if whole is not None else read.value(given[i], {}) if i < len(given) else None
                out.append(values)
        return out or [{}]

    def commands_written(self) -> Iterator[str]:
        """Each text and list in the script that starts with a program the check knows, for a command it is handed by a name it can't follow."""
        for found in re.finditer(rf"{_STRING}|\[", self.text, re.S):
            held = self.value(f"[{self.arguments(found.end())}]" if found.group() == "[" else found.group(), {})
            words = held if isinstance(held, list) else (held or "").split()
            if words and words[0] in KNOWN_PROGRAMS and len(words) > 1:
                yield _as_line(held)

    def places(self, given: str) -> Iterator[str]:
        """The files an `import(...)` of a name the script makes may load, with `*` for a part it can't tell."""
        given = re.sub(r"\)\s*\.\s*href\b", ")", given.strip())
        while (wrapped := re.match(r"(?:[\w$.]+\.)?(?:pathToFileURL|resolve|join|URL)\s*\(|new\s+URL\s*\(", given)) is not None and given.endswith(")"):
            given = given[wrapped.end():-1]
        parts = [p.strip() for p in _split(given)]
        if len(parts) == 1:
            parts = [p.strip() for p in _split(parts[0], "+")]
        named = [self._part(p) for p in parts if not re.fullmatch(r"__dirname|import\.meta\.\w+|process\.cwd\(\)", p)]
        place = posixpath.normpath("/".join(named)) if named else ""
        if place.strip("*/"):
            yield f"./{place.removeprefix('./')}"
            return
        for found in _LISTS_A_FOLDER.finditer(self.text):
            folder = self._part(next(iter(_split(self.arguments(found.end()))), ""))
            if folder.strip("*/"):
                yield f"./{posixpath.normpath(folder)}/*"

    def _part(self, given: str) -> str:
        """One part of a path: what it says, or `*`."""
        held = self.constant(given) if re.fullmatch(r"[\w$]+", given) else None
        if held is None and (strings := re.findall(_STRING, given)):
            held = "/".join(s[1:-1].strip("/") for s in strings)
        elif held is None and (found := self._set_to.get(given, [])) and len(found) == 1:
            strings = [s[1:-1] for s in re.findall(_STRING, found[0][1])]
            held = "/".join(s.strip("/") for s in strings) if strings and re.search(r"\b(?:URL|join|resolve)\(", found[0][1]) else None
        return re.sub(r"\$\{[^}]*\}", "*", held) if held else "*"


@functools.lru_cache(maxsize=512)
def _read(text: str) -> _Text:
    return _Text(text)


# ── What a script's files lend each other ─────────────────────────────────

#: What one file gets from another: `import api, { a as b } from "./api"`, `import * as jobs from "./jobs"`, `const { a } = require("./x")`.
_BRINGS_IN = re.compile(
    r"\bimport\s+(?!type\b)([\w$*{](?:[^'\"`;()i]|i(?!mport\b)){0,2000}?)\s*from\s*['\"]([^'\"\n]+)['\"]"
    r"|\b(?:const|let|var)\s+([\w$]+|\{[^{}]{0,2000}\})\s*=\s*(?:await\s+)?(?:require|import)\s*\(\s*['\"`]([^'\"`\n]+)['\"`]")
_IN_BRACES = re.compile(r"\{([^{}]*)\}")
#: What a file gives to one that asks for no name of it.
_GIVES_WHOLE = re.compile(r"(?:\bexport\s+default\b|\bmodule\.exports\s*=(?!=))\s*(?:async\s+)?(?:function\b\s*\*?\s*|class\s+)?")
#: A function kept in an object: `{ request: (method, path) => ... }`.
_PROPERTY = re.compile(rf"{_NAME}\s*:\s*(?:async\b\s*)?(?:function\b\s*)?\(")
_METHOD_GIVEN = re.compile(r"\bmethod['\"]?\s*:\s*[^,}\n]{0,80}?(['\"`])(post|put|patch|delete)\1", re.I)
_RUBY_FUNCTION = re.compile(r"^[ \t]*def[ \t]+(?:self\.)?(\w+)", re.M)
#: A request in Ruby whose verb is a value: `http.send_request(verb, path)`, `conn.public_send(method, path)`, `execute(method: verb)`.
_RUBY_ASKS = re.compile(r"\b(?:send_request|run_request)\s*\(\s*(?!['\":])|(?:\.(?:public_)?send\s*\(?\s*|\bmethod:\s*)(?:verb|method|meth|http_method)\b")
_RUBY_VERB = r"(?::(?:post|put|patch|delete)\b|['\"](?:post|put|patch|delete)['\"])"
#: The most requests of one file that are looked at for the function they are in, and how much of the code around each.
_MOST_REQUESTS = 200
_AROUND = 4000


def _brought_in(text: str) -> Iterator[tuple[str, str, str]]:
    """The names a file gets from others: what each is called there, `default` for what
    a file gives whole and `*` for all of it, what it is called here, and the file."""
    for found in _BRINGS_IN.finditer(text):
        clause, place = found.group(1) or found.group(3), found.group(2) or found.group(4)
        for named in _IN_BRACES.findall(clause):
            for one in named.split(","):
                there, _, here = re.sub(r"\s+as\s+|\s*:\s*", "\0", one.partition("=")[0].strip().removeprefix("type ")).partition("\0")
                if there:
                    yield there.strip(), (here or there).strip(), place
        for one in filter(None, (part.strip() for part in _IN_BRACES.sub("", clause).split(","))):
            all_of_it, _, here = one.rpartition(" ")
            yield "*" if all_of_it else "default", here, place


#: What picks a function as it runs, by a name no code need mention.
_PICKS_A_FUNCTION = re.compile(r"\]\s*(?:\?\.\s*)?\((?!https?:|[./#])|\beval\s*\(|\bnew\s+Function\b|\bReflect\b|\bgetOwnPropertyNames\b|\.prototype\b")
_CLASS = re.compile(r"\bclass\s+([\w$]+)\s*(?:<[^<>{}]{0,200}>\s*)?(?:implements\b[^{}]{0,200})?\{")
#: An object made of a class, with the name it is given: `const api = new Api(key)`, `this.api = new Api(key)`.
_NEW = re.compile(r"(?:(?<![\w$])([\w$]+)\s*(?::[^=\n;]{1,100})?=\s*)?\bnew\s+(?:[\w$]+\.)*([\w$]+)\b\s*\(?")
_USED_WHOLE = re.compile(r"(?<![\w$])(?<!\bnew )(?<!\bclass )([\w$]++)(?!\s*(?:\?\.\s*[\w$(]|\.\s*[\w$]|\(|[:=](?!=)))")
#: A list of names that a file only gives on: `export { get, post }`, `module.exports = { get, post }`.
_GIVES_NAMES = re.compile(r"(?:\bexport\s+(?:default\s+)?|\bmodule\.exports\s*=\s*)\{\s*(?:[\w$]++\s*(?:,\s*|(?=\})))*\}")
#: The methods of a class that JavaScript itself calls.
_CALLED_UNNAMED = frozenset({"constructor", "then", "toString", "toJSON", "valueOf", "next", "return", "dispose"})


def _used(texts: Sequence[str]) -> list[str]:
    """Scripts' texts, the one that starts first, less the code of each function and method of the other files that
    nothing left in them names. All of it stays where some code picks a function as it runs, or hands on what a file gives whole."""
    if len(texts) < 2:
        return list(texts)
    bare = [less_comments(text) for text in texts]
    brought = [(there, here) for text in bare for there, here, place in _brought_in(text) if re.match(r"[.@~#]", place)]
    # Without the names a file only lists, and those in its plain strings.
    code = [re.sub(_STRING, lambda m: m.group() if m.group()[0] == "`" else "''", _GIVES_NAMES.sub(" ", _BRINGS_IN.sub(" ", text))) for text in bare]
    handed_on = _handed_on(code)
    if any(map(_PICKS_A_FUNCTION.search, bare)) or not handed_on.isdisjoint(here for there, here in brought if there in ("default", "*")):
        return list(texts)
    own = _own_classes(code, handed_on)
    left = [_units(text, own) for text in texts[1:]]
    todo = [bare[0], *(_GIVES_NAMES.sub(" ", less_comments(_less(text, [(f.at, f.end) for f in held]))) for text, held in zip(texts[1:], left, strict=True))]
    names = set[str]()
    for held_there in todo:  # Grows as it goes.
        names.update(re.findall(r"[\w$]+", held_there))
        for text, held in zip(texts[1:], left, strict=True):
            todo += [less_comments(text[f.at + len(f.name):f.end]) for f in held if f.name in names]
            held[:] = [f for f in held if f.name not in names]
    return [texts[0], *(_less(text, [(f.start, f.end) for f in held]) for text, held in zip(texts[1:], left, strict=True))]


def _handed_on(code: Sequence[str]) -> set[str]:
    """The names that code uses in another way than to call them, make an object of them or take a part of them by its name: `run(jobs)`, not `jobs.push()`."""
    return {m.group(1) for text in code for m in _USED_WHOLE.finditer(text)}


def _own_classes(code: Sequence[str], handed_on: set[str]) -> set[str]:
    """The classes whose objects code takes only by their parts, so that nothing else can call a method of one."""
    classes, held = {m.group(1) for text in code for m in _CLASS.finditer(text)}, dict[str, set[str]]()
    for text in code:
        read = _read(text)
        for found in _NEW.finditer(text):
            given_to = found.group(1)
            if given_to is None and re.compile(r"\)*\s*\??\.\s*[\w$]").match(text, read.closes.get(found.end(), found.end())) is None:
                classes.discard(found.group(2))
            held.setdefault(found.group(2), {found.group(2)}).add(given_to or found.group(2))
    return {name for name in classes if not held.get(name, {name}) & handed_on}


def _units(text: str, own: set[str]) -> list[_Function]:
    """The functions of a file, and the methods of its `own` classes, that run only where some code names them."""
    read = _read(text)
    classes = {m.end(): m for m in _CLASS.finditer(text)}
    around = _innermost(read, [*(f.at for f in read.functions), *(m.start() for m in classes.values())])
    kept = {at for at, m in classes.items() if around[m.start()] is None and m.group(1) in own}
    whole = {m.end() for m in _GIVES_WHOLE.finditer(text)}
    return [f for f in read.functions if around[f.at] is None and f.at not in whole or around[f.at] in kept and f.name not in _CALLED_UNNAMED]


def _innermost(read: _Text, places: Sequence[int]) -> dict[int, int | None]:
    """The bracket that each of some places is directly in, by the place just past where it opens, None for one in none."""
    opened, out, inside, at = sorted(read.closes.items()), dict[int, int | None](), list[tuple[int, int]](), 0
    for place in sorted(places):
        while at < len(opened) and opened[at][0] <= place:
            while inside and inside[-1][1] < opened[at][0]:
                inside.pop()
            inside.append(opened[at])
            at += 1
        while inside and inside[-1][1] < place:
            inside.pop()
        out[place] = inside[-1][0] if inside else None
    return out


def _is_at(place: str, path: str) -> bool:
    """Whether the name a script loads a file by may be the file's at `path`: `./lib/api.js` and `lib/api.ts`."""
    plain = [re.sub(r"(?:/index)?(?:\.[cm]?[jt]sx?)?$", "", p).rpartition("/")[2] for p in (place, path)]
    return not path or plain[0] == plain[1]


@dataclass(frozen=True)
class _Lent:
    """What a script's files may ask another computer through: the clients one of them makes, and
    the functions that make a request with the verb they are given, by every name a file has for them."""

    clients: frozenset[str] = frozenset()
    askers: frozenset[str] = frozenset()


def _lent(texts: Sequence[str], paths: Sequence[str], *, node: bool) -> _Lent:
    """What the files of a script lend each other. A client of this computer's own server lends nothing."""
    clients, askers = set[str](), set[str]()
    whole: dict[str, set[str]] = {"clients": set(), "askers": set()}
    far = [(path, text) for path, text in itertools.zip_longest(paths, texts, fillvalue="") if not _only_asks_this_computer(text)]
    for path, text in far:
        read = _read(text)
        clients |= {m.group(1) for m in _INSTANCE.finditer(text) if not _names_this_computer(read.arguments(m.end()), read, in_settings=True)}
        askers |= _askers(text, frozenset(), node=node)
    for _ in range(_PASSES if node and askers else 0):  # One may ask through another: `post = (path, init) => ask(path, init)`.
        more = {name for _, text in far for name in _askers(text, frozenset(askers), node=node)} - askers
        askers |= more
        if not more:
            break
    for path, text in far if node else ():
        for found in _GIVES_WHOLE.finditer(text):
            name = re.compile(r"[\w$]*").match(text, found.end()).group()  # type: ignore[union-attr]
            if name in clients or re.compile(_MAKES_AN_INSTANCE).match(text, found.end()) is not None:
                whole["clients"].add(path)
            if name in askers:
                whole["askers"].add(path)
    for text in texts if node and (clients or askers or whole["clients"]) else ():
        for there, here, place in _brought_in(text):
            for names, at in ((clients, whole["clients"]), (askers, whole["askers"])):
                if there in names or there in ("default", "*") and any(_is_at(place, path) for path in at):
                    names.add(here)
            if there == "*":
                clients |= {f"{here}.{name}" for name in clients}
    return _Lent(frozenset(clients), frozenset(askers))


def _askers(text: str, known: frozenset[str], *, node: bool) -> set[str]:
    """The functions of a file that make a request with the verb, or the settings, that they are given, or that hand them to one `known` to."""
    if not node:
        starts = [(m.group(1), m.end()) for m in _RUBY_FUNCTION.finditer(text)]
        ends = [*(at for _, at in starts), len(text)][1:]
        return {name for (name, at), end in zip(starts, ends, strict=False) if _RUBY_ASKS.search(text, at, end)}
    read, out = _read(text), set[str]()
    asks = [_MAKES_REQUESTS] if not known else [re.compile(rf"(?<![\w$])(?:{'|'.join(map(re.escape, sorted(known)))})\s*(?:<[^<>()]{{0,200}}>)?\s*\(")]
    functions = [*read.functions, *read.kept_functions]
    for found in itertools.islice((m for one in asks for m in one.finditer(text)), _MOST_REQUESTS):
        for function in functions:
            if not function.start <= found.start() < function.end or function.name in out:
                continue
            around = text[max(function.start, found.start() - _AROUND):min(function.end, found.end() + _AROUND)]
            given = "|".join({re.escape(name) for p in function.parameters for name in re.findall(r"[\w$]+", p)} or {"(?!)"})
            if re.search(rf"\bmethod\b|\.\.\.\s*(?:{given})(?![\w$])|,\s*(?:{given})\s*[,)]", around):
                out.add(function.name)
    return out


def _asks_through(text: str, lent: _Lent, *, mutates: bool, node: bool) -> bool:
    """Whether a file gives a verb that writes to a function that asks with it: `api("/tickets", { method: "POST" })`, `request(:post, path)`."""
    names = "|".join(map(re.escape, sorted(lent.askers)))
    if not names:
        return False
    if not node:
        return re.search(rf"(?<!\w)(?<!def )(?:{names})[ \t]*\(?[ \t]*(?:[^\n()]{{0,200}}?[ ,])?{_RUBY_VERB}", text, re.I) is not None
    read = _read(text)
    defined = {f.at for f in read.functions}
    for found in re.finditer(rf"(?<![\w$])(?:{names})\s*(?:<[^<>()]{{0,200}}>)?\s*\(", text):
        given = read.arguments(found.end())
        verbs = set() if found.start() in defined else {v for part in _split(given) for v in _verbs_given(part.strip(), read)}
        # A query is asked with a POST as well.
        if verbs and not (verbs == {"POST"} and "graphql" in given.lower() and not mutates):
            return True
    return False


def _verbs_given(part: str, read: _Text) -> set[str]:
    """The verbs that write which one argument of a call names, as itself or as its `method`."""
    if re.fullmatch(r"[\w$]+", part) and (held := read.set_once(part)) is not None:
        part = held.strip()
    if part.startswith("{"):
        return {m.group(2).upper() for m in _METHOD_GIVEN.finditer(part)}
    if re.fullmatch(_STRING, part) or "?" in part and "(" not in part:
        return {m.group(2).upper() for m in _VERB.finditer(part) if m.group(2)}
    return set()


# ── Whether it sends ──────────────────────────────────────────────────────

def sends(
    texts: Sequence[str], *, name_says: NameSays, writes_sql: Callable[[str], bool], credential: bool, prisma_here: bool = False,
    written_in: str = "node", paths: Sequence[str] = (),
) -> bool:
    """Whether a script, with the project files it loads, says it sends (`sender`)."""
    return sender(texts, name_says=name_says, writes_sql=writes_sql, credential=credential, prisma_here=prisma_here, written_in=written_in, paths=paths) is not None


def sender(
    texts: Sequence[str], *, name_says: NameSays, writes_sql: Callable[[str], bool], credential: bool, prisma_here: bool = False,
    written_in: str = "node", paths: Sequence[str] = (),
) -> int | None:
    """Which of a script and the project files it loads says that it sends, None when none does.
    `name_says` gives what a method's name says it does. With `credential`,
    its command hands it a saved connection's. `prisma_here` says Prisma's
    database is a file of the project's. `paths` are the texts' own, where the caller knows them."""
    if prisma_here and not any(_PRISMA_ADAPTER.search(text) for text in texts):
        names = "|".join({re.escape(name) for text in texts for name in _PRISMA_CLIENT.findall(text)} or {"prisma"})
        texts = [re.sub(rf"\bnew PrismaClient\(|\bawait\s+(?:{names})(?=\.)", "here(", text) for text in texts]
    node = written_in == "node"
    if node and not any(_ASKS_IN_PLACE.search(text) for text in texts):
        texts = _without_handlers(texts)
    texts = _used(texts) if node else texts
    signed_in = credential or any(_signs_in(text) for text in texts)
    clients = [client for text in texts for client in _clients_made(text, node=node)]
    made = {name for name, here in clients if not here}
    local = {name for name, here in clients if here} - made
    mutates = any(_MUTATION.search(text) for text in texts)
    lent = _lent(texts, paths, node=node)
    perl = not node and any(_PERL_CLIENT.search(text) for text in texts)
    return next((i for i, text in enumerate(texts) if perl and _ASKS_IN_PERL.search(text) or _one_sends(
        text, made=made, local=local, signed_in=signed_in, name_says=name_says, writes_sql=writes_sql,
        saved=credential or "DS_" in text, mutates=mutates, node=node, lent=lent)), None)


def _signs_in(text: str) -> bool:
    return bool(_SIGNS_IN.search(text) or _OWN_LOGIN.search(text) or _DATABASE.search(text) and not _HERE.search(text)
                or _WHOLE_ENV.search(text) and _NAMES_A_KEY.search(text))


def _clients_made(text: str, *, node: bool) -> Iterator[tuple[str, bool]]:
    """The clients a script makes with a key, and whether each connects to this computer."""
    read = _read(text)

    def here(given: str) -> bool:
        places = [m.group(1)[1:-1] if m.group(1) else read.constant(m.group(2)) or "" for m in _CONNECTS_TO.finditer(given)]
        return bool(places) and all(map(names_this_computer, places))

    for found in _MADE.finditer(text):
        at = found.end()
        if found.group(2) == "require" and (again := re.compile(r"\s*\(").match(text, read.closes.get(at, at) + 1)) is not None:
            at = again.end()  # `require("twilio")(sid, token)`
        given = read.arguments(at)
        if _GIVEN_A_KEY.search(given) and found.group(2) not in _SERVES and not re.fullmatch(_LAUNCHERS, found.group(2)):
            yield found.group(1), here(given)
    for found in _HANDED_A_KEY.finditer(text):
        if found.group(1) not in _LOCAL and _GIVEN_A_KEY.search(read.arguments(found.end())):
            yield found.group(1), False
    for found in _MADE_IN_RUBY.finditer(text) if not node else ():
        made, opens = found.group(2) or found.group(4), found.end(3) if found.group(3) else found.end(5)
        given = read.arguments(opens) if opens > 0 else text[found.end():found.end() + _UNCLOSED_CHARS].partition("\n")[0]
        if not _RUBYS_OWN.match(made) and (_GIVEN_A_KEY.search(given) or re.search(r"Client|Api\b|API\b", made)):
            yield found.group(1), here(given)


def _without_handlers(texts: Sequence[str]) -> list[str]:
    """Scripts' texts less the functions a web server runs when a request comes: those they hand
    to one, written there or by a name that nothing calls. A function that only names a parameter `req` stays."""
    cuts: list[list[tuple[int, int]]] = []
    handed: set[str] = set()
    for text in texts:
        read, cut = _read(text), list[tuple[int, int]]()
        servers = "|".join(re.escape(name) for name in set(_SERVER.findall(text)))
        takes = [m.end() for m in _TAKES_A_HANDLER.finditer(text)]
        if servers:
            takes += [m.end(1) for m in re.finditer(
                rf"(?<![\w$.])(?:{servers})\s*\.\s*(?:(?:get|post|put|patch|delete|all|options|head|use|on)\s*(?:<[^<>()]{{0,200}}>)?|route\s*\([^()]{{0,300}}\)\s*\.\s*\w+\s*)(\()", text)]
        for at in takes:
            # What stands in the call is cut, and a call that never closes stays.
            end = read.closes.get(text.rfind("(", 0, at) + 1 if text[at - 1:at] == "," else at, at)
            cut.append((at, end))
            for part in _split(text[at:min(end, at + _ARGUMENT_CHARS)]):
                if "=>" not in part and "function" not in part:
                    handed |= {name.rpartition(".")[2] for name in re.findall(r"(?<![\w$.'\"`/])[\w$.]+(?!\s*\()", re.sub(_STRING, "", part))}
        cuts.append(cut)
    handed -= {"", "app", "server", "router"}
    left = [_less(text, cut) for text, cut in zip(texts, cuts, strict=True)]
    called = {name for text in left for name in _read(text)._calls} if handed else set()
    return [_less(text, [(f.start, f.end) for f in _read(text).functions if f.name in handed - called]) if handed - called else text for text in left]


def _less(text: str, cut: Sequence[tuple[int, int]]) -> str:
    """A text without some stretches of it."""
    out, at = [], 0
    for start, end in sorted(cut):
        if start >= at:
            out.append(text[at:start])
            at = max(start, end)
    return "".join([*out, text[at:]])


def _one_sends(
    text: str, *, made: set[str], local: set[str], signed_in: bool, saved: bool, mutates: bool, node: bool, name_says: NameSays,
    writes_sql: Callable[[str], bool], lent: _Lent,
) -> bool:
    here = not saved and _only_asks_this_computer(text)
    if signed_in and _client_writes(text, made=made, local=local, saved=saved, only_made=here, node=node, name_says=name_says, writes_sql=writes_sql):
        return True
    if here:
        return False
    if _SAYS_IT_SENDS.search(text) or node and _NODE_REQUEST.search(text) or _PERL_CLIENT.search(text) and _SAYS_IT_SENDS_IN_PERL.search(text):
        return True
    if (told := _TELLS_AN_APP.search(text)) and _SEND_WORD.search(text, told.end()) or _PHP_MAILER.search(text) and "->send(" in text:
        return True
    lines = [m.group(1) for m in _SOCKET_MADE.finditer(text)]
    if lines and re.search(rf"(?<![\w$])(?:{'|'.join(map(re.escape, lines))})\s*\.\s*send\s*\(", text):
        return True
    if _VERB_IN_ADDRESS.search(text) or mutates and _ASKS_GRAPHQL.search(text) or _asks_through(text, lent, mutates=mutates, node=node):
        return True
    instances = "|".join([_CLIENTS, *map(re.escape, sorted({*_INSTANCE.findall(text), *lent.clients}))])
    verbs = {m.upper() for m in re.findall(rf"(?:(?<![\w$.])|(?<=\bthis\.))(?:{instances})\s*\.\s*(post|put|patch|delete|del)(?:Form)?\b", text, re.I)}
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


#: What a text of one word is SQL for: `client.query("VACUUM")`.
_ASKS_IN_SQL = re.compile(r"\.\s*(?:query|execute|unsafe|raw)\s*\(\s*\Z")


def _client_writes(
    text: str, *, made: set[str], local: set[str], saved: bool, only_made: bool, node: bool, name_says: NameSays, writes_sql: Callable[[str], bool],
) -> bool:
    """Whether a script that signs in calls a client's method that writes, one
    of its `local` clients aside. One whose name doesn't say counts when it has
    a saved connection's credential. With `only_made`, only the clients it made
    with a key count."""
    built_in = {name for m in _BUILT_IN.finditer(text) for name in m.groups() if name} | _LOCAL | local
    aws = [name_says(name[:1].lower() + name[1:]) for name in _AWS_COMMAND.findall(text)] if "@aws-sdk/" in text else []
    if "write" in aws or saved and "unknown" in aws or "@aws-sdk/lib-storage" in text and re.search(r"\bnew\s+Upload\s*\(", text):
        return True
    read = _read(text)
    # Each chain of calls, with whether it is only kept: `const index = client.index("docs")` gives a part of the client.
    called = [(m.group(1), list(read.chain(m.end())), False) for m in _WAITED.finditer(text)]
    for m in _CALLED.finditer(text) if node else ():
        root, at = m.group(1), m.end(1)
        if m.group(3) is None:
            continue
        if root == "this":  # `this.slack.chat.postMessage(...)`
            root, at = re.findall(r"[\w$]+", m.group(2))[0], m.start(2) + re.search(r"[\w$]+", m.group(2)).end()  # type: ignore[union-attr]
        methods = list(read.chain(at)) if root in made or ".then" in text[at:at + _ARGUMENT_CHARS] else []
        if root in made or _LATER & set(methods):
            called.append((root, methods, root in made and _KEPT.search(text, max(0, m.start() - 200), m.start()) is not None))
    if not node:
        called += [(m.group(1), re.findall(r"\w+", m.group(2)), False) for m in _RUBY_CALLED.finditer(text) if m.group(1) in made]
        called += [("", [m.group(1)], False) for m in _RUBY_SERVICE_CALLED.finditer(text)]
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
    return any(writes_sql(held) for m in _STRINGS.finditer(text) if " " in (held := m.group()[1:-1].strip()) or _ASKS_IN_SQL.search(text, max(0, m.start() - 20), m.start()))


def _only_asks_this_computer(text: str) -> bool:
    """Whether each request a script makes goes to an address on this computer
    that it writes out itself. One it falls back on, as in
    `process.env.API || "http://localhost:3000"`, isn't."""
    bare = _LOGS.sub("", less_comments(text))
    addresses = _ADDRESS.findall(bare)
    if not addresses or not all(names_this_computer(a) for a in addresses):
        return False
    read = _read(bare)
    made = {m.group(1): read.arguments(m.end()) for m in _INSTANCE.finditer(bare)}
    clients = {*_CLIENTS.replace("\\", "").split("|"), "fetch", *made}
    asked = [m for m in _ASKED.finditer(bare) if m.group(1) in clients]
    if not asked:
        return re.search(r"(?:\|\||\?\?|[?:])\s*['\"`]https?://", bare) is None or "process." not in bare
    for found in asked:
        base = read.arguments(found.end()) if found.group(2) in ("create", "extend") else made.get(found.group(1))
        if not _names_this_computer(base if base is not None else read.arguments(found.end()), read, in_settings=base is not None):
            return False
    return True


def _names_this_computer(given: str, read: _Text, *, in_settings: bool) -> bool:
    """Whether a request's address, the first thing it is given or its settings' `url`, is written out and is this computer's."""
    given = given.strip()
    if in_settings or given.startswith("{"):
        found = re.search(rf"\b(?:url|baseURL|prefixUrl)\s*:\s*({_STRING}|[\w$]+)", given)
        given = found.group(1) if found else given if re.match(_STRING, given) else ""
    if (whole := re.match(_STRING, given)) is not None:
        address = whole.group()[1:-1]
        named = re.match(r"\$\{\s*([\w$]+)\s*\}", address)
        address = read.constant(named.group(1)) if named else address
    else:
        named = re.match(r"(?:new URL\([^,()]*,\s*)?([\w$]+)\s*(?=[,)+]|$)", given)
        address = read.constant(named.group(1)) if named else None
    return address is not None and names_this_computer(address)


# ── The source of a compiled program ──────────────────────────────────────

#: The languages whose programs are run from their source, by the program that does it: the source's endings, and what in it sends.
_SOURCE_ENDS: dict[str, tuple[str, ...]] = {
    "go": (".go",), "cargo": (".rs",), "Rscript": (".R", ".r"), "swift": (".swift",), "java": (".java",), "dotnet": (".cs", ".fs"),
}
_WRITING = r"(?:POST|PUT|PATCH|DELETE)"
_SOURCE_SENDS: dict[str, re.Pattern[str]] = {
    "go": re.compile(
        rf"\bNewRequest(?:WithContext)?\s*\(\s*(?:[\w.()]{{1,80}}\s*,\s*)?(?:\"{_WRITING}\"|http\.Method(?:Post|Put|Patch|Delete)\b)"
        r"|\.(?:Post|PostForm|Put|Patch|Delete)\s*\(|\.(?:SendMail|PostMessage(?:Context)?|PutObject|SendEmail|SendMessage)\s*\("),
    "cargo": re.compile(rf"\.(?:post|put|patch|delete)\s*\(|\bMethod::{_WRITING}\b|\bSmtpTransport\b|\.put_object\s*\(|\.send_message\s*\("),
    "Rscript": re.compile(
        rf"(?<![\w.]){_WRITING}\s*\(|\breq_method\s*\([^()\n]{{0,80}}[\"']{_WRITING}|\breq_body_\w+\s*\(|(?<![\w.])(?:sendmail|smtp_send|send\.mail|dbWriteTable|dbExecute|dbSendStatement"
        r"|sheet_write|sheet_append|range_write|drive_upload|slackr\w*|put_object)\s*\("),
    "swift": re.compile(rf"\bhttpMethod\s*=\s*\"{_WRITING}\"|\bmethod\s*:\s*\.(?:post|put|patch|delete)\b|\.(?:POST|post|put|patch|delete)\s*\(|\buploadTask\s*\("),
    "java": re.compile(
        rf"\.{_WRITING}\s*\(|\.(?:method|setRequestMethod)\s*\(\s*\"{_WRITING}\"|\bnew\s+Http(?:Post|Put|Patch|Delete)\s*\(|\bTransport\.send\s*\(|\.(?:post|put|patch|delete)\s*\("
        r"|\.(?:postForObject|postForEntity|exchange|putObject|sendEmail)\s*\("),
    "dotnet": re.compile(
        r"\.(?:Post|Put|Patch|Delete)(?:As\w+)?Async\s*\(|\bHttpMethod\.(?:Post|Put|Patch|Delete)\b|\bSmtpClient\b|\.(?:UploadString|UploadData|UploadValues|PutObject\w*)\s*\("
        rf"|\bMethod\s*=\s*\"{_WRITING}\""),
}
#: A name that only some libraries' own methods have, which counts where the source names one of them.
_SOURCE_CLIENTS = {
    "cargo": re.compile(r"\b(?:reqwest|ureq|surf|isahc|attohttpc|hyper|lettre|aws_sdk\w*|octocrab)\b"), "swift": re.compile(r"\b(?:URLSession|AsyncHTTPClient|HTTPClient|Alamofire|AF)\b"),
    "java": re.compile(r"\b(?:HttpClient|HttpRequest|OkHttp\w*|RestTemplate|WebClient|HttpURLConnection|CloseableHttpClient|Unirest|Transport|HttpPost|HttpPut|HttpPatch|HttpDelete|S3Client|AmazonS3)\b"),
}
#: A statement that writes, in a source that names a database on a server.
_SOURCE_SQL = re.compile(r"[\"'`]{1,3}\s*(?:insert\s+into|update\s+[\w.\"]+\s+set|delete\s+from|drop\s+(?:table|schema)|truncate|merge\s+into|alter\s+table)\b", re.I)
_SOURCE_DATABASE = re.compile(r"\b(?:postgres(?:ql)?|pgx|mysql|sqlserver|mssql|snowflake|bigquery|redshift|Npgsql|SqlConnection|tokio_postgres)\b", re.I)
#: What a request's first text says that keeps it here: a path that a server answers, or this computer's address.
_FIRST_TEXT = re.compile(r"[^\"'`;{}\n]{0,120}+[\"'`]([^\"'`\n]{0,300})")
_STARTS_FROM_SOURCE = re.compile(r"\b(?:exec\.Command(?:Context)?|Command::new|ProcessBuilder|Process\.Start|system2?|\.exec)\s*\(")


@dataclass(frozen=True)
class SourceRun:
    """The source of a program a command compiles and runs: its files or folders, and the endings they have."""

    places: tuple[str, ...]
    ends: tuple[str, ...]


def source_run(verb: str, args: Sequence[str]) -> SourceRun | None:
    """The source that `go run ./cmd/push`, `cargo run`, `Rscript x.R`, `swift run`, `java X.java` or `dotnet run` runs."""
    ends = _SOURCE_ENDS.get(verb)
    if ends is None:
        return None
    before = list(args[:args.index("--")]) if "--" in args else list(args)
    file = next((a for a in before if a.endswith(ends)), None)
    if verb in ("Rscript", "java") or verb == "swift" and "run" not in before:
        return None if file is None else SourceRun((file,), ends)
    if "run" not in before:
        return None
    given = dict(itertools.pairwise(before))
    if verb == "go":
        named = [a for a in before[before.index("run") + 1:] if not a.startswith("-")]
        # The program's own words come after its files or its folder.
        return SourceRun(tuple(itertools.takewhile(lambda a: a.endswith(".go"), named)) or tuple(named[:1]) or (".",), ends)
    place = given.get("--project") or given.get("--manifest-path") or given.get("--package-path") or given.get("-p" if verb == "dotnet" else "") or "."
    return SourceRun((posixpath.dirname(place) or "." if re.search(r"\.(?:toml|\w+proj)$", place) else place,), ends)


def source_sends(texts: Sequence[str], verb: str) -> bool:
    """Whether a compiled program's source has the words of a request that writes, of a mail or of a write to a server's database."""
    bare = [re.sub(r"(?m)^[ \t]*#[^\n]*", "", text) if verb == "Rscript" else less_comments(text) for text in texts]
    clients = _SOURCE_CLIENTS.get(verb)
    if clients is None or any(map(clients.search, bare)):
        for text in bare:
            for found in _SOURCE_SENDS[verb].finditer(text):
                said = _FIRST_TEXT.match(text, found.end())
                address = said.group(1) if said is not None else ""
                if not address.startswith("/") and not (address and names_this_computer(address)):
                    return True
    return any(map(_SOURCE_DATABASE.search, bare)) and any(map(_SOURCE_SQL.search, bare)) and not any(
        re.search(r"\b(?:localhost|127\.0\.0\.1)\b", text) for text in bare)


def source_commands(text: str) -> Iterator[str]:
    """The commands a compiled program starts, from the texts each launch is given."""
    for found in _STARTS_FROM_SOURCE.finditer(text):
        # Up to the statement's end, since Rust gives its words one call at a time.
        given = re.compile(r"[^;]{0,1500}").match(text, found.end())
        words = [s[1:-1] for s in re.findall(r"\"(?:\\.|[^\"\\\n])*+\"", given.group() if given is not None else "")]
        if words:
            yield words[0] if len(words) == 1 else " ".join(map(shlex.quote, words))
