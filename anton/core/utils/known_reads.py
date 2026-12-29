"""Which requests only read, though their method could also write.

Two callers judge a request by this one table: the check that reads a step's
code before it runs (`outside_sends`), and the guard inside the scratchpad's
own process that sees the request as it leaves (`send_guard`). The scratchpad
may run another Python than anton's, with none of anton's packages, so this
module uses the standard library alone and runs on Python 3.9.

A request that isn't known to read counts as a write. A new entry in
`KNOWN_READS` frees a request in both callers, and needs a test of a request
it frees beside one it must not.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Union
from urllib.parse import parse_qsl, urlsplit

#: Stands for a part of an address or a body the code picks when it runs.
HOLE = "\x02"

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: What a request's body holds, as far as the caller could read it: each field
#: with its text (`HOLE` where the code picks a part), its own fields, or None
#: where the caller couldn't read it.
BodyValue = Union[str, None, "Mapping[str, BodyValue]"]
BodyFields = Mapping[str, BodyValue]

BodyTest = Literal["any", "graphql", "sql", "query", "bigquery", "mcp", "unnamed", "signin", "splunk"]


@dataclass(frozen=True)
class KnownRead:
    """A POST that only reads: the hosts it is sent to (a pattern the whole
    host name matches, None for any host), the whole path, and what its body
    must hold for the request to be a read."""

    host: str | None
    path: str
    body: BodyTest = "any"


_SEG = r"[^/]+"
_VERSION = r"v\d[\w.]*"

KNOWN_READS: tuple[KnownRead, ...] = (
    KnownRead(r"api\.notion\.com", r"/v1/search"),
    KnownRead(r"api\.notion\.com", rf"/v1/(databases|data_sources)/{_SEG}/query"),
    KnownRead(r"api\.hubapi\.com", rf"/crm/{_VERSION}/objects/{_SEG}/(search|batch/read)"),
    KnownRead(r"api\.hubapi\.com", rf"/crm/{_VERSION}/associations/{_SEG}/{_SEG}/batch/read"),
    KnownRead(None, rf"/api/(projects|environments)/{_SEG}/query"),  # PostHog, which people also host themselves.
    KnownRead(None, rf"/services(NS/{_SEG}/{_SEG})?/search/(v2/)?jobs(/export)?", "splunk"),
    KnownRead(r"api\.airtable\.com", rf"/v0/{_SEG}/{_SEG}/listRecords"),
    KnownRead(r"([\w-]+\.)?mixpanel\.com", r"(/api)?/(query|2\.0)/jql"),
    KnownRead(None, r"(/[^/]+)*/rest/api/(\d|latest)/(search(/jql)?|jql/parse|issue/bulkfetch)"),
    KnownRead(r"(content|api)\.dropboxapi\.com",
              r"/2/(files/(download|download_zip|export|list_folder/continue|get_thumbnail(_v2)?|get_preview"
              r"|search/continue_v2)|users/get_\w+|sharing/(list|get)_\w+(/continue)?)"),
    KnownRead(r"api\.plaid\.com|(sandbox|production)\.plaid\.com", rf"(/{_SEG})+/(get|sync)"),
    KnownRead(r"googleads\.googleapis\.com", rf"/{_VERSION}/customers/{_SEG}/googleAds:search(Stream)?"),
    KnownRead(r"(www|searchconsole)\.googleapis\.com", rf"/webmasters/v3/sites/{_SEG}/searchAnalytics/query"),
    KnownRead(r"sheets\.googleapis\.com", rf"/v4/spreadsheets/{_SEG}(/values)?:(batchGet|get)ByDataFilter"),
    KnownRead(r"firestore\.googleapis\.com", r"/v1\w*/.+:(runQuery|runAggregationQuery|batchGet|listCollectionIds)"),
    KnownRead(r"api\.datadoghq\.\w+|api\.(us\d|ap\d)\.datadoghq\.com",
              r"/api/v\d/(query/(timeseries|scalar)|\w+/analytics/aggregate|logs-queries/list|metrics/query)"),
    KnownRead(r"www\.googleapis\.com", r"/calendar/v3/freeBusy"),
    KnownRead(r"analyticsdata\.googleapis\.com",
              rf"/v1\w*/properties/{_SEG}:(runReport|batchRunReports|runPivotReport|runRealtimeReport)"),
    KnownRead(r"(www|bigquery)\.googleapis\.com", rf"/bigquery/v2/projects/{_SEG}/jobs", "bigquery"),
    KnownRead(r"(www|bigquery)\.googleapis\.com", rf"/bigquery/v2/projects/{_SEG}/queries", "sql"),
    KnownRead(r"([\w-]+\.)+snowflakecomputing\.com", r"/queries/v1/query-request", "sql"),
    KnownRead(r"([\w-]+\.)+snowflakecomputing\.com", r"/session/(v1/login-request|token-request|heartbeat)"),
    KnownRead(r"logging\.googleapis\.com", r"/v2/entries:list"),
    # A model's answer changes nothing the user owns.
    KnownRead(None, r"(/[^/]+)*/chat/completions"),
    KnownRead(r"api\.openai\.com", r"/v1/(chat/completions|completions|responses|embeddings|moderations)"),
    KnownRead(r"api\.anthropic\.com", r"/v1/messages(/count_tokens)?"),
    KnownRead(r"openrouter\.ai", r"/api/v1/(chat/completions|completions|responses|embeddings)"),
    KnownRead(r"api\.(groq\.com/openai|mistral\.ai|cohere\.com|cohere\.ai|deepseek\.com|x\.ai)",
              r"(/openai)?/v\d/(chat/completions|chat|embeddings|embed|rerank)"),
    KnownRead(r"generativelanguage\.googleapis\.com",
              rf"/v1\w*/models/{_SEG}:(generateContent|streamGenerateContent|embedContent|batchEmbedContents|countTokens)"),
    KnownRead(r"bedrock-runtime(-fips)?\.[\w-]+\.amazonaws\.com",
              rf"/model/{_SEG}/(invoke|converse)(-stream|-with-response-stream)?"),
    # The sign-in a read needs first.
    KnownRead(r"api\.hubapi\.com", r"/oauth/v\d/token"),
    KnownRead(r"api\.notion\.com", r"/v1/oauth/token"),
    KnownRead(r"(login|test)\.salesforce\.com", rf"/services/(oauth2/token|Soap/[uc]/{_SEG}(/{_SEG})?)"),
    KnownRead(None, r"(/[^/]+)*/(oauth2?|connect)(/v\d(\.\d)?)?/(access_)?token"),
    KnownRead(None, r"(/[^/]+)*/(sessions?|login|log-in|log_in|signin|sign-in|sign_in|token|authenticate|auth)", "signin"),
    KnownRead(r"(oauth2|accounts)\.googleapis\.com", r"/token"),
    KnownRead(r"oidc\.[\w-]+\.amazonaws\.com(\.cn)?", r"/token"),
    # Elasticsearch and OpenSearch, vector stores, and a last path segment that names a search.
    KnownRead(None, r"(/[^/]+)*/(_search|_msearch|_count|_mget|_field_caps|_async_search|_validate/query|_analyze|_rank_eval"
                    r"|_knn_search|_(m?search|render)/template|_search/scroll|_m?termvectors(/[^/]+)?|_explain/[^/]+"
                    r"|_eql/search|_ingest/pipeline(/[^/]+)?/_simulate)"),
    KnownRead(None, r"(/[^/]+)*/points/((search|query|scroll|count|recommend|discover|facet)(/(batch|groups))?)"),
    KnownRead(None, r"(/[^/]+)*/collections/[^/]+/(get|query|count)"),
    KnownRead(None, r"(/[^/]+)*/v2/vectordb/\w+/(list|describe|has|get\w*|query|search|hybrid_search)"),
    KnownRead(None, r"(/[^/]+)*/search"),
    # What an answer is worked out from, and nothing is kept: models, translation, maps, a page's text.
    KnownRead(None, r"(/[^/]+)*/(embeddings|embed|rerank|moderations|translate|detect-language|tokenize|transcriptions"
                    r"|autocomplete|suggest|geocode|lookup|estimate|validate|scrape|batch_get|batchGet|bulk_get)"),
    KnownRead(None, rf"(/{_SEG})*/openai/deployments/{_SEG}/(completions|responses|images/generations)"),
    KnownRead(r"([\w-]+\.)*googleapis\.com",
              r"/.+:(search\w*|query|getIamPolicy|testIamPermissions|lookup|compute\w+|batchGet\w*|annotate|recognize|translateText|detectLanguage|analyze\w+"
              r"|synthesize|predict|rawPredict|streamRawPredict|generateContent|countTokens)"),
    KnownRead(None, r"(/[^/]+)*/(list|filter|find|count|aggregate)", "unnamed"),
    KnownRead(r"(overpass[\w-]*|[\w-]+\.overpass-api|overpass-api)(\.[\w-]+)+", r"/api/interpreter"),
    KnownRead(None, r"(/[^/]+)*/sparql", "query"),
    KnownRead(None, r"(/[^/]+)*/(describe_index_stats|vectors/fetch|batch/read)"),
    KnownRead(None, r"/1/indexes/([^/]+/(query|queries)|\*/objects)"),
    # Prometheus and what speaks its API, Grafana's data sources, and Loki.
    KnownRead(None, r"(/[^/]+)*/api/v\d/(query|query_range|query_exemplars|series|labels|format_query)", "query"),
    KnownRead(None, r"(/[^/]+)*/api/ds/query", "query"),
    # A saved question or chart that Metabase, Redash, Superset or Looker runs again, and a package's known flaws.
    KnownRead(None, r"(/[^/]+)*/api/(card|dashboard/[^/]+/dashcard/[^/]+/card)/[^/]+/query(/(json|csv|xlsx))?"),
    KnownRead(None, r"(/[^/]+)*/api/queries/\d+/results"),
    KnownRead(None, r"(/[^/]+)*/api/v1/chart/data"),
    KnownRead(None, r"(/[^/]+)*/api/\d\.\d/queries/(\d+/)?run(/\w+)?"),
    KnownRead(r"api\.osv\.dev", r"/v1/query(batch)?"),
    KnownRead(r"registry\.npmjs\.org", r"/-/npm/v1/security/(audits(/quick)?|advisories/bulk)"),
    KnownRead(r"management\.azure\.com", r"(/[^/]+)*/Microsoft\.ResourceGraph/resources"),
    KnownRead(r"graph\.microsoft\.com",
              r"/[^/]+(/[^/]+)*/(getSchedule|findMeetingTimes|check\w+Groups|getMember\w+|getByIds|search/query)"),
    # SQL or GraphQL sent as text: a read only while the text is there and changes nothing.
    KnownRead(None, r"(/[^/]+)*/graphql(\.json)?", "graphql"),
    KnownRead(None, r"(/[^/]+)*/(statements?|queries|sql|execute|query_results)", "sql"),
    KnownRead(None, r"(/[^/]+)*/api/dataset(/(csv|json|xlsx))?", "sql"),
    KnownRead(None, r"(/[^/]+)*/query", "query"),
    KnownRead(None, r"(/[^/]+)*/mcp", "mcp"),
)

#: The paths of a model provider at the address the user's own setting gives.
_MODEL_PATHS = re.compile(r"(/[^/]+)*/(completions|responses|embeddings|moderations|messages|count_tokens|rerank)")

#: Slack's API writes by GET too, so a call is judged by its method's name.
_SLACK_HOSTS = frozenset({"slack.com", "www.slack.com"})
_SLACK_READS = re.compile(
    r"(\w+\.)*(list|info|history|replies|members|get|test|lookupByEmail|getPresence|getPermalink|conversations"
    r"|identity|counts|userInfo)|search\.\w+"
)

#: The MCP requests that change nothing on the server.
_MCP_READS = frozenset({
    "initialize", "notifications/initialized", "ping", "tools/list", "resources/list", "resources/read",
    "resources/templates/list", "prompts/list", "prompts/get", "completion/complete",
})

#: The methods of a JSON-RPC server that only look: a chain's node, and a name that starts or ends as a read does.
#: Never `call` alone, which hands the server another method to run.
_RPC_READS = re.compile(
    r"(eth|net|web3|trace|debug|zks|bor)_(get\w+|call|blockNumber|chainId|estimateGas|gasPrice|feeHistory|syncing|version"
    r"|clientVersion|maxPriorityFeePerGas|accounts)|get[A-Z]\w*|get(block|raw|tx|mempool|network|chain|balance)\w*"
    r"|(\w+\.)+(get|list|search|query|describe)|system\.listMethods"
)

#: The operations of an AWS service that names one in the request: a read by its first word.
_AWS_HOST = re.compile(r"([\w-]+\.)+amazonaws\.com(\.cn)?")
_AWS_READS = re.compile(
    r"(Get|List|Describe|Query|Scan|BatchGet|BatchDescribe|TransactGet|Head|Search|Select|Lookup|Filter|StartQuery"
    r"|Discover|Estimate|Simulate|Validate|Test|Assume|Decode|Preview)[A-Z]?\w*"
)

#: A method named in the address, as `sendMessage` is, that changes something whatever the HTTP method.
_ACTS_ON_GET = re.compile(
    r"(send|post|create|delete|remove|update|edit|publish|trigger|cancel|approve|reject|ban|unban|kick|pin|unpin"
    r"|forward|restart|stop|set|add|invite|revoke|leave)[A-Z]\w*|(send|delete|trigger|publish|unsubscribe|restart)"
)

#: Addresses that start something on a plain `GET`: a build, a deploy, an automation, or a job's own report that it ran.
_STARTS_ON_GET: tuple[tuple[str | None, str], ...] = (
    (None, r"(/[^/]+)*/job/.+/(build|buildWithParameters|polling|enable|disable|doDelete)"),
    (r"api\.render\.com", r"/deploy/.+"),
    (r"api\.vercel\.com", r"/v1/integrations/deploy/.+"),
    (r"maker\.ifttt\.com", r"/trigger/.+"),
    (r"hooks\.zapier\.com|hook(\.[\w-]+)?\.make\.com|hc-ping\.com|cronitor\.link", r"/.+"),
    (None, r"(/[^/]+)*/webhook(-test)?/[^/]+"),
    (None, r"/ping/[0-9a-f]{8}-[0-9a-f-]{27}(/\w+)?"),
)

#: What a request that creates a saved query, view or alert names it by. Running one has no name.
_NAMES_A_RECORD = frozenset({"name", "title", "display_name", "displayName", "description"})
_SQL_FIELDS = ("statement", "sql", "query", "sqlText", "q")
#: What a sign-in's body holds and no record's does.
_SIGNS_IN = frozenset({"password", "client_secret", "refresh_token", "grant_type"})
#: The fields of a GraphQL request, whatever its address.
_GRAPHQL_FIELDS = frozenset({"query", "variables", "operationName", "extensions"})
_GRAPHQL_LEAD = re.compile(r"\s*(#[^\n]*\n\s*)*(query\b|fragment\b|\{)")
_SQL_LEAD = re.compile(
    r"\s*(?:--[^\n]*(?:\n\s*|$)|/\*.*?\*/\s*|\(\s*)*"
    r"(select|with|show|describe|desc|explain|values|table)\b", re.I | re.S,
)
_SQL_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|--[^\n]*|/\*.*?\*/", re.S)
#: The words that write in the middle of a statement that starts as a read: `WITH ... INSERT`, `SELECT ... INTO`.
_SQL_WRITES = re.compile(r"\b(insert|update|delete|merge|into|truncate|drop|alter|create)\b", re.I)


def sql_only_reads(text: str) -> bool:
    """Whether SQL sent as text surely changes nothing: every statement
    starts as a read does, and none holds a word that writes outside its
    quotes and comments. `SELECT ... FOR UPDATE`, which only locks, reads as
    a write, so it asks."""
    bare = _SQL_QUOTED.sub(" x ", text)
    statements = [s for s in bare.split(";") if s.strip()]
    return bool(statements) and all(_SQL_LEAD.match(s) and not _SQL_WRITES.search(s) for s in statements)


#: A GraphQL document's block strings, where only `\\"""` is escaped, its strings and its comments.
_GRAPHQL_QUOTED = re.compile(r'"""(?:\\"""|(?!""")[\s\S])*+(""")?|"(?!"")(?:[^"\\\r\n]|\\.)*+(")?|#[^\r\n]*')


def graphql_only_reads(text: str) -> bool:
    """Whether a GraphQL document's text is there and holds no mutation or
    subscription. A document the code picks whole when it runs isn't there,
    and one whose quotes don't pair can't be read."""
    bare = _GRAPHQL_QUOTED.sub(lambda m: " " if m.group(1) or m.group(2) or m.group()[0] == "#" else '"', text)
    return bool(bare.strip()) and '"' not in bare and not bare.lstrip().startswith(HOLE) and not re.search(
        r"\b(mutation|subscription)\b", bare
    )


#: What a Splunk search changes or sends something with.
_SPLUNK_WRITES = re.compile(
    r"\|\s*(collect|mcollect|meventcollect|tscollect|summaryindex|delete|output\w+|send\w+|script|run\w*|map|dump|rest|dbx\w+)\b", re.I)


def _body_reads(test: BodyTest, body: BodyFields | None) -> bool:
    if test == "any":
        return True
    if body is None:
        return False
    if test == "signin":
        return bool(_SIGNS_IN & set(body))
    if test == "splunk":
        search = body.get("search")
        return isinstance(search, str) and HOLE not in search and _SPLUNK_WRITES.search(search) is None
    if test == "unnamed":
        return not _NAMES_A_RECORD & set(body)
    if test == "graphql":
        query = body.get("query")
        return isinstance(query, str) and graphql_only_reads(query)
    if test == "mcp":
        method = body.get("method")
        return isinstance(method, str) and method in _MCP_READS
    if test == "bigquery":
        configuration = body.get("configuration")
        job = configuration.get("query") if isinstance(configuration, Mapping) else None
        return isinstance(job, Mapping) and _body_reads("sql", job)
    if _NAMES_A_RECORD & set(body):
        return False
    # Metabase holds the statement one level down: `{"native": {"query": "select ..."}}`.
    native = body.get("native")
    held = native if isinstance(native, Mapping) else body
    said = [held[name] for name in _SQL_FIELDS if name in held]
    if test == "query":
        # A metrics query or a vector is no SQL, so what counts is that no text in it writes.
        return all(isinstance(text, str) and _query_reads(text) for text in said)
    return bool(said) and all(isinstance(text, str) and sql_only_reads(text) for text in said)


def _query_reads(text: str) -> bool:
    """Whether a query in any language holds no word that writes, and starts with text the caller could read."""
    bare = _SQL_QUOTED.sub(" x ", text)
    return not bare.lstrip().startswith(HOLE) and not _SQL_WRITES.search(bare)


def _is_rpc_read(body: BodyFields | None) -> bool:
    """Whether a body is a JSON-RPC request whose method only looks, which a server takes at any address."""
    method = body.get("method") if body and "jsonrpc" in body else None
    return isinstance(method, str) and _RPC_READS.fullmatch(method) is not None


def _is_graphql_read(body: BodyFields | None) -> bool:
    """Whether a body is a GraphQL request that only reads, which some services take at a plain address."""
    if not body or not set(body) <= _GRAPHQL_FIELDS:
        return False
    query = body.get("query")
    return isinstance(query, str) and _GRAPHQL_LEAD.match(query) is not None and graphql_only_reads(query)


#: Where a cloud machine asks who it is. It hands out a token by PUT and changes nothing.
_MACHINE_METADATA = "169.254.169.254"


def is_this_computer(host: str) -> bool:
    """Whether a host name or address is this computer's own."""
    name = host.rstrip(".").lower()
    if name in ("localhost", _MACHINE_METADATA) or name.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def aws_operation_reads(name: str) -> bool:
    """Whether an AWS operation (`DescribeJobs`) only reads, by its first word."""
    return _AWS_READS.fullmatch(name) is not None


def slack_method_reads(name: str) -> bool:
    """Whether a method of Slack's API (`conversations.history`) only reads."""
    return _SLACK_READS.fullmatch(name) is not None


def _aws_reads(host: str, operation: str | None, body: BodyFields | None) -> bool:
    """Whether a request to an AWS service names an operation that reads: in
    its `X-Amz-Target` header (`operation`), or in its form's `Action`."""
    if not _AWS_HOST.fullmatch(host):
        return False
    action = operation.rpartition(".")[2] if operation else None
    if action is None and body is not None:
        given = body.get("Action")
        action = given if isinstance(given, str) else None
    return action is not None and aws_operation_reads(action)


def request_only_reads(
    method: str, url: str, *, body: BodyFields | None = None, text: str | None = None, operation: str | None = None,
    model_provider: bool = False,
) -> bool:
    """Whether a request surely changes nothing outside this computer.

    `url` is absolute, with `HOLE` where the code picks a part. The host is
    read as an HTTP client reads it, so `http://localhost:80@example.com/`
    is example.com. A request to this computer itself is free: what a local
    server does with it is that server's own send. `text` is the body as
    text, for a server that takes a bare SQL statement. `operation` is the
    request's `X-Amz-Target` header, and `model_provider` whether the address
    is the one the user's own setting gives for their model provider."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    if HOLE not in host and is_this_computer(host):
        return True
    path = parts.path.rstrip("/") or "/"
    if host in _SLACK_HOSTS and path.startswith("/api/"):
        return slack_method_reads(path[len("/api/"):])
    if method.upper() in SAFE_METHODS:
        starts = any((of is None or re.fullmatch(of, host)) and re.fullmatch(where, path) for of, where in _STARTS_ON_GET)
        return _ACTS_ON_GET.fullmatch(path.rpartition("/")[2]) is None and not starts
    if method.upper() != "POST":
        return False
    asked = dict(parse_qsl(parts.query))
    if any(name in asked and not sql_only_reads(asked[name]) for name in _SQL_FIELDS):
        return False
    if _is_graphql_read(body) or _is_rpc_read(body):
        return True
    if text is not None and re.search(r"\bfrom\b", text, re.I) and sql_only_reads(text):
        return True
    if _aws_reads(host, operation, body) or model_provider and _MODEL_PATHS.fullmatch(path):
        return True
    return any(
        (known.host is None or re.fullmatch(known.host, host) is not None)
        and re.fullmatch(known.path, path) is not None
        and _body_reads(known.body, body)
        for known in KNOWN_READS
    )
