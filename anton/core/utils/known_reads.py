"""Which requests only read, though their method could also write.

Two callers judge a request by this one table: the check that reads a step's
code before it runs (`outside_sends`), and the guard inside the scratchpad's
own process that sees the request as it leaves (`send_guard`). The scratchpad
may run another Python than anton's, with none of anton's packages, so this
module uses the standard library alone and runs on Python 3.9.

A request that isn't known to read counts as a write. A new entry in
`KNOWN_READS` frees a request in both callers. It names the hosts it is for,
or, for a service people host themselves, a path only that service has, and
what the body must hold where the same path also writes. It needs a test of a
request it frees beside one it must not.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union
from urllib.parse import parse_qsl, urlsplit

from anton.core.utils.acting_address import address_acts

#: Stands for a part of an address or a body the code picks when it runs.
HOLE = "\x02"

#: The last two are WebDAV's, by which a calendar or a file server lists what it has.
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PROPFIND", "REPORT"})

#: What a request's body holds, as far as the caller could read it: each field
#: with its text (`HOLE` where the code picks a part), its own fields, a list
#: of either, or None where the caller couldn't read it.
BodyValue = Union[str, None, "Mapping[str, BodyValue]", "Sequence[BodyValue]"]
BodyFields = Mapping[str, BodyValue]

BodyTest = Literal[
    "any", "graphql", "sql", "query", "metrics", "series", "sparql", "bigquery", "documents", "mcp", "unnamed", "search",
    "computed", "page", "signin", "splunk", "ids", "batch",
]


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
              r"/2/(files/(download|download_zip|export|list_folder(/(continue|get_latest_cursor))?|list_revisions|get_\w+"
              r"|search(_v2|/continue_v2)?)|users/get_\w+|sharing/(list|get)_\w+(/continue)?)"),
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
    KnownRead(None, r"(/[^/]+)*/v\d/(completions|responses)|/api/(generate|chat|embed)", "computed"),  # vLLM and Ollama.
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
    KnownRead(None, r"(/[^/]+)*/collections/[^/]+/points", "ids"),  # Qdrant, which stores points there by PUT.
    KnownRead(None, r"(/[^/]+)*/collections/[^/]+/(get|query|count)"),
    KnownRead(None, r"(/[^/]+)*/v2/vectordb/\w+/(list|describe|has|get\w*|query|search|hybrid_search)"),
    KnownRead(None, r"(/[^/]+)*/(search|multi_search|autocomplete|geocode|lookup|batch_get|batchGet|bulk_get)", "search"),
    KnownRead(None, r"/[^/_]+/(_find|_all_docs|_bulk_get|_changes|_design/[^/]+/_view/[^/]+)", "search"),  # CouchDB.
    # What an answer is worked out from, and nothing is kept: models, translation, speech, a page's text.
    KnownRead(None, r"(/[^/]+)*/(embeddings|embed|rerank|translate|detect-language|tokenize)", "computed"),
    KnownRead(None, r"(/[^/]+)*/v\d/audio/(transcriptions|translations)"),
    KnownRead(None, r"(/[^/]+)*/scrape", "page"),
    KnownRead(r"api\.firecrawl\.dev", r"/v\d/(scrape|search|map)"),
    KnownRead(r"api(-free)?\.deepl\.com|api[\w.-]*\.cognitive\.microsofttranslator\.com", r"(/v\d)?/(translate|detect|breaksentence)"),
    KnownRead(r"translation\.googleapis\.com", r"/language/translate/v2(/detect)?"),
    KnownRead(r"api\.elevenlabs\.io", rf"/v1/text-to-speech/{_SEG}(/stream)?"),
    KnownRead(r"api\.deepgram\.com", r"/v1/(listen|speak|read)"),
    KnownRead(r"(api-inference|router)\.huggingface\.co", r"/.+", "computed"),
    KnownRead(r"api\.exa\.ai", r"/(search|contents|findSimilar|answer)"),
    KnownRead(r"api\.tavily\.com", r"/(search|extract|crawl|map)"),
    KnownRead(r"api\.crunchbase\.com", r"/(api/)?v4/searches/\w+"),
    KnownRead(r"api\.bls\.gov", r"/publicAPI/v\d/timeseries/data"),
    KnownRead(r"eutils\.ncbi\.nlm\.nih\.gov", r"/entrez/eutils/\w+\.fcgi"),
    KnownRead(r"api\.github\.com", r"/markdown(/raw)?"),
    KnownRead(r"api\.telegram\.org", rf"/bot{_SEG}/get\w+"),
    KnownRead(r"([\w-]+\.)*posthog\.com", r"/(flags|decide)"),  # Which features a user has.
    KnownRead(None, r"/dns-query"),  # A name lookup by HTTPS.
    KnownRead(r"google\.serper\.dev", r"/\w+"),
    KnownRead(r"api\.climatiq\.io", r"(/[^/]+)*/estimate"),
    KnownRead(r"api\.gong\.io", r"/v2/calls/(extensive|transcript)"),
    KnownRead(r"api\.powerbi\.com", r"(/[^/]+)*/executeQueries"),
    KnownRead(r"validator\.w3\.org", r"/nu"),
    KnownRead(None, rf"(/{_SEG})*/openai/deployments/{_SEG}/(completions|responses|images/generations|audio/\w+)"),
    KnownRead(r"([\w-]+\.)*googleapis\.com",
              r"/.+:(search\w*|query|getIamPolicy|testIamPermissions|lookup|compute\w+|batchGet\w*|annotate|recognize|translateText|detectLanguage|analyze\w+"
              r"|synthesize|predict|rawPredict|streamRawPredict|generateContent|countTokens|autocomplete|validateAddress)"),
    KnownRead(None, r"(/[^/]+)*/(list|filter|find|count|aggregate)", "unnamed"),
    KnownRead(r"(overpass[\w-]*|[\w-]+\.overpass-api|overpass-api)(\.[\w-]+)+", r"/api/interpreter"),
    KnownRead(None, r"(/[^/]+)*/sparql", "sparql"),
    KnownRead(r"[\w-]+\.documents\.azure\.com", rf"/dbs/{_SEG}/colls/{_SEG}/docs", "documents"),
    # A database function that PostgREST serves, by what its name says.
    KnownRead(None, r"(/rest/v1)?/rpc/(get|list|search|find|match|count|fetch|lookup|query)(_\w+)?"),
    KnownRead(None, r"(/[^/]+)*/(describe_index_stats|vectors/fetch|batch/read)"),
    KnownRead(None, r"/1/indexes/([^/]+/(query|queries|browse)|\*/objects)"),
    # Prometheus and what speaks its API, Grafana's data sources, and Loki.
    KnownRead(None, r"(/[^/]+)*/api/v\d/(query|query_range|query_exemplars|format_query)", "metrics"),
    KnownRead(None, r"(/[^/]+)*/api/v\d/(series|labels)", "series"),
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
              r"/[^/]+(/[^/]+)*/(getSchedule|findMeetingTimes|check\w+Groups|getMember\w+|getByIds|search/query|runHuntingQuery)"),
    KnownRead(r"graph\.microsoft\.com", r"/[^/]+/\$batch", "batch"),
    # SQL or GraphQL sent as text: a read only while the text is there and changes nothing. Zoho's language only selects.
    KnownRead(r"www\.zohoapis\.(com|eu|in|jp|sa|ca|com\.au|com\.cn)", r"/crm/v\d(\.\d)?/coql"),
    KnownRead(r"[\w-]+\.suitetalk\.api\.netsuite\.com", r"/services/rest/query/v\d/suiteql", "sql"),
    KnownRead(None, r"(/[^/]+)*/graphql(\.json)?", "graphql"),
    KnownRead(None, r"(/[^/]+)*/(statements?|queries|sql|execute|query_results)", "sql"),
    KnownRead(None, r"(/[^/]+)*/api/dataset(/(csv|json|xlsx))?", "sql"),
    KnownRead(None, r"(/[^/]+)*/query", "query"),
    KnownRead(None, r"(/[^/]+)*/mcp", "mcp"),
    KnownRead(None, r"/api/\d+\.\d+/auth/(signin|signout)"),  # Tableau.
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
    r"|(\w+\.)+(get|list|search|query|describe)([A-Z_]\w*)?|system\.listMethods"
)
#: What Odoo's `execute_kw` reads a model's records with, whichever way the call travels.
_RECORD_READS = re.compile(
    r"search(_read|_count|_fetch)?|read(_group)?|fields_get|name_(get|search)|default_get|check_access_rights|get_\w+"
)
_XML_RPC_METHOD = re.compile(r"<methodName>\s*([\w.]+)\s*</methodName>")
_XML_RPC_TEXT = re.compile(r"<string>([^<]*)</string>")
#: The operation a SOAP message asks for, its body's first element, and those that look something up by their first word.
_SOAP_OPERATION = re.compile(r"<(?:[\w.-]+:)?Body\b[^<>]*>\s*<(?:[\w.-]+:)?([\w.-]+)")
_SOAP_READS = re.compile(
    r"(?i:get|list|find|query|search|read|retrieve|describe|resolve|expand|lookup|count|login|logon|authenticate)(?![a-z])[\w.-]*"
    r"|SyncFolder(Items|Hierarchy)"
)

#: The operations of an AWS service that names one in the request: a read by its first word. An operation that only
#: tries something out is named whole, since `TestFailover` fails a live cluster over.
_AWS_HOST = re.compile(r"([\w-]+\.)+amazonaws\.com(\.cn)?")
_AWS_READS = re.compile(
    r"(Get|List|Describe|Query|Scan|BatchGet|BatchDescribe|TransactGet|Head|Search|Select|Lookup|Filter|Discover|Estimate"
    r"|Simulate|Validate|Assume|Decode|Preview|AdminGet|AdminList|Detect|BatchDetect|Analyze|Classify|Infer|Translate|Count"
    r"|Calculate|Resolve(?!Case)|GenerateDataKey|Retrieve(?!Tape)|Is(?=[A-Z])|Check(?=[A-Z])(?!In[A-Z]))[A-Z]?\w*"
    r"|StartQuery|StartLiveTail|(Admin)?InitiateAuth|(De|En)crypt(Data)?|Verify(Mac)?|GenerateMac|GenerateRandom|GenerateDbAuthToken"
    r"|SynthesizeSpeech|CompareFaces|RecognizeCelebrities|Rerank|ContainsPiiEntities|EvaluateExpression|DownloadD[Bb]LogFilePortion|ViewBilling"
    r"|Test(EventPattern|MetricFilter|D(NS|ns)Answer|Function|Render(Email)?Template|CustomDataIdentifier|Transformer|Mapping|Parsing|Conversion)"
)
#: The operations that run a statement they are given, and the fields that hold it: Athena, Timestream, Redshift, Aurora
#: and DynamoDB. CloudWatch Logs' `queryString` only searches logs.
_AWS_RUNS = frozenset({"StartQueryExecution", "ExecuteStatement", "BatchExecuteStatement", "ExecuteTransaction"})
_AWS_STATEMENTS = ("QueryString", "Sql", "Sqls", "sql", "Statement")

#: What a request that creates a saved query, view or alert names it by. Running one has no name.
_NAMES_A_RECORD = frozenset({"name", "title", "display_name", "displayName", "description"})
_SQL_FIELDS = ("statement", "sql", "query", "sqlText", "q")
#: The same for a query in any language, of which some services take several under `queries`.
_QUERY_FIELDS = (*_SQL_FIELDS, "csl", "expr", "rawSql", "rawQuery")
#: Where a server takes a bare statement as the whole body, or in the address: ClickHouse at its root.
_TAKES_SQL = re.compile(r"/|(/[^/]+)*/(sql|query|queries|statements?|execute)")
#: What tells a statement from a message of plain text that starts with the same word: "Show the plan to Ana".
_SURELY_SQL = re.compile(
    r"\bfrom\b|\A\s*(?:select\s+(?:\w+\([^()]*\)|[\d.]+|'[^']*')|show\s+(?:tables|databases))\s*(?:[,;]|(?:as|like|format)\b|\Z)", re.I)
#: What a request holds that a model works an answer out from.
_COMPUTED_FROM = frozenset({
    "input", "inputs", "text", "texts", "q", "prompt", "messages", "content", "contents", "documents", "sentences", "model",
})
#: What a sign-in's body holds and no record's does.
_SIGNS_IN = frozenset({"password", "client_secret", "refresh_token", "grant_type"})
#: The fields of a GraphQL request, whatever its address.
_GRAPHQL_FIELDS = frozenset({"query", "variables", "operationName", "extensions"})
_GRAPHQL_LEAD = re.compile(r"\s*(#[^\n]*\n\s*)*(query\b|fragment\b|\{)")
_SQL_LEAD = re.compile(
    r"\s*(?:--[^\n]*(?:\n\s*|$)|/\*.*?\*/\s*|\(\s*)*"
    r"(select|with|show|describe|desc|explain|values|table)\b", re.I | re.S,
)
_SQL_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|--[^\n]*|/\*.*?(?:\*/|\Z)", re.S)
#: The words that write in the middle of a statement that starts as a read: `WITH ... INSERT`, `SELECT ... INTO`.
_SQL_WRITES = re.compile(r"\b(insert|update|delete|merge|into|truncate|drop|alter|create)\b", re.I)
#: What else changes something where a query in any language starts, and Kusto's commands, which start with a dot.
#: Only there: `SELECT call, export FROM jobs` and `sum by (set) (up)` read.
_QUERY_STARTS_A_WRITE = re.compile(
    r"(?:\A|;)\s*(?:(?:grant|revoke|call|set|unload|export|kill|exec|execute|copy|load|optimize|vacuum|refresh|replace|rename"
    r"|attach|detach|import|put|remove|upsert|undrop|msck|repair|purge|clear|reset)\b|\.(?!show\b)\w)", re.I,
)
#: A Flux pipe's end that stores or posts what it read.
_FLUX_WRITES = re.compile(r"\|>\s*(?:\w+\.)?(?:to|wideTo)\s*\(|\bhttp\.post\s*\(")
#: Cypher and AQL walk what they find, then change it in the same statement.
_WALKS = re.compile(r"\bmatch\s*\(|\bfor\s+\w+\s+in\b", re.I)
_CHANGES_WHAT_IT_WALKS = re.compile(r"\b(set|remove|upsert|replace)\s+[\w{]", re.I)
_SPARQL_LEAD = re.compile(r"\s*(?:(?:prefix\s+[\w.-]*:|base)\s*<[^<>]*>\s*)*(select|ask|construct|describe)\b", re.I)


def sql_only_reads(text: str) -> bool:
    """Whether SQL sent as text surely changes nothing: every statement
    starts as a read does, and none holds a word that writes outside its
    quotes and comments. `SELECT ... FOR UPDATE`, which only locks, reads as
    a write, so it asks."""
    bare = _SQL_QUOTED.sub(" x ", text)
    statements = [s for s in bare.split(";") if s.strip()]
    return bool(statements) and all(_SQL_LEAD.match(s) and not _SQL_WRITES.search(s) for s in statements)


#: A GraphQL document's block strings, where only `\\"""` is escaped, its strings and its comments.
_GRAPHQL_QUOTED = re.compile(r'"""(?:[^"\\]+|\\"""|\\|"(?!""))*(""")?|"(?!"")(?:[^"\\\r\n]+|\\.)*(")?|#[^\r\n]*')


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


def _names_a_record(body: BodyFields) -> bool:
    return bool(_NAMES_A_RECORD & set(body)) or "attributes" in body


def _body_reads(test: BodyTest, body: BodyFields | None, *, text: str | None = None) -> bool:
    if test == "any":
        return True
    if test in ("search", "computed", "page"):
        # The address says that it looks something up, so a body the caller couldn't read is taken for one that does.
        holds = {"search": True, "computed": body and _COMPUTED_FROM & set(body), "page": body and "url" in body}[test]
        return body is None or bool(holds) and not _names_a_record(body)
    if test == "sparql" and body is None:
        return text is not None and _sparql_reads(text)
    if body is None:
        return False
    if test == "signin":
        return bool(_SIGNS_IN & set(body))
    if test == "splunk":
        search = body.get("search")
        return isinstance(search, str) and HOLE not in search and _SPLUNK_WRITES.search(search) is None
    if test == "unnamed":
        return not _names_a_record(body)
    if test == "ids":
        return "ids" in body
    if test == "batch":
        asked = body.get("requests")
        return isinstance(asked, (list, tuple)) and bool(asked) and all(
            isinstance(one, Mapping) and one.get("method") == "GET" for one in asked)
    if test == "graphql":
        query = body.get("query")
        return isinstance(query, str) and graphql_only_reads(query)
    if test == "sparql":
        query = body.get("query")
        return "update" not in body and isinstance(query, str) and _sparql_reads(query)
    if test == "series":
        return bool({"match[]", "start", "end"} & set(body)) and "series" not in body
    if test == "documents":
        query = body.get("query")
        return set(body) <= {"query", "parameters"} and isinstance(query, str) and sql_only_reads(query)
    if test == "mcp":
        method = body.get("method")
        return isinstance(method, str) and method in _MCP_READS
    if test == "bigquery":
        configuration = body.get("configuration")
        job = configuration.get("query") if isinstance(configuration, Mapping) else None
        # A job with a table for its result writes that table, whatever its statement says.
        return isinstance(job, Mapping) and "destinationTable" not in job and _body_reads("sql", job)
    if _names_a_record(body):
        return False
    # Metabase holds the statement one level down: `{"native": {"query": "select ..."}}`.
    native = body.get("native")
    held = native if isinstance(native, Mapping) else body
    if test == "sql":
        said = [held[name] for name in _SQL_FIELDS if name in held]
        return bool(said) and all(isinstance(text, str) and sql_only_reads(text) for text in said)
    # Grafana takes several queries at once: `{"queries": [{"rawSql": "select ..."}]}`.
    several = body.get("queries", ())
    if not isinstance(several, (list, tuple)):
        return False
    said = [one[name] for one in (held, *several) if isinstance(one, Mapping) for name in _QUERY_FIELDS if name in one]
    if "update" in body or test == "metrics" and not said:
        return False
    # A metrics query or a vector is no SQL, so what counts is that no text in it writes.
    return all(isinstance(text, str) and _query_reads(text) for text in said)


def _query_reads(text: str) -> bool:
    """Whether a query in any language holds nothing that writes, and starts with text the caller could read."""
    bare = _SQL_QUOTED.sub(" x ", text)
    return not (
        bare.lstrip().startswith(HOLE) or _SQL_WRITES.search(bare) or _QUERY_STARTS_A_WRITE.search(bare)
        or _FLUX_WRITES.search(bare) or _WALKS.search(bare) and _CHANGES_WHAT_IT_WALKS.search(bare)
    )


def _sparql_reads(text: str) -> bool:
    return _SPARQL_LEAD.match(text) is not None and _query_reads(text)


def _is_rpc_read(body: BodyFields | None) -> bool:
    """Whether a body is a JSON-RPC request whose method only looks, which a server takes at any address."""
    if not body or "jsonrpc" not in body:
        return False
    method, params = body.get("method"), body.get("params")
    if method == "call" and isinstance(params, Mapping):
        # Odoo hands on the method to run: beside its model, or after the login in a list of arguments.
        method, args = params.get("method"), params.get("args")
        if "model" not in params:
            if params.get("service") == "common":
                return True
            method = args[4] if isinstance(args, (list, tuple)) and len(args) > 4 else None
        return isinstance(method, str) and _RECORD_READS.fullmatch(method) is not None
    return isinstance(method, str) and _RPC_READS.fullmatch(method) is not None


def _is_xml_read(text: str) -> bool:
    """Whether a body is a SOAP or XML-RPC message whose operation only looks something up."""
    asked = _XML_RPC_METHOD.search(text)
    if asked is not None:
        if asked.group(1) in ("execute", "execute_kw"):
            # Odoo's own: the database, the password, the model, then the method to run.
            told = _XML_RPC_TEXT.findall(text)
            return len(told) > 3 and _RECORD_READS.fullmatch(told[3]) is not None
        return asked.group(1) in ("authenticate", "login", "version") or _RPC_READS.fullmatch(asked.group(1)) is not None
    operation = _SOAP_OPERATION.search(text) if "Envelope" in text else None
    return operation is not None and _SOAP_READS.fullmatch(operation.group(1)) is not None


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
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_loopback or address.is_unspecified


def aws_operation_reads(name: str, *, statement: str | None = None) -> bool:
    """Whether an AWS operation (`DescribeJobs`) only reads, by its first
    word. One that runs a `statement` (`StartQueryExecution`) reads only while
    the statement is there and changes nothing (`aws_statement`)."""
    if name in _AWS_RUNS or statement is not None and _AWS_READS.fullmatch(name):
        return statement is not None and sql_only_reads(statement)
    return _AWS_READS.fullmatch(name) is not None


def aws_statement(given: Mapping[str, object]) -> str | None:
    """The statement an AWS call is given to run, several as one text; None for none it could read."""
    held = next((given[name] for name in _AWS_STATEMENTS if name in given), None)
    if isinstance(held, (list, tuple)) and all(isinstance(one, str) for one in held):
        return ";".join(held)
    return held if isinstance(held, str) else None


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
    return action is not None and aws_operation_reads(action, statement=aws_statement(body or {}))


def request_only_reads(
    method: str, url: str, *, body: BodyFields | None = None, text: str | None = None, operation: str | None = None,
    model_provider: bool = False,
) -> bool:
    """Whether a request surely changes nothing outside this computer.

    `url` is absolute, with `HOLE` where the code picks a part. The host is
    read as an HTTP client reads it, so `http://localhost:80@example.com/`
    is example.com. A request to this computer itself is free: what a local
    server does with it is that server's own send. `text` is the body as
    text, for a server that takes a bare SQL statement, and "" where the
    caller knows that there is none. `operation` is the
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
    if address_acts(url):
        return False
    if method.upper() in SAFE_METHODS:
        return True
    if method.upper() != "POST":
        return False
    asked = dict(parse_qsl(parts.query))
    if _TAKES_SQL.fullmatch(path):
        reads = _query_reads if path.endswith("/query") else sql_only_reads
        said = [asked[name] for name in _SQL_FIELDS if name in asked]
        if not all(reads(statement) for statement in said):
            return False
        if said and text == "":
            return True
        # A message that starts as "With the fix from Ana" isn't SQL, so the address has to take SQL too.
        if text and (path != "/" or _SURELY_SQL.search(text)) and sql_only_reads(text):
            return True
    if body is None and text == "":
        body = asked
    if _is_graphql_read(body) or _is_rpc_read(body) or text and _is_xml_read(text):
        return True
    if _aws_reads(host, operation, body) or model_provider and _MODEL_PATHS.fullmatch(path):
        return True
    return any(
        (known.host is None or re.fullmatch(known.host, host) is not None)
        and re.fullmatch(known.path, path) is not None
        and _body_reads(known.body, body, text=text)
        for known in KNOWN_READS
    )
