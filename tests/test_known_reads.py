"""Which requests only read (`known_reads`), whatever their method says. The
write check and the scratchpad's own guard judge a request by the same table."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

import anton.core.utils.known_reads as known_reads
from anton.core.utils.known_reads import (
    HOLE,
    aws_operation_reads,
    aws_statement,
    graphql_only_reads,
    is_this_computer,
    request_only_reads,
    sql_only_reads,
)
from anton.core.utils.write_check import find_cell_writes


@pytest.mark.parametrize("method, url, body", [
    ("GET", "https://api.example.com/v1/orders", None),
    ("head", "https://api.example.com/v1/orders", None),
    ("PROPFIND", "https://cal.example.com/dav/", None),
    ("REPORT", "https://cal.example.com/dav/home/", None),
    ("POST", "https://api.notion.com/v1/search", {"query": "roadmap"}),
    ("POST", f"https://api.notion.com/v1/databases/{HOLE}/query", None),
    ("POST", "https://api.hubapi.com/crm/v3/objects/contacts/search", None),
    ("POST", "https://slack.com/api/conversations.history", {"channel": "C1"}),
    ("POST", "https://api.linear.app/graphql", {"query": "{ viewer { id } }"}),
    ("POST", "http://localhost:8000/orders", {"a": "1"}),
    ("DELETE", "http://127.0.0.1:3000/orders/1", None),
    ("POST", "https://portal.example.com/login", {"username": "a", "password": "b"}),
    ("POST", "https://id.example.com/realms/x/token", {"grant_type": "client_credentials"}),
    ("POST", "https://api.example.com/v1/items/list", {"limit": "5"}),
    ("POST", "https://api.example.com/v2/embeddings", {"input": "a"}),
    ("POST", "https://vision.googleapis.com/v1/images:annotate", None),
    ("POST", "https://bi.example.com/api/dataset", {"native": {"query": "select 1"}}),
    ("POST", "https://query.example.com/sparql", {"query": "SELECT ?a WHERE { ?a ?b ?c }"}),
    ("POST", "https://node.example.com", {"jsonrpc": "2.0", "method": "eth_getBalance"}),
    ("POST", "https://monitor.example.com/api_jsonrpc.php", {"jsonrpc": "2.0", "method": "host.get"}),
    ("POST", "https://events.example.com/api/projects/1/query/", {"query": None}),
    ("POST", "https://logs.example.com:8089/services/search/jobs/export", {"search": "search index=web | stats count by host"}),
    ("POST", "https://logs.example.com:8089/servicesNS/a/web/search/v2/jobs", {"search": "search index=web | head 5"}),
], ids=lambda v: str(v)[:60])
def test_a_request_that_only_reads(method: str, url: str, body: dict | None):
    assert request_only_reads(method, url, body=body)


@pytest.mark.parametrize("method, url, body", [
    ("POST", "https://api.notion.com/v1/pages", {"parent": "x"}),
    ("PATCH", "https://api.notion.com/v1/search", None),
    ("MKCALENDAR", "https://cal.example.com/dav/new/", None),
    ("PROPPATCH", "https://cal.example.com/dav/home/", None),
    ("POST", "https://slack.com.example.com/api/conversations.history", None),
    ("POST", "https://example.com/https://slack.com/api/conversations.history", None),
    ("POST", "https://example.com/?u=https://api.notion.com/v1/search", None),
    ("GET", "https://slack.com/api/chat.postMessage", None),
    ("POST", "https://slack.com/api/chat.postMessage", {"text": "hi"}),
    ("POST", "https://api.linear.app/graphql", {"query": "mutation { a }"}),
    ("POST", "https://api.linear.app/graphql", None),
    ("POST", "http://localhost:80@example.com/orders", None),
    ("POST", "http://localhost.example.com/orders", None),
    ("POST", HOLE, None),
    ("POST", "https://portal.example.com/sessions", {"title": "Standup"}),
    ("POST", "https://id.example.com/token", {"name": "ci"}),
    ("POST", "https://events.example.com/api/projects/1/insights/", {"query": None}),
    ("POST", "https://logs.example.com:8089/services/search/jobs", None),
    ("POST", "https://logs.example.com:8089/services/search/jobs", {"search": f"search {HOLE}"}),
    ("POST", "https://logs.example.com:8089/services/search/jobs", {"search": "search index=web |outputlookup a.csv"}),
    ("POST", "https://logs.example.com:8089/services/search/jobs", {"search": "search index=web | sendemail to=a"}),
    ("POST", "https://logs.example.com:8089/services/search/jobs/1/control", {"action": "cancel"}),
    ("POST", "https://api.example.com/rest/api/3/filter", {"name": "mine", "jql": "project = X"}),
    ("POST", "https://api.example.com/v2/embeddings/items", {"input": "a"}),
    ("POST", "https://storage.googleapis.com/v1/b/x/o/y:compose", None),
    ("POST", "https://bi.example.com/api/dataset", {"native": {"query": "delete from t"}}),
    ("POST", "https://query.example.com/sparql", {"query": "INSERT DATA { <a> <b> <c> }"}),
    ("POST", "https://node.example.com", {"jsonrpc": "2.0", "method": "eth_sendRawTransaction"}),
    ("POST", "https://monitor.example.com/api_jsonrpc.php", {"jsonrpc": "2.0", "method": "host.update"}),
    ("POST", "https://erp.example.com/jsonrpc", {"jsonrpc": "2.0", "method": "call"}),
    ("POST", "https://tools.example.com/rpc", {"jsonrpc": "2.0", "method": "tools/call"}),
    ("POST", "https://node.example.com", {"method": "eth_getBalance"}),
    (HOLE, "https://api.example.com/v1/orders", None),
], ids=lambda v: str(v)[:60])
def test_a_request_that_may_write(method: str, url: str, body: dict | None):
    assert not request_only_reads(method, url, body=body)


@pytest.mark.parametrize("text, reads", [
    ("SELECT 1", True), ("with a as (select 1) select * from a", True), ("SHOW TABLES", True),
    ("SELECT 1; DELETE FROM t", False), ("UPDATE t SET a = 1", False), ("CALL refresh()", False), ("", False),
])
def test_sql_that_only_reads(text: str, reads: bool):
    assert sql_only_reads(text) is reads


@pytest.mark.parametrize("text, reads", [
    ("{ viewer { id } }", True), ("query A { a }", True), ("fragment F on T { a } query { ...F }", True),
    ("mutation { a }", False), ("query A { a } mutation B { b }", False), ("subscription { a }", False), ("", False),
    # A quoted text may say anything; what comes after it is code again.
    ('{ a(x: "mutation { b }") { id } }', True), ('{ a(x: """mutation { b }""") { id } }', True),
    ('query A { a(x: """say \\""" and go""") { id } }', True),
    ('query A { a(x: """say \\""" and go""") { id } } mutation B { b }', False),
    ('query A { a(x: "say \\" and go") { id } } mutation B { b }', False),
    ('{ a(x: """a\\""") } mutation B { b } #""") }', True), ('{ a(x: """a\\""") } mutation B { b }', False),
    ("query A { a } # mutation B\n", True), ("query A { a } # note\nmutation B { b }", False), ("query A { a } # note\rmutation B { b }", False),
    # A quote that never closes hides nothing.
    ('query A { a(x: "b) { id } }\nmutation B { b }', False), ('query A { a(x: """b) { id } } mutation B { b }', False),
])
def test_graphql_that_only_reads(text: str, reads: bool):
    assert graphql_only_reads(text) is reads


@pytest.mark.parametrize("host, here", [
    ("localhost", True), ("127.0.0.1", True), ("::1", True), ("0.0.0.0", True), ("app.localhost", True),
    ("localhost.example.com", False), ("192.168.1.4", False), ("example.com", False), ("", False),
    ("::ffff:127.0.0.1", True), ("::ffff:0.0.0.0", True), ("::ffff:192.0.2.1", False),
])
def test_an_address_on_this_computer(host: str, here: bool):
    assert is_this_computer(host) is here


def test_the_table_loads_with_the_standard_library_alone():
    """The scratchpad's process imports it, and holds only what the user's own packages bring."""
    root = Path(known_reads.__file__).parents[3]
    code = f"import sys; sys.path.insert(0, {str(root)!r}); import anton.core.utils.known_reads"
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True, capture_output=True)


def test_a_cloud_machines_own_metadata_is_on_this_computer():
    assert request_only_reads("PUT", "http://169.254.169.254/latest/api/token")


@pytest.mark.parametrize("operation, reads", [
    ("DynamoDB_20120810.Scan", True), ("DynamoDB_20120810.PutItem", False), (None, False),
])
def test_an_aws_request_is_judged_by_the_operation_it_names(operation: str | None, reads: bool):
    url = "https://dynamodb.us-east-1.amazonaws.com/"
    assert request_only_reads("POST", url, operation=operation) is reads


@pytest.mark.parametrize("reads, writes", [
    ("https://es.example.com/orders/_analyze", "https://es.example.com/orders/_doc"),
    ("https://es.example.com/orders/_explain/1", "https://es.example.com/orders/_update/1"),
    ("https://es.example.com/_ingest/pipeline/a/_simulate", "https://es.example.com/_reindex"),
    ("https://es.example.com/_search/template", "https://es.example.com/orders/_update_by_query"),
    ("https://v.example.com/collections/a/points/query/batch", "https://v.example.com/collections/a/points/delete"),
    ("https://v.example.com/collections/a/query", "https://v.example.com/collections/a/add"),
    ("https://v.example.com/v2/vectordb/entities/hybrid_search", "https://v.example.com/v2/vectordb/entities/insert"),
    ("https://bi.example.com/api/card/318/query/json", "https://bi.example.com/api/card"),
    ("https://bi.example.com/api/dashboard/1/dashcard/2/card/3/query", "https://bi.example.com/api/dashboard"),
    ("https://bi.example.com/api/queries/7/results", "https://bi.example.com/api/queries/7"),
    ("https://bi.example.com/api/v1/chart/data", "https://bi.example.com/api/v1/chart"),
    ("https://bi.example.com/api/4.0/queries/run/json", "https://bi.example.com/api/4.0/queries"),
    ("https://api.osv.dev/v1/querybatch", "https://osv.example.com/v1/querybatch"),
    ("https://registry.npmjs.org/-/npm/v1/security/advisories/bulk", "https://registry.npmjs.org/-/npm/v1/tokens"),
    ("https://management.azure.com/providers/Microsoft.ResourceGraph/resources",
     "https://management.azure.com/subscriptions/a/providers/Microsoft.Compute/virtualMachines/b/restart"),
    ("https://graph.microsoft.com/v1.0/me/calendar/getSchedule", "https://graph.microsoft.com/v1.0/me/sendMail"),
    ("https://monitoring.googleapis.com/v3/projects/a/timeSeries:query",
     "https://pubsub.googleapis.com/v1/projects/a/topics/b:publish"),
    ("https://a-dsn.algolia.net/1/indexes/items/browse", "https://a-dsn.algolia.net/1/indexes/items/batch"),
    ("https://s.example.com/multi_search", "https://s.example.com/collections/a/documents"),
    ("https://us.i.posthog.com/flags/?v=2", "https://us.i.posthog.com/capture/"),
    ("https://api.crunchbase.com/api/v4/searches/organizations", "https://api.example.com/v4/searches/organizations"),
    ("https://api.bls.gov/publicAPI/v2/timeseries/data/", "https://api.example.com/v2/timeseries/data/"),
    ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", "https://www.example.com/cgi-bin/guestbook.fcgi"),
    ("https://api.github.com/markdown", "https://api.github.com/gists"),
    ("https://api.telegram.org/bot1:a/getUpdates", "https://api.telegram.org/bot1:a/sendMessage"),
    ("https://api.tavily.com/crawl", "https://api.example.com/crawl"),
    ("https://dns.example.com/dns-query", "https://dns.example.com/zones"),
    ("https://www.zohoapis.com/crm/v6/coql", "https://www.zohoapis.com/crm/v6/Leads"),
])
def test_a_service_reads_by_one_address_and_writes_by_the_one_beside_it(reads: str, writes: str):
    assert request_only_reads("POST", reads)
    assert not request_only_reads("POST", writes)
    assert not request_only_reads("PUT", reads)


@pytest.mark.parametrize("starts, looks", [
    ("https://ci.example.com/job/deploy/buildWithParameters?token=a", "https://ci.example.com/job/deploy/lastBuild/api/json"),
    ("https://ci.example.com/view/a/job/b/job/c/build", "https://ci.example.com/job/build/api/json"),
    ("https://api.render.com/deploy/srv-1?key=a", "https://api.render.com/v1/services/srv-1/deploys"),
    ("https://api.vercel.com/v1/integrations/deploy/prj_1/a", "https://api.vercel.com/v6/deployments"),
    ("https://maker.ifttt.com/trigger/a/with/key/b", "https://ifttt.com/explore"),
    ("https://hooks.zapier.com/hooks/catch/1/a", "https://api.zapier.com/v1/zaps"),
    ("https://hook.eu1.make.com/abc", "https://eu1.make.com/api/v2/scenarios"),
    ("https://flows.example.com/webhook/abc", "https://flows.example.com/webhooks"),
    ("https://hc-ping.com/abc", "https://healthchecks.example.com/api/v3/checks/"),
    ("https://checks.example.com/ping/11111111-2222-3333-4444-555555555555", "https://checks.example.com/ping"),
])
def test_an_address_that_starts_something_is_no_read_though_it_takes_a_get(starts: str, looks: str):
    assert not request_only_reads("GET", starts)
    assert request_only_reads("GET", looks)


BIGQUERY = "https://bigquery.googleapis.com/bigquery/v2/projects/p/jobs"
SELECTED = {"query": "SELECT * FROM a.b"}
COSMOS = "https://shop.documents.azure.com/dbs/a/colls/b/docs"


@pytest.mark.parametrize("url, reads, writes", [
    ("https://m.example.com/api/v1/series", {"match[]": "up"}, {"series": [{"metric": "a"}]}),
    ("https://api.datadoghq.com/api/v2/series", {"start": "1"}, {"series": [{"metric": "a"}]}),
    ("https://query.example.com/sparql", {"query": "PREFIX a: <http://a> ASK { ?a ?b ?c }"}, {"update": "DELETE WHERE { ?a ?b ?c }"}),
    (BIGQUERY, {"configuration": {"query": SELECTED}},
     {"configuration": {"query": {**SELECTED, "destinationTable": {"tableId": "t"}, "writeDisposition": "WRITE_TRUNCATE"}}}),
    ("https://t.example.com/api/v2/query", {"query": 'from(bucket: "a") |> range(start: -1h)'},
     {"query": 'from(bucket: "a") |> range(start: -1h) |> to(bucket: "b")'}),
    ("https://t.example.com/query", {"query": "SELECT call, export FROM jobs"}, {"query": "CALL SYSTEM$SEND_EMAIL('a')"}),
    ("https://t.example.com/query", {"query": "sum by (set) (up)"}, {"query": "SELECT 1; UNLOAD ('select 1') TO 's3://a'"}),
    ("https://t.example.com/query", {"csl": ".show tables"}, {"csl": ".drop table T"}),
    ("https://t.example.com/query", {"query": "MATCH (n) RETURN n"}, {"query": "MATCH (n) SET n.a = 1"}),
    ("https://t.example.com/query", {"query": "FOR u IN users RETURN u"}, {"query": "FOR u IN users REMOVE u IN users"}),
    ("https://v.example.com/query", {"vector": None, "topK": "5"}, {"vector": None, "update": None}),
    ("https://g.example.com/api/ds/query", {"queries": [{"refId": "A", "rawSql": "SELECT 1"}, {"expr": "up"}]},
     {"queries": [{"refId": "A", "rawSql": "SELECT 1"}, {"rawSql": "DELETE FROM t"}]}),
    ("https://k.example.com/api/x/search", {"term": "a"}, {"attributes": {"title": "a"}}),
    ("https://api.example.com/v1/embeddings", {"input": "a"}, {"name": "a", "input": "a"}),
    ("https://api.example.com/v1/translate", {"text": "a"}, {"schedule": "daily"}),
    ("https://q.example.com/sparql", {"query": "SELECT ?a { ?a ?b ?c }"}, {"query": "SELECT ?a { ?a ?b ?c }", "update": "CLEAR ALL"}),
    ("https://pages.example.com/v1/scrape", {"url": "https://example.com"}, {"schedule": "daily"}),
    ("https://v.example.com/collections/a/points", {"ids": [None]}, {"points": [{"id": None}]}),
    ("https://graph.microsoft.com/v1.0/$batch", {"requests": [{"id": "1", "method": "GET", "url": "/me"}]},
     {"requests": [{"id": "1", "method": "GET", "url": "/me"}, {"id": "2", "method": "POST", "url": "/me/sendMail"}]}),
    ("https://1.suitetalk.api.netsuite.com/services/rest/query/v1/suiteql", {"q": "SELECT id FROM item"}, {"q": "DELETE FROM item"}),
    (COSMOS, {"query": "SELECT * FROM c", "parameters": None}, {"id": "1", "query": "SELECT * FROM c"}),
    ("https://erp.example.com/jsonrpc",
     {"jsonrpc": "2.0", "method": "call", "params": {"service": "object", "args": ["db", None, "pw", "res.partner", "search_read"]}},
     {"jsonrpc": "2.0", "method": "call", "params": {"service": "object", "args": ["db", None, "pw", "res.partner", "unlink"]}}),
    ("https://erp.example.com/web/dataset/call_kw",
     {"jsonrpc": "2.0", "method": "call", "params": {"model": "res.partner", "method": "read"}},
     {"jsonrpc": "2.0", "method": "call", "params": {"model": "res.partner", "method": "write"}}),
], ids=lambda v: str(v)[:50])
def test_a_body_tells_a_read_from_the_write_at_the_same_address(url: str, reads: dict, writes: dict):
    assert request_only_reads("POST", url, body=reads, text=json.dumps(reads))
    assert not request_only_reads("POST", url, body=writes, text=json.dumps(writes))


@pytest.mark.parametrize("reads, writes", [
    ("https://api.climatiq.io/data/v1/estimate", "https://books.example.com/v3/company/1/estimate"),
    ("https://addressvalidation.googleapis.com/v1:validateAddress", "https://erp.example.com/invoices/812/validate"),
    ("https://speech.example.com/v1/audio/transcriptions", "https://speech.example.com/speechtotext/v3.2/transcriptions"),
    ("https://api.dropboxapi.com/2/files/list_folder", "https://api.dropboxapi.com/2/files/delete_v2"),
    ("https://db.example.com/rest/v1/rpc/search_orders", "https://db.example.com/rest/v1/rpc/cancel_order"),
    ("https://bi.example.com/api/3.21/auth/signin", "https://bi.example.com/api/3.21/sites"),
    ("https://db.example.com/orders/_find", "https://db.example.com/orders/_bulk_docs"),
    ("https://api.exa.ai/contents", "https://api.example.com/contents"),
    ("https://api.gong.io/v2/calls/extensive", "https://api.gong.io/v2/calls"),
    ("https://t.example.com/v1/search?q=update+my+address", "https://t.example.com/v1/search?action=delete"),
    ("https://t.example.com/v1/search?q=SELECT+1", "https://ch.example.com/?query=SELECT+1"),
])
def test_an_address_whose_body_the_caller_cannot_read(reads: str, writes: str):
    assert request_only_reads("POST", reads)
    assert not request_only_reads("POST", writes)


@pytest.mark.parametrize("url, text, reads", [
    ("https://ch.example.com/", "SELECT a FROM t", True),
    ("https://ch.example.com/?query=SELECT+1", "", True),
    ("https://ch.example.com/", "SELECT 1", True),
    ("https://ch.example.com/?database=a", "select version(), now() as at", True),
    ("https://ch.example.com/", "SHOW TABLES LIKE 'a%'", True),
    ("https://ntfy.example.com/", "Select 1 of the two plans by noon", False),
    ("https://ntfy.example.com/", "Show tables 4 and 5 to the guests", False),
    ("https://ch.example.com/?query=DROP+TABLE+t", "", False),
    ("https://books.example.com/v3/company/1/query", "select * from Invoice", True),
    ("https://t.example.com/query?q=SHOW+DATABASES", "", True),
    ("https://t.example.com/query?q=DROP+DATABASE+a", "", False),
    ("https://ntfy.example.com/my-team", "With the fix from Ana merged, release 2.4 is ready", False),
    ("https://ntfy.example.com/", "With the fix from Ana merged, delete the old one", False),
    ("https://query.example.com/sparql", "PREFIX a: <http://a.example.com/> SELECT ?a WHERE { ?a ?b ?c }", True),
    ("https://query.example.com/sparql", "PREFIX a: <http://a.example.com/> INSERT DATA { a:b a:c a:d }", False),
    ("https://m.example.com/api/v1/labels?start=1", "", True),
    ("https://m.example.com/api/v1/labels", "", False),
])
def test_a_bare_statement_is_read_only_where_a_server_takes_one(url: str, text: str, reads: bool):
    assert request_only_reads("POST", url, text=text) is reads


def _odoo(method: str) -> str:
    return ("<?xml version='1.0'?><methodCall><methodName>execute_kw</methodName><params>"
            "<param><value><string>db</string></value></param><param><value><int>2</int></value></param>"
            "<param><value><string>pw</string></value></param><param><value><string>res.partner</string></value></param>"
            f"<param><value><string>{method}</string></value></param></params></methodCall>")


def _soap(operation: str) -> str:
    return ('<soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"><soap:Header/>'
            f'<soap:Body><m:{operation} xmlns:m="urn:a"/></soap:Body></soap:Envelope>')


@pytest.mark.parametrize("text, reads", [
    (_odoo("search_read"), True), (_odoo("unlink"), False),
    ("<methodCall><methodName>wp.getPosts</methodName></methodCall>", True),
    ("<methodCall><methodName>wp.newPost</methodName></methodCall>", False),
    (_soap("GetItem"), True), (_soap("FindFolder"), True), (_soap("queryMore"), True),
    (_soap("CreateItem"), False), (_soap("Getaway"), False), (_soap("SendItem"), False),
])
def test_an_xml_message_is_judged_by_the_operation_it_names(text: str, reads: bool):
    assert request_only_reads("POST", "https://erp.example.com/service", text=text) is reads


@pytest.mark.parametrize("operation, statement, reads", [
    ("StartQueryExecution", "SELECT 1", True), ("StartQueryExecution", "UNLOAD (SELECT 1) TO 's3://a'", False),
    ("StartQueryExecution", None, False), ("ExecuteStatement", "select 1", True), ("ExecuteStatement", "delete from t", False),
    ("Query", None, True), ("Query", "SELECT 1", True), ("Query", "UNLOAD (SELECT 1) TO 's3://a'", False),
    ("StartQuery", None, True), ("TestEventPattern", None, True), ("TestFailover", None, False),
    ("TestRepositoryTriggers", None, False), ("TestInvokeMethod", None, False), ("Decrypt", None, True),
    ("DetectDocumentText", None, True), ("RetrieveMemoryRecords", None, True), ("RetrieveTapeArchive", None, False),
    ("CheckNoNewAccess", None, True), ("CheckInLicense", None, False), ("CheckoutLicense", None, False),
    ("ResolveAlias", None, True), ("ResolveCase", None, False), ("Verify", None, True), ("VerifyEmailIdentity", None, False),
    ("GenerateMac", None, True), ("GenerateClientCertificate", None, False), ("TestDnsAnswer", None, True), ("TestState", None, False),
    ("StartLiveTail", None, True), ("EncryptData", None, True), ("ReEncrypt", None, False),
    ("IssueCertificate", None, False), ("IsAuthorized", None, True), ("AdminGetUser", None, True), ("AdminDisableUser", None, False),
])
def test_an_aws_operation_reads_by_its_name_and_its_statement(operation: str, statement: str | None, reads: bool):
    assert aws_operation_reads(operation, statement=statement) is reads


@pytest.mark.parametrize("given, statement", [
    ({"QueryString": "SELECT 1"}, "SELECT 1"), ({"Sqls": ["SELECT 1", "DELETE FROM t"]}, "SELECT 1;DELETE FROM t"),
    ({"queryString": "fields @message"}, None), ({}, None),
])
def test_the_statement_an_aws_call_is_given(given: dict, statement: str | None):
    assert aws_statement(given) == statement


def test_an_athena_request_is_judged_by_its_statement():
    url, operation = "https://athena.us-east-1.amazonaws.com/", "AmazonAthena.StartQueryExecution"
    assert request_only_reads("POST", url, operation=operation, body={"QueryString": "SELECT 1"})
    assert not request_only_reads("POST", url, operation=operation, body={"QueryString": "DROP TABLE t"})


@pytest.mark.parametrize("text", [
    "SELECT 1 " + "/*" * 200_000, "SELECT " + "'" * 400_001, "{ a(x: \"" + "\\" * 400_001, '{ a(x: """' + '\\""' * 200_000,
    "PREFIX a: <" * 40_000, "<Body" * 80_000 + "Envelope", "|> a." * 80_000, "match " * 80_000 + "for a in " * 40_000,
], ids=lambda text: text[:14])
def test_a_long_text_is_read_in_linear_time(text: str):
    started = time.monotonic()
    for url in ("https://a.example.com/query", "https://a.example.com/sparql", "https://a.example.com/graphql"):
        request_only_reads("POST", url, body={"query": text}, text=text)
        request_only_reads("POST", url, text=text)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("statement, asks", [("SELECT 1", False), ("DELETE FROM t", True)])
def test_the_write_check_reads_each_of_several_queries(statement: str, asks: bool):
    code = ("import requests\nrequests.post('https://g.example.com/api/ds/query', "
            f"json={{'queries': [{{'expr': 'up'}}, {{'rawSql': '{statement}'}}]}})\n")
    found = find_cell_writes(code=code, earlier=(), snapshots=(), scope="outside", guarded=True)
    assert found.needs_approval() is asks
