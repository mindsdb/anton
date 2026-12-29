"""Which requests only read (`known_reads`), whatever their method says. The
write check and the scratchpad's own guard judge a request by the same table."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import anton.core.utils.known_reads as known_reads
from anton.core.utils.known_reads import (
    HOLE,
    graphql_only_reads,
    is_this_computer,
    request_only_reads,
    sql_only_reads,
)


@pytest.mark.parametrize("method, url, body", [
    ("GET", "https://api.example.com/v1/orders", None),
    ("head", "https://api.example.com/v1/orders", None),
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
])
def test_an_address_on_this_computer(host: str, here: bool):
    assert is_this_computer(host) is here


def test_the_table_loads_with_the_standard_library_alone():
    """The scratchpad's process imports it, and holds only what the user's own packages bring."""
    code = f"import runpy; runpy.run_path({str(Path(known_reads.__file__))!r})"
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
