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
