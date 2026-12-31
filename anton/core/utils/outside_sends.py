"""What a scratchpad cell sends outside this computer, read from its code.

`find_cell_writes` with scope "outside" asks `OutsideSends` two things of each
piece of code it reads: what that code sends (`sends`), and whether code the
check can't read holds the cell (`holds_unread`).

A request holds the cell unless `known_reads` knows it only reads. A program
holds it when `sender_programs` says its command sends. A library's method
holds it when its name says it writes, or when the check can't tell and the
call is handed a saved connection's credential. Changing a file here, running
tests, installing packages, git and a server on this computer never hold it.

What this module can't see, the scratchpad's own process still refuses or
withholds (`send_guard`).
"""

from __future__ import annotations

import ast
import bisect
import builtins
import collections
import contextlib
import copy
import fnmatch
import functools
import glob
import itertools
import json
import os
import posixpath
import re
import shlex
import sys
import time
import tokenize
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from anton.core.utils import write_check as wc
from anton.core.utils.known_clients import CLIENT_PARTS, CLIENT_READS, CLIENT_STATEMENTS, client_named
from anton.core.utils.known_reads import (
    HOLE, BodyFields, aws_operation_reads, graphql_only_reads, is_this_computer, request_only_reads, slack_method_reads,
)
from anton.core.utils import other_code, project_settings, task_files
from anton.core.utils.linked_names import Writer, set_from_outside, unsure, written_out
from anton.core.utils.project_reach import Loaded, Reach, Sending, asks_to_read, is_a_display, method_parameter, module
from anton.core.utils.script_runs import FUNCTIONS, ScriptRun, folders_added, js_as_run, parsed, python_as_run, written_path
from anton.core.utils.sender_programs import (
    ASSIGNMENT, HELD_APART, KNOWN_PROGRAMS, RUNS_TEXT, SET_APART, SHELLS, SQL_PROGRAMS, UNREAD_SERVERS, VARIABLE, CommandPart, ShellCommand,
    as_elsewhere, as_written, command_sends, container_command, filled_words, from_cmd, from_powershell, input_text, json_fields, kept, looks_only,
    names_this_computer, printed_by, program_name, says_it_reads, sets_servers, shell_commands, shell_script, started_by, take_apart,
    uses_local_cluster, with_values, writes_to_a_socket,
)
from anton.core.utils.server_statements import changing_statements, only_reads
from anton.core.utils.write_check import OutsideSend, SendRoute, SentPart
from anton.utils.datasources import scrub_output

# ── The libraries a call can come from ────────────────────────────────────

_HTTP_LIBRARIES = frozenset({
    "requests", "httpx", "httpx2", "aiohttp", "urllib3", "urllib", "http", "curl_cffi", "requests_oauthlib",
    "google.auth.transport",
})
#: Service clients: a method that writes, or one the check can't tell, sends.
_SERVICE_LIBRARIES = frozenset({
    "boto3", "aioboto3", "slack_sdk", "slack", "slack_bolt", "hubspot", "stripe", "googleapiclient", "google.cloud",
    "gspread", "notion_client", "twilio", "sendgrid", "github", "gitlab", "jira", "atlassian", "simple_salesforce",
    "O365", "exchangelib", "tweepy", "discord", "telegram", "telebot", "pinecone", "qdrant_client", "weaviate",
    "neo4j", "firebase_admin", "supabase", "pyairtable", "asana", "trello", "zenpy", "intercom", "paramiko", "ftplib",
    "pysftp", "fabric", "kubernetes", "azure", "yagmail", "redmail", "resend", "postmarker", "praw", "shopify",
    "kafka", "confluent_kafka", "pika", "smtplib", "linear_sdk", "msgraph", "apprise", "mailchimp_marketing",
    "docker", "s3fs", "gcsfs", "elasticsearch", "xmlrpc", "imaplib", "databricks.sdk", "datadog", "datadog_api_client",
    "newrelic", "pagerduty", "pdpyras", "launchdarkly_api", "auth0", "okta", "cloudflare", "algoliasearch", "meilisearch",
    "typesense", "airflow_client", "huggingface_hub", "wandb", "mlflow", "dropbox", "boxsdk", "box_sdk_gen", "pydrive2",
    "vonage", "plivo", "messagebird", "mattermostdriver", "zulip", "facebook_business", "googleads", "square", "braintree",
    "paypalrestsdk", "docusign_esign", "hvac", "nats", "pulsar", "paho", "aiokafka", "aiosmtplib",
    "opensearchpy", "chromadb", "pymilvus", "clickup", "todoist_api_python", "monday", "zendesk", "zdesk", "freshdesk",
    "googlemaps", "google_auth_oauthlib", "pygsheets", "ezsheets", "ghapi", "bitbucket", "tableauserverclient", "zeep",
    "suds", "plaid", "segment", "analytics", "mixpanel", "posthog", "klaviyo_api", "mailjet_rest", "customerio", "amplitude",
    "chargebee", "rudderstack", "sib_api_v3_sdk", "brevo_python", "pusher", "ably", "scp", "adlfs", "pyarrow.fs", "imap_tools",
    "statsd", "imapclient", "poplib", "ldap3", "pymemcache", "memcache", "pylibmc", "celery", "kombu", "rq", "huey", "dramatiq", "botocore",
    "aiobotocore",
})
#: Clients that read by a name the words below take for a write, and what they read by.
_LIBRARY_READS: dict[str, re.Pattern[str]] = {
    "stripe": re.compile(r"construct_event|parse_event_notification|verify_header|_compute_signature|auto_paging_iter|default_http_client|new_\w+_client"),
    "tweepy.Paginator": re.compile(r"\w+"), "tweepy.Cursor": re.compile(r"\w+"),
    "gspread": re.compile(r"acell|cell|oauth\w*|service_account\w*|authorize|row_values|col_values|open\w*|utils"),
    "plaid": re.compile(r"\w+_(get|sync|search|refresh)"),
    "google.cloud.secretmanager": re.compile(r"access_\w+|\w+_path"),
    "firebase_admin": re.compile(r"initialize_app|delete_app|get_\w+|client|verify_\w+|(end_)?at|start_(at|after)|limit\w*|order_by|stream|bucket|app"),
    "googleapiclient.http": re.compile(r"next_chunk|Media\w+"),
    "qdrant_client": re.compile(r"scroll|query\w*|recommend\w*|discover\w*|retrieve|count|search\w*|get_\w+|collection_exists|facet|info"),
    "atlassian": re.compile(r"[cj]ql\w*"),
    "contentful": re.compile(r"\w+"),  # Its delivery client only reads; `contentful_management` is the one that writes.
    "wandb.Api": re.compile(r"runs?|artifacts?|sweeps?|projects?|history|scan_history|file|files|summary"),
    "imap_tools": re.compile(r"fetch|uids|numbers|login\w*|logout|folder|set|get|list|exists|status|idle|start|poll|stop|xoauth2"),
    "imapclient": re.compile(
        r"search|sort|thread|fetch|select_folder|list_\w*folders|folder_\w+|get_\w+|login|oauth2_login|logout|idle\w*|noop|capabilities"),
    "praw": re.compile(
        r"replace_more|subreddits?|submissions?|redditor|comments?|hot|new|top|rising|controversial|random|sticky|me|search|stream|info"),
    "gitlab": re.compile(r"raw|blame|trace"), "zenpy": re.compile(r"comments|audits"),
    "posthog": re.compile(r"feature_enabled|get_\w+|feature_flag_definitions"),
    "algoliasearch": re.compile(r"init_index|search\w*|browse\w*|multiple_queries"),
    "telegram": re.compile(r"Bot|initialize|shutdown|get_\w+"),
    "youtube_transcript_api": re.compile(r"fetch|list|find_\w+|translate|get_transcripts?|list_transcripts"),
    "yt_dlp": re.compile(r"extract_info|download|prepare_filename|sanitize_info"),
    "caldav": re.compile(r"principal|calendars?|events|todos|journals|date_search|search|get_\w+|children"),
    "Bio.Entrez": re.compile(r"e(fetch|search|summary|info|link)"),
    "duckduckgo_search": re.compile(r"text|news|images|videos|answers|maps|suggestions"), "ddgs": re.compile(r"text|news|images|videos|books"),
    "kaggle": re.compile(r"authenticate|\w+_(list|download|files?|pull|status|output)"), "kagglehub": re.compile(r"\w+_download|dataset_load|whoami"),
    "datasets": re.compile(r"load_dataset\w*|get_\w+"),
    "shopify": re.compile(r"set_site|activate_session|clear_session|setup"),
    "discord": re.compile(r"(add|set|clear|remove)_(field|footer|author|image|thumbnail|item)\w*|run|event|command"),
    "slack_sdk": re.compile(r"build|attachments|blocks"),
    "pymemcache": re.compile(r"get\w*|stats|version|close|quit"),
    "memcache": re.compile(r"get\w*|stats|disconnect_all"),
    "pylibmc": re.compile(r"get\w*|stats|disconnect_all|clone"),
    "celery": re.compile(r"task|conf|autodiscover_tasks|config_from_object|setup_\w+|on_after_\w+|AsyncResult|ready|successful|state"),
    "rq": re.compile(r"fetch|job_ids|jobs|count|is_empty|get_\w+|refresh|result|latest_result"),
    "adlfs": re.compile(r"ls|cat\w*|info|exists|get\w*|find|glob|walk|size|isfile|isdir|du|head|tail"),
    "s3fs": re.compile(r"ls|cat\w*|info|exists|get\w*|find|glob|walk|size|isfile|isdir|du|head|tail|url|sign|invalidate_cache|download"),
    "gcsfs": re.compile(r"ls|cat\w*|info|exists|get\w*|find|glob|walk|size|isfile|isdir|du|head|tail|url|sign|invalidate_cache|download"),
    "pyarrow.fs": re.compile(r"copy_files|get_\w+|open_input_\w+|normalize_path|equals|from_uri"),
}
#: Clients that write by a name that says nothing of it elsewhere, and what they write by.
_LIBRARY_WRITES: dict[str, re.Pattern[str]] = {
    "gspread": re.compile(
        r"(batch_)?format|resize|freeze|sort|(un)?hide|duplicate\w*|\w*auto_resize|\w*protect\w*|\w*group\w*"),
    "pygsheets": re.compile(r"apply_format|adjust_\w+|resize|frozen_\w+|sort_range"),
    "azure": re.compile(r"start|stop|begin_\w+"),
    "google.cloud": re.compile(r"start|stop|make_(public|private)"), "databricks.sdk": re.compile(r"(re)?start|stop"),
    "analytics": re.compile(r"track|identify|group|alias|page|screen|flush"), "segment": re.compile(r"track|identify|group|alias|page|screen"),
    "mixpanel": re.compile(r"track|people_\w+|alias|group_\w+|import_data|merge"), "scp": re.compile(r"put\w*"),
    "posthog": re.compile(r"capture\w*|identify|alias|group_identify|set\w*"), "customerio": re.compile(r"identify|track\w*|send_\w+"),
    "statsd": re.compile(r"incr|decr|gauge|timing|timer|set|distribution|histogram|event|send"),
    "celery": re.compile(r"delay|apply_async|send_task|signature|control\.\w+|revoke|purge|retry"),
    "rq": re.compile(r"enqueue\w*|empty|cancel|delete|requeue|schedule\w*"), "huey": re.compile(r"enqueue|schedule|flush|revoke\w*"),
    "dramatiq": re.compile(r"send|send_with_options|enqueue"),
}
#: What gives back a table of rows in the pad, `pd.read_sql(query, connection)`.
_READS_A_TABLE = re.compile(r"(read|scan|from)_\w+|DataFrame|Series|LazyFrame")
#: What an AWS client does beside asking for an operation: it signs, waits, turns pages and moves a file here.
_AWS_HELPERS = re.compile(
    r"client|resource|Session|session|setup_default_session|download_file\w*|generate_presigned_\w+|get_paginator|paginate|get_waiter|wait\w*"
    r"|can_paginate|close|load|reload|all|limit|pages|page_size|meta|build_full_result|search|get_available_\w+|get_credentials|event_hooks"
    r"|set_stream_logger|exists|iter_\w+|read|resend|deserialize|serialize|eq|ne|lt|lte|gt|gte|begins_with|between|is_in|contains|size|attribute_\w+")
#: The operations that run a statement they are handed: Athena, Redshift, Aurora and DynamoDB.
_AWS_STATEMENT_RUNNERS = frozenset({"start_query_execution", "execute_statement", "batch_execute_statement"})
#: What a model works out from what it is handed.
_AWS_COMPUTES = re.compile(r"converse(_stream)?|invoke_model(_with_response_stream)?")
#: The words a service's client names its own parts by. A method that is nothing but them hands back that
#: part, `bucket("a").blob("b")`, and asks the server for nothing until one of the part's methods is called.
_PART_WORDS = frozenset(
    "bucket buckets blob blobs object objects collection collections document documents doc docs table tables dataset datasets "
    "index indexes namespace topic topics subscription subscriptions subscriber publisher queue queues key keys secret secrets version "
    "versions path ref reference session sessions worksheet worksheets sheet sheets spreadsheet spreadsheets workbook board boards card "
    "cards issue issues project projects subreddit subreddits submission redditor hot new top rising controversial stream user users "
    "member members file files folder folders drive drives event events calendar calendars calendarlist channel channels guild database "
    "databases record records row rows col cols column columns cell cells range values value field fields base workspace workspaces "
    "organization organizations org orgs team teams repo repos repository repositories branch branches commit commits release releases "
    "job jobs pipeline pipelines model models registry container containers pod pods node nodes deployment service services api account "
    "accounts customer customers contact contacts deal deals company companies ticket tickets owner owners property properties crm "
    "transaction messages threads labels label page pages block blocks where limit order by offset start end at after before from with "
    "to on select as in using param params parameter args options option batch bulk writer entity entities entry entries group "
    "groups role roles policy environment environments pull pulls pr prs milestone status name names id ids uri url info type me v1 v2 "
    "v3 beta rest web async sync rpc schema open sheet1 default current snapshot snapshots inbox mailbox sensor device devices metric "
    "metrics dashboard dashboards monitor monitors zone zones record_set site sites item items list lists view views space spaces basic "
    "client app conf next previous last latest iter pages context logger retry handlers handler".split()
)
#: The methods a dict, a list, a set or text has: called on what a client gave back, they change data here.
_CONTAINER_METHODS = frozenset(name for kind in (dict, list, set, str) for name in dir(kind) if not name.startswith("_"))
#: A read that gives many: what it hands back is a list of data, or of records each reached on its own.
_GIVES_MANY = re.compile(r"(get|find|fetch|query|read|load)\w*(s|all|list|many)|(list|search|scan|iter)\w*|\w*(all|history|query|pages|rows)")
#: Libraries that carry a connection to another computer over an address on this one.
_TUNNELS = frozenset({"sshtunnel"})
#: The ones that open a connection of their own, whose calls the pad's guard can't tell apart.
_OWN_TRANSPORT = frozenset({
    "paramiko", "pysftp", "fabric", "ftplib", "kafka", "confluent_kafka", "aiokafka", "pika", "nats", "pulsar", "paho",
    "smtplib", "aiosmtplib", "imaplib", "elasticsearch", "opensearchpy", "google.cloud", "googleads", "firebase_admin",
    "docker", "pinecone", "pymilvus", "neo4j",
})
#: Stand-ins for a service that run in this process or in a container here.
_HERE_ALWAYS = frozenset({
    "fakeredis", "mongomock", "testcontainers", "pyfakefs", "aiosmtpd", "pytest_postgresql", "sqlalchemy.create_mock_engine",
})
#: Libraries that read SQL as text, and run none of it.
_READS_SQL_TEXT = frozenset({"sqlglot", "sqlparse", "sqlfluff", "sql_metadata", "sqllineage"})
_ATTACHES = re.compile(r"\bATTACH\b(?=\s+(?:DATABASE\s|IF\s|'|\?))", re.I)
#: What a library's client is told so that it keeps what it is handed on this computer.
_KEPT_HERE_BY: dict[str, tuple[str, frozenset[Any]]] = {
    "wandb": ("mode", frozenset({"offline", "disabled"})), "segment": ("send", frozenset({False})), "analytics": ("send", frozenset({False})),
    "posthog": ("disabled", frozenset({True})),
}
#: What a library's own module has the address it asks by, as `stripe.api_base`.
_ADDRESS_SETTINGS = frozenset({"api_base", "base_url", "api_url", "host", "api_host", "endpoint", "endpoint_url", "azure_endpoint"})
#: Vector stores a client can keep in memory or in a folder here, and what makes such a client.
_FOLDER_STORES = frozenset({"qdrant_client", "pymilvus", "lancedb", "chromadb"})
_HERE_MAKERS = frozenset({"PersistentClient", "EphemeralClient", "connect_to_local", "connect_to_embedded"})
#: Libraries that keep what they log in a folder here until they are given a server's address.
_HERE_UNTIL_TOLD = frozenset({"mlflow"})
#: Libraries that answer a request in this process, in place of the service it names.
_MOCKS = frozenset({
    "responses", "requests_mock", "respx", "moto", "pytest_httpx", "aioresponses", "werkzeug.test", "vcr", "betamax",
    "httpretty", "pook", "mocket",
})
_APP_TRANSPORTS = frozenset({"ASGITransport", "WSGITransport"})
_MOCK_TRANSPORTS = frozenset({"MockTransport", "ASGITransport", "WSGITransport", "ASGIWebSocketTransport"})
#: Browsers a cell drives, and what it does on a page that may change something there.
_BROWSER_LIBRARIES = frozenset({"playwright", "patchright", "pyppeteer", "selenium"})
_BROWSER_ACTIONS = frozenset({
    "click", "dblclick", "tap", "press", "press_sequentially", "type", "fill", "check", "uncheck", "set_checked",
    "select_option", "set_input_files", "submit", "send_keys", "dispatch_event", "evaluate", "execute_script",
})
_BROWSER_VISITS = frozenset({"goto", "get"})
#: Model clients: an answer changes nothing the user owns, a stored file does.
_MODEL_LIBRARIES = frozenset({
    "openai", "anthropic", "huggingface_hub.InferenceClient", "huggingface_hub.AsyncInferenceClient", "google.genai",
    "google.generativeai", "groq", "mistralai", "cohere", "litellm", "deepl",
    "voyageai", "ollama", "together", "replicate", "elevenlabs", "assemblyai", "deepgram", "google.cloud.translate",
    "google.cloud.translate_v2", "google.cloud.vision", "google.cloud.speech", "google.cloud.texttospeech",
    "google.cloud.language", "vertexai", "tavily", "exa_py", "firecrawl", "jina",
})
_MODEL_STORES = frozenset({"files", "uploads", "batches", "fine_tuning", "vector_stores", "containers"})
#: Databases: `write_check` reads the SQL they run, so only text it can't read counts here.
_DATABASE_LIBRARIES = frozenset({
    "psycopg", "psycopg_pool", "psycopg2", "pg8000", "pymysql", "aiomysql", "mysql", "MySQLdb", "pytds", "impala", "hdbcli",
    "motor", "sqlalchemy", "snowflake", "databricks.sql", "pyspark", "peewee", "mongoengine", "google.cloud.bigquery",
    "databricks.sqlalchemy", "databricks.connect", "delta", "duckdb",
    "sqlite3", "pyodbc", "oracledb", "pymssql", "asyncpg", "clickhouse_connect", "clickhouse_driver", "trino",
    "prestodb", "redshift_connector", "vertica_python", "pymongo", "redis", "cassandra", "pandas", "polars", "ibis",
    "connectorx", "adbc_driver_postgresql", "adbc_driver_snowflake", "sqlmodel",
})
#: Databases in the pad's own process.
_OWN_READING = frozenset({"sqlite3", "duckdb"})
#: What a library on top of a database's own client writes a table by.
_TABLE_CHANGES: dict[str, re.Pattern[str]] = {
    "ibis": re.compile(r"insert|(create|drop|truncate|rename)_(table|view|database|schema|catalog)|raw_sql"),
    "adbc_driver_postgresql": re.compile(r"adbc_ingest"), "adbc_driver_snowflake": re.compile(r"adbc_ingest"),
    "delta": re.compile(r"execute\w*|delete|update|vacuum|restoreTo\w+|upgradeTableProtocol|addFeatureSupport|create\w*|replace"),
    "snowflake.snowpark": re.compile(r"save_as_table|insert_into|copy_into_\w+|create_or_replace_\w+|delete|update|merge|put\w*"),
}
#: The records of an object mapper, by the library their class comes from, and what changes a row by one.
_MAPPERS_OF_RECORDS = frozenset({"mongoengine", "peewee", "django", "tortoise", "pony", "beanie", "odmantic", "elasticsearch_dsl"})
_CHANGES_A_RECORD = re.compile(
    r"(a|bulk_|a?bulk_)?(save|create|insert|update|delete|replace|modify|destroy)(_\w+)?|(a?get|update)_or_create|a?bulk_\w+|upsert\w*"
    r"|(create|drop)_(tables?|collection|index\w*)|truncate_table|ensure_indexes|delete_instance")
#: Calls that write a frame or a file into a database's table, whatever client they hang off.
_TABLE_WRITERS = frozenset({
    "to_gbq", "write_pandas", "write_database", "save_as_table", "saveAsTable", "insertInto", "insert_into",
    "load_table_from_dataframe", "load_table_from_json", "load_table_from_file", "load_table_from_uri",
})
#: Modules that send nothing, whatever they are handed.
_LOCAL_LIBRARIES = frozenset({
    "os", "sys", "json", "base64", "hashlib", "hmac", "re", "logging", "urllib.parse", "pathlib", "time", "datetime",
    "pprint", "string", "textwrap", "copy", "itertools", "functools", "collections", "io", "csv", "tempfile", "shutil",
    "dotenv", "jwt", "typing", "dataclasses", "yaml", "tomllib", "secrets", "uuid", "shlex", "getpass",
    "configparser", "queue", "multiprocessing", "concurrent", "threading", "contextlib", "math", "statistics", "pydantic",
})
#: Frameworks whose `.post("/path")` declares a route or tests one in this process.
_SERVER_LIBRARIES = frozenset({
    "fastapi", "starlette", "flask", "django", "sanic", "bottle", "litestar", "aiohttp.web", "aiohttp.test_utils", "falcon", "quart",
})

# ── What a method's name says it does ─────────────────────────────────────

_READ_WORDS = frozenset(
    "get list read search find fetch query describe retrieve count head info history replies lookup download scan "
    "select filter iter paginate show view status test check exists members export load items all first page pages "
    "profile permalink schema ls stat fetchall fetchone peek poll receive tail watch validate estimate preview diff compare "
    "login connect authenticate auth whoami me noop listdir nlst mlsd retr retrbinary retrlines cwd pwd translate "
    "transcribe detect classify embed summarize recognize analyze extract parse geocode directions synthesize "
    "cat health stats mget msearch knn aggregate indices ttl".split()
)
_WRITE_WORDS = frozenset(
    "create add append insert update upsert put post send delete remove publish upload write patch replace merge "
    "archive unarchive invite kick invoke trigger submit copy move rename share unshare grant revoke cancel refund "
    "charge pay transfer approve reject assign comment reply forward react modify trash untrash clear register "
    "subscribe transition sync push deploy terminate reboot tag untag associate attach schedule restore purge drop "
    "truncate notify alert message email mail dm tweet broadcast bulk ingest log track emit produce enqueue book order "
    "buy sell import stor storbinary storlines exec sendall set fire store expunge pushadd invalidate unlink edit".split()
)
_READ_LEADS = frozenset({"get", "list", "search", "find", "fetch", "describe", "read", "download", "is", "has"})
#: What a service's client changes a record with, where the same word on other objects changes nothing outside.
_SERVICE_WRITES = re.compile(
    r"(save|finalize|void|pause|resume|suspend|confirm|capture|reopen|resolve|accept|decline|dismiss|pin|unpin|mute|unmute"
    r"|lock|unlock|enable|disable|activate|deactivate|uninstall)(_(?!session\b)\w+)?")
#: The ones that save what they hold in a file here.
_SAVES_HERE = frozenset({"mlflow", "huggingface_hub", "discord", "docker", "zeep", "suds"})
#: Methods that open, close or shape, and say nothing about a write.
_NEUTRAL_METHODS = frozenset({
    "close", "connect", "login", "quit", "starttls", "ehlo", "commit", "rollback", "auth", "authenticate", "configure",
    "set_debuglevel", "disconnect", "strip", "split", "startswith", "endswith", "encode", "decode", "lower", "upper",
    "format", "join", "keys", "values", "items", "setdefault", "set_missing_host_key_policy", "load_host_keys",
    "load_system_host_keys", "from_transport", "open_sftp", "invoke_shell",
})
#: What signs in, waits, or makes an object here from what it is handed, and changes nothing outside.
_SHAPES = re.compile(
    r"sign_(in|out)|logout|wait\w*|sleep|refresh|reload|next|run|(with|as|to|from|is|has|by|on|in|for)_\w+|\w+_from_\w+|\w+_(path|url|uri)")
#: What a date, text, a digest or a table of data has, and a client's own objects have not.
_DATA_HAS = re.compile(
    r"isoformat|strftime|timestamp|total_seconds|date|time|astimezone|(iso)?weekday|isocalendar|hexdigest|digest|(set|reset)_index|dropna|fillna"
    r"|sort_(values|index)|groupby|drop_duplicates|nlargest|value_counts|astype|(starts|ends)with|r?split|splitlines|r?partition|[lr]?strip"
    r"|lower|upper|casefold|capitalize|remove(prefix|suffix)|zfill|[lr]just|encode|decode")
_DATE_PARTS = frozenset({"year", "month", "day", "hour", "minute", "second", "microsecond", "tzinfo", "fold"})
#: The parts of a client's answer that hold its data, `r.data`, where another part is a sheet or a table on the server.
_ANSWER_DATA = frozenset({
    "data", "properties", "fields", "labels", "metadata", "results", "records", "rows", "tags", "headers", "attributes", "payload", "content",
})
#: A library's own function that gives back a client, `create_client(url, key)`, where a client's method makes a record.
_MAKES_A_CLIENT = re.compile(r"(create|make|build|new|open|init)_(\w+_)?(client|connection|conn|engine|pool)")
#: Methods that turn a client's answer into data of the pad's own.
_GIVES_DATA = frozenset({
    "to_dataframe", "to_geodataframe", "to_pandas", "to_polars", "to_arrow", "to_dict", "to_list", "to_dicts", "to_json",
    "to_numpy", "tolist", "json", "model_dump", "model_dump_json", "as_dict", "readlines", "raw_data", "get_all_records", "get_all_values",
})
#: What a session's row comes out of.
_LOADS_ROWS = frozenset({"get", "get_one", "query", "scalar", "scalars", "scalar_one", "scalar_one_or_none", "execute", "exec", "first", "one", "all"})
#: The methods of an AWS client that give back a dict, whose own methods send nothing, beside each `describe_...` or `get_...` that reads.
_AWS_ANSWERS = frozenset({"paginate", "query", "scan"})
#: Methods a record a client gave back is changed by, with nothing else said.
_CHANGES_ITSELF = frozenset({
    "save", "publish", "unpublish", "delete", "destroy", "archive", "unarchive", "trash", "restore", "remove", "cancel",
    "close_issue", "merge", "submit", "send", "approve", "reject", "activate", "deactivate", "enable", "disable",
})
#: Methods that write by their name and that a list, a dict, text or a table of data has too.
_CHANGES_DATA_TOO = _CHANGES_ITSELF | frozenset({
    "append", "add", "insert", "update", "replace", "merge", "copy", "move", "drop", "clear", "assign", "truncate", "order", "log", "set",
    "add_prefix", "add_suffix", "drop_duplicates", "drop_nulls", "drop_vars", "set_index", "set_axis", "set_flags", "merge_asof",
})
_TEST_CLIENTS = frozenset({"test_client", "TestClient", "test_request_context"})
#: What a client is handed its connection's settings by, when another call makes them.
_CONNECTION_ARGUMENTS = frozenset({"", "parameters", "connection", "config", "bind"})
#: What a client's setting is called, as `set_token` sets: nothing leaves this computer by it.
_SETTINGS = frozenset(
    "token key config timeout header headers session credentials url uri host region endpoint logger level proxy "
    "options option experiment log debug version default".split()
)
#: What gets a token to sign in with.
_GETS_A_TOKEN = frozenset({"acquire", "refresh", "exchange", "request", "obtain", "generate"})

Verdict = Literal["read", "write", "unknown"]


def _written_out(node: ast.AST) -> str:
    """The node's code, with a text of several lines in triple quotes, so a person reads the message by its lines."""
    code = ast.unparse(node)
    for n in ast.walk(node):
        text = n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else ""
        # Python's own writing stays where it uses a backslash for more than the lines: a hidden character, or a quote.
        if "\n" in text.strip() and "\\" not in repr(text).replace("\\n", "") and "'''" not in text and not text.endswith("'"):
            code = code.replace(repr(text), f"'''{text}'''")
    return code


def _opening(statement: ast.AST) -> str:
    """A statement that makes a value, or the first line of one with a body: `for row in rows:`."""
    if isinstance(statement, ast.comprehension):
        return f"for {ast.unparse(statement.target)} in {ast.unparse(statement.iter)}"
    if getattr(statement, "body", None) and isinstance(statement, ast.stmt):
        return ast.unparse(statement).partition("\n")[0]
    return _written_out(statement)


def _name_verdict(name: str) -> Verdict:
    """What a method's name says it does, by its words."""
    if name[:1].isupper():
        return "unknown"
    words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)]
    if words[:1] and (
        words[0] in _GETS_A_TOKEN and "token" in words
        or words[0] in ("set", "clear") and _SETTINGS & set(words[1:]) and not {"tag", "tags", "alias", "label", "labels"} & set(words[1:])
    ):
        return "read"
    if words[1:] == ["by"] and words[0] in ("order", "group", "sort"):
        return "read"  # `db.collection("a").order_by("b")`
    if any(joins in ("and", "or") and then in _WRITE_WORDS for joins, then in itertools.pairwise(words)):
        return "write"  # `find_one_and_update`, `get_or_create`
    if words and words[0] not in _READ_LEADS and any(w in _WRITE_WORDS for w in words):
        return "write"
    return "read" if words[:1] and (words[0] in _READ_LEADS or any(w in _READ_WORDS for w in words)) else "unknown"


def _credential_names(text: str) -> set[str]:
    """The saved connections' variables a text names."""
    return set(re.findall(r"\bDS_\w+", text))


def _comes_from(dotted: str, libraries: AbstractSet[str]) -> bool:
    return any(dotted == name or dotted.startswith(f"{name}.") for name in libraries)


# ── SQL ───────────────────────────────────────────────────────────────────

_SQL_RUNNERS = frozenset({
    "execute", "executemany", "executescript", "read_sql", "read_sql_query", "fetch", "fetchrow", "fetchval",
    "exec_driver_sql", "sql", "query", "query_df", "command",
})
_SQL_FILE_LIMIT = 400_000


def _with_holes(text: str) -> str:
    """A text whose run-time parts are `HOLE`s, with `write_check`'s placeholder for each, which its SQL reader knows."""
    return text.replace(HOLE, f"{wc._HOLE}0{wc._HOLE_END}")


def _sql_reads(text: str | None) -> bool:
    """Whether the SQL a program or a request carries only reads."""
    return text is not None and bool(text.strip()) and only_reads(_with_holes(text))


def _sql_file_reads(path: str) -> bool:
    files = glob.glob(path) if any(c in path for c in "*?[") else [path]
    return bool(files) and all(
        os.path.isfile(f) and os.path.getsize(f) < _SQL_FILE_LIMIT
        and only_reads(Path(f).read_text(encoding="utf-8", errors="replace"))
        for f in files
    )


# ── Reading a value ───────────────────────────────────────────────────────

_PASS_THROUGH_CALLS = frozenset({
    "json.dumps", "orjson.dumps", "ujson.dumps", "bytes", "str", "dict", "gzip.compress", "zlib.compress",
    "textwrap.dedent", "urllib.parse.urlencode", "json.loads",
})
_PASS_THROUGH_METHODS = frozenset({"encode", "decode", "strip", "dedent"})
_LITERAL_NODES = (ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Set, ast.UnaryOp, ast.USub)
_ENVIRONMENT_READS = frozenset({"os.environ.get", "os.getenv", "os.environ.pop"})
_PLAIN_BUILTINS = frozenset({
    "print", "len", "bool", "isinstance", "type", "hash", "sorted", "any", "all", "repr", "id", "int", "float",
    "range", "min", "max", "sum",
})
#: Methods that hand a client its credential after it is made.
_SETS_ON = re.compile(r"update|login|auth\w*|set_\w+|connect|configure")
_MODEL_ADDRESSES = frozenset({"OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"})
#: Arguments the card leaves off: the address, shown on its own, and those that carry no content.
_QUIET_ARGUMENTS = frozenset({
    "url", "method", "headers", "timeout", "auth", "verify", "token", "cookies", "proxies", "cert", "ssl",
    "allow_redirects", "follow_redirects", "stream",
})
_PART_CHARS = 2000
#: How much of the code that makes a part the card is given: its statements, how far a name is followed, and
#: how many of the pieces that only the run knows are named, each by its first characters.
_MAKING_STATEMENTS = 12
_MAKING_DEPTH = 3
_PIECES_NAMED = 8
_PIECE_CHARS = 80
_MAKES_A_MAIL = re.compile(r"email\.(message|mime\.\w+)\.(EmailMessage|Message|MIME\w+)")
_FILLS_A_MAIL = frozenset({"set_content", "add_alternative", "attach", "set_payload", "add_attachment"})
#: The arguments a client takes its server's address by, and the clients that find one here with none given.
_ADDRESS_ARGUMENTS = frozenset({
    "host", "hosts", "hostname", "server", "endpoint_url", "base_url", "url", "uri", "dsn", "bootstrap_servers",
    "bootstrap.servers", "conninfo", "address", "broker", "broker_url", "api_base",
})
#: The arguments that hold several addresses, each by a name.
_ADDRESSES_BY_NAME = frozenset({"base_addresses"})
#: The clients that connect to this computer when they are given no address. libpq's aren't among them: they take `PGHOST` from the environment.
_HERE_BY_DEFAULT = frozenset({
    "statsd.StatsClient", "statsd.TCPStatsClient",
    "redis.Redis", "redis.StrictRedis", "pymongo.MongoClient", "pymongo.AsyncMongoClient", "pika.ConnectionParameters",
    "motor.motor_asyncio.AsyncIOMotorClient", "pymysql.connect", "mysql.connector.connect", "aiomysql.connect", "aiomysql.create_pool",
})
#: The arguments that may hold such a client's address: a positional one or `**settings`, a pool, or a file of settings.
_MAY_NAME_A_SERVER = _ADDRESS_ARGUMENTS | {"", "connection_pool", "read_default_file", "option_files"}


def _plain(text: str) -> str:
    """`write_check`'s numbered placeholders as the one `known_reads` reads."""
    return wc._NUMBERED_HOLE.sub(HOLE, text)


def _shown(text: str) -> str:
    """A command's text for the card: credentials scrubbed, a run-time part in braces."""
    return scrub_output(
        wc._NUMBERED_HOLE.sub("{...}", text).replace(wc._HOLE, "{...}").replace(wc._NOT_LITERAL, "{...}")
        .replace(HOLE, "{...}")
    )


class _ItemOf(ast.expr):
    """An item of what an installed library gave, `value[key]`: it has the library, and is data or a record of its own, none of
    the library's clients."""

    _fields = ("value", "key")
    value: ast.AST
    key: ast.AST | None


def _call_chain(node: ast.AST) -> tuple[ast.AST, list[str]]:
    """What a call goes through, from its root: `svc.users().send` is `svc`, then `users` and `send`."""
    names: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, (ast.Subscript, ast.Await, _ItemOf)):
            node = node.value
        else:
            return node, names[::-1]


def _method_name(func: ast.expr) -> str:
    """A method with what it is reached through, less the arguments: `drive.files().create`."""
    if isinstance(func, ast.Attribute):
        return f"{_method_name(func.value)}.{func.attr}"
    if isinstance(func, ast.Call):
        return f"{_method_name(func.func)}()"
    return func.id if isinstance(func, ast.Name) else "..."


def _chain_calls(node: ast.AST) -> Iterator[ast.Call]:
    """The calls a value goes through, the last first."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript, ast.Await, _ItemOf)):
        if isinstance(node, ast.Call):
            yield node
            node = node.func
        else:
            node = node.value


def _yields(function: wc.Function) -> bool:
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(function))


def _place_in(binding: wc._Binding, name: str) -> tuple[int, ...] | None:
    """Where the target that binds a name has it: `(1, 0)` for `b` in `for a, (b, c) in rows`, and `()` for a name alone.
    None when it can't be told."""
    parent = binding.cell.parents.get(binding.value)
    if binding.how == "value":
        return ()
    targets = parent.targets if isinstance(parent, ast.Assign) else [getattr(parent, "target", None) or getattr(parent, "optional_vars", None)]
    todo: list[tuple[tuple[int, ...], ast.AST | None]] = [((), target) for target in targets]
    for path, target in todo:
        if isinstance(target, ast.Name) and target.id == name:
            return path
        if isinstance(target, (ast.Tuple, ast.List)):
            todo += [((*path, i), t) for i, t in enumerate(itertools.takewhile(lambda t: not isinstance(t, ast.Starred), target.elts))]
    return None


def _once(read: Callable[..., Any]) -> Callable[..., Any]:
    """A `_Values` method that follows a value back through names and calls, asked once about
    each value at each depth. Without it, a function that calls itself in five places is
    followed five times at every step. What a call passes is part of the question (`call_key`).
    Two uses of a name that may hold the same values are one question (`_Values.same`)."""
    @functools.wraps(read)
    def asked(self: _Values, node: ast.AST | None, *more: Any, depth: int = 0) -> Any:
        if isinstance(node, ast.Name) and read.__name__ != "one":
            node = self.same(node)
        key = (read.__name__, self.reader.call_key(), id(node), more, depth)
        if key not in self.found:
            self.found[key] = (node, read(self, node, *more, depth=depth))  # The node keeps its id its own.
        return self.found[key][1]
    return asked


def _is_a_property(method: wc.Function) -> bool:
    """Whether a method is read as a value: `@property`, or `@cached_property`."""
    return not isinstance(method, ast.Lambda) and any(wc._last_name(d) in ("property", "cached_property") for d in method.decorator_list)


#: What hands back the items of the collection it is handed, by the last part of its name.
_HOLDS_THE_SAME = frozenset({
    "list", "sorted", "reversed", "tuple", "iter", "aiter", "set", "frozenset", "deque", "islice", "chain", "cycle", "takewhile", "dropwhile",
    "filter", "filterfalse", "sample", "choices", "nlargest", "nsmallest", "tqdm", "track",
})
#: What hands back one of the items of the collection it is handed, and a method of the pad's own collection that does.
_GIVES_AN_ITEM = frozenset({"next", "anext", "min", "max", "choice", "random.choice"})
_TAKES_AN_ITEM = frozenset({"pop", "popleft", "get", "setdefault"})
#: What gives back a function that runs the one it is handed.
_WRAPS_A_FUNCTION = re.compile(r"(contextlib\.)?(async)?contextmanager|functools\.(partial|cache|lru_cache|wraps)")
#: What hands back what it is handed, or the same made again.
_HANDS_BACK = frozenset({
    "copy.copy", "copy.deepcopy", "contextlib.closing", "contextlib.aclosing", "contextlib.nullcontext", "asyncio.run", "asyncio.wait_for",
})
#: What keeps each value it is handed under the name it is handed by.
_KEEPS_NAMED_VALUES = frozenset({"types.SimpleNamespace", "argparse.Namespace"})


class _Values:
    """Reads what a value in a cell holds, through the names that lead to it."""

    def __init__(self, reader: wc._Reader) -> None:
        self.reader = reader
        self.found: dict[object, tuple[ast.AST | None, Any]] = {}
        self._kept: dict[str, bool] = {}
        self._uses: dict[int, tuple[ast.Name, ast.Name]] = {}
        self._first_uses: dict[object, ast.Name] = {}

    def same(self, node: ast.Name) -> ast.Name:
        """The first use of a name that the check met with the same values as `node`."""
        if id(node) not in self._uses:
            holds = (node.id, self.reader.import_of(node), *(id(b) for b in self.reader.bindings_of(node.id, node=node)))
            self._uses[id(node)] = (node, self._first_uses.setdefault(holds, node))
        return self._uses[id(node)][1]

    @functools.cached_property
    def doubles(self) -> list[_Double]:
        """The test doubles of the checked code (`_doubles`)."""
        return _doubles(self)

    @functools.cached_property
    def _calls(self) -> dict[str, list[tuple[wc._Cell, ast.Call]]]:
        """Every call of the conversation's code, by the last part of its name."""
        out: dict[str, list[tuple[wc._Cell, ast.Call]]] = {}
        for cell in self.reader.cells:
            for call in cell.calls:
                out.setdefault(wc._last_name(call.func), []).append((cell, call))
        return out

    @functools.cached_property
    def _handed(self) -> dict[str, list[tuple[ast.Call, int]]]:
        """The calls that hand a function to what calls it, `pool.submit(close, issue)`, by the function's name, with its place."""
        out: dict[str, list[tuple[ast.Call, int]]] = {}
        for runner in _CALLS_WITH_THE_REST | _CALLS_FOR_EACH:
            for _, call in self._calls.get(runner, ()):
                for i, arg in enumerate(call.args):
                    if isinstance(arg, ast.Name):
                        out.setdefault(arg.id, []).append((call, i))
        return out

    @functools.cached_property
    def _attributes_set(self) -> list[tuple[ast.Attribute, ast.expr]]:
        """Each attribute the code sets, with its value: `request.data = body`."""
        return [(target, node.value) for cell in self.reader.cells for node in ast.walk(cell.tree) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Attribute)]

    @functools.cached_property
    def _set_by_name(self) -> dict[tuple[str, str], ast.expr]:
        """The first value the code sets on an attribute of a name, by both names."""
        out: dict[tuple[str, str], ast.expr] = {}
        for target, value in self._attributes_set:
            if isinstance(target.value, ast.Name):
                out.setdefault((target.value.id, target.attr), value)
        return out

    @_once
    def one(self, node: ast.AST, *, depth: int = 0) -> ast.AST:
        """What a name holds, when it surely holds one thing; else the name."""
        for _ in range(8 - depth):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and len(kept := self.held(node)) == 1:
                node = kept[0]
                continue
            if not isinstance(node, ast.Name):
                break
            passed = self.reader.argument_of(node)
            if passed is not None:
                node = passed.node
                continue
            found = self.reader.bindings_of(node.id, node=node)
            if len(found) != 1 or found[0].how != "value" or self.reader.list_growth(name=node.id, binding=found[0]):
                break
            node = found[0].value
        return node

    def unwrap(self, node: ast.AST) -> ast.AST:
        """A value under the calls that only change how it is written, as `json.dumps(x).encode()` is `x`."""
        for _ in range(8):
            node = self.one(node)
            if isinstance(node, ast.Await):
                node = node.value
            elif isinstance(node, ast.Call) and node.args and self.reader.dotted(node.func) in _PASS_THROUGH_CALLS:
                node = node.args[0]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _PASS_THROUGH_METHODS):
                node = node.func.value
            else:
                break
        return node

    def text(self, node: ast.AST | None) -> str | None:
        """A value's text, `HOLE` where the code picks a part; None when none of it is written out."""
        if node is None:
            return None
        node = self.unwrap(node)
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            return node.value.decode("utf-8", errors="replace")
        if isinstance(node, ast.Call) and _comes_from(self.reader.dotted(node.func), _GIVES_THE_SCHEMA_QUESTION):
            return "query IntrospectionQuery { __schema { queryType { name } } }"
        text = _plain(wc._url_text(node, self.reader))
        if text.replace(HOLE, "").strip():
            return text
        built = wc._sql_text(node, self.reader)
        return None if built is None else _plain(built)

    def fields(self, node: ast.AST | None) -> dict[str, ast.AST] | None:
        """The keys a dict visibly holds, with their values; None when the check can't read them all."""
        if node is None:
            return None
        node = self.unwrap(node)
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                return None
            return {str(key.value): value for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant)}
        if isinstance(node, ast.Call) and self.reader.dotted(node.func) == "dict" and not node.args:
            return {k.arg: k.value for k in node.keywords if k.arg}
        return None

    def body(self, node: ast.AST | None, *, depth: int = 0) -> BodyFields | None:
        """A request's body as `known_reads` takes it."""
        if node is None:
            return None
        held = self.fields(node)
        listed = self.unwrap(node) if depth else None
        if isinstance(listed, (ast.List, ast.Tuple)):
            return [self.body(one, depth=depth + 1) for one in listed.elts]  # Several queries in one request.
        if held is None:
            text = self.text(node)
            return None if text is None else json_fields(text)
        return {
            name: inner if depth < 4 and (inner := self.body(value, depth=depth + 1)) is not None else self.text(value)
            for name, value in held.items()
        }

    # Where a value comes from

    @_once
    def held(self, node: ast.AST, *, depth: int = 0) -> tuple[ast.AST, ...]:
        """What an expression may hold, one step back: a name's values, what the pad's own function returns, a part of an
        object the pad's own class makes, an item of a collection, or what `next` or `copy` is handed. Empty for what an
        installed library gives, and for a value the code writes out."""
        out: Iterable[ast.AST] = ()
        if depth > 8:
            return ()
        if isinstance(node, ast.Name):
            out = self._held_by_name(node, depth=depth)
        elif isinstance(node, (ast.Await, ast.NamedExpr)):
            out = [node.value]
        elif isinstance(node, (ast.IfExp, ast.BoolOp)):
            out = node.values if isinstance(node, ast.BoolOp) else [node.body, node.orelse]
        elif isinstance(node, ast.Attribute):
            out = self._held_by_part(node, depth=depth)
        elif isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            out = self.items(node.value, node.slice, depth=depth + 1)
        elif isinstance(node, ast.Call):
            out = self._given_by(node, depth=depth)
        return tuple(dict.fromkeys(value for value in out if value is not node))

    @_once
    def ends(self, node: ast.AST, *, depth: int = 0) -> tuple[ast.AST, ...]:
        """What a value is in the end, `held` step by step as far as the code goes."""
        steps = self.held(node, depth=depth) if depth <= 8 else ()
        return tuple(dict.fromkeys(end for value in steps for end in self.ends(value, depth=depth + 1))) or (node,)

    @staticmethod
    def _known(items: Sequence[ast.AST]) -> Sequence[ast.AST]:
        """The items of a collection, or none when the code says nothing of any."""
        return items if not all(isinstance(item, _ItemOf) for item in items) else ()

    def _held_by_name(self, node: ast.Name, *, depth: int) -> Iterator[ast.AST]:
        if self.reader.import_of(node) is not None:
            return
        for binding in self.reader.bindings_of(node.id, node=node):
            if binding.how == "param":
                yield from self.passed(binding, node.id, depth=depth)
                continue
            path = _place_in(binding, node.id)
            parent = binding.cell.parents.get(binding.value)
            if binding.how == "element" or isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
                values = self.walked(binding.value, depth=depth + 1)
            elif isinstance(parent, ast.withitem):
                values = self._entered(binding.value, depth=depth + 1)
            else:
                values = [binding.value]
            for value in values:
                yield from [value] if path == () else self._at(value, path, depth=depth + 1)

    def _at(self, value: ast.AST, path: tuple[int, ...] | None, *, depth: int) -> list[ast.AST]:
        """The part of a value that a target takes at `path`: `b` of `a, (b, c) = value` is at `(1, 0)`."""
        if path == ():
            return [value]
        out: list[ast.AST] = []
        for end in self.ends(value, depth=depth) if path is not None else ():
            if isinstance(end, (ast.Tuple, ast.List)) and len(end.elts) > path[0] and not any(isinstance(e, ast.Starred) for e in end.elts):
                out += self._at(end.elts[path[0]], path[1:], depth=depth)
        return out or [_ItemOf(value, None)]

    def _entered(self, value: ast.AST, *, depth: int) -> list[ast.AST]:
        """What `with value as x` gives `x`: what a `@contextmanager` of the pad's own yields, or the value itself."""
        made = [f for f in self.functions_of(value.func, depth=depth) if _yields(f)] if isinstance(value, ast.Call) else []
        return [n.value for f in made for n in ast.walk(f) if isinstance(n, ast.Yield) and n.value is not None] or [value]

    def functions_of(self, func: ast.expr, *, depth: int = 0) -> list[wc.Function]:
        """The pad's own functions that calling `func` runs: by a name, a method of an object of the pad's, or through what wraps one,
        `contextmanager(get_db)`."""
        if isinstance(func, ast.Name):
            return self.reader.pad_callables(node=func)
        if isinstance(func, ast.Attribute):
            return [m for cls, _ in self.objects(func.value, depth=depth) for m in self._methods_of(cls, func.attr) if not _is_a_property(m)]
        if isinstance(func, ast.Call) and func.args and _WRAPS_A_FUNCTION.fullmatch(self.reader.dotted(func.func)):
            return self.functions_of(func.args[0], depth=depth)
        return []

    def _given_by(self, node: ast.Call, *, depth: int) -> Iterator[ast.AST]:
        name, last = self.reader.dotted(node.func), wc._last_name(node.func)
        if name in _HANDS_BACK or name.rpartition(".")[2] == "cast" and len(node.args) == 2:
            yield from node.args[-1:]
        elif name == "getattr" and len(node.args) > 1:
            yield ast.copy_location(ast.Subscript(node.args[0], node.args[1], ast.Load()), node)
        elif name in _GIVES_AN_ITEM and node.args:
            several = name in ("min", "max") and len(node.args) > 1
            yield from node.args if several else self.walked(node.args[0], depth=depth + 1)
        elif functions := self.functions_of(node.func, depth=depth + 1):
            yield from (value for f in functions if not _yields(f) for value in self.reader.returns(func=f))
        elif last in _TAKES_AN_ITEM and isinstance(node.func, ast.Attribute):
            taken = self.items(node.func.value, node.args[0] if node.args else None, depth=depth + 1)
            yield from taken if last in ("pop", "popleft") else self._known(taken)

    def walked(self, node: ast.AST, key: ast.AST | None = None, *, depth: int) -> Sequence[ast.AST]:
        """What a loop over a collection gives in turn, or the one at the place `key`: of a dict, its keys."""
        ends = self.ends(node, depth=depth)
        if all(isinstance(end, (ast.Dict, ast.DictComp)) for end in ends):
            return [key for end in ends for key in ([end.key] if isinstance(end, ast.DictComp) else end.keys) if key is not None]
        return self.items(node, key, depth=depth)

    @_once
    def items(self, node: ast.AST, key: ast.AST | None = None, *, depth: int = 0) -> tuple[ast.AST, ...]:
        """The items of a collection, or the one that `key` names where the code says which. An item of what an installed
        library gave is `_ItemOf` that answer."""
        out: list[ast.AST] = []
        inner = functools.partial(self.items, depth=depth + 1)
        if depth > 8:
            pass
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            at = wc._whole_number(key) if key is not None else None
            starred = any(isinstance(e, ast.Starred) for e in node.elts)
            picked = node.elts if at is None or starred or not -len(node.elts) <= at < len(node.elts) else [node.elts[at]]
            out = [value for e in picked for value in (inner(e.value) if isinstance(e, ast.Starred) else [e])]
        elif isinstance(node, ast.Dict):
            pairs = list(zip(node.keys, node.values, strict=True))
            named = [v for k, v in pairs if isinstance(k, ast.Constant) and isinstance(key, ast.Constant) and k.value == key.value]
            out = named[-1:] or [value for k, v in pairs for value in (inner(v) if k is None else [v])]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            out = [node.value if isinstance(node, ast.DictComp) else node.elt]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
            out = [*inner(node.left), *inner(node.right)]
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            out = [*inner(node.value)]
        elif isinstance(node, ast.Call) and (found := self._items_given_by(node, key, depth=depth)):
            out = found
        else:
            out = [value for held in self.held(node, depth=depth) for value in inner(held, key)]
            if isinstance(node, ast.Name):
                out += self._added(node, depth=depth)
        return tuple(dict.fromkeys(out)) or (() if is_a_display(node) else (_ItemOf(node, key),))

    def _added(self, node: ast.Name, *, depth: int) -> Iterator[ast.AST]:
        """What the code adds to the collection a name holds: `rows.append(x)`, `rows += more`, `rows[k] = x`."""
        for binding in self.reader.bindings_of(node.id, node=node) if self.reader.import_of(node) is None else ():
            grown = self.reader.list_growth(name=node.id, binding=binding) if binding.how == "value" else ()
            for change, _ in grown if not isinstance(grown, wc._Unknown) else self.reader.growth(node.id, binding):
                site = change.site
                many = isinstance(site, ast.AugAssign) or isinstance(site, ast.Call) and wc._last_name(site.func) in ("extend", "update") or (
                    isinstance(site, ast.Assign) and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Slice) for t in site.targets))
                yield from self.items(change.value, depth=depth + 1) if many else [change.value]
        for cell, call in self._calls.get("setdefault", ()):
            # `by_day.setdefault(day, []).append(event)`
            outer, root = cell.parents.get(cell.parents.get(call)), wc._root_of(call.func)
            if isinstance(outer, ast.Call) and wc._last_name(outer.func) in ("append", "add") and isinstance(root, ast.Name) and root.id == node.id:
                yield from outer.args[:1]

    def _items_given_by(self, node: ast.Call, key: ast.AST | None, *, depth: int) -> list[ast.AST]:
        """The items of what a call gives back, where the code says: `sorted(rows)`, `zip(a, b)`, `clients.items()`, the pad's own function."""
        inner = functools.partial(self.items, depth=depth + 1)
        last, args = wc._last_name(node.func), [a.value if isinstance(a, ast.Starred) else a for a in node.args]
        functions = self.functions_of(node.func, depth=depth + 1)
        if functions:
            out = [value for f in functions if not _yields(f) for ret in self.reader.returns(func=f) for value in inner(ret, key)]
            for n in (n for f in functions if _yields(f) for n in ast.walk(f)):
                out += [n.value] if isinstance(n, ast.Yield) and n.value is not None else inner(n.value) if isinstance(n, ast.YieldFrom) else []
            return out
        root = _call_chain(node.func)[0]
        if isinstance(node.func, ast.Attribute) and not (isinstance(root, ast.Name) and self.reader.import_of(root)):
            held = self._known(inner(node.func.value, key)) if last in ("values", "copy", "items", "elements") else ()
            return [ast.Tuple([ast.Constant(None), value], ast.Load()) for value in held] if last == "items" else list(held)
        if last == "from_iterable" and args:
            return [value for held in inner(args[0]) for value in inner(held)]
        walked = functools.partial(self.walked, depth=depth + 1)
        if last == "enumerate" and args:
            return [ast.Tuple([ast.Constant(0), value], ast.Load()) for value in walked(args[0])]
        if last in ("zip", "zip_longest", "product") and args:
            each = [walked(a) for a in args]
            return [ast.Tuple([held[i % len(held)] for held in each], ast.Load()) for i in range(max(map(len, each)))] if all(each) else []
        if last in _HOLDS_THE_SAME and args:
            second = last in ("filter", "filterfalse", "takewhile", "dropwhile", "nlargest", "nsmallest")
            given = args if last == "chain" else args[1:2] if second else args[:1]
            return [value for a in given for value in walked(a, key)]
        if last == "map" and len(args) > 1:
            return [value for f in self.functions_of(args[0], depth=depth + 1) for value in self.reader.returns(func=f)]
        return []

    @_once
    def is_data(self, node: ast.AST, plain: bool, *, depth: int = 0) -> bool:
        """Whether a value is data that a client gave back, which its own methods change here alone: a list of rows, an entry of
        an answer, or a loop's `row` of them. `plain` leaves out what may have such methods of its own, `issue.update(state="x")`."""
        # A name that is given its own value again, `s = s.strip()`, comes to that depth: its other values say what it is.
        return depth > 8 or all(self._holds_data(end, plain, depth=depth + 1) for end in self.ends(node))

    def _holds_data(self, end: ast.AST, plain: bool, *, depth: int) -> bool:
        if isinstance(end, _ItemOf):
            by_name = isinstance(end.key, ast.Constant) and isinstance(end.key.value, str)
            return not plain or by_name or self.is_data(end.value, plain, depth=depth)
        if isinstance(end, ast.Attribute):
            return not plain and end.attr in _ANSWER_DATA and all(self._is_an_answer(owner, depth=depth) for owner in self.ends(end.value))
        if isinstance(end, ast.Call) and isinstance(end.func, ast.Attribute):
            many = not plain and _GIVES_MANY.fullmatch(end.func.attr) is not None
            return many or end.func.attr in _CONTAINER_METHODS and self.is_data(end.func.value, plain, depth=depth)
        return is_a_display(end)

    def _is_an_answer(self, end: ast.AST, *, depth: int) -> bool:
        """Whether a value is what a client's method gave back, and not the client or a part of it."""
        if isinstance(end, ast.Call):
            return len(list(_chain_calls(end))) > 1 or _name_verdict(wc._last_name(end.func)) == "read"
        return self.is_data(end, False, depth=depth)

    # An object of the pad's own class

    def objects(self, node: ast.AST, *, depth: int = 0) -> list[tuple[ast.ClassDef, ast.Call | None]]:
        """The pad's own classes that a value is an instance of, each with the call that made it, or is itself."""
        if not self.reader.classes:
            return []
        if isinstance(node, ast.Name) and (around := self._class_around(node)) is not None:
            return [(around, None)]
        out: list[tuple[ast.ClassDef, ast.Call | None]] = []
        for end in self.ends(node, depth=depth):
            maker = end.func if isinstance(end, ast.Call) else end
            if isinstance(maker, ast.Name) and self.reader.import_of(maker) is None and (cls := self.reader.classes.get(maker.id)) is not None:
                out.append((cls, end if isinstance(end, ast.Call) else None))
        return out

    def _class_around(self, node: ast.Name) -> ast.ClassDef | None:
        """The class whose method `node` is the first parameter of, as `self` is."""
        for binding in self.reader.bindings_of(node.id, node=node):
            function = binding.value
            holder = binding.cell.parents.get(function)
            if binding.how == "param" and isinstance(holder, ast.ClassDef) and isinstance(function, FUNCTIONS):
                params = [*function.args.posonlyargs, *function.args.args]
                if params and params[0].arg == node.id:
                    return holder
        return None

    def _family(self, cls: ast.ClassDef) -> list[ast.ClassDef]:
        """A class of the pad's with those it comes from, and then those that come from it."""
        above = [cls]
        for held in above:
            above += [c for c in self._bases_of(held) if c not in above]
        return [*above, *(c for c in self.reader.classes.values() if c not in above and cls in self._bases_of(c))]

    def _bases_of(self, cls: ast.ClassDef) -> list[ast.ClassDef]:
        """The pad's own classes that a class names as its bases: `Repo` for `class Orders(Repo[Order])`."""
        named = [b.value if isinstance(b, ast.Subscript) else b for b in cls.bases]
        return [c for b in named if isinstance(b, ast.Name) and (c := self.reader.classes.get(b.id)) is not None]

    def _methods_of(self, cls: ast.ClassDef, name: str) -> list[wc.Function]:
        return next(([m] for held in self._family(cls) if (m := wc._class_member(cls=held, name=name)) is not None), [])

    @functools.cached_property
    def _kept_on_self(self) -> dict[int, dict[str, list[ast.expr]]]:
        """What each class of the conversation keeps on its own objects, by the class and the part's name: `self.session = requests.Session()`."""
        out: dict[int, dict[str, list[ast.expr]]] = {}
        for cls in (n for cell in self.reader.cells for n in ast.walk(cell.tree) if isinstance(n, ast.ClassDef)):
            kept = out.setdefault(id(cls), {})
            for node in ast.walk(cls):
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in ("self", "cls", cls.name):
                            kept.setdefault(target.attr, []).append(node.value)
                        elif isinstance(target, ast.Name) and node in cls.body:
                            kept.setdefault(target.id, []).append(node.value)
        return out

    def _held_by_part(self, node: ast.Attribute, *, depth: int) -> Iterator[ast.AST]:
        """What a part of an object holds: what its class sets on it, the pad's own property returns, or its maker is handed."""
        if isinstance(node.value, ast.Name):
            if self.reader.import_of(node.value) is not None:
                return
            if node.value.id not in ("self", "cls") and (later := self._set_by_name.get((node.value.id, node.attr))) is not None:
                yield later
        for cls, made in self.objects(node.value, depth=depth + 1):
            family = self._family(cls)
            yield from (value for held in family for value in self._kept_on_self.get(id(held), {}).get(node.attr, ()))
            yield from (value for m in self._methods_of(cls, node.attr) if _is_a_property(m) for value in self.reader.returns(func=m))
            fields = [n.target.id for held in reversed(family) for n in held.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
            if node.attr in fields and not self._methods_of(cls, "__init__"):
                # A dataclass, a NamedTuple or a model takes its fields in turn, or by their names.
                at = fields.index(node.attr)
                for call in [made] if made is not None else [c for held in family for _, c in self._calls.get(held.name, ())]:
                    given = wc._keyword(call, node.attr)
                    yield from [given] if given is not None else call.args[at:at + 1]
        for end in self.ends(node.value, depth=depth + 1):
            given = wc._keyword(end, node.attr) if isinstance(end, ast.Call) and self.reader.dotted(end.func) in _KEEPS_NAMED_VALUES else None
            yield from [given] if given is not None else []

    @_once
    def before(self, node: ast.AST, *, depth: int = 0) -> tuple[ast.AST, ...]:
        """What the longest part of an expression that the code gives a value holds: `client` in `client.chat.post(...)`, and what
        the class or function it starts from is made by."""
        at: ast.AST = node
        while True:
            if found := self.held(at):
                return found
            if isinstance(at, (ast.Attribute, ast.Subscript, _ItemOf)):
                at = at.value
            elif isinstance(at, ast.Call):
                at = at.func
            else:
                return tuple(self.class_of(at)) if isinstance(at, ast.Name) else ()

    @_once
    def library(self, node: ast.AST, *, depth: int = 0) -> str:
        """The dotted name a value comes from: `WebClient(token=t).chat` is `slack_sdk.WebClient.chat`."""
        if depth > 8:
            return ""
        if found := self.before(node):
            named = [library for value in found if (library := self.library(value, depth=depth + 1))]
            return next((library for library in named if not _comes_from(library, _LOCAL_LIBRARIES)), named[0] if named else "")
        root, names = _call_chain(node)
        module = self.reader.import_of(root) if isinstance(root, ast.Name) else None
        return ".".join([module, *names]) if module else ""

    def keeps_files_elsewhere(self, node: ast.AST) -> bool:
        """Whether a file system's files are on another computer: `s3fs.S3FileSystem()`, or `fsspec.filesystem("gs")`."""
        library, made = self.library(node), self.one(node)
        if library.startswith("fsspec") and isinstance(made, ast.Call) and wc._last_name(made.func) == "filesystem":
            named = self.text(made.args[0] if made.args else wc._keyword(made, "protocol"))
            return named not in ("file", "local", "memory")
        return _comes_from(library, _REMOTE_STORES) and not self.made_here(node)

    def class_of(self, root: ast.Name) -> list[ast.expr]:
        """What a class or a decorated function of the pad takes its methods from: `User` in `class User(Document)`,
        `self` in one of its own, or `add` in `@app.task def add(...)`."""
        held = self.reader.classes.get(root.id) or self._class_around(root)
        if held is not None:
            return list(held.bases)
        function = self.reader.functions.get(root.id)
        return [] if function is None else [d.func if isinstance(d, ast.Call) else d for d in function.decorator_list]

    def passed(self, binding: wc._Binding, name: str, *, depth: int = 0) -> list[ast.AST]:
        """What a parameter is given: by the call being read, or by each call of its function, a method's and a class's own too."""
        function, reader = binding.value, self.reader
        given: list[ast.AST] = [a.node for a in reader.args_for(function, name) if a is not None]
        home = reader.cell_of(function)
        holder = home.parents.get(function)
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
            at = params.index(name) if name in params else len(params)
            for call, by in self._handed.get(function.name, ()):
                handed = call.args[by + 1 + at:][:1]
                # `pool.map(close, issues)` hands on each item of `issues`.
                given += [item for a in handed for item in self.items(a, depth=depth + 1)] if wc._last_name(call.func) in _CALLS_FOR_EACH else handed
        if given or not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or not isinstance(holder, ast.ClassDef):
            return given
        makes = function.name == "__init__"
        for cell, call in self._calls.get(holder.name if makes else function.name, ()):
            func = call.func
            if isinstance(func, ast.Name if makes else ast.Attribute):
                bound = func.value if isinstance(func, ast.Attribute) else call
                arg = wc._call_arguments(function, call, call_cell=cell, func_cell=home, bound=bound).get(name)
                given += [arg.node] if arg is not None else []
        return given

    @_once
    def client(self, node: ast.AST, *, depth: int = 0) -> str:
        """The client of `CLIENT_READS` that a value is, or is a part of, as its cursor or a collection is; "" for
        anything else, such as the rows a client gave back."""
        while depth <= 8:
            if isinstance(node, _ItemOf) and node.key is not None:
                node = node.value  # `db["orders"]` is a part of the client, where each `row` of its answer is data.
                continue
            if found := self.held(node):
                return next((client for value in found if (client := self.client(value, depth=depth + 1))), "")
            if isinstance(node, (ast.Attribute, ast.Subscript)):
                node = node.value
            elif isinstance(node, ast.Call):
                root, _ = _call_chain(node)
                if isinstance(root, ast.Name) and self.reader.import_of(root) and len(list(_chain_calls(node))) == 1:
                    return client_named(self.reader.dotted(node.func))
                if not isinstance(node.func, ast.Attribute) or not CLIENT_PARTS.fullmatch(node.func.attr):
                    return ""
                node = node.func.value
            else:
                return client_named(self.reader.import_of(node) or "") if isinstance(node, ast.Name) else ""
        return ""

    @_once
    def goes_through(self, node: ast.AST, names: AbstractSet[str], *, depth: int = 0) -> bool:
        """Whether a value comes out of a call or a part that goes by one of
        `names`: `df.pivot()` through `to_dataframe`, after `df = query.to_dataframe()`."""
        if names & set(_call_chain(node)[1]):
            return True
        return depth <= 6 and any(self.goes_through(value, names, depth=depth + 1) for value in self.before(node))

    @_once
    def made_over(self, node: ast.AST, transports: AbstractSet[str], *, depth: int = 0) -> bool:
        """Whether an HTTP client was made to ask something in this process, not a server:
        `httpx.AsyncClient(transport=ASGITransport(app=app))`, or one over a `MockTransport`."""
        if any(isinstance(n, ast.Call) and wc._last_name(n.func) in transports
               for made in _chain_calls(node) for k in made.keywords if k.arg == "transport" for n in [self.one(k.value)]):
            return True
        # One that a class of the project's is handed, `Client(transport=MockTransport(answer))`, by every call that makes it.
        for given in [k.value for made in _chain_calls(node) for k in made.keywords if k.arg == "transport"]:
            if all(isinstance(n, ast.Call) and wc._last_name(n.func) in transports for n in self.ends(given)):
                return True
        held = self.before(node) if depth <= 6 else ()
        return bool(held) and all(self.made_over(value, transports, depth=depth + 1) for value in held)

    @_once
    def signed_in(self, node: ast.AST, *, depth: int = 0) -> bool:
        """Whether the library client a value was reached through was made
        with a saved credential, whatever was read on the way:
        `client.entries().find(id)` after `client = Client(token)`."""
        if depth > 6:
            return False
        if held := self.before(node):
            return any(self.signed_in(value, depth=depth + 1) for value in held)
        return any(self.holds_credential(v) for made in _chain_calls(node) for v in (*made.args, *(k.value for k in made.keywords)))

    # The project's code, written out

    def is_written_out(self, node: ast.AST) -> bool:
        """Whether code is the project's, written out before the conversation's (`OutsideSends.with_project`)."""
        linked = (_reading.get() or _Reading()).linked
        return linked is not None and self.reader.cell_of(node).code in linked.made

    def is_told(self, code: ast.AST) -> bool:
        """Whether the check follows all that calling a function or a class runs. It reads the pad's own as far as it can.
        In the project's, it can't follow a call of something the code picks as it runs, or of a method kept for later."""
        todo, seen = [code], {id(code)}
        for at in todo:  # Grows as it goes, so each is read once.
            needs = self._needed_by(at) if self.is_written_out(at) else []
            if needs is None:
                return False
            todo += [n for n in needs if id(n) not in seen]
            seen |= {id(n) for n in needs}
        return True

    def _needed_by(self, code: ast.AST) -> list[ast.AST] | None:
        """The functions, classes and values of the code that `code` uses as it runs; None when it uses one that no name tells."""
        reader, out = self.reader, list[ast.AST]()
        if isinstance(code, ast.ClassDef):
            own = {n.name: n for n in code.body if isinstance(n, FUNCTIONS)}
            return [*(own[name] for name in ("__init__", *wc.RUN_BY_PYTHON) if name in own), *self._bases_of(code)]
        parents = reader.cell_of(code).parents
        for n in ast.walk(code):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                methods = [m for cls in reader.classes.values() if (m := wc._class_member(cls=cls, name=n.attr)) is not None]
                if not isinstance(parents.get(n), (ast.Call, ast.keyword)) and any(not _is_a_property(m) for m in methods):
                    return None
                out += methods
            elif isinstance(n, ast.Call) and not isinstance(n.func, ast.Attribute) and not self._is_named(n):
                return None
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and reader.import_of(n) is None:
                values = [b.value for b in reader.bindings_of(n.id, node=n) if b.how == "value"]
                out += [held for held in (reader.functions.get(n.id), reader.classes.get(n.id), *values) if held is not None]
        return out

    def _is_named(self, call: ast.Call) -> bool:
        """Whether the code says by a name what a call that isn't a method's runs."""
        func, reader = call.func, self.reader
        if isinstance(func, ast.Name) and (reader.import_of(func) is not None or func.id in reader.functions or func.id in reader.classes or (
            hasattr(builtins, func.id) and not reader.bindings_of(func.id, node=func)
        )):
            return True
        return bool(reader.callees(node=func, call=call, use=func)) or bool(self.library(func))

    # This computer's own servers

    def told_nowhere(self, library: str) -> bool:
        """Whether a library that works in a folder here was never given a server's address."""
        if not _comes_from(library, _HERE_UNTIL_TOLD):
            return False
        given = [value for cell in self.reader.cells for call in cell.calls
                 if re.fullmatch(r"set_\w*(uri|url)|MlflowClient", wc._last_name(call.func))
                 for value in (*call.args[:1], *(k.value for k in call.keywords if k.arg in ("uri", "tracking_uri", "registry_uri")))
                 if not (isinstance(value, ast.Constant) and value.value is None)]
        texts = [self.text(value) for value in given]
        return all(text is not None and HOLE not in text and ("://" not in text or names_this_computer(text))
                   for text in texts) and not any(
            "MLFLOW_TRACKING_URI" in ast.unparse(cell.tree) for cell in self.reader.cells)

    def kept_here(self, library: str) -> bool:
        """Whether the code tells a library to keep what it is handed on this computer, or to ask a server here:
        `wandb.init(mode="offline")`, `stripe.api_base = "http://localhost:12111"`."""
        home = library.split(".")[0]
        if home not in self._kept:
            self._kept[home] = self._keeps(home)
        return self._kept[home]

    def _keeps(self, home: str) -> bool:
        given = [value for t, value in self._attributes_set
                 if t.attr in _ADDRESS_SETTINGS and self.reader.dotted(t).split(".")[0] == home]
        if given and not self.tunnels and all(self._is_here(value) for value in given):
            return True
        if home not in _KEPT_HERE_BY:
            return False
        name, values = _KEPT_HERE_BY[home]
        told = [self.one(wc._keyword(call, name) or ast.Constant(None)) for last, calls in self._calls.items() for _, call in calls
                if (last == "init" or last[:1].isupper()) and _comes_from(self.library(call.func), frozenset({home}))]
        return bool(told) and all(isinstance(value, ast.Constant) and value.value in values for value in told)

    def stays_here(self, call: ast.Call) -> bool:
        """Whether a call acts on a server on this computer: the client it
        goes through, or the one it is handed, was made with this computer's
        address and no other."""
        library = self.library(call.func)
        if library and self.kept_here(library):
            return True
        if wc._last_name(call.func) == "to_sql":
            return self.takes_here(call.args[1] if len(call.args) > 1 else wc._keyword(call, "con"))
        root, _ = _call_chain(call.func)
        library_function = (isinstance(root, ast.Name) and self.reader.import_of(root) is not None
                            and len(list(_chain_calls(call))) == 1)
        if library_function or wc._last_name(call.func) in ("create_all", "drop_all"):
            # `execute_values(cursor, sql, rows)`, `metadata.create_all(engine)`: the handle is an argument.
            return self.made_here(*(a for a in (*call.args, *(k.value for k in call.keywords)) if isinstance(a, (ast.Name, ast.Call))))
        return isinstance(call.func, ast.Attribute) and self.made_here(call.func.value)

    def takes_here(self, connection: ast.AST | None) -> bool:
        """Whether a frame is written to a database on this computer, by the engine or the address it is handed."""
        if connection is None:
            return False
        address = self.text(connection) or ""
        return self.made_here(connection) or names_this_computer(address) or address.startswith(("sqlite:", "duckdb:"))

    def setting(self, made: ast.AST | None, name: str) -> ast.AST | None:
        """What a settings object has for `name`, handed to its maker or set on it after:
        `QueryJobConfig(destination=t)`, or `config.destination = t`."""
        if made is None:
            return None
        later, held = self.set_later(made, name), self.one(made)
        given = later or (wc._keyword(held, name) if isinstance(held, ast.Call) else None)
        return None if given is None else self.one(given)

    def set_later(self, made: ast.AST, name: str) -> ast.expr | None:
        """What the code sets an object's `name` to after it is made: `request.data = body`."""
        if not isinstance(made, ast.Name):
            return None
        return self._set_by_name.get((made.id, name))

    @functools.cached_property
    def tunnels(self) -> bool:
        """Whether the conversation's code opens a tunnel, so an address on this computer may lead to another."""
        return any(_comes_from(name, _TUNNELS) for cell in self.reader.cells for name in cell.imports.values())

    def made_here(self, *sources: ast.AST) -> bool:
        if self.tunnels:
            return False
        found = [here for source in sources for here in self._addresses(source)]
        return bool(found) and all(found)

    @_once
    def _addresses(self, node: ast.AST, *, depth: int = 0) -> Iterable[bool]:
        """For each address a value's makers were given, whether it is this computer's."""
        # One of each is enough, and keeps a name bound in many places from being counted over and over.
        return () if depth > 8 else tuple(dict.fromkeys(self._read_addresses(node, depth=depth)))

    def _read_addresses(self, node: ast.AST, *, depth: int) -> Iterator[bool]:
        if held := self.before(node):
            for value in held:
                yield from self._addresses(value, depth=depth + 1)
            return
        root, _ = _call_chain(node)
        module = self.reader.import_of(root) if isinstance(root, ast.Name) else None
        if module is not None:
            # The first call of the chain makes the client: `MongoClient("mongodb://localhost").get_database("app")`.
            made = next(reversed(list(_chain_calls(node))), None)
            masters = [call for call in _chain_calls(node) if wc._last_name(call.func) == "master"] if module.startswith("pyspark") else []
            if masters:
                # Spark in the pad's own process, `SparkSession.builder.master("local[*]")`, keeps its tables in a folder here.
                texts = [self.text(call.args[0]) if call.args else None for call in masters]
                yield all(text is not None and text.startswith("local") for text in texts) and "enableHiveSupport" not in _call_chain(node)[1]
            elif _comes_from(module, _HERE_ALWAYS) or made is not None and _comes_from(self.reader.dotted(made.func), _HERE_ALWAYS) or _HERE_MAKERS & set(_call_chain(node)[1]) or made is not None and (
                self._keeps_a_folder(made)
            ):
                yield True
            elif made is not None and _READS_A_TABLE.fullmatch(wc._last_name(made.func)):
                return  # A table's rows are the pad's own, wherever they were read.
            elif made is not None and self.reader.dotted(made.func).startswith("os."):
                yield False  # `os.getenv("DATABASE_URL", "postgresql://localhost/app")`: the setting may name any server.
            elif made is not None:
                yield from self._given_addresses(made, depth=depth)

    def _given_addresses(self, made: ast.Call, *, depth: int) -> Iterator[bool]:
        """The addresses a library's own function was handed, as `connect("postgresql://localhost/app")` was."""
        given = [("", a) for a in made.args]
        for k in made.keywords:
            spread = self.fields(k.value) if k.arg is None else None  # `client("sqs", **settings)`
            given += [(k.arg or "", k.value)] if spread is None else [(name, value) for name, value in spread.items() if isinstance(value, ast.expr)]
        named = False
        for name, value in given:
            if isinstance(value, ast.Name) and self.reader.import_of(value) is None and not isinstance(
                self.one(value), (ast.Constant, ast.JoinedStr, ast.BinOp)
            ):
                yield from self._addresses(value, depth=depth + 1)
                continue
            if name in _CONNECTION_ARGUMENTS and (made_there := self._made_elsewhere(value, depth=depth)):
                named = True
                yield from made_there
                continue
            if isinstance(value, ast.Call) and _comes_from(self.library(value), _HERE_ALWAYS):
                named = True
                yield True  # `create_engine(container.get_connection_url())`
                continue
            held = self.fields(value) if not name or name in _ADDRESSES_BY_NAME else None
            if held is not None and name:
                named = named or bool(held)
                yield from (self._is_here(address) for address in held.values())  # `base_addresses={"api": "http://localhost:12111"}`
                continue
            if held is not None:
                # `Producer({"bootstrap.servers": "localhost:9092"})`: the settings are one dict.
                for key in _ADDRESS_ARGUMENTS & set(held):
                    named, text = True, self.text(held[key])
                    yield text is not None and names_this_computer(text)
                continue
            text = self.text(value)
            # A positional argument may be the address. A named one that isn't, as a `redirect_uri`, says nothing.
            if name in _ADDRESS_ARGUMENTS or not name and (text is None or "://" in text or is_this_computer(text)):
                named = True
                yield text is not None and names_this_computer(text)
        if not named and self.reader.dotted(made.func) in _HERE_BY_DEFAULT and not any(name in _MAY_NAME_A_SERVER for name, _ in given):
            yield True
        if not named and not made.args:
            # `s = SMTP()`, then `s.connect("localhost", 1025)`.
            yield from (self._is_here(host) for host in self._connected_after(made))

    def _is_here(self, node: ast.AST) -> bool:
        text = self.text(node)
        return text is not None and names_this_computer(text)

    def _connected_after(self, made: ast.Call) -> list[ast.expr]:
        """The hosts a client is connected to by its own `connect`, when its maker was given none."""
        parent = self.reader.cell_of(made).parents.get(made)
        names = {t.id for t in parent.targets if isinstance(t, ast.Name)} if isinstance(parent, ast.Assign) else (
            {parent.optional_vars.id} if isinstance(parent, ast.withitem) and isinstance(parent.optional_vars, ast.Name) else set())
        return [call.args[0] for _, call in self._calls.get("connect", ()) if call.args and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id in names]

    def _keeps_a_folder(self, made: ast.Call) -> bool:
        """Whether a client works in memory or in files here: `sqlite3.connect("a.db")`, `QdrantClient(":memory:")`."""
        maker = self.reader.dotted(made.func)
        if maker in ("sqlite3.connect", "duckdb.connect"):
            return maker == "sqlite3.connect" or not self.reader.attaches and "md:" not in ast.unparse(made)
        if not _comes_from(maker, _FOLDER_STORES):
            return False
        first = self.text(made.args[0]) if made.args else self.text(wc._keyword(made, "uri"))
        return first is not None and (first == ":memory:" or "://" not in first and first.endswith(".db")) or any(
            k.arg == "path" for k in made.keywords)

    def _made_elsewhere(self, value: ast.AST, *, depth: int) -> list[bool]:
        """The addresses behind a client's settings that another call makes:
        `pika.ConnectionParameters("localhost")`."""
        root, _ = _call_chain(value)
        module = self.reader.import_of(root) if isinstance(root, ast.Name) else None
        if module is None or _comes_from(module, _LOCAL_LIBRARIES):
            return []
        return list(self._addresses(value, depth=depth + 1)) if isinstance(value, ast.Call) else []

    @_once
    def built_on_model_address(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether an address starts from the model provider's own setting."""
        if node is None or depth > 6:
            return False
        for inner in ast.walk(node):
            if isinstance(inner, ast.Constant) and inner.value in _MODEL_ADDRESSES:
                return True
            if isinstance(inner, ast.Name):
                held = self.one(inner)
                if held is not inner and self.built_on_model_address(held, depth=depth + 1):
                    return True
        return False

    # Saved credentials

    def reads_a_credential(self, node: ast.AST) -> bool:
        """Whether `node` itself reads a saved connection's variable, as
        `os.environ["DS_..."]` does, or picks over the environment by that prefix."""
        if isinstance(node, (ast.DictComp, ast.ListComp, ast.GeneratorExp)):
            named = any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("DS_")
                        for n in ast.walk(node))
            return named and any(self.reader.dotted(n) == "os.environ" for n in ast.walk(node)
                                 if isinstance(n, ast.Attribute))
        if isinstance(node, ast.Subscript) and self.reader.dotted(node.value) == "os.environ":
            key: ast.AST | None = node.slice
        elif isinstance(node, ast.Call) and self.reader.dotted(node.func) in _ENVIRONMENT_READS:
            key = node.args[0] if node.args else None
        else:
            return False
        name = self.text(key)
        return name is None or name.startswith(("DS_", HOLE))

    @_once
    def holds_credential(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether a value holds a saved credential, or a client made with one."""
        if node is None or depth > 10 or isinstance(node, (ast.Constant, ast.Compare, ast.UnaryOp, ast.Lambda)):
            return False
        if isinstance(node, ast.Name):
            return self._name_holds_credential(node, depth=depth)
        if self.reads_a_credential(node):
            return True
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return any(self.holds_credential(value, depth=depth + 1) for value in self.held(node) or (node.value,))
        if isinstance(node, ast.Call):
            return self._call_holds_credential(node, depth=depth)
        return any(self.holds_credential(child, depth=depth + 1) for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))

    def is_plain_data(self, node: ast.expr) -> bool:
        """Whether a value can only be a dict, list, set or text the code makes itself."""
        if isinstance(node, ast.Name):
            bindings = self.reader.bindings_of(node.id, node=node)
            return bool(bindings) and all(b.how == "value" and is_a_display(b.value) for b in bindings)
        return is_a_display(node)

    @functools.cached_property
    def set_on(self) -> dict[str, list[ast.expr]]:
        """What the conversation's code sets on each name after it is bound:
        `config.api_key["app"] = key`, `session.headers.update(headers)`."""
        out: dict[str, list[ast.expr]] = {}
        for cell in self.reader.cells:
            for node in ast.walk(cell.tree):
                if isinstance(node, ast.Assign):
                    targets, values = [t for t in node.targets if not isinstance(t, ast.Name)], [node.value]
                elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute) and _SETS_ON.fullmatch(node.value.func.attr)):
                    targets, values = [node.value.func], [*node.value.args, *(k.value for k in node.value.keywords)]
                else:
                    continue
                for target in targets:
                    root, _ = _call_chain(target)
                    # `self` names another object in each class.
                    if isinstance(root, ast.Name) and root.id not in ("self", "cls"):
                        out.setdefault(root.id, []).extend(values)
        return out

    def _name_holds_credential(self, node: ast.Name, *, depth: int) -> bool:
        if any(self.holds_credential(value, depth=depth + 1) for value in self.set_on.get(node.id, ())):
            return True
        return any(self.holds_credential(value, depth=depth + 1) for value in self.held(node))

    def _call_holds_credential(self, node: ast.Call, *, depth: int) -> bool:
        name = self.reader.dotted(node.func)
        last = name.rpartition(".")[2]
        if name in _PLAIN_BUILTINS:
            return False
        if last in (*wc._HTTP_VERBS, "request", "urlopen") and _comes_from(
            name if _comes_from(name, _HTTP_LIBRARIES) else self.library(node.func), _HTTP_LIBRARIES
        ):
            return False
        if isinstance(node.func, ast.Attribute) and self.holds_credential(node.func.value, depth=depth + 1):
            # What a read gives back is data; what a login gives back is a client.
            return _name_verdict(node.func.attr) != "read" or node.func.attr in _NEUTRAL_METHODS
        if _name_verdict(last) == "read" and not _comes_from(name, _LOCAL_LIBRARIES):
            return False
        return any(self.holds_credential(value, depth=depth + 1)
                   for value in (*node.args, *(k.value for k in node.keywords)))

    # What the card shows

    def parts(self, call: ast.Call, *, skip: AbstractSet[str] = frozenset()) -> tuple[SentPart, ...]:
        """Each argument of a call that sends, its names filled in where they hold one literal value."""
        named = [(f"argument {i + 1}", a) for i, a in enumerate(call.args)]
        named += [(k.arg or "**", k.value) for k in call.keywords]
        return tuple(part for name, node in named if name not in skip and name not in _QUIET_ARGUMENTS
                     for part in self._mail_parts(node) or self._each_part(name, node))

    def _each_part(self, name: str, node: ast.AST) -> list[SentPart]:
        """An argument as one part, or as one for each key of a dict too long for one, so a long text hides no other key."""
        whole, held = self.part(name, node), self.unwrap(node)
        if len(whole.text) <= _PART_CHARS or not isinstance(held, ast.Dict) or None in held.keys:
            return [whole]
        return [self.part(f"{name}: {key.value if isinstance(key, ast.Constant) else ast.unparse(key)}", value)
                for key, value in zip(held.keys, held.values, strict=True) if key is not None]

    def _mail_parts(self, node: ast.AST) -> list[SentPart]:
        """What a mail the code puts together holds: each header it sets, `msg["To"] = ...`, and its text. Empty for any other value."""
        if isinstance(node, ast.Call) and wc._last_name(node.func) in ("as_string", "as_bytes") and isinstance(node.func, ast.Attribute):
            node = node.func.value
        made = self._first_held(node)
        if not (isinstance(made, ast.Call) and _MAKES_A_MAIL.fullmatch(self.reader.dotted(made.func))):
            return []
        out = [self.part("text", a) for a in made.args[:1] if wc._last_name(made.func) == "MIMEText"]
        for binding in self.reader.bindings_of(node.id, node=node) if isinstance(node, ast.Name) else []:
            for at in ast.walk(binding.scope if isinstance(binding.scope, ast.AST) else binding.cell.tree):
                if isinstance(at, ast.Assign) and isinstance(at.targets[0], ast.Subscript) and self._names(at.targets[0].value, node):
                    out.append(self.part(self.text(at.targets[0].slice) or "header", at.value))
                elif isinstance(at, ast.Call) and at.args and isinstance(at.func, ast.Attribute) and self._names(at.func.value, node) and (
                    at.func.attr in _FILLS_A_MAIL
                ):
                    held = at.args[0]
                    inner = isinstance(held, ast.Call) and wc._last_name(held.func) == "MIMEText" and held.args
                    out.append(self.part("text" if at.func.attr != "add_attachment" else "attachment", inner[0] if inner else held))
        return out

    def _first_held(self, node: ast.AST) -> ast.AST:
        """What a name that is bound once holds before the code adds to it; else `one`."""
        held = self.one(node)
        if isinstance(held, ast.Name) and len(found := self.reader.bindings_of(held.id, node=held)) == 1 and found[0].how == "value":
            return found[0].value
        return held

    @staticmethod
    def _names(node: ast.AST, other: ast.AST) -> bool:
        return isinstance(node, ast.Name) and isinstance(other, ast.Name) and node.id == other.id

    def part(self, name: str, node: ast.AST) -> SentPart:
        """One part of a send: its value where the code writes it out, else the code that makes it, and which
        pieces of it only the run knows."""
        value, whole = self._filled(self.unwrap(node))
        if isinstance(value, ast.Constant) and isinstance(value.value, (str, bytes)):
            raw = value.value
            text = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
        else:
            text = _written_out(value)
        if whole:
            return SentPart(name=name, text=scrub_output(text))
        made = self._making(value)
        text = "\n".join([*made, *([] if made and isinstance(value, ast.Name) else [text])])
        unknown = tuple(dict.fromkeys(scrub_output(piece)[:_PIECE_CHARS] for piece in self._run_time(value, seen=set())))
        return SentPart(name=name, text=scrub_output(text), shown=False, run_time=unknown[:_PIECES_NAMED])

    def _making(self, value: ast.AST) -> list[str]:
        """The statements that make the names left in a value, in the order the code runs them:
        `lines = [...]`, `lines.append(total)`, then `body = "\\n".join(lines)`."""
        found: dict[tuple[tuple[int, ...], int], str] = {}
        todo = [(n, 0) for n in ast.walk(value) if isinstance(n, ast.Name)]
        while todo and len(found) < _MAKING_STATEMENTS:
            name, depth = todo.pop(0)
            if depth > _MAKING_DEPTH or self.reader.import_of(name) is not None:
                continue
            here = self.reader.cell_of(name)
            passed = self.reader.argument_of(name)
            if passed is not None:
                if not isinstance(passed.node, ast.Constant):
                    found.setdefault((tuple(here.order), 0), f"{name.id} = {_written_out(passed.node)}")
                    todo += [(n, depth + 1) for n in ast.walk(passed.node) if isinstance(n, ast.Name)]
                continue
            for binding in self.reader.bindings_of(name.id, node=name):
                if binding.how == "param":
                    continue
                sites = [(binding.cell, binding.value), *((cell, grown.site) for grown, cell in self.reader.growth(name.id, binding))]
                for cell, site in sites:
                    statement: ast.AST | None = site
                    while statement is not None and not isinstance(statement, (ast.stmt, ast.comprehension)):
                        statement = cell.parents.get(statement)
                    key = (tuple(cell.order), getattr(site, "lineno", 0))
                    if statement is None or key in found:
                        continue
                    found[key] = _opening(statement)
                    todo += [(n, depth + 1) for n in ast.walk(site) if isinstance(n, ast.Name) and n.id != name.id]
        return [text for _, text in sorted(found.items())]

    def _run_time(self, node: ast.AST, *, seen: set[str], depth: int = 0) -> Iterator[str]:
        """The pieces of a value that only the run knows, as the code writes them: `total` in `f"Total {total}"`.
        `seen` holds the names already followed, so each is followed once."""
        held = self.unwrap(node)
        if self._filled(held)[1]:
            return
        inner: list[ast.AST] = []
        if isinstance(held, ast.Name) and self._first_held(held) is not held:
            if held.id in seen:
                return
            seen.add(held.id)
            # What a name holds first, then what the code adds to it: `body += footer`, `lines.append(total)`.
            (binding,) = self.reader.bindings_of(held.id, node=held)
            inner = [binding.value]
            inner += [change.value for change, _ in self.reader.growth(held.id, binding)]
        elif isinstance(held, ast.JoinedStr):
            inner = [part.value for part in held.values if isinstance(part, ast.FormattedValue)]
        elif isinstance(held, ast.BinOp):
            inner = [held.left, held.right]
        elif isinstance(held, (ast.List, ast.Tuple, ast.Set)):
            inner = list(held.elts)
        elif isinstance(held, ast.Dict):
            inner = [part for part in (*held.keys, *held.values) if part is not None]
        elif isinstance(held, ast.Call) and wc._last_name(held.func) in ("join", "format", "replace") and isinstance(held.func, ast.Attribute):
            inner = [held.func.value, *held.args, *(k.value for k in held.keywords)]
        if not inner or depth > 2 * _MAKING_DEPTH:
            yield ast.unparse(node)
            return
        for part in inner:
            yield from self._run_time(part, seen=seen, depth=depth + 1)

    def query(self, node: ast.AST | None) -> str:
        """What a request's `params` add to its address, `action=delete&id=4`; "" where the code doesn't say."""
        fields = self.fields(node)
        if fields is None:
            text = self.text(node) or ""
            return text if "=" in text else ""
        return "&".join(f"{name}={quote(self.text(value) or HOLE, safe=HOLE)}" for name, value in fields.items())

    def shown_text(self, node: ast.AST) -> str:
        """A text for the card, with the code of each part the run fills in: `s3://reports/{day}.csv`."""
        node = self.unwrap(node)
        text = wc._url_text(node, self.reader)
        if not _plain(text).replace(HOLE, "").strip():
            text = wc._sql_text(node, self.reader) or text
        return scrub_output(self.reader.show_holes(text))

    def _filled(self, node: ast.AST, *, depth: int = 0) -> tuple[ast.AST, bool]:
        """`node` with each name that holds a literal replaced by it, and whether all of it is literal."""
        if isinstance(node, ast.Name):
            held = self.unwrap(node)
            if depth > 6 or not isinstance(held, (*_LITERAL_NODES, ast.JoinedStr, ast.BinOp)):
                return node, False
            return self._filled(held, depth=depth + 1)
        if isinstance(node, (ast.JoinedStr, ast.BinOp)):
            text = self.text(node)
            return (node, False) if text is None or HOLE in text else (ast.Constant(text), True)
        filled, whole = copy.copy(node), isinstance(node, _LITERAL_NODES)
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                inner, inner_whole = self._filled(value, depth=depth)
                setattr(filled, name, inner)
                whole = whole and inner_whole
            elif isinstance(value, list) and any(isinstance(item, ast.expr) for item in value):
                read = [self._filled(item, depth=depth) if isinstance(item, ast.expr) else (item, item is not None)
                        for item in value]
                setattr(filled, name, [item for item, _ in read])
                whole = whole and all(item_whole for _, item_whole in read)
        return filled, whole


# ── Files a cell runs or imports ──────────────────────────────────────────

_SCRIPT_FILE = re.compile(r"\.(sh|bash|zsh|py|ipynb|[cm]?[jt]s|[jt]sx|rb|pl|php)$")
_SCRIPT_NAMES = re.compile(r"[^\s'\";|&]+\.(?:py|sh)\b")
_FILE_LIMIT = 400_000
#: The same for Python, where the time the check has bounds what it reads.
_PYTHON_LIMIT = 1_000_000
#: The files a Node, Ruby, PHP or Perl script loads.
_LOADED_CODE_FILE = re.compile(r"\.(?:[cm]?[jt]sx?|rb|php|p[lm])$")
#: The files a script leads to that the check reads.
_LOADED_FILES = 300
#: How many scripts deep the check follows one that runs another. One further down counts as one that sends.
_FILE_DEPTH = 12
#: How long one check reads a project's Python for, in seconds of its own thread's work, since several checks share
#: one process. A script it had no time to read counts as one that sends.
_READING_TIME = 4.0
#: A file longer than this is read a part at a time.
_PART_OF_FILE = 24_000


@dataclass
class _Seen:
    """What one check has read of the project's files, so it reads each once.

    `cuts` counts the scripts that led back to one still being read. What a
    script sends is kept for the rest of the check only when none did inside
    it, and otherwise until the outermost one is read."""

    files: dict[object, _FileSends] = field(default_factory=dict)
    calls: dict[object, bool] = field(default_factory=dict)
    lines: dict[object, Sending] = field(default_factory=dict)
    modules: dict[tuple[str, int], list[Loaded]] = field(default_factory=dict)
    reaches: dict[tuple[str, str, int], tuple[Reach, bool]] = field(default_factory=dict)
    settings: dict[object, project_settings.ProjectFiles] = field(default_factory=dict)
    #: The names that a file read so far sets in another of the project's modules.
    set_elsewhere: set[str] = field(default_factory=set)
    listed: dict[str | Path, list[str]] = field(default_factory=dict)
    unsure: set[object] = field(default_factory=set)
    #: What the commands read so far leave in the files they change, by each file's place, and how many changes there were.
    changed: dict[str, _Change] = field(default_factory=dict)
    changes: int = 0
    cuts: int = 0
    until: float = 0.0

    def settle(self) -> None:
        for key in self.unsure:
            self.files.pop(key, None)
        self.unsure.clear()

    def deadline(self) -> float:
        self.until = self.until or time.thread_time() + _READING_TIME
        return self.until


@dataclass(frozen=True)
class _Change:
    """What a command leaves in a file, None for a text the check can't work out, with the place in the
    cell of the call that runs it and the reader (`_Files`) whose cell that is."""

    texts: tuple[str | None, ...]
    at: tuple[int, int]
    by: int
    #: The change to the same file that this one came after.
    before: _Change | None = None


@dataclass(frozen=True)
class _Written:
    """A cell's write to a file: where the call stands, the paths it may write, the text, None for one the check
    can't work out, whether it adds to what the file holds, and the file a copy takes its text from."""

    at: tuple[int, int]
    paths: tuple[str, ...]
    text: str | None = None
    adds: bool = False
    copied: str = ""
    #: Whether a function or a loop holds it, so that it may run before a call that stands above it.
    again: bool = False


@dataclass(frozen=True)
class _Linked:
    """What the conversation's code gets from the project, once it is written out before that code
    (`OutsideSends.with_project`): the files that code loads, and whether each is loaded by its path; the code written
    out, and what each name in it is imported by; and the methods of those files' classes that aren't in it."""

    loaded: tuple[tuple[Loaded, bool], ...]
    made: frozenset[str]
    names: Mapping[str, str]
    left_out: frozenset[str]


@dataclass(frozen=True)
class _Reading:
    """Where one check stands in the files it follows: the scripts it is
    inside with their words, the folders Python looks for a module in, the
    settings the script being read was handed, and what it has read. With
    `alone`, it reads one file by itself, and not the ones it imports."""

    paths: frozenset[tuple[str, tuple[str, ...] | None]] = frozenset()
    folders: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    alone: bool = False
    #: With `alone`, the lines that send only for some calls of their function (`Sending.shared`).
    shared: dict[int, set[int]] = field(default_factory=dict)
    seen: _Seen = field(default_factory=_Seen)
    #: What the project gives the code being read, once that is written out.
    linked: _Linked | None = None


_reading: ContextVar[_Reading | None] = ContextVar("outside_sends_reading", default=None)


@dataclass(frozen=True)
class _FileSends:
    """Whether running or importing a script or module on disk sends."""

    path: str
    text: str
    at_top: bool
    #: The saved connections' variables that the scripts it runs name.
    credentials: frozenset[str] = frozenset()
    #: Whether the check can't read the file, or one it loads. It then counts as one that sends.
    unread: bool = False
    #: The file that makes it count as one that sends, where the check knows: one whose code
    #: sends, with that code, or, with no text, one that can't be read.
    stopped_at: Loaded | None = None


def _sending_lines(text: str, path: str = "", *, files: _Files | None = None) -> Sending | None:
    """The lines of one Python file that send, by the same check, whatever the
    files it imports do; None when the check can't read it, or has no time to. What it finds
    is kept for this check only, since the check reads other files too."""
    reading = _reading.get() or _Reading()
    seen, plain, made = reading.seen, text, ""
    tree = parsed(text) if files is not None else None
    if files is not None and tree is not None:
        seen.set_elsewhere |= set_from_outside(tree, files.imported_by, path)
    key = (text, path, reading.folders, frozenset(reading.env.items()), reading.seen.changes, frozenset(seen.set_elsewhere))
    if key in seen.lines:
        return seen.lines[key]
    until = seen.deadline()
    if files is not None:
        made, text = written_out(text, path, files.imported_by, env=reading.env)
        made, text = unsure(made, seen.set_elsewhere), unsure(text, seen.set_elsewhere)
    alone = replace(reading, alone=True, shared={}, linked=None)
    token = _reading.set(alone)
    try:
        out: set[int] = set()
        last, asked = text.count("\n") + 1, _asked_both_ways(tree)
        for part in _parts_of_file(text):
            if time.thread_time() > until:
                return None
            writes = wc.find_cell_writes(
                code=part + asked, earlier=(wc.EarlierCell(code=made),) if made else (), snapshots=(), scope="outside",
                project_root=files.root if files is not None else None)
            out |= {w.line for w in (*writes.calls, *writes.sends)} | _where_it_runs({w.line for w in writes.sql}, part)
    except RecursionError:
        return None  # Code nested deeper than the check follows.
    finally:
        _reading.reset(token)
    if files is not None and tree is not None:
        out |= project_settings.framework_writes(plain, tree, files.settings(reading.env))
    out = {line for line in out if line <= last}
    seen.lines[key] = Sending(frozenset(out), {line: frozenset(at for at in calls if at <= last) for line, calls in alone.shared.items()})
    return seen.lines[key]


def _asked_both_ways(tree: ast.Module | None) -> str:
    """Code that calls each function of a file that takes a request's method, with one that reads and with one that
    writes. So the check sees which of its lines send only for a call that asks for it, whoever makes that call."""
    out = list[str]()
    for holder in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))] if tree is not None else ():
        for node in holder.body:
            if isinstance(node, FUNCTIONS) and (name := method_parameter(node)):
                called = f"{holder.name}.{node.name}" if isinstance(holder, ast.ClassDef) else node.name
                out += [f"\n{called}({name}='GET')", f"\n{called}({name}='POST')"]
    return "".join(out)


#: What makes a text without running it.
_MAKES_TEXT = frozenset({"text", "dedent", "cleandoc", "strip", "format", "replace", "join", "SQL", "DDL", "Template"})


def _where_it_runs(lines: set[int], text: str) -> set[int]:
    """The lines that run some SQL, given the lines it is written on. A module or a class that keeps it under a name,
    `INSERT = "INSERT INTO ..."`, runs nothing as it loads: what uses the name does."""
    tree = parsed(text) if lines else None
    if tree is None:
        return lines
    kept: dict[int, str] = {}
    for body in (tree.body, *(n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef))):
        for node in body:
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target if isinstance(node, ast.AnnAssign) else None
            if isinstance(target, ast.Name) and {wc._last_name(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)} <= _MAKES_TEXT:
                kept |= dict.fromkeys(range(node.lineno, (node.end_lineno or node.lineno) + 1), target.id)
    used: dict[str, set[int]] = {}
    for node in ast.walk(tree) if lines & kept.keys() else ():
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            used.setdefault(wc._last_name(node), set()).add(node.lineno)
    out, seen, todo = set[int](), set[str](), list(lines)
    for line in todo:  # Grows as it goes: `ALL = [INSERT, UPDATE]` keeps them under another name.
        name = kept.get(line)
        if name is None:
            out.add(line)
        elif name not in seen:
            seen.add(name)
            todo += used.get(name, ())
    return out


def _parts_of_file(text: str) -> list[str]:
    """A long file as several, each with the file's own code and some of its
    functions, every line where it was. The check's time grows with the square of a cell's length."""
    if len(text) <= _PART_OF_FILE:
        return [text]
    tree = parsed(text)
    if tree is None:
        return [text]
    units = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for held in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        methods = [n for n in held.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        units += methods if len(methods) < len(held.body) else [held]
    lines = text.splitlines(keepends=True)
    spans = [(min([n.lineno, *(d.lineno for d in n.decorator_list)]) - 1, n.end_lineno or n.lineno) for n in units]
    sizes = [sum(map(len, lines[a:b])) for a, b in spans]
    parts: list[list[int]] = [[]]
    for i, size in enumerate(sizes):
        if parts[-1] and sum(sizes[k] for k in parts[-1]) + size > _PART_OF_FILE // 2:
            parts.append([])
        parts[-1].append(i)
    out: list[str] = []
    for part in parts:
        left_out = {line for i, (a, b) in enumerate(spans) if i not in part for line in range(a, b)}
        out.append("".join("\n" if n in left_out else line for n, line in enumerate(lines)))
    return out


def _other_code_sends(text: str, *, files: _Files | None = None, path: str = "", credential: bool = False) -> Loaded | None:
    """The file that makes code in a language the check doesn't parse count as code that sends: itself or a
    project file it loads, or, with no text, one it loads that the check can't read. None when it says
    of none that it sends, or starts a command that does. With `credential`, its command hands it a saved connection's."""
    texts, read, written_in = [(path, text)], {path}, other_code.language(path, text)
    for at, held in texts:  # Grows as it goes, so each file is read once, whatever loads it.
        for name in other_code.loads(held, written_in=written_in) if files is not None else ():
            if len(texts) >= _LOADED_FILES:
                return Loaded("", None)
            texts += [(place, t) for place, t in _loaded_files(name, files=files, path=at, read=read)]
            if unread := files.large & read:
                return Loaded(min(unread), None)
    held_by = [t for _, t in texts]
    sender = other_code.sender(
        held_by, name_says=_method_says, credential=credential, writes_sql=_is_a_sql_write, written_in=written_in, paths=[at for at, _ in texts],
        prisma_here=files is not None and project_settings.database_is_here("prisma", (), files.settings({})) is True)
    if sender is not None:
        return Loaded(*texts[sender])
    shell = _Shell(files, folders=files.folders if files is not None else (), whole=False)
    made = dict.fromkeys(c for held in held_by for c in other_code.commands(held, written_in=written_in, beside=held_by))
    return Loaded(path, text) if any(other_code.is_unread(command) or shell.script(command) for command in made) else None


def _method_says(name: str) -> Verdict:
    return "read" if name in _NEUTRAL_METHODS else _name_verdict(name)


def _is_a_sql_write(text: str) -> bool:
    """Whether a text is SQL that changes a server. What only a server's own statements do, `VACUUM`, counts
    in capitals, since a text for people may start with the same word."""
    return re.match(r"\s*\w+(?:\s|\Z)", text) is not None and bool(wc.write_statements(text, prose=False) or changing_statements(text, prose=True))


def _loaded_files(name: str, *, files: _Files, path: str, read: set[str]) -> Iterator[tuple[str, str]]:
    """The project files a script loads by a name, with their texts, less those in `read`, which it adds them to."""
    ends = ("", ".js", ".mjs", ".ts", ".cjs", ".mts", ".tsx", ".jsx", "/index.js", "/index.mjs", "/index.ts", "/index.tsx", ".rb", ".pm")
    for base in _node_places(name, files=files, path=path):
        typed = re.sub(r"\.([cm]?)js$", r".\1ts", base)
        places = [f"{b}{end}" for b in dict.fromkeys((base, typed)) for end in ends]
        if "*" in base:
            places = files.matching(f"{{{','.join(places)}}}")
        for place in places:
            if place in read:
                return
            if _LOADED_CODE_FILE.search(place) and ((texts := files.texts(place)) or place in files.large):
                read.add(place)
                yield from ((place, t) for t in texts)
                if "*" not in base:
                    return


def _node_places(name: str, *, files: _Files, path: str) -> list[str]:
    """Where a name a Node script loads may lead: beside it, by a short name
    its settings give a folder, or in another package of the repository."""
    if name.startswith("."):
        return [posixpath.normpath(posixpath.join(posixpath.dirname(path), name))]
    out: list[str] = []
    for settings in ("tsconfig.json", "jsconfig.json", "package.json"):
        for short, folder in re.findall(r"\"([^\"\s*]*)\*\"\s*:\s*\[?\s*\"([^\"\s*]+)\*\"", "".join(files.texts(settings))):
            if short and name.startswith(short):
                out.append(posixpath.normpath(f"{folder}{name.removeprefix(short)}"))
    if name.startswith(("@/", "~/", "#")):
        plain = name.lstrip("@~#").lstrip("/")
        return [*out, f"src/{plain}", plain, f"app/{plain}"]
    scope = "/".join(name.split("/")[:2 if name.startswith("@") else 1])
    for package in files.matching("*/package.json") + files.matching("*/*/package.json"):
        text = "".join(files.texts(package))
        if re.search(rf"\"name\"\s*:\s*\"{re.escape(scope)}\"", text):
            folder, rest = posixpath.dirname(package), name.removeprefix(scope).strip("/")
            main = re.search(r"\"(?:main|module|source)\"\s*:\s*\"([^\"]+)\"", text)
            out += [posixpath.normpath(posixpath.join(folder, at)) for at in (
                [rest, f"src/{rest}"] if rest else [*([main.group(1)] if main else []), "src/index", "index"])]
    return out


def _shell_for(files: _Files | None) -> _Shell:
    return _Shell(files, folders=files.folders if files is not None else ())


#: The calls that start a program.
_LAUNCHES = frozenset({
    "run", "call", "check_call", "check_output", "Popen", "system", "popen", "create_subprocess_exec", "create_subprocess_shell",
    "execv", "execve", "execvp", "execl", "execlp", "spawnv", "spawnl", "getoutput", "getstatusoutput",
})


def _module_folders(env: Mapping[str, str]) -> list[str]:
    """The folders a command's settings have Python look for modules in, from the one it runs in."""
    named = [re.sub(r"^\$(PWD\b|\{PWD\})", ".", f) for f in env.get("PYTHONPATH", "").split(":") if f]
    return [f for f in named if "$" not in f]


def _packages_first(path: str, run: ScriptRun, files: _Files) -> list[Loaded]:
    """The `__init__.py` of each package that `python -m pkg.tool` loads before the tool."""
    parts = posixpath.relpath(path, run.folder).split("/")[:-1] if run.as_module else []
    return [m for i in range(1, len(parts) + 1) if ".." not in parts
            for p in [posixpath.normpath(posixpath.join(run.folder, *parts[:i], "__init__.py"))] for t in files.texts(p) for m in [Loaded(p, t)]]


def _read_script(
    path: str, text: str, run: ScriptRun | None = None, *, files: _Files | None = None, credential: bool = False,
) -> _FileSends:
    """What a file's code sends when `run` runs it, or when code imports it."""
    if path.endswith(".ipynb"):
        text = _notebook_code(text)
    first, plain = text.partition("\n")[0], not _SCRIPT_FILE.search(path)
    named = path.endswith((".py", ".ipynb")) or re.match(r"#!.*\b(python|uv run|pipx run)", first) is not None
    tree = parsed(text) if named or plain and not first.startswith("#!") else None
    if tree is None and named:
        return _FileSends(path=path, text=text, at_top=True, unread=True, stopped_at=Loaded(path, None))
    if tree is None:
        started = run or ScriptRun()
        if path.endswith((".sh", ".bash", ".zsh")) or re.match(r"#!.*\b(ba|z|da)?sh\b", first):
            shell = _shell_for(files)
            own = _from_its_folder(text, path, files)
            sends = shell.script(shell.with_sourced(own, folder=started.folder), env=started.env, args=started.args, folder=started.folder)
            sender = _sent_from(sends[0], path, own, files, folder=started.folder) if sends else None
            return _FileSends(path=path, text=text, at_top=bool(sends), credentials=frozenset(shell.reads_with),
                              unread=sender is not None and sender.text is None, stopped_at=sender)
        sender = _other_code_sends(js_as_run(text, started), files=files, path=path, credential=credential)
        return _FileSends(path=path, text=text, at_top=sender is not None, unread=sender is not None and sender.text is None, stopped_at=sender)
    if files is None:
        found = _sending_lines(text)
        return _FileSends(path=path, text=text, at_top=found is None or bool(found.lines))
    reach = files.reach(strict=run is not None and run.unguarded)
    if run is None:
        return _as_reached(path, text, reach.imports([Loaded(path, text)]), reach)
    code, left = text, files.as_its_modules_leave(run, tree, path=path)
    if python_as_run(tree, left):
        code = ast.unparse(tree)  # Written out again, so each line is the one the check of it names.
        tree = ast.parse(code)
    token = _reading.set(replace(_reading.get() or _Reading(), env=left.env))
    try:
        return _as_reached(path, text, reach.runs(path, code, tree, first=_packages_first(path, run, files)), reach)
    finally:
        _reading.reset(token)


def _as_reached(path: str, text: str, sends: bool, reach: Reach) -> _FileSends:
    """What a search of a Python file's run or import found."""
    at = reach.stopped_at if sends else None
    return _FileSends(path=path, text=text, at_top=sends, unread=reach.unread and (at is None or at.text is None), stopped_at=at)


def _sent_from(sent: _ProgramSend, path: str, text: str, files: _Files | None, *, folder: str) -> Loaded | None:
    """The other file that a command in a shell script sends from, None for one that the script writes out: the
    script the command runs, or the one that has it, which the shell script sources."""
    if sent.named:  # What a program prints is in no file, so it is the script itself that the check can't read.
        return Loaded(path if _WHAT_IT_PRINTS in sent.note else sent.named, None)
    if sent.note == _RUNS_A_SENDING_SCRIPT:
        return Loaded(sent.parts[-1].name, sent.parts[-1].text) if sent.parts else None
    program = sent.line.partition(" ")[0]
    sourced = [files.place(_path_from(folder, found["quoted"] or found["bare"])) for found in _SOURCED.finditer(text)
               ] if files is not None and program not in text else []
    return next((Loaded(at, held) for at in sourced for held in files.texts(at) if program in held), None)  # type: ignore[union-attr]


def _notebook_code(text: str) -> str:
    """A notebook's code cells as one script, less the lines only a notebook runs, whose `!` commands become calls."""
    try:
        cells = json.loads(text).get("cells", [])
        sources = ["".join(c.get("source", "")) for c in cells if c.get("cell_type") == "code"]
    except (ValueError, AttributeError, TypeError):
        return "("  # Nothing the check can read, so it counts as code that sends.
    sql_here = any(re.search(r"^%sql\s+(?:sqlite|duckdb):", source, re.M) for source in sources)
    return "\n".join(_as_plain_python(source, sql_here=sql_here) for source in sources)


def _as_plain_python(source: str, *, sql_here: bool) -> str:
    """One notebook cell with what only a notebook runs, `!ls`, `%run x.py`, `%%bash`, as the calls that do the same.
    `sql_here` says the notebook's `%sql` reaches a database file."""
    magic = re.match(r"\s*%%(\w+)[^\n]*\n?", source)
    kind, rest = (magic.group(1), source[magic.end():]) if magic is not None else ("", source)
    if kind in ("bash", "sh"):
        return f"__import__('os').system({rest!r})"
    if kind == "sql":
        return "pass" if sql_here or not _is_a_sql_write(rest.strip()) else "("
    if kind in ("html", "HTML", "javascript", "js", "latex", "markdown", "svg", "writefile"):
        return "pass"
    if kind and kind not in ("time", "timeit", "capture", "prun"):
        return "("  # Another language, or a tool's own.
    return "\n".join(_plain_line(line, sql_here=sql_here) for line in rest.splitlines())


def _plain_line(line: str, *, sql_here: bool) -> str:
    found = re.fullmatch(r"(\s*+)((?:[\w, ]++=\s*+)?)(!!?|%)(.*)", line)
    if found is None:
        return re.sub(r"\S.*", "pass", line) if re.fullmatch(r"\s*(?:\?{1,2}[\w.]+|[\w.]+\?{1,2})\s*", line) else line
    indent, name, mark, said = found.groups()
    word, _, given = said.partition(" ")
    if mark != "%":
        return f"{indent}{name}__import__('os').{'popen' if name else 'system'}({said!r})"
    if word == "run" and given.strip():
        return f"{indent}__import__('os').system({'python ' + given!r})"
    if word in ("time", "timeit") and given.strip():
        return f"{indent}{name}{given}"
    if word == "sql" and not sql_here and _is_a_sql_write(given.strip()):
        return "("
    return f"{indent}{name}None" if name else f"{indent}pass"


#: The ways a shell script names the folder it is in.
_OWN_FOLDER = re.compile(
    r"\$\(\s*+cd\s++(?:--\s++)?\"?\$\(dirname\s[^()$]*+\$\{?(?:0|BASH_SOURCE)\b[^()]*+\)\"?((?:/\.\.)*+)\"?(?:(?!pwd)[^()])*+pwd[^()]*+\)"
    r"|\$\(dirname\s[^()$]*+\$\{?(?:0|BASH_SOURCE)\b[^()]*+\)"
    r"|\$\{(?:0|BASH_SOURCE(?:\[0\])?)%/\*\}")


def _from_its_folder(text: str, path: str, files: _Files | None) -> str:
    """A shell script with the folder it is in written out where it asks for it, from the project's own, whichever it runs in."""
    folder = posixpath.join(files.root_path if files is not None else "", posixpath.dirname(path) or ".")
    return _OWN_FOLDER.sub(lambda m: folder + (m.group(1) or ""), text)


#: A module that changes the words a script was started with, or its settings.
_CHANGES_WORDS = re.compile(
    r"\bargv\s*+(?:\[[^\]\n]*+\]\s*+)?\+?=(?!=)|\bargv\.(?:append|extend|insert|remove|pop|clear)\b"
    # Another name for the list, which its changes then go by.
    r"|\bargv[ \t]++as[ \t]++(?!argv\b)|(?<![=!<>])=[ \t]*+(?:sys\.)?argv[ \t]*+(?:$|[;#)])", re.M)
_CHANGES_SETTINGS = re.compile(
    r"\benviron\s*+(?:\[[^\]\n]*+\]\s*+)?\|?=(?!=)|\benviron\.(?:update|setdefault|pop|clear)\b|\boverride\s*=\s*True|\bputenv\b")


def _module_paths(module: str) -> list[str]:
    path = module.replace(".", "/")
    return [f"{path}.py", f"{path}/__init__.py"]


def _text_on_disk(path: str) -> str:
    """A file's text, in the encoding that its first lines name, as Python reads a module."""
    with tokenize.open(path) as file:
        return file.read()


class _Files:
    """The scripts and modules a conversation's cells run or import, as the
    checked cell writes them before it runs them, or as they are on disk, or,
    where the host finds none, as an earlier cell wrote them."""

    def __init__(self, reader: wc._Reader, values: _Values, *, project_root: Path | None) -> None:
        self.reader = reader
        self.values = values
        self.root = project_root
        self.folders = list(dict.fromkeys(
            [*([str(project_root)] if project_root is not None else []), ".", *self._added_folders()]
        ))
        #: The files that are there and that the check can't read: too long, in an encoding they don't name, or left as it can't work out.
        self.large: set[str] = set()
        #: Where in the cell the call being read stands, which tells the writes before it from those after.
        self.now: tuple[int, int] | None = None
        self._writes: dict[int, list[_Written]] = {}

    def _added_folders(self) -> Iterator[str]:
        for cell in self.reader.cells:
            for call in cell.calls:
                if self.reader.dotted(call.func) in ("sys.path.insert", "sys.path.append", "os.chdir") and call.args:
                    folder = self.values.text(call.args[-1])
                    if folder and HOLE not in folder:
                        yield folder

    def sends(self, path: str, text: str, run: ScriptRun | None, *, credential: bool = False) -> _FileSends:
        """What a file's text sends. A script that leads back to itself adds nothing the second time."""
        reading = _reading.get() or _Reading()
        seen, words = reading.seen, None if run is None else run.args
        folders = reading.folders
        if run is not None:
            # Python looks in the script's folder first, then in those the command names.
            named = [posixpath.normpath(posixpath.join(run.folder, f)) for f in _module_folders(run.env)]
            code = _notebook_code(text) if path.endswith(".ipynb") else text
            added = folders_added(tree, path) if "sys.path" in text and (tree := module(code)) is not None else ()
            own = run.folder if run.as_module else posixpath.dirname(path)
            folders = tuple(dict.fromkeys((own, *named, *added, *folders)))
        inside = replace(reading, paths=reading.paths | {(path, words)}, folders=folders, alone=False, linked=None,
                         env=reading.env if run is None else run.env)
        key = (path, text, run is None, words, credential, folders, frozenset(inside.env.items()), run is not None and run.unguarded, seen.changes)
        if key in seen.files:
            return seen.files[key]
        if (path, words) in reading.paths or len(reading.paths) >= _FILE_DEPTH:
            seen.cuts += 1
            return _FileSends(path=path, text=text, at_top=run is not None and (path, words) not in reading.paths)
        cuts = seen.cuts
        token = _reading.set(inside)
        try:
            seen.files[key] = found = _read_script(path, text, run, files=self, credential=credential)
        finally:
            _reading.reset(token)
        if seen.cuts != cuts:
            seen.unsure.add(key)
        if not reading.paths:
            seen.settle()
        return found

    def reach(self, *, strict: bool = False) -> Reach:
        """A search of what running or importing the project's Python can reach."""
        seen = (_reading.get() or _Reading()).seen
        return Reach(find=self.imported_by, sends=functools.partial(_sending_lines, files=self), starts=self.starts,
                     until=seen.deadline(), strict=strict)

    def command_sends(self, path: str, text: str, name: str) -> bool:
        """Whether a command that loads a module and calls something in it sends, as the module loads or as it is called."""
        return self._loaded_reach(path, text)[1] or self.call_sends(path, text, name)

    def call_sends(self, path: str, text: str, name: str, *, on_an_object: bool = False, to_read: bool = False, call: ast.Call | None = None) -> bool:
        """Whether calling something by its name in a module, or in one it imports,
        sends. `on_an_object` leaves only the methods of its classes, and `call` is the call, where there is one."""
        seen = (_reading.get() or _Reading()).seen
        key = (path, text, name, on_an_object, to_read, call and ast.dump(call), seen.changes)
        if key not in seen.calls:
            seen.calls[key] = self._loaded_reach(path, text)[0].calls(name, on_an_object=on_an_object, to_read=to_read, call=call)
        return seen.calls[key]

    def unread_by(self, path: str, text: str) -> str:
        """The file that the last question about a module (`call_sends`) stopped at since the check can't read it, "" for none."""
        reach = self._loaded_reach(path, text)[0]
        return reach.stopped_at.path if reach.unread and reach.stopped_at is not None and reach.stopped_at.text is None else ""

    def answer_sends(self, path: str, text: str, verb: str) -> bool:
        """Whether an app a module defines, or one it imports, sends as it answers a request made with `verb`."""
        return self._loaded_reach(path, text)[0].answers(verb)

    def _loaded_reach(self, path: str, text: str) -> tuple[Reach, bool]:
        """The search through a module and what it imports, kept for the check, since loading them is the slow part,
        and whether loading them sends."""
        seen = (_reading.get() or _Reading()).seen
        key = (path, text, seen.changes)
        if key not in seen.reaches:
            reach = self.reach()
            seen.reaches[key] = (reach, reach.imports([Loaded(path, text)]))
        return seen.reaches[key]

    def read(self, path: str, run: ScriptRun | None = None, *, credential: bool = False) -> list[_FileSends]:
        """What `path` may hold when the checked cell imports it, or when
        `run` runs it; empty when no file is found."""
        found = [self.sends(path, text, run, credential=credential) for text in self.texts(path)]
        return [*found, _FileSends(path=path, text="", at_top=True, unread=True, stopped_at=Loaded(path, None))] if path in self.large else found

    def texts(self, path: str) -> list[str]:
        """What `path` may hold when the checked cell reaches it."""
        self.large.discard(path)
        held = self.left_in(path)
        if held is None:
            held = self._on_disk(path)
        if held is None:
            held = self._written_by(reversed(self.reader.cells), path, now=None) or []
        if None in held:
            self.large.add(path)
        return [text for text in held if text is not None]

    def _on_disk(self, path: str) -> list[str | None] | None:
        """What a file holds before the checked cell runs: a None for one the check can't read, or no list when there is none."""
        path = posixpath.expanduser(re.sub(r"^\$(HOME\b|\{HOME\})", "~", path))
        for folder in self.folders:
            found = posixpath.normpath(posixpath.join(folder, path))
            try:
                if os.path.isfile(found):
                    return [_text_on_disk(found) if os.path.getsize(found) < (_PYTHON_LIMIT if found.endswith(".py") else _FILE_LIMIT) else None]
            except (SyntaxError, UnicodeDecodeError):
                if _SCRIPT_FILE.search(found):
                    return [None]  # A program that was compiled is no script.
            except OSError:
                continue
        return None

    @property
    def root_path(self) -> str:
        return str(self.root) if self.root is not None else os.getcwd()

    def place(self, path: str) -> str:
        """A path as the files are kept by: from the project's root when it is inside."""
        path = posixpath.normpath(posixpath.expanduser(path))
        return "." if path == self.root_path else path.removeprefix(f"{self.root_path}/")

    def _key(self, path: str) -> str:
        """A path's place as changes are kept by, since some disks read `makefile` and `Makefile` as one name."""
        return self.place(path).casefold()

    def change(self, path: str, texts: Sequence[str | None]) -> None:
        """Keep what a command leaves in a file, for those the check reads after it."""
        seen = (_reading.get() or _Reading()).seen
        seen.changes += 1
        key = self._key(path)
        seen.changed[key] = _Change(tuple(dict.fromkeys(texts)), self.now or (0, 0), id(self), seen.changed.get(key))

    def begin_call(self, at: tuple[int, int]) -> None:
        """Start on the call at a place in the cell. A call that is read again, as one in a function is for each
        place that calls it, finds the files as it found them the first time."""
        self.now = at
        seen = (_reading.get() or _Reading()).seen
        for key, change in list(seen.changed.items()):
            left: _Change | None = change
            while left is not None and (left.by, left.at) == (id(self), at):
                left = left.before
            if left is None:
                del seen.changed[key]
            elif left is not change:
                seen.changed[key] = left
            seen.changes += left is not change

    def left_in(self, path: str) -> list[str | None] | None:
        """What the checked cell and its commands leave in a file by the time of the call being read;
        None when they don't change it. A text the check can't work out is a None."""
        change = (_reading.get() or _Reading()).seen.changed.get(self._key(path))
        if change is not None and change.by == id(self) and self.now is not None and change.at > self.now:
            change = None
        after = change.at if change is not None and change.by == id(self) else (0, 0)
        held = None if change is None else list(change.texts)
        made = self._written_by(self.reader.checked, path, held=held, after=after, now=self.now)
        return held if made is None else made

    def _written_by(
        self, cells: Iterable[wc._Cell], path: str, *, now: tuple[int, int] | None, held: list[str | None] | None = None,
        after: tuple[int, int] = (0, 0), depth: int = 0,
    ) -> list[str | None] | None:
        """The texts the first of `cells` that writes `path` may leave in it, or None when none does. A write that a
        loop or a function may make before `now`, or to a path the check knows a part of, leaves what was there as well."""
        for cell in cells:
            wrote = False
            for write in self._written_in(cell):
                later = now is not None and write.at > now
                fits = self._fits(write.paths, path) if write.at >= after and (write.again or not later) else False
                if fits is False:
                    continue
                copied = write.copied and depth < 4
                texts = (self._written_by([cell], write.copied, now=write.at, depth=depth + 1) or self._on_disk(write.copied) or [None]
                         ) if copied else [write.text]
                sure = fits is True and not later
                before = held if wrote or held is not None else self._on_disk(path) or [] if write.adds or not sure else []
                if write.adds:
                    texts = [None if a is None or b is None else a + b for a in before or [""] for b in texts][:_MOST_TEXTS]
                held, wrote = list(dict.fromkeys(texts if sure else [*(before or []), *texts])), True
            if wrote:
                return held
        return None

    def _fits(self, written: Iterable[str], path: str) -> bool | None:
        """Whether a file a cell writes is the one at `path`: None when only its name is known to be."""
        asked = {self._key(posixpath.join(folder, path)) for folder in ("", *self.folders[1:])}
        own, unsure = self._key(path), False
        for one in written:
            if _PICKED_AS_IT_RUNS.search(one) or _PICKED_AS_IT_RUNS.search(path):
                unsure |= posixpath.basename(one) == posixpath.basename(path)
            elif self._key(one) in asked:
                return True
            else:  # A folder the cell changes into may be the one it's written in.
                unsure |= any(self._key(posixpath.join(folder, one)) == own for folder in self.folders[1:])
        return None if unsure else False

    def _written_in(self, cell: wc._Cell) -> list[_Written]:
        """The writes a cell makes to files whose paths it says, in order."""
        if self.reader.reads_one_call or id(cell) not in self._writes:
            holders = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.For, ast.AsyncFor, ast.While)
            inside = {id(n) for f in ast.walk(cell.tree) if isinstance(f, holders) for n in ast.walk(f)}
            found = [replace(w, again=id(call) in inside) for call in cell.calls for w in self._write_at(call, cell)]
            self._writes[id(cell)] = sorted(found, key=lambda w: w.at)
        return self._writes[id(cell)]

    def _write_at(self, call: ast.Call, cell: wc._Cell) -> Iterator[_Written]:
        """The write a call makes to a file, a copy or a move of another among them."""
        at = (call.lineno, call.col_offset)
        if self.reader.dotted(call.func) in _COPIES_A_FILE and len(call.args) > 1:
            (source, target) = (self.values.text(a) or "" for a in call.args[:2])
            target = posixpath.join(target, posixpath.basename(source)) if target.endswith("/") or os.path.isdir(posixpath.join(self.folders[0], target)) else target
            if source and target:
                yield _Written(at, (target,), copied=source)
            return
        write = wc._file_write(call, self.reader)
        paths = self.reader.paths(write.target, cell=cell) if write is not None and write.target is not None else []
        if write is None or isinstance(paths, wc._Unknown) or not paths:
            return
        method = wc._last_name(call.func)
        if method in ("write_text", "write_bytes"):
            given = [call.args[0] if call.args else wc._keyword(call, "data")]
        else:
            given = _handle_writes(call, cell.tree)
        said = [self.values.text(a) if a is not None and not (isinstance(a, ast.Constant) and not a.value) else "" if a is not None else None for a in given]
        yield _Written(at, tuple(paths), text=None if None in said else "".join(map(str, said)), adds=write.kind == "append")

    def made(self) -> list[str]:
        """The files the checked cell and its commands write, by the paths they are kept by, a part picked as it runs among them."""
        seen = (_reading.get() or _Reading()).seen
        return [*seen.changed, *(self._key(p) for cell in self.reader.checked for write in self._written_in(cell) for p in write.paths)]

    def matching(self, pattern: str) -> list[str]:
        """The project's files a pattern names, less installed packages'."""
        listed = (_reading.get() or _Reading()).seen.listed
        for folder in self.folders[:2]:
            if folder not in listed:
                listed[folder] = task_files.files_under(Path(folder))
        return sorted({p for folder in self.folders[:2] for p in task_files.files_matching(listed[folder], pattern)})

    def as_its_modules_leave(self, run: ScriptRun, tree: ast.Module, *, path: str) -> ScriptRun:
        """How a command starts a script, less the words and settings that a
        project module the script imports may change first."""
        if not run.args and not run.local and run.args is None:
            return run
        todo, read = [(path, tree)], {path}
        words, env = run.args, run.env
        for at, held in todo:
            if words is None and not env:
                break
            for node in ast.walk(held):
                for m in self.imported_by(node, at) if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                    if m.path in read:
                        continue
                    read.add(m.path)
                    if m.text is None or len(read) > _LOADED_FILES:
                        return ScriptRun()
                    words = None if _CHANGES_WORDS.search(m.text) else words
                    env = {} if _CHANGES_SETTINGS.search(m.text) else env
                    if (inner := module(m.text)) is not None:
                        todo.append((m.path, inner))
        return ScriptRun(words, env)

    def sources_of(self, path: str) -> list[str]:
        """The files a build may make `path` from, by its name: `src/push.ts` for `dist/push.js`."""
        parts = path.split("/")
        at = next((i for i in range(len(parts) - 2, -1, -1) if parts[i] in _BUILT_FOLDERS), None)
        settings = "".join(self.texts("tsconfig.json"))
        out = re.search(r"\"outDir\"\s*:\s*\"(?:\./)?([^\"]+?)/?\"", settings)
        if at is None and (out is None or not path.startswith(f"{out.group(1)}/")):
            return []
        base, inner = ("", path.removeprefix(f"{out.group(1)}/")) if at is None and out is not None else ("/".join(parts[:at]), "/".join(parts[(at or 0) + 1:]))
        stem = re.sub(r"(?:\.min)?\.[cm]?js$", "", inner)
        if stem == inner:
            return []
        ends = (".ts", ".mts", ".cts", ".tsx", ".js", ".mjs", ".cjs", ".jsx", "/index.ts", "/index.js")
        # `dist/src/x.js` and `dist/esm/x.js` have a folder of the build's own before the source's name.
        stems = dict.fromkeys((stem, stem.partition("/")[2] or stem))
        places = [posixpath.normpath(posixpath.join(base, folder, f"{one}{end}")) for one in stems for folder in ("src", "", "source", "lib") for end in ends]
        found = next((p for p in places if p != path and self.texts(p)), None)
        if found is not None:
            return [found]
        name = posixpath.basename(stem)
        return self.matching(posixpath.join(base, f"src/**/{name}.{{ts,mts,cts,tsx,js,mjs,cjs,jsx}}"))[:_MOST_TEXTS] if re.fullmatch(r"[\w.-]+", name) else []

    def source_texts(self, places: Sequence[str], ends: tuple[str, ...]) -> list[str]:
        """The texts of a compiled program's own source: the files or folders its command names, and, for Go,
        the project's packages they import."""
        texts: list[str] = []
        todo, read = [posixpath.normpath(p) for p in places], set[str]()
        named = re.search(r"^module[ \t]+(\S+)", "".join(self.texts("go.mod")), re.M) if ".go" in ends else None
        for place in todo:
            pattern = f"{'' if place == '.' else f'{place}/'}{'*' if '.go' in ends else '**/*'}"
            files = [place] if place.endswith(ends) else [p for end in ends for p in self.matching(f"{pattern}{end}")]
            for path in files:
                if path in read or re.search(r"_test\.go$|(?:^|/)(?:[tT]ests?|target|obj|bin/(?:Debug|Release)|\.build)/", path) or len(read) > _LOADED_FILES:
                    continue
                read.add(path)
                texts += (held := self.texts(path))
                for package in re.findall(rf"\"{re.escape(named.group(1))}/([^\"\s]+)\"", "\n".join(held)) if named is not None else ():
                    todo += [package] if package not in todo else []
        return texts

    def imported_by(self, node: ast.Import | ast.ImportFrom, path: str) -> list[Loaded]:
        """The project files an import in the file at `path` loads, a package's
        own first; none for an installed package's."""
        added = (_reading.get() or _Reading()).folders
        folders: Sequence[str] = [*added, *(f for f in ("", "src", *self.packages) if f not in added)]
        modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
        inner = [a.name for a in node.names if a.name != "*"] if isinstance(node, ast.ImportFrom) else []
        if isinstance(node, ast.ImportFrom) and node.level:
            folders = [posixpath.join(posixpath.dirname(path), *[".."] * (node.level - 1))]
        out: dict[str, Loaded] = {}
        for module in modules:
            parts = [p for p in module.split(".") if p]
            for folder in folders:
                base = posixpath.join(folder, *parts)
                found = [*self._module(base)] if parts else []
                found += [m for name in inner for m in self._module(posixpath.join(base, name))]
                if found:
                    above = [m for i in range(1, len(parts)) for m in self._module(posixpath.join(folder, *parts[:i]))]
                    out |= {m.path: m for m in (*above, *found)}
                    break
            else:
                if parts and not (isinstance(node, ast.ImportFrom) and node.level):
                    out |= {m.path: m for m in self._anywhere(parts, inner)}
        return list(out.values())

    @functools.cached_property
    def _held_in(self) -> dict[str, list[str]]:
        """The folders that hold a module or a package of each name, for one that Python finds by a setting the check doesn't read."""
        out: dict[str, list[str]] = {}
        for path in self.matching("**/*.py"):
            *folders, file = path.split("/")
            out.setdefault(file.removesuffix(".py"), []).append("/".join(folders))
            for i, folder in enumerate(folders):
                if (held := out.setdefault(folder, []))[-1:] != ["/".join(folders[:i])]:
                    held.append("/".join(folders[:i]))
        return {name: list(dict.fromkeys(held)) for name, held in out.items()}

    def _anywhere(self, parts: Sequence[str], inner: Sequence[str]) -> list[Loaded]:
        """The project's modules an import may mean when no folder the check knows of has it."""
        if parts[0] in sys.stdlib_module_names or _comes_from(parts[0], _HTTP_LIBRARIES | _SERVICE_LIBRARIES | _DATABASE_LIBRARIES):
            return []
        for folder in self._held_in.get(parts[0], ())[:_MOST_TEXTS]:
            if self._module(posixpath.join(folder, "__init__")):
                continue  # `app/clients/redis.py` is no module of its own: it is `app.clients.redis`.
            base = posixpath.join(folder, *parts)
            if found := [*self._module(base), *(m for name in inner for m in self._module(posixpath.join(base, name)))]:
                return found
        return []

    def settings(self, env: Mapping[str, str]) -> project_settings.ProjectFiles:
        """The project's files as the reader of its settings takes them, one for each check."""
        seen = (_reading.get() or _Reading()).seen
        key = (frozenset(env.items()), seen.changes)
        if key not in seen.settings:
            seen.settings[key] = project_settings.ProjectFiles(
                text=lambda path: next(iter(self.texts(path)), None), matching=self.matching, env=env,
                imported=lambda node, path: [(m.path, m.text) for m in self.imported_by(node, path)])
        return seen.settings[key]

    @functools.cached_property
    def packages(self) -> list[str]:
        """The folders of the other packages in a repository that has several, where Python finds each one's modules."""
        held = [posixpath.dirname(p) for p in self.matching("{*,*/*}/pyproject.toml")]
        return [f"{folder}{inside}" for folder in held for inside in ("/src", "")]

    def _module(self, base: str) -> list[Loaded]:
        """The file of a module, by its path without the end."""
        seen = (_reading.get() or _Reading()).seen
        key = (base, seen.changes)
        if key not in seen.modules:
            seen.modules[key] = self._module_at(base)
        return seen.modules[key]

    def _module_at(self, base: str) -> list[Loaded]:
        for path in (f"{posixpath.normpath(base)}{end}" for end in (".py", "/__init__.py")):
            texts = self.texts(path)
            if texts or path in self.large:
                return [*(Loaded(path, text) for text in texts), *([Loaded(path, None)] if path in self.large else [])]
        return []

    def named_in(self, node: ast.AST) -> list[str]:
        """The script files a place in a cell names."""
        out: list[str] = []
        for inner in ast.walk(node):
            if isinstance(inner, (ast.Constant, ast.JoinedStr, ast.Name)):
                text = self.values.text(inner)
                if text is not None and len(text) < _PART_CHARS:
                    out += _SCRIPT_NAMES.findall(text)
        return list(dict.fromkeys(out))

    def starts(self, call: ast.Call, path: str) -> bool | list[Loaded]:
        """Whether a call in the file at `path` runs another of the project's
        files and that one sends, or the modules it loads by a name."""
        last = wc._last_name(call.func)
        if last in _LAUNCHES and call.args:
            return self._launches(call, path)
        if last in ("run_path", "spec_from_file_location", "SourceFileLoader") and call.args:
            named = self._scripts_named(call, path)
            return any(f.at_top for f in named) if named else last == "run_path"
        if last == "exec" and isinstance(call.func, ast.Name):
            return any(f.at_top for f in self._scripts_named(call, path))
        if last not in ("run_module", "import_module", "__import__") or not call.args:
            return False
        name = self.values.text(call.args[0]) if isinstance(call.args[0], ast.Constant) else None
        if name is not None:
            found = self.imported_by(ast.Import([ast.alias(name)]), path)
            if last == "run_module":  # It runs what the module keeps for a script.
                return any(f.at_top for m in found for f in self.read(m.path, ScriptRun()))
            return found
        return self._modules_like(call.args[0]) or True

    def _launches(self, call: ast.Call, path: str) -> bool:
        """Whether a program a script starts, by words it makes as it runs, sends:
        `[sys.executable, str(HERE / "push.py")]`, or a script it can't name. One whose
        words are all written out in the call is read where the check reads commands."""
        given = call.args[0]
        whole = given.elts if isinstance(given, (ast.List, ast.Tuple)) else call.args
        tree = next((t for text in self.texts(path) if (t := module(text)) is not None), None)
        if tree is None:
            return False
        folder = next((f for k in call.keywords if k.arg == "cwd" and (f := written_path(k.value, path, tree)) is not None), ".")
        if folder == "." and all(isinstance(w, ast.Constant) for w in whole):
            return False
        shell = _Shell(self, folders=self.folders)
        text = written_path(given, path, tree)
        if text is not None and re.search(r"\s", text):
            return bool(shell.script(text, folder=folder))
        words = _words_of(given, tree) or list(whole)
        if not words:
            return False
        said = [written_path(w, path, tree) for w in words]
        runs_python = said[0] is not None and _PYTHON.match(posixpath.basename(said[0])) is not None
        unnamed = said.index(None) if runs_python and None in said else 0
        if unnamed and all(w is not None and w.startswith("-") for w in said[1:unnamed]):
            # `for name in ("a.py", "b.py"): run([sys.executable, name])`, or a name the check can't tell.
            named = self._scripts_named(ast.Call(func=call.func, args=[words[unnamed]], keywords=[]), path)
            held = [] if named else _held_by(words[unnamed], tree)
            if not named and (not held or None in held):
                return True
            named += [f for h in held if h is not None for f in self._scripts_named(ast.Call(func=call.func, args=[h], keywords=[]), path)]
            return any(f.at_top for f in named)
        if said[0] is None:
            return any(f.at_top for f in self._scripts_named(call, path))
        # A word that the function around the call is given is read where the function is called (`OutsideSends.with_project`).
        given_here = _parameters_around(call, tree)
        return bool(shell.words([
            other_code.MADE_THERE if text is None else text for word, text in zip(words, said, strict=True)
            if text is not None or not (isinstance(word, ast.Name) and word.id in given_here)
        ], folder=folder))

    def _scripts_named(self, call: ast.Call, path: str) -> list[_FileSends]:
        """What each script a call names sends when it runs with words the check
        doesn't have, found beside the file at `path` or from the project's root."""
        names = [n for a in (*call.args, *(k.value for k in call.keywords)) for c in ast.walk(a)
                 if isinstance(c, ast.Constant) and isinstance(c.value, str) and len(c.value) < _PART_CHARS
                 for n in re.findall(r"[^\s'\";|&]+", c.value) if _SCRIPT_FILE.search(n)]
        beside = posixpath.dirname(path)
        out = [f for n in names for f in self.read(posixpath.normpath(posixpath.join(beside, n)), ScriptRun())
               or self.read(posixpath.normpath(n), ScriptRun())]
        if any(isinstance(n, ast.Name) and n.id == "__file__" for a in call.args for n in _whole_parts(a)):
            out += self.read(path, ScriptRun())
        return out

    def _modules_like(self, name: ast.expr) -> list[Loaded]:
        """The project's modules a name made as the script runs may be, by the folder it starts with."""
        parts = name.values if isinstance(name, ast.JoinedStr) else [name.left] if isinstance(name, ast.BinOp) else []
        starts = parts[0].value if parts and isinstance(parts[0], ast.Constant) else ""
        folder = str(starts).rpartition(".")[0].replace(".", "/")
        found = {posixpath.join(folder, p.name) for root in self.folders if folder for p in Path(root, folder).glob("*.py")}
        return [Loaded(path, text) for path in sorted(found) for text in self.texts(path)]

    def credentials_in(self, file: _FileSends) -> set[str]:
        """The saved connections' variables a script names, with those the project modules it imports name."""
        names: set[str] = set()
        todo, read = [file], {file.path}
        for at in todo:
            names |= _credential_names(at.text) | at.credentials
            tree = parsed(at.text) if at.path.endswith(".py") and len(todo) < _LOADED_FILES else None
            for node in ast.walk(tree) if tree is not None else ():
                for m in self.imported_by(node, at.path) if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                    if m.path not in read:
                        read.add(m.path)
                        todo.append(_FileSends(path=m.path, text=m.text or "", at_top=False))
        return names

    def loaded(self) -> Iterator[tuple[Loaded, bool]]:
        """Each project file the conversation loads itself, and whether it was
        loaded by path, so its functions go by no module's name."""
        for cell in self.reader.cells:
            for node in cell.signs.imports:
                yield from ((m, False) for m in self.imported_by(node, ""))
            for call in cell.calls:
                if wc._last_name(call.func) in ("spec_from_file_location", "exec", "run_path", "SourceFileLoader"):
                    yield from ((Loaded(path, t), True) for path in self.named_in(call) for t in self.texts(path))


#: The most texts a file may be left with that the check keeps apart.
_MOST_TEXTS = 8
_COPIES_A_FILE = frozenset({"shutil.copy", "shutil.copy2", "shutil.copyfile", "shutil.move", "os.rename", "os.replace"})
#: A part of a path that the code picks as it runs.
_PICKED_AS_IT_RUNS = re.compile(rf"[*$\x00{wc._RUN_TIME_PART}{wc._HOLE}{HOLE}]")


def _handle_writes(opened: ast.Call, tree: ast.AST) -> list[ast.expr | None]:
    """What is written to a file that a call opens, `with open(p, "w") as f: f.write(x)`, in order, with None for
    a use of it that the check doesn't read."""
    held: tuple[str, ast.AST] | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            name = next((i.optional_vars.id for i in node.items if i.context_expr is opened and isinstance(i.optional_vars, ast.Name)), None)
            held = (name, node) if name is not None else held
        elif isinstance(node, ast.Assign) and node.value is opened and isinstance(node.targets[0], ast.Name):
            held = (node.targets[0].id, tree)
        elif isinstance(node, ast.Attribute) and node.value is opened:  # `open(p, "w").write(x)`
            return [c.args[0] if node.attr == "write" and c.args else None for c in ast.walk(tree) if isinstance(c, ast.Call) and c.func is node]
    if held is None:
        return [None]
    out: list[tuple[int, int, ast.expr | None]] = []
    called = {id(c.func.value): c for c in ast.walk(held[1]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    for node in ast.walk(held[1]):
        if isinstance(node, ast.Name) and node.id == held[0] and isinstance(node.ctx, ast.Load):
            call = called.get(id(node))
            method = call.func.attr if call is not None and isinstance(call.func, ast.Attribute) else ""
            if method not in ("close", "flush"):
                out.append((node.lineno, node.col_offset, call.args[0] if call is not None and method == "write" and call.args else None))
    return [node for _, _, node in sorted(out, key=lambda found: found[:2])]


def _parameters_around(call: ast.Call, tree: ast.Module) -> set[str]:
    """The names that the functions around a call are given by their callers."""
    around = [n for n in ast.walk(tree) if isinstance(n, FUNCTIONS) and any(held is call for held in ast.walk(n))]
    return {a.arg for f in around for a in (*f.args.posonlyargs, *f.args.args, *f.args.kwonlyargs, f.args.vararg, f.args.kwarg) if a is not None}


def _words_of(given: ast.expr, tree: ast.Module) -> list[ast.expr]:
    """The words of a command a script keeps in a name, `cmd = ["python", path]`, with those it adds
    later: `cmd.append(x)`, `cmd += [y]`. None of them when it's set in more than one way."""
    if isinstance(given, (ast.List, ast.Tuple)):
        return [e.value if isinstance(e, ast.Starred) else e for e in given.elts]
    if not isinstance(given, ast.Name):
        return []
    made = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == given.id for t in n.targets)]
    if len(made) != 1 or not isinstance(made[0], (ast.List, ast.Tuple)):
        return []
    out = _words_of(made[0], tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == given.id:
            out += _words_of(node.value, tree) if isinstance(node.value, ast.List) else [node.value]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and (
            node.func.value.id == given.id and node.func.attr in ("append", "extend")
        ):
            out += _words_of(node.args[0], tree) if isinstance(node.args[0], ast.List) else [node.args[0]]
    return out


#: What a path is made with, and holds no script's name of its own.
_MAKES_A_PATH = frozenset({"str", "Path", "os", "sys", "__file__", "join", "fspath", "resolve", "absolute"})


def _held_by(word: ast.expr, tree: ast.Module | None, *, depth: int = 0) -> list[ast.expr | None]:
    """The values written out in a file that a word made of its names may hold, a loop's
    `for name in ("a.py", "b.py")` among them, with None for one that isn't written out."""
    if tree is None or depth > 3:
        return [None]
    if any(isinstance(n, ast.Constant) for n in ast.walk(word)):
        whole = all(isinstance(n, (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.expr_context)) for n in ast.walk(word))
        return [word if whole else None]
    if any(isinstance(n, ast.Call) and wc._last_name(n.func) not in _MAKES_A_PATH for n in ast.walk(word)):
        return [None]
    out: list[ast.expr | None] = []
    for name in {n.id for n in _whole_parts(word) if isinstance(n, ast.Name)} - _MAKES_A_PATH:
        values: list[ast.expr | None] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                bound, value = [node.target], node.iter
            elif isinstance(node, ast.Assign):
                bound, value = node.targets, node.value
            else:
                bound, value = [node] if isinstance(node, ast.arg) and node.arg == name else [], None
            if any(isinstance(n, ast.arg) or isinstance(n, ast.Name) and n.id == name for b in bound for n in ast.walk(b)):
                values.append(value)
        stored = sum(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) for n in ast.walk(tree))
        grows = any(isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.value, ast.Name) and n.value.id == name for n in ast.walk(tree))
        if not values or None in values or stored != len(values) or grows:
            return [None]
        for value in values:
            # A folder the scripts are in, `HERE = Path(__file__).parent`.
            if value is not None and not _is_its_own_folder(value):
                out += _held_by(value, tree, depth=depth + 1)
    return out


def _is_its_own_folder(value: ast.expr) -> bool:
    """Whether a value is only the folder of the file it's in, or one above it."""
    names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
    return "__file__" in names and names <= _MAKES_A_PATH and not any(isinstance(n, ast.Constant) for n in ast.walk(value))


def _whole_parts(node: ast.AST) -> Iterator[ast.AST]:
    """A value's parts, less what is only read for its folder: `__file__` isn't named in `Path(__file__).parent / "b.py"`."""
    if isinstance(node, ast.Attribute) and node.attr == "parent" or isinstance(node, ast.Call) and wc._last_name(node.func) == "dirname":
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _whole_parts(child)


# ── Programs ──────────────────────────────────────────────────────────────

#: What a shell fills in as it runs: `$NAME`, `${NAME}`, `$(command)` and backticks.
_FILLED_IN = task_files.FILLED_IN
#: A part of a command's word the check can't read: a variable, a command's output, or a value the code picks.
_NOT_READ = re.compile(rf"{_FILLED_IN.pattern}|[{wc._NOT_LITERAL}{wc._RUN_TIME_PART}{HOLE}{wc._HOLE[0]}]")
_PYTHON = re.compile(r"python[\d.]*$|py$|pypy[\d.]*$")
_OTHER_CODE_FLAGS: dict[str, tuple[str, ...]] = {
    "node": ("-e", "--eval", "-p", "--print", "-pe"), "deno": ("eval",), "bun": ("-e", "--eval"), "ruby": ("-e",), "perl": ("-e",),
    "php": ("-r",), "osascript": ("-e",), "tsx": ("-e", "--eval", "-p"), "ts-node": ("-e", "--eval", "-p", "-pe"),
}
#: Programs that run a script they are given in their own way: `coverage run x.py`, `papermill x.ipynb out.ipynb`.
_RUNS_FILES = frozenset({
    "coverage", "ipython", "ipython3", "cProfile", "profile", "trace", "pdb", "ipdb", "IPython", "kernprof", "pyinstrument",
    "scalene", "viztracer", "memray", "papermill", "jupyter", "nodemon", "vite-node", "zx", "ts-node-esm", "ts-node-dev", "tsnd",
    "esno", "jiti", "babel-node",
})
#: Programs that run each command they are given as one word: `concurrently "node a.mjs" "npm:b"`.
_RUNS_COMMANDS = frozenset({"concurrently", "watchexec", "hyperfine", "start-server-and-test"})
#: Programs that take another's name as a text to look for or a thing to install.
_LOOKS_THROUGH_TEXT = frozenset({
    "rg", "ag", "ack", "sed", "awk", "fd", "which", "type", "man", "brew", "apt", "apt-get", "apk", "pip", "pip3", "ls", "diff", "code",
    "vim", "open", "chmod", "cp", "mv", "rm", "touch", "mkdir", "ruff", "black", "mypy", "pyright", "pylint", "flake8", "eslint",
    "prettier", "tsc", "pkill", "pgrep", "ps", "asdf", "pyenv", "nvm", "volta",
})
_SCRIPT_PROGRAMS = frozenset({*_OTHER_CODE_FLAGS, "source", "."})
_TASK_PROGRAMS = frozenset({*task_files.MAKE_PROGRAMS, "just"})
#: The scripts that fetch and start a project's own build tool, and the folders installed programs are in.
_BUILD_WRAPPERS = frozenset({"gradlew", "mvnw"})
_INSTALLED = re.compile(
    r"(^|/)(node_modules|\.?venv|site-packages)/|^/(usr/(local/)?|nix/.*/|opt/homebrew/|opt/local/|home/linuxbrew/.*/)?s?bin/"
    r"|^(~|\$\{?HOME\}?|/Users/[^/]+|/home/[^/]+|/root)/\.[\w.-]+/(.*/)?(bin|shims)/")
#: Programs whose databases are files here, or in a container on this computer.
_RUNS_SQL_HERE = frozenset({"docker", "docker-compose", "podman", "sqlite3", "duckdb"})
#: Where a project's build puts the programs it makes.
_BUILT_FOLDERS = frozenset({"dist", "build", "out", "target", ".next", ".output"})
_STARTS_CODE = frozenset({
    *wc._SHELLS, *_OTHER_CODE_FLAGS, *_TASK_PROGRAMS, *task_files.PACKAGE_PROGRAMS, *task_files.TASK_RUNNERS, "uv", "poetry",
}) - {"task"}
#: Programs that run several of a package's scripts: `run-s build push:*`.
_PACKAGE_SETS = frozenset({"run-s", "run-p", "npm-run-all", "npm-run-all2"})
_QUIET_PROGRAMS = frozenset({
    "env", "printenv", "echo", "printf", "export", "set", "test", "[", "cat", "grep", "true", "git", "head", "tail",
    "sort", "wc", "jq", "read",
})
#: A file a shell script reads into itself.
_SOURCED = re.compile(
    r"(^|[;&|\n][ \t]*)(?:source|\.)[ \t]+(?:['\"](?P<quoted>[^'\"\n]+\.(?:sh|bash))['\"]|(?P<bare>[\w./~$-]+\.(?:sh|bash)))(?=[ \t]*(?:$|[;&|\n]))", re.M)
#: Programs that only look at what they are given, or change this computer alone, so what they do with a credential stays here.
_ONLY_LOOKS = _LOOKS_THROUGH_TEXT - {"brew", "apt", "apt-get", "apk", "pip", "pip3", "eslint", "open", "code", "vim"} | _QUIET_PROGRAMS | frozenset({
    "awk", "gawk", "sed", "gsed", "egrep", "fgrep", "zgrep", "less", "more", "uniq", "cut", "tr", "column", "tee", "date", "sleep", "wait",
    "basename", "dirname", "realpath", "readlink", "seq", "stat", "file", "du", "df", "tree", "tar", "zip", "unzip", "gzip", "gunzip", "base64", "md5sum",
    "sha256sum", "shasum", "openssl", "find", "yq", "xmllint", "ln", "chown", "rmdir", "mktemp", "comm", "join", "paste", "nl", "od", "xxd", "tac",
    "false", "exit", "return", "break", "continue", "local", "declare", "unset", "shift", "whoami", "hostname", "uname", "id", "pwd", "lsof", "for",
    "done", "fi", "esac", "}", "case", "in", "cd", "pushd", "popd", "mkfifo", "hash", "shopt", "ulimit", "umask", "getopts",
})
#: Programs and shell words that end a program a script left running.
_ENDS_PROGRAMS = frozenset({"kill", "pkill", "killall"})
#: What git does that starts none of a project's hooks.
_GIT_LOOKS = frozenset({
    "status", "log", "diff", "show", "rev-parse", "branch", "describe", "ls-files", "blame", "remote", "fetch", "config", "add", "tag", "stash",
    "ls-remote", "shortlog", "grep", "cat-file", "rev-list", "merge-base", "archive", "apply", "worktree", "clone",
})
#: Python's own modules that do nothing with a credential.
_QUIET_MODULES = frozenset({
    "json.tool", "venv", "http.server", "this", "site", "sysconfig", "platform", "calendar", "base64", "gzip", "tarfile", "zipfile", "py_compile",
})
#: Programs that load a database, or change its tables, wherever its settings say it is.
_HOLDS_DATA = frozenset({
    "pg_restore", "mongorestore", "mongoimport", "mysqlimport", "createdb", "dropdb", "mysqladmin", "alembic", "prisma", "drizzle-kit", "knex",
    "sequelize", "sequelize-cli", "typeorm", "dbmate", "flyway", "dbt",
})
#: A host in a command's words that is no container's name: it has a dot, or the shell fills it in.
_FAR_HOST = re.compile(r"(?:://(?:[^\s/@]*@)?|(?:^|\s)(?:-h|--host|-H)[= ]?|@)(?!localhost\b|127\.0\.0\.1|0\.0\.0\.0)[^\s/:]*[.$]")
#: A word of a call that the code picks as it runs.
_PICKED = re.compile(rf"[{wc._NOT_LITERAL}{HOLE}]\\*?")
#: A script, or a word, whose text is only there as it runs.
_UNREAD_SCRIPT = re.compile(rf"(?:\$\w+|\$\{{[^}}\s]*\}}|\$[@*]|[{wc._NOT_LITERAL}{HOLE}]\*?|{wc._HOLE[0]}\d*{wc._HOLE_END})+")
_SHELL_WORDS = frozenset({"source", ".", "eval"})
_SHELL_ENDS = frozenset({"}", "done", "fi", "esac", "for", "case", "in"})
#: How many calls of a script's own functions are followed, where each 250 characters of a long one count as one more.
_FUNCTION_CALLS = 240
#: How many commands and scripts, each run by the one before, the check follows.
_SHELL_DEPTH = 12
_TOO_DEEP = "It runs a command inside others, further than the check follows."


@dataclass(frozen=True)
class _ProgramSend:
    """One command that sends: its line for the card, its parts, and, where
    the line doesn't say why it holds the cell, a sentence that does."""

    line: str
    parts: tuple[CommandPart, ...] = ()
    note: str = ""
    #: What the check couldn't read, in the script's own words, for the card to write where the note has `{}`.
    named: str = ""
    #: For one that opens a way to another computer, the ports of this one that lead there.
    ports: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Input:
    """What a command reads as its input: its text, or None when the check
    can't read it; the file it comes from; what else it comes from, with the
    command that prints it; and whether that is an installer or a shell's completions."""

    text: str | None
    file: str = ""
    what: str = "its input"
    printed_by: str = ""
    installs: bool = False


@dataclass(frozen=True)
class _BatchFile:
    """A script for one of Windows' shells: its text, and the same commands as `sh` reads them."""

    text: str
    as_sh: str


_GETS_CREDENTIAL = "It gets a saved connection's credential, and the check can't tell what it does with it."
_RUNS_SENDING_CODE = "It runs code that sends something outside this computer."
_RUNS_A_SENDING_SCRIPT = "It runs a script that sends something outside this computer."
_WHAT_IT_PRINTS = "what {} prints"
_CHANGES_DATABASE = "It changes the database the project's settings name."
#: Python's flags for a module and for code, alone or with others that take no value: `-m`, `-um`.
_RUNS_MODULE = re.compile(r"-[bBdEiIOqsSuvx]*m(.*)", re.S)
_RUNS_CODE = re.compile(r"-[bBdEiIOqsSuvx]*c")


def _skips_the_guard(words: Sequence[str], given: Sequence[str], env: Mapping[str, str]) -> bool:
    """Whether a command starts Python in a way that loads none of what refuses a send there, which Python finds
    by its `PYTHONPATH`: `python -I x.py`, `env -i python x.py`, `PYTHONPATH=libs python x.py`."""
    if "PYTHONPATH" not in env.get("PYTHONPATH", "PYTHONPATH"):
        return True  # It has a path of its own in place of the one it would get, not one beside it.
    before = given[:len(given) - len(words) + 1]
    if "env" in map(wc._program_name, before) and {"-i", "-", "--ignore-environment", "PYTHONPATH", "-uPYTHONPATH", "--unset=PYTHONPATH"} & set(before):
        return True
    flags = itertools.takewhile(lambda w: w.startswith("-"), words[1:])
    return _PYTHON.match(wc._program_name(words[0])) is not None and any(re.match(r"-[a-zA-Z]*[ISE]", f) for f in flags)


#: The programs that build a project, and a task whose name says so.
_BUILD_TOOLS = frozenset({
    "tsc", "vue-tsc", "esbuild", "tsup", "tsdown", "swc", "webpack", "rollup", "rolldown", "rspack", "parcel", "ncc", "babel", "unbuild", "microbundle",
    "pkgroll", "vite", "next", "nuxt",
})
_BUILD_TASK = re.compile(r"(?:[\w@/.-]*[:_-])?(?:build|compile|bundle)(?:[:_-][\w:.-]*)?")


def _builds(verb: str, args: Sequence[str]) -> bool:
    """Whether a command runs the project's build."""
    if verb in _BUILD_TOOLS:
        return "--noEmit" not in args
    runs_tasks = verb in _TASK_PROGRAMS | _PACKAGE_SETS | _RUNS_COMMANDS or verb in task_files.PACKAGE_PROGRAMS | task_files.WORKSPACE_PROGRAMS | task_files.TASK_RUNNERS
    return runs_tasks and any(_BUILD_TASK.fullmatch(a.removeprefix("npm:")) for a in args)


def _prints(verb: str, args: Sequence[str], *, stdin: str | None, held: Callable[[str], list[str | None]]) -> list[str | None]:
    """What a command prints, when its words or the files it reads say so."""
    ops = [a for a in args if a and not a.startswith("-")]
    if verb == "echo":
        said = " ".join(itertools.dropwhile(lambda a: re.fullmatch(r"-[neE]+", a) is not None, args))
        return [f"{_unescaped(said) if '-e' in args else said}\n"]
    if verb == "printf" and ops:
        shape, given = _unescaped(ops[0]), iter(ops[1:])
        return [None] if re.search(r"%[^s%]", shape) else [re.sub(r"%[s%]", lambda m: "%" if m.group() == "%%" else next(given, ""), shape)]
    if verb == "cat" and not ops:
        return [stdin]
    if verb == "cat":
        texts = [held(path) for path in ops]
        return [None if None in one else "".join(map(str, one)) for one in itertools.islice(itertools.product(*texts), _MOST_TEXTS)]
    if (edit := _edits_in_place(verb, ["-i", *args])) is not None and edit.files:
        return [None if t is None else edit.leaves(t) for path in edit.files for t in held(path)]
    return ["" if verb in ("", ":", "true") else None]


def _unescaped(text: str) -> str:
    """A text with the line ends and tabs that `printf` makes of `\\n` and `\\t`."""
    return re.sub(r"\\([nt\\])", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), "\\"), text)


#: One `s` command of sed's or Perl's: its pattern, what takes its place and its flags.
_SUBSTITUTES = re.compile(r"[;\s]*+s([^\w\s\\])((?:\\.|(?!\1)[^\\])*+)\1((?:\\.|(?!\1)[^\\])*+)\1([a-zA-Z\d]*)", re.S)


@dataclass(frozen=True)
class _Edit:
    """An edit that sed or Perl makes to some files, by its script."""

    script: str
    files: tuple[str, ...]
    #: Whether its patterns are written as Python's are, and not in sed's older way, where `\(` opens a group.
    extended: bool

    def leaves(self, text: str) -> str | None:
        """A text after the edit, or None when the script does more than put one text in another's place."""
        at = 0
        while self.script[at:].strip(" ;\n"):
            found = _SUBSTITUTES.match(self.script, at)
            if found is None or not set(found.group(4)) <= set("gIi"):
                return None
            at = found.end()
            mark, pattern, into, flags = found.groups()
            made = "".join(self._as_python(part, mark) for part in re.findall(r"\\.|[^\\]", pattern, re.S))
            filled = "".join(_put_in_place(part) for part in re.findall(r"\\.|[^\\]", into, re.S))
            lines = text.split("\n")
            if re.search(r"[*+?}]\)?[*+{]|\)[*+{]", made) or max(map(len, lines)) > _PART_CHARS:
                return None
            try:
                names = re.compile(made, re.I if re.search("[iI]", flags) else 0)
                text = "\n".join(names.sub(filled, line, count=0 if "g" in flags else 1) for line in lines)
            except (re.error, IndexError):
                return None
        return text

    def _as_python(self, part: str, mark: str) -> str:
        if part[1:] == mark:
            return re.escape(mark)
        if self.extended or part[-1] not in "(){}+?|":
            return part
        return part[1:] if len(part) > 1 else f"\\{part}"


def _put_in_place(part: str) -> str:
    """A part of what sed puts in a pattern's place, as Python writes it: `&` is the whole match and `\\1` a group."""
    if part == "&":
        return r"\g<0>"
    if len(part) > 1:
        return rf"\g<{part[1]}>" if part[1].isdigit() else {"n": "\n", "\\": r"\\"}.get(part[1], part[1])
    return part


def _edits_in_place(verb: str, args: Sequence[str]) -> _Edit | None:
    """The edit a `sed -i` or a `perl -pi -e` makes, or None for a command that changes no file so."""
    if verb not in ("sed", "gsed", "perl") or not any(re.match(r"-[a-zA-Z]*i|--in-place", a) for a in args):
        return None
    script, files, plain = list[str](), list[str](), False
    for i, word in enumerate(args):
        if i and re.fullmatch(r"-[a-zA-Z]*e|--expression", args[i - 1]) or word.startswith("--expression="):
            script.append(word.removeprefix("--expression="))
            plain = True
        elif word and not word.startswith("-"):
            files.append(word)
    if not plain:
        script, files = files[:1], files[1:]
    return _Edit(";".join(script), tuple(files), extended=verb == "perl" or any(re.fullmatch(r"-[a-zA-Z]*[Er][a-zA-Z]*|--regexp-extended", a) for a in args))


def downloaded_to(verb: str, args: Sequence[str]) -> list[str]:
    """The files a `curl` or a `wget` saves what it fetches in."""
    flags = ("-o", "--output") if verb == "curl" else ("-O", "--output-document")
    named = [args[i + 1] for i, a in enumerate(args[:-1]) if a == flags[1] or re.fullmatch(rf"-[a-zA-Z]*{flags[0][1]}", a)] + [a.partition("=")[2] for a in args if a.startswith(f"{flags[1]}=")]
    by_address = verb == "wget" and not named or verb == "curl" and bool({"-O", "--remote-name"} & set(args))
    named += [posixpath.basename(a.partition("?")[0]) for a in args if by_address and re.match(r"https?://", a)]
    return [n for n in named if n and n != "-" and not n.startswith("/dev/")]


#: What stands for a folder the check can't tell: no file of the project is in it.
_UNREAD_FOLDER = "$FOLDER"
_NOT_FOUND = "The check can't find the script it runs."
#: The notes on a script or a task that isn't there, which say nothing where another folder the command may run in has it.
_FINDS_NOTHING = frozenset({_NOT_FOUND, "The check can't find the task it runs."})
_FOLDER_UNREAD = "The check can't tell which folder it runs in."
#: How many turns of one loop are read, and of all the loops of a call, with how many commands they may come to.
_LOOP_TURNS, _ALL_TURNS, _LOOP_COMMANDS = 24, 100, 2_000
#: The commands that give a variable a value of their own.
_SETS_A_NAME = frozenset({"for", "select", "read", "mapfile", "readarray", "getopts", "unset", "let", "printf"})


def _names_set(words: Sequence[str]) -> Sequence[str]:
    """The words of a command that may name variables it sets, of which a loop sets only the first."""
    return () if _SETS_A_NAME.isdisjoint(words[:1]) else words[1:2] if words[0] in ("for", "select") else words[1:]


_HOME = re.compile(r"^\$(?:HOME\b|\{HOME\})")


def _unread(folder: str) -> bool:
    """Whether a folder is one the check can't tell, and not one the code makes for its own files."""
    return _PICKED_AS_IT_RUNS.search(folder) is not None


def _path_from(folder: str, path: str) -> str:
    """A path from the project's root, given one from the folder a command runs in. What is above a folder
    the check can't tell is as unknown."""
    at = posixpath.join(folder, posixpath.expanduser(_HOME.sub("~", path)))
    parts = at.split("/")
    unread = next((i for i, part in enumerate(parts) if _PICKED_AS_IT_RUNS.search(part)), len(parts))
    return posixpath.join(_UNREAD_FOLDER, parts[-1].replace("..", "")) if ".." in parts[unread:] else posixpath.normpath(at)


@dataclass(frozen=True)
class _Turn:
    """Where a turn of a loop starts, with the value it gives the loop's variable, None where the loop ends."""

    name: str
    value: str | None
    within: tuple[int, ...]


class _Shell:
    """Reads what a command or a shell script sends, through the scripts,
    task files, here-documents and other programs it runs. With no `files`,
    a script it runs isn't followed. Without `whole`, some words of its
    commands may be missing, as they are where another program makes them."""

    def __init__(self, files: _Files | None, *, folders: Sequence[str], whole: bool = True) -> None:
        self.files = files
        self.whole = whole
        self.folders = folders or (".",)
        # What the commands read so far leave in the files they change, where no `files` keeps it.
        self.changed: dict[str, list[str | None]] = {}
        # Whether a command has run the project's build, which makes the files a later one runs.
        self.built = False
        # Whether the task being read is one of the project's own checks, such as `npm test`.
        self.checks = False
        # Those it writes once and otherwise only hands to a request, `curl -d @body.json`.
        self.handed_over: dict[str, str] = {}
        # The names of the programs read so far, the saved connections' variables that
        # those which only read name, whether one of them may do anything with a credential, and
        # whether the code picks a program, its script or its code as it runs, which `holds_unread` judges.
        self.started: dict[str, None] = {}
        self.reads_with: set[str] = set()
        self.unsure = self.unread = False
        # The commands substituted into others and the here-documents of every script read so far.
        self.inner: list[str] = []
        self.held: list[str] = []
        # Whether `kubectl` acts on a Kubernetes cluster that a command made on this computer, and
        # whether it did after each call read so far, by the call's place in the cell.
        self.cluster_here = False
        self.clusters: dict[tuple[int, int], bool] = {}
        # Whether what a script leaves running ends with the step.
        self.ends_with_step = False
        # How many more calls of a script's functions are followed, the one that was too many, and how many commands
        # name their program by a variable the check can't fill in, which may be any function of the script.
        self.calls_left = _FUNCTION_CALLS
        self.too_many: _ProgramSend | None = None
        self.picked = 0
        # How many more turns, and commands, the loops may come to.
        self.turns_left, self.commands_left = _ALL_TURNS, _LOOP_COMMANDS
        #: The commands, by `id`, that a loop's words have read more than once.
        self.in_loop: set[int] = set()
        # What each command that runs a task was found to send, and None while that is being worked out.
        self.task_sends: dict[tuple[object, ...], list[_ProgramSend] | None] = {}
        # The folder the last script read was in at its end, and the functions it then had.
        self.ended_in = "."
        self.ended_with: Mapping[str, str] = {}

    def begin_call(self, at: tuple[int, int]) -> None:
        """Forgets what an earlier reading left behind, for a call at a place in the cell, which may be read more than once."""
        self.started, self.reads_with, self.unsure, self.unread = {}, set(), False, False
        self.calls_left, self.too_many, self.task_sends = _FUNCTION_CALLS, None, {}
        self.turns_left, self.commands_left, self.in_loop = _ALL_TURNS, _LOOP_COMMANDS, set[int]()
        self.cluster_here = self.clusters.get(max((place for place in self.clusters if place < at), default=at), False)

    def script(
        self, text: str, *, depth: int = 0, folder: str = ".", env: Mapping[str, str] = MappingProxyType({}),
        args: Sequence[str] | None = None, functions: Mapping[str, str] = MappingProxyType({}), given: _Input | None = None,
    ) -> list[_ProgramSend]:
        """What a script sends, with the settings its shell is handed (`env`),
        the words it is started with (`args`), the functions the script around
        it defines and the input it is `given`."""
        first = len(self.inner)
        apart = take_apart(self.with_sourced(text, folder=folder), inner=self.inner, held=self.held)
        own: dict[str, str] = {}
        commands = shell_commands(apart, functions=own)
        self._hand_over(shell_commands(apart) if own else commands, apart.text, env=env, folder=folder)
        functions = {**functions, **own}
        # What is substituted into its commands. A function's own is read where a command calls it.
        inner = {*range(first, len(self.inner)), *self._marks(apart.text)}.difference(*map(self._marks, own.values()))
        # A file it sources that isn't here may set any of them.
        kept = {} if _SOURCES_UNSEEN.search(apart.text) else dict(env)
        exported = set(kept)
        changes = _changing_names(apart.text, env) | _set_in_a_branch(apart.text)
        kept = {name: value for name, value in kept.items() if name not in changes}
        lists: dict[str, Sequence[str]] = {}
        if args is not None:
            lists["@"] = args
            kept |= {str(at): word for at, word in enumerate(args, 1)}
        last_given = functools.cache(lambda: _last_given(apart.text))
        out: list[_ProgramSend] = []

        def substituted(places: Iterable[int]) -> None:
            for at in places:
                inner.discard(at)
                if depth <= _SHELL_DEPTH:
                    out.extend(self.script(self.inner[at], depth=depth + 1, folder=folder, env=kept, args=lists.get("@"), functions=functions))

        # The ports of this computer an open tunnel leads elsewhere, what opened it, and whether a command read through it.
        ports: list[str] = []
        tunnels: list[_ProgramSend] = []
        through, only_reads = False, True
        # A database's server, once something the check can't read may have set it.
        unread: Mapping[str, str] = {}
        # The subshells around the command being read, each with what the shell around it goes on with.
        shells: list[tuple[int, str, dict[str, str], set[str], dict[str, Sequence[str]], Mapping[str, str]]] = []
        # The folder before the last `cd`, and those `popd` goes back to.
        before, left = folder, list[str]()
        picked, called = self.picked, set[str]()
        # What a loop's command didn't find on some of its turns, which says nothing where it found it on another.
        nowhere: dict[int, list[_ProgramSend]] = {}
        somewhere: set[int] = set()
        todo: list[ShellCommand | _Turn] = commands[::-1]
        while todo:
            one = todo.pop()
            while shells and shells[-1][0] not in one.within:
                _, folder, kept, exported, lists, unread = shells.pop()
            shells += [(number, folder, dict(kept), set(exported), dict(lists), unread) for number in one.within[len(shells):]]
            if isinstance(one, _Turn):
                kept = {name: value for name, value in kept.items() if name != one.name} | ({} if one.value is None else {one.name: one.value})
                continue
            unread = UNREAD_SERVERS if sets_servers(one.words) else unread
            if one.holds:
                self._unroll(one, todo, folder=folder, env=kept, lists=lists)
            for name, words in one.arrays.items():
                lists[name] = [*lists.get(name, ()), *words]
            words = started_by(one.words).words if one.words else []
            sets_up = _sets_up_a_shell(one.words, self.inner)
            texts = [*one.words, *(w for held in one.arrays.values() for w in held), one.stdin or ""]
            here = [int(n) for text in texts for n in SET_APART.findall(text)]
            if sets_up is None:
                substituted(here)
            inner.difference_update(here)
            if one.into:
                self._keep_output(one, folder=folder, env=kept)
            if writes_to_a_socket(one):
                out.append(_ProgramSend(line=_command_line(words), note="The shell sends what it prints to another computer."))
            if words and words[0] in wc._CD_WORDS:
                to = with_values(next((w for w in words[1:] if w not in ("--", "-P", "-L")), "~"), kept)
                left += [folder] if words[0] == "pushd" else []
                before, folder = folder, before if to == "-" else self._folder_at(folder, to, kept)
            elif words[:1] == ["popd"]:
                before, folder = folder, left.pop() if left else _UNREAD_FOLDER
            elif sets_up is not None:
                if _SETS_VARIABLES.search(sets_up):
                    kept, exported = {}, set()
            elif words[:1] == ["shift"] and "@" in lists:
                drops = int(words[1]) if len(words) > 1 and words[1].isdigit() else 1
                kept = {name: value for name, value in kept.items() if not name.isdigit()}
                lists["@"] = lists["@"][drops:]
                kept |= {str(at): word for at, word in enumerate(lists["@"], 1)}
            elif words[:2] == ["set", "--"]:
                lists["@"] = filled_words(words[2:], kept, lists=lists)
                kept |= {str(at): word for at, word in enumerate(lists["@"], 1)}
            elif one.words:
                set_here, stays = _settings(one.words, kept)
                if stays:
                    # One set before a single command holds for that command, wherever else it changes.
                    set_here = {name: self._located(value, folder, kept) for name, value in set_here.items() if name not in changes}
                    kept |= set_here
                    exported |= _exported(one.words)
                    continue
                handed = {**unread, **{name: value for name, value in kept.items() if name in exported}, **set_here}
                filled = filled_words(_named_program(one.words, kept | set_here, last_given), kept | set_here, lists=lists)
                # The shell looks for a function by the word it filled in, before any program of that name.
                bare = list(itertools.dropwhile(ASSIGNMENT.fullmatch, _without_keywords(filled)))
                own_name = next((name for name in ("".join(bare[:1]), "".join(started_by(filled).words[:1])) if name in functions), None)
                if own_name is not None:
                    called.add(own_name)
                    out += self._function(own_name, functions[own_name], bare[bare.index(own_name) + 1:], depth=depth, folder=folder,
                                          env=kept | set_here, functions=functions)
                    folder, functions = self.ended_in, {**functions, **self.ended_with}
                    continue
                if bare[:1] in (["source"], ["."]) and (sourced := self._sourced(bare, folder=folder)) is not None:
                    # Its functions are the script's own from here on.
                    out += self._function(bare[1], sourced, bare[2:] or lists.get("@"), depth=depth, folder=folder, env=kept | set_here, functions=functions)
                    folder, functions, kept, exported = self.ended_in, {**functions, **self.ended_with}, {}, set()
                    continue
                self.picked += _picks_a_function(bare)
                elsewhere = as_elsewhere(filled, ports) if ports else filled
                sent = self.words(
                    elsewhere, folder=folder, depth=depth, env=kept | set_here, handed=handed, raw=one.words, functions=functions,
                    given=self._input(one, folder=folder, env=kept | set_here) or given)
                if id(one) in self.in_loop and sent and all(s.note in _FINDS_NOTHING for s in sent):
                    nowhere.setdefault(id(one), []).extend(sent)
                    continue
                somewhere.add(id(one))
                if ports and words:
                    through = through or elsewhere != filled
                    verb = program_name(words[0])
                    only_reads = only_reads and not sent and (verb in KNOWN_PROGRAMS or verb in _ONLY_LOOKS or verb in _ENDS_PROGRAMS or verb == "trap")
                    self.ends_with_step = self.ends_with_step or verb in _ENDS_PROGRAMS or verb == "trap"
                opens = [s for s in sent if s.ports]
                tunnels += opens
                ports += [port for s in opens for port in s.ports]
                out += [s for s in sent if not s.ports]
                if _reads_settings(one.words):
                    kept, exported = {}, set()
        out += [s for at, sent in nowhere.items() if at not in somewhere for s in sent]
        if not (through and only_reads and self.ends_with_step):
            out += [replace(s, ports=()) for s in tunnels]
        if shells:
            _, folder, kept, exported, lists, unread = shells[0]
        for name, body in own.items() if self.picked > picked else ():
            if name not in called:
                out += self._function(name, body, None, depth=depth, folder=folder, env=kept, functions=functions)
        substituted(sorted(inner))
        self.ended_in, self.ended_with = folder, functions

        def whole(shown: str) -> str:
            return as_written(SET_APART.sub(lambda m: f"$({_shown(self.inner[int(m.group(1))])})", shown))

        return list(dict.fromkeys(replace(
            s, line=whole(s.line), parts=tuple(CommandPart(p.name, whole(p.text), p.shown) for p in s.parts),
        ) for s in out))

    def _unroll(
        self, loop: ShellCommand, todo: list[ShellCommand | _Turn], *, folder: str, env: Mapping[str, str], lists: Mapping[str, Sequence[str]],
    ) -> None:
        """Puts a `for` loop's commands in `todo`, whose last is the next one read, once for each word it goes
        through, where the check can tell those words and the commands use them."""
        words = _without_keywords(loop.words)
        name = "".join(words[1:2])
        body = [one for one in todo[-loop.holds:] if isinstance(one, ShellCommand)]
        texts = [text for one in body for text in (*one.words, *one.into, one.stdin or "", one.file, *itertools.chain(*one.arrays.values()))]
        if words[:1] != ["for"] or words[2:3] not in ([], ["in"]) or not re.fullmatch(r"[A-Za-z_]\w*", name) or not any(
            re.search(rf"\$\{{?{name}\b", text) for text in (*texts, *(self.inner[at] for text in texts for at in self._marks(text)))
        ) or any(re.match(rf"{name}\+?=", w) for one in body for w in one.words) or any(
            name in _names_set(_without_keywords(one.words)) for one in body
        ):
            return
        values: list[str] = []
        for word in filled_words(words[3:] if words[2:] else ["$@"], env, lists=lists):
            found = self._named_by(as_written(word), folder=folder) if re.search(r"[*?\[]", word) else [] if _FILLED_IN.search(word) or (
                _PICKED_AS_IT_RUNS.search(word) or "{" in word) else [word]
            if not found:
                return
            values += found
        if len(values) > min(_LOOP_TURNS, self.turns_left) or len(values) * len(body) > self.commands_left:
            return
        self.turns_left -= len(values)
        self.commands_left -= len(values) * len(body)
        self.in_loop |= {id(one) for one in body}
        del todo[-loop.holds:]
        todo.append(_Turn(name, None, loop.within))
        for value in reversed(values):
            todo += [*body, _Turn(name, value, loop.within)]

    def _named_by(self, pattern: str, *, folder: str) -> list[str]:
        """The files and folders of the project that a pattern names from a folder, as the shell writes them;
        none where the check can't tell them all."""
        at = _path_from(folder, pattern)
        if self.files is None or self.built or at.startswith(("/", "..", _UNREAD_FOLDER)) or "**" in at or "$" in at or len(re.findall(r"[*?\[]", at)) > 3:
            return []
        made = self.files.made()
        if any(_PICKED_AS_IT_RUNS.search(path) for path in made):
            return []
        for root in self.folders[:2]:
            found = {p.relative_to(root).as_posix(): p.is_dir() for p in itertools.islice(Path(root).glob(at), _LOOP_TURNS + 1) if not p.name.startswith(".")}
            found |= {p: False for p in made if fnmatch.fnmatchcase(p, at.casefold()) and p.count("/") == at.count("/") and p not in {f.casefold() for f in found}}
            named = [f"{posixpath.relpath(p, folder)}/" if pattern.endswith("/") else posixpath.relpath(p, folder)
                     for p, is_folder in sorted(found.items()) if is_folder or not pattern.endswith("/")]
            if named:
                return named
        return []

    def _located(self, text: str, folder: str, env: Mapping[str, str]) -> str:
        """A text with the folder a command runs in, or one found from it, written out where it asks for one:
        `$PWD/x`, `$(pwd)`, `$(git rev-parse --show-toplevel)`, `$(cd "$here/.." && pwd)`, `$(dirname "$here")`."""
        if "$" not in text or self.files is None:
            return text
        root = self.files.root_path
        here = posixpath.normpath(posixpath.join(root, folder))

        def asked(found: re.Match[str]) -> str:
            words = ["pwd"]
            with contextlib.suppress(ValueError):  # Its quotes don't pair.
                words = shlex.split(self.inner[int(found["at"])]) if found["at"] else words
            if words[:3] == ["git", "rev-parse", "--show-toplevel"]:
                return _top_of(root)
            if words[-1:] in (["-P"], ["-L"]):
                words = words[:-1]
            if words == ["pwd"]:
                return here
            if len(words) == 2 and words[0] in ("dirname", "realpath") or len(words) == 4 and words[0] == "cd" and words[2:] == ["&&", "pwd"]:
                named = with_values(self._located(words[1], folder, env), env)
                if not _FILLED_IN.search(named):
                    return posixpath.normpath(posixpath.join(here, posixpath.dirname(named) if words[0] == "dirname" else named))
            return found.group()

        return _ASKS_WHERE.sub(asked, text)

    def _folder_at(self, folder: str, to: str, env: Mapping[str, str]) -> str:
        """The folder that `cd` goes to from another."""
        at = _path_from(folder, as_written(self._located(to, folder, env)))
        return at if self.files is None else self.files.place(at)

    def _marks(self, text: str) -> set[int]:
        """The commands substituted into a text and its here-documents, by their place in `inner`."""
        return {int(n) for held in (text, *(self.held[int(at)] for at in HELD_APART.findall(text))) for n in SET_APART.findall(held)}

    def _hand_over(self, commands: Sequence[ShellCommand], text: str, *, env: Mapping[str, str], folder: str) -> None:
        """Remember the files a script writes out and otherwise only hands to a request."""
        made: dict[str, str] = {}
        for one in commands:
            verb = program_name(one.words[0]) if one.words else ""
            into = one.into if verb != "tee" else [w for w in one.words[1:] if not w.startswith("-")]
            if not into or verb not in ("cat", "tee", "echo", "printf", ""):
                continue
            printed = printed_by(replace(one, into=[], words=["cat"] if verb == "tee" else one.words), read_file=lambda name: None)
            for path in into if printed is not None else ():
                before = made.get(path, self._text_of(path, folder=folder) or "") if one.adds else ""
                made[path] = before + as_written(with_values(printed or "", env))
        if made:
            named = collections.Counter(re.findall(r"@?[^\s'\"@=|&;<>()]+", text))
            plain = collections.Counter[str]()
            for word, times in named.items():
                plain[posixpath.basename(word)] += 0 if word.startswith("@") else times
            self.handed_over |= {path: held for path, held in made.items() if plain[posixpath.basename(path)] == 1}

    def _input(self, one: ShellCommand, *, folder: str, env: Mapping[str, str]) -> _Input | None:
        """What a command of a script reads as its input; None when nothing gives it one."""
        if one.stdin is None and not one.file and one.fed_by is None:
            return None
        if one.stdin is not None:
            alone = SET_APART.fullmatch(one.stdin.strip())
            printed = _printed(self.inner[int(alone.group(1))]) if alone is not None else None
            return _Input(text=as_written(with_values(one.stdin, env)) if printed is None else printed)
        fed = one.fed_by
        read = [w for w in fed.words[1:] if not w.startswith("-")] if fed is not None and fed.words and program_name(fed.words[0]) == "cat" else []
        name = one.file or (read[0] if len(read) == 1 else "")
        text = input_text(one, read_file=functools.partial(self._text_of, folder=folder))
        if text is not None and not name:
            text = as_written(with_values(text, env))
        by = started_by(fed.words).words if fed is not None and fed.words else []
        verb = program_name(by[0]) if by else ""
        installs = verb in ("curl", "wget") or "completion" in by or "completions" in by
        return _Input(text=text, file=as_written(with_values(name, env)), what=_WHAT_IT_PRINTS if by else "its input", printed_by=_command_line(by), installs=installs)

    def _function(
        self, name: str, body: str, called: Sequence[str] | None, *, depth: int, folder: str, env: Mapping[str, str], functions: Mapping[str, str],
    ) -> list[_ProgramSend]:
        """What a call of one of the script's own functions sends, with the words it is `called` with where the check knows them."""
        self.calls_left -= 1 + len(body) // 250
        self.ended_in, self.ended_with = folder, {}
        if depth > _SHELL_DEPTH or self.calls_left < 0:
            self.too_many = self.too_many or _ProgramSend(
                line=_command_line([name, *(called or ())]), note="It calls its functions too often for the check to follow.")
            return [self.too_many]
        rest = {other: held for other, held in functions.items() if other != name}
        return self.script(body, depth=depth + 1, folder=folder, env={k: v for k, v in env.items() if not k.isdigit()},
                           args=called, functions=rest)

    def _sourced(self, words: Sequence[str], *, folder: str) -> str | None:
        """The text of a project's shell file that a command reads into its shell, where the check can read it."""
        name = "".join(words[1:2])
        held = self.files.texts(self.files.place(_path_from(folder, name))) if self.files is not None and name.endswith((".sh", ".bash")) else []
        return held[0] if len(held) == 1 else None

    def with_sourced(self, text: str, *, folder: str = ".") -> str:
        """A script with each project file it sources in its place."""
        if self.files is None:
            return text
        files = self.files

        def inline(found: re.Match[str]) -> str:
            name = found["quoted"] or found["bare"]
            if _SHELL_SET_UP_FILES.search(name):
                return found.group()
            held = files.texts(files.place(_path_from(folder, name)))
            return f"{found.group(1)}\n{held[0]}\n" if held else found.group()

        return _SOURCED.sub(inline, text)

    def words(
        self, given_words: Sequence[str], *, folder: str = ".", depth: int = 0, env: Mapping[str, str] = MappingProxyType({}),
        handed: Mapping[str, str] | None = None, given: _Input | None = None, raw: Sequence[str] | None = None,
        functions: Mapping[str, str] = MappingProxyType({}),
    ) -> list[_ProgramSend]:
        """What one command sends, given its words, the folder it runs in,
        what its shell sets (`env`) and which of that the command itself is
        handed: all of it, unless `handed` says. `given` is its input, and
        `raw` its words before the shell filled them in."""
        started = started_by(given_words)
        unread = UNREAD_SERVERS if sets_servers((), started.through) else {}
        words, handed = started.words, {**(env if handed is None else handed), **unread, **started.settings}
        if not words:
            return []
        if depth > _SHELL_DEPTH:
            return [] if program_name(words[0]) in _QUIET_PROGRAMS else [_ProgramSend(line=_command_line(words), note=_TOO_DEEP)]
        if {"xargs", "parallel"} & set(started.through):
            given = None  # The runner reads the input, for the command's words.
        self.started |= dict.fromkeys(name for word in (*started.through, words[0]) for name in _start_names(word))
        words = [self._located(word, folder, env) for word in self._program_found(words)]
        self._note_changes(words, stdin=given.text if given else None, folder=folder, env=env)
        verb, args = program_name(words[0]), words[1:]
        line = _command_line(_without_keywords(given_words))
        ask = functools.partial(_ProgramSend, line=line)
        script = functools.partial(self.script, depth=depth + 1, folder=folder, env=handed, functions=functions)
        again = functools.partial(self.words, folder=folder, depth=depth + 1, env=env, handed=handed, functions=functions)
        names = _credential_names(" ".join([*words, given.text or "" if given else ""])) | {
            name for value in started.settings.values() for name in _credential_names(value)}
        runner = "".join(started.through[-1:])
        if runner in task_files.RUNS_ANY_PROGRAM and self._tasks(runner, ["run", *words], folder=folder, env=handed):
            # `pdm run push` runs the project's own task where it has one with the name.
            return self._task_sends(runner, ["run", *words], line=line, folder=folder, depth=depth, env=handed)
        if ":::" in args:  # `parallel python ::: a.py b.py` runs the command once for each.
            made, given_each = as_written(" ".join(words[:words.index(":::")])), words[words.index(":::") + 1:]
            return [s for one in given_each for s in script(made.replace("{}", one) if "{}" in made else f"{made} {one}")]
        first_flags = list(itertools.takewhile(lambda a: a.startswith("-"), args))
        if verb == "openssl" and args[:1] == ["s_client"] and names:
            return self._unknown(names, {}, ask=ask)  # It sends its input to the server it connects to.
        if verb in _QUIET_PROGRAMS or verb in _ONLY_LOOKS and verb != "find" and verb != "git" or verb in ("node", "tsx") and "--test" in first_flags:
            self.reads_with |= names
            self.unsure = self.unsure or verb in ("node", "tsx") or verb == "git" and args[:1] and args[0] not in _GIT_LOOKS
            return self._sends_a_patch(verb, args, line=line)
        if verb in SHELLS and any(re.fullmatch(r"-[a-z]*n[a-z]*", a) for a in first_flags):
            return []  # `bash -n` reads a script and runs none of it.
        if (batch := self._windows_script(words[0], folder=folder)) is not None:
            return [ask(note=_RUNS_A_SENDING_SCRIPT, parts=(CommandPart(words[0], _shown(batch.text)),))
                    ] if script(batch.as_sh, args=args) else []
        if given is not None and _reads_its_code(verb, args):
            fed = self._fed(verb, args, given, ask=ask, script=script, folder=folder, handed=handed,
                            unguarded=_skips_the_guard(words, given_words, handed))
            if fed is not None:
                return fed
            args = [a for a in args if a not in ("-", "-s", "/dev/stdin", "/dev/fd/63")]
            words = [words[0], given.file, *args]
        runs_code = verb in SHELLS or verb == "python" or verb in _OTHER_CODE_FLAGS
        if any(_PICKED.fullmatch(w) for w in words[:2 if runs_code else 1]):
            self.unread = True
            return []
        if _picks_its_script(verb, words, started.through):
            return [ask(note="The check can't tell which script it runs.")]
        at = next((i + 1 for i, a in enumerate(args[:-1]) if _RUNS_CODE.fullmatch(a)), 0) if verb == "python" else 0
        unguarded = _skips_the_guard(words, given_words, handed)
        # Code with nothing to fill in is read with the cell's own, unless it runs in another folder or with nothing to guard it.
        if at:
            code = args[at]
            if _PICKED.fullmatch(code):
                self.unread = True
                return []
            if _UNREAD_SCRIPT.fullmatch(code):
                made = self._substituted_script(code, folder=folder)
                if made is None:
                    return [ask(note="The check can't read the code it runs.")]
                code = made
            if raw is not None and code not in raw or _FILLED_IN.search(as_written(code)) or args[at - 1] != "-c" or (
                folder not in ("", ".") or unguarded
            ) and self.files is not None:
                run = ScriptRun(None if not self.whole else tuple(args[at + 1:]), handed, folder, unguarded=unguarded)
                code, place = as_written(_as_python(code, env)), posixpath.join(folder, "its code.py")
                if (_read_script(place, code, run) if self.files is None else self.files.sends(place, code, run)).at_top:
                    return [ask(note=_RUNS_SENDING_CODE)]
        if (tool := project_settings.migration(verb, args)) is not None:
            return self._migrates(tool, args, line=line, folder=folder, env=handed)
        if sys.platform == "win32":  # Either slash parts the folders of a script's path there.
            words = [word.replace("\\", "/") if _SCRIPT_FILE.search(word) else word for word in words]
        path, after = self._script_run(verb, words, folder=folder, env=handed)
        if path is not None and verb in SHELLS and not _SCRIPT_FILE.search(path):
            text = self._text_of(path, folder=folder)
            if text is not None and not text.startswith("#!"):  # Nothing but the shell that runs it says it's a shell script.
                return [ask(note=_RUNS_A_SENDING_SCRIPT, parts=(CommandPart(path, _shown(text)),))
                        ] if script(text, args=words[after:]) else []
        if path is not None:
            fed_words = not self.whole or bool({"xargs", "parallel"} & set(started.through))
            as_module = any(_RUNS_MODULE.fullmatch(w) for w in words[1:after]) and verb == "python"
            run = ScriptRun(None if fed_words else tuple(words[after:]), handed, folder, as_module, unguarded)
            return self._script_file(as_written(path), folder=folder, line=line, run=run, credential=bool(names or self._set_for(given_words)))
        if sent_by := self._source_sends(verb, args, line=line, folder=folder, depth=depth, env=handed):
            return sent_by
        if verb == "flask" and self.files is not None and any(self.files.command_sends(*c) for c in self._flask_commands(args)):
            return [ask(note=_RUNS_A_SENDING_SCRIPT)]
        self.cluster_here = uses_local_cluster(verb, args, before=self.cluster_here)
        if self.cluster_here and verb in ("kubectl", "helm") and "KUBECONFIG" not in env and not any(
            re.match(r"--(kube-?)?(context|config)\b", a) for a in args
        ):
            return []
        if VARIABLE.fullmatch(words[0]) and verb not in _SHELL_WORDS:
            return [ask(note="It makes the command it runs as it runs.")]
        if verb in RUNS_TEXT:
            text = shell_script(verb, args)
            if text.text is None or _PICKED.fullmatch(text.text):
                self.unread = self.unread or text.text is not None
                return []
            if _UNREAD_SCRIPT.fullmatch(text.text) or started.through[-1:] == ("xargs",) and "{}" in text.text.split():
                made = self._substituted_script(text.text, folder=folder)
                return script(made) if made else [] if made == "" else [ask(note="The check can't read the script it runs.")]
            return script(as_written(text.text), args=text.args)
        if verb == "trap":
            return script(as_written(args[0]), env=env) if args else []
        if verb == "find":
            self.reads_with |= names
            return [s for command in wc._find_exec_commands(args) for s in again(command.words)]
        read_file = functools.partial(self._text_of, folder=folder)
        sent = command_sends(
            verb, args, stdin=given.text if given else None, sql_reads=_sql_reads, env=handed, read_file=read_file, written=self.handed_over,
            fed="" if given is None or given.text is not None else given.file or given.what.replace("{}", f'"{given.printed_by}"'))
        if sent is not None and verb == "dbt" and self._local_dbt_target(args, folder=folder):
            sent = None
        if sent is not None and verb in project_settings.READ_TOOLS and (project_settings.only_says(args) or not self._migrates(
            verb, args, line=line, folder=folder, env=handed)):
            seeds = self._prisma_seeds(folder) if verb == "prisma" else []
            return [s for command in seeds for s in script(command)]
        if sent is not None:
            held = " ".join(p.text for p in sent.parts)
            parts = [CommandPart(p.name, _shown(p.text), p.shown and not _NOT_READ.search(p.text)) for p in sent.parts]
            # The command's own line says as much of a word the code makes, `{...}`.
            parts += [CommandPart("an argument", _shown(a), shown=False) for a in args if "$" in a and _UNREAD_SCRIPT.fullmatch(a) and a not in held]
            return [ask(parts=tuple(parts), ports=sent.ports)]
        if verb in _TASK_PROGRAMS and any(a in ("-n", "--dry-run", "--just-print", "--recon") for a in args):
            return []
        if (contained := container_command(verb, args)) is not None:
            return self._in_container(contained, names, again=again, ask=ask)
        if verb in _PACKAGE_SETS:
            return [s for name in args if not name.startswith("-") for s in again(["npm", "run", *_split_words(name.removeprefix("npm:"))])]
        if verb in _RUNS_COMMANDS:
            return [s for arg in args for s in (
                again(["npm", "run", *_split_words(arg.removeprefix("npm:"))]) if verb != "hyperfine" and re.fullmatch(r"npm:.+|[\w:*-]+", arg)
                else script(as_written(arg)) if " " in arg else [])]
        code_flags = _OTHER_CODE_FLAGS.get(verb, ())
        if verb in task_files.PACKAGE_PROGRAMS | task_files.WORKSPACE_PROGRAMS | _TASK_PROGRAMS and not set(args) & set(code_flags):
            sent_by = self._task_sends(verb, args, line=line, folder=folder, depth=depth, env=handed)
            if sent_by or verb not in task_files.PACKAGE_PROGRAMS or self._tasks(verb, args, folder=folder, env=handed):
                return sent_by or self._unknown(names, handed, ask=ask)
            # `pnpm tsx x.ts` runs an installed program where no script has the name.
            named, rest = task_files.in_folder(verb, args)
            rest = list(itertools.dropwhile(lambda a: a.startswith("-") or a == "run", rest))
            return again(rest, folder=posixpath.join(folder, named)) if rest and rest != words else self._unknown(names, handed, ask=ask)
        if code_flags:
            code = as_written(next((args[i + 1] for i, a in enumerate(args[:-1]) if a in code_flags), ""))
            if _other_code_sends(js_as_run(code, ScriptRun(env=handed)), files=self.files, credential=bool(names)):
                return [ask(note=_RUNS_SENDING_CODE)]
            if code and verb == "node":
                self.reads_with |= names | _credential_names(code)
                return []
        if verb in _RUNS_SQL_HERE or verb not in KNOWN_PROGRAMS and verb not in _LOOKS_THROUGH_TEXT:
            sent_by = self._task_sends(verb, args, line=line, folder=folder, depth=depth, env=handed) or [
                replace(s, line=line) if s.line == _command_line(rest) else s for rest in [_after_a_runner(args)] if rest for s in again(rest)]
            if sent_by:
                return sent_by
        if verb in KNOWN_PROGRAMS or verb in _LOOKS_THROUGH_TEXT or says_it_reads(args) or at and verb == "python" or (
            verb == "python" and "".join(args[1:2] if args[:1] == ["-m"] else []) in _QUIET_MODULES
        ):
            self.reads_with |= names | {name for value in handed.values() for name in _credential_names(value)}
            return []
        return self._unknown(names, handed, ask=ask)

    def _unknown(self, names: set[str], handed: Mapping[str, str], *, ask: Callable[..., _ProgramSend]) -> list[_ProgramSend]:
        """A program the check can't judge: one a command hands a saved
        credential asks, and any other is handed none by the pad."""
        self.unsure = True
        named = names or any(_credential_names(value) for value in handed.values())
        return [ask(note=_GETS_CREDENTIAL)] if named else []

    def _in_container(
        self, words: Sequence[str], names: set[str], *, again: Callable[..., list[_ProgramSend]], ask: Callable[..., _ProgramSend],
    ) -> list[_ProgramSend]:
        """What a command that runs in a container on this computer sends. A
        database there is a local one, unless the command names another."""
        verb = program_name(words[0]) if words else ""
        far = _FAR_HOST.search(" ".join(words)) is not None
        if verb in SQL_PROGRAMS | _HOLDS_DATA and not far:
            self.reads_with |= names
            return []
        before, self.unsure = self.unsure, not words
        sent = again(words, env={}, handed={}) if words else []
        if not far and verb in ("curl", "wget", "http", "https", "xh"):
            sent = []  # A host with no dot in its name is another container.
        if not sent and self.unsure:
            sent = self._unknown(names, {}, ask=ask)
        elif not sent:
            self.reads_with |= names
        self.unsure = self.unsure or before
        return sent

    def _sends_a_patch(self, verb: str, args: Sequence[str], *, line: str) -> list[_ProgramSend]:
        """What git mails out; a push is the person's own setup to allow or refuse."""
        sent = command_sends(verb, args, stdin=None, sql_reads=_sql_reads) if verb == "git" else None
        return [] if sent is None else [_ProgramSend(line=line)]

    def _fed(
        self, verb: str, args: Sequence[str], given: _Input, *, ask: Callable[..., _ProgramSend], script: Callable[..., list[_ProgramSend]],
        folder: str, handed: Mapping[str, str], unguarded: bool,
    ) -> list[_ProgramSend] | None:
        """What a shell or an interpreter sends that reads its code from its
        input, or None when a file of the project holds that code."""
        if given.file and self._text_of(given.file, folder=folder) is not None and "manage.py" not in "".join(args[:1]):
            return None
        rest = [a for a in args if a not in ("-", "-s", "--", "/dev/stdin", "/dev/fd/63", "shell", "shell_plus") and not a.endswith("manage.py")]
        if given.text is None:
            self.unsure = True
            return [] if given.installs else [ask(
                note=f"It runs {'{}' if given.file else given.what}, which the check can't read.", named=given.file or given.printed_by)]
        if verb in RUNS_TEXT or verb in _SHELL_WORDS:
            text = from_cmd(given.text) if verb == "cmd" else given.text
            if _UNREAD_SCRIPT.fullmatch(text.strip()):
                return [ask(note="The check can't read the script it runs.")]
            return script(text, args=[a for a in rest if not a.startswith("-")])
        self.reads_with |= _credential_names(given.text)
        if verb == "python":
            run = ScriptRun(tuple(rest) if self.whole else None, handed, folder, unguarded=unguarded)
            read = _read_script if self.files is None else self.files.sends
            sends = read(posixpath.normpath(posixpath.join(folder, "its input.py")), _as_python(given.text, handed), run).at_top
        else:
            sends = _other_code_sends(js_as_run(given.text, ScriptRun(env=handed)), files=self.files, credential=bool(_credential_names(given.text)))
        return [ask(parts=(CommandPart("its code", _shown(given.text)),), note=_RUNS_SENDING_CODE)] if sends else []

    def _windows_script(self, program: str, *, folder: str) -> _BatchFile | None:
        """The project's own `.bat`, `.cmd` or `.ps1` file a command starts, None for any other program."""
        name = program.replace("\\", "/")
        if not re.search(r"\.(bat|cmd|ps1)$", name, re.I) or (text := self._text_of(name, folder=folder)) is None:
            return None
        return _BatchFile(text, from_powershell(text) if name.lower().endswith(".ps1") else from_cmd(text))

    def _program_found(self, words: list[str]) -> list[str]:
        """A command whose program another command names, `$(which python) x.py`, with that program in its place."""
        made = SET_APART.fullmatch(words[0])
        if made is None:
            return words
        command = self.inner[int(made.group(1))]
        found = re.fullmatch(r"\s*(?:which|command -v|type -[pP]|whereis)\s+([\w./-]+)\s*", command)
        printed = found.group(1) if found is not None else _printed(command)
        return [*printed.split(), *words[1:]] if printed and printed.strip() else words

    def _substituted_script(self, text: str, *, folder: str) -> str | None:
        """The script `bash -c "$(...)"` runs, "" for an installer it fetches, or None when the check can't read it."""
        made = SET_APART.fullmatch(text.strip())
        if made is None:
            return None
        command = self.inner[int(made.group(1))]
        first = started_by(command.split()).words[:1]
        if first and program_name(first[0]) in ("curl", "wget"):
            return ""
        named = re.fullmatch(r"\s*(?:cat\s+|<\s*)([\w./-]+)\s*", command)
        return self._text_of(named.group(1), folder=folder) if named is not None else _printed(command)

    def _script_run(
        self, verb: str, words: Sequence[str], *, folder: str, env: Mapping[str, str],
    ) -> tuple[str | None, int]:
        """The script file a command runs, and where its own words start: `python x.py`,
        `python -m pkg.tool`, `sh x.sh`, `./x.sh`, `./x` or `node x.js`."""
        self.built = self.built or _builds(verb, words[1:])
        if "/" in words[0] and (_SCRIPT_FILE.search(words[0]) or self._is_a_script(words[0], folder=folder)):
            return words[0], 1
        if verb in _RUNS_FILES:
            if verb == "jupyter" and "--execute" not in words:
                return None, 0
            module = words.index("-m") if "-m" in words[:-1] else 0
            at = module + 1 if module else next((i for i, w in enumerate(words) if i and _SCRIPT_FILE.search(w)), 0)
            return (self._module_file(words[at], folder=folder, env=env) if module else words[at] if at else None), at + 1
        python, shell = _PYTHON.match(verb) is not None, verb in wc._SHELLS
        if not python and not shell and verb not in _SCRIPT_PROGRAMS:
            return None, 0
        code = ("-c",) if python else _OTHER_CODE_FLAGS.get(verb, ())
        takes = _INTERPRETER_VALUES.get("python" if python else "sh" if shell else verb, _NODE_VALUES)
        at = 1
        while at < len(words):
            word = words[at]
            if python and (module_named := _RUNS_MODULE.fullmatch(word)) is not None:
                # A module of the project's own; an installed one has no file here, and is run without credentials.
                name = module_named.group(1) or "".join(words[at + 1:at + 2])
                return self._module_file(name, folder=folder, env=env), at + (1 if module_named.group(1) else 2)
            if word in code or shell and re.fullmatch(r"-[a-zA-Z]*c", word) or word in _ONLY_CHECKS.get(verb, ()):
                return None, 0
            if word.startswith("-"):
                # `bash -euo pipefail x.sh`: a group of a shell's flags that ends in `o` takes the next word too.
                at += 2 if word in takes or shell and re.fullmatch(r"-[a-zA-Z]*[oO]", word) else 1
            elif verb in ("deno", "bun", "tsx") and word in ("run", "watch"):
                at += 1
            else:
                if python and self._text_of(posixpath.join(word, "__main__.py"), folder=folder) is not None:
                    return posixpath.join(word, "__main__.py"), at + 1
                is_file = _SCRIPT_FILE.search(word) or shell or self._text_of(word, folder=folder) is not None
                return word if is_file and "\n" not in word else None, at + 1
        return None, 0

    def _module_file(self, module: str, *, folder: str, env: Mapping[str, str]) -> str | None:
        """The project file `python -m` runs, from the folder it runs in or one its settings name."""
        path = module.replace(".", "/")
        folders = ["", *_module_folders(env), "src"]
        places = [posixpath.normpath(posixpath.join(base, f"{path}{end}")) for base in folders for end in (".py", "/__main__.py")]
        files = self.files
        # One too long to read is there all the same.
        return next((p for p in places if path and files is not None and (files.texts(at := _path_from(folder, p)) or at in files.large)), None)

    def _prisma_seeds(self, folder: str) -> list[str]:
        """The command that fills the project's Prisma database, as its settings name it."""
        package = self._text_of("package.json", folder=folder) or ""
        held = [*re.findall(r"\"prisma\"\s*:\s*\{[^{}]*\}", package), self._text_of("prisma.config.ts", folder=folder) or ""]
        return [m for text in held for m in re.findall(r"\bseed['\"]?\s*:\s*['\"]([^'\"\n]+)", text)]

    def _flask_commands(self, args: Sequence[str]) -> Iterator[tuple[str, str, str]]:
        """The functions behind the project's own flask commands, `@app.cli.command("sync")`, each with its file and text."""
        names = {a.replace("-", "_") for a in args}
        for path in self.files.matching("**/*.py") if self.files is not None else ():
            for text in self.files.texts(path):
                tree = module(text) if re.search(r"\bcli\.command\(|\bAppGroup\(", text) else None
                for node in ast.walk(tree) if tree is not None else ():
                    for by in node.decorator_list if isinstance(node, ast.FunctionDef) else ():
                        if isinstance(by, ast.Call) and wc._last_name(by.func) == "command":
                            called = next((a.value for a in by.args if isinstance(a, ast.Constant)), node.name)  # type: ignore[union-attr]
                            if str(called).replace("-", "_") in names:
                                yield path, text, node.name  # type: ignore[union-attr]

    def _is_a_script(self, name: str, *, folder: str) -> bool:
        """Whether a program is a script of the project's own, by its first line."""
        if posixpath.basename(name) in _BUILD_WRAPPERS or _INSTALLED.search(name) or self.files is None:
            return False
        return (self._text_of(name, folder=folder) or "").startswith("#!")

    @staticmethod
    def _set_for(given: Sequence[str]) -> set[str]:
        """The saved connections' variables the settings before a command hand it: `TOKEN=$DS_X tool`."""
        settings, _ = _settings(given, {})
        return {name for value in settings.values() for name in _credential_names(value)}

    def _text_of(self, name: str, *, folder: str) -> str | None:
        """The text of a file a command names, from the script that writes it or from the project."""
        at = _path_from(folder, name)
        held = self.files.left_in(at) if self.files is not None else self.changed.get(at)
        if held is not None:
            return None if None in held else "\n".join(map(str, held))
        for root in self.folders:
            path = Path(root, at)
            with contextlib.suppress(OSError, UnicodeDecodeError):
                if path.is_file() and path.stat().st_size < _FILE_LIMIT:
                    return path.read_text(encoding="utf-8")
        return None

    def _local_dbt_target(self, args: Sequence[str], *, folder: str) -> bool:
        """Whether the target a dbt command names is a database on this computer, by the project's own profiles."""
        given = dict(zip(args, args[1:], strict=False))
        text = self._text_of(posixpath.join(given.get("--profiles-dir", "."), "profiles.yml"), folder=folder)
        if text is None:
            return False
        target = given.get("--target") or given.get("-t")
        if target is None:
            named = re.search(r"^\s*target:\s*['\"]?([\w-]+)", text, re.M)
            target = named.group(1) if named else None
        named_so = rf"^([ \t]+){re.escape(target)}:[^\n]*\n((?:\1[ \t]+[^\n]*\n?|[ \t]*\n)+)" if target else r"(?!)()()"
        blocks = [m.group(2) for m in re.finditer(named_so, text, re.M)]
        return bool(blocks) and all(_LOCAL_DBT.search(block) and "md:" not in block for block in blocks)

    def _migrates(self, tool: str, args: Sequence[str], *, line: str, folder: str, env: Mapping[str, str]) -> list[_ProgramSend]:
        """What a command that changes the project's database sends: nothing when the project's settings name one on this computer."""
        if self.files is None:
            return [_ProgramSend(line=line, note=_CHANGES_DATABASE)]
        files = self.files.settings(env)
        within = replace(files, known={}, text=lambda path: files.text(_path_from(folder, path)) or (None if _unread(folder) else files.text(path)))
        return [] if project_settings.database_is_here(tool, args, within) else [_ProgramSend(line=line, note=_CHANGES_DATABASE)]

    def _script_file(
        self, script: str, *, folder: str, line: str, run: ScriptRun, credential: bool = False,
    ) -> list[_ProgramSend]:
        """What a script a command runs sends, found from the folder the command runs in or from the project's own."""
        if self.files is None:
            return []
        path = self.files.place(_path_from(folder, script))
        if posixpath.basename(path) == "manage.py" and run.args and run.args[0] == "shell":
            code = next((b for a, b in itertools.pairwise(run.args) if a in ("-c", "--command")), "")
            sends = self.files.sends(posixpath.join(folder, "its code.py"), code, replace(run, args=None)).at_top
            return [_ProgramSend(line=line, note=_RUNS_SENDING_CODE)] if sends else []
        if posixpath.basename(path) == "manage.py" and run.args and project_settings.migration("manage.py", run.args) is not None:
            return self._migrates("django", run.args, line=line, folder=posixpath.dirname(path) or ".", env=run.env)
        if posixpath.basename(path) == "manage.py" and run.args:
            for end in (f"{'*/' * deep}management/commands/{run.args[0]}.py" for deep in range(1, 4)):
                for command in self.files.matching(end) if re.fullmatch(r"\w+", run.args[0]) else ():
                    if any(self.files.command_sends(command, text, "handle") for text in self.files.texts(command)):
                        return [_ProgramSend(line=line, note=_RUNS_A_SENDING_SCRIPT)]
        found = self.files.read(path, run, credential=credential)
        built_here = self.built and any(part in _BUILT_FOLDERS for part in path.split("/")[:-1])
        if not found or built_here or any(f.unread for f in found):
            # What a build makes sends what its source does.
            made_from = [f for p in self.files.sources_of(path) for f in self.files.read(p, run, credential=credential)]
            found = [*(f for f in found if not made_from or not f.unread), *made_from]
        for file in found:
            if not file.at_top:
                self.reads_with |= self.files.credentials_in(file)
        if not found and (self.checks or built_here) and not _credential_names(line) and not credential:
            return []
        if not found:
            return [_ProgramSend(line=line, note=_FOLDER_UNREAD if _unread(folder) else _NOT_FOUND, named=script if _unread(folder) else path)]
        return [self._script_send(line, next((f for f in found if f.unread), file)) for file in found if file.at_top]

    @staticmethod
    def _script_send(line: str, file: _FileSends) -> _ProgramSend:
        """A script that sends or that the check can't read, with the project file it loads that makes it so."""
        other = file.stopped_at if file.stopped_at is not None and file.stopped_at.path != file.path else None
        note, named = _RUNS_A_SENDING_SCRIPT, ""
        if file.unread and other is not None and other.path:
            note, named = "It runs a script that loads {}, which the check can't read.", other.path
        elif file.unread:
            note = "The check can't read the script it runs." if other is None else "It runs a script that loads more files than the check reads."
            named = file.path
        shown = [(file.path, file.text), *([(other.path, other.text)] if other is not None and other.text else [])]
        return _ProgramSend(line=line, note=note, named=named, parts=tuple(CommandPart(path, _shown(text)) for path, text in shown if text))

    def _source_sends(
        self, verb: str, args: Sequence[str], *, line: str, folder: str, depth: int, env: Mapping[str, str],
    ) -> list[_ProgramSend]:
        """What a program that a command compiles and runs says it sends, by the words of its source: `go run ./cmd/push`."""
        asked = other_code.source_run(verb, args)
        if asked is None or self.files is None:
            return []
        texts = self.files.source_texts([posixpath.join(folder, place) for place in asked.places], asked.ends)
        shell = _Shell(self.files, folders=self.folders, whole=False)
        if other_code.source_sends(texts, verb) or any(
            shell.script(command, depth=depth + 1, folder=folder, env=env) for text in texts for command in other_code.source_commands(text)
        ):
            return [_ProgramSend(line=line, note="It runs a program whose source says that it sends something outside this computer.")]
        return []

    def _held(self, path: str, *, folder: str) -> list[str | None]:
        """What a file may hold by now, with None for a text the check can't tell."""
        at = _path_from(folder, path)
        if self.files is None:
            return self.changed.get(at, [None])
        return [*self.files.texts(at), *([None] if at in self.files.large else [])] or [None]

    def _leave(self, path: str, texts: Sequence[str | None], *, folder: str, adds: bool = False) -> None:
        """Keep what a command leaves in a file, so a script it changes is read as it then is."""
        at = posixpath.join(folder, path)
        if adds:
            held = self._held(path, folder=folder)
            before = ["" if t is None else t for t in held] if held != [None] or not self._is_there(at) else [None]
            texts = [None if a is None or b is None else a + b for a in before for b in texts]
        if self.files is not None:
            self.files.change(at, texts[:_MOST_TEXTS])
        else:
            self.changed[posixpath.normpath(at)] = list(texts)

    def _keep_output(self, one: ShellCommand, *, folder: str, env: Mapping[str, str]) -> None:
        """Keep what a command prints into the files its output goes to."""
        words = started_by(filled_words(one.words, env)).words if one.words else []
        verb, args = (program_name(words[0]), [as_written(w) for w in words[1:]]) if words else ("", [])
        said = printed_by(replace(one, into=[]), read_file=lambda name: None)
        if said is not None and verb == "echo" and "-e" in args:
            said = _unescaped(said)
        for path in (as_written(with_values(into, env)) for into in one.into):
            if path.startswith("/dev/"):
                continue
            if said is None:
                given = self._input(one, folder=folder, env=env)
                texts = _prints(verb, args, stdin=given.text if given else None, held=functools.partial(self._held, folder=folder))
            else:
                text = as_written(_as_python(said, env) if path.endswith(".py") else with_values(said, env))
                texts = [text if verb == "printf" or not text or text.endswith("\n") else f"{text}\n"]
            self._leave(path, texts, folder=folder, adds=one.adds)

    def _note_changes(self, words: Sequence[str], *, stdin: str | None, folder: str, env: Mapping[str, str]) -> None:
        """Keep what a command leaves in the files its own words name."""
        verb, args = program_name(words[0]), [as_written(with_values(w, env)) for w in words[1:]]
        ops = [a for a in args if a and not a.startswith("-")]
        held, leave = functools.partial(self._held, folder=folder), functools.partial(self._leave, folder=folder)
        if verb == "tee":
            for path in ops:
                text = _as_python(stdin, env) if stdin is not None and path.endswith(".py") else stdin
                leave(path, [text], adds="-a" in args or "--append" in args)
        elif verb in ("cp", "mv", "install", "ln") and len(ops) > 1:
            *sources, into = ops
            is_folder = into.endswith("/") or into in (".", "..") or len(sources) > 1 or self._is_there(posixpath.join(folder, into), folder=True)
            for source in sources:
                inside = posixpath.join(into, posixpath.basename(source.rstrip("/")))
                if not self._is_there(posixpath.join(folder, source), folder=True):
                    leave(inside if is_folder else into, held(source))
                    continue
                base = posixpath.normpath(posixpath.join(folder, source))
                for path in self.files.matching(f"{base}/**") if self.files is not None else ():
                    # A folder copied to one that isn't there yet takes its name.
                    for at in (inside, into) if _SCRIPT_FILE.search(path) else ():
                        leave(posixpath.join(at, posixpath.relpath(path, base)), held(posixpath.relpath(path, folder or ".")))
        elif (edit := _edits_in_place(verb, args)) is not None:
            for path in edit.files:
                leave(path, [None if t is None else edit.leaves(t) for t in held(path)])
        elif verb in ("curl", "wget"):
            for path in downloaded_to(verb, args):
                leave(path, [None])

    def _is_there(self, path: str, *, folder: bool = False) -> bool:
        """Whether a file, or a folder, is on disk."""
        return any((Path(root, path).is_dir if folder else Path(root, path).is_file)() for root in self.folders)

    def _tasks(self, verb: str, args: Sequence[str], *, folder: str, env: Mapping[str, str]) -> list[task_files.Task]:
        """What a command that runs a task by its name runs, from the files in the folder it runs in."""
        unread: list[task_files.Task] = []
        for root in self.folders:
            place = Path(root, folder)
            found = task_files.tasks(verb, args, place=place, root=Path(root), env=env, left_in=self._left_in)
            if any(t.commands or t.functions or t.code for t in found):
                return found
            unread = unread or found
        return unread

    def _left_in(self, path: Path) -> list[str | None] | None:
        return self.files.left_in(str(path)) if self.files is not None else self.changed.get(posixpath.normpath(str(path)))

    def _task_sends(
        self, verb: str, args: Sequence[str], *, line: str, folder: str, depth: int, env: Mapping[str, str],
    ) -> list[_ProgramSend]:
        """What a make target, a package script or another task sends. One that runs itself is read once."""
        asked = (verb, *args, folder, *sorted(env.items()), (_reading.get() or _Reading()).seen.changes)
        if asked in self.task_sends:
            return self.task_sends[asked] or []
        self.task_sends[asked] = None
        out: list[_ProgramSend] = []
        checked, self.checks = self.checks, self.checks or task_files.is_own_check(verb, args)
        for task in self._tasks(verb, args, folder=folder, env=env):
            within = posixpath.join(folder, task.folder)
            out += self.script(task.commands, depth=depth + 1, folder=within, env=env)
            for module, name in task.functions if self.files is not None else ():
                places = [posixpath.normpath(posixpath.join(within, base, f"{module}{end}"))
                          for base in ("", "src") for end in (".py", "/__init__.py")]
                held = next(((p, t) for p in places for t in self.files.texts(p)), None)  # type: ignore[union-attr]
                if held is not None and self.files.command_sends(*held, name):  # type: ignore[union-attr]
                    out.append(_ProgramSend(line=f"{module}.{name}()", note=_RUNS_SENDING_CODE))
            for path, text in task.code:
                if _other_code_sends(text, files=self.files, path=posixpath.normpath(posixpath.join(within, path))):
                    out.append(_ProgramSend(line=line, parts=(CommandPart(path, _shown(text)[:_PART_CHARS]),), note=_RUNS_SENDING_CODE))
            if task.unread:
                out.append(_ProgramSend(line=line, note=_FOLDER_UNREAD if _unread(folder) and task.unread in _FINDS_NOTHING else task.unread))
        self.checks = checked
        self.task_sends[asked] = [
            s if s.line == line else replace(s, line=f"{line}\n{s.line}", note=s.note or "The first line runs the second.", ports=())
            for s in dict.fromkeys(out)]
        return self.task_sends[asked] or []


def _split_words(text: str) -> list[str]:
    """A package script's name with the words it is given: `push -- --prod`."""
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _printed(command: str) -> str | None:
    """What a substituted command prints, where its own words say so."""
    held = shell_commands(take_apart(command))
    return input_text(ShellCommand(fed_by=held[0]), read_file=lambda name: None) if len(held) == 1 else None


def _start_names(word: str) -> Iterator[str]:
    """A program's name as it is started, and as the check calls it."""
    name = re.split(r"[/\\]", word)[-1]
    if name and not _NOT_READ.search(name) and name not in _SHELL_ENDS:
        yield name
        if program_name(word) != name:
            yield program_name(word)


def _without_keywords(words: Sequence[str]) -> list[str]:
    """A command's words past the shell's own: `then`, `do` and the brace a group opens with."""
    return list(itertools.dropwhile(lambda w: w in ("if", "then", "else", "elif", "do", "while", "until", "!", "{"), words))


def _reads_its_code(verb: str, args: Sequence[str]) -> bool:
    """Whether a shell or an interpreter reads its code from its input: no script, code or module is named."""
    if verb == "python" and len(args) > 1 and args[0].endswith("manage.py") and args[1] in ("shell", "shell_plus"):
        return "-c" not in args and "--command" not in args
    if verb in RUNS_TEXT - {"eval", "iex", "invoke-expression"} or verb in _SHELL_WORDS and args[:1] == ["/dev/fd/63"]:
        read = shell_script("sh" if verb in _SHELL_WORDS else verb, args)
        return read.text is None and read.file in ("", "/dev/fd/63")
    if verb != "python" and verb not in _OTHER_CODE_FLAGS:
        return False
    takes = _INTERPRETER_VALUES.get(verb, _NODE_VALUES)
    at = 0
    while at < len(args) and args[at].startswith("-") and args[at] != "-":
        if args[at] in ("-c", "-m", *_OTHER_CODE_FLAGS.get(verb, ())) or args[at] in ("--version", "-V", "--help", "-h"):
            return False
        at += 2 if args[at] in takes else 1
    return args[at:at + 1] in ([], ["-"], ["/dev/stdin"], ["/dev/fd/63"])


def _after_a_runner(args: Sequence[str]) -> list[str]:
    """The command a program the check doesn't know starts: one that runs
    code the check can read, or one it knows after a word such as `run`."""
    for i, word in enumerate(args[:-1]):
        name = program_name(word)
        if _starts_code(name) or i and args[i - 1] in ("run", "exec", "x", "--") and name in KNOWN_PROGRAMS:
            return list(args[i:])
    return []


def _command_line(words: Sequence[str]) -> str:
    """A command as the card writes it: a word the shell fills in goes in the quotes that let it."""
    quoted = ('"' + re.sub(r'(["\\])', r"\\\1", word) + '"' if _FILLED_IN.search(word) and (re.search(r"[\s\"']", word) or SET_APART.search(word))
              else word if _FILLED_IN.search(word) else _quoted_setting(as_written(word)) for word in words)
    return _shown(" ".join(quoted))


def _quoted_setting(word: str) -> str:
    """A word in the quotes it needs; those of a setting go around its value: `TOKEN='a b'`."""
    found = ASSIGNMENT.fullmatch(word)
    return shlex.quote(word) if found is None else f"{found.group(1)}={shlex.quote(found.group(2)) if found.group(2) else ''}"


def _settings(words: Sequence[str], env: Mapping[str, str]) -> tuple[dict[str, str], bool]:
    """The `NAME=value` settings a command starts with, and whether they stay
    set for the script's next commands, as `export NAME=value` does."""
    exports = words[:1] and words[0] in ("export", "declare", "local", "readonly")
    out: dict[str, str] = {}
    for word in words[1:] if exports else words:
        found = ASSIGNMENT.fullmatch(word)
        if found is None:
            return out, bool(exports)
        out[found.group(1)] = with_values(found.group(2), {**env, **out})
    return out, bool(out)


def _exported(words: Sequence[str]) -> set[str]:
    """The variables a line hands to the programs its script starts after it: `export NAME=value`, `export NAME`."""
    return {word.partition("=")[0] for word in words[1:]} if words[:1] == ["export"] else set()


#: A file a script reads its settings from that the check doesn't have, or a line it makes as it runs.
_SOURCES_UNSEEN = re.compile(r"(?:^|[;&|\n(]|\bthen\b|\bdo\b)[ \t]*(?:(?:source|\.)[ \t]+(?![^\s;&|]*/activate\b)|eval\b)", re.M)


def _changing_names(text: str, env: Mapping[str, str]) -> set[str]:
    """The variables a script gives more than one value, or one it reads, whose
    value at any one command the check can't tell. What the script is handed (`env`) is one."""
    # `X="${X:-...}"` and `${X:=...}` change nothing the script was handed.
    text = re.sub(r"(?<![\w$?&./-])([A-Za-z_]\w*)=\"?\$\{\1:?[-=][^${}]*\}\"?", lambda m: "" if env.get(m.group(1)) else m.group(), text)
    set_once = collections.Counter(m.group(1) for m in re.finditer(r"(?<![\w$?&./-])([A-Za-z_]\w*)\+?=", text))
    set_once.update(name for name in re.findall(r"\$\{(\w+):?=", text) if not env.get(name))
    taken = {name for m in re.finditer(r"\b(?:(?:for|select)[ \t]+(\w+)|(?:read|unset|mapfile|readarray|getopts|printf\s+-v|let)\b([^;&|\n<]*))", text)
             for name in re.findall(r"[A-Za-z_]\w*", m.group(1) or m.group(2) or "")}
    taken |= {name for m in re.finditer(r"\(\(([^()]*)\)\)", text) for name in re.findall(r"[A-Za-z_]\w*", m.group(1))}
    return taken | {name for name, times in set_once.items() if times > 1 or name in env}


def _as_python(code: str, env: Mapping[str, str]) -> str:
    """Python code a shell fills in, with a name in place of each part the check can't tell."""
    code = VARIABLE.sub(lambda m: f"SHELL_{m.group(1) or m.group(2)}", with_values(code, env))
    return re.sub(r"\$\(\([^()]*(?:\([^()]*\)[^()]*)*\)\)|\$\{[^{}]*\}", "SHELL_PART", code)


def _starts_code(name: str) -> bool:
    """Whether a program is one that runs code, a script or a task the check can read."""
    return _PYTHON.match(name) is not None or name in _STARTS_CODE


#: What makes a shell ready to use a tool: `eval "$(pyenv init -)"`, `. ~/.nvm/nvm.sh`.
_SHELL_SET_UP = re.compile(
    r"(?:[\w./~-]*/)?(?:pyenv|rbenv|nodenv|goenv|jenv|fnm|mise|asdf|direnv|brew|conda|mamba|micromamba|ssh-agent|starship|zoxide|opam|dircolors"
    r"|register-python-argcomplete|rustup|thefuck|atuin)\b[^;&|\n]*")
_SHELL_SET_UP_FILES = re.compile(
    r"(?:^|/)(?:activate|nvm\.sh|conda\.sh|mamba\.sh|asdf\.sh|sdkman-init\.sh|\.cargo/env|\.(?:bash|zsh)rc|\.(?:bash_)?profile|bash_completion)$")

#: Those of them that set a project's or a person's own variables too.
_SETS_VARIABLES = re.compile(r"\b(?:direnv|mise)\b|(?:rc|profile)$")


def _sets_up_a_shell(words: Sequence[str], inner: Sequence[str]) -> str | None:
    """The file or command that makes the shell ready for a tool, when that's all this command
    does, or None. `inner` holds the commands substituted into the script's."""
    if words[:1] in (["source"], ["."]):
        file = "".join(words[1:2])
        return file if _SHELL_SET_UP_FILES.search(file) else None
    made = SET_APART.fullmatch("".join(words[1:])) if words[:1] == ["eval"] else None
    command = inner[int(made.group(1))].strip() if made is not None else ""
    return command if _SHELL_SET_UP.fullmatch(command) else None


def _reads_settings(words: Sequence[str]) -> bool:
    """Whether a command sets variables the check can't see: a file it sources, or a line it makes as it runs."""
    return words[:1] in (["source"], ["."], ["eval"])


#: Where a shell script's branches, loops and functions start and end, and the variables it sets.
_BRANCHES = re.compile(
    r"(?P<open>(?<![\w$.\-/])(?:if|while|until|for|case|select)(?=\s)|\)\s*\{(?=\s)|\bfunction\s+[\w-]+\s*\{)"
    r"|(?P<close>(?:^|[;\n&])[ \t]*(?:fi|done|esac|\})(?=[\s;&|)<>]|$))"
    r"|(?P<after>&&|\|\|)\s*(?:export\s+)?(?P<then>[A-Za-z_]\w*)\+?="
    r"|(?<![\w$?&./={-])(?P<name>[A-Za-z_]\w*)\+?=")


def _set_in_a_branch(text: str) -> set[str]:
    """The variables a shell script sets only sometimes: in an `if`, a loop, a function, or after `&&`."""
    out: set[str] = set()
    depth = 0
    for found in _BRANCHES.finditer(re.sub(r"'[^']*'", "''", text)):
        depth = max(0, depth + bool(found["open"]) - bool(found["close"]))
        if found["then"] or found["name"] and depth:
            out.add(found["then"] or found["name"])
    return out


#: Where a script asks for the folder it runs in, or for what a command it substitutes prints.
_ASKS_WHERE = re.compile(rf"\$PWD\b|\$\{{PWD\}}|{SET_APART.pattern.replace('(', '(?P<at>', 1)}")


def _top_of(root: str) -> str:
    """The top folder of the repository a folder is in; the folder itself in none."""
    return next((str(path) for path in (Path(root), *Path(root).parents) if (path / ".git").exists()), root)


def _picks_a_function(words: Sequence[str]) -> bool:
    """Whether a command may call any function of its script: `"$@"`, `$step`, `eval "$line"`."""
    named = "".join(words[:2] if words[:1] == ["eval"] else words[:1])
    return "$" in SET_APART.sub("", named) and "/" not in named


def _last_given(text: str) -> dict[str, str]:
    """The last value a script gives each variable, as it writes it."""
    return dict(re.findall(r"(?:^|[;&\s])([A-Za-z_]\w*)=(\"[^\"]*\"|'[^']*'|[^\s;&]+)", text))


def _named_program(words: list[str], env: Mapping[str, str], last_given: Callable[[], dict[str, str]]) -> list[str]:
    """A command whose program is a variable its script sets somewhere, where the check can't tell what
    it holds by now (`env`), with that value in its place."""
    bare = started_by(words).words
    variable = VARIABLE.fullmatch(bare[0]) if bare else None
    name = (variable.group(1) or variable.group(2)) if variable is not None else ""
    value = last_given().get(name) if name and name not in env else None
    if value is None:
        return words
    try:
        return [*shlex.split(shlex.split(value)[0]), *bare[1:]]
    except (ValueError, IndexError):
        return words


#: A dbt target's settings for a database on this computer.
_LOCAL_DBT = re.compile(r"^\s*(type:\s*['\"]?(duckdb|sqlite)\b|host:\s*['\"]?(localhost|127\.0\.0\.1)\b)", re.M)
#: The flags of an interpreter that take the next word, and those that only check a script.
_NODE_VALUES = frozenset({
    "-r", "--require", "--import", "--loader", "--experimental-loader", "--env-file", "--env-file-if-exists", "--tsconfig",
    "--config", "-c", "--inspect-port", "-C", "--conditions", "-P", "--project", "--title",
})
_INTERPRETER_VALUES: dict[str, frozenset[str]] = {
    "python": frozenset({"-W", "-X", "--check-hash-based-pycs"}), "sh": frozenset({"-o", "-O", "--rcfile", "--init-file"}),
    "node": _NODE_VALUES - {"-c"}, "ruby": frozenset({"-I", "-r", "-C"}), "perl": frozenset({"-I"}), "php": frozenset({"-c", "-d"}),
}
_ONLY_CHECKS: dict[str, frozenset[str]] = {
    "node": frozenset({"--check", "-c"}), "ruby": frozenset({"-c"}), "perl": frozenset({"-c"}), "php": frozenset({"-l"}),
}


def _picks_its_script(verb: str, words: Sequence[str], through: Sequence[str]) -> bool:
    """Whether an interpreter runs a script the check can't name: `python "$file"`,
    `find ... -exec python {} ;`, `xargs python`."""
    if verb != "python" and verb not in SHELLS and verb not in _OTHER_CODE_FLAGS:
        return False
    first = next((w for w in words[1:]), None)
    if first is None:
        return "xargs" in through
    return first == "{}" or _UNREAD_SCRIPT.fullmatch(first) is not None and not SET_APART.fullmatch(first)


# ── The rule ──────────────────────────────────────────────────────────────

_SENDING_VERBS = frozenset({"post", "put", "patch", "delete", "request"})
_PREPARES = frozenset({"requests.Request", "requests.models.Request", "httpx.Request", "httpx2.Request"})
#: The functions that take the method they ask with as their first argument.
_ASKS_BY_METHOD = _PREPARES | {"requests.request", "requests.api.request", "httpx.request", "httpx2.request", "httpx.stream"}
#: What calls the function it is handed with the arguments that follow it: `pool.submit(requests.post, url)`.
_CALLS_WITH_THE_REST = frozenset({
    "submit", "to_thread", "partial", "run_in_executor", "run_sync", "Thread", "call_soon", "call_soon_threadsafe", "add_task", "spawn",
    "start_soon", "apply",
})
#: What calls the function it is handed once for each item: `pool.map(coll.insert_one, docs)`.
_CALLS_FOR_EACH = frozenset({"map", "imap", "imap_unordered", "starmap", "map_async", "starmap_async", "amap", "filter", "foreach", "Timer"})
_MAIL_METHODS = frozenset({"sendmail", "send_message"})
_MAIL_LIBRARIES = frozenset({"smtplib", "aiosmtplib"})
#: How many calls up, and from how many places, a function's body is read with what its callers pass.
_CALL_LEVELS = 3
_CALL_SITES = 24
#: Names of functions that hand something to the server whose address they are given.
_HANDS_OVER = re.compile(r"push|publish|send|post|upload|notify|submit|trigger|deploy|pushadd")
_REMOTE_ADDRESS = re.compile(r"(https?|wss?|amqps?|mqtts?|nats|smtps?|s?ftp)://|[\w-]+(\.[\w-]+)+:\d+$", re.I)
_REMOTE_FILE = re.compile(r"(s3|s3a|gs|gcs|abfss?|az|adl|hdfs|sftp|ftp|webhdfs|dbfs|oss)://", re.I)
#: What writes to the place it is handed, whichever library it is of: a frame's `to_parquet`, Polars's `sink_csv`, Spark's `parquet`.
_WRITES_A_PLACE = re.compile(
    r"to_\w+|write\w*|sink_\w+|save\w*|dump|open|ExcelWriter|ParquetWriter|put\w*|upload\w*|cp|copy\w*|mv|move|rename|rm|rmdir|rmtree"
    r"|remove|delete\w*|unlink|touch|mkdirs?|makedirs|pipe\w*|create_dir|open_(output|append)_stream|parquet|csv|json|orc|text|start|insertInto")
#: What copies from its first place to its second.
_COPIES = frozenset({"cp", "copy", "copy2", "copyfile", "copyfileobj", "copy_file", "copy_files", "mv", "move", "rename", "put", "put_file",
                     "upload", "upload_file", "copytree"})
#: What a Spark writer saves in, each also what a reader reads.
_SPARK_WRITES = frozenset({"parquet", "csv", "json", "orc", "text", "start", "insertInto"})
_PLACE_ARGUMENTS = frozenset({
    "path", "path_or_buf", "urlpath", "excel_writer", "file", "where", "target", "table_or_uri", "base_dir", "root_path", "uri", "dst",
    "sink", "out", "output", "destination", "fname", "file_name", "filename", "workbook", "location",
})
#: Files kept on another computer, by the libraries that open them.
_REMOTE_STORES = frozenset({
    "s3fs", "gcsfs", "adlfs", "pyarrow.fs.S3FileSystem", "pyarrow.fs.GcsFileSystem", "pyarrow.fs.AzureFileSystem",
    "pyarrow.fs.HadoopFileSystem",
})
#: A table or a path object made from its place, and what changes that place through it.
_MADE_FROM_A_PLACE = frozenset({"DeltaTable", "UPath", "S3Path", "GSPath", "AzureBlobPath", "CloudPath", "AnyPath"})
_CHANGES_A_PLACE = re.compile(
    r"delete|update|merge|vacuum|restore|repair|compact|z_order|create_checkpoint|cleanup_metadata|write_\w+|unlink|rmtree|rmdir|upload_from|touch"
    r"|mkdir|rename|replace|add_\w+|drop_\w+|set_\w+")
#: A file DuckDB or Polars writes elsewhere by SQL, though the database itself is in the pad.
_SQL_FILE_WRITTEN = re.compile(
    r"\b(?:TO|EXPORT\s+DATABASE)\s+\(?\s*'(?P<to>(?:s3|s3a|gs|gcs|r2|abfss?|az|azure|adl|hdfs|sftp|ftp|webhdfs|dbfs|oss|https?|hf)://[^']*)'", re.I)
_GIVES_THE_SCHEMA_QUESTION = frozenset({"graphql.get_introspection_query", "graphql.utilities.get_introspection_query"})
_CYPHER_QUOTED = re.compile(r"'(?:[^'\\]|\\.)*+'|\"(?:[^\"\\]|\\.)*+\"|`[^`]*`|//[^\n]*|/\*.*?\*/", re.S)
_CYPHER_WRITES = re.compile(
    r"(?<![.:$\w])(CREATE|MERGE|SET|DELETE|REMOVE|LOAD\s+CSV|DROP|FOREACH|GRANT|DENY|REVOKE|ALTER|TERMINATE)\b"
    r"|(?<![.:$\w])CALL\s+(?!\{|\(|db\.(labels|relationshipTypes|propertyKeys|schema\.|indexes|index\.(fulltext|vector)\.query|info|ping)"
    r"|dbms\.(components|list\w*|show\w*|procedures|functions|query\w*)|apoc\.(meta|help|text|coll|map|path|convert|date|load\.json)"
    r"|gds\.\w[\w.]*\.stream\b|gds\.(graph\.list|list|version))", re.I)
#: The first word of a command to a mailbox or a file server that changes nothing there.
_COMMANDS_THAT_READ: dict[str, re.Pattern[str]] = {
    "imaplib": re.compile(r"SEARCH|FETCH|SORT|THREAD"),
    "ftplib": re.compile(r"TYPE|MODE|STRU|NOOP|SYST|FEAT|PWD|XPWD|CWD|CDUP|STAT|SIZE|MDTM|HELP|LIST|NLST|MLSD|MLST|RETR|PASV|EPSV|PORT|EPRT|OPTS|HASH"
                         r"|XMD5|XCRC|REST|ABOR|AUTH|PBSZ|PROT|QUIT|USER|PASS"),
}
_MONGO_COMMANDS_THAT_READ = re.compile(
    r"ping|dbStats|dbstats|collStats|collstats|serverStatus|buildInfo|buildinfo|hello|isMaster|ismaster|list\w+|find|count|distinct|explain"
    r"|connectionStatus|connPoolStats|currentOp|getParameter|getCmdLineOpts|getLog|hostInfo|replSetGet\w+|top|usersInfo|rolesInfo|validate|dataSize"
    r"|whatsmyuri|features|getMore|dbHash|lockInfo|profile")
#: The clients whose parts have methods of their own by a name the client has too.
_NAMES_ITS_PARTS = frozenset({"elasticsearch", "opensearchpy", "ldap3"})
_NEVER = re.compile(r"(?!)")
_LOG_CALLS = frozenset({"debug", "info", "warning", "error", "critical", "exception", "log"})
#: Python's own handlers that send a log line to another computer.
_LOGS_ELSEWHERE = frozenset(f"logging.handlers.{name}" for name in ("SysLogHandler", "SocketHandler", "DatagramHandler", "HTTPHandler", "SMTPHandler"))
#: What anton's own publisher changes on the service it publishes to.
_PUBLISHES = frozenset({"publish", "unpublish", "set_title", "activate_version"})
_OPENS_WEB_SOCKETS = frozenset({"ws_connect", "connect_ws", "aconnect_ws", "websocket_connect", "websocket"})
_SOCKET_LIBRARIES = frozenset({"socket", "ssl", "websocket", "websockets"})
_OPENS_CONNECTION = frozenset({"asyncio.open_connection", "socket.create_connection", "telnetlib.Telnet"})
_WRITES_A_STREAM = frozenset({
    "send", "sendall", "sendto", "sendfile", "sendmsg", "write", "writelines", "makefile", "fileno", "detach",
})
_LAUNCH_NAMES = frozenset({"Popen", "create_subprocess_exec", "create_subprocess_shell"})
_RUN_NAMES = frozenset({"Popen", "run", "call", "check_call", "check_output", "system", "main"})
#: Tools that run a project's own code to build or test it. They run without the saved credentials (`send_guard`).
_PROJECT_TOOLS = re.compile(
    r"\b(pytest|unittest|tox|nox|uv|poetry|pip|pip3|hatch|pdm|ruff|mypy|black|npm|make|coverage|pre-commit|build|venv"
    r"|http\.server|json\.tool|compileall|manage|flask|uvicorn|streamlit|jupyter|papermill|celery|gunicorn|invoke"
    r"|just)\b"
)


class OutsideSends:
    """The "outside" scope's rule, as `write_check.OutsideRule` asks for it.

    With `guarded`, the pad refuses a request the check let through
    (`send_guard`), so a few requests that most likely never leave raise no
    card: one a test library answers in this process, one in a function or a
    method the cell defines and never calls, and a method no word places on a
    client whose requests the guard sees."""

    def __init__(self, *, project_root: Path | None, guarded: bool = False) -> None:
        self.project_root = project_root
        self.guarded = guarded
        self.launches: list[wc.CheckedLaunch] = []
        self._judged: list[tuple[wc.CheckedRead, bool]] = []
        self.reading = _reading.get() or _Reading()
        self._read: dict[int, tuple[int, _Values]] = {}

    @property
    def reads(self) -> list[wc.CheckedRead]:
        """The library calls that only read, but for a line where another call of the same library says nothing of what it does."""
        def places(call: wc.CheckedRead) -> set[tuple[str, int]]:
            return {(call.library.split(".")[0], line) for line in range(call.line, call.end_line + 1)}

        unknown = {place for call, reads in self._judged if not reads for place in places(call)}
        return [call for call, reads in self._judged if reads and unknown.isdisjoint(places(call))]

    def values(self, reader: wc._Reader) -> _Values:
        """What the check has read of the values of `reader`'s cells, kept while it has the same cells, so each is followed once."""
        count, values = self._read.get(id(reader), (0, None))
        if values is None or values.reader is not reader or count != len(reader.cells):
            values = _Values(reader)
            self._read[id(reader)] = (len(reader.cells), values)
        return values

    def sends(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
    ) -> list[OutsideSend]:
        read = _CellSends(reader, cell, root=root, report=report, project_root=self.project_root, guarded=self.guarded)
        with self._reading_files():
            found = list(read.all())
        self.launches += read.launches
        self._judged += dict.fromkeys(read.judged)
        return found

    def with_project(self, writes: wc.CellWrites, reader: wc._Reader, *, code: str, earlier: Sequence[wc.EarlierCell], swaps: bool) -> wc.CellWrites:
        """What the check found, read again with all that the conversation's code gets from the project written out before
        it (`linked_names.Writer`). That read alone knows what a client of the project's is, where an address or a
        database it holds is, and what one of its functions does with what it is handed, so it decides."""
        if self.reading.alone or self.reading.linked is not None:
            return writes
        files = _Files(reader, self.values(reader), project_root=self.project_root)
        with self._reading_files():
            loaded = tuple(dict.fromkeys(files.loaded()))
            if not loaded:
                return writes
            again = self._written_out(files, loaded, [*earlier, wc.EarlierCell(code=code)], swaps=swaps)
            sql, calls, sends, reads = [*again.sql], [*again.calls], [*again.sends], [*again.reads]
            # Code the step hands Python as text, `python -c "from tools import sh; sh('...')"`, has imports of its own.
            for cell in reader.checked:
                if cell.host_line is not None and any(files.imported_by(node, "") for node in cell.signs.imports):
                    inner = self._written_out(files, loaded, [*earlier, wc.EarlierCell(code=cell.code)], swaps=False)
                    at = {"line": cell.host_line, "script": cell.script}
                    sql += [found.model_copy(update=at) for found in inner.sql]
                    calls += [found.model_copy(update=at) for found in inner.calls]
                    sends += [found.model_copy(update={**at, "end_line": cell.host_line}) for found in inner.sends]
                    reads += [found.model_copy(update={"line": cell.host_line, "end_line": cell.host_line}) for found in inner.reads]
        # A module sends as it is imported, whatever this code uses of it.
        sends += [send for send in writes.sends if (send.route, send.action) == ("script", "import")]
        return writes.model_copy(update={
            "sql": tuple(sorted(sql, key=lambda found: found.line)), "calls": tuple(sorted(calls, key=lambda found: found.line)),
            "sends": tuple(dict.fromkeys(sorted(sends, key=lambda send: send.line))), "launches": again.launches, "reads": tuple(reads)})

    def _written_out(self, files: _Files, loaded: tuple[tuple[Loaded, bool], ...], cells: Sequence[wc.EarlierCell], *, swaps: bool) -> wc.CellWrites:
        """What the last of `cells` changes elsewhere, read with what they all get from the project written out before each."""
        writer = Writer(files.imported_by, self.reading.env, texts=[cell.code for cell in cells], whole=True)
        read: list[wc.EarlierCell] = []
        made: list[str] = []
        for cell in cells:
            done, tree = len(writer.out), parsed(cell.code)
            text = writer.rewrite(cell.code, "")
            changed = set_from_outside(tree, files.imported_by, "") if tree is not None else ()
            if len(writer.out) > done:
                made.append(unsure("\n".join(writer.out[done:]), changed))
                read.append(wc.EarlierCell(code=made[-1]))
            read.append(cell.model_copy(update={"code": text}))
        left_out = _methods_left_out(writer, [file for file, _ in loaded])
        linked = _Linked(loaded=loaded, made=frozenset(made), names=writer.imported_by(), left_out=left_out)
        found = self._read_linked(linked, read, swaps=swaps)
        if found.stopped and made:
            # Too deep to follow: by the names of its functions alone, then, whatever this code hands them.
            found = self._read_linked(replace(linked, made=frozenset(), names={}), cells, swaps=swaps)
        return _by_own_names(found, own=writer.own)

    def _read_linked(self, linked: _Linked, cells: Sequence[wc.EarlierCell], *, swaps: bool) -> wc.CellWrites:
        token = _reading.set(replace(self.reading, linked=linked))
        try:
            return wc.find_cell_writes(code=cells[-1].code, earlier=cells[:-1], snapshots=(), swaps=swaps, scope="outside",
                                       project_root=self.project_root, guarded=self.guarded)
        finally:
            _reading.reset(token)

    @contextlib.contextmanager
    def _reading_files(self) -> Iterator[None]:
        """Shares what this check has read of the project's files between its calls."""
        token = _reading.set(self.reading)
        try:
            yield
        finally:
            _reading.reset(token)

    def never_runs(self, cell: wc._Cell) -> AbstractSet[int]:
        """The code in the cell's functions that nothing in it names, by node id. The pad's guard refuses what they send, if anything calls them."""
        return _never_called(cell) if self.guarded else frozenset()

    def made_here(self, node: ast.AST, reader: wc._Reader) -> bool:
        """Whether a database handle is on a server on this computer."""
        return self.values(reader).made_here(node)

    def stays_here(self, node: ast.Call, reader: wc._Reader) -> bool:
        """Whether a data change `write_check` found is made on this computer, or on a service a test library fakes."""
        values = self.values(reader)
        if reader.dotted(node.func) in wc._LAUNCHERS or wc._last_name(node.func) in _LAUNCH_NAMES:
            return _judges_its_sql(node, reader, values)
        if _comes_from(values.library(node.func), _READS_SQL_TEXT):
            return True  # `sqlglot.parse("DELETE FROM t")` translates text.
        if _is_dry_query(node, values) or self.guarded and _answered(node, values):
            return True
        return values.stays_here(node)

    def attaches_to_read(self, cells: Sequence[wc._Cell]) -> bool:
        texts = ["".join(str(part.value) if isinstance(part, ast.Constant) else "?" for part in node.values) if isinstance(node, ast.JoinedStr)
                 else node.value for cell in cells for node in ast.walk(cell.tree)
                 if isinstance(node, ast.JoinedStr) or isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and not isinstance(cell.parents.get(node), ast.JoinedStr)]
        attached = [s for text in texts for s in text.split(";") if _ATTACHES.search(s)]
        return bool(attached) and all(re.search(r"\bREAD_ONLY\b(?!\s+(?:false|0|off)\b)", s, re.I) for s in attached)

    def follows(self, node: ast.AST, reader: wc._Reader) -> bool:
        return bool(self.values(reader).library(node))

    def statements(self, text: str, *, prose: bool) -> tuple[str, ...]:
        """The statements of `text` that may change a server."""
        return changing_statements(text, prose=prose)

    def holds_unread(self, node: ast.AST, reader: wc._Reader, cell: wc._Cell) -> bool:
        """Whether a place that runs code the check can't read holds the cell.

        A script or module it can find is read in its place, and holds the
        cell only when running it sends. A program whose words the check has
        is `sends`' to judge. Code made as the step runs always holds it."""
        if isinstance(node, ast.Call) and wc._hook_write(node, reader, cell).runs_at_start:
            return True
        if wc._rebound_member(node, reader) is not None:
            put = cell.parents.get(node)
            # A function of the step put in place of a library's, as a test does, is read with the step.
            return not (isinstance(node, ast.Attribute) and isinstance(put, ast.Assign) and _is_a_double(put.value, reader)
                        and _comes_from(reader.dotted(node), _HTTP_LIBRARIES | _SERVICE_LIBRARIES))
        if isinstance(node, ast.Call) and reader.exec_builtin(node.func) == "compile" and isinstance(cell.parents.get(node), ast.Expr):
            return False  # `compile(text, path, "exec")` on its own only checks that the text parses.
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False  # `sends` reads the project's own modules; an installed package's sends as it is called.
        values = self.values(reader)
        files = _Files(reader, values, project_root=self.project_root)
        last = wc._last_name(node.func) if isinstance(node, ast.Call) else ""
        if isinstance(node, ast.Call) and (reader.dotted(node.func) in wc._LAUNCHERS or last in _RUN_NAMES):
            return any(self._holds_program(node, reader, turn) for turn in _turns(node, values))
        if last in ("exec_module", "load_module", "module_from_spec"):
            loaders = [c for c in cell.calls if wc._last_name(c.func) in ("spec_from_file_location", "SourceFileLoader")]
            paths = [path for call in loaders for path in files.named_in(call)]
        elif isinstance(node, ast.Call) and last == "reload" and node.args and isinstance(node.args[0], ast.Name):
            paths = _module_paths(reader.import_of(node.args[0]) or node.args[0].id)
        else:
            paths = files.named_in(node)
        run = ScriptRun() if last in ("run_path", "run_module") else None
        with self._reading_files():
            found = [f for path in paths for f in files.read(path, run)]
        # A module loaded again is an import, which holds nothing where its file isn't the project's.
        return any(f.at_top for f in found) if found else last != "reload"

    @staticmethod
    def _holds_program(node: ast.Call, reader: wc._Reader, turn: _Turned) -> bool:
        spread = wc._last_name(node.func) == "create_subprocess_exec"
        with reader.passing(turn):
            commands = _spread_words(node, reader) if spread else wc._shell_commands(node, reader.dotted(node.func), reader)
        words = [c if isinstance(c, str) else " ".join(c) for c in commands]
        # Only the command names the program, not the call's folder, its settings or a comment in it.
        named = wc._command_arg(node, reader.dotted(node.func)) if not words else None
        if _PROJECT_TOOLS.search(" ".join(words) or ("" if named is None else ast.unparse(named))):
            return False
        return not words or any(wc._NOT_LITERAL in text or wc._HOLE in text for text in words)


def _methods_left_out(writer: Writer, loaded: Iterable[Loaded]) -> frozenset[str]:
    """The methods of the classes that `writer` met in the project and didn't write out."""
    out: set[str] = set()
    texts = {file.path: file.text for file in loaded} | writer.texts
    written = {(path, name) for (path, name, _), done in writer.names.items() if done} - writer.stood_in
    for path, text in texts.items():
        tree = module(text or "")
        for held in tree.body if tree is not None else ():
            if isinstance(held, ast.ClassDef) and (path, held.name) not in written:
                out |= {n.name for n in held.body if isinstance(n, FUNCTIONS)}
    return frozenset(out)


def _by_own_names(found: Any, *, own: Mapping[str, str]) -> Any:
    """What the check found, with what the project calls each thing in place of the name it was written out by."""
    if isinstance(found, str):
        return re.sub(r"\w+", lambda word: own.get(word.group(), word.group()), found) if own else found
    if isinstance(found, tuple):
        return tuple(_by_own_names(one, own=own) for one in found)
    if isinstance(found, wc.BaseModel):
        return found.model_copy(update={name: _by_own_names(getattr(found, name), own=own) for name in type(found).model_fields})
    return found


def _aws_reads(method: str) -> bool:
    """Whether an AWS client's method only reads: `describe_table` runs `DescribeTable`."""
    return aws_operation_reads("".join(word[:1].upper() + word[1:] for word in method.split("_")))


def _gives_an_aws_answer(call: ast.Call) -> bool:
    name = wc._last_name(call.func)
    return name in _AWS_ANSWERS or "_" in name and _aws_reads(name)


def _spread_words(node: ast.Call, reader: wc._Reader) -> list[str | list[str]]:
    """The commands of a call that takes a program's words one by one: `create_subprocess_exec("gh", *words)`."""
    return list(wc._listed_commands(ast.List(elts=list(node.args), ctx=ast.Load()), reader, depth=0))


#: What the names that a call is made of hold on one turn (`_turns`), as `_Reader.passing` takes it.
_Turned = dict[tuple[int, str], wc._Arg | None]
#: How many values are looked through for the loops that give a call its words.
_TURN_VALUES = 60


def _turns(node: ast.Call, values: _Values) -> list[_Turned]:
    """What the names that a call is made of hold together: one entry for each turn of the loops around it, `for repo,
    title in pairs`, and for each call of its function, `pool.map(run, checks.items())` among them. Names the check can't
    tie together are left out."""
    reader = values.reader
    todo = [n for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    gives: list[Callable[[], list[_Turned]]] = []
    seen: set[object] = set()
    for name in todo:
        for binding in reader.bindings_of(name.id, node=name):
            passed = reader.argument_of(name) if binding.how == "param" else None
            key = (id(binding.value), name.id if passed is not None else "")
            if key in seen or len(seen) > _TURN_VALUES:
                continue
            seen.add(key)
            read: list[ast.AST] = [binding.value]
            if binding.how == "param":
                read = [passed.node] if passed is not None else []
                sites = _handed_to(binding.value, values) if passed is None else []
                read += [arg.node for site in sites for arg in site.values() if arg is not None]
                if sites:
                    gives.append(functools.partial(list, sites))
            elif binding.how in ("element", "unpacked"):
                gives.append(functools.partial(_given_by, binding, values))
            todo += [n for one in read for n in ast.walk(one) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    out: list[_Turned] = [{}]
    for give in reversed(gives):  # What a loop walks may hang on the turn of one around it.
        grown: list[_Turned] = []
        for turn in out:
            with reader.passing(turn):
                grown += [{**turn, **more} for more in give() or [{}]]
        out = grown if len(grown) <= _LOOP_TURNS else out
    return out


def _handed_to(function: ast.AST, values: _Values) -> list[_Turned]:
    """What each call of a function gives its parameters, one that a pool makes among them; none where the check can't tell every call."""
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    reader, home = values.reader, values.reader.cell_of(function)
    holder = home.parents.get(function)
    if isinstance(holder, ast.ClassDef):
        return _asked_of(holder, function, values)
    calls = [(call, call, cell) for cell, call in values._calls.get(function.name, ()) if isinstance(call.func, ast.Name)]
    known = {id(call.func) for call, _, _ in calls}
    for call, at in values._handed.get(function.name, ()):
        known.add(id(call.args[at]))
        after, runner = call.args[at + 1:], wc._last_name(call.func)
        whole = runner in _CALLS_WITH_THE_REST  # `pool.submit(run, cmd)` makes one call, and `pool.map(run, cmds)` one for each item.
        items = [_walked(a, values) for a in after if not whole]
        each = [after] if whole else [list(one) for one in zip(*(i for i in items if i is not None), strict=False)] if None not in items else []
        if runner.startswith("starmap"):
            each = [list(one.elts) for one, *_ in each if isinstance(one, (ast.Tuple, ast.List))]
        if not each or runner in ("Thread", "Timer", "partial", "apply"):
            return []
        calls += [(call, ast.copy_location(ast.Call(func=call.func, args=args, keywords=call.keywords if whole else []), call), reader.cell_of(call))
                  for args in each]
    uses = [n for cell in reader.cells for n in cell.loads.get(function.name, ())]
    if len(calls) > _LOOP_TURNS or any(id(n) not in known for n in uses):
        return []
    return [{(id(function), name): arg for name, arg in wc._call_arguments(function, made, call_cell=cell, func_cell=home).items()}
            for _, made, cell in calls]


def _asked_of(holder: ast.ClassDef, method: ast.FunctionDef | ast.AsyncFunctionDef, values: _Values) -> list[_Turned]:
    """What each call of a class's method gives its parameters, `sh.run(cmd)` or `sh(cmd)` for `__call__`; none where
    the check can't tell every call, or whose method it is."""
    reader, out = values.reader, list[_Turned]()
    inside = {id(n) for n in ast.walk(holder)}
    if method.name == "__call__" and not _only_called(holder, reader):
        return []
    for cell in reader.cells:
        for call in cell.calls:
            func = call.func
            if method.name != "__call__" and (not isinstance(func, ast.Attribute) or func.attr != method.name or reader.dotted(func) in wc._LAUNCHERS):
                continue
            on = func if method.name == "__call__" else func.value  # type: ignore[union-attr]
            made = values.one(on)
            own = isinstance(on, ast.Name) and on.id == "self" and id(call) in inside
            if not own and not (isinstance(made, ast.Call) and isinstance(made.func, ast.Name) and made.func.id == holder.name):
                if method.name == "__call__":
                    continue  # It calls something else.
                return []
            given = wc._call_arguments(method, call, call_cell=cell, func_cell=reader.cell_of(method), bound=on)
            out.append({(id(method), name): arg for name, arg in given.items()})
        if any(isinstance(n, ast.Attribute) and n.attr == method.name and not (isinstance(up := cell.parents.get(n), ast.Call) and up.func is n)
               for n in ast.walk(cell.tree)):
            return []
    return out if len(out) <= _LOOP_TURNS else []


def _only_called(holder: ast.ClassDef, reader: wc._Reader) -> bool:
    """Whether the code only calls a class and what it makes, `sh = Sh()` and `sh(cmd)`, and hands neither on."""

    def called(cell: wc._Cell, node: ast.AST) -> ast.Call | None:
        up = cell.parents.get(node)
        return up if isinstance(up, ast.Call) and up.func is node else None

    made: set[str] = set()
    for cell in reader.cells:
        for use in cell.loads.get(holder.name, ()):
            new = called(cell, use)
            held = cell.parents.get(new) if new is not None else None
            if isinstance(held, ast.Assign) and all(isinstance(t, ast.Name) for t in held.targets):
                made |= {t.id for t in held.targets if isinstance(t, ast.Name)}
            elif new is None or called(cell, new) is None:
                return False
    return all(called(cell, use) for cell in reader.cells for name in made for use in cell.loads.get(name, ()))


def _given_by(binding: wc._Binding, values: _Values) -> list[_Turned]:
    """What a loop gives its names on each turn, or an assignment that unpacks a value gives them; none where the check can't tell."""
    parent = binding.cell.parents.get(binding.value)
    if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
        target, held = parent.targets[0], [values.one(binding.value)]
    elif isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
        target, held = parent.target, _walked(binding.value, values) or []
    else:
        return []

    def bound(target: ast.expr, value: ast.AST) -> _Turned:
        value = values.one(value) if isinstance(target, (ast.Tuple, ast.List)) else value
        if isinstance(target, ast.Name):
            return {(id(binding.value), target.id): wc._Arg(value, binding.cell)}
        if not isinstance(target, (ast.Tuple, ast.List)) or not isinstance(value, (ast.Tuple, ast.List)) or len(target.elts) != len(value.elts):
            return {}
        return {key: arg for one, part in zip(target.elts, value.elts, strict=True) for key, arg in bound(one, part).items()}

    return [bound(target, value) for value in held]


def _walked(node: ast.AST, values: _Values) -> list[ast.expr] | None:
    """The items a loop goes through, where the code writes them out: a list's, a dict's keys, `.items()`, `enumerate(...)`, `zip(...)`."""
    node = values.one(node)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return None if any(isinstance(e, ast.Starred) for e in node.elts) else node.elts
    if isinstance(node, ast.Dict):
        return None if None in node.keys else [k for k in node.keys if k is not None]
    if not isinstance(node, ast.Call):
        return None
    name = wc._last_name(node.func)
    if isinstance(node.func, ast.Attribute) and name in ("items", "values", "keys") and not node.args:
        held = node.func.value
        found = values.reader.bindings_of(held.id, node=held) if isinstance(held, ast.Name) else []
        whole = values.one(held)
        if not isinstance(whole, ast.Dict) or None in whole.keys or isinstance(held, ast.Name) and wc._changed_in_place(held.id, found, values.reader):
            return None
        pairs = [(k, v) for k, v in zip(whole.keys, whole.values, strict=True) if k is not None]
        return [k if name == "keys" else v if name == "values" else ast.Tuple(elts=[k, v], ctx=ast.Load()) for k, v in pairs]
    if name in _HOLDS_THE_SAME | {"tqdm"} and node.args:
        return _walked(node.args[0], values)
    if name not in ("enumerate", "zip") or node.keywords or len(node.args) != 1 and name == "enumerate":
        return None
    each = [_walked(a, values) for a in node.args]
    if None in each:
        return None
    lists = [one for one in each if one is not None]
    lists = [[ast.Constant(at) for at in range(len(lists[0]))], *lists] if name == "enumerate" else lists
    return [ast.Tuple(elts=list(items), ctx=ast.Load()) for items in zip(*lists, strict=False)]


def _judges_its_sql(node: ast.Call, reader: wc._Reader, values: _Values) -> bool:
    """Whether `sends` judges all the SQL in the commands of a call that starts programs, by where each takes it:
    a database the command names, a file it writes. It can't say what a program it doesn't know does with SQL."""
    given = values.text(wc._keyword(node, "input"))
    commands = wc._shell_commands(node, reader.dotted(node.func), reader)
    return bool(commands) and not any(_hands_sql_on(command, given=given) for command in commands)


def _hands_sql_on(command: str | list[str], *, given: str | None, depth: int = 0) -> bool:
    """Whether a command gives a statement that changes data to a program the check doesn't know, or may do so."""
    walked = shell_commands(take_apart(command)) if isinstance(command, str) else [ShellCommand(words=command)]
    for one in walked:
        words = started_by(one.words).words
        verb = program_name(words[0]) if words else ""
        if not words or verb in SQL_PROGRAMS | _RUNS_SQL_HERE | _ONLY_LOOKS | KNOWN_PROGRAMS or verb == "python" and (
            _RUNS_CODE.fullmatch("".join(words[1:2])) or _reads_its_code(verb, words[1:])
        ):
            continue
        held = input_text(one, read_file=lambda name: None) or given
        if verb in RUNS_TEXT and depth < _SHELL_DEPTH:
            code = shell_script(verb, words[1:]).text or (held if _reads_its_code(verb, words[1:]) else None)
            if code is not None and _hands_sql_on(as_written(code), given=None, depth=depth + 1):
                return True
        elif wc._unreadable_word(words[0]) or any(changing_statements(as_written(text), prose=False) for text in (*words[1:], held or "")):
            return True
    return False


def _cypher_reads(text: str) -> bool:
    """Whether a Cypher statement only reads, by its words outside quoted text."""
    return HOLE not in text.split(None, 1)[0:1] and _CYPHER_WRITES.search(_CYPHER_QUOTED.sub("''", text)) is None


def _full_name(node: ast.Call, reader: wc._Reader, values: _Values) -> str:
    """The dotted name of the library's method a call runs, `slack_sdk.WebClient.chat_postMessage` for one on a client."""
    root, _ = _call_chain(node.func)
    imported = isinstance(root, ast.Name) and reader.import_of(root) is not None
    full = reader.dotted(node.func) if imported and len(list(_chain_calls(node))) == 1 else ""
    library = full or values.library(node.func)
    return library if full or not library else f"{library}.{wc._last_name(node.func)}"


def _answered(node: ast.Call, values: _Values, *, at: ast.AST | None = None) -> bool:
    """Whether a test double of the cell answers a call in this process, where the call is made (`at`)."""
    reader, doubles = values.reader, values.doubles
    if not doubles:
        return False
    at = node if at is None else at
    name = _full_name(node, reader, values)
    return _comes_from(name, _MOCKS) or any(
        double.takes(name) and (double.inside is None or id(at) in double.inside or _runs_only_in(at, reader, double.inside)) for double in doubles)


def _runs_only_in(node: ast.AST, reader: wc._Reader, inside: AbstractSet[int], *, depth: int = 0) -> bool:
    """Whether the function `node` is in is named only by the code in `inside`, `with responses.mock: charge()`, or by functions that are."""
    parents = reader.cell_of(node).parents
    function = parents.get(node)
    while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = parents.get(function)
    if function is None or depth > 4:
        return False
    named = [n for cell in reader.cells for n in ast.walk(cell.tree) if isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load)
             and (n.id if isinstance(n, ast.Name) else n.attr) == function.name]
    return bool(named) and all(id(n) in inside or _runs_only_in(n, reader, inside, depth=depth + 1) for n in named)


def _is_dry_query(node: ast.Call, values: _Values) -> bool:
    """Whether BigQuery only estimates a statement: `client.query(sql, job_config=QueryJobConfig(dry_run=True))`."""
    dry = values.setting(wc._keyword(node, "job_config"), "dry_run")
    return isinstance(dry, ast.Constant) and dry.value is True


@dataclass(frozen=True)
class _Double:
    """A test double the checked code puts in place of a service: what it answers for, a test library or the dotted
    name of what it replaces, and the code that runs while it does, by node id; None for all of it."""

    answers: str
    inside: frozenset[int] | None

    def takes(self, call: str) -> bool:
        """Whether it answers `call`, the dotted name of a library's method (`requests.post`, `stripe.Refund.create`)."""
        if self.answers in _MOCK_TRANSPORTS and _comes_from(call, _HTTP_LIBRARIES):
            return False  # It answers for the client made over it alone (`_Values.made_over`).
        if _comes_from(self.answers, _MOCKS | _MOCK_TRANSPORTS):
            answered = next((found for name, found in _ANSWERS_FOR.items() if _comes_from(self.answers, frozenset({name}))), None)
            if answered is not None and (_comes_from(call, _HTTP_LIBRARIES) or answered == _AWS):
                return _comes_from(call, answered)
            return _asks_over_http(call)
        root, parts = call.split(".")[0], self.answers.split(".")
        # `patch("app.notify.requests.post")` names the library as the module under test sees it.
        named = ".".join(parts[parts.index(root):]) if root in parts else ""
        if _ANSWERS_ALL.fullmatch(self.answers) and _asks_over_http(call):
            return True  # What every request of the library goes through.
        return bool(named) and _comes_from(call, frozenset({named}))


def _asks_over_http(call: str) -> bool:
    """Whether a library's method asks by HTTP through a library a test can answer for, as most services' clients do."""
    return _comes_from(call, _HTTP_LIBRARIES) or (
        _comes_from(call, _SERVICE_LIBRARIES) and not _comes_from(call, _OWN_TRANSPORT | _AWS) and client_named(call) == "")


_AWS = frozenset({"boto3", "aioboto3", "botocore", "aiobotocore"})
#: What each test library answers for, beside a service's client that sends through it.
_ANSWERS_FOR: dict[str, frozenset[str]] = {
    "responses": frozenset({"requests", "requests_oauthlib"}), "requests_mock": frozenset({"requests", "requests_oauthlib"}),
    "betamax": frozenset({"requests"}), "respx": frozenset({"httpx", "httpx2"}), "pytest_httpx": frozenset({"httpx", "httpx2"}),
    "aioresponses": frozenset({"aiohttp"}), "moto": _AWS,
}
_ANSWERS_ALL = re.compile(
    r"([\w.]+\.)?(requests\.(sessions\.|api\.)?(Session\.)?(request|send)|requests\.adapters\.HTTPAdapter\.send"
    r"|httpx\.(Async)?Client\.(request|send)|urllib3\.[\w.]*urlopen)")
_DOUBLES = re.compile(r"((unittest\.)?mock\.)?(\w*Mock|create_autospec|sentinel(\.\w+)?)")


def _doubles(values: _Values) -> list[_Double]:
    """The test doubles of the checked code: each test library it uses, each `patch`, and each function or
    `Mock` it sets on a library. A key or a client set there, `stripe.api_key = key`, is none."""
    out: list[_Double] = []
    reader = values.reader
    for cell in reader.checked:
        code = _in_order(cell)
        for node in cell.signs.imports:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            out += [_Double(name, _while(cell, code, reader, name)) for name in names if _comes_from(name, _MOCKS)]
        for call in cell.calls:
            if wc._last_name(call.func) in _MOCK_TRANSPORTS:
                out.append(_Double(wc._last_name(call.func), None))
            elif text := _patched(call, values):
                out.append(_Double(text, _around(call, cell, code)))
        for node in ast.walk(cell.tree):
            if isinstance(node, ast.Assign) and _is_a_double(node.value, reader):
                for target in node.targets:
                    name = reader.dotted(target) if isinstance(target, ast.Attribute) else ""
                    if _comes_from(name, _HTTP_LIBRARIES | _SERVICE_LIBRARIES):
                        out.append(_Double(name, _between(node, code, lambda n, name=name: isinstance(n, ast.Assign) and any(
                            isinstance(t, ast.Attribute) and reader.dotted(t) == name for t in n.targets))))
    return out


#: A cell's code in the order it is written, each piece with its place.
_InOrder = list[tuple[tuple[int, int], ast.AST]]


def _in_order(cell: wc._Cell) -> _InOrder:
    placed = [((n.lineno, n.col_offset), n) for n in ast.walk(cell.tree) if isinstance(n, (ast.stmt, ast.expr))]
    return sorted(placed, key=lambda one: one[0])


def _between(start: ast.stmt | ast.expr, code: _InOrder, ends: Callable[[ast.AST], bool]) -> frozenset[int]:
    """What is written after `start` and before the next piece that `ends` it, of a cell's code in order."""
    first = bisect.bisect_left(code, (start.end_lineno or 0, start.end_col_offset or 0), key=lambda one: one[0])
    after = itertools.takewhile(lambda one: not ends(one[1]), itertools.islice(code, first, None))
    return frozenset(id(node) for _, node in after)


def _once_started(cell: wc._Cell, code: _InOrder, is_it: Callable[[ast.AST], bool]) -> frozenset[int] | None:
    """The code that runs while a double turned on by a call answers, `responses.start()` until `responses.stop()`; None where no
    call of what `is_it` says turns it on."""
    def calls(node: ast.AST, name: str) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == name and (
            name == "stopall" or is_it(node.func.value))

    starts = [call for call in cell.calls if calls(call, "start")]
    return _between(min(starts, key=lambda call: call.lineno), code, lambda n: calls(n, "stop") or calls(n, "stopall")) if starts else None


def _is_a_double(value: ast.expr, reader: wc._Reader) -> bool:
    """Whether a value set on a library's method stands in for it: a function or class of the cell, or a `Mock`."""
    if isinstance(value, ast.Name):
        if value.id in reader.functions or value.id in reader.classes:
            return True
        held = [b.value for b in reader.bindings_of(value.id, node=value) if b.how == "value"]
        return bool(held) and all(isinstance(v, (ast.Lambda, ast.Call)) and _is_a_double(v, reader) for v in held)
    return isinstance(value, ast.Lambda) or isinstance(value, ast.Call) and _DOUBLES.fullmatch(reader.dotted(value.func)) is not None


def _while(cell: wc._Cell, code: _InOrder, reader: wc._Reader, library: str) -> frozenset[int] | None:
    """The code of a cell that runs while a test library it imports answers: what its `with`s hold and the functions it
    decorates, what follows the call that turns it on, or none where the cell doesn't name it again. None for all of the cell,
    where it uses the library in another way."""

    def names_it(node: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and _comes_from(reader.import_of(n) or "", frozenset({library})) for n in ast.walk(node))

    def is_it(node: ast.AST) -> bool:
        held = [b.value for b in reader.bindings_of(node.id, node=node)] if isinstance(node, ast.Name) else []
        return names_it(node) or any(names_it(value) for value in held)

    held: set[int] = set()
    for node in ast.walk(cell.tree):
        if isinstance(node, (ast.With, ast.AsyncWith)) and any(names_it(item.context_expr) for item in node.items):
            held |= {id(n) for n in ast.walk(node)}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(names_it(d) for d in node.decorator_list):
            held |= {id(n) for n in ast.walk(node)}
    return frozenset(held) or (_once_started(cell, code, is_it) if names_it(cell.tree) else frozenset())


def _around(call: ast.Call, cell: wc._Cell, code: _InOrder) -> frozenset[int] | None:
    """The code that runs while a `patch(...)` holds: the `with` it opens, the function it decorates, or what follows its `start()`."""
    parent = cell.parents.get(call)
    if wc._last_name(call.func) == "setattr":
        return _between(call, code, lambda n: isinstance(n, ast.Call) and wc._last_name(n.func) == "undo")
    held = cell.parents.get(parent) if isinstance(parent, ast.withitem) else parent
    if isinstance(held, (ast.With, ast.AsyncWith)) or (
        isinstance(held, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and call in held.decorator_list
    ):
        return frozenset(id(n) for n in ast.walk(held))
    names = {t.id for t in parent.targets if isinstance(t, ast.Name)} if isinstance(parent, ast.Assign) else set()
    return _once_started(cell, code, lambda node: node is call or isinstance(node, ast.Name) and node.id in names)


def _patched(call: ast.Call, values: _Values) -> str:
    """What `patch("requests.post")`, `patch.object(stripe.Refund, "create")`
    or `monkeypatch.setattr(httpx, "post", fake)` puts a stand-in for; "" for
    a call that patches nothing, or something that sends nothing."""
    reader = values.reader
    # Never by the last name alone: `requests.patch(url)` sends.
    if _PATCHES.fullmatch(reader.dotted(call.func)) is None or not call.args:
        return ""
    first, second = call.args[0], call.args[1] if len(call.args) > 1 else None
    text = first.value if isinstance(first, ast.Constant) else reader.dotted(first)
    if not isinstance(first, ast.Constant) and isinstance(second, ast.Constant) and isinstance(second.value, str):
        library = values.library(first)
        text = f"{library or text}.{second.value}"
    named = isinstance(text, str) and re.fullmatch(r"[A-Za-z_][\w.]*", text) is not None
    return text if named and not _comes_from(text, _LOCAL_LIBRARIES | _PLAIN_BUILTINS) else ""


#: What puts a stand-in for something: `unittest.mock`'s `patch`, and pytest's `mocker` and `monkeypatch`.
_PATCHES = re.compile(r"((unittest\.)?mock\.|mocker\.)patch(\.object)?|(monkeypatch|mp)\.setattr")

#: Decorators that hand a function or class back as it is, and bases that call no method of it.
_PLAIN_DECORATORS = frozenset({
    "dataclass", "staticmethod", "classmethod", "property", "cached_property", "cache", "lru_cache", "wraps",
    "contextmanager", "asynccontextmanager", "abstractmethod", "override", "retry", "dataclass_transform",
})
_PLAIN_BASES = frozenset({"object", "ABC", "Protocol", "BaseModel", "Exception", "NamedTuple", "TypedDict", "Generic"})


def _is_plain(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether nothing but the cell's own calls runs a function, or a class's methods."""
    decorators = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
    bases = [b.value if isinstance(b, ast.Subscript) else b for b in node.bases] if isinstance(node, ast.ClassDef) else []
    return (all(wc._last_name(d) in _PLAIN_DECORATORS for d in decorators)
            and all(wc._last_name(b) in _PLAIN_BASES for b in bases))


def _never_called(cell: wc._Cell) -> set[int]:
    """The code inside each function the cell defines at its top level, and
    each method of a plain class there, that the cell never names, by node id.
    A decorator or a base may call what it is given (`_is_plain`), and Python
    itself calls a `__method__`."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    plain = [n for n in cell.tree.body if isinstance(n, ast.ClassDef) and _is_plain(n)]
    functions = [n for holder in (cell.tree, *plain) for n in holder.body
                 if isinstance(n, kinds) and _is_plain(n) and not n.name.startswith("__")]

    def names(nodes: Iterable[ast.AST]) -> set[str]:
        return {n.id if isinstance(n, ast.Name) else n.attr for n in nodes if isinstance(n, (ast.Name, ast.Attribute))}

    inside = {id(n) for f in functions for n in ast.walk(f)}
    reached = names(n for n in ast.walk(cell.tree) if id(n) not in inside)
    while more := {m for f in functions if f.name in reached for m in names(ast.walk(f))} - reached:
        reached |= more
    return {id(n) for f in functions if f.name not in reached for n in ast.walk(f)}


def _branch_not_taken(node: ast.AST, cell: wc._Cell, holds: Callable[[ast.expr], bool | None]) -> bool:
    """Whether `node` sits where the code surely doesn't go: under an `if` whose test `holds` knows, on the side
    not taken, or after such an `if` that returns, as in `if dry_run: return`."""
    inner, outer = node, cell.parents.get(node)
    while outer is not None:
        if isinstance(outer, (ast.If, ast.IfExp)) and inner is not outer.test:
            here = inner is outer.body if isinstance(outer, ast.IfExp) else any(inner is n for n in outer.body)
            if holds(outer.test) is (not here):
                return True
        for block in (getattr(outer, name, None) for name in ("body", "orelse", "finalbody")):
            if isinstance(block, list) and any(inner is n for n in block):
                for before in itertools.takewhile(lambda n: n is not inner, block):
                    if isinstance(before, ast.If) and (taken := holds(before.test)) is not None:
                        ran = before.body if taken else before.orelse
                        if ran and isinstance(ran[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                            return True
        if isinstance(outer, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return False
        inner, outer = outer, cell.parents.get(outer)
    return False


class _CellSends:
    """One read of a cell, or of a function in it, for what it sends."""

    def __init__(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
        project_root: Path | None, guarded: bool,
    ) -> None:
        self.reader = reader
        self.cell = cell
        self.guarded = guarded
        self.top = cell.tree if root is None else root
        self.report = report
        #: The call in the cell that a call the check makes up stands for, `requests.post(url)` for `pool.submit(requests.post, url)`.
        self.stands_for: dict[int, ast.AST] = {}
        self.kept_calls: list[ast.Call] = []
        self.values = reader.outside.values(reader) if isinstance(reader.outside, OutsideSends) else _Values(reader)
        self.files = _Files(reader, self.values, project_root=project_root)
        self.shell = _Shell(self.files, folders=self.files.folders)
        #: The calls that `write_check` lists itself. It reads a function's body once, and not with what each call of it passes.
        self.listed: frozenset[int] = frozenset()
        #: Where this code starts programs whose commands were read whole.
        self.launches: list[wc.CheckedLaunch] = []
        #: Each call of an installed library that sends nothing the check lists, with whether it is known to only read.
        self.judged: list[tuple[wc.CheckedRead, bool]] = []

    def all(self) -> Iterator[OutsideSend]:
        decorators = {id(d) for n in ast.walk(self.top)
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for d in n.decorator_list}
        self.listed = frozenset(id(n) for n in ast.walk(self.top) if isinstance(n, ast.Call)
                                and wc._call_write_kind(n, self.reader, commits=self.commits) is not None)
        # What the project's own functions send is asked once their code is written out (`OutsideSends.with_project`).
        linked = (_reading.get() or _Reading()).linked
        loaded = [] if linked is None else list(dict.fromkeys([*linked.loaded, *self.files.loaded()]))
        unused = _never_called(self.cell) if self.guarded and self.top is self.cell.tree else set()
        for node in ast.walk(self.top):
            if id(node) in unused:
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield from self.imported(node)
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
                yield from self.at_each_call(node, functools.partial(self.stored, node))
            if not isinstance(node, ast.Call) or id(node) in decorators:
                continue
            yield from self.at_each_call(node, functools.partial(self.one_call, node, loaded))

    def one_call(self, node: ast.Call, loaded: Sequence[tuple[Loaded, bool]]) -> list[OutsideSend]:
        """What one call sends, with what it hands a function that sends, as `pool.map(requests.post, urls)` does."""
        if self.never_reached(node):
            return []
        verb = self.asks_in_place(node)
        if verb is not None:
            return [self.made(node, route="script", action=verb or "request", target=file.path, parts=self.values.parts(node))
                    for file, _ in loaded if file.text is not None and self.files.answer_sends(file.path, file.text, verb)][:1]
        out: list[OutsideSend] = []
        for call in self.as_called(node):
            out += self.sent_by(call, loaded)
        for call in self.handed_on(node):
            out += self.sent_by(call, loaded)
        return list(dict.fromkeys(out))

    def sent_by(self, node: ast.Call, loaded: Sequence[tuple[Loaded, bool]]) -> list[OutsideSend]:
        requests = self.requests(node)
        if self.is_answered(node):
            return []
        if requests is not None:
            return [] if self.only_prepared(node) else requests
        out = list(self.other_call(node))
        if not out and (reads := self.reads_only(node)) is not None:
            at = self.made(node, route="library", action="")
            self.judged.append((wc.CheckedRead(line=at.line, end_line=at.end_line or at.line, library=at.library), reads))
        handed = [a for a in (*node.args, *(k.value for k in node.keywords)) if isinstance(a, (ast.Name, ast.Attribute))]
        files = [send for a in (node.func, *(handed if loaded else ())) for send in self.file_function(node, a, loaded)]
        # A client that a project module makes is known by its library only where the module is written out.
        known = {(s.route, s.action, s.line) for s in files if s.library}
        return [*(s for s in out if s.library or (s.route, s.action, s.line) not in known), *files]

    def never_reached(self, node: ast.AST) -> bool:
        """Whether the code surely goes past `node`: under a `DRY_RUN = True` the step sets, or in a function called with its dry run on."""
        return self.guarded and _branch_not_taken(node, self.reader.cell_of(node), self.truth)

    def truth(self, test: ast.expr) -> bool | None:
        """What a condition surely is, by the values the code writes out; None when it may be either."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self.truth(test.operand)
            return None if inner is None else not inner
        if isinstance(test, ast.BoolOp):
            parts = [self.truth(value) for value in test.values]
            ends = isinstance(test.op, ast.Or)
            return ends if ends in parts else None if None in parts else not ends
        held = test
        if isinstance(test, ast.Name) and (self.reader.argument_of(test) is not None or not any(
            b.conditional for b in self.reader.bindings_of(test.id, node=test)
        )):
            held = self.values.one(test)
        return held.value if isinstance(held, ast.Constant) and isinstance(held.value, bool) else None

    def as_called(self, node: ast.Call) -> list[ast.Call]:
        """A call by each method its name may hold, `fn = s.post if new else s.patch` and then `fn(url)`, or that `getattr` gives it by
        a name the code writes out; else the call itself."""
        out: list[ast.Call] = []
        for func in self.callees(node.func) or [node.func]:
            made = node if func is node.func else self.stand_in(node, func=func, args=node.args, keywords=node.keywords)
            held, name, args, keywords = self.picked_method(made) or (None, None, [], [])
            names = [end.value for end in self.values.ends(name) if isinstance(end, ast.Constant)] if name is not None else []
            if held is None or not names or not all(isinstance(n, str) and n.isidentifier() and n not in wc._ROUTINE_CALLS for n in names):
                out.append(made)
            else:
                methods = [ast.copy_location(ast.Attribute(held, n, ast.Load()), node) for n in names]
                out += [self.stand_in(node, func=method, args=args, keywords=keywords) for method in methods]
        return out

    def picked_method(self, node: ast.Call) -> tuple[ast.expr, ast.expr, list[ast.expr], list[ast.keyword]] | None:
        """The object, the method's name, and what the method is handed, for a call of `getattr(client, name)` or `methodcaller(name)`."""
        func = node.func
        picks = self.reader.dotted(func.func) if isinstance(func, ast.Call) else ""
        if picks == "getattr" and len(func.args) > 1:
            return func.args[0], func.args[1], node.args, node.keywords
        if picks == "operator.methodcaller" and func.args and node.args:
            return node.args[0], func.args[0], func.args[1:], func.keywords
        return None

    def stand_in(self, node: ast.AST, *, func: ast.expr, args: Sequence[ast.expr], keywords: Sequence[ast.keyword]) -> ast.Call:
        made = ast.copy_location(ast.Call(func=func, args=list(args), keywords=list(keywords)), node)
        # Kept whole, so the id of the made-up call stays its own.
        self.stands_for[id(made)] = node
        self.kept_calls.append(made)
        return made

    def callees(self, func: ast.expr, *, depth: int = 0) -> list[ast.expr]:
        """The methods that a name, an entry of a dict or a part of `self` holds, for a call of it; empty for any other callee."""
        if depth > 4 or isinstance(func, ast.Call) or isinstance(func, ast.Name) and (
            self.reader.import_of(func) is not None or func.id in self.reader.functions
        ):
            return []
        out: list[ast.expr] = []
        for value in self.values.held(func):
            picks = isinstance(value, ast.Call) and self.reader.dotted(value.func) in ("getattr", "operator.methodcaller")
            if picks or isinstance(value, ast.Attribute) or isinstance(value, ast.Name) and self.reader.import_of(value) is not None:
                out.append(value)
            elif isinstance(value, (ast.Name, ast.IfExp, ast.Subscript)):
                out += self.callees(value, depth=depth + 1)
        return out

    def handed_on(self, node: ast.Call) -> Iterator[ast.Call]:
        """The calls that `node` has something else make, of each method it is handed: `pool.submit(s.post, url, json=body)`
        or `pool.map(coll.insert_one, docs)`."""
        if self.reader.pad_callables(node=node.func) and isinstance(node.func, ast.Name):
            return  # The pad's own function is read with what it is handed.
        given = [*node.args, *(k.value for k in node.keywords if k.arg in ("target", "func", "function", "callback"))]
        for i, arg in enumerate(given):
            if not isinstance(arg, (ast.Attribute, ast.Name)):
                continue
            named = [arg] if isinstance(arg, ast.Attribute) or self.reader.import_of(arg) is not None else self.callees(arg)
            for func in named:
                verb = wc._last_name(func)
                if isinstance(func, ast.Call) or not self.hands_a_method(func, verb):
                    continue
                runner = wc._last_name(node.func)
                if runner in ("partialmethod", "wraps", "update_wrapper"):
                    continue  # They make a function of it, and call nothing.
                takes = runner in _CALLS_WITH_THE_REST
                if not takes and runner not in _CALLS_FOR_EACH and not _comes_from(self.values.library(func), _HTTP_LIBRARIES):
                    continue  # `print(cur.rowcount)` is handed a value.
                for args, keywords in self.handed_with(node, node.args[i + 1:], takes=takes):
                    yield self.stand_in(node, func=func, args=args, keywords=keywords)

    def handed_with(self, node: ast.Call, after: list[ast.expr], *, takes: bool) -> Iterator[tuple[list[ast.expr], list[ast.keyword]]]:
        """What a call hands the method it has something else make: what follows the method, a thread's own `args` and `kwargs`,
        or, for `pool.map(f, items)`, each of the items the code writes out."""
        if takes:
            given, named = self.values.unwrap(wc._keyword(node, "args")), self.values.unwrap(wc._keyword(node, "kwargs"))
            if wc._last_name(node.func) == "apply" and after:
                given, named = self.values.unwrap(after[0]), self.values.unwrap(after[1]) if len(after) > 1 else None
            args = list(given.elts) if isinstance(given, (ast.Tuple, ast.List)) else [] if given is not None else after
            keywords = [k for k in node.keywords if k.arg not in ("max_retries", "timeout", "args", "kwargs", "target", "func")]
            if isinstance(named, ast.Dict):
                keywords += [ast.keyword(arg=k.value, value=v) for k, v in zip(named.keys, named.values, strict=True)
                             if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            yield args, keywords
            return
        items = self.values.unwrap(after[0]) if after else None
        held = items.elts if isinstance(items, (ast.List, ast.Tuple, ast.Set)) and 0 < len(items.elts) <= _CALL_SITES else []
        many = wc._last_name(node.func).startswith("starmap")
        yield from ((list(one.elts) if many and isinstance(one, (ast.Tuple, ast.List)) else [one], []) for one in held)
        if not held:
            yield [], []

    def hands_a_method(self, func: ast.expr, verb: str) -> bool:
        """Whether what a call is handed is a library's method that may send, not data that a method's name also fits."""
        full = self.reader.dotted(func)
        library = full if isinstance(func, ast.Name) else self.values.library(func)
        if not library or verb[:1].isupper():
            return False
        if full in wc._LAUNCHERS:
            return True  # `pool.submit(subprocess.run, ["gh", "issue", "close", "1"])`
        if _comes_from(library, _HTTP_LIBRARIES):
            return verb in _SENDING_VERBS
        if isinstance(func, ast.Name):
            return False
        client = self.values.client(func.value)
        return bool(client) and CLIENT_READS[client].fullmatch(verb) is None or (
            _comes_from(library, _SERVICE_LIBRARIES) and _name_verdict(verb) == "write" and verb not in _CONTAINER_METHODS)

    def is_answered(self, node: ast.Call) -> bool:
        """Whether a test double answers a call in this process."""
        return self.guarded and bool(self.values.doubles) and (
            self.values.made_over(node.func, _MOCK_TRANSPORTS) or _answered(node, self.values, at=self.of(node)))

    def stands_in_for(self, double: _Double, function: Sequence[str], node: ast.Call) -> bool:
        """Whether a test double answers what a project's own function sends: it is on where the function is called, and it
        takes the function's place or a library's that sends."""
        at = self.of(node)
        if double.inside is not None and id(at) not in double.inside and not _runs_only_in(at, self.reader, double.inside):
            return False
        parts = double.answers.split(".")
        return double.answers in _MOCK_TRANSPORTS or _comes_from(double.answers, _MOCKS) or parts[-1] == function[-1] or any(
            _comes_from(".".join(parts[i:]), _HTTP_LIBRARIES | _SERVICE_LIBRARIES) for i in range(len(parts)))

    def of(self, node: ast.AST) -> Any:
        """The call of the cell itself, for one the check made up."""
        return self.stands_for.get(id(node), node)

    def stored(self, node: ast.Assign | ast.AugAssign | ast.Delete) -> list[OutsideSend]:
        """What an assignment to an item of a client sends: `r["k"] = v` and `del r["k"]` on Redis."""
        targets = [node.target] if isinstance(node, ast.AugAssign) else node.targets
        for target in targets:
            if isinstance(target, ast.Subscript) and self.values.client(target.value) == "redis" and not self.values.made_here(target.value):
                parts = () if isinstance(node, ast.Delete) else (self.values.part("value", node.value),)
                return [self.made(node, route="database", action="delete" if isinstance(node, ast.Delete) else "set", target="redis",
                                  parts=(self.values.part("key", target.slice), *parts))]
        return []

    def at_each_call(self, inside: ast.AST, read: Callable[[], list[OutsideSend]], *, depth: int = 0) -> list[OutsideSend]:
        """What `read` finds in a function's body, read again with what each
        call of that function passes when it finds something:
        `ask("query { me { id } }")` only reads, whatever `ask` posts."""
        found = read()
        called = self.calls_into(inside) if found and depth < _CALL_LEVELS else None
        if called is None:
            return found
        function, sites = called
        each: list[tuple[ast.Call, list[OutsideSend]]] = []
        for site, bound in sites:
            with self.reader.calling(function, site, bound=bound):
                each.append((site, self.at_each_call(site, read, depth=depth + 1)))
        reading = _reading.get() or _Reading()
        if reading.alone and self.reader.cell_of(inside) is self.cell and all(self.reader.cell_of(site) is self.cell for site, _ in each):
            here = {send.line for send in found}
            if any(not sends or any(s.line not in here for s in sends) for _, sends in each):
                # It sends only for some calls, so those calls are what sends.
                reading.shared.setdefault(getattr(inside, "lineno", 0), set()).update(site.lineno for site, _ in each)
                each = [(site, [s.model_copy(update={"line": site.lineno, "end_line": site.end_lineno or site.lineno}) if s.line in here else s for s in sends]) for site, sends in each]
        return list(dict.fromkeys(send for _, sends in each for send in sends))

    def calls_into(
        self, inside: ast.AST,
    ) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[tuple[ast.Call, ast.AST | None]]] | None:
        """The function `inside` is in, with each call of it and the object a
        method is called on. None when it is in none, when nothing calls it, or
        when the code hands the function itself on, whose calls can't be seen."""
        parents = self.reader.cell_of(inside).parents
        function = parents.get(inside)
        while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = parents.get(function)
        if function is None or self.reader.given(function, next((a.arg for a in function.args.args), "")):
            return None
        method = isinstance(parents.get(function), ast.ClassDef)
        static = any(isinstance(d, ast.Name) and d.id in ("staticmethod", "property") for d in function.decorator_list)
        sites: list[tuple[ast.Call, ast.AST | None]] = []
        for cell in self.reader.cells:
            for name in ast.walk(cell.tree):
                held = name.attr if method and isinstance(name, ast.Attribute) else (
                    name.id if not method and isinstance(name, ast.Name) else None)
                if held != function.name or not isinstance(getattr(name, "ctx", None), ast.Load):
                    continue
                site = cell.parents.get(name)
                if not isinstance(site, ast.Call) or site.func is not name:
                    return None
                sites.append((site, name.value if isinstance(name, ast.Attribute) and not static else None))
        # A function that calls itself again, as after a 429, does so with what its first call began.
        within = {id(n) for n in ast.walk(function)}
        sites = [found for found in sites if id(found[0]) not in within] or sites
        return (function, sites) if 0 < len(sites) <= _CALL_SITES else None

    def made(
        self, node: ast.AST, *, route: SendRoute, action: str, target: str = "", parts: Iterable[SentPart] = (),
        note: str = "", named: str = "",
    ) -> OutsideSend:
        report, cell, call, parts = self.report, self.cell, node, tuple(parts)
        if not note and route not in ("script", "program") and any(not part.shown for part in parts) and (held := self.held_by_project(node)):
            note, named = "The code that does it is {}, which this card doesn't show.", held
        node = self.of(node)
        return OutsideSend(
            route=route, action=action, target=target, parts=parts, note=note, named=scrub_output(named),
            call=report.call if report else scrub_output(cell.source(node)),
            line=report.line if report else cell.host_line or getattr(node, "lineno", 0),
            end_line=(report.line if report else cell.host_line) or getattr(node, "end_lineno", 0) or 0,
            library=self.library_of(call),
            script=report.script if report else cell.script,
        )

    def held_by_project(self, node: ast.AST) -> str:
        """The project's function or class that holds `node` (`shop.cancel`), where the check wrote it out; "" for the step's own code."""
        linked = (_reading.get() or _Reading()).linked
        if linked is None or (cell := self.reader.cell_of(node)).code not in linked.made:
            return ""
        while (above := cell.parents.get(node)) is not None and above is not cell.tree:
            node = above
        return linked.names.get(getattr(node, "name", ""), "")

    def library_of(self, node: ast.AST) -> str:
        """The installed library whose method `node` calls; "" for none."""
        library = self.values.library(node.func) if isinstance(node, ast.Call) else ""
        return "" if self.is_the_projects(library) else library

    def is_the_projects(self, name: str) -> bool:
        """Whether a dotted name is one of the project's own modules, or something in one. A folder of modules needs no `__init__.py`."""
        parts = name.split(".")
        return any(self.files.imported_by(ast.Import([ast.alias(".".join(parts[:i]))]), "") for i in range(1, len(parts) + 1))

    # HTTP

    def requests(self, node: ast.Call) -> list[OutsideSend] | None:
        """The requests `node` sends that aren't known to only read; None when it is no request."""
        out: list[OutsideSend] = []
        seen = False
        for call in self.spread_out(node):
            request = wc._http_call(call, self.reader) or self.client_request(call)
            if request is not None:
                seen = True
                out += self.request_sends(node, call, request)
        return list(dict.fromkeys(out)) if seen else None

    def spread_out(self, node: ast.Call) -> list[ast.Call]:
        """A call with its `**settings` written out, once for each set of them the code holds: `requests.request(**job)` in
        `for job in jobs`. The call itself where it has none, or where the check can't read them."""
        spread = next((k.value for k in node.keywords if k.arg is None), None)
        if spread is None:
            return [node]
        held: list[ast.AST] = [spread]
        if isinstance(spread, ast.Name) and self.reader.argument_of(spread) is None:
            if any(binding.how in ("element", "unpacked") for binding in self.reader.bindings_of(spread.id, node=spread)):
                held = list(self.values.held(spread)) or held
        read = [self.values.fields(value) for value in held]
        if any(fields is None for fields in read):
            return [node]
        plain = [k for k in node.keywords if k.arg is not None]
        return [self.stand_in(self.of(node), func=node.func, args=node.args, keywords=[
            *plain, *(ast.keyword(arg=name, value=value) for name, value in (fields or {}).items() if isinstance(value, ast.expr))])
            for fields in read]

    def request_sends(self, node: ast.Call, call: ast.Call, request: wc._HttpCall) -> list[OutsideSend]:
        """The requests one call makes that may change something: one for each method the code may pick."""
        reader, values = self.reader, self.values
        # `self.endpoint` is read where the class sets it.
        given = values.one(request.url) if isinstance(request.url, ast.Attribute) else request.url
        url = reader.hole(None) if given is None else wc._url_text(given, reader)
        if request.base is not None and not (wc._URL_SCHEME.match(url) or wc._HOLE_MARK.match(url)):
            url = f"{wc._url_text(request.base, reader).rstrip('/')}/{url.lstrip('/')}"
        methods = [request.method] if isinstance(request.method, str) else wc._http_methods(request.method, reader)
        if isinstance(methods, wc._Unknown) or not methods:
            methods = ["?"]
        named = {k.arg: k.value for k in call.keywords}
        method_first = wc._last_name(call.func) in wc._HTTP_ANY_VERB | {"build_request"}
        at = 2 if method_first else 1
        body = next((named[key] for key in ("json", "data", "content", "body", "fields") if key in named), None)
        if body is None and len(call.args) > at:
            body = call.args[at]
        address = _plain(url)
        if not re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", address):
            # The code picks the host, and any base path, when it runs.
            address = "https://" + (address if address.startswith(HOLE) else f"{HOLE}/{address.lstrip('/')}")
        params = values.query(named.get("params"))
        asked = f"{address}{'&' if '?' in address else '?'}{params}" if params else address
        model = values.built_on_model_address(request.url) or values.built_on_model_address(request.base)
        skip = {f"argument {i + 1}" for i in range(at)}
        target = wc._scrub(reader.show_holes(url))
        if target == "{...}":
            # `request(**job)` and `map(session.delete, urls)`: the card says what holds the address.
            holds = [k.value for k in call.keywords if k.arg is None] or node.args[1:]
            target = "{" + scrub_output(ast.unparse(holds[0]))[:_PIECE_CHARS] + "}" if holds else ""
        return [
            self.made(node, route="http", action="a request" if method == "?" else method,
                      target=target, parts=values.parts(call, skip=skip))
            for method in dict.fromkeys(methods)
            if not request_only_reads(method, asked, body=values.body(body), text=values.text(body),
                                      model_provider=model, operation=self.aws_operation(named.get("headers")))
        ]

    def only_prepared(self, node: ast.Call) -> bool:
        """Whether `node` makes a request nothing in the cell sends: `requests.Request(...)` with no `.send(...)`."""
        makes = self.reader.dotted(node.func) in _PREPARES or wc._last_name(node.func) == "build_request"
        return self.guarded and makes and not any(
            wc._last_name(call.func) == "send" for cell in self.reader.checked for call in cell.calls
        )

    def aws_operation(self, headers: ast.AST | None) -> str | None:
        held = self.values.fields(headers) or {}
        return next((self.values.text(v) for name, v in held.items() if name.lower() == "x-amz-target"), None)

    def asks_in_place(self, node: ast.Call) -> str | None:
        """The verb of a request a test client makes to an app in this
        process, `TestClient(app).post("/pay")`, "" where the code picks it,
        or None for any other call. The app's own functions do what it does."""
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in (*wc._HTTP_VERBS, "request", "open"):
            return None
        client = node.func.value
        if not (_TEST_CLIENTS & set(self.values.library(client).split(".")) or self.values.goes_through(client, _TEST_CLIENTS)
                or self.values.made_over(client, _APP_TRANSPORTS)):
            return None
        if node.func.attr not in ("request", "open"):
            return node.func.attr
        method = node.args[0] if node.func.attr == "request" and node.args else wc._keyword(node, "method")
        return (self.values.text(method) or "").lower().replace(HOLE, "") if method is not None else ""

    def client_request(self, node: ast.Call) -> wc._HttpCall | None:
        """A request through a client `write_check` doesn't know, by its shape:
        `session.post("https://...")` or `client.request("POST", path, json=body)`."""
        opened = self.opened_request(node)
        if opened is not None:
            return opened
        full = self.reader.dotted(node.func)
        if full in ("anton.minds_client.minds_request", "anton.minds_client.minds_request_with_status"):
            return wc._HttpCall(method=wc._keyword(node, "method") or "GET", url=wc._target_arg(node, keywords=("url",)))
        if full in _ASKS_BY_METHOD or isinstance(node.func, ast.Attribute) and node.func.attr in ("request", "build_request") and (
            _comes_from(self.values.library(node.func.value), _HTTP_LIBRARIES)
        ):
            method = node.args[0] if node.args else wc._keyword(node, "method")
            url = node.args[1] if len(node.args) > 1 else wc._keyword(node, "url")
            # With neither written out, as in `requests.request(**job)`, the code picks both as it runs.
            return wc._HttpCall(method=ast.Constant(None) if method is None else method, url=url)
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in (*_SENDING_VERBS, "urlopen"):
            return None
        verb = node.func.attr
        library = self.values.library(node.func.value)
        if _comes_from(library, _SERVER_LIBRARIES | _LOCAL_LIBRARIES):
            return None
        method_first = verb in ("request", "urlopen")
        method = (node.args[0] if node.args else wc._keyword(node, "method")) if method_first else verb.upper()
        url = node.args[int(method_first)] if len(node.args) > int(method_first) else wc._keyword(node, "url")
        # `post(**job)`, or `pool.map(httpx.post, urls)`, which `handed_on` reads as a call with nothing in it.
        filled = any(k.arg is None for k in node.keywords) or not node.args
        if url is None and _comes_from(library, _HTTP_LIBRARIES) and filled and method is not None:
            return wc._HttpCall(method=method, url=None)
        if method is None or url is None:
            return None
        carries = {k.arg for k in node.keywords} & {"json", "content"} and verb != "delete"
        if not (_comes_from(library, _HTTP_LIBRARIES) or carries or self.looks_like_an_address(url)):
            return None
        return wc._HttpCall(method=method, url=url)

    def opened_request(self, node: ast.Call) -> wc._HttpCall | None:
        """What `urlopen(request, data=body)` or `build_opener().open(url, data=body)` sends, by what the code puts on the request
        after it is made: `request.data = body`, `request.method = "PUT"` or its own `get_method`."""
        full, last = self.reader.dotted(node.func), wc._last_name(node.func)
        opener = last == "open" and self.values.library(node.func).startswith("urllib.request")
        if not (full == "urllib.request.urlopen" or opener) or not node.args:
            return None
        made = self.values.one(node.args[0])
        asked = isinstance(made, ast.Call) and self.reader.dotted(made.func) == "urllib.request.Request"
        data = wc._given(node.args[1] if len(node.args) > 1 else wc._keyword(node, "data"))
        if not asked:
            return wc._HttpCall(method="GET" if data is None else "POST", url=node.args[0]) if opener else None
        later = {name: self.values.set_later(node.args[0], name) for name in ("method", "get_method", "data")}
        if data is None and not any(later.values()):
            return None  # The request is read where it is made.
        asks = later["get_method"]
        method = asks.body if isinstance(asks, ast.Lambda) else asks or later["method"] or wc._keyword(made, "method")
        sent = data or later["data"] or wc._given(made.args[1] if len(made.args) > 1 else wc._keyword(made, "data"))
        return wc._HttpCall(method=method or ("GET" if sent is None else "POST"), url=wc._target_arg(made, keywords=("url",)))

    def looks_like_an_address(self, node: ast.AST) -> bool:
        text = _plain(wc._url_text(node, self.reader))
        return re.match(rf"https?://|/|{HOLE}/", text) is not None or text.startswith(HOLE) and "/" in text

    # Everything else

    def other_call(self, node: ast.Call) -> Iterator[OutsideSend]:
        reader, values = self.reader, self.values
        full = reader.dotted(node.func)
        last = wc._last_name(node.func)
        if full in wc._LAUNCHERS or last in _LAUNCH_NAMES:
            yield from self.programs(node, full, last)
            return
        words = self.words_of(node, last)
        if words is not None:
            yield from self.programs_named(node, words)
            return
        written = self.remote_file(node, last)
        if written is not None:
            yield self.made(node, route="remote_file", action=last, target=wc._scrub(written), parts=values.parts(node))
            return
        if last in ("to_gbq", "write_database"):
            to = node.args[1] if len(node.args) > 1 else wc._keyword(node, "connection")
            if last == "to_gbq" or not values.takes_here(to):
                yield self.made(node, route="database", action=last, parts=values.parts(node))
            return
        if values.stays_here(node):
            return
        head = _call_chain(node)[0]
        imported = isinstance(head, ast.Name) and reader.import_of(head) is not None
        library = full if full and imported else values.library(node.func)
        if values.told_nowhere(library):
            return
        if last in _MAIL_METHODS and not _comes_from(library, _SERVICE_LIBRARIES - _MAIL_LIBRARIES):
            yield self.made(node, route="mail", action="email", parts=values.parts(node))
            return
        if last in _LOG_CALLS and self.logs_to and (library or "logging").startswith("logging") and isinstance(node.func, ast.Attribute):
            yield self.made(node, route="socket", action=f"log {last}", target=self.logs_to, parts=values.parts(node))
            return
        if last in ("execute", "execute_async", "subscribe") and library.startswith("gql."):
            document = values.one(node.args[0]) if node.args else None
            text = values.text(document.args[0]) if isinstance(document, ast.Call) and document.args else None
            if text is None or not graphql_only_reads(text):
                yield self.made(node, route="http", action="GraphQL", parts=values.parts(node))
            return
        if last in _TABLE_WRITERS:
            yield self.made(node, route="database", action=last, parts=values.parts(node))
            return
        judged = self.client_call(node, last)
        if judged is not None:
            yield from judged
            return
        if last in _SQL_RUNNERS and isinstance(node.func, ast.Attribute) and self.statement_of(node) is not None:
            handled = self.unread_sql(node, last)
            if handled is not None:
                yield from handled
                return
        if self.sends_a_message(node, last, library):
            address = self.opened_address(node.func)
            if not names_this_computer(address):
                yield self.made(node, route="socket", action=last, target=address, parts=values.parts(node))
            return
        if library.split(".")[0] in _SOCKET_LIBRARIES or full in _OPENS_CONNECTION:
            if (last in ("send", "sendall", "sendto") or last.startswith("send_")) and not self.only_connects_here or (
                full in _OPENS_CONNECTION or last in ("connect", "connect_ex", "create_connection")
            ) and self.writes_to_a_socket and not self.connects_here(node):
                opens = full in _OPENS_CONNECTION or last in ("connect", "connect_ex", "create_connection")
                yield self.made(node, route="socket", action=last, target="" if opens else self.opened_address(node.func),
                                parts=values.parts(node))
            return
        if _comes_from(library, _BROWSER_LIBRARIES):
            if last in _BROWSER_ACTIONS and not self.browses_this_computer():
                yield self.made(node, route="library", action=f"browser {last}", parts=values.parts(node))
            return
        yield from self.library_call(node, last, library)

    # Clients judged by their calls (`known_clients`)

    def client_call(self, node: ast.Call, last: str) -> list[OutsideSend] | None:
        """What a call of a client the guard lets through sends: each of its methods is a read of `CLIENT_READS`, takes a
        statement that says, or asks. None for a call of anything else, the rows a client gave back included."""
        func, values = node.func, self.values
        if (picked := self.picked_method(node)) is not None and (client := values.client(picked[0])):
            # The code picks the method as it runs, so nothing says that it only reads.
            return [] if values.made_here(picked[0]) else [self.client_send(node, "getattr", client, receiver=picked[0])]
        if not isinstance(func, (ast.Attribute, ast.Name)):
            return None
        root, _ = _call_chain(func)
        full = self.reader.dotted(func) if isinstance(root, ast.Name) and self.reader.import_of(root) and not list(_chain_calls(func)) else ""
        module = client_named(full)
        if module:
            return self.client_function(node, last, module, full)
        client = values.client(func.value) if isinstance(func, ast.Attribute) else ""
        if not client:
            # The rows a client gave back, whose methods change them here.
            return [] if isinstance(func, ast.Attribute) and client_named(values.library(func.value)) else None
        assert isinstance(func, ast.Attribute)
        if id(node) in self.listed:
            return []
        if CLIENT_STATEMENTS.get(client, _NEVER).fullmatch(last):
            return self.client_statement(node, last, client)
        named = [last]
        if client in _NAMES_ITS_PARTS and isinstance(func.value, ast.Attribute) and values.client(func.value.value):
            named = [f"{func.value.attr}.{last}"]  # `es.indices.close(...)` is another method than `es.close()`.
        if last == "close" and named == [last] or any(CLIENT_READS[client].fullmatch(name) for name in named):
            return []
        if last == "queue_declare" and isinstance(passive := wc._keyword(node, "passive"), ast.Constant) and passive.value is True:
            return []  # It only asks whether the queue is there.
        return [self.client_send(node, named[0], client)]

    def client_send(self, node: ast.Call, action: str, client: str, *, receiver: ast.expr | None = None, **more: Any) -> OutsideSend:
        route: SendRoute = "database" if _comes_from(client, _DATABASE_LIBRARIES) else "library"
        return self.made(node, route=route, action=action, target=self.values.library(receiver or node.func) or client,
                         parts=self.values.parts(node), **more)

    def client_function(self, node: ast.Call, last: str, client: str, full: str) -> list[OutsideSend]:
        """What a function of a client's own module sends, `elasticsearch.helpers.bulk(es, rows)`: most make the client or its settings."""
        if last in ("execute_values", "execute_batch", "execute_concurrent", "execute_concurrent_with_args"):
            return self.statement(node, node.args[1] if len(node.args) > 1 else wc._keyword(node, "sql"))
        acts = _name_verdict(last) == "write" or last in ("reindex", "streaming_bulk", "parallel_bulk")
        if last[:1].isupper() or not acts or CLIENT_READS[client].fullmatch(last):
            return []
        return [self.client_send(node, last, client)]

    def client_statement(self, node: ast.Call, last: str, client: str) -> list[OutsideSend]:
        """What a method that takes a statement sends, by the statement: SQL, Cypher, or a server's own command."""
        values = self.values
        given = self.statement_of(node)
        text = values.text(given)
        sends = [self.client_send(node, last, client)]
        if client in ("imaplib", "ftplib"):
            words = (text or "").split()
            return [] if words and _COMMANDS_THAT_READ[client].fullmatch(words[0].upper()) else sends
        if client == "paramiko":
            if last != "exec_command":
                return sends if self.opens_to_write(node) else []
            return [] if text is not None and HOLE not in text and looks_only(text, sql_reads=_sql_reads) else sends
        if client in ("pymongo", "motor"):
            if last == "aggregate":
                return sends if self.pipeline_writes(node) else []
            fields = values.fields(given)
            name = next(iter(fields), "") if fields else text or ""
            return [] if _MONGO_COMMANDS_THAT_READ.fullmatch(name) else sends
        if client == "redis":
            command = (text or "").split()[:1]
            return [] if command and CLIENT_READS["redis"].fullmatch(command[0].lower()) else sends
        if client == "neo4j":
            return [] if text is not None and _cypher_reads(text) else [
                self.made(node, route="database", action="Cypher", parts=values.parts(node))]
        if client == "google.cloud.bigquery":
            if _is_dry_query(node, values):
                return []
            kept = values.setting(wc._keyword(node, "job_config"), "destination")
            if kept is not None and not (isinstance(kept, ast.Constant) and kept.value is None):
                return [self.client_send(node, last, client, note="It keeps the answer in a table.")]
        return self.statement(node, given)

    def statement_of(self, node: ast.Call) -> ast.expr | None:
        named = next((k.value for k in node.keywords if k.arg in wc._STATEMENT_KEYWORDS | {"stmt", "command", "query_", "cmd"}), None)
        return node.args[0] if node.args else named

    def statement(self, node: ast.Call, given: ast.expr | None) -> list[OutsideSend]:
        """The send of a statement a server is handed, unless it is known to only read, or `write_check` quotes it."""
        given = self.prepared(given)
        if given is None:
            return []
        if not self.sql_is_read(given):
            return [self.made(node, route="database", action="SQL", parts=(self.values.part("statement", given),))]
        text = self.values.text(given)
        if text is None or only_reads(_with_holes(text)):
            return []
        seen = wc._sql_text(self.values.one(given), self.reader)
        quoted = wc._last_name(node.func) in wc._EXECUTE | wc._READ_SQL and self.of(node) is node
        if seen is not None and changing_statements(seen, prose=not quoted):
            return []
        part = self.values.part("statement", given)
        if not part.shown:
            part = part.model_copy(update={"text": self.values.shown_text(given)})
        return [self.made(node, route="database", action="SQL", parts=(part,))]

    def prepared(self, given: ast.expr | None) -> ast.expr | None:
        """The text a prepared statement was made from: `session.prepare("select ...")`, `prepared.bind(row)`."""
        for _ in range(4):
            made = self.values.one(given) if given is not None else None
            if not isinstance(made, ast.Call) or wc._last_name(made.func) not in ("prepare", "bind", "SimpleStatement", "BoundStatement"):
                break
            given = made.func.value if wc._last_name(made.func) == "bind" and isinstance(made.func, ast.Attribute) else (
                made.args[0] if made.args else given)
        return given

    def pipeline_writes(self, node: ast.Call) -> bool:
        """Whether an aggregation keeps what it finds, by `$out` or `$merge`, in the call or where the code puts the pipeline together."""
        given = self.values.one(node.args[0]) if node.args else wc._keyword(node, "pipeline")
        places = [given] if isinstance(given, (ast.List, ast.Tuple)) and not isinstance(node.args[0] if node.args else None, ast.Name) else [
            c.tree for c in self.reader.checked] + ([given] if given is not None else [])
        return any(isinstance(n, ast.Constant) and n.value in ("$out", "$merge") for place in places for n in ast.walk(place))

    def opens_to_write(self, node: ast.Call) -> bool:
        """Whether a file on another computer is opened to be written: `open(path, "w")`, or in a mode the code picks."""
        mode = node.args[1] if len(node.args) > 1 else wc._keyword(node, "mode")
        text = "r" if mode is None else self.values.text(mode)
        return text is None or HOLE in text or re.search(r"[wax+]", text) is not None

    def sends_a_message(self, node: ast.Call, last: str, library: str) -> bool:
        """Whether a call sends a message over a web socket an HTTP library opened: `ws.send_json(...)`."""
        return last.startswith("send") and isinstance(node.func, ast.Attribute) and (
            _comes_from(library, _HTTP_LIBRARIES | {"httpx_ws", "curl_cffi"})
            and (library.startswith("httpx_ws") or self.values.goes_through(node.func.value, _OPENS_WEB_SOCKETS)))

    def opened_address(self, node: ast.AST, *, depth: int = 0) -> str:
        """The address a connection was opened to, for the card; "" where the code doesn't say."""
        for call in _chain_calls(node):
            if wc._last_name(call.func) in _OPENS_WEB_SOCKETS | {"connect", "create_connection"}:
                texts = [self.values.shown_text(a) for a in call.args if (t := self.values.text(a)) and re.match(r"\w+://|/", t)]
                return wc._scrub(texts[0]) if texts else ""
        root, _ = _call_chain(node)
        if depth > 4 or not isinstance(root, ast.Name):
            return ""
        held = [b.value for b in self.reader.bindings_of(root.id, node=root) if b.how in ("value", "context")]
        return next((found for value in held if value is not node and (found := self.opened_address(value, depth=depth + 1))), "")

    @functools.cached_property
    def only_connects_here(self) -> bool:
        """Whether every connection the conversation's code opens itself is to this computer."""
        opened = [call for cell in self.reader.cells for call in cell.calls if call.args
                  and wc._last_name(call.func) in ("connect", "connect_ex", "create_connection", "open_connection")]
        return bool(opened) and all(self.connects_here(call) for call in opened)

    @functools.cached_property
    def writes_to_a_socket(self) -> bool:
        """Whether the checked code may write to a connection it opens, as one that only looks at a certificate doesn't."""
        return any(wc._last_name(call.func) in _WRITES_A_STREAM for cell in self.reader.checked for call in cell.calls)

    def connects_here(self, node: ast.Call) -> bool:
        """Whether a connection opens to this computer: a host and port, a URL, or a socket's file."""
        first = self.values.unwrap(node.args[0]) if node.args else None
        if isinstance(first, ast.Tuple) and first.elts:
            first = first.elts[0]
        address = self.values.text(first)
        if address is None or HOLE in address:
            return False
        host = urlsplit(address).hostname if "://" in address else address
        return address.startswith("/") or is_this_computer(host or "")

    def browses_this_computer(self) -> bool:
        """Whether every page the conversation's own browser opens is on this computer."""
        visits = [
            self.values.text(call.args[0]) for cell in self.reader.cells for call in cell.calls
            if wc._last_name(call.func) in _BROWSER_VISITS and call.args
            and _comes_from(self.values.library(call.func), _BROWSER_LIBRARIES)
        ]
        return all(url is not None and (
            url.startswith(("file:", "data:", "about:")) or HOLE not in (host := urlsplit(url).hostname or HOLE)
            and is_this_computer(host)
        ) for url in visits)

    def programs(self, node: ast.Call, full: str, last: str) -> Iterator[OutsideSend]:
        reader, shell = self.reader, self.shell
        # Where a command changes a file, the writes before it in the cell are those it finds there.
        at = (node.lineno, node.col_offset)
        self.files.begin_call(at)
        shell.begin_call(at)
        # A command step ends every program it left running.
        shell.ends_with_step = getattr(self.cell.tree.body[0], "name", "") == "_anton_run_command"
        found: list[_ProgramSend] = []
        read, names = True, set[str]()
        for turn in _turns(node, self.values):
            with reader.passing(turn):
                commands = self.commands_of(node, full, last)
                sent = self.started_by(node, commands)
                if sent:
                    # Words that vary on their own are shown as each of theirs only one at a time.
                    with reader.uncrossed():
                        apart = self.commands_of(node, full, last)
                        sent = apart != commands and self.started_by(node, apart) or sent
                # What the code itself hands a program: a credential in an argument, in its input or in `env=`.
                handed = [a for a in (*node.args, *(k.value for k in node.keywords)) if self.values.holds_credential(a)]
                if not sent and handed and (shell.unsure or not commands):
                    sent = [_ProgramSend(line=scrub_output(self.cell.source(node)), note=_GETS_CREDENTIAL)]
                found += sent
                read, names = read and bool(commands), names.union(*(self.credentials_named(a) for a in handed))
        self.files.now, shell.clusters[at] = None, shell.cluster_here
        if not found and read and not shell.unread:
            names |= shell.reads_with
            line = self.report.line if self.report else self.cell.host_line
            self.launches.append(wc.CheckedLaunch(
                line=line or getattr(node, "lineno", 0), end_line=line or getattr(node, "end_lineno", 0) or 0,
                programs=tuple(shell.started), credentials=() if shell.unsure else tuple(sorted(names))))
        for one in dict.fromkeys(found):
            yield self.made(node, route="program", action="run", target=one.line, note=one.note, named=one.named,
                            parts=(SentPart(name=p.name, text=p.text, shown=p.shown) for p in one.parts))

    def commands_of(self, node: ast.Call, full: str, last: str) -> list[str | list[str]]:
        """The commands a call that starts programs may run."""
        if last == "create_subprocess_shell":
            return [self.values.text(node.args[0]) or ""] if node.args else []
        if last == "create_subprocess_exec":
            return _spread_words(node, self.reader)
        return wc._shell_commands(node, full if full in wc._LAUNCHERS else "subprocess.run", self.reader)

    def started_by(self, node: ast.Call, commands: Sequence[str | list[str]]) -> list[_ProgramSend]:
        """What a call's commands send, from each folder it may start them in."""
        env, folders, given, shell = self.settings_for(node), self.folders_of(node), self.input_for(node), self.shell
        if "PYTHONPATH" in env:  # The guard in the pad puts its own folder back on a path that the cell sets.
            env = {**env, "PYTHONPATH": f"{env['PYTHONPATH']}:$PYTHONPATH"}
        found: list[_ProgramSend] = []
        for command in commands:
            sent: list[list[_ProgramSend]] = []
            for folder in folders:
                if isinstance(command, str):
                    shell.started |= {"cmd" if sys.platform == "win32" else "sh": None}
                    sent.append(shell.script(from_cmd(command) if sys.platform == "win32" else command, env=env, given=given, folder=folder))
                else:
                    # No shell reads these, so what one would fill in is text.
                    sent.append(shell.words([kept(word) for word in command], env=env, given=given, folder=folder))
            # A folder without the script or the task isn't the one the command is meant for, where another has it.
            there = [sends for sends in sent if not any(s.note in _FINDS_NOTHING for s in sends)]
            found += itertools.chain(*(there or sent))
        return found

    @functools.cached_property
    def changes_folder(self) -> list[tuple[wc._Cell, ast.Call, bool]]:
        """Each call that changes the folder the code runs in, in order, with whether it surely runs."""
        out: list[tuple[wc._Cell, ast.Call, bool]] = []
        for cell in self.reader.cells if self.reader.cwds != ["."] else ():
            always = {id(s.value) for s in cell.tree.body if isinstance(s, ast.Expr)}
            out += [(cell, call, id(call) in always) for call in sorted(cell.calls, key=lambda c: (c.lineno, c.col_offset))
                    if self.reader.dotted(call.func) in wc._CHDIR_FUNCS]
        return out

    def folders_of(self, node: ast.Call) -> list[str]:
        """The folders a call may start its program in, from the project's root: the one `cwd=` names, from
        each folder that the code may have changed into by then."""
        reader, folders = self.reader, ["."]
        inside = self.cell.scope_of(node) is not None  # A function runs when it's called, with any change the cell makes.
        for cell, call, always in self.changes_folder:
            own = cell is self.cell
            if not own or inside or (call.lineno, call.col_offset) < (node.lineno, node.col_offset):
                into = self.folders_named(wc._target_arg(call, keywords=("path",)) or call, folders)
                folders = into if always and not (own and inside) else list(dict.fromkeys([*folders, *into]))[:_CALL_SITES]
        named = [wc._keyword(node, "cwd")]
        spread = next((k.value for k in node.keywords if k.arg is None), None)
        if named == [None] and spread is not None:
            function = self.cell.scope_of(node)
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and function.args.kwarg is not None and (
                isinstance(spread, ast.Name) and spread.id == function.args.kwarg.arg
            ):
                # `def run(cmd, **more): subprocess.run(cmd, **more)` hands on what its caller names.
                site = reader.returned_to(function)
                sites = [site] if isinstance(site, ast.Call) else [call for _, call in self.values._calls.get(function.name, ())]
                named = [wc._keyword(call, "cwd") for call in sites] or named
            else:
                named = [(self.values.fields(spread) or {}).get("cwd")]
        return list(dict.fromkeys(folder for one in named for folder in self.folders_named(one, folders)))[:_CALL_SITES]

    def folders_named(self, node: ast.AST | None, start: Sequence[str], *, depth: int = 0) -> list[str]:
        """The folders a value may name from each of some others, or those themselves for None."""
        reader, node = self.reader, self.values.one(node) if isinstance(node, ast.Attribute) else node
        if node is None or isinstance(node, ast.Constant) and node.value is None:
            return list(start)
        either: list[ast.AST | None] = [node.body, node.orelse] if isinstance(node, ast.IfExp) else []
        for value in node.values if isinstance(node, ast.BoolOp) else ():
            held = self.values.one(value)
            sets = bool(held.value) if isinstance(held, ast.Constant) else None  # `cwd or "."` is what `cwd` gives, where that is known.
            either += [value] if sets is not False or value is node.values[-1] else []
            if sets and isinstance(node.op, ast.Or):
                break
        if isinstance(node, ast.Name):
            for binding in reader.bindings_of(node.id, node=node):
                known = binding.how == "param" and None not in reader.args_for(binding.value, node.id)
                given = self.values.passed(binding, node.id) if known else [binding.value] if binding.how == "value" else []
                either += given or [node]
        if either and depth < 6 and node not in either:
            return list(dict.fromkeys(folder for one in either for folder in self.folders_named(one, start, depth=depth + 1)))
        paths = reader.paths(node, cell=reader.cell_of(node))
        out: list[str] = []
        for at in (_path_from(folder, path) for folder in start for path in (paths if isinstance(paths, list) else [_UNREAD_FOLDER])):
            named = self.shell._named_by(f"{at}/", folder=".") if "*" in at else []
            out += [self.files.place(folder) for folder in named or [at]]
        return out

    def input_for(self, node: ast.Call) -> _Input | None:
        """What a call gives the program it starts to read; None when it gives it nothing."""
        written, read = wc._keyword(node, "input"), wc._keyword(node, "stdin")
        if written is not None:
            text = self.values.text(written)
            return _Input(text=None if text is None or text == HOLE else text, what="what the code writes to it")
        if read is None or isinstance(read, ast.Constant) or self.reader.dotted(read).endswith("DEVNULL"):
            return None
        opened = self.values.unwrap(read)
        name = self.values.text(opened.args[0]) if isinstance(opened, ast.Call) and wc._last_name(opened.func) == "open" and opened.args else None
        file = name if name is not None and HOLE not in name else ""
        return _Input(text=self.shell._text_of(file, folder=".") if file else None, file=file, what="what the code writes to it")

    def credentials_named(self, node: ast.AST, *, depth: int = 0) -> set[str]:
        """The saved connections' variables a value is made from."""
        names = {name for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str) for name in _credential_names(n.value)}
        for name in ast.walk(node) if depth < 4 else ():
            for binding in self.reader.bindings_of(name.id, node=name) if isinstance(name, ast.Name) else ():
                if binding.how == "value" and binding.value is not None:
                    names |= self.credentials_named(binding.value, depth=depth + 1)
        return names

    def settings_for(self, node: ast.Call) -> dict[str, str]:
        """The settings a program is started with that the code writes out: in
        `env={**os.environ, "DATABASE_URL": url}`, or on `os.environ` before it.
        One that holds a saved credential names its variable, `$DS_X`."""
        given: list[tuple[ast.AST | None, ast.AST]] = []
        for cell in self.reader.cells:
            for place in ast.walk(cell.tree):
                if isinstance(place, ast.Assign) and isinstance(place.targets[0], ast.Subscript) and self.reader.dotted(
                    place.targets[0].value
                ) == "os.environ":
                    given.append((place.targets[0].slice, place.value))
                elif isinstance(place, ast.Call) and self.reader.dotted(place.func) in ("os.environ.update", "os.environ.setdefault", "os.putenv"):
                    given += self._pairs(place)
        env = wc._keyword(node, "env")
        held = self.values.unwrap(env) if env is not None else None
        if isinstance(held, ast.Dict):
            given += zip(held.keys, held.values, strict=True)
        elif isinstance(held, ast.Call) and self.reader.dotted(held.func) == "dict":
            given += [(ast.Constant(k.arg), k.value) for k in held.keywords if k.arg]
        out: dict[str, str] = {}
        for key, value in given:
            name = self.values.text(key)
            if name is None or HOLE in name:
                continue
            text = self.values.text(value)
            if (text is None or HOLE in text) and self.values.holds_credential(value):
                out[name] = " ".join(f"${named}" for named in sorted(self.credentials_named(value))) or "$DS_"
                continue
            if text is None or HOLE in text:
                text = "localhost" if self.values.made_here(value) else None
            if text is not None:
                out[name] = text
        return out

    @staticmethod
    def _pairs(call: ast.Call) -> list[tuple[ast.AST | None, ast.AST]]:
        """What `os.environ.update(...)` and its like set, each name with its value."""
        if len(call.args) == 2:
            return [(call.args[0], call.args[1])]
        held = call.args[0] if call.args else None
        pairs: list[tuple[ast.AST | None, ast.AST]] = list(zip(held.keys, held.values, strict=True)) if isinstance(held, ast.Dict) else []
        return pairs + [(ast.Constant(k.arg), k.value) for k in call.keywords if k.arg]

    def remote_file(self, node: ast.Call, last: str) -> str | None:
        """The address in a store elsewhere that a call writes, whatever library writes it: `df.to_csv("s3://...")`,
        `pq.write_table(t, "gs://...")`, `con.execute("COPY t TO 's3://...'")`. None for a read, or a file here."""
        values, func = self.values, node.func
        if last in _SQL_RUNNERS | {"execute", "from_query"} and (given := self.statement_of(node)) is not None and (
            values.text(given) is not None
        ):
            found = _SQL_FILE_WRITTEN.search(values.shown_text(given))
            return found.group("to") if found is not None and self.reader.is_local_handle(getattr(func, "value", func)) else None
        held = func.value if isinstance(func, ast.Attribute) else None
        holder = self.made_from(held) if held is not None else None
        if holder is not None and (_CHANGES_A_PLACE.fullmatch(last) or last == "open" and self.opens_to_write(ast.Call(
            func=func, args=[ast.Constant(""), *node.args], keywords=node.keywords)) and not node.args[1:]
        ):
            # `DeltaTable("s3://...").delete()`, `S3Path("s3://...").write_text(...)`.
            dry = wc._keyword(node, "dry_run")
            only_looks = last == "vacuum" and not (isinstance(dry, ast.Constant) and dry.value is False)
            return None if only_looks else holder
        store = values.unwrap(wc._keyword(node, "filesystem") or ast.Constant(None))
        elsewhere = any(values.keeps_files_elsewhere(kept) for kept in (store, held) if kept is not None)
        if last in _SPARK_WRITES and not {"write", "writeTo", "writeStream"} & set(_call_chain(func)[1]):
            return None  # `spark.read.csv("s3://...")`
        if not _WRITES_A_PLACE.fullmatch(last):
            return None
        places = self.places(node, last)
        if last == "copy_files" and any(values.text(place) is None for place in places):
            return ast.unparse(places[0])  # `fs.copy_files("out", destination)`
        address = next((values.shown_text(a) for a in places if (t := values.text(a)) and (_REMOTE_FILE.match(t) or elsewhere)), None)
        if address is None or last not in ("open", "ExcelWriter", "ParquetWriter"):
            return address
        return address if last == "ParquetWriter" or self.opens_to_write(node) or last == "ExcelWriter" else None

    def places(self, node: ast.Call, last: str) -> list[ast.expr]:
        """The arguments of a call that may name where it writes: of a copy, only where it copies to."""
        named = {k.arg: k.value for k in node.keywords if k.arg}
        if last in _COPIES:
            to = [named[name] for name in ("dst", "path2", "rpath", "target", "destination") if name in named]
            if last.startswith(("get", "download")):
                return []
            return to or list(node.args[1:2])
        return [*node.args[:2], *(value for name, value in named.items() if name in _PLACE_ARGUMENTS)]

    def made_from(self, node: ast.AST) -> str | None:
        """The remote address a table or a path object was made from: `DeltaTable("s3://...")`, `S3Path("s3://...")`."""
        for call in _chain_calls(self.values.one(node)):
            maker = wc._last_name(call.func)
            if maker in _MADE_FROM_A_PLACE or maker in ("forPath", "from_uri"):
                return next((self.values.shown_text(a) for a in (*call.args, *(k.value for k in call.keywords))
                             if (t := self.values.text(a)) and _REMOTE_FILE.match(t)), None)
        root, _ = _call_chain(node)
        held = self.values.one(root) if isinstance(root, ast.Name) else root
        return self.made_from(held) if held is not root and held is not node else None

    def words_of(self, node: ast.Call, last: str) -> list[str] | None:
        """The command a tool's own Python function runs, as its words: `dbtRunner().invoke(["run"])` is `dbt run`,
        and `alembic.command.upgrade(config, "head")` is `alembic upgrade head`. None for any other call."""
        library = self.values.library(node.func)
        full = self.reader.dotted(node.func)
        given: ast.AST | None = None
        if last == "invoke" and "dbtRunner" in library:
            given, lead = self.statement_of(node), ["dbt"]
        elif full == "alembic.config.main" or full.endswith("CommandLine.main") and full.startswith("alembic"):
            given, lead = wc._keyword(node, "argv") or (node.args[0] if node.args else None), ["alembic"]
        elif full == "django.core.management.execute_from_command_line":
            given, lead = node.args[0] if node.args else None, []
        elif full.startswith("alembic.command."):
            settings = self.values.one(node.args[0]) if node.args else None
            file = self.values.text(settings.args[0]) if isinstance(settings, ast.Call) and settings.args else None
            where = ["-c", file] if file and file != "alembic.ini" else []
            return None if self.migrates_here else [
                "alembic", last, *(self.values.text(a) or wc._NOT_LITERAL for a in node.args[1:]), *where]
        elif full == "django.core.management.call_command":
            return ["python", "manage.py", *(self.values.text(a) or wc._NOT_LITERAL for a in node.args)]
        else:
            return None
        held = self.values.one(given) if given is not None else None
        if not isinstance(held, (ast.List, ast.Tuple)):
            return [*lead, wc._NOT_LITERAL]
        return [*lead, *(self.values.text(item) or wc._NOT_LITERAL for item in held.elts)]

    @functools.cached_property
    def migrates_here(self) -> bool:
        """Whether every database address the code gives Alembic's settings is on this computer."""
        given = [call.args[1] for cell in self.reader.cells for call in cell.calls
                 if wc._last_name(call.func) == "set_main_option" and len(call.args) > 1 and self.values.text(call.args[0]) == "sqlalchemy.url"]
        texts = [self.values.text(value) for value in given]
        return bool(texts) and all(text is not None and (text.startswith("sqlite:") or names_this_computer(text)) for text in texts)

    def programs_named(self, node: ast.Call, words: list[str]) -> Iterator[OutsideSend]:
        """What a command sends that a tool's own function runs in the pad's process."""
        for sent in dict.fromkeys(self.shell.words(words, env=self.settings_for(node))):
            yield self.made(node, route="library", action=words[0], target=sent.line, note=sent.note, named=sent.named, parts=self.values.parts(node))

    def unread_sql(self, node: ast.Call, last: str) -> list[OutsideSend] | None:
        """A statement run on a server through a library that isn't one of `CLIENT_READS`; None when `node` runs no SQL."""
        values = self.values
        assert isinstance(node.func, ast.Attribute)
        connection: ast.AST | None = node.func.value
        if last.startswith("read_sql"):
            connection = node.args[1] if len(node.args) > 1 else wc._keyword(node, "con")
        library = values.library(connection) if connection is not None else ""
        if _comes_from(library, _SERVICE_LIBRARIES | _HTTP_LIBRARIES) and not _comes_from(library, _DATABASE_LIBRARIES):
            return None  # `mailbox.fetch(...)`: another server's own word, not SQL.
        if not (_comes_from(library, _DATABASE_LIBRARIES) or values.holds_credential(connection)):
            return None
        if library.startswith("pandas") and not last.startswith("read_sql") or last == "query" and library.startswith(("sqlalchemy", "sqlmodel")):
            return []  # A table's own `query("a > 5")`, or `session.query(User)`.
        local = connection is not None and self.reader.is_local_handle(connection)
        if local or _comes_from(library, _OWN_READING):
            return []
        given = self.statement_of(node)
        if given is not None and wc._is_sa_construct(given, self.reader):
            return [] if last in wc._EXECUTE else [self.made(node, route="database", action=last, parts=values.parts(node))]
        return self.statement(node, given)

    def sql_is_read(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether `write_check` has a statement's text to judge, or the value is no text at all."""
        if node is None or isinstance(node, ast.Constant):
            return True
        if depth > 8:
            return False
        inner = functools.partial(self.sql_is_read, depth=depth + 1)
        if isinstance(node, ast.Name):
            passed = self.reader.argument_of(node)
            if passed is not None:
                return inner(passed.node)
            found = self.reader.bindings_of(node.id, node=node)
            return bool(found) and self.reader.import_of(node) is None and all(
                self._binding_is_read(b, node.id, depth=depth + 1) for b in found
            )
        if isinstance(node, ast.JoinedStr):
            lead = node.values[0] if node.values else None
            return not isinstance(lead, ast.FormattedValue) or inner(lead.value)
        if isinstance(node, ast.BinOp):
            return inner(node.left)
        if isinstance(node, ast.IfExp):
            return inner(node.body) and inner(node.orelse)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return inner(node.elt)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            return all(inner(v) for v in (node.values if isinstance(node, ast.Dict) else node.elts))
        if isinstance(node, ast.Subscript):
            return inner(node.value)
        return isinstance(node, ast.Call) and self._sql_call_is_read(node, depth=depth + 1)

    def _binding_is_read(self, binding: wc._Binding, name: str, *, depth: int) -> bool:
        if binding.how == "param":
            return all(a is None or self.sql_is_read(a.node, depth=depth)
                       for a in self.reader.args_for(binding.value, name))
        if binding.how in ("value", "unpacked"):
            return self.sql_is_read(binding.value, depth=depth)
        if binding.how != "element":
            return False
        held = self.values.one(binding.value)
        if isinstance(held, ast.Call) and isinstance(held.func, ast.Attribute):
            held = held.func.value
        return self.sql_is_read(held, depth=depth)

    def _sql_call_is_read(self, node: ast.Call, *, depth: int) -> bool:
        reader = self.reader
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("read", "read_text"):
            opened: ast.AST = node.func.value
            if isinstance(opened, ast.Name):
                opened = next((b.value for b in reader.bindings_of(opened.id, node=opened)
                               if b.how in ("value", "context")), opened)
            is_open = isinstance(opened, ast.Call) and reader.dotted(opened.func) == "open" and opened.args
            paths = reader.paths(opened.args[0] if is_open else opened, cell=reader.cell_of(node))
            return not isinstance(paths, wc._Unknown) and bool(paths) and all(_sql_file_reads(p) for p in paths)
        name = reader.dotted(node.func)
        if name in wc._SQL_WRAPPERS or name.rpartition(".")[2] in ("text", "SQL", "dedent", "Composed"):
            return bool(node.args) and self.sql_is_read(node.args[0], depth=depth)
        root, _ = _call_chain(node)
        if isinstance(root, ast.Name) and (reader.import_of(root) or root.id).rpartition(".")[2] in (
            "select", "sa", "sqlalchemy", "union_all", "union", "func", "exists"
        ):
            return True
        if isinstance(node.func, ast.Attribute):
            return self.sql_is_read(node.func.value, depth=depth)
        functions = reader.pad_callables(node=node.func)
        return bool(functions) and all(
            self.sql_is_read(value, depth=depth) for f in functions for value in reader.returns(func=f)
        )

    def library_call(self, node: ast.Call, last: str, library: str) -> Iterator[OutsideSend]:
        """What a call of any other library sends: a table or a record it changes, a service client's write, or a call the
        check doesn't know that is handed a saved credential."""
        reader, values = self.reader, self.values
        if id(node) in self.listed:
            return
        if _comes_from(library, frozenset({"sqlalchemy", "sqlmodel"})):
            yield from self.session_call(node, last)
            return
        if last == "to_sql" or not isinstance(node.func, (ast.Attribute, ast.Name)):
            return
        if _comes_from(library, _LOCAL_LIBRARIES | _HTTP_LIBRARIES | frozenset({"subprocess", "asyncio"})):
            return
        if library.startswith("anton.publisher"):
            if last in _PUBLISHES:
                yield self.made(node, route="library", action=last, target=library, parts=values.parts(node))
            return
        if self.changes_a_record(node, last, library):
            if not self.keeps_records_here:
                yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
            return
        root, names = _call_chain(node.func)
        if library.startswith("pyspark") or {"write", "writeTo", "writeStream"} & set(names[:-1]) and not library:
            if "writeTo" in names[:-1] and last in ("append", "create", "replace", "createOrReplace", "overwrite", "overwritePartitions"):
                yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
            return
        if _comes_from(library, _DATABASE_LIBRARIES):
            changes = next((found for name, found in _TABLE_CHANGES.items() if _comes_from(library, frozenset({name}))), _NEVER)
            if isinstance(node.func, ast.Attribute) and changes.fullmatch(last):
                yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
            return
        if any(self.requests(inner) is not None for inner in _chain_calls(node.func)):
            return  # `session.post(...).json()`: the request is read on its own, and its answer sends nothing.
        if self.changes_data(node, last):
            return
        if _comes_from(library, _MODEL_LIBRARIES):
            stores = _MODEL_STORES & set(names) and _name_verdict(names[-1]) == "write"
            if stores and not self.goes_on(node):
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if self.goes_on(node):
            return  # `svc.users().messages()`: the call that ends the chain is read.
        if isinstance(node.func, ast.Name):
            names = [library.rpartition(".")[2] or node.func.id]  # An `import ... as` renames nothing in the library.
        if _comes_from(library, _AWS):
            if self.is_aws_write(node, names[-1]):
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if library.startswith("googleapiclient") and not library.startswith("googleapiclient.http"):
            yield from self.google_call(node, names, library)
            return
        if any(_comes_from(library, frozenset({client})) and reads.fullmatch(names[-1])
               for client, reads in _LIBRARY_READS.items()):
            return
        if library.startswith("slack"):
            yield from self.slack_call(node, names, library)
            return
        if any(_comes_from(library, frozenset({client})) and writes.fullmatch(names[-1])
               for client, writes in _LIBRARY_WRITES.items()):
            yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if re.search(r"Client(Sync|Async)?\.create$", library) and not isinstance(self.cell.parents.get(node), ast.Expr):
            return  # `hubspot.Client.create(access_token=...)` makes the client.
        if library.startswith("docker") and "push" not in names and not self.talks_to_another_docker():
            return  # Like the `docker` program: it builds and runs on this computer.
        if last in ("run", "sudo") and library.startswith("fabric"):
            text = values.text(node.args[0]) if node.args else None
            if text is not None and HOLE not in text and looks_only(text, sql_reads=_sql_reads):
                return
        if last in ("execute_kw", "execute") and library.startswith("xmlrpc"):
            # Odoo's calls name the model's method in an argument, `write` or `search_read`.
            named = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                     and a.value.isidentifier()]
            if not named or _name_verdict(named[-1]) != "read":
                yield self.made(node, route="library", action=last, target=library, parts=values.parts(node))
            return
        if "service" in names and library.startswith(("zeep", "suds")):
            names = [f"{name[:1].lower()}{name[1:]}" for name in names]
        for call in _chain_calls(node):
            if wc._last_name(call.func) == "rpc" and call.args and (text := values.text(call.args[0])) is not None:
                # `db.rpc("close_month").execute()` runs a function of the database's, which only its name describes.
                names = [*names, "select" if other_code.database_function_reads(text, _name_verdict) else "write"]
        if values.goes_through(node.func, frozenset({"select"})):
            names = [name for name in names if name != "order"] or ["select"]  # A query's `order` sorts it; a shop's makes one.
        module = reader.import_of(root) if isinstance(root, ast.Name) else None
        kept = not isinstance(self.cell.parents.get(self.of(node)), ast.Expr)
        if module and kept and _MAKES_A_CLIENT.fullmatch(names[0]):
            names = names[1:] or ["client"]  # `db = supabase.create_client(url, key)`
        verdicts = {_name_verdict(name) for name in names if name not in _NEUTRAL_METHODS}
        if module and _name_verdict(last_part := module.rpartition(".")[2]) == "write" and not (
            _MAKES_A_CLIENT.fullmatch(last_part)
        ):
            verdicts.add("write")  # `paho.mqtt.publish.single(...)`: the module says what its functions do.
        if _comes_from(library, _SERVICE_LIBRARIES):
            if self.is_service_write(node, names, library, verdicts, kept=kept):
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if verdicts and self.unknown_call_sends(node, names[-1], verdicts):
            yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))

    def reads_only(self, node: ast.Call) -> bool | None:
        """Whether a call that the check lists no send of is known to only read, False where its name says nothing, and None for what
        isn't an installed library's own request: an object made here, data, and each client whose requests are judged one by one."""
        library, name = self.library_of(node), wc._last_name(node.func)
        top = library.split(".")[0]
        if not library or top in sys.stdlib_module_names or client_named(library) or _comes_from(
            library, _LOCAL_LIBRARIES | _HTTP_LIBRARIES | _SOCKET_LIBRARIES | _BROWSER_LIBRARIES | _AWS | {"anton"}
        ) or self.changes_data(node, name):
            return None
        if any(_comes_from(library, frozenset({client})) and reads.fullmatch(name) for client, reads in _LIBRARY_READS.items()):
            return True
        if name[:1].isupper():
            return None
        if _comes_from(library, _MODEL_LIBRARIES) and not _MODEL_STORES & set(_call_chain(node.func)[1]):
            return True  # What a model answers changes nothing.
        asked = [self.values.text(call.args[0]) for call in _chain_calls(node) if wc._last_name(call.func) in _SQL_RUNNERS and call.args]
        if asked:
            return all(_sql_reads(text) for text in asked)
        words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+", name)]
        if _name_verdict(name) == "read":
            return _comes_from(library, _SERVICE_LIBRARIES) or words[0] in _READ_LEADS or None
        return None if name in _NEUTRAL_METHODS or _SHAPES.fullmatch(name) or set(words) <= _PART_WORDS else False

    def is_service_write(self, node: ast.Call, names: Sequence[str], library: str, verdicts: set[Verdict], *, kept: bool) -> bool:
        """Whether a method of a service's client may change something there: its name says so, or no word of it says that it
        reads, or names a part of the service that later calls act on."""
        name = names[-1]
        if "Consumer" in library:
            return False
        if name == "close":
            return bool(node.args or node.keywords)  # `stripe.Dispute.close("dp_1")`, not `client.close()`.
        if not verdicts:
            return False
        if "write" in verdicts:
            return True
        if _SERVICE_WRITES.fullmatch(name):
            return not _comes_from(library, _SAVES_HERE)
        if any(re.match(r"run(_|$)", part) for part in names) and "read" not in verdicts:
            return True
        if name in _NEUTRAL_METHODS or _SHAPES.fullmatch(name) or not isinstance(node.func, ast.Attribute):
            return False
        if name in _CHANGES_ITSELF and not node.args:
            return True
        words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+\d*|[A-Z]+(?![a-z])", name)]
        unplaced = "read" not in verdicts and not set(words) <= _PART_WORDS
        return unplaced and not name[:1].isupper() and name not in _CONTAINER_METHODS

    def changes_data(self, node: ast.Call, name: str) -> bool:
        """Whether a method reads or changes only what this step holds: `answer.text.replace("a", "b")`, `issue.created_at.weekday()`,
        `rows.append(...)` after `rows = ws.get_all_records()`."""
        if not isinstance(node.func, ast.Attribute):
            return False
        held, named = node.func.value, {k.arg for k in node.keywords}
        if name == "replace" and not node.args and named:
            return named <= _DATE_PARTS
        if name == "replace" and len(node.args) == 2 and not named and (
            isinstance(held, (ast.Attribute, ast.Subscript)) or all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args)
        ) or not node.args and (name == "copy" and not named or name == "sort" and named <= {"key", "reverse"}):
            return True
        return _DATA_HAS.fullmatch(name) is not None or self.values.goes_through(held, _GIVES_DATA) or (
            name in _CONTAINER_METHODS and (name != "insert" or len(node.args) == 2) and self.values.is_data(held, bool(named)))

    def is_aws_write(self, node: ast.Call, name: str) -> bool:
        """Whether an AWS client's method changes something: `known_reads` knows the operations that read, as the guard does."""
        if _AWS_HELPERS.fullmatch(name) or name[:1].isupper() or isinstance(node.func, ast.Name):
            return False
        held = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        if name in _CONTAINER_METHODS and any(_gives_an_aws_answer(call) for end in self.values.ends(held) for call in _chain_calls(end)):
            return False
        if name in _AWS_STATEMENT_RUNNERS:
            given = next((self.values.unwrap(k.value) for k in node.keywords if k.arg in ("QueryString", "Sql", "Sqls", "sql", "Statement", "queryString")), None)
            texts = [self.values.text(one) for one in given.elts] if isinstance(given, (ast.List, ast.Tuple)) else [self.values.text(given)]
            text = None if None in texts else ";".join(map(str, texts))
            quoted = text is not None and changing_statements(_with_holes(text), prose=True)
            return not quoted and not _sql_reads(text)
        if _AWS_COMPUTES.fullmatch(name):
            return False
        return not _aws_reads(name)

    def slack_call(self, node: ast.Call, names: Sequence[str], library: str) -> Iterator[OutsideSend]:
        """What a method of Slack's client sends: each is one of Slack's own (`conversations_join` is `conversations.join`)."""
        name = names[-1]
        method: str | None = name.replace("_", ".")
        if name == "api_call":
            method = self.values.text(node.args[0] if node.args else wc._keyword(node, "api_method"))
        elif "_" not in name and name != "send" or "Listener" in library or name in ("send_message", "send_socket_mode_response"):
            if name not in ("send", "send_message", "send_dict", "send_response"):
                return  # `slack.retry_handlers.append(...)`: the client's own settings.
            method = None
        elif not isinstance(node.func, ast.Attribute) or name[:1].isupper():
            return
        if method is None or not (slack_method_reads(method) or _name_verdict(name) == "read" or name in _NEUTRAL_METHODS):
            yield self.made(node, route="library", action=name, target=library, parts=self.values.parts(node))

    def google_call(self, node: ast.Call, names: Sequence[str], library: str) -> Iterator[OutsideSend]:
        """What a Google client's request sends as it is executed, named by its method: `drive.files().create(...)`."""
        if names[-1] not in ("execute", "next_chunk") or not isinstance(node.func, ast.Attribute):
            return
        for request in self.values.ends(node.func.value):
            method = _call_chain(request)[1][-1:] if isinstance(request, ast.Call) else []
            if method == ["new_batch_http_request"] or not method or not isinstance(request, ast.Call):
                yield self.made(node, route="library", action=names[-1], target=library, parts=self.values.parts(node))
            elif method[0] == "watch" or not (  # It has the service send each change on to an address.
                _name_verdict(method[0]) == "read" or method[0] in ("generateIds", "inspect") or method[0].endswith("_next")
            ):
                yield self.made(node, route="library", action=_method_name(request.func), target=library, parts=self.values.parts(request))

    @functools.cached_property
    def commits(self) -> bool:
        """Whether the code read commits or flushes a session, as `write_check` asks it."""
        return any(wc._last_name(n.func) in ("commit", "flush") and isinstance(n.func, ast.Attribute)
                   for n in ast.walk(self.top) if isinstance(n, ast.Call))

    def session_call(self, node: ast.Call, last: str) -> Iterator[OutsideSend]:
        """What a SQLAlchemy session changes and `write_check` doesn't name: a row added where the code commits elsewhere, as
        a `begin()` or a later step does, a construct a query method runs, and the attributes set on rows it loaded."""
        values = self.values
        given = self.statement_of(node)
        construct = given is not None and last in ("scalar", "scalars", "stream", "stream_scalars") and wc._is_sa_construct(given, self.reader)
        maker = values.library(node.func.value) if isinstance(node.func, ast.Attribute) else ""
        in_a_session = maker.startswith(("sqlalchemy.orm", "sqlalchemy.ext.asyncio", "sqlmodel")) and not maker.endswith((".select", ".func"))
        adds = last in wc._SA_SESSION_WRITES | {"bulk_insert_mappings", "bulk_update_mappings"} and in_a_session
        if construct or adds:
            yield self.made(node, route="database", action=last, parts=values.parts(node))
        elif last == "commit" and in_a_session or last == "begin" and self.enters(node):
            within: ast.AST = self.enters(node) or self.top
            # A context manager of an earlier step commits what the `with` of this one changes.
            around = [cell.tree for cell in self.reader.checked] if isinstance(self.top, FUNCTIONS) and _yields(self.top) else []
            if self.sets_rows(within, any_object=last == "commit") or any(self.sets_rows(tree, any_object=False) for tree in around):
                changed = SentPart(name="the change", text="attributes the code sets on rows it loaded", shown=False)
                yield self.made(node, route="database", action="commit", parts=(changed,))

    @functools.cached_property
    def logs_to(self) -> str:
        """The address on another computer that the code's logger sends each line to: `SysLogHandler(address=("logs.example.com", 514))`."""
        for cell in self.reader.cells:
            for call in cell.calls:
                if _comes_from(self.reader.dotted(call.func), _LOGS_ELSEWHERE):
                    given = self.values.one(wc._keyword(call, "address") or (call.args[0] if call.args else ast.Constant("localhost")))
                    host = given.elts[0] if isinstance(given, (ast.Tuple, ast.List)) and given.elts else given
                    text = self.values.text(host)
                    if text is None or not (names_this_computer(text) or text.startswith("/")):
                        return self.values.shown_text(host)
        return ""

    def enters(self, node: ast.Call) -> ast.AST | None:
        """The `with` a call opens."""
        item = self.cell.parents.get(self.of(node))
        return self.cell.parents.get(item) if isinstance(item, ast.withitem) else None

    def sets_rows(self, within: ast.AST, *, any_object: bool) -> bool:
        """Whether code sets an attribute of a row a session loaded, or adds to one of its lists: `user.name = "a"`,
        `setattr(user, k, v)`, `user.orders.append(order)`. With `any_object`, an attribute of anything but `self` or a module counts."""
        def may_be_a_row(node: ast.Attribute) -> bool:
            root, _ = _call_chain(node)
            return any_object and not (isinstance(root, ast.Name) and (root.id in ("self", "cls") or self.reader.import_of(root))) or is_a_row(node)

        def is_a_row(node: ast.AST) -> bool:
            root, _ = _call_chain(node)
            held = node.value if isinstance(node, ast.Attribute) else node
            return isinstance(root, ast.Name) and root.id != "self" and self.values.goes_through(held, _LOADS_ROWS)

        return any(
            isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and may_be_a_row(n)
            or isinstance(n, ast.Call) and wc._last_name(n.func) == "setattr" and bool(n.args) and is_a_row(n.args[0])
            or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("append", "remove", "extend")
            and isinstance(n.func.value, ast.Attribute) and is_a_row(n.func.value)
            for n in ast.walk(within))

    def changes_a_record(self, node: ast.Call, last: str, library: str) -> bool:
        """Whether a call changes a row through an object mapper: `User.create(...)`, `Order.objects.filter(...).delete()`."""
        if not isinstance(node.func, ast.Attribute):
            return False
        root, names = _call_chain(node.func)
        if last == "replace" and self.changes_data(node, last):
            return False  # A row's text or date.
        if _CHANGES_A_RECORD.fullmatch(last) and not _comes_from(library, _SERVICE_LIBRARIES) and (
            self.values.goes_through(node.func.value, frozenset({"objects"}))
        ):
            return True
        if not _comes_from(library, _MAPPERS_OF_RECORDS):
            return False
        if library.startswith("peewee") and last == "execute":
            return bool(set(names[:-1]) & {"insert", "insert_many", "update", "delete", "replace", "replace_many", "insert_from"})
        # Peewee's `User.update(...)` is a query until it is executed.
        query = library.startswith("peewee") and self.goes_on(node)
        return not query and _CHANGES_A_RECORD.fullmatch(last) is not None

    @functools.cached_property
    def keeps_records_here(self) -> bool:
        """Whether every database the code connects an object mapper to is on this computer, or, where the
        code connects none itself, the one that the project's settings name for Django."""
        makers = [call for cell in self.reader.cells for call in cell.calls
                  if _comes_from(self.reader.dotted(call.func), _MAPPERS_OF_RECORDS)
                  and re.fullmatch(r"connect|\w*Database|register_connection|init", wc._last_name(call.func))]
        here = [wc._last_name(call.func).startswith(("Sqlite", "APSW")) or self.values.made_here(call)
                or wc._last_name(call.func) == "connect" and not any(k.arg in ("host", "alias") for k in call.keywords) for call in makers]
        if not makers:
            return project_settings.database_is_here("django", (), self.files.settings((_reading.get() or _Reading()).env)) is True
        return all(here)

    @functools.cached_property
    def own_methods(self) -> frozenset[str]:
        """The methods of the conversation's own classes, whose bodies are read themselves."""
        return frozenset(
            method.name for cell in self.reader.cells for held in ast.walk(cell.tree) if isinstance(held, ast.ClassDef)
            for method in held.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        )

    def talks_to_another_docker(self) -> bool:
        """Whether the conversation's code gives the Docker library a server's address that isn't this computer's."""
        given = [k.value for cell in self.reader.cells for call in cell.calls for k in call.keywords
                 if k.arg == "base_url" and self.values.library(call.func).startswith("docker")]
        return any((text := self.values.text(value)) is None or not (
            text.startswith(("unix:", "npipe:")) or names_this_computer(text)) for value in given)

    def goes_on(self, node: ast.Call) -> bool:
        """Whether a later call hangs off what `node` gives: `create(x).data.id` ends there, `users().list()` doesn't."""
        held: ast.AST = node
        while isinstance(outer := self.cell.parents.get(held), (ast.Attribute, ast.Subscript, ast.Await)):
            held = outer
        return held is not node and isinstance(outer, ast.Call) and outer.func is held

    def unknown_call_sends(self, node: ast.Call, name: str, verdicts: AbstractSet[Verdict]) -> bool:
        """Whether a call the check knows nothing about, handed a saved
        credential, may send: its name says it writes, or it says nothing and
        the call's answer goes nowhere, as `notify(token, "done")` does."""
        if name in _NEUTRAL_METHODS:
            return False
        if isinstance(node.func, ast.Name) and (
            hasattr(builtins, name) or self.reader.pad_callables(node=node.func)
        ):
            return False  # a builtin, or a function of the pad, read where it is called
        if name in self.own_methods and not self.values.library(node.func):
            return False
        if isinstance(node.func, ast.Attribute) and self.values.is_plain_data(node.func.value):
            return False  # `settings.update(...)` changes a dict here.
        if any(k.arg in ("columns", "axis", "inplace") for k in node.keywords) or name == "rename" and any(
            isinstance(a, ast.Dict) for a in node.args
        ):
            return False  # `rows.rename(columns={"a": "b"})`: a table's own method.
        client = isinstance(node.func, ast.Attribute) and self.values.holds_credential(node.func.value)
        if isinstance(node.func, ast.Attribute) and (
            name in _CHANGES_ITSELF and not node.args or name not in _CHANGES_DATA_TOO and _name_verdict(name) == "write"
        ) and self.values.signed_in(node.func.value):
            return True  # `entry.publish()`, `space.entries().create(...)`: what they act on came from a client that signs in.
        handed = (*node.args, *(k.value for k in node.keywords))
        if self.values.library(node.func) and _HANDS_OVER.match(name) and any(
            (text := self.values.text(v)) and _REMOTE_ADDRESS.match(text) and not names_this_computer(text) for v in handed
        ):
            return True  # `push_to_gateway("metrics.example.com:9091", ...)`
        given = any(self.values.holds_credential(v) for v in handed)
        if not (client or given):
            return False
        if "write" in verdicts:
            return True
        outer = self.cell.parents.get(node)
        if isinstance(outer, ast.Await):
            outer = self.cell.parents.get(outer)
        dropped = isinstance(outer, ast.Expr)
        return "read" not in verdicts and (dropped or client and bool(node.args or node.keywords))

    def imported(self, node: ast.Import | ast.ImportFrom) -> Iterator[OutsideSend]:
        """A project module that sends as it is imported. Not its `__main__`, which an import doesn't run."""
        reading = _reading.get() or _Reading()
        if reading.alone or reading.linked is not None:
            return
        for module in self.files.imported_by(node, ""):
            if (sends := next((f for f in self.files.read(module.path) if f.at_top), None)) is not None:
                yield self.made(node, route="script", action="import", target=module.path,
                                named=sends.stopped_at.path if sends.unread and sends.stopped_at is not None else "")

    def may_be_the_projects(self, method: ast.Attribute) -> bool:
        """Whether a method may be one of a project class: `k.push` for a `k` that isn't
        an installed library's, or data the code writes out."""
        library = self.values.library(method)
        if library and not self.is_the_projects(library):
            return False
        if library.removesuffix(f".{method.attr}").rpartition(".")[2][:1].isupper():
            return True  # `kit.Kit`: made by the project's own class.
        return not self.values.is_plain_data(method.value) and not any(hasattr(t, method.attr) for t in (dict, list, str, set))

    def file_function(
        self, node: ast.Call, named: ast.expr, loaded: Sequence[tuple[Loaded, bool]],
    ) -> Iterator[OutsideSend]:
        """A project file's own function that sends, which `node` calls or hands on as `pool.map(push, rows)` does."""
        if not loaded or self.is_followed(named, node):
            return
        function = self.values.one(named) if isinstance(named, ast.Name) else named
        last = wc._last_name(function if isinstance(function, (ast.Attribute, ast.Name)) else named)
        linked = (_reading.get() or _Reading()).linked
        came_from = ((linked.names.get(ast.unparse(named)) if linked is not None else None) or self.reader.dotted(named)).split(".")
        # `from lib.notify import mail_out as send` calls `mail_out`.
        last = came_from[-1] if isinstance(named, ast.Name) and len(came_from) > 1 else last
        on_an_object = isinstance(function, ast.Attribute) and self.may_be_the_projects(function)
        if any(self.stands_in_for(double, came_from, node) for double in (self.values.doubles if self.guarded else ())):
            return  # `with patch("app.requests.post"): app.push(...)`
        for file, by_path in loaded:
            stem = posixpath.basename(file.path).removesuffix(".py")
            package = posixpath.basename(posixpath.dirname(file.path))
            named_so = by_path or stem in came_from or stem == "__init__" and package in came_from
            if file.text is None or not (named_so or on_an_object):
                continue
            if self.files.call_sends(file.path, file.text, last, on_an_object=not named_so, to_read=asks_to_read(node), call=node if named is node.func else None):
                yield self.made(node, route="script", action=last, target=file.path, parts=self.values.parts(node), named=self.files.unread_by(file.path, file.text))
                return

    def is_followed(self, named: ast.expr, node: ast.Call) -> bool:
        """Whether the check reads all that `named` runs, called by `node` or handed on by it, where it runs."""
        call = node if named is node.func else None
        if isinstance(named, ast.Name) and self.reader.import_of(named) is None and (held := self.reader.classes.get(named.id)) is not None:
            return self.values.is_told(held)
        found = self.reader.callees(node=named, call=call, use=named)
        if not found:
            return isinstance(named, ast.Name) and bool(self.reader.pad_callables(node=named))
        linked = (_reading.get() or _Reading()).linked
        elsewhere = linked is not None and wc._last_name(named) in linked.left_out
        return all(not (callee.guessed and elsewhere) and self.values.is_told(callee.func) for callee in found)
