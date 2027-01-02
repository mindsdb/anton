"""The clients the write check judges by their calls, not the scratchpad's guard.

Each one speaks its own protocol, or sends its reads and writes in the same
form, so the guard inside the scratchpad's process can't tell a read from a
write as it leaves (`send_guard`) and lets the client through. That is only
safe while the check knows which of the client's methods read: every method
that `CLIENT_READS` doesn't match asks (`outside_sends`). A client leaves the
guard's list by leaving this table, so there is no other list to keep in step.

The scratchpad may run another Python than anton's, with none of anton's
packages, so this module uses the standard library alone and runs on
Python 3.9.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

#: What every client of a SQL database shares: Python's database interface, and what steers a transaction.
_DB_API = (
    r"cursor|connect\w*|close|commit|rollback|fetch\w*|nextset|setinputsizes|setoutputsize|scroll|mogrify|ping|begin|start_transaction"
    r"|transaction|autocommit|set_\w+|get_\w+|is_\w+|escape\w*|literal|cancel|reset|terminate|tpc_\w+|xid|register_\w+"
    r"|unregister_\w+|add_\w*(listener|handler|logger)|remove_\w*(listener|handler|logger)|fileno|poll|character_set_name"
)
_MYSQL = (
    r"|select_db|show_warnings|store_result|use_result|next_result|stored_results|thread_id|insert_id|affected_rows|info"
    r"|reconnect|disconnect|config|cmd_reset_connection|create_pool|acquire|release|wait_closed|warning_count"
)
_MONGO = (
    r"find|find_one|find_raw_batches|count_documents|estimated_document_count|distinct|watch|list_\w+|index_information"
    r"|options|get_\w+|with_options|server_info|start_session|start_transaction|commit_transaction|abort_transaction"
    r"|end_session|with_transaction|close|aconnect|validate_collection|dereference|aggregate_raw_batches"
)
_ELASTIC = (
    r"search\w*|msearch\w*|get|mget|get_source|get_script\w*|exists\w*|count|explain|info|ping|scroll|clear_scroll|field_caps"
    r"|m?termvectors|terms_enum|rank_eval|render_search_template|(open|close|create|delete)_(point_in_time|pit)|knn_search"
    r"|options|close|perform_request|scan"
    r"|indices\.(get\w*|exists\w*|stats|analyze|recovery|segments|shard_stores|validate_query|refresh|simulate\w*|resolve_index"
    r"|field_usage_stats|disk_usage|data_streams_stats)"
    r"|cluster\.(health|state|stats|get\w*|exists\w*|pending_tasks|allocation_explain|remote_info|info)"
    r"|(cat|features|graph)\.\w+|nodes\.(info|stats|hot_threads|usage)|sql\.(query|translate|get\w*|clear_cursor)|esql\.query"
    r"|(tasks|snapshot|ingest|ml|security|ilm|slm|watcher|transform|license|enrich|rollup|ccr|autoscaling|synonyms|query_rules"
    r"|inference|connector|search_application|async_search|eql|fleet|logstash|xpack|migration|ssl|monitoring|plugins)"
    r"\.(get\w*|list|info|stats|status|exists\w*|explain\w*|query_\w+|search|simulate|authenticate|has_privileges|usage"
    r"|certificates|deprecations|inference|completion|text_embedding|rerank)"
)

#: By the name a client is imported under, the whole names of its methods that
#: change nothing on the server: those that read, connect, close, or set the
#: client up. A method of one of the client's own parts is named with the part
#: (`indices.close`). A method that takes a statement is judged by the
#: statement (`CLIENT_STATEMENTS`), before this table is asked.
CLIENT_READS: Mapping[str, re.Pattern[str]] = MappingProxyType({name: re.compile(reads) for name, reads in {
    "psycopg": _DB_API + r"|pipeline|sync|notifies|wait\w*|encoding|quote_\w+|dict_row|tuple_row|namedtuple_row|class_row|scalar_row",
    "psycopg_pool": _DB_API + r"|connection|getconn|putconn|open|check|wait|resize|drain|pop_stats",
    "psycopg2": _DB_API + r"|copy_to|notices|getconn|putconn|closeall|make_dsn|parse_dsn|quote_ident|wait_select|cast",
    "pg8000": _DB_API + r"|identifier|prepare",
    "asyncpg": _DB_API + (
        r"|create_pool|acquire|release|start|copy_from_query|copy_from_table|reload_schema_state|expire_connections"
        r"|bind|forward|explain"),
    "pymysql": _DB_API + _MYSQL,
    "aiomysql": _DB_API + _MYSQL,
    "MySQLdb": _DB_API + _MYSQL,
    "mysql": _DB_API + _MYSQL,
    "pymssql": _DB_API,
    "pytds": _DB_API + r"|mars_enabled|tds_version|product_version|messages",
    "oracledb": _DB_API + (
        r"|init_oracle_client|makedsn|clientversion|create_pool\w*|acquire|release|drop|gettype|createlob|var|arrayvar"
        r"|bindnames|getbatcherrors|getarraydmlrowcounts|getimplicitresults|getvalue|decode_oson|encode_oson"),
    "snowflake.connector": _DB_API + r"|query_result|describe|cursors|telemetry_enabled",
    "databricks.sql": _DB_API + r"|tables|columns|schemas|catalogs",
    "clickhouse_connect": (
        r"get_\w+|create_client|create_async_client|create_query_context|create_insert_context|min_version|ping|close\w*|set_\w+"),
    "clickhouse_driver": _DB_API + r"|disconnect|from_url|reset_last_query|substitute_params|make_query_settings",
    "trino": _DB_API + r"|describe",
    "prestodb": _DB_API,
    "redshift_connector": _DB_API + r"|insert_data_bulk_params|validate_adapter|paramstyle",
    "vertica_python": _DB_API + r"|iterate|parse_dsn|closed|opened|cancelled",
    "pymongo": _MONGO,
    "motor": _MONGO + r"|\w*open_download_stream\w*|download_to_stream\w*",
    "redis": (
        r"get|mget|getrange|substr|strlen|lcs|exists|p?ttl|p?expiretime|type|keys|scan\w*|randomkey|dump|object|memory_(stats|usage"
        r"|doctor|malloc_stats)|h(get|mget|getall|keys|vals|len|exists|strlen|randfield|scan\w*|p?ttl|p?expiretime)"
        r"|lrange|llen|lindex|lpos|s(members|ismember|mismember|card|randmember|scan\w*|inter|intercard|union|diff)"
        r"|z(range|rangebyscore|rangebylex|revrange|revrangebyscore|revrangebylex|score|mscore|rank|revrank|card|count|lexcount"
        r"|randmember|scan\w*|union|inter|intercard|diff)|getbit|bitcount|bitpos|bitfield_ro|sort_ro|pfcount"
        r"|x(range|revrange|len|read|info_\w+|pending\w*)|geo(pos|dist|hash|search|radius_ro)|ping|echo|info|time|dbsize|lastsave"
        r"|config_get|client_(list|info|id|getname|setname|setinfo|tracking\w*|no_evict|no_touch)|client|slowlog_(get|len)"
        r"|latency_(latest|history|histogram|doctor|graph)|command\w*|role|acl_(list|whoami|cat|getuser|users|dryrun|log|genpass)"
        r"|cluster_(info|nodes|slots|shards|links|myid|keyslot|countkeysinslot|get_keys_in_slot|replicas)|sentinel_(master|masters"
        r"|slaves|sentinels|get_master_addr_by_name|ckquorum)|script_exists|function_(list|stats|dump)|module_list|readonly|readwrite"
        r"|wait|select|pipeline|execute|multi|watch|unwatch|reset|transaction|pubsub\w*|p?s?subscribe|p?s?unsubscribe|get_\w+|listen"
        r"|run_in_thread|close|aclose|initialize|quit|auth|from_url|from_pool|master_for|slave_for|discover_\w+|set_response_callback"
        r"|parse_response|load_\w+|get|mget|arrlen|arrindex|objkeys|objlen|strlen|resp|search|aggregate|explain\w*|tagvals|spellcheck"
        r"|revrange|m?rev?range|queryindex|ismember|mexists|query|list|json|ft|ts|bf|cf|cms|topk|tdigest|graph"
    ),
    "cassandra": (
        r"connect|shutdown|set_\w+|get_\w+|refresh_\w+|add_callbacks?|add_errback|result|register_user_type|default_\w+|bind"
        r"|add_execution_profile|execution_profile_clone_update|named_tuple_factory|dict_factory|tuple_factory"),
    "elasticsearch": _ELASTIC,
    "elasticsearch_dsl": (
        r"search|execute|scan|count|query|filter|exclude|post_filter|sort|source|extra|params|highlight\w*|suggest|aggs|bucket|metric"
        r"|pipeline|collapse|to_dict|from_dict|update_from_dict|using|get|mget|exists|response_class|doc_type|iterate|connections"
        r"|create_connection|get_connection|get_mapping|get_settings|get_field\w*|Q|SF"),
    "opensearchpy": _ELASTIC + r"|get_credentials",
    "google.cloud.bigquery": (
        r"get_\w+|list_\w+|dataset|table|result|done|exists|to_\w+|from_\w+|schema_from_json|schema_to_json|close"
        r"|create_bqstorage_client|job_from_resource|running|reload|add_\w*callback|exception|output_all_columns|location"),
    "impala": _DB_API + (
        r"|status|execution_failed|wait_to_finish|(table|database)_exists|cancel_operation|close_operation|as_pandas|build_summary_table"),
    "hdbcli": _DB_API + r"|isconnected|getautocommit|setautocommit|setclientinfo|get\w+|description\w*|haswarning|server\w+",
    "ldap3": (
        r"bind|unbind|rebind|search\w*|compare|start_tls|open|abandon|refresh_server_info|response_to_\w+|standard\.(who_am_i"
        r"|paged_search|persistent_search)|paged_search|who_am_i|check_\w+|do_\w*bind|get_\w+|set_config_parameter|from_\w+|match_\w+"),
    "imaplib": (
        r"login\w*|authenticate|select|examine|list|lsub|status|search|sort|thread|fetch|partial|noop|check|capability|namespace|getacl"
        r"|myrights|getannotation|getquota|getquotaroot|idle|response|recent|starttls|enable|unselect|close|logout|shutdown|open|socket"
        r"|read|readline|proxyauth|ParseFlags|Int2AP|Internaldate2tuple|Time2Internaldate"),
    "poplib": (
        r"user|pass_|apop|rpop|stls|top|uidl|capa|utf8|stat|list|retr|noop|rset|quit|close|getwelcome|set_debuglevel"),
    "ftplib": (
        r"login|connect|cwd|pwd|dir|nlst|mlsd|retrbinary|retrlines|size|quit|close|abort|set_\w+|getwelcome|prot_[pc]|ccc|auth"
        r"|getresp|voidresp|getline|getmultiline|sanitize|make(pasv|port)"),
    "paramiko": (
        r"connect|close|load_\w*host_keys|save_host_keys|get_\w+|set_\w+|open_sftp\w*|from_transport|from_private_key\w*|from_path"
        r"|from_file|from_text|start_client|auth_\w+|is_\w+|open_session|invoke_shell|invoke_subsystem|open_channel|recv\w*|exit_status_ready"
        r"|settimeout|gettimeout|setblocking|getpeername|makefile\w*|resize_pty|get|getfo|listdir\w*|l?stat|chdir|getcwd|normalize|readlink"
        r"|agent_auth|lookup|parse|renegotiate_keys|stop_thread|add|check|generate"),
    "kafka": (
        r"subscribe|unsubscribe|assign|assignment|poll|seek\w*|position|committed|commit\w*|partitions_for\w*|topics|beginning_offsets"
        r"|end_offsets|offsets_for_times|metrics|close|pause|paused|resume|highwater|bootstrap_connected|subscription|flush"
        r"|list_\w+|describe_\w+|get_\w+|check_version"),
    "pika": (
        r"channel|connect\w*|basic_get|basic_consume|start_consuming|stop_consuming|consume|basic_cancel|cancel|basic_qos|basic_recover"
        r"|close|process_data_events|add_\w+|is_\w+|sleep|confirm_delivery|call_later|remove_timeout|get_\w+|flow|open"),
    "neo4j": (
        r"driver|session|verify_\w+|get_\w+|close\w*|closed|execute_read|read_transaction|begin_transaction|commit|rollback|last_bookmarks?"
        r"|supports_\w+|\w+_auth|bookmark_manager|cancel|encrypted"),
    "smtplib": (
        r"connect|e?helo|ehlo_or_helo_if_needed|starttls|login|auth\w*|quit|close|noop|rset|has_extn|set_debuglevel|verify|vrfy|expn|help"
        r"|getreply|quoteaddr|quotedata"),
}.items()})

#: The methods of those clients that take a statement, whose text says whether they change something. A client's
#: own reading of it is `outside_sends`': SQL, Cypher, a mailbox's or a file server's command, or a shell's.
CLIENT_STATEMENTS: Mapping[str, re.Pattern[str]] = MappingProxyType({name: re.compile(takes) for name, takes in {
    "psycopg": r"execute|executemany|stream|copy",
    "psycopg_pool": r"execute|executemany",
    "psycopg2": r"execute|executemany|copy_expert",
    "pg8000": r"execute|executemany|run|prepare",
    "asyncpg": r"execute|executemany|fetch|fetchrow|fetchval|fetchmany|prepare|cursor|copy_from_query",
    "pymysql": r"execute|executemany|query",
    "aiomysql": r"execute|executemany|query",
    "MySQLdb": r"execute|executemany|query",
    "mysql": r"execute|executemany|cmd_query|cmd_query_iter|info_query",
    "pymssql": r"execute|executemany|execute_(non_query|query|row|scalar)",
    "pytds": r"execute|executemany|execute_scalar",
    "oracledb": r"execute|executemany|executemanyprepared|parse|prepare|fetch_df_\w+",
    "snowflake.connector": r"execute|executemany|execute_string|execute_async|describe",
    "databricks.sql": r"execute|executemany|execute_async",
    "clickhouse_connect": r"query\w*|command|raw_query|raw_stream",
    "clickhouse_driver": r"execute|executemany|execute_iter|execute_with_progress|query_dataframe",
    "trino": r"execute|executemany",
    "prestodb": r"execute|executemany",
    "redshift_connector": r"execute|executemany|run",
    "vertica_python": r"execute|executemany|copy",
    "cassandra": r"execute|execute_async|execute_concurrent\w*|prepare|execute_graph",
    "google.cloud.bigquery": r"query|query_and_wait",
    "impala": r"execute|executemany|execute_async|executemany_async",
    "hdbcli": r"execute|executemany|executemanyprepared|prepare",
    "neo4j": r"run|execute_query",
    "imaplib": r"uid|xatom",
    "ftplib": r"voidcmd|sendcmd|transfercmd|ntransfercmd|putcmd",
    "paramiko": r"exec_command|open|file",
    "pymongo": r"command|aggregate|cursor_command",
    "motor": r"command|aggregate|cursor_command",
    "redis": r"execute_command",
}.items()})

#: The methods that give back a part of the client itself: a cursor, a transaction, a collection. What any
#: other method gives back is data of the caller's own, whose methods send nothing.
CLIENT_PARTS = re.compile(
    r"cursor|connect\w*|acquire|begin|transaction|start_transaction|begin_transaction|raw_connection|connection|getconn|get_connection"
    r"|get_client|get_async_client|create_\w*(client|pool|connection\w*)|create_pool\w*|SessionPool|get_database|get_default_database"
    r"|get_collection|with_options|start_session|get_io_loop|pipeline|client|pubsub|json|ft|ts|bf|cf|cms|topk|tdigest|graph|from_url"
    r"|from_pool|master_for|slave_for|options|open_sftp\w*|get_transport|from_transport|open_session|open_channel|invoke_shell|channel"
    r"|session|driver|multi|initialize|register_script|get_topic|queue|prepare|using"
)


def client_named(library: str) -> str:
    """The client of `CLIENT_READS` that a dotted name comes from, the most exact one; "" for none."""
    found = [name for name in CLIENT_READS if library == name or library.startswith(f"{name}.")]
    return max(found, key=len, default="")
