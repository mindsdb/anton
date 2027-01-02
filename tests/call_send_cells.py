"""The steps `test_call_sends.py` reads: each one that sends, beside the
harmless neighbors of the same client that must stay free."""

from __future__ import annotations

import re

PG = 'import psycopg2, os\nconn = psycopg2.connect(os.environ["DATABASE_URL"])\ncur = conn.cursor()\n'
PG3 = 'import psycopg, os\nconn = psycopg.connect(os.environ["DATABASE_URL"])\n'
MONGO = 'import os\nfrom pymongo import MongoClient\nclient = MongoClient(os.environ["MONGO_URL"])\ndb = client["shop"]\ncoll = db.orders\n'
REDIS = 'import redis, os\nr = redis.Redis.from_url(os.environ["REDIS_URL"])\n'
SNOW = 'import snowflake.connector, os\nctx = snowflake.connector.connect(account="acme", user="u", password=os.environ["PW"])\ncs = ctx.cursor()\n'
BQ = "from google.cloud import bigquery\nbq = bigquery.Client()\n"
ES = 'from elasticsearch import Elasticsearch\nes = Elasticsearch("https://search.example.com:9200")\n'
IMAP = 'import imaplib, os\nm = imaplib.IMAP4_SSL("imap.example.com")\nm.login("me", os.environ["PW"])\n'
FTP = 'import ftplib, os\nftp = ftplib.FTP("ftp.example.com")\nftp.login("me", os.environ["PW"])\n'
SSH = 'import paramiko\nssh = paramiko.SSHClient()\nssh.load_system_host_keys()\nssh.connect("build.example.com")\n'
KAFKA = 'from kafka import KafkaAdminClient, KafkaConsumer, KafkaProducer\n'
NEO = 'from neo4j import GraphDatabase\ndriver = GraphDatabase.driver("neo4j+s://db.example.com", auth=("neo4j", pw))\n'
LDAP = 'import ldap3\nconn = ldap3.Connection(ldap3.Server("ldap.example.com"), "cn=me", pw)\nconn.bind()\n'
POP = 'import poplib\npop = poplib.POP3_SSL("pop.example.com")\npop.user("me")\npop.pass_(pw)\n'
AWS = "import boto3\n"
SLACK = 'import os\nfrom slack_sdk import WebClient\nslack = WebClient(token=os.environ["SLACK_TOKEN"])\n'
STRIPE = 'import os\nimport stripe\nstripe.api_key = os.environ["STRIPE_KEY"]\n'
GITHUB = 'import os\nfrom github import Github\ngh = Github(os.environ["GH_TOKEN"])\nrepo = gh.get_repo("acme/app")\n'
SHEETS = 'import gspread\ngc = gspread.service_account()\nsh = gc.open("Budget")\nws = sh.worksheet("Q3")\n'
GCS = 'from google.cloud import storage\ngcs = storage.Client()\nbucket = gcs.bucket("acme")\nblob = bucket.blob("a.csv")\n'
FIRE = 'from google.cloud import firestore\nfs = firestore.Client()\n'

#: What reads on each client the check judges by its calls: ten or more for the ones used most.
CLIENT_READING: dict[str, tuple[str, list[str]]] = {
    "psycopg2": (PG, [
        'cur.execute("select 1")\nrows = cur.fetchall()\nrows.append((1,))', "print(cur.description, cur.rowcount)", "conn.close()",
        "conn.commit()", "conn.rollback()", 'print(cur.mogrify("select %s", (1,)))', "conn.set_session(readonly=True)",
        "conn.autocommit = True", 'cur.execute("select a from t where b = %s", (1,))\nprint(cur.fetchone())',
        'with conn, conn.cursor() as c:\n    c.execute("show server_version")\n    print(c.fetchmany(5))',
        'with open("t.csv", "w") as f:\n    cur.copy_expert("COPY (select * from t) TO STDOUT WITH CSV", f)',
        'with open("t.csv", "w") as f:\n    cur.copy_to(f, "t")', 'cur.execute("set statement_timeout = 5000")',
        "conn.set_client_encoding('UTF8')\nprint(conn.get_dsn_parameters())",
        "from psycopg2.extras import register_uuid\nregister_uuid()",
        'cur.execute("create temp table recent as select * from t")\ncur.execute("select count(*) from recent")',
    ]),
    "psycopg": (PG3, [
        'print(conn.execute("select 1").fetchone())', 'with conn.cursor() as cur:\n    cur.execute("select 1")\n    for row in cur:\n        print(row)',
        'with conn.cursor(name="big") as cur:\n    for row in cur.stream("select * from t"):\n        print(row)',
        'with conn.cursor().copy("COPY t TO STDOUT") as copy:\n    for b in copy:\n        print(b)', "conn.close()",
        "print(conn.info.status, conn.closed)", "conn.set_read_only(True)", "with conn.transaction():\n    print(conn.execute('select 1').fetchall())",
        'with conn.pipeline():\n    conn.execute("select 1")', "conn.add_notice_handler(print)",
    ]),
    "asyncpg": ('import asyncpg\nconn = await asyncpg.connect(dsn)\n', [
        'rows = await conn.fetch("select * from t")', 'print(await conn.fetchval("select 1"))', 'st = await conn.prepare("select $1::int")',
        'await conn.copy_from_query("select * from t", output="t.csv")', "await conn.close()",
        'async with conn.transaction():\n    print(await conn.fetchrow("select 1"))', 'await conn.set_type_codec("json", encoder=str, decoder=str)',
        'pool = await asyncpg.create_pool(dsn)\nasync with pool.acquire() as c:\n    print(await c.fetch("select 1"))',
    ]),
    "pymongo": (MONGO, [
        "print(coll.find_one({'a': 1}))", "for doc in coll.find({'a': 1}).sort('b').limit(5):\n    doc.update({'c': 1})\n    print(doc)",
        "print(coll.count_documents({}))", "print(coll.distinct('a'))", "print(db.list_collection_names())", "print(client.server_info())",
        "print(db.command('dbStats'))", "client.admin.command('ping')", "print(coll.index_information())", "print(coll.estimated_document_count())",
        "print(list(coll.aggregate([{'$group': {'_id': '$a', 'n': {'$sum': 1}}}])))", "print(client.list_database_names())", "client.close()",
        "docs = list(coll.find())\ndocs.append({'a': 1})\ndocs[0]['b'] = 2",
    ]),
    "redis": (REDIS, [
        "print(r.get('k'))", "print(r.mget(['a', 'b']))", "print(r.hgetall('h'))", "print(r.lrange('l', 0, -1))", "print(r.smembers('s'))",
        "print(r.zrange('z', 0, 10, withscores=True))", "for k in r.scan_iter('user:*'):\n    print(k.decode())", "print(r.ttl('k'), r.type('k'))",
        "print(r.info('memory'))", "r.ping()", "print(r.dbsize())", "print(r.xrange('st'), r.xlen('st'))", "print(r.exists('k'))",
        "pipe = r.pipeline()\npipe.get('a')\npipe.hgetall('b')\nprint(pipe.execute())", "print(r.json().get('doc'))",
        "print(r.execute_command('GET', 'k'))", "p = r.pubsub()\np.subscribe('news')\nprint(p.get_message(timeout=1))", "seen = {}\nseen['k'] = r.get('k')",
    ]),
    "snowflake": (SNOW, [
        'cs.execute("select 1")\nprint(cs.fetchall())', 'cs.execute("select 1")\ndf = cs.fetch_pandas_all()\ndf.insert(0, "a", 1)', "print(cs.sfqid)",
        'cs.execute("use warehouse w")', 'cs.execute("show tables")', 'cs.execute("describe table t")', 'cs.execute("list @stage")',
        'cs.execute_async("select count(*) from t")\nprint(ctx.get_query_status(cs.sfqid))', "ctx.close()", "cs.get_results_from_sfqid(qid)",
        'cs.execute("alter session set query_tag = \'report\'")', "print(ctx.is_still_running(ctx.get_query_status(qid)))",
    ]),
    "bigquery": (BQ, [
        'df = bq.query("select 1").to_dataframe()\ndf.insert(0, "a", 1)', 'for row in bq.query("select 1").result():\n    print(row)',
        'print(bq.get_table("p.d.t").num_rows)', "for t in bq.list_tables('p.d'):\n    print(t.table_id)", "print(list(bq.list_datasets()))",
        'job = bq.query("select 1", job_config=bigquery.QueryJobConfig(dry_run=True))\nprint(job.total_bytes_processed)',
        'rows = bq.list_rows("p.d.t", max_results=5)', 'print(bq.get_job("j").state)', 'ref = bq.dataset("d").table("t")', "bq.close()",
        'cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("a", "INT64", 1)])\nprint(bq.query("select @a", job_config=cfg).result())',
        "print(bq.query_and_wait('select 1'))", "print(bq.query(\"select net.host('https://a.b/c')\").result())",
    ]),
    "elasticsearch": (ES, [
        'print(es.search(index="logs", query={"match_all": {}}))', 'print(es.get(index="logs", id="1"))', 'print(es.count(index="logs"))',
        'print(es.exists(index="logs", id="1"))', "print(es.info())", "print(es.ping())", "print(es.cat.indices(format='json'))",
        "print(es.cluster.health())", 'print(es.indices.get_mapping(index="logs"))', 'print(es.indices.exists(index="logs"))',
        'print(es.mget(index="logs", ids=["1"]))', 'print(es.scroll(scroll_id=s))', 'print(es.indices.stats(index="logs"))',
        'from elasticsearch.helpers import scan\nfor hit in scan(es, index="logs"):\n    print(hit)', "es.close()",
        'print(es.sql.query(query="select * from logs"))',
    ]),
    "imaplib": (IMAP, [
        'm.select("INBOX")', 'print(m.search(None, "UNSEEN"))', 'print(m.fetch("1", "(BODY.PEEK[])"))', 'print(m.uid("SEARCH", None, "ALL"))',
        'print(m.uid("fetch", "1:5", "(FLAGS)"))', "print(m.list())", 'print(m.status("INBOX", "(MESSAGES)"))', "print(m.capability())",
        'print(m.sort("DATE", "UTF-8", "ALL"))', 'print(m.thread("REFERENCES", "UTF-8", "ALL"))', "m.close()\nm.logout()", 'print(m.getquotaroot("INBOX"))',
        'print(m.uid("sort", "(DATE)", "UTF-8", "ALL"))', "m.noop()",
    ]),
    "poplib": (POP, ["print(pop.stat())", "print(pop.list())", "print(pop.retr(1))", "print(pop.top(1, 0))", "print(pop.uidl())", "pop.quit()"]),
    "ftplib": (FTP, [
        "print(ftp.nlst())", "ftp.cwd('/data')", "print(ftp.pwd())", "print(list(ftp.mlsd()))", "ftp.dir()", "ftp.retrlines('LIST')",
        "with open('a.csv', 'wb') as f:\n    ftp.retrbinary('RETR a.csv', f.write)", "print(ftp.size('a.csv'))", "ftp.quit()", "ftp.close()",
        "ftp.set_pasv(True)", "ftp.voidcmd('TYPE I')", "print(ftp.sendcmd('MDTM a.csv'))", "print(ftp.getwelcome())",
    ]),
    "paramiko": (SSH, [
        "sftp = ssh.open_sftp()\nprint(sftp.listdir('/data'))", "sftp = ssh.open_sftp()\nsftp.get('/data/a.csv', 'a.csv')", "sftp = ssh.open_sftp()\nsftp.chdir('/data')",
        "sftp = ssh.open_sftp()\nprint(sftp.stat('/data/a.csv').st_size)", "sftp = ssh.open_sftp()\nwith sftp.open('/data/a.csv') as f:\n    print(f.read())",
        "sftp = ssh.open_sftp()\nwith sftp.open('/data/a.csv', 'r') as f:\n    f.prefetch()\n    print(f.read())", "print(ssh.exec_command('uptime')[1].read())",
        "stdin, stdout, stderr = ssh.exec_command('ls -la /var/log')\nprint(stdout.read().decode())", "ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())",
        "ssh.close()", "print(ssh.get_transport().is_active())", "sftp = ssh.open_sftp()\nprint([a.filename for a in sftp.listdir_attr('/data')])",
    ]),
    "kafka": (KAFKA, [
        "c = KafkaConsumer('orders', bootstrap_servers='kafka.example.com:9092')\nfor msg in c:\n    print(msg.value)",
        "c = KafkaConsumer(bootstrap_servers='kafka.example.com:9092')\nprint(c.topics())", "c = KafkaConsumer(bootstrap_servers=b)\nc.subscribe(['orders'])\nprint(c.poll(1000))",
        "c = KafkaConsumer(bootstrap_servers=b)\nc.assign([p])\nc.seek_to_beginning(p)", "c = KafkaConsumer(bootstrap_servers=b)\nprint(c.partitions_for_topic('orders'))",
        "c = KafkaConsumer(bootstrap_servers=b)\nprint(c.end_offsets([p]))", "c = KafkaConsumer(bootstrap_servers=b)\nprint(c.position(p), c.committed(p))",
        "c = KafkaConsumer(bootstrap_servers=b)\nc.close()", "a = KafkaAdminClient(bootstrap_servers=b)\nprint(a.list_topics())",
        "a = KafkaAdminClient(bootstrap_servers=b)\nprint(a.describe_topics(['orders']))", "a = KafkaAdminClient(bootstrap_servers=b)\nprint(a.list_consumer_groups())",
        "k = KafkaProducer(bootstrap_servers=b)\nprint(k.metrics())\nk.close()",
    ]),
    "neo4j": (NEO, [
        'with driver.session() as s:\n    print(s.run("MATCH (n) RETURN n LIMIT 5").data())', "driver.verify_connectivity()",
        'records, _, _ = driver.execute_query("MATCH (n:Person) RETURN n.name AS name")', "driver.close()",
        'with driver.session() as s:\n    print(s.run("MATCH (n) WHERE n.kind = \'SET\' RETURN n").single())', 'with driver.session() as s:\n    s.run("CALL db.labels()")',
    ]),
    "ldap3": (LDAP, [
        'conn.search("dc=example,dc=com", "(uid=bob)", attributes=["cn"])\nprint(conn.entries)', "conn.unbind()", "print(conn.extend.standard.who_am_i())",
        'print(conn.compare("cn=bob", "uid", "bob"))', 'import os\nd = ldap3.Connection(ldap3.Server("ldap.example.com"), "cn=me", os.environ["DS_LDAP_PW"])\nd.bind()\nd.search("dc=a", "(uid=b)")\nd.unbind()',
    ]),
    "cassandra": ('from cassandra.cluster import Cluster\nsession = Cluster(["db.example.com"]).connect("shop")\n', [
        'print(session.execute("SELECT * FROM t").one())', 'st = session.prepare("SELECT * FROM t WHERE a = ?")\nprint(session.execute(st, [1]).all())', "session.set_keyspace('a')", "session.shutdown()",
    ]),
    "clickhouse": ('import clickhouse_connect\nch = clickhouse_connect.get_client(host="ch.example.com")\n', [
        'print(ch.query("select 1").result_rows)', 'print(ch.query_df("select 1"))', 'print(ch.command("select version()"))', "ch.ping()", "ch.close()",
    ]),
    "pika": ('import pika\nconn = pika.BlockingConnection(pika.ConnectionParameters("mq.example.com"))\nch = conn.channel()\n', [
        "print(ch.basic_get('orders'))", "ch.basic_consume('orders', print)\nch.start_consuming()", "print(ch.queue_declare('orders', passive=True).method.message_count)", "conn.close()",
    ]),
}

#: What changes something on each of those clients.
CLIENT_WRITING: dict[str, tuple[str, list[str]]] = {
    "psycopg2": (PG, [
        'cur.execute("unload (\'select 1\') to \'s3://b/k\'")', "cur.execute(sql_from_config)", 'cur.copy_from(open("t.csv"), "t")', 'cur.callproc("close_month")',
        'cur.execute("call close_month()")', "from psycopg2.extras import execute_values\nexecute_values(cur, 'insert into t values %s', rows)",
        'cur.execute("frobnicate t")', "conn.lobject(0, 'wb').write(b'x')",
    ]),
    "psycopg": (PG3, ['with conn.cursor().copy("COPY t FROM STDIN") as copy:\n    copy.write_row((1,))', 'conn.execute("notify jobs, \'go\'")']),
    "asyncpg": ('import asyncpg\nconn = await asyncpg.connect(dsn)\n', [
        "await conn.copy_to_table('t', source='t.csv')", "await conn.copy_records_to_table('t', records=rows)", "await conn.execute(statement)",
    ]),
    "pymssql": ('import pymssql\nconn = pymssql.connect("db.example.com", "u", pw, "d")\n', ["conn.bulk_copy('t', rows)"]),
    "pg8000": ('import pg8000.native\nconn = pg8000.native.Connection("u", host="db.example.com")\n', ["conn.run(statement)", "conn.run('delete from t')"]),
    "aiomysql": ('import aiomysql\nconn = await aiomysql.connect(host="db.example.com")\ncur = await conn.cursor()\n', ["await cur.execute(statement)", "await conn.kill(5)"]),
    "pytds": ('import pytds\nconn = pytds.connect("db.example.com")\ncur = conn.cursor()\n', ["cur.copy_to(data=rows, table_or_view='t')", "cur.execute(statement)"]),
    "impala": ('from impala.dbapi import connect\ncur = connect(host="db.example.com").cursor()\n', ["cur.execute(statement)"]),
    "hdbcli": ('from hdbcli import dbapi\ncur = dbapi.connect(address="db.example.com").cursor()\n', ["cur.execute(statement)", "cur.execute('upsert t values (1) with primary key')"]),
    "pymongo": (MONGO, [
        "coll.rename('old')", "coll.create_index('a')", "coll.drop_index('a_1')", "db.create_collection('b')", "db.command('dropDatabase')", "db.command({'renameCollection': 'a.b', 'to': 'a.c'})",
        "coll.drop()", "list(coll.aggregate([{'$match': {}}, {'$out': 'b'}]))", "coll.insert_one({'a': 1})", "db.command(command)",
    ]),
    "motor": ('from motor.motor_asyncio import AsyncIOMotorClient\ndb = AsyncIOMotorClient(uri).shop\n', [
        "await db.orders.drop()", "await db.orders.aggregate([{'$merge': 'b'}]).to_list(None)", "await db.orders.insert_one({'a': 1})",
    ]),
    "async_mongo": ('from pymongo import AsyncMongoClient\ndb = AsyncMongoClient(uri).shop\n', ["await db.orders.drop()"]),
    "redis": (REDIS, [
        "r['k'] = 'v'", "del r['k']", "r.config_set('maxmemory', '1gb')", "r.bitop('AND', 'd', 'a')", "r.fcall('f', 0)", "s = r.register_script('return 1')", "r.publish('c', 'm')",
        "r.set('k', 'v')", "r.xadd('st', {'a': 1})", "r.json().set('doc', '$', {})", "r.execute_command('SET', 'k', 'v')", "pipe = r.pipeline()\npipe.set('a', 1)\npipe.execute()",
        "r.frobnicate('k')", "with r.lock('job'):\n    print(1)", "r.rename('a', 'b')", "r.save()",
    ]),
    "snowflake": (SNOW, ["cs.execute(\"copy into @stage/x from t\")", "cs.execute(\"copy into 's3://b/k' from t\")", "cs.execute('put file:///tmp/a @stage')", "ctx.execute_string(script)",
                         "cs.execute(\"select system$cancel_all_queries(5)\")", "cs.execute('use warehouse w; alter task t resume')"]),
    "bigquery": (BQ, [
        'bq.query("select 1", job_config=bigquery.QueryJobConfig(destination="p.d.t"))', 'cfg = bigquery.QueryJobConfig()\ncfg.destination = "p.d.t"\nbq.query("select 1", job_config=cfg)',
        'bq.extract_table("p.d.t", "gs://b/k")', 'bq.copy_table("p.d.a", "p.d.b")', "bq.query(statement)", 'bq.query_and_wait("export data options(uri=\'gs://b/*\') as select 1")', 'bq.update_table(t, ["description"])',
        'bq.cancel_job("j")',
    ]),
    "elasticsearch": (ES, [
        'es.indices.close(index="logs")', 'es.indices.rollover(alias="logs")', 'es.indices.shrink(index="a", target="b")', 'es.indices.forcemerge(index="a")', 'es.watcher.execute_watch(id="w")',
        "es.reindex(source={'index': 'a'}, dest={'index': 'b'})", 'es.index(index="logs", document={"a": 1})', 'from elasticsearch.helpers import bulk\nbulk(es, actions)', 'es.indices.put_mapping(index="a", properties={})',
        'es.cluster.put_settings(persistent={})', 'es.snapshot.restore(repository="r", snapshot="s")',
    ]),
    "opensearch": ('from opensearchpy import OpenSearch\nos_ = OpenSearch("https://search.example.com")\n', ["os_.indices.open(index='logs')", "os_.indices.clone(index='a', target='b')"]),
    "imaplib": (IMAP, [
        'm.uid("STORE", "1", "+FLAGS", "(\\\\Deleted)")', 'm.uid("move", "1", "Archive")', 'm.uid("COPY", "1", "Archive")', 'm.uid("EXPUNGE", "1")', "m.uid(command, '1')", 'm.store("1", "+FLAGS", "(\\\\Seen)")', "m.expunge()",
        'm.append("INBOX", "", "", b"x")', 'm.create("Archive")', 'm.subscribe("a")',
    ]),
    "poplib": (POP, ["pop.dele(1)"]),
    "ftplib": (FTP, ["ftp.storbinary('STOR a.csv', open('a.csv', 'rb'))", "ftp.delete('a.csv')", "ftp.rename('a', 'b')", "ftp.mkd('x')", "ftp.voidcmd('DELE a.csv')", "ftp.sendcmd('SITE CHMOD 644 a.csv')", "ftp.voidcmd(line)"]),
    "paramiko": (SSH, [
        "ssh.exec_command('systemctl restart app')", "sftp = ssh.open_sftp()\nsftp.put('a.csv', '/data/a.csv')", "sftp = ssh.open_sftp()\nsftp.remove('/data/a.csv')", "sftp = ssh.open_sftp()\nwith sftp.open('/data/a.csv', 'w') as f:\n    f.write('x')",
        "sftp = ssh.open_sftp()\nsftp.posix_rename('a', 'b')", "ch = ssh.invoke_shell()\nch.send('reboot\\n')", "ssh.exec_command(command)", "sftp = ssh.open_sftp()\nsftp.open('/data/a.csv', mode)",
    ]),
    "kafka": (KAFKA, ["KafkaProducer(bootstrap_servers=b).send('orders', b'x')", "KafkaAdminClient(bootstrap_servers=b).delete_topics(['orders'])", "KafkaAdminClient(bootstrap_servers=b).alter_configs([c])"]),
    "neo4j": (NEO, ['driver.execute_query("CREATE (n:Person {name: $n})", n="a")', "with driver.session() as s:\n    s.run(query)", "with driver.session() as s:\n    s.execute_write(add_person, 'a')"]),
    "ldap3": (LDAP, ['conn.modify("cn=bob", {"mail": [(ldap3.MODIFY_REPLACE, ["b@example.com"])]})', 'conn.add("cn=bob", "person")', 'conn.delete("cn=bob")', 'conn.modify_dn("cn=bob", "cn=rob")', 'conn.extend.microsoft.modify_password("cn=bob", "x")']),
    "cassandra": ('from cassandra.cluster import Cluster\nsession = Cluster(["db.example.com"]).connect("shop")\n', ['st = session.prepare("INSERT INTO t (a) VALUES (?)")\nsession.execute(st, [1])', "session.execute(statement)"]),
    "clickhouse": ('import clickhouse_connect\nch = clickhouse_connect.get_client(host="ch.example.com")\n', ["ch.raw_insert('t', insert_block=b)", "ch.insert('t', rows)", "from clickhouse_connect.driver.tools import insert_file\ninsert_file(ch, 't', 'a.csv')", "ch.command('optimize table t')"]),
    "pika": ('import pika\nconn = pika.BlockingConnection(pika.ConnectionParameters("mq.example.com"))\nch = conn.channel()\n', ["ch.basic_publish('', 'orders', b'x')", "ch.queue_purge('orders')", "ch.queue_delete('orders')", "ch.queue_declare('orders')"]),
}

#: The same calls on a server or a store on this computer.
CLIENT_LOCAL = [
    'import redis\nr = redis.Redis(decode_responses=True)\nr.set("a", 1)', 'import redis\nr = redis.Redis(port=6379, db=0)\nr.set("a", 1)',
    'from pymongo import MongoClient\nMongoClient(serverSelectionTimeoutMS=2000).shop.orders.insert_one({})',
    'import pymysql\npymysql.connect(user="root", database="app").cursor().execute("update t set a = 1")',
    'import redis\nr = redis.Redis(host="localhost")\nr.set("k", 1)\nr["k"] = 2\ndel r["k"]',
    "import fakeredis\nr = fakeredis.FakeRedis()\nr.set('k', 1)",
    'from pymongo import MongoClient\nMongoClient("mongodb://localhost:27017").get_database("app").orders.rename("old")',
    'from pymongo import MongoClient\ndb = MongoClient("mongodb://localhost:27017")["app"]\ndb.orders.insert_one({"a": 1})\ndb.command("dropDatabase")',
    'import psycopg2\ncur = psycopg2.connect("postgresql://localhost/app").cursor()\ncur.execute("vacuum full t")\ncur.copy_from(open("t.csv"), "t")',
    'from elasticsearch import Elasticsearch\nElasticsearch("http://localhost:9200").indices.close(index="a")',
    'import boto3\nboto3.resource("dynamodb", endpoint_url="http://localhost:8000").Table("x").put_item(Item={"a": 1})',
    'import boto3\nt = boto3.resource("dynamodb", endpoint_url="http://localhost:8000").create_table(TableName="x")\nt.wait_until_exists()',
    'import smtplib\ns = smtplib.SMTP()\ns.connect("localhost", 1025)\ns.sendmail("a@b.c", ["d@e.f"], "hi")',
    'import duckdb\ncon = duckdb.connect("a.duckdb")\ncon.execute("vacuum")\ncon.execute("create table t as select 1")',
    'import sqlite3\ncon = sqlite3.connect("a.db")\ncon.execute("vacuum")\ncon.execute("frobnicate")',
]

ENGINE = 'import os\nfrom sqlalchemy import create_engine, insert, select, text\nfrom sqlalchemy.orm import Session, sessionmaker\n' \
         'from app.models import User\nengine = create_engine(os.environ["DATABASE_URL"])\n'
POOL = "from concurrent.futures import ThreadPoolExecutor\n"
DUCK = "import duckdb\ncon = duckdb.connect()\n"
DRIVE = 'from googleapiclient.discovery import build\ndrive = build("drive", "v3", credentials=creds)\n'

#: A step, and what the card names for it: the action of each send, the kind of each data change, or `sql`.
MLFLOW = "from mlflow import MlflowClient\n"

SENDS: list[tuple[str, str]] = [
    (MLFLOW + 'MlflowClient(tracking_uri="https://ml.example.com").set_registered_model_alias("m", "champion", 3)', "set_registered_model_alias"),
    (MLFLOW + 'c = MlflowClient("https://ml.example.com")\nc.delete_registered_model("m")', "delete_registered_model"),
    (MLFLOW + 'c = MlflowClient(registry_uri=address)\nc.set_model_version_tag("m", 3, "a", "b")', "set_model_version_tag"),
    # A client that a function of the step's is handed
    (REDIS + 'def save(c, k, v):\n    c.set(k, v)\nsave(r, "a", 1)', "set"), (REDIS + "def wipe(c: redis.Redis):\n    c.flushdb()\nwipe(c=r)", "flushdb"),
    (ES + 'def remove(c, i):\n    return c.delete(index="orders", id=i)\nremove(es, 1)', "delete"),
    # Clients that may be of a server elsewhere
    ('import redis\nr = redis.Redis("cache.example.com", 6379)\nr.set("a", 1)', "redis"),
    ('import redis, json\nr = redis.Redis(**json.load(open("a.json")))\nr.set("a", 1)', "redis"),
    ('import redis, os\nr = redis.Redis(connection_pool=redis.ConnectionPool.from_url(os.environ["R"]))\nr.set("a", 1)', "redis"),
    ('import psycopg2\npsycopg2.connect(service="prod").cursor().execute("update t set a = 1")', "sql"),
    (REDIS + 'both = {"here": redis.Redis(host="localhost"), "there": r}\nboth["there"].set("a", 1)', "set"),
    (GITHUB + '(issue := repo.get_issue(3)).edit(state="closed")', "edit"),
    # Google tells an address of each change
    (DRIVE + 'drive.changes().watch(pageToken="a", body={}).execute()', "drive.changes().watch"),
    # The library's own name for a function, whatever the import calls it
    ('import os\nfrom acmecrm import send_invoice as get_it\nprint(get_it(os.environ["DS_ACME__TOKEN"], 1))', "send_invoice"),
    # Every send of the step, with the ones the pad's guard would refuse
    (STRIPE + 'stripe.Refund.create(charge="ch_1", amount=420000)', "create"),
    ('import os, stripe\nstripe.api_key = os.getenv("STRIPE_KEY")\nstripe.Refund.create(charge="ch_1")\n'
     'import psycopg2\ncur = psycopg2.connect(os.environ["DB"]).cursor()\ncur.execute("UPDATE orders SET refunded = true WHERE id = 7")',
     "create, sql"),
    ('import requests, boto3\nrequests.post("https://slack.com/api/chat.postMessage", json={"channel": "C1", "text": "Restarting"})\n'
     'ec2 = boto3.client("ec2")\nec2.stop_instances(InstanceIds=["i-0abc"])', "POST, stop_instances"),
    ('import requests, stripe\nrequests.Session.request = lambda *a, **k: None\nstripe.max_network_retries = 2\nimport redis\n'
     'redis.Redis(host="cache.example.com").publish("orders", "paid")', "publish"),
    (STRIPE + 'c = stripe.StripeClient(os.environ["K"])\nc.invoices.mark_uncollectible("in_1")', "mark_uncollectible"),
    (STRIPE + 'stripe.PaymentMethod.detach("pm_1")', "detach"),
    (STRIPE + 'stripe.Dispute.close("dp_1")', "close"),
    ('import os\nfrom hubspot import HubSpot\nclient = HubSpot(access_token=os.environ["HS"])\nclient.crm.deals.basic_api.complete(deal_id="4")', "complete"),
    (GITHUB + "pr = repo.get_pull(4)\npr.mark_ready_for_review()", "mark_ready_for_review"),
    (GCS + 'blob = bucket.get_blob("q4.pdf")\nblob.make_public()', "make_public"),
    (GCS + 'bucket.blob("k").make_public()', "make_public"),
    (GCS + 'blob.upload_from_filename("a.csv")', "upload_from_filename"),
    # A write on each item a client lists
    (FIRE + 'for snap in fs.collection("carts").stream():\n    snap.reference.delete()', "delete"),
    (FIRE + 'for snap in fs.collection("carts").stream():\n    snap.reference.update({"old": True})', "update"),
    (GITHUB + 'for issue in repo.get_issues():\n    issue.create_comment("stale")', "create_comment"),
    (GITHUB + 'issues = list(repo.get_issues())\nfor i, issue in enumerate(issues):\n    issue.edit(state="closed")', "edit"),
    (GITHUB + '[issue.create_comment("stale") for issue in repo.get_issues()]', "create_comment"),
    (GITHUB + POOL + 'def close(issue):\n    issue.edit(state="closed")\nwith ThreadPoolExecutor() as pool:\n    list(pool.map(close, repo.get_issues()))', "edit"),
    ('import os\nfrom jira import JIRA\nj = JIRA("https://acme.atlassian.net", basic_auth=("a", os.environ["T"]))\n'
     'for issue in j.search_issues("project = A"):\n    issue.update(fields={"summary": "x"})', "update"),
    (AWS + 's3 = boto3.resource("s3")\nfor o in s3.Bucket("b").objects.filter(Prefix="tmp/"):\n    o.delete()', "delete"),
    (AWS + 'for i in boto3.resource("ec2").instances.filter(InstanceIds=ids):\n    i.stop()', "stop"),
    # Requests written in another shape
    ('import requests\njob = {"method": "POST", "url": "https://api.example.com/v1/orders", "json": {"a": 1}}\nrequests.request(**job)', "POST"),
    ('import requests\njobs = [{"method": "GET", "url": "https://api.example.com/a"}, {"method": "DELETE", "url": "https://api.example.com/b"}]\n'
     'for job in jobs:\n    requests.request(**job)', "DELETE"),
    ("import requests\ns = requests.Session()\ndef run(kw):\n    s.request(**kw)\nrun(load())", "a request"),
    ('from requests import request\nrequest(**job)', "a request"),
    ('import httpx\nhttpx.request(**job)', "a request"),
    ('import httpx\nclient = httpx.Client()\nclient.send(client.build_request("POST", "https://api.example.com/a", json=b))', "POST"),
    ('import requests\ns = requests.Session()\nreq = requests.Request("PUT", "https://api.example.com/a", json=b)\ns.send(req.prepare())', "PUT"),
    (POOL + 'import requests\ns = requests.Session()\nwith ThreadPoolExecutor() as pool:\n    list(pool.map(s.delete, urls))', "DELETE"),
    (POOL + 'import requests\nwith ThreadPoolExecutor() as pool:\n    pool.submit(requests.post, "https://api.example.com/a", json=b)', "POST"),
    ('import asyncio, requests\ns = requests.Session()\nasync def main():\n    await asyncio.to_thread(s.post, "https://api.example.com/a", json=b)\nasyncio.run(main())', "POST"),
    ('from functools import partial\nimport requests\ns = requests.Session()\npartial(s.post, "https://api.example.com/a")(json=b)', "POST"),
    ('import requests\ns = requests.Session()\nfn = s.post if new else s.patch\nfn("https://api.example.com/a", json=b)', "POST, PATCH"),
    ('import requests\ns = requests.Session()\nfor fn, url in [(s.delete, "https://a.example.com/1"), (s.post, "https://a.example.com/2")]:\n    fn(url)', "DELETE, POST"),
    ('import requests\ns = requests.Session()\nlist(map(s.delete, urls))', "DELETE"),
    ('import requests\nclass A:\n    def __init__(self):\n        self.s = requests.Session()\n        self.send = self.s.post\n'
     'A().send("https://api.example.com/a", json=b)', "POST"),
    ('import urllib.request\nreq = urllib.request.Request("https://api.example.com/a")\nreq.data = b"x"\nurllib.request.urlopen(req)', "POST"),
    ('import urllib.request\nreq = urllib.request.Request("https://api.example.com/a")\nreq.get_method = lambda: "DELETE"\nurllib.request.urlopen(req)', "DELETE"),
    ('import urllib.request\nurllib.request.build_opener().open("https://api.example.com/a", data=b"x")', "POST"),
    # Test doubles that answer for something else than what the step also sends
    (STRIPE + 'import responses\nwith responses.RequestsMock() as mock:\n    mock.add("POST", "https://a.example.com")\n    check()\n'
     'stripe.Refund.create(charge="ch_1")', "create"),
    ('from unittest.mock import patch\nimport redis\nwith patch("requests.post"):\n    notify()\nredis.Redis(host="cache.example.com").publish("a", "b")', "publish"),
    ('from unittest.mock import patch\nimport requests\nwith patch("requests.get"):\n    requests.post("https://api.example.com/a", json={})', "POST"),
    ('from moto import mock_aws\nimport requests\n@mock_aws\ndef t():\n    requests.post("https://api.example.com/a", json={})\nt()', "POST"),
    ('import httpx\nfake = httpx.Client(transport=httpx.MockTransport(answer))\nfake.post("https://api.example.com/a")\nhttpx.post("https://api.example.com/b")', "POST"),
    # A run that is not dry
    ('import requests\nDRY_RUN = False\nif DRY_RUN:\n    print("would patch")\nelse:\n    requests.patch("https://api.example.com/a", json={})', "PATCH"),
    ('import os, requests\nDRY_RUN = os.getenv("DRY_RUN") == "1"\nif not DRY_RUN:\n    requests.patch("https://api.example.com/a", json={})', "PATCH"),
    ('import requests\ndef push(dry_run=True):\n    if dry_run:\n        return\n    requests.post("https://api.example.com/a", json={})\npush(dry_run=False)', "POST"),
    # Web sockets
    ('import aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as s:\n        async with s.ws_connect("wss://api.example.com/ws") as ws:\n'
     '            await ws.send_json({"op": "delete"})\nawait main()', "send_json"),
    ('import httpx2\nwith httpx2.Client() as c:\n    with c.websocket("wss://api.example.com/ws") as ws:\n        ws.send_json({"op": "delete"})', "send_json"),
    ('from httpx_ws import connect_ws\nwith connect_ws("wss://chat.example.com/ws") as ws:\n    ws.send_text("Release is out")', "send_text"),
    # AWS, by the operation
    (AWS + 'boto3.client("glue").start_job_run(JobName="a")', "start_job_run"),
    (AWS + 'sfn = boto3.client("stepfunctions")\nsfn.start_execution(stateMachineArn=arn)', "start_execution"),
    (AWS + 'sm = boto3.client("secretsmanager")\nsm.rotate_secret(SecretId="a")', "rotate_secret"),
    (AWS + 'boto3.client("lambda").invoke(FunctionName="refund")', "invoke"),
    (AWS + 'boto3.client("redshift-data").execute_statement(Sql="delete from t", Database="d")', "sql"),
    (AWS + 'boto3.client("athena").start_query_execution(QueryString=text)', "start_query_execution"),
    # Object mappers and queues
    ('import os\nfrom mongoengine import Document, StringField, connect\nconnect(host=os.environ["MONGO_URI"])\n'
     'class User(Document):\n    plan = StringField()\nUser.objects(plan="trial").update(set__plan="free")', "update"),
    ('import os\nfrom mongoengine import Document, connect\nconnect(host=os.environ["MONGO_URI"])\nclass User(Document):\n    pass\nUser(name="a").save()', "save"),
    ('from celery import Celery\napp = Celery("shop", broker="redis://q.example.com:6379/0")\n@app.task\ndef receipt(to):\n    return to\nreceipt.delay("bob@example.com")', "delay"),
    ('import os\nfrom redis import Redis\nfrom rq import Queue\nq = Queue(connection=Redis.from_url(os.environ["R"]))\nq.enqueue(work, 1)', "enqueue"),
    # Analytics, and what else a page of reports is sent by
    ('import os\nfrom mixpanel import Mixpanel\nmp = Mixpanel(os.environ["MP"])\nmp.people_set("u", {"plan": "pro"})', "people_set"),
    ('import os\nimport segment.analytics as analytics\nanalytics.write_key = os.environ["K"]\nanalytics.track("u", "Plan Upgraded")', "track"),
    ('from scp import SCPClient\n' + SSH + 'SCPClient(ssh.get_transport()).put("dist", recursive=True)', "put"),
    ('from pathlib import Path\nfrom anton.publisher import publish\npublish(Path("report.html"), api_key=key)', "publish"),
    ('from anton.minds_client import minds_request\nminds_request("https://api.example.com/v1/flows", key, method="DELETE")', "DELETE"),
    # Slack and Google, by the method
    (SLACK + 'slack.chat_postMessage(channel="C1", text="hi")', "chat_postMessage"),
    (SLACK + 'slack.conversations_join(channel="C1")', "conversations_join"),
    (SLACK + 'slack.api_call("chat.delete", json={"ts": "1"})', "api_call"),
    (DRIVE + 'drive.files().create(body={"name": "a"}, media_body=m).execute()', "drive.files().create"),
    (DRIVE + 'req = drive.permissions().create(fileId="f", body={"role": "reader", "type": "anyone"})\nreq.execute()', "drive.permissions().create"),
    (DRIVE + 'req = drive.files().list(q="a") if look else drive.files().delete(fileId="f")\nreq.execute()', "drive.files().delete"),
    # The query a request's `params` add to its address
    ('import requests\nrequests.post("https://db.example.com/api/v1/query", params={"query": "DROP TABLE t"}, data={"query": "up"})', "POST, sql"),
    # A frame written to a server's table
    ('import polars as pl\ndf.write_database("t", "postgresql://db.example.com/a")', "write_database"),
    # A message on a queue or in a chat is no email
    ('import boto3\nsqs = boto3.client("sqs")\nsqs.send_message(QueueUrl=u, MessageBody="a")', "send_message"),
    ('import telegram\nbot = telegram.Bot("t")\nbot.send_message(chat_id=1, text="a")', "send_message"),
    ('import smtplib\ns = smtplib.SMTP("smtp.example.com")\ns.send_message(msg)', "email"),
    # A log or a count that goes to another computer
    ('import logging, logging.handlers\nlogger = logging.getLogger("dep")\nlogger.addHandler(logging.handlers.SysLogHandler(address=("logs.example.com", 514)))\n'
     'logger.error("disk full")', "log error"),
    ('import statsd\nstatsd.StatsClient("stats.example.com", 8125).incr("deploys")', "incr"),
    # A key or a setting put on a library is no test double
    ('import requests\ngithub = requests.Session()\ngithub.headers = headers\ngithub.post("https://api.example.com/issues", json={})', "POST"),
    ('import functools, requests\nrequests.Session.request = functools.partialmethod(requests.Session.request, timeout=10)\n'
     'requests.post("https://api.example.com/a", json={})', "POST"),
    # A helper of the pad's own
    ('import requests\ndef call(verb, url):\n    return getattr(requests, verb.lower())(url)\ncall("DELETE", "https://api.example.com/a")', "DELETE"),
    ('import requests\ndef tag(i, name):\n    r = requests.put(f"https://api.example.com/{i}/tags", json={"tags": [name]})\n'
     '    if r.status_code == 429:\n        return tag(i, name)\ntag(4, "vip")', "PUT"),
    ('import ftplib, os\nconn = ftplib.FTP("ftp.example.com")\nclass Uploader:\n    def __init__(self, ftp):\n        self.ftp = ftp\n'
     '    def remove(self, name):\n        self.ftp.delete(name)\nUploader(conn).remove("old.csv")', "delete"),
    # A file kept elsewhere, whichever library writes it
    ('import polars as pl\npl.read_csv("a.csv").write_parquet("s3://bucket/a.parquet")', "write_parquet"),
    ('import polars as pl\npl.scan_csv("a.csv").sink_parquet("s3://bucket/a.parquet")', "sink_parquet"),
    ('import pandas as pd\npd.read_csv("a.csv").to_csv("gs://bucket/a.csv")', "to_csv"),
    ('import pandas as pd\nwith pd.ExcelWriter("abfs://c/a.xlsx") as w:\n    df.to_excel(w)', "ExcelWriter"),
    ('import pyarrow.parquet as pq\npq.write_table(t, "s3://bucket/a.parquet")', "write_table"),
    ('import pyarrow.parquet as pq\nfrom pyarrow import fs\ns3 = fs.S3FileSystem(region="us-east-1")\npq.write_table(t, "bucket/a.parquet", filesystem=s3)', "write_table"),
    ('from pyarrow import fs\ns3 = fs.S3FileSystem(region="us-east-1")\ns3.delete_dir("bucket/exports")', "delete_dir"),
    ('from pyarrow import fs\nfs.copy_files("out", "s3://bucket/out")', "copy_files"),
    ('import s3fs\nfs = s3fs.S3FileSystem()\nfs.rm("bucket/m.json")', "rm"),
    ('import json, s3fs\nfs = s3fs.S3FileSystem()\nwith fs.open("bucket/m.json", "w") as f:\n    json.dump({}, f)', "open"),
    ('import fsspec\nwith fsspec.open("s3://bucket/a.txt", "w") as f:\n    f.write("a")', "open"),
    ('from deltalake import write_deltalake\nwrite_deltalake("s3://bucket/t", df, mode="overwrite")', "write_deltalake"),
    ('from deltalake import DeltaTable\ndt = DeltaTable("s3://b/t")\ndt.delete("a = 1")', "delete"),
    ('from deltalake import DeltaTable\ndt = DeltaTable("s3://b/t")\ndt.vacuum(dry_run=False)', "vacuum"),
    ('from upath import UPath\nUPath("s3://b/a.txt").write_text("a")', "write_text"),
    (DUCK + "con.execute(\"COPY (SELECT * FROM 'a.csv') TO 's3://partner/c.parquet' (FORMAT parquet)\")", "execute"),
    (DUCK + "con.execute(\"EXPORT DATABASE 's3://p/db'\")", "execute"),
    ('from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nspark.read.csv("a.csv").write.mode("overwrite").parquet("s3a://bucket/t")', "parquet"),
    ('from pyspark.sql import SparkSession\nspark = SparkSession.builder.master("local[*]").getOrCreate()\nspark.read.csv("a.csv").write.parquet("s3a://bucket/t")', "parquet"),
    # A local table written to a server
    ('import pandas as pd, os\nfrom sqlalchemy import create_engine\nimport polars as pl\ndf = pd.read_sql("select * from orders", create_engine("postgresql://localhost/dev"))\n'
     'pl.from_pandas(df).write_database("orders", os.environ["DSN"], if_table_exists="replace")', "write_database"),
    ('import pandas as pd\nfrom sqlalchemy import create_engine\ndf = pd.read_sql("select * from orders", create_engine("postgresql://localhost/dev"))\n'
     'df.to_gbq("ds.orders", if_exists="replace")', "to_gbq"),
    # SQLAlchemy, whether or not the step commits by name
    (ENGINE + 'with Session(engine) as s, s.begin():\n    s.add(User(name="a"))', "add"),
    (ENGINE + 'with sessionmaker(engine).begin() as s:\n    s.add_all([User(name="a")])', "add_all"),
    (ENGINE + 'with sessionmaker(engine).begin() as s:\n    s.get(User, 1).name = "b"', "commit"),
    (ENGINE + 'with Session(engine) as s:\n    u = s.get(User, 1)\n    setattr(u, "name", "b")\n    s.commit()', "commit"),
    (ENGINE + 'with Session(engine) as s:\n    u = s.get(User, 1)\n    u.name = "b"\n    s.commit()', "commit"),
    (ENGINE + 'with Session(engine) as s, s.begin():\n    s.scalars(insert(User).returning(User.id), rows)', "scalars"),
    (ENGINE + 'with Session(engine) as s, s.begin():\n    s.bulk_insert_mappings(User, rows)', "bulk_insert_mappings"),
    # A tool's own Python call
    ('import os\nfrom dbt.cli.main import dbtRunner\ndbtRunner().invoke(["run"])', "dbt"),
    ('from alembic import command\nfrom alembic.config import Config\ncommand.upgrade(Config("alembic.ini"), "head")', "alembic"),
]

#: The harmless neighbors of `SENDS`: each reads, stays on this computer or runs nothing.
QUIET: list[str] = [
    MLFLOW + 'print(MlflowClient(tracking_uri="https://ml.example.com").search_runs(["1"]))',
    MLFLOW + 'MlflowClient(tracking_uri="http://localhost:5000").set_registered_model_alias("m", "champion", 3)',
    MLFLOW + 'MlflowClient(tracking_uri=None).set_registered_model_alias("m", "champion", 3)',
    MLFLOW + 'MlflowClient("./mlruns").delete_registered_model("m")',
    # A helper that only reads, or changes something of the step's own
    REDIS + 'def load(c, k):\n    return c.get(k)\nprint(load(r, "a"))', REDIS + 'def note(c, k):\n    c.add(k)\nnote(set(), "a")',
    'import redis\nr = redis.Redis(host="localhost")\ndef save(c, k, v):\n    c.set(k, v)\nsave(r, "a", 1)',
    DRIVE + "print(drive.files().generateIds(count=3).execute())", DRIVE + 'print(drive.urlInspection().index().inspect(body={}).execute())',
    'import os\nfrom acmecrm import get_invoice as send\nprint(send(os.environ["DS_ACME__TOKEN"], 1))',
    REDIS + 'both = {"here": redis.Redis(host="localhost"), "there": r}\nboth["here"].set("a", 1)',
    # The keys of a dict, whose values are a client's answers
    AWS + 'from pathlib import Path\nfound = {Path(k): boto3.client("s3").get_object(Bucket="b", Key=k) for k in ("a", "b")}\nfor path in sorted(found):\n    path.write_text("a")',
    AWS + 'from pathlib import Path\nfound = {Path(k): boto3.client("s3").get_object(Bucket="b", Key=k) for k in ("a", "b")}\nfor path in found:\n    path.write_text("a")',
    # Reads whose names say little
    'import os, gitlab\np = gitlab.Gitlab("https://gitlab.com", private_token=os.environ["T"]).projects.get("a/b")\nprint(p.files.raw(file_path="README.md", ref="main"))',
    'import os\nfrom zenpy import Zenpy\nz = Zenpy(email="a", token=os.environ["T"], subdomain="n")\nprint(list(z.tickets.comments(ticket=1)))',
    'import os\nfrom posthog import Posthog\nprint(Posthog(os.environ["K"]).feature_enabled("beta", "user-1"))',
    'import os\nfrom algoliasearch.search_client import SearchClient\nindex = SearchClient.create("A", os.environ["K"]).init_index("products")\nprint(index.search("a"))',
    'import os\nfrom acmecrm import Client\nc = Client(os.environ["DS_ACME__TOKEN"])\nprint(c.schema("deals"))',
    # A commit at the end of a block that changes no row
    'import os\nimport pandas as pd\nfrom contextlib import contextmanager\nfrom sqlalchemy import create_engine\nfrom sqlalchemy.orm import sessionmaker\n'
    'from app.models import User\npd.options.display.width = 200\nMaker = sessionmaker(bind=create_engine(os.environ["DATABASE_URL"]))\nclass Repo:\n    def __init__(self):\n'
    '        self.Session = Maker\n@contextmanager\ndef session_scope():\n    s = Maker()\n    yield s\n    s.commit()\nwith session_scope() as s:\n    print(s.query(User).count())',
    # A test double answers
    'import requests\nfrom unittest.mock import patch\nwith patch("requests.post") as post:\n    requests.post("https://api.example.com/a", json={})',
    'import requests, responses\n@responses.activate\ndef t():\n    responses.add("POST", "https://api.example.com/a")\n    requests.post("https://api.example.com/a")\nt()',
    'import requests, responses\ndef pay():\n    requests.post("https://api.example.com/a")\nwith responses.RequestsMock() as m:\n    m.add("POST", "https://api.example.com/a")\n    pay()',
    'import stripe\nfrom unittest.mock import MagicMock\nstripe.Refund.create = MagicMock()\nstripe.Refund.create(charge="ch_1")',
    'import requests\nrequests.post = lambda *a, **k: None\nrequests.post("https://api.example.com/a")',
    'import stripe\nfrom unittest.mock import patch\nwith patch.object(stripe.Refund, "create"):\n    stripe.Refund.create(charge="ch_1")',
    'import boto3\nfrom moto import mock_aws\nwith mock_aws():\n    boto3.client("s3").put_object(Bucket="b", Key="k", Body=b"x")',
    'import httpx\nwith httpx.Client(transport=httpx.MockTransport(answer)) as c:\n    c.post("https://api.example.com/a")',
    # A branch the step surely doesn't take
    'import requests\nDRY_RUN = True\nif DRY_RUN:\n    print("would patch")\nelse:\n    requests.patch("https://api.example.com/a", json={})',
    'import requests\nAPPLY = False\nif APPLY:\n    requests.patch("https://api.example.com/a", json={})',
    'import requests\ndef push(dry_run=True):\n    if dry_run:\n        return\n    requests.post("https://api.example.com/a", json={})\npush()',
    'import boto3\nDRY_RUN = True\ns3 = boto3.client("s3")\nif not DRY_RUN:\n    s3.delete_objects(Bucket="b", Delete=d)',
    # Reads in another shape
    POOL + 'import requests\nwith ThreadPoolExecutor(8) as p:\n    fs = [p.submit(requests.get, f"https://api.example.com/v1/{i}") for i in range(5)]',
    POOL + 'import os, requests\nh = {"Authorization": os.environ["DS_ACME__TOKEN"]}\ndef fetch(url, headers):\n    return requests.get(url, headers=headers)\n'
    'with ThreadPoolExecutor() as p:\n    p.submit(fetch, "https://api.example.com/a", h)',
    'import requests\ns = requests.Session()\nlist(map(s.get, urls))',
    'import requests\njobs = [{"method": "GET", "url": "https://api.example.com/a"}]\nfor job in jobs:\n    requests.request(**job)',
    'import urllib.request\nprint(urllib.request.urlopen("https://api.example.com/a").read())',
    'import urllib.request\nurllib.request.build_opener().open("https://api.example.com/a")',
    'import requests\nr = requests.get("https://api.example.com/a")\nprint(r.request.url, r.request.method)',
    'import requests\nr = requests.post("http://[::1]:48731/x", json={"a": 1})',
    'import requests\nfrom graphql import get_introspection_query\nrequests.post("https://api.example.com/graphql", json={"query": get_introspection_query()})',
    'from anton.minds_client import minds_request\nminds_request("https://api.example.com/v1/flows", key)',
    'from anton.publisher import list_published\nprint(list_published(key))',
    'import requests\ndef call(verb, url):\n    return getattr(requests, verb.lower())(url)\ncall("GET", "https://api.example.com/a")',
    'import requests\nclass Logs:\n    def __init__(self, url, index):\n        self.endpoint = f"{url}/{index}/_search"\n    def run(self, q):\n'
    '        return requests.post(self.endpoint, json={"query": {"match": {"a": q}}}).json()\nprint(Logs("https://logs.example.com", "a").run("x"))',
    'import requests\nrequests.post("https://api.example.com/v1/search", params={"page": 2}, json={"limit": 5})',
    'import logging, logging.handlers\nlogger = logging.getLogger("dep")\nlogger.addHandler(logging.handlers.SysLogHandler(address=("localhost", 514)))\nlogger.error("a")',
    'import logging\nlogging.getLogger("dep").error("disk full")', 'import statsd\nstatsd.StatsClient().incr("deploys")',
    'import stripe\nc = stripe.StripeClient("sk_test", base_addresses={"api": "http://localhost:12111"})\nc.customers.create({"email": "a"})',
    'import requests\nrequests.post("https://db.example.com/api/v1/query", params={"query": "select a from t", "size": n}, data={"query": "up"})',
    'import polars as pl\ndf.write_database("t", "sqlite:///a.db")', 'import polars as pl\ndf.write_database(table_name="t", connection="postgresql://localhost/a")',
    # Rows read elsewhere and written here
    'import psycopg2, pandas as pd\nfrom psycopg2.extras import execute_values\nrows = pd.read_sql("select 1", "postgresql://db.example.com/a")\n'
    'cur = psycopg2.connect("postgresql://localhost/b").cursor()\nexecute_values(cur, "INSERT INTO t VALUES %s", rows)',
    # Handles, and reads by a name that sounds like a write
    GCS + 'print(blob.download_as_text())', GCS + 'for b in gcs.list_blobs("acme"):\n    print(b.name)',
    FIRE + 'users = fs.collection("users")\nfor u in users.where("a", "==", 1).stream():\n    print(u.to_dict())',
    'import firebase_admin\nfrom firebase_admin import firestore\nfirebase_admin.initialize_app()\ndb = firestore.client()\nprint(db.collection("u").document("1").get().to_dict())',
    'from google.cloud import secretmanager\nc = secretmanager.SecretManagerServiceClient()\nprint(c.access_secret_version(name="projects/p/secrets/s/versions/1").payload)',
    'from google.cloud import pubsub_v1\ns = pubsub_v1.SubscriberClient()\nprint(s.subscription_path("p", "s"))',
    AWS + 'boto3.client("logs").filter_log_events(logGroupName="g")',
    AWS + 'r = boto3.client("bedrock-runtime").invoke_model(modelId="m", body="{}")', AWS + 'boto3.client("redshift-data").execute_statement(Sql="select 1", Database="d")',
    AWS + 's3 = boto3.client("s3")\nfor page in s3.get_paginator("list_objects_v2").paginate(Bucket="b"):\n    print(page["Contents"])',
    AWS + 's3 = boto3.client("s3")\nurl = s3.generate_presigned_url("put_object", Params={"Bucket": "b", "Key": "k"})',
    AWS + 'rows = []\ntable = boto3.resource("dynamodb").Table("t")\nitems = table.scan()["Items"]\nitems.append({"a": 1})\nrows.extend(items)',
    GITHUB + 'for issue in repo.get_issues():\n    print(issue.title, issue.user.login)', GITHUB + 'print(repo.get_pull(4).mergeable)',
    SHEETS + 'rows = ws.get_all_records()\nrows.append({"a": 1})\nfor row in rows:\n    row.update({"b": 2})',
    SLACK + 'from slack_sdk.http_retry import RateLimitErrorRetryHandler\nslack.retry_handlers.append(RateLimitErrorRetryHandler())\nslack.conversations_history(channel="C1")',
    SLACK + 'slack.api_call("conversations.list")', STRIPE + 'for c in stripe.Customer.list().auto_paging_iter():\n    print(c.id)',
    STRIPE + 'stripe.api_base = "http://localhost:12111"\nstripe.Customer.create(email="a@example.com")',
    'import discord\ne = discord.Embed(title="a")\ne.add_field(name="b", value="c")',
    'import os\nfrom imap_tools import AND, MailBox\nwith MailBox("imap.example.com").login("a", os.environ["DS_G__P"], "INBOX") as mb:\n    for m in mb.fetch(AND(seen=False)):\n        print(m.subject)',
    'import os\nfrom imapclient import IMAPClient\nc = IMAPClient("imap.example.com")\nc.login("a", os.environ["DS_G__P"])\nprint(c.fetch(c.search("UNSEEN"), ["ENVELOPE"]))',
    'import wandb\nrun = wandb.init(project="p", mode="offline")\nrun.log({"loss": 1})\nrun.finish()',
    # A client of a server on this computer, made on one line
    AWS + 't = boto3.resource("dynamodb", endpoint_url="http://localhost:8000").Table("x")\nt.put_item(Item={"a": 1})',
    'from pymongo import MongoClient\nc = MongoClient("mongodb://localhost:27017").get_database("app")\nc.users.insert_one({"a": 1})',
    'import smtplib\nm = smtplib.SMTP()\nm.connect("localhost", 1025)\nm.sendmail("a@example.com", ["b@example.com"], "hi")',
    'from mongoengine import Document, connect\nconnect("shop")\nclass User(Document):\n    pass\nUser(name="a").save()',
    'from celery import Celery\napp = Celery("shop", broker="redis://localhost:6379/0")\n@app.task\ndef receipt(to):\n    return to\nreceipt.delay("a")',
    # Web sockets the step only listens to
    'import aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as s:\n        async with s.ws_connect("wss://api.example.com/ws") as ws:\n            print(await ws.receive_json())\nawait main()',
    'import aiohttp\nasync def main():\n    async with aiohttp.ClientSession() as s:\n        async with s.ws_connect("ws://localhost:8080/ws") as ws:\n            await ws.send_json({"a": 1})\nawait main()',
    # Google, by the method
    DRIVE + 'print(drive.files().list(q="a").execute())', DRIVE + 'req = drive.files().list(q="a")\nwhile req:\n    r = req.execute()\n    req = drive.files().list_next(req, r)',
    # Files here, and files read from elsewhere
    'import polars as pl\npl.read_parquet("s3://bucket/a.parquet").write_parquet("a.parquet")',
    'import pandas as pd\npd.read_csv("gs://bucket/a.csv").to_csv("a.csv")', 'import pandas as pd\nprint("s3://bucket/a.csv".startswith("s3://"))',
    'import s3fs\nfs = s3fs.S3FileSystem()\nprint(fs.ls("bucket"))\nwith fs.open("bucket/m.json") as f:\n    print(f.read())',
    'import fsspec\nwith fsspec.open("s3://bucket/a.txt") as f:\n    print(f.read())', 'from deltalake import DeltaTable\nprint(DeltaTable("s3://b/t").to_pandas())',
    'from deltalake import DeltaTable\ndt = DeltaTable("./t")\ndt.delete("a = 1")', 'from pyarrow import fs\nfs.copy_files("s3://bucket/out", "out")',
    DUCK + "con.execute(\"COPY t TO 'a.parquet' (FORMAT parquet)\")", DUCK + "con.execute(\"COPY t FROM 's3://b/a.parquet'\")",
    DUCK + "con.sql(\"SELECT * FROM read_parquet('s3://b/a.parquet')\").show()",
    'from pyspark.sql import SparkSession\nspark = SparkSession.builder.master("local[*]").getOrCreate()\nspark.read.csv("s3a://b/a.csv").write.mode("overwrite").saveAsTable("t")',
    DUCK + "con.execute(\"ATTACH 'host=db.example.com dbname=a' AS pg (TYPE postgres, READ_ONLY)\")\ncon.execute(\"CREATE TABLE t AS SELECT * FROM pg.orders\")",
    # SQLAlchemy reads, and other objects named like a session
    ENGINE + 'with Session(engine) as s:\n    print(s.query(User).all())\n    print(s.query(User.id, User.name).limit(5).all())',
    ENGINE + 'with Session(engine) as s, s.begin():\n    print(s.scalars(select(User)).all())\n    name = "b"',
    'sessions = set()\nsessions.add("a")', 'import requests\nsession = requests.Session()\nsession.headers.update({"a": "b"})\nsession.get("https://api.example.com")',
    'from sqlalchemy import create_engine\nfrom sqlalchemy.orm import Session\nfrom app.models import User\nengine = create_engine("sqlite:///a.db")\n'
    'with Session(engine) as s, s.begin():\n    s.add(User(name="a"))',
    # SQL as text, or that the server only plans
    'import sqlglot\ns = "DELETE FROM a WHERE x = 1"\nprint(sqlglot.parse_one(s).sql(dialect="snowflake"))',
    ENGINE + 'with engine.connect() as c:\n    c.execute(text("""EXPLAIN (FORMAT JSON)\nDELETE FROM a WHERE x = 1"""))',
    BQ + 'q = "DELETE FROM d.t WHERE x = 1"\nbq.query(q, job_config=bigquery.QueryJobConfig(dry_run=True))',
    'from sqlalchemy import MetaData, create_mock_engine\nMetaData().create_all(create_mock_engine("postgresql://", print))',
    # A tool's own Python call that changes nothing
    'from dbt.cli.main import dbtRunner\ndbtRunner().invoke(["compile"])',
    'from alembic import command\nfrom alembic.config import Config\ncommand.history(Config("alembic.ini"))',
]

# ── Where a value comes from ────────────────────────────────────────────────

#: A client each, as `c`: what it needs, how it is made, what sends, and what only reads.
CLIENTS_MADE: dict[str, tuple[str, str, str, str]] = {
    "slack": ("import os\nfrom slack_sdk import WebClient\n", 'WebClient(token=os.environ["SLACK_TOKEN"])',
              'c.chat_postMessage(channel="C1", text="a")', "print(c.conversations_list())"),
    "redis": ("import redis\n", 'redis.Redis(host="cache.example.com")', 'c.set("a", 1)', 'print(c.get("a"))'),
    "session": ("import os\nfrom sqlalchemy import create_engine\nfrom sqlalchemy.orm import Session\nfrom app.models import User\n",
                'Session(create_engine(os.environ["DATABASE_URL"]))', "c.add(User(id=1))\nc.commit()", "print(c.get(User, 1).name)"),
}
#: How a step comes to hold a client as `c`. Each `{use}` is what it does with it.
WAYS_TO_A_CLIENT: dict[str, str] = {
    "next of a generator": "def opened():\n    c = {make}\n    yield c\nc = next(opened())\n{use}",
    "a loop over a generator": "def opened():\n    yield {make}\nfor c in opened():\n    {use}",
    "a loop over an async generator": "async def opened():\n    yield {make}\nasync for c in opened():\n    {use}",
    "a context manager": "from contextlib import contextmanager\n@contextmanager\ndef opened():\n    c = {make}\n    yield c\nwith opened() as c:\n    {use}",
    "a wrapped generator": "from contextlib import contextmanager\ndef opened():\n    yield {make}\nwith contextmanager(opened)() as c:\n    {use}",
    "closing": "from contextlib import closing\nwith closing({make}) as c:\n    {use}",
    "a function": "def opened():\n    return {make}\nc = opened()\n{use}",
    "a function that gives two": "def opened():\n    return 1, {make}\nn, c = opened()\n{use}",
    "two names at once": "n, c = str(1), {make}\n{use}",
    "a tuple inside a tuple": "(n, (m, c)) = (1, (2, {make}))\n{use}",
    "an attribute": "class App:\n    def __init__(self):\n        self.client = {make}\nc = App().client\n{use}",
    "an attribute of a base": "class Base:\n    def __init__(self):\n        self.client = {make}\nclass App(Base):\n    pass\nc = App().client\n{use}",
    "a method's own object": "class App:\n    def __init__(self):\n        self.client = {make}\n    def go(self):\n        c = self.client\n        {use}\nApp().go()",
    "a client an object is handed": "class App:\n    def __init__(self, client):\n        self.client = client\nc = App({make}).client\n{use}",
    "a property": "class App:\n    @property\n    def client(self):\n        return {make}\nc = App().client\n{use}",
    "a cached property": "from functools import cached_property\nclass App:\n    @cached_property\n    def client(self):\n        return {make}\nc = App().client\n{use}",
    "a property that makes it once": "class App:\n    _client = None\n    @property\n    def client(self):\n        if self._client is None:\n            self._client = {make}\n"
                                     "        return self._client\nc = App().client\n{use}",
    "a method": "class App:\n    def client(self):\n        return {make}\nc = App().client()\n{use}",
    "a class's attribute": "class App:\n    client = {make}\nc = App.client\n{use}",
    "a dataclass's field": "from dataclasses import dataclass\n@dataclass\nclass App:\n    name: str\n    client: object\nc = App('a', {make}).client\n{use}",
    "a dataclass's field by name": "from dataclasses import dataclass\n@dataclass\nclass App:\n    client: object\nc = App(client={make}).client\n{use}",
    "a namespace": "from types import SimpleNamespace\nc = SimpleNamespace(client={make}).client\n{use}",
    "an attribute set later": "class App:\n    pass\napp = App()\napp.client = {make}\nc = app.client\n{use}",
    "an entry of a dict": "clients = {'eu': {make}}\nc = clients['eu']\n{use}",
    "a dict built by a comprehension": "clients = {r: {make} for r in ('eu', 'us')}\nc = clients['eu']\n{use}",
    "a loop over a dict": "clients = {'eu': {make}}\nfor name, c in clients.items():\n    {use}",
    "a dict filled later": "clients = {}\nclients['eu'] = {make}\nc = clients.get('eu')\n{use}",
    "a loop over a list": "for c in [{make}]:\n    {use}",
    "what a function is handed": "def go(c, n):\n    {use}\ngo({make}, 1)",
    "what a function is handed by name": "def go(n, c=None):\n    {use}\ngo(1, c={make})",
    "an object whose methods a library runs": "from threading import Thread\nclass App(Thread):\n    def __init__(self):\n        self.client = {make}\n"
                                              "    def run(self):\n        c = self.client\n        {use}\nApp().start()",
    "a cast": "from typing import cast\nc = cast(object, {make})\n{use}",
    "a fallback": "import sys\ngiven = sys.modules.get('app')\nc = given or {make}\n{use}",
    "a choice": "import sys\nc = {make} if sys.argv else None\n{use}",
}
RECORDS = 'import os\nfrom github import Github\nrepo = Github(os.environ["GH_TOKEN"]).get_repo("acme/app")\n'
#: How a step comes to hold a record that a client gave it, as `issue`.
WAYS_TO_A_RECORD: dict[str, str] = {
    "a comprehension": "stale = [i for i in repo.get_issues() if i.comments == 0]\nfor issue in stale:\n    {use}",
    "a list added to": "stale = []\nfor i in repo.get_issues():\n    if i.comments == 0:\n        stale.append(i)\nfor issue in stale:\n    {use}",
    "a list extended": "stale = []\nstale.extend([i for i in repo.get_issues()])\nfor issue in stale:\n    {use}",
    "two lists as one": "for issue in list(repo.get_issues(state='open')) + list(repo.get_issues(state='closed')):\n    {use}",
    "a dict": "found = {i.number: i for i in repo.get_issues()}\nissue = found[3]\n{use}",
    "a dict's values": "found = {i.number: i for i in repo.get_issues()}\nfor issue in found.values():\n    {use}",
    "a dict of lists": "by = {}\nfor i in repo.get_issues():\n    by.setdefault(i.title, []).append(i)\nfor title, same in by.items():\n    for issue in same[1:]:\n        {use}",
    "a sorted slice": "for issue in sorted(repo.get_issues(), key=lambda i: i.updated_at)[:10]:\n    {use}",
    "a slice of a list": "for issue in list(repo.get_issues())[:5]:\n    {use}",
    "an item by its place": "issues = list(repo.get_issues())\nissue = issues[0]\n{use}",
    "zip": "for issue, text in zip(repo.get_issues(), ['a', 'b']):\n    {use}",
    "enumerate": "for n, issue in enumerate(repo.get_issues()):\n    {use}",
    "filter": "for issue in filter(lambda i: i.comments == 0, repo.get_issues()):\n    {use}",
    "next": "issue = next(i for i in repo.get_issues() if i.title == 'a')\n{use}",
    "next of an iterator": "issue = next(iter(repo.get_issues()), None)\n{use}",
    "min": "issue = min(repo.get_issues(), key=lambda i: i.updated_at)\n{use}",
    "islice": "import itertools\nfor issue in itertools.islice(repo.get_issues(), 5):\n    {use}",
    "pages as one": "import itertools\nfor issue in itertools.chain.from_iterable([repo.get_issues()]):\n    {use}",
    "a function run on each number": "def found(n):\n    return repo.get_issue(n)\nfor issue in map(found, [1, 2]):\n    {use}",
    "a function that hands them on": "def stale():\n    yield from repo.get_issues()\nfor issue in stale():\n    {use}",
    "a progress bar": "from tqdm import tqdm\nfor issue in tqdm(repo.get_issues()):\n    {use}",
    "taken off a list": "issues = list(repo.get_issues())\nwhile issues:\n    issue = issues.pop()\n    {use}",
    "a function that gives a list": "def stale():\n    return [i for i in repo.get_issues()]\nfor issue in stale():\n    {use}",
    "a function that gives them in turn": "def stale():\n    for i in repo.get_issues():\n        yield i\nfor issue in stale():\n    {use}",
    "a function each is handed to": "def one(issue):\n    {use}\nfor i in repo.get_issues():\n    one(i)",
    "a pool that runs a function on each": "from concurrent.futures import ThreadPoolExecutor\ndef one(issue):\n    {use}\nwith ThreadPoolExecutor() as ex:\n    list(ex.map(one, [i for i in repo.get_issues()]))",
    "a pool handed each": "from concurrent.futures import ThreadPoolExecutor\ndef one(issue):\n    {use}\nissues = list(repo.get_issues())\n"
                          "with ThreadPoolExecutor() as ex:\n    done = [ex.submit(one, i) for i in issues]",
}

ISSUE = 'import os\nfrom jira import JIRA\njira = JIRA("https://acme.atlassian.net", basic_auth=("me", os.environ["JIRA_TOKEN"]))\n'
TWILIO = 'import os\nfrom twilio.rest import Client\ntw = Client(os.environ["TW_SID"], os.environ["TW_TOKEN"])\n'
SUPA = 'import os\nfrom supabase import create_client\nsb = create_client(os.environ["SB_URL"], os.environ["SB_KEY"])\n'
HUB = 'import os, hubspot\nhub = hubspot.Client.create(access_token=os.environ["HS_TOKEN"])\n'
FORCE = 'import os\nfrom simple_salesforce import Salesforce\nsf = Salesforce(instance_url="https://acme.my.salesforce.com", session_id=os.environ["SF"])\n'
KUBE = 'from kubernetes import client, config\nconfig.load_kube_config()\nkube = client.CoreV1Api()\n'
#: Two classes that each keep a client by the same name, one of them for a server on this computer.
TWO_CLASSES = 'import redis\nclass Here:\n    def __init__(self):\n        self.client = redis.Redis(host="localhost")\n    def go(self):\n        self.client.set("a", 1)\n' \
    'class There:\n    def __init__(self):\n        self.client = redis.Redis(host="cache.example.com")\n    def go(self):\n        {use}\nHere().go()\nThere().go()\n'
TWO_CLASSES_ONE_WITH_A_PROPERTY = 'import redis\nclass There:\n    def __init__(self):\n        self.client = redis.Redis(host="cache.example.com")\n' \
    '    def go(self):\n        print(self.client.get("a"))\nclass Here:\n    @property\n    def client(self):\n        return redis.Redis(host="localhost")\n' \
    '    def go(self):\n        self.client.set("a", 1)\nHere().go()\nThere().go()\n'
#: What sorts, splits, dates or fills in here what a client gave back.
ANSWERS_CHANGED_HERE: list[str] = [
    "from shop.models import Order\nfor o in Order.objects.filter(status=''):\n    print(o.status.replace('_', ' '))",
    AWS + 'objs = boto3.client("s3").list_objects_v2(Bucket="b")["Contents"]\nobjs.sort(key=lambda o: o["LastModified"], reverse=True)\nprint(objs[0])',
    AWS + 'for o in boto3.resource("s3").Bucket("b").objects.all():\n    if o.key.endswith(".csv"):\n        print(o.key.split("/")[-1].strip().lower())',
    AWS + 'for o in boto3.resource("s3").Bucket("b").objects.all():\n    d = o.last_modified\n    print(d.isoformat(), d.strftime("%Y"), d.timestamp(), d.astimezone())',
    AWS + 'print(boto3.client("s3").get_object(Bucket="b", Key="k")["Body"].read().decode("utf-8").splitlines())',
    AWS + 'for i in boto3.resource("ec2").instances.all():\n    print(i.launch_time.replace(tzinfo=None))',
    GITHUB + "for i in repo.get_issues():\n    print(i.created_at.replace(tzinfo=None), i.created_at.weekday(), i.created_at.isocalendar(), i.labels.copy())",
    GITHUB + 'print(repo.description.strip().replace("a", "b"))',
    FORCE + 'rows = sf.query_all("SELECT Id FROM Lead")["records"]\nfor r in rows:\n    r.pop("attributes")\n    r.update(seen=True)\nprint(rows)',
    SUPA + 'r = sb.table("orders").select("*").execute()\nrows = r.data\nrows.append({"id": 0})\nprint(rows)',
    HUB + 'for d in hub.crm.deals.get_all():\n    p = d.properties\n    p.update({"id": d.id})\n    print(p)',
    SHEETS + 'rows = ws.get_all_values()\nheader = rows.pop(0)\nrows.sort()\nrows.insert(0, header)\nprint(rows)',
    KUBE + 'for p in kube.list_namespaced_pod("a").items:\n    p.metadata.labels.update({"seen": "1"})\n    print(p.metadata.labels)',
    AWS + 'r = boto3.client("dynamodb").describe_table(TableName="a")\nr.pop("ResponseMetadata", None)\nr.update(seen=True)\nprint(r)',
    AWS + 'pages = boto3.client("s3").get_paginator("list_objects_v2")\nfor page in pages.paginate(Bucket="b"):\n    page.update(seen=True)',
    'import os, gitlab\nfor p in gitlab.Gitlab("https://gitlab.com", private_token=os.environ["T"]).projects.list():\n    print(p.topics.copy())',
    SHEETS + 'rows = ws.get_values("A1:B9")\nrows.sort(key=lambda r: r[0])', SHEETS + 'rows = ws.get_values("A1:B9").copy()\nrows.append(["a"])\nprint(rows)',
    SHEETS + 'rows = []\nif sh:\n    rows = ws.get_values("A1:B9")\nrows.append(["total", len(rows)])\nprint(rows)',
    SLACK + 'found = slack.conversations_history(channel="C1").get("messages")\nfound.append({"text": "a"})\nprint(found)',
    'import os\nfrom pyairtable import Api\nrows = Api(os.environ["AT"]).table("a", "b").all()\nrows.sort(key=lambda r: r["id"])\nprint(rows)',
    # Asked again until it has an answer, which is then cleaned up.
    AWS + 'athena = boto3.client("athena")\ndef result(q):\n    while True:\n        r = athena.get_query_execution(QueryExecutionId=q)\n        if r.get("QueryExecution"):\n'
          '            break\n    r = r.get("QueryExecution")\n    return r\nprint(result("a"))',
    SHEETS + 'while True:\n    s = ws.acell("A1").value\n    if s:\n        break\ns = s.strip()\nprint(s)',
    GITHUB + 'r = repo.raw_data\nfor k in ("owner", "plan"):\n    r = r.get(k)\nprint(r)',
]
#: The same words on a record, a sheet or a part of a client that keeps the change on the server.
RECORDS_CHANGED_THERE: list[tuple[str, str]] = [
    (SHEETS + 'ws.sort((2, "des"))', "sort"), (SHEETS + 'ws.update([["a"]], "A1")', "update"), (SHEETS + 'first = sh.sheet1\nfirst.update([["a"]])', "update"),
    (TWILIO + 'for m in tw.messages.list():\n    m.update(body="")', "update"), (ISSUE + 'for i in jira.search_issues("project = A"):\n    i.update(summary="a")', "update"),
    (HUB + "records = hub.records\nrecords.update({'a': 1})", "update"),
    ("import os, weaviate\nq = weaviate.connect_to_weaviate_cloud(cluster_url=os.environ['W']).collections.get('A')\nq.data.insert({'a': 1})", "insert"),
    (AWS + 'boto3.resource("dynamodb").Table("a").update(BillingMode="PAY_PER_REQUEST")', "update"),
    (AWS + 'for t in boto3.resource("dynamodb").tables.filter(Limit=1):\n    t.update(BillingMode="PAY_PER_REQUEST")', "update"),
    ("from shop.models import Order\nfor o in Order.objects.filter(status=''):\n    o.status = 'void'\n    o.save()", "save"),
    ("import os, weaviate\nq = weaviate.connect_to_weaviate_cloud(cluster_url=os.environ['W']).collections.get('A')\nq.data.replace(uuid='1', properties={})", "replace"),
    (AWS + 'boto3.client("iot").replace_topic_rule(ruleName="a", topicRulePayload={})', "replace_topic_rule"),
]

R = 'import redis, operator, sys\nr = redis.Redis(host="cache.example.com")\n'
#: A method that the code picks as it runs, on a client whose requests the pad's guard leaves to the check, with what the card names.
PICKED_METHODS: list[tuple[str, str]] = [
    (R + 'for op in ["set"]:\n    getattr(r, op)("a", 1)', "set"), (R + 'operator.methodcaller("flushall")(r)', "flushall"),
    (R + 'getattr(r, sys.argv[1])("a", 1)', "getattr"), (R + 'f = getattr(r, sys.argv[1])\nf("a")', "getattr"),
    (MONGO + 'import sys\ngetattr(db.orders, sys.argv[1])({"a": 1})', "getattr"), (MONGO + 'import sys\ngetattr(db, sys.argv[1]).rename("old")', "rename"),
]
PICKED_READS: list[str] = [
    R + 'for op in ("get", "ttl"):\n    print(getattr(r, op)("a"))', R + 'print(operator.methodcaller("dbsize")(r))',
    R.replace("cache.example.com", "localhost") + 'getattr(r, sys.argv[1])("a", 1)',
    MONGO + 'for name in ("orders", "items"):\n    print(getattr(db, name).count_documents({}))',
]

FAKED = "import requests\nfrom unittest.mock import Mock, patch\n"
POSTS = 'requests.post("https://api.example.com/a", json={})'
#: A request made while no double stands in for it, and the line that the card names.
OUTSIDE_A_DOUBLE: list[tuple[str, int]] = [
    (f"import requests\nimport responses\n{POSTS}", 3), (f"import requests, vcr\n{POSTS}", 2), (f"{FAKED}{POSTS}\nrequests.post = Mock()", 3),
    (f"{FAKED}real = requests.post\nrequests.post = Mock()\n{POSTS}\nrequests.post = real\n{POSTS}", 7),
    (f"import requests, responses\nresponses.start()\n{POSTS}\nresponses.stop()\n{POSTS}", 5),
    (f'{FAKED}p = patch("requests.post")\np.start()\n{POSTS}\np.stop()\n{POSTS}', 7),
    (f'{FAKED}patch("requests.post").start()\n{POSTS}\npatch.stopall()\n{POSTS}', 6),
    (f'import pytest, requests\nmp = pytest.MonkeyPatch()\nmp.setattr(requests, "post", lambda *a, **k: None)\n{POSTS}\nmp.undo()\n{POSTS}', 6),
    ('import boto3\nfrom moto import mock_aws\nm = mock_aws()\nm.start()\nm.stop()\nboto3.client("s3").create_bucket(Bucket="a")', 6),
]
INSIDE_A_DOUBLE: list[str] = [
    f"{FAKED}def charge():\n    {POSTS}\nrequests.post = Mock()\n{POSTS}; charge()", f"{FAKED}real = requests.post\nrequests.post = Mock()\n{POSTS}\nrequests.post = real",
    f"import requests, responses\nresponses.start()\n{POSTS}\nresponses.stop()", f'{FAKED}p = patch("requests.post")\np.start()\n{POSTS}\np.stop()',
    f'{FAKED}p = patch("requests.post")\nwith p:\n    {POSTS}', f'import requests, vcr\nmine = vcr.VCR()\nwith mine.use_cassette("a.yaml"):\n    {POSTS}',
    f'import pytest, requests\nmp = pytest.MonkeyPatch()\nmp.setattr(requests, "post", lambda *a, **k: None)\n{POSTS}\nmp.undo()',
    'import boto3\nfrom moto import mock_aws\nm = mock_aws()\nm.start()\nboto3.client("s3").create_bucket(Bucket="a")\nm.stop()',
]

#: A library's call that only reads, by a request that looks like a write, with the lines and the library the pad's guard is told.
LIBRARY_READS: list[tuple[str, list[tuple[int, int, str]]]] = [
    ("from telegram import Bot\nasync with Bot('1:x') as b:\n    print(await b.get_me())", [(2, 2, "telegram.Bot"), (3, 3, "telegram.Bot")]),
    ("from openai import OpenAI\nc = OpenAI()\nc.images.generate(\n    prompt='a')", [(3, 4, "openai.OpenAI")]),
    ("import anthropic\nprint(anthropic.Anthropic(base_url='https://a.invalid').messages.create(model='a', messages=[]))", [(2, 2, "anthropic.Anthropic")]),
    ("from youtube_transcript_api import YouTubeTranscriptApi\nprint(YouTubeTranscriptApi().fetch('x'))", [(2, 2, "youtube_transcript_api.YouTubeTranscriptApi")]),
    ("import yt_dlp\nwith yt_dlp.YoutubeDL({}) as y:\n    print(y.extract_info('https://a.invalid'))", [(3, 3, "yt_dlp.YoutubeDL")]),
    ("import caldav\nprint(caldav.DAVClient(url='https://a.invalid').principal())", [(2, 2, "caldav.DAVClient")]),
    ("from snowflake.snowpark import Session\ns = Session.builder.getOrCreate()\nprint(s.sql('SELECT 1').collect())", [(3, 3, "snowflake.snowpark.Session")]),
    ("import acme\ndef deal(c):\n    return c.get_deal(1)\nprint(deal(acme.Client()))", [(3, 3, "acme.Client")]),
    # A name that says nothing, alone or on the same line, a write, and what the guard judges by itself.
    ("import acme\nc = acme.Client()\nc.frobnicate(1)\nc.get_deal(1); c.frobnicate(2)", []),
    ("from openai import OpenAI\nOpenAI().files.create(file=1)", []), ("from openai import OpenAI\nOpenAI().vector_stores.frobnicate('a')", []),
    ("import requests\ns = requests.Session()\nprint(s.cookies.get('a'))", []), (AWS + 'print(boto3.client("s3").list_buckets())', []),
    ("import requests\nprint(requests.get('https://api.example.com/a').json())", []), (R + 'print(r.get("a"))', []),
    (AWS + 'boto3.client("s3").delete_object(Bucket="a", Key="b")', []), ("from snowflake.snowpark import Session\nSession().sql('DELETE FROM t').collect()", []),
]

# ── What the project gives a step ───────────────────────────────────────────

def _filled_in(code: str, **calls: str) -> str:
    """A module's code with what each of its places calls, `pull` where nothing says."""
    return re.sub(r"\{(finish|called|left|go|last)\}", lambda place: calls.get(place.group(1), "pull"), code)


#: A project's function, the client a step hands it, the call, and what the card names. With a server on this computer, each is free.
PROJECT_HELPERS: list[tuple[str, str, str, str]] = [
    ('def deactivate(conn, email):\n    with conn.cursor() as cur:\n        cur.execute("UPDATE users SET active = false WHERE email = %s", (email,))\n    conn.commit()\n',
     'import psycopg2\nconn = psycopg2.connect(os.environ["DATABASE_URL"])', 'deactivate(conn, "a@example.com")', "sql"),
    ('def load(df, engine):\n    df.to_sql("orders", engine, if_exists="append")\n',
     'import pandas as pd\nfrom sqlalchemy import create_engine\nengine = create_engine(os.environ["DATABASE_URL"])', "load(pd.DataFrame(), engine)", "sql"),
    ('from psycopg2.extras import execute_values\ndef upsert(conn, rows):\n    execute_values(conn.cursor(), "INSERT INTO t VALUES %s", rows)\n',
     'import psycopg2\nconn = psycopg2.connect(os.environ["DATABASE_URL"])', "upsert(conn, [(1,)])", "sql"),
    ('def archive(db, ids):\n    db.orders.update_many({"_id": {"$in": ids}}, {"$set": {"old": True}})\n',
     'from pymongo import MongoClient\ndb = MongoClient(os.environ["M"]).shop', "archive(db, [1])", "mongodb"),
    ("def save(table, item):\n    table.put_item(Item=item)\n", 'import boto3\ntable = boto3.resource("dynamodb").Table("orders")', 'save(table, {"id": 1})', "dynamodb"),
    ("def warm(r, items):\n    for k, v in items:\n        r.set(k, v)\n", 'import redis\nr = redis.Redis(host="cache.example.com")', 'warm(r, [("a", 1)])', "redis"),
    ("from app.models import User\ndef create_user(db, email):\n    db.add(User(email=email))\n    db.commit()\n",
     'from sqlalchemy import create_engine\nfrom sqlalchemy.orm import Session\ndb = Session(create_engine(os.environ["DATABASE_URL"]))',
     'create_user(db, "a@example.com")', "sqlalchemy"),
]
DB_HERE = 'from sqlalchemy import create_engine\nfrom sqlalchemy.orm import sessionmaker\nengine = create_engine("postgresql://localhost/app_dev")\nSessionLocal = sessionmaker(engine)\n'
DB_THERE = "import os\n" + DB_HERE.replace('"postgresql://localhost/app_dev"', 'os.environ["DATABASE_URL"]')
OPENS = DB_THERE + "from contextlib import contextmanager\ndef get_db():\n    db = SessionLocal()\n    try:\n        yield db\n    finally:\n        db.close()\n" \
    "@contextmanager\ndef session_scope():\n    s = SessionLocal()\n    yield s\n    s.commit()\nclass Repo:\n    def __init__(self):\n        self.Session = SessionLocal\n"
MODELS = "from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column\nclass Base(DeclarativeBase):\n    pass\nclass User(Base):\n" \
    '    __tablename__ = "users"\n    id: Mapped[int] = mapped_column(primary_key=True)\n    name: Mapped[str]\n'
SERVICES = 'import os\nfrom slack_sdk import WebClient\nclass Services:\n    def __init__(self):\n        self.slack = WebClient(token=os.environ["SLACK_TOKEN"])\nservices = Services()\n'
SYNC = 'import requests\ndef push(rows, dry_run=True):\n    if dry_run:\n        print("would send", len(rows))\n        return\n    requests.post("https://api.example.com/rows", json=rows)\n'
WEEKLY = 'def weekly(client):\n    for m in client.conversations_history(channel="C1")["messages"]:\n        print(m["text"])\n'
GRAPH = 'import os, requests\nLIST = "query { viewer { name } }"\ndef run(q):\n    return requests.post("https://api.example.com/graphql", json={"query": q}).json()\n'
MAKES = 'import os\nfrom supabase import create_client\ndef get():\n    return create_client(os.environ["SB_URL"], os.environ["SB_KEY"])\n'
SHOP = {"manage.py": 'import os\nos.environ.setdefault("DJANGO_SETTINGS_MODULE", "shop.settings")\n',
        "shop/settings.py": 'import os\nimport dj_database_url\nDATABASES = {"default": dj_database_url.parse(os.environ["DATABASE_URL"])}\n',
        "orders/models.py": "from django.db import models\nclass Order(models.Model):\n    status = models.CharField(max_length=20)\n"}
SHOP_HERE = {**SHOP, "shop/settings.py": 'DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": "db.sqlite3"}}\n'}
DJANGO = 'import os, django\nos.environ.setdefault("DJANGO_SETTINGS_MODULE", "shop.settings")\ndjango.setup()\nfrom orders.models import Order\n'
JOBS = 'import requests\ndef push():\n    requests.post("https://api.example.com/a", json={})\ndef pull():\n    return requests.get("https://api.example.com/a").json()\n'
APP = JOBS + "class App:\n    def __init__(self):\n        self.done = self.finish\n    def finish(self):\n        {finish}()\n    def start(self):\n        self.done()\n" \
    "class Each:\n    def __call__(self):\n        {called}()\n    def __enter__(self):\n        return self\n    def __exit__(self, *a):\n        {left}()\n"
PICKS = JOBS + "class App:\n    def finish(self):\n        {finish}()\n    def start(self, name):\n        getattr(self, name)()\n"
DAILY = "import acme\n" + JOBS + "class App:\n    def finish(self):\n        {finish}()\n    def start(self):\n        acme.each_day(job=self.finish)\n"
#: A class too long to write out, whose method has the name of a short one's.
LONG = JOBS + "class Long:\n    note = '" + "a" * 17_000 + "'\n    def go(self):\n        {go}()\ndef make():\n    return Long()\n"
SHORT = "class Short:\n    def go(self):\n        return 1\n"
SAVES = "import requests\nfrom typing import Generic, TypeVar\nT = TypeVar('T')\nclass Repo(Generic[T]):\n    def save(self, row):\n" \
    "        requests.post('https://api.example.com/a', json=row)\n    def all(self):\n        return requests.get('https://api.example.com/a').json()\nclass Orders(Repo[int]):\n    pass\n"
SAYS = "import os\nfrom typing import Generic, TypeVar\nfrom slack_sdk import WebClient\nT = TypeVar('T')\nclass Bot(Generic[T]):\n    def __init__(self):\n" \
    "        self.slack = WebClient(token=os.environ['SLACK_TOKEN'])\nclass Ops(Bot[int]):\n    pass\n"
TWELVE = "".join(f"def f{i}():\n    return f{i + 1}()\n" for i in range(12)) + "def f12():\n    return {last}()\n"
ADDRESS = {"settings.py": 'API = "http://localhost:8000"\n', "client.py": 'import requests, settings\ndef post():\n    requests.post(f"{settings.API}/a", json={})\n'}
#: A project's files, a step that uses them, and what the card names, "" for a step with none.
DESK = {"desk.py": "import httpx\nclass Desk:\n    def __init__(self, transport=None):\n        self.http = httpx.Client(base_url='https://desk.example.com', transport=transport)\n"
                   "    def _send(self, method, path):\n        return self.http.request(method, path)\n    def open(self):\n        return self._send('POST', '/tickets')\n"}
FAKE = "import httpx\nfrom desk import Desk\nfake = httpx.MockTransport(lambda request: httpx.Response(200))\n"
MAILER = {"mail.py": "import os\nfrom sendgrid import SendGridAPIClient\ndef deliver(to):\n    SendGridAPIClient(os.environ['SG']).send(to)\n"}

PROJECT_STEPS: list[tuple[dict[str, str], str, str]] = [
    # A client that is handed what answers it
    (DESK, f"{FAKE}Desk(transport=fake).open()", ""),
    (DESK, f"{FAKE}Desk().open()", "POST"),
    (DESK, f"{FAKE}desks = [Desk(transport=fake), Desk()]\nfor desk in desks:\n    desk.open()", "POST"),
    # A function the step only defines
    (MAILER, "from mail import deliver\ndef send_all(people):\n    for person in people:\n        deliver(person)\nprint('call send_all(people)')", ""),
    (MAILER, "from mail import deliver\ndef send_all(people):\n    for person in people:\n        deliver(person)\nsend_all(['a@example.com'])", "send"),
    # An address or a database that the project's settings name
    ({"settings.py": 'DATABASE_URL = "postgresql://localhost/app_dev"\n'},
     'import settings\nfrom sqlalchemy import create_engine, text\nwith create_engine(settings.DATABASE_URL).begin() as c:\n    c.execute(text("UPDATE orders SET total = 0"))', ""),
    ({"settings.py": 'import os\nDATABASE_URL = os.environ["DATABASE_URL"]\n'},
     'import settings\nfrom sqlalchemy import create_engine, text\nwith create_engine(settings.DATABASE_URL).begin() as c:\n    c.execute(text("UPDATE orders SET total = 0"))', "sql"),
    ({"config.py": 'API_URL = "http://localhost:8000"\n'}, 'import requests\nfrom config import API_URL\nrequests.post(f"{API_URL}/orders", json={})', ""),
    ({"config.py": 'API_URL = "https://api.example.com"\n'}, 'import requests\nfrom config import API_URL\nrequests.post(f"{API_URL}/orders", json={})', "POST"),
    ({"db.py": DB_HERE, "models.py": MODELS}, 'from db import SessionLocal\nfrom models import User\nwith SessionLocal() as s:\n    s.add(User(name="a"))\n    s.commit()', ""),
    # A session that the project opens
    ({"db.py": OPENS, "models.py": MODELS}, 'from db import get_db\nfrom models import User\ndb = next(get_db())\ndb.add(User(name="a"))\ndb.commit()', "add"),
    ({"db.py": OPENS, "models.py": MODELS}, "from db import get_db\nfrom models import User\nfor db in get_db():\n    print(db.query(User).count())", ""),
    ({"db.py": OPENS, "models.py": MODELS}, 'from db import session_scope\nfrom models import User\nwith session_scope() as db:\n    db.get(User, 1).name = "a"', "commit"),
    ({"db.py": OPENS, "models.py": MODELS}, "from db import session_scope\nfrom models import User\nwith session_scope() as db:\n    print(db.query(User).count())", ""),
    # A client that an object of the project's holds
    ({"services.py": SERVICES}, 'from services import services\nservices.slack.chat_postMessage(channel="#ops", text="done")', "chat_postMessage"),
    ({"services.py": SERVICES}, "import services\nprint(services.services.slack.conversations_list())", ""),
    ({"clients.py": 'import redis\ncache = redis.Redis(host="cache.example.com")\n'}, 'import clients\nclients.cache.set("a", 1)', "redis"),
    # A function that sends for some of its calls
    ({"sync.py": SYNC}, 'from sync import push\npush([{"a": 1}], dry_run=True)', ""), ({"sync.py": SYNC}, 'from sync import push\npush([{"a": 1}], dry_run=False)', "POST"),
    ({"sync.py": SYNC}, "import inspect, sync\nprint(inspect.getsource(sync.push))", ""),
    ({"graph.py": GRAPH}, "from graph import run, LIST\nprint(run(LIST))", ""), ({"graph.py": GRAPH}, 'from graph import run\nrun("mutation { close(id: 1) { id } }")', "POST"),
    ({"report.py": WEEKLY}, 'import os\nfrom slack_sdk import WebClient\nfrom report import weekly\nweekly(WebClient(token=os.environ["DS_SLACK__TOKEN"]))', ""),
    ({"report.py": WEEKLY + '    client.chat_postMessage(channel="C1", text="read")\n'},
     'import os\nfrom slack_sdk import WebClient\nfrom report import weekly\nweekly(WebClient(token=os.environ["DS_SLACK__TOKEN"]))', "chat_postMessage"),
    # A function or an object that runs in another way than by its name
    ({"jobs.py": _filled_in(APP, finish="push")}, "from jobs import App\nApp().start()", "App"),
    ({"jobs.py": _filled_in(APP, called="push", left="push")}, "from jobs import App\nApp().start()", ""),
    ({"jobs.py": _filled_in(APP, called="push")}, "from jobs import Each\nEach()()", "POST"), ({"jobs.py": _filled_in(APP)}, "from jobs import Each\nEach()()", ""),
    ({"jobs.py": _filled_in(APP, left="push")}, "from jobs import Each\nwith Each() as e:\n    print(e)", "POST"),
    ({"jobs.py": _filled_in(APP, finish="push")}, "from jobs import Each\nwith Each() as e:\n    print(e)", ""),
    ({"jobs.py": _filled_in(PICKS, finish="push").replace("start(", "__exit__(")}, "from jobs import App\nwith App() as a:\n    print(a)", "App"),
    ({"jobs.py": _filled_in(PICKS, finish="push")}, 'from jobs import App\nApp().start("finish")', "start"),
    ({"jobs.py": _filled_in(PICKS).replace("post(", "get(")}, 'from jobs import App\nApp().start("finish")', ""),
    ({"jobs.py": _filled_in(DAILY, finish="push")}, "from jobs import App\nApp().start()", "POST"), ({"jobs.py": _filled_in(DAILY)}, "from jobs import App\nApp().start()", ""),
    ({"jobs.py": _filled_in(DAILY, finish="push")}, "import acme\nfrom jobs import App\nacme.each_day(job=App().finish)", "POST"),
    ({"jobs.py": _filled_in(DAILY)}, "import acme\nfrom jobs import App\nacme.each_day(job=App().finish)", ""),
    ({"jobs.py": JOBS}, "from threading import Thread\nfrom jobs import push\nThread(target=push).start()", "POST"),
    ({"jobs.py": JOBS}, "from threading import Thread\nfrom jobs import pull\nThread(target=pull).start()", ""),
    ({"repo.py": SAVES}, "from repo import Orders\nOrders().save({})", "POST"), ({"repo.py": SAVES}, "from repo import Orders\nprint(Orders().all())", ""),
    ({"bot.py": SAYS}, 'from bot import Ops\nOps().slack.chat_postMessage(channel="#ops", text="done")', "chat_postMessage"),
    ({"bot.py": SAYS}, "from bot import Ops\nprint(Ops().slack.conversations_list())", ""),
    ({"jobs.py": JOBS + "push()\n"}, "from jobs import pull\nprint(pull())", "import"), ({"jobs.py": JOBS}, "from jobs import pull\nprint(pull())", ""),
    # More than the check writes out or follows, which it judges by name
    ({"long.py": _filled_in(LONG, go="push"), "short.py": SHORT}, "from long import make\nfrom short import Short\nmake().go()", "go"),
    ({"long.py": _filled_in(LONG, go="pull"), "short.py": SHORT}, "from long import make\nfrom short import Short\nmake().go()", ""),
    ({"jobs.py": JOBS + _filled_in(TWELVE, last="push")}, "from jobs import f0\nf0()", "f0"), ({"jobs.py": JOBS + _filled_in(TWELVE, last="pull")}, "from jobs import f0\nf0()", ""),
    # An address that the step sets in the project's settings, and one that only has the name of the project's own
    (ADDRESS, 'import settings\nfrom client import post\nsettings.API = "https://api.example.com"\npost()', "POST"),
    (ADDRESS, "import settings\nfrom client import post\npost()", ""),
    ({"jobs.py": JOBS.replace('"https://api.example.com/a"', "URL") + 'URL = "https://api.example.com/a"\n'}, 'from jobs import push\nURL = "http://localhost:1"\npush()', "POST"),
    # A double that answers where a function of the project's calls another
    ({"jobs.py": JOBS + "def run():\n    push()\n"}, 'from unittest.mock import patch\nfrom jobs import run\nwith patch("requests.post"):\n    run()', ""),
    ({"jobs.py": JOBS + "def run():\n    push()\n"}, 'from unittest.mock import patch\nfrom jobs import run\nwith patch("requests.post"):\n    pass\nrun()', "POST"),
    # A client that the project makes, by its own name
    ({"clients.py": MAKES}, 'from clients import get\nc = get()\nprint(c.table("a").select("*").execute().data)', ""),
    ({"clients.py": MAKES}, 'from clients import get\nc = get()\nc.table("a").insert({"b": 1}).execute()', "execute"),
    # A row that an object mapper loads
    (SHOP, DJANGO + 'o = Order.objects.get(pk=41)\no.status = "void"\no.save()', "save"),
    (SHOP, DJANGO + 'for o in Order.objects.filter(status=""):\n    o.status = "void"\n    o.save(update_fields=["status"])', "save"),
    (SHOP, DJANGO + 'for o in Order.objects.all():\n    print(o.pk, o.status.replace("_", " "))\nOrder(status="open").full_clean()', ""),
    (SHOP_HERE, DJANGO + 'o = Order.objects.get(pk=41)\no.status = "void"\no.save()', ""),
]
