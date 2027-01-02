"""What Node code says it does, by its words (`other_code.py`): the clients it
signs in with, the addresses it writes out and the functions a server keeps
for later. Each send comes with a near twin that stays here or only reads."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from anton.core.utils import other_code
from anton.core.utils.outside_sends import _is_a_sql_write, _method_says

CASES: tuple[tuple[str, tuple[str, ...], dict[str, bool], bool], ...] = (
    ("client writes", ('const c = new Client(process.env.API_KEY);\nawait c.items.create({});',), {}, True),
    ("client reads", ('const c = new Client(process.env.API_KEY);\nawait c.items.list();',), {}, False),
    ("unknown", ('const c = new Client(process.env.API_KEY);\nawait c.items.frob();',), {}, False),
    ("unknown with DS", ('const c = new Client(process.env.DS_ACME__KEY);\nawait c.items.frob();',), {}, True),
    ("unknown with credential", ('const c = new Client(key);\nawait c.items.frob();',), {'credential': True}, True),
    ("write no login", ('await c.items.create({});',), {}, False),
    ("write credential", ('await c.items.create({});',), {'credential': True}, True),
    ("process.env.API_KEY", ('const c = make(process.env.API_KEY);\nawait c.items.create({});',), {}, True),
    ("process.env['API_KEY']", ("const c = make(process.env['API_KEY']);\nawait c.items.create({});",), {}, True),
    ("Bun.env.API_KEY", ('const c = make(Bun.env.API_KEY);\nawait c.items.create({});',), {}, True),
    ("import.meta.env.API_KEY", ('const c = make(import.meta.env.API_KEY);\nawait c.items.create({});',), {}, True),
    ("Deno.env.get('API_KEY')", ("const c = make(Deno.env.get('API_KEY'));\nawait c.items.create({});",), {}, True),
    ("process.env.DS_X", ('const c = make(process.env.DS_X);\nawait c.items.create({});',), {}, True),
    ("process.env.MODE", ('const c = make(process.env.MODE);\nawait c.items.create({});',), {}, False),
    ("Deno.env.get('MODE')", ("const c = make(Deno.env.get('MODE'));\nawait c.items.create({});",), {}, False),
    ("destructured", ('const { API_KEY, X } = process.env;\nawait c.items.create({});',), {}, True),
    ("destructured mode", ('const { MODE } = process.env;\nawait c.items.create({});',), {}, False),
    ("whole env", ('const env = schema.parse(process.env);\nawait c.items.create({ k: env.API_KEY });',), {}, True),
    ("whole env no key", ('const env = schema.parse(process.env);\nawait c.items.create({ k: env.MODE });',), {}, False),
    ("key named no env", ('await c.items.create({ k: env.API_KEY });',), {}, False),
    ("own login gcp", ("import { Storage } from '@google-cloud/storage';\nawait b.upload('x');",), {}, True),
    ("db", ("import pg from 'pg';\nawait db.query('INSERT INTO t VALUES (1)');",), {}, True),
    ("db here", ("import pg from 'pg';\nconst db = new pg.Client('postgres://localhost/a');\nawait db.query('INSERT INTO t VALUES (1)');",), {}, False),
    ("file db with key", ("import D from 'better-sqlite3';\nconst k = process.env.API_KEY;\ndb.exec('INSERT INTO t VALUES (1)');",), {}, False),
    ("file db and server db", ("import D from 'better-sqlite3';\nimport pg from 'pg';\nconst k = process.env.DATABASE_URL;\nawait db.query('INSERT INTO t VALUES (1)');",), {}, True),
    ("file db with DS", ("import D from 'better-sqlite3';\nconst k = process.env.DS_X;\nawait db.query('INSERT INTO t VALUES (1)');",), {}, True),
    ("sql with key", ("const k = process.env.DATABASE_URL;\nawait db.query('INSERT INTO t VALUES (1)');",), {}, True),
    ("sql one word", ("const k = process.env.DATABASE_URL;\nconst t = 'DELETE';",), {}, False),
    ("aws write", ("import { S3Client, PutObjectCommand } from '@aws-sdk/client-s3';\nawait s3.send(new PutObjectCommand({}));",), {}, True),
    ("aws read", ("import { S3Client, GetObjectCommand } from '@aws-sdk/client-s3';\nawait s3.send(new GetObjectCommand({}));",), {}, False),
    ("aws unknown", ("import { S3Client, FrobCommand } from '@aws-sdk/client-s3';\nawait s3.send(new FrobCommand({}));",), {}, False),
    ("aws unknown ds", ("import { S3Client, FrobCommand } from '@aws-sdk/client-s3';\nconst k = process.env.DS_X;\nawait s3.send(new FrobCommand({}));",), {}, True),
    ("aws upload", ("import { Upload } from '@aws-sdk/lib-storage';\nawait new Upload({}).done();",), {}, True),
    ("other upload", ("import { S3Client } from '@aws-sdk/client-s3';\nnew Upload({}).done();",), {}, False),
    ("lib-storage no upload", ("import { x } from '@aws-sdk/lib-storage';\nx();",), {}, False),
    ("chain", ("const c = new Client(process.env.API_KEY);\nawait c.from('users').insert({});",), {}, True),
    ("chain read", ("const c = new Client(process.env.API_KEY);\nawait c.from('users').select('*').eq('id', 1);",), {}, False),
    ("query sorted", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.from('t').select('id').order('id').limit(5);",), {}, False),
    ("query with a word nothing places", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.from('t').select('id').frob();",), {}, False),
    ("order with no query", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.shop.order('sku');",), {}, True),
    ("insert that selects", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.from('t').insert({}).select();",), {}, True),
    ("one chain queries, another doesn't say", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.from('t').select('id');\nawait db.items.frob();",), {}, True),
    ("database function", ("const db = createClient(URL, process.env.API_KEY);\nawait db.rpc('close_month');",), {}, True),
    ("database function that reads", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.rpc('get_totals', { m: 1 });",), {}, False),
    ("vector search", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.rpc('match_documents', { q: 1 });",), {}, False),
    ("two database functions", ("const db = createClient(URL, process.env.API_KEY);\nawait db.rpc('get_totals');\nawait db.rpc('close_month');",), {}, True),
    ("database function named elsewhere", ("const db = createClient(URL, process.env.API_KEY);\nawait db.rpc(name);",), {}, False),
    ("database function named elsewhere, DS", ("const db = createClient(URL, process.env.DS_S__KEY);\nawait db.rpc(name);",), {}, True),
    ("then", ('const c = new Client(process.env.API_KEY);\nc.items.create({}).then(done);',), {}, True),
    ("then other", ('const k = process.env.API_KEY;\nx.items.create({}).then(done);',), {}, True),
    ("not waited, made", ('const c = new Client(process.env.API_KEY);\nc.items.create({});',), {}, True),
    ("not waited, not made", ('const k = process.env.API_KEY;\nx.items.create({});',), {}, False),
    ("builtin", ("import fs from 'fs';\nconst k = process.env.API_KEY;\nawait fs.promises.writeFile('a', k); await fs.create();",), {}, False),
    ("local base url", ("const c = new Client({ key: process.env.API_KEY, baseURL: 'http://localhost:3000' });\nawait c.items.create({});",), {}, False),
    ("local by const", ("const AT = 'http://localhost:3000';\nconst c = new Client({ key: 'x', url: AT });\nc.items.create({});\nconst k = process.env.API_KEY;",), {}, False),
    ("local fallback", ("const c = new Client({ key: process.env.API_KEY, baseURL: process.env.B || 'http://localhost:3000' });\nc.items.create({});",), {}, True),
    ("launcher made", ("const child = spawn('ls', { env: process.env.API_KEY });\nchild.create({});",), {}, False),
    ("fetch local + made client", ("const c = new Client(process.env.API_KEY);\nawait fetch('http://localhost:3000/x', { method: 'POST' });\nawait c.items.create({});",), {}, True),
    ("fetch local + other waited", ("const k = process.env.API_KEY;\nawait fetch('http://localhost:3000/x', { method: 'POST' });\nawait db.items.create({});",), {}, False),
    ("verb in address", ("await octokit.request('POST /repos/{owner}/{repo}/issues', {});",), {}, True),
    ("verb in address get", ("await octokit.request('GET /repos/{owner}/{repo}/issues', {});",), {}, False),
    ("mutation", ("import { GraphQLClient } from 'graphql-request';\nawait g.request(`mutation { a }`);",), {}, True),
    ("query", ("import { GraphQLClient } from 'graphql-request';\nawait g.request(`query { a }`);",), {}, False),
    ("mutation elsewhere", ("import { GraphQLClient } from 'graphql-request';\nawait g.request(M);", 'export const M = `mutation A($x: Int) { a }`;',), {}, True),
    ("mutation only text", ('console.log(`mutation { a }`);',), {}, False),
    ("server", ("const app = express();\napp.post('/pay', async (req, res) => { await fetch('https://api.example.com/x', { method: 'POST' }); });\napp.listen(3000);",), {}, False),
    ("server, one line", ("const app = express();\napp.post('/pay', () => fetch('https://api.example.com/x', { method: 'POST' }));\napp.listen(3000);",), {}, False),
    ("server start", ("const app = express();\nawait fetch('https://api.example.com/x', { method: 'POST' });\napp.listen(3000);",), {}, True),
    ("server asked", ("const app = express();\napp.post('/pay', async (req, res) => { await fetch('https://api.example.com/x', { method: 'POST' }); });\nimport request from 'supertest';",), {}, True),
    ("not a server", ("client.post('/pay', () => fetch('https://api.example.com/x', { method: 'POST' }));",), {}, True),
    ("http handler", ("createServer(async (req, res) => { await fetch('https://api.example.com/x', { method: 'POST' }); }).listen(1);",), {}, False),
    ("two handlers and after", ("const app = express();\napp.get('/a', () => 1);\napp.post('/pay', () => fetch('https://api.example.com/x', { method: 'POST' }));\nfetch('https://api.example.com/x', { method: 'POST' });",), {}, True),
    ("prisma", ('const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n',), {}, True),
    ("prisma here", ('const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n',), {'prisma_here': True}, False),
    ("prisma here other name", ('const db = new PrismaClient();\nawait db.user.create({ data: {} });\n',), {'prisma_here': True}, False),
    ("prisma here, client elsewhere", ("import { prisma } from './db';\nawait prisma.user.create({ data: {} });\nconst k = process.env.API_KEY;",), {'prisma_here': True}, False),
    ("prisma here neon", ("import { PrismaNeon } from '@prisma/adapter-neon';\nconst prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n",), {'prisma_here': True}, True),
    ("prisma here better-sqlite", ("import { P } from '@prisma/adapter-better-sqlite3';\nconst prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n",), {'prisma_here': True}, False),
    ("prisma here + other client", ('const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\nconst c = new Client(process.env.API_KEY);\nawait c.items.create({});',), {'prisma_here': True}, True),
    ("local supabase", ("const db = createClient('http://localhost:54321', process.env.KEY);\nawait db.from('a').insert({});",), {}, False),
    ("local by const, awaited", ("const AT = 'http://localhost:3000';\nconst c = new Client({ key: process.env.API_KEY, url: AT });\nawait c.items.create({});",), {}, False),
    ("redirect here", ("const x = new Xero({ clientSecret: process.env.XERO_SECRET, redirectUris: ['http://localhost:3000/cb'] });\nawait x.invoices.create({});",), {}, True),
    ("redirect uri here", ("const x = new Xero({ clientSecret: process.env.XERO_SECRET, redirect_uri: 'http://localhost:3000/cb' });\nawait x.invoices.create({});",), {}, True),
    ("callbackUrl here", ("const x = new Xero({ clientSecret: process.env.XERO_SECRET, callbackUrl: 'http://localhost:3000/cb' });\nx.invoices.create({});",), {}, True),
    ("fallback by const", ("const AT = process.env.B || 'http://localhost:3000';\nconst c = new Client({ key: process.env.API_KEY, url: AT });\nawait c.items.create({});",), {}, True),
    ("two of the name", ("const c = new Client({ key: process.env.API_KEY, url: 'http://localhost:1' });\nawait c.items.create({});", 'const c = new Client(process.env.API_KEY);\n',), {}, True),
    ("comment here", ("const c = new Client({ key: process.env.API_KEY, note: 'http://localhost:1' });\nawait c.items.create({});",), {}, True),
    ("env url then", ('const c = new Client({ url: process.env.API_URL });\nawait c.items.create({});',), {}, True),
    ("quoted key", ('const c = new Client({ \'baseUrl\': "http://127.0.0.1:1", key: process.env.API_KEY });\nawait c.items.create({});',), {}, False),
    ("last line no comma", ("const c = new Client({\n  key: process.env.API_KEY,\n  baseUrl: 'http://127.0.0.1:1'\n});\nawait c.items.create({});",), {}, False),
    ("two addresses", ("const c = new Client({ key: process.env.API_KEY, url: 'http://localhost:1', authUrl: 'https://x.example.com' });\nawait c.items.create({});",), {}, True),
    ("a host that starts so", ("const c = new Client({ key: process.env.API_KEY, url: 'https://localhost.example.com' });\nawait c.items.create({});",), {}, True),
    ("prisma here under another name, beside a key", ("const db = new PrismaClient();\nawait db.user.create({ data: {} });\nconst k = process.env.API_KEY;",), {"prisma_here": True}, False),
    ("something made with no key", ("const k = process.env.API_KEY;\nconst list = makeList();\nlist.items.create({});",), {}, False),
    ("a map made with a key", ("const seen = new Map([[process.env.API_KEY, 1]]);\nseen.items.create({});",), {}, False),
    ("a handler the script calls too", ("import http from 'http';\nasync function handle(req, res) { await fetch('https://api.example.com/x', { method: 'POST' }); }\nhttp.createServer(handle).listen(1);\nawait handle({}, {});",), {}, True),
    ("a handler only the server calls", ("import http from 'http';\nasync function handle(req, res) { await fetch('https://api.example.com/x', { method: 'POST' }); }\nhttp.createServer(handle).listen(1);",), {}, False),
    ("a handler in a handler's arguments", ("const app = express();\napp.post('/pay', wrap((req, res) => { ok(); }), () => fetch('https://api.example.com/x', { method: 'POST' }));",), {}, False),
    ("a saved credential to this computer", ("await fetch('http://localhost:3000/x', { method: 'POST', body: process.env.DS_X });",), {}, True),
    ("sql in a request to this computer", ("const k = process.env.API_KEY;\nawait fetch('http://localhost:3000/sql', { method: 'POST', body: 'DELETE FROM t WHERE a = 1' });",), {}, False),
    ("aws read with a saved credential", ("import { S3Client, GetObjectCommand } from '@aws-sdk/client-s3';\nconst k = process.env.DS_X;\nawait s3.send(new GetObjectCommand({}));",), {}, False),
    ("aws read beside a client that writes", ("import { S3Client, GetObjectCommand } from '@aws-sdk/client-s3';\nawait s3.send(new GetObjectCommand({}));\nawait c.items.create({});",), {}, True),
    ("a database function that reads, beside a write", ("const db = createClient(url, process.env.DS_X);\nawait db.rpc('get_totals');\nawait db.items.insert({});",), {}, True),
    ("a lone exec", ("const c = new Client(process.env.DS_X);\nawait c.exec(text);",), {"credential": True}, True),
    ("a query's exec", ("const c = new Client(process.env.DS_X);\nawait c.items.find({}).exec();",), {"credential": True}, False),
    ("a method that only connects", ("const c = new Client(process.env.DS_X);\nawait c.connect();",), {}, False),
)


@pytest.mark.parametrize(("texts", "given", "sends"), [case[1:] for case in CASES], ids=[case[0] for case in CASES])
def test_node_code_sends_when_its_words_say_so(texts: tuple[str, ...], given: dict[str, bool], sends: bool):
    given = {"credential": False, "prisma_here": False, **given}
    assert other_code.sends(texts, name_says=_method_says, writes_sql=_is_a_sql_write, **given) is sends


@pytest.mark.parametrize(("commands", "sends"), [
    ("set setex getset getdel incr incrbyfloat del unlink hset hdel lpush rpop blpop rpoplpush lmove sadd spop sinterstore zadd zpopmin zunionstore"
     " xadd xgroup expire persist rename append pfadd geoadd eval evalsha publish restore flushall", True),
    ("get mget exists ttl type strlen getrange hget hgetall hmget hkeys lrange llen smembers scard sismember sinter zrange zscore zrevrange xrange xlen"
     " scan keys ping info dbsize pfcount", False),
])
def test_a_redis_client_in_node_writes_by_the_command_it_calls(commands: str, sends: bool):
    said = {c: other_code.sends(
        (f"import Redis from 'ioredis';\nconst r = new Redis('redis://cache.example.com');\nconsole.log(await r.{c}('a', 'b'));",),
        name_says=_method_says, writes_sql=_is_a_sql_write, credential=False, prisma_here=False) for c in commands.split()}
    assert said == dict.fromkeys(said, sends)


#: Texts that a pattern with two ways to match one character takes minutes over.
LONG = 40_000
SLOW = (
    ("a log line full of strings", "node", "console.log([" + "'a', " * LONG + "].concat(more));\nawait fetch(x);"),
    ("comments that never close", "node", "/* a " * LONG),
    ("a string that never closes", "node", "exec('" + "\\a" * LONG),
    ("a string that never closes, for a shell", "ruby", 'sh "' + "\\a" * LONG),
    ("a chain that is never called", "node", "const c = new WebClient(process.env.T);\n" + "a.\nb" * LONG),
    ("a name and blank lines", "node", "const a: B = async function" + "\n" * LONG),
    ("a require and spaces", "node", "require(" + " " * LONG),
    ("an include and spaces", "ruby", "include" + " " * LONG),
    ("at signs", "ruby", "@" * LONG),
    ("a class with no brackets", "node", "function" + " a" * LONG),
)


def _seconds(run: Callable[[], object]) -> float:
    """The processor time a call takes, which other work on the machine doesn't add to."""
    start = time.process_time()
    run()
    return time.process_time() - start


@pytest.mark.parametrize(("language", "text"), [case[1:] for case in SLOW], ids=[case[0] for case in SLOW])
def test_a_long_text_takes_no_longer_than_its_length(language: str, text: str):
    def read() -> None:
        for credential in (True, False):
            other_code.sends((text,), name_says=_method_says, writes_sql=_is_a_sql_write, credential=credential, written_in=language)
        list(other_code.commands(text, written_in=language))
        list(other_code.loads(text, written_in=language))

    assert _seconds(read) < 1


@pytest.mark.parametrize("piece", ["import a ", "import { ", "export { a, ", "class A { ", "x = new A( ", "a: ( ", "const x = { ", "x] ( ", "class A{i} { a{i}() { new A{i}().a{i}(); } }\n"])
def test_a_long_file_that_another_loads_takes_no_longer_than_its_length(piece: str):
    texts = ("import { a } from './lib';\na('/x');\n", "export const a = (path, init) => fetch(path, init);\n" + "".join(piece.replace("{i}", str(i)) for i in range(LONG // len(piece))))
    assert _seconds(lambda: other_code.sends(texts, name_says=_method_says, writes_sql=_is_a_sql_write, credential=False)) < 1


@pytest.mark.parametrize("verb", ["go", "cargo", "swift", "dotnet", "java", "Rscript"])
@pytest.mark.parametrize("piece", ['"', "\\", "/* ", "// a\n", "a.b(", "http.", " ", '"a", '])
def test_a_long_source_takes_no_longer_than_its_length(verb: str, piece: str):
    text = 'exec.Command("gh", ' + piece * (LONG // len(piece))
    assert _seconds(lambda: (other_code.source_sends([text], verb), list(other_code.source_commands(text)))) < 1


@pytest.mark.parametrize(("text", "methods"), [
    ('db.from("users").insert(row)', ["from", "insert"]), ("db?.a!.b(1)?.c()", ["b", "c"]), ("db['a'].b()", ["b"]), ("db.a<T>(1).b()", ["a", "b"]), ("db.a", []),
    ("db(1).a()", ["a"]), ("db\n  .a(')')\n  .b()", ["a", "b"]), ("db.a(", ["a"]), ("db.a(1)(2).b()", ["a", "b"]), ("db.a({ b: c(1) }).d()", ["a", "d"]), ("db + x.a()", []), ("db.a({ b: ')}' }).c()", ["a", "c"]),
])
def test_a_chain_of_calls_names_each_method(text: str, methods: list[str]):
    assert list(other_code._Text(text).chain(2)) == methods
