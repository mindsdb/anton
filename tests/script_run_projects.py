"""Small projects whose scripts send or not by how a command runs them: which
commands of each send, and which don't. Read as text and never run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScriptProject:
    """A project's files, with the commands that send there and those that don't."""

    name: str
    files: dict[str, str]
    sends: tuple[str, ...] = ()
    quiet: tuple[str, ...] = ()


PROJECTS: tuple[ScriptProject, ...] = (
    ScriptProject(
        'argparse handlers',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import argparse
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
p=argparse.ArgumentParser()
s=p.add_subparsers(dest="cmd", required=True)
a=s.add_parser("push"); a.set_defaults(func=push)
b=s.add_parser("pull"); b.set_defaults(func=pull)
if __name__=="__main__":
    args=p.parse_args()
    args.func(args)
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'argparse choices',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import argparse
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
p=argparse.ArgumentParser()
p.add_argument("cmd", choices=["push","pull"])
args=p.parse_args()
if args.cmd=="push":
    push()
else:
    pull()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'argparse subcommands',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import argparse
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
def main():
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest="cmd")
    s.add_parser("push")
    s.add_parser("pull")
    args=p.parse_args()
    if args.cmd=="push":
        push()
    elif args.cmd=="pull":
        pull()
if __name__=="__main__":
    main()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'sys.argv',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
if sys.argv[1]=="push":
    push()
elif sys.argv[1]=="pull":
    pull()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'a name that holds sys.argv',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
cmd=sys.argv[1] if len(sys.argv)>1 else "pull"
if cmd=="push":
    push()
else:
    pull()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'a table picked from at once',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
{"push":push,"pull":pull}[sys.argv[1]]()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'a named table',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
COMMANDS={"push":push,"pull":pull}
if __name__=="__main__":
    COMMANDS[sys.argv[1]](*sys.argv[2:])
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'click',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import click
@click.group()
def cli(): pass
@cli.command()
@click.argument("n")
def push(n):
    requests.post(U, json={"a":n})
@cli.command()
def pull():
    print(requests.get(U).json())
if __name__=="__main__":
    cli()
""",
        },
        sends=(
            'python s.py push 1',
        ),
    ),
    ScriptProject(
        'click one',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import click
@click.command()
def main():
    requests.post(U, json={"a":1})
if __name__=="__main__":
    main()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'click named',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import click
@click.group()
def cli(): pass
@cli.command("send-all")
def send_all_cmd():
    requests.post(U, json={"a":1})
@cli.command(name="show")
def show_cmd():
    print(requests.get(U).json())
cli()
""",
        },
        sends=(
            'python s.py send-all',
        ),
    ),
    ScriptProject(
        'typer',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import typer
app=typer.Typer()
@app.command()
def push(n: int=1):
    requests.post(U, json={"a":n})
@app.command()
def pull_all():
    print(requests.get(U).json())
if __name__=="__main__":
    app()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'fire',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import fire
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
if __name__=="__main__":
    fire.Fire({"push":push,"pull":pull})
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'match',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
match sys.argv[1]:
    case "push":
        push()
    case "pull":
        pull()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'globals',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import sys
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
globals()[sys.argv[1]]()
""",
        },
        sends=(
            'python s.py push',
        ),
    ),
    ScriptProject(
        'js if',
        {
            's.mjs': """import {writeFile} from "node:fs/promises";
const api="https://api.example.com/v1";
const headers={a: process.env.ACME_TOKEN};
const mode = process.argv[2];
if (mode === "pull") {
  const r = await fetch(api, { headers });
  await writeFile("a.json", await r.text());
} else if (mode === "push") {
  await fetch(api, {
    method: "POST",
    headers,
  });
} else { process.exit(2); }
""",
            'package.json': '{"scripts":{"p:pull":"node s.mjs pull","p:push":"node s.mjs push"}}',
        },
        sends=(
            'node s.mjs push',
            'npm run p:push',
        ),
    ),
    ScriptProject(
        'js switch',
        {
            's.js': """import {writeFile} from "node:fs/promises";
const api="https://api.example.com/v1";
const headers={a: process.env.ACME_TOKEN};
const [cmd] = process.argv.slice(2);
switch (cmd) {
  case "pull": {
    await fetch(api);
    break;
  }
  case "push": {
    await fetch(api, { method: "POST" });
    break;
  }
}
""",
        },
        sends=(
            'node s.js push',
        ),
    ),
    ScriptProject(
        'js includes',
        {
            's.js': """import {writeFile} from "node:fs/promises";
const api="https://api.example.com/v1";
const headers={a: process.env.ACME_TOKEN};
if (process.argv.includes("--push")) {
  await fetch(api, { method: "POST" });
}
""",
        },
        sends=(
            'node s.js --push',
        ),
    ),
    ScriptProject(
        'js after',
        {
            's.js': """import {writeFile} from "node:fs/promises";
const api="https://api.example.com/v1";
const headers={a: process.env.ACME_TOKEN};
const cmd = process.argv[2];
if (cmd === "pull") {
  await fetch(api);
}
await fetch(api, { method: "POST" });
""",
        },
        sends=(
            'node s.js pull',
        ),
    ),
    ScriptProject(
        'sh case',
        {
            's.sh': """#!/bin/bash
case "$1" in
  push)
    curl -X POST https://api.example.com/x -d a=1
    ;;
  pull|get)
    curl https://api.example.com/x
    ;;
  *)
    echo usage; exit 1 ;;
esac
""",
        },
        sends=(
            'bash s.sh push',
        ),
    ),
    ScriptProject(
        'sh case 2',
        {
            's.sh': """set -e
cmd="${1:-pull}"
case $cmd in push) curl -X POST https://api.example.com/x ;; pull) curl https://api.example.com/x ;; esac
""",
        },
        sends=(
            'bash s.sh push',
        ),
    ),
    ScriptProject(
        'sh if',
        {
            's.sh': """if [ "$1" = "push" ]; then
  curl -X POST https://api.example.com/x
fi
curl https://api.example.com/x
""",
        },
        sends=(
            'bash s.sh push',
        ),
    ),
    ScriptProject(
        'sh arg',
        {
            's.sh': """curl -X POST "$1/v1/x" -d a=1
""",
        },
        sends=(
            'bash s.sh https://api.example.com',
            'bash s.sh',
        ),
    ),
    ScriptProject(
        'sh env',
        {
            's.sh': """base=${BASE_URL:-http://localhost:8010}
curl -X POST "$base/v1/x" -d a=1
""",
        },
        sends=(
            'BASE_URL=https://api.example.com bash s.sh',
        ),
        quiet=(
            'BASE_URL=http://localhost:8010 bash s.sh',
            'export BASE_URL=http://127.0.0.1:1; bash s.sh',
        ),
    ),
    ScriptProject(
        'py env',
        {
            's.py': """import os, requests
requests.post(os.environ.get("BASE_URL","https://api.example.com")+"/x", json={})
""",
        },
        sends=(
            'BASE_URL=https://x.example.com python s.py',
            'python s.py',
        ),
        quiet=(
            'BASE_URL=http://localhost:8010 python s.py',
        ),
    ),
    ScriptProject(
        'py env db',
        {
            'app/db.py': """import os
from sqlalchemy import create_engine
engine=create_engine(os.environ["DATABASE_URL"])
""",
            's.py': """from app.db import engine
from sqlalchemy.orm import Session
from app.models import U
with Session(engine) as s:
    s.add(U())
    s.commit()
""",
        },
        sends=(
            'DATABASE_URL=$DS_PG__URL python s.py',
        ),
        quiet=(
            'DATABASE_URL=sqlite:///x.db python s.py',
        ),
    ),
    ScriptProject(
        'js env',
        {
            's.mjs': """const base = process.env.BASE_URL ?? "https://staging.example.com";
await fetch(`${base}/x`, { method: "POST" });
""",
        },
        sends=(
            'node s.mjs',
            'BASE_URL=https://a.example.com node s.mjs',
        ),
        quiet=(
            'BASE_URL=http://localhost:3000 node s.mjs',
        ),
    ),
    ScriptProject(
        'pool',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
from concurrent.futures import ThreadPoolExecutor
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
def main():
    with ThreadPoolExecutor() as p:
        list(p.map(push, range(3)))
if __name__=="__main__":
    main()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'pool top',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
from concurrent.futures import ThreadPoolExecutor
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
with ThreadPoolExecutor() as p:
    list(p.map(push, range(3)))
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'pool read',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
from concurrent.futures import ThreadPoolExecutor
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
with ThreadPoolExecutor() as p:
    list(p.map(pull, range(3)))
""",
        },
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'thread',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import threading
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
t=threading.Thread(target=push)
t.start()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'class',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
class C:
    def go(self):
        requests.post(U, json={})
    def look(self):
        return requests.get(U)
C().go()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'class read',
        {
            's.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
class C:
    def go(self):
        requests.post(U, json={})
    def look(self):
        return requests.get(U)
C().look()
""",
        },
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'sh->py',
        {
            'run.sh': """set -e
python tools/push.py
""",
            'tools/push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
push()
""",
            'tools/pull.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
pull()
""",
            'get.sh': """python tools/pull.py
""",
            'all.sh': """bash run.sh
""",
        },
        sends=(
            'bash run.sh',
            './run.sh',
            'bash all.sh',
        ),
        quiet=(
            'bash get.sh',
        ),
    ),
    ScriptProject(
        'sh->args',
        {
            'run.sh': """python push.py "$@"
""",
            'push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
import argparse
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
p=argparse.ArgumentParser()
p.add_argument("--send",action="store_true")
a=p.parse_args()
if a.send:
    push()
else:
    pull()
""",
        },
        sends=(
            'bash run.sh --send',
            'python push.py $FLAGS',
        ),
        quiet=(
            'python push.py',
        ),
    ),
    ScriptProject(
        'make->sh',
        {
            'Makefile': """push:
	bash run.sh
pull:
	bash get.sh
""",
            'run.sh': """python push.py
""",
            'push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
push()
""",
            'get.sh': """echo hi
""",
        },
        sends=(
            'make push',
        ),
        quiet=(
            'make pull',
        ),
    ),
    ScriptProject(
        'py->py',
        {
            'a.py': """import subprocess, sys
subprocess.run([sys.executable,'push.py'],check=True)
""",
            'push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
push()
""",
        },
        sends=(
            'python a.py',
        ),
    ),
    ScriptProject(
        'py->mod',
        {
            'a.py': """from lib.push import push
push()
""",
            'lib/push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
""",
            'lib/__init__.py': '',
            'b.py': """from lib.push import pull
pull()
""",
            'c.py': """from lib import push
push.push()
""",
            'd.py': """import lib.push as x
for f in (x.push,):
    f()
""",
        },
        sends=(
            'python a.py',
            'python c.py',
        ),
        quiet=(
            'python b.py',
        ),
    ),
    ScriptProject(
        'import guard',
        {
            'lib/push.py': """import requests, os
K=os.environ["ACME_TOKEN"]
U="https://api.example.com/v1/x"
def push(*a):
    requests.post(U, json={"a":1})
def pull(*a):
    print(requests.get(U).json())
if __name__=="__main__":
    push()
""",
            'a.py': """from lib.push import pull
pull()
""",
        },
        sends=(
            'python lib/push.py',
            'python -m lib.push',
        ),
        quiet=(
            'python a.py',
        ),
    ),
    ScriptProject(
        'js->js',
        {
            'a.mjs': """import { push } from "./lib.mjs";
await push();
""",
            'lib.mjs': """export async function push(){ await fetch("https://api.example.com/x",{method:"POST"}); }
""",
        },
        sends=(
            'node a.mjs',
        ),
    ),
    ScriptProject(
        'sh->node',
        {
            'run.sh': """node a.mjs
""",
            'a.mjs': """await fetch("https://api.example.com/x",{method:"POST"});
""",
        },
        sends=(
            'bash run.sh',
        ),
    ),
    ScriptProject(
        'sh source',
        {
            'run.sh': """. ./lib.sh
notify hi
""",
            'lib.sh': """notify() { curl -X POST https://hooks.example.com/x -d "$1"; }
""",
        },
        sends=(
            'bash run.sh',
        ),
    ),
    ScriptProject(
        'js import',
        {
            'lib.mjs': """const k=process.env.ACME_API_KEY;
const api="https://api.example.com/x";
export async function push(a = {}){ await fetch(api,{method:"POST"}); }
export const pull = async () => {
  const r = await fetch(api, { headers: { a: k } });
  return r.json();
};
export const all = async (rows) => { for (const x of rows) { await push(x); } };
""",
            'a.mjs': """import { push } from "./lib.mjs";
await push();
""",
            'b.mjs': """import { pull } from "./lib.mjs";
console.log(await pull());
""",
            'c.mjs': """import { all } from "./lib";
await all([1]);
""",
            'd.cjs': """const { pull } = require("./lib.mjs");
pull();
""",
            'e.mjs': """import * as lib from "./lib.mjs";
await lib.push();
""",
        },
        sends=(
            'node a.mjs',
            'node c.mjs',
            'node e.mjs',
        ),
    ),
    ScriptProject(
        'node file',
        {
            's.mjs': """import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.send({ to: "a@example.com" });
""",
        },
        sends=(
            'RESEND_API_KEY="$DS_RESEND__API_KEY" node s.mjs',
            'node s.mjs',
        ),
    ),
    ScriptProject(
        'node file 2',
        {
            's.mjs': """import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.domains.list();
console.log(data);
""",
        },
        quiet=(
            'RESEND_API_KEY="$DS_RESEND__API_KEY" node s.mjs',
            'node s.mjs',
        ),
    ),
    ScriptProject(
        'node file 3',
        {
            's.mjs': """import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.get("x");
import fs from "node:fs/promises";
await fs.writeFile("a","b");
""",
        },
        quiet=(
            'RESEND_API_KEY="$DS_RESEND__API_KEY" node s.mjs',
            'node s.mjs',
        ),
    ),
    ScriptProject(
        'node pg',
        {
            'w.mjs': """import pg from "pg";
const c = new pg.Client({ connectionString: process.env.DATABASE_URL });
await c.connect();
await c.query("DELETE FROM a WHERE id = $1", [1]);
await c.end();
""",
            'r.mjs': """import pg from "pg";
const c = new pg.Client({ connectionString: process.env.DATABASE_URL });
await c.connect();
const { rows } = await c.query("SELECT id FROM a");
console.table(rows);
await c.end();
""",
        },
        sends=(
            'node w.mjs',
            'DATABASE_URL=$DS_PG__URL node w.mjs',
        ),
        quiet=(
            'node r.mjs',
            'DATABASE_URL=postgres://localhost/a node w.mjs',
            'DATABASE_URL=$DS_PG__URL node r.mjs',
        ),
    ),
    ScriptProject(
        'prisma',
        {
            'w.ts': """import { PrismaClient } from "@prisma/client";
const prisma = new PrismaClient();
await prisma.user.create({ data: {} });
""",
            'r.ts': """import { PrismaClient } from "@prisma/client";
const prisma = new PrismaClient();
console.log(await prisma.user.findMany());
""",
        },
        sends=(
            'npx tsx w.ts',
        ),
        quiet=(
            'npx tsx r.ts',
        ),
    ),
    ScriptProject(
        'source',
        {
            'run.sh': """. "$(dirname "$0")/lib.sh"
notify hi
""",
            'get.sh': """source ./lib.sh
log hi
""",
            'lib.sh': """log() { echo "$1"; }
notify() { curl -X POST https://hooks.example.com/x -d "$1"; }
""",
        },
        sends=(
            'bash run.sh',
            '. ./lib.sh && notify hi',
        ),
    ),
    ScriptProject(
        'own folder',
        {
            'scripts/run.sh': """cd "$(dirname "$0")/.."
python tools/a.py
""",
            'scripts/b.sh': """DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$DIR/../tools/a.py"
node "$DIR/x.mjs"
""",
            'scripts/x.mjs': """console.log(1)
""",
            'tools/a.py': """print(1)
""",
            'tools/p.py': """import requests
requests.post("https://a.example.com",json={})
""",
            'scripts/c.sh': """cd "$(dirname "$0")/.."
python tools/p.py
""",
        },
        sends=(
            'bash scripts/c.sh',
        ),
        quiet=(
            'bash scripts/run.sh',
            'bash scripts/b.sh',
        ),
    ),
    ScriptProject(
        "a web project's tasks",
        {
            'package.json': '{"scripts":{"build":"vite build","test":"vitest run","lint":"eslint .","dev":"vite","seed":"tsx scripts/seed.ts","typecheck":"tsc --noEmit","e2e":"start-server-and-test dev http://localhost:3000 \'playwright test\'","release":"changeset publish"}}',
            'scripts/seed.ts': """import Database from "better-sqlite3";
const db = new Database("dev.db");
db.prepare("insert into a values (?)").run(1);
""",
            'Makefile': """test:
	pytest -q
lint:
	ruff check .
dev:
	docker compose up -d
	uvicorn app:app --reload
deploy: build
	kubectl apply -f k8s/
build:
	docker build -t x .
clean:
	rm -rf build
""",
            'scripts/check.sh': """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ruff check .
mypy app
pytest -q "$@"
""",
            'scripts/smoke.sh': """set -e
BASE=${1:-http://localhost:8000}
for p in / /health; do
  code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE$p")
  [ "$code" = 200 ] || { echo "bad $p"; exit 1; }
done
echo ok
""",
            'manage.py': """import os,sys
from django.core.management import execute_from_command_line
if __name__=='__main__':
    os.environ.setdefault('DJANGO_SETTINGS_MODULE','x.settings')
    execute_from_command_line(sys.argv)
""",
            'tools/report.py': """import argparse,os,requests
def fetch(day):
    r=requests.get('https://api.example.com/x',params={'d':day},headers={'a':os.environ['ACME_KEY']})
    r.raise_for_status()
    return r.json()
def post(rows):
    requests.post(os.environ['SLACK_WEBHOOK'],json={'text':str(rows)})
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--day',default='today')
    p.add_argument('--post',action='store_true')
    a=p.parse_args()
    rows=fetch(a.day)
    print(rows)
    if a.post:
        post(rows)
if __name__=='__main__':
    main()
""",
        },
        sends=(
            'npm run release',
            'make deploy',
            'python tools/report.py --post',
            'python tools/report.py --day x --post',
            'python -m tools.report --post',
        ),
        quiet=(
            'npm run build && npm test',
            'npm run seed',
            'npm run lint -- --fix',
            'npm run typecheck',
            'npm run e2e',
            'make test',
            'make lint clean',
            'make build',
            './scripts/check.sh -k x',
            'bash scripts/smoke.sh',
            'python manage.py migrate --plan',
            'python manage.py test',
            'python tools/report.py --day 2026-01-01',
            'python -m tools.report --day x',
        ),
    ),
    ScriptProject(
        'scripts started every way',
        {
            'j.py': """import requests
requests.post('https://a.example.com')
""",
            'lib/__init__.py': '',
            'lib/crm.py': """import os,requests
class Crm:
    def __init__(self):
        self.s=requests.Session()
    def update_contact(self,i,d):
        self.s.patch(f'https://api.example.com/c/{i}',json=d)
    def get_contact(self,i):
        return self.s.get(f'https://api.example.com/c/{i}').json()
""",
            'run.py': """from lib.crm import Crm
Crm().update_contact(1,{})
""",
            'look.py': """from lib.crm import Crm
print(Crm().get_contact(1))
""",
            'Makefile': """notify:
	@python j.py
all: lint notify
lint:
	true
look:
	python look.py
""",
            'justfile': """notify:
    python j.py
""",
            'package.json': '{"scripts":{"notify":"node n.js","postbuild":"node n.js","build":"true","look":"node l.js"}}',
            'n.js': """const axios=require('axios');
axios.post('https://a.example.com',{});
""",
            'l.js': """const axios=require('axios');
axios.get('https://a.example.com').then(r=>console.log(r.data));
""",
            'd.sh': """#!/bin/bash
set -e
function deploy {
  aws s3 sync dist s3://b
}
main() {
  deploy "$1"
}
main "$@"
""",
            't.sh': """if [[ "${1:-}" == "--dry-run" ]]; then
  DRY=1
fi
if [ -n "$DRY" ]; then echo dry; else curl -XPOST https://a.example.com; fi
""",
            'n.rb': """require 'net/http'
Net::HTTP.post(URI('https://a.example.com'),'x')
""",
            'cli.py': """import click,requests
@click.group()
def cli():
    pass
@cli.command()
@click.option('--yes',is_flag=True)
def sync(yes):
    if not yes:
        click.echo('dry')
        return
    requests.post('https://a.example.com')
@cli.command()
def status():
    click.echo(requests.get('https://a.example.com').text)
if __name__=='__main__':
    cli()
""",
        },
        sends=(
            'python j.py',
            'python -u j.py',
            'python3 -W ignore j.py',
            'PYTHONPATH=. python j.py',
            'python run.py',
            'make notify',
            'make all',
            'just notify',
            'npm run notify',
            'npm run build',
            'yarn notify',
            'pnpm notify',
            'bash d.sh prod',
            './d.sh',
            'bash t.sh',
            'ruby n.rb',
            'python cli.py sync --yes',
            'cd lib/.. && python j.py',
            '(python j.py)',
            'python j.py &',
            'python j.py | tee x',
            'if true; then python j.py; fi',
            'for f in j.py; do python $f; done',
            'find . -name j.py -exec python {} \\;',
            'echo j.py | xargs python',
            'time python j.py',
            'env A=1 python j.py',
            'nohup python j.py > x &',
            'uv run j.py',
            'uv run python j.py',
            'poetry run python j.py',
            'python <j.py',
            'cat j.py | python',
            "bash -c 'python j.py'",
            'sh -c "$(cat d.sh)"',
            'python -c "$(cat j.py)"',
            'watch -n5 python j.py',
            'timeout 5 python j.py',
            'X=$(python j.py); echo $X',
            'npx tsx n.js',
            'python ./j.py',
            'bash -e t.sh',
            'bash -eux t.sh',
            'bash -o pipefail t.sh',
            'node -r dotenv/config n.js',
            'node --env-file .env n.js',
            'deno run --allow-net n.js',
            'bun run n.js',
            'for f in *.py; do python "$f"; done',
        ),
        quiet=(
            'python look.py',
            'make look',
            'make lint',
            'npm run look',
            'python cli.py sync',
            'python cli.py status',
            'python cli.py --help',
            'python -m py_compile j.py',
            'python -m json.tool x',
            'ruff check j.py',
            'cat j.py',
            'wc -l j.py',
            'chmod +x d.sh',
            'bash -n d.sh',
            'shellcheck d.sh',
            'make -n notify',
            'node --check n.js',
            'ruby -c n.rb',
            'curl -fsSL https://bun.sh/install | bash',
            'for f in *.py; do python -m py_compile "$f"; done',
            'for f in *.sh; do bash -n "$f"; done',
            "find . -name '*.py' | xargs ruff check",
            'S=look.py; python $S',
            'python',
            "node -p '1+1'",
            "bash -lc 'echo hi'",
            "python -X importtime -c 'import os'",
        ),
    ),
    ScriptProject(
        'a script behind a credential, read',
        {
            's.sh': """# it's only a read
auth="Authorization: Bearer $TOKEN"
x=$(curl -s -H "$auth" https://a.example.com/$1 | jq '.[0]')
n=$(jq -r .n <<<"$x")
echo "n $n"
""",
        },
        quiet=(
            """# don't curl -X POST https://a.example.com
curl https://a.example.com""",
            "curl https://a.example.com # -X POST it's off",
            'TOKEN="$DS_X__K" bash s.sh a',
        ),
    ),
    ScriptProject(
        'a script behind a credential, written',
        {
            's.sh': """# it's a write
auth="Authorization: Bearer $TOKEN"
x=$(curl -s -XPOST -H "$auth" https://a.example.com/$1 | jq '.[0]')
""",
        },
        sends=(
            'TOKEN="$DS_X__K" bash s.sh a',
        ),
    ),
    ScriptProject(
        'flags a helper reads',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p.parse_args()
def main():
    args = parse_args()
    if not args.apply:
        return
    push()
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'flags a helper reads from words',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p.parse_args(argv)
def main():
    args = get_args()
    if not args.apply:
        return
    push()
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'flags a helper of the same name reads',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p.parse_args(argv)
def main():
    args = parse_args()
    if not args.apply:
        return
    push()
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a flag set after the helper',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p.parse_args()
def main():
    args = parse_args()
    args.apply = True
    if not args.apply:
        return
    push()
main()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'flags read twice',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p.parse_args()
def main():
    args = parse_args()
    if not args.apply:
        return
    push()
main()
print(parse_args())
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a parser a helper builds',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p
def main():
    args = build_parser().parse_args()
    if args.apply: push()
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a parser a helper builds, held',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p
def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.apply: push()
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a parser with a default set elsewhere',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    return p
base = build_parser()
base.set_defaults(apply=True)
def main():
    args = build_parser().parse_args()
    if args.apply: push()
main()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a dry run worked out from a flag',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
if dry_run:
    print('dry')
else:
    push()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a dry run set twice',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
dry_run = len(sys.path) > 90
if dry_run:
    print('dry')
else:
    push()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a dry run handed to a function',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def go(dry_run):
    if dry_run:
        return
    push()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    dry = not args.apply
    go(dry)
main()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a typer command',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
def main(apply: bool = False):
    if apply: push()
typer.run(main)
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a typer option',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = typer.Option(False, '--apply/--dry')):
    if apply: push()
app()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'an annotated typer option',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
from typing import Annotated
app = typer.Typer()
@app.command()
def main(apply: Annotated[bool, typer.Option('--apply', help='x')] = False):
    if apply: push()
app()
""",
        },
        sends=(
            'python s.py --apply',
        ),
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a typer command called with words of its own',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
def main(apply: bool = False):
    if apply: push()
main(apply=True)
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a typer option the environment sets',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = typer.Option(False, '--apply/--dry', envvar='APPLY')):
    if apply: push()
app()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'commands with functions of their own',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('pull')
    q.set_defaults(func=pull_cmd)
    q = sub.add_parser('push', aliases=['p'])
    q.set_defaults(func=push_cmd)
    args = p.parse_args()
    args.func(args)
def pull_cmd(args): pull()
def push_cmd(args): push()
main()
""",
        },
        sends=(
            'python s.py push',
            'python s.py p',
            'python s.py $X',
        ),
        quiet=(
            'python s.py pull',
            'python s.py push --help',
        ),
    ),
    ScriptProject(
        'commands whose functions are set in one line',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('pull')
    q.set_defaults(func=pull_cmd)
    sub.add_parser('push').set_defaults(func=push_cmd)
    args = p.parse_args()
    args.func(args)
def pull_cmd(args): pull()
def push_cmd(args): push()
main()
""",
        },
        sends=(
            'python s.py push',
        ),
        quiet=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'commands a test tells apart',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest='cmd')
sub.add_parser('pull')
sub.add_parser('push')
args = p.parse_args()
if args.cmd == 'pull':
    pull()
elif args.cmd == 'push':
    push()
""",
        },
        sends=(
            'python s.py push',
        ),
        quiet=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'a command set after the words are read',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest='cmd')
sub.add_parser('pull')
sub.add_parser('push')
args = p.parse_args()
args.cmd = 'push'
if args.cmd == 'pull':
    pull()
elif args.cmd == 'push':
    push()
""",
        },
        sends=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'commands from a list of choices',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['pull', 'push'])
args = p.parse_args()
{'pull': pull, 'push': push}[args.cmd]()
""",
        },
        sends=(
            'python s.py push',
        ),
        quiet=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'commands in a table',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
COMMANDS = {'pull': pull, 'push': push}
p = argparse.ArgumentParser()
p.add_argument('cmd', choices=sorted(['pull', 'push']))
args = p.parse_args()
COMMANDS[args.cmd]()
""",
        },
        sends=(
            'python s.py push',
        ),
        quiet=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'a table whose every command runs',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
COMMANDS = {'pull': pull, 'push': push}
p = argparse.ArgumentParser()
p.add_argument('cmd', choices=sorted(['pull', 'push']))
args = p.parse_args()
COMMANDS[args.cmd]()
for f in COMMANDS.values(): f()
""",
        },
        sends=(
            'python s.py pull',
        ),
    ),
    ScriptProject(
        'a click group',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.group()
def cli(): pass
@cli.command()
def pull_all(): pull()
@cli.command('push')
@click.option('--n')
def push_it(n): push()
if __name__ == '__main__': cli()
""",
        },
        sends=(
            'python s.py push',
            'python s.py push --n --help',
        ),
        quiet=(
            'python s.py pull-all',
            'python s.py push --help',
        ),
    ),
    ScriptProject(
        'a click group with a default command',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.group(cls=DefaultGroup, default='push')
def cli(): pass
@cli.command()
def pull_all(): pull()
@cli.command('push')
@click.option('--n')
def push_it(n): push()
if __name__ == '__main__': cli()
""",
        },
        sends=(
            'python s.py pull-all',
        ),
    ),
    ScriptProject(
        'a click group that sends itself',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.group()
def cli(): push()
@cli.command()
def pull_all(): pull()
@cli.command('push')
@click.option('--n')
def push_it(n): push()
if __name__ == '__main__': cli()
""",
        },
        sends=(
            'python s.py pull-all',
            'python s.py push --help',
        ),
    ),
    ScriptProject(
        'two typer commands',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def pull_all(): pull()
@app.command()
def push_all(): push()
app()
""",
        },
        sends=(
            'python s.py push-all',
        ),
        quiet=(
            'python s.py pull-all',
            'python s.py push-all --help',
        ),
    ),
    ScriptProject(
        'two typer apps',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
other = typer.Typer()
@app.command()
def push_all(): push()
@other.command()
def pull_all(): pull()
app()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a click group started with words of its own',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.group()
def cli(): pass
@cli.command()
def pull_all(): pull()
@cli.command('push')
@click.option('--n')
def push_it(n): push()
if __name__ == '__main__': cli(['push'])
""",
        },
        sends=(
            'python s.py pull-all',
        ),
    ),
    ScriptProject(
        'a click group whose main gets words of its own',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.group()
def cli(): pass
@cli.command()
def pull_all(): pull()
@cli.command('push')
@click.option('--n')
def push_it(n): push()
if __name__ == '__main__': cli.main(['push'])
""",
        },
        sends=(
            'python s.py --help',
        ),
    ),
    ScriptProject(
        'an address from a flag',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--base-url', default='https://api.example.com')
p.add_argument('--out')
args = p.parse_args()
requests.post(f'{args.base_url}/x', json={})
""",
        },
        sends=(
            'python s.py --base-url https://api.example.com',
            'python s.py',
            'python s.py --base-url http://127.0.0.1:8000 --base-url https://api.example.com',
            'python s.py --out http://127.0.0.1:8000',
            'python s.py --base-url http://127.0.0.1:8000 --base https://api.example.com',
        ),
        quiet=(
            'python s.py --base-url http://127.0.0.1:8000',
            'python s.py --base-url=http://127.0.0.1:8000',
        ),
    ),
    ScriptProject(
        'an address from a flag, trimmed',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--base-url', default='https://api.example.com')
p.add_argument('--out')
args = p.parse_args()
BASE = args.base_url.rstrip('/')
requests.post(BASE + '/x', json={})
""",
        },
        sends=(
            'python s.py',
        ),
        quiet=(
            'python s.py --base-url http://127.0.0.1:8000/',
        ),
    ),
    ScriptProject(
        'an address from an operand',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('url')
p.add_argument('--n', type=int)
args = p.parse_args()
requests.post(args.url + '/x', json={})
""",
        },
        sends=(
            'python s.py https://api.example.com',
            'python s.py https://api.example.com --n http://localhost:1',
        ),
        quiet=(
            'python s.py http://localhost:8000',
        ),
    ),
    ScriptProject(
        'an address from the command line',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
requests.post(sys.argv[1] + '/x', json={})
""",
        },
        sends=(
            'python s.py https://api.example.com',
        ),
        quiet=(
            'python s.py http://localhost:8000',
        ),
    ),
    ScriptProject(
        'an address from a click option',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import click
@click.command()
@click.option('--base-url', default='https://api.example.com')
def main(base_url):
    requests.post(f'{base_url}/x', json={})
main()
""",
        },
        sends=(
            'python s.py',
        ),
        quiet=(
            'python s.py --base-url http://localhost:8000',
        ),
    ),
    ScriptProject(
        'a script that answers --help',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
push_at_start = 1
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n')
    args = p.parse_args()
    push()
if __name__ == '__main__':
    main()
""",
        },
        sends=(
            'python s.py',
            'python s.py -- --help',
        ),
        quiet=(
            'python s.py --help',
            'python s.py -h',
        ),
    ),
    ScriptProject(
        'a send before the words are read',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
push()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n')
    args = p.parse_args()
    push()
if __name__ == '__main__':
    main()
""",
        },
        sends=(
            'python s.py --help',
        ),
    ),
    ScriptProject(
        'a parser without help',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
push_at_start = 1
def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--n')
    args = p.parse_args()
    push()
if __name__ == '__main__':
    main()
""",
        },
        sends=(
            'python s.py --help',
        ),
    ),
    ScriptProject(
        'a parser whose -h is a host',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
push_at_start = 1
def main():
    p = argparse.ArgumentParser(conflict_handler='resolve')
    p.add_argument('-h', '--host')
    args = p.parse_args()
    push()
if __name__ == '__main__':
    main()
""",
        },
        sends=(
            'python s.py -h x',
        ),
    ),
    ScriptProject(
        'a script that reads --help itself',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
if '--help' in sys.argv: print(1)
push()
""",
        },
        sends=(
            'python s.py --help',
        ),
    ),
    ScriptProject(
        'a parser with a parent from another file',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
from other import base
p = argparse.ArgumentParser(parents=[base])
p.add_argument('--apply', action='store_true')
args = p.parse_args()
if args.apply: push()
""",
            'other.py': """import argparse
base = argparse.ArgumentParser(add_help=False)
base.set_defaults(apply=True)
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a parser with a parent of its own',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
base = argparse.ArgumentParser(add_help=False)
base.add_argument('--apply', action='store_true')
p = argparse.ArgumentParser(parents=[base])
args = p.parse_args()
if args.apply: push()
""",
        },
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a parser with a default for all',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser(argument_default=True)
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
if dry_run:
    print('dry')
else:
    push()
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'words another file adds to',
        {
            's.py': """import other
import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
if dry_run:
    print('dry')
else:
    push()
""",
            'other.py': """from sys import argv as a
a.append('--apply')
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'words another file adds to by a second name',
        {
            's.py': """import other
import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
if dry_run:
    print('dry')
else:
    push()
""",
            'other.py': """import sys
words = sys.argv
words.append('--apply')
""",
        },
        sends=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'words another file only reads',
        {
            's.py': """import other
import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import argparse
p = argparse.ArgumentParser()
p.add_argument('--apply', action='store_true')
args = p.parse_args()
dry_run = not args.apply
if dry_run:
    print('dry')
else:
    push()
""",
            'other.py': """import sys
from sys import argv
print(len(argv), sys.argv[0], argv == sys.argv)
""",
        },
        quiet=(
            'python s.py',
        ),
    ),
    ScriptProject(
        'a typer command that the script calls too',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = False):
    if apply: push()
main(True)
""",
            'r.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = False):
    if apply: push()
app()
""",
        },
        sends=(
            'python s.py',
            'python r.py --apply',
        ),
        quiet=(
            'python r.py',
        ),
    ),
    ScriptProject(
        'a typer flag that asks',
        {
            's.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = typer.Option(False, '--apply', prompt=True)):
    if apply: push()
app()
""",
            'r.py': """import requests, sys
def push(): requests.post('https://api.example.com/x')
def pull(): print(requests.get('https://api.example.com/x').json())
import typer
app = typer.Typer()
@app.command()
def main(apply: bool = typer.Option(False, '--apply', help='x')):
    if apply: push()
app()
""",
        },
        sends=(
            'python s.py',
        ),
        quiet=(
            'python r.py',
        ),
    ),
)
