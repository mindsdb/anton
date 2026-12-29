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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'python s.py show',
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
        quiet=(
            'python s.py pull-all',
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
        quiet=(
            'python s.py pull',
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
        quiet=(
            'node s.mjs pull',
            'npm run p:pull',
            'node s.mjs',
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
        quiet=(
            'node s.js pull',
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
        quiet=(
            'node s.js',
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
        quiet=(
            'bash s.sh pull',
            './s.sh get',
            'bash s.sh',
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
        quiet=(
            'bash s.sh pull',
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
        quiet=(
            'bash s.sh',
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
        quiet=(
            'bash s.sh http://localhost:8000',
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
            'bash run.sh',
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
        quiet=(
            'node b.mjs',
            'node d.cjs',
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
        quiet=(
            'bash get.sh',
            'source lib.sh; log hi',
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
)
