"""Small projects run in the ways a project's own tools run its scripts: by
wrappers, task files, workspaces and package runners, and scripts in Node and
other languages. Each has commands that send and ordinary ones that don't."""

from __future__ import annotations

import json

from tests.script_run_projects import ScriptProject

URL = "https://api.example.com/x"
PUSH = f"import requests\nrequests.post('{URL}', json={{}})\n"
READ = f"import requests\nprint(requests.get('{URL}').text)\n"
NODE_PUSH = f"await fetch('{URL}', {{ method: 'POST', body: '{{}}' }});\n"
NODE_READ = f"const r = await fetch('{URL}');\nconsole.log(await r.json());\n"
BOTH = {"push.py": PUSH, "read.py": READ, "push.mjs": NODE_PUSH, "read.mjs": NODE_READ, "push.ts": NODE_PUSH, "read.ts": NODE_READ}
#: A script that sends only when `--apply` tells it to.
APPLIES = ("import argparse, requests\np = argparse.ArgumentParser()\np.add_argument('--apply', action='store_true')\np.add_argument('--dry', action='store_true')\n"
           f"a = p.parse_args()\nif a.apply:\n    requests.post('{URL}')\n")
MANAGE = "import sys\nfrom django.core.management import execute_from_command_line\nexecute_from_command_line(sys.argv)\n"
COMMAND_SENDS = f"import requests\nfrom django.core.management.base import BaseCommand\nclass Command(BaseCommand):\n    def handle(self, *a, **k):\n        requests.post('{URL}')\n"
COMMAND_READS = "from django.core.management.base import BaseCommand\nclass Command(BaseCommand):\n    def handle(self, *a, **k):\n        print(1)\n"


def _package(name: str = "app", **scripts: str) -> str:
    return json.dumps({"name": name, "scripts": scripts})


def _node(name: str, sends: str, quiet: str = "", **files: str) -> ScriptProject:
    """A Node script that sends, and one like it that doesn't."""
    held = {"send.mjs": sends, **({"quiet.mjs": quiet} if quiet else {}), **{k.replace("__", "/").replace("_mjs", ".mjs"): v for k, v in files.items()}}
    return ScriptProject(name=name, files=held, sends=("node send.mjs",), quiet=("node quiet.mjs",) if quiet else ())


#: Clients that a script keeps in a file of their own: functions that ask with the method or the settings they are given, and a file with both.
NODE_ASK = "export async function api(path, init = {}) {\n  const res = await fetch(`${process.env.API}${path}`, { ...init });\n  return res.json();\n}\n"
NODE_REQUEST = "export const request = async (method, path, body) => (await fetch(process.env.API + path, { method, body })).json();\n"
NODE_BOTH = ("const call = async (method, path, body) => (await fetch(`https://a.example.com${path}`, { method, body })).json();\n"
             "%sconst get = (path) => call('GET', path);\n%sconst post = (path, body) => call('POST', path, body);\n")
NODE_JOBS = (f"export async function push() {{ await fetch('{URL}', {{ method: 'POST' }}); }}\n"
             f"export async function pull() {{ return (await fetch('{URL}')).json(); }}\n")
NODE_CLASS = ("export class Api {\n  async call(method, path, body) { return (await fetch(process.env.API + path, { method, body })).json(); }\n"
              "  tickets() { return this.call('GET', '/tickets'); }\n  create(t) { return this.call('POST', '/tickets', t); }\n}\n")
NODE_AXIOS = "import axios from 'axios';\n%saxios.create({ baseURL: %s });\n"

PROJECTS: tuple[ScriptProject, ...] = (
    # ── What starts a script ──
    ScriptProject(
        name="wrappers", files=BOTH,
        sends=tuple(f"{w} python push.py" for w in (
            "pipenv run", "conda run -n x", "pixi run", "rye run", "doppler run --", "dotenv run --", "dotenv -f .env run", "direnv exec .",
            "aws-vault exec prod --", "infisical run --", "with-env", "py-spy record --", "script -q /dev/null", "docker compose exec app",
            "docker run --rm -v $PWD:/w -w /w python:3.12", "uv run --env-file .env", "uv run --project app", "poetry run")),
        quiet=(*(f"{w} python read.py" for w in (
            "pipenv run", "conda run -n x", "doppler run --", "docker compose exec app", "docker run --rm python:3.12", "uv run --env-file .env")),
            "conda run -n x python -m pytest", "docker compose exec app python -m pytest -q", "docker compose exec app bash", "which python node",
            "rg python push.py", "pip install uv poetry", "brew install node python", "docker build -t python .", "uv run ruff check push.py",
            "uv run pytest tests", "uv run mypy push.py", "poetry run black push.py"),
    ),
    ScriptProject(
        name="programs that run a file", files={**BOTH, "bin/push": PUSH, "bin/read": READ, "bin/uv": "#!/usr/bin/env -S uv run --script\n" + PUSH,
                                                "pkg/__init__.py": "", "pkg/push.py": PUSH, "pkg/read.py": READ},
        sends=("coverage run push.py", "python -m coverage run push.py", "python -m cProfile -o out.prof push.py", "ipython push.py", "python -O push.py",
               "python -I push.py", "python -W ignore push.py", "python -mpkg.push", "python bin/push", "./bin/uv", "uv run --script bin/uv",
               "npx nodemon push.mjs", "npx vite-node push.ts", "npx zx push.mjs", "node push.mjs -c prod.json", "node push.mjs --check",
               "npx tsx -e \"fetch('https://api.example.com/x', {method: 'POST'})\"", "bun -e \"fetch('https://api.example.com/x', {method: 'POST'})\"",
               "npx -c 'node push.mjs'"),
        quiet=("coverage run read.py", "coverage run -m pytest", "python -m cProfile read.py", "ipython read.py", "python -O read.py", "python -mpkg.read",
               "python bin/read", "npx nodemon read.mjs", "npx vite-node read.ts", "node --check push.mjs", "node -c push.mjs", "node read.mjs -c prod.json",
               "npx tsx -e \"console.log(1)\"", "bun -e \"console.log(1)\"", "python -m py_compile push.py", "coverage report", "python -m json.tool x.json"),
    ),
    ScriptProject(
        name="notebooks",
        files={"push.ipynb": json.dumps({"cells": [{"cell_type": "markdown", "source": ["requests.post"]}, {"cell_type": "code", "source": [
                   "%matplotlib inline\n", "import requests\n", f"requests.post('{URL}', json={{}})"]}]}),
               "read.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": ["%load_ext x\n", "!ls\n", READ]}]}),
               "shell.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": [f"!curl -X POST {URL}"]}]})},
        sends=("jupyter nbconvert --to notebook --execute push.ipynb", "papermill push.ipynb out.ipynb", "papermill shell.ipynb out.ipynb",
               "jupyter nbconvert --execute not_here.ipynb"),
        quiet=("jupyter nbconvert --to notebook --execute read.ipynb", "papermill read.ipynb out.ipynb", "jupyter nbconvert --to html push.ipynb"),
    ),
    ScriptProject(
        name="code given as text", files={"x.json": "3\n"},
        sends=(f"echo 'curl -X POST {URL}' | bash", f"printf 'curl -X POST {URL}\\n' | sh", f"echo \"import requests; requests.post('{URL}')\" | python3",
               f"python3 - <<EOF\nimport requests\nn = $(cat x.json)\nrequests.post('{URL}', json=n)\nEOF",
               f"N=3\npython3 - <<EOF\nimport requests\nn = $((N+1))\nrequests.post('{URL}', json=n)\nEOF",
               f"N=3\ncat > t.py <<EOF\nimport requests\nrequests.post('{URL}', json=$N)\nEOF\npython t.py"),
        quiet=("echo 'ls -la' | bash", "echo \"print(1)\" | python3", "echo '{\"a\": 1}' | python3 -m json.tool", "echo hi | bash -n",
               "python3 - <<EOF\nn = $(cat x.json)\nprint(n)\nEOF", "N=3\npython3 - <<EOF\nprint($((N+1)))\nEOF",
               f"echo 'curl -X POST {URL}' > notes.txt", f"echo 'curl -X POST {URL}' | grep curl"),
    ),
    ScriptProject(
        name="python the check can't read", files={"old.py": "import urllib2\nprint 'x'\n", "bom.py": "\ufeff" + READ, "bom_push.py": "\ufeff" + PUSH},
        sends=("python2 old.py", "python bom_push.py"), quiet=("python bom.py",),
    ),
    ScriptProject(
        name="src layout",
        files={"src/pkg/__init__.py": "", "src/pkg/push.py": PUSH, "src/pkg/read.py": READ, "src/pkg/cli.py": f"import requests\ndef sync():\n    requests.post('{URL}')\ndef show():\n    print(requests.get('{URL}').text)\n",
               "pyproject.toml": "[project]\nname = 'pkg'\n[project.scripts]\nacme-sync = 'pkg.cli:sync'\nacme-show = 'pkg.cli:show'\n"},
        sends=("PYTHONPATH=src python -m pkg.push", "uv run -m pkg.push", "uv run python -m pkg.push", "uv run acme-sync", "acme-sync"),
        quiet=("PYTHONPATH=src python -m pkg.read", "uv run -m pkg.read", "uv run acme-show", "acme-show"),
    ),
    ScriptProject(
        name="django command",
        files={"manage.py": "import sys\nfrom django.core.management import execute_from_command_line\nexecute_from_command_line(sys.argv)\n",
               "app/management/commands/sync_crm.py": f"import requests\nfrom django.core.management.base import BaseCommand\nclass Command(BaseCommand):\n    def handle(self, *a, **k):\n        requests.post('{URL}')\n",
               "app/management/commands/report.py": f"import requests\nfrom django.core.management.base import BaseCommand\nclass Command(BaseCommand):\n    def handle(self, *a, **k):\n        print(requests.get('{URL}').text)\n"},
        sends=("python manage.py sync_crm",), quiet=("python manage.py report", "python manage.py runserver", "python manage.py check"),
    ),
    # ── Task files ──
    ScriptProject(
        name="package runners",
        files={**BOTH, "package.json": _package(
            cross="cross-env NODE_ENV=production node push.mjs", both="concurrently \"node push.mjs\" \"echo 1\"", named="concurrently npm:read npm:push",
            push="tsx push.ts", read="tsx read.ts", t="run-p read push", quiet="run-p read lint", lint="eslint .", test="vitest run", dev="concurrently \"vite\" \"npm:read\"")},
        sends=("npm run cross", "npm run both", "npm run named", "npm run t", "node --run push", "pnpm push", "pnpm tsx push.ts", "yarn tsx push.ts", "yarn node push.mjs",
               "npx dotenv -- node push.mjs", "npx env-cmd node push.mjs"),
        quiet=("npm run read", "npm run quiet", "npm run dev", "npm t", "npm test", "node --run read", "pnpm read", "pnpm tsx read.ts", "pnpm install", "pnpm vitest run",
               "yarn add zod", "yarn tsc --noEmit", "npm run lint -- push.mjs", "pnpm exec prettier --check push.ts"),
    ),
    ScriptProject(
        name="workspaces",
        files={"package.json": _package("root", build="echo"), "packages/app/package.json": _package("@acme/app", sync="node push.mjs", build="tsc"),
               "packages/app/push.mjs": NODE_PUSH, "packages/web/package.json": _package("web", build="node read.mjs"), "packages/web/read.mjs": NODE_READ},
        sends=("npm run sync -w packages/app", "npm run sync --workspace=@acme/app", "pnpm --filter app sync", "pnpm --filter @acme/app run sync", "pnpm -r sync",
               "yarn workspace @acme/app sync", "npx turbo run sync", "npx nx run app:sync"),
        quiet=("npm run build -w packages/app", "pnpm --filter web build", "pnpm -r build", "npx turbo run build", "yarn workspace web build"),
    ),
    ScriptProject(
        name="makefile",
        files={**BOTH, "a.py": f"import argparse, requests\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\na = p.parse_args()\nif a.send:\n    requests.post('{URL}')\n",
               "mk/more.mk": "included:\n\tpython push.py\nincluded-read:\n\tpython read.py\n",
               "Makefile": ".DEFAULT_GOAL := own\ninclude mk/*.mk\nFLAGS =\nown: FLAGS = --send\nown:\n\tpython a.py $(FLAGS)\nplain:\n\tpython a.py $(FLAGS)\n"
                           f"define post\ncurl -X POST {URL} -d $(1)\nendef\ndefine get\ncurl {URL}/$(1)\nendef\ncalls:\n\t$(call post,hi)\ncalls-read:\n\t$(call get,hi)\n"
                           "branch:\nifdef X\n\techo no\nelse\n\tpython push.py\nendif\nbranch-read:\nifdef X\n\techo no\nelse\n\tpython read.py\nendif\n"
                           "many: " + " ".join(f"t{i}" for i in range(45)) + " included\nmany-read: " + " ".join(f"t{i}" for i in range(45)) + "\n"
                           + "".join(f"t{i}:\n\techo {i}\n" for i in range(45))},
        sends=("make", "make own", "make calls", "make branch", "make many", "make included"),
        quiet=("make plain", "make calls-read", "make branch-read", "make many-read", "make included-read", "make -n own", "make own FLAGS="),
    ),
    ScriptProject(
        name="just",
        files={**BOTH, "justfile": f"py:\n    #!/usr/bin/env python3\n    import requests\n    requests.post('{URL}')\n\npy-read:\n    #!/usr/bin/env python3\n    print(1)\n\n"
                                   "push:\n    python push.py\n\nread:\n    python read.py\n\nvia:\n    {{just_executable()}} push\n\nalias p := push\nalias r := read\n"},
        sends=("just", "just py", "just via", "just p"), quiet=("just py-read", "just read", "just r"),
    ),
    ScriptProject(
        name="task runners",
        files={**BOTH, "Taskfile.yml": "version: '3'\ntasks:\n  sync:\n    desc: Sync\n    cmds:\n      - python push.py\n  all:\n    deps: [sync]\n  read:\n    cmds:\n      - python read.py\n  one: python push.py\n",
               "tasks.py": f"import requests\nfrom invoke import task\n@task\ndef sync(c):\n    c.run('python push.py')\n@task\ndef own(c):\n    requests.post('{URL}')\n@task\ndef read(c):\n    c.run('python read.py')\n",
               "noxfile.py": "import nox\n@nox.session\ndef sync(s):\n    s.run('python', 'push.py')\n@nox.session\ndef read(s):\n    s.install('ruff')\n    s.run('python', 'read.py')\n",
               "Rakefile": "task :sync do\n  sh 'python push.py'\nend\n\ntask :read do\n  sh 'python read.py'\nend\n",
               "deno.json": "{\n  // tasks\n  \"tasks\": {\"sync\": \"deno run -A push.ts\", \"read\": \"deno run -A read.ts\"}}",
               "mise.toml": "[tasks.sync]\nrun = 'python push.py'\n[tasks.read]\nrun = 'python read.py'\n",
               "pyproject.toml": "[tool.poe.tasks]\nsync = 'python push.py'\nread = 'python read.py'\nall = ['read', 'sync']\n[tool.pdm.scripts]\nsync = 'python push.py'\nread = 'python read.py'\n"
                                 "[tool.hatch.envs.default.scripts]\nsync = 'python push.py'\nread = 'python read.py'\n"},
        sends=("task sync", "task all", "task one", "invoke sync", "inv own", "nox -s sync", "rake sync", "deno task sync", "poe sync", "poe all", "uv run poe sync", "pdm run sync",
               "hatch run sync", "mise run sync"),
        quiet=("task read", "task --list", "invoke read", "nox -s read", "rake read", "deno task read", "poe read", "pdm run read", "hatch run read", "mise run read"),
    ),
    # ── Shell settings ──
    ScriptProject(
        name="shell address set sometimes",
        files={"if.sh": "if [ \"$1\" = --local ]; then\n  API=http://localhost:3000\nfi\ncurl -X POST \"$API/items\"\n",
               "and.sh": "[ -n \"$LOCAL\" ] && API=http://localhost:3000\ncurl -X POST \"${API:-https://api.example.com}/items\"\n",
               "fn.sh": "use_local() {\n  API=http://localhost:3000\n}\ncurl -X POST \"$API/items\"\n",
               "env.sh": "API=http://localhost:3000\nsource .env\ncurl -X POST \"$API/items\"\n",
               "always.sh": "set -e\nif [ -f x ]; then echo done; fi\nAPI=http://localhost:3000\ncurl -X POST \"$API/items\"\n",
               "port.sh": "if [ -z \"$PORT\" ]; then PORT=3000; fi\ncurl -X POST http://localhost:$PORT/items\n",
               "venv.sh": "API=http://localhost:3000\nsource .venv/bin/activate\ncurl -X POST \"$API/items\"\n"},
        sends=("bash if.sh", "bash and.sh", "bash fn.sh", "bash env.sh"), quiet=("bash always.sh", "bash port.sh", "bash venv.sh"),
    ),
    # ── Flags and settings something else may change ──
    ScriptProject(
        name="flags another module changes",
        files={"quiet.py": f"import argparse, requests, jobs\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\nargs = p.parse_args()\njobs.show(args.send)\nif args.send:\n    requests.post('{URL}')\n",
               "handed.py": f"import argparse, requests, jobs\ndef run(args):\n    print(1)\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\nargs = p.parse_args()\njobs.run(args)\nif args.send:\n    requests.post('{URL}')\n",
               "in_dict.py": f"import argparse, requests, jobs\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\nargs = p.parse_args()\nctx = {{'args': args}}\njobs.run(ctx)\nif args.send:\n    requests.post('{URL}')\n",
               "argv.py": f"import preset\nimport argparse, requests\np = argparse.ArgumentParser()\np.add_argument('--send', action='store_true')\nargs = p.parse_args()\nif args.send:\n    requests.post('{URL}')\n",
               "jobs.py": "def run(a):\n    a.send = True\ndef show(x):\n    print(x)\n", "preset.py": "import sys\nsys.argv += ['--send']\n"},
        sends=("python handed.py", "python in_dict.py", "python argv.py", "python quiet.py --send"), quiet=("python quiet.py",),
    ),
    ScriptProject(
        name="settings another module changes",
        files={"plain.py": "import os, requests, conf\nrequests.post(os.environ['API_URL'] + '/x')\n", "conf.py": "NAME = 'x'\n",
               "over.py": "import os, requests, loads\nrequests.post(os.environ['API_URL'] + '/x')\n", "loads.py": "from dotenv import load_dotenv\nload_dotenv(override=True)\n",
               "merged.py": "import os, requests\nfrom dotenv import dotenv_values\nos.environ |= dotenv_values('.env')\nrequests.post(os.environ['API_URL'] + '/x')\n"},
        sends=("API_URL=http://localhost:3000 python over.py", "API_URL=http://localhost:3000 python merged.py", "python plain.py"),
        quiet=("API_URL=http://localhost:3000 python plain.py",),
    ),
    # ── Node ──
    _node("node: an address it falls back on", "const API = process.env.API_URL || 'http://localhost:3000';\nawait fetch(`${API}/x`, { method: 'POST' });\n",
          "const API = 'http://localhost:3000';\n// not https://api.example.com\nawait fetch(`${API}/x`, { method: 'POST' });\n"),
    _node("node: an address in a comment", "// API_URL=http://localhost:3000 node send.mjs\nawait fetch(`${process.env.API_URL}/x`, { method: 'POST' });\n",
          "console.log('see http://localhost:3000');\nawait fetch('http://localhost:3000/x', { method: 'POST' });\n"),
    _node("node: an address in a header", "import { API } from './conf.mjs';\nawait fetch(`${API}/x`, { method: 'POST', headers: { Origin: 'http://localhost:3000' } });\n",
          "import axios from 'axios';\nconst api = axios.create({ baseURL: 'http://localhost:3000' });\nawait api.post('/x', {});\n", conf_mjs="export const API = 'https://api.example.com';\n"),
    _node("node: a verb it picks", f"const id = process.argv[2];\nawait fetch('{URL}', {{ method: id ? 'PUT' : 'POST' }});\n",
          f"const m = 'GET';\nawait fetch('{URL}', {{ method: m }});\n"),
    _node("node: a verb handed on", f"const call = (method, path) => fetch(`{URL}${{path}}`, {{ method }});\nawait call('DELETE', '/1');\n",
          f"const call = (method, path) => fetch(`{URL}${{path}}`, {{ method }});\nawait call('GET', '/1');\n"),
    _node("node: a server of its own", f"import got from 'got';\nawait got.post('{URL}');\n",
          "import http from 'node:http';\nhttp.createServer((req, res) => {\n  if (req.method === 'POST') res.end('ok');\n  fetch('https://api.example.com/x');\n}).listen(3000);\n"),
    _node("node: express", "import axios from 'axios';\nconst api = axios.create({ baseURL: process.env.API });\nawait api.post('/x', {});\n",
          "import express from 'express';\nconst app = express();\nconst key = process.env.API_KEY;\napp.post('/x', (req, res) => res.send('ok'));\napp.listen(3000);\n"),
    _node("node: a client from another file", "import { slack } from './slack.mjs';\nawait slack.chat.postMessage({ channel: 'x' });\n",
          "import { slack } from './slack.mjs';\nconsole.log(await slack.conversations.list());\n",
          slack_mjs="import { WebClient } from '@slack/web-api';\nexport const slack = new WebClient(process.env.SLACK_BOT_TOKEN);\n"),
    _node("node: a client it doesn't wait for", "import { Resend } from 'resend';\nconst resend = new Resend(process.env.RESEND_API_KEY);\nawait Promise.all(['a'].map((to) => resend.emails.send({ to })));\n",
          "import Stripe from 'stripe';\nconst stripe = new Stripe(process.env.STRIPE_KEY);\nconst seen = new Map();\nfor (const c of (await stripe.customers.list()).data) seen.set(c.id, c);\n"),
    _node("node: aws", "import { S3Client, PutObjectCommand } from '@aws-sdk/client-s3';\nconst s3 = new S3Client({});\nawait s3.send(new PutObjectCommand({ Bucket: 'b' }));\n",
          "import { S3Client, GetObjectCommand } from '@aws-sdk/client-s3';\nconst s3 = new S3Client({});\nawait s3.send(new GetObjectCommand({ Bucket: 'b' }));\n"),
    _node("node: commands", "import { exec } from 'node:child_process';\nimport { promisify } from 'node:util';\nconst execAsync = promisify(exec);\nconst cmd = 'gh pr comment 1 -b hi';\nawait execAsync(cmd);\n",
          "import { exec } from 'node:child_process';\nimport { promisify } from 'node:util';\nconst execAsync = promisify(exec);\nconst cmd = 'gh pr view 1';\nawait execAsync(cmd);\n"),
    _node("node: a template command", f"import {{ execSync }} from 'node:child_process';\nexecSync(`\n  curl -X POST {URL}\n`);\n", f"import {{ $ }} from 'zx';\nawait $`curl {URL}`;\n"),
    _node("node: another script", "import { spawnSync } from 'node:child_process';\nspawnSync(process.execPath, ['push.mjs']);\n",
          "import { spawnSync } from 'node:child_process';\nspawnSync(process.execPath, ['read.mjs']);\n", push_mjs=NODE_PUSH, read_mjs=NODE_READ),
    _node("node: a worker", "import { Worker } from 'node:worker_threads';\nnew Worker(new URL('./push.mjs', import.meta.url));\n",
          "import { fork } from 'node:child_process';\nfork('./read.mjs');\n", push_mjs=NODE_PUSH, read_mjs=NODE_READ),
    _node("node: a job by name", "const job = await import(`./jobs/${process.argv[2]}.mjs`);\nawait job.run();\n", "const job = await import(`./views/${process.argv[2]}.mjs`);\nawait job.run();\n",
          jobs__a_mjs="export const run = async () => {\n" + NODE_PUSH + "};\n", views__a_mjs="export const run = async () => {\n" + NODE_READ + "};\n"),
    ScriptProject(
        name="node: short names for folders",
        files={"send.ts": "import { go } from '@/lib/push';\nawait go();\n", "quiet.ts": "import { go } from '@/lib/read';\nawait go();\n",
               "lib.ts": "import { go } from '@acme/slack';\nawait go();\n", "own.ts": "import { go } from '#lib/push.ts';\nawait go();\n",
               "src/lib/push.ts": "export async function go() {\n" + NODE_PUSH + "}\n", "src/lib/read.ts": "export async function go() {\n" + NODE_READ + "}\n",
               "tsconfig.json": "{\"compilerOptions\": {\"paths\": {\"@/*\": [\"./src/*\"]}}}", "package.json": "{\"imports\": {\"#lib/*\": \"./src/lib/*\"}}",
               "packages/slack/package.json": "{\"name\": \"@acme/slack\", \"main\": \"index.ts\"}", "packages/slack/index.ts": "export async function go() {\n" + NODE_PUSH + "}\n"},
        sends=("npx tsx send.ts", "npx tsx lib.ts", "npx tsx own.ts"), quiet=("npx tsx quiet.ts",),
    ),
    ScriptProject(
        name="ruby, php and perl",
        files={"push.rb": f"require 'net/http'\nuri = URI('{URL}')\nreq = Net::HTTP::Post.new(uri)\n", "party.rb": f"require 'httparty'\nHTTParty.post('{URL}')\n",
               "read.rb": f"require 'httparty'\nputs HTTParty.get('{URL}')\n", "push.php": f"<?php\n$ch = curl_init('{URL}');\ncurl_setopt($ch, CURLOPT_POST, true);\ncurl_exec($ch);\n",
               "read.php": f"<?php\necho file_get_contents('{URL}');\n", "push.pl": f"use LWP::UserAgent;\nLWP::UserAgent->new->post('{URL}');\n",
               "read.pl": f"use LWP::UserAgent;\nprint LWP::UserAgent->new->get('{URL}')->content;\n", "sys.rb": f"system('curl -X POST {URL}')\n"},
        sends=("ruby push.rb", "ruby party.rb", "bundle exec ruby party.rb", "php push.php", "perl push.pl", "ruby sys.rb"), quiet=("ruby read.rb", "php read.php", "perl read.pl"),
    ),
    # ── Python files that lead to each other ──
    ScriptProject(
        name="python circles",
        files={"s.py": "import a\na.go()\n", "a.py": "import b\ndef go():\n    b.step()\ndef send():\n    b.push()\n", "b.py": f"import a, requests\ndef step():\n    a.send()\ndef push():\n    requests.post('{URL}')\n",
               "r.py": "import a\na.show()\n" "", "q.py": "import c\nc.go()\n", "c.py": "import d\ndef go():\n    d.step()\ndef show():\n    print(1)\n", "d.py": f"import c, requests\ndef step():\n    c.show()\ndef push():\n    requests.post('{URL}')\n"},
        sends=("python s.py",), quiet=("python q.py",),
    ),
    ScriptProject(
        name="python starts what it names elsewhere",
        files={"s.py": "import subprocess, sys\nfrom conf import JOB\nsubprocess.run([sys.executable, JOB])\n", "conf.py": "JOB = 'push.py'\n", "push.py": PUSH, "read.py": READ,
               "a.py": "import asyncio, sys\nasync def go():\n    p = await asyncio.create_subprocess_exec(sys.executable, 'push.py')\n    await p.wait()\nasyncio.run(go())\n",
               "r.py": "import asyncio, sys\nasync def go():\n    p = await asyncio.create_subprocess_exec(sys.executable, 'read.py')\n    await p.wait()\nasyncio.run(go())\n",
               "fmt.py": "import subprocess, sys\npath = sys.argv[1]\nsubprocess.run([sys.executable, '-m', 'ruff', 'check', path])\n"},
        sends=("python s.py", "python a.py"), quiet=("python r.py", "python fmt.py x.py"),
    ),
    ScriptProject(
        name="python runs each script it lists",
        files={**BOTH, "list.py": "import subprocess, sys\nfrom pathlib import Path\nHERE = Path(__file__).parent\nfor name in ('read.py', 'push.py'):\n    subprocess.run([sys.executable, str(HERE / name)], check=True)\n",
               "quiet.py": "import subprocess, sys\nfrom pathlib import Path\nHERE = Path(__file__).parent\nfor name in ('read.py', 'other.py'):\n    subprocess.run([sys.executable, str(HERE / name)], check=True)\n", "other.py": READ,
               "table.py": "import subprocess, sys\nJOBS = ['read.py', 'other.py']\nfor j in JOBS:\n    subprocess.run([sys.executable, j])\n",
               "glob.py": "import subprocess, sys\nfrom pathlib import Path\nHERE = Path(__file__).parent\nprint('read.py')\nfor p in HERE.glob('*.py'):\n    subprocess.run([sys.executable, str(p)])\n",
               "asked.py": "import subprocess, sys\nname = 'read.py'\nname = sys.argv[1]\nsubprocess.run([sys.executable, name])\n",
               "given.py": "import subprocess, sys\ndef run(name):\n    subprocess.run([sys.executable, name])\nname = 'read.py'\nrun('push.py')\n",
               "with.py": "import subprocess, sys\nname = 'read.py'\nwith open('x') as name:\n    subprocess.run([sys.executable, name])\n",
               "more.py": "import subprocess, sys\nJOBS = ['read.py', *sys.argv[1:]]\nfor j in JOBS:\n    subprocess.run([sys.executable, j])\n",
               "add.py": "import subprocess, sys\nJOBS = ['read.py']\nJOBS.append(input())\nfor j in JOBS:\n    subprocess.run([sys.executable, j])\n"},
        sends=("python list.py", "python glob.py", "python asked.py push.py", "python given.py", "python with.py", "python more.py push.py", "python add.py"),
        quiet=("python quiet.py", "python table.py"),
    ),
    ScriptProject(
        name="tasks that fill in a word",
        files={**BOTH, "tasks.py": "from invoke import task\n@task\ndef test(c, k=''):\n    c.run(f'pytest -k {k}')\n@task\ndef go(c, name):\n    c.run(f'python {name}')\n"
               "@task\ndef send(c, n):\n    c.run(f'python push.py --n {n}')\n@task\ndef read(c, n):\n    c.run(f'python read.py --n {n}')\n"},
        sends=("invoke go push.py", "inv send 3"), quiet=("inv test -k x", "invoke read 3"),
    ),
    ScriptProject(
        name="a shell made ready for a tool",
        files={"sync.py": "import os, requests\nrequests.post(os.environ['BASE_URL'] + '/x', json={})\n", "env.sh": "export BASE_URL=https://api.example.com\n", **BOTH},
        sends=("eval \"$(pyenv init -)\" && python push.py", ". ~/.nvm/nvm.sh && node push.mjs", "eval \"$(python push.py)\"", "eval \"$(pyenv init -; python push.py)\"",
               "eval \"$CMD\"", "BASE_URL=http://localhost:8000; export BASE_URL; . ./env.sh; python sync.py",
               "export BASE_URL=http://localhost:8000; eval \"$(direnv export bash)\"; python sync.py", "export BASE_URL=http://localhost:8000; . ~/.bashrc; python sync.py"),
        quiet=("eval \"$(pyenv init -)\" && python -V", "eval \"$(/opt/homebrew/bin/brew shellenv)\"; node read.mjs", ". ~/.nvm/nvm.sh && nvm use 20 && npm test",
               "eval \"$(direnv export bash)\" && pytest", "source ~/.zshrc && python read.py", "export BASE_URL=http://localhost:8000; eval \"$(pyenv init -)\"; python sync.py",
               "http :3000/x a=1", "http POST :/x a=1"),
    ),
    ScriptProject(
        name="node files a pattern names",
        files={"send.mjs": "const job = await import(`./jobs/${process.argv[2]}/x.job.mjs`);\nawait job.go();\n", "jobs/a/x.job.mjs": NODE_PUSH,
               "quiet.mjs": "const page = await import(`./pages/${process.argv[2]}/homepage.mjs`);\npage.show();\n", "pages/a/homepage.mjs": NODE_READ,
               "odd.mjs": "const a = await import(`./pages/${process.argv[2]}/}{.mjs`);\n", "node_modules/z/jobs/x.job.mjs": NODE_PUSH, "pages/node_modules/z/page.mjs": NODE_PUSH},
        sends=("node send.mjs",), quiet=("node quiet.mjs", "node odd.mjs a"),
    ),
    ScriptProject(
        name="makefiles a pattern includes",
        files={"Makefile": "include mk/**.mk\n", "mk/send.mk": "send:\n\tpython push.py\nread:\n\tpython read.py\n", **BOTH},
        sends=("make send",), quiet=("make read",),
    ),
    ScriptProject(
        name="programs by their whole path",
        files=BOTH,
        sends=("/usr/bin/python3 push.py", "/opt/homebrew/bin/node push.mjs", "~/.pyenv/shims/python push.py", "$HOME/.local/bin/uv run push.py", "/usr/bin/curl -X POST https://api.example.com/x"),
        quiet=("/usr/bin/python3 read.py", "/opt/homebrew/bin/brew install node", "/opt/homebrew/bin/brew list", "~/.pyenv/shims/python read.py", "/usr/local/bin/npm ci"),
    ),
    ScriptProject(
        name="a shell script's own functions",
        files={"run.sh": "step() {\n  echo \"+ $*\"\n  env -i ${kept[@]+\"${kept[@]}\"} \"$@\"\n}\nstep python push.py\n",
               "said.sh": "step() {\n  echo \"$1\"\n  shift\n  \"$@\"\n}\nstep 'Sending it' node push.mjs\n",
               "rest.sh": "function step {\n  echo $1; \"${@:2}\"\n}\nstep now curl -X POST https://api.example.com/x\n",
               "twice.sh": "a() { b \"$@\"; }\nb() { npx \"$@\"; }\na vercel deploy --prod\n",
               "api.sh": "api() {\n  curl -s -X POST \"$@\"\n}\napi https://api.example.com/x\n",
               "body.sh": "deploy() {\n  python push.py\n}\ndeploy\n",
               "loop.sh": "again() { again \"$@\"; }\nagain x\npython push.py\n",
               "set.sh": "go() { \"$@\"; }\nif [[ -f x && $a != $b ]]; then go python push.py; fi\n",
               "test.sh": "if [[ -n $a ]] && curl -X POST https://api.example.com/x; then echo ok; fi\n",
               "quiet.sh": "step() {\n  echo \"+ $*\"\n  env -i ${kept[@]+\"${kept[@]}\"} \"$@\"\n}\nstep uv sync --locked\nstep npm run build\nstep python read.py\nstep git fetch --tags\n",
               "deploy.sh": "deploy() {\n  npm run build\n}\nsend_all() { python read.py; }\ndeploy\nsend_all now\n",
               "tests.sh": "for f in *; do\n  [[ -f $f && $f != $other ]] || continue\n  if [[ ! -f \"$a\" || \"$(cat x)\" != \"$b\" ]]; then echo $f; fi\ndone\n",
               "Makefile": "dev: ## start it; RUN=<name> deploys a named one, and python push.py\n\tpython read.py\nsend: ; python push.py\n", **BOTH},
        sends=(*(f"bash {n}.sh" for n in ("run", "said", "rest", "twice", "api", "body", "loop", "set", "test")), "make send"),
        quiet=("bash quiet.sh", "bash deploy.sh", "bash tests.sh", "make dev"),
    ),
    # ── Clients in Node ──
    _node("a chain of calls", "import { createClient } from '@supabase/supabase-js';\nconst db = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_KEY);\n"
          "const { error } = await db\n  .from('users')\n  .upsert(rows);\n",
          "import { createClient } from '@supabase/supabase-js';\nconst db = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_KEY);\n"
          "const { data } = await db\n  .from('users')\n  .select('*')\n  .eq('id', 1);\nconsole.log(data);\n"),
    _node("a call before the chain", "import knex from 'knex';\nconst db = knex({ connection: process.env.DATABASE_URL });\nawait db('users').insert({ a: 1 });\n",
          "import knex from 'knex';\nconst db = knex({ connection: process.env.DATABASE_URL });\nconsole.log(await db('users').where({ a: 1 }).first());\n"),
    _node("typed items in the chain", "const db = make<Row>(process.env.DB_URL);\nawait db.tables['users']!.of<Row>().insert({ a: 1 });\n",
          "const db = make<Row>(process.env.DB_URL);\nawait db.tables['users']!.of<Row>().select();\n"),
    _node("a client with its own login", "import { Storage } from '@google-cloud/storage';\nconst s = new Storage();\nawait s.bucket('b').upload('a.csv');\n",
          "import { Storage } from '@google-cloud/storage';\nconst s = new Storage();\nconst [files] = await s.bucket('b').getFiles();\n"),
    _node("an upload helper", "import { S3Client } from '@aws-sdk/client-s3';\nimport { Upload } from '@aws-sdk/lib-storage';\nawait new Upload({ client: new S3Client({}), params }).done();\n",
          "import { S3Client, ListBucketsCommand } from '@aws-sdk/client-s3';\nconsole.log(await new S3Client({}).send(new ListBucketsCommand({})));\n"),
    _node("a database by its program's settings", "import pg from 'pg';\nconst c = new pg.Client();\nawait c.connect();\nawait c.query(\"INSERT INTO t VALUES (1)\");\n",
          "import pg from 'pg';\nconst c = new pg.Client({ host: 'localhost' });\nawait c.connect();\nawait c.query(\"INSERT INTO t VALUES (1)\");\n"),
    _node("a database that is a file", "import Database from 'better-sqlite3';\nimport pg from 'pg';\nconst c = new pg.Client(process.env.DB_URL);\nawait c.query(\"INSERT INTO t VALUES (1)\");\n",
          "import Database from 'better-sqlite3';\nconst db = new Database(process.env.DB_URL ?? 'dev.db');\ndb.prepare(\"INSERT INTO t VALUES (?)\").run(1);\n"),
    _node("keys taken out of the settings", "const { RESEND_API_KEY: key } = process.env;\nconst resend = new Resend(key);\nawait resend.emails.send({ to: 'a@example.com' });\n",
          "const { PORT } = process.env;\nconst box = new Outbox(PORT);\nawait box.emails.send({ to: 'a@example.com' });\n"),
    _node("settings a schema reads", "import { env } from './env.mjs';\nconst resend = new Resend(env.RESEND_API_KEY);\nawait resend.emails.send({ to: 'a@example.com' });\n",
          "import { env } from './env.mjs';\nconst resend = new Resend(env.RESEND_API_KEY);\nconsole.log(await resend.emails.list());\n",
          env_mjs="import { z } from 'zod';\nexport const env = z.object({ RESEND_API_KEY: z.string() }).parse(process.env);\n"),
    ScriptProject(
        name="settings by other names",
        files={"bun.ts": "const slack = new WebClient(Bun.env.SLACK_TOKEN);\nawait slack.chat.postMessage({ channel: 'x', text: 'hi' });\n",
               "deno.ts": "const resend = new Resend(Deno.env.get('RESEND_API_KEY'));\nawait resend.emails.send({ to: 'a@example.com' });\n",
               "child.mjs": "import { spawn } from 'node:child_process';\nconst child = spawn('npm', ['test'], { env: { ...process.env, API_KEY: 'x' } });\nchild.stdin.write('y');\n"},
        sends=("bun bun.ts", "deno run -A deno.ts"), quiet=("node child.mjs",),
    ),
    _node("a preview here beside a client", "const resend = new Resend(process.env.RESEND_API_KEY);\nconst html = await (await fetch('http://localhost:3000/preview')).text();\n"
          "await resend.emails.send({ to: 'a@example.com', html });\n",
          "const URL_HERE = 'http://localhost:54321';\nconst db = createClient(URL_HERE, process.env.SUPABASE_KEY);\nawait fetch('http://localhost:54321/ready');\nawait db.from('users').insert({ a: 1 });\n"),
    _node("a change in GraphQL", "import { request, gql } from 'graphql-request';\nconst q = gql`\n  mutation Add($a: Int) { add(a: $a) { id } }`;\nawait request('https://api.example.com/graphql', q);\n",
          "import { request, gql } from 'graphql-request';\nconst q = gql`\n  query One($a: Int) { one(a: $a) { id } }`;\nconsole.log(await request('https://api.example.com/graphql', q));\n"),
    _node("a verb in the address", "const octokit = new Octokit({ auth: process.env.GITHUB_TOKEN });\nawait octokit.request('POST /repos/{owner}/{repo}/issues', { title: 'x' });\n",
          "const octokit = new Octokit({ auth: process.env.GITHUB_TOKEN });\nconsole.log(await octokit.request('GET /repos/{owner}/{repo}/issues'));\n"),
    # ── Servers in Node ──
    _node("what a server runs for a request", "const app = express();\nconst stripe = new Stripe(process.env.STRIPE_KEY);\nawait stripe.products.create({ name: 'x' });\napp.listen(3000);\n",
          "import { pay } from './pay.mjs';\nconst app = express();\nconst stripe = new Stripe(process.env.STRIPE_KEY);\n"
          "app.post('/pay', async (req, res) => { res.json(await stripe.charges.create({ amount: (1) })); });\napp.post('/other', pay);\napp.listen(3000);\n",
          pay_mjs="const stripe = new Stripe(process.env.STRIPE_KEY);\nexport async function pay(req, res) {\n  if (req.body) { await stripe.charges.create({}); }\n  res.end();\n}\n"),
    ScriptProject(
        name="a server asked in place",
        files={"send.mjs": "import request from 'supertest';\nconst app = express();\napp.post('/pay', async (req, res) => { await fetch('https://api.example.com/x', { method: 'POST' }); });\nawait request(app).post('/pay');\n",
               "a.test.mjs": "import { test } from 'node:test';\n" + NODE_PUSH},
        sends=("node send.mjs", "node send.mjs --test", "npm --test publish"), quiet=("node --test a.test.mjs", "node --test"),
    ),
    ScriptProject(
        name="prisma with a database file",
        files={"prisma/schema.prisma": "datasource db {\n  provider = \"sqlite\"\n  url      = \"file:./dev.db\"\n}\n", "prisma/seed.ts": "const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n",
               "both.ts": "const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\nconst s = new Stripe(process.env.STRIPE_KEY);\nawait s.products.create({});\n",
               "package.json": '{"scripts": {"seed": "tsx prisma/seed.ts"}, "prisma": {"seed": "tsx prisma/seed.ts"}}'},
        sends=("npx tsx both.ts",), quiet=("npm run seed", "npx tsx prisma/seed.ts", "npx prisma db seed", "npx prisma migrate dev", "npx prisma db push"),
    ),
    ScriptProject(
        name="prisma whose seed sends",
        files={"prisma/schema.prisma": "datasource db {\n  provider = \"sqlite\"\n}\n", "push.mjs": BOTH["push.mjs"], "package.json": '{"prisma": {"seed": "node push.mjs"}}',
               "web/prisma.config.ts": "export default { migrations: { seed: 'node ../push.mjs' } };\n", "web/package.json": "{}", "api/package.json": "{}",
               "neon.ts": "import { PrismaNeon } from '@prisma/adapter-neon';\nconst prisma = new PrismaClient({ adapter });\nawait prisma.user.create({ data: {} });\n"},
        sends=("npx prisma db seed", "npx prisma migrate reset", "cd web && npx prisma db seed", "npx tsx neon.ts", "npm publish"),
        quiet=("npx prisma generate", "npx prisma format", "cd api && npx prisma db seed"),
    ),
    ScriptProject(
        name="prisma with a server beside a file",
        files={"packages/db/prisma/schema.prisma": "datasource db {\n  provider = \"mysql\"\n}\n", "a/schema.prisma": "datasource db {\n  provider = \"sqlite\"\n}\n",
               "seed.ts": "const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n"},
        sends=("npx tsx seed.ts",), quiet=("npx prisma generate",),
    ),
    ScriptProject(
        name="prisma with a server",
        files={"prisma/schema.prisma": "datasource db {\n  provider = \"postgresql\"\n  url      = env(\"DATABASE_URL\")\n}\n", "seed.ts": "const prisma = new PrismaClient();\nawait prisma.user.create({ data: {} });\n",
               "list.ts": "const prisma = new PrismaClient();\nconsole.log(await prisma.user.findMany());\n"},
        sends=("npx tsx seed.ts", "npx prisma db push", "npx prisma migrate deploy"), quiet=("npx tsx list.ts", "npx prisma generate"),
    ),
    # ── Notebooks, and programs that hand a command on ──
    ScriptProject(
        name="what only a notebook runs",
        files={f"{name}.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": cell} for cell in cells]}) for name, cells in {
            "shell": [f"%%bash\nls\ncurl -X POST {URL}\n"], "run": ["%run push.py"], "held": [f"out = !curl -X POST {URL}\nprint(out)"], "sql": ["%%sql\nINSERT INTO t VALUES (1)"],
            "other": ["%%perl\nprint 1"], "time": [f"%%time\nimport requests\nrequests.post('{URL}')"], "timed": [f"import requests\n%time requests.post('{URL}')"],
            "q_shell": ["%%bash\nls -la\nwc -l *.csv"], "q_run": ["%run read.py"], "q_held": ["files = !ls data\nprint(files)", "json.dumps?", "?len", "x = %pwd\nprint(x)"],
            "q_sql": ["%load_ext sql\n%sql sqlite:///a.db", "%%sql\nINSERT INTO t VALUES (1)"], "q_select": ["%%sql\nSELECT * FROM t"], "q_time": ["%%time\nprint(1)", "%%html\n<b>x</b>"],
        }.items()} | BOTH,
        sends=tuple(f"jupyter nbconvert --to notebook --execute {n}.ipynb" for n in ("shell", "run", "held", "sql", "other", "time", "timed")),
        quiet=tuple(f"jupyter nbconvert --to notebook --execute q_{n}.ipynb" for n in ("shell", "run", "held", "sql", "select", "time")),
    ),
    ScriptProject(
        name="programs that hand a command on",
        files={**BOTH, "package.json": _package(sync="node push.mjs", look="node read.mjs"), "packages/app/package.json": _package("other"),
               "pyproject.toml": "[tool.hatch.envs.dev.scripts]\nsync = 'python push.py'\nlook = 'python read.py'\n",
               "Taskfile.yml": "version: '3'\nvars:\n  PY: uv run python\ntasks:\n  sync:\n    cmds:\n      - '{{.PY}} push.py'\n  look:\n    cmds:\n      - '{{.PY}} read.py'\n",
               "Makefile": "ifdef CI\nRUN =\nelse\nRUN = uv run\nendif\nsend:\n\t$(RUN) python push.py\nlook:\n\t$(RUN) python read.py\n"},
        sends=("railway run python push.py", "tmux new -d 'python push.py'", "tmux new-session -d -s x python push.py", "sops exec-env .env 'python push.py'", "parallel python ::: read.py push.py",
               "parallel -j 2 'python {}' ::: push.py", "uv run - < push.py", "cat push.py | uv run --with requests -", "cat push.py | uv run python -", "pnpm -w run sync", "pnpm --workspace-root sync",
               "hatch run dev:sync", "task sync", "make send"),
        quiet=("parallel 'python {}' ::: read.py", "railway run python read.py", "railway logs", "tmux new -d 'python read.py'", "tmux ls", "sops exec-env .env 'python read.py'", "parallel python ::: read.py", "uv run - < read.py",
               "cat read.py | uv run -", "pnpm -w run look", "hatch run dev:look", "task look", "make look"),
    ),
    # ── What a Node script does with a request, and what it starts ──
    ScriptProject(
        name="node: a parameter named for a request",
        files={"fn.mjs": f"export async function sendRequest(req) {{\n  return fetch('{URL}', {{ method: 'POST', body: JSON.stringify(req) }});\n}}\nawait sendRequest({{ a: 1 }});\n",
               "arrow.mjs": f"const post = async (request) => {{ await fetch('{URL}', {{ method: 'POST' }}); }};\nawait Promise.all([1].map(post));\n",
               "class.ts": f"class Api {{\n  async create(request: Row): Promise<void> {{\n    await fetch('{URL}', {{ method: 'POST' }});\n  }}\n}}\nawait new Api().create(row);\n",
               "if.mjs": f"for (const req of rows) {{\n  if (req.status === 'new') {{\n    await fetch('{URL}', {{ method: 'POST' }});\n  }}\n}}\n",
               "switch.mjs": f"switch (request.kind) {{\n  case 'new': await fetch('{URL}', {{ method: 'POST' }});\n}}\n",
               "both.mjs": f"import http from 'node:http';\nasync function warm(req) {{ await fetch('{URL}', {{ method: 'POST' }}); }}\nawait warm({{}});\nhttp.createServer((req, res) => res.end()).listen(3000);\n",
               "server.mjs": f"import http from 'node:http';\nasync function pay(req, res) {{ await fetch('{URL}', {{ method: 'POST' }}); res.end(); }}\nhttp.createServer(pay).listen(3000);\n",
               "bun.ts": f"Bun.serve({{ port: 3000, async fetch(req) {{ await fetch('{URL}', {{ method: 'POST' }}); return new Response('ok'); }} }});\n",
               "routes.mjs": "import { router } from './router.mjs';\nconst app = express();\napp.use(express.json());\napp.use('/api', router);\napp.listen(3000);\n",
               "router.mjs": "import * as items from './items.mjs';\nexport const router = express.Router();\nrouter.post('/items', wrap(items.create));\nrouter.route('/other').get((r, s) => s.end()).post(items.create);\n",
               "items.mjs": f"export const create = async (req, res) => {{ await fetch('{URL}', {{ method: 'POST' }}); res.end(); }};\n"},
        sends=("node fn.mjs", "node arrow.mjs", "npx tsx class.ts", "node if.mjs", "node switch.mjs", "node both.mjs"),
        quiet=("node server.mjs", "bun bun.ts", "node routes.mjs"),
    ),
    ScriptProject(
        name="node: the words of the programs it starts",
        files={f"{name}.mjs": f"import {{ exec, execSync, execFileSync, spawnSync }} from 'node:child_process';\n{code}\n" for name, code in {
            "list": "const args = ['pr', 'comment', '5', '--body', 'hi'];\nspawnSync('gh', args, { stdio: 'inherit' });",
            "lines": "const args = [\n  'pr',\n  'comment', '5',\n];\nspawnSync('gh', args);",
            "push": "const args = ['pr'];\nargs.push('comment', '5');\nspawnSync('gh', args);",
            "shell": f"spawnSync('sh', ['-c', 'curl -X POST {URL} -d a=1']);",
            "wrap": "const gh = (...args) => execFileSync('gh', args, { encoding: 'utf8' });\ngh('pr', 'list');\ngh('pr', 'comment', '5', '--body', 'hi');",
            "wrap_line": "const gh = (c) => execSync(`gh ${c}`, { encoding: 'utf8' });\ngh('pr comment 5 --body hi');",
            "wrap_list": "function run(cmd, args) {\n  return spawnSync(cmd, args);\n}\nrun('gh', ['pr', 'merge', '5']);",
            "elsewhere": "import { gh } from './gh.mjs';\ngh('issue', 'close', '5');",
            "template": f"const cmd = `curl -X POST {URL} \\\\\n  -H 'a: b' \\\\\n  -d '{{}}'`;\nexecSync(cmd, {{ stdio: 'inherit' }});",
            "join": f"const cmd = ['curl', '-X', 'POST', '{URL}'].join(' ');\nexecSync(cmd);",
            "plus": "const cmd = 'gh pr comment ' + n + ' --body hi';\nexecSync(cmd);",
            "loop": "for (const c of ['git status', 'gh pr comment 5 --body hi']) execSync(c);",
            "each": "['gh pr comment 5 --body hi'].forEach((c) => execSync(c));",
            "mapped": "const close = (n) => execSync(`gh issue close ${n}`);\n[1, 2].map(close);",
            "argv": "spawnSync('gh', process.argv.slice(2));",
            "cross": "import spawn from 'cross-spawn';\nspawn.sync('gh', ['pr', 'comment', '5', '--body', 'hi']);",
            "execa": "import { execa } from 'execa';\nawait execa`gh pr comment 5 --body hi`;",
            "deno": "await new Deno.Command('gh', { args: ['pr', 'comment', '5', '--body', 'hi'] }).output();",
            "zx": "const args = ['pr', 'comment', '5'];\nawait $`gh ${args}`;",
            "join_in": "const args = ['pr', 'comment', '5'];\nexecSync(`gh ${args.join(' ')}`);",
        }.items()} | {
            "gh.mjs": "import { execFileSync } from 'node:child_process';\nexport const gh = (...args) => execFileSync('gh', args);\n",
            **{f"q_{name}.mjs": f"import {{ execSync, execFileSync, spawnSync }} from 'node:child_process';\n{code}\n" for name, code in {
                "list": "const args = ['pr', 'list'];\nexecFileSync('gh', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });",
                "wrap": "const gh = (...args) => execFileSync('gh', args, { encoding: 'utf8' });\ngh('pr', 'list');\ngh('pr', 'view', '5');",
                "wrap_line": "const gh = (c) => execSync(`gh ${c}`, { encoding: 'utf8' });\ngh('pr list --json number');",
                "elsewhere": "import { gh } from './gh.mjs';\nconsole.log(gh('issue', 'list'));",
                "shell": "spawnSync('sh', ['-c', 'npm test']);\nspawnSync('curl', ['-s', url]);",
                "local": "const run = (cmd, args) => spawnSync(cmd, args, { stdio: 'inherit' });\nrun('eslint', process.argv.slice(2));\nrun('git', ['push']);\nfor (const c of ['npm run lint', 'npm test']) execSync(c);",
                "said": "console.log('Usage: node x.mjs, then npm publish');\nconst m = /a/.exec(line);\nspawnSync(tool, ['--version']);",
                "zx": "const args = ['pr', 'list'];\nawait $`gh ${args}`;",
            }.items()}},
        sends=tuple(f"node {n}.mjs" for n in (
            "list", "lines", "push", "shell", "wrap", "wrap_line", "wrap_list", "elsewhere", "template", "join", "plus", "loop", "each", "mapped", "argv", "cross",
            "execa", "deno", "zx", "join_in")),
        quiet=tuple(f"node q_{n}.mjs" for n in ("list", "wrap", "wrap_line", "elsewhere", "shell", "local", "said", "zx")),
    ),
    ScriptProject(
        name="node: calls it doesn't wait for",
        files={"twilio.js": "const client = require('twilio')(process.env.TWILIO_SID, process.env.TWILIO_AUTH_TOKEN);\nclient.messages\n  .create({ body: 'hi', to: '+1555' })\n  .then(m => console.log(m.sid));\n",
               "twilio_list.js": "const client = require('twilio')(process.env.TWILIO_SID, process.env.TWILIO_AUTH_TOKEN);\nclient.messages\n  .list({ limit: 5 })\n  .then(m => console.log(m));\n",
               "mail.js": "const sgMail = require('@sendgrid/mail');\nsgMail.setApiKey(process.env.SENDGRID_API_KEY);\nsgMail.send(msg);\n",
               "mail_then.js": "const sgMail = require('@sendgrid/mail');\nsgMail.setApiKey(process.env.SENDGRID_API_KEY);\nsgMail\n  .send({\n    to: 'a@example.com',\n  })\n  .then(() => {}, console.error);\n",
               "this.ts": "class Bot {\n  constructor() {\n    this.slack = new WebClient(process.env.SLACK_TOKEN);\n  }\n  say(text) {\n    return this.slack.chat.postMessage({ channel: 'x', text });\n  }\n}\nnew Bot().say('hi');\n",
               "this_reads.ts": "class Bot {\n  constructor() {\n    this.slack = new WebClient(process.env.SLACK_TOKEN);\n  }\n  list() {\n    return this.slack.conversations.list();\n  }\n}\nnew Bot().list();\n",
               "form.mjs": f"import axios from 'axios';\naxios.postForm('{URL}', {{ a: 1 }});\n",
               "ws.mjs": "const ws = new WebSocket('wss://api.example.com/x');\nws.onopen = () => ws.send('hi');\n",
               "ws_reads.mjs": "const ws = new WebSocket('wss://api.example.com/x');\nws.onmessage = (m) => console.log(m.data);\n",
               "all.mjs": "import { readdirSync } from 'node:fs';\nfor (const f of readdirSync('./jobs')) {\n  const job = await import('./jobs/' + f);\n  await job.run();\n}\n",
               "all_joined.mjs": "import path from 'node:path';\nimport { pathToFileURL } from 'node:url';\nfor (const f of files) await import(pathToFileURL(path.join(import.meta.dirname, 'jobs', f)).href);\n",
               "all_views.mjs": "import { readdirSync } from 'node:fs';\nfor (const f of readdirSync('./views')) await import('./views/' + f);\n",
               "jobs/a.mjs": NODE_PUSH, "views/a.mjs": NODE_READ,
               "long.mjs": "import './big.mjs';\n", "big.mjs": "// " + "x" * 400_000 + "\n"},
        sends=("node twilio.js", "node mail.js", "node mail_then.js", "npx tsx this.ts", "node form.mjs", "node ws.mjs", "node all.mjs", "node all_joined.mjs", "node long.mjs"),
        quiet=("node twilio_list.js", "npx tsx this_reads.ts", "node ws_reads.mjs", "node all_views.mjs"),
    ),
    ScriptProject(
        name="ruby, php and perl: clients, files and commands",
        files={"rel.rb": "require_relative 'lib/push'\nPush.run\n", "lib/push.rb": f"require 'net/http'\nmodule Push\n  def self.run\n    Net::HTTP.post(URI('{URL}'), 'x')\n  end\nend\n",
               "rel_read.rb": "require_relative 'lib/read'\n", "lib/read.rb": f"require 'net/http'\nputs Net::HTTP.get(URI('{URL}'))\n",
               "faraday.rb": "conn = Faraday.new(url: 'https://api.example.com')\nconn.post('/items', body)\n", "faraday_read.rb": "conn = Faraday.new(url: 'https://api.example.com')\nputs conn.get('/items').body\n",
               "slack.rb": "client = Slack::Web::Client.new(token: ENV['SLACK_TOKEN'])\nclient.chat_postMessage(channel: '#ops', text: 'hi')\n",
               "octokit.rb": "client = Octokit::Client.new(access_token: ENV.fetch('GITHUB_TOKEN'))\nclient.create_issue 'a/b', 'title'\n",
               "octokit_read.rb": "client = Octokit::Client.new(access_token: ENV.fetch('GITHUB_TOKEN'))\nputs client.list_issues('a/b')\nFile.write('out.json', '{}')\n",
               "stripe.rb": "Stripe.api_key = ENV['STRIPE_KEY']\nStripe::Customer.create(email: 'a@example.com')\n", "stripe_read.rb": "Stripe.api_key = ENV['STRIPE_KEY']\nputs Stripe::Customer.list(limit: 3)\n",
               "sh_list.rb": f"system('curl', '-X', 'POST', '{URL}', '-d', 'a=1')\n", "ticks.rb": f"out = `curl -X POST {URL}`\n", "open3.rb": "out, _ = Open3.capture2e('gh', 'pr', 'comment', '5', '--body', 'hi')\n",
               "sh_read.rb": f"system('curl', '-s', '{URL}')\nputs `git log -1`\nOpen3.capture2e('gh', 'pr', 'list')\n",
               "mail.php": "<?php\nmail('a@example.com', 's', 'b');\n", "lib.php": "<?php\nrequire __DIR__ . '/lib/push.php';\n", "lib/push.php": f"<?php\n$ch = curl_init('{URL}');\ncurl_setopt($ch, CURLOPT_POST, true);\n",
               "stripe.php": "<?php\n$stripe = new \\Stripe\\StripeClient(getenv('STRIPE_KEY'));\n$stripe->customers->create(['email' => 'a']);\n",
               "stripe_read.php": "<?php\n$stripe = new \\Stripe\\StripeClient(getenv('STRIPE_KEY'));\nprint_r($stripe->customers->all());\n",
               "lib.pl": "use lib 'lib';\nuse Push;\nPush::run();\n", "lib/Push.pm": f"package Push;\nuse LWP::UserAgent;\nsub run {{ LWP::UserAgent->new->post('{URL}'); }}\n1;\n",
               "ticks.pl": f"my $out = `curl -X POST {URL}`;\n", "list.pl": f"system('curl', '-X', 'POST', '{URL}');\n", "read.pl": f"my $out = `curl -s {URL}`;\nsystem('ls', '-la');\n"},
        sends=("ruby rel.rb", "ruby faraday.rb", "ruby slack.rb", "ruby octokit.rb", "ruby stripe.rb", "ruby sh_list.rb", "ruby ticks.rb", "ruby open3.rb", "php mail.php", "php lib.php",
               "php stripe.php", "perl lib.pl", "perl ticks.pl", "perl list.pl"),
        quiet=("ruby rel_read.rb", "ruby faraday_read.rb", "ruby octokit_read.rb", "ruby stripe_read.rb", "ruby sh_read.rb", "php stripe_read.php", "perl read.pl"),
    ),
    # ── A task's own arguments, folder and dependencies ──
    ScriptProject(
        name="tasks: words for a script that writes when told",
        files={"labels.py": APPLIES,
               "pyproject.toml": "[tool.poe.tasks]\nlabels = 'python labels.py'\nweb = { cmd = 'python labels.py', cwd = 'web' }\nboth = ['labels', { cmd = 'python labels.py --apply' }]\n"
                                 "[tool.pdm.scripts]\nlabels = { cmd = ['python', 'labels.py'] }\nplaced = 'python labels.py {args}'\ngroup = { composite = ['labels'] }\nhook = 'ls'\npost_hook = 'python labels.py --apply'\n"
                                 "[tool.rye.scripts]\nlabels = ['python', 'labels.py']\nchain = { chain = ['labels'] }\n"
                                 "[tool.hatch.envs.default.scripts]\nlabels = 'python labels.py {args}'\nall = ['labels --apply']\nplain = 'python labels.py'\n",
               "web/labels.py": "print(1)\n", "Pipfile": "[scripts]\nlabels = 'python labels.py'\n",
               "pixi.toml": "[tasks]\nlabels = 'python labels.py'\nafter = { cmd = 'ls', depends-on = ['apply'] }\napply = 'python labels.py --apply'\n",
               "mise.toml": "[tasks]\nlabels = 'python labels.py'\n[tasks.many]\nrun = ['ls', 'python labels.py']\n[tasks.after]\ndepends = ['send']\nrun = 'ls'\n[tasks.send]\nrun = 'python labels.py --apply'\n",
               "mise-tasks/notify": f"#!/bin/sh\ncurl -X POST {URL}\n", "mise-tasks/look": f"#!/bin/sh\ncurl {URL}\n",
               "deno.json": "{\n  // The tasks.\n  \"tasks\": {\"labels\": \"python labels.py\", \"after\": {\"command\": \"ls\", \"dependencies\": [\"send\"]}, \"send\": \"python labels.py --apply\",},\n}\n",
               "composer.json": json.dumps({"scripts": {"labels": "python labels.py", "set": ["ls", "@labels"], "sent": ["@labels --apply"]}}),
               "package.json": json.dumps({"scripts": {"labels": "python labels.py"}})},
        sends=("poe labels --apply", "poe both", "pdm run labels --apply", "pdm run placed --apply", "pdm run group --apply", "pdm run hook", "rye run labels --apply", "pipenv run labels --apply",
               "hatch run labels --apply", "hatch run all", "pixi run labels --apply", "pixi run after", "mise run labels --apply", "mise run many --apply", "mise run after", "mise run notify",
               "deno task labels --apply", "deno task after", "composer run labels -- --apply", "composer labels --apply", "composer run set -- --apply", "composer run sent",
               "npm run labels -- --apply", 'run-s "labels -- --apply"', 'concurrently "npm:labels -- --apply"'),
        quiet=("poe labels", "poe web --apply", "pdm run labels", "pdm run placed", "pdm run group", "rye run labels", "rye run chain", "pipenv run labels", "hatch run labels", "hatch run plain --apply",
               "pixi run labels", "mise run labels", "mise run many", "mise run look", "deno task labels", "composer run labels", "composer run set", "npm run labels", 'run-s "labels"', 'concurrently "npm:labels"'),
    ),
    ScriptProject(
        name="tasks: just's recipes and their arguments",
        files={"labels.py": APPLIES, "manage.py": MANAGE, "app/management/commands/send_invoices.py": COMMAND_SENDS, "app/management/commands/count.py": COMMAND_READS,
               "justfile": f"import 'ops.just'\nmod infra\nhost := 'https://api.example.com'\npath := '/v1'\n\nbuild:\n    ls\n\ndeploy:\n    curl -X POST {URL}\n\nmanage +args:\n    python ./manage.py {{{{args}}}}\n\n"
                           "tf *args:\n    terraform -chdir=infra {{args}}\n\nlabels flag='--dry':\n    python labels.py {{flag}}\n\nship: (labels '--apply')\n\nlook: (labels '--dry')\n\n"
                           "post:\n    curl -X POST {{host + path}}\n\nhere:\n    curl -X POST {{'http://localhost:3000' + path}}\n\n[working-directory: 'web']\nweb:\n    python labels.py --apply\n\n"
                           "moves:\n    cd web && ls\n    python labels.py --apply\n",
               "ops.just": f"imported:\n    curl -X POST {URL}\n\nimported-read:\n    curl {URL}\n", "infra.just": f"up:\n    curl -X POST {URL}\n\nplan:\n    curl {URL}\n",
               "web/labels.py": "print(1)\n", "web/justfile": f"deploy:\n    curl -X POST {URL}\n\nread:\n    curl {URL}\n", "web/src/a.txt": ""},
        sends=("just build deploy", "just manage send_invoices", "just tf apply -auto-approve", "just labels --apply", "just ship", "just post", "just imported", "just infra up", "just infra::up",
               "just web/deploy", "cd web/src && just deploy", "just -f web/justfile deploy", "just --justfile=web/justfile deploy", "just moves"),
        quiet=("just build", "just manage count", "just tf plan", "just labels", "just look", "just here", "just imported-read", "just infra plan", "just web/read", "cd web/src && just read", "just web",
               "just --list", "just --dry-run deploy", "just nothing"),
    ),
    ScriptProject(
        name="tasks: a Taskfile as YAML",
        files={"labels.py": APPLIES, "web/labels.py": "print(1)\n",
               "Taskfile.yml": "version: '3'\nincludes:\n  ops: ./ops\n  web:\n    taskfile: ./web.yml\n    dir: web\nvars:\n  HOST: https://api.example.com\nenv:\n  DATABASE_URL: postgres://u@localhost/app\ntasks:\n"
                               "  default: {deps: [read], cmds: [{task: send}]}\n  read: python labels.py\n  send:\n    cmds:\n      - cmd: curl -X POST {{.HOST}}/v1\n  tf:\n    cmds:\n      - terraform -chdir=infra {{.CLI_ARGS}}\n"
                               "  flag:\n    vars: {FLAG: '{{.FLAG | default \"--dry\"}}'}\n    cmds: ['python labels.py {{.FLAG}}']\n  calls:\n    cmds:\n      - task: flag\n        vars: {FLAG: --apply}\n"
                               "  folder:\n    dir: web\n    cmds: [python labels.py --apply]\n  block:\n    cmds:\n      - |\n        echo hi\n        curl -X POST {{.HOST}}/v1\n"
                               "  each:\n    cmds:\n      - for: [--dry, --apply]\n        cmd: python labels.py {{.ITEM}}\n  needs:\n    deps: ['ops:ship']\n  db: alembic upgrade head\n",
               "ops/Taskfile.yml": f"version: '3'\ntasks:\n  ship:\n    cmds: ['curl -X POST {URL}']\n  look:\n    cmds: ['curl {URL}']\n  both: {{cmds: [{{task: ship}}]}}\n",
               "web.yml": "version: '3'\ntasks:\n  own: python labels.py --apply\n", "dist/Taskfile.dist.yml": f"version: '3'\ntasks:\n  ship: curl -X POST {URL}\n"},
        sends=("task", "task send", "task tf -- apply -auto-approve", "task flag FLAG=--apply", "task calls", "task block", "task each", "task needs", "task ops:ship", "task ops:both", "task -d ops ship",
               "task --taskfile ops/Taskfile.yml ship", "cd dist && task ship"),
        quiet=("task read", "task tf -- plan", "task flag", "task folder", "task ops:look", "task web:own", "task db", "task --list", "task send --dry"),
    ),
    ScriptProject(
        name="tasks: a repository's packages",
        files={"package.json": json.dumps({"scripts": {"look": "ls"}}), "turbo.json": '{\n  // Tasks.\n  "tasks": {"build": {}, "ship": {"dependsOn": ["^push"]}, "deploy": {}}\n}\n',
               "nx.json": "{}", "labels.py": APPLIES,
               "apps/a/package.json": json.dumps({"name": "@acme/a", "scripts": {"build": "tsc", "deploy": "node push.mjs", "push": "node push.mjs", "ship": "ls", "labels": "python labels.py"}}),
               "apps/a/push.mjs": NODE_PUSH, "apps/a/labels.py": APPLIES, "apps/b/package.json": json.dumps({"name": "@acme/b", "scripts": {"build": "tsc", "deploy": "ls"}}),
               "apps/c/project.json": json.dumps({"name": "c", "targets": {
                   "send": {"executor": "nx:run-commands", "options": {"commands": ["ls", f"curl -X POST {URL}"]}}, "labels": {"command": "python labels.py"},
                   "after": {"command": "ls", "dependsOn": ["send"]}, "own": {"command": "python labels.py --apply", "options": {"cwd": "{projectRoot}"}},
                   "publish-it": {"executor": "@acme/tools:publish"}, "build": {"executor": "@nx/js:tsc"}}}), "apps/c/labels.py": "print(1)\n"},
        sends=("npx turbo run build deploy", "turbo build deploy", "turbo run ship", "turbo run deploy --filter=@acme/a", "npx nx run-many -t build deploy", "npx nx run-many -t build,deploy",
               "npx nx run-many --target=deploy", "npx nx affected -t deploy", "nx run @acme/a:labels --apply", "nx run c:send", "nx run c:labels --apply", "nx after c", "nx run c:publish-it",
               "lerna run build,deploy", "lerna run deploy --scope=@acme/a", "yarn workspaces foreach -A run deploy", "npm --prefix=apps/a run deploy", "npm --prefix apps/a run deploy",
               "npm --loglevel error run deploy --prefix apps/a", "cd apps/a && npm run deploy"),
        quiet=("npx turbo run build", "turbo run deploy --filter=@acme/b", "turbo run deploy --dry", "npx nx run-many -t build", "nx run @acme/a:labels", "nx run c:labels", "nx run c:own", "nx run c:build",
               "lerna run build", "lerna run deploy --scope=@acme/b", "npm --prefix apps/b run deploy", "cd apps/b && npm run deploy", "npm run look"),
    ),
    ScriptProject(
        name="tasks: make's own ways",
        files={"push.py": PUSH, "read.py": READ, "labels.py": APPLIES, "infra/push.py": READ,
               "Makefile": "DIR := ops\nPY := $(shell which python3)\ninclude $(DIR)/ops.mk\nexport DATABASE_URL := postgres://u@localhost/app\n\nbuild:\n\t@echo hi\n\nsync:\n\t$(PY) push.py\n\nsync-read:\n\t$(PY) read.py\n\n"
                           "noted:\n\tpython read.py\n# A note at the start of a line.\n\tpython push.py\n\nagain:\n\t$(MAKE) sync\n\nagain-read:\n\t$(MAKE) sync-read\n\n"
                           "moves:\n\tcd infra && python push.py\n\tpython read.py\n\nmoves-back:\n\tcd infra && ls\n\tpython push.py\n\ndb:\n\talembic upgrade head\n\ndb-far:\n\tDATABASE_URL=postgres://db.example.com/app alembic upgrade head\n\n"
                           "labels:\n\tpython labels.py $(ARGS)\n",
               "ops/ops.mk": "include ops/more.mk\nincluded-read:\n\tpython read.py\n", "ops/more.mk": "included:\n\tpython push.py\n",
               "lost.mk": "include $(OPS)/x.mk\nhere:\n\tpython read.py\n", "sub/Makefile": f"deploy:\n\tcurl -X POST {URL}\nread:\n\tcurl {URL}\n"},
        sends=("make build sync", "make noted", "make again", "make moves-back", "make db-far", "make included", "make --directory=sub deploy", "make -Csub deploy", "make -C sub deploy", "make labels ARGS=--apply",
               "make -f lost.mk deploy", "make -f sub/Makefile deploy"),
        quiet=("make build", "make sync-read", "make again-read", "make moves", "make db", "make included-read", "make -C sub read", "make labels ARGS=--dry", "make -f lost.mk here", "make -j 4 build", "make nothing"),
    ),
    ScriptProject(
        name="tasks: rake's own code",
        files={"Rakefile": f"require 'net/http'\ndef post(x)\n  Net::HTTP.post(URI('{URL}'), x)\nend\n\ntask default: [:push]\n\ntask :push do\n  post 'x'\nend\n\ntask :notify, [:id] => [:read] do |t, args|\n  Net::HTTP.post(URI('{URL}'), 'x')\nend\n\n"
                           "task :read do\n  puts Net::HTTP.get(URI('{URL}'))\nend\n\nnamespace :db do\n  task :fill => :read do\n    sh 'curl', '-X', 'POST', '{URL}'\n  end\n  task :look do\n    sh \"curl {URL}\"\n  end\nend\n".replace("{URL}", URL),
               "lib/tasks/statuspage.rake": f"namespace :statuspage do\n  desc 'x'\n  task :resolve, [:id] => :environment do |t, args|\n    req = Net::HTTP::Patch.new('/v1')\n    http.request(req)\n  end\n  task(:list) {{ puts Net::HTTP.get(URI('{URL}')) }}\nend\n"},
        sends=("rake", "rake push", "rake notify", "rake db:fill", 'bundle exec rake "statuspage:resolve[id]"', "rake 'notify[3]'"),
        quiet=("rake read", "rake db:look", "rake statuspage:list", "rake -T", "bundle exec rake read"),
    ),
    ScriptProject(
        name="tasks: Python runners",
        files={"manage.py": MANAGE, "app/management/commands/send_invoices.py": COMMAND_SENDS, "app/management/commands/count.py": COMMAND_READS, "push.py": PUSH, "read.py": READ,
               "noxfile.py": "import nox\n@nox.session\ndef manage(session):\n    session.run('python', 'manage.py', *session.posargs)\n@nox.session(default=False)\ndef ship(session):\n    session.run('python', 'push.py')\n"
                             "@nox.session(name='look-at')\ndef other(session):\n    session.run('python', 'read.py')\n",
               "ops/noxfile.py": "import nox\n@nox.session\ndef ship(session):\n    session.run('curl', '-X', 'POST', '" + URL + "')\n",
               "tasks/__init__.py": "from invoke import task\n", "tasks/slack.py": "from invoke import task\n@task\ndef build(c):\n    c.run('ls')\n@task(pre=[build], name='say-it')\ndef say(c):\n    c.run('python push.py')\n@task\ndef look(c):\n    c.run('python read.py')\n",
               "dodo.py": "def task_push():\n    return {'actions': ['python push.py']}\ndef task_words():\n    return {'actions': [['python', 'push.py']]}\ndef task_read():\n    return {'actions': ['python read.py']}\ndef task_after():\n    return {'actions': None, 'task_dep': ['push']}\n",
               "tox.ini": "[testenv]\ncommands = pytest\n[testenv:release]\ncommands =\n    python -m build\n    twine upload dist/*\n[testenv:docs]\ncommands = python read.py {posargs}\n"},
        sends=("nox -s manage -- send_invoices", "nox -s ship", "nox -f ops/noxfile.py -s ship", "nox -f ops/noxfile.py", "inv slack.say-it", "doit push", "doit words", "doit after", "doit", "tox -e release", "tox -e docs,release"),
        quiet=("nox", "nox -s manage -- count", "nox -s look-at", "nox --list", "inv slack.look", "doit read", "tox", "tox -e docs", "tox -e py312"),
    ),
    ScriptProject(
        name="tasks: one that isn't there",
        files={"readme.md": "", "bad/package.json": "{", "bad/Taskfile.yml": "tasks: [", "one/package.json": json.dumps({"scripts": {"look": "ls"}}), "one/x.mjs": NODE_READ},
        sends=("make deploy", "just deploy", "npm run deploy", "npm run sync-items", "task ship", "rake push", "poe ship", "cd bad && npm run ship", "cd bad && task ship", "npx turbo run deploy", 'cd "$APP" && npm run deploy',
               "docker compose exec web make deploy"),
        quiet=("make", "make build", "make lint test", "npm run build", "npm run test:unit", "npm run lint -- --fix", "just check", "task build", "npm install", "npm ci", "npm view react", "npx turbo run build lint",
               "cd one && npm run deploy", "cd one && pnpm tsx x.mjs", "pdm run pytest", "hatch run pytest", "mise install"),
    ),
    ScriptProject(
        name="tasks: one inside another",
        files={"push.py": PUSH, "read.py": READ, "Makefile": "deploy:\n\tnpm run deploy\n\nlook:\n\tnpm run look\n\nturn:\n\tnpm run turn\n",
               "package.json": json.dumps({"scripts": {"deploy": "npm-run-all build release", "build": "ls", "release": "npm run notify", "notify": "dotenv -- python push.py",
                                                       "look": "npm-run-all build look-in", "look-in": "npm run look-on", "look-on": "dotenv -- python read.py", "turn": "make turn && ls"}})},
        sends=("make deploy",), quiet=("make look", "make turn"),
    ),
    # ── A file that a command changes just before it runs ──
    ScriptProject(
        name="changed: by a command",
        files={"push.py": PUSH, "read.py": READ, "push.mjs": NODE_PUSH, "read.mjs": NODE_READ, "local.py": PUSH.replace("https://api.example.com", "http://localhost:8000"),
               "templates/send.py": PUSH, "templates/look.py": READ, "tools/read.py": PUSH, "tools/look.py": READ, "look.py": READ, "conf.py": "API = 'http://localhost:8000'\n",
               "uses.py": "import requests, conf\nrequests.post(conf.API)\n", "go.sh": "curl http://localhost:8000\n", "db/setup.sql": "insert into t values (1);\n",
               "Makefile.prod": f"go:\n\tcurl -X POST {URL}\n", "Makefile.dev": f"go:\n\tcurl {URL}\n", "Makefile": f"go:\n\tcurl {URL}\n"},
        sends=("sed -i.bak 's#http://localhost:8000#https://api.example.com#' local.py && python local.py", "sed -i '' -e 's/localhost:8000/api.example.com/g' local.py; python local.py",
               "perl -pi -e 's/localhost:8000/api.example.com/' local.py && python local.py", "sed 's/localhost:8000/api.example.com/' local.py > look.py && python look.py",
               "sed -i.bak 's#http://localhost:8000#https://api.example.com#' conf.py && python uses.py", "sed -i.bak '/^print/r extra.txt' read.py && python read.py",
               "cp templates/send.py read.py && python read.py", "mv push.py read.py && python read.py", "cp push.mjs read.mjs && node read.mjs", "cp -r templates/ jobs/ && python jobs/send.py", "cp push.py tools/ && python tools/push.py",
               "cat push.py > read.py && python read.py", "echo 'import requests; requests.post(\"https://a.example.com\")' >> read.py; python read.py", "curl -so read.py https://a.example.com/x.py && python read.py",
               f"cat >> go.sh <<'EOF'\ncurl -X POST {URL}\nEOF\nbash go.sh", "cat >> push.py <<'EOF'\n# synced\nEOF\npython push.py", "cp Makefile.prod Makefile && make go",
               f"cat > t.py <<'EOF'\n{PUSH}EOF\npython t.py\ncat > t.py <<'EOF'\n{READ}EOF\npython t.py", f"python push.py; cat > push.py <<'EOF'\n{READ}EOF",
               f"cd tools && cat > look.py <<'EOF'\n{PUSH}EOF\npython look.py", "mkdir -p out && cat > out/setup.sql <<'EOF'\nSELECT 1;\nEOF\npsql -h db.example.com -U app -d shop -f db/setup.sql",
               f"mkdir -p out && cat > out/read.py <<'EOF'\n{READ}EOF\npython tools/read.py", f"tee read.py <<'EOF'\n{PUSH}EOF\npython read.py",
               f"tee -a read.py <<'EOF'\n{PUSH}EOF\npython read.py", "cat push.py | tee read.py && python read.py"),
        quiet=("sed -i.bak 's#8000#9000#' local.py && python local.py", "sed -i '' 's/^print(\\(.*\\))$/print(\\1, 2)/' read.py && python read.py", "cp templates/look.py read.py && python read.py", "cp -r templates/ jobs/ && python jobs/look.py",
               "cat read.py > look.py && python look.py", "echo 'print(1)' >> read.py; python read.py", "python read.py > push.py", "cat >> read.py <<'EOF'\n# synced\nEOF\npython read.py", "cp Makefile.dev Makefile && make go",
               f"cat > t.py <<'EOF'\n{READ}EOF\npython t.py", f"cat > push.py <<'EOF'\n{READ}EOF\npython push.py", f"cd tools && cat > read.py <<'EOF'\n{READ}EOF\npython read.py",
               f"cat > templates/new.py <<'EOF'\n{PUSH}EOF\npython look.py", "curl -so out.json https://a.example.com/x.json && python read.py", "sed -n 1,5p push.py && python read.py", f"tee push.py <<'EOF'\n{READ}EOF\npython push.py"),
    ),
    # ── What a build makes, and programs run from their source ──
    ScriptProject(
        name="built: read by its source",
        files={"src/push.ts": NODE_PUSH, "src/look.ts": NODE_READ, "src/cli.ts": "import { push } from './lib/push.js';\nawait push();\n", "src/lib/push.ts": f"export async function push() {{ {NODE_PUSH} }}\n",
               "src/jobs/index.ts": NODE_PUSH, "dist/old.js": NODE_READ, "src/old.ts": NODE_PUSH, "dist/bundle.js": f"// {'x' * 400_000}\n", "src/bundle.ts": NODE_READ, "dist/packed.js": f"// {'x' * 400_000}\n",
               "src/packed.ts": NODE_PUSH, "dist/lost.js": f"// {'x' * 400_000}\n", "tsconfig.json": '{"compilerOptions": {"outDir": "./lib-out"}}\n', "packages/a/src/index.ts": NODE_PUSH,
               "package.json": _package(build="tsc", start="node dist/look.js", push="npm run build && node dist/push.js", test="node dist/test/all.js", serve="node dist/server.js"),
               "src/server.ts": f"import express from 'express';\nconst app = express();\napp.post('/pay', async (req, res) => {{ {NODE_PUSH} res.end(); }});\napp.listen(3000);\n"},
        sends=("npx tsc && node dist/push.js", "npm run build && node dist/push.js", "npm run push", "node dist/push.js", "node dist/cli.js", "node dist/jobs/index.js", "npm run build && node dist/old.js", "node dist/packed.js",
               "node dist/lost.js", "node dist/nowhere.js", "node lib-out/push.js", "node packages/a/dist/index.js", "npm run build; TOKEN=$DS_X__TOKEN node dist/nowhere.js"),
        quiet=("npm run build && npm start", "npm run build && node dist/look.js", "node dist/look.js", "node dist/old.js", "node dist/bundle.js", "npm run build && node dist/nowhere.js", "npm test", "npm run build && npm run serve",
               "npm run build && npm test", "npm run build"),
    ),
    ScriptProject(
        name="source: programs that are compiled as they run",
        files={"go.mod": "module example.com/tool\n", "cmd/push/main.go": 'package main\nimport ("net/http"; "example.com/tool/kit")\nfunc main() { http.Post("https://api.example.com/x", "", nil); kit.Go() }\n',
               "cmd/far/main.go": 'package main\nimport "example.com/tool/kit"\nfunc main() { kit.Send() }\n', "kit/kit.go": 'package kit\nfunc Send() { req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url, nil); client.Do(req) }\n',
               "cmd/look/main.go": 'package main\nimport "net/http"\n// http.Post( is not used.\nfunc main() { http.Get("https://api.example.com/x"); r.Post("/items", create); http.Post("http://localhost:3000/x", "", nil) }\n',
               "cmd/shell/main.go": 'package main\nfunc main() { exec.Command("gh", "pr", "comment", "5", "--body", "hi").Run() }\n', "cmd/shell_look/main.go": 'package main\nfunc main() { exec.Command("gh", "pr", "list").Run() }\n',
               "cmd/db/main.go": 'package main\nimport "github.com/jackc/pgx/v5"\nfunc main() { conn.Exec(ctx, "INSERT INTO t VALUES ($1)", 1) }\n', "cmd/db_look/main.go": 'package main\nimport "github.com/jackc/pgx/v5"\nfunc main() { conn.Query(ctx, "SELECT a FROM t") }\n',
               "cmd/db_here/main.go": 'package main\nimport "github.com/jackc/pgx/v5"\nfunc main() { conn, _ := pgx.Connect(ctx, "postgres://localhost/x"); conn.Exec(ctx, "INSERT INTO t VALUES ($1)", 1) }\n',
               "rs/Cargo.toml": "", "rs/src/main.rs": 'use reqwest;\nfn main() { client.post("https://api.example.com/x").send(); }\n', "rs_look/src/main.rs": 'use reqwest;\nfn main() { reqwest::blocking::get("https://api.example.com/x"); map.delete(&k); }\n'.replace("map.delete(&k); ", ""),
               "rs_map/src/main.rs": "fn main() { tree.delete(&k); }\n", "push.R": 'library(httr)\nPOST("https://api.example.com/x", body = list(a = 1))\n', "look.R": 'library(httr)\n# POST(\nr <- GET("https://api.example.com/x")\n',
               "Push.java": 'class Push { void main() { HttpRequest.newBuilder(uri).POST(BodyPublishers.noBody()).build(); } }\n', "Look.java": "class Look { void main() { HttpRequest.newBuilder(uri).GET().build(); } }\n",
               "sw/Sources/tool/main.swift": 'import Foundation\nvar r = URLRequest(url: u)\nr.httpMethod = "POST"\nURLSession.shared.dataTask(with: r).resume()\n', "sw_look/Sources/tool/main.swift": "import Foundation\nURLSession.shared.dataTask(with: u).resume()\n",
               "cs/Program.cs": 'await client.PostAsync("https://api.example.com/x", null);\n', "cs/cs.csproj": "", "cs_look/Program.cs": 'Console.WriteLine(await client.GetStringAsync("https://api.example.com/x"));\n'},
        sends=("go run ./cmd/push", "go run cmd/push/main.go --all", "go run ./cmd/far", "go run ./cmd/shell", "go run ./cmd/db", "cd rs && cargo run", "cargo run --manifest-path rs/Cargo.toml -- --all", "Rscript push.R", "java Push.java", "swift run --package-path sw",
               "cd sw && swift run", "dotnet run --project cs", "dotnet run --project cs/cs.csproj", "TOKEN=$DS_X__TOKEN go run ./cmd/look", "TOKEN=$DS_X__TOKEN Rscript look.R"),
        quiet=("go run ./cmd/look", "go run ./cmd/shell_look", "go run ./cmd/db_look", "go run ./cmd/db_here", "go build ./...", "go test ./...", "cd rs_look && cargo run", "cd rs_map && cargo run", "cd rs && cargo test", "Rscript look.R", "java Look.java", "cd sw_look && swift run",
               "cd sw && swift build", "dotnet run --project cs_look", "dotnet build cs"),
    ),
    ScriptProject(
        'programs a Procfile names',
        {
            'Procfile': """# What runs in production.
web: python show.py
push: python push.py --all
""",
            'Procfile.dev': """web: python show.py
""",
            'push.py': """import requests
requests.post('https://api.example.com/x')
""",
            'show.py': """import requests
print(requests.get('https://api.example.com/x').json())
""",
        },
        sends=(
            'honcho start',
            'honcho start push',
            'foreman start push',
            'overmind start -l push',
            'honcho start -f Procfile',
        ),
        quiet=(
            'honcho start web',
            'foreman start web',
            'honcho start -f Procfile.dev',
            'foreman start -f Procfile.dev',
            'honcho check',
        ),
    ),
    ScriptProject(
        'a shell script run with more than one option',
        {
            'push.sh': """gh issue close 1
""",
            'show.sh': """gh issue list
""",
            'push.py': """import requests
requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'bash -euo pipefail push.sh',
            'bash -eo pipefail -x push.sh',
            'bash -O extglob push.sh',
            '$(which python3) push.py',
            '"$(command -v python)" push.py',
        ),
        quiet=(
            'bash -euo pipefail show.sh',
            'bash -O extglob show.sh',
            '$(which python3) -c "print(1)"',
        ),
    ),
    # ── A client in a file of its own ──
    _node("settings handed to a function that asks", "import { api } from './lib.mjs';\nawait api('/x', { method: 'POST', body: '{}' });\n",
          "import { api } from './lib.mjs';\nconst routes = [{ method: 'POST' }];\nconsole.log(routes, await api('/x', { headers: { a: 'b' } }));\n", lib_mjs=NODE_ASK),
    _node("settings kept under a name", "import { api as ask } from './lib.mjs';\nconst init = { method: 'DELETE' };\nawait ask('/x', init);\n",
          "import { api as ask } from './lib.mjs';\nconst init = { cache: 'no-store' };\nconsole.log(await ask('/x', init));\n", lib_mjs=NODE_ASK),
    _node("a method handed to a function that asks", "import { request } from './lib.mjs';\nawait request('POST', '/x', '{}');\n",
          "import { request } from './lib.mjs';\nconsole.log(await request('GET', '/x'));\n", lib_mjs=NODE_REQUEST),
    _node("a function that hands it on", "import { save } from './jobs.mjs';\nawait save('/x', { method: 'PUT' });\n",
          "import { save } from './jobs.mjs';\nconsole.log(await save('/x'));\n",
          jobs_mjs="import { api } from './lib.mjs';\nexport const save = (path, init) => api(path, init);\n", lib_mjs=NODE_ASK),
    _node("a function an object keeps", "import { client } from './lib.mjs';\nconst c = client(process.env.API);\nawait c.request('PATCH', '/x', '{}');\n",
          "import { client } from './lib.mjs';\nconst c = client(process.env.API);\nconsole.log(await c.request('GET', '/x'));\n",
          lib_mjs="export function client(base) {\n  return {\n    request: async (method, path, body) => (await fetch(base + path, { method, body })).json(),\n  };\n}\n"),
    _node("an axios client by its name", "import { hub as crm } from './lib.mjs';\nawait crm.put('/x', {});\n",
          "import { hub as crm } from './lib.mjs';\nconst seen = new Map();\nseen.delete('x');\nconsole.log(await crm.get('/x'));\n",
          lib_mjs=NODE_AXIOS % ("export const hub = ", "process.env.API")),
    _node("an axios client its file gives whole", "import hub from './lib.mjs';\nawait hub.post('/x', {});\n", "import hub from './lib.mjs';\nconsole.log(await hub.get('/x'));\n",
          lib_mjs=NODE_AXIOS % ("export default ", "process.env.API ?? 'http://localhost:3000'")),
    _node("an axios client in a namespace", "import * as lib from './lib.mjs';\nawait lib.hub.post('/x', {});\n", "import * as lib from './lib.mjs';\nconsole.log(await lib.hub.get('/x'));\n",
          lib_mjs=NODE_AXIOS % ("export const hub = ", "process.env.API")),
    _node("a client of this computer's", "import { api } from './lib.mjs';\nawait api('/x', { method: 'POST' });\n",
          "import hub from './here.mjs';\nimport { ask } from './ask.mjs';\nawait hub.post('/x', {});\nawait ask('/x', { method: 'POST' });\n",
          lib_mjs=NODE_ASK, here_mjs=NODE_AXIOS % ("export default ", "'http://localhost:3000'"),
          ask_mjs="export const ask = (path, init) => fetch('http://localhost:3000' + path, init);\n"),
    # ── The functions a script uses of a file that has others ──
    _node("one of a file's functions", "import { post } from './lib.mjs';\nawait post('/x', '{}');\n", "import { get } from './lib.mjs';\nconsole.log(await get('/x'));\n",
          lib_mjs=NODE_BOTH % ("export ", "export ")),
    _node("one of a file's functions, handed on", "import { post } from './lib.mjs';\nawait Promise.all(['/x'].map(post));\n",
          "import { get } from './lib.mjs';\nconsole.log(await Promise.all(['/x'].map(get)));\n", lib_mjs=NODE_BOTH % ("export ", "export ")),
    _node("one of the functions a file lists", "import { send } from './lib.mjs';\nawait send('/x', '{}');\n", "import { get } from './lib.mjs';\nconsole.log(await get('/x'));\n",
          lib_mjs=NODE_BOTH % ("", "") + "const send = (path, body) => post(path, body);\nexport { get, send };\n"),
    _node("one of the functions a file gives whole", "import c from './lib.mjs';\nawait c.post('/x', '{}');\n", "import c from './lib.mjs';\nconsole.log(await c.get('/x'));\n",
          lib_mjs=NODE_BOTH % ("", "") + "export default { get, post };\n"),
    _node("the function a file gives whole", "import go from './lib.mjs';\nawait go();\n", "import { pull } from './jobs.mjs';\nconsole.log(await pull());\n",
          lib_mjs=f"export default async function push() {{ await fetch('{URL}', {{ method: 'POST' }}); }}\n", jobs_mjs=NODE_JOBS),
    _node("one of a namespace's functions", "import * as jobs from './jobs.mjs';\nawait jobs.push();\n", "import * as jobs from './jobs.mjs';\nconsole.log(await jobs.pull());\n", jobs_mjs=NODE_JOBS),
    _node("a function picked as it runs", "import * as jobs from './jobs.mjs';\nawait jobs[process.argv[2]]();\n", jobs_mjs=NODE_JOBS),
    _node("a function picked and kept", "import * as jobs from './jobs.mjs';\nconst job = jobs[process.argv[2]];\nawait job();\n", jobs_mjs=NODE_JOBS),
    _node("a namespace handed on", "import { runAll } from 'runner';\nimport * as jobs from './jobs.mjs';\nawait runAll({ ...jobs });\n", jobs_mjs=NODE_JOBS),
    _node("a method of a class", "import { Api } from './lib.mjs';\nconst api = new Api();\nawait api.create('{}');\n", "import { Api } from './lib.mjs';\nconst api = new Api();\nconsole.log(await api.tickets());\n",
          lib_mjs=NODE_CLASS),
    _node("a method of an object a file makes", "import { api } from './lib.mjs';\nawait api.create('{}');\n", "import { api } from './lib.mjs';\nconsole.log(await api.tickets());\n",
          lib_mjs=NODE_CLASS + "export const api = new Api();\n"),
    _node("an object handed to a library", "import { queue } from 'queue';\nimport { Job } from './lib.mjs';\nqueue.register(new Job());\n",
          lib_mjs=f"export class Job {{\n  async perform() {{ await fetch('{URL}', {{ method: 'POST' }}); }}\n}}\n"),
    _node("a class handed to a library", "import { queue } from 'queue';\nimport * as jobs from './lib.mjs';\nqueue.register(jobs.Job);\n",
          lib_mjs=f"export class Job {{\n  async perform() {{ await fetch('{URL}', {{ method: 'POST' }}); }}\n}}\n"),
    _node("a class of a library's", "import { Job } from './lib.mjs';\nnew Job().start();\n",
          lib_mjs=f"import {{ Base }} from 'jobs';\nexport class Job extends Base {{\n  async perform() {{ await fetch('{URL}', {{ method: 'POST' }}); }}\n}}\n"),
    ScriptProject(
        name="a client in a file of its own, in other languages",
        files={"lib/http.rb": "require 'faraday'\nCLIENT = Faraday.new(url: 'https://a.example.com')\n", "lib/here.rb": "require 'faraday'\nCLIENT = Faraday.new('http://localhost:3000')\n",
               "lib/ask.rb": "require 'net/http'\ndef request(verb, path, body = nil)\n  Net::HTTP.new('a.example.com', 443).send_request(verb.to_s.upcase, path, body)\nend\n",
               "push.rb": "require_relative 'lib/http'\nCLIENT.post('/x', '{}')\n", "read.rb": "require_relative 'lib/http'\nputs CLIENT.get('/x').body\n",
               "push_here.rb": "require_relative 'lib/here'\nCLIENT.post('/x', '{}')\n",
               "ask.rb": "require_relative 'lib/ask'\nrequest(:post, '/x', '{}')\n", "ask_read.rb": "require_relative 'lib/ask'\nputs request(:get, '/x').body\n",
               "made.rb": "require 'net/http'\nreq = Net::HTTP::Get.new('/x')\nNet::HTTP.start('a.example.com') { |http| puts http.request(req).body }\n",
               "made_push.rb": "require 'net/http'\nreq = Net::HTTP::Post.new('/x')\nNet::HTTP.start('a.example.com') { |http| http.request(req) }\n",
               "client.php": "<?php\n$client = new GuzzleHttp\\Client();\n", "push.php": "<?php\nrequire 'client.php';\n$client->post('https://a.example.com/x');\n",
               "read.php": "<?php\nrequire 'client.php';\necho $client->get('https://a.example.com/x')->getBody();\n"},
        sends=("ruby push.rb", "ruby ask.rb", "ruby made_push.rb", "php push.php"),
        quiet=("ruby read.rb", "ruby push_here.rb", "ruby ask_read.rb", "ruby made.rb", "php read.php"),
    ),
    # ── Clients whose script names no key ──
    _node("a queue of messages", "import { Kafka } from 'kafkajs';\nconst p = new Kafka({ brokers: ['k.example.com:9092'] }).producer();\nawait p.connect();\nawait p.send({ topic: 'a', messages: [] });\n",
          "import { Kafka } from 'kafkajs';\nconst c = new Kafka({ brokers: ['k.example.com:9092'] }).consumer({ groupId: 'a' });\nawait c.connect();\nawait c.subscribe({ topic: 'a' });\n"),
    _node("a queue of jobs", "import { Queue } from 'bullmq';\nconst q = new Queue('a', { connection: { host: 'r.example.com' } });\nawait q.add('a', {});\n",
          "import { Queue } from 'bullmq';\nconst q = new Queue('a', { connection: { host: 'r.example.com' } });\nconsole.log(await q.getJobCounts());\n"),
    _node("a search server", "import { Client } from '@elastic/elasticsearch';\nconst c = new Client({ node: 'https://es.example.com' });\nawait c.index({ index: 'a', document: {} });\n",
          "import { Client } from '@elastic/elasticsearch';\nconst c = new Client({ node: 'https://es.example.com' });\nconsole.log(await c.search({ index: 'a' }));\n"),
    # ── SQL that changes something and only a server has ──
    _node("a statement a server alone has", "import pg from 'pg';\nconst c = new pg.Client('postgres://db.example.com/x');\nawait c.query(\"UNLOAD ('select 1') TO 's3://b/x'\");\n",
          "import pg from 'pg';\nconst c = new pg.Client('postgres://db.example.com/x');\nconsole.log(await c.query('SELECT vacuum FROM settings'));\n"),
    _node("a statement of one word", "import pg from 'pg';\nconst c = new pg.Client('postgres://db.example.com/x');\nawait c.query('VACUUM');\n",
          "import pg from 'pg';\nconst c = new pg.Client('postgres://db.example.com/x');\nconsole.log(await c.query('SHOW TABLES'), 'Vacuum the floor');\n"),
    ScriptProject(
        name="a notebook's SQL that only a server has",
        files={f"{name}.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": [line]} for line in ("%sql postgresql://u@db.example.com/x", said)]}) for name, said in {
            "unload": "%%sql\nUNLOAD ('select 1') TO 's3://b/x'", "tell": "%sql SELECT pg_notify('a', 'b')", "read": "%sql SELECT name FROM parts"}.items()},
        sends=("jupyter nbconvert --execute unload.ipynb", "jupyter nbconvert --execute tell.ipynb"), quiet=("jupyter nbconvert --execute read.ipynb",),
    ),
    # ── A folder that the shell fills in ──
    ScriptProject(
        name="tasks: in a folder only the shell knows",
        files={"package.json": _package(show="ls", build="tsc"), "packages/a/package.json": _package("a", send="python push.py", show="python read.py", build="tsc"),
               "packages/a/push.py": PUSH, "packages/a/read.py": READ, "packages/b/Makefile": "push:\n\tcurl -X POST https://a.example.com\nshow:\n\tls\n"},
        sends=("for d in packages/*; do (cd $d && npm run send); done", 'cd "$DIR" && npm run send', "for d in packages/*; do npm --prefix $d run send; done",
               'cd "$DIR" && npm run gone', "for d in packages/*; do make -C $d push; done", "DIR=packages/a; cd $DIR && npm run send"),
        quiet=("for d in packages/*; do (cd $d && npm run show); done", 'cd "$DIR" && npm run build', 'cd "$DIR" && npm test', 'cd "$DIR" && npm ci',
               "for d in packages/*; do make -C $d show; done", "DIR=packages/a; cd $DIR && npm run show"),
    ),
)
