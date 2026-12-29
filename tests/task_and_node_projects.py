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


def _package(name: str = "app", **scripts: str) -> str:
    return json.dumps({"name": name, "scripts": scripts})


def _node(name: str, sends: str, quiet: str = "", **files: str) -> ScriptProject:
    """A Node script that sends, and one like it that doesn't."""
    held = {"send.mjs": sends, **({"quiet.mjs": quiet} if quiet else {}), **{k.replace("__", "/").replace("_mjs", ".mjs"): v for k, v in files.items()}}
    return ScriptProject(name=name, files=held, sends=("node send.mjs",), quiet=("node quiet.mjs",) if quiet else ())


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
)
