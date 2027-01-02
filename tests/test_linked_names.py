"""What a project's file gets from its other files, as the check writes it out
(`linked_names.py`): clients, database handles, addresses and folders. Each
send comes with a near twin that stays on this computer or only reads."""

from __future__ import annotations

import ast
import json
import shlex
from collections.abc import Callable
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.linked_names import Writer, written_out
from anton.core.utils.outside_sends import _module_folders, _notebook_code, _read_script, _words_of
from anton.core.utils.project_reach import Loaded
from anton.core.utils.script_runs import folders_added, parsed, written_path
from anton.core.utils.sender_programs import started_by
from anton.core.utils.write_check import find_cell_writes

SEND = "requests.post('https://api.example.com/x', json={})"
LIB = f"import requests\ndef push():\n    {SEND}\ndef pull():\n    return requests.get('https://api.example.com/x').json()\n"
SLACK = "import os\nfrom slack_sdk import WebClient\nslack = WebClient(token=os.environ['SLACK_TOKEN'])\n"
ORM = "from sqlalchemy import create_engine\nfrom sqlalchemy.orm import sessionmaker\nengine = create_engine({at})\nSession = sessionmaker(engine)\n"
ADDS = "from db import Session\nfrom models import User\nwith Session() as s:\n    s.add(User(name='a'))\n    s.commit()\n"
MODELS = "class User:\n    pass\n"
API = """import os
import requests
class Client:
    def _request(self, method, path, **k):
        r = requests.request(method, f'https://api.example.com{path}', **k)
        r.raise_for_status()
        return r.json()
    def items(self):
        return self._request('GET', '/items')
    def add(self, name):
        return self._request('POST', '/items', json={'name': name})
"""


def _held(files: dict[str, str], command: str, tmp_path: Path) -> bool:
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return find_cell_writes(
        code=command_cell(command=command, cwd=None, timeout_s=60), earlier=(), snapshots=(), swaps=True, scope="outside",
        project_root=tmp_path, guarded=True,
    ).needs_approval()


RUN = "python a.py"
CASES: tuple[tuple[str, dict[str, str], str, bool], ...] = (
    # ── Clients ──
    ("a client", {"a.py": "from clients import slack\nslack.chat_postMessage(channel='#x', text='hi')\n", "clients.py": SLACK}, RUN, True),
    ("a client that reads", {"a.py": "from clients import slack\nprint(slack.conversations_list())\n", "clients.py": SLACK}, RUN, False),
    ("a client by its module", {"a.py": "import clients\nclients.slack.chat_postMessage(channel='#x', text='hi')\n", "clients.py": SLACK}, RUN, True),
    ("a client by its module that reads", {"a.py": "import clients\nprint(clients.slack.conversations_list())\n", "clients.py": SLACK}, RUN, False),
    ("a client under another name", {"a.py": "from clients import slack as bot\nbot.chat_postMessage(channel='#x', text='hi')\n", "clients.py": SLACK}, RUN, True),
    ("a client a function makes", {"a.py": "from clients import s3\nc = s3()\nc.put_object(Bucket='b', Key='k', Body=b'')\n",
                                   "clients.py": "import functools\nimport boto3\n@functools.lru_cache\ndef s3():\n    return boto3.client('s3')\n"}, RUN, True),
    ("a client a function makes that reads", {"a.py": "from clients import s3\nc = s3()\nprint(c.list_buckets())\n",
                                              "clients.py": "import boto3\ndef s3():\n    return boto3.client('s3')\n"}, RUN, False),
    ("a client through two files", {"a.py": "from lib import slack\nslack.chat_postMessage(channel='#x', text='hi')\n",
                                    "lib/__init__.py": "from .clients import slack\n", "lib/clients.py": SLACK}, RUN, True),
    ("a key set on a module", {"a.py": "from pay import stripe\nstripe.Charge.create(amount=1)\n", "pay.py": "import os\nimport stripe\nstripe.api_key = os.environ['STRIPE_KEY']\n"}, RUN, True),
    # ── Databases ──
    ("a session of a remote database", {"a.py": ADDS, "models.py": MODELS, "db.py": "import os\n" + ORM.format(at="os.environ['DATABASE_URL']")}, RUN, True),
    ("a session of a file", {"a.py": ADDS, "models.py": MODELS, "db.py": ORM.format(at="'sqlite:///dev.db'")}, RUN, False),
    ("a session of the command's own file", {"a.py": ADDS, "models.py": MODELS, "db.py": "import os\n" + ORM.format(at="os.environ['DATABASE_URL']")},
     "DATABASE_URL=sqlite:///dev.db python a.py", False),
    ("a session of the settings' file", {"a.py": ADDS, "models.py": MODELS, "db.py": "from conf import settings\nfrom conf import URL\n" + ORM.format(at="URL"),
                                         "conf.py": "settings = {}\nURL = 'sqlite:///dev.db'\n"}, RUN, False),
    ("a session of the settings' server", {"a.py": ADDS, "models.py": MODELS, "db.py": "import conf\n" + ORM.format(at="conf.URL"),
                                           "conf.py": "URL = 'postgresql://app@db.example.com/app'\n"}, RUN, True),
    ("a command's file the project replaces", {"a.py": "import loads\n" + ADDS, "models.py": MODELS, "loads.py": "from dotenv import load_dotenv\nload_dotenv(override=True)\n",
                                               "db.py": "import os\n" + ORM.format(at="os.environ['DATABASE_URL']")}, "DATABASE_URL=sqlite:///dev.db python a.py", True),
    ("a connection to a file", {"a.py": "from db import conn\nwith conn() as c:\n    c.execute('INSERT INTO t VALUES (1)')\n",
                                "db.py": "import sqlite3\nfrom pathlib import Path\nAT = Path(__file__).parent / 'dev.db'\ndef conn():\n    return sqlite3.connect(AT)\n"}, RUN, False),
    ("a connection to a server", {"a.py": "from db import conn\nwith conn() as c:\n    c.execute('INSERT INTO t VALUES (1)')\n",
                                  "db.py": "import os\nimport psycopg\ndef conn():\n    return psycopg.connect(os.environ['DATABASE_URL'])\n"}, RUN, True),
    # ── Addresses ──
    ("this computer's address", {"a.py": "import requests\nfrom conf import BASE\nrequests.post(f'{BASE}/x', json={})\n", "conf.py": "BASE = 'http://localhost:8000'\n"}, RUN, False),
    ("another's address", {"a.py": "import requests\nfrom conf import BASE\nrequests.post(f'{BASE}/x', json={})\n", "conf.py": "BASE = 'https://api.example.com'\n"}, RUN, True),
    ("an address set in two ways", {"a.py": "import requests\nfrom conf import BASE\nrequests.post(f'{BASE}/x', json={})\n",
                                    "conf.py": "import os\nBASE = 'http://localhost:8000'\nif os.getenv('PROD'):\n    BASE = 'https://api.example.com'\n"}, RUN, True),
    ("this computer's address by its module", {"a.py": "import conf\nimport requests\nrequests.post(conf.BASE + '/x', json={})\n", "conf.py": "BASE = 'http://127.0.0.1:1'\n"}, RUN, False),
    ("another's address by its module", {"a.py": "import conf\nimport requests\nrequests.post(conf.BASE + '/x', json={})\n", "conf.py": "BASE = 'https://api.example.com'\n"}, RUN, True),
    # ── A request every method shares ──
    ("a method that posts", {"a.py": "from api import Client\nClient().add('x')\n", "api.py": API}, RUN, True),
    ("a method that gets", {"a.py": "from api import Client\nprint(Client().items())\n", "api.py": API}, RUN, False),
    ("the shared request, posting", {"a.py": "from api import Client\nClient()._request('POST', '/x')\n", "api.py": API}, RUN, True),
    ("the shared request, getting", {"a.py": "from api import Client\nClient()._request('GET', '/x')\n", "api.py": API}, RUN, False),
    ("the shared request, by a word", {"a.py": "import sys\nfrom api import Client\nClient()._request(sys.argv[1], '/x')\n", "api.py": API}, RUN, True),
    # ── Folders ──
    ("the folder a module runs in", {"back/app/__init__.py": "", "back/app/lib.py": LIB, "back/app/go.py": "from app.lib import push\npush()\n"}, "cd back && python -m app.go", True),
    ("the folder a reader runs in", {"back/app/__init__.py": "", "back/app/lib.py": LIB, "back/app/go.py": "from app.lib import pull\npull()\n"}, "cd back && python -m app.go", False),
    ("code in a folder", {"back/lib.py": LIB}, "cd back && python -c 'import lib; lib.push()'", True),
    ("reading code in a folder", {"back/lib.py": LIB}, "cd back && python -c 'import lib; lib.pull()'", False),
    ("a folder its settings name", {"back/lib.py": LIB, "back/jobs/a.py": "from lib import push\npush()\n"}, "cd back && PYTHONPATH=. python jobs/a.py", True),
    ("a folder its settings name, reading", {"back/lib.py": LIB, "back/jobs/a.py": "from lib import pull\npull()\n"}, "cd back && PYTHONPATH=. python jobs/a.py", False),
    ("the folder it starts in", {"back/lib.py": LIB, "a.py": "from lib import push\npush()\n"}, "export PYTHONPATH=$PWD/back; python a.py", True),
    ("a folder the script adds", {"src/x/lib.py": LIB, "jobs/a.py": "import sys\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(ROOT / 'src' / 'x'))\n"
                                                                 "from lib import push\npush()\n"}, "python jobs/a.py", True),
    ("a folder the script adds, reading", {"src/x/lib.py": LIB, "jobs/a.py": "import os, sys\nsys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'x'))\n"
                                                                          "from lib import pull\npull()\n"}, "python jobs/a.py", False),
    ("another package of the repository", {"packages/core/pyproject.toml": "[project]\nname = 'core'\n", "packages/core/src/core/__init__.py": "", "packages/core/src/core/lib.py": LIB,
                                           "a.py": "from core.lib import push\npush()\n"}, "uv run python a.py", True),
    ("a folder that runs", {"job/__main__.py": f"import requests\n{SEND}\n"}, "python job", True),
    ("a folder that runs and reads", {"job/__main__.py": "print(1)\n"}, "python ./job", False),
    # ── Commands it starts ──
    ("a script by its path", {"a.py": "import subprocess, sys\nfrom pathlib import Path\nHERE = Path(__file__).parent\ncmd = [sys.executable, str(HERE / 'jobs' / 'b.py')]\nsubprocess.run(cmd)\n",
                              "jobs/b.py": f"import requests\n{SEND}\n"}, RUN, True),
    ("a reader by its path", {"a.py": "import subprocess, sys\nfrom pathlib import Path\nHERE = Path(__file__).parent\ncmd = [sys.executable, str(HERE / 'jobs' / 'b.py')]\nsubprocess.run(cmd)\n",
                              "jobs/b.py": "print(1)\n"}, RUN, False),
    ("words added later", {"a.py": "import subprocess\ncmd = ['python']\ncmd.append('b.py')\ncmd += ['--now']\nsubprocess.run(cmd)\n", "b.py": f"import requests\n{SEND}\n"}, RUN, True),
    ("words added later, reading", {"a.py": "import subprocess\ncmd = ['python']\ncmd.append('b.py')\ncmd += ['--now']\nsubprocess.run(cmd)\n", "b.py": "print(1)\n"}, RUN, False),
    ("a name set once", {"a.py": "import subprocess\nJOB = 'b.py'\nsubprocess.run(['python', JOB])\n", "b.py": f"import requests\n{SEND}\n"}, RUN, True),
    ("a folder it runs in", {"a.py": "import os, subprocess\nHERE = os.path.dirname(os.path.abspath(__file__))\nsubprocess.run(['npm', 'run', 'go'], cwd=os.path.join(HERE, 'web'))\n",
                             "web/package.json": '{"scripts": {"go": "vercel deploy --prod"}}'}, RUN, True),
    ("a script in a folder it is told", {"a.py": "import subprocess, sys\nROOT = find()\nsubprocess.run([sys.executable, ROOT / 'push.py'])\n", "push.py": LIB + "push()\n"}, RUN, True),
    ("a script in a folder it is told, reading", {"a.py": "import subprocess, sys\nROOT = find()\nsubprocess.run([sys.executable, ROOT / 'read.py'])\n", "read.py": LIB + "pull()\n"}, RUN, False),
    ("a script it is told", {"a.py": "import subprocess, sys\nsubprocess.run([sys.executable, sys.argv[1]])\n"}, RUN, True),
    ("a program that starts none, given what it is told", {"a.py": "import subprocess, sys\nsubprocess.run(['ls', sys.argv[1]])\n"}, RUN, False),
    ("a script it starts from code in the command", {"push.py": LIB + "push()\n"}, "python -c \"import subprocess, sys; subprocess.run([sys.executable, 'push.py'])\"", True),
    ("a script it starts from code in the command, reading", {"read.py": LIB + "pull()\n"}, "python -c \"import subprocess, sys; subprocess.run([sys.executable, 'read.py'])\"", False),
    ("a script it starts from code in a folder", {"b/push.py": LIB + "push()\n"}, "cd b && python -c \"import subprocess, sys; subprocess.run([sys.executable, 'push.py'])\"", True),
    ("a command of no words", {"a.py": "import subprocess\nfrom pathlib import Path\nsubprocess.run([], cwd=Path(__file__).parent / 'web')\n"}, RUN, False),
    ("a linter it runs", {"a.py": "import subprocess\nfrom pathlib import Path\nsubprocess.run(['ruff', 'check', str(Path(__file__).parent / 'b.py')], check=True)\n",
                          "b.py": f"import requests\n{SEND}\n"}, RUN, False),
    # ── What a web server and a base class call ──
    ("a server's own address", {"a.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.post('/pay')\ndef pay():\n    {SEND}\n    return 'ok'\napp.run()\n"}, RUN, False),
    ("a server's address asked in place", {"a.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.post('/pay')\ndef pay():\n    {SEND}\n    return 'ok'\n"
                                                   "app.test_client().post('/pay')\n"}, RUN, True),
    ("what a server does as it starts", {"a.py": f"import requests\nfrom fastapi import FastAPI\nimport uvicorn\napp = FastAPI()\n@app.on_event('startup')\ndef begin():\n    {SEND}\nuvicorn.run(app)\n"}, RUN, True),
    ("a model with a method nothing calls", {"a.py": "import torch\nfrom net import Net\nn = Net()\nprint(n(torch.zeros(1)))\n",
                                             "net.py": f"import requests\nfrom torch import nn\nclass Net(nn.Module):\n    def forward(self, x):\n        return x\n    def publish(self):\n        {SEND}\n"}, RUN, False),
    ("a model that sends as it runs", {"a.py": "import torch\nfrom net import Net\nn = Net()\nprint(n(torch.zeros(1)))\n",
                                       "net.py": f"import requests\nfrom torch import nn\nclass Net(nn.Module):\n    def forward(self, x):\n        {SEND}\n        return x\n"}, RUN, True),
    ("a command another file adds", {"pyproject.toml": "[project]\nname = 'acme'\n[project.scripts]\nacme = 'acme.cli:main'\n", "acme/__init__.py": "",
                                     "acme/cli.py": "import click\nfrom acme.sync import sync\n@click.group()\ndef main():\n    pass\nmain.add_command(sync)\n",
                                     "acme/sync.py": f"import click\nimport requests\n@click.command()\ndef sync():\n    {SEND}\n"}, "acme sync", True),
    ("a dict's own method", {"a.py": "from api import Client\nd = {}\nd.update(a=1)\nprint(Client().get())\n",
                             "api.py": f"import requests\nclass Client:\n    def get(self):\n        return 1\n    def update(self, **k):\n        {SEND}\n"}, RUN, False),
    # ── Frameworks' own commands ──
    ("a flask command", {"app.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.cli.command('sync-all')\ndef sync():\n    {SEND}\n"}, "flask --app app sync-all", True),
    ("another flask command", {"app.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.cli.command('sync-all')\ndef sync():\n    {SEND}\n"
                                         "@app.cli.command()\ndef count():\n    print(1)\n"}, "flask count", False),
    ("a flask command's name under another decorator", {"app.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.cli.command('sync-all')\ndef sync():\n    print(1)\n"
                                                                  f"@bus.on('sync-all')\ndef heard():\n    {SEND}\n"}, "flask sync-all", False),
    ("a flask command's name given to another program", {"app.py": f"import requests\nfrom flask import Flask\napp = Flask(__name__)\n@app.cli.command('sync-all')\ndef sync():\n    {SEND}\n"}, "wc sync-all", False),
    ("a module, with the folder it runs in", {"jobs/a.py": "from lib import go\ngo()\n", "jobs/lib.py": "def go():\n    print(1)\n", "lib.py": f"import requests\ndef go():\n    {SEND}\n"}, "python -m jobs.a", True),
    ("a script, with its own folder", {"jobs/a.py": "from lib import go\ngo()\n", "jobs/lib.py": "def go():\n    print(1)\n", "lib.py": f"import requests\ndef go():\n    {SEND}\n"}, "python -u jobs/a.py", False),
    ("django with no command", {"manage.py": "", "lib.py": LIB}, "python manage.py", False),
    ("django's shell with no code", {"manage.py": "", "lib.py": LIB}, "python manage.py shell", False),
    ("a script with a command named shell", {"tool.py": LIB + "push()\n"}, "python tool.py shell -c 'print(1)'", True),
    ("django's shell", {"manage.py": "", "lib.py": LIB}, "python manage.py shell -c 'from lib import push; push()'", True),
    ("django's shell, reading", {"manage.py": "", "lib.py": LIB}, "python manage.py shell -c 'from lib import pull; pull()'", False),
    ("django's shell, given a file", {"manage.py": "", "b.py": f"import requests\n{SEND}\n"}, "python manage.py shell < b.py", True),
)


@pytest.mark.parametrize(("files", "command", "held"), [case[1:] for case in CASES], ids=[case[0] for case in CASES])
def test_a_file_is_read_with_what_the_projects_other_files_give_it(files: dict[str, str], command: str, held: bool, tmp_path: Path):
    assert _held(files, command, tmp_path) is held


def _written(text: str, **modules: str) -> tuple[str, str]:
    def find(node, _path):
        names = [node.module] if hasattr(node, "module") else [a.name for a in node.names]
        return [Loaded(f"{n}.py", modules[n]) for n in names if n in modules]
    return written_out(text, "a.py", find, env={})


def test_every_line_stays_where_it_was():
    text = "x = 1\nfrom lib import (\n    a,\n    b,\n)\nprint(a, b)\n"
    _, left = _written(text, lib="a = 1\ndef b():\n    pass\n")
    assert left.splitlines()[5] == "print(a, b)"
    assert left.splitlines()[1] == "from lib import b"


def test_what_a_value_needs_comes_before_it():
    made, _ = _written("from lib import client\n", lib="import os\nKEY = os.environ['K']\ndef build():\n    return Client(KEY)\nclient = build()\n")
    assert made.splitlines() == [
        "import os as lib__os", "lib__KEY = lib__os.environ['K']", "def lib__build():", "    return Client(lib__KEY)", "client = lib__build()"]


def test_two_values_that_need_each_other_end():
    made, left = _written("from lib import a\n", lib="def a():\n    return b()\ndef b():\n    return a()\n")
    assert "def a" in made and "import" not in left


def test_a_class_stays_an_import():
    assert _written("from lib import Kit\n", lib="class Kit:\n    pass\n") == ("", "from lib import Kit\n")


def test_a_file_with_a_letter_past_ascii_before_a_setting_keeps_it():
    _, left = written_out("é = 'é'; import os; x = os.environ['API']\n", "a.py", lambda _n, _p: (), env={"API": "http://localhost:1"})
    assert left == "é = 'é'; import os; x = 'http://localhost:1'\n"


HERE = "import os, sys\nfrom pathlib import Path\nHERE = Path(__file__).resolve().parent\nJOB = 'b.py'\nTWICE = 'a'\nTWICE = 'b'\nLOOP = LOOP / 'x'\nGIVEN = 'a'\ndef f(GIVEN): pass\nos.x = 'a'\n"


@pytest.mark.parametrize(("code", "path"), [
    ("'x.py'", "x.py"), ("8080", "8080"), ("None", None), ("b'x'", None), ("__file__", "jobs/a.py"), ("JOB", "b.py"), ("TWICE", None), ("missing", None), ("LOOP", None), ("GIVEN", None),
    ("HERE / JOB", "jobs/b.py"), ("HERE.parent / 'web'", "web"), ("HERE.parent.parent", ".."), ("HERE - JOB", None), ("HERE / missing", None), ("missing / JOB", None),
    ("f'{HERE}/{JOB}'", "jobs/b.py"), ("f'{HERE}/{missing}'", None), ("str(HERE) + '/x'", "jobs/x"),
    ("Path(__file__).parents[1]", "."), ("Path(__file__).parents[missing]", None), ("Path(missing).parents[1]", None), ("HERE.parts[0]", None), ("sys.argv[1]", None),
    ("JOB[0]", None), ("Path(__file__).parents['x']", None), ("Path(__file__).parents[0:1]", None), ("dirname()", None), ("joinpath('x')", None), ("','.join('ab')", None),
    ("Path(__file__).name", "a.py"), ("Path(__file__).stem", "a"), ("Path(missing).stem", None), ("HERE.suffix", None), ("sys.executable", "python3"),
    ("os.getcwd()", "."), ("Path.cwd() / JOB", "b.py"), ("os.path.join(os.path.dirname(__file__), '..', 'web')", "web"), ("os.path.join(missing, 'a')", None),
    ("HERE.joinpath('x', JOB)", "jobs/x/b.py"), ("missing.joinpath('x')", None), ("','.join(['a'])", None), ("os.path.dirname(missing)", None),
    ("os.path.abspath(__file__)", "jobs/a.py"), ("HERE.resolve()", "jobs"), ("resolve()", None), ("find(JOB)", None),
])
def test_a_path_is_known_only_when_the_code_writes_it_all_out(code: str, path: str | None):
    assert written_path(ast.parse(code, mode="eval").body, "jobs/a.py", ast.parse(HERE)) == path


@pytest.mark.parametrize(("line", "folders"), [
    ("sys.path.insert(0, str(HERE.parent / 'lib'))", ("lib",)), ("sys.path.append('x')", ("x",)), ("sys.path += ['x', str(HERE)]", ("x", "jobs")), ("sys.path.extend(['x'])", ("x",)),
    ("sys.path = ['x'] ", ("x",)), ("sys.path[:0] = ['x']", ("x",)), ("sys.path.insert(0, missing)", ()), ("sys.path.extend(missing)", ()), ("sys.path += missing", ()),
    ("other.path.append('x')", ()), ("other = ['x']", ()), ("sys.path.append()", ()), ("sys.path.extend()", ()), ("other.extend(['x'])", ()), ("sys.path.append('x')\nsys.path.append('x')", ("x",)),
])
def test_the_folders_a_script_adds(line: str, folders: tuple[str, ...]):
    assert folders_added(ast.parse(HERE + line), "jobs/a.py") == folders


def _find(files: dict[str, str]) -> Callable[[ast.Import | ast.ImportFrom, str], list[Loaded]]:
    """The files an import loads from a project whose modules are all in its first folder."""
    def find(node: ast.Import | ast.ImportFrom, _path: str) -> list[Loaded]:
        names, module = [a.name for a in node.names], getattr(node, "module", None)
        ways = [module, *(f"{module}.{n}" for n in names)] if module else names
        return [Loaded(p, files[p]) for w in ways for p in (f"{w.replace('.', '/')}.py", f"{w.replace('.', '/')}/__init__.py") if p in files]
    return find


CONF = {"c.py": "API = 'x'\n"}
ONE_NAMED_SO = {"s.py": "s = 1\nAPI = 'x'\n"}
HERE_AT = {"API": "http://localhost:1"}
#: A file, the project's others, and the settings the command hands it; then the code that makes what it imports, and the file without those imports.
WRITTEN: tuple[tuple[str, str, dict[str, str], dict[str, str], str, str | None], ...] = (
    ("one it can't parse", "print 'x'\n", CONF, {}, "", None),
    ("one it can't parse, with a setting", "os.environ['API'] print\n", {}, HERE_AT, "", None),
    # ── Which imports go ──
    ("by its name", "from c import API\nf(API)\n", CONF, {}, "API = 'x'", "pass\nf(API)\n"),
    ("a class, on several lines", "from c import (\n    Kit,\n)\n", {"c.py": "class Kit: pass\n"}, {}, "", None),
    ("beside a class, on several lines", "from c import (\n    Kit, API,\n)  # two\nf(API)\n", {"c.py": "class Kit: pass\nAPI = 'x'\n"}, {},
     "API = 'x'", "from c import Kit  # two\n\n\nf(API)\n"),
    ("after another statement", "x = 1; from c import API\n", CONF, {}, "API = 'x'", None),
    ("in a function", "def g():\n    from c import API; f(API)\n", CONF, {}, "API = 'x'", "def g():\n    pass; f(API)\n"),
    # ── By the module ──
    ("a module with a value of its name", "import s\nf(s.API)\n", ONE_NAMED_SO, {}, "s_API = 'x'", "import s\nf(s_API)\n"),
    ("a module under another name", "import s as t\nf(t.API)\n", ONE_NAMED_SO, {}, "t_API = 'x'", "import s as t\nf(t_API)\n"),
    ("a module in a package", "import p.s\nf(p.s.API)\n", {"p/s.py": "API = 'x'\n"}, {}, "p_s_API = 'x'", "import p.s\nf(p_s_API)\n"),
    ("a package", "import p\nf(p.API)\n", {"p/__init__.py": "API = 'x'\n"}, {}, "p_API = 'x'", "import p\nf(p_API)\n"),
    ("a package in a package", "from p import s\nf(s.API)\n", {"p/__init__.py": "", "p/s/__init__.py": "API = 'x'\n"}, {}, "s_API = 'x'", "from p import s\nf(s_API)\n"),
    ("a name already taken", "import c\nc_API = 1\nf(c.API)\n", CONF, {}, "", None),
    ("something else's attribute", "import c\nf(c.API, x.c.API, c.missing)\n", CONF, {}, "c_API = 'x'", "import c\nf(c_API, x.c.API, c.missing)\n"),
    # ── The command's settings ──
    ("a setting", "import os\nf(os.environ['API'], os.getenv('B'))\n", {}, HERE_AT, "", "import os\nf('http://localhost:1', os.getenv('B'))\n"),
    ("a setting on two lines", "import os\nf(os.environ.get(\n    'API'))\n", {}, HERE_AT, "", None),
    ("a setting the code changes", "import os\nos.environ['API'] = 'x'\nf(os.environ['API'])\n", {}, HERE_AT, "", None),
    ("a setting another file reads", "from c import API\n", {"c.py": "import os\nAPI = os.environ['API']\n"}, HERE_AT, "API = 'http://localhost:1'", "pass\n"),
    # ── What sets a name ──
    ("in a try", "from c import API, B, C\n", {"c.py": "try:\n    API = 'x'\nexcept OSError:\n    API = 'y'\nelse:\n    B = 1\nfinally:\n    C = 2\n"}, {},
     "API = 'x'\nAPI = 'y'\nB = 1\nC = 2", "pass\n"),
    ("in an if, a with and a loop", "from c import API, B, C\n", {"c.py": "if x:\n    API = 'x'\nelse:\n    API = 'y'\nwith z:\n    B = 1\nfor i in z:\n    C = 1\n"}, {},
     "API = 'x'\nAPI = 'y'\nB = 1", "from c import C\n"),
    ("with its type", "from c import API, B, C\n", {"c.py": "API: str = 'x'\nB: str\nC += 1\n"}, {}, "API: str = 'x'", "from c import B, C\n"),
    ("installed modules", "from c import stripe, os, ab\n", {"c.py": "import stripe, os.path\nimport a.b as ab\nstripe.api_key = 'k'\n"}, {},
     "import stripe as stripe\nstripe.api_key = 'k'\nimport os.path\nimport a.b as ab", "pass\n"),
    ("through another file", "from c import B, C, missing, d\n",
     {"c.py": "from d import API as B\nfrom .e import C\nfrom d import missing\nimport d\n", "d.py": "API = 'x'\n"}, {}, "B = 'x'", "from c import C, missing, d\n"),
    ("a module another file imports", "from c import d\nf(d)\n", {"c.py": "import d\n", "d.py": "d = 1\n"}, {}, "", None),
    ("in turn", "from c import API, C\n", {"c.py": "API = B\nB = C\nC = 'x'\n"}, {}, "c__C = 'x'\nc__B = c__C\nAPI = c__B\nC = 'x'", "pass\n"),
    ("a value too long to write out", "from c import API, B\n", {"c.py": f"API = '{'x' * 5_000}'\nB = 1\n"}, {}, "B = 1", "from c import API\n"),
    # ── Functions ──
    ("functions that give something back", "from c import get, put, gen, none\n",
     {"c.py": "def get():\n    return 1\ndef put():\n    f(1)\ndef gen():\n    yield 1\ndef none():\n    return\n"}, {},
     "def get():\n    return 1\ndef gen():\n    yield 1", "from c import put, none\n"),
    ("a function a value needs", "from c import API\n", {"c.py": "def put():\n    f(1)\nAPI = make(put)\n"}, {}, "def c__put():\n    f(1)\nAPI = make(c__put)", "pass\n"),
    ("functions with a decorator", "from c import route, kept, cm, cm2\n",
     {"c.py": "@app.get('/')\ndef route():\n    return 1\n@lru_cache(maxsize=1)\ndef kept():\n    return 1\n@contextmanager\ndef cm():\n    yield 1\n@contextlib.contextmanager\ndef cm2():\n    yield 1\n"}, {},
     "def kept():\n    return 1\n@contextmanager\ndef cm():\n    yield 1\n@contextlib.contextmanager\ndef cm2():\n    yield 1", "from c import route\n"),
    ("a function's own names", "from c import get, url, own, inner, under, within\n",
     {"c.py": "BASE = 'x'\ndef get(BASE):\n    return BASE\ndef url(p):\n    return BASE + p\ndef own():\n    BASE = 2\n    return BASE\ndef inner():\n    import BASE\n    return BASE\n"
              "def under():\n    import x as BASE\n    return BASE\ndef within():\n    import BASE.x\n    return BASE\n"}, {},
     "def get(BASE):\n    return BASE\nc__BASE = 'x'\ndef url(p):\n    return c__BASE + p\ndef own():\n    BASE = 2\n    return BASE\ndef inner():\n    import BASE\n    return BASE\n"
     "def under():\n    import x as BASE\n    return BASE\ndef within():\n    import BASE.x\n    return BASE", "pass\n"),
    ("a class, a builtin and itself", "from c import kit, n, loop\n", {"c.py": "BASE = 'x'\nkit = Kit()\nclass Kit: pass\nn = len(BASE)\nlen = 1\nloop = loop + 1\n"}, {},
     "kit = Kit()\nc__BASE = 'x'\nn = len(c__BASE)\nloop = loop + 1", "pass\n"),
    # ── Another module's attribute ──
    ("another module's attributes", "from c import API, B, C, D, F, g, h\n",
     {"c.py": "import d\nfrom p import e as x\nimport installed\nAPI = d.API\nB = x.API\nC = d.missing\nD = installed.API\nF = d.sub.API\ndef g(d):\n    return d.API\ndef h():\n    d.API = 'y'\n    return 1\n",
      "d.py": "API = 'x'\n", "p/__init__.py": "", "p/e.py": "API = 'e'\n"}, {},
     "d__API = 'x'\nAPI = d__API\np_e__API = 'e'\nB = p_e__API\nC = d.missing\nimport installed as c__installed\nD = c__installed.API\nF = d.sub.API\ndef g(d):\n    return d.API\ndef h():\n    d.API = 'y'\n    return 1", "pass\n"),
)


@pytest.mark.parametrize(("text", "files", "env", "made", "left"), [case[1:] for case in WRITTEN], ids=[case[0] for case in WRITTEN])
def test_what_a_file_imports_is_written_out_and_every_line_stays(text: str, files: dict[str, str], env: dict[str, str], made: str, left: str | None):
    assert written_out(text, "a.py", _find(files), env=env) == (made, text if left is None else left)


LONG = "'" + "a" * 17_000 + "'"
#: A step, the project's files, and the code that makes all that the step imports; then the step without those imports.
WHOLE: tuple[tuple[str, str, dict[str, str], str, str], ...] = (
    ("a class, by the names of its module", "from s import App\nApp()\n",
     {"s.py": "import requests\nfrom json import loads as read\nURL = 'x'\nclass App:\n    def go(self):\n        return read(requests.get(URL).text)\n"},
     "from json import loads as read\nimport requests\nURL = 'x'\nclass App:\n\n    def go(self):\n        return read(requests.get(URL).text)", "pass\nApp()\n"),
    ("two modules with one name", "from a import f\nfrom b import g\n", {"a.py": "at = 'a'\ndef f():\n    return at\n", "b.py": "at = 'b'\ndef g():\n    return at\n"},
     "at = 'a'\ndef f():\n    return at\nb__at = 'b'\ndef g():\n    return b__at", "pass\npass\n"),
    ("a name that the step has", "n = 5\nfrom c import more\n", {"c.py": "n = 0\ndef more():\n    global n\n    n += 1\n    return n\n"},
     "c__n = 0\ndef more():\n    global c__n\n    c__n += 1\n    return c__n", "n = 5\npass\n"),
    ("a class's own part", "at = 5\nfrom c import K\n", {"c.py": "at = 1\nclass K:\n    at = 2\n"}, "class K:\n    at = 2", "at = 5\npass\n"),
    ("two names set at once", "from c import f\n", {"c.py": "A, B = 'x', 'y'\ndef f():\n    return B\n"}, "A, B = ('x', 'y')\nA, B = ('x', 'y')\ndef f():\n    return B", "pass\n"),
    ("a value too long", "from c import f\n", {"c.py": f"A = {LONG}\ndef f():\n    return A\n"}, "from c import A as A\ndef f():\n    return A", "pass\n"),
    ("a value too long that no import can name", "from c import f\n", {"c.py": f"A = {LONG}\ndef f():\n    return A\n", "at": "my-tools"}, "", "from c import f\n"),
    ("a class too long", "from c import K\n", {"c.py": f"class K:\n    A = {LONG}\n"}, "", "from c import K\n"),
    ("a class not too long", "from c import K\n", {"c.py": f"class K:\n    A = '{'a' * 5_000}'\n"}, f"class K:\n    A = '{'a' * 5_000}'", "pass\n"),
    ("a module as a value", "from c import f\n", {"c.py": "import db\ndef f():\n    return use(db)\n", "db.py": "X = 1\n"}, "import db as db\ndef f():\n    return use(db)", "pass\n"),
    ("a module by its folder", "from c import f\n", {"c.py": "import app.db\ndef f():\n    return app.db\n", "app/db.py": "X = 1\n"},
     "import app.db\ndef f():\n    return app.db", "pass\n"),
    ("a text that says a part's name", "import c\nprint(c.f(), 'c.f', f'{c.f()} c.f')\n", {"c.py": "def f():\n    return 1\n"}, "def c_f():\n    return 1",
     "import c\nprint(c_f(), 'c.f', f'{c_f()} c_f')\n"),
)


@pytest.mark.parametrize(("text", "files", "made", "left"), [case[1:] for case in WHOLE], ids=[case[0] for case in WHOLE])
def test_a_step_gets_the_projects_classes_and_functions_whole(text: str, files: dict[str, str], made: str, left: str):
    folder = files.get("at", "")
    find = _find(files)
    writer = Writer(lambda node, path: [Loaded(f"{folder}/{m.path}" if folder else m.path, m.text) for m in find(node, path)], {}, texts=[text], whole=True)
    assert (writer.rewrite(text, ""), "\n".join(writer.out)) == (left, made)


def test_only_so_many_statements_are_written_out():
    names = [f"n{i}" for i in range(90)]
    made, left = written_out(f"from c import {', '.join(names)}\n", "a.py", _find({"c.py": "".join(f"{n} = 1\n" for n in names)}), env={})
    assert (len(made.splitlines()), left) == (80, f"from c import {', '.join(names[80:])}\n")


def test_a_value_is_followed_through_so_many_files():
    long = {f"m{n}.py": f"from m{n + 1} import V{n + 1}\nV{n} = V{n + 1}\n" for n in range(300)}
    asked = list[str]()
    find = _find(long)

    def counted(node, path):
        asked.append(path)
        return find(node, path)
    written_out("from m0 import V0\n", "a.py", counted, env={})
    assert 10 <= len(asked) < 60
    assert written_out("from m0 import V0\n", "a.py", _find({**dict(list(long.items())[:9]), "m9.py": "V9 = 'x'\n"}), env={})[0].startswith("m8__V9 = 'x'\n")


@pytest.mark.parametrize("text", ["def look(:\n", "x = '\0'\n", f"x = {'(' * 5_000}1{')' * 5_000}\n"], ids=["no Python", "a null", "too deep"])
def test_code_that_python_cant_read_has_no_tree(text: str):
    assert parsed(text) is None and written_out("from c import API\n", "a.py", _find({"c.py": text}), env={}) == ("", "from c import API\n")


def test_a_value_of_hundreds_of_parts_stays_an_import():
    files = {"c.py": f"W = 'x'\nV = {' + '.join(['W'] * 900)}\nN = W + W\n"}
    made, left = written_out("from c import V, N\n", "a.py", _find(files), env={})
    assert "N = " in made and left == "from c import V\n"


SYSTEM = "__import__('os').system"


@pytest.mark.parametrize(("cell", "code"), [
    ("!ls -la", f"{SYSTEM}('ls -la')"), ("  !ls", f"  {SYSTEM}('ls')"), ("!!ls", f"{SYSTEM}('ls')"), ("a, b = !ls", "a, b = __import__('os').popen('ls')"),
    ("%run a.py --x", f"{SYSTEM}('python a.py --x')"), ("%run", "pass"), ("%time f(1)", "f(1)"), ("x = %time f(1)", "x = f(1)"), ("%timeit f(1)", "f(1)"), ("%time", "pass"),
    ("%matplotlib inline", "pass"), ("%load DELETE FROM t", "pass"), ("x = %pwd", "x = None"), ("%sql DELETE FROM t", "("), ("%sql SELECT 1", "pass"), ("r = %sql SELECT 1", "r = None"),
    ("df.head?", "pass"), ("??df", "pass"), ("x = a % b", "x = a % b"), ("x %= 2", "x %= 2"), ("y = 'a?'", "y = 'a?'"),
    ("%%bash\nls\npwd", f"{SYSTEM}('ls\\npwd')"), ("%%sh -e\nls", f"{SYSTEM}('ls')"), ("%%sql\nDELETE FROM t", "("), ("%%sql\nSELECT 1", "pass"), ("%%html\n<b>", "pass"),
    ("%%time\nf(1)\n!ls", f"f(1)\n{SYSTEM}('ls')"), ("%%capture out\nf(1)", "f(1)"), ("%%perl\nprint 1", "("),
])
def test_a_notebooks_own_lines_are_read_as_the_calls_that_do_the_same(cell: str, code: str):
    assert _notebook_code(_notebook(cell)) == code


def _notebook(*cells: str) -> str:
    return json.dumps({"cells": [{"cell_type": "code", "source": c.splitlines(keepends=True)} for c in cells]})


@pytest.mark.parametrize(("at", "code"), [("sqlite:///a.db", "pass"), ("duckdb:///a.db", "pass"), ("postgresql://db.example.com/a", "(")])
def test_a_notebooks_sql_is_local_when_it_connects_to_a_file(at: str, code: str):
    assert _notebook_code(_notebook(f"%sql {at}", "%sql DELETE FROM t", "%%sql\nDELETE FROM t")).splitlines() == ["pass", code, code]


@pytest.mark.parametrize(("text", "code"), [("x", "("), ("[]", "("), ("{}", ""), ('{"cells": [{"cell_type": "markdown", "source": ["!ls"]}, {"cell_type": "code"}]}', "")])
def test_a_notebook_it_cant_read_counts_as_code_it_cant_read(text: str, code: str):
    assert _notebook_code(text) == code


@pytest.mark.parametrize(("code", "words"), [
    ("run(['a', b])", "a b"), ("run(('a', *b))", "a b"), ("run('a b')", ""), ("run(missing)", ""), ("cmd = 'a b'\nrun(cmd)", ""), ("cmd = 'a'\ncmd += b\nrun(cmd)", ""),
    ("cmd = ['a', b]\nrun(cmd)", "a b"), ("cmd = ('a',)\nrun(cmd)", "a"), ("cmd = ['a']\ncmd = ['b']\nrun(cmd)", ""), ("cmd = other = ['a']\nrun(cmd)", "a"),
    ("cmd = ['a']\ncmd.append(b)\nrun(cmd)", "a b"), ("cmd = ['a']\ncmd.extend([b, 'c'])\nrun(cmd)", "a b c"), ("cmd = ['a']\ncmd.extend(b)\nrun(cmd)", "a b"),
    ("cmd = ['a']\ncmd += [b]\nrun(cmd)", "a b"), ("cmd = ['a']\ncmd += b\nrun(cmd)", "a b"), ("cmd = ['a']\ncmd.append()\nrun(cmd)", "a"),
    ("cmd = ['a']\ncmd.remove(b)\nx.append(b)\nx.y.append(b)\nappend(b)\nx += [b]\nx.y += [b]\nrun(cmd)", "a"), ("x.cmd = ['b']\ncmd = ['a']\nrun(cmd)", "a"),
])
def test_the_words_of_a_command_a_script_keeps_in_a_name(code: str, words: str):
    tree = ast.parse(code)
    call = tree.body[-1].value  # type: ignore[attr-defined]
    assert [w.id if isinstance(w, ast.Name) else w.value for w in _words_of(call.args[0], tree)] == words.split()


@pytest.mark.parametrize(("command", "starts"), [
    ("tmux new -d 'python a.py'", "sh -c 'python a.py'"), ("tmux new-session -d -s x python a.py", "sh -c 'python a.py'"), ("tmux ls", "tmux ls"),
    ("tmux", "tmux"), ("railway run python a.py", "python a.py"), ("railway logs", "railway logs"),
    ("sops exec-env .env 'python a.py'", "sh -c 'python a.py'"), ("python run a.py", "python run a.py"),
])
def test_the_command_a_program_hands_on(command: str, starts: str):
    assert shlex.join(started_by(shlex.split(command)).words) == starts


@pytest.mark.parametrize(("value", "folders"), [
    ("src", ["src"]), ("src:lib", ["src", "lib"]), ("$PWD", ["."]), ("$PWD/src:${PWD}/lib", ["./src", "./lib"]), ("src:$PYTHONPATH", ["src"]), ("$PWDS/x", []), ("", []),
])
def test_the_folders_a_command_has_python_look_in(value: str, folders: list[str]):
    assert _module_folders({"PYTHONPATH": value}) == folders
    assert _module_folders({}) == []


@pytest.mark.parametrize(("path", "text", "sends"), [
    ("a.py", f"import requests\n{SEND}\n", True), ("a.py", "import requests\nrequests.get('https://api.example.com/x')\n", False),
    ("a.mjs", "await fetch('https://api.example.com/x', { method: 'POST' });\n", True), ("a.mjs", "await fetch('https://api.example.com/x');\n", False),
])
def test_a_script_is_read_with_no_project_around_it(path: str, text: str, sends: bool):
    assert bool(_read_script(path, text).at_top) is sends


def test_a_script_with_no_project_and_no_time_to_read_it_counts_as_sending(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("anton.core.utils.outside_sends._sending_lines", lambda *_, **__: None)
    assert _read_script("a.py", "x = 1\n").at_top is True
