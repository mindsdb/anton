"""What a project's file gets from its other files, as the check writes it out
(`linked_names.py`): clients, database handles, addresses and folders. Each
send comes with a near twin that stays on this computer or only reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.linked_names import written_out
from anton.core.utils.project_reach import Loaded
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
