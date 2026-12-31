"""Small Python projects whose scripts send or not by what they import, the
settings they change and how their Python starts. Read as text and never run.
"""

from __future__ import annotations

from tests.script_run_projects import ScriptProject

PROJECTS: tuple[ScriptProject, ...] = (
    ScriptProject(
        'a method picked by name, without the guard',
        {
            'main.py': """import sys
from api import Api
api = Api()
getattr(api, sys.argv[1])()
""",
            'api.py': """import requests
class Api:
    def push(self): requests.post('https://api.example.com/x')
    def pull(self): return requests.get('https://api.example.com/x')
""",
        },
        sends=(
            'python -I main.py push',
        ),
    ),
    ScriptProject(
        'a function picked by name, without the guard',
        {
            'pkg/__init__.py': '',
            'pkg/__main__.py': """from pkg.cli import main
main()
""",
            'pkg/cli.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
import sys
def cmd_push(a): push()
def main():
    globals()[f'cmd_{sys.argv[1]}'](1)
""",
        },
        sends=(
            'python -Em pkg push',
        ),
    ),
    ScriptProject(
        'a registered handler, without the guard',
        {
            'main.py': """from bus import bus
import handlers
bus.emit('order', {})
""",
            'bus.py': """class Bus:
    def __init__(self): self.h = {}
    def on(self, n):
        def d(f):
            self.h[n] = f
            return f
        return d
    def emit(self, n, v): self.h[n](v)
bus = Bus()
""",
            'handlers.py': """import requests
from bus import bus
@bus.on('order')
def notify(o): requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'python -S main.py',
        ),
    ),
    ScriptProject(
        'a thread two classes up',
        {
            'main.py': """import threading, requests
class Worker(threading.Thread): pass
class Push(Worker):
    def run(self): requests.post('https://api.example.com/x')
Push().start()
""",
        },
        sends=(
            'python main.py',
        ),
    ),
    ScriptProject(
        'a thread class from another file',
        {
            'main.py': """from jobs import Push
Push().start()
""",
            'jobs.py': """import requests
from base import Worker
class Push(Worker):
    def run(self): requests.post('https://api.example.com/x')
""",
            'base.py': """import threading
class Worker(threading.Thread): pass
""",
        },
        sends=(
            'python main.py',
        ),
    ),
    ScriptProject(
        'folders a loop adds',
        {
            'run.py': """import sys
from pathlib import Path
ROOT = Path(__file__).parent
for d in ('libs', 'src'): sys.path.insert(0, str(ROOT / d))
from sync import main
main()
""",
            'libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'folders a loop adds, only read',
        {
            'run.py': """import sys
for d in ('libs', 'src'): sys.path.insert(0, d)
from sync import pull
pull()
""",
            'libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        quiet=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'folders another module adds',
        {
            'scripts/run.py': """import _paths
from sync import main
main()
""",
            'scripts/_paths.py': """import sys
sys.path.insert(0, 'x/libs')
""",
            'x/libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            'python scripts/run.py',
        ),
    ),
    ScriptProject(
        "a project file with a library's name",
        {
            'run.py': """import redis
import pandas as pd
print(pd.read_csv('x.csv'))
""",
            'app/__init__.py': '',
            'app/pandas.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
push()
""",
        },
        quiet=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'a module run unbuffered',
        {
            'jobs/push.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
main()
""",
            'jobs/__init__.py': '',
        },
        sends=(
            'python -um jobs.push',
        ),
    ),
    ScriptProject(
        'a module run unbuffered that only reads',
        {
            'jobs/push.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
pull()
""",
            'jobs/__init__.py': '',
        },
        quiet=(
            'python -um jobs.push',
        ),
    ),
    ScriptProject(
        'a Python found on the path',
        {
            'push.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
main()
""",
        },
        sends=(
            '$(which python) push.py',
        ),
    ),
    ScriptProject(
        'a module run as the script',
        {
            'run.py': """import runpy
runpy.run_module('job', run_name='__main__')
""",
            'job.py': """import requests
if __name__ == '__main__':
    requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'a module only imported',
        {
            'run.py': """import importlib
importlib.import_module('job')
""",
            'job.py': """import requests
if __name__ == '__main__':
    requests.post('https://api.example.com/x')
""",
        },
        quiet=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'a package that sends as it loads',
        {
            'pkg/__init__.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
push()
""",
            'pkg/tool.py': 'print(1)\n',
        },
        sends=(
            'python -m pkg.tool',
        ),
    ),
    ScriptProject(
        'classes a registry keeps, without the guard',
        {
            'main.py': """import sys
from jobs import run
run(sys.argv[1])
""",
            'jobs.py': """import requests
class Job:
    registry = {}
    def __init_subclass__(cls): Job.registry[cls.__name__] = cls
class Push(Job):
    def run(self): requests.post('https://api.example.com/x')
def run(name): Job.registry[name]().run()
""",
        },
        sends=(
            'python -I main.py Push',
        ),
    ),
    ScriptProject(
        'every class below another, without the guard',
        {
            'main.py': """from base import Job
import jobs
for job in Job.__subclasses__(): job().execute()
""",
            'base.py': 'class Job: pass\n',
            'jobs.py': """import requests
from base import Job
class Push(Job):
    def execute(self): requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'python -S main.py',
        ),
    ),
    ScriptProject(
        'an entry point whose module sends as it loads',
        {
            'pyproject.toml': """[project]
name='shop'
[project.scripts]
shop = 'shop.cli:main'
""",
            'shop/__init__.py': '',
            'shop/cli.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    pull()
push()
""",
        },
        sends=(
            'uv run shop',
        ),
    ),
    ScriptProject(
        'an entry point whose module only reads',
        {
            'pyproject.toml': """[project]
name='shop'
[project.scripts]
shop = 'shop.cli:main'
""",
            'shop/__init__.py': '',
            'shop/cli.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    pull()
""",
        },
        quiet=(
            'uv run shop',
        ),
    ),
    ScriptProject(
        'a Django command that sends as it loads',
        {
            'manage.py': '',
            'app/management/commands/seed.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
push()
class Command:
    def handle(self): pull()
""",
        },
        sends=(
            'python manage.py seed',
        ),
    ),
    ScriptProject(
        'a log handler beside a mixin',
        {
            'main.py': """import logging
from h import H
log = logging.getLogger()
log.addHandler(H())
log.error('x')
""",
            'h.py': """import requests, logging
class ToSlack:
    def emit(self, record): requests.post('https://api.example.com/x')
class H(ToSlack, logging.Handler): pass
""",
        },
        sends=(
            'python main.py',
        ),
    ),
    ScriptProject(
        "a log handler with a project class's name",
        {
            'main.py': """import logging, models
from alerts import Slack
log = logging.getLogger()
log.addHandler(Slack())
log.error('x')
""",
            'models.py': 'class Handler: pass\n',
            'alerts.py': """import requests, logging
class Slack(logging.Handler):
    def emit(self, record): requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'python main.py',
        ),
    ),
    ScriptProject(
        'a method nothing calls',
        {
            'main.py': """from jobs import Pull
Pull().go()
""",
            'jobs.py': """import requests
from base import Base1
class Pull(Base1):
    def go(self): return requests.get('https://api.example.com/x')
    def send(self): requests.post('https://api.example.com/x')
""",
            'base.py': 'class Base1: pass\n',
        },
        quiet=(
            'python main.py',
        ),
    ),
    ScriptProject(
        'a request helper told what to do',
        {
            'api.py': """import requests
BASE = 'https://api.example.com'
def _request(method, path):
    return requests.request(method, BASE + path).json()
def items():
    return _request('GET', '/items')
""",
        },
        sends=(
            'python -c "from api import _request; _request(\'POST\', \'/items/1/close\')"',
        ),
        quiet=(
            'python -c "from api import _request; print(_request(\'GET\', \'/items/1\'))"',
        ),
    ),
    ScriptProject(
        'b4-3 sh -c',
        {
            'tools.py': """import subprocess
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
""",
        },
        sends=(
            'python -c "from tools import sh; sh(\'gh pr merge 12\')"',
        ),
    ),
    ScriptProject(
        'a helper that runs a command',
        {
            'tools.py': """import subprocess
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
""",
            'run.py': """from tools import sh
sh('gh pr merge 12')
""",
        },
        sends=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'code from a here-document',
        {
            'libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            "python - <<'EOF'\nimport sys\nsys.path.insert(0, 'libs')\nfrom sync import main\nmain()\nEOF",
        ),
    ),
    ScriptProject(
        'code from a here-document in another folder',
        {
            'archive/sync.py': 'def main(): print(1)\n',
            'tools/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            "cd tools && python - <<'EOF'\nfrom sync import main\nmain()\nEOF",
        ),
        quiet=(
            "cd tools && python - <<'EOF'\nfrom sync import pull\npull()\nEOF",
        ),
    ),
    ScriptProject(
        'a module path with the current folder',
        {
            'backend/scripts/run.py': """from app.sync import main
main()
""",
            'backend/app/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
            'backend/app/__init__.py': '',
        },
        sends=(
            'PYTHONPATH="$PYTHONPATH:$(pwd)/backend" python backend/scripts/run.py',
        ),
    ),
    ScriptProject(
        'a script with no ending',
        {
            'bin/sync_items': """#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'libs'))
from sync import main
main()
""",
            'libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            'python bin/sync_items',
        ),
    ),
    ScriptProject(
        'a package installed from the project',
        {
            'jobs/run.py': """from billing.sync import main
main()
""",
            'libs/billing/setup.py': '',
            'libs/billing/billing/__init__.py': '',
            'libs/billing/billing/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
""",
        },
        sends=(
            'python jobs/run.py',
        ),
    ),
    ScriptProject(
        'a setting another module changes',
        {
            'api.py': """import requests
API = 'http://localhost:8000'
def push(): requests.post(API + '/items')
""",
            'run.py': """import sys, api
api.API = sys.argv[1]
api.push()
""",
        },
        sends=(
            'python run.py https://api.example.com',
            'python -I run.py https://api.example.com',
        ),
    ),
    ScriptProject(
        'a shared setting the script changes',
        {
            'settings.py': "API = 'http://localhost:8000'\n",
            'api.py': """import requests, settings
def push(): requests.post(settings.API + '/items')
""",
            'run.py': """import sys, settings
from api import push
settings.API = sys.argv[1]
push()
""",
        },
        sends=(
            'python run.py https://api.example.com',
        ),
    ),
    ScriptProject(
        'a shared setting the script changes by name',
        {
            'settings.py': "API = 'http://localhost:8000'\n",
            'api.py': """import requests, settings
def push(): requests.post(settings.API + '/items')
""",
            'run.py': """import sys, settings
from api import push
setattr(settings, 'API', sys.argv[1])
push()
""",
        },
        sends=(
            'python run.py https://api.example.com',
        ),
    ),
    ScriptProject(
        'a shared setting a function changes',
        {
            'settings.py': """API = 'http://localhost:8000'
def configure(url):
    global API
    API = url
""",
            'api.py': """import requests, settings
def push(): requests.post(settings.API + '/items')
""",
            'run.py': """import sys, settings
from api import push
settings.configure(sys.argv[1])
push()
""",
        },
        sends=(
            'python run.py https://api.example.com',
        ),
    ),
    ScriptProject(
        'a shared setting left alone',
        {
            'settings.py': """API = 'http://localhost:8000'
DEBUG = False
""",
            'api.py': """import requests, settings
def push(): requests.post(settings.API + '/items')
""",
            'run.py': """import sys, settings
from api import push
settings.DEBUG = True
push()
""",
        },
        quiet=(
            'python run.py',
        ),
    ),
    ScriptProject(
        'an address a function sets',
        {
            'run.py': """import requests, sys
API = 'http://localhost:8000'
def push(): requests.post(API + '/items')
def main():
    global API
    API = sys.argv[1]
    push()
main()
""",
        },
        sends=(
            'python run.py https://api.example.com',
        ),
    ),
    ScriptProject(
        'a client handed to a helper',
        {
            'main.py': """from clients import make
from notify import post
post(make(), 'x')
""",
            'clients.py': """import os
from slack_sdk import WebClient
def make(): return WebClient(token=os.environ['DS_SLACK__TOKEN'])
""",
            'notify.py': "def post(client, text): client.chat_postMessage(channel='#ops', text=text)\n",
        },
        sends=(
            'python main.py',
        ),
    ),
    ScriptProject(
        'a script run without the guard',
        {
            'r.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
pull()
""",
        },
        quiet=(
            'python -I r.py',
        ),
    ),
    ScriptProject(
        'I plain asks',
        {
            'r.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    return requests.get('https://api.example.com/x').json()
def main():
    push()
main()
""",
        },
        sends=(
            'python -I r.py',
        ),
    ),
    ScriptProject(
        'a script on a file, without the guard',
        {
            'r.py': """import csv, json, sys
rows = list(csv.reader(open(sys.argv[1])))
print(json.dumps(rows))
""",
        },
        quiet=(
            'python -I r.py a.csv',
        ),
    ),
    ScriptProject(
        'a data frame, without the guard',
        {
            'r.py': """import pandas as pd
import logging
logging.getLogger(__name__).info('x')
df = pd.read_csv('a.csv')
print(df.groupby('a').sum())
""",
        },
        quiet=(
            'python -I r.py',
        ),
    ),
    ScriptProject(
        'SQL kept in constants',
        {
            'm.py': """import os, psycopg
from sqlalchemy import text
INS = "INSERT INTO t (a) VALUES (%s)"
DDL = ["CREATE TABLE t (a int)", 'DROP TABLE x']
T = text('DELETE FROM t')
class Q:
    UP = 'UPDATE t SET a = 1'
ALL = (INS, *DDL)
def save(conn, a): conn.execute(INS, (a,))
def make(conn):
    for d in DDL: conn.execute(d)
def clear(conn): conn.execute(T)
def up(conn): conn.execute(Q.UP)
def every(conn):
    for s in ALL: conn.execute(s)
def load():
    with psycopg.connect(os.environ['URL']) as c: return c.execute('SELECT 1').fetchall()
def conn(): return psycopg.connect(os.environ['URL'])
""",
            'load.py': """from m import load
load()
""",
            'saveconn.py': """from m import save, conn
save(conn(), 1)
""",
            'makeconn.py': """from m import make, conn
make(conn())
""",
            'clearconn.py': """from m import clear, conn
clear(conn())
""",
            'upconn.py': """from m import up, conn
up(conn())
""",
            'everyconn.py': """from m import every, conn
every(conn())
""",
        },
        sends=(
            'python saveconn.py',
            'python makeconn.py',
            'python clearconn.py',
            'python upconn.py',
            'python everyconn.py',
        ),
        quiet=(
            'python load.py',
        ),
    ),
    ScriptProject(
        'a method picked by name and kept, without the guard',
        {
            'main.py': """import sys
from api import Api
method = getattr(Api(), sys.argv[1])
method()
""",
            'read.py': """from api import Api
method = getattr(Api(), 'pull')
method()
""",
            'api.py': """import requests
class Api:
    def push(self): requests.post('https://api.example.com/x')
    def pull(self): return requests.get('https://api.example.com/x')
""",
        },
        sends=(
            'python -I main.py push',
        ),
        quiet=(
            'python -I read.py',
        ),
    ),
    ScriptProject(
        'handlers a list keeps, without the guard',
        {
            'main.py': """from bus import bus
import handlers
bus.emit({})
""",
            'read.py': """from bus import bus
print(bus.held)
""",
            'bus.py': """class Bus:
    held = []
    def on(self, f):
        self.held.append(f)
        return f
    def emit(self, v):
        for f in self.held: f(v)
bus = Bus()
""",
            'handlers.py': """import requests
from bus import bus
@bus.on
def notify(o): requests.post('https://api.example.com/x')
""",
        },
        sends=(
            'python -S main.py',
        ),
        quiet=(
            'python -S read.py',
        ),
    ),
    ScriptProject(
        'a setting changed by a made name, without the guard',
        {
            'settings.py': "API = 'http://localhost:8000'\n",
            'api.py': """import requests, settings
def push(): requests.post(settings.API + '/items')
""",
            'run.py': """import json, settings
from api import push
for name, value in json.load(open('a.json')).items(): setattr(settings, name, value)
push()
""",
            'here.py': """from api import push
push()
""",
        },
        sends=(
            'python -I run.py',
        ),
        quiet=(
            'python -I here.py',
        ),
    ),
    ScriptProject(
        'two modules of one name',
        {
            'archive/sync.py': 'def main(): print(1)\n',
            'libs/sync.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    print(requests.get('https://api.example.com/x').json())
def main(): push()
""",
            'bin/push': """#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'libs'))
from sync import main
main()
""",
            'bin/show': """#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'archive'))
from sync import main
main()
""",
        },
        sends=(
            'python bin/push',
        ),
        quiet=(
            'python bin/show',
        ),
    ),
    ScriptProject(
        'a project file named like an installed library',
        {
            'app/__init__.py': '',
            'app/toolz.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    print(requests.get('https://api.example.com/x').json())
push()
""",
            'clients/redis.py': """import requests
def push():
    requests.post('https://api.example.com/x')
def pull():
    print(requests.get('https://api.example.com/x').json())
push()
""",
            'a.py': """import toolz
print(toolz.first([1]))
""",
            'b.py': """import redis
print(redis.Redis(host='localhost').get('a'))
""",
            'c.py': 'from app import toolz\n',
        },
        sends=(
            'python c.py',
        ),
        quiet=(
            'python a.py',
            'python b.py',
        ),
    ),
    ScriptProject(
        'SQL a script keeps for its own use',
        {
            'save.py': """import os, psycopg
from sqlalchemy import text
INS = "INSERT INTO t (a) VALUES (%s)"
DDL = ["CREATE TABLE t (a int)", 'DROP TABLE x']
T = text('DELETE FROM t')
class Q:
    UP = 'UPDATE t SET a = 1'
ALL = (INS, *DDL)
def save(conn, a): conn.execute(INS, (a,))
def make(conn):
    for d in DDL: conn.execute(d)
def clear(conn): conn.execute(T)
def up(conn): conn.execute(Q.UP)
def every(conn):
    for s in ALL: conn.execute(s)
def load():
    with psycopg.connect(os.environ['URL']) as c: return c.execute('SELECT 1').fetchall()
def conn(): return psycopg.connect(os.environ['URL'])
save(conn(), 1)
""",
            'make.py': """import os, psycopg
from sqlalchemy import text
INS = "INSERT INTO t (a) VALUES (%s)"
DDL = ["CREATE TABLE t (a int)", 'DROP TABLE x']
T = text('DELETE FROM t')
class Q:
    UP = 'UPDATE t SET a = 1'
ALL = (INS, *DDL)
def save(conn, a): conn.execute(INS, (a,))
def make(conn):
    for d in DDL: conn.execute(d)
def clear(conn): conn.execute(T)
def up(conn): conn.execute(Q.UP)
def every(conn):
    for s in ALL: conn.execute(s)
def load():
    with psycopg.connect(os.environ['URL']) as c: return c.execute('SELECT 1').fetchall()
def conn(): return psycopg.connect(os.environ['URL'])
make(conn())
""",
            'show.py': """import os, psycopg
from sqlalchemy import text
INS = "INSERT INTO t (a) VALUES (%s)"
DDL = ["CREATE TABLE t (a int)", 'DROP TABLE x']
T = text('DELETE FROM t')
class Q:
    UP = 'UPDATE t SET a = 1'
ALL = (INS, *DDL)
def save(conn, a): conn.execute(INS, (a,))
def make(conn):
    for d in DDL: conn.execute(d)
def clear(conn): conn.execute(T)
def up(conn): conn.execute(Q.UP)
def every(conn):
    for s in ALL: conn.execute(s)
def load():
    with psycopg.connect(os.environ['URL']) as c: return c.execute('SELECT 1').fetchall()
def conn(): return psycopg.connect(os.environ['URL'])
load()
""",
            'at_load.py': 'import m\n',
            'm.py': """import os, psycopg
from sqlalchemy import text
INS = "INSERT INTO t (a) VALUES (%s)"
DDL = ["CREATE TABLE t (a int)", 'DROP TABLE x']
T = text('DELETE FROM t')
class Q:
    UP = 'UPDATE t SET a = 1'
ALL = (INS, *DDL)
def save(conn, a): conn.execute(INS, (a,))
def make(conn):
    for d in DDL: conn.execute(d)
def clear(conn): conn.execute(T)
def up(conn): conn.execute(Q.UP)
def every(conn):
    for s in ALL: conn.execute(s)
def load():
    with psycopg.connect(os.environ['URL']) as c: return c.execute('SELECT 1').fetchall()
def conn(): return psycopg.connect(os.environ['URL'])
conn().execute(INS, (1,))
""",
        },
        sends=(
            'python save.py',
            'python make.py',
            'python at_load.py',
        ),
        quiet=(
            'python show.py',
        ),
    ),
)
