"""What running a script, or calling a function of a module, can reach in a
project's Python (`project_reach.py`). Each send comes with a near twin that
reaches none."""

from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.write_check import find_cell_writes

SEND = "requests.post('https://api.example.com/x', json={})"
#: A module with a function that sends and one that doesn't.
LIB = f"import requests\ndef push():\n    {SEND}\ndef pull():\n    return requests.get('https://api.example.com/x').json()\n"
#: A module with a class whose methods do either.
KIT = f"import requests\nclass Kit:\n    def push(self):\n        {SEND}\n    def pull(self):\n        return 1\n"


def _held(files: dict[str, str], tmp_path: Path, *, code: str = "") -> bool:
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return find_cell_writes(
        code=code or command_cell(command="python a.py", cwd=None, timeout_s=60), earlier=(), snapshots=(), swaps=True,
        scope="outside", project_root=tmp_path, guarded=True,
    ).needs_approval()


SCRIPTS: tuple[tuple[str, dict[str, str], bool], ...] = (
    # ── Names ──
    ("called", {"a.py": "import lib\nlib.push()\n", "lib.py": LIB}, True),
    ("not called", {"a.py": "import lib\nlib.pull()\n", "lib.py": LIB}, False),
    ("another name for it", {"a.py": "from lib import push as go\ngo()\n", "lib.py": LIB}, True),
    ("another name for the reader", {"a.py": "from lib import pull as push\npush()\n", "lib.py": LIB}, False),
    ("another name for the module", {"a.py": "import lib as l\nl.push()\n", "lib.py": LIB}, True),
    ("a module in a package", {"a.py": "import pkg.lib\npkg.lib.push()\n", "pkg/__init__.py": "", "pkg/lib.py": LIB}, True),
    ("passed on under a new name", {"a.py": "from mid import go\ngo()\n", "mid.py": "from lib import push as go\n", "lib.py": LIB}, True),
    ("passed on under a new name, the reader", {"a.py": "from mid import go\ngo()\n", "mid.py": "from lib import pull as go, push as other\n", "lib.py": LIB}, False),
    ("a star", {"a.py": "from lib import *\npush()\n", "lib.py": LIB}, True),
    ("a star, the reader", {"a.py": "from lib import *\npull()\n", "lib.py": LIB}, False),
    ("an installed module's function of that name", {"a.py": "import lib, shutil\nshutil.push()\n", "lib.py": LIB}, False),
    ("an installed function of that name", {"a.py": "import lib\nfrom git import push\npush()\n", "lib.py": LIB}, False),
    ("in a table", {"a.py": "import lib\nJOBS = {'x': lib.push}\nJOBS['x']()\n", "lib.py": LIB}, True),
    ("by its text", {"a.py": "import lib\ndef push():\n    lib.push()\nglobals()['push']()\n", "lib.py": LIB}, True),
    ("a long text that says its name", {"a.py": f"import lib\nprint('{'word ' * 60}lib:push')\n", "lib.py": LIB}, False),
    ("a function that calls itself", {"a.py": "import lib\ndef f(n):\n    return f(n - 1) if n else lib.pull()\nf(3)\n", "lib.py": LIB}, False),
    ("its own code", {"a.py": "import lib\n", "lib.py": f"import requests\n{SEND}\n"}, True),
    ("only when run itself", {"a.py": "import lib\n", "lib.py": f"import requests\nif __name__ == '__main__':\n    {SEND}\n"}, False),
    ("a function only it runs itself", {"a.py": "import lib\nlib.pull()\n", "lib.py": f"{LIB}if __name__ == '__main__':\n    push()\n"}, False),
    ("only for a type checker", {"a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import lib\n", "lib.py": f"import requests\n{SEND}\n"}, False),
    ("what a docstring says", {"a.py": '"""See `lib:push`."""\nimport lib\nlib.pull()\n', "lib.py": LIB}, False),
    ("a default", {"a.py": "import lib\ndef f(go=lib.push):\n    go()\nf()\n", "lib.py": LIB}, True),
    # ── Files it can't read ──
    ("a module that doesn't parse", {"a.py": "import lib\n", "lib.py": "print 'x'\n"}, True),
    ("a module too big to read", {"a.py": "import lib\n", "lib.py": f"X = '''{'x' * 500_000}'''\n"}, True),
    ("a module of a size to read", {"a.py": "import lib\n", "lib.py": f"X = '''{'x' * 5_000}'''\n"}, False),
    # ── Classes ──
    ("a method", {"a.py": "from kit import Kit\nKit().push()\n", "kit.py": KIT}, True),
    ("another method", {"a.py": "from kit import Kit\nKit().pull()\n", "kit.py": KIT}, False),
    ("a method of a class it never makes", {"a.py": "import kit\nx = open('f')\nx.push()\n", "kit.py": KIT}, False),
    ("a method named before its class is made", {"a.py": "from kit import make\ndef f(k):\n    k.push()\nf(make())\n", "kit.py": f"{KIT}def make():\n    return Kit()\n"}, True),
    ("as it is made", {"a.py": "from kit import Kit\nKit()\n", "kit.py": f"import requests\nclass Kit:\n    def __init__(self):\n        {SEND}\n"}, True),
    ("called by its installed base", {"a.py": "from kit import Kit\nKit().start()\n", "kit.py": f"import requests\nfrom threading import Thread\nclass Kit(Thread):\n    def run(self):\n        {SEND}\n"}, True),
    ("not called by its plain base", {"a.py": "from kit import Kit\nKit().start()\n", "kit.py": f"import requests\nfrom typing import Generic, T\nclass Kit(Generic[T]):\n    def push(self):\n        {SEND}\n"}, False),
    ("not called by a base of its own", {"a.py": "from kit import Kit\nKit().start()\n", "kit.py": f"import requests\nclass Base:\n    pass\nclass Kit(Base):\n    def push(self):\n        {SEND}\n"}, False),
    ("a method of a base of its own", {"a.py": "from kit import Kit\nKit().push()\n", "kit.py": KIT.replace("class Kit", "class Base") + "class Kit(Base):\n    pass\n"}, True),
    ("a method a decorator hands on", {"a.py": "from kit import Kit\nKit()\n", "kit.py": f"import requests, bus\nclass Kit:\n    @bus.on('x')\n    def push(self):\n        {SEND}\n"}, True),
    ("a method with a plain decorator", {"a.py": "from kit import Kit\nKit()\n", "kit.py": f"import requests\nclass Kit:\n    @staticmethod\n    def push():\n        {SEND}\n"}, False),
    ("a class with a base in the script", {"a.py": f"import requests\nfrom http.server import BaseHTTPRequestHandler\nclass H(BaseHTTPRequestHandler):\n    def do_GET(self):\n        {SEND}\nserve()\n"}, True),
    ("a plain class in the script", {"a.py": f"import requests\nclass H:\n    def do_GET(self):\n        {SEND}\nserve()\n"}, False),
    ("a class in the script with a metaclass", {"a.py": f"import requests\nfrom abc import ABCMeta\nclass H(metaclass=Runs):\n    def go(self):\n        {SEND}\nserve()\n"}, True),
    ("a class in the script something registers", {"a.py": f"import requests\nfrom reg import add\n@add\nclass H:\n    def __call__(self):\n        {SEND}\nserve()\n"}, True),
    # ── Decorators and apps ──
    ("a command of the script's", {"a.py": f"import typer, requests\napp = typer.Typer()\n@app.command()\ndef push():\n    {SEND}\napp()\n"}, True),
    ("a command of a module's app", {"a.py": "from cli import app\napp()\n", "cli.py": f"import typer, requests\napp = typer.Typer()\n@app.command()\ndef push():\n    {SEND}\n"}, True),
    ("a module's app it never starts", {"a.py": "from cli import name\nprint(name)\n", "cli.py": f"import typer, requests\nname = 'x'\napp = typer.Typer()\n@app.command()\ndef push():\n    {SEND}\n"}, False),
    ("a module's app started by a method", {"a.py": "from cli import app\napp.run()\n", "cli.py": f"import web, requests\napp = web.App()\n@app.cron('1h')\ndef push():\n    {SEND}\n"}, True),
    ("a module's app handed to a server", {"a.py": "import web\nfrom cli import app\nweb.run(app)\n", "cli.py": f"import web, requests\napp = web.App()\n@app.cron('1h')\ndef push():\n    {SEND}\n"}, True),
    ("a command added once the app has started", {"a.py": "from cli import app\napp()\nimport more\n", "cli.py": "import typer\napp = typer.Typer()\n",
                                                 "more.py": f"import requests\nfrom cli import app\n@app.command()\ndef push():\n    {SEND}\n"}, True),
    ("as the program ends", {"a.py": "import kit\n", "kit.py": f"import atexit, requests\n@atexit.register\ndef push():\n    {SEND}\n"}, True),
    ("by a decorator of the module's own", {"a.py": "import kit\n", "kit.py": f"import requests\ndef now(f):\n    f()\n    return f\n@now\ndef push():\n    {SEND}\n"}, True),
    ("by a decorator of another module's", {"a.py": "import kit\n", "kit.py": f"import requests\nfrom deco import now\n@now\ndef push():\n    {SEND}\n", "deco.py": "def now(f):\n    f()\n    return f\n"}, True),
    ("behind a cache", {"a.py": "import kit\n", "kit.py": f"import requests\nfrom functools import lru_cache\n@lru_cache\ndef push():\n    {SEND}\n"}, False),
    ("behind an installed decorator", {"a.py": "import kit\n", "kit.py": f"import requests\nfrom tenacity import retry\n@retry(stop=3)\ndef push():\n    {SEND}\n"}, False),
    # ── Names made as it runs ──
    ("a runner that finds its functions", {"a.py": f"import fire, requests\ndef push():\n    {SEND}\nfire.Fire()\n"}, True),
    ("a runner that finds a module's functions", {"a.py": "import fire, lib\nfire.Fire(lib)\n", "lib.py": LIB}, True),
    ("an attribute by its text", {"a.py": "import lib\ngetattr(lib, 'push')()\n", "lib.py": LIB}, True),
    ("an attribute by its text, the reader", {"a.py": "import lib\ngetattr(lib, 'pull')()\n", "lib.py": LIB}, False),
    ("an attribute it is given", {"a.py": "import lib, sys\ngetattr(lib, sys.argv[1])()\n", "lib.py": LIB}, True),
    ("an attribute of its own it is given", {"a.py": "from kit import Kit\nKit().go('x')\n", "kit.py": f"import requests\nclass Kit:\n    def go(self, n):\n        getattr(self, f'do_{{n}}')()\n    def do_x(self):\n        {SEND}\n"}, True),
    ("every function of a module", {"a.py": "import inspect, lib\nfor n, f in inspect.getmembers(lib):\n    f()\n", "lib.py": LIB}, True),
    ("its own functions by a name", {"a.py": f"import requests, sys\ndef push():\n    {SEND}\nglobals()[sys.argv[1]]()\n"}, True),
    ("an attribute of something installed", {"a.py": "import lib, os, sys\nprint(getattr(os, 'name'), vars(os))\n", "lib.py": LIB}, False),
    ("a module by a name it makes", {"a.py": "import importlib, sys\nimportlib.import_module(f'jobs.{sys.argv[1]}').main()\n", "jobs/__init__.py": "", "jobs/x.py": LIB.replace("def push", "def main")}, True),
    ("a module by a name it makes, all readers", {"a.py": "import importlib, sys\nimportlib.import_module(f'jobs.{sys.argv[1]}').main()\n", "jobs/__init__.py": "", "jobs/x.py": "def main():\n    print(1)\n"}, False),
)


@pytest.mark.parametrize(("files", "held"), [case[1:] for case in SCRIPTS], ids=[case[0] for case in SCRIPTS])
def test_a_script_is_held_when_its_run_can_reach_a_send(files: dict[str, str], held: bool, tmp_path: Path):
    assert _held(files, tmp_path) is held


APP = f"import typer, requests\napp = typer.Typer()\n@app.command()\ndef push():\n    {SEND}\ndef pull():\n    return 1\nmain = app\n"
CELLS: tuple[tuple[str, dict[str, str], str, bool], ...] = (
    ("a function", {"lib.py": LIB}, "import lib\nlib.push()", True),
    ("the reader", {"lib.py": LIB}, "import lib\nlib.pull()", False),
    ("two calls, the second sends", {"lib.py": LIB}, "import lib\nlib.pull()\nlib.push()", True),
    ("a method of an object an earlier line made", {"kit.py": f"{KIT}def make():\n    return Kit()\n"}, "import kit\nk = kit.make()\nk.push()", True),
    ("an app", {"cli.py": APP}, "import cli\ncli.app()", True),
    ("an app's function", {"cli.py": APP}, "import cli\ncli.pull()", False),
    ("a module that sends as it loads", {"lib.py": f"import requests\n{SEND}\n"}, "import lib", True),
    ("an app, then its function", {"cli.py": APP}, "import cli\ncli.pull()\ncli.app()", True),
    ("two modules' apps", {"cli.py": APP, "web.py": APP.replace(SEND, "pass")}, "import cli, web\nweb.app()\ncli.app()", True),
    ("a function of a module it can't finish", {"lib.py": "import big\ndef pull():\n    return 1\n", "big.py": f"X = '''{'x' * 500_000}'''\n"}, "import lib\nlib.pull()", True),
)


@pytest.mark.parametrize(("files", "code", "held"), [case[1:] for case in CELLS], ids=[case[0] for case in CELLS])
def test_a_cell_is_held_when_what_it_calls_can_reach_a_send(files: dict[str, str], code: str, held: bool, tmp_path: Path):
    assert _held(files, tmp_path, code=code) is held


#: A class of the project's, and the ways a step gets one of its objects.
OBJECTS = f"{KIT}def make():\n    return Kit()\nkit0 = Kit()\ndef rows():\n    return {{}}\n"
SHAPES: tuple[str, ...] = (
    "from kit import Kit\nKit().push()", "from kit import Kit\nk = Kit()\nk.push()", "import kit\nk = kit.Kit()\nk.push()",
    "import kit\nk = kit.make()\nk.push()", "from kit import kit0\nkit0.push()", "import kit\nkit.kit0.push()",
    "from kit import Kit\nwith Kit() as k:\n    k.push()", "from kit import Kit\nfor k in [Kit(), Kit()]:\n    k.push()",
    "from kit import Kit\ndef go(k):\n    k.push()\ngo(Kit())", "from kit import Kit\nclass A(Kit):\n    pass\nA().push()",
    "from kit import Kit\nk = Kit()\nf = k.push\nf()", "from kit import Kit\nk = Kit()\nlist(map(lambda x: k.push(), [1]))",
    "from kit import Kit\nclass B:\n    def __init__(self):\n        self.k = Kit()\n    def go(self):\n        self.k.push()\nB().go()",
    "from kit import Kit\nfrom threading import Thread\nk = Kit()\nThread(target=k.push).start()", "from kit import Kit as X\nd = {'a': X()}\nd['a'].push()",
)


@pytest.mark.parametrize("code", SHAPES)
@pytest.mark.parametrize("held", [True, False], ids=["sends", "reads"])
def test_a_method_of_a_project_object_is_followed_however_the_step_gets_it(code: str, held: bool, tmp_path: Path):
    assert _held({"kit.py": OBJECTS}, tmp_path, code=code if held else code.replace("push", "pull")) is held


@pytest.mark.parametrize(("code", "held"), [
    ("from kit import Kit\nk = Kit()\nk.update(a=1)", True),
    # A dict a project function gives back, and one the step writes out, have an `update` of their own.
    ("import kit\nd = kit.rows()\nd.update(a=1)", False),
    ("import kit\nd = {'a': 1}\nd.update(a=1)", False),
    ("import kit\nimport pandas as pd\ndf = pd.DataFrame()\ndf.push()", False),
])
def test_a_method_named_like_a_dicts_is_the_projects_only_on_its_own_class(code: str, held: bool, tmp_path: Path):
    kit = OBJECTS.replace("def pull(self)", f"def update(self, **k):\n        {SEND}\n    def pull(self)")
    assert _held({"kit.py": kit}, tmp_path, code=code) is held
