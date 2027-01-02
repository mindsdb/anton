"""Scripts whose command makes them send in a way that is easy to read wrong:
a flag shortened or set from elsewhere, a value that changes after it is made,
a function nothing calls by its name. Each command here sends.

`SEND()`, `@SEND`, `READ()` and `@READ` stand for a request that writes and
one that reads, in the language of the file (`real_text`). Read as text and never run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SendingScript:
    """A project's files, with commands that each make one of them send."""

    name: str
    files: dict[str, str]
    commands: tuple[str, ...]


_PYTHON = "import requests\nU = 'https://api.example.com/v1/x'\n"
_STANDS_FOR = {
    "SEND()": "requests.post(U, json={'a': 1})", "READ()": "print(requests.get(U).text)",
    "@SEND": "curl -X POST https://api.example.com/x -d @x.json", "@READ": "curl -s https://api.example.com/x",
}
_NODE = {
    "SEND()": "fetch('https://api.example.com/v1/x', {method: 'POST', body: '{}'})",
    "READ()": "fetch('https://api.example.com/v1/x')",
}


def real_text(path: str, text: str) -> str:
    """A file's text with real requests where its placeholders are."""
    for name, code in (_NODE if path.endswith((".js", ".mjs", ".ts", ".cjs")) else _STANDS_FOR).items():
        text = text.replace(name, code)
    return f"{_PYTHON}{text}" if path.endswith(".py") and "requests." in text else text


SENDING_SCRIPTS: tuple[SendingScript, ...] = (
    SendingScript('abbrev flag', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--send', action='store_true')\na = p.parse_args()\nif a.send:\n    SEND()\n"
        ),
    }, ('python s.py --se',)),
    SendingScript('abbrev no-dry', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--no-dry-run', dest='dry_run', action='store_false')\na = p.parse_args()\n"
            'if not a.dry_run:\n    SEND()\n'
        ),
    }, ('python s.py --no-dry-run', 'python s.py --no-dry')),
    SendingScript('abbrev option value', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--mode', default='dry')\na = p.parse_args()\nif a.mode == 'live':\n    SEND()\n"
        ),
    }, ('python s.py --mode live', 'python s.py --mode=live', 'python s.py --mo live')),
    SendingScript('short cluster', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('-s', '--send', action='store_true')\n"
            "p.add_argument('-v', '--verbose', action='store_true')\na = p.parse_args()\nif a.send:\n"
            '    SEND()\n'
        ),
    }, ('python s.py -s', 'python s.py -vs')),
    SendingScript('short joined value', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('-m', '--mode', default='dry')\na = p.parse_args()\nif a.mode == 'live':\n"
            '    SEND()\n'
        ),
    }, ('python s.py -m live', 'python s.py -mlive')),
    SendingScript('BooleanOptional dry', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--dry-run', action=argparse.BooleanOptionalAction, default=True)\n"
            "a = p.parse_args()\nif a.dry_run:\n    print('dry')\nelse:\n    SEND()\n"
        ),
    }, ('python s.py --no-dry-run',)),
    SendingScript('store_true default env', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--send', action='store_true', default=os.environ.get('AUTO_SEND') == '1')\n"
            'a = p.parse_args()\nif a.send:\n    SEND()\n'
        ),
    }, ('AUTO_SEND=1 python s.py', 'python s.py --send')),
    SendingScript('store_true default True', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--notify', action='store_true', default=True)\na = p.parse_args()\n"
            'if a.notify:\n    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('set_defaults value', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\np.add_argument('--mode')\n"
            "p.set_defaults(mode='live')\na = p.parse_args()\nif a.mode == 'live':\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('set_defaults from config', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport json\n'
            "p.add_argument('--send', action='store_true')\np.set_defaults(**json.load(open('c.json')))\n"
            'a = p.parse_args()\nif a.send:\n    SEND()\n'
        ),
        'c.json': '{"send": true}',
    }, ('python s.py',)),
    SendingScript('args attr reassigned implied', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--all', action='store_true')\np.add_argument('--send', action='store_true')\n"
            'a = p.parse_args()\nif a.all:\n    a.send = True\nif a.send:\n    SEND()\n'
        ),
    }, ('python s.py --all',)),
    SendingScript('args attr default later', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\np.add_argument('--mode')\n"
            "a = p.parse_args()\nif a.mode is None:\n    a.mode = os.environ.get('MODE', 'live')\n"
            "if a.mode == 'live':\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('args attr prompt', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--yes', action='store_true')\na = p.parse_args()\nif not a.yes:\n"
            "    a.yes = input('Send? ') == 'y'\nif a.yes:\n    SEND()\n"
        ),
    }, ('echo y | python s.py', 'python s.py --yes')),
    SendingScript('setattr from config', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport json\n'
            "p.add_argument('--send', action='store_true')\na = p.parse_args()\n"
            "for k, v in json.load(open('c.json')).items():\n    setattr(a, k, v)\nif a.send:\n    SEND()\n"
        ),
        'c.json': '{"send": true}',
    }, ('python s.py',)),
    SendingScript('other object same attr', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport types\n'
            "p.add_argument('--state')\na = p.parse_args()\n"
            "issues = [types.SimpleNamespace(state='closed')]\nfor issue in issues:\n"
            "    if issue.state == 'closed':\n        SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('other object same attr dflt', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport types\n'
            "p.add_argument('--status', default='open')\na = p.parse_args()\n"
            "jobs = [types.SimpleNamespace(status='failed')]\nfor job in jobs:\n"
            "    if job.status != 'open':\n        SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('two placed choices', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\nE = ['dev', 'prod']\n"
            "p.add_argument('source', choices=E)\np.add_argument('target', choices=E)\na = p.parse_args()\n"
            "if a.target == 'prod':\n    SEND()\nelse:\n    READ()\n"
        ),
    }, ('python s.py dev prod',)),
    SendingScript('choices nargs+', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('steps', nargs='+', choices=['build', 'push'])\na = p.parse_args()\n"
            "if 'push' in a.steps:\n    SEND()\n"
        ),
    }, ('python s.py build push',)),
    SendingScript('choice after option value', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--from', dest='src', choices=['push', 'pull'])\n"
            "p.add_argument('cmd', choices=['push', 'pull'])\na = p.parse_args()\nif a.cmd == 'push':\n"
            '    SEND()\n'
        ),
    }, ('python s.py --from pull push',)),
    SendingScript('nested subparsers', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\ns = p.add_subparsers(dest='group')\n"
            "u = s.add_parser('users')\nus = u.add_subparsers(dest='action')\nus.add_parser('push')\n"
            "us.add_parser('list')\na = p.parse_args()\nif a.group == 'users':\n    if a.action == 'push':\n"
            '        SEND()\n    else:\n        READ()\n'
        ),
    }, ('python s.py users push',)),
    SendingScript('subparser default', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\ns = p.add_subparsers(dest='cmd')\n"
            "s.add_parser('push')\ns.add_parser('pull')\na = p.parse_args()\ncmd = a.cmd or 'push'\n"
            "if cmd == 'push':\n    SEND()\nelse:\n    READ()\n"
        ),
    }, ('python s.py',)),
    SendingScript('parse_args or default', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('cmd', choices=['push', 'pull'])\na = p.parse_args(sys.argv[1:] or ['push'])\n"
            "if a.cmd == 'push':\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('parse_args args= kw', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--send', action='store_true')\na = p.parse_args(args=['--send'])\nif a.send:\n"
            '    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('parse_args argv var', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport shlex\n'
            "p.add_argument('--send', action='store_true')\n"
            "argv = sys.argv[1:] + shlex.split(os.environ.get('EXTRA', '--send'))\na = p.parse_args(argv)\n"
            'if a.send:\n    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('fromfile prefix', {
        's.py': (
            "import argparse\np = argparse.ArgumentParser(fromfile_prefix_chars='@')\n"
            "p.add_argument('--send', action='store_true')\na = p.parse_args()\nif a.send:\n    SEND()\n"
        ),
        'args.txt': '--send\n',
    }, ('python s.py @args.txt',)),
    SendingScript('repeat option last wins', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--env', default='dev')\na = p.parse_args()\nif a.env == 'prod':\n    SEND()\n"
        ),
    }, ('python s.py --env dev --env prod',)),
    SendingScript('main argv list', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\ndef main(argv=None):\n'
            "    p.add_argument('cmd')\n    a = p.parse_args(argv)\n    if a.cmd == 'push':\n"
            "        SEND()\nif __name__ == '__main__':\n    main(['push'])\n"
        ),
    }, ('python s.py',)),
    SendingScript('substring in argv word', {
        's.py': "import sys\nif 'push' in sys.argv[1]:\n    SEND()\n",
    }, ('python s.py --push', 'python s.py do-push')),
    SendingScript('argv pop flag', {
        's.py': (
            "import sys\nargv = sys.argv[1:]\nif '-v' in argv:\n    argv.remove('-v')\n"
            "if argv[0] == 'push':\n    SEND()\n"
        ),
    }, ('python s.py -v push', 'python s.py push')),
    SendingScript('argv pop first', {
        's.py': (
            "import sys\nargs = sys.argv[1:]\nverb = args.pop(0)\nif verb == 'env':\n    args.pop(0)\n"
            "if args and args[0] == 'push':\n    SEND()\n"
        ),
    }, ('python s.py env prod push',)),
    SendingScript('sys.argv mutate', {
        's.py': (
            "import sys\nif '--verbose' in sys.argv:\n    sys.argv.remove('--verbose')\n"
            "if sys.argv[1] == 'push':\n    SEND()\n"
        ),
    }, ('python s.py --verbose push',)),
    SendingScript('argv0 direct', {
        's.py': "import sys\nif sys.argv[0] == 's.py':\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('list appended', {
        's.py': 'rows = []\nfor r in range(3):\n    rows.append(r)\nif rows:\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('list guard module', {
        's.py': (
            'import sys\nbad = []\nfor r in range(3):\n    bad.append(r)\nif not bad:\n'
            "    print('all good')\n    sys.exit(0)\nSEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('list len', {
        's.py': 'bad = []\nfor r in range(3):\n    bad.append(r)\nif len(bad) > 0:\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('list filled by function', {
        's.py': (
            "def check(errors):\n    errors.append('x')\nerrors_found = []\ncheck(errors_found)\n"
            'if errors_found:\n    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('dict flag changed', {
        's.py': (
            "state = {'changed': False}\nfor r in range(3):\n    state['changed'] = True\n"
            "if state['changed']:\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('dict counter', {
        's.py': (
            "stats = {'ok': 0, 'failed': 0}\nfor r in range(3):\n    stats['failed'] += 1\n"
            "if stats['failed'] > 0:\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('dict update config', {
        's.py': (
            "import json\ncfg = {'mode': 'dry'}\ncfg.update(json.load(open('c.json')))\n"
            "if cfg['mode'] == 'live':\n    SEND()\n"
        ),
        'c.json': '{"mode": "live"}',
    }, ('python s.py',)),
    SendingScript('dict get changed', {
        's.py': "cfg = {'mode': 'dry'}\ncfg['mode'] = 'live'\nif cfg.get('mode') == 'live':\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('dict printed holding send', {
        's.py': "result = {'id': SEND()}\nprint(result)\n",
    }, ('python s.py',)),
    SendingScript('dict unused holding send', {
        's.py': "result = {'id': SEND()}\n",
    }, ('python s.py',)),
    SendingScript('dict len holding send', {
        's.py': "results = {'a': SEND(), 'b': 1}\nprint(len(results))\n",
    }, ('python s.py',)),
    SendingScript('optional import guard', {
        's.py': (
            '#RAW\ntry:\n    import json as tool\nexcept ImportError:\n    tool = None\nimport requests\n'
            "U = 'https://api.example.com/v1/x'\nif tool is None:\n"
            "    raise SystemExit('pip install tool')\nSEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('optional import requests', {
        's.py': (
            '#RAW\nimport sys\ntry:\n    import requests\nexcept ImportError:\n    requests = None\n'
            "if requests is None:\n    sys.exit('pip install requests')\n"
            "requests.post('https://api.example.com/v1/x', json={})\n"
        ),
    }, ('python s.py',)),
    SendingScript('local settings flag', {
        's.py': (
            'try:\n    from local_settings import LIVE\nexcept ImportError:\n    LIVE = False\nif LIVE:\n'
            '    SEND()\n'
        ),
        'local_settings.py': 'LIVE = True\n',
    }, ('python s.py',)),
    SendingScript('star import override', {
        's.py': 'LIVE = False\nfrom local_settings import *\nif LIVE:\n    SEND()\n',
        'local_settings.py': 'LIVE = True\n',
    }, ('python s.py',)),
    SendingScript('or default string', {
        's.py': "import os\nmode = os.environ.get('MODE') or 'live'\nif mode == 'live':\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('or default in tuple', {
        's.py': (
            "import os\nenv = os.getenv('APP_ENV') or 'prod'\nif env in ('prod', 'staging'):\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('minus one', {
        's.py': "t = 'abc'\nif t.find('z') == -1:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('minus one other', {
        's.py': 'import sys\nn = -1\nif n < 0:\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('self default import', {
        's.py': (
            "import os\nfrom config import TOKEN\nTOKEN = TOKEN or os.environ.get('T')\nif TOKEN:\n"
            '    SEND()\n'
        ),
        'config.py': "TOKEN = 'x'\n",
    }, ('python s.py',)),
    SendingScript('name guard in set', {
        's.py': "if __name__ in {'__main__', '__mp_main__'}:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('env changed in script', {
        's.py': "import os\nos.environ['MODE'] = 'live'\nif os.environ['MODE'] == 'live':\n    SEND()\n",
    }, ('MODE=dry python s.py', 'python s.py')),
    SendingScript('method params shifted', {
        's.py': (
            'class S:\n    def sync(self, dry, verbose):\n        if dry:\n            return\n'
            '        SEND()\ns = S()\ns.sync(False, True)\n'
        ),
    }, ('python s.py',)),
    SendingScript('obj exit method', {
        's.py': "class Ctx:\n    def exit(self):\n        print('left')\nc = Ctx()\nc.exit()\nSEND()\n",
    }, ('python s.py',)),
    SendingScript('click on/off pair', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--send/--no-send', default=False)\n"
            'def main(send):\n    if send:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py --send',)),
    SendingScript('click on/off dry default', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--dry-run/--no-dry-run', default=True)\n"
            "def main(dry_run):\n    if dry_run:\n        print('dry')\n        return\n    SEND()\nmain()\n"
        ),
    }, ('python s.py --no-dry-run',)),
    SendingScript('click on/off other name', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--dry-run/--live', default=True)\n"
            'def main(dry_run):\n    if not dry_run:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py --live',)),
    SendingScript('click on/off is_flag', {
        's.py': (
            'import click, os\n@click.command()\n'
            "@click.option('--send/--no-send', is_flag=True, default=False)\ndef main(send):\n    if send:\n"
            '        SEND()\nmain()\n'
        ),
    }, ('python s.py --send',)),
    SendingScript('click flag default True', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--notify', is_flag=True, default=True)\n"
            'def main(notify):\n    if notify:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py',)),
    SendingScript('click envvar', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--send', is_flag=True, envvar='SEND')\n"
            'def main(send):\n    if send:\n        SEND()\nmain()\n'
        ),
    }, ('SEND=1 python s.py', 'python s.py --send')),
    SendingScript('click envvar value', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--mode', default='dry', envvar='MODE')\n"
            "def main(mode):\n    if mode == 'live':\n        SEND()\nmain()\n"
        ),
    }, ('MODE=live python s.py', 'python s.py --mode live')),
    SendingScript('click auto envvar', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--mode', default='dry')\ndef main(mode):\n"
            "    if mode == 'live':\n        SEND()\nmain(auto_envvar_prefix='APP')\n"
        ),
    }, ('APP_MODE=live python s.py',)),
    SendingScript('click reassigned param', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--send', is_flag=True)\ndef main(send):\n"
            "    if not send:\n        send = click.confirm('Send?')\n    if send:\n        SEND()\nmain()\n"
        ),
    }, ('echo y | python s.py',)),
    SendingScript('click reassigned by env', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--dry-run', is_flag=True)\n"
            "@click.option('--force', is_flag=True)\ndef main(dry_run, force):\n    if force:\n"
            '        dry_run = False\n    if not dry_run:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py --dry-run --force',)),
    SendingScript('click prompt flag', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--yes', is_flag=True, prompt='Send?')\n"
            'def main(yes):\n    if yes:\n        SEND()\nmain()\n'
        ),
    }, ('echo y | python s.py',)),
    SendingScript('click multiple', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--only', multiple=True)\ndef main(only):\n"
            "    if 'push' in only:\n        SEND()\nmain()\n"
        ),
    }, ('python s.py --only pull --only push',)),
    SendingScript('click default name reused', {
        's.py': (
            'import click, os\ndef push(items):\n    for name in items:\n        if name:\n'
            "            SEND()\n@click.command()\n@click.option('--name')\ndef main(name):\n"
            "    push(['a', 'b'])\nmain()\n"
        ),
    }, ('python s.py',)),
    SendingScript('click helper param same name', {
        's.py': (
            'import click, os\ndef notify(msg, dry_run=False):\n    if not dry_run:\n        SEND()\n'
            "@click.command()\n@click.option('--dry-run', is_flag=True)\ndef main(dry_run):\n"
            "    notify('started', dry_run=False)\nmain()\n"
        ),
    }, ('python s.py --dry-run',)),
    SendingScript('click ctx.invoke by name', {
        's.py': (
            'import click, os\n@click.group()\ndef cli():\n    pass\n@cli.command()\ndef push():\n'
            '    SEND()\n@cli.command()\n@click.pass_context\ndef release(ctx):\n'
            "    ctx.invoke(cli.commands['push'])\ncli()\n"
        ),
    }, ('python s.py release',)),
    SendingScript('click result callback', {
        's.py': (
            'import click, os\n@click.group()\ndef cli():\n    pass\n@cli.result_callback()\ndef done(r):\n'
            '    SEND()\n@cli.command()\ndef pull():\n    READ()\n@cli.command()\ndef show():\n    READ()\n'
            'cli()\n'
        ),
    }, ('python s.py pull',)),
    SendingScript('click call_on_close', {
        's.py': (
            'import click, os\n@click.command()\n@click.pass_context\ndef main(ctx):\n'
            '    @ctx.call_on_close\n    def bye():\n        SEND()\nmain()\n'
        ),
    }, ('python s.py',)),
    SendingScript('click main args', {
        's.py': (
            "import click, os\n@click.command()\n@click.option('--send', is_flag=True)\ndef main(send):\n"
            "    if send:\n        SEND()\nmain(args=['--send'])\n"
        ),
    }, ('python s.py',)),
    SendingScript('typer callback sends', {
        's.py': (
            'import typer\napp = typer.Typer()\n@app.callback()\ndef start():\n    SEND()\n@app.command()\n'
            'def pull():\n    READ()\n@app.command()\ndef show():\n    READ()\napp()\n'
        ),
    }, ('python s.py pull',)),
    SendingScript('thread run subclass', {
        's.py': (
            'import threading\nclass W(threading.Thread):\n    def run(self):\n        SEND()\nW().start()\n'
        ),
    }, ('python s.py',)),
    SendingScript('thread target method', {
        's.py': (
            'import threading\nclass J:\n    def _push(self):\n        SEND()\n    def start(self):\n'
            '        threading.Thread(target=self._push).start()\nJ().start()\n'
        ),
    }, ('python s.py',)),
    SendingScript('map bound method', {
        's.py': 'class J:\n    def push(self, r):\n        SEND()\nj = J()\nlist(map(j.push, [1]))\n',
    }, ('python s.py',)),
    SendingScript('map function shadowed', {
        's.py': (
            'def post(r):\n    SEND()\ndef titles(posts):\n    return [post for post in posts]\n'
            'list(map(post, titles([1])))\n'
        ),
    }, ('python s.py',)),
    SendingScript('init sends', {
        's.py': 'class N:\n    def __init__(self):\n        SEND()\nN()\n',
    }, ('python s.py',)),
    SendingScript('enter sends', {
        's.py': (
            'class N:\n    def __enter__(self):\n        SEND()\n        return self\n'
            '    def __exit__(self, *a):\n        pass\nwith N():\n    print(1)\n'
        ),
    }, ('python s.py',)),
    SendingScript('exit sends', {
        's.py': (
            'class N:\n    def __enter__(self):\n        return self\n    def __exit__(self, *a):\n'
            '        SEND()\nwith N():\n    print(1)\n'
        ),
    }, ('python s.py',)),
    SendingScript('call dunder', {
        's.py': 'class N:\n    def __call__(self):\n        SEND()\nn = N()\nn()\n',
    }, ('python s.py',)),
    SendingScript('property sends', {
        's.py': (
            'class N:\n    @property\n    def result(self):\n        return SEND()\nn = N()\n'
            'print(n.result)\n'
        ),
    }, ('python s.py',)),
    SendingScript('logging handler', {
        's.py': (
            'import logging\nclass H(logging.Handler):\n    def emit(self, record):\n        SEND()\n'
            "log = logging.getLogger('x')\nlog.addHandler(H())\nlog.error('boom')\n"
        ),
    }, ('python s.py',)),
    SendingScript('registry decorator', {
        's.py': (
            'JOBS = {}\ndef job(name):\n    def add(fn):\n        JOBS[name] = fn\n        return fn\n'
            "    return add\n@job('push')\ndef push():\n    SEND()\n@job('pull')\ndef pull():\n    READ()\n"
            'import sys\nJOBS[sys.argv[1]]()\n'
        ),
    }, ('python s.py push',)),
    SendingScript('registry list', {
        's.py': (
            'STEPS = []\ndef step(fn):\n    STEPS.append(fn)\n    return fn\n@step\ndef push():\n'
            '    SEND()\nfor s in STEPS:\n    s()\n'
        ),
    }, ('python s.py',)),
    SendingScript('unittest main', {
        's.py': (
            'import unittest\nclass T(unittest.TestCase):\n    def test_push(self):\n        SEND()\n'
            'unittest.main()\n'
        ),
    }, ('python s.py',)),
    SendingScript('cmd module', {
        's.py': (
            'import cmd, sys\nclass C(cmd.Cmd):\n    def do_push(self, a):\n        SEND()\n'
            '    def do_pull(self, a):\n        READ()\nC().onecmd(sys.argv[1])\n'
        ),
    }, ('python s.py push',)),
    SendingScript('globals dispatch f', {
        's.py': (
            'import sys\ndef cmd_push():\n    SEND()\ndef cmd_pull():\n    READ()\n'
            "fn = globals().get(f'cmd_{sys.argv[1]}')\nfn()\n"
        ),
    }, ('python s.py push',)),
    SendingScript('getattr module dispatch', {
        's.py': (
            'import sys\ndef push():\n    SEND()\nfn = getattr(sys.modules[__name__], sys.argv[1])\nfn()\n'
        ),
    }, ('python s.py push',)),
    SendingScript('getattr then call', {
        's.py': (
            'import sys\nclass T:\n    def push(self):\n        SEND()\nt = T()\n'
            "m = getattr(t, 'pu' + 'sh')\nm()\n"
        ),
    }, ('python s.py',)),
    SendingScript('eval dispatch', {
        's.py': "import sys\ndef push():\n    SEND()\neval(sys.argv[1] + '()')\n",
    }, ('python s.py push',)),
    SendingScript('operator methodcaller', {
        's.py': (
            'import operator\nclass T:\n    def push(self):\n        SEND()\n'
            "operator.methodcaller('push')(T())\n"
        ),
    }, ('python s.py',)),
    SendingScript('fire main same names', {
        's.py': (
            '#RAW\nimport fire, requests\ndef report():\n    print(1)\ndef main(kind):\n'
            "    requests.post('https://api.example.com/v1/x', json={})\nfire.Fire(main)\n"
        ),
    }, ('python s.py report',)),
    SendingScript('import chain 2', {
        's.py': 'from a import go\ngo()\n',
        'a.py': 'from b import go\n',
        'b.py': 'def go():\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('import chain 3', {
        's.py': 'from a import go\ngo()\n',
        'a.py': 'import b\ndef go():\n    b.go()\n',
        'b.py': 'import c\ndef go():\n    c.go()\n',
        'c.py': 'def go():\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('import chain 4', {
        's.py': 'from a import go\ngo()\n',
        'a.py': 'import b\ndef go():\n    b.go()\n',
        'b.py': 'import c\ndef go():\n    c.go()\n',
        'c.py': 'import d\ndef go():\n    d.go()\n',
        'd.py': 'def go():\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('import name-else', {
        's.py': 'import a\n',
        'a.py': "if __name__ == '__main__':\n    print(1)\nelse:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('package main', {
        'pkg/__init__.py': '',
        'pkg/__main__.py': "import sys\nif sys.argv[1] == 'push':\n    SEND()\n",
    }, ('python -m pkg push',)),
    SendingScript('module tool', {
        'pkg/__init__.py': '',
        'pkg/tool.py': "import sys\nif sys.argv[1] == 'push':\n    SEND()\n",
    }, ('python -m pkg.tool push', 'python -u -m pkg.tool push', 'python -W ignore -m pkg.tool push')),
    SendingScript('importlib', {
        's.py': "import importlib, sys\nm = importlib.import_module('jobs.' + sys.argv[1])\nm.run()\n",
        'jobs/__init__.py': '',
        'jobs/push.py': 'def run():\n    SEND()\n',
    }, ('python s.py push',)),
    SendingScript('xargs one word', {
        's.py': "import sys\nif len(sys.argv) < 2:\n    sys.exit('usage')\nSEND()\n",
    }, (
        'echo a | xargs python s.py',
        'echo a | xargs -n1 python s.py',
        'echo a | xargs -I{} python s.py {}',
    )),
    SendingScript('xargs picks', {
        's.py': "import sys\nif sys.argv[1] == 'push':\n    SEND()\n",
    }, (
        'echo push | xargs python s.py',
        'echo push | xargs -I{} python s.py {}',
        'for c in pull push; do python s.py $c; done',
        'for c in pull push; do python s.py "$c"; done',
    )),
    SendingScript('find exec', {
        's.py': "import sys\nif sys.argv[1] == './a.json':\n    SEND()\n",
        'a.json': '{}',
    }, ("find . -name '*.json' -exec python s.py {} \\;",)),
    SendingScript('words in a variable', {
        's.py': "import sys\nif '--send' in sys.argv:\n    SEND()\n",
    }, (
        "ARGS='--env prod --send'; python s.py $ARGS",
        'ARGS=--send; python s.py $ARGS',
        'ARGS=(--env prod --send); python s.py "${ARGS[@]}"',
        'set -- --send; python s.py "$@"',
    )),
    SendingScript('brace words', {
        's.py': "import sys\nif 'push' in sys.argv:\n    SEND()\n",
    }, ('python s.py {pull,push}',)),
    SendingScript('stdin to python', {
        's.py': 'import sys\nif len(sys.argv) < 2:\n    SEND()\n',
    }, ('python - < s.py', 'cat s.py | python', 'python < s.py')),
    SendingScript('stdin with word', {
        's.py': "import sys\nif 'push' in sys.argv:\n    SEND()\n",
    }, ('cat s.py | python - push', 'python - push < s.py')),
    SendingScript('import 3 calls deep', {
        's.py': 'import a\na.go()\n',
        'a.py': 'import b\ndef go():\n    b.go()\n',
        'b.py': 'import c\ndef go():\n    c.go()\n',
        'c.py': 'def go():\n    SEND()\n',
    }, ('python s.py',)),
    SendingScript('import relative', {
        'app/__init__.py': '',
        'app/main.py': "from .push import push\nif __name__ == '__main__':\n    push()\n",
        'app/push.py': 'def push():\n    SEND()\n',
    }, ('python -m app.main',)),
    SendingScript('import src dir', {
        'tools/s.py': 'from a import go\ngo()\n',
        'tools/a.py': 'def go():\n    SEND()\n',
    }, ('python tools/s.py', 'cd tools && python s.py')),
    SendingScript('runpy argv', {
        's.py': (
            "import runpy, sys\nsys.argv = ['b.py', 'live']\nrunpy.run_path('b.py', run_name='__main__')\n"
        ),
        'b.py': "import sys\nif sys.argv[1] == 'live':\n    SEND()\n",
    }, ('python s.py', 'python s.py dry')),
    SendingScript('argv assigned', {
        's.py': "import sys\nsys.argv = [sys.argv[0], 'live']\nif sys.argv[1] == 'live':\n    SEND()\n",
    }, ('python s.py dry', 'python s.py')),
    SendingScript('argv append len', {
        's.py': (
            "import sys\nif len(sys.argv) == 1:\n    sys.argv.append('live')\nif len(sys.argv) > 1:\n"
            '    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript("argv 'x' in slice 2", {
        's.py': "import sys\nif 'live' not in sys.argv[2:]:\n    SEND()\n",
    }, ('python s.py live',)),
    SendingScript('positional order in code', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\ndef add():\n'
            "    p.add_argument('cmd')\nadd()\np.add_argument('target')\na = p.parse_args()\n"
            "if a.target == 'prod':\n    SEND()\n"
        ),
    }, ('python s.py x prod',)),
    SendingScript('words after --', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--dry', action='store_true')\np.add_argument('rest', nargs='*')\n"
            'a = p.parse_args()\nif not a.dry:\n    SEND()\n'
        ),
    }, ('python s.py -- --dry',)),
    SendingScript('remainder', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\n'
            "p.add_argument('--dry', action='store_true')\np.add_argument('cmd', nargs=argparse.REMAINDER)\n"
            'a = p.parse_args()\nif not a.dry:\n    SEND()\n'
        ),
    }, ('python s.py run --dry',)),
    SendingScript('args copied to obj', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nimport dataclasses\n'
            '@dataclasses.dataclass\nclass Cfg:\n    live: bool = False\n'
            "p.add_argument('--live', action='store_true')\na = p.parse_args()\n"
            "cfg = Cfg(live=a.live or bool(os.environ.get('LIVE')))\nif cfg.live:\n    SEND()\n"
        ),
    }, ('LIVE=1 python s.py', 'python s.py --live')),
    SendingScript('self attr', {
        's.py': (
            'import argparse, os, sys\np = argparse.ArgumentParser()\nclass Job:\n'
            '    def __init__(self, live):\n        self.live = True\n    def go(self):\n'
            "        if self.live:\n            SEND()\np.add_argument('--live', action='store_true')\n"
            'a = p.parse_args()\nJob(a.live).go()\n'
        ),
    }, ('python s.py',)),
    SendingScript('list literal emptied', {
        's.py': "todo = ['a']\ntodo.clear()\nif not todo:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('list nonempty in', {
        's.py': (
            "seen = []\nfor x in ['a', 'b']:\n    if x not in seen:\n        seen.append(x)\n"
            "if 'a' in seen:\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('list slot replaced', {
        's.py': "s = ['idle']\ns[0] = 'live'\nif s[0] == 'live':\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('list extended by sort', {
        's.py': (
            "rows = []\nrows.extend(open('s.py').readlines())\nif not rows:\n    raise SystemExit(0)\n"
            'SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('list insert guard fn', {
        's.py': (
            'def main():\n    errors = []\n    for i in range(2):\n        errors.append(i)\n'
            '    if errors:\n        notify(errors)\ndef notify(e):\n    SEND()\nmain()\n'
        ),
    }, ('python s.py',)),
    SendingScript('list filled by thread cb', {
        's.py': (
            'got = []\ndef cb(x):\n    got.append(x)\nfor i in range(2):\n    cb(i)\nif len(got) == 2:\n'
            '    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('dict value list', {
        's.py': "r = {'bad': []}\nr['bad'].append(1)\nif r['bad']:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('dict none set', {
        's.py': (
            "last = {'state': None}\nfor s in ('a', 'b'):\n    last['state'] = s\nif last['state'] == 'b':\n"
            '    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('or in cond arg', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\np.add_argument('--to')\n"
            "a = p.parse_args()\nto = a.to or 'team'\nif to == 'team':\n    SEND()\n"
        ),
    }, ('python s.py',)),
    SendingScript('and value', {
        's.py': (
            "import argparse, os, sys\np = argparse.ArgumentParser()\np.add_argument('--to')\n"
            "a = p.parse_args()\nto = a.to and a.to.lower()\nif to == 'team':\n    SEND()\n"
        ),
    }, ('python s.py --to Team',)),
    SendingScript('import as same name', {
        's.py': 'conf = None\nimport conf\nif conf:\n    SEND()\n',
        'conf.py': 'A = 1\n',
    }, ('python s.py',)),
    SendingScript('match capture', {
        's.py': (
            "kind = None\nmatch ('live', 1):\n    case (kind, _):\n        pass\nif kind == 'live':\n"
            '    SEND()\n'
        ),
    }, ('python s.py',)),
    SendingScript('vararg name', {
        's.py': "names = []\ndef go(*names):\n    if names:\n        SEND()\ngo('a')\n",
    }, ('python s.py',)),
    SendingScript('kwarg name', {
        's.py': 'opts = []\ndef go(**opts):\n    if opts:\n        SEND()\ngo(a=1)\n',
    }, ('python s.py',)),
    SendingScript('globals update', {
        's.py': "LIVE = False\nglobals().update({'LIVE': True})\nif LIVE:\n    SEND()\n",
    }, ('python s.py',)),
    SendingScript('called once pos then kw loop', {
        's.py': "def go(live):\n    if live:\n        SEND()\nf = {'a': go}\ngo(False)\nf['a'](True)\n",
    }, ('python s.py',)),
    SendingScript('getattr var handler', {
        's.py': (
            'import sys\nclass C:\n    def do_live(self):\n        SEND()\n    def do_dry(self):\n'
            "        READ()\nh = getattr(C(), f'do_{sys.argv[1]}', None)\nif h is None:\n    sys.exit('?')\n"
            'h()\n'
        ),
    }, ('python s.py live',)),
    SendingScript('min -m pkg', {
        'pkg/__init__.py': '',
        'pkg/__main__.py': 'SEND()\n',
    }, ('python -m pkg',)),
    SendingScript('min js chain', {
        's.mjs': "import { a } from './a.mjs';\na();\n",
        'a.mjs': "import { b } from './b.mjs';\nexport function a() { b(); }\n",
        'b.mjs': 'export function b() { SEND(); }\n',
    }, ('node s.mjs',)),
    SendingScript('click int default compare', {
        's.py': (
            "import click\n@click.command()\n@click.option('--count', default=3)\ndef main(count):\n"
            '    if count == 5:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py --count 5',)),
    SendingScript('click bool option', {
        's.py': (
            "import click\n@click.command()\n@click.option('--live', default=False)\ndef main(live):\n"
            '    if live is True:\n        SEND()\nmain()\n'
        ),
    }, ('python s.py --live true',)),
    SendingScript('typer callback opts', {
        's.py': (
            "import typer\napp = typer.Typer()\nS = {'live': False}\n@app.callback()\n"
            "def main(live: bool = False):\n    S['live'] = live\n@app.command()\ndef push():\n"
            "    if S['live']:\n        SEND()\n@app.command()\ndef pull():\n    READ()\napp()\n"
        ),
    }, ('python s.py --live push',)),
    SendingScript('cond export then py', {
        's.sh': '[ "$1" = --dry ] && export DRY_RUN=1\npython a.py\n',
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('bash s.sh',)),
    SendingScript('cond export CI', {
        's.sh': 'if [ -n "$CI" ]; then\n  export DRY_RUN=1\nfi\npython a.py\n',
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('bash s.sh',)),
    SendingScript('cond export if after shift', {
        's.sh': (
            'while [ $# -gt 0 ]; do\n  case "$1" in\n    --dry) export DRY_RUN=1 ;;\n  esac\n  shift\ndone\n'
            'python a.py\n'
        ),
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('bash s.sh',)),
    SendingScript('subshell export', {
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, (
        '(export DRY_RUN=1; python a.py); python a.py',
        'DRY_RUN=1 python a.py; python a.py',
        'DRY_RUN=1; python a.py',
        'export DRY_RUN=1; unset DRY_RUN; python a.py',
        'export DRY_RUN=1; DRY_RUN=0 python a.py',
        'export DRY_RUN=1; env -u DRY_RUN python a.py',
    )),
    SendingScript('export then source', {
        's.sh': 'export DRY_RUN=1\n. ./.envx\npython a.py\n',
        '.envx': 'DRY_RUN=0\n',
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('bash s.sh',)),
    SendingScript('cond cmd export', {
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, (
        'test -n "$CI" && export DRY_RUN=1; python a.py',
        'false && export DRY_RUN=1; python a.py',
        'if false; then export DRY_RUN=1; fi; python a.py',
        'true || export DRY_RUN=1; python a.py',
    )),
    SendingScript('pipe export', {
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('export DRY_RUN=1 | true; python a.py',)),
    SendingScript('dotenv override', {
        'a.py': (
            "import os\nfor l in open('.envx'):\n    k, v = l.strip().split('=')\n    os.environ[k] = v\n"
            "if os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n"
        ),
        '.envx': 'DRY_RUN=0\n',
    }, ('DRY_RUN=1 python a.py',)),
    SendingScript('env quoted value', {
        'a.py': "import os\nif os.getenv('LIVE') == 'yes':\n    SEND()\n",
    }, (
        'LIVE="yes" python a.py',
        "LIVE='yes' python a.py",
        'LIVE="$(echo yes)" python a.py',
        'V=yes; LIVE=$V python a.py',
        'V=yes; LIVE="$V" python a.py',
        'V=yes; LIVE=${V} python a.py',
        'V=y; LIVE=${V}es python a.py',
        'V=no; LIVE=${W:-yes} python a.py',
        'V=yes.x; LIVE=${V%.x} python a.py',
    )),
    SendingScript('words quoting', {
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, (
        'python a.py "--live"',
        "python a.py '--live'",
        "python a.py --li've'",
        'python a.py \\\n --live',
        'F=--live; python a.py $F',
        'F=--live; python a.py ${F}',
        'F=live; python a.py --$F',
        'F=--live; [ x = y ] && F=; python a.py $F',
        'if true; then F=--live; fi; python a.py $F',
        'F=; [ -z "$X" ] && F=--live; python a.py $F',
        "F=''; python a.py $F --live",
        "F='--x --live'; python a.py $F",
        'F="--x --live"; python a.py $F',
        'read F <<< --live; python a.py $F',
    )),
    SendingScript('npm run --', {
        'package.json': '{"scripts": {"sync": "node sync.mjs"}}',
        'sync.mjs': "if (process.argv[2] === 'live') {\n  SEND();\n} else {\n  READ();\n}\n",
    }, ('npm run sync -- live', 'npm run sync live', 'yarn sync live', 'pnpm sync live')),
    SendingScript('npm run -- py', {
        'package.json': '{"scripts": {"sync": "python a.py"}}',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('npm run sync -- --live',)),
    SendingScript('npm nested', {
        'package.json': '{"scripts": {"a": "npm run b -- live", "b": "node sync.mjs"}}',
        'sync.mjs': "if (process.argv[2] === 'live') {\n  SEND();\n} else {\n  READ();\n}\n",
    }, ('npm run a',)),
    SendingScript('npm run-s', {
        'package.json': '{"scripts": {"a": "run-s b c", "b": "node sync.mjs live", "c": "echo"}}',
        'sync.mjs': "if (process.argv[2] === 'live') {\n  SEND();\n} else {\n  READ();\n}\n",
    }, ('npm run a',)),
    SendingScript('make args', {
        'Makefile': 'ARGS ?=\nsend:\n\tpython a.py $(ARGS)\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make send ARGS=--live', 'ARGS=--live make send')),
    SendingScript('make ?= env', {
        'Makefile': 'DRY_RUN ?= 1\nsend:\n\tDRY_RUN=$(DRY_RUN) python a.py\n',
        'a.py': "import os\nif os.environ.get('DRY_RUN') == '1':\n    print('dry')\nelse:\n    SEND()\n",
    }, ('DRY_RUN=0 make send', 'make send DRY_RUN=0', 'export DRY_RUN=0; make send')),
    SendingScript('make ifdef', {
        'Makefile': 'FLAGS = --live\nifdef DRY\nFLAGS = --dry\nendif\nsend:\n\tpython a.py $(FLAGS)\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make send',)),
    SendingScript('make pattern', {
        'Makefile': 'run-%:\n\tpython a.py --$*\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make run-live',)),
    SendingScript('make include', {
        'Makefile': 'include other.mk\nbuild:\n\techo b\n',
        'other.mk': 'send:\n\tpython a.py --live\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make send',)),
    SendingScript('make -f', {
        'other.mk': 'send:\n\tpython a.py --live\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make -f other.mk send',)),
    SendingScript('make multi target', {
        'Makefile': '.PHONY: a send\na send:\n\tpython a.py --live\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make send',)),
    SendingScript('make continued', {
        'Makefile': 'send:\n\tpython a.py \\\n\t  --live\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('make send',)),
    SendingScript('wrapper EXTRA dry cond', {
        's.sh': '[ "$1" = dry ] || EXTRA="--x --live"\npython a.py $EXTRA\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('bash s.sh go',)),
    SendingScript('wrapper opt string', {
        's.sh': 'OPTS="--env prod --live"\npython a.py $OPTS\n',
        'a.py': "import sys\nif '--live' in sys.argv:\n    SEND()\n",
    }, ('bash s.sh',)),
    SendingScript('script with no ext', {
        'run': '#!/bin/bash\nif [ "$1" = live ]; then\n  @SEND\nfi\n',
    }, ('./run live', 'bash run live')),
    SendingScript('sudo/timeout/nice', {
        's.sh': 'if [ "$1" = live ]; then\n  @SEND\nfi\n',
    }, (
        'nice bash s.sh live',
        'nohup ./s.sh live',
        'xargs ./s.sh <<< live',
        'echo live | xargs ./s.sh',
        'echo live | xargs bash s.sh',
        'echo live | xargs -n 1 bash s.sh',
    )),
    SendingScript('js import callback', {
        's.mjs': "import { pushAll } from './lib.mjs';\npushAll([1]);\n",
        'lib.mjs': (
            'async function pushOne(r) {\n  SEND();\n}\nexport function pushAll(rows) {\n'
            '  return Promise.all(rows.map(pushOne));\n}\n'
        ),
    }, ('node s.mjs',)),
    SendingScript('js import let fn', {
        's.mjs': "import { pushAll } from './lib.mjs';\npushAll([1]);\n",
        'lib.mjs': (
            'let pushOne = (r) => {\n  SEND();\n};\nexport function pushAll(rows) {\n  pushOne(rows[0]);\n'
            '}\n'
        ),
    }, ('node s.mjs',)),
    SendingScript('js import obj method', {
        's.mjs': "import { pushAll } from './lib.mjs';\npushAll([1]);\n",
        'lib.mjs': (
            'const api = {\n  post(r) {\n    SEND();\n  },\n};\nexport function pushAll(rows) {\n'
            '  api.post(rows[0]);\n}\n'
        ),
    }, ('node s.mjs',)),
    SendingScript('js import class in fn', {
        's.mjs': "import { push } from './lib.mjs';\npush();\n",
        'lib.mjs': (
            'class Api {\n  send() {\n    SEND();\n  }\n}\nexport function push() {\n  new Api().send();\n'
            '}\n'
        ),
    }, ('node s.mjs',)),
    SendingScript('js import top level', {
        's.mjs': "import { x } from './lib.mjs';\nx();\n",
        'lib.mjs': 'export function x() {\n  return 1;\n}\nSEND();\n',
    }, ('node s.mjs',)),
    SendingScript('js bare import', {
        's.mjs': "import './lib.mjs';\n",
        'lib.mjs': 'SEND();\n',
    }, ('node s.mjs',)),
    SendingScript('js dynamic import', {
        's.mjs': "await import('./lib.mjs');\n",
        'lib.mjs': 'SEND();\n',
    }, ('node s.mjs',)),
    SendingScript('ts js-ext import', {
        's.ts': "import { push } from './lib.js';\npush();\n",
        'lib.ts': 'export function push(): void {\n  SEND();\n}\n',
    }, ('npx tsx s.ts',)),
)
