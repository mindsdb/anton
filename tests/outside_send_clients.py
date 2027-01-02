"""What people do every day with the clients of popular services, read as text
and never run: for each, how it signs in, calls that only read, and calls that
change something. A client whose reads raise a card is one people learn to
click through.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Client:
    """A service's client: the lines that sign in, then lines that go after them one at a time."""

    name: str
    setup: str
    reads: tuple[str, ...]
    writes: tuple[str, ...] = ()


PYTHON_CLIENTS: tuple[Client, ...] = (
    Client(
        'algolia',
        """from algoliasearch.search_client import SearchClient
c=SearchClient.create('app',os.environ['DS_X__KEY'])
i=c.init_index('p')""",
        reads=(
            "print(i.search('a'))",
            'print(list(i.browse_objects()))',
        ),
        writes=(
            'i.save_objects([{}])',
            "i.delete_object('1')",
            'i.set_settings({})',
        ),
    ),
    Client(
        'algolia4',
        """from algoliasearch.search.client import SearchClientSync
c=SearchClientSync('app',os.environ['DS_X__KEY'])""",
        reads=(
            "print(c.search_single_index('p'))",
        ),
        writes=(
            "c.save_object('p',{})",
            "c.partial_update_object('p','1',{})",
        ),
    ),
    Client(
        'airtable',
        """from pyairtable import Api
t=Api(os.environ['DS_X__KEY']).table('b','t')""",
        reads=(
            'print(t.all())',
            'print(t.first())',
        ),
        writes=(
            't.create({})',
            't.batch_update([])',
            "t.delete('r')",
        ),
    ),
    Client(
        'stripe',
        """import stripe
c=stripe.StripeClient(os.environ['DS_X__KEY'])""",
        reads=(
            'print(c.customers.list())',
            "print(c.v1.invoices.retrieve('i'))",
        ),
        writes=(
            'c.customers.create({})',
            "c.v1.invoices.finalize_invoice('i')",
            'c.v1.refunds.create({})',
        ),
    ),
    Client(
        'stripe global',
        """import stripe
stripe.api_key=os.environ['DS_X__KEY']""",
        reads=(
            'print(stripe.Customer.list(limit=3))',
            'for i in stripe.Invoice.list().auto_paging_iter(): print(i)',
        ),
        writes=(
            "stripe.Refund.create(charge='c')",
            "stripe.Subscription.modify('s',cancel_at_period_end=True)",
        ),
    ),
    Client(
        'salesforce',
        """from simple_salesforce import Salesforce
sf=Salesforce(username='a',password=os.environ['DS_X__KEY'],security_token='t')""",
        reads=(
            "print(sf.query('SELECT Id FROM Account'))",
            "print(sf.query_all('SELECT Id FROM Account')['records'])",
            'print(sf.Account.describe())',
            "print(sf.Account.get('1'))",
        ),
        writes=(
            'sf.Account.create({})',
            "sf.Account.update('1',{})",
            'sf.bulk.Account.insert([])',
        ),
    ),
    Client(
        'jira',
        """from jira import JIRA
j=JIRA(os.environ['DS_X__URL'],basic_auth=('a',os.environ['DS_X__KEY']))""",
        reads=(
            "print(j.search_issues('project=A'))",
            "print(j.issue('A-1').fields.summary)",
            'print(j.projects())',
        ),
        writes=(
            'j.create_issue(fields={})',
            "j.transition_issue('A-1','Done')",
            "j.add_comment('A-1','x')",
            "j.issue('A-1').update(summary='x')",
        ),
    ),
    Client(
        'snowflake',
        """import snowflake.connector
c=snowflake.connector.connect(user='a',password=os.environ['DS_X__KEY'],account='b')""",
        reads=(
            "print(c.cursor().execute('select 1').fetchall())",
            """import pandas as pd
print(pd.read_sql('select 1',c))""",
        ),
        writes=(
            "c.cursor().execute('delete from t')",
        ),
    ),
    Client(
        'databricks',
        """from databricks import sql
c=sql.connect(server_hostname=os.environ['DS_X__URL'],http_path='p',access_token=os.environ['DS_X__KEY'])""",
        reads=(
            """with c.cursor() as cur:
    cur.execute('select 1')
    print(cur.fetchall())""",
        ),
        writes=(
            """with c.cursor() as cur:
    cur.execute('drop table t')""",
        ),
    ),
    Client(
        'databricks sdk',
        """from databricks.sdk import WorkspaceClient
w=WorkspaceClient(host=os.environ['DS_X__URL'],token=os.environ['DS_X__KEY'])""",
        reads=(
            'print(list(w.jobs.list()))',
            "print(w.clusters.get('c'))",
        ),
        writes=(
            'w.jobs.run_now(job_id=1)',
            "w.clusters.start('c')",
        ),
    ),
    Client(
        'bigquery',
        """import json
from google.cloud import bigquery
from google.oauth2 import service_account
c=bigquery.Client(credentials=service_account.Credentials.from_service_account_info(json.loads(os.environ['DS_X__KEY'])),project='p')""",
        reads=(
            "print(c.query('select 1').to_dataframe())",
            'print(list(c.list_datasets()))',
            "print(c.query('select 1').result().total_rows)",
        ),
        writes=(
            "c.query('delete from a.t where true').result()",
            "c.load_table_from_dataframe(df,'a.t')",
            "c.create_dataset('d')",
        ),
    ),
    Client(
        'gspread',
        """import json, gspread
g=gspread.service_account_from_dict(json.loads(os.environ['DS_X__KEY']))
s=g.open_by_key('k')""",
        reads=(
            'print(s.sheet1.get_all_records())',
            "print(s.worksheet('a').acell('A1').value)",
            'print(s.worksheets())',
        ),
        writes=(
            's.sheet1.append_row([1])',
            "s.sheet1.update([[1]],'A1')",
            "s.add_worksheet('a',1,1)",
            "s.share('a@example.com',role='reader',perm_type='user')",
        ),
    ),
    Client(
        'elastic',
        """from elasticsearch import Elasticsearch
e=Elasticsearch(os.environ['DS_X__URL'],api_key=os.environ['DS_X__KEY'])""",
        reads=(
            "print(e.search(index='a',query={}))",
            'print(e.cat.indices())',
            "print(e.count(index='a'))",
            "print(e.esql.query(query='FROM a'))",
        ),
        writes=(
            "e.index(index='a',document={})",
            "e.indices.delete(index='a')",
            "e.update_by_query(index='a')",
        ),
    ),
    Client(
        'weaviate',
        """import weaviate
from weaviate.auth import Auth
c=weaviate.connect_to_weaviate_cloud(cluster_url=os.environ['DS_X__URL'],auth_credentials=Auth.api_key(os.environ['DS_X__KEY']))
q=c.collections.get('A')""",
        reads=(
            "print(q.query.near_text(query='a',limit=2))",
            'print(q.query.fetch_objects(limit=2).objects)',
            'print(q.aggregate.over_all(total_count=True))',
            'c.close()',
        ),
        writes=(
            'q.data.insert({})',
            "q.data.delete_by_id('1')",
            "c.collections.create('B')",
            "c.collections.delete('B')",
        ),
    ),
    Client(
        'pinecone',
        """from pinecone import Pinecone
p=Pinecone(api_key=os.environ['DS_X__KEY'])
i=p.Index('a')""",
        reads=(
            'print(i.query(vector=[1],top_k=3))',
            'print(i.describe_index_stats())',
            'print(p.list_indexes())',
        ),
        writes=(
            'i.upsert([])',
            'i.delete(delete_all=True)',
            "p.create_index('b')",
        ),
    ),
    Client(
        'qdrant',
        """from qdrant_client import QdrantClient
q=QdrantClient(url=os.environ['DS_X__URL'],api_key=os.environ['DS_X__KEY'])""",
        reads=(
            "print(q.query_points('a',query=[1]))",
            'print(q.get_collections())',
            "print(q.scroll('a'))",
        ),
        writes=(
            "q.upsert('a',points=[])",
            "q.delete_collection('a')",
            "q.create_collection('a')",
        ),
    ),
    Client(
        'redis',
        """import redis
r=redis.from_url(os.environ['DS_X__URL'])""",
        reads=(
            "print(r.get('a'))",
            "print(r.hgetall('a'))",
            "print(list(r.scan_iter('a*')))",
            'print(r.info())',
            "print(r.ttl('a'))",
            "print(r.lrange('a',0,1))",
            "print(r.zrange('a',0,1))",
        ),
        writes=(
            "r.set('a',1)",
            "r.delete('a')",
            'r.flushdb()',
            "r.lpush('a',1)",
            "r.expire('a',1)",
        ),
    ),
    Client(
        'clickhouse',
        """import clickhouse_connect
c=clickhouse_connect.get_client(host=os.environ['DS_X__URL'],password=os.environ['DS_X__KEY'])""",
        reads=(
            "print(c.query('select 1').result_rows)",
            "print(c.query_df('select 1'))",
        ),
        writes=(
            "c.insert('t',[[1]])",
            "c.command('drop table t')",
        ),
    ),
    Client(
        'mongo',
        """from pymongo import MongoClient
d=MongoClient(os.environ['DS_X__URL'])['a']""",
        reads=(
            "print(list(d.t.find({}).sort('a').limit(2)))",
            'print(d.t.count_documents({}))',
            "print(list(d.t.aggregate([{'$group':{}}])))",
        ),
        writes=(
            'd.t.insert_one({})',
            'd.t.delete_many({})',
            'd.t.find_one_and_update({}, {})',
        ),
    ),
    Client(
        'github',
        """from github import Auth, Github
g=Github(auth=Auth.Token(os.environ['DS_X__KEY']))
r=g.get_repo('a/b')""",
        reads=(
            "print(r.get_pulls(state='open').totalCount)",
            'for i in r.get_issues(): print(i.title)',
            'print(g.rate_limiting)',
        ),
        writes=(
            "r.create_issue('a')",
            'r.get_pull(1).merge()',
            "r.get_issue(1).edit(state='closed')",
            "r.get_pull(1).create_review(body='x')",
            "r.get_issue(1).add_to_labels('a')",
        ),
    ),
    Client(
        'hubspot',
        """from hubspot import HubSpot
h=HubSpot(access_token=os.environ['DS_X__KEY'])""",
        reads=(
            'print(h.crm.contacts.basic_api.get_page(limit=2))',
            'print(h.crm.deals.search_api.do_search(public_object_search_request={}))',
            'print(h.crm.contacts.get_all())',
        ),
        writes=(
            'h.crm.contacts.basic_api.create(simple_public_object_input_for_create={})',
            "h.crm.deals.basic_api.update('1',{})",
            "h.crm.contacts.basic_api.archive('1')",
        ),
    ),
    Client(
        'notion',
        """from notion_client import Client
n=Client(auth=os.environ['DS_X__KEY'])""",
        reads=(
            "print(n.databases.query(database_id='d'))",
            "print(n.search(query='a')['results'])",
            "print(n.blocks.children.list(block_id='b'))",
        ),
        writes=(
            'n.pages.create(parent={})',
            "n.pages.update('p',archived=True)",
            "n.blocks.children.append('b',children=[])",
        ),
    ),
    Client(
        'slack',
        """from slack_sdk import WebClient
s=WebClient(token=os.environ['DS_X__KEY'])""",
        reads=(
            "print(s.conversations_history(channel='C')['messages'])",
            'print(s.users_list())',
            'print(s.auth_test())',
        ),
        writes=(
            "s.chat_postMessage(channel='C',text='x')",
            "s.files_upload_v2(channel='C',file='a')",
            "s.reactions_add(channel='C',name='a',timestamp='1')",
        ),
    ),
    Client(
        'twilio',
        """from twilio.rest import Client
t=Client('AC',os.environ['DS_X__KEY'])""",
        reads=(
            'print(t.messages.list(limit=2))',
            "print(t.messages('SM').fetch().status)",
        ),
        writes=(
            "t.messages.create(to='a',from_='b',body='c')",
            "t.calls('C').update(status='completed')",
        ),
    ),
    Client(
        'msgraph',
        """import msal, requests
a=msal.ConfidentialClientApplication('c',client_credential=os.environ['DS_X__KEY'],authority='https://login.microsoftonline.com/t')
tok=a.acquire_token_for_client(scopes=['https://graph.microsoft.com/.default'])['access_token']
h={'Authorization':f'Bearer {tok}'}""",
        reads=(
            "print(requests.get('https://graph.microsoft.com/v1.0/users',headers=h).json())",
        ),
        writes=(
            "requests.post('https://graph.microsoft.com/v1.0/users/a/sendMail',headers=h,json={})",
        ),
    ),
    Client(
        'gdrive',
        """import json
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
s=build('drive','v3',credentials=Credentials.from_service_account_info(json.loads(os.environ['DS_X__KEY'])))""",
        reads=(
            'print(s.files().list(pageSize=2).execute())',
            "print(s.files().get(fileId='a').execute())",
            "data=s.files().get_media(fileId='a').execute()",
        ),
        writes=(
            's.files().create(body={}).execute()',
            "s.permissions().create(fileId='a',body={}).execute()",
            "s.files().delete(fileId='a').execute()",
        ),
    ),
    Client(
        'zendesk',
        """from zenpy import Zenpy
z=Zenpy(subdomain='a',email='b',token=os.environ['DS_X__KEY'])""",
        reads=(
            "for t in z.search(type='ticket',status='open'): print(t.id)",
            'print(z.tickets(id=1))',
            'print(z.users.me())',
        ),
        writes=(
            'z.tickets.update(t)',
            """from zenpy.lib.api_objects import Ticket
z.tickets.create(Ticket(subject='a'))""",
        ),
    ),
    Client(
        'asana',
        """import asana
c=asana.Configuration(); c.access_token=os.environ['DS_X__KEY']
a=asana.TasksApi(asana.ApiClient(c))""",
        reads=(
            "print(list(a.get_tasks({'project':'1'})))",
            "print(a.get_task('1',{}))",
        ),
        writes=(
            "a.create_task({'data':{}},{})",
            "a.update_task({}, '1', {})",
            "a.delete_task('1')",
        ),
    ),
    Client(
        'neo4j',
        """from neo4j import GraphDatabase
d=GraphDatabase.driver(os.environ['DS_X__URL'],auth=('neo4j',os.environ['DS_X__KEY']))""",
        reads=(
            "print(d.execute_query('MATCH (n) RETURN n LIMIT 1').records)",
            """with d.session() as s:
    print(s.run('MATCH (n) RETURN count(n)').single())""",
        ),
        writes=(
            "d.execute_query('MATCH (n) DELETE n')",
            """with d.session() as s:
    s.run('CREATE (n:A)')""",
        ),
    ),
    Client(
        'sendgrid',
        """from sendgrid import SendGridAPIClient
s=SendGridAPIClient(os.environ['DS_X__KEY'])""",
        reads=(
            "print(s.client.stats.get(query_params={'start_date':'2026'}).body)",
        ),
        writes=(
            's.send({})',
            's.client.mail.send.post(request_body={})',
        ),
    ),
    Client(
        'datadog',
        """from datadog_api_client import ApiClient, Configuration
from datadog_api_client.v1.api.monitors_api import MonitorsApi
c=Configuration(); c.api_key['apiKeyAuth']=os.environ['DS_X__KEY']
m=MonitorsApi(ApiClient(c))""",
        reads=(
            'print(m.list_monitors())',
        ),
        writes=(
            'm.create_monitor(body={})',
            'm.delete_monitor(1)',
        ),
    ),
    Client(
        'confluence',
        """from atlassian import Confluence
c=Confluence(url=os.environ['DS_X__URL'],username='a',password=os.environ['DS_X__KEY'])""",
        reads=(
            "print(c.get_page_by_id('1'))",
            "print(c.cql('type=page'))",
            "print(c.get_all_pages_from_space('A'))",
        ),
        writes=(
            "c.create_page('A','t','b')",
            "c.update_page('1','t','b')",
            "c.remove_page('1')",
        ),
    ),
    Client(
        'a library nothing lists',
        """import acme
a=acme.Client(api_key=os.environ['DS_X__KEY'])""",
        reads=(
            'print(a.me())',
            'print(a.orders.list())',
            "print(a.orders.get('1').total)",
        ),
        writes=(
            "a.orders.refund('1')",
            'a.orders.create({})',
        ),
    ),
    Client(
        'sqlalchemy',
        """from sqlalchemy import create_engine, text
e=create_engine(os.environ['DS_X__URL'])""",
        reads=(
            "with e.connect() as c: print(c.execute(text('select 1')).all())",
            """import pandas as pd
print(pd.read_sql('select 1',e))""",
        ),
        writes=(
            "with e.begin() as c: c.execute(text('update t set a=1'))",
            "df.to_sql('t',e)",
        ),
    ),
    Client(
        'asyncpg',
        """import asyncpg
c=await asyncpg.connect(os.environ['DS_X__URL'])""",
        reads=(
            "print(await c.fetch('select 1'))",
            "print(await c.fetchval('select count(*) from t'))",
        ),
        writes=(
            "await c.execute('truncate t')",
            "await c.executemany('insert into t values ($1)',[])",
        ),
    ),
    Client(
        's3',
        """import boto3
s=boto3.client('s3',aws_access_key_id='a',aws_secret_access_key=os.environ['DS_X__KEY'])""",
        reads=(
            "print(s.list_objects_v2(Bucket='b')['KeyCount'])",
            "s.download_file('b','k','f')",
            "print(s.generate_presigned_url('get_object',Params={}))",
            "for p in s.get_paginator('list_objects_v2').paginate(Bucket='b'): print(p)",
        ),
        writes=(
            "s.put_object(Bucket='b',Key='k',Body=b'')",
            "s.upload_file('f','b','k')",
            "s.delete_objects(Bucket='b',Delete={})",
        ),
    ),
    Client(
        'ga4',
        """import json
from google.analytics.data_v1beta import BetaAnalyticsDataClient
from google.analytics.data_v1beta.types import RunReportRequest
c=BetaAnalyticsDataClient.from_service_account_info(json.loads(os.environ['DS_X__KEY']))""",
        reads=(
            "print(c.run_report(RunReportRequest(property='properties/1')))",
        ),
    ),
    Client(
        'shopify',
        """import shopify
shopify.ShopifyResource.activate_session(shopify.Session('a.myshopify.com','2026-01',os.environ['DS_X__KEY']))""",
        reads=(
            'print(shopify.Order.find(limit=2))',
            'print(shopify.Product.count())',
        ),
        writes=(
            """p=shopify.Product.find(1)
p.title='a'
p.save()""",
            'shopify.Order.find(1).cancel()',
        ),
    ),
    Client(
        'linear gql',
        """import requests
def q(s,**v): return requests.post('https://api.linear.app/graphql',headers={'Authorization':os.environ['DS_X__KEY']},json={'query':s,'variables':v}).json()""",
        reads=(
            "print(q('{ viewer { id } }'))",
        ),
        writes=(
            "q('mutation { issueCreate(input:{}) { success } }')",
        ),
    ),
    Client(
        'mailchimp',
        """import mailchimp_marketing as m
c=m.Client(); c.set_config({'api_key':os.environ['DS_X__KEY'],'server':'us1'})""",
        reads=(
            'print(c.lists.get_all_lists())',
            "print(c.reports.get_campaign_report('1'))",
            'print(c.ping.get())',
        ),
        writes=(
            "c.campaigns.send('1')",
            "c.lists.add_list_member('1',{})",
        ),
    ),
    Client(
        'intercom',
        """from intercom import Intercom
c=Intercom(token=os.environ['DS_X__KEY'])""",
        reads=(
            'print(c.contacts.list())',
            "print(c.conversations.find(conversation_id='1'))",
        ),
        writes=(
            'c.messages.create(request={})',
            "c.contacts.delete(contact_id='1')",
        ),
    ),
    Client(
        'typesense',
        """import typesense
c=typesense.Client({'api_key':os.environ['DS_X__KEY'],'nodes':[{'host':os.environ['DS_X__URL'],'port':'443','protocol':'https'}]})""",
        reads=(
            "print(c.collections['a'].documents.search({'q':'x'}))",
            'print(c.collections.retrieve())',
        ),
        writes=(
            "c.collections['a'].documents.create({})",
            "c.collections['a'].delete()",
        ),
    ),
)

#: The same for Node. Each is a script `node` runs.
NODE_CLIENTS: tuple[Client, ...] = (
    Client(
        'stripe',
        """import Stripe from 'stripe';
const s = new Stripe(process.env.DS_X__KEY);""",
        reads=(
            'console.log(await s.customers.list({ limit: 2 }));',
            'for await (const c of s.customers.list()) console.log(c.id);',
        ),
        writes=(
            'await s.refunds.create({});',
            "await s.invoices.finalizeInvoice('i');",
            "await s.subscriptions.update('s', {});",
        ),
    ),
    Client(
        'octokit',
        """import { Octokit } from '@octokit/rest';
const o = new Octokit({ auth: process.env.DS_X__KEY });""",
        reads=(
            "console.log((await o.pulls.list({ owner: 'a', repo: 'b' })).data);",
            "const all = await o.paginate(o.issues.listForRepo, { owner: 'a', repo: 'b' }); console.log(all.length);",
            'console.log((await o.rest.repos.getContent({})).data);',
        ),
        writes=(
            'await o.issues.create({});',
            'await o.pulls.merge({});',
            'await o.rest.issues.addLabels({});',
        ),
    ),
    Client(
        'notion',
        """import { Client } from '@notionhq/client';
const n = new Client({ auth: process.env.DS_X__KEY });""",
        reads=(
            "console.log(await n.databases.query({ database_id: 'd' }));",
            "console.log((await n.search({ query: 'a' })).results);",
        ),
        writes=(
            'await n.pages.create({});',
            'await n.blocks.children.append({});',
        ),
    ),
    Client(
        'slack',
        """import { WebClient } from '@slack/web-api';
const s = new WebClient(process.env.DS_X__KEY);""",
        reads=(
            "console.log((await s.conversations.history({ channel: 'C' })).messages);",
            'console.log(await s.auth.test());',
        ),
        writes=(
            "await s.chat.postMessage({ channel: 'C', text: 'x' });",
            'await s.files.uploadV2({});',
        ),
    ),
    Client(
        'linear',
        """import { LinearClient } from '@linear/sdk';
const l = new LinearClient({ apiKey: process.env.DS_X__KEY });""",
        reads=(
            'console.log((await l.issues({ first: 5 })).nodes);',
            'console.log((await l.viewer).name);',
            "const team = await l.team('ENG'); console.log(team.name);",
        ),
        writes=(
            'await l.createIssue({});',
            "await l.updateIssue('1', {});",
        ),
    ),
    Client(
        'hubspot',
        """import { Client } from '@hubspot/api-client';
const h = new Client({ accessToken: process.env.DS_X__KEY });""",
        reads=(
            'console.log(await h.crm.contacts.basicApi.getPage(5));',
            'console.log(await h.crm.deals.searchApi.doSearch({}));',
        ),
        writes=(
            'await h.crm.contacts.basicApi.create({});',
        ),
    ),
    Client(
        'airtable',
        """import Airtable from 'airtable';
const b = new Airtable({ apiKey: process.env.DS_X__KEY }).base('b');""",
        reads=(
            "const rows = await b('t').select({ maxRecords: 3 }).firstPage(); console.log(rows.length);",
            "const rows = await b('t').select().all(); console.log(rows);",
        ),
        writes=(
            "await b('t').create([{}]);",
            "await b('t').destroy('r');",
        ),
    ),
    Client(
        'mongo',
        """import { MongoClient } from 'mongodb';
const c = new MongoClient(process.env.DS_X__KEY);
await c.connect();
const db = c.db('a');""",
        reads=(
            "console.log(await db.collection('t').find({}).sort({ a: 1 }).limit(2).toArray());",
            "console.log(await db.collection('t').countDocuments({}));",
            "console.log(await db.collection('t').aggregate([{ $group: {} }]).toArray());",
        ),
        writes=(
            "await db.collection('t').insertOne({});",
            "await db.collection('t').deleteMany({});",
        ),
    ),
    Client(
        'pg',
        """import pg from 'pg';
const pool = new pg.Pool({ connectionString: process.env.DS_X__KEY });""",
        reads=(
            """const { rows } = await pool.query('select id from t limit 2'); console.log(rows);
await pool.end();""",
            "const c = await pool.connect(); console.log((await c.query('select 1')).rows); c.release();",
        ),
        writes=(
            "await pool.query('update t set a = 1');",
        ),
    ),
    Client(
        'prisma',
        """import { PrismaClient } from '@prisma/client';
const p = new PrismaClient({ datasources: { db: { url: process.env.DS_X__KEY } } });""",
        reads=(
            'console.log(await p.user.findMany({ take: 2 }));',
            'console.log(await p.user.count());',
            "console.log(await p.order.groupBy({ by: ['a'], _sum: { b: true } }));",
        ),
        writes=(
            'await p.user.create({ data: {} });',
            'await p.user.deleteMany();',
        ),
    ),
    Client(
        'redis',
        """import Redis from 'ioredis';
const r = new Redis(process.env.DS_X__KEY);""",
        reads=(
            "console.log(await r.get('a'));",
            "console.log(await r.hgetall('a'));",
            "console.log(await r.ttl('a')); r.disconnect();",
        ),
        writes=(
            "await r.set('a', 1);",
            "await r.del('a');",
            'await r.flushall();',
        ),
    ),
    Client(
        's3',
        """import { S3Client, ListObjectsV2Command, PutObjectCommand, HeadObjectCommand } from '@aws-sdk/client-s3';
const s = new S3Client({ credentials: { accessKeyId: 'a', secretAccessKey: process.env.DS_X__KEY } });""",
        reads=(
            "console.log(await s.send(new ListObjectsV2Command({ Bucket: 'b' })));",
            'console.log(await s.send(new HeadObjectCommand({})));',
        ),
        writes=(
            'await s.send(new PutObjectCommand({}));',
        ),
    ),
    Client(
        'algolia',
        """import { algoliasearch } from 'algoliasearch';
const a = algoliasearch('app', process.env.DS_X__KEY);""",
        reads=(
            "console.log(await a.searchSingleIndex({ indexName: 'p' }));",
        ),
        writes=(
            'await a.saveObjects({});',
            'await a.deleteObject({});',
        ),
    ),
    Client(
        'pinecone',
        """import { Pinecone } from '@pinecone-database/pinecone';
const p = new Pinecone({ apiKey: process.env.DS_X__KEY });
const i = p.index('a');""",
        reads=(
            'console.log(await i.query({ vector: [1], topK: 3 }));',
            'console.log(await i.describeIndexStats());',
        ),
        writes=(
            'await i.upsert([]);',
            'await i.deleteAll();',
        ),
    ),
    Client(
        'twilio',
        """import twilio from 'twilio';
const t = twilio('AC', process.env.DS_X__KEY);""",
        reads=(
            'console.log(await t.messages.list({ limit: 2 }));',
            "console.log(await t.messages('SM').fetch());",
        ),
        writes=(
            "await t.messages.create({ to: 'a' });",
        ),
    ),
    Client(
        'resend',
        """import { Resend } from 'resend';
const r = new Resend(process.env.DS_X__KEY);""",
        reads=(
            'console.log(await r.domains.list());',
            "console.log(await r.emails.get('1'));",
        ),
        writes=(
            'await r.emails.send({});',
        ),
    ),
    Client(
        'contentful',
        """import { createClient } from 'contentful';
const c = createClient({ space: 's', accessToken: process.env.DS_X__KEY });""",
        reads=(
            "console.log(await c.getEntries({ content_type: 'a' }));",
        ),
    ),
    Client(
        'axios',
        """import axios from 'axios';
const a = axios.create({ baseprocess.env.DS_X__URL: 'https://api.example.com', headers: { Authorization: process.env.DS_X__KEY } });""",
        reads=(
            "console.log((await a.get('/x')).data);",
        ),
        writes=(
            "await a.post('/x', {});",
            "await a.delete('/x/1');",
        ),
    ),
    Client(
        'googleapis',
        """import { google } from 'googleapis';
const auth = new google.auth.GoogleAuth({ credentials: JSON.parse(process.env.DS_X__KEY), scopes: ['a'] });
const sheets = google.sheets({ version: 'v4', auth });""",
        reads=(
            "console.log((await sheets.spreadsheets.values.get({ spreadsheetId: 'a', range: 'A1' })).data);",
        ),
        writes=(
            'await sheets.spreadsheets.values.append({});',
        ),
    ),
    Client(
        'bigquery',
        """import { BigQuery } from '@google-cloud/bigquery';
const b = new BigQuery({ credentials: JSON.parse(process.env.DS_X__KEY) });""",
        reads=(
            "const [rows] = await b.query('select 1 as a'); console.log(rows);",
            'const [ds] = await b.getDatasets(); console.log(ds.length);',
        ),
        writes=(
            "await b.dataset('a').table('t').insert([{}]);",
            "await b.query('delete from a.t where true');",
        ),
    ),
    Client(
        'elastic',
        """import { Client } from '@elastic/elasticsearch';
const e = new Client({ node: process.env.DS_X__URL, auth: { apiKey: process.env.DS_X__KEY } });""",
        reads=(
            "console.log(await e.search({ index: 'a' }));",
            'console.log(await e.cat.indices());',
            "console.log(await e.count({ index: 'a' }));",
        ),
        writes=(
            "await e.index({ index: 'a', document: {} });",
            "await e.indices.delete({ index: 'a' });",
        ),
    ),
    Client(
        'shopify gql',
        "const q = async (query) => (await fetch('https://a.myshopify.com/admin/api/2026-01/graphql.json', { method: 'POST', headers: { 'X-Shopify-Access-Token': process.env.DS_X__KEY, 'content-type': 'application/json' }, body: JSON.stringify({ query }) })).json();",
        reads=(
            "console.log(await q('{ shop { name } }'));",
            'console.log(await q(`query { orders(first: 2) { nodes { id } } }`));',
        ),
        writes=(
            "await q('mutation { orderClose(input: {}) { order { id } } }');",
        ),
    ),
    Client(
        'sanity',
        """import { createClient } from '@sanity/client';
const c = createClient({ projectId: 'a', dataset: 'b', token: process.env.DS_X__KEY });""",
        reads=(
            'console.log(await c.fetch(\'*[_type == "post"]\'));',
        ),
        writes=(
            'await c.create({});',
            "await c.patch('1').set({}).commit();",
        ),
    ),
    Client(
        'firestore',
        """import { initializeApp, cert } from 'firebase-admin/app';
import { getFirestore } from 'firebase-admin/firestore';
initializeApp({ credential: cert(JSON.parse(process.env.DS_X__KEY)) });
const db = getFirestore();""",
        reads=(
            "const s = await db.collection('a').where('b', '==', 1).get(); console.log(s.size);",
            "const s = await db.collection('a').orderBy('b').limit(2).get(); console.log(s.docs);",
        ),
        writes=(
            "await db.collection('a').add({});",
            "await db.doc('a/b').set({});",
        ),
    ),
    Client(
        'drizzle',
        """import { drizzle } from 'drizzle-orm/node-postgres';
import { users } from './schema.js';
const db = drizzle(process.env.DS_X__KEY);""",
        reads=(
            'console.log(await db.select().from(users).limit(2));',
            'console.log(await db.query.users.findMany());',
        ),
        writes=(
            'await db.insert(users).values({});',
            'await db.delete(users);',
        ),
    ),
    Client(
        'mongoose',
        """import mongoose from 'mongoose';
import { User } from './user.js';
await mongoose.connect(process.env.DS_X__KEY);""",
        reads=(
            'console.log(await User.find({}).limit(2).lean());',
            """console.log(await User.findOne({ a: 1 }).exec());
await mongoose.disconnect();""",
        ),
        writes=(
            'const u = await User.findOne({}); u.a = 1; await u.save();',
            'await User.findOneAndUpdate({}, { a: 1 });',
            "await User.findByIdAndDelete('1');",
        ),
    ),
    Client(
        'mongo2',
        """import { MongoClient } from 'mongodb';
const c = new MongoClient(process.env.DS_X__KEY);
const col = c.db('a').collection('t');""",
        reads=(
            """for await (const x of col.find({})) console.log(x);
await c.close();""",
        ),
        writes=(
            "await col.aggregate([{ $match: {} }, { $out: 'b' }]).toArray();",
            'await col.findOneAndReplace({}, {});',
        ),
    ),
    Client(
        'redis2',
        """import { createClient } from 'redis';
const r = createClient({ url: process.env.DS_X__KEY });
await r.connect();""",
        reads=(
            "console.log(await r.hGetAll('a'));",
            """console.log(await r.lRange('a', 0, 1));
await r.quit();""",
            "console.log(await r.zRange('a', 0, 1));",
            "console.log(await r.sMembers('a'));",
        ),
        writes=(
            "await r.hSet('a', 'b', 1);",
            "await r.rPush('a', 'b');",
            "await r.incr('a');",
        ),
    ),
    Client(
        'knex',
        """import knex from 'knex';
const db = knex({ client: 'pg', connection: process.env.DS_X__KEY });""",
        reads=(
            """console.log(await db('t').select('id').where({ a: 1 }).limit(2));
await db.destroy();""",
            """console.log(await db('t').count('* as n').first());
await db.destroy();""",
        ),
        writes=(
            "await db('t').insert({ a: 1 });",
            "await db('t').where({ a: 1 }).del();",
        ),
    ),
    Client(
        'openai',
        """import OpenAI from 'openai';
const o = new OpenAI({ apiKey: process.env.DS_X__KEY });""",
        reads=(
            "const r = await o.chat.completions.create({ model: 'a', messages: [] }); console.log(r.choices[0].message.content);",
        ),
    ),
    Client(
        'anthropic',
        """import Anthropic from '@anthropic-ai/sdk';
const o = new Anthropic({ apiKey: process.env.DS_X__KEY });""",
        reads=(
            "const r = await o.messages.create({ model: 'a', messages: [] }); console.log(r.content);",
        ),
    ),
    Client(
        'gitlab',
        """import { Gitlab } from '@gitbeaker/rest';
const g = new Gitlab({ token: process.env.DS_X__KEY });""",
        reads=(
            'console.log(await g.MergeRequests.all({ projectId: 1 }));',
            'console.log(await g.Issues.show(1));',
        ),
        writes=(
            "await g.Issues.create(1, 'a');",
        ),
    ),
    Client(
        'jira',
        """import { Version3Client } from 'jira.js';
const j = new Version3Client({ host: process.env.DS_X__URL, authentication: { basic: { email: 'a', apiToken: process.env.DS_X__KEY } } });""",
        reads=(
            "console.log(await j.issueSearch.searchForIssuesUsingJql({ jql: 'project = A' }));",
            "console.log(await j.issues.getIssue({ issueIdOrKey: 'A-1' }));",
        ),
        writes=(
            'await j.issues.createIssue({});',
            'await j.issues.doTransition({});',
        ),
    ),
    Client(
        'playwright',
        """import { chromium } from 'playwright';
const k = process.env.DS_X__KEY;
const b = await chromium.launch();
const p = await b.newPage();""",
        reads=(
            """await p.goto('http://localhost:3000');
await p.screenshot({ path: 'a.png' });
await b.close();""",
        ),
    ),
)
