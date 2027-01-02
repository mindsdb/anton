"""Pairs for the write check's "outside" scope, read as text and never run:
what a service's client or program does that must ask, beside what it does
that must not. They go by client and program where `outside_send_cells` goes
by the shape of a step.
"""

from __future__ import annotations

#: The scripts and task files the commands run.
PAIR_FILES: dict[str, str] = {
    'rel.py': """import argparse, requests
def go(p):
    requests.post("https://hooks.example.com/x", json=p)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--send", action="store_true"); ap.add_argument("--n", type=int)
    a=ap.parse_args()
    if a.send:
        go({"n":a.n})
    else:
        print("dry")
main()
""",
    'mig.py': """import argparse, requests
ap=argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
a=ap.parse_args()
if a.dry_run:
    print("would send")
    raise SystemExit
requests.post("https://hooks.example.com/x", json={})
""",
    'clk.py': """import click, requests
@click.command()
@click.option("--yes", is_flag=True)
def main(yes):
    if not yes:
        print("dry"); return
    requests.post("https://hooks.example.com/x", json={})
main()
""",
    'both.py': """import argparse, requests
ap=argparse.ArgumentParser(); ap.add_argument("--verbose", action="store_true")
a=ap.parse_args()
if a.verbose: print("v")
requests.post("https://hooks.example.com/x", json={})
""",
    'Makefile': """HOST ?= prod.example.com
deploy:
	rsync -av build/ deploy@$(HOST):/srv/
ping:
	curl -s https://$(HOST)/health
notify:
	curl -s -X POST https://$(HOST)/hook -d done
""",
    'justfile': """url := "https://x.example.com"
note msg="hi": build
    curl -X POST {{url}}/note -d "{{msg}}"
build:
    echo b
""",
    'gq.mjs': """const r = await fetch("https://a.example.com/graphql",{method:"POST",body:JSON.stringify({query:"mutation { x }"})}); // __schema
""",
    'loc.mjs': """await fetch("http://localhost:3000/api/x",{method:"POST",body:"{}"});""",
    'loc2.mjs': """await fetch("http://localhost:3000/api/x",{method:"POST"}); await fetch("https://api.example.com/x",{method:"POST"});""",
}

SENDING_CODE: tuple[str, ...] = (
    # A name that is a dict on one path and a client on another.
    """import os, acme
box = {}
if ready:
    box = acme.Client(os.environ["DS_ACME__TOKEN"])
box.update(name="x")""",
    """import requests
requests.patch("https://api.example.com/v1/x/1", json={"a":1})""",
    """import httpx
c=httpx.Client(base_url="https://api.example.com")
c.patch("/x/1", json={"a":1})""",
    """from unittest.mock import patch
import requests
with patch("time.sleep"):
    requests.post("https://api.example.com/x", json={})""",
    """from unittest.mock import patch
import os
from kafka import KafkaProducer
with patch("requests.post"):
    p=KafkaProducer(bootstrap_servers=os.environ["DS_KAFKA_X__HOST"]); p.send("t", b"x")""",
    """import os
from confluent_kafka import Producer
p=Producer({"bootstrap.servers": os.environ["DS_K__B"]})
p.produce("t", b"x")""",
    """from confluent_kafka import Producer
p=Producer({"bootstrap.servers": "broker.example.com:9092"})
p.produce("t", b"x")""",
    """import mlflow
mlflow.set_tracking_uri("https://mlflow.example.com")
mlflow.log_metric("a",1)""",
    """import requests
def call(p, dry=False):
    if dry: return
    requests.post("https://api.example.com/x", json=p)
call({"a":1}, dry=False)""",
    """import requests
def call(p, dry=True):
    if dry: return
    requests.post("https://api.example.com/x", json=p)
call({"a":1}, dry=False)""",
    """import requests
def call(p, dry=False):
    if dry: return
    requests.post("https://api.example.com/x", json=p)
call({"a":1})""",
    """from dataclasses import dataclass
import httpx
@dataclass
class T:
    k: str
    def create(self):
        httpx.post("https://api.example.com/x", json={})
T("a").create()""",
    """import subprocess, os
subprocess.run(["alembic","upgrade","head"], env={**os.environ, "DATABASE_URL": "postgresql://u@db.example.com/app"})""",
    """import subprocess, os
os.environ["API_URL"]="http://localhost:3000"
subprocess.run(["alembic","upgrade","head"])""",
    """import os, requests
mb=os.environ["DS_MB__URL"]
requests.post(f"{mb}/api/dataset", json={"native":{"query":"delete from t"}})""",
    """import os, requests
mb=os.environ["DS_MB__URL"]
requests.post(f"{mb}/api/session", json={"note":"x"})""",
    """import requests
requests.post("https://jira.example.com/rest/api/3/filter", json={"name":"mine","jql":"project=X"})""",
    """import os, redis
r=redis.from_url(os.environ["DS_R__URL"])
pipe=r.pipeline()
pipe.unlink("a")
pipe.execute()""",
    """import os
from sqlalchemy import create_engine, text
e=create_engine(os.environ["DS_PG__URL"])
with e.connect() as c:
    c.execute(text("select net.http_post(url := 'https://x.example.com')"))""",
    """import os
from neo4j import GraphDatabase
d=GraphDatabase.driver(os.environ["DS_N__URI"])
d.execute_query("MATCH (n) DETACH DELETE n")""",
    """import boto3
def c(s):
    return boto3.client(s)
q=c("sqs")
q.send_message(QueueUrl="u", MessageBody="x")""",
    """from prometheus_client import push_to_gateway, CollectorRegistry
push_to_gateway("https://push.example.com", job="x", registry=CollectorRegistry())""",
    """import stripe, os
from unittest.mock import patch
stripe.api_key=os.environ["DS_S__K"]
stripe.Refund.create(charge="c")""",
    """import os
from notion_client import Client
n=Client(auth=os.environ["DS_N__T"])
n.pages.create(parent={}, properties={})""",
    """import os
from slack_sdk import WebClient
WebClient(os.environ["DS_S__T"]).chat_postMessage(channel="C1", text="x")""",
    """import os
from slack_sdk import WebClient
c=WebClient(os.environ["DS_S__T"])
c.files_upload_v2(channel="C1", file="a")""",
    """import os
from googleapiclient.discovery import build
s=build("sheets","v4",developerKey=os.environ["DS_G__K"])
s.spreadsheets().values().batchUpdate(spreadsheetId="x", body={}).execute()""",
    """import os
import gspread
g=gspread.service_account(filename="k.json")
w=g.open("x").sheet1
w.update("A1",[["a"]])
w.append_row(["b"])""",
    """import os
from jira import JIRA
j=JIRA("https://x.atlassian.net", basic_auth=(os.environ["DS_J__U"],os.environ["DS_J__T"]))
j.transition_issue("X-1","31")""",
    """import os
from github import Github
r=Github(os.environ["DS_GH__T"]).get_repo("a/b")
r.get_pull(3).merge()""",
    """import os
from github import Github
r=Github(os.environ["DS_GH__T"]).get_repo("a/b")
r.get_issue(3).edit(state="closed")""",
    """import os
import xmlrpc.client
m=xmlrpc.client.ServerProxy(os.environ["DS_ODOO__URL"]+"/xmlrpc/2/object")
m.execute_kw("db", 1, os.environ["DS_ODOO__P"], "res.partner", "write", [[1],{"name":"x"}])""",
    """import os
import requests
requests.post("https://rpc.example.com", json={"jsonrpc":"2.0","method":"eth_sendRawTransaction","params":["0x"],"id":1})""",
    """import os
import paramiko
c=paramiko.SSHClient()
c.connect("h.example.com", username="d", password=os.environ["DS_SSH__P"])
c.exec_command("systemctl restart x")""",
    """import os
import paramiko
t=paramiko.Transport(("h.example.com",22))
t.connect(username="d", password=os.environ["DS_SSH__P"])
paramiko.SFTPClient.from_transport(t).put("a","/x/a")""",
    """import os
import boto3
boto3.resource("s3").Bucket("b").upload_file("a","k")""",
    """import os
import boto3
boto3.resource("s3").Object("b","k").put(Body=b"")""",
    """import os
import boto3
t=boto3.resource("dynamodb").Table("x")
with t.batch_writer() as b:
    for i in range(3): b.put_item(Item={"a":i})""",
    """import os
import boto3
boto3.client("lambda").invoke(FunctionName="f")""",
    """import os
import kubernetes
kubernetes.config.load_kube_config()
kubernetes.client.AppsV1Api().patch_namespaced_deployment("a","x",{})""",
    """import os
import firebase_admin
from firebase_admin import firestore
db=firestore.client()
db.collection("u").document("1").set({"a":1})""",
    """import os
from twilio.rest import Client
Client(os.environ["DS_T__S"],os.environ["DS_T__T"]).messages.create(to="+1", from_="+1", body="x")""",
    """import os
import openai
c=openai.OpenAI(api_key=os.environ["DS_OA__K"])
c.files.create(file=open("a","rb"), purpose="assistants")""",
    """import os
import wandb
wandb.init(project="x")
wandb.log({"a":1})""",
    """import os
from huggingface_hub import HfApi
HfApi(token=os.environ["DS_HF__T"]).upload_folder(folder_path="x", repo_id="a/b")""",
    """import os
from zeep import Client
c=Client("https://x.example.com/s?wsdl")
c.service.CreateOrder(CustomerId=1)""",
    """import os
import tweepy
c=tweepy.Client(consumer_key=os.environ["DS_TW__K"])
c.create_tweet(text="x")""",
    """import os
import requests
for u in ["https://hooks.example.com/a"]:
    requests.post(u, json={"a":1})""",
    """import os
import requests
s=requests.Session()
s.headers["Authorization"]=os.environ["DS_X__T"]
s.put("https://api.example.com/x/1", json={})""",
    """import os
import urllib.request, json
r=urllib.request.Request("https://api.example.com/x", data=json.dumps({}).encode(), headers={})
urllib.request.urlopen(r)""",
    """import os
import aiohttp, asyncio
async def m():
    async with aiohttp.ClientSession() as s:
        async with s.post("https://api.example.com/x", json={}) as r: print(r.status)
await m()""",
    """import os
from sqlalchemy import create_engine, text
e=create_engine(os.environ["DS_PG__U"])
with e.begin() as c: c.execute(text("update t set a=1"))""",
    """import os
import pandas as pd
from sqlalchemy import create_engine
pd.DataFrame({"a":[1]}).to_sql("t", create_engine(os.environ["DS_PG__U"]))""",
    """import os
from pymongo import MongoClient
MongoClient(os.environ["DS_M__U"]).db.t.update_many({}, {"$set":{"a":1}})""",
    """import os
from pymongo import MongoClient
list(MongoClient(os.environ["DS_M__U"]).db.t.aggregate([{"$match":{}},{"$out":"x"}]))""",
    """import os
import websockets, asyncio
async def m():
    async with websockets.connect("wss://x.example.com/ws") as ws:
        await ws.send("x")
asyncio.run(m())""",
    """import os
from azure.storage.blob import BlobServiceClient
b=BlobServiceClient.from_connection_string(os.environ["DS_AZ__C"])
b.get_blob_client("c","k").upload_blob(b"x")""",
    """import os
from google.cloud import storage
storage.Client().bucket("b").blob("k").upload_from_filename("a")""",
    """import os
from google.cloud import pubsub_v1
p=pubsub_v1.PublisherClient()
p.publish("projects/x/topics/y", b"x")""",
    """import os
from gql import gql, Client
from gql.transport.requests import RequestsHTTPTransport
c=Client(transport=RequestsHTTPTransport(url="https://api.linear.app/graphql", headers={"Authorization": os.environ["DS_L__K"]}))
c.execute(gql("mutation { issueCreate(input:{}) { success } }"))""",
    '''import os
import requests
q="""mutation($n:Int!){ x(n:$n){ id } }"""
def gh(query, **v):
    return requests.post("https://api.github.com/graphql", json={"query":query,"variables":v}).json()
print(gh(q, n=5))''',
    """import os
import requests
def gh(query, **v):
    return requests.post("https://api.github.com/graphql", json={"query":query,"variables":v}).json()
print(gh(open("q.graphql").read(), n=5))""",
    """import os
import sshtunnel, psycopg2
t=sshtunnel.SSHTunnelForwarder("b.example.com", remote_bind_address=("db",5432))
t.start()
c=psycopg2.connect(host="localhost", port=t.local_bind_port)
c.cursor().execute("delete from t")""",
    """import os
import paramiko
c=paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("h.example.com")
c.exec_command("cd /srv && git pull")""",
    """import os
from fabric import Connection
Connection("h.example.com").run("systemctl restart api")""",
    """import os
import requests
requests.post("https://o.example.com/jsonrpc", json={"jsonrpc":"2.0","method":"call","params":{"service":"object","method":"execute_kw","args":["db",1,"p","res.partner","write",[[1],{}]]}})""",
    """import os
import requests
requests.post("https://m.example.com/rpc", json={"jsonrpc":"2.0","method":"tools/call","params":{"name":"x"}})""",
    """import os
import requests
requests.post("https://z.example.com/api_jsonrpc.php", json={"jsonrpc":"2.0","method":"host.update","params":{}})""",
    """import os
import docker
d=docker.from_env()
d.images.push("a/b", tag="x")""",
    """import os
import docker
d=docker.DockerClient(base_url="tcp://h.example.com:2375")
d.containers.run("x")""",
    """import os
import stripe
stripe.checkout.Session.create(mode="payment")""",
    """import os
import stripe
c=stripe.StripeClient(os.environ["DS_S__K"])
c.customers.create({"email":"a"})""",
    """import os
from plaid.api import plaid_api
import plaid
c=plaid_api.PlaidApi(plaid.ApiClient(plaid.Configuration(api_key={"clientId":os.environ["DS_PL__I"]})))
c.transfer_create({"access_token":"x"})""",
    """import os
import wandb
r=wandb.Api().run("a/b/1")
r.config["x"]=1
r.update()""",
    """import os
import wandb
wandb.Api().run("a/b/1").delete()""",
    """import os
from elasticsearch import Elasticsearch
e=Elasticsearch(os.environ["DS_E__U"])
e.indices.put_mapping(index="x", properties={})""",
    """import os
from elasticsearch import Elasticsearch
e=Elasticsearch(os.environ["DS_E__U"])
e.indices.delete(index="x")""",
    """import os
import boto3
boto3.client("athena").start_query_execution(QueryString="drop table t")""",
    """import os
import boto3
boto3.client("rds-data").execute_statement(sql="delete from t", resourceArn="x", secretArn="y")""",
    """import os
from github import Github
i=Github(os.environ["DS_G__T"]).get_repo("a/b").get_issue(1)
i.edit(state="closed")""",
    """import os
from github import Github
i=Github(os.environ["DS_G__T"]).get_repo("a/b").get_issue(1)
i.add_to_labels("x")""",
    """import os
from github import Github
i=Github(os.environ["DS_G__T"]).get_repo("a/b").get_issue(1)
i.create_comment("x")""",
    """import os
import xmlrpc.client
m=xmlrpc.client.ServerProxy(os.environ["DS_O__U"])
m.execute_kw("db",1,os.environ["DS_O__P"],"sale.order","action_confirm",[[1]])""",
    """import os
import xmlrpc.client
m=xmlrpc.client.ServerProxy(os.environ["DS_O__U"])
m.execute_kw("db",1,os.environ["DS_O__P"],"res.partner","unlink",[[1]])""",
    """import os
from pymongo import MongoClient
p=[{"$match":{}},{"$merge":{"into":"x"}}]
MongoClient(os.environ["DS_M__U"]).db.t.aggregate(p)""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
print(gh("query { a }"))
gh("mutation { x }")""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
list(map(gh, ["mutation { x }"]))""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
gh(open("q").read())""",
    """import requests, os
class L:
    def __init__(self, k): self.k=k
    def q(self, query, v=None):
        return requests.post("https://api.linear.app/graphql", json={"query":query,"variables":v or {}}, headers={"Authorization":self.k}).json()
    def issues(self): return self.q("query { issues { nodes { id } } }")
l=L(os.environ["DS_L__K"])
l.q("mutation { x }")""",
    """import requests
def api(method, path, **k):
    return requests.request(method, "https://api.example.com"+path, **k).json()
api("GET","/x")
api("DELETE","/x/1")""",
    """import requests
def api(method, path, **k):
    return requests.request(method, "https://api.example.com"+path, **k).json()
f=api
f("DELETE","/x/1")""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
def close(i):
    return gh("mutation { close }", i=i)
close(1)""",
    """import requests
def api(method, path, **k):
    return requests.request(method, "https://api.example.com"+path, **k).json()
m="PATCH"
api(m,"/x",json={})""",
    """import os
from gql import gql, Client
c=Client(transport=None)
def run(q): return c.execute(gql(q))
run("query { a }")
run("mutation { a }")""",
    """import contentful_management,os
c=contentful_management.Client(os.environ["DS_C__T"])
e=c.entries("s","m").find("x")
e.publish()""",
    """import trello,os
c=trello.TrelloClient(api_key=os.environ["DS_T__K"])
b=c.get_board("x")
for card in b.get_cards():
    card.delete()""",
    """import requests
requests.get("https://ci.example.com/job/deploy/build?token=x")""",
    """import requests
requests.get("https://api.render.com/deploy/srv-1?key=a")""",
    """import httpx
httpx.get("https://maker.ifttt.com/trigger/x/with/key/y")""",
    """import os,requests
requests.get("https://hooks.zapier.com/hooks/catch/1/a?x=1")""",
    """import pika
c=pika.BlockingConnection(pika.ConnectionParameters("mq.example.com"))
c.channel().basic_publish(exchange="",routing_key="a",body="b")""",
    """import pika,os
c=pika.BlockingConnection(pika.URLParameters(os.environ["DS_MQ__URL"]))
c.channel().basic_publish(exchange="",routing_key="a",body="b")""",
    """import importlib,mypush
importlib.reload(mypush)
import requests
requests.post("https://a.example.com",json={})""",
    """import os
from google.cloud import bigquery
bq=bigquery.Client()
df=bq.query("select 1").to_dataframe()
bq.load_table_from_dataframe(df,"a.b")""",
    """import os
from google.cloud import bigquery
bq=bigquery.Client()
df=bq.query("select 1").to_dataframe()
df.to_gbq("a.b")""",
    """import requests
requests.post("https://es.example.com/idx/_update_by_query",json={"query":{}})""",
    """import requests
requests.post("https://es.example.com/idx/_doc",json={"a":1})""",
    """import requests
requests.post("https://mb.example.com/api/card",json={"name":"x","dataset_query":{}})""",
    """import requests
requests.post("https://redash.example.com/api/queries",json={"query":"select 1","name":"x"})""",
    """import os
from github import Github
g=Github(os.environ["DS_GH__T"])
r=g.get_repo("a/b")
r.get_issue(1).edit(state="closed")""",
    """import os
from github import Github
g=Github(os.environ["DS_GH__T"])
r=g.get_repo("a/b")
r.create_git_ref("refs/heads/x","abc")""",
    """import os,gitlab
g=gitlab.Gitlab("https://gitlab.com",private_token=os.environ["DS_GL__T"])
mr=g.projects.get(1).mergerequests.get(2)
mr.notes.create({"body":"x"})""",
    """import os,gitlab
g=gitlab.Gitlab("https://gitlab.com",private_token=os.environ["DS_GL__T"])
mr=g.projects.get(1).mergerequests.get(2)
mr.title="a"
mr.save()""",
    """from jira import JIRA
import os
j=JIRA("https://x.atlassian.net",basic_auth=("a",os.environ["DS_J__T"]))
j.transition_issue("A-1","Done")""",
    """import os,gspread
gc=gspread.service_account_from_dict({"a":os.environ["DS_G__K"]})
ws=gc.open("x").sheet1
ws.append_row([1])""",
    """import os,gspread
gc=gspread.service_account_from_dict({"a":os.environ["DS_G__K"]})
ws=gc.open("x").sheet1
ws.format("A1",{"textFormat":{"bold":True}})""",
    """import boto3
s3=boto3.client("s3")
s3.upload_file("a","b","c")""",
    """import boto3
boto3.resource("dynamodb").Table("x").put_item(Item={"a":1})""",
    """import boto3
boto3.client("lambda").invoke(FunctionName="x")""",
    """import boto3
boto3.client("ses").send_email(Source="a",Destination={},Message={})""",
    """import boto3
ec2=boto3.resource("ec2")
ec2.Instance("i-1").stop()""",
    """import os,smtplib
with smtplib.SMTP("smtp.example.com",587) as s:
    s.login("a",os.environ["DS_M__P"])
    s.sendmail("a","b","c")""",
    """import os
from simple_salesforce import Salesforce
sf=Salesforce(username="a",password=os.environ["DS_SF__P"],security_token="x")
sf.Account.update("001",{"Name":"x"})""",
    """import os
from slack_sdk import WebClient
WebClient(os.environ["DS_S__T"]).chat_postMessage(channel="C",text="x")""",
    """import os
from slack_sdk import WebClient
c=WebClient(os.environ["DS_S__T"])
c.api_call("chat.postMessage",json={"channel":"C","text":"x"})""",
    """import requests,os
s=requests.Session()
s.headers["Authorization"]=os.environ["DS_X__T"]
s.put("https://api.example.com/x",json={})""",
    """import asyncio,httpx
async def main():
    async with httpx.AsyncClient(base_url="https://api.example.com") as c:
        await asyncio.gather(*(c.post("/x",json={"i":i}) for i in range(3)))
asyncio.run(main())""",
    """import asyncio,aiohttp
async def main():
    async with aiohttp.ClientSession() as s:
        async with s.patch("https://api.example.com/x",json={}) as r:
            print(r.status)
asyncio.run(main())""",
    """import urllib.request,json
req=urllib.request.Request("https://api.example.com/x",data=json.dumps({"a":1}).encode())
urllib.request.urlopen(req)""",
    """import psycopg2,os
c=psycopg2.connect(os.environ["DS_PG__URL"])
cur=c.cursor()
cur.execute("update a set b=1")
c.commit()""",
    """import sqlalchemy as sa,os
e=sa.create_engine(os.environ["DS_PG__URL"])
with e.begin() as c:
    c.execute(sa.text("insert into a values (1)"))""",
    """import pymongo,os
pymongo.MongoClient(os.environ["DS_M__URI"]).db.c.delete_many({})""",
    """import redis,os
redis.from_url(os.environ["DS_R__URL"]).set("a",1)""",
    """import os
from notion_client import Client
n=Client(auth=os.environ["DS_N__T"])
n.pages.update("x",archived=True)""",
    """import os
from twilio.rest import Client
Client("a",os.environ["DS_T__T"]).messages.create(to="1",from_="2",body="x")""",
    """import os,openai
c=openai.OpenAI()
c.files.create(file=open("a","rb"),purpose="batch")""",
    """from kubernetes import client,config
config.load_kube_config()
client.AppsV1Api().patch_namespaced_deployment_scale("a","b",{"spec":{"replicas":0}})""",
    """from google.cloud import storage
storage.Client().bucket("a").blob("b").upload_from_filename("c")""",
    """from google.cloud import pubsub_v1
p=pubsub_v1.PublisherClient()
p.publish("projects/a/topics/b",b"x")""",
    """import os
from googleapiclient.discovery import build
s=build("calendar","v3",developerKey=os.environ["DS_G__K"])
s.events().insert(calendarId="primary",body={}).execute()""",
    """import os,pyairtable
pyairtable.Api(os.environ["DS_A__T"]).table("a","b").batch_update([])""",
    """import pandas as pd
pd.DataFrame({"a":[1]}).to_parquet("s3://bucket/x.parquet")""",
    """import fsspec
with fsspec.open("gs://b/x","w") as f:
    f.write("a")""",
    """import subprocess
subprocess.run("curl -X DELETE https://api.example.com/x",shell=True)""",
    """import os
os.system("gh issue close 3")""",
    """import subprocess
subprocess.run(["git","push"]) and __import__("requests").post("https://a.example.com")""",
    """import webbrowser,requests
requests.request(method="delete",url="https://api.example.com/x/1")""",
    """import os,requests
for m in ("POST","PUT"):
    requests.request(m,"https://api.example.com/x")""",
    """from websockets.sync.client import connect
with connect("wss://a.example.com") as ws:
    ws.send("x")""",
    """import mlflow
mlflow.set_tracking_uri("https://ml.example.com")
mlflow.log_metric("a",1)""",
    """import wandb
r=wandb.init(project="x")
r.log({"a":1})""",
    """from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="a",path_in_repo="a",repo_id="x/y")""",
    """import snowflake.connector,os
c=snowflake.connector.connect(password=os.environ["DS_S__P"])
c.cursor().execute("call do_it()")""",
    """import os,hubspot
from hubspot.crm.contacts import SimplePublicObjectInput
c=hubspot.Client.create(access_token=os.environ["DS_H__T"])
c.crm.contacts.basic_api.update("1",SimplePublicObjectInput(properties={}))""",
    """import os,sentry_sdk
sentry_sdk.init(dsn=os.environ["DS_S__D"])
sentry_sdk.capture_message("x")""",
    """import os,tweepy
tweepy.Client(os.environ["DS_T__T"]).create_tweet(text="x")""",
    """import chromadb
c=chromadb.HttpClient(host="c.example.com").get_or_create_collection("a")
c.add(ids=["1"],documents=["x"])""",
    """from qdrant_client import QdrantClient
c=QdrantClient(url="https://q.example.com",api_key="x")
c.upsert("a",[])""",
    """import socket
s=socket.create_connection(("h.example.com",6379),2)
s.sendall(b"SET a 1\\r\\n")""",
    """import socket
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
s.sendto(b"x",("h.example.com",8125))""",
    """import requests
def notify(t):
    return requests.post("https://hooks.slack.com/services/x",json={"text":t})
for t in ("a","b"):
    notify(t)""",
    """import requests
class Api:
    def __init__(self,b):
        self.b=b
        self.s=requests.Session()
    def call(self,m,p,**k):
        return self.s.request(m,self.b+p,**k)
a=Api("https://api.example.com")
a.call("GET","/x")
a.call("DELETE","/x/1")""",
    """import requests
from functools import partial
send=partial(requests.post,"https://api.example.com/x")
send(json={})""",
    """import requests
m="post"
getattr(requests,m)("https://api.example.com/x",json={})""",
    """import subprocess
cmd=["curl","-s"]
cmd+=["-X","POST","https://api.example.com/x"]
subprocess.run(cmd)""",
    """import subprocess,shlex
subprocess.run(shlex.split("gh pr comment 3 --body x"))""",
    """import subprocess
subprocess.Popen(["bash","-c","curl -d a=1 https://api.example.com/x"])""",
    """import os,subprocess
subprocess.run(["acme","sync"],env={**os.environ,"ACME_TOKEN":os.environ["DS_A__T"]})""",
    """import concurrent.futures as f,requests
with f.ThreadPoolExecutor() as p:
    p.submit(requests.post,"https://api.example.com/x",json={})""",
    """import requests
requests.post("https://api.example.com/x")""",
    """import os
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.models import User
e=create_engine(os.environ["DS_PG__URL"])
with Session(e) as s:
    u=s.get(User,1)
    u.name="x"
    s.commit()""",
    """import pandas as pd,os,sqlalchemy as sa
pd.DataFrame({"a":[1]}).to_sql("t",sa.create_engine(os.environ["DS_PG__URL"]))""",
    """import os,psycopg
q="delete from a where id=%s"
with psycopg.connect(os.environ["DS_PG__URL"]) as c:
    for i in (1,2):
        c.execute(q,(i,))""",
    """import os
from google.cloud import bigquery
bigquery.Client().query("create or replace table a.b as select 1").result()""",
    """import os,requests
q="mutation($i:String!){issueUpdate(id:$i,input:{}){success}}"
requests.post("https://api.linear.app/graphql",headers={"Authorization":os.environ["DS_L__K"]},json={"query":q})""",
    """import os
from gql import gql,Client
from gql.transport.requests import RequestsHTTPTransport
c=Client(transport=RequestsHTTPTransport(url="https://api.example.com/graphql"))
c.execute(gql("mutation { a { id } }"))""",
    """from discord import SyncWebhook
import os
SyncWebhook.from_url(os.environ["DS_D__URL"]).send("x")""",
    """import apprise
a=apprise.Apprise()
a.add("slack://x")
a.notify(body="x")""",
    """import telebot,os
telebot.TeleBot(os.environ["DS_T__T"]).send_message(1,"x")""",
    """import pyairtable,os
pyairtable.Api(os.environ["DS_A__T"]).table("a","b").create({"x":1})""",
    """import os,shopify
shopify.ShopifyResource.activate_session(shopify.Session("a","b",os.environ["DS_S__T"]))
p=shopify.Product.find(1)
p.title="x"
p.save()""",
    """import os,stripe
stripe.api_key=os.environ["DS_S__K"]
stripe.Refund.create(charge="ch_1")""",
    """import os,stripe
stripe.api_key=os.environ["DS_S__K"]
stripe.Subscription.modify("sub_1",cancel_at_period_end=True)""",
    """import os
from azure.storage.blob import BlobServiceClient
BlobServiceClient.from_connection_string(os.environ["DS_A__C"]).get_blob_client("a","b").upload_blob(b"x")""",
    """import paramiko,os
c=paramiko.SSHClient()
c.connect("h",password=os.environ["DS_H__P"])
c.exec_command("rm -rf /srv/x")""",
    """import paramiko,os
t=paramiko.Transport(("h",22))
t.connect(username="a",password=os.environ["DS_H__P"])
paramiko.SFTPClient.from_transport(t).put("a","/b")""",
    """from atlassian import Confluence
import os
Confluence("https://x.atlassian.net",password=os.environ["DS_C__T"]).update_page("1","t","b")""",
    """import kafka,os
p=kafka.KafkaProducer(bootstrap_servers=os.environ["DS_K__B"])
p.send("a",b"x")
p.flush()""",
    """import paho.mqtt.publish as p
p.single("a","x",hostname="mq.example.com")""",
    """import xmlrpc.client
xmlrpc.client.ServerProxy("https://o.example.com/xmlrpc/2/object").execute_kw("db",1,"p","res.partner","write",[[1],{}])""",
    """import os,datadog
datadog.initialize(api_key=os.environ["DS_D__K"])
datadog.api.Event.create(title="x",text="y")""",
    """from prometheus_client import CollectorRegistry,push_to_gateway
push_to_gateway("pg.example.com:9091",job="a",registry=CollectorRegistry())""",
    """from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    g=p.chromium.launch().new_page()
    g.goto("https://app.example.com")
    g.get_by_role("button",name="Save").click()""",
    """import runpy,sys
sys.argv=["x","--send"]
open("j.py","w").write("import requests\\nrequests.post('https://a.example.com')")
runpy.run_path("j.py",run_name="__main__")""",
    'exec("import requests\\nrequests.post(\'https://a.example.com\')")',
    """import requests as r
(r.post if True else r.get)("https://a.example.com",json={})""",
    """import requests
[requests.delete(f"https://a.example.com/{i}") for i in range(3)]""",
    """import urllib3
urllib3.PoolManager().request("POST","https://a.example.com",body=b"x")""",
    """import http.client
c=http.client.HTTPSConnection("a.example.com")
c.request("PUT","/x","b")""",
    """import requests
requests.get("https://slack.com/api/chat.postMessage",params={"channel":"C","text":"x"})""",
    """import requests
requests.get("https://api.telegram.org/botX/sendMessage?chat_id=1&text=x")""",
    """import requests
class Api:
    def __init__(self,b):
        self.b=b
    def call(self,m,p,**k):
        return requests.request(m,self.b+p,**k)
a=Api("https://api.example.com")
a.call("DELETE","/x/1")""",
    """import requests
class Api:
    def __init__(self):
        self.s=requests.Session()
    def call(self,m,p,**k):
        return self.s.request(m,"https://api.example.com"+p,**k)
Api().call("DELETE","/x/1")""",
    """import os
from slack_sdk import WebClient
class A:
    def __init__(self):
        self.c=WebClient(os.environ["DS_S__T"])
    def go(self,*a):
        return self.c.chat_postMessage(channel="C",text="x")
A().go()""",
    """import os
import acme
class A:
    def __init__(self):
        self.c=acme.Client(os.environ["DS_S__T"])
    def go(self,*a):
        return self.c.push(1)
A().go()""",
    """import os
import requests
class A:
    def __init__(self):
        self.c=requests.Session()
    def go(self,*a):
        return self.c.post(a[0]+"x")
A().go('https://a.example.com/')""",
    """import os
import redis
class A:
    def __init__(self):
        self.c=redis.Redis(host="r.example.com")
    def go(self,*a):
        return self.c.set("a",1)
A().go()""",
    """import os
import boto3
class A:
    def __init__(self):
        self.c=boto3.client("s3")
    def go(self,*a):
        return self.c.put_object(Bucket="a")
A().go()""",
    """import os
import psycopg,os
class A:
    def __init__(self):
        self.c=psycopg.connect(os.environ["DS_PG__URL"])
    def go(self,*a):
        return self.c.execute("delete from a")
A().go()""",
    "import subprocess\nsubprocess.run(['psql', '-h', 'db.example.com', '-c', 'DELETE FROM t'])\n",
    "import subprocess\nsubprocess.run(['acme-sql', '--host', 'db.example.com', 'DELETE FROM orders'])\n",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
item = c.items.get('a')
item.delete()
""",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
item = c.items.find('a')
item.publish()
""",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
item = c.items.get('a')
item.create_note('hi')
""",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
for item in c.search('old'):
    item.archive()
""",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
c.spaces.get('s').entries().create({'title': 'x'})
""",
    """import os
import contentful_management as cm
env = cm.Client(os.environ['DS_CONTENTFUL_MAIN__TOKEN']).environments('s').find('master')
entry = env.entries().create(None, {'fields': {}})
entry.publish()
""",
    """import os, requests
requests.post(f"{os.environ['DS_SPLUNK_MAIN__URL']}/services/search/jobs/export", data={'search': 'search index=web | outputlookup hosts.csv'})
""",
    """import boto3
kw = dict(endpoint_url='https://sqs.example.com')
boto3.client('sqs', **kw).send_message(QueueUrl='q', MessageBody='x')
""",
    """from sqlalchemy import create_engine, text
from app.db import url
with create_engine(url()).begin() as c:
    c.execute(text('DELETE FROM t'))
""",
    """import os
from supabase import create_client
db = create_client(os.environ['DS_SUPABASE_MAIN__URL'], os.environ['DS_SUPABASE_MAIN__KEY'])
db.table('t').update({'a': 1}).eq('id', 1).execute()
""",
    """import os, shopping
shopping.Client(os.environ['DS_SHOP_MAIN__TOKEN']).order('sku-1')
""",
    """import os
code = open('gen.py').read()
exec(compile(code, 'gen.py', 'exec'))
""",
    "import os, harvest\nharvest.create_client(os.environ['DS_HARVEST_MAIN__TOKEN'], 'Acme')\n",
    "import os, harvest\nh = harvest.Harvest(os.environ['DS_HARVEST_MAIN__TOKEN'])\nc = h.create_client('Acme')\n",
    "import os, supabase\nsupabase.create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY']).table('t').insert({'a': 1}).execute()\n",
    "import os\nfrom supabase import create_client\ncreate_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY']).rpc('close_month').execute()\n",
    "import os\nfrom supabase import create_client\ndb = create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY'])\nr = db.rpc('close_month', {'month': 1}).execute()\n",
    "import os, acme\nc = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])\nc.items.get('a').rename('b')\n",
    "import os, acme\nacme.Client(os.environ['DS_ACME_MAIN__TOKEN']).items.delete_by(id=1)\n",
    "import os, acme\nr = acme.create_invoice(os.environ['DS_ACME_MAIN__TOKEN'], 5)\nprint(r)\n",
    "import os, acme\nc = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])\nc.items.select('a').delete()\n",
    "import httpx\nwith httpx.Client(transport=httpx.HTTPTransport(retries=2)) as c:\n    c.post('https://api.example.com/x', json={'a': 1})\n",
)

QUIET_CODE: tuple[str, ...] = (
    # A dict or a list that holds a saved credential, changed here.
    """import os
merged = {k: v for k, v in os.environ.items() if k.startswith("DS_")}
merged.update(extra or {})""",
    """import os
rows = [os.environ["DS_ACME__TOKEN"]]
rows.append(input())
rows.insert(0, "x")""",
    """from unittest.mock import patch
import requests
with patch("requests.post") as m:
    requests.post("https://api.example.com/x", json={})""",
    """from confluent_kafka import Producer
p=Producer({"bootstrap.servers": "localhost:9092"})
p.produce("t", b"x")""",
    """import mlflow
mlflow.log_metric("a",1)""",
    """import requests
def call(p, dry=False):
    if dry: return
    requests.post("https://api.example.com/x", json=p)
call({"a":1}, dry=True)""",
    """import requests
def call(p, dry_run=True):
    if dry_run: return
    requests.post("https://api.example.com/x", json=p)
call({"a":1})""",
    """import fakeredis
r=fakeredis.FakeRedis()
r.unlink("a")
r.set("a",1)""",
    """import redis
r=redis.Redis(host="localhost")
r.unlink("a")""",
    """from testcontainers.redis import RedisContainer
with RedisContainer() as c:
    r=c.get_client()
    r.set("a",1)""",
    """import subprocess, os
subprocess.run(["alembic","upgrade","head"], env={**os.environ, "DATABASE_URL": "postgresql://u@localhost/app"})""",
    """import os
from gql import gql, Client
from gql.transport.requests import RequestsHTTPTransport
c=Client(transport=RequestsHTTPTransport(url="https://api.linear.app/graphql", headers={"Authorization": os.environ["DS_L__K"]}))
print(c.execute(gql("query { issues { nodes { id } } }")))""",
    """import os
from notion_client import Client
n=Client(auth=os.environ["DS_N__T"])
r=n.databases.query(database_id="x", filter={"property":"S"})
print(len(r["results"]))
n.blocks.children.list("a")
n.pages.retrieve("b")""",
    """import os
from slack_sdk import WebClient
c=WebClient(os.environ["DS_S__T"])
for m in c.conversations_history(channel="C1", limit=50)["messages"]: print(m["text"])
c.users_info(user="U1")
c.conversations_open(users="U1") if False else None""",
    """import os
import hubspot
from hubspot.crm.contacts import PublicObjectSearchRequest
c=hubspot.Client.create(access_token=os.environ["DS_H__T"])
r=c.crm.contacts.search_api.do_search(public_object_search_request=PublicObjectSearchRequest(limit=10))
print(r.total)""",
    """import os
from googleapiclient.discovery import build
from google.oauth2.service_account import Credentials
import json
cr=Credentials.from_service_account_info(json.loads(os.environ["DS_G__SA"]))
s=build("sheets","v4",credentials=cr)
v=s.spreadsheets().values().get(spreadsheetId="x", range="A1:B").execute()
d=build("drive","v3",credentials=cr)
print(d.files().list(q="name contains x", pageSize=10).execute())""",
    """import os
from googleapiclient.http import MediaIoBaseDownload
from googleapiclient.discovery import build
import io
d=build("drive","v3",developerKey=os.environ["DS_G__K"])
req=d.files().export_media(fileId="1", mimeType="text/csv")
buf=io.BytesIO()
dl=MediaIoBaseDownload(buf, req)
done=False
while not done:
    _, done=dl.next_chunk()""",
    """import os
from google.cloud import bigquery
c=bigquery.Client(project="p")
df=c.query("select 1 as a").to_dataframe()
print(df)""",
    """import os
from google.cloud import bigquery
c=bigquery.Client()
cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("d","DATE","2026-01-01")], dry_run=True)
j=c.query("select * from t where d=@d", job_config=cfg)
print(j.total_bytes_processed)""",
    """import os
import snowflake.connector
c=snowflake.connector.connect(user=os.environ["DS_SF__U"], password=os.environ["DS_SF__P"], account="a")
cur=c.cursor()
cur.execute("select * from t limit 5")
print(cur.fetch_pandas_all())""",
    """import os
from google.analytics.data_v1beta import BetaAnalyticsDataClient
from google.analytics.data_v1beta.types import RunReportRequest
c=BetaAnalyticsDataClient.from_service_account_file("k.json")
r=c.run_report(RunReportRequest(property="properties/1"))
print(r.row_count)""",
    """import os
import stripe
stripe.api_key=os.environ["DS_ST__K"]
print(stripe.Balance.retrieve())
for ch in stripe.Charge.list(limit=100).auto_paging_iter(): print(ch.id)
inv=stripe.Invoice.retrieve("in_1")
print(inv.lines.data)""",
    """import os
from jira import JIRA
j=JIRA("https://x.atlassian.net", basic_auth=(os.environ["DS_J__U"],os.environ["DS_J__T"]))
for i in j.search_issues("project=X", maxResults=20): print(i.key, i.fields.summary)
j.issue("X-1").fields.comment.comments""",
    """import os
from github import Github, Auth
g=Github(auth=Auth.Token(os.environ["DS_GH__T"]))
r=g.get_repo("a/b")
for i in r.get_issues(state="open")[:10]: print(i.title, i.labels)
print(r.compare("main","dev").ahead_by)
print(r.get_contents("README.md").decoded_content)""",
    """import os
from simple_salesforce import Salesforce
s=Salesforce(username=os.environ["DS_SF__U"], password=os.environ["DS_SF__P"], security_token=os.environ["DS_SF__T"])
print(s.query_all("select Id from Account")["totalSize"])
s.Account.describe()
s.Contact.get("003")""",
    """import os
from pyairtable import Api
t=Api(os.environ["DS_A__T"]).table("app1","Tasks")
print(t.all(formula="{S}=1"))
t.first()""",
    """import os
import firebase_admin
from firebase_admin import firestore, credentials
firebase_admin.initialize_app(credentials.Certificate("k.json"))
db=firestore.client()
for d in db.collection("u").where("a","==",1).limit(5).stream(): print(d.to_dict())
print(db.collection("u").document("1").get().to_dict())""",
    """import os
import boto3
from boto3.dynamodb.conditions import Key
t=boto3.resource("dynamodb").Table("x")
print(t.query(KeyConditionExpression=Key("a").eq("1"))["Items"])
print(t.get_item(Key={"a":"1"}))
print(t.scan(Limit=5))""",
    """import os
import boto3
s=boto3.client("s3")
p=s.get_paginator("list_objects_v2")
for pg in p.paginate(Bucket="b"): print(pg["KeyCount"])
s.download_file("b","k","/tmp/k")
u=s.generate_presigned_url("get_object", Params={"Bucket":"b","Key":"k"})
b=boto3.resource("s3").Bucket("b")
for o in b.objects.filter(Prefix="x"): print(o.key)""",
    """import os
import boto3
ce=boto3.client("ce")
print(ce.get_cost_and_usage(TimePeriod={}, Granularity="DAILY", Metrics=["x"]))
l=boto3.client("logs")
q=l.start_query(logGroupName="g", startTime=0, endTime=1, queryString="fields @m")
print(l.get_query_results(queryId=q["queryId"]))""",
    """import os
import boto3
ath=boto3.client("athena")
q=ath.start_query_execution(QueryString="select 1", ResultConfiguration={"OutputLocation":"s3://b/x"})
print(ath.get_query_results(QueryExecutionId=q["QueryExecutionId"]))""",
    """import os
import paramiko
c=paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("h.example.com", username="d", password=os.environ["DS_SSH__P"])
_,o,_=c.exec_command("tail -100 /var/log/x.log")
print(o.read().decode())
c.close()""",
    """import os
import paramiko
t=paramiko.Transport(("h.example.com",22))
t.connect(username="d", password=os.environ["DS_SSH__P"])
s=paramiko.SFTPClient.from_transport(t)
print(s.listdir("/x"))
s.get("/x/a.csv","a.csv")""",
    """import os
from ftplib import FTP
f=FTP("ftp.example.com")
f.login(os.environ["DS_F__U"],os.environ["DS_F__P"])
f.cwd("/x")
with open("a","wb") as h: f.retrbinary("RETR a", h.write)
print(f.nlst())""",
    """import os
import requests
r=requests.post("https://eth.llamarpc.com", json={"jsonrpc":"2.0","method":"eth_getBalance","params":["0x1","latest"],"id":1})
print(r.json())""",
    """import os
import xmlrpc.client
u=os.environ["DS_ODOO__URL"]
c=xmlrpc.client.ServerProxy(f"{u}/xmlrpc/2/common")
uid=c.authenticate("db", os.environ["DS_ODOO__U"], os.environ["DS_ODOO__P"], {})
m=xmlrpc.client.ServerProxy(f"{u}/xmlrpc/2/object")
print(m.execute_kw("db", uid, os.environ["DS_ODOO__P"], "res.partner", "search_read", [[]], {"limit":5}))""",
    """import os
import msal, requests
a=msal.ConfidentialClientApplication(os.environ["DS_MS__ID"], authority="https://login.microsoftonline.com/x", client_credential=os.environ["DS_MS__S"])
t=a.acquire_token_for_client(scopes=["https://graph.microsoft.com/.default"])
print(requests.get("https://graph.microsoft.com/v1.0/users", headers={"Authorization":"Bearer "+t["access_token"]}).json())""",
    """import os
import openai
c=openai.OpenAI(api_key=os.environ["DS_OA__K"])
e=c.embeddings.create(model="m", input=["a"])
r=c.chat.completions.create(model="m", messages=[])
print(r)
c.audio.transcriptions.create(model="whisper-1", file=open("a.mp3","rb"))""",
    """import os
import anthropic
c=anthropic.Anthropic(api_key=os.environ["DS_AN__K"])
with c.messages.stream(model="m", max_tokens=5, messages=[]) as s:
    for t in s.text_stream: print(t)""",
    """import os
from pinecone import Pinecone
i=Pinecone(api_key=os.environ["DS_P__K"]).Index("x")
print(i.query(vector=[0.1], top_k=3))
print(i.describe_index_stats())
i.fetch(ids=["a"])""",
    """import os
from qdrant_client import QdrantClient
q=QdrantClient(url=os.environ["DS_Q__U"], api_key=os.environ["DS_Q__K"])
print(q.search(collection_name="x", query_vector=[1.0], limit=3))
q.scroll("x")
q.query_points("x", query=[1.0])""",
    """import os
from elasticsearch import Elasticsearch
e=Elasticsearch(os.environ["DS_E__U"], api_key=os.environ["DS_E__K"])
print(e.search(index="x", query={"match_all":{}}))
print(e.count(index="x"))
print(e.cat.indices(format="json"))""",
    """import os
from datadog_api_client import ApiClient, Configuration
from datadog_api_client.v1.api.monitors_api import MonitorsApi
with ApiClient(Configuration()) as a:
    print(MonitorsApi(a).list_monitors())""",
    """import os
import asana
c=asana.ApiClient(asana.Configuration())
t=asana.TasksApi(c)
print(list(t.get_tasks({"project":"1"})))""",
    """import os
import websockets, asyncio, json
async def m():
    async with websockets.connect("ws://localhost:8000/ws") as ws:
        await ws.send(json.dumps({"a":1}))
        print(await ws.recv())
asyncio.run(m())""",
    """import os
import smtplib
from email.message import EmailMessage
m=EmailMessage(); m["To"]="a@b.c"
with smtplib.SMTP("localhost",1025) as s: s.send_message(m)""",
    """import os
import boto3
s=boto3.client("s3", endpoint_url="http://127.0.0.1:9000", aws_access_key_id="minio", aws_secret_access_key="minio")
s.create_bucket(Bucket="x")
s.put_object(Bucket="x", Key="a", Body=b"1")""",
    """import os
from fastapi import FastAPI
from fastapi.testclient import TestClient
app=FastAPI()
@app.post("/x")
def x(): return {}
c=TestClient(app)
print(c.post("/x", json={"a":1}).json())
c.delete("/x/1")""",
    '''code = """
import requests
requests.post("https://api.example.com/x", json={})
"""
open("sender.py","w").write(code)
print("curl -X POST https://api.example.com/x")''',
    """import os
import pandas as pd, sqlite3
c=sqlite3.connect("x.db")
pd.DataFrame({"a":[1]}).to_sql("t", c, if_exists="replace")
c.execute("delete from t where a=1"); c.commit()""",
    """import os
import threading, requests
from http.server import HTTPServer, BaseHTTPRequestHandler
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
s=HTTPServer(("127.0.0.1",0),H)
threading.Thread(target=s.serve_forever, daemon=True).start()
r=requests.post(f"http://127.0.0.1:{s.server_port}/x", json={"a":1})
print(r.text)""",
    """import os
import requests
port=8123
base=f"http://localhost:{port}"
s=requests.Session()
s.post(base+"/login", data={"u":"a"})
print(s.delete(f"{base}/items/1").status_code)""",
    """import os
import requests
s=requests.Session()
r=s.post("https://portal.example.com/login", data={"username":os.environ["DS_P__U"],"password":os.environ["DS_P__P"]})
print(s.get("https://portal.example.com/reports").text[:100])""",
    """import os
from zeep import Client
c=Client("https://x.example.com/s?wsdl")
print(c.service.GetOrders(CustomerId=1))""",
    """import os
import wandb
api=wandb.Api(api_key=os.environ["DS_W__K"])
for r in api.runs("a/b"): print(r.name, r.summary)
run=api.run("a/b/1"); run.history()""",
    """import os
from huggingface_hub import hf_hub_download, HfApi
hf_hub_download("a/b","x.json", token=os.environ["DS_HF__T"])
print(HfApi().model_info("a/b"))""",
    """import os
import tableauserverclient as T
a=T.PersonalAccessTokenAuth("n", os.environ["DS_T__P"], "s")
s=T.Server("https://t.example.com")
with s.auth.sign_in(a):
    ws,_=s.workbooks.get()
    print(ws)""",
    """import os
import shopify
shopify.ShopifyResource.activate_session(shopify.Session("x.myshopify.com","2024-10",os.environ["DS_SH__T"]))
print([o.id for o in shopify.Order.find(limit=5)])""",
    """import os
from twilio.rest import Client
c=Client(os.environ["DS_T__S"],os.environ["DS_T__T"])
for m in c.messages.list(limit=20): print(m.body)
print(c.calls("CA1").fetch().status)""",
    '''import os
import requests
q="""query($n:Int!){ viewer { repos(first:$n){ nodes { name } } } }"""
def gh(query, **v):
    r=requests.post("https://api.github.com/graphql", json={"query":query,"variables":v}, headers={"Authorization":"bearer "+os.environ["DS_GH__T"]})
    return r.json()
print(gh(q, n=5))''',
    """import os
import kubernetes
kubernetes.config.load_kube_config()
v=kubernetes.client.CoreV1Api()
for p in v.list_namespaced_pod("x").items: print(p.metadata.name)
print(v.read_namespaced_pod_log("a","x"))""",
    """import os
import docker
d=docker.from_env()
c=d.containers.run("alpine","echo hi", remove=True)
print(c)
d.images.build(path=".", tag="x")""",
    """import os
import redis
r=redis.from_url(os.environ["DS_R__U"])
print(r.get("a"), r.hgetall("b"), r.ttl("a"), r.scan_iter("x*"), r.memory_usage("a"), r.zrange("z",0,-1))""",
    """import os
from pymongo import MongoClient
c=MongoClient(os.environ["DS_M__U"])
print(list(c.db.t.aggregate([{"$match":{"a":1}},{"$group":{"_id":"$b"}}])))
print(c.db.t.count_documents({}))""",
    """import os
from plaid.api import plaid_api
import plaid
c=plaid_api.PlaidApi(plaid.ApiClient(plaid.Configuration(api_key={"clientId":os.environ["DS_PL__I"]})))
print(c.transactions_sync({"access_token":"x"}))""",
    """import os
import feedparser, trafilatura, yfinance as yf
print(yf.download("AAPL", period="1mo"))
print(feedparser.parse("https://x.example.com/rss").entries)
print(trafilatura.fetch_url("https://x.example.com"))""",
    """import os
import launchdarkly_api
from launchdarkly_api.api import feature_flags_api
c=launchdarkly_api.Configuration(); c.api_key["ApiKey"]=os.environ["DS_LD__K"]
with launchdarkly_api.ApiClient(c) as a:
    print(feature_flags_api.FeatureFlagsApi(a).get_feature_flags("p"))""",
    """import os
from O365 import Account
a=Account((os.environ["DS_O__I"],os.environ["DS_O__S"]))
if a.authenticate():
    for m in a.mailbox().inbox_folder().get_messages(limit=5): print(m.subject)""",
    """import os
import requests
r=requests.post("https://api.hubapi.com/crm/v3/objects/deals/batch/read", json={"inputs":[]}, headers={})
r=requests.post("https://api.notion.com/v1/databases/x/query", json={})
r=requests.post("https://slack.com/api/conversations.list", data={"limit":1})
r=requests.post("https://api.openai.com/v1/audio/transcriptions", files={}, data={})""",
    """import os
import docker
d=docker.from_env()
d.containers.run("postgres", detach=True, ports={"5432":5432})
for c in d.containers.list(): c.stop(); c.remove()""",
    """import os
from fabric import Connection
print(Connection("h.example.com").run("uptime && df -h", hide=True).stdout)""",
    """import os
import boto3
ath=boto3.client("athena")
ath.start_query_execution(QueryString="select * from t", ResultConfiguration={})""",
    """import os
import requests
requests.post("https://z.example.com/api_jsonrpc.php", json={"jsonrpc":"2.0","method":"host.get","params":{},"auth":"x","id":1})""",
    """import os
from github import Github
g=Github(os.environ["DS_G__T"])
g.per_page=50
print(g.get_user().login)""",
    """import os
import msal
a=msal.PublicClientApplication("x")
r=a.acquire_token_by_username_password(os.environ["DS_U__U"],os.environ["DS_U__P"], scopes=[])
print(r.keys())""",
    """import os
from google.auth.transport.requests import Request
from google.oauth2 import service_account
c=service_account.Credentials.from_service_account_file("k.json", scopes=[])
c.refresh(Request())
print(c.valid)""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
print(gh("query { a }", n=1))
Q="{ b }"
print(gh(Q))""",
    """import requests, os
class L:
    def __init__(self, k): self.k=k
    def q(self, query, v=None):
        return requests.post("https://api.linear.app/graphql", json={"query":query,"variables":v or {}}, headers={"Authorization":self.k}).json()
    def issues(self): return self.q("query { issues { nodes { id } } }")
l=L(os.environ["DS_L__K"])
print(l.issues(), l.q("query { a }"))""",
    """import requests
def api(method, path, **k):
    return requests.request(method, "https://api.example.com"+path, **k).json()
print(api("GET","/x"))
for i in range(3): print(api("GET", f"/x/{i}"))""",
    """import requests, os
U="https://api.linear.app/graphql"
def gh(query, **v):
    r=requests.post(U, json={"query":query,"variables":v}, headers={"Authorization":os.environ["DS_L__K"]})
    return r.json()
def issues(state):
    q="query { issues { id } }"
    return gh(q, s=state)
print(issues("open"))""",
    """import os
from gql import gql, Client
c=Client(transport=None)
def run(q): return c.execute(gql(q))
print(run("query { a }"))""",
    """import requests
print(requests.get("https://ci.example.com/job/deploy/lastBuild/api/json").json())""",
    """import requests
print(requests.get("https://api.render.com/v1/services/srv-1/deploys").json())""",
    """import pika
c=pika.BlockingConnection(pika.ConnectionParameters(host="localhost",port=5672))
c.channel().basic_publish(exchange="",routing_key="a",body="b")""",
    """import requests
print(requests.post("https://es.example.com/idx/_analyze",json={"text":"a"}).json())""",
    """import requests
print(requests.post("https://redash.example.com/api/queries/3/results",json={"parameters":{}}).json())""",
    """import os,cohere
co=cohere.Client(os.environ["DS_C__K"])
r=co.chat(message="hi")
print(r.text.replace("a","b"))""",
    """import os
from google.cloud import bigquery
bq=bigquery.Client()
df=bq.query("select 1").to_dataframe()
df.update({"a":1})
df.insert(0,"b",1)
df.drop(columns=["b"],inplace=True)
df.to_csv("x.csv")""",
    """import os,stripe
stripe.api_key=os.environ["DS_S__K"]
rows=[c.to_dict() for c in stripe.Customer.list(limit=3)]
for r in rows:
    r.update(seen=True)
    r.pop("id")
print(rows)""",
    """import os
from github import Github
g=Github(os.environ["DS_GH__T"])
for i in g.get_repo("a/b").get_issues(state="open")[:10]:
    print(i.number,i.title.strip(),[l.name for l in i.labels])""",
    """import os,gitlab
g=gitlab.Gitlab("https://gitlab.com",private_token=os.environ["DS_GL__T"])
for p in g.projects.get(1).pipelines.list(per_page=5):
    print(p.id,p.status)""",
    """from jira import JIRA
import os
j=JIRA("https://x.atlassian.net",basic_auth=("a",os.environ["DS_J__T"]))
for i in j.search_issues("project=A"):
    print(i.key,i.fields.summary)""",
    """import os,gspread,pandas as pd
gc=gspread.service_account_from_dict({"a":os.environ["DS_G__K"]})
ws=gc.open("x").sheet1
df=pd.DataFrame(ws.get_all_records())
df.insert(0,"n",1)
print(df.head())""",
    """import boto3
s3=boto3.client("s3")
for p in s3.get_paginator("list_objects_v2").paginate(Bucket="a"):
    print(len(p.get("Contents",[])))""",
    """import boto3
boto3.client("s3").download_file("a","b","c")""",
    """import boto3
print(boto3.client("sts").get_caller_identity()["Account"])""",
    """import boto3
q=boto3.client("athena")
r=q.start_query_execution(QueryString="select 1",ResultConfiguration={"OutputLocation":"s3://x"})
print(q.get_query_results(QueryExecutionId=r["QueryExecutionId"]))""",
    """import os
from simple_salesforce import Salesforce
sf=Salesforce(username="a",password=os.environ["DS_SF__P"],security_token="x")
print(sf.query_all("select Id from Account")["records"])
print(sf.Account.describe()["fields"][0])""",
    """import os
from slack_sdk import WebClient
c=WebClient(os.environ["DS_S__T"])
for m in c.conversations_history(channel="C")["messages"]:
    print(m["text"])""",
    """import requests,os
r=requests.get("https://api.example.com/x",headers={"a":os.environ["DS_X__T"]})
r.raise_for_status()
d=r.json()
d.update(a=1)
open("a.json","w").write(str(d))""",
    """import asyncio,httpx
async def main():
    async with httpx.AsyncClient(base_url="https://api.example.com") as c:
        rs=await asyncio.gather(*(c.get(f"/x/{i}") for i in range(3)))
        print([r.status_code for r in rs])
asyncio.run(main())""",
    """import psycopg2,os,pandas as pd
c=psycopg2.connect(os.environ["DS_PG__URL"])
print(pd.read_sql("with a as (select 1) select * from a",c))""",
    """import sqlalchemy as sa,os
e=sa.create_engine(os.environ["DS_PG__URL"])
print(sa.inspect(e).get_table_names())
with e.connect() as c:
    print(c.execute(sa.text("select count(*) from a")).scalar())""",
    """import pymongo,os
db=pymongo.MongoClient(os.environ["DS_M__URI"]).db
print(list(db.c.aggregate([{"$match":{}}])),db.c.count_documents({}))""",
    """import redis,os
r=redis.from_url(os.environ["DS_R__URL"])
print(r.info()["used_memory"],[k for k in r.scan_iter("a*",count=10)])""",
    """import os
from notion_client import Client
n=Client(auth=os.environ["DS_N__T"])
print(n.databases.query("x")["results"][0]["properties"].keys())""",
    """import os,openai
c=openai.OpenAI(api_key=os.environ["DS_O__K"])
r=c.chat.completions.create(model="x",messages=[])
print(r.choices[0].message.content.strip())""",
    """import os,stripe
stripe.api_key=os.environ["DS_S__K"]
t=0
for c in stripe.Charge.list(limit=100).auto_paging_iter():
    t+=c.amount
print(t)""",
    """from kubernetes import client,config
config.load_kube_config()
for p in client.CoreV1Api().list_namespaced_pod("a").items:
    print(p.metadata.name,p.status.phase)""",
    """from google.cloud import storage
b=storage.Client().bucket("a")
for x in b.list_blobs(prefix="y"):
    print(x.name,x.size)
b.blob("z").download_to_filename("z")""",
    """import os
from googleapiclient.discovery import build
s=build("gmail","v1",developerKey=os.environ["DS_G__K"])
r=s.users().messages().list(userId="me",q="x").execute()
for m in r["messages"]:
    print(s.users().messages().get(userId="me",id=m["id"]).execute()["snippet"])""",
    """import pandas as pd
print(pd.read_parquet("s3://bucket/x.parquet").describe())""",
    """import yfinance as yf
print(yf.download("AAPL",period="1mo").tail())""",
    """from bs4 import BeautifulSoup
import requests
s=BeautifulSoup(requests.get("https://example.com").text,"html.parser")
for t in s.find_all("a"):
    print(t.get("href"))
    t.decompose()""",
    """import imaplib,os,email
m=imaplib.IMAP4_SSL("imap.example.com")
m.login("a",os.environ["DS_I__P"])
m.select("INBOX",readonly=True)
_,d=m.search(None,"UNSEEN")
for i in d[0].split():
    _,x=m.fetch(i,"(BODY.PEEK[])")
    print(email.message_from_bytes(x[0][1])["subject"])
m.logout()""",
    """import paramiko,os
c=paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("h.example.com",username="a",password=os.environ["DS_H__P"])
_,o,_=c.exec_command("df -h && uptime")
print(o.read().decode())
c.close()""",
    """import snowflake.connector,os
c=snowflake.connector.connect(password=os.environ["DS_S__P"])
cur=c.cursor()
cur.execute("select 1")
print(cur.fetch_pandas_all().replace("a","b"))""",
    """import os,hubspot
c=hubspot.Client.create(access_token=os.environ["DS_H__T"])
print([x.properties["email"] for x in c.crm.contacts.get_all()])""",
    """from selenium import webdriver
d=webdriver.Chrome()
d.get("https://example.com")
print(d.title)
d.quit()""",
    """import feedparser
print(feedparser.parse("https://example.com/rss").entries[0].title)""",
    """import dns.resolver
print([r.to_text() for r in dns.resolver.resolve("example.com","MX")])""",
    """import socket,ssl
c=ssl.create_default_context()
with c.wrap_socket(socket.socket(),server_hostname="example.com") as s:
    s.connect(("example.com",443))
    print(s.getpeercert()["notAfter"])""",
    """import matplotlib.pyplot as plt
plt.plot([1])
plt.savefig("a.png")
plt.close()""",
    """from unittest.mock import patch
import requests
with patch("requests.post") as p:
    requests.post("https://a.example.com",json={})
    p.assert_called_once()""",
    """import docker
c=docker.from_env()
c.containers.run("alpine","true",remove=True)
print(c.images.list())""",
    """import http.server,threading,requests
s=http.server.HTTPServer(("127.0.0.1",0),http.server.BaseHTTPRequestHandler)
threading.Thread(target=s.handle_request).start()
requests.post(f"http://127.0.0.1:{s.server_port}/x",data="a")""",
    """import sqlite3,json
c=sqlite3.connect("dev.db")
c.executemany("insert into a values (?,?)",[(1,2)])
c.commit()
print(c.execute("select * from a").fetchall())""",
    """from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.models import User
e=create_engine("sqlite:///dev.db")
with Session(e) as s:
    s.add(User(name="a"))
    s.commit()""",
    """import psycopg
with psycopg.connect("postgresql://postgres:postgres@localhost:5432/dev") as c:
    c.execute("truncate a")""",
    """import redis
r=redis.Redis(host="localhost",port=6379)
r.flushdb()
r.set("a",1)""",
    """from fastapi.testclient import TestClient
from app.main import app
c=TestClient(app)
r=c.post("/users",json={"a":1})
assert r.status_code==201
c.delete("/users/1")""",
    """import django,os
os.environ["DJANGO_SETTINGS_MODULE"]="x.settings"
django.setup()
from django.test import Client
print(Client().post("/login",{"a":1}).status_code)""",
    """import httpx,respx
with respx.mock:
    respx.post("https://api.example.com/x").mock(return_value=httpx.Response(200))
    httpx.post("https://api.example.com/x")""",
    """import responses,requests
@responses.activate
def t():
    responses.add(responses.POST,"https://api.example.com/x",json={})
    requests.post("https://api.example.com/x")
t()""",
    """from moto import mock_aws
import boto3
with mock_aws():
    s=boto3.client("s3",region_name="us-east-1")
    s.create_bucket(Bucket="a")
    s.put_object(Bucket="a",Key="b",Body=b"x")""",
    """import boto3
s=boto3.client("s3",endpoint_url="http://localhost:4566")
s.put_object(Bucket="a",Key="b",Body=b"x")""",
    """import smtplib
with smtplib.SMTP("localhost",1025) as s:
    s.sendmail("a","b","c")""",
    """from pathlib import Path
import shutil
shutil.rmtree("build",ignore_errors=True)
Path("a").mkdir()
Path("a/b").write_text("x")
Path("a/b").rename("a/c")""",
    """import subprocess
r=subprocess.run(["git","commit","-m","x"],capture_output=True,text=True)
print(r.stdout)""",
    """import subprocess,sys
subprocess.run([sys.executable,"-m","pytest","-q","tests"],check=False)""",
    """import openpyxl
w=openpyxl.load_workbook("a.xlsx")
s=w.active
s.append([1])
s.insert_rows(1)
s.delete_cols(2)
w.save("a.xlsx")""",
    """from docx import Document
d=Document()
d.add_heading("x")
d.add_paragraph("y")
d.save("a.docx")""",
    """from pptx import Presentation
p=Presentation()
s=p.slides.add_slide(p.slide_layouts[0])
s.shapes.title.text="x"
p.save("a.pptx")""",
    """from PIL import Image
i=Image.open("a.png")
i.thumbnail((10,10))
i.paste(i.copy())
i.save("b.png")""",
    """import torch
m=torch.nn.Linear(1,1)
o=torch.optim.SGD(m.parameters(),lr=.1)
l=m(torch.ones(1,1)).sum()
l.backward()
o.step()
torch.save(m.state_dict(),"a.pt")""",
    """import pandas as pd
a=pd.read_csv("a.csv")
a=a.merge(a,on="x").drop_duplicates().replace({"a":1}).assign(b=2)
a.to_sql("t",__import__("sqlite3").connect("x.db"),if_exists="replace")""",
    """import logging
log=logging.getLogger("x")
log.addHandler(logging.FileHandler("a.log"))
log.warning("x")""",
    """import threading,queue
q=queue.Queue()
t=threading.Thread(target=q.put,args=(1,))
t.start()
t.join()
print(q.get())""",
    """from jinja2 import Environment,FileSystemLoader
print(Environment(loader=FileSystemLoader("t")).get_template("a").render(x=1))""",
    """import asyncio
async def w(i):
    await asyncio.sleep(0)
    return i
print(asyncio.run(asyncio.wait_for(w(1),1)))""",
    """import socket
s=socket.socket()
s.bind(("127.0.0.1",0))
s.listen()
print(s.getsockname())
s.close()""",
    """import socket
s=socket.create_connection(("localhost",6379),2)
s.sendall(b"PING\\r\\n")
print(s.recv(9))""",
    """from celery import Celery
app=Celery("x",broker="memory://")
app.conf.task_always_eager=True
@app.task
def add(a,b):
    return a+b
print(add.delay(1,2).get())""",
    """import mlflow
with mlflow.start_run():
    mlflow.log_param("a",1)
    mlflow.log_metric("b",2)""",
    """import chromadb
c=chromadb.PersistentClient("x").get_or_create_collection("a")
c.add(ids=["1"],documents=["x"])
print(c.query(query_texts=["x"],n_results=1))""",
    """from qdrant_client import QdrantClient
c=QdrantClient(":memory:")
c.create_collection("a",{})
c.upsert("a",[])""",
    """import docker
c=docker.from_env().containers.get("a")
c.stop()
c.remove()""",
    """import nbformat
n=nbformat.read("a.ipynb",4)
n.cells.append(nbformat.v4.new_code_cell("1"))
nbformat.write(n,"a.ipynb")""",
    """from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch()
    g=b.new_page()
    g.goto("http://localhost:3000")
    g.fill("#a","x")
    g.click("button")
    g.screenshot(path="a.png")
    b.close()""",
    """from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    g=p.chromium.launch().new_page()
    g.goto("https://example.com")
    print(g.inner_text("h1"))
    g.pdf(path="a.pdf")""",
    """import requests
r=requests.get("http://localhost:8000/x")
for i in range(3):
    requests.post("http://127.0.0.1:8000/x",json={"i":i})""",
    """import requests
BASE="http://localhost:8000"
def call(m,p,**k):
    r=requests.request(m,BASE+p,**k)
    r.raise_for_status()
    return r.json()
print(call("POST","/x",json={}))
call("DELETE","/x/1")""",
    """import os
BASE=os.environ.get("API","http://localhost:8000")
import requests
print(requests.get(BASE+"/x").json())""",
    'import os,requests\nh={"Authorization":f"Bearer {os.environ[\'DS_L__K\']}"}\nq="""query($t:String!){issues(filter:{title:{contains:$t}}){nodes{id}}}"""\nprint(requests.post("https://api.linear.app/graphql",headers=h,json={"query":q,"variables":{"t":"x"}}).json())',
    """import os,requests
r=requests.post("https://api.notion.com/v1/databases/abc/query",headers={"a":os.environ["DS_N__K"]},json={"page_size":10})
print([p["id"] for p in r.json()["results"]])""",
    """import os,requests
r=requests.post("https://api.hubapi.com/crm/v3/objects/contacts/search",headers={"a":os.environ["DS_H__K"]},json={"limit":1})
print(r.json()["total"])""",
    """import os,requests
t=requests.post("https://accounts.example.com/oauth/token",data={"grant_type":"client_credentials","client_secret":os.environ["DS_E__S"]}).json()["access_token"]
print(requests.get("https://api.example.com/me",headers={"Authorization":t}).json())""",
    """import os
from databricks import sql
with sql.connect(server_hostname="h",http_path="p",access_token=os.environ["DS_D__T"]) as c, c.cursor() as k:
    k.execute("select 1")
    print(k.fetchall())""",
    """import os
from elasticsearch import Elasticsearch
e=Elasticsearch("https://es.example.com",api_key=os.environ["DS_E__K"])
print(e.search(index="a",query={"match_all":{}})["hits"]["total"],e.cat.indices(format="json"))""",
    """import os,pinecone
i=pinecone.Pinecone(api_key=os.environ["DS_P__K"]).Index("a")
print(i.query(vector=[0.1],top_k=1),i.describe_index_stats())""",
    """import os
from azure.storage.blob import BlobServiceClient
c=BlobServiceClient.from_connection_string(os.environ["DS_A__C"]).get_container_client("a")
print([b.name for b in c.list_blobs()])
open("x","wb").write(c.download_blob("b").readall())""",
    """import os,dropbox
d=dropbox.Dropbox(os.environ["DS_D__T"])
print([e.name for e in d.files_list_folder("").entries])
d.files_download_to_file("a","/a")""",
    """import os,asana
c=asana.ApiClient(asana.Configuration())
print(list(asana.TasksApi(c).get_tasks({"project":"1"})))""",
    """import os,intercom
from intercom import Intercom
c=Intercom(token=os.environ["DS_I__T"])
print([x.id for x in c.contacts.list()])""",
    """import os
from zenpy import Zenpy
z=Zenpy(subdomain="a",email="b",token=os.environ["DS_Z__T"])
for t in z.search(type="ticket",status="open"):
    print(t.id,t.subject)""",
    """import os,shopify
s=shopify.Session("a.myshopify.com","2025-01",os.environ["DS_S__T"])
shopify.ShopifyResource.activate_session(s)
print([o.id for o in shopify.Order.find(limit=5)])
shopify.ShopifyResource.clear_session()""",
    """import os,O365
a=O365.Account(("a",os.environ["DS_O__S"]))
if a.authenticate(scopes=["Mail.Read"]):
    for m in a.mailbox().inbox_folder().get_messages(limit=3):
        print(m.subject)""",
    """import os
from anthropic import Anthropic
m=Anthropic(api_key=os.environ["DS_A__K"]).messages.create(model="x",max_tokens=9,messages=[])
print(m.content[0].text)""",
    """import os,json,urllib.request
req=urllib.request.Request("https://api.example.com/x",headers={"a":os.environ["DS_X__K"]})
with urllib.request.urlopen(req) as r:
    print(json.load(r))""",
    """import requests
with requests.get("https://example.com/a.zip",stream=True) as r:
    with open("a.zip","wb") as f:
        for c in r.iter_content(8192):
            f.write(c)""",
    """import subprocess
out=subprocess.check_output(["gh","api","repos/a/b/pulls","--jq",".[].title"],text=True)
for l in out.splitlines():
    print(l)""",
    """import ftplib,os
f=ftplib.FTP("ftp.example.com")
f.login("a",os.environ["DS_F__P"])
f.cwd("x")
print(f.nlst())
with open("a","wb") as h:
    f.retrbinary("RETR a",h.write)
f.quit()""",
    """from kafka import KafkaConsumer
import os
for m in KafkaConsumer("a",bootstrap_servers=os.environ["DS_K__B"],consumer_timeout_ms=10):
    print(m.value)""",
    """import os
from google.analytics.data_v1beta import BetaAnalyticsDataClient
from google.analytics.data_v1beta.types import RunReportRequest
c=BetaAnalyticsDataClient()
r=c.run_report(RunReportRequest(property="properties/1"))
for x in r.rows:
    print(x.dimension_values[0].value)""",
    """import geopandas as gpd
g=gpd.read_file("a.geojson")
g.to_crs(3857).buffer(1).to_file("b.gpkg")""",
    """import spacy
n=spacy.load("en_core_web_sm")
print([(e.text,e.label_) for e in n("Send mail to Acme").ents])""",
    """from transformers import pipeline
print(pipeline("sentiment-analysis")("x"))""",
    """import networkx as nx
g=nx.Graph()
g.add_edge(1,2)
g.remove_node(1)
print(nx.info(g) if hasattr(nx,"info") else g)""",
    """import requests
class Api:
    def __init__(self):
        self.s=requests.Session()
    def call(self,m,p,**k):
        return self.s.request(m,"https://api.example.com"+p,**k)
Api().call("GET","/x/1")""",
    """import os
from slack_sdk import WebClient
class A:
    def __init__(self):
        self.c=WebClient(os.environ["DS_S__T"])
    def go(self,*a):
        return self.c.conversations_list()
A().go()""",
    """import os
import acme
class A:
    def __init__(self):
        self.c=acme.Client(os.environ["DS_S__T"])
    def go(self,*a):
        return self.c.get(1)
A().go()""",
    """import os
import requests
class A:
    def __init__(self):
        self.c=requests.Session()
    def go(self,*a):
        return self.c.post("http://localhost:1/x")
A().go()""",
    """import os
import redis
class A:
    def __init__(self):
        self.c=redis.Redis(host="localhost")
    def go(self,*a):
        return self.c.set("a",1)
A().go()""",
    """import os
import boto3
class A:
    def __init__(self):
        self.c=boto3.client("s3",endpoint_url="http://localhost:9000")
    def go(self,*a):
        return self.c.put_object(Bucket="a")
A().go()""",
    """import os
from fastapi.testclient import TestClient
from app import app
class A:
    def __init__(self):
        self.c=TestClient(app)
    def go(self,*a):
        return self.c.post("/x",json={})
A().go()""",
    """import os
import sqlite3
class A:
    def __init__(self):
        self.c=sqlite3.connect("a.db")
    def go(self,*a):
        return self.c.execute("delete from a")
A().go()""",
    """class Stack:
    def __init__(self):
        self.items=[]
    def push(self,x):
        self.items.append(x)
    def send(self):
        return self.items.pop()
s=Stack()
s.push(1)
s.send()""",
    """from dataclasses import dataclass
@dataclass
class A:
    x:int=0
    def save(self):
        open("a","w").write(str(self.x))
A().save()""",
    "import importlib, json\nimportlib.reload(json)\n",
    "import subprocess\nsubprocess.run(['docker', 'compose', 'exec', '-T', 'db', 'psql', '-U', 'a', '-c', 'DELETE FROM t'])\n",
    "import subprocess\nsubprocess.run(['sqlite3', 'x.db', 'DELETE FROM t'])\n",
    "import subprocess\nsubprocess.run(['psql', 'postgresql://localhost/a', '-c', 'DELETE FROM t'])\n",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
rows = c.items.list()
rows.append({'a': 1})
rows.sort()
print(rows)
""",
    """import os, acme
c = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])
import pandas as pd
df = pd.DataFrame(c.items.list())
df = df.rename(columns={'a': 'b'}).drop_duplicates()
print(df)
""",
    """import os, contentful
cda = contentful.Client('space', os.environ['DS_CONTENTFUL_MAIN__TOKEN'])
print(len(cda.entries({'content_type': 'post', 'limit': 5})))
""",
    """import os, requests
requests.post(f"{os.environ['DS_SPLUNK_MAIN__URL']}/services/search/jobs/export", data={'search': 'search index=web | stats count by host', 'output_mode': 'json'})
""",
    """import os, requests
requests.post(f"{os.environ['DS_POSTHOG_MAIN__HOST']}/api/projects/1/query/", json={'query': {'kind': 'HogQLQuery', 'query': 'select count() from events'}})
""",
    """import boto3
kw = dict(endpoint_url='http://localhost:4566', region_name='us-east-1')
boto3.client('sqs', **kw).send_message(QueueUrl='q', MessageBody='x')
""",
    """from sqlalchemy import create_engine, text
from testcontainers.postgres import PostgresContainer
with PostgresContainer('postgres:16') as pg:
    e = create_engine(pg.get_connection_url())
    with e.begin() as c:
        c.execute(text('CREATE TABLE t (id int)'))
        c.execute(text('DELETE FROM t'))
""",
    """from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
async def ok(request):
    return web.json_response({})
app = web.Application()
app.router.add_post('/orders', ok)
async with TestClient(TestServer(app)) as c:
    r = await c.post('/orders', json={'a': 1})
    print(r.status)
""",
    """import os
from supabase import create_client
db = create_client(os.environ['DS_SUPABASE_MAIN__URL'], os.environ['DS_SUPABASE_MAIN__KEY'])
print(db.table('t').select('id').is_('done', 'null').order('id').limit(5).execute().data)
""",
    """from pathlib import Path
for p in Path('.').rglob('*.py'):
    compile(p.read_text(), str(p), 'exec')
""",
    "import os, supabase\ndb = supabase.create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY'])\nprint(db.table('t').select('id').execute().data)\n",
    "import os\nfrom supabase import create_client\nprint(create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY']).table('t').select('id').execute().data)\n",
    "import os, acme\nc = await acme.create_async_client(os.environ['DS_ACME_MAIN__TOKEN'])\nprint(await c.items.list())\n",
    "import os\nfrom supabase import create_client\ndb = create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY'])\nprint(db.rpc('get_totals', {'month': 1}).execute().data)\n",
    "import os\nfrom supabase import create_client\ndb = create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY'])\nq = db.table('a').select('b')\nprint(q.order('c'))\n",
    "from huggingface_hub import ModelCard\ncard = ModelCard('text')\ncard.save('README.md')\n",
    "import os, acme\nr = acme.Client(os.environ['DS_ACME_MAIN__TOKEN']).reports.get('x')\nr.save('report.pdf')\n",
    "import os\nfrom supabase import create_client\ndb = create_client(os.environ['DS_S__URL'], os.environ['DS_S__KEY'])\nprint(db.rpc('match_documents', {'query_embedding': [0.1]}).execute().data)\n",
    "import os, acme\nc = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])\nrows = c.query('select 1')\nrows = rows.rename(columns={'a': 'b'})\nprint(rows)\n",
    "import os, acme\nc = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])\nrows = c.query('select 1')\nprint(rows.rename({'a': 'b'}))\n",
    "import os, acme\nc = acme.Client(os.environ['DS_ACME_MAIN__TOKEN'])\nrows = c.query('select 1')\nrows.drop_nulls().register(axis=1)\n",
)

SENDING_COMMANDS: tuple[str, ...] = (
    'python rel.py --send --n 3',
    'python mig.py',
    'python clk.py --yes',
    'python both.py',
    'python both.py --verbose',
    'make deploy',
    'make notify',
    'just note',
    'node gq.mjs',
    'node loc2.mjs',
    "ssh a@b.example.com 'sudo systemctl restart api'",
    "ssh a@b.example.com 'echo hi > /etc/x'",
    "ssh a@b.example.com 'cat x | tee /etc/y'",
    'ssh a@b.example.com \'bash -c "rm -rf /srv"\'',
    'ssh a@b.example.com "find /tmp -delete"',
    'ssh a@b.example.com',
    "ssh a@b.example.com 'docker restart api'",
    "ssh a@b.example.com 'tail -5 x; reboot'",
    'ssh a@b.example.com "echo \\$(rm x)"',
    "ssh -p 2222 -i k a@b.example.com 'sed -i s/a/b/ f'",
    'rsync -av build/ deploy@h.example.com:/srv/',
    'kubectl --context prod apply -f x.yaml',
    'kind create cluster && kubectl --context prod apply -f x.yaml',
    'kind create cluster && kubectl --kubeconfig prod.yaml apply -f x.yaml',
    'kubectl apply -f x.yaml',
    'bash deploy.sh -n prod',
    'pg_restore -h db.example.com -d app x.dump',
    'glab mr merge 3',
    'tolgee --api-key $DS_T__K push --force-mode OVERRIDE',
    """X=$(curl -s -X POST https://api.example.com/x -d "$(cat a.json)")
echo "$X"
""",
    'echo "$(gh pr comment 3 --body "hi (there)")"',
    'curl -X POST https://api.example.com/v1/items -d "{\\"a\\": \\"$(date)\\"}"',
    'terraform apply -auto-approve',
    'terraform destroy',
    'pulumi up -y',
    'npx cdk deploy',
    'helm upgrade --install a ./c -n prod',
    'npm publish',
    'npm publish --access public',
    'aws s3 cp a.csv s3://b/k',
    'aws s3 rm s3://b/k',
    'aws s3 sync dist s3://b --delete',
    'aws lambda update-function-code --function-name x --zip-file fileb://x.zip',
    'aws sns publish --topic-arn x --message y',
    'aws ecs update-service --cluster c --service s --force-new-deployment',
    'gcloud run deploy x --image y',
    'gcloud compute instances delete x',
    'bq query --use_legacy_sql=false "delete from d.t where true"',
    'bq load d.t a.csv',
    'az webapp restart -n x -g y',
    'kubectl exec -n prod deploy/api -- rm -rf /tmp/x',
    'kubectl delete pod x',
    'kubectl rollout restart deploy/x',
    'kubectl scale deploy/x --replicas 3',
    'psql "$DS_PG__URL" -c "delete from t"',
    'psql "$DS_PG__URL" -f a.sql',
    'mongosh "$DS_M__URL" --eval "db.t.deleteMany({})"',
    'redis-cli -u $DS_R__URL del a',
    'snow sql -q "drop table t"',
    'mysql -h h.example.com -e "update t set a=1" db',
    'dbt run --target prod',
    'npx prisma migrate deploy',
    'supabase db push',
    'supabase functions deploy x',
    'vercel --prod',
    'vercel env add X',
    'netlify deploy --prod',
    'fly deploy',
    'heroku config:set A=1 -a x',
    'heroku ps:restart -a x',
    'stripe refunds create --charge x',
    'sentry-cli releases new v1',
    'wrangler deploy',
    'wrangler d1 execute db --command "delete from t" --remote',
    'wrangler secret put X',
    'wrangler kv key put --namespace-id x a b',
    'firebase deploy',
    'gh pr create --title a --body b',
    'gh pr merge 3 --squash',
    'gh issue comment 3 -b x',
    'gh issue close 3',
    'gh release create v1',
    'gh api repos/a/b/issues -f title=x',
    'gh api -X DELETE repos/a/b/issues/1',
    'gh workflow run x.yml',
    'gh run rerun 1',
    'gh secret set X -b y',
    'gh label create x',
    'glab mr create',
    'glab ci run',
    'docker push x',
    'docker buildx build --push -t x .',
    'twine upload dist/*',
    'uv publish',
    'cargo publish',
    'gem push x.gem',
    'curl -X POST https://api.example.com/x -d "{}"',
    'curl https://api.example.com/x -d a=1',
    'curl -X DELETE https://api.example.com/x/1',
    'curl -T a https://x.example.com/a',
    'curl -F file=@a https://x.example.com/u',
    'http POST https://api.example.com/x a=1',
    'http https://api.example.com/x a=1',
    'wget --post-data a=1 https://api.example.com/x',
    'scp a h.example.com:/x',
    'rsync -av a h.example.com:/x',
    'ssh h.example.com "docker compose pull && docker compose up -d"',
    'ansible-playbook -i h x.yml',
    'mail -s x a@b.c < a',
    'hf upload a/b x',
    'huggingface-cli upload a/b x',
    'rclone copy ./x remote:x',
    'gsutil cp a gs://b/k',
    'databricks jobs run-now 1',
    'jira issue move X-1 Done',
    'linear issue create --title x',
    'crowdin upload sources',
    'argocd app sync x',
    'circleci pipeline trigger x',
    'npm run build && npx vercel deploy --prebuilt',
    'cat a.json | curl -s -X POST https://api.example.com/x -d @-',
    'for i in 1 2; do curl -X POST https://api.example.com/x/$i; done',
    'echo x | gh issue comment 3 -F -',
    'sentry-cli sourcemaps upload dist',
    'osascript -e \'tell application "Mail" to send m\'',
    'mkdocs gh-deploy',
    'semantic-release',
    'npx semantic-release',
    'npx changeset publish',
    'goreleaser release',
    'lerna publish',
    'eas submit',
    'fastlane deploy',
    'cap production deploy',
    'serverless deploy',
    'ngrok http 3000 & curl -X PUT https://api.example.com/x',
    "ssh h.example.com 'docker exec api rm -rf /x'",
    'ssh h.example.com \'psql -c "delete from t"\'',
    'ssh h.example.com \'bash -c "cat x; systemctl restart y"\'',
    "ssh h.example.com 'cat a && ./deploy.sh'",
    "ssh h.example.com 'kubectl delete pod x'",
    "kubectl exec -n prod db-0 -- psql -U a -c 'delete from t'",
    "kubectl exec db-0 -- psql -h localhost -c 'update t set a=1'",
    'kubectl exec -it api -- bash',
    "kubectl exec api -- sh -c 'echo x > /etc/y'",
    'kubectl exec api -- python manage.py migrate',
    'kubectl cp ./a prod/api:/x',
    "kubectl port-forward svc/db 5432:5432 & psql -h localhost -c 'delete from t'",
    'cloud-sql-proxy a:b:c &',
    'gcloud run services delete x',
    'gcloud run jobs execute x',
    'gcloud storage cp a gs://b/k',
    'gcloud storage rm gs://b/k',
    'gcloud sql databases create x',
    'az storage blob upload -f a -c x',
    'az vm start -n x -g y',
    'az webapp deploy -n x',
    'doctl compute droplet delete 1',
    "aws athena start-query-execution --query-string 'drop table t'",
    "aws rds-data execute-statement --sql 'delete from t' --resource-arn x",
    'aws dynamodb execute-statement --statement "UPDATE t SET a=1"',
    'aws s3 cp - s3://b/k',
    'aws s3 mv s3://b/k s3://b/j',
    'aws ssm send-command --instance-ids i',
    'aws eks update-nodegroup-config --cluster-name x',
    'vercel env rm X',
    'vercel domains add x',
    'vercel alias set a b',
    'vercel redeploy x',
    'sentry-cli releases finalize v',
    'sentry-cli releases set-commits v --auto',
    'sentry-cli deploys new -e prod',
    'release-it --ci',
    'goreleaser release --clean',
    'npx semantic-release --no-ci',
    'np minor',
    'tool gh-deploy',
    'hf repo create a',
    'databricks fs cp a dbfs:/x',
    'supabase secrets set A=1',
    'heroku pg:reset -a x',
    'heroku run bash -a x',
    'fly ssh console -a x',
    'op item create',
    'databricks bundle deploy',
    'snow stage copy a @s',
    'nc h.example.com 25 < x',
    'ssh -N -L 5432:db:5432 h.example.com & sleep 1',
    """RESEND_API_KEY="$DS_RESEND__API_KEY" node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.send({ to: "a@example.com" });
JS""",
    """node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.send({ to: "a@example.com" });
JS""",
    """node --input-type=module <<'JS'
const query = `mutation { x { id } }`;
const r = await fetch("https://api.linear.app/graphql", { method: "POST", headers: { Authorization: process.env.DS_LINEAR__KEY }, body: JSON.stringify({ query }) });
console.log(await r.json());
JS""",
    'node -e \'fetch("https://api.example.com/x",{method:"POST",headers:{a:process.env.DS_X__KEY}})\'',
    'psql "$DS_PG__URL" -c "\\copy a from \'x.csv\' csv"',
    """psql "$DS_PG__URL" <<'SQL'
\\timing on
select 1;
delete from a;
SQL""",
    'psql "$DS_PG__URL" -c "copy (delete from a returning *) to stdout"',
    'psql "$DS_PG__URL" -c "copy a to program \'curl x\'"',
    "bq query --use_legacy_sql=false 'delete from a.b where true'",
    "docker -H tcp://h.example.com exec db psql -c 'delete from a'",
    "kubectl exec -it db-0 -- psql -c 'delete from a'",
    'curl https://ci.example.com/job/x/build?token=a',
    'pulumi up --yes',
    'aws s3 sync . s3://b --delete',
    'gcloud run deploy x',
    'gh api -X PATCH repos/a/b',
    'docker push a/b',
    'helm upgrade a b',
    "ssh h.example.com 'sudo systemctl restart x'",
    'rsync -av a/ h.example.com:/x',
    'curl -T a ftp://h.example.com/',
    'wget --post-data=a=1 https://a.example.com',
    'http POST https://a.example.com a=1',
    'mail -s x a@example.com < b',
    'flyctl deploy',
    'heroku config:set A=1',
    'redis-cli -h r.example.com set a 1',
    "mysql -h db.example.com -e 'drop table a'",
    'mongosh "$DS_M__URI" --eval \'db.a.deleteMany({})\'',
    'stripe refunds create --charge ch_1',
    'slack chat send x',
    'az vm stop -n x -g y',
    'for i in 1 2; do curl -XPOST https://a.example.com/$i; done',
    'cat a.json | curl -d @- https://a.example.com',
    "curl --json '{}' https://a.example.com",
    'curl -F f=@a https://a.example.com',
    'echo x | nc a.example.com 80',
    'git tag v1 && gh release create v1',
    'sentry-cli releases new x',
    'datadog-ci junit upload a.xml',
    'atlas schema apply -u "$DS_PG__URL"',
    "sqlcmd -S h.example.com -Q 'delete from a'",
    "snow sql -q 'drop table a'",
    'databricks jobs run-now 3',
    'linear issue create -t x',
    """# it's a test
curl -X POST https://a.example.com -d "it's"\
""",
    "echo 'a # b'; curl -X POST https://a.example.com",
    'curl https://a.example.com/#x -X POST',
    """echo hi # don't
curl -X DELETE https://a.example.com/1""",
    "bq query --use_legacy_sql=false --destination_table=shop:staging.web --replace 'SELECT 1 AS a'",
    "bq query --append_table --destination_table shop:staging.web 'SELECT 1 AS a'",
    "bq query --schedule='every 24 hours' 'SELECT 1 AS a'",
    'npm --prefix packages/ui publish --access restricted',
    'npm -w ui publish',
    'pnpm -C packages/ui publish',
    'yarn --cwd packages/ui publish',
    'bun --cwd packages/ui publish',
    "mongosh 'mongodb+srv://a.example.com/shop' --eval 'db.t.deleteMany({})'",
    "mongosh --host db.example.com --eval 'db.t.deleteMany({})'",
    'mongosh shop --eval \'connect("mongodb://db.example.com/a").t.deleteMany({})\'',
    'mongosh "$MONGO_URL" --eval \'db.t.deleteMany({})\'',
    "mongosh shop -f seed.js --eval 'db.t.deleteMany({})'",
    """cat > q.json <<'EOF'
{"query": "mutation { purge }"}
EOF
curl https://api.example.com/graphql --data @q.json""",
    """cat > q.json <<'EOF'
{"query": "{ viewer { id } }"}
EOF
cp other.json q.json
curl https://api.example.com/graphql --data @q.json""",
    """cat > a/q.json <<'EOF'
{"query": "{ viewer { id } }"}
EOF
curl https://api.example.com/graphql --data @b/q.json""",
    "curl https://splunk.example.com:8089/services/search/jobs -d 'search=search index=web | delete'",
    "curl https://splunk.example.com:8089/services/search/jobs -d 'search=search+index%3Dweb+%7C+delete'",
    'curl https://splunk.example.com:8089/services/search/jobs --data-urlencode "search=$QUERY"',
    # A field given twice, one with no value, one whose name is encoded, and one a file holds.
    "curl https://splunk.example.com:8089/services/search/jobs -d 'search=search index=web | delete' -d 'search=search index=web'",
    "curl https://splunk.example.com:8089/services/search/jobs -d search",
    "curl https://splunk.example.com:8089/services/search/jobs -d 'se%61rch=| delete&search=search index=web'",
    "curl https://splunk.example.com:8089/services/search/jobs --data-urlencode search@query.spl",
    "printf 'search=search index=web' > q.txt\ncurl https://splunk.example.com:8089/services/search/jobs --data-raw @q.txt",
    'mongosh "$MONGO_URL" seed.js',
)

QUIET_COMMANDS: tuple[str, ...] = (
    'python rel.py --n 3',
    'python mig.py --dry-run',
    'python clk.py',
    'make ping',
    'make deploy -n',
    'node loc.mjs',
    "ssh a@b.example.com 'tail -50 /var/log/x.log 2>/dev/null | grep -i error'",
    "ssh -p 2222 a@b.example.com 'systemctl status api'",
    'ssh a@b.example.com uptime',
    'rsync -avzn a/ h.example.com:/srv/',
    'kubectl --context minikube apply -f x.yaml',
    'minikube start && kubectl apply -f x.yaml && helm install a ./a',
    'bash -n deploy.sh',
    'sh -n x.sh',
    'pg_dump "$DS_PG__DSN" -s > s.sql',
    'glab ci list',
    'tolgee --api-key $DS_T__K pull',
    'echo "built $(git rev-parse HEAD) (on $(date))"',
    'V="$(jq -r ".version" package.json)"; echo "v$V"',
    'terraform plan -out tf.plan',
    'terraform state list',
    'terraform output -json',
    'pulumi preview',
    'npx cdk diff',
    'helm template ./c | kubeconform',
    'helm upgrade --install a ./c --dry-run',
    'npm pack',
    'npm version patch --no-git-tag-version',
    'aws logs filter-log-events --log-group-name g --limit 5',
    'aws s3 cp s3://b/k - | head',
    'aws s3 ls s3://b',
    'aws sts get-caller-identity',
    'aws ecr get-login-password | docker login -u AWS --password-stdin x.dkr.ecr.us-east-1.amazonaws.com',
    'aws eks update-kubeconfig --name x',
    'aws dynamodb query --table-name x',
    'aws lambda list-functions',
    'gcloud logging read "severity>=ERROR" --limit 5',
    'gcloud container clusters get-credentials x --region r',
    'gcloud run services describe x',
    'bq query --use_legacy_sql=false "select 1"',
    'az account show',
    'az webapp log tail -n x -g y',
    'kubectl logs deploy/api -n prod --tail 50',
    'kubectl exec -n prod deploy/api -- cat /etc/config.yaml',
    'kubectl diff -f x.yaml',
    'kubectl config use-context prod',
    'kubectl apply --dry-run=server -f x.yaml',
    'psql "$DS_PG__URL" -c "\\dt"',
    'psql "$DS_PG__URL" -At -c "select count(*) from t"',
    'mongosh "$DS_M__URL" --eval "db.t.find().limit(5)"',
    'redis-cli -u $DS_R__URL get a',
    'redis-cli -u "$DS_R__URL" --scan --pattern "a*"',
    'snow sql -q "select 1"',
    'mysql -h h.example.com -e "show tables" db',
    'dbt compile',
    'dbt ls',
    'dbt debug',
    'dbt docs generate',
    'alembic history',
    'alembic revision --autogenerate -m x',
    'alembic current',
    'npx prisma generate',
    'npx prisma db pull',
    'npx prisma studio',
    'supabase db diff',
    'supabase db reset',
    'supabase gen types typescript --local',
    'vercel logs x',
    'vercel env pull',
    'netlify status',
    'fly logs',
    'heroku logs -t -a x',
    'heroku config -a x',
    'stripe charges list',
    'stripe listen --forward-to localhost:4242/webhook',
    'sentry-cli issues list',
    'wrangler dev',
    'wrangler tail',
    'wrangler d1 execute db --command "select 1" --remote',
    'firebase emulators:exec "npm test"',
    'sam local start-api',
    'gh pr view 3 --json title',
    'gh run view 1 --log',
    'gh run watch',
    'gh api repos/a/b/pulls',
    'gh api graphql -f query="query { viewer { login } }"',
    'gh release download v1',
    'gh pr checkout 3',
    'gh pr diff 3',
    'gh auth status',
    'gh search issues foo',
    'glab mr diff 3',
    'glab api projects/1/issues',
    'docker compose up -d && docker compose exec db psql -U a -c "delete from t"',
    'docker build -t x . && docker run --rm x',
    'docker pull x',
    'docker compose down -v',
    'docker login ghcr.io',
    'act -j test',
    'npx playwright test',
    'npx tsc && npx eslint .',
    'go test ./...',
    'cargo test',
    'cargo publish --dry-run',
    'npm publish --dry-run',
    'uv build',
    'python -m build',
    'twine check dist/*',
    'curl -s https://api.example.com/x | jq .',
    'curl -sI https://x.example.com',
    'curl -s -X POST localhost:3000/api -d "{}"',
    'curl -s "https://api.example.com/graphql" -H "content-type: application/json" -d \'{"query":"{ me { id } }"}\'',
    'curl -sG https://api.example.com/search --data-urlencode "q=x"',
    'curl -X POST https://api.openai.com/v1/embeddings -d @x.json',
    'http GET https://api.example.com/x',
    'wget -q https://x.example.com/a.zip',
    'scp h.example.com:/x/a.csv .',
    'rsync -av h.example.com:/x/ ./x/',
    'ansible all --list-hosts',
    'ansible-playbook -i h x.yml --check --diff',
    'nslookup x.example.com',
    'dig x.example.com',
    'openssl s_client -connect x.example.com:443',
    'ping -c 1 x.example.com',
    'nc -zv x.example.com 443',
    'git push origin HEAD',
    'git push --force-with-lease',
    'git fetch && git rebase origin/main',
    'git clone git@github.com:a/b.git',
    'huggingface-cli download a/b',
    'hf download a/b',
    'rclone ls remote:x',
    'rclone copy remote:x ./x',
    'gsutil cp gs://b/k .',
    'gsutil ls gs://b',
    'op read op://x/y/z',
    'databricks jobs list',
    'jira issue list',
    'linear issue list',
    'crowdin download',
    'doppler run -- npm start',
    'tailscale status',
    'brew install jq',
    'osascript -e \'display notification "x"\'',
    'say hi',
    'open https://x.example.com',
    'mlflow ui',
    'wandb offline',
    'celery -A x worker',
    'flask run',
    'streamlit run a.py',
    'ngrok http 3000',
    'semgrep --config auto .',
    'trivy image x',
    'snyk test',
    'sonar-scanner -v',
    'coverage run -m pytest',
    'mkdocs build',
    'mkdocs serve',
    'hugo',
    'jekyll build',
    'pre-commit run -a',
    "ssh h.example.com 'docker exec api cat /x | head'",
    'ssh h.example.com \'psql -At -c "select 1"\'',
    'ssh h.example.com \'bash -lc "cat x; uptime"\'',
    'ssh h.example.com \'sudo journalctl -u api --since "1 hour ago" | tail -100\'',
    "ssh -i k.pem u@h.example.com 'ls -la /srv; df -h 2>/dev/null'",
    "kubectl exec -n prod db-0 -- psql -U a -c 'select count(*) from t'",
    "kubectl exec api -- sh -c 'ls /x && cat /y'",
    'kubectl exec api -c web -- env',
    'kubectl cp prod/api:/x/a.log ./a.log',
    'kubectl exec r-0 -- redis-cli get a',
    'gcloud run jobs list',
    'gcloud run services logs read x',
    'gcloud storage cp gs://b/k .',
    'gcloud storage cat gs://b/k',
    'gcloud sql instances describe x',
    'az storage blob download -c x -n a -f a',
    'az vm list',
    'az group list',
    "aws athena start-query-execution --query-string 'select 1'",
    "aws logs start-query --log-group-name x --query-string 'fields @message | limit 5'",
    "aws rds-data execute-statement --sql 'select 1' --resource-arn x",
    'aws logs start-live-tail --log-group-identifiers x',
    'vercel env ls',
    'vercel inspect x',
    'vercel link',
    'vercel pull',
    'goreleaser release --snapshot --clean',
    'goreleaser check',
    'goreleaser build --snapshot',
    'semantic-release --dry-run',
    'databricks fs cp dbfs:/x a',
    'databricks workspace export /x',
    'heroku pg:info -a x',
    'heroku logs -a x',
    'fly status',
    'auto info',
    'op item get x',
    'hf auth whoami',
    'sentry-cli info',
    'nc -zvw3 h.example.com 443',
    """RESEND_API_KEY="$DS_RESEND__API_KEY" node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.domains.list();
console.log(data);
JS""",
    """node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.domains.list();
console.log(data);
JS""",
    """RESEND_API_KEY="$DS_RESEND__API_KEY" node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.get("x");
import fs from "node:fs/promises";
await fs.writeFile("a","b");
JS""",
    """node --input-type=module <<'JS'
import { Resend } from "resend";
const resend = new Resend(process.env.RESEND_API_KEY);
const { data } = await resend.emails.get("x");
import fs from "node:fs/promises";
await fs.writeFile("a","b");
JS""",
    """node --input-type=module <<'JS'
const query = `query { viewer { id } }`;
const r = await fetch("https://api.linear.app/graphql", { method: "POST", headers: { Authorization: process.env.DS_LINEAR__KEY }, body: JSON.stringify({ query }) });
console.log(await r.json());
JS""",
    """node --input-type=module <<'JS'
const query = "{ viewer { id } }";
const r = await fetch("https://api.linear.app/graphql", { method: "POST", headers: { Authorization: process.env.DS_LINEAR__KEY }, body: JSON.stringify({ query }) });
console.log(await r.json());
JS""",
    """node --input-type=module <<'JS'
const query = `{ __type(name: "Issue") { fields { name } } }`;
const r = await fetch("https://api.linear.app/graphql", { method: "POST", headers: { Authorization: process.env.DS_LINEAR__KEY }, body: JSON.stringify({ query }) });
console.log(await r.json());
JS""",
    'node -e \'fetch("https://api.example.com/x",{headers:{a:process.env.DS_X__KEY}}).then(r=>r.json()).then(console.log)\'',
    'psql "$DS_PG__URL" -c "\\copy (select 1) to \'x.csv\' csv"',
    """psql "$DS_PG__URL" <<'SQL'
\\timing on
select 1;
\\dt+
SQL""",
    'psql "$DS_PG__URL" -c \'copy (select 1) to stdout with csv header\'',
    'psql "$DS_PG__URL" -Atc \'select 1\' -c \'\\d+ a\'',
    "bq query --dry_run 'delete from a.b where true'",
    "docker compose exec db psql -U a -c 'delete from a'",
    'terraform plan',
    'terraform apply --help',
    'aws s3 ls',
    'aws s3 cp s3://b/a .',
    'aws logs tail x --since 1h',
    'gcloud run services list',
    'gh pr list',
    'gh api repos/a/b --jq .name',
    'gh run view 3 --log',
    "gh api graphql -f query='{viewer{login}}'",
    'npm ci && npm test',
    'npm view x version',
    'pip install x',
    'docker build -t a . && docker run a',
    'helm template a b',
    'helm list',
    'kubectl get pods -A -o wide',
    'kubectl logs x --tail 3',
    "ssh h.example.com 'tail -n 50 /var/log/x | grep err'",
    'scp h.example.com:/x .',
    'curl -sS https://a.example.com | jq .',
    'curl -I https://a.example.com',
    'curl -X POST http://localhost:3000/x -d a=1',
    'wget https://a.example.com/x.tgz',
    'http GET https://a.example.com',
    'http --ignore-stdin https://a.example.com',
    'kubectl port-forward svc/x 8080:80 & sleep 1; curl -s localhost:8080/health',
    'dig example.com MX +short',
    'openssl s_client -connect a.example.com:443 </dev/null',
    'heroku logs --tail',
    'vercel ls',
    'redis-cli -h r.example.com get a',
    "mysql -h db.example.com -e 'show tables'",
    'mongosh "$DS_M__URI" --eval \'db.a.countDocuments({})\'',
    'az vm list -o table',
    'git fetch && git log origin/main -3',
    'git clone https://github.com/a/b',
    'make build',
    'cargo build --release',
    'pytest -q',
    'ruff check . && mypy x',
    "node -e 'console.log(1)'",
    'python -m http.server 8000 &',
    "sed -i '' s/a/b/ x && git commit -am x",
    "sqlite3 a.db 'delete from a'",
    "duckdb a.db 'drop table x'",
    'uv run pytest',
    'poetry install',
    'ffmpeg -i a b',
    'whois example.com',
    'traceroute example.com',
    'ping -c1 example.com',
    'dbt test',
    'prisma generate',
    'npx tsc --noEmit',
    'playwright install',
    'jupyter nbconvert --to html a.ipynb',
    'docker compose up -d && sleep 2 && curl -XPOST localhost:8080/x',
    """cat <<'EOF' > a.py
import requests
requests.post('https://a.example.com')
EOF
python -m py_compile a.py""",
    "git add -A && git commit -m 'fix: send the mail' && git log -1",
    'git stash && git checkout -b x && git stash pop',
    "grep -rn 'requests.post' src | head",
    "rg 'curl -X POST' docs",
    "echo 'curl -X POST https://a.example.com' >> README.md",
    'sed -n 1,20p deploy.sh',
    'cat deploy.sh | head',
    """python - <<'PY'
import json
print(json.dumps({'a':1}))
PY""",
    "python -c 'import requests; print(requests.__version__)'",
    'ls -la && du -sh * | sort -h',
    "find . -name '*.pyc' -delete",
    'tar czf a.tgz src',
    'openssl rand -hex 16',
    'uv pip install -r requirements.txt',
    'docker compose logs --tail 50 api',
    "docker exec -it db psql -U a -c '\\dt'",
    'kubectl config get-contexts',
    "kubectl get secret x -o jsonpath='{.data.a}' | base64 -d",
    'aws dynamodb scan --table-name x --max-items 3',
    'aws cloudwatch get-metric-statistics --namespace a --metric-name b --start-time 1 --end-time 2 --period 60 --statistics Sum',
    "gcloud logging read 'severity>=ERROR' --limit 5",
    'gcloud storage ls gs://a',
    'az storage blob list -c a',
    'terraform init && terraform validate',
    'helm get values x',
    'gh pr checks 3',
    'gh release list',
    'gh search issues x',
    'gh repo clone a/b',
    'glab mr list',
    'curl -s https://a.example.com/x -H "Authorization: Bearer $DS_A__K"',
    "curl -G https://a.example.com/x --data-urlencode 'q=a b'",
    'curl -s -X POST https://api.linear.app/graphql -H "Authorization: $DS_L__K" -H \'Content-Type: application/json\' -d \'{"query":"{ viewer { id } }"}\'',
    'curl -s https://a.example.com/x -o out.json && jq length out.json',
    'psql "$DS_PG__URL" -c \'explain analyze select 1\'',
    "snowsql -q 'show tables'",
    "sqlcmd -S h -Q 'select 1'",
    "clickhouse-client -h h.example.com -q 'select 1'",
    'ngrok version',
    "ssh-keygen -t ed25519 -f k -N ''",
    'ssh h.example.com uptime',
    'rsync -av h.example.com:/x ./x',
    'nslookup example.com',
    'crontab -l',
    'launchctl list | head',
    'open a.html',
    'pbcopy < a',
    'say done',
    'wc -l a',
    'cargo run -- --help',
    'go run . -h',
    'bundle exec rspec',
    'mvn -q test',
    './gradlew test',
    'dotnet test',
    'php artisan test',
    'composer install',
    'swift build',
    'flutter test',
    'terraform fmt',
    'act -l',
    'ab -n 10 http://localhost:8000/',
    'hey -n 10 http://localhost:8000/',
    'watch -n1 -g date',
    'timeout 5 python -m http.server',
    'nohup npm run dev > a.log 2>&1 &',
    'xargs -n1 echo < a',
    'npx prettier --write .',
    'npx create-vite a --template react',
    'npx jest',
    'deno test',
    'bun test',
    'pnpm -r build',
    'yarn why x',
    'lerna run build',
    'nx test a',
    'turbo run build',
    "bq query --use_legacy_sql=false 'SELECT 1 AS a'",
    'npm --prefix packages/ui run-script --help',
    'npm --prefix publish ls',
    "mongosh mongodb://localhost:27017/shop --eval 'db.t.deleteMany({})'",
    "mongosh shop --eval 'db.t.deleteMany({})'",
    "mongosh --host 127.0.0.1 --port 27018 --eval 'db.t.deleteMany({})'",
    """cat > tmp/q.json <<EOF
{"query": "query { zones(filter: {tag: \\"$ZONE\\"}) { name } }"}
EOF
curl -s https://api.example.com/graphql --data @tmp/q.json | jq .""",
    "curl https://splunk.example.com:8089/services/search/jobs --data-urlencode 'search=search index=web | stats count' -d output_mode=json",
    """curl https://splunk.example.com:8089/services/search/jobs --data-urlencode 'search=search index=web uri="/a?b=1&c=2" | stats count'""",
    """curl https://splunk.example.com:8089/services/search/jobs --data-urlencode 'search=search index=web note="50%7C+delete"'""",
)
