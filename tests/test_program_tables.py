"""What the tables of `sender_programs` say of a program's words, and what `server_statements` says of a server's
SQL: each command that changes something elsewhere beside one like it that doesn't."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.sender_programs import UNREAD_SERVERS, launch_sends, sets_servers
from anton.core.utils.server_statements import changing_statements, only_reads
from anton.core.utils.write_check import CellWrites, find_cell_writes

QUERY, MUTATION = "query { viewer { id } }", "mutation { deleteX(id: 1) { id } }"
LINEAR = "curl -sS https://api.linear.app/graphql -d @-"
FILES = {
    "read.graphql": QUERY, "write.graphql": MUTATION, "body.json": "{}",
    "read.cfg": '# a report\nurl = "https://a.example.com/x"\nheader = "X-A: b"\n',
    "post.cfg": 'url = "https://a.example.com/x"\nrequest = "POST"\n', "data.cfg": 'url = "https://a.example.com/x"\ndata = "a=\\"1\\""\n',
    "loop.cfg": "config = loop.cfg\n", "get.txt": "cd /out\nmget *.csv\n", "put.txt": "put a.csv\n",
    "aws.pkr.hcl": 'source "amazon-ebs" "x" {\n}\n', "docker.pkr.hcl": 'source "docker" "x" {\n  image = "ubuntu"\n}\n',
    "push.pkr.hcl": 'source "docker" "x" {\n}\nbuild {\n  post-processor "docker-push" {}\n}\n',
}


@pytest.fixture(autouse=True)
def _no_server_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in UNREAD_SERVERS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for name, text in FILES.items():
        (tmp_path / name).write_text(text)
    return tmp_path


def _run(command: str, project: Path) -> CellWrites:
    return find_cell_writes(
        code=command_cell(command=command, cwd=None, timeout_s=60), earlier=(), snapshots=(), swaps=True, scope="outside",
        project_root=project, guarded=True)


def _judge(sends: str | None, reads: str | None, project: Path) -> None:
    assert sends is None or _run(sends, project).needs_approval(), sends
    assert reads is None or not _run(reads, project).needs_approval(), reads


# ── Services and clouds ───────────────────────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("aws ses verify-email-identity --email-address a@b.example", "aws ses get-identity-verification-attributes --identities a@b.example"),
    ("aws ses verify-domain-identity --domain b.example", "aws ses list-identities"),
    ("aws apigateway test-invoke-method --rest-api-id a --resource-id b --http-method POST --body '{}'", "aws apigateway get-method --rest-api-id a"),
    ("aws elasticache test-failover --replication-group-id a --node-group-id 1", "aws elasticache describe-replication-groups"),
    ("aws athena start-query-execution --cli-input-json file://q.json", "aws athena get-query-results --query-execution-id a"),
    ("aws lambda invoke --function-name f out.json", "aws lambda invoke --function-name f --invocation-type DryRun out.json"),
    ("aws rds reboot-db-instance --db-instance-identifier a", "aws rds generate-db-auth-token --hostname a --port 1 --username b"),
    ("wrangler d1 time-travel restore mydb --timestamp=1", "wrangler d1 time-travel info mydb"),
    ("heroku pg:settings:log-statement all -a app", "heroku pg:settings -a app"),
    ("gh codespace ports visibility 80:public -c c", "gh codespace ports -c c"),
    ("eb tags my-env --add team=a", "eb tags my-env --list"),
    ("turso db tokens invalidate mydb", "turso db list"),
    ("shopify hydrogen env push", "shopify hydrogen env list"),
    ("az webapp log config -g rg -n app --application-logging filesystem", "az webapp log show -g rg -n app"),
    ("az sql db export --storage-uri https://x.blob.core.windows.net/c/x.bacpac -n d -s s -g g", "az sql db show -n d -s s -g g"),
    ("az account lock create -n a --lock-type ReadOnly", "az account show"),
    ("az bicep publish --file a.bicep --target br:a.azurecr.io/a:1", "az bicep build --file a.bicep"),
    ("terraform init -migrate-state", "terraform init -upgrade"),
    ("gcloud secrets versions add latest --secret=x", "gcloud secrets versions access latest --secret=x"),
    ("az network dns record-set a add-record -g rg -z b.example -n a", "az network dns record-set list -g rg -z b.example"),
    ("az policy set-definition create -n a", "az policy set-definition list"),
    ("sf data upsert bulk --sobject Account --file a.csv", "sf data export bulk --query 'SELECT Id FROM Account' --output-file a.csv"),
    ("acli jira workitem comment create --key A-1 --body hi", "acli jira workitem comment list --key A-1"),
    ("sf project deploy start", "sf org login web"),
    ("doctl registry create a", "doctl registry login"),
    ("nomad job run job.hcl", "nomad job plan job.hcl"),
    ("az storage blob upload -c c -n n -f a", "az storage blob url -c c -n n"),
    ("firebase appdistribution:distribute a.apk --app a", "firebase appdistribution:list"),
    ("heroku buildpacks:set a", "heroku buildpacks:search a"),
])
def test_a_cloud_command_is_judged_by_all_its_words(sends: str, reads: str, project: Path):
    """A group's name isn't its verb, and a word that reads doesn't clear the verb after it."""
    _judge(sends, reads, project)


@pytest.mark.parametrize("sends, reads", [
    ("packer build aws.pkr.hcl", "packer validate aws.pkr.hcl"),
    ("packer build push.pkr.hcl", "packer build docker.pkr.hcl"),
    ("packer build missing.pkr.hcl", "packer init docker.pkr.hcl"),
    ("ansible-galaxy role import me repo", "ansible-galaxy role install a"),
    ("ansible-galaxy collection publish a.tar.gz", "ansible-galaxy collection install a.b"),
    ("xcrun notarytool submit app.zip --keychain-profile p", "xcrun notarytool history --keychain-profile p"),
    ("xcrun altool --upload-app -f a", "xcrun swift build"),
    ("celery -A shop.celery call shop.tasks.bill --args='[1]'", "celery -A shop.celery inspect active"),
    ("celery --app=shop.celery purge -f", "celery -A shop.celery worker -l info -n call"),
])
def test_a_program_that_works_here_asks_for_the_words_that_send(sends: str, reads: str, project: Path):
    _judge(sends, reads, project)


@pytest.mark.parametrize("sends, reads", [
    ("aws sns publish --topic-arn arn:x --message help", "aws sns publish help"),
    ("gh pr comment 5 --body --help", "gh pr comment --help"),
    ("gh pr comment 5 --body -h", "gh pr comment -h"),
    ("curl -d --help https://a.example.com/x", "curl --help"),
])
def test_a_text_that_says_help_shows_no_help(sends: str, reads: str, project: Path):
    _judge(sends, reads, project)


@pytest.mark.parametrize("looks", ["command -v psql", "command -v ssh && echo yes", "command -V mail", "ssh box 'command -v docker'"])
def test_looking_for_a_program_does_not_run_it(looks: str, project: Path):
    _judge("command psql -h db.example.com -c 'delete from t'", looks, project)


# ── Requests ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("gh api graphql -F query=@write.graphql", "gh api graphql -F query=@read.graphql"),
    ("gh api graphql -F query=@missing.graphql", None),
    ("gh api graphql -f query=@read.graphql", f"gh api graphql -f query='{QUERY}'"),
    (f"cat > q.graphql <<'EOF'\n{MUTATION}\nEOF\ngh api graphql -F query=@q.graphql",
     f"cat > q.graphql <<'EOF'\n{QUERY}\nEOF\ngh api graphql -F query=@q.graphql"),
    (f"gh api graphql -F query=@- <<'EOF'\n{MUTATION}\nEOF", f"gh api graphql -F query=@- <<'EOF'\n{QUERY}\nEOF"),
    (f"jq -n '{{query: \"{MUTATION}\"}}' | {LINEAR}", f"jq -n '{{query: \"{QUERY}\"}}' | {LINEAR}"),
    (f"Q='{MUTATION}'; jq -n --arg q \"$Q\" '{{query: $q}}' | {LINEAR}", f"Q='{QUERY}'; jq -n --arg q \"$Q\" '{{query: $q}}' | {LINEAR}"),
    (f"jq -n --arg q \"$UNSET\" '{{query: $q}}' | {LINEAR}",
     f"jq -nc --arg id 5 '{{query: \"query($id: ID!) {{ issue(id: $id) {{ id }} }}\", variables: {{id: $id}}}}' | {LINEAR}"),
    (f"jq '{{query: .q}}' body.json | {LINEAR}", None),
    (f"jq -n '{{query: \"{QUERY}\", variables: $missing}}' | {LINEAR}", f"jq -n '{{query: \"{QUERY}\", variables: {{}}}}' | {LINEAR}"),
])
def test_a_graphql_document_is_read_wherever_the_step_holds_it(sends: str, reads: str | None, project: Path):
    _judge(sends, reads, project)


@pytest.mark.parametrize("sends, reads", [
    ("curl -sS -K post.cfg", "curl -sS -K read.cfg"),
    ("curl --config data.cfg", "curl --config read.cfg"),
    ("curl -K missing.cfg", None),
    ("curl -K loop.cfg", None),
    ("curl -K read.cfg -d @body.json", "cat > r.cfg <<'EOF'\nurl = \"https://a.example.com/x\"\nEOF\ncurl -K r.cfg"),
    ("curl -K - https://a.example.com/y <<'EOF'\n-X POST\nEOF", "curl -K - https://a.example.com/y <<'EOF'\n-L\nEOF"),
])
def test_a_curl_config_is_read_as_its_flags(sends: str, reads: str | None, project: Path):
    _judge(sends, reads, project)


def test_each_request_of_one_curl_has_its_body_on_the_card(project: Path):
    (send,) = _run("curl -d a=1 https://one.example.com/x --next -d b=2 https://two.example.com/y", project).sends
    assert [part.text for part in send.parts] == ["a=1", "b=2"]
    _judge(None, "curl https://one.example.com/x --next https://two.example.com/y", project)


# ── Other computers ───────────────────────────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("ssh box 'service nginx restart'", "ssh box 'service nginx status'"),
    ("ssh box mount /dev/sdb1 /data", "ssh box 'mount | grep sd'"),
    ("ssh box \"awk '{print > \\$2}' f\"", "ssh box \"awk '\\$5 > 80' /tmp/x\""),
    ("ssh box \"awk '{print \\$1 | \\\"sh\\\"}' f\"", "ssh box \"awk '\\$1 == \\\"a\\\" || \\$2 > 3' f\""),
    ("ssh box 'tar czf /srv/x.tgz /data'", "ssh box 'tar czf - /data' > x.tgz"),
    ("ssh box 'tar xzf x.tgz'", "ssh box 'tar tzf x.tgz'"),
    ("ssh box 'gzip x'", "ssh box 'mysqldump app | gzip' > x.gz"),
    ("ssh box 'pg_restore -d a x.dump'", "ssh box 'pg_dump a' > a.sql"),
    ("sftp ops@h:/in <<'EOF'\nput a.csv\nEOF", "sftp ops@h:/out/a.csv ."),
    ("sftp -b - ops@h <<'EOF'\nget /out/a.csv\n-rm /out/a.csv\nEOF", "sftp -b - ops@h <<'EOF'\n# the report\nget /out/a.csv a.csv\nEOF"),
    ("sftp -b put.txt ops@h", "sftp -b get.txt ops@h"),
    ("sftp -b missing.txt ops@h", None),
    ("sftp -b missing.txt ops@h:/out/a.csv", None),
    ("sftp ops@h", None),
    ("nc db.example.com 80", "nc -l 8080"),
    ("nc -l -e /bin/sh 8080", "nc -z db.example.com 80"),
])
def test_a_look_or_a_download_from_another_computer_is_free(sends: str, reads: str | None, project: Path):
    _judge(sends, reads, project)


@pytest.mark.parametrize("command", ["scp a h:/x", "rsync -a out/ h:/x"])
def test_a_host_of_one_letter_is_a_drive_only_on_windows(command: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert launch_sends(command.split(), env={}) is not None
    monkeypatch.setattr(sys, "platform", "win32")
    assert launch_sends(command.split(), env={}) is None


# ── Databases ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("PGHOST=db.example.com psql mydb -c 'create table t(a int)'", "psql mydb -c 'create table t(a int)'"),
    ("PGSERVICE=prod psql -c 'delete from t'", "PGHOST=/var/run/postgresql psql -c 'delete from t'"),
    ("psql 'dbname=a host=db.example.com' -c 'delete from t'", "psql 'dbname=a user=b' -c 'delete from t'"),
    ("psql \"$DATABASE_URL\" -c 'delete from t'", "psql -v name=\"$NAME\" -d a -c 'delete from t'"),
    ("psql \"$PROD_URL\" -c \"INSERT INTO notes VALUES ('run with host=localhost port=1')\"", "psql"),
    ("mysql -hdb.example.com -uroot -e 'delete from t'", "mysql -u root mydb -e 'create table t(a int)'"),
    ("mysql --login-path=prod app -e 'delete from t'", "mysql app -e 'delete from t'"),
    ("MYSQL_HOST=db.example.com mysql app -e 'delete from t'", "mysqlimport app x.txt"),
    ("pg_restore -h db.example.com -d mydb dump.dump", "pg_restore -d mydb dump.dump"),
    ("pg_restore -d postgresql://u@db.example.com/a x.dump", "pg_restore -h db.example.com x.dump"),
    ("mongorestore --uri mongodb://db.example.com dump/", "mongorestore dump/"),
    ("mongoimport --uri \"$MONGO_URL\" -c b x.json", "mongoimport -d a -c b x.json"),
    ("clickhouse-client -h db.example.com -q 'insert into t values (1)'", "clickhouse-client -q 'insert into t values (1)'"),
    ("snowsql -q 'delete from t'", "snowsql -q 'select 1'"),
])
def test_a_database_program_told_of_no_server_talks_to_this_computer(sends: str, reads: str, project: Path):
    """A program whose server is in a settings file the check doesn't read, such as `snowsql`, asks all the same."""
    _judge(sends, reads, project)


def test_a_server_the_checks_own_environment_names_counts(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PGHOST", "db.example.com")
    _judge("psql -c 'delete from t'", "PGHOST=localhost psql -c 'delete from t'", project)


@pytest.mark.parametrize("sends, reads", [
    ("source .env && psql -c 'delete from t'", "source .venv/bin/activate && psql -c 'delete from t'"),
    ("set -a; . ./.env; psql -c 'delete from t'", "source .env; psql -h localhost -c 'delete from t'"),
    ("export $(cat .env | xargs); psql -c 'delete from t'", "source .env; PGHOST=localhost psql -c 'delete from t'"),
    ("eval \"$(direnv export bash)\"; mysql a -e 'delete from t'", "source .env; mysql a -e 'select 1'"),
    ("doppler run -- psql -c 'delete from t'", "sudo -u postgres psql -c 'delete from t'"),
])
def test_a_start_whose_server_a_secret_file_may_set_is_refused(sends: str, reads: str):
    assert launch_sends(sends, env={}) is not None
    assert launch_sends(reads, env={}) is None


def test_what_sets_servers_is_a_sourced_file_a_made_line_or_a_store_of_secrets():
    assert sets_servers(["source", ".env"]) and sets_servers(["eval", "x"]) and sets_servers((), ["dotenv"])
    assert not sets_servers(["export", "A=b"]) and not sets_servers((), ["sudo", "timeout"])


# ── SQL ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("changes, reads", [
    ("DECLARE @x INT = 1 DELETE FROM t WHERE id=@x", "DECLARE @x INT = 1 SELECT * FROM t WHERE id=@x"),
    ("SET NOCOUNT ON DELETE FROM t", "SET NOCOUNT ON SELECT * FROM t"),
    ("USE app DELETE FROM t", "USE app SELECT 1"),
    ("BEGIN TRAN DELETE FROM t COMMIT", "BEGIN TRAN SELECT 1 COMMIT"),
    ("SELECT 1 DELETE FROM t", "SELECT 1 SELECT 2"),
    ("SELECT * FROM t WHERE x = 'a' UPDATE t SET x = 1", "SELECT * FROM t WHERE x = 'a' FOR UPDATE OF t SKIP LOCKED"),
    ("SELECT id FROM t DELETE FROM t", "SELECT id, delete FROM perms"),
    ("SET NOCOUNT ON EXEC dbo.move_rows 1", "PREPARE q AS DELETE FROM t WHERE id = $1"),
    ("START REPLICA", "START TRANSACTION"),
    ("RESET MASTER", "RESET search_path"),
    ("INSTALL PLUGIN a SONAME 'x'", "INSTALL httpfs"),
    ("PREPARE TRANSACTION 'a'", "PREPARE q FROM 'DELETE FROM t'"),
    ("ATTACH TABLE t", "ATTACH 'a.db' AS a"),
    ("SELECT purge_old_rows()", "SELECT purge_date FROM t"),
    ("SELECT process_orders()", "SELECT count_orders()"),
    ("SELECT create_hypertable('a','t')", "SELECT created_at FROM t"),
    ("SELECT add_job('x','1h')", "SELECT add_tax(price) FROM orders"),
    ("SELECT * FROM add_job('x','1h')", "SELECT * FROM get_jobs('x')"),
    ("SELECT app.send_invoice(id) FROM orders WHERE due < now()", "SELECT id FROM t WHERE send_date > now()"),
    ("SELECT set_price(1, 2)", "SELECT set_bit(b, 1, 1), add_months(d, 1), load_file('/x')"),
    ("SELECT update_total(1)", "SELECT array_remove(a, 1), jsonb_set(b, '{a}', '1'), date_add(c, 1)"),
])
def test_a_statement_is_judged_by_all_it_runs(changes: str, reads: str):
    """T-SQL runs a second statement on the first's line, and a function's name says that it acts."""
    assert not only_reads(changes) and changing_statements(changes, prose=False)
    assert only_reads(reads) and not changing_statements(reads, prose=False)
