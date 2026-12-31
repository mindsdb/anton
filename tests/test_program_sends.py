"""What a step's programs send, read from their words: the command a runner
starts, the text a shell reads, what a program is fed, and the record of the
starts that only read."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.sender_programs import (
    container_command, launch_sends, program_name, shell_commands, started_by, take_apart,
)
from anton.core.utils.write_check import CellWrites, EarlierCell, OutsideSend, find_cell_writes

URL = "https://a.example.com/x"
POST = f"curl -X POST {URL} -d hi"
READ = f"curl -s {URL}"
KEY = "$DS_ACME__TOKEN"
FILES = {
    "send.py": f"import requests\nrequests.post('{URL}', json={{}})\n", "read.py": f"import requests\nprint(requests.get('{URL}').text)\n",
    "send.sh": f"{POST}\n", "read.sh": f"{READ}\n", "bin/tell": f"{POST}\n", "bin/look": f"{READ}\n",
    "send.bat": f"@echo off\r\nset URL={URL}\r\ncurl -X POST %URL% -d hi\r\n", "read.bat": f"@echo off\r\ncurl -s {URL}\r\n",
    "alembic.ini": "[alembic]\nscript_location = migrations\nsqlalchemy.url = sqlite:///dev.db\n",
    "migrations/env.py": "from alembic import context\n",
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _check(code: str, *, project: Path | None = None) -> CellWrites:
    return find_cell_writes(code=code, earlier=(), snapshots=(), swaps=True, scope="outside", project_root=project, guarded=True)


def _run(command: str, project: Path) -> CellWrites:
    return _check(command_cell(command=command, cwd=None, timeout_s=60), project=project)


def _sent(command: str, project: Path) -> OutsideSend:
    (send,) = _run(command, project).sends
    return send


# ── Which program a command starts, and what a shell reads ────────────────

@pytest.mark.parametrize("sends, reads", [
    (f"doppler run -- {POST}", f"doppler run -- {READ}"),
    (f"doppler run -p app -c dev -- {POST}", "doppler run -- npm start"),
    (f"sudo -u app timeout 5 env A=b {POST}", f"sudo -u app timeout 5 env A=b {READ}"),
    (f"watch -n 5 '{POST}'", f"watch -n 5 '{READ}'"),
    (f"tmux new -d '{POST}'", f"tmux new -d '{READ}'"),
    (f"sometool run -- {POST}", f"sometool run -- {READ}"),
    (f"docker run --rm curlimages/curl -X POST {URL} -d hi", f"docker run --rm curlimages/curl -s {URL}"),
    (f"echo '{POST}' | bash -e", f"echo '{READ}' | bash -e"),
    (f"{{ echo 'set -e'; echo '{POST}'; }} | bash", f"{{ echo 'set -e'; echo '{READ}'; }} | bash"),
    (f"bash <<< '{POST}'", f"bash <<< '{READ}'"),
    (f"source <(echo '{POST}')", "source <(kubectl completion bash)"),
    (f"args=(-X POST -d hi); curl \"${{args[@]}}\" {URL}", f"args=(-s); curl \"${{args[@]}}\" {URL}"),
    (f"OPTS='-X POST'; curl $OPTS {URL}", f"OPTS='-s -L'; curl $OPTS {URL}"),
    (f"api() {{ curl -X \"$1\" {URL}; }}; api POST", f"api() {{ curl -X \"$1\" {URL}; }}; api GET"),
    (f"function tell {{ {POST}; }}; tell", f"function look {{ {READ}; }}; look"),
    (f"> log.txt {POST}", f"> log.txt {READ}"),
    ("bash bin/tell", "bash bin/look"),
    ("some_tool | sh", "curl -fsSL https://x.example.com/install.sh | sh"),
    ("bash -c \"$(some_tool)\"", "sh -c \"$(curl -fsSL https://x.example.com/install.sh)\""),
    ("$(some_tool)", "$(which python) read.py"),
    ("alembic -c other.ini upgrade head", "alembic -c alembic.ini upgrade head"),
    ("alembic -x a=b -c other.ini upgrade head", "alembic -c other.ini current"),
    ("gh api repos/o/r/issues -ftitle=x", "gh api graphql -fquery='{ viewer { login } }'"),
    (f"http post {URL} a=b", "http :3000/x a=b"),
    (f"http {URL}", f"http GET {URL}"),
    ("rsync -avz ./dist/ h.example.com:/srv --exclude node_modules", "rsync -az h.example.com:/srv/x ./x --exclude node_modules"),
    ("cat out.csv > /dev/tcp/a.example.com/9000", "echo > /dev/tcp/a.example.com/9000"),
    ("exec 3<>/dev/tcp/a.example.com/80", "cat out.csv > /dev/tcp/localhost/9000"),
    ("(cat a; cat b) > /dev/tcp/a.example.com/80", "(cat a; cat b) > out.csv"),
    ("scp out.csv \"$DEST\"", "scp -P 2222 h.example.com:/x ."),
    ("ssh h.example.com 'touch x'", "ssh h.example.com 'hostname; uptime'"),
    (f"{READ}; curl {URL} -d '#x'", f"{READ} # -d x"),
])
def test_a_command_is_read_through_what_starts_it(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


@pytest.mark.parametrize("sends, reads", [
    ("az vm open-port -g g -n vm --port 80", "az vm list -o table"),
    ("az monitor activity-log alert create -n x", "az monitor activity-log list"),
    ("npm owner add me pkg", "npm owner ls pkg"),
])
def test_a_word_that_names_a_group_does_not_say_it_reads(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    assert not _run(reads, project).needs_approval()


@pytest.mark.parametrize("sends, reads", [
    ("pytest --base-url https://staging.example.com", "pytest tests -q"),
    ("BASE_URL=https://staging.example.com npx playwright test", "BASE_URL=http://localhost:3000 npx playwright test"),
    ("API_URL=https://staging.example.com npm test", "PIP_INDEX_URL=https://pypi.example.com/simple npm test"),
])
def test_a_test_run_asks_when_its_command_names_a_server_elsewhere(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    assert not _run(reads, project).needs_approval()


TUNNEL = "kubectl port-forward svc/x 8080:80 & sleep 1; "


@pytest.mark.parametrize("command, asks", [
    (f"{TUNNEL}curl -s localhost:8080/health", False),
    (f"{TUNNEL}curl -s localhost:8080/health; kill %1", False),
    (f"{TUNNEL}if true\nthen\ncurl -s localhost:8080/health\nfi", False),
    (f"{TUNNEL}curl -X POST localhost:8080/x -d hi", True),
    (f"{TUNNEL}curl -s localhost:8080/health && pytest", True),
    ("kubectl port-forward svc/x 8080:80", True),
])
def test_a_tunnel_is_free_when_all_that_goes_through_it_reads(command: str, asks: bool, project: Path):
    assert _run(command, project).needs_approval() is asks


def test_a_tunnel_a_cell_leaves_open_asks(project: Path):
    code = f"import subprocess\nsubprocess.run({TUNNEL + 'curl -s localhost:8080/health'!r}, shell=True)\n"
    assert _check(code, project=project).needs_approval()


# ── What the card shows ───────────────────────────────────────────────────

@pytest.mark.parametrize("command", [
    "echo 'The build is green' | mail -s Build a@example.com",
    "mail -s Build a@example.com <<< 'The build is green'",
    "mail -s Build a@example.com <<'EOF'\nThe build is green\nEOF",
])
def test_piped_text_is_a_part_of_what_a_program_sends(command: str, project: Path):
    assert [(p.name, p.text.strip(), p.shown) for p in _sent(command, project).parts] == [("its input", "The build is green", True)]


def test_text_a_call_gives_as_input_is_a_part(project: Path):
    code = "import subprocess\nsubprocess.run(['mail', '-s', 'x', 'a@example.com'], input='The build is green', text=True)\n"
    (send,) = _check(code, project=project).sends
    assert [(p.text, p.shown) for p in send.parts] == [("The build is green", True)]


def test_input_the_check_cannot_read_is_named_and_not_shown(project: Path):
    (part,) = _sent("some_tool | mail -s x a@example.com", project).parts
    assert not part.shown and "some_tool" in part.text


def test_a_quoted_argument_that_looks_like_a_redirection_stays(project: Path):
    send = _sent(f"curl {URL} -d '> quoted'", project)
    assert [(p.name, p.text, p.shown) for p in send.parts] == [("-d", "> quoted", True)]
    assert "'> quoted'" in send.target


def test_a_word_the_shell_fills_in_is_not_shown_as_read(project: Path):
    parts = _sent(f"curl -X POST {URL} -d hi $MORE", project).parts
    assert [(p.text, p.shown) for p in parts] == [("hi", True), ("$MORE", False)]


# ── Credentials ───────────────────────────────────────────────────────────

GIVES = "import os, subprocess\n"


@pytest.mark.parametrize("asks, free", [
    (f"echo {KEY} | acme login --stdin", f"echo {KEY} | wc -c"),
    (f"echo {KEY} | openssl s_client -connect a.example.com:443", f"printf {KEY} | openssl base64"),
    (f"docker compose exec web acme --token {KEY}", f"docker run -e PGPASSWORD={KEY} postgres:16 psql -h db.example.com -c 'select 1'"),
    (f"python -m acme --token {KEY}", f"{READ} -H 'A: {KEY}'"),
    (f"export ACME_TOKEN={KEY}; ./acme sync", f"export T={KEY}; {READ} -H \"A: $T\""),
])
def test_an_unknown_program_a_command_hands_a_credential_asks(asks: str, free: str, project: Path):
    assert _run(asks, project).needs_approval()
    assert not _run(free, project).needs_approval()


@pytest.mark.parametrize("code, asks", [
    ("subprocess.run(['acme', '--token', os.environ['DS_X']])", True),
    ("subprocess.run(['acme', 'login'], input=os.environ['DS_X'], text=True)", True),
    ("os.environ['ACME_TOKEN'] = os.environ['DS_X']\nsubprocess.run(['acme', 'sync'])", True),
    ("os.environ.update(ACME_TOKEN=os.environ['DS_X'])\nsubprocess.run(['acme', 'sync'])", True),
    ("os.environ['ACME_TOKEN'] = os.environ['DS_X']\nsubprocess.run(['ls'])", False),
    ("subprocess.run(['gh', 'pr', 'list'], env={**os.environ, 'GH_TOKEN': os.environ['DS_X']})", False),
])
def test_a_credential_a_call_hands_a_program_counts_wherever_it_is(code: str, asks: bool, project: Path):
    assert _check(GIVES + code + "\n", project=project).needs_approval() is asks


def _launch(command: str, project: Path) -> tuple[set[str], tuple[str, ...]]:
    writes = _run(command, project)
    assert not writes.needs_approval()
    (launch,) = [one for one in writes.launches if "sh" in one.programs and "kill" not in one.programs]
    return set(launch.programs), launch.credentials


def test_a_place_whose_every_program_reads_may_hand_the_credential_on(project: Path):
    programs, credentials = _launch(f"bash -c \"{READ} -H 'A: {KEY}'\" | jq .", project)
    assert {"sh", "bash", "curl", "jq"} <= programs and credentials == ("DS_ACME__TOKEN",)


@pytest.mark.parametrize("beside", ["pytest", "./unknown-tool"])
def test_a_place_that_also_starts_a_program_the_check_cannot_judge_hands_on_none(beside: str, project: Path):
    programs, credentials = _launch(f"{READ} -H 'A: {KEY}' && {beside}", project)
    assert "curl" in programs and credentials == ()


def test_a_call_that_sends_leaves_no_launch(project: Path):
    assert _check(f"import subprocess\nsubprocess.run(['curl', '-d', 'hi', '{URL}'])\n", project=project).launches == ()


def test_a_call_whose_program_the_code_picks_leaves_no_launch(project: Path):
    assert _check("import subprocess\nsubprocess.run([tool, 'x'])\n", project=project).launches == ()


# ── Windows ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("word, name", [
    ("curl.exe", "curl"), ("C:\\tools\\CURL.EXE", "curl"), ("C:/tools/curl.exe", "curl"), ("npm.cmd", "npm"), (".venv\\Scripts\\python.exe", "python"),
    ("/usr/bin/python3.12", "python"), ("Invoke-RestMethod", "invoke-restmethod"), ("gradlew.bat", "gradlew"), ("tool.ps1", "tool"), ("Rscript", "Rscript"),
])
def test_a_program_is_named_without_its_folder_and_ending(word: str, name: str):
    assert program_name(word) == name


@pytest.mark.parametrize("sends, reads", [
    ("send.bat", "read.bat"),
    ("cmd /c send.bat", "cmd /c read.bat"),
    (f"cmd /c \"{POST}\"", f"cmd /c \"{READ}\""),
    (f"pwsh -Command \"Invoke-RestMethod -Method Post -Uri {URL} -Body hi\"", f"pwsh -Command \"Invoke-RestMethod {URL}\""),
    (f"powershell -Command \"iwr {URL} -Method PUT\"", f"powershell -Command \"iwr {URL}\""),
    (f"powershell -Command \"Start-Process curl.exe -ArgumentList '-X','POST','{URL}'\"", f"powershell -Command \"Start-Process curl.exe -ArgumentList '-s','{URL}'\""),
])
def test_windows_shells_are_read(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


@pytest.mark.parametrize("command, asks", [
    ("python scripts\\send.py", True), ("python scripts\\read.py", False), (f"C:\\tools\\curl.exe -X POST {URL}", True), (f"C:\\tools\\curl.exe -s {URL}", False),
    (f"set U={URL} & curl -X POST %U%", True), ("dir scripts & type read.bat", False),
])
def test_a_line_for_windows_own_shell_keeps_its_backslashes(command: str, asks: bool, project: Path, monkeypatch: pytest.MonkeyPatch):
    (project / "scripts").mkdir()
    for name in ("send.py", "read.py"):
        (project / "scripts" / name).write_text(FILES[name])
    code = f"import subprocess\nsubprocess.run({command!r}, shell=True)\n"
    monkeypatch.setattr(sys, "platform", "win32")
    assert _check(code, project=project).needs_approval() is asks


# ── The reader ────────────────────────────────────────────────────────────

def test_a_here_document_and_a_quoted_command_keep_their_quotes_apart():
    apart = take_apart("gh pr create --body \"$(cat <<'EOF'\ndon't (do) `this`\nEOF\n)\" --title x # it's\nls")
    assert [one.words for one in shell_commands(apart)] == [["gh", "pr", "create", "--body", "${SUBSTITUTED_0}", "--title", "x"], ["ls"]]


def test_a_test_in_double_brackets_starts_no_command():
    assert [one.words for one in shell_commands(take_apart("if [[ -f x && $a > 3 ]]; then ls; fi"))] == [["if", "true"], ["then", "ls"], ["fi"]]


def test_a_runner_gives_the_program_it_starts():
    started = started_by(["A=b", "sudo", "-u", "app", "npx", "--yes", "wrangler@3", "whoami"])
    assert started.words == ["wrangler", "whoami"] and started.settings == {"A": "b"} and started.through == ("sudo", "npx")
    assert container_command("docker", ["compose", "run", "--rm", "-e", "A=b", "web", "pytest", "-q"]) == ["pytest", "-q"]


# ── A program about to start ──────────────────────────────────────────────

@pytest.mark.parametrize("command, env, says", [
    (POST, {}, "curl POST"),
    (["curl", "-d", "hi", URL], {}, "curl POST"),
    (["/bin/sh", "-c", POST], {}, "curl POST"),
    (["doppler", "run", "--", "curl", "-d", "hi", URL], {}, "curl POST"),
    (["bash", "send.sh"], {}, "curl POST"),
    ("cat out.csv > /dev/tcp/a.example.com/9000", {}, "a shell's own connection"),
    (READ, {}, None),
    ("ls -la | wc -l", {}, None),
    (["./unknown-tool", "--all"], {}, None),
    (["psql", "-c", "update t set a = 1"], {"PGHOST": "localhost"}, None),
    (["psql", "-c", "update t set a = 1"], {"PGHOST": "db.example.com"}, "psql SQL"),
    (["psql", "-h", "db.example.com", "-c", "select 1"], {}, None),
])
def test_a_start_is_judged_by_its_own_words(command: str | list[str], env: dict[str, str], says: str | None):
    assert launch_sends(command, env=env, read_file=FILES.get) == says


def test_an_address_the_step_already_had_says_nothing_about_a_test_run(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SITE_URL", "https://site.example.com")
    assert launch_sends(["pytest"], env={"SITE_URL": "https://site.example.com"}) is None
    assert launch_sends(["pytest"], env={"SITE_URL": "https://staging.example.com"}) is not None


def test_a_start_is_judged_in_well_under_a_millisecond():
    commands = [["git", "status"], ["ls", "-la"], ["python", "-m", "pytest"], ["curl", "-s", URL], "npm run build && ls", ["gh", "pr", "list"]]
    for command in commands:
        launch_sends(command, env={})
    began = time.perf_counter()
    for _ in range(100):
        for command in commands:
            launch_sends(command, env={})
    assert (time.perf_counter() - began) / (100 * len(commands)) < 0.001


@pytest.mark.parametrize("text", [
    "$(" * 20_000, "`" * 40_001, "<<A\n" * 10_000, "[[ a " * 10_000, "f() { " * 10_000, "'" * 40_001, "${a" * 15_000, "$((" * 15_000,
    "a=(" * 15_000, "{ " * 20_000, "( " * 20_000, "x | " * 10_000, "\\" * 40_001, "f() { ls; }; f; " * 1_000, "echo a > b; " * 5_000,
    "".join(f"g{at}() {{ ls; }}\ng{at}\n" for at in range(1_000)),
    "f() {\n" + "echo a > b\n" * 2_000 + "}\n" + "f\n" * 300, "(cd a; ls)\n" * 5_000, "cd a & ls & " * 5_000, "case x in a) " * 5_000,
    "for a in 1 2 3; do echo $a; done\n" * 2_000, "for a in 1 2 3; do echo $a; " * 3_000, "for a in " + "{a," * 20_000 + "; do echo $a; done",
    "".join(f"for a{at} in 1 2 3 4 5 6 7 8; do " for at in range(8)) + "ls $a7" + "; done" * 8, "<(ls " * 10_000, "$(pwd)" * 5_000,
], ids=lambda text: text[:12])
def test_a_long_script_is_read_in_linear_time(text: str, project: Path):
    began = time.perf_counter()
    shell_commands(take_apart(text))
    launch_sends(text, env={})
    _run(text, project)
    assert time.perf_counter() - began < 6


# ── Message queues, and the services a cluster keeps its settings in ──────

@pytest.mark.parametrize("sends, reads", [
    ("kcat -P -b k.example.com:9093 -t orders -l rows.jsonl", "kcat -C -b k.example.com:9093 -t orders"),
    ("kcat -P -b k.example.com:9093 -t orders", "kcat -P -b localhost:9092 -t orders"),
    ("kafka-topics.sh --bootstrap-server k.example.com:9098 --create --topic t", "kafka-topics.sh --bootstrap-server k.example.com:9098 --list"),
    ("kafka-console-producer --bootstrap-server k.example.com:9098 --topic t", "kafka-topics --bootstrap-server 127.0.0.1:9092 --create --topic t"),
    ("rpk topic produce orders", "rpk topic list"), ("nats pub orders.new hello", "nats sub orders.new"),
    ("vault kv put secret/x a=1", "vault kv get secret/x"), ("consul kv put a b", "consul kv get a"),
    ("consul kv put a b", "consul kv put -http-addr=http://127.0.0.1:8500 a b"), ("etcdctl put a b", "etcdctl get a"),
    ("temporal workflow start --type X", "temporal workflow list"), ("rabbitmqadmin publish routing_key=a payload=b", "rabbitmqadmin list queues"),
    ("skopeo copy docker://a/b docker://c/d", "skopeo inspect docker://a/b"), ("oc apply -f a.yaml", "oc get pods"),
])
def test_a_queue_or_a_cluster_program_asks_unless_it_reads(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    assert not _run(reads, project).needs_approval()


@pytest.mark.parametrize("sends, reads", [
    ("pg_dump $OLD -t plans | psql postgresql://a@db.example.com/b -q", "pg_dump $OLD -t plans | psql postgresql://a@localhost/b -q"),
    ("psql postgresql://a@db.example.com/b -qAtc 'delete from t'", "psql postgresql://a@db.example.com/b -qAtc 'select 1'"),
    ("psql $U -c \"\\copy (\n  DELETE FROM t RETURNING *\n) TO 'x.csv'\"", "psql $U -c \"\\copy (\n  SELECT max(a) FROM t\n) TO 'x.csv' CSV HEADER\""),
    ("snowsql -c work -q 'DELETE FROM a.b'", "snowsql -c work -q 'SHOW TABLES IN SCHEMA a.b; SELECT 1'"),
    ("twine upload dist/a.whl", "twine upload --repository-url http://localhost:8081 -u x -p x dist/a.whl"),
    ("npm publish", "npm publish --registry http://localhost:4873"),
    (f"x=$(( ($({POST}) + 1) * 2 ))", "x=$(( ($(date +%s) - 3600) * 1000 ))"),
    ("hyperfine --warmup 3 'python send.py'", "hyperfine --warmup 3 'python read.py'"),
])
def test_the_words_that_name_a_query_a_place_or_a_number_are_read_as_such(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    assert not _run(reads, project).needs_approval()


@pytest.mark.parametrize("words, asks", [("'issue', 'close', '1'", True), ("'issue', 'list'", False)])
@pytest.mark.parametrize("start", [
    "from concurrent.futures import ThreadPoolExecutor\nwith ThreadPoolExecutor() as pool:\n    pool.submit(subprocess.run, ['gh', {words}])\n",
    "import asyncio\ncmd = ['gh', {words}]\nawait asyncio.create_subprocess_exec(*cmd)\n",
    "import threading\nthreading.Thread(target=subprocess.run, args=(['gh', {words}],)).start()\n",
])
def test_a_program_a_pool_a_thread_or_a_loop_starts_is_read(start: str, words: str, asks: bool, project: Path):
    assert _check("import subprocess\n" + start.replace("{words}", words), project=project).needs_approval() is asks


@pytest.mark.parametrize("rest", ["cwd='npm run x'", "env={'A': 'pytest'}"])
def test_a_tool_named_beside_a_command_the_check_cannot_read_clears_nothing(rest: str, project: Path):
    assert _check(f"import subprocess\nsubprocess.run(pick(), {rest})\n", project=project).unchecked


# ── A script's own functions ──────────────────────────────────────────────

SEND, LOOK = f"send() {{ {POST}; }}\n", f"look() {{ {READ}; }}\n"
API = f"api() {{ local out; out=$(curl -s -X \"$1\" {URL}); echo \"$out\"; }}\n"
RETRY = "retry() { for i in 1 2 3; do \"$@\" && return 0; sleep 2; done; return 1; }\n"
RUNNER = f"{SEND}{LOOK}usage() {{ echo \"Usage: $0 {{send|look}}\"; }}\nif [ $# -lt 1 ]; then usage; exit 1; fi\n\"$@\"\n"


@pytest.mark.parametrize("times", [1, 30, 31, 61, 100])
def test_each_call_of_a_function_is_on_the_card(times: int, project: Path):
    post = f"post() {{ curl -s -X POST {URL} -d \"$1\"; }}\n"
    sends = _run(post + "\n".join(f"post {at}" for at in range(times)), project).sends
    assert len(sends) == times and not any(s.note for s in sends)
    assert not _run(post.replace("-X POST", "-G") + "\n".join(f"post {at}" for at in range(times)), project).needs_approval()


def test_a_script_that_calls_its_functions_past_the_limit_asks(project: Path):
    (send,) = _run("log() { echo \"$1\"; }\n" + "log a\n" * 500 + POST, project).sends[:1]
    assert "too often" in send.note


@pytest.mark.parametrize("sends, reads", [
    # What a function substitutes runs again at each call, with that call's words.
    (f"{API}api GET; api POST", f"{API}api GET; api HEAD"),
    # The word the shell filled in names the function.
    (f"{SEND}run() {{ echo \"== $1\"; \"$@\"; }}\nrun send", f"{LOOK}run() {{ echo \"== $1\"; \"$@\"; }}\nrun look"),
    (f"{SEND}f=send; $f a", f"{LOOK}f=look; $f a"),
    ("bash run.sh send", "bash run.sh look"),
    # A helper named after a runner is the script's own.
    (f"{RETRY}retry npm publish", f"{RETRY}retry npm test"),
    (f"retry {POST}", f"retry {READ}"), (f"retry 3 {POST}", f"retry 3 {READ}"), ("retry -t 4 gh issue close 5", "retry -t 4 gh issue list"),
    # Only what the script calls runs.
    (f"{SEND}ls; send", f"{SEND}ls"), (f"{SEND}if ls; then send; fi", f"{SEND}echo send"), (f"send() ({POST})\nsend", f"send() ({POST})\nls"),
    (f"function send {{ {POST}; }}\nsend", f"function send {{ {POST}; }}\nls"), (f"{SEND}trap send EXIT; ls", f"{SEND}trap look EXIT; ls"),
    ("source lib.sh; send", "source lib.sh; look"),
    # A program that a variable names may be any of them.
    (f"{SEND}$STEP", f"{SEND}echo $STEP"), (f"{SEND}eval \"$STEP\"", f"{SEND}eval 'ls'"),
    # What a function changes stays changed.
    ("f() { cd bin; }; f; python send.py; python ../send.py", "f() { cd lib; }; f; python send.py"),
    (f"init() {{ {SEND}}}\ninit; send", f"init() {{ {SEND}}}\ninit; ls"),
])
def test_a_script_runs_the_functions_it_calls(sends: str, reads: str, project: Path):
    _write(project, {"run.sh": RUNNER, "lib.sh": f"{SEND}{LOOK}", "lib/send.py": "print(1)\n"})
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


def test_the_functions_of_a_script_are_told_from_its_commands():
    functions: dict[str, str] = {}
    script = "a() { ls; }\nfunction b { (pwd); }\nc() (date)\na() { id; }\ncase $1 in\n (x|y) a;;\n *) b;;\nesac"
    commands = shell_commands(take_apart(script), functions=functions)
    assert [one.words for one in commands] == [["case", "$1", "in"], ["a"], ["b"], ["esac"]]
    assert {name: " ".join(body.split()) for name, body in functions.items()} == {"a": "ls; id;", "b": "(pwd);", "c": "(date)"}


# ── Subshells and folders ─────────────────────────────────────────────────

#: A project whose root and folders hold files of the same names, only some of which send.
SAME_NAMES = {
    "package.json": '{"scripts": {"sync": "tsc -b", "tell": "python send.py"}}', "svc/package.json": '{"scripts": {"sync": "node push.js", "tell": "tsc"}}',
    "push.js": "console.log(1)\n", "svc/push.js": f"fetch('{URL}', {{method: 'POST', body: 'a'}})\n", "Makefile": "sync:\n\techo hi\n",
    "svc/Makefile": f"sync:\n\t{POST}\n", "run.sh": "ls\n", "svc/run.sh": f"{POST}\n", "main.py": "print(1)\n", "svc/main.py": FILES["send.py"],
    "svc/send.py": "print(1)\n", "svc/only.py": "print(1)\n", "svc/t/only.py": "print(1)\n", "web/main.py": "print(1)\n",
    "web/push.js": "console.log(2)\n", "web/run.sh": "ls\n",
}


def _write(project: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(text)


@pytest.mark.parametrize("sends, reads", [
    ("(cd svc && ls); python send.py", "(cd svc && ls; python send.py)"), ("(cd svc && npm ci)\nnpm run tell", "cd svc && npm ci\nnpm run tell"),
    ("x=$(cd svc && ls); python send.py", "{ cd svc; ls; }; python send.py"), ("cd svc | cat; python send.py", "cd svc && ls | cat; python send.py"),
    ("cd svc && ls & python send.py", "cd svc && ls; python send.py &"), ("bash -c 'cd svc'; python send.py", "bash -c 'cd svc; python send.py'"),
    ("cd svc; cd ..; python send.py", "cd svc; cd ..; python main.py"), ("cd svc; cd -; python send.py", "cd svc; cd -; python main.py"),
    ("pushd svc; popd; python send.py", "pushd svc; python send.py; popd; python main.py"),
    ("if ls; then (cd svc; ls); fi; python send.py", "if cd svc; then python send.py; fi"),
])
def test_what_a_subshell_changes_ends_with_it(sends: str, reads: str, project: Path):
    _write(project, SAME_NAMES)
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


PROGRAMS = ["npm run sync", "make sync", "node push.js", "bash run.sh", "python main.py"]


@pytest.mark.parametrize("words", PROGRAMS)
@pytest.mark.parametrize("command", [
    "cd \"$PWD/svc\" && {words}", "cd \"$(git rev-parse --show-toplevel)/svc\" && {words}", "R=$(pwd); cd web; cd $R/svc; {words}",
    "for d in */; do (cd \"$d\" && {words}); done", "for d in web svc; do pushd $d; {words}; popd; done", "bash svc/go.sh {words}",
])
def test_a_command_is_read_in_the_folder_it_runs_in(command: str, words: str, project: Path):
    _write(project, SAME_NAMES | {"svc/go.sh": "H=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\ncd \"$(dirname \"$H\")\"\ncd svc\n\"$@\"\n"})
    assert _run(command.replace("{words}", words), project).needs_approval()
    assert not _run(words, project).needs_approval()


@pytest.mark.parametrize("words", PROGRAMS)
@pytest.mark.parametrize("start", [
    "root = Path('svc')\nsubprocess.run({words}, cwd=root)", "subprocess.run({words}, cwd=Path.cwd() / 'svc')",
    "subprocess.run({words}, cwd=os.path.join(os.getcwd(), 'svc'))", "os.chdir('svc')\nsubprocess.run({words})",
    "for at in ['web', 'svc']:\n    subprocess.run({words}, cwd=at)", "def run(words, cwd='.'):\n    subprocess.run(words, cwd=cwd)\nrun({words}, cwd='svc')",
    "def run(words, cwd=None):\n    subprocess.run(words, cwd=cwd or '.')\nrun({words}, cwd='svc')",
    "def run(words, **more):\n    subprocess.run(words, **more)\nrun({words}, cwd='svc')",
])
def test_a_program_is_read_in_the_folder_a_call_starts_it_in(start: str, words: str, project: Path):
    _write(project, SAME_NAMES)
    code = "import os, subprocess\nfrom pathlib import Path\n" + start.replace("{words}", str(words.split()))
    assert _check(code, project=project).needs_approval()
    here = code.replace("'svc'", "'.'")
    assert not _check(here, project=project).needs_approval()


def test_a_folder_changed_in_an_earlier_step_holds(project: Path):
    _write(project, SAME_NAMES)
    for words, asks in ((["python", "main.py"], True), (["python", "send.py"], False)):
        found = find_cell_writes(code=f"import subprocess\nsubprocess.run({words})\n", earlier=(EarlierCell(code="import os\nos.chdir('svc')\n"),),
                                 snapshots=(), swaps=True, scope="outside", project_root=project, guarded=True)
        assert found.needs_approval() is asks


@pytest.mark.parametrize("folder", ["root", "str(root)", "root / 't'", "Path.cwd() / 'svc'", "os.path.join('svc', 't')", "root.resolve()"])
def test_a_script_that_reads_is_found_in_the_folder_a_call_names(folder: str, project: Path):
    _write(project, SAME_NAMES)
    code = f"import os, subprocess\nfrom pathlib import Path\nroot = Path('svc')\nsubprocess.run(['python', 'only.py'], cwd={folder})\n"
    assert not _check(code, project=project).needs_approval()


@pytest.mark.parametrize("command", ["cd \"$DIR\" && python main.py", "cd \"$DIR\"; cd ..; python main.py"])
def test_a_script_in_a_folder_the_check_cannot_tell_asks(command: str, project: Path):
    _write(project, SAME_NAMES)
    assert _sent(command, project).note == "The check can't tell which folder it runs in."
    assert not _run(command.replace("python main.py", "ls && git status && pytest -q"), project).needs_approval()


def test_a_call_from_a_folder_the_check_cannot_tell_is_not_cleared_by_another_folders_file(project: Path):
    _write(project, SAME_NAMES)
    found = _check("import subprocess\nsubprocess.run(['python', 'main.py'], cwd=pick())\n", project=project)
    assert [s.note for s in found.sends] == ["The check can't tell which folder it runs in."] and not found.launches
    assert not _check("import subprocess\nsubprocess.run(['git', 'status'], cwd=pick())\n", project=project).needs_approval()


def test_a_sourced_file_is_found_in_a_folder_whose_name_has_a_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "my app"
    script = "here=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nsource \"$here/lib.sh\"\n"
    _write(project, {"bin/lib.sh": f"{SEND}{LOOK}", "bin/a.sh": f"{script}send\n", "bin/b.sh": f"{script}look\n"})
    monkeypatch.chdir(project)
    assert _run("bash bin/a.sh", project).needs_approval()
    assert not _run("bash bin/b.sh", project).needs_approval()


# ── Loops ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("for f in read.py send.py; do python $f; done", "for f in read.py jobs/a.py; do python $f; done"),
    ("for f in *.py; do python \"$f\"; done", "for f in jobs/*.py; do python \"$f\"; done"),
    ("make bad", "make good"), (f"for m in GET POST; do curl -X $m {URL}; done", f"for m in GET HEAD; do curl -X $m {URL}; done"),
    ("for f in $(cat list); do python $f; done", "for f in $(cat list); do echo $f; done"),
    ("for f in read.py; do f=send.py; python $f; done", "for f in read.py; do ls; python $f; done"),
    ("for f in read.py; do ls; done; python send.py", "for f in send.py; do echo $f; done; python read.py"),
    ("for a in jobs .; do for b in a send; do python $a/$b.py; done; done", "for a in jobs; do for b in a b; do python $a/$b.py; done; done"),
    ("f() { for x in \"$@\"; do python $x; done; }; f read.py send.py", "f() { for x in \"$@\"; do python $x; done; }; f read.py jobs/a.py"),
    ("echo \"import requests; requests.post('" + URL + "')\" > jobs/c.py; for f in jobs/*.py; do python $f; done",
     "echo 'print(1)' > jobs/c.py; for f in jobs/*.py; do python $f; done"),
])
def test_a_loop_is_read_once_for_each_word_it_goes_through(sends: str, reads: str, project: Path):
    loop = "\tfor f in $(FILES); do python $$f; done\n"
    _write(project, {"jobs/a.py": "print(1)\n", "jobs/b.py": "print(2)\n",
                     "Makefile": f"good: FILES = read.py jobs/a.py\ngood:\n{loop}\nbad: FILES = read.py send.py\nbad:\n{loop}"})
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


@pytest.mark.parametrize("words", ["make -C $d {}", "(cd $d && make {})", "python $d/{}.py"])
def test_a_folder_of_a_loop_without_the_task_says_nothing_where_another_has_it(words: str, project: Path):
    for name, text in {"b/Makefile": f"show:\n\techo hi\ntell:\n\t{POST}\n", "b/show.py": "print(1)\n", "b/tell.py": FILES["send.py"], "a/x.txt": "", "../none/a/x.txt": ""}.items():
        (project / "pk" / name).parent.mkdir(parents=True, exist_ok=True)
        (project / "pk" / name).write_text(text)
    loop = f"for d in pk/*; do {words}; done"
    assert not _run(loop.format("show"), project).needs_approval()
    assert _run(loop.format("tell"), project).needs_approval()
    assert _run(loop.format("show").replace("pk/*", "none/*"), project).needs_approval()


def _targets(code: str, project: Path) -> list[str]:
    return [send.target for send in _check(f"import subprocess\n{code}\n", project=project).sends]


def test_a_card_has_one_line_for_each_pass_of_a_loop(project: Path):
    pairs = "[('a/x', 'Fix A'), ('a/y', 'Fix B')]"
    issues = ["gh issue create --repo a/x --title 'Fix A'", "gh issue create --repo a/y --title 'Fix B'"]
    start = "subprocess.run(['gh', 'issue', 'create', '--repo', repo, '--title', title])"
    assert _targets(f"for repo, title in {pairs}:\n    {start}", project) == issues
    assert _targets(f"def file(repo, title):\n    {start}\nfile('a/x', 'Fix A')\nfile('a/y', 'Fix B')", project) == issues
    assert _targets("for k in ['a.csv', 'b.csv']:\n    subprocess.run(['aws', 's3', 'cp', f'data/{k}', f's3://b/x/{k}'])", project) == [
        "aws s3 cp data/a.csv s3://b/x/a.csv", "aws s3 cp data/b.csv s3://b/x/b.csv"]


def test_words_that_vary_on_their_own_are_not_paired_on_the_card(project: Path):
    code = "a = 'x' if one else 'y'\nb = 'p' if two else 'q'\nsubprocess.run(['gh', 'issue', 'create', '--repo', a, '--title', b])"
    assert _targets(code, project) == ["gh issue create --repo x --title '{...}'", "gh issue create --repo y --title '{...}'"]


@pytest.mark.parametrize("pairs, asks", [
    ("[('issue', 'list'), ('pr', 'view')]", False), ("[('issue', 'list'), ('issue', 'close')]", True), ("zip(['issue', 'pr'], ['list', 'view'])", False),
    ("{'issue': 'close'}.items()", True), ("{'issue': 'list'}.items()", False), ("[('issue', 'list'), pick()]", True),
])
def test_a_loop_over_pairs_is_judged_by_the_pairs_it_holds(pairs: str, asks: bool, project: Path):
    assert bool(_targets(f"for a, b in {pairs}:\n    subprocess.run(['gh', a, b])", project)) is asks


# ── Code and SQL that a program is handed ─────────────────────────────────

TWO_WRITES = "INSERT INTO a VALUES (1);\nUPDATE a SET b = 2;\n"


@pytest.mark.parametrize("before", ["", "cd db && ", "mkdir -p m; rm -f x; ", "sleep 2; date; ", "pytest -q; "])
def test_sql_in_a_command_is_judged_by_the_program_that_takes_it(before: str, project: Path):
    here, there = (_run(f"{before}psql -h {host} -d dev <<'SQL' | tee o.txt\n{TWO_WRITES}SQL", project) for host in ("localhost", "db.example.com"))
    assert not here.needs_approval()
    assert len(there.sends) == 1 and not there.sql
    assert not _run(f"{before}cat > m.sql <<'SQL'\n{TWO_WRITES}SQL", project).needs_approval()


def test_sql_for_a_program_the_check_does_not_know_still_asks(project: Path):
    code = "import subprocess\nsubprocess.run([tool, '-c', 'INSERT INTO a VALUES (1); UPDATE a SET b = 2'])\n"
    assert _check(code, project=project).needs_approval()
    assert _run("./my-db-tool <<'E'\nINSERT INTO a VALUES (1);\nUPDATE a SET b = 2;\nE", project).needs_approval()


@pytest.mark.parametrize("start, sends, reads", [
    ("def sh(cmd):\n    return subprocess.run(['bash', '-c', cmd])\nsh({text})", "gh issue close 5", "git log --oneline -5"),
    ("def sh(cmd):\n    return subprocess.run(['bash', '-o', 'pipefail', '-c', cmd])\nsh({text})", f"{POST} | wc -l", "ls | wc -l"),
    ("script = {text}\nsubprocess.run(['bash', '-lc', script])", f"set -e\n{POST}", "set -e\npytest -q"),
    ("d = pick()\nsubprocess.run(['bash', '-c', f'cd {d} && ' + {text}])", "gh issue close 5", "ls"),
    ("code = {text}\nsubprocess.run([sys.executable, '-c', code])", f"import requests; requests.post('{URL}')", "import sys; print(sys.version)"),
    ("def q(sql):\n    return subprocess.run(['psql', os.environ['DATABASE_URL'], '-At', '-c', sql])\nq({text})", "delete from t", "select count(*) from t"),
])
def test_code_handed_over_through_a_name_is_read(start: str, sends: str, reads: str, project: Path):
    code = "import os, subprocess, sys\n" + start
    asks = _check(code.replace("{text}", repr(sends)), project=project)
    assert asks.sends and not asks.unchecked
    quiet = _check(code.replace("{text}", repr(reads)), project=project)
    assert not quiet.needs_approval(), quiet.sends


@pytest.mark.parametrize("words", ["['bash', '-c', pick()]", "[sys.executable, '-c', input()]"])
def test_code_the_step_only_has_as_it_runs_covers_the_step(words: str, project: Path):
    assert _check(f"import subprocess, sys\nsubprocess.run({words})\n", project=project).unchecked


@pytest.mark.parametrize("sends, reads", [
    ("f'https://a.example.com/x/{key}'", "f'http://localhost:8000/x/{key}'"), ("f'http://{key}/x'", "f'http://localhost:{key}/x'"),
    ("FAR + f'/x/{key}'", "HERE + f'/x/{key}'"), ("f'{FAR}/x/{key}'", "f'{HERE}/x/{key}'"), ("f'http://localhost{key}/x'", "url"),
])
def test_a_word_keeps_the_part_that_the_code_writes_out(sends: str, reads: str, project: Path):
    code = ("import subprocess\nkey = pick()\nFAR, HERE = 'https://a.example.com', 'http://localhost:8000'\n"
            "url = f'http://127.0.0.1:{key}/x'\nsubprocess.run(['curl', '-X', 'PUT', {url}, '-d', '{}'])\n")
    assert _check(code.replace("{url}", sends), project=project).needs_approval()
    quiet = _check(code.replace("{url}", reads), project=project)
    assert not quiet.needs_approval(), quiet.sends


def test_a_card_shows_what_is_known_of_a_word_and_none_of_the_checks_own_marks(project: Path):
    (send,) = _check(f"import subprocess\nkey = pick()\nsubprocess.run(['curl', '-X', 'PUT', f'{URL}/{{key}}', '-d', key])\n", project=project).sends
    assert send.target == f"curl -X PUT '{URL}/{{...}}' -d '{{...}}'"
    piped = _sent(f"jq '.items[0]' a.json | curl -d @- {URL}", project)
    texts = [text for one in (send, piped) for part in one.parts for text in (part.name, part.text)]
    assert not [text for text in texts if any(ord(c) < 32 and c not in "\n\t" or c in "`\ue000\ue001" for c in text)]
    assert [part.text for part in piped.parts] == ["what \"jq '.items[0]' a.json\" prints"]


# ── A command that reaches a call through a helper ────────────────────────

UNPACKS = "def run(item):\n    name, cmd = item\n    return subprocess.run(cmd, shell=True)\n"
TAKES = "def run(cmd):\n    return subprocess.run(cmd, shell=True)\n"
CALLED = "class Sh:\n    def __call__(self, cmd):\n        return subprocess.run(cmd, shell=True)\nsh = Sh()\n"


@pytest.mark.parametrize("start", [
    f"{UNPACKS}pool.map(run, {{'a': 'ls', 'b': '{{cmd}}'}}.items())", f"{UNPACKS}run(('a', '{{cmd}}'))",
    f"{TAKES}pool.map(run, ['ls', '{{cmd}}'])", f"{TAKES}pool.submit(run, '{{cmd}}')", f"{TAKES}pool.submit(run, cmd='{{cmd}}')",
    f"{TAKES}for one in ['ls', '{{cmd}}']:\n    pool.submit(run, one)",
    "for step in [{'name': 'a', 'cmd': 'ls'}, {'name': 'b', 'cmd': '{cmd}'}]:\n    subprocess.run(step['cmd'], shell=True)",
    f"{CALLED}sh('ls')\nsh('{{cmd}}')", f"{CALLED.replace('__call__', 'run')}sh.run('ls')\nsh.run('{{cmd}}')",
])
def test_a_command_is_followed_through_the_helper_that_runs_it(start: str, project: Path):
    code = "import subprocess\nfrom concurrent.futures import ThreadPoolExecutor\npool = ThreadPoolExecutor()\n" + start
    asks = _check(code.replace("{cmd}", "gh issue close 5"), project=project)
    assert [s.target for s in asks.sends] == ["gh issue close 5"] and not asks.unchecked
    assert not _check(code.replace("{cmd}", "ruff check src"), project=project).needs_approval()


@pytest.mark.parametrize("start", [
    f"{TAKES}pool.map(run, pick())", f"{TAKES}run('ls')\npool.map(run, pick())", f"{TAKES}run('ls')\nhand_on(run)", f"{CALLED}sh('ls')\npool.map(sh, pick())", f"{CALLED}sh('ls')\nOther = Sh\nOther()(pick())",
    f"{CALLED}class More(Sh): pass\nsh('ls')\nMore()(pick())", f"{CALLED.replace('__call__', 'run')}sh.run('ls')\npool.map(sh.run, pick())",
])
def test_a_helper_with_a_caller_the_check_cannot_read_covers_the_step(start: str, project: Path):
    code = "import subprocess\nfrom concurrent.futures import ThreadPoolExecutor\npool = ThreadPoolExecutor()\n" + start
    assert _check(code, project=project).unchecked


# ── Clusters, and modules too long to read ────────────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("kubectl apply -f x.yaml; kind create cluster", "kind create cluster; kubectl apply -f x.yaml"),
    ("helm upgrade a b; kind create cluster", "kind create cluster; helm upgrade a b"),
    ("kind create cluster; kubectl config use-context work; kubectl apply -f x.yaml",
     "kind create cluster; kubectl config use-context kind-kind; kubectl apply -f x.yaml"),
    ("kind create cluster; kubectx work; kubectl apply -f x.yaml", "kind create cluster; kubectx kind-kind; kubectl apply -f x.yaml"),
])
def test_a_local_cluster_frees_what_acts_on_it(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    assert not _run(reads, project).needs_approval()


def test_a_module_too_long_to_read_asks_as_its_file_does(project: Path):
    _write(project, {"a/long.py": f"{FILES['send.py']}#{'x' * 1_050_000}\n", "a/short.py": "print(1)\n"})
    for command in ("python -m a.long", "python a/long.py"):
        assert _sent(command, project).note == "The check can't read the script it runs."
    assert not _run("python -m a.short", project).needs_approval()
    assert not _run("python -m pytest", project).needs_approval()


# ── A database's server that the check can't read ─────────────────────────

@pytest.mark.parametrize("sends, reads", [
    ("source .env && psql -c 'delete from t'", "source .venv/bin/activate && psql -c 'delete from t'"),
    ("export $(cat .env | xargs); psql -c 'delete from t'", "export PGHOST=localhost; psql -c 'delete from t'"),
    ("doppler run -- psql -c 'delete from t'", "psql -c 'delete from t'"), ("eval \"$(cat .env)\"; createdb app", "createdb app"),
    ("source .env; psql -c 'delete from t'", "source .env; export PGHOST=localhost; psql -c 'delete from t'"),
    ("source .env; (ls); psql -c 'delete from t'", "(source .env; ls); psql -c 'delete from t'"),
])
def test_a_database_program_is_here_unless_something_else_may_name_its_server(sends: str, reads: str, project: Path):
    assert _run(sends, project).needs_approval()
    quiet = _run(reads, project)
    assert not quiet.needs_approval(), quiet.sends


@pytest.mark.parametrize("source", [
    "here=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nsource \"$here/lib.sh\"\n", "HERE=$(dirname \"$0\")\n. $HERE/lib.sh\n",
    "source \"$(dirname \"$0\")/lib.sh\"\n",
])
def test_a_file_sourced_through_a_variable_hands_over_its_functions(source: str, project: Path):
    _write(project, {"bin/lib.sh": f"{SEND}{LOOK}source \"$(dirname \"$0\")/a.sh\"\n", "bin/a.sh": f"{source}\"$1\"\n"})
    assert _run("bash bin/a.sh send", project).needs_approval()
    _write(project, {"bin/lib.sh": f"{SEND}{LOOK}", "bin/b.sh": f"{source}look\n"})
    assert not _run("bash bin/b.sh", project).needs_approval()
    assert _run(f"bash bin/b.sh; {POST}", project).needs_approval()


def test_a_request_function_handed_to_other_code_asks(project: Path):
    code = f"import requests\ndef ask(verb):\n    return requests.request(verb, '{URL}')\nask('GET')\n"
    assert not _check(code, project=project).needs_approval()
    assert _check(code + "hand_on(ask)\n", project=project).needs_approval()
