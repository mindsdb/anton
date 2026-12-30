# Mirrored byte-for-byte in mindsdb/cowork, mindsdb/cowork-server, mindsdb/anton,
# and other MindsDB repositories. Change every copy together.
"""Find completed GitHub Actions tests for the exact revision of this PR.

A promotion PR (head staging, base main) may reuse the selected jobs of a push
run of the source workflow whose head commit has the tested merge's tree.

A label event on another same-repository PR may reuse an earlier pull_request
run of the PR workflow that tested the same merge. That workflow sets run-name to
"PR <number> <github.sha> <event.action>[ <label>] | <PR title>". Actions' REST
head_sha names the PR branch tip, so only the title names the tested merge. The
verifier reads the part before the PR title, which no title text can change.

Every refusal writes false outputs, and the caller runs fresh tests.
"""

import argparse
import http.client
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn, Protocol, Self
from urllib.parse import urlencode

SHA = re.compile(r"[0-9a-f]{40}")
FILE = re.compile(r"[A-Za-z0-9_.-]+\.ya?ml")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
# The PR workflow's run title: the PR number, the tested merge, and the event
# action, then the label name on label events, then " | " and the PR title.
TITLE = re.compile(
    r"PR (?P<number>[1-9][0-9]*) (?P<merge>[0-9a-f]{40}) "
    r"(?P<action>opened|reopened|synchronize|labeled|unlabeled)(?P<rest>.*)",
    re.DOTALL,
)
PRODUCER_ACTIONS = frozenset({"opened", "reopened", "synchronize"})
LABEL_ACTIONS = frozenset({"labeled", "unlabeled"})
PENDING = frozenset({"requested", "queued", "in_progress", "waiting", "pending"})
# A publish, image, deploy, or installer job may fail or be canceled after the
# selected test jobs passed. Each selected job still needs its own success.
FINISHED = frozenset({"success", "failure", "cancelled"})
DEFAULT_RUNNER = frozenset({"ubuntu-latest"})
MAX_WAIT_SECONDS = 1800
POLL_SECONDS = 30
QUEUE_GRACE_SECONDS = 120
RETRY_SECONDS = 2
MAX_SOURCE_AGE = timedelta(days=7)
PAGE_SIZE = 100
MAX_PAGES = 5
MAX_RESPONSE_BYTES = 4_000_000
READ_ERRORS = (OSError, http.client.HTTPException, KeyError, TypeError, ValueError)


class Unavailable(Exception):
    """Current evidence cannot authorize reuse; the caller runs fresh tests."""


def require(condition: object, reason: str) -> None:
    """Refuse reuse for `reason` unless `condition` holds.

    It stays positional, like `assert condition, reason`. Every other helper that
    takes more than one argument is keyword-only.
    """
    if not condition:
        raise Unavailable(reason)


def utc_now() -> datetime:
    return datetime.now(UTC)


def mapping(*, value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Unavailable(f"GitHub returned {what} that is not an object.")
    return value


def text(*, data: dict[str, Any], key: str, what: str) -> str:
    value = data.get(key)
    if type(value) is not str:
        raise Unavailable(f"GitHub returned {what} without a string {key}.")
    return value


def optional_text(*, data: dict[str, Any], key: str, what: str) -> str | None:
    return None if data.get(key) is None else text(data=data, key=key, what=what)


def positive(*, data: dict[str, Any], key: str, what: str) -> int:
    value = data.get(key)
    if type(value) is not int or value <= 0:
        raise Unavailable(f"GitHub returned {what} without a positive integer {key}.")
    return value


def items(*, data: dict[str, Any], key: str, what: str) -> list[Any]:
    value = data.get(key)
    if type(value) is not list:
        raise Unavailable(f"GitHub returned {what} without a list {key}.")
    return value


def timestamp(*, data: dict[str, Any], key: str, what: str) -> datetime:
    value = text(data=data, key=key, what=what)
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise Unavailable(f"GitHub returned {what} with an invalid {key}.") from None
    return parsed.replace(tzinfo=UTC)


def full_name(*, data: dict[str, Any], key: str, what: str) -> str:
    owner = mapping(value=data.get(key), what=f"{what} {key}")
    return text(data=owner, key="full_name", what=f"{what} {key}")


def optional_full_name(*, data: dict[str, Any], key: str, what: str) -> str | None:
    """Read a repository that GitHub reports as null once a fork is deleted."""
    if data.get(key) is None:
        return None
    return full_name(data=data, key=key, what=what)


class Api(Protocol):
    def get(self, path: str, **query: str | int) -> object: ...


@dataclass(frozen=True)
class PullRef:
    number: int
    base: str
    base_sha: str
    head: str
    head_sha: str

    @classmethod
    def from_api(cls, value: object) -> Self:
        what = "a run pull request"
        data = mapping(value=value, what=what)
        base = mapping(value=data.get("base"), what=f"{what} base")
        head = mapping(value=data.get("head"), what=f"{what} head")
        return cls(
            number=positive(data=data, key="number", what=what),
            base=text(data=base, key="ref", what=f"{what} base"),
            base_sha=text(data=base, key="sha", what=f"{what} base"),
            head=text(data=head, key="ref", what=f"{what} head"),
            head_sha=text(data=head, key="sha", what=f"{what} head"),
        )


@dataclass(frozen=True)
class Pull:
    repository: str
    number: int
    action: str
    base: str
    head: str
    base_sha: str
    head_sha: str
    merge_sha: str
    run_id: int

    @classmethod
    def from_event(cls, *, env: Mapping[str, str], event: Mapping[str, Any]) -> Self:
        require(env["GITHUB_EVENT_NAME"] == "pull_request", "This event is not a PR.")
        repository = env["GITHUB_REPOSITORY"]
        require(REPOSITORY.fullmatch(repository), "Invalid repository.")
        pr = event["pull_request"]
        number = pr["number"]
        valid = type(number) is int and number > 0 and event["number"] == number
        require(valid, "Invalid PR number.")
        merge_ref = env["GITHUB_REF"] == f"refs/pull/{number}/merge"
        require(merge_ref, "The workflow is not testing the PR merge ref.")
        base, head = pr["base"], pr["head"]
        owners = (event["repository"], base["repo"], head["repo"])
        require(
            all(owner and owner["full_name"] == repository for owner in owners),
            "Forks and unavailable source repositories run fresh tests.",
        )
        merge = env["GITHUB_SHA"]
        shas = (base["sha"], head["sha"], merge)
        require(all(SHA.fullmatch(sha) for sha in shas), "Invalid commit identity.")
        return cls(
            repository=repository,
            number=number,
            action=event["action"],
            base=base["ref"],
            head=head["ref"],
            base_sha=base["sha"],
            head_sha=head["sha"],
            merge_sha=merge,
            run_id=int(env["GITHUB_RUN_ID"]),
        )

    @property
    def promotion(self) -> bool:
        return self.head == "staging" and self.base == "main"

    @property
    def ref(self) -> PullRef:
        return PullRef(
            number=self.number,
            base=self.base,
            base_sha=self.base_sha,
            head=self.head,
            head_sha=self.head_sha,
        )


@dataclass(frozen=True)
class Workflow:
    id: int
    path: str

    @classmethod
    def from_api(cls, value: object) -> Self:
        what = "a workflow"
        data = mapping(value=value, what=what)
        return cls(
            id=positive(data=data, key="id", what=what),
            path=text(data=data, key="path", what=what),
        )


@dataclass(frozen=True)
class Commit:
    sha: str
    parents: tuple[str, ...]
    tree: str

    @classmethod
    def from_api(cls, value: object) -> Self:
        what = "a commit"
        data = mapping(value=value, what=what)
        parents: list[str] = []
        for parent in items(data=data, key="parents", what=what):
            fields = mapping(value=parent, what=f"{what} parent")
            parents.append(text(data=fields, key="sha", what=f"{what} parent"))
        tree = mapping(value=data.get("tree"), what=f"{what} tree")
        return cls(
            sha=text(data=data, key="sha", what=what),
            parents=tuple(parents),
            tree=text(data=tree, key="sha", what=f"{what} tree"),
        )


@dataclass(frozen=True)
class Run:
    id: int
    workflow_id: int
    run_attempt: int
    path: str
    event: str
    head_branch: str
    head_sha: str
    repository: str
    head_repository: str | None
    status: str
    conclusion: str | None
    display_title: str
    pull_requests: tuple[PullRef, ...]
    started: datetime

    @classmethod
    def from_api(cls, value: object) -> Self:
        what = "a workflow run"
        data = mapping(value=value, what=what)
        pulls = items(data=data, key="pull_requests", what=what)
        return cls(
            id=positive(data=data, key="id", what=what),
            workflow_id=positive(data=data, key="workflow_id", what=what),
            run_attempt=positive(data=data, key="run_attempt", what=what),
            path=text(data=data, key="path", what=what),
            event=text(data=data, key="event", what=what),
            head_branch=text(data=data, key="head_branch", what=what),
            head_sha=text(data=data, key="head_sha", what=what),
            repository=full_name(data=data, key="repository", what=what),
            head_repository=optional_full_name(
                data=data,
                key="head_repository",
                what=what,
            ),
            status=text(data=data, key="status", what=what),
            conclusion=optional_text(data=data, key="conclusion", what=what),
            display_title=text(data=data, key="display_title", what=what),
            pull_requests=tuple(PullRef.from_api(pull) for pull in pulls),
            started=timestamp(data=data, key="run_started_at", what=what),
        )


@dataclass(frozen=True)
class Job:
    id: int
    name: str
    run_id: int
    run_attempt: int
    head_sha: str
    status: str
    conclusion: str | None
    labels: frozenset[str]
    started: datetime | None

    @classmethod
    def from_api(cls, value: object) -> Self:
        what = "a job"
        data = mapping(value=value, what=what)
        labels = items(data=data, key="labels", what=what)
        named = all(type(label) is str for label in labels)
        require(named, "GitHub returned a job label that is not a string.")
        started = None
        if data.get("started_at") is not None:
            started = timestamp(data=data, key="started_at", what=what)
        return cls(
            id=positive(data=data, key="id", what=what),
            name=text(data=data, key="name", what=what),
            run_id=positive(data=data, key="run_id", what=what),
            run_attempt=positive(data=data, key="run_attempt", what=what),
            head_sha=text(data=data, key="head_sha", what=what),
            status=text(data=data, key="status", what=what),
            conclusion=optional_text(data=data, key="conclusion", what=what),
            labels=frozenset(labels),
            started=started,
        )


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes

    @property
    def transient(self) -> bool:
        return self.status == 429 or self.status >= 500


class GitHub:
    """Read the repository's REST API and retry one transient failure."""

    def __init__(
        self,
        *,
        repository: str,
        token: str,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.path = f"/repos/{repository}/"
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "ci-pr-evidence",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self.sleep = sleep

    def get(self, path: str, **query: str | int) -> object:
        url = self.path + path + ("?" + urlencode(query) if query else "")
        try:
            response = self.fetch(url)
        except (OSError, http.client.HTTPException):
            response = None
        if response is None or response.transient:
            self.sleep(RETRY_SECONDS)
            response = self.fetch(url)
        require(response.status == 200, f"GitHub returned HTTP {response.status}.")
        fits = len(response.body) <= MAX_RESPONSE_BYTES
        require(fits, "GitHub response exceeded the evidence limit.")
        return json.loads(response.body)

    def fetch(self, url: str) -> Response:
        connection = http.client.HTTPSConnection("api.github.com", timeout=8)
        try:
            connection.request("GET", url, headers=self.headers)
            response = connection.getresponse()
            body = response.read(MAX_RESPONSE_BYTES + 1)
            return Response(status=response.status, body=body)
        finally:
            connection.close()


def read_pages(
    *,
    api: Api,
    path: str,
    key: str,
    what: str,
    query: Mapping[str, str],
) -> list[Any]:
    found: list[Any] = []
    total = None
    for page in range(1, MAX_PAGES + 1):
        answer = api.get(path, **query, page=page, per_page=PAGE_SIZE)
        batch = mapping(value=answer, what=what)
        entries = items(data=batch, key=key, what=what)
        found.extend(entries)
        count = batch.get("total_count")
        stable = type(count) is int and total in (None, count)
        require(stable, f"The {what} changed while it was read.")
        total = count
        if len(found) == total:
            return found
        require(len(entries) == PAGE_SIZE, f"Incomplete {what}.")
    raise Unavailable(f"The {what} exceeded {MAX_PAGES} pages.")


def attempt_jobs(*, api: Api, run: Run) -> list[Job]:
    found = read_pages(
        api=api,
        path=f"actions/runs/{run.id}/attempts/{run.run_attempt}/jobs",
        key="jobs",
        what="source job inventory",
        query={},
    )
    return [Job.from_api(job) for job in found]


def title_action(*, title: str, pr: Pull) -> str | None:
    """Return the event action that a PR workflow's run title names for this merge."""
    match = TITLE.fullmatch(title)
    if match is None:
        return None
    action, rest = match["action"], match["rest"]
    separator = " | " if action in PRODUCER_ACTIONS else " "
    same_merge = match["number"] == str(pr.number) and match["merge"] == pr.merge_sha
    return action if same_merge and (not rest or rest.startswith(separator)) else None


def same_source(*, run: Run, pr: Pull, workflow: Workflow, ordinary: bool) -> bool:
    same_workflow = run.path == workflow.path and run.workflow_id == workflow.id
    same_repository = run.repository == run.head_repository == pr.repository
    same_head = run.head_branch == pr.head and run.head_sha == pr.head_sha
    if not (same_workflow and same_repository and same_head):
        return False
    if not ordinary:
        return run.event == "push"
    named = title_action(title=run.display_title, pr=pr) is not None
    earlier = run.id < pr.run_id
    listed = pr.ref in run.pull_requests
    return run.event == "pull_request" and named and earlier and listed


def source_runs(*, api: Api, pr: Pull, workflow: Workflow, ordinary: bool) -> list[Run]:
    found = read_pages(
        api=api,
        path=f"actions/workflows/{workflow.id}/runs",
        key="workflow_runs",
        what="source run list",
        query={
            "head_sha": pr.head_sha,
            "event": "pull_request" if ordinary else "push",
            "branch": pr.head,
        },
    )
    runs = []
    for entry in found:
        run = Run.from_api(entry)
        if same_source(run=run, pr=pr, workflow=workflow, ordinary=ordinary):
            runs.append(run)
    return runs


def ran_fresh(*, jobs: Iterable[Job], fresh: frozenset[str]) -> bool:
    """Report whether a label run started any fresh-only job.

    A job that needs other jobs appears only once they finish, so a running
    fresh suite can list one fresh-only job before another.
    """
    return any(job.name in fresh and job.conclusion != "skipped" for job in jobs)


def newest_source(
    *,
    api: Api,
    pr: Pull,
    runs: Iterable[Run],
    groups: frozenset[str],
    fresh: frozenset[str],
    ordinary: bool,
) -> tuple[Run, frozenset[str]]:
    """Pick the run whose current attempt started last among those that tested.

    A label run that started any fresh-only job is a candidate, and then every
    fresh-only job must pass too. A label run that reused another run's result
    skipped them, so one reuse never serves another.
    """
    for run in sorted(runs, key=lambda item: (item.started, item.id), reverse=True):
        action = title_action(title=run.display_title, pr=pr)
        if not ordinary or action in PRODUCER_ACTIONS:
            return run, groups
        if fresh and ran_fresh(jobs=attempt_jobs(api=api, run=run), fresh=fresh):
            return run, groups | fresh
    raise Unavailable("No matching source run.")


@dataclass(frozen=True)
class Evidence:
    url: str
    jobs: tuple[tuple[str, str], ...]
    started: datetime

    def summary(self) -> str:
        links = ", ".join(f"[{name}]({url})" for name, url in self.jobs)
        return f"Verified [source attempt]({self.url}) and {links}."


def job_evidence(
    *,
    jobs: Sequence[Job],
    expected: frozenset[str],
    runners: Mapping[str, frozenset[str]],
    prefixes: Sequence[str],
    run: Run,
    pr: Pull,
) -> Evidence | None:
    names = Counter(job.name for job in jobs)
    duplicated = any(names[name] > 1 for name in expected)
    require(not duplicated, "A selected job has duplicate results.")
    prefixed = {name for name in names if name.startswith(tuple(prefixes))}
    require(
        prefixed <= expected,
        "The reusable test suite contains an unrecognized job.",
    )
    links = []
    started = [run.started]
    for job in jobs:
        if job.name not in expected:
            continue
        same_attempt = job.run_id == run.id and job.run_attempt == run.run_attempt
        require(
            same_attempt and job.head_sha == pr.head_sha,
            "A job belongs to a different source revision or attempt.",
        )
        if job.status in PENDING:
            continue
        passed = job.status == "completed" and job.conclusion == "success"
        require(passed, "A selected job did not pass.")
        same_runner = job.labels == runners.get(job.name, DEFAULT_RUNNER)
        require(same_runner, "A selected job used a different runner.")
        require(job.started is not None, "A selected job has no start time.")
        url = f"https://github.com/{pr.repository}/actions/runs/{run.id}/job/{job.id}"
        links.append((job.name, url))
        started.append(job.started)
    if {name for name, _ in links} != expected:
        return None
    attempt = f"actions/runs/{run.id}/attempts/{run.run_attempt}"
    return Evidence(
        url=f"https://github.com/{pr.repository}/{attempt}",
        jobs=tuple(sorted(links)),
        started=min(started),
    )


def acceptable_state(run: Run) -> bool:
    if run.status in PENDING:
        return run.conclusion is None
    return run.status == "completed" and run.conclusion in FINISHED


def check_merge(*, api: Api, pr: Pull, ordinary: bool) -> None:
    """Bind every source to this run's own merge, base, and head."""
    merge = Commit.from_api(api.get(f"git/commits/{pr.merge_sha}"))
    joins = merge.parents == (pr.base_sha, pr.head_sha)
    require(
        merge.sha == pr.merge_sha and joins,
        "The tested merge does not join the expected base and head.",
    )
    if not ordinary:
        source = Commit.from_api(api.get(f"git/commits/{pr.head_sha}"))
        same_tree = SHA.fullmatch(source.tree) is not None and merge.tree == source.tree
        require(source.sha == pr.head_sha and same_tree, "The tested trees differ.")


def find_evidence(
    *,
    api: Api,
    pr: Pull,
    filename: str | None,
    groups: Sequence[str],
    runners: Mapping[str, frozenset[str]],
    prefixes: Sequence[str],
    wait: int | None,
    fresh_groups: Sequence[str] = (),
    ordinary: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = utc_now,
) -> Evidence:
    expected = frozenset(groups)
    fresh = frozenset(fresh_groups)
    named = filename is not None and FILE.fullmatch(filename) is not None
    require(named and expected, "No eligible test group is configured.")
    require(wait is not None, "No wait is configured for this kind of PR.")
    unique = len(expected) == len(groups) and len(fresh) == len(fresh_groups)
    require(
        unique and expected.isdisjoint(fresh),
        "The requested test inventory contains duplicate jobs.",
    )
    for prefix in prefixes:
        selects = prefix and any(name.startswith(prefix) for name in expected)
        require(selects, "A configured suite prefix selects no expected job.")
    labeled = not ordinary or pr.action in LABEL_ACTIONS
    require(pr.promotion != ordinary and labeled, "This event requires fresh tests.")
    check_merge(api=api, pr=pr, ordinary=ordinary)
    workflow = Workflow.from_api(api.get(f"actions/workflows/{filename}"))
    same_path = workflow.path == f".github/workflows/{filename}"
    require(same_path, "The source workflow identity differs.")
    run, expected = newest_source(
        api=api,
        pr=pr,
        runs=source_runs(api=api, pr=pr, workflow=workflow, ordinary=ordinary),
        groups=expected,
        fresh=fresh,
        ordinary=ordinary,
    )
    start = clock()
    deadline = start + wait
    started_by = start + min(wait, QUEUE_GRACE_SECONDS)
    while True:
        require(acceptable_state(run), "The source run cannot attest its jobs.")
        jobs = attempt_jobs(api=api, run=run)
        evidence = job_evidence(
            jobs=jobs,
            expected=expected,
            runners=runners,
            prefixes=prefixes,
            run=run,
            pr=pr,
        )
        if evidence is not None:
            # A re-run can replace the attempt while its job pages are read.
            latest = Run.from_api(api.get(f"actions/runs/{run.id}"))
            same = same_source(run=latest, pr=pr, workflow=workflow, ordinary=ordinary)
            same_attempt = latest.id == run.id and latest.run_attempt == run.run_attempt
            require(
                same and same_attempt and acceptable_state(latest),
                "The source attempt changed during verification.",
            )
            recent = ordinary or now() - evidence.started < MAX_SOURCE_AGE
            require(recent, "The staging source run is too old.")
            return evidence
        queued = not ordinary and not jobs and clock() >= started_by
        require(not queued, "The source run is still queued behind an earlier run.")
        running = run.status in PENDING and clock() < deadline
        require(running, "The source group is incomplete.")
        sleep(min(POLL_SECONDS, max(0, deadline - clock())))
        latest = Run.from_api(api.get(f"actions/runs/{run.id}"))
        same = same_source(run=latest, pr=pr, workflow=workflow, ordinary=ordinary)
        require(latest.id == run.id and same, "The source run identity changed.")
        run = latest


def head_moved(*, api: Api, pr: Pull) -> bool:
    """Report whether a newer revision replaced the PR head. A failed read says no."""
    what = "a PR head ref"
    try:
        ref = mapping(value=api.get(f"git/ref/pull/{pr.number}/head"), what=what)
        target = mapping(value=ref.get("object"), what=f"{what} target")
        return text(data=target, key="sha", what=f"{what} target") != pr.head_sha
    except (Unavailable, *READ_ERRORS):
        return False


def seconds(value: str) -> int:
    number = int(value)
    if not 0 <= number <= MAX_WAIT_SECONDS:
        raise argparse.ArgumentTypeError(
            f"wait must be between 0 and {MAX_WAIT_SECONDS} seconds",
        )
    return number


class Parser(argparse.ArgumentParser):
    """Turn an invalid command line into a fallback with written outputs."""

    def error(self, message: str) -> NoReturn:
        raise Unavailable(f"Invalid verifier arguments: {message}")


def parser() -> Parser:
    # argparse's -h exits without writing outputs, so -h refuses like any unknown flag.
    result = Parser(description=__doc__, allow_abbrev=False, add_help=False)
    result.add_argument("--source-workflow", help="promotion source workflow file")
    result.add_argument(
        "--group",
        action="append",
        default=[],
        help="a promotion job that must pass in the source attempt",
    )
    result.add_argument(
        "--complete-prefix",
        action="append",
        default=[],
        help="every promotion source job with this prefix must be a --group",
    )
    result.add_argument(
        "--aggregate",
        help="the --group whose job URL becomes reuse_aggregate_url",
    )
    result.add_argument("--pr-workflow", help="the PR workflow file for label events")
    result.add_argument(
        "--pr-group",
        action="append",
        default=[],
        help="a label-event job that must pass in the source attempt",
    )
    result.add_argument(
        "--pr-fresh-group",
        action="append",
        default=[],
        help="a job that only a fresh label run creates; it must also pass",
    )
    result.add_argument(
        "--runner",
        action="append",
        default=[],
        metavar="JOB=LABEL[,LABEL]",
        help="runner labels of a selected job that does not run on ubuntu-latest",
    )
    result.add_argument("--promotion-wait-seconds", type=seconds)
    result.add_argument("--ordinary-wait-seconds", type=seconds)
    return result


@dataclass(frozen=True)
class Options:
    source_workflow: str | None
    groups: tuple[str, ...]
    complete_prefixes: tuple[str, ...]
    aggregate: str | None
    pr_workflow: str | None
    pr_groups: tuple[str, ...]
    pr_fresh_groups: tuple[str, ...]
    runners: Mapping[str, frozenset[str]]
    promotion_wait: int | None
    ordinary_wait: int | None

    @classmethod
    def from_argv(cls, argv: Sequence[str]) -> Self:
        args = parser().parse_args(argv)
        selected = {*args.group, *args.pr_group, *args.pr_fresh_group}
        runners: dict[str, frozenset[str]] = {}
        for override in args.runner:
            name, separator, labels = override.rpartition("=")
            one_job = separator and name in selected and name not in runners
            require(
                one_job and labels,
                "A configured runner override does not identify one selected job.",
            )
            runners[name] = frozenset(labels.split(","))
        require(
            args.aggregate is None or args.aggregate in args.group,
            "The configured aggregate is not a selected promotion job.",
        )
        return cls(
            source_workflow=args.source_workflow,
            groups=tuple(args.group),
            complete_prefixes=tuple(args.complete_prefix),
            aggregate=args.aggregate,
            pr_workflow=args.pr_workflow,
            pr_groups=tuple(args.pr_group),
            pr_fresh_groups=tuple(args.pr_fresh_group),
            runners=runners,
            promotion_wait=args.promotion_wait_seconds,
            ordinary_wait=args.ordinary_wait_seconds,
        )


def flag(value: object) -> str:
    return "true" if value else "false"


@dataclass(frozen=True)
class Outputs:
    """The step outputs. Each reuse output is true exactly when its URL is set."""

    summary: str
    reuse_url: str = ""
    ordinary_url: str = ""
    aggregate_url: str = ""
    superseded: bool = False

    def lines(self) -> list[str]:
        return [
            f"reuse={flag(self.reuse_url)}",
            f"ordinary={flag(self.ordinary_url)}",
            f"superseded={flag(self.superseded)}",
            f"reuse_url={self.reuse_url}",
            f"ordinary_url={self.ordinary_url}",
            f"reuse_aggregate_url={self.aggregate_url}",
        ]


def verify(*, api: Api, pr: Pull, options: Options) -> Outputs:
    if pr.promotion:
        evidence = find_evidence(
            api=api,
            pr=pr,
            filename=options.source_workflow,
            groups=options.groups,
            runners=options.runners,
            prefixes=options.complete_prefixes,
            wait=options.promotion_wait,
        )
        aggregate_url = ""
        if options.aggregate is not None:
            aggregate_url = dict(evidence.jobs)[options.aggregate]
        return Outputs(
            summary=evidence.summary(),
            reuse_url=evidence.url,
            aggregate_url=aggregate_url,
        )
    evidence = find_evidence(
        api=api,
        pr=pr,
        filename=options.pr_workflow,
        groups=options.pr_groups,
        fresh_groups=options.pr_fresh_groups,
        runners=options.runners,
        prefixes=(),
        wait=options.ordinary_wait,
        ordinary=True,
    )
    return Outputs(summary=evidence.summary(), ordinary_url=evidence.url)


def fall_back(*, api: Api | None, pr: Pull | None, reason: str) -> Outputs:
    """Run fresh tests, unless a newer PR revision already replaced this one."""
    if pr is None or api is None or pr.promotion or not head_moved(api=api, pr=pr):
        return Outputs(summary=f"Run fresh tests. {reason}")
    summary = f"Skip fresh tests. A newer PR revision replaced this one. {reason}"
    return Outputs(summary=summary, superseded=True)


def main() -> None:
    pr: Pull | None = None
    api: Api | None = None
    try:
        options = Options.from_argv(sys.argv[1:])
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        pr = Pull.from_event(env=os.environ, event=event)
        api = GitHub(repository=pr.repository, token=os.environ["GH_TOKEN"])
        outputs = verify(api=api, pr=pr, options=options)
    except Unavailable as exc:
        outputs = fall_back(api=api, pr=pr, reason=str(exc))
    except READ_ERRORS as exc:
        detail = f"{type(exc).__name__}: {exc}"
        reason = f"Source evidence could not be read or validated ({detail})."
        outputs = fall_back(api=api, pr=pr, reason=reason)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        for line in outputs.lines():
            print(line, file=output)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        print(outputs.summary, file=output)


if __name__ == "__main__":
    main()
