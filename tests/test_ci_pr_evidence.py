# Mirrored byte-for-byte in mindsdb/cowork, mindsdb/cowork-server, mindsdb/anton,
# and other MindsDB repositories. Change every copy together.
"""Only a complete, passing source attempt can replace this PR's tests."""

import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

# The git blob SHA-1 of scripts/ci_pr_evidence.py. Every repository carries the
# same text, so a change there updates every copy and this value together.
BLOB_SHA1 = "ff426e27a3403dabfa871098568609537af93913"


def find_script() -> Path:
    """Return the verifier of the repository that holds this test."""
    for folder in Path(__file__).resolve().parents:
        script = folder / "scripts" / "ci_pr_evidence.py"
        if script.is_file():
            return script
    raise FileNotFoundError("No scripts/ci_pr_evidence.py encloses this test.")


SCRIPT = find_script()
SPEC = importlib.util.spec_from_file_location("ci_pr_evidence_under_test", SCRIPT)
ci = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ci
SPEC.loader.exec_module(ci)

BASE, HEAD, MERGE, TREE, NEWER = (digit * 40 for digit in "12345")
REPO = "example/project"
NOW = datetime.now(UTC).replace(microsecond=0)
FRESH = "tests / unit"
# A fresh-only job that needs other jobs, so a running label run lists it last.
AGGREGATE = "tests / aggregate"
ATTEMPT = f"https://github.com/{REPO}/actions/runs/123/attempts/1"
FALSE_OUTPUTS = [
    "reuse=false",
    "ordinary=false",
    "superseded=false",
    "reuse_url=",
    "ordinary_url=",
    "reuse_aggregate_url=",
]
PROMOTION_ARGV = [
    "--source-workflow",
    "staging.yml",
    "--promotion-wait-seconds",
    "0",
    "--complete-prefix",
    "unit / ",
    "--group",
    "unit / linux",
    "--group",
    "unit / windows",
    "--runner",
    "unit / windows=windows-latest",
]
ORDINARY_ARGV = [
    "--pr-workflow",
    "ordinary.yml",
    "--pr-group",
    "PR tests",
    "--pr-fresh-group",
    FRESH,
    "--ordinary-wait-seconds",
    "0",
]


def stamp(age: timedelta) -> str:
    return (NOW - age).strftime("%Y-%m-%dT%H:%M:%SZ")


def unexpected_sleep(seconds: float) -> None:
    raise AssertionError("the verifier waited without a budget")


def page(
    *,
    key: str,
    entries: list[dict[str, Any]],
    query: dict[str, Any],
) -> dict[str, Any]:
    first = (query["page"] - 1) * query["per_page"]
    chosen = entries[first : first + query["per_page"]]
    return {"total_count": len(entries), key: copy.deepcopy(chosen)}


@contextmanager
def raises(kind: type[BaseException], pattern: str = "") -> Iterator[None]:
    """Expect the block to raise `kind` with a message that matches `pattern`."""
    reason = None
    try:
        yield
    except kind as exc:
        reason = str(exc)
    if reason is None:
        raise AssertionError(f"the block raised no {kind.__name__}")
    assert re.search(pattern, reason), f"{reason!r} does not match {pattern!r}"


def refused(pattern: str = "") -> Any:
    """Expect the verifier to refuse reuse for a reason that matches `pattern`."""
    return raises(ci.Unavailable, pattern)


class Source:
    """A fake GitHub API holding PR 14 and one source run, run 123."""

    def __init__(self, *, ordinary: bool = False) -> None:
        self.ordinary = ordinary
        self.pr = ci.Pull(
            repository=REPO,
            number=14,
            action="labeled",
            base="main",
            head="feature" if ordinary else "staging",
            base_sha=BASE,
            head_sha=HEAD,
            merge_sha=MERGE,
            run_id=200,
        )
        self.workflow = "ordinary.yml" if ordinary else "staging.yml"
        self.groups = ["PR tests"] if ordinary else ["unit / linux", "unit / windows"]
        self.fresh = [FRESH] if ordinary else []
        self.prefixes = [] if ordinary else ["unit / "]
        self.runners = {"unit / windows": frozenset({"windows-latest"})}
        pulls = [
            {
                "number": 14,
                "base": {"ref": "main", "sha": BASE},
                "head": {"ref": self.pr.head, "sha": HEAD},
            },
        ]
        self.run = {
            "id": 123,
            "workflow_id": 10,
            "run_attempt": 1,
            "path": f".github/workflows/{self.workflow}",
            "event": "pull_request" if ordinary else "push",
            "head_branch": self.pr.head,
            "head_sha": HEAD,
            "repository": {"full_name": REPO},
            "head_repository": {"full_name": REPO},
            "status": "in_progress",
            "conclusion": None,
            "display_title": f"PR 14 {MERGE} synchronize | Add the feature",
            "pull_requests": pulls if ordinary else [],
            "run_started_at": stamp(timedelta(hours=1)),
        }
        numbered = enumerate(self.groups, start=501)
        self.jobs = [self.job(name, job_id=job_id) for job_id, name in numbered]
        self.extra_runs: list[dict[str, Any]] = []
        self.run_jobs: dict[int, list[dict[str, Any]]] = {}
        self.latest: dict[int, dict[str, Any]] = {}
        # A label run's merge also holds base changes, so its tree is not the head's.
        self.tree = NEWER if ordinary else TREE
        self.parents = [BASE, HEAD]
        self.current_head = HEAD
        # Fields that replace part of the answer to a path.
        self.changed: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def job(self, name: str, *, job_id: int, **fields: object) -> dict[str, Any]:
        job = {
            "id": job_id,
            "name": name,
            "run_id": 123,
            "run_attempt": 1,
            "head_sha": HEAD,
            "labels": sorted(self.runners.get(name, {"ubuntu-latest"})),
            "status": "completed",
            "conclusion": "success",
            "started_at": stamp(timedelta(minutes=50)),
        }
        return {**job, **fields}

    def add_label_run(
        self,
        *,
        run_id: int,
        age: timedelta,
        fresh: str | None,
        tests: str = "success",
    ) -> None:
        """Add an earlier label run whose fresh-only job concluded `fresh`.

        `fresh=None` leaves the job out, as when a reused result skipped its caller.
        """
        title = f"PR 14 {MERGE} labeled deploy | Add the feature"
        self.extra_runs.append(
            {
                **self.run,
                "id": run_id,
                "status": "completed",
                "conclusion": tests,
                "display_title": title,
                "run_started_at": stamp(age),
            },
        )
        ids = (run_id * 10, run_id * 10 + 1)
        jobs = [self.job("PR tests", job_id=ids[0], run_id=run_id, conclusion=tests)]
        if fresh is not None:
            jobs.append(self.job(FRESH, job_id=ids[1], run_id=run_id, conclusion=fresh))
        self.run_jobs[run_id] = jobs

    def get(self, path: str, **query: Any) -> object:
        self.requests.append((path, query))
        answer = self.answer(path=path, query=query)
        return {**answer, **self.changed.get(path, {})}

    def answer(self, *, path: str, query: dict[str, Any]) -> dict[str, Any]:
        runs = [self.run, *self.extra_runs]
        parts = path.split("/")
        if path == f"git/commits/{MERGE}":
            parents = [{"sha": sha} for sha in self.parents]
            return {"sha": MERGE, "parents": parents, "tree": {"sha": TREE}}
        if path == f"git/commits/{HEAD}":
            return {"sha": HEAD, "parents": [{"sha": BASE}], "tree": {"sha": self.tree}}
        if path == "git/ref/pull/14/head":
            return {"ref": "refs/pull/14/head", "object": {"sha": self.current_head}}
        if path == f"actions/workflows/{self.workflow}":
            return {"id": 10, "path": f".github/workflows/{self.workflow}"}
        if path == "actions/workflows/10/runs":
            return page(key="workflow_runs", entries=runs, query=query)
        if parts[:2] == ["actions", "runs"] and len(parts) == 3:
            run_id = int(parts[2])
            run = next(run for run in runs if run["id"] == run_id)
            return copy.deepcopy(self.latest.get(run_id, run))
        if parts[:2] == ["actions", "runs"] and parts[3:4] == ["attempts"]:
            jobs = self.run_jobs.get(int(parts[2]), self.jobs)
            return page(key="jobs", entries=jobs, query=query)
        raise AssertionError(f"unexpected request {path}")

    def check(self, **options: Any) -> Any:
        options.setdefault("wait", 0)
        options.setdefault("sleep", unexpected_sleep)
        options.setdefault("now", lambda: NOW)
        return ci.find_evidence(
            api=self,
            pr=self.pr,
            filename=self.workflow,
            groups=self.groups,
            fresh_groups=self.fresh,
            runners={} if self.ordinary else self.runners,
            prefixes=self.prefixes,
            ordinary=self.ordinary,
            **options,
        )


class Broken:
    """A GitHub API whose every read fails in transport."""

    def get(self, path: str, **query: Any) -> object:
        raise OSError("connection reset")


def connections(*answers: int | Exception, body: bytes = b'{"ok": true}') -> type:
    """Return a fake HTTPSConnection class that gives each answer in turn."""
    queue = list(answers)

    class Response:
        def __init__(self, status: int) -> None:
            self.status = status

        def read(self, size: int) -> bytes:
            return body[:size]

    class Connection:
        def __init__(self, host: str, timeout: float) -> None:
            self.host = host

        def request(self, method: str, url: str, headers: dict[str, str]) -> None:
            self.url = url

        def getresponse(self) -> Response:
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return Response(answer)

        def close(self) -> None:
            pass

    return Connection


@dataclass(frozen=True)
class Ran:
    lines: list[str]
    summary: str
    connected: bool


def run_main(
    *,
    argv: list[str],
    api: object,
    head: str = "feature",
    head_owner: str = REPO,
    ref: str = "refs/pull/14/merge",
    number: int = 14,
    env_changes: dict[str, str] | None = None,
) -> Ran:
    """Run the step as Actions does, with `api` in place of GitHub."""
    pull = {
        "number": 14,
        "base": {"repo": {"full_name": REPO}, "ref": "main", "sha": BASE},
        "head": {"repo": {"full_name": head_owner}, "ref": head, "sha": HEAD},
    }
    event = {
        "number": number,
        "action": "labeled",
        "repository": {"full_name": REPO},
        "pull_request": pull,
    }
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "event").write_text(json.dumps(event))
        env = {
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_EVENT_PATH": str(folder / "event"),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_SHA": MERGE,
            "GITHUB_RUN_ID": "200",
            "GITHUB_REF": ref,
            "GITHUB_OUTPUT": str(folder / "output"),
            "GITHUB_STEP_SUMMARY": str(folder / "summary"),
            "GH_TOKEN": "token",
            **(env_changes or {}),
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(sys, "argv", ["ci_pr_evidence.py", *argv]),
            patch.object(ci, "GitHub", return_value=api) as github,
        ):
            ci.main()
        return Ran(
            lines=(folder / "output").read_text().splitlines(),
            summary=(folder / "summary").read_text(),
            connected=github.called,
        )


class MirrorTests(unittest.TestCase):
    def test_script_is_the_mirrored_text(self):
        data = SCRIPT.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        assert blob == BLOB_SHA1, "Change every copy of the verifier and BLOB_SHA1."


class EvidenceTests(unittest.TestCase):
    def test_passed_group_ready_while_staging_publishes(self):
        source = Source()
        source.jobs.append(source.job("publish", job_id=510, status="in_progress"))
        source.jobs[-1]["conclusion"] = None
        result = source.check()
        assert result.url == ATTEMPT
        assert "/job/501" in result.summary()
        assert "/job/502" in result.summary()
        assert "publish" not in result.summary()

    def test_missing_failed_skipped_duplicate_and_partial_inventories_run_fresh(self):
        cases = (
            "missing",
            "failed",
            "skipped",
            "duplicate",
            "pending duplicate",
            "new group member",
            "runner",
            "job attempt",
            "different run",
            "job sha",
            "group pending",
            "no start time",
            "unknown status",
        )
        for case in cases:
            with self.subTest(case=case):
                source = Source()
                if case == "missing":
                    source.jobs.pop()
                elif case == "no start time":
                    source.jobs[0]["started_at"] = None
                elif case == "unknown status":
                    source.jobs[0]["status"] = "action_required"
                elif case == "duplicate":
                    source.jobs[-1] = {**source.jobs[0], "id": 777}
                elif case == "pending duplicate":
                    pending = {"id": 777, "status": "queued", "conclusion": None}
                    source.jobs.append({**source.jobs[0], **pending})
                elif case == "new group member":
                    source.jobs.append(source.job("unit / additional", job_id=503))
                elif case == "runner":
                    source.jobs[1]["labels"] = ["ubuntu-latest"]
                elif case == "job attempt":
                    source.jobs[0]["run_attempt"] = 2
                elif case == "different run":
                    source.jobs[0]["run_id"] = 124
                elif case == "job sha":
                    source.jobs[0]["head_sha"] = BASE
                elif case == "group pending":
                    source.jobs[1].update(status="in_progress", conclusion=None)
                else:
                    conclusion = "failure" if case == "failed" else "skipped"
                    source.jobs[0]["conclusion"] = conclusion
                with refused():
                    source.check()

    def test_runner_labels_must_match_exactly(self):
        cases = (
            (0, ["self-hosted"]),
            (0, ["self-hosted", "ubuntu-latest"]),
            (0, []),
            (1, ["self-hosted", "windows-latest"]),
        )
        for index, labels in cases:
            with self.subTest(job=index, labels=labels):
                source = Source()
                source.jobs[index]["labels"] = labels
                with refused("different runner"):
                    source.check()

    def test_failed_or_cancelled_staging_run_keeps_a_passing_group(self):
        for conclusion in ("success", "failure", "cancelled"):
            with self.subTest(conclusion=conclusion):
                source = Source()
                source.run.update(status="completed", conclusion=conclusion)
                assert source.check().url == ATTEMPT

    def test_independent_deploy_failure_preserves_a_passing_ordinary_test_group(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="failure")
        assert "PR tests" in source.check().summary()

    def test_cancelled_deploy_preserves_a_passing_ordinary_test_group(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="cancelled")
        assert "PR tests" in source.check().summary()

    def test_run_state_that_cannot_attest_runs_fresh(self):
        states = (
            ("completed", "timed_out"),
            ("completed", "startup_failure"),
            ("completed", None),
            ("in_progress", "failure"),
            ("action_required", "success"),
        )
        for ordinary in (False, True):
            for status, conclusion in states:
                with self.subTest(ordinary=ordinary, status=status, end=conclusion):
                    source = Source(ordinary=ordinary)
                    source.run.update(status=status, conclusion=conclusion)
                    with refused("cannot attest"):
                        source.check()

    def test_wrong_source_never_attests_a_promotion(self):
        fields = {
            "workflow_id": 11,
            "path": ".github/workflows/unrelated.yml",
            "head_branch": "main",
            "event": "workflow_dispatch",
            "head_sha": BASE,
            "repository": {"full_name": "other/place"},
            "head_repository": {"full_name": "other/place"},
        }
        for field, value in fields.items():
            with self.subTest(field=field):
                source = Source()
                source.run[field] = value
                with refused("No matching source"):
                    source.check()

    def test_workflow_answer_for_another_file_runs_fresh(self):
        source = Source()
        other = ".github/workflows/other.yml"
        source.run["path"] = other
        source.changed["actions/workflows/staging.yml"] = {"path": other}
        with refused("workflow identity differs"):
            source.check()

    def test_commit_answer_for_another_commit_runs_fresh(self):
        # The last case gives both commits one tree that is not a SHA.
        cases = (
            (MERGE, {"sha": NEWER}, TREE, "does not join"),
            (HEAD, {"sha": NEWER}, TREE, "trees differ"),
            (MERGE, {"tree": {"sha": "tree"}}, "tree", "trees differ"),
        )
        for sha, change, tree, reason in cases:
            with self.subTest(sha=sha, change=change):
                source = Source()
                source.tree = tree
                source.changed[f"git/commits/{sha}"] = change
                with refused(reason):
                    source.check()

    def test_mismatched_tree_or_merge_parents(self):
        cases = (("tree", BASE), ("parents", [BASE, MERGE]), ("parents", [HEAD, BASE]))
        for field, value in cases:
            with self.subTest(field=field, value=value):
                source = Source()
                setattr(source, field, value)
                with refused():
                    source.check()
                paths = [path for path, _ in source.requests]
                assert not any(path.startswith("actions/") for path in paths)

    def test_attempt_replaced_during_job_lookup(self):
        source = Source()
        source.latest[123] = {**source.run, "run_attempt": 2}
        with refused("attempt changed"):
            source.check()

    def test_run_that_stops_attesting_during_job_lookup_runs_fresh(self):
        for change in ({"conclusion": "timed_out"}, {"head_branch": "other"}):
            with self.subTest(change=change):
                source = Source()
                done = {"status": "completed", "conclusion": "success"}
                source.latest[123] = {**source.run, **done, **change}
                with refused("attempt changed"):
                    source.check()

    def test_run_cancelled_during_job_lookup_keeps_the_passed_group(self):
        source = Source()
        source.latest[123] = {**source.run, "status": "completed"}
        source.latest[123]["conclusion"] = "cancelled"
        assert source.check().url == ATTEMPT

    def test_ordinary_labels_use_earlier_producer_for_the_same_tested_merge(self):
        source = Source(ordinary=True)
        later = {"id": 210, "status": "completed", "conclusion": "failure"}
        source.extra_runs.append({**source.run, **later})
        assert "PR tests" in source.check().summary()
        query = {
            "head_sha": HEAD,
            "event": "pull_request",
            "branch": "feature",
            "page": 1,
            "per_page": 100,
        }
        assert ("actions/workflows/10/runs", query) in source.requests

    def test_ordinary_labels_reject_an_unrelated_or_unproven_run(self):
        titles = (
            f"PR 14 {HEAD} synchronize",
            f"PR 15 {MERGE} opened",
            f"PR 140 {MERGE} opened",
            f"Re: PR 14 {MERGE} opened",
            f"PR 14 {MERGE} synchronized | Add the feature",
            f"PR 14 {MERGE} synchronize deploy",
            f"PR 14 {MERGE} synchronize| Add the feature",
            f"PR 15 {MERGE} opened | PR 14 {MERGE} opened",
            f"PR 14 {MERGE} labeled deploy | Add the feature",
        )
        cases = [{"display_title": title} for title in titles]
        cases += [{"id": 200}, {"pull_requests": []}, {"event": "push"}]
        for fields in cases:
            with self.subTest(fields=fields):
                source = Source(ordinary=True)
                source.run.update(fields)
                with refused("No matching source"):
                    source.check()
        listed = (
            ("base", "sha", MERGE),
            ("base", "ref", "staging"),
            ("head", "ref", "other"),
        )
        for side, field, value in listed:
            with self.subTest(side=side, field=field):
                source = Source(ordinary=True)
                source.run["pull_requests"][0][side][field] = value
                with refused("No matching source"):
                    source.check()

    def test_producer_titles_may_carry_the_pr_title(self):
        titles = (
            f"PR 14 {MERGE} synchronize",
            f"PR 14 {MERGE} opened | Fix PR 15 {NEWER} labeled | tail",
            f"PR 14 {MERGE} reopened | ",
            f"PR 14 {MERGE} synchronize | Fix the build\nfor arm64",
        )
        for title in titles:
            with self.subTest(title=title):
                source = Source(ordinary=True)
                source.run["display_title"] = title
                assert source.check().url == ATTEMPT

    def test_fresh_passing_label_run_beats_a_failed_producer(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="failure")
        source.jobs[0]["conclusion"] = "failure"
        source.add_label_run(run_id=150, age=timedelta(minutes=30), fresh="success")
        evidence = source.check()
        assert evidence.url == f"https://github.com/{REPO}/actions/runs/150/attempts/1"
        assert f"[{FRESH}]" in evidence.summary()

    def test_label_run_that_reused_a_result_never_serves(self):
        for fresh, configured in ((None, True), ("skipped", True), ("success", False)):
            with self.subTest(fresh=fresh, configured=configured):
                source = Source(ordinary=True)
                source.fresh = [FRESH] if configured else []
                source.run.update(status="completed", conclusion="failure")
                source.jobs[0]["conclusion"] = "failure"
                source.add_label_run(run_id=150, age=timedelta(minutes=30), fresh=fresh)
                with refused("did not pass"):
                    source.check()

    def test_label_run_that_reused_a_result_yields_to_the_older_producer(self):
        for fresh, configured in ((None, True), ("skipped", True), ("success", False)):
            with self.subTest(fresh=fresh, configured=configured):
                source = Source(ordinary=True)
                source.fresh = [FRESH] if configured else []
                source.add_label_run(run_id=150, age=timedelta(minutes=30), fresh=fresh)
                assert source.check().url == ATTEMPT

    def test_fresh_label_run_for_another_merge_never_serves(self):
        titles = (
            f"PR 14 {NEWER} labeled deploy | Add the feature",
            f"PR 15 {MERGE} labeled deploy | Add the feature",
            f"PR 14 {MERGE} labeleddeploy",
        )
        for title in titles:
            with self.subTest(title=title):
                source = Source(ordinary=True)
                source.run["display_title"] = title
                source.jobs.append(source.job(FRESH, job_id=502))
                with refused("No matching source"):
                    source.check()

    def test_newest_fresh_label_failure_blocks_an_older_passing_producer(self):
        source = Source(ordinary=True)
        age = timedelta(minutes=30)
        source.add_label_run(run_id=150, age=age, fresh="failure", tests="failure")
        with refused("did not pass"):
            source.check()

    def test_label_run_listing_one_failed_fresh_job_blocks_an_older_producer(self):
        source = Source(ordinary=True)
        source.fresh = [FRESH, AGGREGATE]
        source.add_label_run(run_id=150, age=timedelta(minutes=5), fresh="failure")
        source.extra_runs[-1].update(status="in_progress", conclusion=None)
        # The running label run has created neither its aggregate nor PR tests.
        del source.run_jobs[150][0]
        with refused("did not pass"):
            source.check()

    def test_label_event_waits_for_a_running_fresh_label_run(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="failure")
        source.jobs[0]["conclusion"] = "failure"
        source.fresh = [FRESH, AGGREGATE]
        source.add_label_run(run_id=150, age=timedelta(minutes=5), fresh="success")
        label = source.extra_runs[-1]
        label.update(status="in_progress", conclusion=None)
        jobs = source.run_jobs[150]
        jobs[0].update(status="in_progress", conclusion=None)
        slept: list[float] = []

        def finish(seconds: float) -> None:
            slept.append(seconds)
            jobs[0].update(status="completed", conclusion="success")
            jobs.append(source.job(AGGREGATE, job_id=1502, run_id=150))
            label.update(status="completed", conclusion="success")

        evidence = source.check(wait=30, clock=lambda: sum(slept), sleep=finish)
        assert evidence.url == f"https://github.com/{REPO}/actions/runs/150/attempts/1"
        assert slept == [30]

    def test_run_from_a_deleted_fork_never_serves_or_blocks(self):
        for ordinary in (False, True):
            with self.subTest(ordinary=ordinary):
                source = Source(ordinary=ordinary)
                fork = {**source.run, "id": 130, "head_repository": None}
                source.extra_runs.append(fork)
                assert source.check().url == ATTEMPT
                alone = Source(ordinary=ordinary)
                alone.run["head_repository"] = None
                with refused("No matching source"):
                    alone.check()

    def test_producer_rerun_that_started_later_and_failed_blocks_reuse(self):
        source = Source(ordinary=True)
        source.add_label_run(run_id=150, age=timedelta(minutes=30), fresh="success")
        source.run.update(
            run_attempt=2,
            status="completed",
            conclusion="failure",
            run_started_at=stamp(timedelta(minutes=10)),
        )
        source.jobs[0].update(run_attempt=2, conclusion="failure")
        with refused("did not pass"):
            source.check()

    def test_ordinary_commit_push_runs_fresh_before_looking_for_results(self):
        source = Source(ordinary=True)
        source.pr = replace(source.pr, action="synchronize")
        with refused("requires fresh tests"):
            source.check()
        assert source.requests == []

    def test_mode_must_match_the_kind_of_pr(self):
        cases = (
            (True, "staging", "main"),
            (False, "feature", "main"),
            (False, "staging", "develop"),
        )
        for ordinary, head, base in cases:
            with self.subTest(ordinary=ordinary, head=head, base=base):
                source = Source(ordinary=ordinary)
                source.pr = replace(source.pr, head=head, base=base)
                with refused("requires fresh tests"):
                    source.check()
                assert source.requests == []

    def test_repeated_or_shared_job_names_run_fresh(self):
        cases = (
            (["PR tests", "PR tests"], [FRESH]),
            (["PR tests"], [FRESH, FRESH]),
            (["PR tests"], ["PR tests"]),
        )
        for groups, fresh in cases:
            with self.subTest(groups=groups, fresh=fresh):
                source = Source(ordinary=True)
                source.groups, source.fresh = groups, fresh
                with refused("duplicate jobs"):
                    source.check()
                assert source.requests == []

    def test_newer_cancelled_producer_prevents_reuse_of_an_older_success(self):
        self.newer_producer_prevents_reuse(conclusion="cancelled")

    def test_newer_failed_producer_prevents_reuse_of_an_older_success(self):
        self.newer_producer_prevents_reuse(conclusion="failure")

    def newer_producer_prevents_reuse(self, *, conclusion: str) -> None:
        source = Source(ordinary=True)
        newer = {
            "id": 130,
            "status": "completed",
            "conclusion": conclusion,
            "run_started_at": stamp(timedelta(minutes=10)),
        }
        source.extra_runs.append({**source.run, **newer})
        tests = source.job("PR tests", job_id=1301, run_id=130, conclusion=conclusion)
        source.run_jobs[130] = [tests]
        with refused("did not pass"):
            source.check()

    def test_missing_source_never_waits(self):
        source = Source()
        source.run["head_branch"] = "old"
        with refused("No matching source"):
            source.check(wait=30)

    def test_completed_source_with_an_incomplete_group_never_waits(self):
        source = Source()
        source.run.update(status="completed", conclusion="failure")
        source.jobs.pop()
        with refused("incomplete"):
            source.check(wait=30)

    def test_source_that_changes_during_the_wait_runs_fresh(self):
        source = Source()
        source.jobs[0].update(status="in_progress", conclusion=None)
        slept: list[float] = []

        def finish(seconds: float) -> None:
            slept.append(seconds)
            source.latest[123] = {**source.run, "head_sha": BASE}
            source.jobs[0].update(status="completed", conclusion="success")

        with refused("identity changed"):
            source.check(wait=30, clock=lambda: sum(slept), sleep=finish)

    def test_known_source_may_finish_within_the_budget(self):
        statuses = ("requested", "queued", "in_progress", "waiting", "pending")
        for ordinary in (False, True):
            for status in statuses:
                with self.subTest(ordinary=ordinary, status=status):
                    self.finish_within_the_budget(ordinary=ordinary, status=status)

    def finish_within_the_budget(self, *, ordinary: bool, status: str) -> None:
        source = Source(ordinary=ordinary)
        source.jobs[0].update(status=status, conclusion=None)
        slept: list[float] = []

        def finish(seconds: float) -> None:
            slept.append(seconds)
            source.jobs[0].update(status="completed", conclusion="success")

        evidence = source.check(wait=30, clock=lambda: sum(slept), sleep=finish)
        assert evidence.url == ATTEMPT
        assert slept == [30]

    def test_pending_source_at_deadline_runs_fresh(self):
        for ordinary in (False, True):
            with self.subTest(ordinary=ordinary):
                self.give_up_at_the_deadline(ordinary=ordinary)

    def give_up_at_the_deadline(self, *, ordinary: bool) -> None:
        source = Source(ordinary=ordinary)
        source.jobs[0].update(status="in_progress", conclusion=None)
        slept: list[float] = []

        def sleep(seconds: float) -> None:
            slept.append(seconds)
            assert len(slept) < 5, "the wait ignored its deadline"

        with refused("incomplete"):
            source.check(wait=5, clock=lambda: sum(slept), sleep=sleep)
        assert slept == [5]

    def test_queued_release_source_falls_back_after_the_grace_period(self):
        source = Source()
        source.jobs = []
        slept: list[float] = []
        with refused("still queued"):
            source.check(wait=600, clock=lambda: sum(slept), sleep=slept.append)
        assert sum(slept) == 120

    def test_release_source_whose_jobs_start_late_keeps_waiting(self):
        source = Source()
        jobs = source.jobs
        source.jobs = []
        slept: list[float] = []

        def sleep(seconds: float) -> None:
            slept.append(seconds)
            if sum(slept) == 60:
                source.jobs = copy.deepcopy(jobs)
                source.jobs[0].update(status="in_progress", conclusion=None)
            if sum(slept) == 150:
                source.jobs[0].update(status="completed", conclusion="success")

        evidence = source.check(wait=600, clock=lambda: sum(slept), sleep=sleep)
        assert evidence.url == ATTEMPT
        assert sum(slept) == 150

    def test_label_source_without_jobs_waits_past_the_release_grace(self):
        source = Source(ordinary=True)
        jobs = source.jobs
        source.jobs = []
        slept: list[float] = []

        def sleep(seconds: float) -> None:
            slept.append(seconds)
            if sum(slept) == 150:
                source.jobs = copy.deepcopy(jobs)

        evidence = source.check(wait=600, clock=lambda: sum(slept), sleep=sleep)
        assert evidence.url == ATTEMPT
        assert sum(slept) == 150

    def test_staging_source_older_than_seven_days_runs_fresh(self):
        source = Source()
        source.run["run_started_at"] = stamp(timedelta(days=7))
        with refused("too old"):
            source.check()

    def test_old_job_carried_into_a_new_staging_attempt_runs_fresh(self):
        source = Source()
        source.jobs[1]["started_at"] = stamp(timedelta(days=8))
        with refused("too old"):
            source.check()

    def test_age_limit_spares_recent_promotions_and_every_ordinary_source(self):
        promotion = Source()
        promotion.run["run_started_at"] = stamp(timedelta(days=6, hours=23))
        assert promotion.check().url == ATTEMPT
        ordinary = Source(ordinary=True)
        ordinary.run["run_started_at"] = stamp(timedelta(days=30))
        ordinary.jobs[0]["started_at"] = stamp(timedelta(days=30))
        assert ordinary.check().url == ATTEMPT

    def test_job_without_a_string_name_runs_fresh(self):
        source = Source()
        source.jobs.append(source.job("publish", job_id=510))
        source.jobs[-1]["name"] = 7
        with refused("a job without a string name"):
            source.check()

    def test_non_positive_numbers_and_non_string_labels_run_fresh(self):
        cases = (
            ("run", "id", 0, "positive integer id"),
            ("run", "run_attempt", True, "positive integer run_attempt"),
            ("job", "id", 0, "positive integer id"),
            ("job", "labels", [7], "label that is not a string"),
        )
        for target, field, value, reason in cases:
            with self.subTest(target=target, field=field):
                source = Source()
                fields = source.run if target == "run" else source.jobs[0]
                fields[field] = value
                with refused(reason):
                    source.check()

    def test_run_without_a_start_time_runs_fresh(self):
        source = Source()
        del source.run["run_started_at"]
        with refused("run_started_at"):
            source.check()

    def test_short_jobs_page_below_the_total_runs_fresh(self):
        source = Source()
        get = source.get

        def short_page(path: str, **query: Any) -> object:
            result = get(path, **query)
            if path.endswith("/jobs"):
                result["total_count"] += 1
            return result

        source.get = short_page
        with refused("Incomplete"):
            source.check()

    def test_job_inventory_beyond_five_pages_runs_fresh(self):
        source = Source()
        source.jobs += [source.job(f"publish {n}", job_id=600 + n) for n in range(499)]
        with refused("exceeded 5 pages"):
            source.check()

    def test_missing_group_or_malformed_workflow_runs_fresh(self):
        cases = (("groups", []), ("workflow", ""), ("workflow", "../ordinary.yml"))
        for ordinary in (False, True):
            for field, value in cases:
                with self.subTest(ordinary=ordinary, field=field, value=value):
                    source = Source(ordinary=ordinary)
                    source.prefixes = []
                    setattr(source, field, value)
                    with refused("No eligible test group"):
                        source.check()
                    assert source.requests == []

    def test_suite_prefix_must_select_a_group(self):
        for prefix in ("unit-tests / ", ""):
            with self.subTest(prefix=prefix):
                source = Source()
                source.prefixes = [prefix]
                with refused("selects no expected job"):
                    source.check()
                assert source.requests == []

    def test_run_list_reads_past_the_first_page(self):
        source = Source(ordinary=True)
        unrelated = {**source.run, "display_title": f"PR 15 {MERGE} opened"}
        others = [{**unrelated, "id": 1000 + number} for number in range(100)]
        source.extra_runs = [*others[1:], source.run]
        source.run = others[0]
        assert "PR tests" in source.check().summary()
        runs = [query for path, query in source.requests if path.endswith("/runs")]
        assert [query["page"] for query in runs][:2] == [1, 2]

    def test_run_list_that_changes_while_read_runs_fresh(self):
        source = Source(ordinary=True)
        unrelated = {**source.run, "display_title": f"PR 15 {MERGE} opened"}
        source.extra_runs = [{**unrelated, "id": 1000 + n} for n in range(100)]
        get = source.get

        def growing(path: str, **query: Any) -> object:
            result = get(path, **query)
            if path.endswith("/runs") and query["page"] == 2:
                result["total_count"] += 1
            return result

        source.get = growing
        with refused("changed while it was read"):
            source.check()

    def test_one_transient_github_error_is_retried(self):
        for first in (502, 429, OSError("reset"), TimeoutError("slow")):
            with self.subTest(first=repr(first)):
                slept: list[float] = []
                api = ci.GitHub(repository=REPO, token="token", sleep=slept.append)
                with patch("http.client.HTTPSConnection", connections(first, 200)):
                    assert api.get("x") == {"ok": True}
                assert slept == [2]

    def test_second_transient_github_error_ends_the_read(self):
        api = ci.GitHub(repository=REPO, token="token", sleep=lambda seconds: None)
        flaky = connections(502, 503)
        with patch("http.client.HTTPSConnection", flaky), refused("HTTP 503"):
            api.get("x")
        failing = connections(OSError("a"), OSError("b"))
        with patch("http.client.HTTPSConnection", failing), raises(OSError, "b"):
            api.get("x")

    def test_non_200_response_is_unavailable(self):
        api = ci.GitHub(repository=REPO, token="token", sleep=unexpected_sleep)
        missing = connections(404)
        with patch("http.client.HTTPSConnection", missing), refused("HTTP 404"):
            api.get("x")

    def test_response_over_the_size_limit_is_unavailable(self):
        api = ci.GitHub(repository=REPO, token="token", sleep=unexpected_sleep)
        large = connections(200, body=b" " * (ci.MAX_RESPONSE_BYTES + 1))
        with patch("http.client.HTTPSConnection", large), refused("evidence limit"):
            api.get("x")


class StepTests(unittest.TestCase):
    def test_fork_named_staging_writes_false_outputs_without_an_api_request(self):
        ran = run_main(argv=[], api=None, head="staging", head_owner="fork/project")
        assert not ran.connected
        assert ran.lines == FALSE_OUTPUTS
        assert "Forks" in ran.summary

    def test_run_outside_the_pr_merge_ref_writes_false_outputs(self):
        source = Source(ordinary=True)
        ran = run_main(argv=ORDINARY_ARGV, api=source, ref="refs/heads/feature")
        assert not ran.connected
        assert ran.lines == FALSE_OUTPUTS
        assert "merge ref" in ran.summary

    def test_event_that_is_not_a_valid_pr_writes_false_outputs(self):
        cases = (
            ({"GITHUB_EVENT_NAME": "pull_request_target"}, 14, "not a PR"),
            ({"GITHUB_REPOSITORY": "example/pro ject"}, 14, "Invalid repository"),
            ({}, 15, "Invalid PR number"),
            ({"GITHUB_SHA": MERGE[:7]}, 14, "Invalid commit identity"),
        )
        for env, number, reason in cases:
            with self.subTest(env=env, number=number):
                source = Source(ordinary=True)
                ran = run_main(
                    argv=ORDINARY_ARGV,
                    api=source,
                    number=number,
                    env_changes=env,
                )
                assert not ran.connected
                assert ran.lines == FALSE_OUTPUTS
                assert reason in ran.summary

    def test_same_repository_promotion_writes_reuse_outputs(self):
        ran = run_main(argv=PROMOTION_ARGV, api=Source(), head="staging")
        assert ran.lines == [
            "reuse=true",
            "ordinary=false",
            "superseded=false",
            f"reuse_url={ATTEMPT}",
            "ordinary_url=",
            "reuse_aggregate_url=",
        ]

    def test_promotion_names_the_aggregate_job(self):
        argv = [*PROMOTION_ARGV, "--aggregate", "unit / linux"]
        ran = run_main(argv=argv, api=Source(), head="staging")
        aggregate = f"https://github.com/{REPO}/actions/runs/123/job/501"
        assert ran.lines[0] == "reuse=true"
        assert ran.lines[-1] == f"reuse_aggregate_url={aggregate}"

    def test_promotion_with_an_unselected_suite_job_writes_false_outputs(self):
        source = Source()
        added = source.job("unit / additional", job_id=503, conclusion="failure")
        source.jobs.append(added)
        ran = run_main(argv=PROMOTION_ARGV, api=source, head="staging")
        assert ran.lines == FALSE_OUTPUTS
        assert "unrecognized job" in ran.summary

    def test_aggregate_must_be_a_selected_job(self):
        argv = [*PROMOTION_ARGV, "--aggregate", "unit / other"]
        ran = run_main(argv=argv, api=Source(), head="staging")
        assert not ran.connected
        assert ran.lines == FALSE_OUTPUTS
        assert "aggregate is not a selected" in ran.summary

    def test_same_repository_label_writes_ordinary_outputs(self):
        ran = run_main(argv=ORDINARY_ARGV, api=Source(ordinary=True))
        assert ran.lines == [
            "reuse=false",
            "ordinary=true",
            "superseded=false",
            "reuse_url=",
            f"ordinary_url={ATTEMPT}",
            "reuse_aggregate_url=",
        ]

    def test_label_reuses_a_fresh_label_run_with_both_modes_configured(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="failure")
        source.jobs[0]["conclusion"] = "failure"
        source.add_label_run(run_id=150, age=timedelta(minutes=30), fresh="success")
        ran = run_main(argv=[*PROMOTION_ARGV, *ORDINARY_ARGV], api=source)
        assert ran.lines == [
            "reuse=false",
            "ordinary=true",
            "superseded=false",
            "reuse_url=",
            f"ordinary_url=https://github.com/{REPO}/actions/runs/150/attempts/1",
            "reuse_aggregate_url=",
        ]

    def test_invalid_arguments_write_false_outputs(self):
        cases = (
            [*ORDINARY_ARGV, "--ordinary-wait-seconds", "1801"],
            [*ORDINARY_ARGV, "--pr-grop", "PR tests"],
            # With abbreviations allowed, this repeats the wait and reuses the source.
            [*ORDINARY_ARGV, "--ordinary-wait", "0"],
            [*ORDINARY_ARGV, "-h"],
            [*ORDINARY_ARGV, "--help"],
            [*ORDINARY_ARGV, "--runner", "unknown=windows-latest"],
            [*ORDINARY_ARGV, "--runner", "PR tests=a", "--runner", "PR tests=b"],
        )
        for argv in cases:
            with self.subTest(argv=argv[len(ORDINARY_ARGV) :]):
                ran = run_main(argv=argv, api=Source(ordinary=True))
                assert not ran.connected
                assert ran.lines == FALSE_OUTPUTS
                assert ran.summary.startswith("Run fresh tests.")

    def test_mode_without_a_wait_runs_fresh(self):
        ordinary = ORDINARY_ARGV[: ORDINARY_ARGV.index("--ordinary-wait-seconds")]
        ran = run_main(argv=ordinary, api=Source(ordinary=True))
        assert ran.lines == FALSE_OUTPUTS
        assert "No wait is configured" in ran.summary
        promotion = [*PROMOTION_ARGV[:2], *PROMOTION_ARGV[4:]]
        ran = run_main(argv=promotion, api=Source(), head="staging")
        assert ran.lines == FALSE_OUTPUTS
        assert "No wait is configured" in ran.summary

    def test_unreadable_source_names_the_error(self):
        ran = run_main(argv=ORDINARY_ARGV, api=Broken())
        assert ran.lines == FALSE_OUTPUTS
        assert "(OSError: connection reset)" in ran.summary

    def test_fallback_after_a_newer_push_skips_fresh_tests(self):
        source = Source(ordinary=True)
        source.jobs[0]["conclusion"] = "failure"
        source.current_head = NEWER
        ran = run_main(argv=ORDINARY_ARGV, api=source)
        assert ran.lines == [*FALSE_OUTPUTS[:2], "superseded=true", *FALSE_OUTPUTS[3:]]
        assert ran.summary.startswith("Skip fresh tests. A newer PR revision")

    def test_fallback_on_the_current_or_an_unreadable_head_runs_fresh_tests(self):
        for head in (HEAD, None):
            with self.subTest(head=head):
                source = Source(ordinary=True)
                source.jobs[0]["conclusion"] = "failure"
                source.current_head = head
                ran = run_main(argv=ORDINARY_ARGV, api=source)
                assert ran.lines == FALSE_OUTPUTS
                assert ran.summary.startswith("Run fresh tests. A selected job")

    def test_promotion_fallback_is_never_superseded(self):
        source = Source()
        source.jobs[0]["conclusion"] = "failure"
        source.current_head = NEWER
        ran = run_main(argv=PROMOTION_ARGV, api=source, head="staging")
        assert ran.lines == FALSE_OUTPUTS
        assert all(path != "git/ref/pull/14/head" for path, _ in source.requests)


if __name__ == "__main__":
    unittest.main()
