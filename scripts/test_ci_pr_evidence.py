"""Only a complete, passing source attempt can replace this PR's tests."""

import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("ci_pr_evidence", Path(__file__).with_name("ci_pr_evidence.py"))
ci = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ci
spec.loader.exec_module(ci)

BASE, HEAD, MERGE, TREE = (digit * 40 for digit in "1234")
REPO = "example/project"


class Source:
    def __init__(self, ordinary=False):
        self.pr = ci.Pull(REPO, 14, "labeled", "main", "feature" if ordinary else "staging",
                          BASE, HEAD, MERGE, 200)
        self.workflow = "ordinary.yml" if ordinary else "staging.yml"
        self.groups = ["PR tests"] if ordinary else ["unit / linux", "unit / windows"]
        self.runners = {} if ordinary else {"unit / windows": {"windows-latest"}}
        self.ordinary = ordinary
        self.requests = []
        self.run = {
            "id": 123, "workflow_id": 10, "run_attempt": 1,
            "path": f".github/workflows/{self.workflow}", "head_branch": self.pr.head, "head_sha": HEAD,
            "event": "pull_request" if ordinary else "push", "repository": {"full_name": REPO},
            "head_repository": {"full_name": REPO}, "status": "in_progress", "conclusion": None,
            "display_title": f"PR 14 {MERGE} synchronize", "pull_requests": [{
                "number": 14, "base": {"ref": "main", "sha": BASE}, "head": {"ref": self.pr.head, "sha": HEAD},
            }] if ordinary else [],
        }
        self.jobs = [dict(name=name, id=501 + i, run_id=123, run_attempt=1, head_sha=HEAD,
                          labels=sorted(self.runners.get(name, {"ubuntu-latest"})),
                          status="completed", conclusion="success") for i, name in enumerate(self.groups)]
        self.extra_runs = []
        self.tree = TREE
        self.parents = [BASE, HEAD]
        self.ref_sha = MERGE
        self.latest = None

    def get(self, path, **query):
        self.requests.append((path, query))
        if path == "git/ref/pull/14/merge":
            return {"ref": "refs/pull/14/merge", "object": {"type": "commit", "sha": self.ref_sha}}
        if path == f"git/commits/{MERGE}":
            return {"sha": MERGE, "parents": [{"sha": s} for s in self.parents], "tree": {"sha": TREE}}
        if path == f"git/commits/{HEAD}":
            return {"sha": HEAD, "tree": {"sha": self.tree}}
        if path == f"actions/workflows/{self.workflow}":
            return {"path": f".github/workflows/{self.workflow}", "id": 10}
        if path == "actions/workflows/10/runs":
            return {"workflow_runs": copy.deepcopy([self.run] + self.extra_runs)}
        if path == "actions/runs/123/attempts/1/jobs":
            return {"total_count": len(self.jobs), "jobs": copy.deepcopy(self.jobs)}
        if path == "actions/runs/123":
            return copy.deepcopy(self.latest if self.latest is not None else self.run)
        raise AssertionError(f"unexpected request {path}")

    def check(self, **options):
        return ci.find_evidence(self, self.pr, self.workflow, self.groups, self.runners,
                                [] if self.ordinary else ["unit / "], options.pop("wait", 0),
                                ordinary=self.ordinary, **options)


class EvidenceTests(unittest.TestCase):
    def test_passed_group_ready_while_staging_publishes(self):
        source = Source()
        source.jobs.append(dict(name="publish", id=510, status="in_progress"))
        result = source.check()
        self.assertEqual(result.url, f"https://github.com/{REPO}/actions/runs/123/attempts/1")
        self.assertIn("/job/501", result.summary())
        self.assertIn("/job/502", result.summary())
        self.assertNotIn("publish", result.summary())

    def test_missing_failed_skipped_duplicate_and_partial_inventories_run_fresh(self):
        for case in ("missing", "failed", "skipped", "duplicate", "new group member", "runner",
                     "job attempt", "different run", "job sha", "group pending", "workflow failed", "cancelled"):
            with self.subTest(case=case):
                source = Source()
                if case == "missing":
                    source.jobs.pop()
                elif case == "duplicate":
                    source.jobs.append(dict(source.jobs[0]))
                elif case == "new group member":
                    source.jobs.append(dict(source.jobs[0], name="unit / additional"))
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
                elif case in {"workflow failed", "cancelled"}:
                    source.run.update(status="completed", conclusion="failure" if case == "workflow failed" else "cancelled")
                else:
                    source.jobs[0]["conclusion"] = "failure" if case == "failed" else "skipped"
                with self.assertRaises(ci.Unavailable):
                    source.check()

    def test_wrong_source_never_attests_a_promotion(self):
        for field, value in {
            "workflow_id": 11, "path": ".github/workflows/unrelated.yml", "head_branch": "main",
            "event": "workflow_dispatch", "head_sha": BASE, "repository": {"full_name": "other/place"},
            "head_repository": {"full_name": "other/place"},
        }.items():
            with self.subTest(field=field):
                source = Source()
                source.run[field] = value
                with self.assertRaisesRegex(ci.Unavailable, "No matching source"):
                    source.check()

    def test_mismatched_tree_merge_parents_or_ref(self):
        for field, value in (("tree", BASE), ("parents", [BASE, MERGE]), ("ref_sha", HEAD)):
            with self.subTest(field=field):
                source = Source()
                setattr(source, field, value)
                with self.assertRaises(ci.Unavailable):
                    source.check()
                self.assertFalse(any(path.startswith("actions/") for path, _ in source.requests))

    def test_attempt_replaced_or_run_cancelled_during_job_lookup(self):
        for fields in ({"run_attempt": 2}, {"status": "completed", "conclusion": "cancelled"}):
            with self.subTest(fields=fields):
                source = Source()
                source.latest = dict(source.run, **fields)
                with self.assertRaisesRegex(ci.Unavailable, "attempt changed"):
                    source.check()

    def test_ordinary_labels_use_earlier_producer_for_the_same_tested_merge(self):
        source = Source(ordinary=True)
        source.extra_runs.append(dict(source.run, id=199, display_title=f"PR 14 {MERGE} labeled"))
        source.extra_runs.append(dict(source.run, id=210))
        self.assertIn("PR tests", source.check().summary())
        self.assertIn(("actions/workflows/10/runs", {"head_sha": HEAD, "event": "pull_request",
                                                     "branch": "feature", "per_page": 30}), source.requests)

    def test_independent_deploy_failure_preserves_a_passing_ordinary_test_group(self):
        source = Source(ordinary=True)
        source.run.update(status="completed", conclusion="failure")
        self.assertIn("PR tests", source.check().summary())

    def test_ordinary_labels_reject_an_unrelated_or_unproven_run(self):
        for fields in ({"display_title": f"PR 14 {HEAD} synchronize"}, {"display_title": f"PR 15 {MERGE} opened"},
                       {"display_title": f"PR 14 {MERGE} unlabeled"}, {"status": "completed", "conclusion": "cancelled"},
                       {"id": 200}, {"pull_requests": []}, {"event": "push"}):
            with self.subTest(fields=fields):
                source = Source(ordinary=True)
                source.run.update(fields)
                with self.assertRaises(ci.Unavailable):
                    source.check()
        source = Source(ordinary=True)
        source.run["pull_requests"][0]["base"]["sha"] = MERGE
        with self.assertRaises(ci.Unavailable):
            source.check()

    def test_ordinary_commit_push_runs_fresh_before_looking_for_results(self):
        source = Source(ordinary=True)
        source.pr = replace(source.pr, action="synchronize")
        with self.assertRaises(ci.Unavailable):
            source.check()
        self.assertEqual(source.requests, [])

    def test_newer_failed_producer_prevents_reuse_of_an_older_success(self):
        source = Source(ordinary=True)
        source.extra_runs.append(dict(source.run, id=130, status="completed", conclusion="cancelled"))
        with self.assertRaises(ci.Unavailable):
            source.check()

    def test_missing_source_never_waits(self):
        source = Source()
        source.run["head_branch"] = "old"
        with self.assertRaises(ci.Unavailable):
            source.check(wait=30, sleep=lambda _: self.fail("waited for a missing producer"))

    def test_known_producer_may_finish_within_the_budget(self):
        source = Source(ordinary=True)
        source.jobs[0].update(status="in_progress", conclusion=None)
        slept = []

        def finish(seconds):
            slept.append(seconds)
            source.jobs[0].update(status="completed", conclusion="success")

        self.assertIn("PR tests", source.check(wait=30, clock=lambda: sum(slept), sleep=finish).summary())
        self.assertEqual(slept, [30])

    def test_pending_producer_at_deadline_runs_fresh(self):
        source = Source(ordinary=True)
        source.jobs[0].update(status="in_progress", conclusion=None)
        slept = []
        with self.assertRaisesRegex(ci.Unavailable, "incomplete"):
            source.check(wait=5, clock=lambda: sum(slept), sleep=slept.append)
        self.assertEqual(slept, [5])

    def test_fork_named_staging_writes_false_outputs_without_an_api_request(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = Source()
            pr = {"number": 14, "base": {"repo": {"full_name": REPO}, "ref": "main", "sha": BASE},
                  "head": {"repo": {"full_name": "fork/project"}, "ref": "staging", "sha": HEAD}}
            (folder / "event").write_text(json.dumps({"number": 14, "action": "opened", "repository": {"full_name": REPO},
                                                       "pull_request": pr}))
            env = {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_EVENT_PATH": str(folder / "event"),
                   "GITHUB_REPOSITORY": REPO, "GITHUB_SHA": MERGE, "GITHUB_RUN_ID": "200",
                   "GITHUB_REF": "refs/pull/14/merge", "GITHUB_OUTPUT": str(folder / "output"),
                   "GITHUB_STEP_SUMMARY": str(folder / "summary")}
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", ["evidence"]), patch.object(ci, "GitHub") as api:
                ci.main()
            api.assert_not_called()
            self.assertEqual((folder / "output").read_text().splitlines(),
                             ["reuse=false", "ordinary=false", "reuse_url=", "ordinary_url="])
            self.assertIn("Forks", (folder / "summary").read_text())


if __name__ == "__main__":
    unittest.main()
