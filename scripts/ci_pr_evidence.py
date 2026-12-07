"""Find completed GitHub Actions tests for the exact revision of this PR.

Ordinary PR producers set run-name to "PR <number> <github.sha> <event.action>".
Actions' REST head_sha identifies the PR branch tip, not the merge commit tested.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlencode


SHA = re.compile(r"[0-9a-f]{40}")
FILE = re.compile(r"[A-Za-z0-9_.-]+\.ya?ml")
PRODUCER_ACTIONS = ("opened", "reopened", "synchronize")
PENDING = {"requested", "queued", "in_progress", "waiting", "pending"}


class Unavailable(Exception):
    """Current evidence cannot authorize reuse; the caller runs fresh tests."""


def require(condition, reason):
    if not condition:
        raise Unavailable(reason)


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
    def from_event(cls, env, event):
        require(env["GITHUB_EVENT_NAME"] == "pull_request", "This event is not a pull request.")
        repo = env["GITHUB_REPOSITORY"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo), "Invalid repository.")
        pr = event["pull_request"]
        number = pr["number"]
        require(type(number) is int and number > 0 and event["number"] == number, "Invalid PR number.")
        require(env["GITHUB_REF"] == f"refs/pull/{number}/merge", "The workflow is not testing the PR merge ref.")
        base, head = pr["base"], pr["head"]
        require(all(r and r["full_name"] == repo for r in (event["repository"], base["repo"], head["repo"])),
                "Forks and unavailable source repositories run fresh tests.")
        merge = env["GITHUB_SHA"]
        require(all(SHA.fullmatch(s) for s in (base["sha"], head["sha"], merge)), "Invalid commit identity.")
        return cls(repo, number, event["action"], base["ref"], head["ref"], base["sha"], head["sha"],
                   merge, int(env["GITHUB_RUN_ID"]))

    @property
    def promotion(self):
        return self.head == "staging" and self.base == "main"


class GitHub:
    def __init__(self, repository, token):
        self.path = f"/repos/{repository}/"
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                        "User-Agent": "ci-pr-evidence", "X-GitHub-Api-Version": "2022-11-28"}

    def get(self, path, **query):
        connection = http.client.HTTPSConnection("api.github.com", timeout=8)
        try:
            connection.request("GET", self.path + path + ("?" + urlencode(query) if query else ""),
                               headers=self.headers)
            response = connection.getresponse()
            require(response.status == 200, f"GitHub returned HTTP {response.status}.")
            raw = response.read(4_000_001)
            require(len(raw) <= 4_000_000, "GitHub response exceeded the evidence limit.")
            return json.loads(raw)
        finally:
            connection.close()


def current_merge(api, pr):
    ref = api.get(f"git/ref/pull/{pr.number}/merge")
    require(ref["ref"] == f"refs/pull/{pr.number}/merge" and ref["object"]["type"] == "commit"
            and ref["object"]["sha"] == pr.merge_sha, "The current PR merge ref differs from this run.")


def same_source(run, pr, workflow, ordinary):
    if not (run["path"] == workflow["path"] and run["workflow_id"] == workflow["id"]
            and run["repository"]["full_name"] == run["head_repository"]["full_name"] == pr.repository
            and run["head_branch"] == pr.head and run["head_sha"] == pr.head_sha):
        return False
    if not ordinary:
        return run["event"] == "push"
    titles = {f"PR {pr.number} {pr.merge_sha} {action}" for action in PRODUCER_ACTIONS}
    if run["event"] != "pull_request" or run["display_title"] not in titles or run["id"] >= pr.run_id:
        return False
    return any(p["number"] == pr.number and p["base"]["sha"] == pr.base_sha
               and p["base"]["ref"] == pr.base and p["head"]["sha"] == pr.head_sha
               and p["head"]["ref"] == pr.head for p in run["pull_requests"])


def attempt_jobs(api, run):
    path = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs"
    jobs = []
    for page in range(1, 6):
        batch = api.get(path, page=page, per_page=100)
        jobs.extend(batch["jobs"])
        if len(jobs) == batch["total_count"]:
            return jobs
        require(len(batch["jobs"]) == 100, "Incomplete source job inventory.")
    raise Unavailable("Source job inventory exceeded five pages.")


@dataclass(frozen=True)
class Evidence:
    url: str
    jobs: tuple

    def summary(self):
        return "Verified [source attempt](" + self.url + ") and " + ", ".join(
            f"[{name}]({url})" for name, url in self.jobs) + "."


def job_evidence(jobs, expected, runners, prefixes, run, pr):
    names = Counter(job["name"] for job in jobs)
    require(not any(count > 1 for name, count in names.items() if name in expected),
            "A selected job has duplicate results.")
    require(not any(name.startswith(tuple(prefixes)) and name not in expected for name in names),
            "The reusable test suite contains an unrecognized job.")
    links = []
    for job in jobs:
        name = job["name"]
        if name not in expected:
            continue
        require(job["run_id"] == run["id"] and job["run_attempt"] == run["run_attempt"]
                and job["head_sha"] == pr.head_sha, "A job belongs to a different source revision or attempt.")
        if job["status"] in PENDING:
            continue
        require(job["status"] == "completed" and job["conclusion"] == "success",
                "A selected job did not pass.")
        require(set(job["labels"]) == runners.get(name, {"ubuntu-latest"}),
                "A selected job used a different runner.")
        require(type(job["id"]) is int and job["id"] > 0, "A source job has no valid ID.")
        links.append((name, f"https://github.com/{pr.repository}/actions/runs/{run['id']}/job/{job['id']}"))
    if len(links) == len(expected):
        return Evidence(f"https://github.com/{pr.repository}/actions/runs/{run['id']}/attempts/{run['run_attempt']}",
                        tuple(sorted(links)))
    return None


def acceptable_state(run, *, ordinary):
    if run["status"] in PENDING:
        return run["conclusion"] is None
    # A deployment or installer may fail after the ordinary PR test check passed.
    # Each selected test job still needs a green conclusion in this attempt.
    conclusions = {"success", "failure"} if ordinary else {"success"}
    return run["status"] == "completed" and run["conclusion"] in conclusions


def find_evidence(api, pr, filename, groups, runners, prefixes, wait, *, ordinary=False,
                  clock=time.monotonic, sleep=time.sleep):
    require(filename and FILE.fullmatch(filename) and groups, "No eligible test group is configured.")
    expected = set(groups)
    require(len(expected) == len(groups), "The requested test inventory contains duplicate jobs.")
    require(all(prefix and any(name.startswith(prefix) for name in expected) for prefix in prefixes),
            "The configured suite prefix does not select any expected job.")
    require(pr.promotion != ordinary and (not ordinary or pr.action in {"labeled", "unlabeled"}),
            "This event requires fresh tests.")
    current_merge(api, pr)
    merge = api.get(f"git/commits/{pr.merge_sha}")
    require(merge["sha"] == pr.merge_sha and [p["sha"] for p in merge["parents"]] == [pr.base_sha, pr.head_sha],
            "The tested merge does not join the expected base and head.")
    if not ordinary:
        source = api.get(f"git/commits/{pr.head_sha}")
        require(source["sha"] == pr.head_sha and SHA.fullmatch(source["tree"]["sha"])
                and merge["tree"]["sha"] == source["tree"]["sha"], "The tested trees differ.")
    workflow = api.get(f"actions/workflows/{filename}")
    require(workflow["path"] == f".github/workflows/{filename}" and type(workflow["id"]) is int,
            "The source workflow identity differs.")
    result = api.get(f"actions/workflows/{workflow['id']}/runs", head_sha=pr.head_sha,
                     event="pull_request" if ordinary else "push", branch=pr.head, per_page=30)
    runs = [r for r in result["workflow_runs"] if same_source(r, pr, workflow, ordinary)]
    require(runs, "No matching source run.")
    run = max(runs, key=lambda r: r["id"])
    require(type(run["id"]) is int and run["id"] > 0, "Invalid source run ID.")
    deadline = clock() + wait
    while True:
        require(acceptable_state(run, ordinary=ordinary) and type(run["run_attempt"]) is int and run["run_attempt"] > 0,
                "The source run failed, was cancelled, or has no valid attempt.")
        evidence = job_evidence(attempt_jobs(api, run), expected, runners, prefixes, run, pr)
        if evidence:
            # A rerun can replace the attempt while the paginated job inventory is being read.
            latest = api.get(f"actions/runs/{run['id']}")
            require(same_source(latest, pr, workflow, ordinary) and latest["id"] == run["id"]
                    and latest["run_attempt"] == run["run_attempt"] and acceptable_state(latest, ordinary=ordinary),
                    "The source attempt changed during verification.")
            current_merge(api, pr)
            return evidence
        require(run["status"] in PENDING and clock() < deadline, "The source group is incomplete.")
        sleep(min(30, max(0, deadline - clock())))
        latest = api.get(f"actions/runs/{run['id']}")
        require(same_source(latest, pr, workflow, ordinary) and latest["id"] == run["id"],
                "The source run identity changed.")
        run = latest


def seconds(value):
    value = int(value)
    if not 0 <= value <= 1800:
        raise argparse.ArgumentTypeError("wait must be between 0 and 1800 seconds")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-workflow")
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--complete-prefix", action="append", default=[])
    parser.add_argument("--pr-workflow")
    parser.add_argument("--pr-group", action="append", default=[])
    parser.add_argument("--runner", action="append", default=[], metavar="JOB=LABEL[,LABEL]")
    parser.add_argument("--promotion-wait-seconds", type=seconds, default=0)
    parser.add_argument("--ordinary-wait-seconds", type=seconds, default=900)
    args = parser.parse_args()
    result = {"reuse": "false", "ordinary": "false", "reuse_url": "", "ordinary_url": ""}
    try:
        runners = {}
        for override in args.runner:
            name, separator, labels = override.rpartition("=")
            require(separator and name in args.group + args.pr_group and name not in runners and labels,
                    "A configured runner override does not identify one selected job.")
            runners[name] = set(labels.split(","))
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        pr = Pull.from_event(os.environ, event)
        api = GitHub(pr.repository, os.environ["GH_TOKEN"])
        if pr.promotion:
            evidence = find_evidence(api, pr, args.source_workflow, args.group, runners, args.complete_prefix,
                                     args.promotion_wait_seconds)
            key = "reuse"
        else:
            evidence = find_evidence(api, pr, args.pr_workflow, args.pr_group, runners, [],
                                     args.ordinary_wait_seconds, ordinary=True)
            key = "ordinary"
        result[key] = "true"
        result[key + "_url"] = evidence.url
        summary = evidence.summary()
    except Unavailable as exc:
        summary = f"Run fresh tests. {exc}"
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
        summary = "Run fresh tests. Source evidence could not be read or validated."
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        for key, value in result.items():
            print(f"{key}={value}", file=output)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        print(summary, file=output)


if __name__ == "__main__":
    main()
