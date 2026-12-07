"""The PR terminal accepts a complete staging source or a fresh suite."""

import shlex
import subprocess
from pathlib import Path

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"


def read(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def test_promotion_inventory_matches_the_staging_publisher_and_runner_matrix():
    pr = read("pr-tests.yml")
    assert pr[True]["pull_request"]["types"] == ["opened", "reopened", "synchronize"]
    assert pr["concurrency"] == {"group": "anton-pr-tests-${{ github.event.pull_request.number }}", "cancel-in-progress": True}
    jobs = pr["jobs"]
    evidence = jobs["evidence"]
    assert "head.repo.full_name == github.repository" in evidence["if"]
    assert "github.head_ref == 'staging' && github.base_ref == 'main'" in evidence["if"]
    assert evidence["steps"][0]["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    args = shlex.split(evidence["steps"][1]["run"].split("python3 scripts/ci_pr_evidence.py", 1)[1].replace("\\\n", " "))
    assert args[args.index("--source-workflow") + 1] == "publish-staging.yml"
    assert args[args.index("--promotion-wait-seconds") + 1] == "360"
    assert args[args.index("--complete-prefix") + 1] == "unit-tests / "
    caller = read("publish-staging.yml")["jobs"]["unit-tests"]
    assert jobs["fresh-tests"]["uses"] == caller["uses"] == "./.github/workflows/tests.yml"
    assert "pull_request" not in read("tests.yml")[True]
    suites = read("tests.yml")["jobs"]
    expected = {}
    for name, job in suites.items():
        shards = job.get("strategy", {}).get("matrix", {}).get("shard", [None])
        for shard in shards:
            hosted = "unit-tests / " + name + (f" ({shard})" if shard is not None else "")
            expected[hosted] = job["runs-on"]
    actual = {args[i + 1]: "ubuntu-latest" for i, value in enumerate(args) if value == "--group"}
    actual.update(dict(args[i + 1].split("=") for i, value in enumerate(args) if value == "--runner"))
    assert actual == expected


@pytest.mark.parametrize("source,reuse,url,fresh,ok", [
    ("skipped", "", "", "success", True),
    ("failure", "", "", "success", True),
    ("success", "true", "https://github.com/example", "skipped", True),
    ("success", "false", "", "skipped", False),
    ("success", "true", "", "skipped", False),
    ("failure", "true", "https://github.com/example", "skipped", False),
    ("success", "false", "", "cancelled", False),
    ("success", "false", "", "failure", False),
])
def test_terminal_job_runs_the_source_check(source, reuse, url, fresh, ok, tmp_path):
    job = read("pr-tests.yml")["jobs"]["run-tests"]
    assert job["if"] == "always()" and set(job["needs"]) == {"evidence", "fresh-tests"}
    assert (subprocess.run(["bash", "-euc", job["steps"][0]["run"]], env={
        "EVIDENCE": source, "REUSE": reuse, "URL": url, "FRESH": fresh,
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }).returncode == 0) is ok
