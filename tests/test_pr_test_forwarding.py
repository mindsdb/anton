"""The PR terminal accepts a complete staging source or a fresh suite."""

import shlex
import subprocess
from pathlib import Path

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
SOURCE_URL = "https://github.com/example"


def read(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def test_prs_to_factory_m0_run_the_suite_too():
    # The evidence job reuses staging's results only for staging into main, so
    # a PR to factory-m0 runs the fresh suite, the Windows job included.
    assert read("pr-tests.yml")[True]["pull_request"]["branches"] == ["main", "staging", "factory-m0"]


def test_promotion_inventory_matches_the_staging_publisher_and_runner_matrix():
    pr = read("pr-tests.yml")
    assert pr[True]["pull_request"]["types"] == ["opened", "reopened", "synchronize"]
    assert pr["concurrency"] == {"group": "anton-pr-tests-${{ github.event.pull_request.number }}", "cancel-in-progress": True}
    jobs = pr["jobs"]
    evidence = jobs["evidence"]
    assert "head.repo.full_name == github.repository" in evidence["if"]
    assert "github.head_ref == 'staging' && github.base_ref == 'main'" in evidence["if"]
    assert evidence["outputs"] == {
        "reuse": "${{ steps.source.outputs.reuse }}",
        "url": "${{ steps.source.outputs.reuse_url }}",
    }
    assert evidence["steps"][0]["uses"] == "actions/checkout@11d5960a326750d5838078e36cf38b85af677262"
    assert evidence["steps"][0]["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    assert evidence["steps"][1]["id"] == "source"
    args = shlex.split(evidence["steps"][1]["run"].split("python3 scripts/ci_pr_evidence.py", 1)[1].replace("\\\n", " "))
    assert args[args.index("--source-workflow") + 1] == "publish-staging.yml"
    assert args[args.index("--promotion-wait-seconds") + 1] == "360"
    assert args[args.index("--complete-prefix") + 1] == "unit-tests / "
    caller = read("publish-staging.yml")["jobs"]["unit-tests"]
    assert jobs["fresh-tests"]["needs"] == "evidence"
    assert jobs["fresh-tests"]["if"] == "${{ !cancelled() && needs.evidence.outputs.reuse != 'true' }}"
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


@pytest.mark.parametrize("source,reuse,url,fresh,ok,canceled", [
    ("skipped", "", "", "success", True, False),
    ("failure", "", "", "success", True, False),
    ("success", "true", SOURCE_URL, "skipped", True, False),
    ("success", "true", "", "skipped", False, False),
    ("failure", "true", SOURCE_URL, "skipped", False, False),
    ("success", "false", "", "failure", False, False),
    # A timed-out evidence job leaves the fresh tests to decide.
    ("cancelled", "", "", "success", True, False),
    ("cancelled", "", "", "failure", False, False),
    # A canceled run cancels the fresh tests, or skips them without a reuse claim.
    # A superseded ordinary revision reports a skipped evidence job and canceled fresh tests.
    ("success", "false", "", "skipped", False, True),
    ("success", "false", "", "cancelled", False, True),
    ("skipped", "", "", "cancelled", False, True),
    ("cancelled", "", "", "skipped", False, True),
    ("cancelled", "", "", "cancelled", False, True),
])
def test_terminal_job_runs_the_source_check(source, reuse, url, fresh, ok, canceled, tmp_path):
    job = read("pr-tests.yml")["jobs"]["run-tests"]
    assert job["if"] == "always()" and set(job["needs"]) == {"evidence", "fresh-tests"}
    assert job["permissions"] == {}
    assert job["steps"][0]["env"] == {
        "EVIDENCE": "${{ needs.evidence.result }}",
        "REUSE": "${{ needs.evidence.outputs.reuse }}",
        "URL": "${{ needs.evidence.outputs.url }}",
        "FRESH": "${{ needs.fresh-tests.result }}",
    }
    assert job["steps"][-1] == {"name": "Reject cancellation", "if": "cancelled()", "run": "exit 1"}
    result = subprocess.run(["bash", "-euc", job["steps"][0]["run"]], env={
        "EVIDENCE": source, "REUSE": reuse, "URL": url, "FRESH": fresh,
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }, capture_output=True, text=True)
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    assert result.stdout.count("::error title=PR tests canceled::") == int(canceled), result.stdout
