"""CI shards must keep every collected test, the jobs that run what the shards skip must fail
on a skip, and the stable check must fail on any failed job."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def collection_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    # Load the real hooks, including their option registration and validation.
    # Only record pytest's resulting collection; no copy of the shard algorithm.
    conftest = (_ROOT / "tests/conftest.py").read_text()
    conftest += """

_shard_test_deselected = []

def pytest_deselected(items):
    _shard_test_deselected.extend(item.nodeid for item in items)

def pytest_collection_finish(session):
    from pathlib import Path
    Path(session.config.rootpath, "collection.json").write_text(json.dumps({
        "selected": [item.nodeid for item in session.items],
        "deselected": _shard_test_deselected,
    }))
"""
    (project / "conftest.py").write_text(conftest)
    for number in range(16):
        folder = project / "tests" / ("nested" if number % 2 else "unit")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"test_example_{number}.py").write_text("""
import pytest

def test_plain():
    raise AssertionError("collection must not execute tests")

class TestCases:
    @pytest.mark.parametrize("value", ["alpha", "beta"])
    def test_parameter(self, value):
        raise AssertionError("collection must not execute tests")
""")
    return project


def _collect(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    environment.pop("PYTEST_ADDOPTS", None)
    environment["PYTHONPATH"] = str(_ROOT)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "--rootdir", str(project), "--confcutdir", str(project), *arguments],
        cwd=project, env=environment, capture_output=True, text=True, timeout=30,
    )


def _collected(project: Path, *arguments: str) -> dict[str, list[str]]:
    result = _collect(project, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads((project / "collection.json").read_text())


def test_four_shards_cover_every_item_once_and_keep_files_together(
    collection_project: Path, tmp_path: Path,
) -> None:
    baseline = _collected(collection_project)
    expected = {
        f"tests/{'nested' if number % 2 else 'unit'}/test_example_{number}.py::{case}"
        for number in range(16)
        for case in ("test_plain", "TestCases::test_parameter[alpha]", "TestCases::test_parameter[beta]")
    }
    assert set(baseline["selected"]) == expected
    assert len(baseline["selected"]) == len(expected)
    assert baseline["deselected"] == []
    shards = [
        _collected(collection_project, "--shard-index", str(index), "--shard-count", "4")
        for index in range(4)
    ]
    seen: set[str] = set()
    file_shards: dict[str, set[int]] = {}
    for index, shard in enumerate(shards):
        selected = set(shard["selected"])
        assert selected, f"shard {index} selected no fixture files"
        assert len(shard["selected"]) == len(selected)
        assert not seen.intersection(selected)
        seen.update(selected)
        assert set(shard["deselected"]) == expected - selected
        assert len(shard["deselected"]) == len(expected - selected)
        assert shard["selected"] == [item for item in baseline["selected"] if item in selected]
        for item in shard["selected"]:
            file_shards.setdefault(item.split("::", 1)[0], set()).add(index)
    assert seen == expected
    assert all(len(indices) == 1 for indices in file_shards.values())
    # Runner checkout locations must not alter the assignment.
    relocated = tmp_path / "another-checkout"
    shutil.copytree(collection_project, relocated)
    assert _collected(relocated, "--shard-index", "0", "--shard-count", "4") == shards[0]
    assert _collected(collection_project) == baseline


@pytest.mark.parametrize("arguments", [
    ("--shard-index", "0"),
    ("--shard-count", "4"),
    ("--shard-index", "0", "--shard-count", "0"),
    ("--shard-index", "0", "--shard-count", "-1"),
    ("--shard-index", "-1", "--shard-count", "4"),
    ("--shard-index", "4", "--shard-count", "4"),
    ("--shard-index", "wrong", "--shard-count", "4"),
    ("--shard-index", "0", "--shard-count", "wrong"),
])
def test_invalid_shard_options_fail_usage(collection_project: Path, arguments: tuple[str, ...]) -> None:
    result = _collect(collection_project, *arguments)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
    assert "shard" in result.stderr
    assert "unrecognized arguments" not in result.stderr


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load((_ROOT / ".github/workflows/tests.yml").read_text())


def test_workflow_runs_four_isolated_shards_and_concurrent_e2e(workflow: dict) -> None:
    jobs = workflow["jobs"]
    unit = jobs["unit-tests"]
    assert unit["runs-on"] == "ubuntu-latest"
    assert unit["strategy"]["matrix"]["shard"] == [0, 1, 2, 3]
    assert unit["strategy"]["fail-fast"] is False
    assert not unit.get("needs")
    step = next(step for step in unit["steps"] if "pytest tests/" in step.get("run", ""))
    command = step["run"]
    assert step["env"]["SHARD_INDEX"] == "${{ matrix.shard }}"
    assert '--shard-index "$SHARD_INDEX"' in command
    assert "--shard-count 4" in command
    assert "--ignore=tests/e2e" in command
    e2e = jobs["stub-e2e"]
    assert e2e["runs-on"] == "ubuntu-latest"
    assert not e2e.get("needs")
    assert any("pytest tests/e2e/" in step.get("run", "") for step in e2e["steps"])
    # Derived, not copied: a test job left out of `needs` would never block the check.
    assert set(jobs["run-tests"]["needs"]) == set(jobs) - {"run-tests"}
    condition = str(jobs["run-tests"]["if"]).replace("${{", "").replace("}}", "").strip()
    assert condition == "always()"


@pytest.mark.parametrize(("changed", "outcome"), [
    ((), "success"),
    *(((name,), outcome) for name in ("UNIT_RESULT", "E2E_RESULT", "SANDBOX_RESULT", "BROWSER_RESULT", "WINDOWS_RESULT")
      for outcome in ("failure", "cancelled", "skipped")),
    # A superseded run cancels several jobs at once and still gets one notice.
    (("UNIT_RESULT", "E2E_RESULT"), "cancelled"),
])
def test_aggregate_executes_actual_gate_for_each_job_outcome(
    workflow: dict, changed: tuple[str, ...], outcome: str,
) -> None:
    steps = [step for step in workflow["jobs"]["run-tests"]["steps"] if "run" in step]
    assert len(steps) == 1
    gate = steps[0]
    assert gate["env"] == {
        "UNIT_RESULT": "${{ needs.unit-tests.result }}",
        "E2E_RESULT": "${{ needs.stub-e2e.result }}",
        "SANDBOX_RESULT": "${{ needs.sandbox-packages.result }}",
        "BROWSER_RESULT": "${{ needs.native-browser.result }}",
        "WINDOWS_RESULT": "${{ needs.windows-installer.result }}",
    }
    # The gate reads the result of every job it needs, and of no other job.
    needs = workflow["jobs"]["run-tests"]["needs"]
    assert set(gate["env"].values()) == {f"${{{{ needs.{job}.result }}}}" for job in needs}
    environment = {name: "success" for name in gate["env"]}
    for name in changed:
        environment[name] = outcome
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", gate["run"]],
        env=environment, capture_output=True, text=True, timeout=5,
    )
    assert (result.returncode == 0) is (changed == ()), result.stdout + result.stderr
    notices = result.stdout.count("::error title=Tests canceled::")
    assert notices == int(outcome == "cancelled"), result.stdout


_SKIP_GATE = _ROOT / ".github/scripts/require_no_skips.py"

# The cases each job exists to run. The Linux unit shards skip every one of them.
_JOB_CASES = {
    "native-browser": (
        "tests/test_html_lint.py",
        "tests/test_tool_handlers_html_lint.py",
        "tests/test_landlock_launcher.py::test_the_launcher_refuses_where_landlock_is_unavailable",
        "tests/test_local_venv_provisioning.py::test_case_variant_pad_names_share_one_venv_lock",
        "tests/test_write_check.py::test_a_swapped_run_stops_when_the_step_changes_the_file_after_the_write_the_check_read"
        "[written-again-in-another-case]",
        "tests/test_write_check.py::test_a_project_root_given_in_another_letter_case_runs_its_scripts",
        "tests/test_write_check.py::test_a_saved_script_run_in_a_folder_spelled_in_another_case_stays_unread",
        "tests/test_write_check.py::test_a_saved_script_whose_own_folder_or_file_is_another_spelling_stays_unread"
        "[in-a-folder-spelled-in-another-case]",
        "tests/test_seatbelt.py::test_seatbelt_executes_in_the_assigned_worktree_and_denies_its_sibling",
    ),
    "sandbox-packages": (
        "tests/test_reading_files_skill.py",
        "tests/test_image_smoke.py",
        "tests/test_artifact_editor_ooxml.py",
        "tests/test_artifact_verify_backend.py",
        "tests/test_xlsx_office_check.py",
        "tests/test_office_open_check.py",
        "tests/test_cloud_turn_attachments.py::test_bmp_bytes_named_png_are_converted_not_shipped_as_raw",
        "tests/test_tool_reads_under_sandbox.py::test_the_size_comes_from_the_bytes_read",
    ),
}

# The scratchpad's send guard runs in a step of its own, with HTTP clients that no dependency group holds.
_GUARD_CASES = (
    "tests/test_send_guard.py",
    "tests/test_child_guard.py::test_a_refusal_looks_like_a_connection_error_and_is_always_printed",
)


@pytest.mark.parametrize(("job", "cases"), [*sorted(_JOB_CASES.items()), ("sandbox-packages", _GUARD_CASES)],
                         ids=[*sorted(_JOB_CASES), "sandbox-packages-send-guard"])
def test_a_job_that_runs_what_the_shards_skip_fails_on_a_skip(workflow: dict, job: str, cases: tuple[str, ...]) -> None:
    (command,) = [step["run"] for step in workflow["jobs"][job]["steps"] if f"{cases[0]} " in step.get("run", "") and "junitxml" in step["run"]]
    for case in cases:
        assert f"{case} " in command or f'"{case}"' in command, f"{job} no longer runs {case}"
    assert " -rs " in command
    report = re.search(r'--junitxml="([^"]+)"', command)
    assert report, f"{job} writes no JUnit report for the skip gate to read"
    gate = f'python3 .github/scripts/require_no_skips.py "{report.group(1)}"'
    # The step runs under `bash -e`, so the gate runs only after pytest passes, on its report.
    assert command.rstrip().endswith(gate)


def test_the_native_browser_job_hands_pytest_the_pinned_electron(workflow: dict) -> None:
    steps = [step.get("run", "") for step in workflow["jobs"]["native-browser"]["steps"]]
    (install,) = [index for index, run in enumerate(steps) if "electron.zip" in run]
    assert "shasum -a 256 -c -" in steps[install]
    assert 'echo "ANTON_HTML_LINT_BROWSER=$binary" >> "$GITHUB_ENV"' in steps[install]
    # The fresh binary's slow first page load happens in a step of its own,
    # through the call the tests make, before any timed case.
    (warm_up,) = [index for index, run in enumerate(steps) if "lint_html(page, cell_sandbox=None)" in run]
    (cases,) = [index for index, run in enumerate(steps) if "tests/test_html_lint.py" in run]
    assert install < warm_up < cases


_GATE_CASES = """
import pytest

def test_ran():
    pass

def test_skipped():
    pytest.skip("no browser on this host")

@pytest.mark.xfail(reason="a known gap")
def test_xfailed():
    raise AssertionError
"""


@pytest.mark.parametrize(("selected", "skipped", "reason"), [
    ("test_ran", None, None),
    ("test_ran or test_skipped", "test_skipped", "no browser on this host"),
    ("test_ran or test_xfailed", "test_xfailed", "a known gap"),
], ids=["every-case-ran", "a-case-skipped", "a-case-xfailed"])
def test_the_skip_gate_passes_only_a_report_where_every_case_ran(
    tmp_path: Path, selected: str, skipped: str | None, reason: str | None,
) -> None:
    result = _skip_gate(tmp_path=tmp_path, selected=selected)
    errors = [line for line in result.stdout.splitlines() if line.startswith("::error::")]
    if skipped is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert errors == []
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert errors == [
            f"::error::test_gate_cases::{skipped} skipped, and this job requires every case to run: {reason}"
        ]


def test_the_skip_gate_fails_a_report_with_no_case(tmp_path: Path) -> None:
    result = _skip_gate(tmp_path=tmp_path, selected="no_such_case")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "holds no test case, so this job ran nothing" in result.stdout


def _skip_gate(*, tmp_path: Path, selected: str) -> subprocess.CompletedProcess[str]:
    """Run pytest on a fixture module, then the skip gate on the report pytest wrote."""
    (tmp_path / "test_gate_cases.py").write_text(_GATE_CASES)
    report = tmp_path / "report.xml"
    environment = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    environment.pop("PYTEST_ADDOPTS", None)
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
         "--confcutdir", str(tmp_path), "-k", selected, f"--junitxml={report}", "test_gate_cases.py"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert report.is_file()
    return subprocess.run(
        [sys.executable, str(_SKIP_GATE), str(report)], capture_output=True, text=True, timeout=10,
    )
