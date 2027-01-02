"""Formal TLA+ model-checking tests via `everystate` (no JVM required).

Reads `formal/tla/manifest.json` and verifies:
1. Every `.tla` and `.cfg` file under `formal/tla/` is registered in `manifest.json`.
2. Every canonical target-design `.cfg` exhaustively passes (exit 0, status="ok").
3. Every current-code negative-mutation `.cfg` fails with its expected exit code
   (12 for invariant violation, 13 for liveness violation) and violated property name —
   proving the checks are non-vacuous and catch real regressions.

Set `ANTON_REQUIRE_FORMAL=1` (as in the `formal-verification` CI job) to fail hard
when the `everystate` binary is unavailable instead of skipping.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TLA_DIR = REPO_ROOT / "formal" / "tla"
MANIFEST_PATH = TLA_DIR / "manifest.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _everystate_cmd() -> list[str] | None:
    env_bin = os.environ.get("EVERYSTATE_BIN", "").strip()
    if env_bin:
        return [env_bin]
    direct = shutil.which("everystate")
    if direct:
        return [direct]
    return None


def _require_everystate() -> list[str]:
    cmd = _everystate_cmd()
    if cmd is not None:
        return cmd
    msg = (
        "everystate CLI not found (install `everystate@0.4.6` or set EVERYSTATE_BIN). "
        "Skipping formal checks outside the `formal-verification` CI job."
    )
    if os.environ.get("ANTON_REQUIRE_FORMAL") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


def _run_everystate(cmd_prefix: list[str], spec: Path, cfg: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [*cmd_prefix, "-json", "-config", str(cfg), str(spec)],
        capture_output=True,
        text=True,
        check=False,
    )
    payload: dict = {}
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            payload = json.loads(stripped)
            break
    if not payload:
        payload = {"stdout": proc.stdout, "stderr": proc.stderr}
    return proc.returncode, payload


def test_formal_tla_manifest_covers_every_file() -> None:
    """Every `.tla` and `.cfg` in `formal/tla/` must be registered in `manifest.json`."""
    expected_tla = {entry["file"] for entry in MANIFEST["specs"]}
    expected_cfg = {entry["passing_config"] for entry in MANIFEST["specs"]}
    for entry in MANIFEST["specs"]:
        for mut in entry["mutations"]:
            expected_cfg.add(mut["config"])

    actual_tla = {p.name for p in TLA_DIR.glob("*.tla")}
    actual_cfg = {p.name for p in TLA_DIR.glob("*.cfg")}

    assert actual_tla == expected_tla, f"Unregistered or missing .tla files: {actual_tla ^ expected_tla}"
    assert actual_cfg == expected_cfg, f"Unregistered or missing .cfg files: {actual_cfg ^ expected_cfg}"


_PASSING_CASES = [
    pytest.param(entry["file"], entry["passing_config"], id=entry["name"])
    for entry in MANIFEST["specs"]
]

_MUTATION_CASES = [
    pytest.param(
        entry["file"],
        mut["config"],
        mut["expected_exit"],
        mut["expected_status"],
        mut["expected_property"],
        id=f"{entry['name']}::{mut['config'].removesuffix('.cfg')}",
    )
    for entry in MANIFEST["specs"]
    for mut in entry["mutations"]
]


@pytest.mark.parametrize(("spec_file", "cfg_file"), _PASSING_CASES)
def test_tla_target_design_passes(spec_file: str, cfg_file: str) -> None:
    cmd = _require_everystate()
    code, payload = _run_everystate(cmd, TLA_DIR / spec_file, TLA_DIR / cfg_file)
    assert code == 0, f"{spec_file} ({cfg_file}) failed with exit={code}: {payload}"
    assert payload.get("status") == "ok", f"{spec_file} ({cfg_file}) returned {payload}"


@pytest.mark.parametrize(
    ("spec_file", "cfg_file", "expected_exit", "expected_status", "expected_property"),
    _MUTATION_CASES,
)
def test_tla_current_code_mutation_caught(
    spec_file: str,
    cfg_file: str,
    expected_exit: int,
    expected_status: str,
    expected_property: str,
) -> None:
    cmd = _require_everystate()
    code, payload = _run_everystate(cmd, TLA_DIR / spec_file, TLA_DIR / cfg_file)
    assert code == expected_exit, f"{cfg_file}: expected exit={expected_exit}, got {code}: {payload}"
    assert payload.get("status") == expected_status, f"{cfg_file}: expected {expected_status}, got {payload}"
    if expected_status == "invariant":
        assert payload.get("name") == expected_property, (
            f"{cfg_file}: expected violated invariant {expected_property}, got {payload.get('name')}"
        )
