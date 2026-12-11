#!/usr/bin/env python3
"""Run all TLA+ model checks and negative-mutation checks in `formal/tla/` via `everystate`.

Usage:
    python scripts/check_formal_tla.py
    EVERYSTATE_BIN=/path/to/everystate python scripts/check_formal_tla.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TLA_DIR = REPO_ROOT / "formal" / "tla"
MANIFEST = TLA_DIR / "manifest.json"


def find_everystate() -> list[str]:
    env_bin = os.environ.get("EVERYSTATE_BIN", "").strip()
    if env_bin:
        return [env_bin]
    direct = shutil.which("everystate")
    if direct:
        return [direct]
    npx = shutil.which("npx")
    if npx:
        return [npx, "--no-install", "everystate"]
    raise RuntimeError(
        "everystate CLI not found. Install with `npm install -g everystate@0.4.6` "
        "or set EVERYSTATE_BIN=/path/to/everystate."
    )


def run_check(cmd_prefix: list[str], spec_file: Path, cfg_file: Path) -> tuple[int, dict]:
    cmd = [*cmd_prefix, "-json", "-config", str(cfg_file), str(spec_file)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    last_line = ""
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            last_line = stripped
            break
    payload = json.loads(last_line) if last_line else {"raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    return proc.returncode, payload


def canonical_properties(cfg_file: Path) -> set[str]:
    """Names listed on the INVARIANT(S) and PROPERTY(IES) lines of a canonical config."""
    names: set[str] = set()
    for line in cfg_file.read_text(encoding="utf-8").splitlines():
        head, _, rest = line.strip().partition(" ")
        if head in {"INVARIANT", "INVARIANTS", "PROPERTY", "PROPERTIES"}:
            names.update(rest.split())
    return names


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cmd_prefix = find_everystate()

    started = time.monotonic()
    total = 0
    failures: list[str] = []

    for entry in manifest["specs"]:
        spec_path = TLA_DIR / entry["file"]
        pass_cfg = TLA_DIR / entry["passing_config"]
        total += 1
        code, payload = run_check(cmd_prefix, spec_path, pass_cfg)
        if code != 0 or payload.get("status") != "ok":
            failures.append(
                f"FAIL [passing] {entry['name']} ({pass_cfg.name}): "
                f"expected exit=0/ok, got exit={code} payload={payload}"
            )
            print(f"[FAIL] {entry['name']:30s} {pass_cfg.name:48s} exit={code}")
        elif payload.get("distinct") != entry.get("distinct_states"):
            # A weakened spec changes the state count, so a silent edit shows up here.
            failures.append(
                f"FAIL [distinct] {entry['name']} ({pass_cfg.name}): manifest pins "
                f"distinct_states={entry.get('distinct_states')}, run found {payload.get('distinct')}"
            )
            print(f"[FAIL] {entry['name']:30s} {pass_cfg.name:48s} distinct={payload.get('distinct')}")
        else:
            distinct = payload.get("distinct", "?")
            depth = payload.get("depth", "?")
            print(f"[ OK ] {entry['name']:30s} {pass_cfg.name:48s} exit=0  (distinct={distinct}, depth={depth})")

        checked_by_canonical = canonical_properties(pass_cfg)
        for mut in entry["mutations"]:
            mut_cfg = TLA_DIR / mut["config"]
            total += 1
            if mut["expected_property"] not in checked_by_canonical:
                failures.append(
                    f"FAIL [mutation] {entry['name']} ({mut_cfg.name}): "
                    f"{mut['expected_property']} is not checked by {pass_cfg.name}"
                )
            code, payload = run_check(cmd_prefix, spec_path, mut_cfg)
            exp_exit = mut["expected_exit"]
            exp_status = mut["expected_status"]
            exp_prop = mut["expected_property"]
            got_status = payload.get("status")
            got_name = payload.get("name")
            # For liveness (exit 13), everystate follows TLC 2.19 and omits property name in `name`.
            prop_ok = (exp_status == "liveness") or (got_name == exp_prop)
            if code != exp_exit or got_status != exp_status or not prop_ok:
                failures.append(
                    f"FAIL [mutation] {entry['name']} ({mut_cfg.name}): "
                    f"expected exit={exp_exit}/{exp_status}/{exp_prop}, "
                    f"got exit={code}/{got_status}/{got_name}"
                )
                print(f"[FAIL] {entry['name']:30s} {mut_cfg.name:48s} exit={code} ({got_status}:{got_name})")
            else:
                depth = payload.get("depth", "?")
                print(
                    f"[CATCH] {entry['name']:29s} {mut_cfg.name:48s} exit={code} "
                    f"({got_status}: {got_name or exp_prop}, depth={depth})"
                )

    elapsed = time.monotonic() - started
    print(f"\nChecked {total} configurations across {len(manifest['specs'])} TLA+ specs in {elapsed:.2f}s.")
    if failures:
        print("\nFailures:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
