#!/usr/bin/env python3
"""Fail a CI job whose pytest JUnit report holds a skipped case, or no case.

The jobs that call this exist to run cases the Linux unit shards skip, such as
the browser checks, the office checks, and the case-insensitive file system
cases. If those cases skipped here too, the job would pass having run nothing
it exists for. An xfail counts as a skip, because pytest records it as
`<skipped>`.

Each skipped case is printed as a GitHub error annotation with its reason, so
the failed job names the case without a search through the pytest output.

Logic lives here rather than inline in the workflow so that
tests/test_ci_sharding.py can run it against reports pytest itself wrote.
Stdlib only: the workflow runs it with the runner's own `python3`.

Usage:
    require_no_skips.py REPORT.xml
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from typing import NamedTuple


class SkippedCase(NamedTuple):
    case_id: str
    reason: str


class Report(NamedTuple):
    total: int
    skipped: list[SkippedCase]


def read_report(*, path: str) -> Report:
    """Return how many cases the report holds and which of them skipped."""
    cases = list(ET.parse(path).getroot().iter("testcase"))
    skipped = []
    for case in cases:
        marker = case.find("skipped")
        if marker is not None:
            case_id = f"{case.get('classname', '')}::{case.get('name', '')}"
            skipped.append(SkippedCase(case_id=case_id, reason=marker.get("message") or ""))
    return Report(total=len(cases), skipped=skipped)


def _annotation(*, text: str) -> str:
    # GitHub reads a workflow command up to the end of its line; these escapes
    # keep a multi-line reason inside one annotation.
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(*, argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: require_no_skips.py REPORT.xml", file=sys.stderr)
        return 2
    report = read_report(path=args[0])
    if report.total == 0:
        print(f"::error::{_annotation(text=args[0])} holds no test case, so this job ran nothing")
        return 1
    for case in report.skipped:
        print(f"::error::{_annotation(text=case.case_id)} skipped, and this job requires every case to run: "
              f"{_annotation(text=case.reason)}")
    print(f"{report.total} cases, {len(report.skipped)} skipped")
    return 1 if report.skipped else 0


if __name__ == "__main__":
    sys.exit(main())
