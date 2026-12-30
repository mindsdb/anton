"""Re-fetch every verified web font and check it against its pinned hash (ENG-5738).

  python scripts/check_web_fonts.py [FONTS_JSON]

Reads anton/core/artifacts/styles/fonts.json by default. For each family and
weight: the stylesheet and its woff2 must answer, each must match its sha384
SRI hash, and the stylesheet must name exactly that woff2 file. A changed or
missing file would leave pages in system fonts (or blocked by the browser's
integrity check), so any difference fails. Exits 1 and lists every failure.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "anton/core/artifacts/styles/fonts.json"


def _sri(data: bytes) -> str:
    return "sha384-" + base64.b64encode(hashlib.sha384(data).digest()).decode()


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "anton-font-check"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 — the pinned https URLs
        return response.read()


def check_weight(family: str, weight: dict) -> list[str]:
    problems = []
    for kind in ("css", "woff2"):
        url = weight[kind]
        try:
            data = _fetch(url)
        except Exception as exc:  # noqa: BLE001 — every failure is reported, none stops the run
            problems.append(f"{family} {weight['weight']}: {url} did not load ({exc})")
            continue
        if _sri(data) != weight[f"{kind}_sri"]:
            problems.append(f"{family} {weight['weight']}: {url} does not match its pinned hash")
        if kind == "css" and weight["woff2"].rsplit("/", 1)[1] not in data.decode("utf-8", "replace"):
            problems.append(f"{family} {weight['weight']}: {url} does not name {weight['woff2']}")
    return problems


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT
    fonts = json.loads(path.read_text(encoding="utf-8"))["families"]
    jobs = [(f["family"], w) for f in fonts for w in f["weights"]]
    with ThreadPoolExecutor(max_workers=16) as pool:
        problems = [p for found in pool.map(lambda job: check_weight(*job), jobs) for p in found]
    for problem in problems:
        print(problem)
    print(f"checked {len(jobs)} weights of {len(fonts)} families: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
