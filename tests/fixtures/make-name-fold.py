"""Write name-fold.json, the fixture tests/test_start_gate.py checks the start gate's name fold against.

Run it with the Python whose Unicode version the fixture should carry, from
this folder: ``python3 make-name-fold.py``. It records, for each code point
that version assigns, what the fold below gives where that isn't the code
point itself, and each set of characters that NFC and ``str.casefold`` take
as one name, with the string they give.

The fold is the one anton's, cowork-server's and Cowork's start gates use to
tell whether two names a folder lists may find one entry on a disk that
ignores case: NFC, then lower case, then upper case, then lower case again,
then NFC, with no locale. It joins each character with what NFC and
``str.casefold`` give it, which this script checks, and more, such as the
dotless i with i, and both Python and TypeScript have it built in.
"""

import json
import sys
import unicodedata
from pathlib import Path


def fold(name: str) -> str:
    """``name`` as the start gate folds it."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).lower().upper().lower())


def main() -> None:
    assigned = [
        point for point in range(0x110000) if not 0xD800 <= point <= 0xDFFF and unicodedata.category(chr(point)) != "Cn"
    ]
    ranges: list[list[int]] = []
    for point in assigned:
        if ranges and ranges[-1][1] == point - 1:
            ranges[-1][1] = point
        else:
            ranges.append([point, point])
    folded = [[point, fold(chr(point))] for point in assigned if fold(chr(point)) != chr(point)]
    by_casefold: dict[str, list[str]] = {}
    for point in assigned:
        by_casefold.setdefault(unicodedata.normalize("NFC", chr(point)).casefold(), []).append(chr(point))
    joined = []
    for key, names in by_casefold.items():
        if key not in names and unicodedata.normalize("NFC", key).casefold() == key:
            names = [*names, key]
        if len(names) < 2:
            continue
        if len({fold(name) for name in names}) != 1:
            sys.exit(f"the fold keeps apart names str.casefold joins: {names!r}")
        joined.append(names)
    fixture = {
        "python": sys.version.split()[0],
        "unicode": unicodedata.unidata_version,
        "assigned": ranges,
        "folded": folded,
        "casefoldJoins": joined,
    }
    out = Path(__file__).with_name("name-fold.json")
    out.write_text(json.dumps(fixture, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
