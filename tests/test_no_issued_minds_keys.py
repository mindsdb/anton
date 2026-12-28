"""No file in this public repository may hold a MindsHub key that auth could have issued.

auth issues keys as `mdb_` + an 8-character alphanumeric prefix + `.` + a 32-character
alphanumeric secret. A value of exactly that shape is a real credential once it is pushed, and
deleting it later does not unpublish it. Tests that need a key-shaped value use one auth can't
issue, such as a prefix with `_` in it (`mdb_test_key.…`).
"""
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ISSUED_KEY = re.compile(rb"(?<![A-Za-z0-9])mdb_[A-Za-z0-9]{8}\.[A-Za-z0-9]{32}(?![A-Za-z0-9])")
SKIPPED_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", "dist", "build"}


def _repo_files():
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIPPED_DIRS]
        for name in filenames:
            yield Path(dirpath) / name


def _issued_key_hits(paths, root):
    hits = []
    for path in paths:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        for match in ISSUED_KEY.finditer(data):
            line = data.count(b"\n", 0, match.start()) + 1
            # Name the public prefix only, so a failing run doesn't print the secret again.
            prefix = match.group().split(b".", 1)[0].decode()
            hits.append(f"{path.relative_to(root)}:{line}: {prefix}.…")
    return hits


def test_no_file_holds_a_key_auth_could_have_issued():
    hits = _issued_key_hits(_repo_files(), REPO_ROOT)
    assert not hits, "MindsHub keys found; revoke each one in auth, then replace it:\n" + "\n".join(hits)


def test_the_check_catches_an_issued_shape_and_passes_the_test_placeholder(tmp_path):
    issued = tmp_path / "leak.py"
    issued.write_text('KEY = "mdb_' + "Ab3dEf7h" + "." + "x" * 32 + '"\n')
    placeholder = tmp_path / "ok.py"
    placeholder.write_text('KEY = "mdb_test_key.notARealKeyOnlyForTests000000000"\nDOC = "mdb_xxxxxxxx"\n')

    assert _issued_key_hits([issued], tmp_path) == ["leak.py:1: mdb_Ab3dEf7h.…"]
    assert _issued_key_hits([placeholder], tmp_path) == []
