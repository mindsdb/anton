"""Retire Windows worktree profiles after the last user of their SID leaves.

The ledger lives beside the private project folders, outside their grants. A
Windows delete-on-close handle pins a profile even across sidecar processes.
The OS also closes the handle after a crash. On the next use the ledger still
names the ACLs to revoke, including grants acquired by earlier processes.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

_log = logging.getLogger(__name__)


@contextmanager
def _locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "profiles.sqlite", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS profiles (name TEXT PRIMARY KEY, private_dir TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS grants (name TEXT, path TEXT, PRIMARY KEY(name, path))")
        yield db


def _retire(db, directory: Path, name: str, private: Path, cleanup) -> None:
    if any(directory.glob(f"{name}.*.active")):
        return
    paths = [Path(row[0]) for row in db.execute("SELECT path FROM grants WHERE name=?", (name,))]
    cleanup(name, private, paths)
    db.execute("DELETE FROM grants WHERE name=?", (name,))
    db.execute("DELETE FROM profiles WHERE name=?", (name,))


def sweep(directory: Path, cleanup) -> None:
    if not directory.is_dir():
        return
    with _locked(directory) as db:
        for name, private in db.execute("SELECT name, private_dir FROM profiles").fetchall():
            try:
                _retire(db, directory, name, Path(private), cleanup)
            except (OSError, RuntimeError):
                _log.warning("Could not retire AppContainer %s; its grants will be retried", name, exc_info=True)


class ProfileLease:
    def __init__(self, directory: Path, name: str, private_dir: Path):
        self.directory = directory
        self.name = name
        self.private_dir = private_dir
        with _locked(directory) as db:
            db.execute("INSERT OR IGNORE INTO profiles VALUES (?, ?)", (name, str(private_dir)))
            self.handle = tempfile.NamedTemporaryFile(dir=directory, prefix=f"{name}.", suffix=".active")
        self.recorded: set[str] = set()

    def record(self, paths) -> None:
        # Remember the link and its target before granting either. A crash
        # between these operations can only leave an extra removal to attempt.
        additions = {os.path.normcase(str(p)) for path in paths for p in (path, os.path.realpath(path))}
        additions -= self.recorded
        if additions:
            with _locked(self.directory) as db:
                db.executemany("INSERT OR IGNORE INTO grants VALUES (?, ?)", [(self.name, p) for p in additions])
            self.recorded.update(additions)

    def release(self, cleanup) -> None:
        with _locked(self.directory) as db:
            self.handle.close()
            _retire(db, self.directory, self.name, self.private_dir, cleanup)
