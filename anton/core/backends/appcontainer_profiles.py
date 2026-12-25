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
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

_log = logging.getLogger(__name__)

# Retires one profile: revokes its SID's grants on the recorded paths, deletes its
# private folder, then the profile. The sandbox passes `AppContainerSandbox._retire_profile`.
ProfileCleanup = Callable[[str, Path, Sequence[Path]], None]


@contextmanager
def _locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "profiles.sqlite", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS profiles (name TEXT PRIMARY KEY, private_dir TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS grants (name TEXT, path TEXT, PRIMARY KEY(name, path))")
        yield db


def _retire(
    *, db: sqlite3.Connection, directory: Path, name: str, private: Path, cleanup: ProfileCleanup,
) -> None:
    if any(directory.glob(f"{name}.*.active")):
        return
    paths = [Path(row[0]) for row in db.execute("SELECT path FROM grants WHERE name=?", (name,))]
    cleanup(name, private, paths)
    db.execute("DELETE FROM grants WHERE name=?", (name,))
    db.execute("DELETE FROM profiles WHERE name=?", (name,))


def sweep(*, directory: Path, cleanup: ProfileCleanup) -> None:
    if not directory.is_dir():
        return
    with _locked(directory) as db:
        for name, private in db.execute("SELECT name, private_dir FROM profiles").fetchall():
            try:
                _retire(db=db, directory=directory, name=name, private=Path(private), cleanup=cleanup)
            except (OSError, RuntimeError):
                _log.warning("Could not retire AppContainer %s; its grants will be retried", name, exc_info=True)


class ProfileLease:
    def __init__(self, *, directory: Path, name: str, private_dir: Path) -> None:
        self.directory = directory
        self.name = name
        self.private_dir = private_dir
        with _locked(directory) as db:
            db.execute("INSERT OR IGNORE INTO profiles VALUES (?, ?)", (name, str(private_dir)))
            self.handle = tempfile.NamedTemporaryFile(dir=directory, prefix=f"{name}.", suffix=".active")
        self.recorded: set[str] = set()

    def record(self, paths: Iterable[Path]) -> None:
        # Remember the link and its target before granting either. A crash
        # between these operations can only leave an extra removal to attempt.
        additions = {os.path.normcase(str(p)) for path in paths for p in (path, os.path.realpath(path))}
        additions -= self.recorded
        if additions:
            with _locked(self.directory) as db:
                db.executemany("INSERT OR IGNORE INTO grants VALUES (?, ?)", [(self.name, p) for p in additions])
            self.recorded.update(additions)

    def release(self, *, cleanup: ProfileCleanup) -> None:
        """End this lease, and retire the profile when no other lease holds it.

        A retirement that fails is logged and keeps its ledger rows, so the
        next sweep tries again; the host still lets the worktree go.
        """
        try:
            self.handle.close()
            with _locked(self.directory) as db:
                _retire(db=db, directory=self.directory, name=self.name, private=self.private_dir, cleanup=cleanup)
        except (OSError, RuntimeError, sqlite3.Error):
            _log.warning("Could not retire a worktree AppContainer; it will be retried",
                         extra={"container": self.name}, exc_info=True)
