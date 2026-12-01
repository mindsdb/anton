from __future__ import annotations

import threading

from anton.utils.filelock import exclusive_lock


def test_exclusive_lock_serializes_threads(tmp_path):
    lock_path = tmp_path / "sub" / ".x.lock"
    state = {"inside": 0, "max": 0}

    def worker():
        for _ in range(20):
            with exclusive_lock(lock_path):
                state["inside"] += 1
                state["max"] = max(state["max"], state["inside"])
                state["inside"] -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert state["max"] == 1
    assert lock_path.exists()
