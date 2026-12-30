"""Which chats have had a turn running at the same time on one artifacts folder.

Several chats of a project share the folder, and a host can run their turns in
one process. A change seen on disk during a turn may then be another chat's.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(eq=False)
class ArtifactTurn:
    """One running turn, and the other chats whose turns have overlapped it so far."""

    root: str
    conversation: str
    others: set[str] = field(default_factory=set)


_lock = threading.Lock()
_running: dict[str, list[ArtifactTurn]] = {}


def begin_turn(root: Path, conversation: str) -> ArtifactTurn:
    """Register a turn of `conversation` on the artifacts folder `root`; pair with `end_turn`."""
    turn = ArtifactTurn(root=os.path.realpath(root), conversation=conversation)
    with _lock:
        running = _running.setdefault(turn.root, [])
        for other in running:
            if other.conversation != conversation:
                other.others.add(conversation)
                turn.others.add(other.conversation)
        running.append(turn)
    return turn


def end_turn(turn: ArtifactTurn) -> None:
    with _lock:
        running = [other for other in _running.get(turn.root, ()) if other is not turn]
        if running:
            _running[turn.root] = running
        else:
            _running.pop(turn.root, None)
