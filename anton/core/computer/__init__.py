"""The computer tool: sees and controls the user's computer (a Mac or a
Windows PC) through the Cowork desktop app's computer bridge.

The host says where the bridge is (``ChatSessionConfig.computer``, a
``ComputerConfig``), and the tool is registered only then. See tool.py for
what the model sees, commands.py for the line grammar, gate.py for what
runs without asking, per_os.py for the little that differs by OS, and
tests/fixtures/computer-contract for the contract the three repos share.
"""

from anton.core.computer.config import ComputerConfig

__all__ = ["ComputerConfig"]
