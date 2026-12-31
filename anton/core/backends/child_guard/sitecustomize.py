"""Starts the scratchpad's send guard in each Python that a step starts.

The guard puts this folder first on such a program's import path
(`send_guard`), and Python runs a `sitecustomize` it finds there before the
program's own code. The folder holds nothing else, since a program can import
whatever its path leads to, and a program's own `sitecustomize` runs right
after this one.

A program may run any Python, so this file keeps to what every version reads.
Where the guard itself doesn't load, nothing leaves this computer.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
_PACKAGES = ("anton", "anton.core", "anton.core.backends", "anton.core.utils")


def _start_the_guard():
    """Load anton's modules from their own folder, without its folder on the
    path and without anton's own set-up, and forget them again: the program
    may import another anton, or none."""
    def forget():
        return dict((name, sys.modules.pop(name)) for name in list(sys.modules) if name.split(".")[0] == "anton")

    own = forget()
    try:
        for name in _PACKAGES:
            package = type(sys)(name)
            package.__path__ = [os.path.join(_ROOT, *name.split("."))]
            sys.modules[name] = package
        from anton.core.backends import send_guard
    finally:
        forget()
        sys.modules.update(own)
    send_guard.begin_program()


def _keep_everything_here(why):
    """Refuse each connection to another computer, for a Python the guard can't run in."""
    import errno
    import socket

    def refuse(address):
        host = str(address[0]) if isinstance(address, tuple) and address else ""
        if host in ("localhost", "::1", "0.0.0.0", "::", "") or host.startswith("127."):
            return
        message = ("Not sent: a connection to %s. This program's Python can't run the check that tells a read from a send "
                   "(%s), so it reaches nothing outside this computer. Make the request in the step's own code." % (host, why))
        sys.stderr.write(message + "\n")
        raise socket.error(errno.ECONNREFUSED, message)

    def guarded(call):
        def judged(self, *args):
            refuse(args[-1] if args else None)
            return call(self, *args)

        return judged

    for name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, name, guarded(getattr(socket.socket, name)))


def _run_the_programs_own():
    """Run the `sitecustomize` that Python would have found without this folder."""
    sys.path[:] = [folder for folder in sys.path if os.path.abspath(folder or os.getcwd()) != _HERE]
    try:
        from importlib.machinery import PathFinder
        from importlib.util import module_from_spec
    except ImportError:
        return
    spec = PathFinder.find_spec("sitecustomize", sys.path)
    if spec is not None and spec.loader is not None:
        module = sys.modules["sitecustomize"] = module_from_spec(spec)
        spec.loader.exec_module(module)


try:
    _start_the_guard()
except Exception as error:
    _keep_everything_here("%s: %s" % (type(error).__name__, error))
_run_the_programs_own()
