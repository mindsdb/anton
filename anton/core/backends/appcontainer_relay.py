"""Carries loopback connections from the host into an AppContainer.

Windows lets no process outside an AppContainer connect to one over loopback,
admin exemptions included, so an app backend started in the container can't be
previewed or health-checked at its port. Named pipes do cross: a pipe whose
DACL names the container's SID can be opened from inside it.

So the AppContainer launcher (``appcontainer.main`` with ``--serve``), which
runs outside the container, owns the public port the backend is recorded and
previewed at, and starts ``INNER_RELAY`` in the container beside the backend,
which listens on an inner port. Per connection the launcher makes two one-way
pipes (a synchronous handle serializes reads and writes, so one each way) and
names them to the inner relay over a control pipe; the inner relay opens them
and connects to the backend.

The public port opens only once the inner relay reports that the backend
accepts connections: a listener that answered earlier would pass anton's TCP
readiness check before the backend was up.

Everything that arrives from the container is data: the launcher reads only
the one "ready" line and the bytes it relays back to the connecting client.
"""

from __future__ import annotations

import ctypes
import os
import socket
import threading
import uuid

#: Runs in the container with the backend's own Python, standard library only.
#: argv: control pipe (tags in), ready pipe (out), inner port.
INNER_RELAY = r'''
import socket, sys, threading, time

control_name, ready_name, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
ready = open(ready_name, "wb", buffering=0)
while True:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        break
    except OSError:
        time.sleep(0.1)
ready.write(b"ready\n")


def serve(tag):
    try:
        down = open("\\\\.\\pipe\\" + tag + "-down", "rb", buffering=0)
        up = open("\\\\.\\pipe\\" + tag + "-up", "wb", buffering=0)
    except OSError:
        return
    try:
        tcp = socket.create_connection(("127.0.0.1", port))
    except OSError:
        down.close()
        up.close()
        return

    def pump_down():
        try:
            while True:
                chunk = down.read(65536)
                if not chunk:
                    break
                tcp.sendall(chunk)
        except OSError:
            pass
        finally:
            try:
                tcp.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            down.close()

    # Each end closes only what its own thread uses: closing a handle another
    # thread is blocked on makes Windows reset the connection.
    downward = threading.Thread(target=pump_down, daemon=True)
    downward.start()
    try:
        while True:
            chunk = memoryview(tcp.recv(65536))
            if not chunk:
                break
            while chunk:
                chunk = chunk[up.write(chunk):]
    except OSError:
        pass
    finally:
        up.close()
        downward.join(timeout=30)
        tcp.close()


control = open(control_name, "rb", buffering=0)
for line in control:
    threading.Thread(target=serve, args=(line.strip().decode("ascii"),), daemon=True).start()
'''

INNER_RELAY_NAME = "_anton_relay.py"

_PIPE_ACCESS_INBOUND, _PIPE_ACCESS_OUTBOUND = 0x1, 0x2
_ERROR_PIPE_CONNECTED = 535
_CHUNK = 65536


class _Pipes:
    """The Windows calls the relay makes, typed once."""

    def __init__(self) -> None:
        import ctypes.wintypes as wt

        self.wt = wt
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.adv = ctypes.WinDLL("advapi32", use_last_error=True)
        self.k32.CreateNamedPipeW.restype = wt.HANDLE
        self.invalid = wt.HANDLE(-1).value

    def create(self, name: str, sid: str, *, inbound: bool) -> int:
        """A one-instance pipe only the container, this user and SYSTEM may open."""
        wt = self.wt
        sd = ctypes.c_void_p()
        if not self.adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            f"D:P(A;;GA;;;{sid})(A;;GA;;;OW)(A;;GA;;;SY)", 1, ctypes.byref(sd), None
        ):
            raise ctypes.WinError(ctypes.get_last_error(), "pipe security descriptor")

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("nLength", wt.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p), ("bInheritHandle", wt.BOOL)]

        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), sd, False)
        access = _PIPE_ACCESS_INBOUND if inbound else _PIPE_ACCESS_OUTBOUND
        handle = self.k32.CreateNamedPipeW(name, access, 0, 1, _CHUNK, _CHUNK, 0, ctypes.byref(attributes))
        if handle in (None, self.invalid):
            raise ctypes.WinError(ctypes.get_last_error(), f"CreateNamedPipeW {name}")
        return handle

    def accept(self, handle: int) -> None:
        if not self.k32.ConnectNamedPipe(self.wt.HANDLE(handle), None):
            error = ctypes.get_last_error()
            if error != _ERROR_PIPE_CONNECTED:
                raise ctypes.WinError(error, "ConnectNamedPipe")

    def read(self, handle: int) -> bytes:
        buf = ctypes.create_string_buffer(_CHUNK)
        n = self.wt.DWORD()
        if not self.k32.ReadFile(self.wt.HANDLE(handle), buf, _CHUNK, ctypes.byref(n), None):
            return b""
        return buf.raw[: n.value]

    def write(self, handle: int, data: bytes) -> bool:
        n = self.wt.DWORD()
        return bool(self.k32.WriteFile(self.wt.HANDLE(handle), data, len(data), ctypes.byref(n), None))

    def close(self, handle: int) -> None:
        self.k32.CloseHandle(self.wt.HANDLE(handle))


class Relay:
    """The host end: the public port, and a pipe pair per connection into the container."""

    def __init__(self, sid: str, public_port: int, inner_port: int) -> None:
        self.sid = sid
        self.public_port = public_port
        self.inner_port = inner_port
        self.prefix = f"anton-relay-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.pipes = _Pipes()
        self._control_lock = threading.Lock()
        self.control_name = rf"\\.\pipe\{self.prefix}-control"
        self.ready_name = rf"\\.\pipe\{self.prefix}-ready"
        self._control = self.pipes.create(self.control_name, sid, inbound=False)
        self._ready = self.pipes.create(self.ready_name, sid, inbound=True)

    def inner_argv(self, python: str, script: str) -> list[str]:
        return [python, "-I", script, self.control_name, self.ready_name, str(self.inner_port)]

    def start(self) -> None:
        threading.Thread(target=self._run, name="appcontainer-relay", daemon=True).start()

    def _run(self) -> None:
        pipes = self.pipes
        pipes.accept(self._ready)
        line = b""
        while not line.endswith(b"\n") and len(line) < 64:
            chunk = pipes.read(self._ready)
            if not chunk:
                return  # The inner relay ended before the backend came up.
            line += chunk
        if line.strip() != b"ready":
            return
        # The inner end opens the control pipe only after "ready".
        pipes.accept(self._control)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", self.public_port))
        listener.listen(64)
        while True:
            conn, _ = listener.accept()
            threading.Thread(target=self._carry, args=(conn,), daemon=True).start()

    def _carry(self, conn: socket.socket) -> None:
        pipes = self.pipes
        tag = f"{self.prefix}-{uuid.uuid4().hex[:12]}"
        try:
            down = pipes.create(rf"\\.\pipe\{tag}-down", self.sid, inbound=False)
            up = pipes.create(rf"\\.\pipe\{tag}-up", self.sid, inbound=True)
        except OSError:
            conn.close()
            return
        with self._control_lock:
            told = pipes.write(self._control, tag.encode("ascii") + b"\n")
        if not told:
            for handle in (down, up):
                pipes.close(handle)
            conn.close()
            return
        try:
            pipes.accept(down)
            pipes.accept(up)
        except OSError:
            for handle in (down, up):
                pipes.close(handle)
            conn.close()
            return

        def pump_down() -> None:
            try:
                while chunk := conn.recv(_CHUNK):
                    if not pipes.write(down, chunk):
                        break
            except OSError:
                pass
            finally:
                pipes.close(down)

        downward = threading.Thread(target=pump_down, daemon=True)
        downward.start()
        try:
            while chunk := pipes.read(up):
                conn.sendall(chunk)
        except OSError:
            pass
        finally:
            pipes.close(up)
            # A half-close, so what was sent arrives before the end: closing the
            # socket while pump_down waits on it would reset the connection.
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            downward.join(timeout=30)
            conn.close()
