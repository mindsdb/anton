"""The host side of the preview relay: can Cowork reach a backend in an AppContainer?

Throwaway spike code for ENG-4912. Creates two one-way named pipes only the
container may open, starts relay_cell.py in the container, then serves a
127.0.0.1 port whose connections it carries over the pipes, and fetches it.
"""

import ctypes
import ctypes.wintypes as wt
import json
import shutil
import socket
import sys
import threading
import urllib.request
import uuid

import harness
from harness import PROJECT, adv, k32

k32.CreateNamedPipeW.restype = wt.HANDLE
INVALID = wt.HANDLE(-1).value


def pipe_server(name, sid, inbound):
    """A named pipe whose DACL admits only the container and this user."""
    sddl = f"D:P(A;;GA;;;{sid})(A;;GA;;;OW)(A;;GA;;;SY)"
    sd = ctypes.c_void_p()
    harness.check(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None), "SDDL")

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("nLength", wt.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p), ("bInheritHandle", wt.BOOL)]

    sa = SecurityAttributes(ctypes.sizeof(SecurityAttributes), sd, False)
    access = 0x1 if inbound else 0x2  # PIPE_ACCESS_INBOUND / OUTBOUND
    handle = k32.CreateNamedPipeW(name, access, 0, 1, 65536, 65536, 0, ctypes.byref(sa))
    if handle in (None, INVALID):
        raise ctypes.WinError(ctypes.get_last_error(), f"CreateNamedPipeW {name}")
    return handle


def read(handle):
    buf = ctypes.create_string_buffer(65536)
    n = wt.DWORD()
    ok = k32.ReadFile(wt.HANDLE(handle), buf, 65536, ctypes.byref(n), None)
    return buf.raw[: n.value] if ok and n.value else b""


def write(handle, data):
    n = wt.DWORD()
    harness.check(k32.WriteFile(wt.HANDLE(handle), data, len(data), ctypes.byref(n), None), "WriteFile")


def main():
    harness.plant_secrets()
    (PROJECT / "tmp").mkdir(exist_ok=True)
    shutil.copy(harness.HERE / "relay_cell.py", PROJECT / "relay_cell.py")
    sid_ptr, sid = harness.appcontainer_sid()
    tag = uuid.uuid4().hex[:8]
    down_name, up_name = rf"\\.\pipe\anton-preview-{tag}-down", rf"\\.\pipe\anton-preview-{tag}-up"
    down = pipe_server(down_name, sid, inbound=False)  # host writes, container reads
    up = pipe_server(up_name, sid, inbound=True)  # container writes, host reads

    # What Cowork's preview proxy and anton's health check would connect to.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    report = {"host": {}}

    def serve():
        try:
            for handle in (down, up):
                ok = k32.ConnectNamedPipe(wt.HANDLE(handle), None)
                if not ok and ctypes.get_last_error() != 535:  # ERROR_PIPE_CONNECTED
                    raise ctypes.WinError(ctypes.get_last_error(), "ConnectNamedPipe")
            conn, _ = listener.accept()

            def pump_down():
                while chunk := conn.recv(65536):
                    write(down, chunk)
                k32.CloseHandle(wt.HANDLE(down))

            threading.Thread(target=pump_down, daemon=True).start()
            while chunk := read(up):
                conn.sendall(chunk)
            conn.close()
        except Exception as exc:  # noqa: BLE001
            report["host"]["serve_error"] = f"{type(exc).__name__}: {exc}"

    def fetch():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=60) as r:
                report["host"]["fetch_through_relay"] = r.read().decode()
        except Exception as exc:  # noqa: BLE001
            report["host"]["fetch_through_relay"] = f"{type(exc).__name__}: {exc}"

    threading.Thread(target=serve, daemon=True).start()
    fetcher = threading.Thread(target=fetch, daemon=True)
    fetcher.start()

    out = PROJECT / "relay-result.json"
    out.unlink(missing_ok=True)
    py = sys.executable
    code, meta = harness.launch_appcontainer(
        py, {}, [PROJECT / "relay_cell.py", out, down_name, up_name],
        caps_sids=("S-1-15-3-1", "S-1-15-3-3"),
    )
    fetcher.join(30)
    report["exit"] = code
    report["cell"] = json.loads(out.read_text()) if out.exists() else None
    print(json.dumps(report, indent=1))
    ok = (report["cell"] or {}).get("relay_over_pipes", {}).get("ok") and \
        report["host"].get("fetch_through_relay") == "backend in the container"
    print("\nRESULT:", "RELAY WORKS" if ok else "RELAY FAILED")


if __name__ == "__main__":
    main()
