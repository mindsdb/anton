"""Runs inside the AppContainer: loopback within the container, and the pipe relay.

Throwaway spike code for ENG-4912. argv: result path, down pipe, up pipe.
"""

import json
import socket
import subprocess
import sys
import threading
import time

out, down_name, up_name = sys.argv[1], sys.argv[2], sys.argv[3]
result = {}


def step(name, fn):
    try:
        result[name] = {"ok": True, "detail": str(fn())[:300]}
    except Exception as exc:  # noqa: BLE001
        result[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]}


def same_process():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    threading.Thread(target=lambda: srv.accept()[0].sendall(b"same-process"), daemon=True).start()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
        return c.recv(100).decode()


BACKEND = (
    "import http.server, sys\n"
    "class H(http.server.BaseHTTPRequestHandler):\n"
    "    def do_GET(self):\n"
    "        body = b'backend in the container'\n"
    "        self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers()\n"
    "        self.wfile.write(body)\n"
    "    def log_message(self, *a): pass\n"
    "s = http.server.HTTPServer(('127.0.0.1', 0), H)\n"
    "print(s.server_address[1], flush=True)\n"
    "s.serve_forever()\n"
)

backend = subprocess.Popen([sys.executable, "-c", BACKEND], stdout=subprocess.PIPE, text=True)
backend_port = int(backend.stdout.readline())


def other_process():
    with socket.create_connection(("127.0.0.1", backend_port), timeout=5) as c:
        c.sendall(b"GET / HTTP/1.0\r\n\r\n")
        return c.recv(4096).decode().splitlines()[-1]


def relay():
    # One TCP connection to the backend, carried over two one-way pipes: a
    # synchronous pipe handle serializes reads and writes, so one pipe each way.
    down = open(down_name, "rb", buffering=0)
    up = open(up_name, "wb", buffering=0)
    tcp = socket.create_connection(("127.0.0.1", backend_port), timeout=30)

    def pump_down():
        while chunk := down.read(65536):
            tcp.sendall(chunk)
        tcp.shutdown(socket.SHUT_WR)

    threading.Thread(target=pump_down, daemon=True).start()
    total = 0
    while chunk := tcp.recv(65536):
        up.write(chunk)
        total += len(chunk)
    up.close()
    return f"relayed {total} bytes back"


step("loopback_same_process", same_process)
step("loopback_other_process_in_container", other_process)
step("relay_over_pipes", relay)
backend.kill()
with open(out, "w") as fh:
    json.dump(result, fh, indent=1)
time.sleep(0.5)
