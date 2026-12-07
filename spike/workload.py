"""Core cell workloads under confinement: build-step install, import, analyse, live backend.

Throwaway spike code for ENG-4908. Writes JSON to argv[1]; argv[2] is a port the
host listens on (cell -> host loopback). Starts its own backend on argv[3] and
waits for the host to fetch it (host -> cell loopback).
"""

import csv
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

out, host_port, own_port = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
project = os.path.dirname(os.path.abspath(__file__))
result = {}


def step(name, fn):
    try:
        result[name] = {"ok": True, "detail": str(fn())[:300]}
    except Exception as exc:  # noqa: BLE001
        result[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:2600]}


def install_with_build_step():
    # An sdist build: pip fetches setuptools into an isolated build env and runs it.
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-binary", ":all:", "--no-cache-dir", "six==1.16.0"],
                       capture_output=True, text=True, timeout=600)
    if r.returncode:
        out_text = r.stdout + r.stderr
        raise RuntimeError(f"rc={r.returncode} " + out_text[:1500] + " ... " + out_text[-800:])
    return "installed six from sdist"


def import_it():
    r = subprocess.run([sys.executable, "-c", "import six; print(six.__version__)"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-300:])
    return r.stdout.strip()


def analyse():
    with open(os.path.join(project, "data.csv")) as fh:
        rows = list(csv.DictReader(fh))
    return sum(int(r["b"]) for r in rows)


def reach_host():
    with urllib.request.urlopen(f"http://127.0.0.1:{host_port}/", timeout=10) as r:
        return r.read().decode()


served = threading.Event()


class Backend(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"backend in the cell")
        served.set()

    def log_message(self, *a):
        pass


def run_backend():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", own_port), Backend)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with open(os.path.join(project, f"backend-ready-{own_port}"), "w") as fh:
        fh.write("ready")
    ok = served.wait(30)
    srv.shutdown()
    if not ok:
        raise TimeoutError("host never reached the backend in 30 s")
    return "host fetched the cell's backend"


def spawn_tree():
    # A child the cell starts stays in the same box: it can't read the data home either.
    code = "import os; print(len(os.listdir(os.path.expanduser('~'))))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return (r.stdout or r.stderr).strip()[-200:]


step("install_sdist_build_step", install_with_build_step)
step("import_installed", import_it)
step("analyse_project_csv", analyse)
step("cell_reaches_host_loopback", reach_host)
step("host_reaches_cell_backend", run_backend)
step("child_lists_home", spawn_tree)

with open(out, "w") as fh:
    json.dump(result, fh, indent=1)
