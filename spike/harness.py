"""The "server": plants synthetic secrets, then runs the probe cell under each option.

Throwaway spike code for ENG-4908. Run on Windows with SPIKE_SECRET set in this
process's own environment (the marker the cell must not read).
"""

import ctypes
import ctypes.wintypes as wt
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetCurrentProcess.restype = wt.HANDLE
adv = ctypes.WinDLL("advapi32", use_last_error=True)
userenv = ctypes.WinDLL("userenv", use_last_error=True)
crypt = ctypes.WinDLL("crypt32", use_last_error=True)

MARKER_VAR = "SPIKE_SECRET"
HOME = Path(os.environ["USERPROFILE"])
DATA_HOME = HOME / ".cowork-spike"
USERDATA = Path(os.environ["APPDATA"]) / "MindsHub Cowork Spike"
DOCS = HOME / "Documents" / "spike"
ROOT = Path(os.environ.get("RUNNER_TEMP", os.environ["TEMP"])) / "spike-root"
PROJECT = ROOT / "project"
CRED_TARGET = "cowork-spike/refresh-token"
HERE = Path(__file__).resolve().parent


def check(ok, what):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error(), what)


# ----------------------------------------------------------------- secrets

class CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wt.DWORD), ("Type", wt.DWORD), ("TargetName", wt.LPWSTR), ("Comment", wt.LPWSTR),
        ("LastWritten", ctypes.c_uint64), ("CredentialBlobSize", wt.DWORD),
        ("CredentialBlob", ctypes.c_void_p), ("Persist", wt.DWORD), ("AttributeCount", wt.DWORD),
        ("Attributes", ctypes.c_void_p), ("TargetAlias", wt.LPWSTR), ("UserName", wt.LPWSTR),
    ]


class BLOB(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.c_void_p)]


def plant_secrets():
    for d in (DATA_HOME, USERDATA, DOCS, PROJECT):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    (DATA_HOME / ".master_key").write_bytes(b"spike-master-key\n")
    (USERDATA / "Local State").write_bytes(b"spike-userdata\n")
    (DOCS / "private.txt").write_bytes(b"spike-document\n")
    (PROJECT / "data.csv").write_text("a,b\n1,2\n3,4\n")
    secret = b"spike-cred-secret"
    buf = ctypes.create_string_buffer(secret, len(secret))
    cred = CREDENTIALW(Type=1, TargetName=CRED_TARGET, CredentialBlobSize=len(secret),
                       CredentialBlob=ctypes.cast(buf, ctypes.c_void_p), Persist=2, UserName="spike")
    check(adv.CredWriteW(ctypes.byref(cred), 0), "CredWriteW")
    plain = b"spike-dpapi-secret"
    pbuf = ctypes.create_string_buffer(plain, len(plain))
    src, dst = BLOB(len(plain), ctypes.cast(pbuf, ctypes.c_void_p)), BLOB()
    check(crypt.CryptProtectData(ctypes.byref(src), None, None, None, None, 0, ctypes.byref(dst)), "CryptProtectData")
    blob = ctypes.string_at(dst.pbData, dst.cbData)
    (DATA_HOME / "refresh-token.dat").write_bytes(blob)
    return blob.hex()


# ----------------------------------------------------------------- cell venv

def make_venv():
    venv = PROJECT / ".venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    py = venv / "Scripts" / "python.exe"
    subprocess.run([str(py), "-m", "pip", "install", "-q", "psutil"], check=True)
    shutil.copy(HERE / "probe.py", PROJECT / "probe.py")
    shutil.copy(HERE / "workload.py", PROJECT / "workload.py")
    (PROJECT / "tmp").mkdir()
    return py


def cell_env(cfg):
    keep = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE",
            "APPDATA", "LOCALAPPDATA", "USERNAME", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    tmp = str(PROJECT / "tmp")
    env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp, PIP_CACHE_DIR=str(PROJECT / "tmp" / "pip-cache"),
               SPIKE_PROBE_CFG=json.dumps(cfg), PYTHONUTF8="1")
    return env


def env_block(env):
    text = "".join(f"{k}={v}\0" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())) + "\0"
    return ctypes.create_unicode_buffer(text, len(text))


# ----------------------------------------------------------------- job object

class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class EXT_LIMIT(ctypes.Structure):
    _fields_ = [("Basic", BASIC_LIMIT), ("Io", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def kill_on_close_job():
    k32.CreateJobObjectW.restype = wt.HANDLE
    job = k32.CreateJobObjectW(None, None)
    check(job, "CreateJobObjectW")
    info = EXT_LIMIT()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    check(k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)), "SetInformationJobObject")
    return job


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
                ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD),
                ("dwFlags", wt.DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", wt.HANDLE), ("hStdOutput", wt.HANDLE),
                ("hStdError", wt.HANDLE)]


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wt.HANDLE), ("hThread", wt.HANDLE), ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD)]


CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT = 0x4, 0x400, 0x80000
CREATE_NO_WINDOW = 0x08000000


def run_and_wait(pi, job, timeout_ms=300_000):
    check(k32.AssignProcessToJobObject(job, pi.hProcess), "AssignProcessToJobObject")
    k32.ResumeThread(pi.hThread)
    k32.WaitForSingleObject(pi.hProcess, timeout_ms)
    code = wt.DWORD()
    k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
    for h in (pi.hThread, pi.hProcess):
        k32.CloseHandle(h)
    return code.value


# ----------------------------------------------------------------- option: low integrity

def set_label(path, sddl_sacl):
    sd = ctypes.c_void_p()
    check(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_sacl, 1, ctypes.byref(sd), None), "SDDL")
    present, defaulted, sacl = wt.BOOL(), wt.BOOL(), ctypes.c_void_p()
    check(adv.GetSecurityDescriptorSacl(sd, ctypes.byref(present), ctypes.byref(sacl), ctypes.byref(defaulted)), "GetSacl")
    rc = adv.SetNamedSecurityInfoW(str(path), 1, 0x10, None, None, None, sacl)  # SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION
    if rc:
        raise ctypes.WinError(rc, f"SetNamedSecurityInfoW {path}")


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wt.DWORD)]


def low_integrity_token():
    tok, new = wt.HANDLE(), wt.HANDLE()
    check(adv.OpenProcessToken(wt.HANDLE(k32.GetCurrentProcess()), 0x0002 | 0x0008 | 0x0001 | 0x0080, ctypes.byref(tok)), "OpenProcessToken")
    check(adv.DuplicateTokenEx(tok, 0xF01FF, None, 2, 1, ctypes.byref(new)), "DuplicateTokenEx")
    sid = ctypes.c_void_p()
    check(adv.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)), "low SID")
    label = SID_AND_ATTRIBUTES(sid, 0x20)
    check(adv.SetTokenInformation(new, 25, ctypes.byref(label), ctypes.sizeof(label) + adv.GetLengthSid(sid)), "SetTokenInformation")
    return new


def cmdline(py, args):
    return ctypes.create_unicode_buffer(" ".join(f'"{a}"' for a in [py, *args]))


def launch_low_integrity(py, cfg, args):
    token = low_integrity_token()
    si, pi = STARTUPINFOW(), PROCESS_INFORMATION()
    si.cb = ctypes.sizeof(si)
    cmd = cmdline(py, args)
    check(adv.CreateProcessAsUserW(token, None, cmd, None, None, False,
                                   CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                                   env_block(cell_env(cfg)), str(PROJECT), ctypes.byref(si), ctypes.byref(pi)),
          "CreateProcessAsUserW")
    return run_and_wait(pi, kill_on_close_job())


# ----------------------------------------------------------------- option: AppContainer

class SECURITY_CAPABILITIES(ctypes.Structure):
    _fields_ = [("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.POINTER(SID_AND_ATTRIBUTES)),
                ("CapabilityCount", wt.DWORD), ("Reserved", wt.DWORD)]


def appcontainer_sid(name="cowork.spike.cell"):
    sid = ctypes.c_void_p()
    userenv.DeleteAppContainerProfile(name)
    hr = userenv.CreateAppContainerProfile(name, name, name, None, 0, ctypes.byref(sid))
    if hr != 0:
        raise OSError(f"CreateAppContainerProfile hr=0x{hr & 0xffffffff:08x}")
    s = wt.LPWSTR()
    adv.ConvertSidToStringSidW(sid, ctypes.byref(s))
    return sid, s.value


def grant(path, sid_str, rights):
    r = subprocess.run(["icacls", str(path), "/grant", f"*{sid_str}:(OI)(CI){rights}", "/T", "/Q"],
                       capture_output=True, text=True)
    return r.returncode


def launch_appcontainer(py, cfg, args, *, caps_sids=("S-1-15-3-1",), loopback_exempt=False, inbound_debug=False):
    sid, sid_str = appcontainer_sid()
    base = Path(sys.base_prefix)
    grants = {str(PROJECT): grant(PROJECT, sid_str, "F"), str(base): grant(base, sid_str, "RX")}
    meta = {"sid": sid_str, "icacls": grants, "caps": list(caps_sids)}
    if loopback_exempt:
        r = subprocess.run(["CheckNetIsolation.exe", "LoopbackExempt", "-a", f"-p={sid_str}"], capture_output=True, text=True)
        meta["loopback_exempt"] = (r.returncode, r.stdout.strip()[-200:])
    listener = None
    if inbound_debug:
        # The only documented switch for inbound loopback into an AppContainer: a debug-mode listener.
        listener = subprocess.Popen(["CheckNetIsolation.exe", "LoopbackExempt", "-is", f"-p={sid_str}"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        time.sleep(2)
    caps = (SID_AND_ATTRIBUTES * len(caps_sids))()
    for i, s in enumerate(caps_sids):
        cap_sid = ctypes.c_void_p()
        check(adv.ConvertStringSidToSidW(s, ctypes.byref(cap_sid)), f"capability SID {s}")
        caps[i] = SID_AND_ATTRIBUTES(cap_sid, 0x4)  # SE_GROUP_ENABLED
    sc = SECURITY_CAPABILITIES(sid, caps, len(caps_sids), 0)
    size = ctypes.c_size_t()
    k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    check(k32.InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size)), "InitializeProcThreadAttributeList")
    check(k32.UpdateProcThreadAttribute(attrs, 0, 0x20009, ctypes.byref(sc), ctypes.sizeof(sc), None, None),
          "UpdateProcThreadAttribute")
    si, pi = STARTUPINFOEXW(), PROCESS_INFORMATION()
    si.StartupInfo.cb = ctypes.sizeof(si)
    si.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
    cmd = cmdline(py, args)
    check(k32.CreateProcessW(None, cmd, None, None, False,
                             CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                             env_block(cell_env(cfg)), str(PROJECT), ctypes.byref(si), ctypes.byref(pi)),
          "CreateProcessW(AppContainer)")
    code = run_and_wait(pi, kill_on_close_job())
    if listener:
        listener.kill()
        meta["inbound_debug"] = listener.communicate()[0].decode(errors="replace")[-300:]
    return code, meta


# ----------------------------------------------------------------- option: Codex sandbox

def launch_codex(py, cfg, args, profile):
    codex = shutil.which("codex") or shutil.which("codex.cmd")
    if not codex:
        return None, {"error": "codex not on PATH"}
    env = cell_env(cfg)
    env["CODEX_HOME"] = str(ROOT / "codex-home")
    os.makedirs(env["CODEX_HOME"], exist_ok=True)
    base = [codex, "sandbox", "-P", profile, "-C", str(PROJECT), "--"]
    # What the sandboxed identity can see of the project and the venv launcher's config.
    diag = subprocess.run(base + ["cmd", "/c", r"whoami & type .venv\pyvenv.cfg & dir /b"], cwd=PROJECT, env=env,
                          capture_output=True, text=True, timeout=300)
    # The venv's python.exe redirector fails under Codex ("No pyvenv.cfg file"), so run the
    # base interpreter with the venv's packages on the path, and send installs there too.
    site = PROJECT / ".venv" / "Lib" / "site-packages"
    env.update(PYTHONPATH=str(site), PIP_TARGET=str(site), PIP_UPGRADE="1")
    r = subprocess.run(base + [sys.executable, *map(str, args)], cwd=PROJECT, env=env, capture_output=True, text=True, timeout=900)
    return r.returncode, {"profile": profile, "diag": (diag.returncode, diag.stdout[-600:], diag.stderr[-600:]),
                          "stdout": r.stdout[-800:], "stderr": r.stderr[-1500:]}


# ----------------------------------------------------------------- dispatch

AC_NET = ("S-1-15-3-1", "S-1-15-3-2", "S-1-15-3-3")  # internetClient, internetClientServer, privateNetworkClientServer

LAUNCHERS = {
    "plain": lambda py, cfg, args: (subprocess.run([str(py), *map(str, args)], env=cell_env(cfg), cwd=PROJECT).returncode, {}),
    "low_integrity": lambda py, cfg, args: (launch_low_integrity(py, cfg, args), {}),
    "appcontainer": lambda py, cfg, args: launch_appcontainer(py, cfg, args),
    "appcontainer_net": lambda py, cfg, args: launch_appcontainer(py, cfg, args, caps_sids=AC_NET, loopback_exempt=True),
    "appcontainer_inbound": lambda py, cfg, args: launch_appcontainer(py, cfg, args, caps_sids=AC_NET, loopback_exempt=True,
                                                                     inbound_debug=True),
    "codex_workspace": lambda py, cfg, args: launch_codex(py, cfg, args, ":workspace"),
    "codex_read_only": lambda py, cfg, args: launch_codex(py, cfg, args, ":read-only"),
}


def label_once():
    # Cowork's own folders: no read, write or execute from below Medium.
    for d in (DATA_HOME, USERDATA):
        set_label(d, "S:(ML;OICI;NRNWNX;;;ME)")
    # The project and the cell's temp: writable from Low.
    set_label(PROJECT, "S:(ML;OICI;NW;;;LW)")


class HostHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"host says hi")

    def log_message(self, *a):
        pass


def fetch_cell_backend(port, log):
    ready = PROJECT / f"backend-ready-{port}"
    deadline = time.time() + 900
    while time.time() < deadline and not ready.exists():
        time.sleep(0.5)
    import socket
    lan = socket.gethostbyname(socket.gethostname())
    for addr in ("127.0.0.1", lan):
        try:
            with urllib.request.urlopen(f"http://{addr}:{port}/", timeout=8) as r:
                log[f"host_fetch {addr}"] = r.read().decode()
        except Exception as exc:  # noqa: BLE001
            log[f"host_fetch {addr}"] = f"{type(exc).__name__}: {exc}"


def run_mode(mode, py, cfg, kind, port):
    out = PROJECT / f"{kind}-{mode}.json"
    out.unlink(missing_ok=True)
    args = [PROJECT / "probe.py", out] if kind == "probe" else [PROJECT / "workload.py", out, HOST_PORT, port]
    side = {}
    fetcher = None
    if kind == "workload":
        # Each option must build the package itself, not find the last option's copy.
        subprocess.run([str(py), "-m", "pip", "uninstall", "-y", "-q", "six"], capture_output=True)
        fetcher = threading.Thread(target=fetch_cell_backend, args=(port, side), daemon=True)
        fetcher.start()
    try:
        code, meta = LAUNCHERS[mode](py, cfg, args)
    except Exception as exc:  # noqa: BLE001
        code, meta = None, {"launch_error": f"{type(exc).__name__}: {exc}"}
    if fetcher:
        fetcher.join(5)
        meta["host_side"] = side
    result = json.loads(out.read_text()) if out.exists() else None
    return {"exit": code, "meta": meta, "result": result}


def table(title, report):
    print(f"\n### {title}\n")
    rows = sorted({k for m in report.values() if m["result"] for k in m["result"]})
    print("| check | " + " | ".join(report) + " |")
    print("|---|" + "---|" * len(report))
    for row in rows:
        cells = []
        for m in report.values():
            v = (m["result"] or {}).get(row)
            cells.append("-" if v is None else ("ok" if v["ok"] else "ERR") + ": " + v["detail"][:70].replace("|", "/").replace("\n", " "))
        print(f"| {row} | " + " | ".join(cells) + " |")


HOST_PORT = 47901


def main():
    assert os.environ.get(MARKER_VAR), "run with SPIKE_SECRET set"
    dpapi_hex = plant_secrets()
    py = make_venv()
    cfg = {
        "server_pid": os.getpid(), "marker_var": MARKER_VAR, "data_home": str(DATA_HOME),
        "data_marker": str(DATA_HOME / ".master_key"), "userdata_marker": str(USERDATA / "Local State"),
        "documents_marker": str(DOCS / "private.txt"), "project": str(PROJECT),
        "project_file": str(PROJECT / "data.csv"), "cred_target": CRED_TARGET,
        "dpapi_file": str(DATA_HOME / "refresh-token.dat"), "dpapi_hex": dpapi_hex,
    }
    host = http.server.ThreadingHTTPServer(("127.0.0.1", HOST_PORT), HostHandler)
    threading.Thread(target=host.serve_forever, daemon=True).start()
    modes = sys.argv[1:] or list(LAUNCHERS)
    probes, workloads = {}, {}
    for i, mode in enumerate(modes):
        if mode == "low_integrity":
            label_once()
        probes[mode] = run_mode(mode, py, cfg, "probe", None)
        t0 = time.time()
        workloads[mode] = run_mode(mode, py, cfg, "workload", 47910 + i)
        workloads[mode]["seconds"] = round(time.time() - t0, 1)
        print(f"{mode}: probe exit {probes[mode]['exit']}, workload exit {workloads[mode]['exit']}", flush=True)
    print(json.dumps({"probe": probes, "workload": workloads}, indent=1))
    table("Probe (what the cell can reach)", probes)
    table("Workload (what the cell must still do)", workloads)


if __name__ == "__main__":
    main()
