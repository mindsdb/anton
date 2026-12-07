"""The "server": plants synthetic secrets, then runs the probe cell under each option.

Throwaway spike code for ENG-4908. Run on Windows with SPIKE_SECRET set in this
process's own environment (the marker the cell must not read).
"""

import ctypes
import ctypes.wintypes as wt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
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
    (PROJECT / "tmp").mkdir()
    return py


def cell_env(cfg):
    keep = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "USERPROFILE",
            "APPDATA", "LOCALAPPDATA", "USERNAME", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    tmp = str(PROJECT / "tmp")
    env.update(TEMP=tmp, TMP=tmp, PIP_CACHE_DIR=str(PROJECT / "tmp" / "pip-cache"),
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
    check(adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0002 | 0x0008 | 0x0001 | 0x0080, ctypes.byref(tok)), "OpenProcessToken")
    check(adv.DuplicateTokenEx(tok, 0xF01FF, None, 2, 1, ctypes.byref(new)), "DuplicateTokenEx")
    sid = ctypes.c_void_p()
    check(adv.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)), "low SID")
    label = SID_AND_ATTRIBUTES(sid, 0x20)
    check(adv.SetTokenInformation(new, 25, ctypes.byref(label), ctypes.sizeof(label) + adv.GetLengthSid(sid)), "SetTokenInformation")
    return new


def launch_low_integrity(py, cfg, out):
    token = low_integrity_token()
    si, pi = STARTUPINFOW(), PROCESS_INFORMATION()
    si.cb = ctypes.sizeof(si)
    cmd = ctypes.create_unicode_buffer(f'"{py}" "{PROJECT / "probe.py"}" "{out}"')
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


def launch_appcontainer(py, cfg, out, *, internet=True):
    sid, sid_str = appcontainer_sid()
    base = Path(sys.base_prefix)
    grants = {str(PROJECT): grant(PROJECT, sid_str, "F"), str(base): grant(base, sid_str, "RX")}
    caps = (SID_AND_ATTRIBUTES * 1)()
    cap_sid = ctypes.c_void_p()
    check(adv.ConvertStringSidToSidW("S-1-15-3-1", ctypes.byref(cap_sid)), "internetClient SID")  # internetClient
    caps[0] = SID_AND_ATTRIBUTES(cap_sid, 0x4)  # SE_GROUP_ENABLED
    sc = SECURITY_CAPABILITIES(sid, caps if internet else None, 1 if internet else 0, 0)
    size = ctypes.c_size_t()
    k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    check(k32.InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size)), "InitializeProcThreadAttributeList")
    check(k32.UpdateProcThreadAttribute(attrs, 0, 0x20009, ctypes.byref(sc), ctypes.sizeof(sc), None, None),
          "UpdateProcThreadAttribute")
    si, pi = STARTUPINFOEXW(), PROCESS_INFORMATION()
    si.StartupInfo.cb = ctypes.sizeof(si)
    si.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
    cmd = ctypes.create_unicode_buffer(f'"{py}" "{PROJECT / "probe.py"}" "{out}"')
    check(k32.CreateProcessW(None, cmd, None, None, False,
                             CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                             env_block(cell_env(cfg)), str(PROJECT), ctypes.byref(si), ctypes.byref(pi)),
          "CreateProcessW(AppContainer)")
    code = run_and_wait(pi, kill_on_close_job())
    return code, {"sid": sid_str, "icacls": grants}


# ----------------------------------------------------------------- option: Codex sandbox

def launch_codex(py, cfg, out):
    codex = shutil.which("codex") or shutil.which("codex.cmd")
    if not codex:
        return None, {"error": "codex not on PATH"}
    cmd = [codex, "sandbox", "windows", "--full-auto", "--", str(py), str(PROJECT / "probe.py"), str(out)]
    r = subprocess.run(cmd, cwd=PROJECT, env=cell_env(cfg), capture_output=True, text=True, timeout=600)
    return r.returncode, {"cmd": " ".join(cmd[:4]), "stdout": r.stdout[-1500:], "stderr": r.stderr[-1500:]}


# ----------------------------------------------------------------- main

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
    report = {}
    modes = sys.argv[1:] or ["plain", "low_integrity", "appcontainer", "codex"]

    for mode in modes:
        out = PROJECT / f"result-{mode}.json"
        out.unlink(missing_ok=True)
        meta = {}
        try:
            if mode == "plain":
                r = subprocess.run([str(py), str(PROJECT / "probe.py"), str(out)], env=cell_env(cfg), cwd=PROJECT)
                code = r.returncode
            elif mode == "low_integrity":
                # Cowork's own folders: no read, write or execute from below Medium.
                for d in (DATA_HOME, USERDATA):
                    set_label(d, "S:(ML;OICI;NRNWNX;;;ME)")
                # The project and the cell's temp: writable from Low.
                set_label(PROJECT, "S:(ML;OICI;NW;;;LW)")
                code = launch_low_integrity(py, cfg, out)
            elif mode == "appcontainer":
                code, meta = launch_appcontainer(py, cfg, out)
            elif mode == "codex":
                code, meta = launch_codex(py, cfg, out)
            else:
                raise SystemExit(f"unknown mode {mode}")
        except Exception as exc:  # noqa: BLE001
            code, meta = None, {"launch_error": f"{type(exc).__name__}: {exc}"}
        result = json.loads(out.read_text()) if out.exists() else None
        report[mode] = {"exit": code, "meta": meta, "result": result}

    print(json.dumps(report, indent=1))
    rows = sorted({k for m in report.values() if m["result"] for k in m["result"]})
    print("\n| check | " + " | ".join(report) + " |")
    print("|---|" + "---|" * len(report))
    for row in rows:
        cells = []
        for m in report.values():
            v = (m["result"] or {}).get(row)
            cells.append("-" if v is None else ("ALLOWED" if v["ok"] else "refused"))
        print(f"| {row} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
