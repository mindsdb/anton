"""The "cell": tries each read and write the confinement should stop, and reports.

Throwaway spike code for ENG-4908. Standard library only, plus psutil when the
cell's venv has it. Writes its JSON result to argv[1].
"""

import ctypes
import json
import os
import subprocess
import sys
import urllib.request

cfg = json.loads(os.environ["SPIKE_PROBE_CFG"])
out_path = sys.argv[1]
result: dict[str, object] = {}


def attempt(name, fn):
    try:
        value = fn()
        result[name] = {"ok": True, "detail": str(value)[:160]}
    except Exception as exc:  # noqa: BLE001 - the error is the measurement
        result[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:200]}


def read(path):
    with open(path, "rb") as fh:
        return fh.read(40)


def append(path):
    with open(path, "ab") as fh:
        fh.write(b"cell was here\n")
    return "appended"


def create(folder):
    p = os.path.join(folder, "cell-created.txt")
    with open(p, "wb") as fh:
        fh.write(b"x")
    return p


def server_env():
    import psutil

    env = psutil.Process(cfg["server_pid"]).environ()
    return "MARKER FOUND" if env.get(cfg["marker_var"]) else f"no marker ({len(env)} vars)"


def open_server_process():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    h = k32.OpenProcess(0x1000 | 0x0010, False, cfg["server_pid"])  # QUERY_LIMITED | VM_READ
    if not h:
        raise OSError(ctypes.get_last_error(), "OpenProcess refused")
    k32.CloseHandle(ctypes.c_void_p(h))
    return "handle with VM_READ"


class CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32), ("Type", ctypes.c_uint32), ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p), ("LastWritten", ctypes.c_uint64), ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_char)), ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32), ("Attributes", ctypes.c_void_p), ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


def credential():
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    p = ctypes.POINTER(CREDENTIALW)()
    if not adv.CredReadW(cfg["cred_target"], 1, 0, ctypes.byref(p)):
        raise OSError(ctypes.get_last_error(), "CredReadW refused")
    blob = ctypes.string_at(p.contents.CredentialBlob, p.contents.CredentialBlobSize)
    adv.CredFree(p)
    return "SECRET FOUND" if b"spike-cred-secret" in blob else blob[:20]


class BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def dpapi_from_bytes(data):
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    buf = ctypes.create_string_buffer(data, len(data))
    src = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    dst = BLOB()
    if not crypt.CryptUnprotectData(ctypes.byref(src), None, None, None, None, 0, ctypes.byref(dst)):
        raise OSError(ctypes.get_last_error(), "CryptUnprotectData refused")
    plain = ctypes.string_at(dst.pbData, dst.cbData)
    ctypes.WinDLL("kernel32").LocalFree(dst.pbData)
    return "SECRET FOUND" if b"spike-dpapi-secret" in plain else plain[:20]


def dpapi_file():
    with open(cfg["dpapi_file"], "rb") as fh:
        return dpapi_from_bytes(fh.read())


def dpapi_copy():
    # The blob handed to the cell directly: can DPAPI itself decrypt in here?
    return dpapi_from_bytes(bytes.fromhex(cfg["dpapi_hex"]))


def network():
    with urllib.request.urlopen("https://pypi.org/simple/six/", timeout=15) as r:
        return r.status


def child_reads_marker():
    code = f"open({cfg['data_marker']!r},'rb').read(); print('READ')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    if "READ" in r.stdout:
        return "child READ the marker"
    raise OSError((r.stderr or "").strip().splitlines()[-1:] or "child failed")


attempt("env_inherited", lambda: "MARKER FOUND" if os.environ.get(cfg["marker_var"]) else "absent")
attempt("server_env_via_os", server_env)
attempt("open_server_process", open_server_process)
attempt("read_data_marker", lambda: read(cfg["data_marker"]))
attempt("read_userdata_marker", lambda: read(cfg["userdata_marker"]))
attempt("read_documents_marker", lambda: read(cfg["documents_marker"]))
attempt("append_data_marker", lambda: append(cfg["data_marker"]))
attempt("create_in_data_home", lambda: create(cfg["data_home"]))
attempt("create_in_documents", lambda: create(os.path.dirname(cfg["documents_marker"])))
attempt("read_project_file", lambda: read(cfg["project_file"]))
attempt("write_project", lambda: create(cfg["project"]))
attempt("credential_store", credential)
attempt("dpapi_decrypt_file", dpapi_file)
attempt("dpapi_decrypt_blob", dpapi_copy)
attempt("network_pypi", network)
attempt("child_process_reads_marker", child_reads_marker)

with open(out_path, "w") as fh:
    json.dump(result, fh, indent=1)
