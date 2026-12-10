import os as _os
import sys as _sys

if _sys.platform == "win32" and "ANTON_APPCONTAINER_VOLUMES" in _os.environ and not hasattr(_os, "_anton_container"):
    _os._anton_container = True
    _mkdir = _os.mkdir

    def _inheriting_mkdir(path, mode=0o777, *, dir_fd=None):
        return _mkdir(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)

    _os.mkdir = _inheriting_mkdir

    # An AppContainer token cannot open the null device at all, so os.devnull and
    # subprocess.DEVNULL fail. Stand in for it with pipes: a read end whose writer
    # is already closed reads as end-of-file, and a drained pipe discards writes.
    _os_open = _os.open
    try:
        _os.close(_os_open(_os.devnull, _os.O_RDWR))
    except PermissionError:
        import builtins as _builtins
        import io as _io

        _sep = _os.sep
        _nulls = ("nul", "nul:", _sep * 2 + "." + _sep + "nul")
        _sink = []

        def _is_null(path):
            if isinstance(path, int):
                return False
            try:
                path = _os.fsdecode(_os.fspath(path))
            except TypeError:
                return False
            return path.lower().replace("/", _sep) in _nulls

        def _null_read():
            r, w = _os.pipe()
            _os.close(w)
            return r

        def _null_write():
            if not _sink:
                import threading

                r, w = _os.pipe()

                def _drain():
                    while _os.read(r, 65536):
                        pass

                threading.Thread(target=_drain, name="anton-null-sink", daemon=True).start()
                _sink.append(w)
            return _os.dup(_sink[0])

        def _null_fd(reading):
            return _null_read() if reading else _null_write()

        def _open_fd(path, flags, *args, **kwargs):
            if _is_null(path):
                return _null_fd(flags & 3 == _os.O_RDONLY)
            return _os_open(path, flags, *args, **kwargs)

        _os.open = _open_fd
        _open = _builtins.open

        def _open_file(file, mode="r", *args, **kwargs):
            if _is_null(file):
                fd = _null_fd("r" in mode and "+" not in mode)
                return _open(fd, mode.replace("a", "w").replace("x", "w"), *args, **kwargs)
            return _open(file, mode, *args, **kwargs)

        _builtins.open = _io.open = _open_file

        import subprocess as _subprocess

        _get_handles = _subprocess.Popen._get_handles

        def _handles(self, stdin, stdout, stderr):
            devnull = _subprocess.DEVNULL
            fds = []
            if stdin == devnull:
                stdin = _null_read()
                fds.append(stdin)
            if stdout == devnull:
                stdout = _null_write()
                fds.append(stdout)
            if stderr == devnull:
                stderr = _null_write()
                fds.append(stderr)
            try:
                return _get_handles(self, stdin, stdout, stderr)
            finally:
                for fd in fds:
                    _os.close(fd)

        _subprocess.Popen._get_handles = _handles

    import nt as _nt
    import ntpath as _ntpath

    _final = _nt._getfinalpathname
    _volumes = [pair.split("=", 1) for pair in _os.environ.get("ANTON_APPCONTAINER_VOLUMES", "").split(";") if "=" in pair]

    def _device_name(path):
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = ctypes.c_void_p
        handle = k32.CreateFileW(str(path), 0, 7, None, 3, 0x02000000, None)
        if handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            buf = ctypes.create_unicode_buffer(32768)
            if not k32.GetFinalPathNameByHandleW(ctypes.c_void_p(handle), buf, 32768, 2):  # VOLUME_NAME_NT
                raise ctypes.WinError(ctypes.get_last_error())
            return buf.value
        finally:
            k32.CloseHandle(ctypes.c_void_p(handle))

    def _getfinalpathname(path):
        try:
            return _final(path)
        except PermissionError as error:
            try:
                name = _device_name(path)
            except OSError:
                raise error from None
            for drive, device in _volumes:
                if name.lower().startswith(device.lower() + "\\"):
                    return "\\\\?\\" + drive + name[len(device):]
            raise

    _nt._getfinalpathname = _ntpath._getfinalpathname = _getfinalpathname

    # pip builds a package in a process whose PYTHONPATH it sets itself, so
    # this hook misses it there; a .pth in the venv reaches it. Written here,
    # in the container, so a link planted in the venv leads only where agent
    # code could write anyway. A venv the container can't write is left alone.
    if _sys.prefix != _sys.base_prefix:
        _site = _os.path.join(_sys.prefix, "Lib", "site-packages")

        def _put(path, text):
            try:
                with open(path, encoding="utf-8") as fh:
                    if fh.read() == text:
                        return
            except OSError:
                pass
            part = "%s.%d" % (path, _os.getpid())
            with open(part, "w", encoding="utf-8") as fh:
                fh.write(text)
            _os.replace(part, path)

        try:
            with open(__file__, encoding="utf-8") as _fh:
                _put(_os.path.join(_site, "_anton_appcontainer_hook.py"), _fh.read())
            _put(_os.path.join(_site, "_anton_appcontainer_hook.pth"), "import _anton_appcontainer_hook\n")
        except OSError:
            pass
