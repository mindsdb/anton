"""Pip configuration shared by host startup and the isolated installer lookup."""

from __future__ import annotations

import configparser
import json
import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path


def _pip_config_settings(
    env: Mapping[str, str], *, installer: bool = False, site_file: Path | None = None,
) -> dict[str, str]:
    """Snapshot pip config in precedence order; only the installer uses user settings."""
    explicit = env.get("PIP_CONFIG_FILE")
    if explicit == os.devnull:
        return {}
    # A user's implicit pip.conf is writable by desktop code. It cannot
    # authorize transport settings for requests carrying host credentials.
    if sys.platform == "win32":
        # ProgramData can contain directories created by ordinary users.
        # The host must explicitly designate an administrator-managed pip.ini
        # to authorize its credentials. pip itself still reads the usual file.
        files = [Path(env["PROGRAMDATA"]) / "pip/pip.ini"] if installer and env.get("PROGRAMDATA") else []
    elif sys.platform == "darwin":
        files = [Path("/Library/Application Support/pip/pip.conf")]
    else:
        files = [Path(d) / "pip/pip.conf" for d in (env.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":") if d]
        files.append(Path("/etc/pip.conf"))
    if installer and not (explicit and Path(explicit).exists()):
        if sys.platform == "win32":
            # A minimal installer environment may lack both USERPROFILE and
            # HOMEPATH. Only the legacy per-user file needs a home directory.
            try:
                home = Path.home()
            except RuntimeError:
                pass
            else:
                files.append(home / "pip/pip.ini")
            if env.get("APPDATA"):
                files.append(Path(env["APPDATA"]) / "pip/pip.ini")
        else:
            home = Path.home()
            files.append(home / ".pip/pip.conf")
            support = home / "Library/Application Support/pip"
            if sys.platform == "darwin":
                files.append((support if support.is_dir() else home / ".config/pip") / "pip.conf")
            else:
                files.append(Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "pip/pip.conf")
    if site_file is not None:
        files.append(site_file)
    if explicit:
        files.append(Path(explicit))
    # pip combines the files first, then prefers [install] over [global].
    settings: dict[str, dict[str, str]] = {"global": {}, "install": {}}
    for path in files:
        parser = configparser.RawConfigParser()
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    continue
                parser.read_file(handle)
        except (OSError, UnicodeError, configparser.Error):
            continue
        for section in settings:
            if not parser.has_section(section):
                continue
            for raw, value in parser.items(section):
                option = raw.lower().replace("_", "-").removeprefix("--")
                if option in ("proxy", "cert", "client-cert", "trusted-host", "index-url", "extra-index-url", "find-links"):
                    value = value.strip()
                    if option in ("cert", "client-cert"):
                        value = os.path.expanduser(value)
                    settings[section]["PIP_" + option.upper().replace("-", "_")] = value
    return settings["global"] | settings["install"]


if __name__ == "__main__":
    site = Path(sys.argv[1]) / ("pip.ini" if os.name == "nt" else "pip.conf")
    settings = _pip_config_settings(os.environ, installer=True, site_file=site)
    keys = ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_PROXY")
    print(json.dumps({key: settings[key] for key in keys if key in settings}))
