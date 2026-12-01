"""Auto-update check for Anton."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple

from rich.markup import escape

from anton.utils.private_dir import (
    PrivateFolderRefused,
    anton_dir_refused,
    require_private_home,
    write_text_with_umask_mode,
)


_TOTAL_TIMEOUT = 10  # Hard ceiling — update check never blocks startup longer than this

# Records the last release tag whose force-reinstall did NOT take (the installed
# version never matched the tag). A fresh terminal would otherwise re-run
# `uv tool install --force` for that same doomed tag on every launch — which can
# corrupt the running tool env (partial rich/typer, or the package vanishing),
# especially on Windows (ENG-655). We suppress re-attempting the SAME tag until a
# newer one appears.
_SKIP_MARKER = Path("~/.anton/.update_skip_tag").expanduser()

_RELEASES_LATEST_URL = "https://api.github.com/repos/mindsdb/anton/releases/latest"
_GITHUB_API_HEADERS = {"Accept": "application/vnd.github+json"}


def check_and_update(console, settings) -> bool:
    """Check for a newer version of Anton and self-update if available.

    Runs in a thread with a hard timeout so it never blocks startup,
    even if DNS resolution or network calls hang on Windows.

    Returns True if an update was applied and the process should restart.
    """
    import os

    if settings.disable_autoupdates:
        return False

    # Guard against infinite restart loops.  _reexec() sets this before
    # replacing the process; the new process inherits it and skips the check.
    if os.environ.get("_ANTON_UPDATED"):
        return False

    result: dict = {}

    def _worker():
        try:
            _check_and_update(result, settings)
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=_TOTAL_TIMEOUT)

    if t.is_alive():
        # Deadline exceeded — the upgrade may still be running in the background.
        # Discard the result so we never restart with partially-replaced files on disk.
        return False

    # Print messages collected by the worker (if it finished)
    for msg in result.get("messages", []):
        console.print(msg)

    return "new_version" in result


def _check_and_update(result: dict, settings) -> None:
    messages: list[str] = []
    result["messages"] = messages

    if shutil.which("uv") is None:
        return

    from anton.tool_environment import waits_for_private_python

    if waits_for_private_python():
        # The next start's check moves the environment onto anton's own interpreter first.
        return

    latest_tag = _fetch_latest_release_tag()
    if not latest_tag:
        return

    # Strip leading 'v' for version comparison (e.g. "v0.3.1" -> "0.3.1")
    remote_version_str = latest_tag.lstrip("v")

    # Compare versions
    from packaging.version import InvalidVersion, Version

    import anton

    try:
        local_ver = Version(anton.__version__)
        remote_ver = Version(remote_version_str)
    except InvalidVersion:
        return

    if remote_ver <= local_ver:
        return

    # A ~/.anton the start refused may be another account's: a tag planted
    # there would hold back this update, so the marker is neither read,
    # written nor removed.
    home_refused = anton_dir_refused(_SKIP_MARKER.parent)

    # Anti-thrash: if a previous run already force-reinstalled this exact tag and
    # it didn't take (installed version never matched — e.g. a tag/metadata
    # mismatch), don't reinstall it again. Re-running `uv tool install --force`
    # of the running tool every launch is what corrupts the env (ENG-655); wait
    # for a genuinely newer tag instead.
    try:
        if not home_refused and _SKIP_MARKER.is_file() and _SKIP_MARKER.read_text().strip() == latest_tag:
            return
    except Exception:
        pass

    # Newer version available — reinstall from the specific release tag
    messages.append(f"  Updating anton {local_ver} \u2192 {remote_ver}...")

    try:
        proc = _install_release(latest_tag)
    except PrivateFolderRefused as exc:
        # Such as the folder anton keeps the Python it runs on in: the message says what to do.
        messages.append(f"  [dim]Update failed: {escape(exc.strerror or str(exc))}[/]")
        return
    except Exception:
        messages.append("  [dim]Update failed, continuing...[/]")
        return

    if proc.returncode != 0:
        messages.append("  [dim]Update failed, continuing...[/]")
        return

    # Verify the upgrade actually installed the exact release version.
    # If the release tag and the installed package version diverge, do not
    # restart into a possibly confusing mixed state.
    installed_ver = _read_installed_anton_version()
    if installed_ver is None:
        messages.append("  [dim]Update could not be verified, continuing...[/]")
        return
    if installed_ver != remote_ver:
        # Remember this tag so we don't force-reinstall it again next launch
        # (see _SKIP_MARKER) \u2014 that repeated reinstall is what bricks installs.
        try:
            # The marker holds only a public release tag, so a folder that
            # cannot be made private for any other reason, such as a
            # read-only filesystem, must not stop it. It is written to a temp
            # file whose name is new for each write, so a link at the
            # marker's name is replaced, not written through.
            if not home_refused:
                try:
                    require_private_home(home=_SKIP_MARKER.parent)
                except OSError:
                    _SKIP_MARKER.parent.mkdir(parents=True, exist_ok=True)
                write_text_with_umask_mode(_SKIP_MARKER, latest_tag)
        except Exception:
            pass
        messages.append(
            "  [dim]Update skipped: installed Anton version does not match the latest release tag.[/]"
        )
        return

    # Success \u2014 clear any stale skip marker so a future re-install isn't blocked.
    try:
        if not home_refused:
            _SKIP_MARKER.unlink(missing_ok=True)
    except Exception:
        pass
    messages.append("  \u2713 Updated!")
    result["new_version"] = remote_version_str


_REPOSITORY = "https://github.com/mindsdb/anton.git"

#: What anton's own uv installs run under: what uv writes without a mode of
#: its own, such as anton's tool environment, its command, the interpreter it
#: downloads for it and the scratchpad's environments, is then the user's
#: alone, even under a umask of 002 that lets the group write it.
PRIVATE_UMASK = 0o077


class Release(NamedTuple):
    """One immutable release: the commit its tag names and that commit's dependency contract."""

    commit: str
    contract: bytes


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Release installation timed out")
    return remaining


def resolve_release(tag: str, *, deadline: float) -> Release:
    """The commit ``tag`` names and its reviewed dependency selection, read from GitHub by ``deadline``.

    Raises ValueError when the tag names no commit or the contract is empty,
    and OSError, subprocess errors or TimeoutError when either can't be read.
    """
    tag_ref = f"refs/tags/{tag}"
    result = subprocess.run(
        ["git", "ls-remote", _REPOSITORY, tag_ref, tag_ref + "^{}"],
        capture_output=True, text=True, check=True, timeout=_remaining(deadline),
    )
    refs = {ref: oid for line in result.stdout.splitlines() for oid, ref in [line.split()]}
    commit = refs.get(tag_ref + "^{}", refs.get(tag_ref, ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Could not resolve the selected release commit")
    url = f"https://raw.githubusercontent.com/mindsdb/anton/{commit}/anton/release-requirements.txt"
    with urllib.request.urlopen(url, timeout=_remaining(deadline)) as response:
        contents = response.read()
    if not contents.strip():
        raise ValueError("The release dependency contract is empty")
    return Release(commit=commit, contract=contents)


def install_release(
    release: Release,
    *,
    deadline: float,
    cache: list[str],
    python_env: dict[str, str],
    python: str | None = None,
    refresh: bool = False,
    stage: Path | None = None,
) -> subprocess.CompletedProcess:
    """Run `uv tool install` for ``release``, under a umask of 077 on macOS and Linux, by ``deadline``.

    The umask is set in the child alone, so this process's own umask never
    changes while another thread writes files. ``cache`` is the cache
    arguments, `anton.tool_environment.private_cache_args`'s: on Linux uv
    links each file it installs to its copy in its cache, so the cache the
    user's own uv projects share, which their umask may have left for the
    group to change, is never read. ``python_env`` is
    `anton.tool_environment.private_python_env`'s, added to the child's
    environment, so the tool environment runs on an interpreter in anton's
    own folder, which uv downloads when it holds none of a version that
    fits; ``python`` asks for one version (``--python``). With ``refresh``
    uv revalidates every package it has cached. A staged tool uses a private bin
    directory and relocatable entrypoints so it can replace the live tool atomically.
    """
    with tempfile.TemporaryDirectory(prefix="anton-release-") as directory:
        contract = Path(directory) / "requirements.txt"
        contract.write_bytes(release.contract)
        command = [
            "uv", "tool", "install", f"git+{_REPOSITORY}@{release.commit}", "--force", "--constraints", str(contract),
            *cache,
        ]
        if python is not None:
            command += ["--python", python]
        if refresh:
            command.append("--refresh")
        child_env = {**os.environ, **python_env}
        if stage is not None:
            child_env.update(UV_TOOL_DIR=str(stage / "tools"), UV_TOOL_BIN_DIR=str(stage / "bin"))

        def run(argv: list[str]) -> subprocess.CompletedProcess:
            return subprocess.run(
                argv, capture_output=True, timeout=_remaining(deadline), umask=PRIVATE_UMASK, env=child_env
            )

        done = run(command)
        if stage is None or done.returncode:
            return done

        # uv tool install produces the authoritative receipt, but its scripts encode
        # absolute paths. Regenerate the scripts using uv's relocatable venv support
        # while the new tree is still offline from the installed launcher.
        folder = stage / "tools" / "anton-agent"
        interpreter = folder / "bin" / "python"
        base_python = interpreter.resolve(strict=True)
        private = python_env.get("UV_PYTHON_INSTALL_DIR")
        if private and not base_python.is_relative_to(Path(private).resolve(strict=True)):
            raise ValueError("The staged environment uses a Python outside anton's private interpreter folder")
        done = run([
            "uv", "venv", "--allow-existing", "--relocatable", "--python", str(base_python), *cache, str(folder),
        ])
        if done.returncode:
            return done
        done = run([
            "uv", "pip", "install", "--reinstall", "--python", str(interpreter),
            "--constraints", str(contract), *cache, f"git+{_REPOSITORY}@{release.commit}",
        ])
        if done.returncode:
            return done
        return run([
            str(interpreter), "-I", "-c",
            "from importlib.metadata import distribution\n"
            "d = distribution('anton-agent')\n"
            "if not d.entry_points.select(group='console_scripts', name='anton'): raise SystemExit(1)\n"
            "print(d.version)",
        ])


def _install_release(tag: str) -> subprocess.CompletedProcess:
    """Install one immutable release and its reviewed dependency selection, from anton's own uv cache, on anton's own interpreter."""
    from anton.tool_environment import private_cache_args, private_python_env

    deadline = time.monotonic() + _TOTAL_TIMEOUT
    release = resolve_release(tag, deadline=deadline)
    return install_release(release, deadline=deadline, cache=private_cache_args(), python_env=private_python_env())


def _fetch_latest_release_tag() -> str:
    """Return the latest GitHub release tag, or an empty string on failure."""
    try:
        req = urllib.request.Request(_RELEASES_LATEST_URL, headers=_GITHUB_API_HEADERS)
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    tag = data.get("tag_name", "")
    return str(tag).strip()


def _read_installed_anton_version():
    """Return Anton's installed uv tool version, or None if unreadable."""
    from packaging.version import InvalidVersion, Version

    try:
        verify = subprocess.run(
            ["uv", "tool", "list"],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        return None

    if verify.returncode != 0:
        return None

    tool_list = verify.stdout.decode()
    # Match the `anton-agent` tool specifically (line-anchored). A bare
    # `anton\s+` also matches a leftover legacy `anton` tool (from before the
    # package was renamed anton -> anton-agent) — which is listed first, so the
    # verification read the WRONG tool's version and "Update skipped" fired
    # forever even after a correct install (ENG-655, confirmed on a real
    # machine that had both `anton` and `anton-agent` uv tools).
    installed_match = re.search(r"^anton-agent\s+v?(\S+)", tool_list, re.MULTILINE)
    if not installed_match:
        return None

    try:
        return Version(installed_match.group(1))
    except InvalidVersion:
        return None
