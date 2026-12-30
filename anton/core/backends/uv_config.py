"""An install-local uv configuration with credentialed indexes served by the relay."""

from __future__ import annotations

import datetime
import json
import tempfile
import tomllib
from collections.abc import Callable, Collection, Mapping
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from anton.core.backends import sandbox


# uv reads these fields from the project's pyproject.toml independently. They
# aren't valid in the standalone uv.toml accepted by --config-file.
_PROJECT_FIELDS = {
    "build-backend", "conflicts", "default-groups", "dependency-groups", "dev-dependencies",
    "environments", "managed", "package", "required-environments", "sources", "workspace",
}


def _merge(higher: dict, lower: dict) -> dict:
    """uv layers project, user and system settings in that order."""
    merged = dict(lower)
    for key, value in higher.items():
        fallback = lower.get(key)
        if isinstance(value, dict) and isinstance(fallback, dict):
            value = _merge(value, fallback)
        elif isinstance(value, list) and isinstance(fallback, list):
            value = value + fallback
        merged[key] = value
    return merged


def _absolute_url(value: str, root: Path) -> str:
    if "://" in value or Path(value).is_absolute():
        return value
    return str(root / value)


def _config(env: Mapping[str, str], cwd: Path) -> dict | None:
    merged = {}
    for path in sandbox._uv_config_files(env, cwd):
        try:
            with path.open("rb") as handle:
                table = tomllib.load(handle)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return None  # Let uv report its own configuration diagnostic.
        if path.name == "pyproject.toml":
            tool = table.get("tool", {})
            if not isinstance(tool, dict) or not isinstance(tool.get("uv"), dict):
                return None
            table = {k: v for k, v in tool["uv"].items() if k not in _PROJECT_FIELDS}
        # uv rebases index and find-links paths against each originating file
        # before merging it. Other pip options retain their usual working dir.
        root = path.absolute().parent
        for section in (table, table.get("pip", {})):
            if not isinstance(section, dict):
                return None
            indexes = section.get("index", [])
            if not isinstance(indexes, list):
                return None
            for index in indexes:
                if not isinstance(index, dict) or not isinstance(index.get("url"), str):
                    return None
                if "name" in index and not isinstance(index["name"], str):
                    return None
                index["url"] = _absolute_url(index["url"], root)
            if "index-url" in section:
                if not isinstance(section["index-url"], str):
                    return None
                section["index-url"] = _absolute_url(section["index-url"], root)
            for key in ("extra-index-url", "find-links"):
                if key in section:
                    if not isinstance(section[key], list) or not all(isinstance(url, str) for url in section[key]):
                        return None
                    section[key] = [_absolute_url(url, root) for url in section[key]]
            try:
                for url in (*(index["url"] for index in indexes), section.get("index-url", ""),
                            *section.get("extra-index-url", []), *section.get("find-links", [])):
                    urlsplit(url)
            except ValueError:
                return None  # No parser accepts this URL, so it cannot be routed.
        merged = _merge(merged, table)
    return merged


def _literal(value) -> str:
    """Inline TOML for the built-in types produced by tomllib."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    return "{" + ", ".join(f"{_literal(k)} = {_literal(v)}" for k, v in value.items()) + "}"


@contextmanager
def routed_uv_config(
    env: Mapping[str, str], server_env: Mapping[str, str], route: Callable, *, cwd: Path | None = None,
    always_route: Collection[str] = (),
):
    """Yield a config override only if uv needs to use the relay for a configured index.

    ``always_route`` are index URLs routed even with no credentials
    (``sandbox.routed_index_options``).
    """
    settings = _config(server_env, cwd or Path.cwd())
    if not settings:
        yield None
        return

    # An environment declaration shadows the config index with that name.
    declared = {
        word.partition("=")[0] for key in ("UV_INDEX", "UV_DEFAULT_INDEX")
        for word in env.get(key, "").split() if "=" in word and "://" not in word.partition("=")[0]
    }
    changed = False
    # The publish endpoint can carry a token and is irrelevant to pip install.
    settings.pop("publish-url", None)
    for section in (settings, settings.get("pip", {})):
        seen = declared.copy()
        for index in section.get("index", []):
            url, name = index["url"], index.get("name")
            # Publish URLs have no role in an install and can hold credentials.
            index.pop("publish-url", None)
            shadowed = name in seen or (index.get("default") and env.get("UV_DEFAULT_INDEX"))
            if name:
                seen.add(name)
            if shadowed or index.get("authenticate") == "never":
                if sandbox._has_credentials(url):
                    index["url"] = sandbox._url_without_credentials(url)
                    changed = True
                continue
            user, password = None, None
            if (name, url) in sandbox._TRUSTED_INDEX_URLS:
                user, password = sandbox._named_index_credentials(server_env, name)
            if user is None and password is None and not sandbox._has_credentials(url) and url not in always_route:
                continue
            index["url"] = route(url, username=user, password=password)
            # "always" applies to the upstream. The local relay can authenticate
            # the client via userinfo on its URL or an opaque path.
            if index.get("authenticate") == "always" and urlsplit(index["url"]).username is None:
                index.pop("authenticate")
            changed = True

        # Older uv settings can carry credentials as well, including in [pip].
        def relay_url(url: str) -> str:
            nonlocal changed
            if sandbox._has_credentials(url) or url in always_route:
                changed = True
                return route(url, username=None, password=None)
            return url

        if "index-url" in section:
            section["index-url"] = relay_url(section["index-url"])
        for key in ("extra-index-url", "find-links"):
            if key in section:
                section[key] = [relay_url(url) for url in section[key]]
    if not changed:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="anton-uv-index-") as folder:
        path = Path(folder) / "uv.toml"
        path.write_text("".join(f"{_literal(key)} = {_literal(value)}\n" for key, value in settings.items()), encoding="utf-8")
        yield str(path)
