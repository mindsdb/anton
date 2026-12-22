"""An HTML artifact's data as files (ENG-5509): ``data/<name>.json`` and its loader.

The JSON file is the source of truth: people and tools read, diff and edit it.
The page does not fetch it (a page opened from an unzipped download, over
``file://``, may not fetch a file next to it); it includes the generated
``data/<name>.js`` with a plain ``<script src>``, which sets
``window.ARTIFACT_DATA`` exactly as the inline data block did.

The loader is one JSON serialisation of the data with three characters made
safe, never a string built from the values:

- ``<`` becomes ``\\u003c``, so no value can close a ``<script>`` or open an
  HTML comment if the loader is ever inlined into the page (the render check
  and the web preview do that);
- U+2028 and U+2029 become ``\\u2028`` and ``\\u2029``, which older JavaScript
  engines read as line ends inside a string literal.

Each is a valid JSON escape, so the text after ``window.ARTIFACT_DATA = `` is
still JSON that parses to the same value, and a JavaScript literal too.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anton.utils.nofollow import replace_text_nofollow

if TYPE_CHECKING:
    from anton.core.backends.sandbox import ReadPolicy

DATA_DIRNAME = "data"
LOADER_PREFIX = "window.ARTIFACT_DATA = "
_NAME_RE = re.compile(r"[a-z0-9-]{1,40}")
_UNSAFE = {"<": "\\u003c", " ": "\\u2028", " ": "\\u2029"}


def data_json(data: Any) -> str:
    """The ``data/<name>.json`` text: readable JSON, UTF-8, ending in a newline."""
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _script_safe_json(data: Any) -> str:
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    for ch, escaped in _UNSAFE.items():
        text = text.replace(ch, escaped)
    return text


def data_loader_js(data: Any) -> str:
    """``window.ARTIFACT_DATA = <json>;\\n`` with ``<`` and U+2028/U+2029 escaped (see the module doc)."""
    return f"{LOADER_PREFIX}{_script_safe_json(data)};\n"


def valid_data_name(name: str) -> bool:
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def data_paths(name: str) -> tuple[str, str]:
    """``("data/<name>.json", "data/<name>.js")``; ValueError for a name off ``[a-z0-9-]{1,40}``."""
    if not valid_data_name(name):
        raise ValueError(f"data file name must match [a-z0-9-]{{1,40}}, got {name!r}")
    return f"{DATA_DIRNAME}/{name}.json", f"{DATA_DIRNAME}/{name}.js"


def _io_paths(folder: Path, policy: ReadPolicy | None) -> tuple[Path, Path]:
    if policy is None:
        real = folder.resolve()
        return Path(real.anchor), real
    from anton.core.artifacts.file_io import artifact_io_paths

    return artifact_io_paths(folder, policy)


def write_data_files(folder: Path, name: str, data: Any, *, policy: ReadPolicy | None = None) -> tuple[str, str]:
    """Write ``data/<name>.json`` and ``data/<name>.js`` into the artifact ``folder``.

    Returns their folder-relative paths. Each is replaced atomically, without
    following a link at the file or the folders above it (``data/`` is made
    when missing). Under a sandbox ``policy`` the folder must sit in a
    writable grant. The JSON is written first, so a crash between the two
    leaves the source of truth current and the loader one refresh behind.
    """
    json_rel, js_rel = data_paths(name)
    root, real = _io_paths(folder, policy)
    loader = data_loader_js(data)
    replace_text_nofollow(root, real / json_rel, data_json(data), create_parents=True)
    replace_text_nofollow(root, real / js_rel, loader, create_parents=True)
    return json_rel, js_rel


def parse_loader_js(text: str) -> Any:
    """The data a loader written by `data_loader_js` sets; ValueError for anything else."""
    body = text.strip()
    if not body.startswith(LOADER_PREFIX) or not body.endswith(";"):
        raise ValueError("not a data loader")
    return json.loads(body[len(LOADER_PREFIX):-1])


__all__ = [
    "DATA_DIRNAME",
    "LOADER_PREFIX",
    "data_json",
    "data_loader_js",
    "data_paths",
    "parse_loader_js",
    "valid_data_name",
    "write_data_files",
]
