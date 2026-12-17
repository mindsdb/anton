"""Refresh an HTML dashboard from an in-memory JSON value in the scratchpad."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from anton.core.artifact_editor.workspace import ArtifactWorkspace
from anton.core.artifacts.store import ArtifactStore
from anton.core.tools.generate_artifact import component_page, observed_data, places


def _script_json(html: str, script_id: str):
    match = re.search(
        r'<script\b(?=[^>]*\bid=["\']' + re.escape(script_id) + r'["\'])[^>]*>(.*?)</script\b[^>]*>',
        html, re.S | re.I)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except (ValueError, RecursionError):
        return None


def _kind(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null"


def _merged(items: list, depth: int = 0):
    """One reference row: the fields every old row has, including nested objects and arrays.

    A field only some old rows carry is optional to the page, so new rows may omit it.
    """
    if depth > 12:
        raise ValueError("The existing data is nested too deeply to compare safely.")
    objects = [item for item in items if isinstance(item, dict)]
    if objects:
        keys = [key for key in objects[0] if all(key in item for item in objects)]
        return {key: _merged([item[key] for item in objects], depth + 1) for key in keys}
    arrays = [item for item in items if isinstance(item, list)]
    if arrays:
        return [value for item in arrays for value in item]
    return next((item for item in items if item is not None), None)


def _shape_gaps(old, new, path: str = "data", depth: int = 0) -> list[str]:
    """Fields every new row must retain, with matching types and container structure.

    New fields, empty arrays and null scalar measures are allowed. A null
    cannot replace an object or array that the page may traverse.
    """
    if depth > 12:
        return [f"{path} is nested too deeply to compare safely"]
    if old is None:
        return []
    if new is None and not isinstance(old, (dict, list)):
        return []
    if _kind(old) != _kind(new):
        return [f"{path} was {_kind(old)}, is now {_kind(new)}"]
    if isinstance(old, dict):
        gaps = []
        for key, value in old.items():
            where = f"{path}.{key}"
            if key not in new:
                gaps.append(f"{where} is missing")
            else:
                gaps += _shape_gaps(value, new[key], where, depth + 1)
        return gaps
    if isinstance(old, list) and old and new:
        try:
            reference = _merged(old, depth)
        except ValueError as exc:
            return [f"{path}: {exc}"]
        return [gap for i, item in enumerate(new)
                for gap in _shape_gaps(reference, item, f"{path}[{i}]", depth + 1)]
    return []


def refresh_data(folder: str | Path, data: dict | list) -> Callable[[], None]:
    """Replace one registered page's bound dataset. Return an undo function for a failed page check."""
    folder = Path(folder).absolute()
    artifact = ArtifactStore(folder.parent).read_metadata(folder.name)
    if artifact is None or artifact.type != "html-app":
        raise ValueError("Select a registered HTML dashboard with list_artifacts.")
    workspace = ArtifactWorkspace(folder, kind="html-app", primary=artifact.primary)
    page = workspace.primary
    if not page or not page.lower().endswith((".html", ".htm")):
        raise ValueError("The artifact has no primary HTML page.")

    page_file = workspace._read_raw(page)
    if page_file is None:
        raise ValueError("The primary HTML page is missing.")
    html = page_file[0].decode("utf-8")
    # The page binds its data inline (the observed block) or, made with multi-file
    # artifacts on (ENG-5509), as data/<name>.json plus the loader the page includes.
    # A refresh keeps whichever form the page has.
    data_rel = observed_data.bound_data_file(html)
    if data_rel is not None:
        data_file = workspace._read_raw(data_rel)
        try:
            bound = json.loads(data_file[0]) if data_file is not None else None
        except (ValueError, RecursionError):
            bound = None
    else:
        bound = _script_json(html, observed_data.DATA_ID)
    if not isinstance(bound, dict) or len(bound) != 1:
        raise ValueError("A data-only refresh requires exactly one embedded dataset. The artifact is unchanged.")
    key, previous = next(iter(bound.items()))
    if not isinstance(data, (dict, list)):
        raise ValueError("Supply a JSON object or array.")
    wire = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(wire) > 4 * 1024 * 1024:
        raise ValueError("Aggregate the data first. The refresh limit is 4 MB.")
    # Compare the JSON representation the page will actually read.
    fresh = json.loads(wire)
    if observed_data.credential_bearing(fresh):
        raise ValueError("The source data appears to contain a credential.")
    gaps = _shape_gaps(previous, fresh)
    if gaps:
        raise ValueError("The page expects the previous data shape: " + ", ".join(gaps[:12]))

    entries = {key: fresh}
    checks = _script_json(html, observed_data.CHECKS_ID) is not None
    found = places.index(entries) if places.needed(html) else None
    name = observed_data.bound_data_name(html) if data_rel is not None else None
    updated = observed_data.bind(
        html, entries, found, checks=checks, as_files=name is not None,
        **({"name": name} if name else {}),
    )
    handoff = "observed-data.json"
    prior_handoff = workspace._read_raw(handoff)
    originals = {handoff: prior_handoff}
    changes = {handoff: (wire, prior_handoff[1] if prior_handoff else 0o644)}
    if updated != html:
        # Unchanged for a page bound as files without places or figure checks:
        # the refresh then touches only its data files.
        originals[page] = page_file
        changes[page] = (updated.encode("utf-8"), page_file[1])
    if name is not None:
        for rel, text in observed_data.data_file_texts(entries, name).items():
            originals[rel] = workspace._read_raw(rel)
            changes[rel] = (text.encode("utf-8"), originals[rel][1] if originals[rel] else 0o644)
    workspace._commit(changes)
    # The refresh keeps the script, and on a compiled page it is buried under the runtime.
    if program := component_page.existing_program(updated):
        print(f"The page's script, unchanged by the refresh:\n{program}")

    def undo():
        """Restore the original files only while both still hold this refresh."""
        if any(workspace._read_raw(path) != state for path, state in changes.items()):
            raise ValueError("The artifact changed after this refresh. Inspect the newer version before restoring.")
        workspace._commit(originals)

    return undo
