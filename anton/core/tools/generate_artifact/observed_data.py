"""Embed observed JSON without making a model transcribe the records again.

Only the artifact's canonical observed-data.json handoff is embedded. Values
remain data: script delimiters are escaped before insertion into the document.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import urlsplit

from anton.utils.datasources import scrub_output
from anton.utils.nofollow import read_bytes_nofollow

DATA_ID = "cowork-observed-json"
PLACES_ID = "cowork-places-json"
CHECKS_ID = "cowork-figure-checks"
MARKER = "data-cowork-observed"
MAX_DOUBLE_COUNTS = 200
def _invalid_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


# Compared after lowercasing and dropping "-" and "_", so apiKey, x-api-key and API_KEY all match.
CREDENTIAL_KEYS = {
    "accesstoken", "refreshtoken", "idtoken", "token", "bearer", "authorization", "password", "passwd",
    "secret", "clientsecret", "apikey", "xapikey", "privatekey", "secretkey", "accesskey",
    "secretaccesskey", "awssecretaccesskey", "sessiontoken", "connectionstring", "dsn",
}
_CREDENTIAL_WORDS = {"password", "passwd", "secret", "token", "credential", "credentials",
                     "authorization", "auth", "bearer", "dsn"}
_KEY_QUALIFIERS = {"api", "auth", "access", "private", "secret", "client", "session",
                   "signing", "encryption", "aws", "ssh"}
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s<>\"']+", re.I)


def _credential_key(key):
    key = str(key)
    compact = re.sub(r"[-_]", "", key).lower()
    if compact in CREDENTIAL_KEYS:
        return True
    words = re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower())
    # Only the last word names what the value is: token_count and auth_status are ordinary columns.
    return bool(words) and (words[-1] in _CREDENTIAL_WORDS or
                            words[-1] == "key" and len(words) > 1 and words[-2] in _KEY_QUALIFIERS)


def _credential_url(text):
    for match in _URL.finditer(text):
        try:
            if urlsplit(match.group().rstrip(".,;)]}")).password is not None:
                return True
        except ValueError:
            continue
    return False


def read_handoff(folder):
    """The data channel stays inside this artifact and has an explicit size cap."""
    raw = read_bytes_nofollow(folder, folder / "observed-data.json", limit=4 * 1024 * 1024)
    value = json.loads(raw, parse_constant=_invalid_constant)
    if not isinstance(value, (dict, list)):
        raise ValueError("Structured source data must be an object or array.")
    return value


def _credential_structure(value):
    if isinstance(value, dict):
        return any(_credential_key(k) or _credential_structure(v)
                   for k, v in value.items())
    if isinstance(value, list):
        return any(_credential_structure(v) for v in value)
    if isinstance(value, str):
        return _credential_url(value)
    return False


def credential_bearing(value):
    if _credential_structure(value):
        return True
    try:
        wire = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return True
    return scrub_output(wire) != wire


def identity(value):
    wire = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return "data-" + hashlib.sha256(wire.encode()).hexdigest()[:12]


def _categorical_distinct(value, record_keys):
    """Low-cardinality categorical string/bool values worth naming in the schema."""
    n = len(value)
    if n <= 2:
        return {}
    enumerations = {}
    for key in record_keys:
        entries = [v.get(key) for v in value]
        if not all(isinstance(v, (str, bool, type(None))) for v in entries):
            continue
        if not any(v is not None for v in entries):
            continue
        distinct = list(dict.fromkeys(entries))
        if len(distinct) > 20 or len(distinct) == n or (n > 4 and len(distinct) >= 0.7 * n):
            continue
        if any(isinstance(v, str) and len(v) > 48 for v in distinct):
            continue
        if sum(len(str(v)) for v in distinct) > 320:
            continue
        enumerations[key] = distinct
    return enumerations


def contract(value, depth=0):
    """Describe the shape, small values and sample rows without repeating a dataset."""
    if depth > 6:
        return {"type": type(value).__name__}
    if isinstance(value, dict):
        return {k: contract(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) <= 8:
            return [contract(v, depth + 1) for v in value]
        result = {"array_length": len(value), "sample": [contract(v, depth + 1) for v in value[:2]]}
        if all(isinstance(v, dict) for v in value):
            result["record_keys"] = list(dict.fromkeys(k for v in value for k in v))
            # Column descriptors and other small enumerations need their names
            # as well as their schema. Numeric measures and free-text remain sampled.
            enumerations = _categorical_distinct(value, result["record_keys"])
            if enumerations:
                result["distinct_values"] = enumerations
        return result
    if isinstance(value, str) and len(value) > 800:
        return {"string_length": len(value), "sample": value[:160]}
    return value


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _same(a, b, parts):
    # Totals may be rounded to two decimals after summing their parts.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=0.005 * parts + 1e-9)


def total_rows(rows):
    """Markers of rows that hold the sum of the other rows in their group, such as a
    subtotal row beside its parts: [{field, value, by, measures}]."""
    if len(rows) < 3 or not all(isinstance(r, dict) for r in rows):
        return []
    keys = list(dict.fromkeys(k for r in rows for k in r))
    measures = [k for k in keys if any(_number(r.get(k)) for r in rows)
                and all(_number(r.get(k)) or r.get(k) is None for r in rows)]
    labels = [k for k in keys if k not in measures and all(isinstance(r.get(k), (str, type(None))) for r in rows)]
    found = []
    for field in labels:
        counts = Counter(r.get(field) for r in rows)
        candidates = [v for v, n in counts.items() if isinstance(v, str) and v and n <= len(rows) // 2]
        if len(counts) > 64:
            # A lone total row among many named rows holds the largest value of a measure.
            tops = {max(rows, key=lambda r, m=m: r.get(m) if _number(r.get(m)) else -math.inf).get(field) for m in measures}
            candidates = [v for v in candidates if v in tops]
        for value in candidates:
            marked = [r for r in rows if r.get(field) == value]
            # A label the total rows leave empty spans the whole group.
            by = [k for k in labels if k != field and all(r.get(k) not in (None, "") for r in marked)]
            groups = {}
            for r in rows:
                if r.get(field) != value:
                    groups.setdefault(tuple(r.get(k) for k in by), []).append(r)
            additive, equalities = set(measures), 0
            for r in marked:
                group = groups.get(tuple(r.get(k) for k in by), [])
                if len(group) < (2 if len(marked) > 1 else 3):
                    additive = set()
                    break
                sums = {m: sum(g.get(m) or 0 for g in group) for m in additive}
                additive = {m for m in additive if _number(r.get(m)) and _same(r[m], sums[m], len(group))}
                # One nonzero part equals its "sum" trivially; that is no evidence of a total.
                equalities += sum(1 for m in additive if sum(1 for g in group if g.get(m)) >= 2)
                if not additive:
                    break
            carried = [m for m in measures if all(_number(r.get(m)) for r in marked)]
            # A real total sums most of what it carries; one matching field, such as a line number, is chance.
            if additive and equalities >= 3 and 2 * len(additive) >= len(carried):
                found.append({"field": field, "value": value, "by": by,
                              "measures": [m for m in measures if m in additive]})
    return found


def _record_arrays(value, path, depth=0):
    if depth > 6:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _record_arrays(item, path + "[" + json.dumps(key, ensure_ascii=False) + "]", depth + 1)
    elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        yield path, value


def double_counts(data):
    """Sums that include total rows beside their parts, for the page to reject when shown."""
    found, legitimate = {}, set()
    for key, value in data.items():
        for path, rows in _record_arrays(value, "window.ARTIFACT_DATA[" + json.dumps(key) + "]"):
            for marker in total_rows(rows):
                scopes = [("", rows)] + [(f'{label} = {json.dumps(v, ensure_ascii=False)}', [r for r in rows if r.get(label) == v])
                                         for label in marker["by"] for v in dict.fromkeys(r.get(label) for r in rows)]
                for measure in marker["measures"]:
                    legitimate.update(round(r[measure], 2) for r in rows if _number(r.get(measure)))
                    for scope, subset in scopes:
                        every = sum(r.get(measure) or 0 for r in subset)
                        parts = sum(r.get(measure) or 0 for r in subset if r.get(marker["field"]) != marker["value"])
                        legitimate.add(round(parts, 2))
                        # Small sums match unrelated counts too often to reject.
                        if abs(every) >= 10 and not _same(every, parts, len(subset)):
                            found.setdefault(round(every, 2), {
                                "value": every, "parts": parts, "measure": measure, "path": path, "scope": scope,
                                "field": marker["field"], "marker": marker["value"]})
    return [item for value, item in found.items() if value not in legitimate][:MAX_DOUBLE_COUNTS]


def _preview_sample(value, max_str=100, depth=0):
    """Trim long string fields inside descriptive example elements without mutating source data."""
    if depth > 4:
        return value
    if isinstance(value, str) and len(value) > max_str:
        return value[: max_str - 3] + "..."
    if isinstance(value, dict):
        return {k: _preview_sample(v, max_str=max_str, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_preview_sample(v, max_str=max_str, depth=depth + 1) for v in value[:4]]
    return value


def _pick_representative_records(rows, record_keys):
    """Pick 1 crisp representative row (2 only when tiny or needed to show missing keys)."""
    best = max(rows[:8], key=lambda r: (sum(1 for v in r.values() if v is not None), len(r)))
    preview1 = _preview_sample(best)
    if len(rows) == 1:
        return [preview1]
    missing = [k for k in record_keys if k not in best]
    second = None
    if missing:
        for r in rows[:16]:
            if r is not best and any(k in r for k in missing):
                second = r
                break
    if second is None:
        second = next((r for r in rows[:4] if r is not best), None)
    if second is not None:
        pair = [preview1, _preview_sample(second)]
        if missing or len(json.dumps(pair, ensure_ascii=False, separators=(",", ":"))) <= 260:
            return pair
    return [preview1]


def runtime_contract(value, path, depth=0, *, compact=False, _seen_schemas=None, _seen_enums=None):
    """Describe actual access expressions without making arrays look like wrapper objects."""
    if _seen_schemas is None:
        _seen_schemas = {}
    if _seen_enums is None:
        _seen_enums = {}
    if depth > 6:
        return [f"{path}: {type(value).__name__}; nested value retained in full."]
    if isinstance(value, dict):
        if compact:
            # Small summaries remain actual objects, without repeated paths.
            # Structured arrays retain their explicit runtime type and full-data binding,
            # while tiny scalar arrays (e.g. [min_date, max_date]) stay inline.
            def has_structured_array(item):
                if isinstance(item, list):
                    return len(item) > 4 or any(isinstance(x, (dict, list)) for x in item)
                if isinstance(item, dict):
                    return any(has_structured_array(v) for v in item.values())
                return False

            if not has_structured_array(value):
                rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                if len(rendered) <= 1200:
                    return [f"{path} is an OBJECT with these exact observed values: {rendered}"]
                vals = list(value.values())
                keys = list(value)
                # Uniform keyed lookup dicts (e.g. weekly_kpis by date or items by ID) >1200 chars:
                # describe keys + 1 sample entry + inner fields instead of dumping every row verbatim.
                if len(value) >= 6 and all(isinstance(v, dict) for v in vals):
                    inner_keys = list(dict.fromkeys(k for v in vals for k in v))
                    map_sig = ("map", tuple(inner_keys))
                    key_preview = json.dumps(keys if len(keys) <= 16 else keys[:12], ensure_ascii=False, separators=(",", ":"))
                    key_label = "keys" if len(keys) <= 16 else "first keys"
                    if map_sig in _seen_schemas:
                        first_path, _ = _seen_schemas[map_sig]
                        return [
                            f"{path} is an object map with {len(value)} keys ({key_label}: {key_preview}; "
                            f"same entry fields as {first_path}); iterate Object.entries/Object.values directly."
                        ]
                    _seen_schemas[map_sig] = (path, {})
                    sample_items = {keys[0]: _preview_sample(value[keys[0]])}
                    sample_json = json.dumps(sample_items, ensure_ascii=False, separators=(",", ":"))
                    lines = [
                        f"{path} is an object map with {len(value)} keys ({key_label}: {key_preview}); "
                        f"iterate Object.entries/Object.values directly. "
                        f"Sample: {sample_json[:600]}"
                        + (" [truncated]" if len(sample_json) > 600 else "")
                    ]
                    if len(sample_json) > 600 or set(value[keys[0]].keys()) != set(inner_keys):
                        lines.append("Entry fields: " + json.dumps(inner_keys, ensure_ascii=False, separators=(",", ":")) + ".")
                    return lines
                if len(rendered) <= 3200:
                    return [f"{path} is an OBJECT with these exact observed values: {rendered}"]
                if len(value) > 24 and all(not isinstance(v, (dict, list)) for v in vals):
                    sample_items = {k: _preview_sample(value[k]) for k in keys[:8]}
                    sample_json = json.dumps(sample_items, ensure_ascii=False, separators=(",", ":"))
                    return [
                        f"{path} is an object map with {len(value)} scalar entries; "
                        f"Sample: {sample_json[:600]}"
                        + (" [truncated]" if len(sample_json) > 600 else ""),
                    ]
        lines = [f"{path} is an object with keys {json.dumps(list(value), ensure_ascii=False, separators=(',', ':'))}."]
        for key, item in value.items():
            lines.extend(runtime_contract(
                item, path + "[" + json.dumps(key, ensure_ascii=False) + "]", depth + 1,
                compact=compact, _seen_schemas=_seen_schemas, _seen_enums=_seen_enums,
            ))
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{path} is an ARRAY with 0 elements; iterate this array directly."]
        is_records = all(isinstance(v, dict) for v in value)
        if is_records:
            record_keys = list(dict.fromkeys(k for v in value for k in v))
            enums = _categorical_distinct(value, record_keys)
            schema_sig = tuple(record_keys)
            if compact and schema_sig in _seen_schemas:
                first_path, first_enums = _seen_schemas[schema_sig]
                lines = [f"{path} is an ARRAY with {len(value)} elements (same fields as {first_path}); iterate this array directly."]
                diff_enums = {
                    k: v for k, v in enums.items()
                    if first_enums.get(k) != v and _seen_enums.get((k, tuple(v))) is None
                }
                if diff_enums:
                    for k, v in diff_enums.items():
                        _seen_enums[(k, tuple(v))] = path
                    lines.append("Distinct values (differing): "
                                 + json.dumps(diff_enums, ensure_ascii=False, separators=(",", ":")))
            else:
                if compact:
                    _seen_schemas[schema_sig] = (path, enums)
                example = _pick_representative_records(value, record_keys) if compact else (
                    value[:2] if len(json.dumps(value[:2], ensure_ascii=False, separators=(",", ":"))) <= 700 else value[:1]
                )
                rendered = json.dumps(example, ensure_ascii=False, separators=(",", ":"))
                limit = 600 if compact else 1200
                truncated = len(rendered) > limit
                lines = [f"{path} is an ARRAY with {len(value)} elements; iterate this array directly. "
                         f"Sample: {rendered[:limit]}" +
                         (" [truncated]" if truncated else "")]
                shown_keys = set().union(*(r.keys() for r in example if isinstance(r, dict)))
                if not compact or truncated or shown_keys != set(record_keys):
                    lines.append("Fields: "
                                 + json.dumps(record_keys, ensure_ascii=False, separators=(",", ":")) + ".")
                if enums:
                    if compact:
                        fresh_enums = {k: v for k, v in enums.items() if (k, tuple(v)) not in _seen_enums}
                        for k, v in fresh_enums.items():
                            _seen_enums[(k, tuple(v))] = path
                        if fresh_enums:
                            lines.append("Distinct values: "
                                         + json.dumps(fresh_enums, ensure_ascii=False, separators=(",", ":")))
                    else:
                        lines.append("Distinct values: "
                                     + json.dumps(enums, ensure_ascii=False, separators=(",", ":")))
            for marker in total_rows(value):
                group = " with the same " + ", ".join(marker["by"]) if marker["by"] else ""
                lines.append(f"TOTAL ROWS: elements where {json.dumps(marker['field'], ensure_ascii=False)} = "
                             f"{json.dumps(marker['value'], ensure_ascii=False)} hold the sum of the other elements{group} "
                             f"for {', '.join(marker['measures'])}. Count each row once: sum the other elements, or use only these.")
            return lines
        example = value if len(value) <= 8 else value[:2]
        rendered = json.dumps(_preview_sample(example) if compact else example, ensure_ascii=False, separators=(",", ":"))
        limit = 400 if compact else 800
        return [f"{path} is an ARRAY with {len(value)} elements; iterate this array directly. "
                f"Sample: {rendered[:limit]}" +
                (" [truncated]" if len(rendered) > limit else "")]
    rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return [f"{path} = {rendered[:400 if compact else 600]}" + (" [truncated]" if len(rendered) > (400 if compact else 600) else "")]


def has_hidden_rows(value):
    """Whether the data holds a list longer than the two samples its contract shows."""
    if isinstance(value, dict):
        return any(has_hidden_rows(v) for v in value.values())
    if isinstance(value, list):
        return len(value) > 2 or any(has_hidden_rows(v) for v in value)
    return False


def strip_binding(html):
    # A browser ends a script at </script followed by whitespace, "/" or ">", up to the next ">".
    html = re.sub(r'<script\b(?=[^>]*\bdata-cowork-observed\b)[^>]*>.*?</script\b[^>]*>', "", html,
                  flags=re.S | re.I)
    return re.sub(r'<meta\b(?=[^>]*\bdata-cowork-observed\b)[^>]*>', "", html, flags=re.I)


# Data as files (ENG-5509): the page includes `data/<name>.js`, generated from
# `data/<name>.json` (`anton.core.artifacts.data_files`), instead of carrying
# the data inline. The tag keeps the marker, so `strip_binding` and the
# editor's masking treat it exactly as the inline block.
DATA_FILE_NAME = "observed"
# Tag and attribute names in any case, as HTML reads them; the path itself
# only as `data_files` writes it (lowercase), so a loader the page names is a
# file `data_files.data_paths` can name too.
_FILE_BINDING = re.compile(
    r'(?i:<script)\b(?=[^>]*\b(?i:data-cowork-observed)\b)'
    r'(?=[^>]*\b(?i:src)=["\']data/([a-z0-9-]{1,40})\.js["\'])[^>]*>'
)


def bound_data_name(html):
    """The `<name>` of the `data/<name>.js` a page bound as files includes, or None."""
    match = _FILE_BINDING.search(html or "")
    return match.group(1) if match else None


def bound_data_file(html):
    """The `data/<name>.json` a page bound as files reads its data from, or None."""
    match = _FILE_BINDING.search(html or "")
    return f"data/{match.group(1)}.json" if match else None


def read_bound_file(folder, html, *, policy=None):
    """The data in the `data/<name>.json` the page binds, or None when it binds
    none (or the file cannot be read as JSON). Read through the bundle rules:
    inside the artifact folder, never through a link."""
    from anton.core.artifacts.bundle import BundleError, read_bundle_file

    rel = bound_data_file(html)
    if rel is None:
        return None
    try:
        raw = read_bundle_file(folder, rel, policy=policy)
        return json.loads(raw, parse_constant=_invalid_constant)
    except (BundleError, OSError, ValueError, RecursionError):
        return None


def data_file_texts(data, name=DATA_FILE_NAME):
    """{folder-relative path: text} of the data files `bind(..., as_files=True)` refers to."""
    from anton.core.artifacts.data_files import data_json, data_loader_js, data_paths

    json_rel, js_rel = data_paths(name)
    return {json_rel: data_json(data), js_rel: data_loader_js(data)}


def _authenticated(value, trusted_identity):
    if not isinstance(value, dict):
        return {}
    return {
        key: item for key, item in value.items()
        if identity(item) in (key, trusted_identity) and not credential_bearing(item)
    }


def previous_data(html, trusted=None, *, file_data=None):
    """Keep entries authenticated by their key or by the canonical observed-data.json.

    A data-only refresh preserves the key that page code already reads.
    `file_data` is what `read_bound_file` read for a page bound as files; the
    same entries are kept from it as from an inline block.
    """
    trusted_identity = identity(trusted) if trusted is not None else None
    match = re.search(r'<script\b(?=[^>]*\bid=["\']cowork-observed-json["\'])[^>]*>(.*?)</script\b[^>]*>',
                      html, re.S | re.I)
    if match:
        try:
            return _authenticated(json.loads(match.group(1), parse_constant=_invalid_constant), trusted_identity)
        except (ValueError, RecursionError):
            pass
    elif file_data is not None and bound_data_file(html):
        return _authenticated(file_data, trusted_identity)
    return {}


def collect(handoff, existing="", trusted=None, *, file_data=None):
    """Bind a fresh handoff; an edit without one keeps only the page's previous data."""
    data = ({identity(handoff): handoff} if handoff is not None
            else previous_data(existing, trusted, file_data=file_data))
    schemas = []
    for key, value in data.items():
        schemas.extend(runtime_contract(value, "window.ARTIFACT_DATA[" + json.dumps(key) + "]", compact=True))
    return data, "Embedded JSON contracts (actual runtime access paths):\n" + "\n".join(schemas)


def _json_script(script_id, name, value):
    # Escaping '<' also protects against </script>, HTML comments and tags in
    # untrusted data. JSON remains lossless when read through textContent.
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (f'<script id="{script_id}" type="application/json" {MARKER}>{payload}</script>'
            + (f'<script {MARKER}>window.{name}=JSON.parse(document.getElementById("{script_id}").textContent);</script>'
               if name else ""))


def bind(html, data, places=None, *, checks=False, as_files=False, name=DATA_FILE_NAME):
    """Insert the observed data before the page's scripts, with the places it names
    (places.index) and, with `checks`, the figure facts the component runtime reconciles
    shown figures with.

    With `as_files` (multi-file artifacts, ENG-5509) the page gets a
    `<script src="data/<name>.js">` (`name` defaults to "observed") in place of
    the inline data; the caller writes the files `data_file_texts(data, name)`
    names, next to the page."""
    if not data:
        return html
    if as_files:
        from anton.core.artifacts.data_files import data_paths

        loader = f'<script src="{data_paths(name)[1]}" {MARKER}></script>'
    else:
        loader = _json_script(DATA_ID, "ARTIFACT_DATA", data)
    scripts = (f'<meta charset="utf-8" {MARKER}>'
               + (_json_script(CHECKS_ID, None, {"doubleCounts": double_counts(data)}) if checks else "")
               + loader
               + (_json_script(PLACES_ID, "ARTIFACT_PLACES", places) if places else ""))
    html = strip_binding(html)
    line_starts = [0] + [match.end() for match in re.finditer("\n", html)]
    # HTMLParser ignores comments and understands quoted '>' in attributes;
    # a regex can otherwise insert the data inside a comment or an attribute.
    class Locations(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.ends = {}

        def handle_starttag(self, tag, attrs):
            if tag in {"html", "head"} and tag not in self.ends:
                line, column = self.getpos()
                self.ends[tag] = line_starts[line - 1] + column + len(self.get_starttag_text())

    locations = Locations()
    locations.feed(html)
    if end := locations.ends.get("head"):
        return html[:end] + scripts + html[end:]
    if end := locations.ends.get("html"):
        return html[:end] + "<head>" + scripts + "</head>" + html[end:]
    raise ValueError("A complete HTML document is required for data binding.")
