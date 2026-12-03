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


def _record_list_summary(value):
    """Schema keys and low-cardinality enumerations for a non-empty list of dicts."""
    record_keys = list(dict.fromkeys(k for v in value for k in v))
    # Column descriptors and other small categorical enumerations need
    # their names as well as their schema; continuous floats and
    # high-cardinality numeric measurements do not belong here.
    enumerations = {}
    for key in record_keys:
        entries = [v.get(key) for v in value]
        if not all(isinstance(v, (str, int, bool, type(None))) for v in entries):
            continue
        has_int = any(isinstance(v, int) and not isinstance(v, bool) for v in entries)
        distinct = list(dict.fromkeys(entries))
        if has_int:
            non_null_count = sum(1 for v in distinct if v is not None)
            if non_null_count <= 12 and sum(len(str(v)) for v in distinct) < 200:
                enumerations[key] = distinct
        elif len(distinct) <= 64 and sum(len(str(v)) for v in distinct) < 800:
            enumerations[key] = distinct
    return record_keys, enumerations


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
            record_keys, enumerations = _record_list_summary(value)
            result["record_keys"] = record_keys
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


def _scalar_family(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    return type(v).__name__


def _key_sets_homogeneous(key_sets):
    """Order-independent schema similarity for keyed collections using Jaccard overlap.

    Requires every entry to share a strict majority of its own keys with the modal
    anchor (preventing disjoint sibling dicts like `metadata`/`totals` or distinct
    tables sharing only `date` from being swallowed) AND >=80% to meet Jaccard >= 0.5.
    """
    if len(key_sets) < 2:
        return True
    counts = Counter(key_sets)
    sizes = sorted(len(ks) for ks in key_sets)
    median_len = sizes[len(sizes) // 2]
    if median_len == 0:
        return False
    # Tie-break deterministically by closeness to median size, then lexicographic order.
    anchor = min(counts, key=lambda ks: (-counts[ks], abs(len(ks) - median_len), sorted(ks)))
    union_len = len(set().union(*key_sets))
    if union_len > 2 * median_len:
        return False
    if not all(len(ks & anchor) * 2 > len(ks) for ks in key_sets):
        return False
    similar = sum(1 for ks in key_sets if len(ks & anchor) * 2 >= len(ks | anchor))
    return similar * 5 >= len(key_sets) * 4


def _dict_container_consistent(dicts):
    """Ensure shared keys don't mix container (list/dict) and scalar types across entries."""
    seen_kind = {}
    for d in dicts:
        for k, v in d.items():
            if v is None:
                continue
            kind = "list" if isinstance(v, list) else "dict" if isinstance(v, dict) else "scalar"
            prev = seen_kind.get(k)
            if prev is None:
                seen_kind[k] = kind
            elif prev != kind:
                return False
    return True


def _inner_map_signature(value):
    """Classify a dict as a uniform keyed map (without key-count gate) and return (kind, sig)."""
    if not isinstance(value, dict) or not value:
        return None
    non_null = [v for v in value.values() if v is not None]
    if not non_null:
        return ("scalar", None)
    if all(not isinstance(v, (dict, list)) for v in non_null):
        fams = {_scalar_family(v) for v in non_null}
        if len(fams) == 1:
            return ("scalar", next(iter(fams)))
        return None
    if all(isinstance(v, dict) for v in non_null):
        non_empty = [v for v in non_null if v]
        if not non_empty:
            return ("dict", frozenset())
        key_sets = [frozenset(v) for v in non_empty]
        if _key_sets_homogeneous(key_sets) and _dict_container_consistent(non_empty):
            return ("dict", frozenset().union(*key_sets))
        return None
    if all(isinstance(v, list) for v in non_null):
        non_empty = [v for v in non_null if v]
        if not non_empty:
            return ("list_scalar", None)
        if all(not isinstance(item, (dict, list)) for lst in non_empty for item in lst):
            fams = {_scalar_family(item) for lst in non_empty for item in lst if item is not None}
            if len(fams) <= 1:
                return ("list_scalar", next(iter(fams)) if fams else None)
            return None
        if all(isinstance(item, dict) for lst in non_empty for item in lst):
            list_schemas = [frozenset(k for r in lst for k in r) for lst in non_empty]
            if all(list_schemas) and _key_sets_homogeneous(list_schemas):
                return ("list_dict", frozenset().union(*list_schemas))
    return None


def _classify_homogeneous_keyed_map(value):
    """Classify a large dict (>12 keys) as a homogeneous keyed map, or None if heterogeneous."""
    if not isinstance(value, dict) or len(value) <= 12:
        return None
    non_null = [v for v in value.values() if v is not None]
    if not non_null:
        return "scalar"
    if all(not isinstance(v, (dict, list)) for v in non_null):
        if len({_scalar_family(v) for v in non_null}) == 1:
            return "scalar"
        return None
    if all(isinstance(v, dict) for v in non_null):
        non_empty = [v for v in non_null if v]
        if not non_empty:
            return "dict"
        # Check nested homogeneous maps across ALL non-empty entries (order-independent).
        # Every non-empty outer entry must share the same inner map kind AND homogeneous leaf schema,
        # and at least 80% of non-empty outer entries must themselves have >12 keys.
        large_inner = sum(1 for v in non_empty if len(v) > 12)
        if large_inner * 5 >= len(non_empty) * 4:
            sigs = [_inner_map_signature(v) for v in non_empty]
            if all(s is not None for s in sigs):
                inner_kinds = {s[0] for s in sigs}
                if len(inner_kinds) == 1:
                    ik = next(iter(inner_kinds))
                    if ik in ("scalar", "list_scalar"):
                        fams = {s[1] for s in sigs if s[1] is not None}
                        if len(fams) <= 1 and _key_sets_homogeneous([frozenset(v) for v in non_empty]):
                            return "nested_map"
                    elif ik in ("dict", "list_dict"):
                        leaf_sets = [s[1] for s in sigs if s[1]]
                        if not leaf_sets or _key_sets_homogeneous(leaf_sets):
                            return "nested_map"
        if _key_sets_homogeneous([frozenset(v) for v in non_empty]) and _dict_container_consistent(non_empty):
            return "dict"
        return None
    if all(isinstance(v, list) for v in non_null):
        non_empty = [v for v in non_null if v]
        if not non_empty:
            return "list_scalar" if len(value) > 24 else None
        if all(not isinstance(item, (dict, list)) for lst in non_empty for item in lst):
            if len(value) <= 24:
                return None
            fams = {_scalar_family(item) for lst in non_empty for item in lst if item is not None}
            if len(fams) <= 1:
                return "list_scalar"
            return None
        if all(isinstance(item, dict) for lst in non_empty for item in lst):
            list_schemas = [frozenset(k for r in lst for k in r) for lst in non_empty]
            if all(list_schemas) and _key_sets_homogeneous(list_schemas):
                return "list_dict"
    return None


def _format_string_list_preview(items, *, max_count=16, max_chars=800):
    """Format a bounded JSON string list preview with accurate omitted count."""
    full_json = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    if len(full_json) <= max_chars:
        return full_json, 0
    shown = []
    used = 2  # []
    for item in items[:max_count]:
        encoded = json.dumps(item, ensure_ascii=False)
        extra = len(encoded) + (1 if shown else 0)
        if shown and len(shown) >= 2 and used + extra > max_chars:
            break
        shown.append(item)
        used += extra
    omitted = len(items) - len(shown)
    return json.dumps(shown, ensure_ascii=False, separators=(",", ":")), omitted


def _format_total_row_warning(marker):
    group = " with the same " + ", ".join(marker["by"]) if marker["by"] else ""
    return (
        f"TOTAL ROWS: elements where {json.dumps(marker['field'], ensure_ascii=False)} = "
        f"{json.dumps(marker['value'], ensure_ascii=False)} hold the sum of the other elements{group} "
        f"for {', '.join(marker['measures'])}. Count each row once: sum the other elements, or use only these."
    )


def _select_map_sample_keys(value, keys, map_kind):
    """Pick up to 2 representative non-empty sample keys without letting leading empties hide schema."""
    non_empty_keys = [k for k in keys if value[k] is not None and value[k] != {} and value[k] != []]
    if not non_empty_keys:
        return keys[:2]
    if map_kind == "dict":
        # Prefer entries whose nested list/dict fields are also populated so sub-array schemas aren't hidden.
        rich_keys = [
            k for k in non_empty_keys
            if isinstance(value[k], dict)
            and any(isinstance(fv, (list, dict)) for fv in value[k].values())
            and all((fv != [] and fv != {}) for fv in value[k].values() if isinstance(fv, (list, dict)))
        ]
        if len(rich_keys) >= 2:
            return rich_keys[:2]
        if rich_keys:
            rest = [k for k in non_empty_keys if k not in rich_keys]
            return (rich_keys + rest)[:2]
    return non_empty_keys[:2]


def runtime_contract(value, path, depth=0, *, compact=False):
    """Describe actual access expressions without making arrays look like wrapper objects."""
    if depth > 6:
        return [f"{path}: {type(value).__name__}; nested value retained in full."]
    if isinstance(value, dict):
        if compact:
            # Small summaries remain actual objects, without repeated paths.
            # Arrays retain their explicit runtime type and full-data binding.
            def has_array(item):
                return isinstance(item, list) or isinstance(item, dict) and any(has_array(v) for v in item.values())
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if len(rendered) <= 6000 and not has_array(value):
                return [f"{path} is an OBJECT with these exact observed values: {rendered}"]
        map_kind = _classify_homogeneous_keyed_map(value)
        if map_kind is not None:
            keys = list(value)
            shown_json, omitted = _format_string_list_preview(keys, max_count=16, max_chars=800)
            if omitted > 0:
                keys_desc = f"{len(keys)} keys starting with {shown_json} ({omitted} more omitted)"
            else:
                keys_desc = f"keys {shown_json}"
            null_note = " Some entries are null." if any(v is None for v in value.values()) else ""
            lines = [f"{path} is an OBJECT map with {keys_desc}.{null_note} All entries are retained in full at runtime; sample entries:"]
            if map_kind == "dict":
                mapped_dicts = [v for v in value.values() if isinstance(v, dict) and v]
                all_fields = list(dict.fromkeys(k for v in mapped_dicts for k in v))
                if all_fields:
                    fields_json, f_omitted = _format_string_list_preview(all_fields, max_count=48, max_chars=800)
                    suffix = f" (+{f_omitted} more)" if f_omitted > 0 else ""
                    lines.append(f"Each mapped object has source fields {fields_json}{suffix}.")
                    _, enumerations = _record_list_summary(mapped_dicts)
                    if enumerations:
                        lines.append("Observed low-cardinality field values: " + json.dumps(enumerations, ensure_ascii=False, separators=(",", ":")))
            elif map_kind == "list_dict":
                mapped_rows = [
                    r for lst in value.values() if isinstance(lst, list)
                    for r in lst if isinstance(r, dict)
                ]
                all_fields = list(dict.fromkeys(k for r in mapped_rows for k in r))
                if all_fields:
                    fields_json, f_omitted = _format_string_list_preview(all_fields, max_count=48, max_chars=800)
                    suffix = f" (+{f_omitted} more)" if f_omitted > 0 else ""
                    lines.append(f"Each mapped array element has source fields {fields_json}{suffix}.")
                    _, enumerations = _record_list_summary(mapped_rows)
                    if enumerations:
                        lines.append("Observed low-cardinality field values: " + json.dumps(enumerations, ensure_ascii=False, separators=(",", ":")))
            sample_keys = _select_map_sample_keys(value, keys, map_kind)
            emitted_total_warnings = set()
            for key in sample_keys:
                sub_lines = runtime_contract(value[key], path + "[" + json.dumps(key, ensure_ascii=False) + "]", depth + 1, compact=compact)
                for sl in sub_lines:
                    if sl.startswith("TOTAL ROWS: "):
                        emitted_total_warnings.add(sl)
                lines.extend(sub_lines)
            # Keep TOTAL ROWS guidance in sync with double_counts() across all non-sampled nested record arrays.
            if map_kind in ("dict", "list_dict", "nested_map"):
                sampled_set = set(sample_keys)
                for key, item in value.items():
                    if key in sampled_set:
                        continue
                    for _, rows in _record_arrays(item, path + "[" + json.dumps(key, ensure_ascii=False) + "]", depth=depth + 1):
                        for marker in total_rows(rows):
                            warn = _format_total_row_warning(marker)
                            if warn not in emitted_total_warnings:
                                emitted_total_warnings.add(warn)
                                lines.append(warn)
            return lines
        lines = [f"{path} is an object with keys {json.dumps(list(value), ensure_ascii=False, separators=(',', ':'))}."]
        for key, item in value.items():
            lines.extend(runtime_contract(item, path + "[" + json.dumps(key, ensure_ascii=False) + "]", depth + 1, compact=compact))
        return lines
    if isinstance(value, list):
        rendered_full = json.dumps(value, ensure_ascii=False, separators=(",", ":")) if len(value) <= 8 else None
        full_shown = rendered_full is not None and len(rendered_full) <= 1600
        rendered = rendered_full if full_shown else json.dumps(value[:2], ensure_ascii=False, separators=(",", ":"))
        truncated = len(rendered) > 2400
        lines = [f"{path} is an ARRAY with {len(value)} elements; iterate this array directly. "
                 f"Example elements (descriptive only): {rendered[:2400]}" +
                 (" [example excerpt truncated]" if truncated else "")]
        if value and all(isinstance(v, dict) for v in value) and (not full_shown or truncated):
            record_keys, enumerations = _record_list_summary(value)
            if record_keys:
                lines.append("Each object element has source fields " + json.dumps(record_keys, ensure_ascii=False, separators=(",", ":")) + ".")
                if enumerations:
                    lines.append("Observed low-cardinality field values: " + json.dumps(enumerations, ensure_ascii=False, separators=(",", ":")))
        for marker in total_rows(value):
            lines.append(_format_total_row_warning(marker))
        return lines
    rendered = json.dumps(value, ensure_ascii=False)
    return [f"{path} = {rendered[:1000]}" + (" [value excerpt truncated]" if len(rendered) > 1000 else "")]


def strip_binding(html):
    # A browser ends a script at </script followed by whitespace, "/" or ">", up to the next ">".
    html = re.sub(r'<script\b(?=[^>]*\bdata-cowork-observed\b)[^>]*>.*?</script\b[^>]*>', "", html,
                  flags=re.S | re.I)
    return re.sub(r'<meta\b(?=[^>]*\bdata-cowork-observed\b)[^>]*>', "", html, flags=re.I)


def previous_data(html):
    match = re.search(r'<script\b(?=[^>]*\bid=["\']cowork-observed-json["\'])[^>]*>(.*?)</script\b[^>]*>',
                      html, re.S | re.I)
    if match:
        try:
            value = json.loads(match.group(1), parse_constant=_invalid_constant)
            if isinstance(value, dict):
                return {key: item for key, item in value.items() if key == identity(item) and not credential_bearing(item)}
        except (ValueError, RecursionError):
            pass
    return {}


def collect(handoff, existing=""):
    """Bind a fresh handoff; an edit without one keeps only the page's previous data."""
    data = {identity(handoff): handoff} if handoff is not None else previous_data(existing)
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


def bind(html, data, places=None, *, checks=False):
    """Insert the observed data before the page's scripts, with the places it names
    (places.index) and, with `checks`, the figure facts the component runtime reconciles
    shown figures with."""
    if not data:
        return html
    scripts = (f'<meta charset="utf-8" {MARKER}>'
               + (_json_script(CHECKS_ID, None, {"doubleCounts": double_counts(data)}) if checks else "")
               + _json_script(DATA_ID, "ARTIFACT_DATA", data)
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
