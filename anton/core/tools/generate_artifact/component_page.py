"""Compile a small presentation program into an ordinary self-contained HTML artifact."""
import difflib
import re
from pathlib import Path

from anton.core.artifacts.preview_policy import DEFAULT

HERE = Path(__file__).parent
# The line in presentation.js that names where its libraries load from.
_LIBRARY_BASE_LINE = "const base = 'https://cdn.jsdelivr.net/npm/';"
BEGIN = "/* cowork-presentation-begin */"
END = "/* cowork-presentation-end */"
FALLBACK = "USE_HTML_WRITER"
SYSTEM = """Build the user's complete static artifact using the provided presentation runtime.
Return only JavaScript, without HTML, markdown or commentary. The host supplies all CSS, library
loading, sizing, phone reflow and the exact source JSON at window.ARTIFACT_DATA. Do not reproduce
source arrays or invent figures. The source contract below shows actual paths and runtime values.
Prefer CoworkPage for all dashboards, charts, Gantt/timeline views, network/flow diagrams (ECharts
graph/sankey with built-in click-a-node link highlighting), route/point maps, globes, and
filterable/expandable tables. Return USE_HTML_WRITER only if the request genuinely requires custom
interactive widgets this API cannot express (such as editable form calculators or non-globe 3D
scenes), or if it is not a dashboard at all: a landing page, product page, website or editorial
piece needs its own design, never this runtime's dashboard look. Never omit a requirement to fit.

Use `await CoworkPage(config)`. API:
config = {title, lang:'en' (the user's language code), subtitle?, overview?:{lead?,metrics?}, emptyText?, loadingText?, errorText?, controls?:[
  {id, label, type:'tabs' or 'select', value, options:[{value,label}]}],
  render: selection => ({lead?,metrics?,sections})}.
Without controls, omit render and put lead, metrics, sections directly on config.
overview stays visible while controls change the sections. Use it for measures that remain true in every control state, including headline totals across requested areas when tabs split the detail views.
lead = {text: exact scoped finding, value?:formatted value, detail?:context, tone?:'warning'|'danger'|'good'}.
metrics = [{label,value,unit?,detail?,tone?}]. Use up to four supporting metrics; put additional
requested measures in readable details. Numeric values format automatically via CoworkNumber(value,unit);
pass raw numbers with unit rather than pre-formatted strings where practical.
CoworkNumber(value,unit?,languageCode?) formats exact numeric values; currency units are ISO
codes only when supplied by the source; '%' expects a percentage value such as 23.5. Null is unknown.
sections are any of:
- {type:'chart',title,caption?,option: standard Apache ECharts option object}. The host initializes
  and resizes ECharts and automatically supplies dark-theme tooltip (axis for category xAxis, else
  item), responsive grid (containLabel:true), legend (when multiple named series exist), crisp
  axisLabel/axisLine/splitLine styling, and theme colors — omit boilerplate ECharts theme, grid,
  tooltip, legend, axisLine, splitLine, and color options unless overriding. Factor repeated series,
  chart, or column builders into short helpers instead of copying objects. Supply real series and
  axis names/units; never mix money, counts and percentages on one axis. Prefer horizontal bars for
  long labels. Tooltips must show exact values (use tooltip:{valueFormatter:...} or formatter only
  when custom units or extra fields are needed). Graph/sankey/scatter/line/bar/custom series work;
  graph and sankey automatically highlight a clicked node's connected links and neighbors (click
  again or blank space to reset), so never fall back to USE_HTML_WRITER for node-click network
  highlighting (for multi-tier flow networks prefer sankey or graph with layout:'none', ordered
  tiers that minimize edge crossings, visible edgeLabel:{show:true} when showing link quantities,
  short readable node labels, and a companion table for detailed figures).
- {type:'table',title,caption?,columns:[{key,label,unit?,format?:(value,row)=>string}],rows:[objects],
  filters?:[{key,label,allLabel?}],rowDetails?:true|{title?:(row)=>string,fields?:[{key,label,unit?,format?}]}}.
  Keys are literal keys (including dotted field names). Numeric cells format automatically via
  CoworkNumber(raw, col.unit), so omit redundant format callbacks and pass source arrays directly to
  rows when column keys already match. All columns remain visible on phones.
  Use filters for live dropdown filtering and rowDetails for clickable inline row detail panels.
  Put shared unit or currency caveats in column headers or captions rather than repeating boilerplate in every cell.
- {type:'map'|'globe',title,caption?,points:[{name,lat,lon,label?,color?} or {name,place,label?,color?}],
  routes?:[{from:[lon,lat] or place,to:[lon,lat] or place,label?,color?,width?}],center?:[lon,lat],library?:'d3'|'echarts'}.
  A place is a place name exactly as in the data ("Hong Kong", or a record's town and region joined
  as "Stratford, Ontario"); the runtime places names with one known match.
  Map defaults to real D3 world geography with zoom/pan. Globe is actual rotatable globe.gl with
  country polygons and routes; it has no external textures. ECharts is an alternative for maps.
  Pair map/globe with controls (tabs/select) to filter routes or scenarios dynamically, and with a
  table (filters/rowDetails) for per-route details.
  Use only observed coordinates or listed places; never type coordinates. Unresolved places are listed
  under the map by the runtime, not given fake positions.
  Point and route labels are short VISIBLE text.
- {type:'timeline',title,caption?,items:[{time,label,detail?}]} for actual event milestones.
- {type:'text',title,text} for concise narrative or an explicit source limitation.

The host reconciles shown figures with the data: a metric, lead value, table column, chart, map or
timeline that shows only 0 or nothing is returned for repair, and so is a sum that counts a source's
TOTAL ROWS beside their parts. When zero or empty is the true answer, attach zeroReason (a short
reason in the user's language, shown only when it applies) to the exact owner that is zero: on the
lead or metric object for a zero headline or metric; on each individual column object in `columns`
for any table column that is all 0 in any control state; and on the section object (or on individual
zero rows) for an empty table, timeline, or map, an all-zero chart, or a table row whose numeric
columns are all 0.

Use normal JavaScript to select, join, group, sort and transform the complete bound data into
these views. Keep the JavaScript concise and factored: extract small shared helpers for repeated
chart options, series, KPI cards, table columns, and formatters; omit dead code, verbose comments,
and redundant 1:1 row remapping; and use exact field names from the source contract instead of
redundant fallback wrappers, while preserving every requested metric, label, tooltip, and
interaction. A filter's render callback must update the requested views consistently. For edits,
preserve existing correct content and interactions. No DOM manipulation, CSS, HTML, imports,
script tags, fetch, storage, backend, eval, new Function or extra library setup.

The page must answer the user's actual question. Quantify all requested measures at their
requested scope and show exact values in labels, a table or details as well as tooltips.
Keep all visible text — including displayed status labels and short annotations when source
values are in another language — in the user's language. Do not invent currency or translate
source identifiers.
"""

_COWORK_SECTION_TYPES = frozenset({"chart", "table", "map", "globe", "timeline", "text"})
_COWORK_SECTION_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "chart": frozenset({"type", "title", "id", "caption", "option", "zeroReason"}),
    "table": frozenset({"type", "title", "id", "caption", "columns", "rows", "filters", "rowDetails", "zeroReason"}),
    "map": frozenset({"type", "title", "id", "caption", "points", "routes", "center", "library", "legend", "routeMotion", "zeroReason"}),
    "globe": frozenset({"type", "title", "id", "caption", "points", "routes", "center", "legend", "autoRotate", "rotationSpeed", "zeroReason"}),
    "timeline": frozenset({"type", "title", "id", "caption", "items", "zeroReason"}),
    "text": frozenset({"type", "title", "id", "caption", "text", "zeroReason"}),
}
_COWORK_SECTION_SIBLING_KEYS = frozenset({
    "title", "caption", "option", "columns", "rows", "points", "routes",
    "items", "text", "html", "content", "body", "markup", "data",
    "value", "metrics", "lead", "library", "center", "legend",
    "filters", "rowDetails",
})
_LANG_TAG_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_REGEX_PREV_KEYWORDS = frozenset({
    "return", "case", "throw", "in", "of", "typeof", "void", "delete",
    "new", "yield", "await", "else", "do",
})
_REGEX_PREV_PUNCS = frozenset({
    "(", "[", "{", ",", ";", ":", "=", "!", "?", "&", "|", "^", "+", "-", "*", "%", "<", ">", "~",
})


def _can_precede_regex(tokens: list[tuple[str, str]]) -> bool:
    if not tokens:
        return True
    kind, val = tokens[-1]
    if kind == "id" and val in _REGEX_PREV_KEYWORDS:
        if len(tokens) >= 2 and tokens[-2] == ("punc", "."):
            return False
        return True
    return kind in ("punc", "op") and val in _REGEX_PREV_PUNCS


def _scan_js_range(code: str, start: int, stop_on_rbrace: bool) -> tuple[list[tuple[str, str]], int]:
    """Single-pass O(N) JS lexer handling comments, strings, RegExp literals, and nested `${...}` templates."""
    tokens: list[tuple[str, str]] = []
    n = len(code)
    i = start
    brace_depth = 0
    while i < n:
        ch = code[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch == "/" and _can_precede_regex(tokens):
            j = i + 1
            in_class = False
            while j < n:
                c = code[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    j += 1
                    break
                elif c in ("\n", "\r"):
                    break
                j += 1
            while j < n and code[j].isalpha():
                j += 1
            tokens.append(("regex", code[i:j]))
            i = j
            continue
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            buf: list[str] = []
            while j < n:
                c = code[j]
                if c == "\\" and j + 1 < n:
                    buf.append(code[j + 1])
                    j += 2
                    continue
                if c in ("\n", "\r"):
                    break
                if c == quote:
                    j += 1
                    break
                buf.append(c)
                j += 1
            tokens.append(("str", "".join(buf)))
            i = j
            continue
        if ch == "`":
            j = i + 1
            tpl_buf: list[str] = []
            has_expr = False
            while j < n:
                c = code[j]
                if c == "\\" and j + 1 < n:
                    tpl_buf.append(code[j + 1])
                    j += 2
                    continue
                if c == "$" and j + 1 < n and code[j + 1] == "{":
                    has_expr = True
                    _, j = _scan_js_range(code, j + 2, stop_on_rbrace=True)
                    continue
                if c == "`":
                    j += 1
                    break
                tpl_buf.append(c)
                j += 1
            tokens.append(("tpl", "" if has_expr else "".join(tpl_buf)))
            i = j
            continue
        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in ("_", "$")):
                j += 1
            tokens.append(("id", code[i:j]))
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in (".", "_")):
                j += 1
            tokens.append(("num", code[i:j]))
            i = j
            continue
        if ch == "{":
            brace_depth += 1
            tokens.append(("punc", "{"))
            i += 1
            continue
        if ch == "}":
            if stop_on_rbrace and brace_depth == 0:
                return tokens, i + 1
            if brace_depth > 0:
                brace_depth -= 1
            tokens.append(("punc", "}"))
            i += 1
            continue
        if ch in "[]():,.;":
            tokens.append(("punc", ch))
            i += 1
            continue
        if i + 1 < n and code[i : i + 2] in ("++", "--"):
            tokens.append(("op", code[i : i + 2]))
            i += 2
            continue
        if ch in "=!&|?+-*%<>^~/":
            tokens.append(("op", ch))
            i += 1
            continue
        i += 1
    return tokens, i


def _check_section_obj(
    tokens: list[tuple[str, str]],
    start_brace: int,
    invalid: list[str],
    unknown_keys: list[tuple[str, list[str]]] | None = None,
) -> int:
    """Inspect direct (depth-1) `type: '<literal>'` and top-level keys of one `{...}` CoworkPage section object."""
    n = len(tokens)
    depth = 1
    i = start_brace + 1
    bad_types: list[str] = []
    valid_type: str | None = None
    keys: list[str] = []
    has_cowork_key = False
    while i < n and depth > 0:
        kind, val = tokens[i]
        if kind == "punc":
            if val in ("{", "[", "("):
                depth += 1
            elif val in ("}", "]", ")"):
                depth -= 1
                if depth == 0:
                    if has_cowork_key:
                        invalid.extend(bad_types)
                        if unknown_keys is not None and valid_type is not None:
                            allowed = _COWORK_SECTION_ALLOWED_KEYS[valid_type]
                            bad = list(dict.fromkeys(k for k in keys if k not in allowed))
                            if bad:
                                unknown_keys.append((valid_type, bad))
                    return i + 1
        elif depth == 1 and kind in ("id", "str"):
            prev = tokens[i - 1] if i > start_brace else ("", "")
            if prev in (("punc", "{"), ("punc", ",")) and i + 1 < n:
                nxt = tokens[i + 1]
                # Handle ES6 method modifiers: `get foo()`, `set foo(v)`, `async foo()`
                if (
                    kind == "id"
                    and val in ("get", "set", "async")
                    and nxt[0] in ("id", "str")
                    and i + 2 < n
                    and tokens[i + 2] == ("punc", "(")
                ):
                    keys.append(nxt[1])
                    i += 2
                    continue
                is_prop = (
                    nxt == ("punc", ":")
                    or (kind == "id" and nxt in (("punc", ","), ("punc", "}")))
                    or nxt == ("punc", "(")
                )
                if is_prop:
                    keys.append(val)
                if val == "type" and nxt == ("punc", ":") and i + 2 < n and tokens[i + 2][0] == "str":
                    # A string is the section type only when it is the entire property value;
                    # in `type: 'a' === view ? 'chart' : 'table'` it is part of an expression.
                    after = tokens[i + 3] if i + 3 < n else ("punc", "}")
                    if after in (("punc", ","), ("punc", "}")):
                        sec_type = tokens[i + 2][1]
                        if sec_type not in _COWORK_SECTION_TYPES:
                            bad_types.append(sec_type)
                        else:
                            valid_type = sec_type
                    i += 3
                    continue
                if val in _COWORK_SECTION_SIBLING_KEYS and (
                    nxt == ("punc", ":") or (kind == "id" and nxt in (("punc", ","), ("punc", "}")))
                ):
                    has_cowork_key = True
        i += 1
    if has_cowork_key:
        invalid.extend(bad_types)
        if unknown_keys is not None and valid_type is not None:
            allowed = _COWORK_SECTION_ALLOWED_KEYS[valid_type]
            bad = list(dict.fromkeys(k for k in keys if k not in allowed))
            if bad:
                unknown_keys.append((valid_type, bad))
    return i


def _enclosing_brace(tokens: list[tuple[str, str]], i: int) -> int | None:
    """Index of the `{` whose body directly holds token `i`, or None."""
    depth = 0
    for k in range(i - 1, -1, -1):
        val = tokens[k][1] if tokens[k][0] == "punc" else ""
        if val in ("}", "]", ")"):
            depth += 1
        elif val in ("{", "[", "("):
            if depth == 0:
                return k if val == "{" else None
            depth -= 1
    return None


def _is_cowork_config_object(tokens: list[tuple[str, str]], brace: int) -> bool:
    """True for an object literal that is passed to `CoworkPage(`, returned, or
    returned from an arrow function, i.e. one the page itself consumes. Domain data
    such as `const data = {sections: [...]}` is left to the runtime check."""
    prev = tokens[brace - 1] if brace > 0 else ("", "")
    before = tokens[brace - 2] if brace > 1 else ("", "")
    if prev == ("punc", "("):
        return before == ("id", "CoworkPage") or before == ("op", ">")  # `=>` lexes as `=` `>`
    return prev == ("id", "return") or prev == ("op", "?")


def _sections_passed_by_name(tokens: list[tuple[str, str]]) -> bool:
    """True when a variable named `sections` is handed on as a property value
    (`{sections}`, `{title, sections}` or `sections: sections`)."""
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok != ("id", "sections") or i == 0:
            continue
        nxt = tokens[i + 1] if i + 1 < n else ("punc", "}")
        if nxt not in (("punc", ","), ("punc", "}")):
            continue
        if tokens[i - 1] in (("punc", "{"), ("punc", ","), ("punc", ":")):
            return True
    return False


def _inspect_cowork_sections(
    tokens: list[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Find unsupported literal `type` values and unknown top-level section keys on direct
    CoworkPage section objects in `sections: [...]`, `sections = [...]`, or `sections.push({...})`."""
    n = len(tokens)
    invalid: list[str] = []
    unknown_keys: list[tuple[str, list[str]]] = []
    passed_by_name = _sections_passed_by_name(tokens)
    i = 0
    while i < n:
        is_member = i > 0 and tokens[i - 1] == ("punc", ".")
        # Pattern A: `sections: [ {...}, ... ]` or `sections = [ {...}, ... ]` (not `obj.sections = [...]`)
        if (
            not is_member
            and tokens[i] in (("id", "sections"), ("str", "sections"))
            and i + 2 < n
            and tokens[i + 1] in (("punc", ":"), ("op", "="))
            and tokens[i + 2] == ("punc", "[")
            and (
                passed_by_name
                if tokens[i + 1] == ("op", "=")
                else (lambda b: b is not None and _is_cowork_config_object(tokens, b))(_enclosing_brace(tokens, i))
            )
        ):
            j = i + 3
            arr_depth = 1
            paren_depth = 0
            while j < n and arr_depth > 0:
                if tokens[j] == ("punc", "["):
                    arr_depth += 1
                elif tokens[j] == ("punc", "]"):
                    arr_depth -= 1
                elif tokens[j] == ("punc", "("):
                    paren_depth += 1
                elif tokens[j] == ("punc", ")") and paren_depth > 0:
                    paren_depth -= 1
                elif arr_depth == 1 and paren_depth == 0 and tokens[j] == ("punc", "{"):
                    j = _check_section_obj(tokens, j, invalid, unknown_keys)
                    continue
                j += 1
            i = j
            continue
        # Pattern B: `sections.push({ ... }, ...)` (not `obj.sections.push(...)`)
        if (
            not is_member
            and passed_by_name
            and tokens[i] == ("id", "sections")
            and i + 3 < n
            and tokens[i + 1] == ("punc", ".")
            and tokens[i + 2] == ("id", "push")
            and tokens[i + 3] == ("punc", "(")
        ):
            j = i + 4
            paren_depth = 1
            arr_depth = 0
            while j < n and paren_depth > 0:
                if tokens[j] == ("punc", "("):
                    paren_depth += 1
                elif tokens[j] == ("punc", ")"):
                    paren_depth -= 1
                elif tokens[j] == ("punc", "["):
                    arr_depth += 1
                elif tokens[j] == ("punc", "]") and arr_depth > 0:
                    arr_depth -= 1
                elif paren_depth == 1 and arr_depth == 0 and tokens[j] == ("punc", "{"):
                    j = _check_section_obj(tokens, j, invalid, unknown_keys)
                    continue
                j += 1
            i = j
            continue
        i += 1
    return list(dict.fromkeys(invalid)), unknown_keys


def _invalid_cowork_section_types(program: str) -> list[str]:
    """Find unsupported literal `type` values on direct CoworkPage section objects."""
    tokens, _ = _scan_js_range(program, 0, stop_on_rbrace=False)
    invalid, _ = _inspect_cowork_sections(tokens)
    return invalid


def _has_injected_style(tokens: list[tuple[str, str]]) -> bool:
    """True when a CoworkPage program dynamically injects a `<style>` element via DOM APIs."""
    n = len(tokens)
    for i, (kind, val) in enumerate(tokens):
        if kind != "id":
            continue
        if val == "createElement" and i + 2 < n and tokens[i + 1] == ("punc", "("):
            arg_kind, arg_val = tokens[i + 2]
            if arg_kind in ("str", "tpl") and arg_val.strip().lower() == "style":
                return True
        elif val == "createElementNS" and i + 2 < n and tokens[i + 1] == ("punc", "("):
            depth = 1
            j = i + 2
            seen_comma = False
            while j < n and depth > 0:
                tk, tv = tokens[j]
                if tk == "punc" and tv == "(":
                    depth += 1
                elif tk == "punc" and tv == ")":
                    depth -= 1
                elif depth == 1 and tk == "punc" and tv == ",":
                    seen_comma = True
                elif depth == 1 and seen_comma and tk in ("str", "tpl") and tv.strip().lower() == "style":
                    return True
                j += 1
        elif val == "insertAdjacentHTML" and i + 2 < n and tokens[i + 1] == ("punc", "("):
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                tk, tv = tokens[j]
                if tk == "punc" and tv == "(":
                    depth += 1
                elif tk == "punc" and tv == ")":
                    depth -= 1
                elif tk in ("str", "tpl") and "<style" in tv.lower():
                    return True
                j += 1
        elif val == "innerHTML" and i + 2 < n:
            if tokens[i + 1] == ("op", "=") and tokens[i + 2][0] in ("str", "tpl") and "<style" in tokens[i + 2][1].lower():
                return True
            if (
                i + 3 < n
                and tokens[i + 1] == ("op", "+")
                and tokens[i + 2] == ("op", "=")
                and tokens[i + 3][0] in ("str", "tpl")
                and "<style" in tokens[i + 3][1].lower()
            ):
                return True
    return False


def _misspelled_key(key: str, allowed: frozenset[str]) -> str | None:
    """The allowed key `key` most likely misspells, or None."""
    def ratio(candidate: str) -> float:
        return difflib.SequenceMatcher(None, key.lower(), candidate.lower()).ratio()

    best = max(sorted(allowed), key=ratio)
    # One wrong letter in a 4-letter key like `rows` scores 0.75, and an ignored `rows` renders an empty table.
    return best if ratio(best) >= (0.75 if len(best) <= 4 else 0.8) else None


def _compares_selection(program):
    """render(selection) used as a string: every control would show the same view."""
    head = r"render\s*[:=]\s*(?:function\s*)?\(?\s*([A-Za-z_$][\w$]*)\s*\)?\s*(?:=>|\{)"
    for name in {match.group(1) for match in re.finditer(head, program)}:
        arg = re.escape(name)
        heads = len(re.findall(head.replace("([A-Za-z_$][\\w$]*)", arg), program))
        # A name bound again outside render may be compared in another function.
        binds = re.findall(rf"\b{arg}\s*\)?\s*=>|function\s*[\w$]*\s*\(\s*{arg}\b|\b(?:const|let|var)\s+{arg}\b", program)
        if len(binds) <= heads and re.search(
                rf"(?<!typeof )\b{arg}\s*[!=]==?\s*['\"`]|['\"`]\s*[!=]==?\s*{arg}\b|switch\s*\(\s*{arg}\s*\)", program):
            return True
    return False


def _extract_page_lang(program: str) -> str:
    """Extract a static BCP-47 `lang` value from CoworkPage config for `<html lang=...>` parity."""
    tokens, _ = _scan_js_range(program, 0, stop_on_rbrace=False)
    n = len(tokens)
    fallback: str | None = None
    for i in range(n - 2):
        kind, val = tokens[i]
        if kind not in ("id", "str") or val != "lang":
            continue
        prev = tokens[i - 1] if i > 0 else ("", "")
        if prev not in (("punc", "{"), ("punc", ",")):
            continue
        if tokens[i + 1] != ("punc", ":") or tokens[i + 2][0] != "str":
            continue
        after = tokens[i + 3] if i + 3 < n else ("punc", "}")
        if after not in (("punc", ","), ("punc", "}")):
            continue
        tag = tokens[i + 2][1].strip()
        if not _LANG_TAG_RE.fullmatch(tag):
            continue
        brace = _enclosing_brace(tokens, i)
        if brace is not None and _is_cowork_config_object(tokens, brace):
            return tag
        if fallback is None:
            fallback = tag
    return fallback or "en"


def _with_library_base(runtime: str, base: str) -> str:
    """The runtime loading its libraries from `base`."""
    if runtime.count(_LIBRARY_BASE_LINE) != 1:
        raise RuntimeError("presentation.js no longer names its library base on one line")
    return runtime.replace(_LIBRARY_BASE_LINE, f"const base = {base!r};")


def existing_program(html):
    match = re.search(re.escape(BEGIN) + r"(.*?)" + re.escape(END), html, re.S)
    return match.group(1).strip() if match else None


def document(program, *, library_base: str = DEFAULT.library_base):
    program = program.strip()
    fenced = re.fullmatch(r"```(?:javascript|js)?\s*\n(.*?)\n```", program, re.S | re.I)
    if fenced:
        program = fenced.group(1).strip()
    if not re.search(r"\bCoworkPage\s*\(", program) or re.search(r"</script\b", program, re.I):
        raise ValueError("Return a complete JavaScript program calling await CoworkPage(config), without HTML or script tags.")
    css = (HERE / "presentation.css").read_text()
    if _compares_selection(program):
        raise ValueError(
            "render receives an object keyed by control ids, never a string. Read the control's value by "
            "its id, for example render: ({view}) => view === 'orders' ? ... or selection.view === 'orders'."
        )
    tokens, _ = _scan_js_range(program, 0, stop_on_rbrace=False)
    bad_types, unknown_keys = _inspect_cowork_sections(tokens)
    if bad_types:
        raise ValueError(
            f"Unsupported CoworkPage section type {bad_types[0]!r}: supported types are "
            "'chart', 'table', 'map', 'globe', 'timeline', and 'text'."
        )
    # Only a near-miss of a real key fails; rejecting other extra keys would cost a repair for no gain.
    problems = []
    for sec_type, bad_list in unknown_keys:
        allowed = _COWORK_SECTION_ALLOWED_KEYS[sec_type]
        misspelled = [(key, _misspelled_key(key, allowed)) for key in bad_list]
        misspelled = [(key, meant) for key, meant in misspelled if meant]
        if misspelled:
            hints = ", ".join(f"{key!r} (did you mean {meant!r}?)" for key, meant in misspelled)
            problems.append(
                f"Unsupported key {hints} on CoworkPage {sec_type!r} section. "
                f"Valid keys for {sec_type!r} are {', '.join(sorted(allowed))}."
            )
    if problems:
        # Report every misspelled key at once so one repair round fixes them all.
        raise ValueError(" ".join(problems))
    if _has_injected_style(tokens):
        raise ValueError(
            "Do not inject <style> elements inside a CoworkPage program: the host runtime already supplies "
            "the dark theme and responsive phone layout (tables stack into vertical label/value cards below "
            "600px, controls wrap, and --phone-metric-columns controls phone KPI columns). Use CoworkPage "
            "config options (controls, overview, concise labels, separate table columns, and ECharts options) "
            "instead of injecting CSS."
        )
    lang = _extract_page_lang(program)
    runtime = "\n".join((HERE / name).read_text() for name in ("presentation_contract.js", "presentation.js", "presentation_data.js", "presentation_geography.js",
                                                     "presentation_reconcile.js"))
    runtime = _with_library_base(runtime, library_base)
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
            "<title>Artifact</title><style>" + css + "</style></head><body>"
            '<main id="cowork-page"></main><script>' + runtime + "</script><script>"
            "(async()=>{\n" + BEGIN + "\n" + program + "\n" + END + "\n})().catch(error=>{"
            "const box=document.createElement('p');box.className='failure';box.setAttribute('role','alert');box.textContent=error.message;"
            "(document.getElementById('page-content')||document.getElementById('cowork-page')).replaceChildren(box);console.error(error);throw error;});"
            "</script></body></html>")
