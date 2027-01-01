"""Building blocks for self-contained HTML reports, used from the scratchpad.

    from anton.core.artifacts import report_tools as rt
    html = rt.page("Stock cover", rt.section("Summary", rt.para("...")),
                   rt.section("Detail", rt.table(["Part", "Units"], rows)))
    rt.save(folder / "report.html", html)
    rt.check(folder / "report.html")   # structure, local links; returns what the page shows
    rt.update(path, {"summary-section": rt.para("...")})   # an existing page, in place

Every function escapes the text it is given, so values from data files are
shown as text and never run as markup. The output is one offline HTML file:
inline CSS and JavaScript, no external requests. These helpers lay out what
the caller computed; they do not calculate or check business values.

They are imported from the installed package rather than copied into artifact
folders, so a report made with one release opens and edits with the next.

Block-level markup (sections, paragraphs, list items, table rows, chart bars)
ends with a line break, so line-based tools can read and diff a page part by
part. Line breaks go only between elements where the browser does not show
whitespace, never inside text.
"""

from __future__ import annotations

import html as _html
import json
import os
import re
import secrets
from html.parser import HTMLParser
from pathlib import Path

from anton.core.artifacts.preview_policy import PagePolicy, PreviewPolicy, pad_preview_policy
from anton.core.artifacts.web_fonts import is_web_font_stylesheet

__all__ = [
    "Html", "page", "section", "para", "bullets", "table", "bar_chart", "filter_table",
    "link", "inline", "rel_link", "data", "save", "check", "update", "insert",
]


class Html(str):
    """Markup produced by these helpers. Plain strings passed in are escaped."""


def _text(value) -> str:
    """The text a value is shown as: None is empty, an integral float drops ".0"."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _esc(value) -> str:
    if isinstance(value, Html):
        return str(value)
    return _html.escape(_text(value), quote=True)


def _attr_id(id: str | None) -> str:
    return f' id="{_esc(id)}"' if id else ""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "section"


_CSS = """
:root{--bg:#f6f7f9;--fg:#18202b;--muted:#566070;--card:#fff;--line:#d9dee5;--accent:#2462b8;--mark:#b5531e}
[data-theme=dark]{--bg:#11161d;--fg:#e8edf3;--muted:#a3adba;--card:#1a212b;--line:#334050;--accent:#7fb0ff;--mark:#f0a070}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:1100px;margin:0 auto;padding:32px 16px 48px}h1,h2{font-weight:600;letter-spacing:-.015em;line-height:1.25;text-wrap:balance}
h1{font-size:2rem;margin:0 0 .5em}h2{font-size:1.25rem;margin:0 0 .75em}section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 24px;margin:0 0 24px}
p{margin:.5em 0;max-width:72ch;text-wrap:pretty}.subtitle{color:var(--muted);margin:-.25em 0 1.5em}a{color:var(--accent);text-underline-offset:.15em}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.95rem}
caption{text-align:left;color:var(--muted);padding:0 0 6px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);overflow-wrap:break-word}
th{font-weight:600;background:color-mix(in srgb,var(--line) 35%,transparent)}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
@media (max-width:640px){table.cards thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
table.cards,table.cards tbody,table.cards tr,table.cards td{display:block;width:100%}table.cards tr[hidden]{display:none}
table.cards tr{border-bottom:1px solid var(--line);padding:6px 0}table.cards td{border:0;padding:3px 0;display:flex;gap:12px;justify-content:space-between;text-align:right}
table.cards td::before{content:attr(data-label);font-weight:600;color:var(--muted);text-align:left}}
svg.bars{width:100%;height:auto}svg.bars text{fill:var(--fg);font-size:13px}svg.bars .bar{fill:var(--accent)}svg.bars .threshold{stroke:var(--mark);stroke-dasharray:4 3}
.filter label{font-weight:600;margin-right:8px}.filter select{font:inherit;padding:4px 8px;margin-bottom:10px}.total{font-weight:600}
@media print{body{background:#fff;color:#000}section{border:0;padding:0;break-inside:avoid}.filter select{display:none}}
"""

_FILTER_JS = """
(function(){document.querySelectorAll('[data-rt-filter]').forEach(function(box){
var sel=box.querySelector('select'),rows=Array.prototype.slice.call(box.querySelectorAll('tbody tr')),
total=box.querySelector('[data-rt-total]'),empty=box.querySelector('[data-rt-empty]'),
hideZero=box.hasAttribute('data-rt-hide-zero');
function apply(){var shown=0,sum=0;rows.forEach(function(r){
var ok=sel.selectedIndex===0||r.getAttribute('data-rt-key')===sel.value;
var v=Number(r.getAttribute('data-rt-value'));if(ok&&hideZero&&r.hasAttribute('data-rt-value')&&!(v>0))ok=false;
r.hidden=!ok;if(ok){shown++;if(r.hasAttribute('data-rt-value'))sum+=v;}});
if(total){total.textContent=total.getAttribute('data-rt-total')+': '+String(Math.round(sum*1e6)/1e6);}
if(empty){empty.hidden=shown>0;}}
sel.addEventListener('change',apply);apply();});})();
"""
_FILTER_SCRIPT = f"<script>{_FILTER_JS}</script>\n"


def page(title: str, *parts, lang: str = "en", theme: str = "light", subtitle: str | None = None) -> Html:
    """A complete document: lang, charset, viewport, inline CSS, light or dark theme."""
    if theme not in ("light", "dark"):
        raise ValueError('theme must be "light" or "dark"')
    # Parts are joined without separators: a line break between two inline
    # parts (text and a link) would show as a space. Block parts end with one.
    body = "".join(_esc(p) for p in parts)
    script = _FILTER_SCRIPT if "data-rt-filter" in body else ""
    sub = f'<p class="subtitle">{_esc(subtitle)}</p>\n' if subtitle else ""
    return Html(
        f'<!doctype html>\n<html lang="{_esc(lang)}" data-theme="{theme}">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>{_esc(title)}</title>\n'
        f"<style>{_CSS}</style>\n</head>\n<body>\n<main>\n<h1>{_esc(title)}</h1>\n{sub}{body}{script}"
        "</main>\n</body>\n</html>\n"
    )


def section(heading: str, *parts, id: str | None = None) -> Html:
    """A titled block. ``id`` defaults to the heading's slug plus "-section"."""
    return Html(f'<section id="{_esc(id or _slug(heading) + "-section")}"><h2>{_esc(heading)}</h2>\n'
                + "".join(_esc(p) for p in parts) + "</section>\n")


def para(*texts) -> Html:
    """One paragraph per text."""
    return Html("".join(f"<p>{_esc(t)}</p>\n" for t in texts))


def bullets(items) -> Html:
    return Html("<ul>\n" + "".join(f"<li>{_esc(i)}</li>\n" for i in items) + "</ul>\n")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _row_cells(columns, row) -> list:
    if isinstance(row, dict):
        missing = [c for c in columns if c not in row]
        if missing:
            raise ValueError(f"row has no {missing} for columns {columns}: {row!r}")
        return [row[c] for c in columns]
    cells = list(row)
    if len(cells) != len(columns):
        raise ValueError(f"row has {len(cells)} cells for {len(columns)} columns: {row!r}")
    return cells


def _numeric_columns(body, count) -> list[bool]:
    """A column is numeric when it holds at least one number and otherwise only blanks."""
    return [any(_is_number(r[i]) for r in body) and all(_is_number(r[i]) or r[i] is None for r in body)
            for i in range(count)]


# A table with more columns than this shows each row as a card on a phone:
# squeezed into 390 px, its columns would be a letter or two wide.
_CARD_COLUMNS = 4


def _tds(cells, numeric, columns) -> str:
    cards = len(columns) > _CARD_COLUMNS
    return "".join(f'<td{_card_label(c) if cards else ""}{" class=num" if n else ""}>{_esc(v)}</td>'
                   for v, n, c in zip(cells, numeric, columns))


def _card_label(column) -> str:
    return f' data-label="{_esc(column)}"'


_TABLE_WRAP = '<div class="table-wrap">'


def _table_html(columns, numeric, trs, *, table_attrs: str = "", caption: str = "") -> str:
    """A scrollable table, one row per line. ``trs`` are whole ``<tr>`` elements."""
    head = "<thead><tr>" + "".join(
        f'<th scope="col"{" class=num" if n else ""}>{_esc(c)}</th>' for c, n in zip(columns, numeric)) + "</tr></thead>"
    if len(columns) > _CARD_COLUMNS:
        table_attrs += ' class="cards"'
    return (f"{_TABLE_WRAP}<table{table_attrs}>{caption}\n{head}\n<tbody>\n"
            + "".join(tr + "\n" for tr in trs) + "</tbody></table></div>\n")


def table(columns, rows, *, caption: str | None = None, id: str | None = None) -> Html:
    """A data table. Rows are lists in column order or dicts keyed by column name."""
    columns = list(columns)
    body = [_row_cells(columns, r) for r in rows]
    numeric = _numeric_columns(body, len(columns))
    cap = f"<caption>{_esc(caption)}</caption>" if caption else ""
    trs = [f"<tr>{_tds(r, numeric, columns)}</tr>" for r in body]
    return Html(_table_html(columns, numeric, trs, table_attrs=_attr_id(id), caption=cap))


def bar_chart(labels, values, *, name: str, value_label: str = "Value", threshold: float | None = None,
              id: str | None = None) -> Html:
    """Horizontal bars as inline SVG with role="img" and the accessible name ``name``.

    Add a ``table`` of the same values when readers need the exact figures.
    """
    labels, values = [str(l) for l in labels], list(values)
    if len(labels) != len(values) or not labels:
        raise ValueError("labels and values must be non-empty and the same length")
    if not all(_is_number(v) and v >= 0 for v in values):
        raise ValueError("bar values must be non-negative numbers")
    top = max(values + ([threshold] if threshold is not None else [])) or 1
    left, width, row_h = 160, 520, 30
    height = row_h * len(labels) + 20
    bars = []
    for i, (label, value) in enumerate(zip(labels, values)):
        y = 10 + i * row_h
        w = width * value / top
        bars.append(f'<text x="{left - 8}" y="{y + 18}" text-anchor="end">{_esc(label)}</text>'
                    f'<rect class="bar" x="{left}" y="{y + 4}" width="{w:.1f}" height="{row_h - 10}">'
                    f"<title>{_esc(label)}: {_esc(value)} {_esc(value_label)}</title></rect>"
                    f'<text x="{left + w + 6:.1f}" y="{y + 18}">{_esc(value)}</text>\n')
    mark = ""
    if threshold is not None:
        x = left + width * threshold / top
        mark = (f'<line class="threshold" x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{height - 4}">'
                f"<title>Threshold {_esc(threshold)}</title></line>\n")
    return Html(f'<svg class="bars"{_attr_id(id)} role="img" aria-label="{_esc(name)}" '
                f'viewBox="0 0 {left + width + 60} {height}"><title>{_esc(name)}</title>\n{"".join(bars)}{mark}</svg>\n')


def filter_table(columns, rows, *, key: str, label: str, region_name: str, value: str | None = None,
                 total_label: str | None = None, empty_text: str = "No matching rows.",
                 hide_zero: bool = False, id: str | None = None) -> Html:
    """A select that filters table rows by the ``key`` column, inside a labelled region.

    ``value`` names a numeric column to total over the visible rows (shown as
    "<total_label>: N"); ``hide_zero`` also hides rows whose value is not positive.
    The All view is rendered in the HTML, so the page reads correctly without JavaScript.
    """
    columns = list(columns)
    if key not in columns or (value is not None and value not in columns):
        raise ValueError("key and value must be column names")
    body = [_row_cells(columns, r) for r in rows]
    k = columns.index(key)
    v = columns.index(value) if value is not None else None
    numeric = _numeric_columns(body, len(columns))
    # Options and row keys must be the same text, or the select never matches a row.
    keys = [_text(r[k]) for r in body]
    options = sorted(set(keys))
    fid = id or _slug(region_name) + "-filter"
    trs, shown, total = [], 0, 0
    for r, row_key in zip(body, keys):
        visible = not (hide_zero and v is not None and not (_is_number(r[v]) and r[v] > 0))
        shown += visible
        total += r[v] if visible and v is not None and _is_number(r[v]) else 0
        val_attr = f' data-rt-value="{_esc(r[v])}"' if v is not None and _is_number(r[v]) else ""
        trs.append(f'<tr data-rt-key="{_esc(row_key)}"{val_attr}{"" if visible else " hidden"}>'
                   f"{_tds(r, numeric, columns)}</tr>")
    total_html = ""
    if v is not None:
        tl = total_label or f"Total {value}"
        total_html = f'<p class="total" data-rt-total="{_esc(tl)}" aria-live="polite">{_esc(tl)}: {_esc(round(total, 6))}</p>\n'
    # The label and the select are inline: a line break between them would show as a space.
    return Html(
        f'<div class="filter" id="{_esc(fid)}" data-rt-filter{" data-rt-hide-zero" if hide_zero else ""}>'
        f'<label for="{_esc(fid)}-select">{_esc(label)}</label>'
        f'<select id="{_esc(fid)}-select">\n<option value="">All</option>\n'
        + "".join(f'<option value="{_esc(o)}">{_esc(o) or "(blank)"}</option>\n' for o in options) + "</select>\n"
        f'<div role="region" aria-label="{_esc(region_name)}"><h3>{_esc(region_name)}</h3>\n{total_html}'
        f'<p data-rt-empty{" hidden" if shown else ""}>{_esc(empty_text)}</p>\n'
        + _table_html(columns, numeric, trs) + "</div>\n</div>\n"
    )


def link(href: str, text: str) -> Html:
    if re.match(r"\s*javascript:", str(href), re.I):
        raise ValueError("javascript: links are not allowed")
    return Html(f'<a href="{_esc(href)}">{_esc(text)}</a>')


def inline(*parts) -> Html:
    """Text, links or whole blocks run together, for one para, list item, table cell or ``update``."""
    return Html("".join(_esc(p) for p in parts))


def rel_link(from_file, target) -> str:
    """The relative href from the HTML file at ``from_file`` to ``target``."""
    return Path(os.path.relpath(Path(target).resolve(), Path(from_file).resolve().parent)).as_posix()


def _json_text(value) -> str:
    # A "</script>" inside a value must not close the block.
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def data(id: str, value) -> Html:
    """An inert JSON block, for data the author chooses to embed (nothing is embedded otherwise)."""
    return Html(f'<script type="application/json" id="{_esc(id)}">{_json_text(value)}</script>\n')


def save(path, html: str) -> Path:
    """Write ``html`` to ``path`` atomically (a failed write leaves the old file).

    The page goes to a temp file beside ``path`` whose name is new for each
    save, made with O_EXCL and O_NOFOLLOW, so a link at a fixed temp name is
    never written through or moved over ``path``. It gets the mode any new
    file gets under the umask, as a page always has.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o666)
    try:
        with open(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(str(html))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _read(path: Path) -> str:
    # newline="" keeps line endings as they are on disk, so an in-place edit
    # does not rewrite every "\r\n" (or, on Windows, every "\n").
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


# --- reading a saved page back ------------------------------------------------

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

# Markup that reaches the reader as text, e.g. "<h2>Summary</h2>" passed as a plain
# string and escaped. Text inside <code>, <pre> or <textarea> is left alone.
_SHOWN_TAG = re.compile(
    r"</?(?:h[1-6]|p|a|div|section|span|table|thead|tbody|tr|td|th|caption|ul|ol|li|dl|dt|dd|strong|em|b|i|br"
    r"|style|script|svg|path|rect|circle|polyline|polygon|g|img|canvas|iframe|select|option|label|button|input"
    r"|form|dialog|details|summary|header|footer|nav|main|article|aside|html|head|body|link|meta)\b[^<>]{0,200}>",
    re.I)


# `<link>` relations that name an address and load nothing from it.
_NAMING_RELS = frozenset({"alternate", "author", "canonical", "help", "license"})


def _only_names_an_address(rel: str | None) -> bool:
    """`canonical` does; `alternate stylesheet` loads, so every relation must be a naming one."""
    rels = set((rel or "").lower().split())
    return bool(rels) and rels <= _NAMING_RELS


class _Reader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.resources, self.text = [], [], [], []
        self.lang = self.viewport = self.title = None
        self.tables, self._table, self._row, self._cell, self._skip, self._in_title = [], None, None, None, 0, False
        self.shown_tags, self._code = [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(reversed(attrs))  # a browser keeps the first of a repeated attribute
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "html":
            self.lang = a.get("lang")
        elif tag == "meta" and a.get("name") == "viewport":
            self.viewport = a.get("content")
        elif tag == "a" and a.get("href") is not None:
            self.links.append(a["href"])
        elif tag == "link" and _only_names_an_address(a.get("rel")):
            pass
        elif tag in ("script", "link", "img", "iframe") and (a.get("src") or (tag == "link" and a.get("href"))):
            self.resources.append((tag, a.get("src") or a.get("href")))
        elif tag in ("script", "style"):
            self._skip += 1
        elif tag in ("code", "pre", "textarea"):
            self._code += 1
        elif tag == "title" and self.title is None:
            self._in_title = True  # the document title; svg <title>s come later
        elif tag == "table":
            self._table = {"id": a.get("id"), "columns": [], "rows": []}
        elif tag == "tr" and self._table is not None:
            self._row = {"cells": [], "head": False, "hidden": "hidden" in a}
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            self._row["head"] = self._row["head"] or tag == "th"

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in ("code", "pre", "textarea") and self._code:
            self._code -= 1
        elif tag == "title" and self._in_title:
            self._in_title = False
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row["cells"].append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if self._row["head"] and not self._table["columns"]:
                self._table["columns"] = self._row["cells"]
            else:
                self._table["rows"].append(self._row["cells"])
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, text):
        if self._skip:
            return
        if self._in_title:
            self.title = text
            return
        if self._cell is not None:
            self._cell.append(text)
        if not self._code:
            self.shown_tags.extend(_SHOWN_TAG.findall(text))
        self.text.append(text)


_EXTERNAL_URL = re.compile(r"\s*(?:https?:)?//([^/?#\s:]+)", re.I)


def _allowed_hosts(tag: str, page: PagePolicy) -> tuple[str, ...]:
    """The hosts a resource tag may load from; none for an iframe."""
    return {"script": page.script_hosts, "link": page.style_hosts, "img": page.img_hosts}.get(tag, ())


def _external_host(url: str | None) -> str | None:
    """The host of an `http(s)://` or `//` URL, lower case, or None for any
    other value (a relative path, `data:`)."""
    m = _EXTERNAL_URL.match(url or "")
    return m.group(1).lower() if m else None


SHOWN_MARKUP_FIX = "a plain string is escaped; pass HTML you wrote yourself as rt.Html(markup)"


def shown_markup(html: str) -> list[str]:
    """HTML tags the page shows its reader as text, at most three."""
    reader = _Reader()
    reader.feed(html)
    return reader.shown_tags[:3]


def check(path, *, policy: PreviewPolicy | None = None) -> dict:
    """Read a saved page back. Raises ValueError on structural problems.

    Checks: lang and viewport present, no external script, stylesheet (but a
    listed web font's, `web_fonts`) or image from a host the preview policy
    does not allow for it,
    unique element ids, every local link resolving to an existing file, and no
    HTML tags shown to the reader as text (markup passed as a plain string is
    escaped; wrap trusted markup from these helpers, or pass it to ``section``).
    Returns the title, the visible text and each table's columns and rows (as
    shown text), for comparing with the values the page was built from. This
    is not a browser check and says nothing about business correctness.
    ``policy`` defaults to the session's own.
    """
    policy = policy or pad_preview_policy(os.environ)
    path = Path(path)
    reader = _Reader()
    reader.feed(_read(path))
    problems = []
    if not reader.lang:
        problems.append("html element has no lang")
    if not reader.viewport:
        problems.append("no viewport meta tag")
    external = [
        url for tag, url in reader.resources
        if (host := _external_host(url)) is not None
        and host not in _allowed_hosts(tag, policy.static)
        and not (tag == "link" and is_web_font_stylesheet(url))
    ]
    if external:
        problems.append(f"external resources: {external}")
    dupes = sorted({i for i in reader.ids if reader.ids.count(i) > 1})
    if dupes:
        problems.append(f"duplicate ids: {dupes}")
    broken = []
    for href in reader.links:
        target = href.split("#", 1)[0].split("?", 1)[0]
        if not target or re.match(r"\s*([a-z][a-z0-9+.-]*:|//)", target, re.I):
            continue
        if not (path.parent / target).exists():
            broken.append(href)
    if broken:
        problems.append(f"local links that do not resolve: {broken}")
    if reader.shown_tags:
        problems.append(f"HTML tags shown as text: {reader.shown_tags[:3]} ({SHOWN_MARKUP_FIX})")
    if problems:
        raise ValueError("; ".join(problems))
    return {
        "title": (reader.title or "").strip(),
        "text": " ".join(" ".join(reader.text).split()),
        "tables": [{"id": t["id"], "columns": t["columns"], "rows": t["rows"]} for t in reader.tables],
        "links": reader.links,
    }


# --- editing a saved page in place ---------------------------------------------

class _Locator(HTMLParser):
    """Character offsets of each element with an id: its content and the whole element."""

    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self._text = text
        # getpos() counts lines by "\n" only. str.splitlines() also breaks on
        # \x0b, \x0c, \x85, U+2028 and others, which would shift every later offset.
        self._lines = [0] + [m.end() for m in re.finditer("\n", text)]
        self._stack, self.spans, self.outer = [], {}, {}

    def _offset(self):
        line, col = self.getpos()
        return self._lines[line - 1] + col

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            return
        start_tag = self.get_starttag_text() or ""
        here = self._offset()
        self._stack.append((tag, dict(attrs).get("id"), here + len(start_tag), here))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                _, id_, start, outer_start = self._stack[i]
                del self._stack[i:]
                if id_ is not None:
                    end = self._offset()
                    self.spans.setdefault(id_, []).append((start, end))
                    self.outer.setdefault(id_, []).append((outer_start, self._text.index(">", end) + 1))
                return


# The line break after a kept heading stays with it, so new content starts on its own line.
_LEADING_HEADING = re.compile(r"\s*<h([1-6])\b[^>]*>.*?</h\1\s*>(?:\r?\n)?", re.I | re.S)


_EOL = re.compile(r"\r?\n")


def _block_end(text: str, end: int) -> int:
    """``end`` moved past the line break that ends a block there, if any."""
    found = _EOL.match(text, end)
    return found.end() if found else end


def _page_eol(text: str) -> str:
    """The page's line break, taken from its first one.

    Not "any \\r\\n in the page": a value shown as text may carry one.
    """
    first = _EOL.search(text)
    return first.group() if first else "\n"


def _with_eol(markup: str, eol: str) -> str:
    return _EOL.sub(eol, markup) if eol != "\n" else markup


def _locate(text: str) -> _Locator:
    locator = _Locator(text)
    locator.feed(text)
    locator.close()
    return locator


def _one(found: dict, id_: str) -> tuple[int, int]:
    spans = found.get(id_, [])
    if len(spans) != 1:
        raise ValueError(f"id {id_!r} matches {len(spans)} elements; it must match exactly one")
    return spans[0]


def _with_filter_script(text: str) -> str:
    """``text`` with the filter script before ``</body>``, unless it already has it.

    page() embeds the script only when it builds a filter, so a filter added to
    an existing page later would otherwise get a select that does nothing.
    """
    # A single-line marker, so a copy saved with other line endings still counts.
    if "querySelectorAll('[data-rt-filter]')" in text:
        return text
    body_ends = list(re.finditer(r"</body\s*>", text, re.I))
    at = body_ends[-1].start() if body_ends else len(text)
    return text[:at] + _with_eol(_FILTER_SCRIPT, _page_eol(text)) + text[at:]


def _carries_id(markup: str, id_: str) -> bool:
    count = len(_locate(markup).outer.get(id_, []))
    if count > 1:
        raise ValueError(f"new content for {id_!r} has {count} elements with that id")
    return count == 1


def update(path, changes: dict) -> dict:
    """Replace the content of elements by id, leaving every other byte unchanged.

    Works on any saved page, including ones not made with these helpers.
    ``changes`` maps an element id to new content: markup from these helpers,
    plain text (escaped), or, for a ``script type="application/json"`` block,
    any JSON value. A heading at the start of the element (a section's title)
    is kept unless the new content starts with a heading of its own. Markup
    that itself carries an element with the same id, such as a whole
    ``rt.section(..., id=)`` or ``rt.table(..., id=)``, replaces the element
    rather than its content, so the id is never duplicated; a table's scroll
    wrapper is replaced along with it. Each id must match exactly one element.
    A filter added to a page without the filter script also adds the script.
    Line breaks in new markup follow the page's ("\\n" or "\\r\\n"). Returns a
    receipt of the ids changed and the old and new file sizes.
    """
    path = Path(path)
    text = _read(path)
    eol = _page_eol(text)
    locator = _locate(text)
    edits = []
    for id_, content in changes.items():
        if isinstance(content, Html) and _carries_id(content, id_):
            start, end = _one(locator.outer, id_)
            new = str(content)
            # rt.table brings its own wrapper; replacing only the <table> would nest it in the old one.
            if new.startswith(_TABLE_WRAP) and text.endswith(_TABLE_WRAP, 0, start) and text.startswith("</div>", end):
                start, end = start - len(_TABLE_WRAP), end + len("</div>")
            if new.endswith("\n"):
                end = _block_end(text, end)  # the new block brings its own line break
        elif isinstance(content, str):
            start, end = _one(locator.spans, id_)
            new = _esc(content)
            heading = _LEADING_HEADING.match(text, start, end)
            if heading and not re.match(r"\s*<h[1-6]\b", new, re.I):
                new = heading.group(0) + new
        else:
            start, end = _one(locator.spans, id_)
            new = _json_text(content)
        edits.append((start, end, _with_eol(new, eol)))
    edits.sort()
    for (s1, e1, _), (s2, _e2, _) in zip(edits, edits[1:]):
        if s2 < e1:
            raise ValueError("edited elements overlap")
    out = text
    for start, end, new in reversed(edits):
        out = out[:start] + new + out[end:]
    if any("data-rt-filter" in new for _, _, new in edits):
        out = _with_filter_script(out)
    save(path, out)
    return {"changed": sorted(changes), "bytes_before": len(text.encode()), "bytes_after": len(out.encode())}


def insert(path, content, *, before: str | None = None, after: str | None = None) -> dict:
    """Add ``content`` just before or just after the element with that id.

    For new parts of an existing page, e.g. a decision summary above the
    detail: ``rt.insert(path, rt.section("Decision summary", rt.para(...)),
    before="detail-section")``. A block from these helpers inserted after an
    element goes after the line break that ends it, so it gets a line of its
    own; other content goes right next to the element. Every other byte is
    unchanged, except that a filter added to a page without the filter script
    also adds the script. Plain text is escaped, as elsewhere. Line breaks in
    new markup follow the page's. Returns a receipt like ``update``.
    """
    if (before is None) == (after is None):
        raise ValueError("give exactly one of before= or after=")
    path = Path(path)
    text = _read(path)
    start, end = _one(_locate(text).outer, before or after)
    new = _with_eol(_esc(content), _page_eol(text))
    at = start
    if after is not None:
        at = _block_end(text, end) if isinstance(content, Html) and new.endswith("\n") else end
    out = text[:at] + new + text[at:]
    if "data-rt-filter" in new:
        out = _with_filter_script(out)
    save(path, out)
    return {"inserted": "before " + before if before is not None else "after " + after,
            "bytes_before": len(text.encode()), "bytes_after": len(out.encode())}
