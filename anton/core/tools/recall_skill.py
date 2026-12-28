"""The `recall_skill` tool — retrieve one or more procedural skills into working memory.

Brain analogue: prefrontal cortex pulls a stored procedure from
long-term memory into the working buffer when it recognizes a familiar
pattern in the current task. The tool is the *retrieval* operation; the
LLM still has agency about whether (and how literally) to follow the
recalled procedure.

The classifier signal lives in this tool: every successful invocation
bumps the skill's `recommended` counter, giving us a precise,
mechanical signal of "the system thought this skill applied" without
relying on the LLM to emit a marker or follow any convention.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from typing import TYPE_CHECKING

from anton.core.llm.identity import DEPLOYMENT_PRODUCT_SKILL_PREFACE
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from anton.memory.history_store import strip_user_stamp

if TYPE_CHECKING:
    from anton.core.session import ChatSession


_DESCRIPTION = (
    "Load skills from Procedural memory (batch multiple in one round). For >8 KB skills, "
    "pass `query` (topics/tables/fields) for matching entries + full entry directory; omit `query` to auto-filter."
)


_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "labels": {"type": "array", "items": {"type": "string"}},
        "query": {"type": "string", "description": "Topic/table/field filter for >8 KB skills."},
    },
    "required": ["label"],
}


_LARGE_SKILL_CHARS = 8192
_MAX_FULL_SKILL_CHARS = 32768
_COMPACT_SECTION_CHARS = 2200
_GLOBAL_RULE_SECTION_CHARS = 3200
_MAX_PRIMARY_CATALOG_MATCHES = 18
_MAX_SUB_CATALOG_MATCHES = 24
_MAX_FILTERED_SECTION_CHARS = 7000
_MAX_AUTO_QUERY_CHARS = 800

_GLOBAL_HEADING_KEYWORDS = frozenset({
    "auth", "authentication", "constraint", "constraints", "convention", "conventions",
    "endpoint", "endpoints", "error", "errors", "format", "general", "guideline",
    "guidelines", "important", "limit", "limits", "note", "notes", "overview",
    "pagination", "policy", "quickstart", "request", "rule", "rules", "scope",
    "scopes", "setup", "usage", "warning", "warnings",
})

_STOPWORDS = frozenset({
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few",
    "for", "from", "get", "give", "had", "has", "have", "having", "here", "how",
    "if", "in", "into", "is", "it", "its", "just", "list", "may", "me", "might",
    "more", "most", "must", "my", "need", "no", "nor", "not", "now", "of", "off",
    "on", "only", "or", "other", "our", "out", "over", "per", "please", "same",
    "should", "show", "so", "some", "such", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "under", "until", "up", "us", "use", "using", "very", "want", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your",
})

_INTERNAL_NOTE_PREFIXES = ("SYSTEM:", "[Automatic completion check", "[Anton")

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[A-Z][a-z0-9]+|_[A-Za-z0-9]+)+\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BULLET_KEY_RE = re.compile(r"^\s*[-*]\s+`([^`]+)`\s*:(.*)$")
_PLAIN_BULLET_RE = re.compile(r"^\s*[-*]\s+(.*)$")


def _stem_token(tok: str) -> str:
    """Light, deterministic singularization for English technical nouns."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("ches", "shes", "xes", "zes", "ses")) and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens, expanding CamelCase and stemming."""
    expanded = _CAMEL_RE.sub(r"\1\3 \2\4", text)
    raw_tokens = _TOKEN_RE.findall(expanded.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.append(tok)
        stemmed = _stem_token(tok)
        if stemmed != tok:
            out.append(stemmed)
    # Also retain collapsed alphanumeric forms for CamelCase identifiers (e.g. "onhand")
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) >= 4 and raw not in _STOPWORDS and raw not in out:
            out.append(raw)
    return out


def _normalize_for_phrase(text: str) -> str:
    expanded = _CAMEL_RE.sub(r"\1\3 \2\4", text)
    return " ".join(_TOKEN_RE.findall(expanded.lower()))


def _split_markdown_sections(md: str, level: int = 2) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown into (preamble, [(heading_line, body), ...]) respecting code fences."""
    prefix = "#" * level + " "
    in_fence = False
    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []

    for line in md.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if (
            not in_fence
            and stripped.startswith(prefix)
            and not stripped.startswith("#" * (level + 1))
            and len(stripped) > len(prefix)
        ):
            sections.append((stripped, []))
        elif sections:
            sections[-1][1].append(line)
        else:
            preamble_lines.append(line)

    return "\n".join(preamble_lines).strip(), [
        (h, "\n".join(body_lines).strip()) for h, body_lines in sections
    ]


def _parse_catalog_section(body: str) -> tuple[list[str], list[tuple[str, str, str]], dict[str, list[tuple[str, str]]], str] | None:
    """Detect structured bullet catalogs like `- `Name`: desc` (plus optional `Name.Field` sub-entries)."""
    lines = body.splitlines()
    bullet_lines = [ln for ln in lines if _PLAIN_BULLET_RE.match(ln)]
    if len(bullet_lines) < 8:
        return None

    lead_lines: list[str] = []
    primary: list[tuple[str, str, str]] = []
    sub_by_parent: dict[str, list[tuple[str, str]]] = {}
    sub_header = ""
    seen_bullet = False
    in_sub_block = False

    single_keys: set[str] = set()
    for ln in lines:
        m = _BULLET_KEY_RE.match(ln)
        if m and "." not in m.group(1):
            single_keys.add(m.group(1))

    for ln in lines:
        stripped = ln.strip()
        m_key = _BULLET_KEY_RE.match(ln)
        if m_key:
            seen_bullet = True
            key = m_key.group(1).strip()
            rest = m_key.group(2).strip()
            parent = key.split(".", 1)[0] if "." in key else ""
            if parent and (parent in single_keys or in_sub_block):
                sub_by_parent.setdefault(parent, []).append((key, ln))
            else:
                desc_part = rest.split("Fields:", 1)[0] if "Fields:" in rest else rest.split(".", 1)[0]
                primary.append((key, desc_part.strip(), ln))
            continue

        m_plain = _PLAIN_BULLET_RE.match(ln)
        if m_plain:
            seen_bullet = True
            rest = m_plain.group(1).strip()
            head = rest.split(":", 1)[0].strip("`* ") if ":" in rest else rest[:40]
            primary.append((head, rest[:160], ln))
            continue

        if not seen_bullet:
            if stripped and len(lead_lines) < 4:
                lead_lines.append(ln)
        elif stripped and stripped.endswith(":") and not in_sub_block:
            in_sub_block = True
            sub_header = stripped

    if len(primary) < 6:
        return None
    return lead_lines, primary, sub_by_parent, sub_header


def _filter_catalog_section(
    heading: str,
    body: str,
    query: str,
    clauses: list[str],
    *,
    include_directory: bool = True,
) -> tuple[str, int]:
    """Filter a large bulleted catalog section using IDF + zone-weighted matching."""
    parsed = _parse_catalog_section(body)
    if parsed is None:
        return "", 0
    lead_lines, primary, sub_by_parent, sub_header = parsed

    n_docs = len(primary)
    doc_zones: list[tuple[set[str], set[str], set[str], str, str]] = []
    kd_df: dict[str, int] = {}
    full_df: dict[str, int] = {}
    for key, desc, full_line in primary:
        k_toks = set(_tokenize(key))
        d_toks = set(_tokenize(desc))
        f_toks = set(_tokenize(full_line))
        for tok in (k_toks | d_toks):
            kd_df[tok] = kd_df.get(tok, 0) + 1
        for tok in (k_toks | d_toks | f_toks):
            full_df[tok] = full_df.get(tok, 0) + 1
        doc_zones.append((
            k_toks,
            d_toks,
            f_toks,
            _normalize_for_phrase(key),
            _normalize_for_phrase(desc),
        ))

    def kd_idf(tok: str) -> float:
        return math.log(1.0 + n_docs / (1.0 + kd_df.get(tok, 0)))

    def f_idf(tok: str) -> float:
        return math.log(1.0 + n_docs / (1.0 + full_df.get(tok, 0)))

    def is_exact_key_hit(k_norm: str, q_norm: str, q_toks: set[str]) -> bool:
        if not k_norm or len(k_norm) < 3:
            return False
        if k_norm in q_toks:
            return True
        k_stem = _stem_token(k_norm)
        if " " not in k_norm and k_stem in q_toks:
            return True
        return bool(re.search(rf"\b{re.escape(k_norm)}\b", q_norm))

    def score_entry(idx: int, q_text: str, q_toks: set[str]) -> float:
        k_toks, d_toks, f_toks, k_norm, d_norm = doc_zones[idx]
        if not q_toks:
            return 0.0
        q_norm = _normalize_for_phrase(q_text)
        score = 0.0
        matched_terms = 0
        for tok in q_toks:
            hit = False
            if tok in k_toks:
                score += 6.0 * kd_idf(tok)
                hit = True
            if tok in d_toks:
                score += 3.0 * kd_idf(tok)
                hit = True
            elif tok in f_toks:
                score += 1.0 * f_idf(tok)
                hit = True
            if hit:
                matched_terms += 1
        if is_exact_key_hit(k_norm, q_norm, q_toks):
            score += 30.0
        if q_norm and len(q_norm) >= 4 and q_norm in d_norm:
            score += 8.0
        if matched_terms >= 2:
            score += 1.5 * matched_terms
        return score

    full_q_toks = set(_tokenize(query))
    full_q_norm = _normalize_for_phrase(query)
    selected_scores: dict[int, float] = {}

    for i in range(n_docs):
        if is_exact_key_hit(doc_zones[i][3], full_q_norm, full_q_toks):
            selected_scores[i] = max(selected_scores.get(i, 0.0), score_entry(i, query, full_q_toks))

    full_ranked = sorted(
        ((score_entry(i, query, full_q_toks), i) for i in range(n_docs)),
        reverse=True,
    )
    top_full = full_ranked[0][0] if full_ranked else 0.0
    # Cap reference score so one exact-key +30 bonus does not starve other topical matches.
    top_full_ref = min(top_full, 20.0)
    for rank, (sc, idx) in enumerate(full_ranked[:14]):
        if sc <= 0:
            break
        if rank >= 5 and sc < 0.25 * top_full_ref:
            break
        selected_scores[idx] = max(selected_scores.get(idx, 0.0), sc)

    for clause in clauses:
        c_toks = set(_tokenize(clause))
        if not c_toks:
            continue
        c_ranked = sorted(
            ((score_entry(i, clause, c_toks), i) for i in range(n_docs)),
            reverse=True,
        )
        c_top = c_ranked[0][0] if c_ranked else 0.0
        for rank, (sc, idx) in enumerate(c_ranked[:3]):
            if sc <= 0:
                break
            if rank >= 1 and sc < 0.35 * min(c_top, 20.0):
                break
            selected_scores[idx] = max(selected_scores.get(idx, 0.0), sc)

    if len(clauses) == 1 and len(full_q_toks) >= 3:
        rare_toks = sorted(full_q_toks, key=lambda t: kd_idf(t), reverse=True)[:8]
        for tok in rare_toks:
            t_set = {tok}
            t_ranked = sorted(
                ((score_entry(i, tok, t_set), i) for i in range(n_docs)),
                reverse=True,
            )
            for sc, idx in t_ranked[:1]:
                if sc > 3.0:
                    selected_scores[idx] = max(selected_scores.get(idx, 0.0), sc)

    # Identify explicitly named CamelCase/snake_case identifiers absent from the catalog
    # so the caller knows immediately instead of retrying or demanding a full dump.
    all_key_norms = {doc_zones[i][3] for i in range(n_docs)}
    all_key_collapsed = {"".join(doc_zones[i][3].split()) for i in range(n_docs)}
    missing_idents: list[str] = []
    seen_missing: set[str] = set()
    for ident in _IDENT_RE.findall(query):
        id_norm = _normalize_for_phrase(ident)
        id_coll = "".join(id_norm.split())
        if (
            id_norm
            and id_norm not in all_key_norms
            and id_coll not in all_key_collapsed
            and ident not in seen_missing
        ):
            seen_missing.add(ident)
            missing_idents.append(ident)

    if not selected_scores:
        if not include_directory:
            return (
                f"{heading}\n\n*(No entries matched query `{query}` out of {n_docs} entries. "
                "Pass exact entry names from the directory in your earlier excerpt above in "
                "`query`.)*",
                0,
            )
        other_names = [key for key, _, _ in primary[:200]]
        lines_out = [heading, ""]
        if lead_lines:
            lines_out.extend(lead_lines)
            lines_out.append("")
        lines_out.append(
            f"*(No entries matched query `{query}` out of {n_docs} entries. "
            f"Pass specific entry names from the list below in `query`.)*"
        )
        lines_out.append(f"Available entries ({n_docs}): {', '.join(other_names)}")
        return "\n".join(lines_out), 0

    chosen_idxs = [
        idx
        for idx, _ in sorted(selected_scores.items(), key=lambda kv: (-kv[1], kv[0]))[
            :_MAX_PRIMARY_CATALOG_MATCHES
        ]
    ]
    chosen_ordered: list[int] = []
    used_chars = 0
    for idx in sorted(chosen_idxs, key=lambda i: -selected_scores[i]):
        ln = primary[idx][2]
        if chosen_ordered and used_chars + len(ln) > _MAX_FILTERED_SECTION_CHARS:
            continue
        chosen_ordered.append(idx)
        used_chars += len(ln) + 1
    chosen_ordered.sort()
    chosen_set = set(chosen_ordered)

    lines_out = [heading, ""]
    if include_directory and lead_lines:
        lines_out.extend(lead_lines)
        lines_out.append("")
    lines_out.append(
        f"*(Showing {len(chosen_ordered)} of {n_docs} matching entries for query `{query}`)*"
    )
    if missing_idents:
        shown_missing = ", ".join(missing_idents[:8])
        where_list = "below" if include_directory else "in the earlier excerpt above"
        lines_out.append(
            f"*(Note: no catalog entry matches exact name(s): {shown_missing}. "
            f"All {n_docs} entry names in this section are listed {where_list} — "
            "if a name is absent, it is not defined in this skill.)*"
        )
    lines_out.append("")
    for idx in chosen_ordered:
        lines_out.append(primary[idx][2])

    if sub_by_parent:
        linked_subs: list[tuple[float, str]] = []
        for idx in chosen_ordered:
            parent_key = primary[idx][0]
            for sub_key, sub_ln in sub_by_parent.get(parent_key, []):
                sub_toks = set(_tokenize(sub_key))
                overlap = len(sub_toks & full_q_toks)
                linked_subs.append((overlap + selected_scores[idx] * 0.01, sub_ln))
        if linked_subs:
            linked_subs.sort(key=lambda pair: -pair[0])
            kept_subs = [ln for _, ln in linked_subs[:_MAX_SUB_CATALOG_MATCHES]]
            lines_out.append("")
            lines_out.append(sub_header or "Related coded values:")
            lines_out.append("")
            lines_out.extend(kept_subs)

    if include_directory:
        unmatched_names = [
            primary[i][0] for i in range(n_docs) if i not in chosen_set
        ]
        if unmatched_names:
            shown_other = unmatched_names[:200]
            suffix = f", ... (+{len(unmatched_names) - 200} more)" if len(unmatched_names) > 200 else ""
            lines_out.append("")
            lines_out.append(
                f"Other entries in this section (pass name in `query` to load fields): "
                f"{', '.join(shown_other)}{suffix}"
            )

    return "\n".join(lines_out), len(chosen_ordered)


def _filter_prose_section(heading: str, body: str, query: str) -> tuple[str, int]:
    """Filter a large non-catalog markdown section by `###` subsections or paragraphs."""
    q_toks = set(_tokenize(query))
    q_norm = _normalize_for_phrase(query)

    pre, subs = _split_markdown_sections(body, level=3)
    if len(subs) >= 2:
        matched_blocks: list[str] = []
        if pre and len(pre) <= 800:
            matched_blocks.append(pre)
        hits = 0
        for sub_h, sub_b in subs:
            if len(sub_h) + len(sub_b) <= 600:
                matched_blocks.append(f"{sub_h}\n\n{sub_b}" if sub_b else sub_h)
                continue
            h_toks = set(_tokenize(sub_h))
            b_toks = set(_tokenize(sub_b))
            score = 4 * len(q_toks & h_toks) + len(q_toks & b_toks)
            if q_norm and q_norm in _normalize_for_phrase(sub_h):
                score += 6
            if score > 0:
                hits += 1
                matched_blocks.append(f"{sub_h}\n\n{sub_b}" if sub_b else sub_h)
        if hits > 0:
            content = "\n\n".join(matched_blocks)
            if len(content) > _MAX_FILTERED_SECTION_CHARS:
                content = content[:_MAX_FILTERED_SECTION_CHARS] + "\n\n*(truncated — narrow `query` for specific subsections)*"
            return f"{heading}\n\n{content}", hits

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    scored: list[tuple[int, int, str]] = []
    for i, p in enumerate(paragraphs):
        p_toks = set(_tokenize(p))
        sc = len(q_toks & p_toks)
        if q_norm and q_norm in _normalize_for_phrase(p):
            sc += 4
        if sc > 0:
            scored.append((sc, i, p))
    if not scored:
        return "", 0
    scored.sort(key=lambda item: (-item[0], item[1]))
    kept: list[tuple[int, str]] = []
    used = 0
    for _, i, p in scored:
        if kept and used + len(p) > 4500:
            continue
        kept.append((i, p))
        used += len(p)
    kept.sort(key=lambda item: item[0])
    text = "\n\n".join(p for _, p in kept)
    return f"{heading}\n\n*(Showing {len(kept)} of {len(paragraphs)} matching paragraphs)*\n\n{text}", len(kept)


def _is_global_constraint_heading(heading: str) -> bool:
    """True when a section heading looks like overview/rules/auth/pagination/limits."""
    return bool(set(_tokenize(heading)) & _GLOBAL_HEADING_KEYWORDS)


def _filter_skill_markdown(
    md: str,
    query: str,
    *,
    auto_filtered: bool = False,
    follow_up: bool = False,
) -> str | None:
    """Filter a large (>8 KB) markdown skill to TOC + compact sections + matching entries."""
    md_stripped = md.strip()
    if len(md_stripped) <= _LARGE_SKILL_CHARS or not query.strip():
        return None

    preamble, sections = _split_markdown_sections(md_stripped, level=2)
    if not sections:
        return None

    split_pat = r"[.!?,;|\n]+" if auto_filtered else r"[,;|\n]+"
    clauses = [c.strip() for c in re.split(split_pat, query) if c.strip()]
    if not clauses:
        clauses = [query.strip()]
    # Expand space-separated CamelCase/snake_case identifier lists into clauses so
    # queries like "TableA TableB TableC" score each identifier independently.
    existing_clauses = {c.lower() for c in clauses}
    for ident in _IDENT_RE.findall(query):
        if ident.lower() not in existing_clauses:
            clauses.append(ident)
            existing_clauses.add(ident.lower())
    if auto_filtered and len(clauses) > 12:
        clauses = clauses[:12]

    rendered: list[str] = []
    if auto_filtered and not follow_up:
        kb_total = len(md_stripped) / 1024.0
        rendered.append(
            f"*(Auto-filtered ~{kb_total:.1f} KB reference skill using the current request. "
            "Pass specific entry names or heading terms in `query` for other sections.)*"
        )
    elif follow_up:
        rendered.append(
            "*(Follow-up excerpt — overview, table of contents, compact sections, and entry "
            "directory were included in the earlier excerpt above.)*"
        )

    if not follow_up:
        toc_lines = ["### Table of contents"]
        for h, b in sections:
            kb = max(0.1, (len(h) + len(b)) / 1024.0)
            toc_lines.append(f"- {h.lstrip('# ').strip()} (~{kb:.1f} KB)")
        if preamble:
            rendered.append(preamble)
        rendered.append("\n".join(toc_lines))

    q_toks = set(_tokenize(query))
    matched_any_section = False
    skipped_compact: list[tuple[str, str]] = []
    for h, b in sections:
        sec_len = len(h) + len(b)
        compact_cap = (
            _GLOBAL_RULE_SECTION_CHARS
            if _is_global_constraint_heading(h)
            else _COMPACT_SECTION_CHARS
        )
        if sec_len <= compact_cap:
            if not follow_up:
                rendered.append(f"{h}\n\n{b}" if b else h)
            elif q_toks & set(_tokenize(h)):
                rendered.append(f"{h}\n\n{b}" if b else h)
                matched_any_section = True
            else:
                skipped_compact.append((h, b))
            continue

        cat_out, cat_hits = _filter_catalog_section(
            h, b, query, clauses, include_directory=not follow_up,
        )
        if cat_out:
            rendered.append(cat_out)
            if cat_hits > 0:
                matched_any_section = True
            continue

        prose_out, prose_hits = _filter_prose_section(h, b, query)
        if prose_hits > 0:
            rendered.append(prose_out)
            matched_any_section = True
            continue

        if q_toks & set(_tokenize(h)):
            snippet = b[:_MAX_FILTERED_SECTION_CHARS]
            if len(b) > _MAX_FILTERED_SECTION_CHARS:
                snippet += "\n\n*(truncated — pass a narrower `query` for specific subsections)*"
            rendered.append(f"{h}\n\n{snippet}")
            matched_any_section = True
        elif not follow_up:
            rendered.append(
                f"{h}\n\n*(Omitted ~{sec_len / 1024:.1f} KB section — did not match `{query}`; "
                "pass terms from this heading in `query` to read it.)*"
            )

    if follow_up and not matched_any_section:
        for h, b in skipped_compact:
            if q_toks & set(_tokenize(b)):
                rendered.append(f"{h}\n\n{b}" if b else h)
                matched_any_section = True

    filtered = "\n\n".join(rendered).strip()
    if len(filtered) >= int(len(md_stripped) * 0.85):
        return None
    return filtered


def _hidden_labels(session) -> frozenset[str]:
    """Skills this session must not load:

    - `reading-files` where its libraries aren't installed
      (`ChatSession._reading_files_offered`);
    - `inline-pages` where the host did not declare `inline_visuals`
      (ENG-4904): nothing there draws inline charts or widgets.

    Hiding a skill from the prompt's list alone isn't enough: a recall by
    name, or a near-miss that resolves to it, would still load it."""
    from anton.core.llm.prompt_builder import INLINE_PAGES_SKILL, renders_chart_blocks

    hidden: set[str] = set()
    offered = getattr(session, "_reading_files_offered", None)
    if callable(offered) and not offered():
        hidden.add("reading-files")
    if not renders_chart_blocks(session):
        hidden.add(INLINE_PAGES_SKILL)
    return frozenset(hidden)


def _recall_marker(label: str) -> str:
    """Stable marker embedded in every FULL recall payload."""
    return f"# Skill recalled: `{label}`"


def _excerpt_marker(label: str, norm_query: str) -> str:
    """Marker for a filtered skill excerpt — distinct from `_recall_marker` so
    a filtered excerpt never blocks a later different-query or full recall."""
    return f"# Skill excerpt: `{label}` (query: {norm_query})"


_PROCEDURE_HEADER = "## Procedure (Stage 1 — declarative)"
_EXCERPT_HEADER = "## Procedure excerpt (filtered)"


def _format_skill_response(
    skill,
    *,
    warning: str = "",
    preface: str = "",
    filtered_body: str | None = None,
    norm_query: str = "",
) -> str:
    """Render the recall payload sent back to the LLM as a tool result."""
    parts: list[str] = []
    if warning:
        parts.append(warning.strip())
        parts.append("")
    if filtered_body is not None:
        parts.append(_excerpt_marker(skill.label, norm_query))
        parts.append(f"# Skill: {skill.name}")
        parts.append("")
        if skill.description:
            parts.append(skill.description)
            parts.append("")
        parts.append(_EXCERPT_HEADER)
        parts.append("")
        if preface:
            parts.append(preface)
            parts.append("")
        parts.append(filtered_body.strip())
        return "\n".join(parts)

    parts.append(_recall_marker(skill.label))
    parts.append(f"# Skill: {skill.name}")
    parts.append("")
    if skill.description:
        parts.append(skill.description)
        parts.append("")
    parts.append(_PROCEDURE_HEADER)
    parts.append("")
    if preface:
        parts.append(preface)
        parts.append("")
    parts.append(skill.declarative_md.strip())
    return "\n".join(parts)


def _already_in_history(session, label: str) -> bool:
    """True if a prior FULL recall of `label` is still visible in the history."""
    history = getattr(session, "history", None)
    if not isinstance(history, list):
        return False
    marker = _recall_marker(label)
    try:
        import json as _json

        for m in history:
            text = (
                m
                if isinstance(m, str)
                else _json.dumps(m, default=str, ensure_ascii=False)
            )
            if marker in text and _PROCEDURE_HEADER in text:
                return True
        return False
    except Exception:  # noqa: BLE001 - never let the guard break a recall
        return False


def _excerpt_already_in_history(session, label: str, norm_query: str) -> bool:
    """True if the exact same filtered excerpt `(label, norm_query)` is still in history."""
    history = getattr(session, "history", None)
    if not isinstance(history, list) or not norm_query:
        return False
    marker = _excerpt_marker(label, norm_query)
    try:
        import json as _json

        for m in history:
            text = (
                m
                if isinstance(m, str)
                else _json.dumps(m, default=str, ensure_ascii=False)
            )
            if marker in text and _EXCERPT_HEADER in text:
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


def _any_excerpt_in_history(session, label: str) -> bool:
    """True if any prior filtered excerpt of `label` is still visible in history."""
    history = getattr(session, "history", None)
    if not isinstance(history, list):
        return False
    prefix = f"# Skill excerpt: `{label}` ("
    try:
        import json as _json

        for m in history:
            text = (
                m
                if isinstance(m, str)
                else _json.dumps(m, default=str, ensure_ascii=False)
            )
            if prefix in text and _EXCERPT_HEADER in text:
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


def _derive_auto_query(session) -> str:
    """Extract a fallback search query from the latest real user message(s) in history."""
    history = getattr(session, "history", None)
    if not isinstance(history, list):
        return ""
    user_texts: list[str] = []
    for msg in reversed(history):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        text = ""
        if isinstance(content, str):
            raw = content.strip()
            if raw and not raw.startswith(_INTERNAL_NOTE_PREFIXES):
                text = strip_user_stamp(raw).strip()
        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                raw = (block.get("text") or "").strip()
                if not raw or raw.startswith(_INTERNAL_NOTE_PREFIXES):
                    continue
                cleaned = strip_user_stamp(raw).strip()
                if cleaned:
                    parts.append(cleaned)
            if parts:
                text = " ".join(parts)
        if text:
            user_texts.append(text)
            if len(" ".join(user_texts)) >= 80 or len(user_texts) >= 2:
                break
    if not user_texts:
        return ""
    combined = " ".join(user_texts)
    return " ".join(combined.split())[:_MAX_AUTO_QUERY_CHARS]


def _for_surface(session: "ChatSession", skill):
    """(`skill` as this session should read it, preface). Where the user cannot
    open a backend the session starts, the backend skill loses its
    `launch_backend` steps; a customized copy the cut no longer fits keeps its
    text and gets a preface saying the same."""
    from anton.core.artifacts.backend_launcher import app_backends_reachable
    from anton.core.tools.published_apps_skill import (
        BACKEND_SKILL_LABEL,
        PUBLISHED_APPS_BACKEND_PREFACE,
        published_apps_backend_skill,
    )

    skill = _with_session_hosts(session, skill)
    if skill.label != BACKEND_SKILL_LABEL or app_backends_reachable(session):
        return skill, ""
    try:
        body = published_apps_backend_skill(skill.declarative_md)
    except ValueError:
        return skill, PUBLISHED_APPS_BACKEND_PREFACE
    return dataclasses.replace(skill, declarative_md=body), ""


def _with_session_hosts(session, skill):
    """The text anton ships for a skill with the session's preview hosts filled in; any other text as written."""
    from anton.core.artifacts.preview_policy import fill_hosts, preview_policy_of

    root = getattr(getattr(session, "_skill_store", None), "builtin_root", None)
    if root is None or skill.declarative_md != _shipped_body(str(root), skill.label):
        return skill
    # Static hosts for both skills: a hand-built page, fullstack frontend included, is checked against them.
    return dataclasses.replace(skill, declarative_md=fill_hosts(skill.declarative_md, preview_policy_of(session)))


@functools.lru_cache(maxsize=64)
def _shipped_body(builtin_root: str, label: str) -> str | None:
    """The body of the built-in skill `label` under anton's own root, or None when there is none."""
    from pathlib import Path

    from anton.core.tools.skill_format import parse_skill_dir

    if not label or "/" in label or "\\" in label or label.startswith("."):
        return None
    parsed = parse_skill_dir(Path(builtin_root) / label)
    return parsed.instructions if parsed is not None else None


def _recall_one(
    session: "ChatSession",
    store,
    hidden: frozenset[str],
    label_in: str,
    query: str,
    *,
    full: bool = False,
) -> tuple[bool, str]:
    """Resolve and render one skill label. Returns (served_ok, text)."""
    from anton.core.memory.skills import slugify

    skill = None if slugify(label_in) in hidden else store.load(label_in)
    if skill is not None and skill.label in hidden:
        skill = None
    warning = ""
    if skill is None:
        closest = store.closest_match(label_in, exclude=hidden)
        if closest is None:
            available = [s["label"] for s in store.list_summaries() if s["label"] not in hidden]
            if not available:
                return (
                    False,
                    f"NO MATCH: no skill named '{label_in}', and the procedural "
                    f"memory is empty. Proceed without a recalled procedure.",
                )
            return (
                False,
                f"NO MATCH: no skill named '{label_in}'. Available skills: "
                f"{', '.join(available)}.",
            )
        skill = store.load(closest)
        if skill is None:
            return (
                False,
                f"NO MATCH: '{label_in}' was not found and the closest "
                f"candidate '{closest}' could not be loaded.",
            )
        warning = (
            f"⚠ No skill named '{label_in}'. Returning the closest match: "
            f"'{skill.label}'. If that's not what you wanted, ignore the "
            f"procedure below and proceed without a recalled skill."
        )

    register_bundle = getattr(session, "_register_tool_bundle", None)
    if callable(register_bundle):
        register_bundle(skill.label)

    from anton.core.backends.tool_bridge import in_code_mode_bridge

    via_bridge = in_code_mode_bridge()

    if not via_bridge and _already_in_history(session, skill.label):
        return (
            True,
            f"Skill '{skill.label}' was already recalled in this conversation "
            "— its full procedure is in your context above, under the "
            f"'# Skill: {skill.name}' heading, and still applies. Not "
            "re-sending the body.",
        )

    skill, surface_preface = _for_surface(session, skill)

    norm_query = " ".join(query.strip().lower().split()) if query else ""
    filtered_body: str | None = None
    skill_len = len(skill.declarative_md.strip())
    is_large = skill_len > _LARGE_SKILL_CHARS
    # Code Mode (`via_bridge`) keeps full skills in scratchpad Python RAM rather than
    # LLM chat history; direct calls cap blind full=True dumps on >32 KB catalogs.
    allow_full = full and (via_bridge or skill_len <= _MAX_FULL_SKILL_CHARS)
    if not allow_full:
        if norm_query:
            follow_up = False if via_bridge else _any_excerpt_in_history(session, skill.label)
            filtered_body = _filter_skill_markdown(
                skill.declarative_md, query, follow_up=follow_up,
            )
        elif is_large:
            auto_query = _derive_auto_query(session)
            if auto_query:
                norm_query = "auto:" + " ".join(auto_query.lower().split())[:120]
                follow_up = False if via_bridge else _any_excerpt_in_history(session, skill.label)
                filtered_body = _filter_skill_markdown(
                    skill.declarative_md,
                    auto_query,
                    auto_filtered=True,
                    follow_up=follow_up,
                )

    if (
        not via_bridge
        and filtered_body is not None
        and _excerpt_already_in_history(session, skill.label, norm_query)
    ):
        return (
            True,
            f"Skill '{skill.label}' excerpt for query '{query.strip() or 'current request'}' is already "
            "in your context above. Pass a different `query` with specific entry names or heading "
            "terms for other sections.",
        )

    store.increment_recommended(skill.label, stage=1)

    if via_bridge:
        recorder = getattr(session, "_record_bridge_skill_recall", None)
        if callable(recorder):
            recorder(skill.label, full=(filtered_body is None))

    preface = (
        DEPLOYMENT_PRODUCT_SKILL_PREFACE
        if skill.label == "cowork-product"
        and getattr(session, "_deployment_identity", None) is not None
        else surface_preface
    )

    return (
        True,
        _format_skill_response(
            skill,
            warning=warning,
            preface=preface,
            filtered_body=filtered_body,
            norm_query=norm_query,
        ),
    )


async def handle_recall_skill(
    session: "ChatSession", tc_input: dict
) -> "str | ToolOutcome":
    """Look up one or more skills by label and return their declarative procedure.

    Verdicts (ENG-2248):
    * `ok=True`  — at least one procedure (or excerpt/stub) was returned.
    * `ok=False` — the call could not be served at all: no label, or no store.
    * `ok=None`  — the NO MATCH family, left unmigrated ON PURPOSE.
    """
    label_in = (tc_input.get("label") or "").strip()
    extra_raw = tc_input.get("labels")
    extra_labels: list[str] = []
    if isinstance(extra_raw, list):
        for item in extra_raw:
            if isinstance(item, str) and item.strip():
                extra_labels.append(item.strip())

    requested: list[str] = []
    if label_in:
        requested.append(label_in)
    for item in extra_labels:
        if item not in requested:
            requested.append(item)

    if not requested:
        return ToolOutcome(
            content=(
                "ERROR: recall_skill requires a non-empty 'label' parameter. "
                "Pick one from the procedural memory list in your system prompt."
            ),
            ok=False,
            reason="missing_name",
        )

    store = getattr(session, "_skill_store", None)
    if store is None:
        return ToolOutcome(
            content=(
                "ERROR: no skill store is wired into this session. "
                "Procedural memory is unavailable right now."
            ),
            ok=False,
            reason="store_unavailable",
        )

    query = tc_input.get("query")
    query_str = query.strip() if isinstance(query, str) else ""
    full = bool(tc_input.get("full", False))
    hidden = _hidden_labels(session)

    if len(requested) == 1:
        served, text = _recall_one(session, store, hidden, requested[0], query_str, full=full)
        return ToolOutcome(content=text, ok=True) if served else text

    served_any = False
    chunks: list[str] = []
    for req in requested:
        served, text = _recall_one(session, store, hidden, req, query_str, full=full)
        served_any = served_any or served
        chunks.append(text)
    combined = "\n\n---\n\n".join(chunks)
    return ToolOutcome(content=combined, ok=True) if served_any else combined


RECALL_SKILL_TOOL = ToolDef(
    name="recall_skill",
    description=_DESCRIPTION,
    input_schema=_INPUT_SCHEMA,
    handler=handle_recall_skill,
)


__all__ = ["RECALL_SKILL_TOOL", "handle_recall_skill"]
