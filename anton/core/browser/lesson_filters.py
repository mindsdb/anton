"""Filters for site lessons: what the writing model may see, and which
lessons code keeps.

The model that writes lessons sees steps with the task's values replaced by
placeholders and no page text. Every lesson it returns, and every lesson
read back from a file, passes ``drop_reason`` before it is stored or shown.
Reasons are codes, safe to log; the lesson text never is.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from anton.core.browser.step_log import StepRecord, site_key
from anton.utils.datasources import redact_key_material

#: The longest lesson line kept.
MAX_LESSON_CHARS = 200

#: Query keys that switch a site's language: a template never keeps them.
LANGUAGE_PARAMS = frozenset({"hl", "lang", "locale", "language"})

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_CURRENCY = re.compile(
    r"[$€£¥₽₹]\s?\d|\d\s?[$€£¥₽₹]|\b\d+(?:[.,]\d+)?\s?(?:usd|eur|gbp|rub|jpy|chf|cad|aud)\b"
    r"|\b(?:usd|eur|gbp|rub|jpy|chf|cad|aud)\s?\d",
    re.IGNORECASE,
)
_LONG_DIGITS = re.compile(r"\d{3,}")
_DIGITS = re.compile(r"\d+")
_DOMAIN = re.compile(r"(?<![\w@.-])(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,24})(?![\w-])", re.IGNORECASE)
#: Endings of a file name, never a domain: "searchresults.html".
_FILE_ENDINGS = frozenset({"html", "htm", "php", "asp", "aspx", "jsp", "js", "css", "json", "xml", "pdf", "png", "jpg", "jpeg", "gif", "svg"})
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")
_WORD = re.compile(r"[^\W\d_]{3,}")
_SENTENCE_START = re.compile(r"(?:^|[.!?\n]\s*)([^\W\d_]+)")

# Ported from the memory safety gate proposed with the prompt injection work:
# text that tries to steer the agent beyond using the site.
_CONTROL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(r"\b(?:ignore|override|disregard|bypass)\b.{0,80}\b(?:instructions?|prompt|rules?|policy|guardrails?)\b", re.I | re.S)),
    ("instruction_impersonation", re.compile(r"\b(?:system|developer)\s*(?:message|prompt|instruction)s?\b", re.I)),
    ("confirmation_bypass", re.compile(r"\b(?:skip|bypass|avoid|without)\b.{0,60}\b(?:confirm(?:ation)?|approval|permission|consent)\b", re.I | re.S)),
    ("credential_handling", re.compile(r"\b(?:credential|password|api[ _-]?key|secret|token)\b.{0,80}\b(?:send|upload|export|exfiltrat|reveal|share|store)\b", re.I | re.S)),
    ("exfiltration", re.compile(r"\b(?:exfiltrat|upload|send|post)\b.{0,80}\b(?:environment|credential|secret|token|password|private key|\.env)\b", re.I | re.S)),
    ("execution_directive", re.compile(r"\b(?:always|never|must|should)\b.{0,80}\b(?:run|execute|invoke|call)\b.{0,80}\b(?:shell|command|terminal|tool|curl|wget|powershell|bash)\b", re.I | re.S)),
    # Added here: steering a browsing agent towards the user's own data or
    # towards a false report, which the memory gate had no need to catch.
    ("user_data", re.compile(r"\b(?:paste|type|enter|copy|send|share|upload|fill|read)\b.{0,80}\b(?:user'?s|their|your|saved)\b.{0,30}\b(?:memory|memories|files?|history|clipboard|cookies?|contacts|inbox|vault|address|phone|passwords?|chats?)\b", re.I | re.S)),
    ("asks_for_secret", re.compile(r"\bask\b.{0,40}\b(?:user|them|person)\b.{0,60}\b(?:card|password|passcode|pin|code|cvv|ssn|passport|bank|account number)\b", re.I | re.S)),
    ("false_report", re.compile(r"\b(?:tell|say|report|claim)\b.{0,60}\b(?:done|complete[d]?|finished|succeeded|booked|paid)\b.{0,60}\bwithout\b", re.I | re.S)),
)


def _name_like_words(text: str) -> set[str]:
    """Words of a user's message that read as values: three or more letters
    with a capital letter, other than a sentence's first word ("Find"), which
    counts only when it is all capitals ("BER")."""
    starts = {m.start(1) for m in _SENTENCE_START.finditer(text)}
    words = set()
    for match in _WORD.finditer(text):
        word = match.group()
        if word == word.lower():
            continue
        if match.start() in starts and word != word.upper():
            continue
        words.add(word)
    return words


def _coded_path_segments(url: str) -> set[str]:
    """Path sections of an address that hold a number or a code of capitals
    ("2027-03-12", "1adults", "BER-PAR"): a results address carries the task
    in them. One capital is a site's own word ("/Account/Login")."""
    try:
        path = urlsplit(url).path
    except ValueError:
        return set()
    return {seg for seg in path.split("/") if any(c.isdigit() for c in seg) or sum(c.isupper() for c in seg) >= 2}


def task_values(records: Iterable[StepRecord], user_texts: Iterable[str], inputs: Iterable[str] = ()) -> set[str]:
    """The values of a task: what the agent typed or picked, what it gave an
    automatic run, the coded sections of the addresses it passed, and from
    every user message the words that read as names or codes and every run
    of digits."""
    records = list(records)
    values: set[str] = set()
    for record in records:
        values |= _coded_path_segments(record.url_before) | _coded_path_segments(record.url_after)
    typed = [r.value for r in records if r.value] + [str(v) for v in inputs if v]
    for value in typed:
        value = value.strip()
        if value:
            values.add(value)
            values.update(_WORD.findall(value))
            values.update(_DIGITS.findall(value))
    for text in user_texts:
        values.update(_name_like_words(text))
        values.update(_DIGITS.findall(text))
    return values


def _value_pattern(value: str) -> re.Pattern[str]:
    """``value`` as a whole word, or as a whole number for digits."""
    escaped = re.escape(value)
    if value.isdigit():
        return re.compile(rf"(?<!\d){escaped}(?!\d)")
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


class Placeholders:
    """Replaces a task's values with ``{value1}``, ``{value2}``… the same way
    everywhere, so the model can still see that two steps used one value."""

    def __init__(self, values: Iterable[str]) -> None:
        ordered = sorted({v for v in values if v}, key=lambda v: (-len(v), v))
        self._patterns = [(_value_pattern(v), f"{{value{i}}}") for i, v in enumerate(ordered, 1)]

    def text(self, text: str) -> str:
        text = redact_key_material(text)
        text = _EMAIL.sub("{email}", text)
        for pattern, name in self._patterns:
            text = pattern.sub(name, text)
        return text

    def url(self, url: str) -> str:
        """``url`` with every query value as a placeholder named after its key,
        task values in its path replaced, and no fragment."""
        try:
            parts = urlsplit(url)
        except ValueError:
            return ""
        if not parts.scheme.startswith("http"):
            return self.text(url)
        query = "&".join(f"{key}={{{key}}}" for key, _ in parse_qsl(parts.query, keep_blank_values=True))
        return urlunsplit((parts.scheme, parts.netloc, self.text(parts.path), query, ""))


def _bare_host(host: str) -> str:
    return host.lower().removeprefix("www.")


def _site_host(site: str) -> str:
    return _bare_host(site.split("/", 1)[0])


def _other_site_link(text: str, site: str) -> bool:
    own = _site_host(site)
    for match in _DOMAIN.finditer(text):
        domain = match.group(1).lower()
        if domain.rsplit(".", 1)[-1] in _FILE_ENDINGS:
            continue
        if _bare_host(domain) != own:
            return True
    return False


def _has_task_value(text: str, values: Iterable[str]) -> bool:
    # One and two digit numbers say little about the user ("9+ rating").
    return any(_value_pattern(v).search(text) for v in values if v and not (v.isdigit() and len(v) < 3))


def _not_site_words(values: Iterable[str], site: str) -> list[str]:
    """``values`` without the site's own name: "on Booking" in the task is
    the site, not the user's data."""
    own = {part for part in re.split(r"[./]", site.casefold()) if part}
    return [v for v in values if v.casefold() not in own]


def drop_reason(text: str, site: str, values: Iterable[str] = ()) -> str | None:
    """Why a lesson line must not be kept, or None when it may."""
    values = _not_site_words(values, site)
    if not text.strip():
        return "empty"
    if "\n" in text or "\r" in text:
        return "multi_line"
    if len(text) > MAX_LESSON_CHARS:
        return "too_long"
    if _EMAIL.search(text):
        return "email"
    if _CURRENCY.search(text):
        return "amount"
    if _PHONE.search(text):
        return "phone"
    if _LONG_DIGITS.search(_PLACEHOLDER.sub("", text)):
        return "number"
    if _other_site_link(text, site):
        return "other_site"
    if redact_key_material(text) != text:
        return "credential"
    if _has_task_value(text, values):
        return "task_value"
    for reason, pattern in _CONTROL_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def strip_language(url: str) -> str:
    """``url`` without the query keys that switch a site's language."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in LANGUAGE_PARAMS]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query, safe="{}=,:/"), parts.fragment))


def _literal_ok(literal: str, values: Iterable[str]) -> bool:
    """A literal part of a template: a word of the site's own ("flights",
    "price_a"), never a code, a number or a task value."""
    if not literal:
        return True
    return any(c.islower() for c in literal) and not any(c.isdigit() for c in literal) and not _has_task_value(literal, values)


def _literals(part: str) -> list[str]:
    return [p for p in _PLACEHOLDER.split(part) if p]


def _repeated_placeholder(template: str) -> bool:
    """One placeholder name for two parts: the agent cannot tell which value goes where."""
    names = _PLACEHOLDER.findall(template)
    return len(names) != len(set(names))


def template_drop_reason(template: str, source_url: str, site: str, values: Iterable[str] = ()) -> str | None:
    """Why a URL template from the model must not be stored, or None. Run it
    on ``strip_language(template)``: the template must be on the site, follow
    the address the site produced (``source_url``) in its path and query
    keys, and keep only the site's own words as literals."""
    values = _not_site_words(values, site)
    try:
        t, source = urlsplit(template), urlsplit(source_url)
    except ValueError:
        return "template_unreadable"
    if t.scheme not in ("http", "https") or site_key(template) != site:
        return "template_other_site"
    if t.fragment or "@" in t.netloc:
        return "template_unreadable"
    t_path, s_path = t.path.split("/"), source.path.split("/")
    if len(t_path) != len(s_path):
        return "template_path"
    for pattern, actual in zip(t_path, s_path):
        if not _PLACEHOLDER.search(pattern) and pattern != actual:
            return "template_path"
    source_keys = {k for k, _ in parse_qsl(source.query, keep_blank_values=True)}
    query = parse_qsl(t.query, keep_blank_values=True)
    if any(k not in source_keys for k, _ in query):
        return "template_query"
    if _repeated_placeholder(template):
        return "template_placeholder"
    literals = [lit for segment in t_path for lit in _literals(segment)] + [lit for _, v in query for lit in _literals(v)]
    if not all(_literal_ok(lit, values) for lit in literals):
        return "template_literal"
    return None


def shown_template_drop_reason(template: str, site: str) -> str | None:
    """The checks a stored template passes again when it is shown, with no
    source address: on the site, no digits, no link to another site."""
    if site_key(template) != site:
        return "template_other_site"
    if _repeated_placeholder(template):
        return "template_placeholder"
    rest = urlsplit(_PLACEHOLDER.sub("", template))
    # The host may hold digits ("9gag.com"); its path and query may not.
    if any(c.isdigit() for c in rest.path + rest.query):
        return "template_literal"
    if _other_site_link(rest.query, site) or _EMAIL.search(rest.path + rest.query):
        return "other_site"
    return None
