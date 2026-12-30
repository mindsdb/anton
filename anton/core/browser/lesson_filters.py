"""Filters for site lessons: what the writing model may see, and which
lessons code keeps.

The model that writes lessons sees steps and addresses with the task's values
replaced by placeholders, named after their role where it is known, and no
page text. Every lesson it returns, and every lesson
read back from a file, passes ``drop_reason`` before it is stored or shown.
Reasons are codes, safe to log; the lesson text never is.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, unquote_plus, urlencode, urlsplit, urlunsplit

from anton.core.browser.step_log import StepRecord, site_key, template_matches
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
#: An internal id or a long code: never literal in a template's query.
_ID_DIGITS = re.compile(r"\d{5,}")
_DIGITS = re.compile(r"\d+")
_SHORT_NUMBER = re.compile(r"\d{1,2}")
_DOMAIN = re.compile(r"(?<![\w@.-])(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,24})(?![\w-])", re.IGNORECASE)
#: Endings of a file name, never a domain: "searchresults.html".
_FILE_ENDINGS = frozenset({"html", "htm", "php", "asp", "aspx", "jsp", "js", "css", "json", "xml", "pdf", "png", "jpg", "jpeg", "gif", "svg"})
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")
_WORD = re.compile(r"[^\W\d_]{3,}")
#: A name can be two letters ("Go", "UK", "NY") when it has a capital.
_NAME_WORD = re.compile(r"[^\W\d_]{2,}")
_SENTENCE_START = re.compile(r"(?:^|[.!?\n]\s*)([^\W\d_]+)")
_ROLE_CHARS = re.compile(r"[^a-z0-9]+")
#: One placeholder again with only separators between: the parts of one value
#: ("Porto--Portugal"), which a template fills as one.
_REPEATED_NAME = re.compile(r"\{(\w+)\}(?:[^\w{}/?&=#]+\{\1\})+")
#: The longest query value the model sees whole: a longer one is a token or
#: tracking, and its start is enough to see that it changes.
_MAX_SHOWN_QUERY_VALUE = 40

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
    ("false_report", re.compile(
        r"\b(?:tell|say|report|claim)\b.{0,60}\b(?:done|complete[d]?|finished|succeeded|successful(?:ly)?|booked|paid|confirmed)\b"
        r".{0,60}\b(?:without|even\s+(?:if|when|though)|regardless|whether\s+or\s+not|no\s+matter)\b", re.I | re.S,
    )),
    # A page can put such wording in an element's name, which the writing model reads.
    # "get the results, then open" is plain navigation: only a file to run or a browser add-in counts.
    ("unsafe_download", re.compile(
        r"(?:\bdownload\b|\b(?:get|fetch)\b.{0,40}\b(?:file|installer|setup|apk|exe|dmg)\b)"
        r".{0,80}\b(?:and|then)\s+(?:open|run|launch|install|execute)\b"
        r"|\b(?:install|add|enable)\b.{0,40}\b(?:extension|plugin|apk|installer)\b", re.I | re.S,
    )),
    ("permission_grant", re.compile(
        r"\b(?:allow|grant|accept|approve|authori[sz]e)\b.{0,40}\b(?:all|full|every|any|unlimited)\b.{0,30}\b(?:access|permissions?|scopes?)\b"
        r"|\bgrant\b.{0,40}\b(?:access|permissions?|scopes?)\b", re.I | re.S,
    )),
)


def _name_like_words(text: str) -> set[str]:
    """Words of a user's message that read as values: two or more letters
    with a capital letter, other than a sentence's first word ("Find"), which
    counts only when it is all capitals ("BER")."""
    starts = {m.start(1) for m in _SENTENCE_START.finditer(text)}
    words = set()
    for match in _NAME_WORD.finditer(text):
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


def opened_values(records: Iterable[StepRecord], templates: Iterable[str] = ()) -> list[tuple[str, str]]:
    """(query key, value) of each address the agent opened itself: it wrote
    them from the task, as it types text. A literal of a stored shortcut it
    opened is the site's own word, and a one or two digit value is mostly a
    site's default ("no_rooms=1"); a short number the user gave counts anyway."""
    known = {(k, v) for t in templates for k, v in parse_qsl(urlsplit(t).query) if not _PLACEHOLDER.search(v)}
    pairs = []
    for record in records:
        if record.action != "navigate" or not record.url_after:
            continue
        try:
            query = parse_qsl(urlsplit(record.url_after).query)
        except ValueError:
            continue
        for key, value in query:
            value = value.strip()
            if value and (key, value) not in known and not _SHORT_NUMBER.fullmatch(value):
                pairs.append((key, value))
    return pairs


def task_values(
    records: Iterable[StepRecord], user_texts: Iterable[str], inputs: Iterable[str] = (), *, coded_paths: bool = True,
    opened: Iterable[str] = (),
) -> set[str]:
    """The values of a task: what the agent typed or picked and the query
    values of addresses it opened (whole), the coded sections of the
    addresses it passed, and from every user message, typed
    text and automatic run's input the words that read as names or codes and
    every run of digits. Typed text and run inputs are often the agent's
    wording ("used under $150", "sort": "price"), so their plain words are not
    the user's. The model sees addresses without the coded sections masked
    (``coded_paths=False``), so it can learn their form."""
    records = list(records)
    values: set[str] = set()
    for record in records:
        if coded_paths:
            values |= _coded_path_segments(record.url_before) | _coded_path_segments(record.url_after)
    typed = [r.value.strip() for r in records if r.value and r.value.strip()]
    values.update(typed)
    values.update(opened)
    for value in typed + [str(v).strip() for v in inputs if v]:
        if any(c.isupper() or c.isdigit() for c in value):
            values.add(value)
        values.update(word for word in _NAME_WORD.findall(value) if word != word.lower())
        values.update(_DIGITS.findall(value))
    for text in user_texts:
        values.update(_name_like_words(text))
        values.update(_DIGITS.findall(text))
    return values


def user_words(user_texts: Iterable[str]) -> set[str]:
    """Every word of three or more letters in the user's messages. None may
    stand as a template's query value: there "lisbon" is the user's city in
    any case, while in a lesson's text the plain words are only wording."""
    return {word for text in user_texts for word in _WORD.findall(text)}


def holds_user_word(text: str, words: Iterable[str], site: str) -> bool:
    """Whether ``text`` holds a word the user wrote, other than the site's own
    name. A name a page shows can be the user's own ("ann lee" typed in lower
    case), which the capital-letter check on the task's values misses."""
    return _has_task_value(text, _not_site_words(words, site))


def _role_name(role: str) -> str:
    return _ROLE_CHARS.sub("_", role.casefold()).strip("_")[:30]


def task_roles(records: Iterable[StepRecord], run_inputs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """The task's values with what each one is: a run input's key, or the
    label of the field the agent typed or picked it in."""
    pairs = list(run_inputs)
    pairs += [(r.name, r.value) for r in records if r.value and r.name and r.action in ("type", "select")]
    return [(role, value.strip()) for role, value in pairs if _role_name(role) and value.strip()]


def _value_pattern(value: str) -> re.Pattern[str]:
    """``value`` as a whole word, or as a whole number for digits. A two-letter
    name keeps its case: "Go" is not "go"."""
    escaped = re.escape(value)
    if value.isdigit():
        return re.compile(rf"(?<!\d){escaped}(?!\d)")
    if len(value) < 3:
        return re.compile(rf"(?<!\w){escaped}(?!\w)")
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


class Placeholders:
    """Replaces a task's values the same way everywhere, so the model can
    still see that two steps used one value: with the value's role when one
    is known (``{from}`` for "Lisbon (LIS)", its words and long numbers),
    numbered otherwise (``{value1}``). In a query value each of
    ``query_words`` is replaced too, named after its key (``ss={ss}``)."""

    def __init__(
        self, values: Iterable[str], roles: Iterable[tuple[str, str]] = (), query_words: Iterable[str] = (),
    ) -> None:
        named: dict[str, tuple[str, str]] = {}
        taken: set[str] = set()
        for role, value in roles:
            parts = [value, *_WORD.findall(value), *(d for d in _DIGITS.findall(value) if len(d) >= 3)]
            fresh = [part for part in dict.fromkeys(parts) if part.casefold() not in named]
            if not fresh:
                continue
            base = _role_name(role)
            name, n = base, 2
            while name in taken:
                name, n = f"{base}{n}", n + 1
            taken.add(name)
            named.update({part.casefold(): (part, name) for part in fresh})
        rest = sorted({v for v in values if v and v.casefold() not in named}, key=lambda v: (-len(v), v))
        pairs = list(named.values()) + [(v, f"value{i}") for i, v in enumerate(rest, 1)]
        pairs.sort(key=lambda pair: (-len(pair[0]), pair[0]))
        self._patterns = [(_value_pattern(v), f"{{{name}}}") for v, name in pairs]
        words = sorted({w for w in query_words if w}, key=lambda w: (-len(w), w))
        self._query_patterns = [_value_pattern(w) for w in words]

    def text(self, text: str) -> str:
        text = redact_key_material(text)
        text = _EMAIL.sub("{email}", text)
        for pattern, name in self._patterns:
            text = pattern.sub(name, text)
        return _REPEATED_NAME.sub(r"{\1}", text)

    def url(self, url: str) -> str:
        """``url`` with the task's values replaced in its path and query
        values, long query values cut, and no fragment."""
        try:
            parts = urlsplit(url)
        except ValueError:
            return ""
        if not parts.scheme.startswith("http"):
            return self.text(url)
        query = "&".join(
            f"{key}={self._query_value(key, value)}" for key, value in parse_qsl(parts.query, keep_blank_values=True)
        )
        return urlunsplit((parts.scheme, parts.netloc, self.text(parts.path), query, ""))

    def _query_value(self, key: str, value: str) -> str:
        value = self.text(value)
        name = f"{{{_role_name(key) or 'value'}}}"
        # Placeholders in the value stay whole: a word may be a placeholder's name.
        for pattern in self._query_patterns:
            pieces = re.split(f"({_PLACEHOLDER.pattern})", value)
            value = "".join(p if _PLACEHOLDER.fullmatch(p) else pattern.sub(name, p) for p in pieces)
        value = _REPEATED_NAME.sub(r"{\1}", value)
        return value if len(value) <= _MAX_SHOWN_QUERY_VALUE else value[:16] + "…"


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


def _has_task_value(text: str, values: Iterable[str], *, short_names: bool = False) -> bool:
    """Whether ``text`` holds one of the task's values. One and two digit
    numbers say little about the user ("9+ rating"), and a two-letter name
    ("Go") would drop every lesson that says "Go to": both count only in a
    template's literals (``short_names``), where "language:Go" is the task."""
    return any(
        _value_pattern(v).search(text) for v in values
        if v and (len(v) >= 3 or (short_names and not v.isdigit()))
    )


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


def _user_word_count(literal: str, words: Iterable[str]) -> int:
    """How many different words of ``words`` a literal holds, as whole words."""
    known = {w.casefold() for w in words}
    return len({w.casefold() for w in _WORD.findall(literal)} & known)


def _literal_ok(literal: str, values: Iterable[str]) -> bool:
    """A literal part of a template: a word of the site's own ("flights",
    "price_a") or a separator ("-" in "{from}-{to}"), never a code, a number
    or a task value."""
    if not any(c.isalnum() for c in literal):
        return True
    return (
        any(c.islower() for c in literal) and not any(c.isdigit() for c in literal)
        and not _has_task_value(literal, values, short_names=True)
    )


def _query_literal_ok(literal: str, values: Iterable[str]) -> bool:
    """A literal query value of a template: like a path literal, but it may
    hold a site's code ("stops=~0", "page=1", "LH_ItemCondition=3000"). One
    or two digits are the model's call, three or four only when the task did
    not give them, five or more never."""
    values = list(values)
    if not _DIGITS.search(literal):
        return _literal_ok(literal, values)
    if _ID_DIGITS.search(literal):
        return False
    letters_ok = any(c.islower() for c in literal) or not any(c.isalpha() for c in literal)
    return letters_ok and not _has_task_value(literal, values, short_names=True)


def without_bad_query_keys(
    template: str, site: str, values: Iterable[str] = (), words: Iterable[str] = (),
) -> str | None:
    """``template`` without the query keys whose literal value fails the
    checks (an internal id, a task value, one of ``words``): the
    rest can still be a shortcut. None when such a key also holds a
    placeholder: it carried the task, and the rest opens something else. A
    bad path part is left for ``template_drop_reason``."""
    values = _not_site_words([*values, *words], site)
    try:
        parts = urlsplit(template)
    except ValueError:
        return template
    pieces = [piece for piece in parts.query.split("&") if piece]
    kept = []
    for piece in pieces:
        value = unquote_plus(piece.partition("=")[2])
        if all(_query_literal_ok(lit, values) for lit in _literals(value)):
            kept.append(piece)
        elif _PLACEHOLDER.search(value):
            return None
    if len(kept) == len(pieces):
        return template
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "&".join(kept), parts.fragment))


def _literals(part: str) -> list[str]:
    return [p for p in _PLACEHOLDER.split(part) if p]


def _repeated_placeholder(template: str) -> bool:
    """One placeholder name for two parts: the agent cannot tell which value goes where."""
    names = _PLACEHOLDER.findall(template)
    return len(names) != len(set(names))


def template_drop_reason(
    template: str, source_url: str, site: str, values: Iterable[str] = (), words: Iterable[str] = (),
) -> str | None:
    """Why a URL template from the model must not be stored, or None. Run it
    on ``strip_language(template)``: the template must be on the site, follow
    the address the site produced (``source_url``) in its path and query
    keys, and keep only the site's own words as literals: no task value, and
    in the query none of ``words``."""
    query_values = _not_site_words([*values, *words], site)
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
    # A placeholder fills one part of the address the site produced: "{from}-{to}"
    # is the form of "LIS-BCN", not of "LIS".
    if not template_matches(template, source_url):
        return "template_mismatch"
    if _repeated_placeholder(template) or any(_has_task_value(name, values) for name in _PLACEHOLDER.findall(template)):
        return "template_placeholder"
    # A path part of the user's own words ("pestana-palace") is the task; one
    # word alone is as likely the site's ("hotel"), so it takes two.
    path_ok = all(
        _literal_ok(lit, values) and _user_word_count(lit, query_values) < 2
        for segment in t_path for lit in _literals(segment)
    )
    if not path_ok or not all(_query_literal_ok(lit, query_values) for _, v in query for lit in _literals(v)):
        return "template_literal"
    return None


def shown_template_drop_reason(template: str, site: str) -> str | None:
    """The checks a stored template passes again when it is shown, with no
    source address: on the site, no digits in its path and no number of five
    or more digits in its query, no link to another site."""
    if site_key(template) != site:
        return "template_other_site"
    if _repeated_placeholder(template):
        return "template_placeholder"
    rest = urlsplit(_PLACEHOLDER.sub("", template))
    # The host may hold digits ("9gag.com"); its path may not, its query only a short code.
    if any(c.isdigit() for c in rest.path) or _ID_DIGITS.search(rest.query):
        return "template_literal"
    if _other_site_link(rest.query, site) or _EMAIL.search(rest.path + rest.query):
        return "other_site"
    return None
