"""Which addresses change something when they are only opened, by what the
address itself says.

A plain `GET` reads, but some addresses act on one: a build's trigger, a
webhook, `sendMessage`, or an admin page's `?action=delete&_wpnonce=...`. The
check that reads a step's code, the scratchpad's guard, `web_fetch` and the
browser tool all ask this module, so none of them is a way around another.

It uses the standard library alone and runs on Python 3.9, since the
scratchpad may run another Python than anton's.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import parse_qsl, urlsplit

#: A method named in the address's last part, as `sendMessage` is, that changes something whatever the HTTP method.
_ACTING_NAME = re.compile(
    r"(send|post|delete|publish|trigger|cancel|approve|reject|ban|unban|kick|pin|unpin|forward|restart|invite|revoke|leave)[A-Z]\w*"
    r"|(send|delete|trigger|publish|unsubscribe|restart)"
)
#: The same bare words in any letter case, and the all-lowercase spellings a bot API takes (`/sendmessage`, `/Delete`).
_ACTING_WORD = re.compile(
    r"(send|delete|trigger|publish|unsubscribe|restart"
    r"|(send|delete|forward|pin|unpin|ban|unban|kick|approve)(chat)?"
    r"(message|messages|photo|video|audio|document|sticker|poll|invoice|contact|location|animation|voice|member|post|comment)s?)",
    re.I,
)
#: On an API's address, a method whose name starts with such a verb acts in any letter case (`/setwebhook`, `/deletewebhook`).
_ACTING_PREFIX = re.compile(
    r"(send|post|delete|publish|trigger|cancel|approve|reject|ban|unban|kick|pin|unpin|forward|restart|invite|revoke|leave"
    r"|unsubscribe|create|remove|update|edit|stop|set|add|copy)\w+",
    re.I,
)
#: The same for a method an API has and a code library too, as `createStore` is: it counts where the address is an API's.
_LIBRARYS_NAME = re.compile(r"(create|remove|update|edit|stop|set|add)[A-Z]\w*")
_API_HOSTS = re.compile(
    r"(.+[.-])?(api|apis|graph|rpc|rest|gateway|hooks)([.-].+)?|[\d.]+|[^.]+|.+\.(local|internal|lan)"
    r"|.+\.(cloudfunctions\.net|run\.app|azurewebsites\.net|workers\.dev|on\.aws)", re.I
)
_API_PATHS = re.compile(r"(/[^/]+)*/(api|rest|rpc|v\d[\w.]*|bot[^/]*|cron|jobs?|tasks?|hooks?|functions?|actions?|\d+)(/[^/]+)*", re.I)

#: Addresses that start something: a build, a deploy, an automation, or a job's own report that it ran.
_STARTS: tuple[tuple[Optional[str], str], ...] = (
    (None, r"(/[^/]+)*/job/.+/(build|buildWithParameters|polling|enable|disable|doDelete)"),
    (r"api\.render\.com", r"/deploy/.+"),
    (r"api\.vercel\.com", r"/v1/integrations/deploy/.+"),
    (r"maker\.ifttt\.com", r"/trigger/.+"),
    (r"hooks\.zapier\.com|hook(\.[\w-]+)?\.make\.com|hc-ping\.com|cronitor\.link", r"/.+"),
    (None, r"(/[^/]+)*/webhook(-test)?/[^/]+"),
    (None, r"/ping/[0-9a-f]{8}-[0-9a-f-]{27}(/\w+)?"),
)

#: The names a query gives the action it asks for, and the actions that change something. `edit` opens an editor.
_ACTION_NAMES = frozenset({"action", "act", "do", "op", "cmd", "task", "operation"})
_ACTING_VALUE = re.compile(
    r"((?i:delete|remove|trash|untrash|restore|destroy|drop|purge|clear|approve|unapprove|reject|spam|unspam|activate"
    r"|deactivate|enable|disable|install|uninstall|publish|unpublish|send|resend|submit|confirm|cancel|refund|pay"
    r"|add|create|update|save|set|unsubscribe|subscribe|logout|revoke|invite|merge|close|reopen|archive|unarchive"
    r"|restart|start|stop|run|trigger))([-_A-Z]\w*|\b)"
    # Joined in lowercase (`deleteuser`): only for verbs that mean one thing.
    r"|(?i:delete|remove|destroy|purge|approve|publish|send|cancel|refund|unsubscribe|revoke|merge|archive)\w*"
)
#: One-time tokens a site puts only on an address that acts. A bare `token` isn't one: links that only read carry it.
_ONE_TIME_TOKENS = frozenset({
    "_wpnonce", "_token", "_csrf", "csrf", "csrf_token", "csrftoken", "csrfmiddlewaretoken", "xsrf_token",
    "authenticity_token", "form_key", "__requestverificationtoken",
})

#: Sites that hold pages alone, and any page about a method, whose address ends in the method's name.
_DOCUMENT_SITES = re.compile(
    r"(docs?|api-docs|reference|learn)\..+|.+\.(js\.org|github\.io|gitlab\.io|readthedocs\.(io|org)|gitbook\.io)|api\.(jquery\w*|qunitjs)\.com", re.I
)
_DOCUMENTS = re.compile(r"(developers?|dev|help|support|wiki)\..+", re.I)
_DOCUMENT_PATHS = re.compile(
    r"(/[^/]+)*/(docs?|documentation|reference|api-reference|guides?|help|wiki|blog|manual|tutorials?)(/[^/]+)*", re.I
)


def address_acts(url: str) -> bool:
    """Whether opening `url` changes something, as far as the address says.

    An address that can't be read acts. One with a one-time token in its
    query, or an action there that changes something, acts wherever it is.
    One whose last part names such a method acts too, but on a page that
    documents it, or where a code library may have a page about a function
    of that name."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return True
    path = parts.path.rstrip("/") or "/"
    asked = [(name.lower(), value) for name, value in parse_qsl(parts.query, keep_blank_values=True)]
    if any(name in _ONE_TIME_TOKENS for name, _ in asked):
        return True
    # An action is one word, and words with a space between them are what someone looks for.
    if any(name in _ACTION_NAMES and _ACTING_VALUE.match(value) and len(value.split()) == 1 for name, value in asked):
        return True
    if _DOCUMENT_SITES.fullmatch(host):
        return False
    if any((of is None or re.fullmatch(of, host)) and re.fullmatch(where, path) for of, where in _STARTS):
        return True
    if _DOCUMENTS.fullmatch(host) or _DOCUMENT_PATHS.fullmatch(path):
        return False
    name = path.rpartition("/")[2]
    on_api = bool(_API_HOSTS.fullmatch(host) or _API_PATHS.fullmatch(path))
    if _LIBRARYS_NAME.fullmatch(name):
        return bool(asked or on_api)
    if on_api and _ACTING_PREFIX.fullmatch(name):
        return True
    return _ACTING_NAME.fullmatch(name) is not None or _ACTING_WORD.fullmatch(name) is not None
