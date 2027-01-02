"""The words that stand beside a control on its page.

They say which item a control acts on, where a page has one "Delete" in each
row or one "Approve" that moves on to the next request. They come from the
HTML around the control that ``BrowserClient.inspect`` answers, and serve the
card that asks before a step on it, and the check that the control still
stands beside them once the user answered.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import takewhile
from typing import TYPE_CHECKING, NamedTuple

from anton.core.browser.models import Element, Fragment

if TYPE_CHECKING:
    from anton.core.artifacts.style_reference import _Node

#: An element that holds one item of a list or a table, or one question.
_ITEM_TAGS = frozenset({"tr", "li", "article", "dialog"})
_ITEM_ROLES = frozenset({"row", "listitem", "article", "dialog", "alertdialog"})
#: The ones that say so by themselves. A row or a list item can also lay out
#: a bar of buttons, and its words be a button's hint.
_WHOLE_ITEMS = frozenset({"article", "dialog", "alertdialog"})
#: Controls whose own words name an item. Any other one's say what it does.
_NAMING_ROLES = frozenset({"link", "clickable"})
#: Controls that hold what a person typed or chose.
_FIELD_ROLES = frozenset({"textbox", "searchbox", "combobox", "spinbutton", "listbox", "slider"})
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
#: The most characters the block of one item may reach, and how many parents
#: up every word of it counts for a control in no row, list item, article or
#: dialog: further from it, a counter of something else can change by itself.
BLOCK_CHARS = 600
NEAR_LEVELS = 4
_OWN_CHARS = 120

#: How long ago something was, which changes by itself: "2 minutes ago",
#: "vor 2 Minuten", "il y a une heure", "2 分钟前", "just now".
_AGO = re.compile(
    r"(?:(?:about|over|almost|less than)\s+)?\b(?:\d+|an?|one|a few)\s*[^\W\d]+\.?\s+(?:ago|geleden|fa|atrás)\b"
    r"|\b(?:vor|il y a|hace|há)\s+(?:\d+|(?:ein\w*|une?|una?|uma?)\b)\s*[^\W\d]+"
    r"|\d+\s?[^\W\d]{1,3}\s?(?:前|전)"
    r"|\b(?:just now|gerade eben|à l['’]instant|ahora mismo|agora mesmo|proprio ora|zojuist)\b|たった今|刚刚|剛剛|방금",
    re.IGNORECASE,
)
#: A short label that is a time as a whole ("5m", "· 2h"). It can also be a
#: length or a term, so how far it moved says whether it is still the same one.
_SHORT_TIME = re.compile(r"\W*(\d{1,3})\s?(s|sec|m|min|h|hr)\.?\W*")
_SECONDS = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600}
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
#: Two letters in a row. A count ("0") or a shortcut's key ("A") has none.
_WORD = re.compile(r"[^\W\d_]{2}")


class Beside(NamedTuple):
    """``words`` as the page shows them, with the control's own place in
    square brackets, and ``steady``: the same without what says how long ago
    something was. ``times`` are the short labels ``steady`` leaves out, in
    seconds. All are empty when nothing is written there."""

    words: str = ""
    steady: str = ""
    times: tuple[int, ...] = ()
    #: The words name the item, as far as the HTML says. They may not where they
    #: are only other controls' own, which can name it (a chat's button beside
    #: its "Delete") or say what that control does ("Edit"), and where they can
    #: be a hint ("Press A"), with nothing that ties them to the item.
    named: bool = False


class _Piece(NamedTuple):
    text: str
    #: It names an item: any words but a control's.
    names: bool
    #: It is the control the words stand beside.
    own: bool = False


def _own_words(node: _Node, control: Element) -> str:
    text = "" if control.role in _FIELD_ROLES else node.text()
    return f"[{(text or control.name or control.role)[:_OWN_CHARS]}]"


def _label(node: _Node) -> str:
    """What the element is called, when its own words don't say it."""
    label = node.attrs.get("aria-label") or node.attrs.get("alt") or ""
    # The words of two elements can touch, as in "Approve" and "and pay".
    return label if label and "".join(label.split()) not in "".join(node.text().split()) else ""


def _pieces(block: _Node, here: _Node, control: Element, numbered: dict[str, Element], names: bool = True) -> Iterator[_Piece]:
    """The words of ``block``, in order, the control's own aside."""
    if label := _label(block):
        yield _Piece(label, names)
    for child in block.children:
        if isinstance(child, str):
            if child.strip():
                yield _Piece(" ".join(child.split()), names)
            continue
        if child is here:
            yield _Piece(_own_words(child, control), False, own=True)
            continue
        other = numbered.get(child.attrs.get("n", ""))
        if other is None or other.role not in _FIELD_ROLES:
            yield from _pieces(child, here, control, numbered, names and (other is None or other.role in _NAMING_ROLES))
        elif label := _label(child):
            yield _Piece(label, False)


def _is_item(block: _Node) -> bool:
    return block.tag in _ITEM_TAGS or block.attrs.get("role", "").lower() in _ITEM_ROLES


def _is_whole_item(block: _Node) -> bool:
    return block.tag in _WHOLE_ITEMS or block.attrs.get("role", "").lower() in _WHOLE_ITEMS


def _is_heading(block: _Node) -> bool:
    return block.tag in _HEADING_TAGS or block.attrs.get("role", "").lower() == "heading"


def _has_heading(block: _Node, pieces_of: Callable[[_Node], list[_Piece]]) -> bool:
    """Whether the block holds a heading that says something beside the control."""
    return any(_is_heading(node) and _telling(pieces_of(node)) for node in block.iter())


def _controls_in(block: _Node, numbered: dict[str, Element]) -> Counter[tuple[str, str]]:
    """How many controls of each role and name the block holds."""
    held = (numbered.get(node.attrs.get("n", "")) for node in block.iter())
    return Counter((el.role, el.name) for el in held if el is not None)


def _under_headings(block: _Node, near: _Node, pieces_of: Callable[[_Node], list[_Piece]]) -> list[_Piece]:
    """The words of ``near`` among the headings that ``block`` holds around it."""
    if block is near or _is_heading(block):
        return pieces_of(block)
    inner = (_under_headings(child, near, pieces_of) for child in block.children if not isinstance(child, str))
    return [piece for pieces in inner for piece in pieces]


def _steady(text: str) -> str:
    return "~" if _SHORT_TIME.fullmatch(text) else _AGO.sub("~", text)


def _telling(pieces: list[_Piece]) -> list[_Piece]:
    """The pieces that say something beside the control: not a mark between
    two buttons ("|"), nor how long ago something was."""
    return [piece for piece in pieces if not piece.own and any(char.isalnum() for char in _steady(piece.text))]


def _joined(pieces: list[_Piece]) -> Beside:
    """The pieces as one text, or none when they say nothing beside the control."""
    telling = _telling(pieces)
    if not telling:
        return Beside()
    times = (_SHORT_TIME.fullmatch(piece.text) for piece in pieces)
    return Beside(
        " ".join(piece.text for piece in pieces), " ".join(_steady(piece.text) for piece in pieces),
        tuple(int(time[1]) * _SECONDS[time[2]] for time in times if time),
        named=any(piece.names for piece in telling),
    )


def _reads_twice(
    block: _Node, here: _Node, control: Element, numbered: dict[str, Element], steady: str, near_level: int | None,
) -> bool:
    """Whether another control of ``block`` that reads the same has the same
    words beside it, in its own part of the block: every word there, or those
    ``near_level`` parents up from it and the headings."""
    for part in block.children:
        for node in part.iter() if not isinstance(part, str) else ():
            other = numbered.get(node.attrs.get("n", ""))
            if other is None or node is here or (other.role, other.name) != (control.role, control.name):
                continue
            around = list(takewhile(lambda up: up is not block, node.ancestors()))
            near = around[:near_level + 1][-1] if around and near_level is not None else part
            pieces = _under_headings(part, near, lambda within: list(_pieces(within, node, other, numbered)))
            if _joined(pieces).steady == steady:
                return True
    return False


def beside(fragment: Fragment, element_id: int) -> Beside:
    """The words around element ``element_id`` that tell its item from the
    next one, or the other controls' names alone where the fragment has no
    more. A host's fragment is cut at a size, so it can end before the item
    does.

    The block they come from grows from the control outward, past the first
    words it finds: a shortcut or a count beside the button is no item's name,
    even where the button has a row or a list item of its own. Every word
    counts up to the last row, list item, article or dialog around the
    control, and NEAR_LEVELS up where no article or dialog holds it, as long
    as they are no more than BLOCK_CHARS characters. Further out only the
    headings count.

    Once it has words that name something, the block stops before it would
    hold another control that reads the same: the two are of one list, and
    what is around this one alone is its item. Every word of the item counts,
    however far, unless they are too long. Where the two items' words are the
    same, the block holds both, and may not name the item.

    With no such control, only a heading, an article or a dialog says that the
    words name it. A heading further out can be the page's own, so it says so
    only where no words are left out on the way to it, or in the article or
    the dialog around the control.

    In a list whose items are named by a control of their own, such as a
    chat's button beside its "Delete", the block is the control's own item."""
    # Imported here: only a step that asks reads any HTML.
    from anton.core.artifacts.style_reference import parse_html

    root = parse_html(fragment.html)
    numbered = {str(el.id): el for el in fragment.elements}
    control = numbered.get(str(element_id))
    here = next((node for node in root.iter() if node.attrs.get("n") == str(element_id)), None)
    if control is None or here is None:
        return Beside()

    def pieces_of(block: _Node) -> list[_Piece]:
        return list(_pieces(block, here, control, numbered))

    blocks = list(here.ancestors())
    reach = max([
        0 if any(map(_is_whole_item, blocks)) else NEAR_LEVELS - 1,
        *(level for level, block in enumerate(blocks) if _is_item(block)),
    ])
    found = Beside()
    item, held = Beside(), Counter()
    # The last block whose every word counts.
    near, certain = here, False
    # Another control that reads the same has the same words beside it.
    shared = False
    for level, block in enumerate(blocks):
        if found.named and shared:
            break
        pieces = pieces_of(block)
        wider = _joined(pieces)
        if not wider.words:
            continue
        around = _controls_in(block, numbered)
        repeats = around[(control.role, control.name)] > 1
        too_long = len(wider.words) > BLOCK_CHARS
        if found.named and repeats:
            own = blocks[level - 1]
            whole = pieces_of(own)
            fits = len(_joined(whole).words) <= BLOCK_CHARS
            if fits:
                found = _joined(whole)
                certain = certain or _has_heading(own, pieces_of) or any(piece.names and _WORD.search(piece.text) for piece in whole)
            if _reads_twice(block, here, control, numbered, found.steady, None if fits else blocks.index(near)):
                return (found if too_long else wider)._replace(named=False)
            return found._replace(named=certain)
        all_said = True
        if found.named and (level > reach or too_long):
            headed = _under_headings(block, near, pieces_of)
            wider = _joined(headed)
            if len(wider.words) > BLOCK_CHARS:
                break
            all_said = len(_telling(headed)) == len(_telling(pieces))
        else:
            if item.words and repeats and not wider.named and any(around[name] == count for name, count in held.items()):
                # Another item has the same control, and none has this one's other control.
                return item
            near, certain = block, certain or _is_whole_item(block)
            if _is_item(block):
                item, held = wider, around
        found, shared = wider, repeats
        certain = certain or ((all_said or _is_whole_item(block)) and _has_heading(block, pieces_of))
    return found._replace(named=found.named and certain and not shared)


def moved_with_the_clock(was: Beside, now: Beside, elapsed: float) -> bool:
    """Whether the short labels that read as a time ("5m") changed by no more
    than the ``elapsed`` seconds between the two readings, and the minute such
    a label rounds away. Another item's length or term changes at once. Where
    one became a phrase or came from one ("just now", "1m"), it is an age."""
    return len(was.times) != len(now.times) or all(
        abs(after - before) <= elapsed + 60 for before, after in zip(was.times, now.times, strict=True)
    )


def without_numbers(text: str) -> str:
    return _NUMBER.sub("#", text)


def same_but_numbers(was: str, now: str) -> bool:
    """Whether two readings differ in their numbers alone, as a price, a
    count or a timer that runs would make them."""
    return without_numbers(was) == without_numbers(now)


def counts_by_itself(was: str, now: str, later: str) -> bool:
    """Whether every number that changed between ``was`` and ``now`` changed
    again by ``later``, a moment after: a timer that runs. A number that
    stands still names another item."""
    if not (same_but_numbers(was, now) and same_but_numbers(now, later)):
        return False
    readings = zip(*(_NUMBER.findall(text) for text in (was, now, later)), strict=True)
    return all(first == second or second != third for first, second, third in readings)
