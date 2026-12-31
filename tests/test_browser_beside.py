"""The words beside a control (``anton.core.browser.beside``): which item a
card names, and which changes of them name another one."""

from __future__ import annotations

import pytest

from anton.core.browser.beside import BLOCK_CHARS, Beside, beside, counts_by_itself, moved_with_the_clock
from anton.core.browser.models import Fragment


def fragment(html: str, *elements: tuple[int, str, str]) -> Fragment:
    return Fragment.model_validate({
        "url": "https://shop.example/orders", "html": html,
        "elements": [{"id": number, "role": role, "name": name} for number, role, name in elements],
    })


def words(html: str, *elements: tuple[int, str, str], of: int = 1) -> str:
    return beside(fragment(html, *elements), of).words


DELETE = '<button n="{0}">Delete</button>'


def test_a_row_is_named_by_its_own_words_and_not_the_next_ones():
    html = (
        "<table><tr><td>Invoice 41</td><td>Ada</td><td>" + DELETE.format(1) + "</td></tr>"
        "<tr><td>Invoice 42</td><td>Bo</td><td>" + DELETE.format(2) + "</td></tr></table>"
    )
    buttons = ((1, "button", "Delete"), (2, "button", "Delete"))
    assert words(html, *buttons) == "Invoice 41 Ada [Delete]"
    assert words(html, *buttons, of=2) == "Invoice 42 Bo [Delete]"


@pytest.mark.parametrize(("item", "ends"), [
    ("<li>{}</li>", False), ('<div role="row">{}</div>', False), ("<article>{}</article>", True), ('<div role="dialog">{}</div>', True),
])
def test_an_item_ends_before_the_next_one_and_a_lone_one_shows_the_headings_around_it(item, ends):
    def invoice(number: int) -> str:
        return item.format(f"<span>Invoice {40 + number}</span><div>{DELETE.format(number)}</div>")

    buttons = ((1, "button", "Delete"), (2, "button", "Delete"))
    assert words(f"<div><h2>All invoices</h2><p>3 online</p>{invoice(1)}{invoice(2)}</div>", *buttons) == "Invoice 41 [Delete]"
    lone = f"<div><h2>All invoices</h2><p>3 online</p>{invoice(1)}</div>"
    # A row or a list item can also be one of a bar of buttons, so what is near it counts too.
    assert words(lone, buttons[0]) == ("All invoices Invoice 41 [Delete]" if ends else "All invoices 3 online Invoice 41 [Delete]")


APPROVE_REJECT = ((1, "button", "Approve"), (2, "button", "Reject"))
#: A bar of two buttons, each with its shortcut beside it.
HINTED = {
    "a list": '<ul><li><button n="1">Approve</button> <kbd>A</kbd></li><li><button n="2">Reject</button> <kbd>R</kbd></li></ul>',
    "rows": '<table><tr><td><button n="1">Approve</button> A</td></tr><tr><td><button n="2">Reject</button> R</td></tr></table>',
    "a row": '<div role="row"><button n="1">Approve</button> A <button n="2">Reject</button> R</div>',
}


@pytest.mark.parametrize("bar", HINTED.values(), ids=HINTED)
@pytest.mark.parametrize(("item", "named"), [
    ("<article><p>Refund Ada</p>{}</article>", True),
    ("<div><h2>Refund Ada</h2>{}</div>", True),
    ("<div><div><h2>Refund Ada</h2></div><div><div><div><div><div>{}</div></div></div></div></div></div>", True),
    ('<div><div role="heading">Refund Ada</div><div><div><div><div><div>{}</div></div></div></div></div></div>', True),
    ("<li><p>Refund Ada</p><div><div><div><div><div>{}</div></div></div></div></div></li>", False),
    # With no heading, nothing says that the words name the item.
    ("<div><p>Refund Ada</p>{}</div>", False),
])
def test_a_hint_beside_a_button_does_not_hide_what_names_the_item(item, named, bar):
    found = beside(fragment(f"<main>{item.format(bar)}</main>", *APPROVE_REJECT), 1)
    assert (found.words, found.named) == ("Refund Ada [Approve] A Reject R", named)


def test_a_hint_with_nothing_else_near_may_not_name_the_item():
    html = "<main><p>Refund Ada</p>" + deep("<span>Press A</span>" + '<button n="1">Approve</button>', 5) + "</main>"
    assert beside(fragment(html, APPROVE_REJECT[0]), 1)[::3] == ("Press A [Approve]", False)
    # A heading of the button alone names nothing either.
    html = html.replace('<button n="1">Approve</button>', '<h2><button n="1">Approve</button></h2>')
    assert beside(fragment(html, APPROVE_REJECT[0]), 1).named is False


@pytest.mark.parametrize(("page", "named"), [
    # The item's own words are too far away to show, so the heading can be the page's own.
    ("<h1>Refund requests</h1><div><p>Ada 20 euros</p>{}</div>", False),
    ("<h1>Refund requests</h1><div><button n=\"2\">Ada 20 euros</button>{}</div>", False),
    ("<h1>Refund Ada</h1><div>{}</div>", True),
    ("<p>3 online</p><div><h1>Refund Ada</h1>{}</div>", True),
    ("<h1>Refund Ada</h1><div>| <i>2 minutes ago</i>{}</div>", True),
])
def test_a_far_heading_names_the_item_only_where_no_words_on_the_way_are_left_out(page, named):
    html = f"<main>{page.format(deep('<i>Pending</i>' + DELETE.format(1), 5))}</main>"
    found = beside(fragment(html, (1, "button", "Delete"), (2, "button", "Ada 20 euros")), 1)
    assert found.words in ("Refund requests Pending [Delete]", "Refund Ada Pending [Delete]") and found.named is named


def test_past_the_near_words_only_the_headings_count():
    far = "<h1>Refunds</h1><p>3 online</p><div><h2>Ada <button n=\"5\">Rename</button></h2><p>20 euros</p></div>{}<h3>Log</h3>"
    near = deep(f"<p>Pending</p>{DELETE.format(1)}", 4)
    assert words(f"<main>{far.format(near)}</main>", (1, "button", "Delete"), (5, "button", "Rename")) == "Refunds Ada Rename Pending [Delete] Log"


def test_a_heading_around_the_control_shows_its_own_words():
    html = "<main><h2>Refund Ada" + deep(f"<i>Press D</i>{DELETE.format(1)}", 6) + "</h2></main>"
    assert beside(fragment(html, (1, "button", "Delete")), 1)[::3] == ("Refund Ada Press D [Delete]", True)


@pytest.mark.parametrize(("heading", "seen"), [("Refund Ada", "Refund Ada [Approve] A Reject R"), ("Ada " * BLOCK_CHARS, "[Approve] A Reject R")])
def test_an_item_too_long_to_show_is_named_by_its_heading(heading, seen):
    html = f"<article><h2>{heading}</h2><p>{'long ' * BLOCK_CHARS}</p>{HINTED['a list']}</article>"
    found = beside(fragment(html, *APPROVE_REJECT), 1)
    assert (found.words, found.named) == (seen, heading == "Refund Ada")


def items(*cards: str, foot: str = "", levels: int = 5) -> str:
    """A list of plain blocks, each with a Delete button far below its words."""
    return "<main><h1>Refund requests</h1><div>" + "".join(
        f"<div>{card}{deep(DELETE.format(number) + foot, levels)}</div>" for number, card in enumerate(cards, start=1)
    ) + "</div></main>"


THREE_DELETES = tuple((number, "button", "Delete") for number in (1, 2, 3))


@pytest.mark.parametrize("foot", ["", "<span>Pending</span>", "<span>3 comments</span>", "<kbd>Press D</kbd>"])
def test_every_word_of_a_lists_item_counts_however_far_from_its_button(foot):
    html = items("<p>Ada 20 euros</p>", "<p>Bo 9,000 euros</p>", "<p>Cy 5 euros</p>", foot=foot)
    said = f" {foot[foot.index('>') + 1:foot.index('</')]}" if foot else ""
    found = [beside(fragment(html, *THREE_DELETES), number) for number in (1, 2)]
    assert [(it.words, it.named) for it in found] == [(f"{name} [Delete]{said}", True) for name in ("Ada 20 euros", "Bo 9,000 euros")]


def test_a_lists_item_with_no_word_of_its_own_is_not_named():
    # Nothing says which of the two it is, and the heading is of both.
    found = beside(fragment(items("<img>", "<img>"), *THREE_DELETES), 1)
    assert (found.words, found.named) == ("Refund requests [Delete] Delete", False)
    assert beside(fragment(items("<h2>42</h2>", "<h2>43</h2>", foot="<i>Open</i>"), *THREE_DELETES), 1)[::3] == ("42 [Delete] Open", True)
    # A heading can be a number alone, beside other buttons.
    html = items('<h2>42</h2><button n="9">Edit</button>', "<h2>43</h2>", foot="<kbd>D</kbd>")
    assert beside(fragment(html, *THREE_DELETES, (9, "button", "Edit")), 1)[::3] == ("42 Edit [Delete] D", True)


LONG_WORDS = f"<p>{'long ' * BLOCK_CHARS}</p>"


@pytest.mark.parametrize(("item", "named"), [
    ("<p>{}</p>", False),
    ("<h2>{}</h2>", False),
    ("<article><h2>{}</h2>", True),
])
def test_a_lists_item_too_long_to_show_is_named_by_its_articles_heading_alone(item, named):
    near = f"<div>{{}}<i>Pending</i></div>{'</article>' if 'article' in item else ''}"

    def cards(*names: str) -> str:
        return "<div>" + "".join(
            f"<div>{item.format(name)}{LONG_WORDS}{near.format(DELETE.format(at))}</div>" for at, name in enumerate(names, start=1)
        ) + "</div>"

    seen = "[Delete] Pending" if item == "<p>{}</p>" else "Ada [Delete] Pending"
    assert beside(fragment(cards("Ada", "Bo"), *THREE_DELETES), 1)[::3] == (seen, named)
    # The same heading over both tells neither.
    assert beside(fragment(cards("Ada", "Ada"), *THREE_DELETES), 1)[::3] == (seen, False)


def twins(first: str, second: str) -> Beside:
    """The first of two entries, each named outside its own element."""
    entry = "<dt>{}</dt><dd>{} " + DELETE + "</dd>"
    html = f"<dl>{entry.replace('{0}', '1').format('Ada', first)}{entry.replace('{0}', '2').format('Bo', second)}</dl>"
    return beside(fragment(html, (1, "button", "Delete"), (2, "button", "Delete")), 1)


def test_words_that_two_buttons_share_do_not_tell_them_apart():
    found = twins("Pending", "Pending")
    assert (found.words, found.named) == ("Ada Pending [Delete] Bo Pending Delete", False)
    long = "Pending " * (BLOCK_CHARS // 16)
    assert (twins(long, long).words, twins(long, long).named) == (f"{long}[Delete]", False)
    assert twins("Pending", "Paid")[::3] == ("Pending [Delete]", True)
    # A count can differ and name nothing.
    assert twins("0", "3")[::3] == ("0 [Delete]", False)


def test_a_button_bar_names_no_item_so_the_block_grows_to_the_words_that_do():
    html = (
        "<div><h3>Refund of order 7</h3><p>42 euros to Ada</p>"
        '<div><button n="1">Approve</button><button n="2">Reject</button></div></div>'
    )
    assert words(html, (1, "button", "Approve"), (2, "button", "Reject")) == "Refund of order 7 42 euros to Ada [Approve] Reject"


EDIT_DELETE = ((1, "button", "Edit"), (2, "button", "Delete"))


@pytest.mark.parametrize("bar", [
    '<ul><li><button n="1">Edit</button><button n="2">Delete</button></li></ul>',
    '<ul><li><button n="1">Edit</button></li><li>|</li><li><button n="2">Delete</button></li></ul>',
    '<div role="row"><button n="1">Edit</button><i>5m</i><button n="2">Delete</button></div>',
    '<ul><li><button n="1">Edit</button><i>2 minutes ago</i><button n="2">Delete</button></li></ul>',
])
def test_a_list_of_buttons_names_no_item_so_the_block_grows_past_it(bar):
    invoice = "<div><h3>Invoice {0}</h3>" + bar + "</div>"
    seen = words(f"<main>{invoice.format(41)}</main>", *EDIT_DELETE, of=2)
    assert seen.startswith("Invoice 41 Edit ") and seen.endswith(" [Delete]")


def named_by(role: str, name: str, number: int) -> str:
    tag = "a" if role == "link" else "button" if role == "button" else f'div role="{role}"'
    return f'<li><{tag} n="{number}">{name}</{tag.split()[0]}><button n="{number + 1}">Delete</button></li>'


@pytest.mark.parametrize("role", ["button", "option", "checkbox", "menuitem", "tab", "switch", "link", "clickable"])
@pytest.mark.parametrize("heading", ["", "<h2>Chats</h2>"])
def test_an_item_named_by_a_control_of_its_own_shows_that_name(role, heading):
    chats = ("Taxes", "Wedding")
    html = f"<div>{heading}<ul>{''.join(named_by(role, name, 2 * at + 1) for at, name in enumerate(chats))}</ul></div>"
    elements = [it for at, name in enumerate(chats) for it in ((2 * at + 1, role, name), (2 * at + 2, "button", "Delete"))]
    assert words(html, *elements, of=2) == "Taxes [Delete]"
    assert words(html, *elements, of=4) == "Wedding [Delete]"
    # A link's own words name an item. Another control's may only say what it does.
    assert beside(fragment(html, *elements), 2).named is (role in ("link", "clickable"))


BAR = '<button n="1">Edit</button><button n="2">Delete</button>'
BAR_AGAIN = '<button n="3">Edit</button><button n="4">Delete</button>'


@pytest.mark.parametrize(("html", "seen"), [
    # One item: what is around its list says more.
    (f"<nav><h2>Invoices</h2><ul><li>{BAR}</li></ul></nav>", "Invoices Edit [Delete]"),
    # The same bar twice, as for a wide and a narrow window.
    (f"<div><h3>Invoice 41</h3><ul><li>{BAR}</li><li>{BAR_AGAIN}</li></ul></div>", "Invoice 41 Edit [Delete] Edit Delete"),
    (f"<table><tr><td>Invoice 41</td><td><div>{BAR}</div><div><button n=\"4\">Delete</button></div></td></tr></table>", "Invoice 41 Edit [Delete] Delete"),
    (f"<article><h3>Invoice 41</h3><ul><li>{BAR}</li></ul><p><button n=\"4\">Delete</button></p></article>", "Invoice 41 Edit [Delete] Delete"),
])
def test_a_button_bar_in_a_list_is_no_item_of_its_own(html, seen):
    assert words(html, *EDIT_DELETE, (3, "button", "Edit"), (4, "button", "Delete"), of=2) == seen


@pytest.mark.parametrize(("html", "elements", "seen"), [
    # Buttons, a mark and a field's name are all there is: the fragment ends below the row.
    ('<td><div><span><button n="1">Delete</button></span> | <button n="2">Edit</button></div></td>', ((1, "button", "Delete"), (2, "button", "Edit")), "[Delete] | Edit"),
    ('<div><input n="2" aria-label="Key"><button n="1">Delete</button></div>', ((1, "button", "Delete"), (2, "textbox", "Key")), "Key [Delete]"),
])
def test_other_controls_words_alone_say_that_they_may_name_no_item(html, elements, seen):
    found = beside(fragment(html, *elements), 1)
    assert (found.words, found.named) == (seen, False)


def deep(inner: str, levels: int) -> str:
    return "<div>" * levels + inner + "</div>" * levels


def test_a_control_deep_in_its_row_is_named_by_the_row():
    row = "<tr><td>Invoice 41</td><td>" + deep("<i>Due today</i>" + deep(DELETE.format(1), 3), 6) + "</td></tr>"
    assert words(f"<table>{row}</table>", (1, "button", "Delete")) == "Invoice 41 Due today [Delete]"
    row = row.replace("<i>Due today</i>", "").replace("tr>", "div>").replace("td>", "div>")
    assert words(row, (1, "button", "Delete")) == "Invoice 41 [Delete]"


def test_in_no_row_the_block_stays_near_the_control():
    html = "<div><b>3 online</b>" + deep(f"<p>Merge the fix</p>{DELETE.format(1)}", 4) + "</div>"
    assert words(html, (1, "button", "Delete")) == "Merge the fix [Delete]"


def test_a_button_split_into_elements_reads_in_order():
    split = '<button n="1"><span>Approve</span><span>and</span><span>pay</span></button>'
    assert words(f"<li>Refund Ada {split}</li>", (1, "button", "Approveandpay")) == "Refund Ada [Approve and pay]"
    assert words('<li>Ada <button n="1">Delete <b>this</b> invoice</button></li>', (1, "button", "Delete this invoice")) == "Ada [Delete this invoice]"


def test_a_label_that_repeats_the_words_shows_once():
    cell = f"<td><span>Invoice 41</span> <span>due today</span></td><td>{DELETE.format(1)}</td>"
    for label in ("Invoice 41 due today", "Invoice 41due today"):
        assert words(f'<table><tr aria-label="{label}">{cell}</tr></table>', (1, "button", "Delete")) == "Invoice 41 due today [Delete]"


def test_an_editor_shows_by_its_name_and_not_by_what_it_holds():
    html = '<li>Ada <div n="1" role="textbox">my note</div></li>'
    assert words(html, (1, "textbox", "Reply")) == "Ada [Reply]"


def test_an_items_own_label_names_it():
    html = '<ul aria-label="Invoices"><li aria-label="Invoice 41"><button n="1">Edit</button><button n="2">Delete</button></li></ul>'
    assert words(html, *EDIT_DELETE, of=2) == "Invoices Invoice 41 Edit [Delete]"


def test_a_block_stops_before_another_control_that_reads_the_same():
    card = "<div><b>{0}</b>" + DELETE.format("{1}") + "</div>"
    html = f"<section>{card.format('Ada', 1)}{card.format('Bo', 2)}</section>"
    assert words(html, (1, "button", "Delete"), (2, "button", "Delete")) == "Ada [Delete]"


def test_a_block_stops_before_it_gets_too_long():
    html = f"<div><p>{'long ' * BLOCK_CHARS}</p><div><b>Ada</b>{DELETE.format(1)}</div></div>"
    assert words(html, (1, "button", "Delete")) == "Ada [Delete]"


def test_a_link_and_a_picture_name_an_item_and_a_field_shows_no_value():
    html = (
        '<li><img alt="Red lamp"><a n="2">Lamp 7</a><textarea n="3">my note</textarea>' + DELETE.format(1) + "</li>"
    )
    beside_it = words(html, (1, "button", "Delete"), (2, "link", "Lamp 7"), (3, "textbox", "Note"))
    assert beside_it == "Red lamp Lamp 7 [Delete]"


def test_an_icon_button_shows_by_its_name():
    assert words('<li>Ada <button n="1"><svg></svg></button></li>', (1, "button", "Remove")) == "Ada [Remove]"


@pytest.mark.parametrize(("html", "elements"), [
    ("", ()),
    ("<p>Ada</p>", ((1, "button", "Delete"),)),
    (DELETE.format(1), ()),
    (DELETE.format(1), ((1, "button", "Delete"),)),
    (f"<div><div>{DELETE.format(1)}</div></div>", ((1, "button", "Delete"),)),
    # A mark, or how long ago something was, says nothing.
    (f"<div>| <i>2 minutes ago</i> <i>5m</i> {DELETE.format(1)}</div>", ((1, "button", "Delete"),)),
])
def test_nothing_beside_the_control_or_no_such_control_gives_no_words(html, elements):
    assert beside(fragment(html, *elements), 1) == Beside()


@pytest.mark.parametrize(("was", "now"), [
    ("2 minutes ago", "3 minutes ago"), ("a minute ago", "2 minutes ago"), ("just now", "1 min. ago"), ("5m", "1h"),
    ("vor 2 Minuten", "vor einer Stunde"), ("il y a 2 heures", "il y a 3 heures"), ("hace 5 minutos", "hace una hora"),
    ("2 分钟前", "3 分钟前"), ("5분 전", "6분 전"),
])
def test_how_long_ago_something_was_is_no_part_of_the_steady_words(was, now):
    def steady(age: str) -> str:
        return beside(fragment(f"<li><b>Ada</b><i>{age}</i>{DELETE.format(1)}</li>", (1, "button", "Delete")), 1).steady

    assert steady(was) == steady(now) == "Ada ~ [Delete]"


@pytest.mark.parametrize(("was", "now", "elapsed", "same"), [
    ("5m", "5m", 0, True), ("5m", "6m", 1, True), ("59m", "1h", 1, True), ("45s", "1m", 20, True), ("1h", "2h", 3600, True),
    # A countdown runs the other way.
    ("5m", "4m", 1, True),
    # A cable's length, or a ticket's hours.
    ("2m", "10m", 5, False), ("2m", "10m", 480, True), ("10m", "2m", 5, False), ("1h", "2h", 60, False),
    # An age that a site words another way once it is new or old enough.
    ("just now", "1m", 60, True), ("59m", "an hour ago", 60, True),
])
def test_a_short_time_moves_no_faster_than_the_clock(was, now, elapsed, same):
    first, second = (
        beside(fragment(f"<li><b>Ada</b><i>{label}</i>{DELETE.format(1)}</li>", (1, "button", "Delete")), 1) for label in (was, now)
    )
    assert first.steady == second.steady
    assert moved_with_the_clock(first, second, elapsed) is same


@pytest.mark.parametrize(("was", "now"), [
    ("Order 41", "Order 42"), ("5 items", "6 items"), ("Ada, 3 May", "Ada, 4 May"), ("12", "13"),
    # A term in days or longer doesn't pass while a card waits.
    ("30d", "90d"), ("1w", "2w"), ("1y", "3y"),
])
def test_a_number_that_names_an_item_stays_in_the_steady_words(was, now):
    def steady(name: str) -> str:
        return beside(fragment(f"<li><b>{name}</b>{DELETE.format(1)}</li>", (1, "button", "Delete")), 1).steady

    assert steady(was) != steady(now)


@pytest.mark.parametrize(("readings", "counts"), [
    (("Ends in 1:10", "Ends in 1:04", "Ends in 1:03"), True),
    (("Lamp 7, ends in 1:10", "Lamp 7, ends in 1:04", "Lamp 7, ends in 1:03"), True),
    # Another item's number stands still.
    (("Order 41", "Order 42", "Order 42"), False),
    (("Lamp 7, ends in 1:10", "Lamp 8, ends in 1:04", "Lamp 8, ends in 1:03"), False),
    # Other words are more than a number.
    (("Ends in 1:10", "Ends in 1:04", "Ended"), False),
    (("Ada, ends in 1:10", "Bo, ends in 1:04", "Bo, ends in 1:03"), False),
])
def test_only_a_number_that_keeps_changing_is_a_timer(readings, counts):
    assert counts_by_itself(*readings) is counts
