"""The browser contract fixtures, held against the code that reads and writes them.

tests/fixtures/browser_contract pins what the browser tool sends, what both
browser hosts answer, the turn request's browser block and the cloud turn's
session line. The hosts' tests keep copies of the same files, so every
example here is read by the anton code it describes: answers by the models
the client parses them with, requests by the client calls that send them.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import shutil
import subprocess
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, NamedTuple
from urllib.parse import urlsplit

import httpx2 as httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from anton.core.browser import client as client_module
from anton.core.browser import tool as browser_tool
from anton.core.browser.client import BrowserClient, BrowserError
from anton.core.browser.config import BrowserConfig
from anton.core.browser.models import (
    ActionResult,
    Control,
    Element,
    ErrorBody,
    Frame,
    FrameElement,
    HeldStep,
    Page,
    SavedTabAnswer,
    SavedTabsAnswer,
    SessionInfo,
    SiteAnswer,
    SitesAnswer,
    TabAnswer,
    TabsAnswer,
    WaitFor,
)
from anton.core.browser import page as page_module
from anton.core.browser.page import (
    FRAME_TEXT_HEADING,
    PAGE_TEXT_HEADING,
    PAYMENT_FRAME_HOSTS,
    TEXT_PER_FRAME,
    format_page,
    human_check,
)

FIXTURES = Path(__file__).parent / "fixtures" / "browser_contract"
ROUTER = "https://app.example.test/browser"
PROFILE = "t-0123456789abcdef01234567"
PROJECT = "p-89abcdef0123456789abcdef"


class ContractExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    where: str
    kind: Literal["request", "response", "event", "turn_block", "constructor", "classification"]
    status: int | None = None
    refused: bool = False
    body: dict


class ContractFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    limits: dict[str, int | float | str | list[str]] = {}
    examples: dict[str, ContractExample]


def _load(name: str) -> ContractFile:
    return ContractFile.model_validate_json((FIXTURES / f"{name}.json").read_text())


def _examples(kind: str) -> list[tuple[str, str, ContractExample]]:
    found = []
    for path in sorted(FIXTURES.glob("*.json")):
        for name, example in _load(path.stem).examples.items():
            if example.kind == kind:
                found.append((path.stem, name, example))
    return found


def test_the_contract_is_exactly_these_files():
    names = sorted(p.stem for p in FIXTURES.glob("*.json"))
    assert names == sorted([
        "action", "browser_config", "commit_steps", "control", "error", "page", "saved_tabs", "session_event",
        "sessions", "sites", "tabs",
    ])
    for name in names:
        assert _load(name).examples, name


#: The dotted names the descriptions use, PayPal's host among them. Any
#: other word, a period and a word with no space between them is two
#: sentences run together.
_DOTTED_NAMES = {
    "params.browser", "BrowserConfig.to_dict", "BrowserConfig.from_dict", "limits.saved_tabs_per_project", "www.paypal",
}


def test_no_description_runs_two_sentences_together():
    for path in sorted(FIXTURES.glob("*.json")):
        joined = set(re.findall(r"[A-Za-z_]+\.[A-Za-z_]+", _load(path.stem).description)) - _DOTTED_NAMES
        assert not joined, path.name


def test_every_host_keeps_this_folder_byte_for_byte_readme_included():
    """The README is one of the files all three copies share byte for byte,
    so it says so, and a host keeps its own notes outside its copy."""
    readme = " ".join((FIXTURES / "README.md").read_text().split())
    assert "Each host's tests keep a copy of these files" not in readme
    assert "Each host's tests keep a byte-for-byte copy of this folder, this README included" in readme
    assert "a host keeps its own notes outside its copy" in readme


def test_the_readme_describes_the_card_field_rule_s_limits_and_examples():
    readme = " ".join((FIXTURES / "README.md").read_text().split())
    assert (
        "a number, such as `saved_tabs_per_project`, a regular expression's source, such as `card_field_name`, which "
        "a host compares with its own pattern's source and reads ignoring case, or a list, such as "
        "`payment_frame_hosts`."
    ) in readme
    assert (
        "`card_field_word_breaks` is a list of regular expressions' sources, which a host compares with its own and "
        "reads case-sensitive, and `payment_frame_exempt` is one source a host reads so."
    ) in readme
    assert "or a field's tag or type, attribute values and label text, and whether they name" not in readme
    assert (
        "or a field's tag or type, attribute values (`maxlength` among them) and label text, a list of texts where "
        "it has several labels or its `aria-labelledby` names several elements, one for each in order, and the "
        "other fields of its form where `form_fields` lists them, each its `attributes` and its `tag` (an input when "
        "it names none), and whether they name the field for a card, or a page's HTML, and whether it sets "
        "`unlisted_secret_frame`, or a frame's "
        "address, and whether it is on a payment host, or the HTML of a focused node `elements` doesn't list, and "
        "whether its arrow keys pick, or a page's HTML and the secret answers a host may send for its first frame)."
    ) in readme
    assert (
        "`card_field_attributes` names where a host reads a field's name from: four attributes, then `labels` and "
        "`aria-labelledby`, two texts `page.json` defines. `card_field_skipped_types` lists the input types the card "
        "rule never names, `card_field_exact_names` the names and ids that name a field for a card on their own, and "
        "`card_field_exact_exempt` what the other values of a field so named say when it holds India's PAN instead."
    ) in readme
    assert (
        "`value_hidden` on secret fields, `focus` for the focused node, `focus_on` for what holds the focus, "
        "`challenges` for visible check frames"
    ) in readme
    assert (
        "Step requests, the focused steps both hosts refuse, and the action answer, after a Take over too"
    ) not in readme
    assert (
        "Step requests, the focused steps both hosts refuse, and the action answer, with `taken_over` for a step a "
        "Take over cut short"
    ) in readme
    assert (
        "`frames` for child frames, whose elements carry no field value and whose `secret` says true, false once the "
        "host's look saw the frame's whole document, or nothing when it couldn't, `unlisted_secret_frame` for the "
        "frames it doesn't list, the bounds both hosts tell a frame the person can't see by, and the card-field rule "
        "both hosts hold"
    ) in readme


# ── answers ────────────────────────────────────────────────────────────────

class _OpenedSession(BaseModel):
    """``POST /sessions``'s answer. Anton discards it, so this pins the one
    shape both hosts give, url always present and null before a page loads."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    resumed: bool
    url: str | None


#: The model the client reads each route's answer with. A DELETE answer's
#: body is never read.
ANSWER_MODELS: dict[str, type[BaseModel]] = {
    "POST /sessions": _OpenedSession,
    "GET /sessions/{id}/page": Page,
    "POST /sessions/{id}/action": ActionResult,
    "GET /sessions/{id}": SessionInfo,
    "POST /sessions/{id}/control": Control,
    "GET /sessions/{id}/tabs": TabsAnswer,
    "POST /sessions/{id}/tabs": TabAnswer,
    "POST /sessions/{id}/tabs/{tab}/activate": TabAnswer,
    "GET /sessions/{id}/sites": SitesAnswer,
    "POST /sessions/{id}/sites": SiteAnswer,
    "GET /saved-tabs?project={project}": SavedTabsAnswer,
    "POST /saved-tabs": SavedTabAnswer,
}


@pytest.mark.parametrize(
    "example", [e for _, _, e in _examples("response") if e.status is not None and e.status < 400],
    ids=lambda e: e.where,
)
def test_every_answer_parses_into_the_model_the_client_reads_it_with(example):
    created = example.where == "POST /sessions" and not example.body["resumed"]
    assert example.status == (201 if created else 200)
    if example.where.startswith("DELETE "):
        assert example.body == {"ok": True}
        return
    ANSWER_MODELS[example.where].model_validate(example.body)


#: action.json's sentence on the page after a step: the model's next read,
#: which anton holds a watch against as it holds a page read.
PAGE_AFTER_KEYS = (
    "That page carries every key a GET /sessions/{id}/page answer carries, each frame's secret and "
    "unlisted_secret_frame included."
)


def test_anton_reads_every_key_a_page_answer_carries():
    """A key a host sends that the models don't declare is dropped as the
    answer is read, so a field the hosts send for anton's checks, such as a
    frame's secret or the page's unlisted_secret_frame, would never reach
    them. A step's page after becomes the model's read, so it carries the
    keys every page read carries: a host that leaves the flags out of it
    takes the watch from every hand-over after a step. An action answer's
    own keys are ActionResult's."""
    reads = {
        f"page.json {name}": example.body for name, example in _load("page").examples.items()
        if example.kind == "response" and (example.status or 200) < 400
    }
    afters = {
        f"action.json {name}": example.body["page"] for name, example in _load("action").examples.items()
        if example.kind == "response" and example.body.get("page") is not None
    }
    assert afters
    for name, body in {**reads, **afters}.items():
        assert set(body) <= set(Page.model_fields), name
        assert all(set(el) <= set(Element.model_fields) for el in body["elements"]), name
        for frame in body.get("frames") or []:
            assert set(frame) <= set(Frame.model_fields), name
            assert all(set(el) <= set(FrameElement.model_fields) for el in frame.get("elements", [])), name
    for name, example in _load("action").examples.items():
        if example.kind == "response" and (example.status or 200) < 400:
            assert set(example.body) <= set(ActionResult.model_fields), name
    assert PAGE_AFTER_KEYS in _load("action").description
    every_read_carries = set.intersection(*(set(body) for body in reads.values()))
    assert {"frames", "unlisted_secret_frame", "focus_on"} <= every_read_carries
    for name, body in afters.items():
        assert every_read_carries <= set(body), name
        assert body["frames"] and all("secret" in frame for frame in body["frames"]), name
        assert type(body["unlisted_secret_frame"]) is bool, name


def test_the_page_fixture_reads_as_the_model_sees_it():
    pages = _load("page").examples
    signin = Page.model_validate(pages["a sign-in page with a check frame"].body)
    cart = Page.model_validate(pages["a page with no check"].body)
    assert human_check(signin) == "Cloudflare"
    assert human_check(cart) == ""
    text = format_page(signin)
    assert '[3] textbox "Password" (password)' in text
    assert '[4] textbox "One-time code" (secret field)' in text
    assert '[2] textbox "Email" value="ada@example.test"' in text
    assert PAGE_TEXT_HEADING in text
    assert [el.id for el in signin.elements if el.secret] == [3, 4]
    assert "… more elements not shown" in format_page(cart)


def test_the_frame_fixture_reads_as_the_model_sees_it():
    """A read frame's controls carry no number, its text sits under its own
    untrusted heading, a read frame a host cut short says more elements
    exist, an on-screen unread frame is one line and an off-screen one none,
    and all frames together show at most FRAMES_TEXT_CHARS of text. The
    fixture carries a frame with offscreen true and a read frame with
    truncated true, so each host's copy pins the names anton reads."""
    page = Page.model_validate(_load("page").examples["a page with a frame"].body)
    text = format_page(page)
    form = text.index('Frame "https://forms.example.test/newsletter" (no numbers: act by pixel):')
    assert text.index('- textbox "Email"', form) < text.index('- button "Subscribe"', form)
    heading = text.index(FRAME_TEXT_HEADING, form)
    assert text.index("Get the weekly digest. Email Subscribe", heading) == heading + len(FRAME_TEXT_HEADING) + 1
    assert 'Frame "https://js.stripe.com/v3/elements-inner-card" (not read)' in text
    assert 'Frame "about:srcdoc" (not read)' in text
    poll = text.index('Frame "https://poll.example.test/vote" (no numbers: act by pixel):')
    assert text[poll:].splitlines()[1:5] == [
        '- combobox "Country" options=["Mexico", "Canada"]', '- checkbox "Email me the results"', '- button "Vote"',
        "… more elements not shown",
    ]
    assert "https://comments.example.test/thread" not in text
    assert [(frame.read, frame.offscreen, frame.truncated) for frame in page.frames] == [
        (True, False, False), (False, False, False), (True, False, True), (False, True, False), (False, False, False),
    ]
    # Frame controls are reached only by position, so none carries a number.
    assert not [line for line in text.splitlines() if line.startswith("- [")]
    assert all(not hasattr(el, "id") for frame in page.frames for el in frame.elements)
    # The sign-in page lists its check frame under frames, not as an element.
    signin = Page.model_validate(_load("page").examples["a sign-in page with a check frame"].body)
    assert [f.read for f in signin.frames] == [False] and len({el.id for el in signin.elements}) == len(signin.elements)

    many = page.model_copy(update={"frames": [
        Frame(url=f"https://forms.example.test/form-{i}", read=True, text=letter * 1000) for i, letter in enumerate("QXZ")
    ]})
    shown = format_page(many)
    assert "Q" * 1000 in shown and "X" * 1000 in shown and "Z" not in shown
    assert 'Frame "https://forms.example.test/form-2" (no numbers: act by pixel):' in shown


def test_the_model_reads_as_much_of_a_frame_as_a_host_sends():
    assert TEXT_PER_FRAME == _load("page").limits["text_per_frame"]


def test_anton_holds_the_payment_frame_hosts_no_host_reads():
    """A frame on one of these hosts is a payment, so anton watches no
    hand-over on a page that lists one (tool.py _wait_for)."""
    assert list(PAYMENT_FRAME_HOSTS) == _load("page").limits["payment_frame_hosts"]


#: page.json's three answers for a frame's secret: a frame nobody looked into
#: in time reads as unknown, never as clean, and so does one whose whole
#: document the look couldn't see. A false agrees with the host's own
#: screenshot and watch on the frame's fields: a screenshot that blacks out a
#: frame still loading, which holds no field yet, masks no field there.
FRAME_SECRET = (
    "A host sends secret with each frame it lists, read or not: true when that frame or a frame inside it at any "
    "depth is on a payment_frame_hosts host or holds a secret, card-named or sign-in field; otherwise false when it "
    "looked into the whole document of that frame and of each frame inside it within frames_phase_ms and found "
    "neither; and otherwise it leaves secret out, since it couldn't look into that frame, or a frame inside it, in "
    "that time. A host sends false only when its screenshot would mask no field in that frame and its hand-over "
    "watch would count none there: it sends true when its look, its screenshot's look or its watch's saw a secret, "
    "card-named or sign-in field there, and leaves secret out when its look couldn't see the whole document, such as "
    "a closed shadow root it couldn't enter, a frame inside it that it couldn't read, or a first document the page "
    "wrote into. A frame whose page is still loading holds no field yet, so its secret is true when the address its "
    "element names is on a payment_frame_hosts host, and false otherwise, unless the page wrote into the frame's "
    "first document, which a frame whose page answered with no content (204) keeps: a host reads that document as "
    "any other."
)
#: page.json's sentence on its examples of a frame's look.
FRAME_LOOK_EXAMPLES = (
    "Each example of a frame's look gives a page body's HTML, whose first frame element is the frame a host lists, "
    "and the secret answers a host may send for that frame when each look finishes in time, null for leaving it "
    "out; a frame element whose src is /no-content loads a page that answers 204 No Content."
)
#: Where each example of a frame's look goes.
FRAME_LOOK_WHERE = "a frame's look"
#: page.json's examples of a frame's look, by the answers a host may send:
#: never false for a frame that holds a card number its look sees only in a
#: closed shadow root, in a frame inside it or in a first document the page
#: wrote into, on an element of its body or on the body itself outside any
#: form, and false for their twins that hold a search box so.
FRAME_LOOKS = {
    "a frame of the page's origin whose card number sits in a closed shadow root": [True, None],
    "another origin's frame whose card number sits in a closed shadow root": [True, None],
    "a frame that holds a frame whose card number sits in a closed shadow root": [True, None],
    "a frame whose page answered 204 and whose first document the page wrote a card number into": [True, None],
    "a frame of the page's origin whose search box sits in a closed shadow root": [False],
    "a frame whose page answered 204 and whose first document the page wrote a search box into": [False, None],
    "a frame outside any form whose page answered 204 and whose first document's body holds a card number in its "
    "closed shadow root": [True, None],
    "a frame outside any form whose page answered 204 and whose first document's body holds a search box in its "
    "closed shadow root": [False, None],
}
#: Each listed frame's secret in page.json's page examples, None where the
#: host left it out: the newsletter, poll and comments frames and the
#: check frame were looked into and found clean, the payment and card
#: frames are marked, and the unplaced srcdoc frame answered too late.
FRAME_SECRETS = {
    "a sign-in page with a check frame": [False],
    "a page with a frame": [False, True, False, False, None],
    "a checkout whose card number sits in another frame": [True, True, False],
}


def test_a_frame_its_host_marks_secret_takes_the_watch_away():
    """A card field in a frame on the shop's own host, or a payment frame
    inside a frame the host read, looks to anton like an ad's frame. The
    host marks it secret, and anton watches no hand-over on that page
    (tool.py _wait_for), while the ad's frame alone, which its host looked
    into and found clean (secret false), keeps the watch. A host says false
    only after a look that finished in time, and leaves secret out for a
    frame whose look ran late."""
    pages = _load("page")
    assert "and leaves secret out for any other frame and for one it can't look into" not in pages.description
    assert FRAME_SECRET in pages.description
    responses = {name: e for name, e in pages.examples.items() if e.kind == "response" and e.body.get("frames")}
    assert {name: [frame.get("secret") for frame in e.body["frames"]] for name, e in responses.items()} == FRAME_SECRETS
    page = Page.model_validate(pages.examples["a checkout whose card number sits in another frame"].body)
    assert [(frame.read, frame.secret) for frame in page.frames] == [(False, True), (True, True), (False, False)]
    state = browser_tool._BrowserState(client=_client(_Recorder()), session_id=PROFILE, page=page)
    with pytest.raises(browser_tool._NoWatch, match="the page has a frame with a secret or sign-in field in it"):
        browser_tool._wait_for(state, {"element": 2, "state": "filled"})
    state.page = page.model_copy(update={"frames": page.frames[2:]})
    assert browser_tool._wait_for(state, {"element": 2, "state": "filled"}) is not None


#: page.json's sentences on which frames are on a payment host: Stripe's
#: pricing table and buy button, the metrics frame inside each and PayPal's
#: Pay Later message aren't, and every other address there is.
PAYMENT_FRAME_EXEMPT_RULE = (
    "A frame is on a payment_frame_hosts host when its address's hostname, with any trailing dot dropped, is one of "
    "them or a name under one, unless payment_frame_exempt, read case-sensitive, matches the origin and path of "
    "that address, the address of the page the frame loaded or, while it loads, the one its element names. "
    "payment_frame_exempt matches the frames of Stripe's pricing table and buy button, which show a merchant's "
    "prices and a button and hold no card field, the metrics frame (m-outer-*) that Stripe's script adds inside "
    "each and to every page it loads on, which holds none either, and PayPal's Pay Later message "
    "(www.paypal.com/credit-presentment/smart/message), one line on paying later that opens PayPal's terms and "
    "holds no field, and no other address: Stripe's Elements frames (elements-inner-*), its controller frame, its "
    "Checkout, PayPal's buttons, card fields, checkout and Pay Later terms (credit-presentment/smart/modal) and "
    "every other address on a payment host stay on one. So a host reads such a frame, or leaves it unread, as it "
    "does any other site's frame, its secret says what the host's look into it found, and Anton keeps a watch "
    "beside it when that is false."
)
#: page.json's sentence on the booking and payout frames that stay on a
#: payment host though they show no card field at first.
PAYMENT_FRAME_LATER_STEP_RULE = (
    "Square's booking flow and Stripe Connect's embedded components stay on one too, though a booking or a payouts "
    "list shows no card field at first: a Square booking can ask for a card on file or a prepayment at its last "
    "step, and a Connect component such as payouts adds a bank account or a debit card, each in the same frame or a "
    "frame inside it, and Connect loads every component into the same address (ui_layer_*), so no address tells "
    "payouts from onboarding."
)
#: The frames of Stripe's pricing table and buy button, and the metrics
#: frame Stripe.js nests inside each: js.stripe.com/v3/, the frame's name
#: (pricing-table-app, buy-button-app or m-outer) and the build's hex hash,
#: as Stripe's own loaders (js.stripe.com/v3/pricing-table.js and
#: buy-button.js) and the Stripe.js each app frame loads named them on 20
#: Nov 2026; and PayPal's Pay Later message, whose address PayPal's messages
#: script (www.paypal.com/sdk/js with components=messages) builds from
#: www.paypal.com and /credit-presentment/smart/message, its settings in the
#: query, on the same day.
PAYMENT_FRAME_EXEMPT = (
    r"^https://(js\.stripe\.com/v3/(pricing-table-app|buy-button-app|m-outer)-[0-9a-f]+\.html"
    r"|www\.paypal\.com/credit-presentment/smart/message)$"
)
#: Where each example of a frame's address goes.
PAYMENT_FRAME_ADDRESS_WHERE = "a frame's address"
#: page.json's examples of frame addresses, by whether each is on a payment host.
PAYMENT_FRAME_ADDRESSES = {
    "frame addresses on a payment host": True,
    "frame addresses on a payment host that the payment-host rule leaves out": False,
    "frame addresses on a payment host whose flow can take a card or bank details at a later step": True,
}
#: The live shapes the payment-host rule leaves out, and the near ones it
#: holds: PayPal's buttons, card fields, checkout and Pay Later terms, the
#: message on PayPal's sandbox, and paths that merely start or end like the
#: message's.
PAYPAL_MESSAGE = "https://www.paypal.com/credit-presentment/smart/message"
PAYPAL_HELD = [
    "https://www.paypal.com/smart/buttons", "https://www.paypal.com/smart/card-field",
    "https://www.paypal.com/smart/card-fields", "https://www.paypal.com/checkoutnow",
    "https://www.paypal.com/credit-presentment/smart/modal",
    "https://www.sandbox.paypal.com/credit-presentment/smart/message",
    "https://www.paypal.com/credit-presentment/smart/message/card",
    "https://paypal.com/credit-presentment/smart/message",
]


def test_stripe_s_table_and_button_and_paypal_s_message_are_the_only_payment_host_frames_read_as_any_site_s():
    """A security control allows the person's use and refuses the harm. A
    SaaS pricing page shows its plans and prices in Stripe's pricing table,
    a large js.stripe.com frame that holds no field, so the payment-host rule
    masked the content the page exists to show and took the watch from its
    contact form. payment_frame_exempt leaves out exactly those frames, the
    pricing table's and the buy button's, by their exact addresses, read
    case-sensitive and whole, and the metrics frame Stripe.js nests inside
    each, which by the any-depth rule would otherwise mark the pricing
    table's frame secret on every live page. A product page shows PayPal's
    Pay Later message in a www.paypal.com frame that holds one line and no
    field, so the rule blacked it out too, and payment_frame_exempt leaves
    out its exact address. Elements' card frames, Checkout, Stripe's
    controller frame, PayPal's buttons, card fields and checkout, and any
    address shaped near them stay on a payment host. So do Square's booking
    flow and Stripe Connect's components, which show no card field at first
    but take a card or bank details in that frame, or a frame inside it, at a
    later step."""
    page = _load("page")
    assert page.limits["payment_frame_exempt"] == PAYMENT_FRAME_EXEMPT
    assert PAYMENT_FRAME_EXEMPT_RULE in page.description
    assert PAYMENT_FRAME_LATER_STEP_RULE in page.description
    examples = {name: e for name, e in page.examples.items() if e.where == PAYMENT_FRAME_ADDRESS_WHERE}
    assert set(examples) == set(PAYMENT_FRAME_ADDRESSES)
    for name, example in examples.items():
        assert example.kind == "classification" and set(example.body) == {"on_payment_host", "urls"}, name
        assert example.body["on_payment_host"] is PAYMENT_FRAME_ADDRESSES[name], name
        for url in example.body["urls"]:
            assert _on_a_payment_host(url) is PAYMENT_FRAME_ADDRESSES[name], url
    left_out = examples["frame addresses on a payment host that the payment-host rule leaves out"].body["urls"]
    assert all(_on_a_payment_host(url, exempt=False) for url in left_out)
    # The pattern reads the origin and path alone: Stripe's pricing table
    # loads its frame with a query (?prctbl_id=), which a host that read the
    # whole address would hold.
    assert any(urlsplit(url).query for url in left_out)
    assert not any(re.search(PAYMENT_FRAME_EXEMPT, url) for url in left_out if urlsplit(url).query)
    assert PAYPAL_MESSAGE in left_out and any(url.startswith(f"{PAYPAL_MESSAGE}?") for url in left_out)
    on = examples["frame addresses on a payment host"].body["urls"]
    assert set(PAYPAL_HELD) <= set(on)
    later = examples["frame addresses on a payment host whose flow can take a card or bank details at a later step"]
    hosts = {urlsplit(url).hostname for url in later.body["urls"]}
    assert {"app.squareup.com", "squareup.com", "connect-js.stripe.com"} <= hosts
    # Read ignoring case, or anywhere in the address, the pattern would take
    # addresses that stay on a payment host.
    for loose in (
        lambda address: re.search(PAYMENT_FRAME_EXEMPT, address, re.IGNORECASE),
        lambda address: re.search(PAYMENT_FRAME_EXEMPT.removeprefix("^").removesuffix("$"), address),
    ):
        assert any(loose(url) for url in on)


def test_anton_keeps_a_watch_beside_a_frame_the_payment_host_rule_leaves_out():
    """anton reads the same payment_frame_exempt (page.py), case-sensitive,
    so it refuses a watch for a payment provider's frame (tool.py
    _payment_frame) at every address page.json gives as on a payment host,
    and keeps it beside each frame the rule leaves out (Stripe's pricing
    table, buy button and metrics frame, PayPal's Pay Later message) once its
    host looked into it and found it clean (secret false)."""
    page = _load("page")
    exempt = page_module.PAYMENT_FRAME_EXEMPT
    assert exempt.pattern == page.limits["payment_frame_exempt"] and not exempt.flags & re.IGNORECASE
    checkout = Page.model_validate(page.examples["a checkout whose card number sits in another frame"].body)
    clean = checkout.frames[2]
    addresses = [e for e in page.examples.values() if e.where == PAYMENT_FRAME_ADDRESS_WHERE]
    assert len(addresses) == len(PAYMENT_FRAME_ADDRESSES)
    for example in addresses:
        for url in example.body["urls"]:
            framed = checkout.model_copy(update={"frames": [clean.model_copy(update={"url": url})]})
            assert browser_tool._payment_frame(framed) is example.body["on_payment_host"], url
            state = browser_tool._BrowserState(client=_client(_Recorder()), session_id=PROFILE, page=framed)
            if example.body["on_payment_host"]:
                with pytest.raises(browser_tool._NoWatch, match="the page has a payment provider's frame"):
                    browser_tool._wait_for(state, {"element": 2, "state": "filled"})
            else:
                assert browser_tool._wait_for(state, {"element": 2, "state": "filled"}) is not None, url


class _FrameLook(NamedTuple):
    """The first frame of a frame's look example, as its HTML gives it."""

    frame: _FrameOwner
    #: The fields of its document at any depth: in a closed shadow root, in a
    #: frame inside it, or written into its first document by the page.
    fields: list[dict[str, str]]
    #: How its look reaches them: "closed root", "frame inside", "written"
    #: (into a closed root on an element the page adds to the first
    #: document's body) or "written on the body" (into the body's own closed
    #: root).
    shape: str


def _frame_fields(srcdoc: str) -> list[dict[str, str]]:
    """The fields of a srcdoc's document and of each srcdoc frame inside it."""
    document = _FramesOf(srcdoc)
    return document.fields + [field for frame in document.frames for field in _frame_fields(frame.srcdoc or "")]


def _frame_look(html: str) -> _FrameLook:
    """The first frame of a page body's HTML, its fields and how its look
    reaches them."""
    frame = _FramesOf(html).frames[0]
    if frame.src == "/no-content":
        written = re.search(r"(\.body)?\.attachShadow\(\{mode: 'closed'\}\)\.innerHTML = '([^']*)'", html)
        assert written is not None and "contentDocument" in html
        return _FrameLook(frame, _FramesOf(written.group(2)).fields, "written on the body" if written[1] else "written")
    srcdoc = frame.srcdoc or ""
    inside = _FramesOf(srcdoc).frames
    assert re.search(r"shadowrootmode=(['\"]|&quot;)closed", srcdoc + "".join(f.srcdoc or "" for f in inside))
    return _FrameLook(frame, _frame_fields(srcdoc), "frame inside" if inside else "closed root")


def test_a_frame_s_secret_is_false_only_when_its_look_saw_its_whole_document():
    """A host's look into a frame that couldn't enter a closed shadow root,
    read a frame inside it or see a first document the page wrote into
    found no card field there, and the host read secret false, while its
    screenshot masked the card number and its watch counted it. anton then
    kept a watched hand-over on the checkout, which could come back while
    the person typed their card. So a host sends false only when its own
    screenshot would mask no field there and its watch would count none,
    and true or nothing otherwise; the twins that hold a search box stay
    false, so the watch stays where nothing is secret. A frame that answered
    204 keeps its first document, an about:blank one, and a page may give
    that document's body itself a closed root with no form around the
    frame, so neither the form nor the root's host element tells a host
    the frame holds a field."""
    page = _load("page")
    assert FRAME_SECRET in page.description and FRAME_LOOK_EXAMPLES in page.description
    assert "would mask nothing in that frame" not in page.description
    examples = {name: e for name, e in page.examples.items() if e.where == FRAME_LOOK_WHERE}
    assert {name: e.body["secret"] for name, e in examples.items()} == FRAME_LOOKS
    shapes = []
    for name, example in examples.items():
        assert example.kind == "classification" and set(example.body) == {"secret", "html"}, name
        look = _frame_look(example.body["html"])
        shapes.append(look.shape)
        card = any(_card_named(field) for field in look.fields)
        assert look.fields and card is (False not in FRAME_LOOKS[name]), name
        assert not look.frame.hidden and not _on_a_payment_host(look.frame.src), name
        if look.shape == "written on the body":
            assert "<form" not in example.body["html"] and "outside any form" in name, name
    assert sorted(set(shapes)) == ["closed root", "frame inside", "written", "written on the body"]
    # Another origin's frame is a sandboxed one, whose origin is opaque.
    assert "sandbox" in examples["another origin's frame whose card number sits in a closed shadow root"].body["html"]
    body = page.examples["a checkout whose card number sits in another frame"].body
    ad = body["frames"][2]
    for name, answers in FRAME_LOOKS.items():
        for secret in answers:
            listed = {key: value for key, value in ad.items() if key != "secret"}
            if secret is not None:
                listed["secret"] = secret
            state = browser_tool._BrowserState(
                client=_client(_Recorder()), session_id=PROFILE, page=Page.model_validate({**body, "frames": [listed]}),
            )
            if secret is False:
                assert browser_tool._wait_for(state, {"element": 2, "state": "filled"}) is not None, name
            else:
                with pytest.raises(browser_tool._NoWatch):
                    browser_tool._wait_for(state, {"element": 2, "state": "filled"})


def test_a_frame_its_host_couldn_t_look_into_takes_the_watch_away():
    """A card frame on the shop's own host whose look ran past
    frames_phase_ms carries no secret, and anton can't tell it from an ad's
    frame by its address, so a watched hand-over on its checkout's ZIP code
    could come back before the card number. Anton watches none on a page
    that lists a frame whose secret isn't false, as with one marked true."""
    body = _load("page").examples["a checkout whose card number sits in another frame"].body
    ad = body["frames"][2]
    assert ad["secret"] is False
    state = browser_tool._BrowserState(
        client=_client(_Recorder()), session_id=PROFILE, page=Page.model_validate({**body, "frames": [ad]}),
    )
    assert browser_tool._wait_for(state, {"element": 2, "state": "filled"}) is not None
    late = {key: value for key, value in ad.items() if key != "secret"}
    state.page = Page.model_validate({**body, "frames": [late]})
    with pytest.raises(browser_tool._NoWatch, match="couldn't tell whether a frame on the page holds a secret"):
        browser_tool._wait_for(state, {"element": 2, "state": "filled"})


#: page.json's sentences on a page's unlisted_secret_frame: the frames
#: frames leaves out, the three answers, and the pages each answer covers.
UNLISTED_SECRET_FRAME = (
    "A page carries unlisted_secret_frame for the page's child frames that frames leaves out because they aren't "
    "rendered, such as one inside a display: none, hidden or closed details element: true when one of them sits "
    "inside a form element, a form being among its element's ancestors with a shadow root's host counted as the "
    "parent of what the root holds, and it or a frame inside it at any depth is on a payment_frame_hosts host, by "
    "the address its element names or the page it loaded, or holds a secret, card-named or sign-in field (one whose "
    "page is still loading counts by its element's address alone); otherwise false when the host looked into each "
    "of them inside a form within frames_phase_ms and found neither, a page with none included; and otherwise it "
    "leaves unlisted_secret_frame out, since it couldn't look into one in that time. A frame that frames lists "
    "never counts toward unlisted_secret_frame, even one listed unread with box null, since its own secret covers "
    "it. So a checkout whose card "
    "option is collapsed, with a payment provider's frame under a display: none option inside its form, carries "
    "true, while a page that only loads a payment script, which adds its hidden frames to the page's body, carries "
    "false, as does one whose hidden frames inside a form are a human check's or an analytics script's. A collapsed "
    "card option outside any form carries false, and a payment provider's frame hidden inside any form carries "
    "true. Each example of a page's frame elements gives the HTML of a page's body and the unlisted_secret_frame a "
    "host sends for it when each look finishes in time."
)
#: Each page example's unlisted_secret_frame. The article lists its srcdoc
#: frame unread with box null, since the host couldn't place it in time,
#: and a listed frame never counts toward the flag, so it carries false.
UNLISTED_SECRET_FRAMES = {
    "a sign-in page with a check frame": False,
    "a page with no check": False,
    "a page with a frame": False,
    "a checkout page with a card field named card_number": False,
    "a checkout whose card number sits in another frame": False,
    "a checkout read while its card option is collapsed": True,
}
#: Where each example of a page's HTML and its unlisted_secret_frame goes.
PAGE_FLAG_WHERE = "a page's frame elements"
#: The pages unlisted_secret_frame holds the watch on: a checkout whose card
#: option is collapsed, whose card frame neither read lists, by a provider's
#: frame or the shop's own, under display: none, hidden, a closed details
#: element or a shadow root.
COLLAPSED_CARD_OPTIONS = [
    "a checkout whose card option is collapsed", "a checkout whose own card frame sits in a hidden option",
    "a checkout whose card fields sit in a closed details element",
    "a checkout whose collapsed card option sits in a shadow root",
]
#: The pages it leaves the watch on: ones that only load a payment script,
#: whose hidden frames sit in the page's body, outside any form, and ones
#: whose hidden frames inside a form hold neither a payment nor a secret.
PAYMENT_SCRIPT_PAGES = [
    "a product page that loads Stripe.js", "a page whose whole body is one form that loads Stripe.js",
    "a page whose PayPal buttons sit in a hidden mini cart", "a contact form with an invisible reCAPTCHA",
    "a page with hidden analytics and sign-in frames", "a page that preloads Razorpay's checkout",
]
#: The page that holds only Stripe's buy button, hidden in its form until a
#: plan is chosen: its frame holds no card field, and payment_frame_exempt
#: leaves it out of the payment-host rule, so the watch stays.
PAYMENT_FRAME_EXEMPT_PAGES = ["a pricing form whose Stripe buy button stays hidden until a plan is chosen"]
#: The rule's two trade-offs, pinned so both hosts answer them alike. A
#: collapsed card option outside any form goes uncounted, so a watched
#: hand-over there can come back before the card number. A payment
#: provider's frame hidden inside any form counts, so a watched hand-over
#: there is refused and the person's Done ends the hand-over.
PAGE_FLAG_TRADE_OFFS = {
    "a checkout whose collapsed card option sits in no form": False,
    "a product form whose PayPal button stays hidden until a size is chosen": True,
}
#: The pages that only load a payment script, which a flag for every
#: payment provider's frame, or for every hidden one, refuses a watch on.
EVERY_PAYMENT_FRAME_FLAGS = [
    "a product page that loads Stripe.js", "a page whose whole body is one form that loads Stripe.js",
    "a page whose PayPal buttons sit in a hidden mini cart", "a page that preloads Razorpay's checkout",
]
_VOID_ELEMENTS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr",
})


class _FrameOwner(NamedTuple):
    """A frame element as a page's HTML gives it."""

    src: str
    srcdoc: str | None
    #: Whether it or an element around it hides it, so frames leaves it out.
    hidden: bool
    #: Whether a form element sits around it.
    in_form: bool


class _FramesOf(HTMLParser):
    """The frame and input elements of a page's HTML, read as page.json's
    examples write them: an element hides what it holds with the hidden
    attribute, an inline display: none, visibility: hidden or opacity: 0, or
    as a closed details element (no example puts a frame in a summary), and
    a declarative shadow root's template is its host's content. Chrome draws
    each example so too: it leaves each such frame undrawn."""

    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.around: list[tuple[str, bool]] = []
        self.frames: list[_FrameOwner] = []
        self.fields: list[dict[str, str]] = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        style = re.sub(r"\s|!important", "", attributes.get("style", "")).lower().split(";")
        hides = tag != "template" and (
            "hidden" in attributes or (tag == "details" and "open" not in attributes)
            or any(rule in style for rule in ("display:none", "visibility:hidden", "opacity:0"))
        )
        if tag == "iframe":
            self.frames.append(_FrameOwner(
                src=attributes.get("src", ""), srcdoc=attributes.get("srcdoc"),
                hidden=hides or any(hidden for _, hidden in self.around),
                in_form=any(around == "form" for around, _ in self.around),
            ))
        if tag in {"input", "textarea", "select"}:
            self.fields.append(attributes)
        if tag not in _VOID_ELEMENTS:
            self.around.append((tag, hides))

    def handle_endtag(self, tag: str) -> None:
        for at in range(len(self.around) - 1, -1, -1):
            if self.around[at][0] == tag:
                del self.around[at:]
                return


def _on_a_payment_host(url: str, *, exempt: bool = True) -> bool:
    """Whether a frame at `url` is on a payment_frame_hosts host: its
    hostname, with any trailing dot dropped, is one of them or a name under
    one, unless payment_frame_exempt, read case-sensitive, matches the origin
    and path of `url`. exempt False drops the last."""
    limits = _load("page").limits
    # urlsplit keeps a ;param in the path, as a browser's URL does.
    address = urlsplit(url)
    host = (address.hostname or "").rstrip(".")
    on = bool(host) and any(host == h or host.endswith(f".{h}") for h in limits["payment_frame_hosts"])
    port = f":{address.port}" if address.port is not None else ""
    origin_and_path = f"{address.scheme}://{address.hostname}{port}{address.path}"
    return on and not (exempt and re.search(limits["payment_frame_exempt"], origin_and_path) is not None)


def _holds_a_secret(html: str) -> bool:
    """Whether a frame's document, given as its HTML, holds a password, a
    one-time code's, a card's or a sign-in's field, or a frame on a payment
    provider's host or holding one, at any depth."""
    page = _FramesOf(html)
    secret = re.compile(r"(^|\s)(current-password|new-password|one-time-code|cc-\S*|username|webauthn)(\s|$)")
    return any(
        field.get("type", "").lower() == "password" or secret.search(field.get("autocomplete", "").lower())
        or _card_named(field)
        for field in page.fields
    ) or any(_on_a_payment_host(frame.src) or _holds_a_secret(frame.srcdoc or "") for frame in page.frames)


def _unlisted_secret_frame(html: str, *, in_form: bool = True, unrendered: bool = True, exempt: bool = True) -> bool:
    """page.json's unlisted_secret_frame for a page's HTML, every look in
    time: a frame element frames leaves out (hidden), inside a form, that is
    on a payment provider's host or whose document holds a secret field or
    such a frame. in_form, unrendered or exempt (payment_frame_exempt) False
    drops that condition."""
    return any(
        (frame.hidden or not unrendered) and (frame.in_form or not in_form)
        and (_on_a_payment_host(frame.src, exempt=exempt) or _holds_a_secret(frame.srcdoc or ""))
        for frame in _FramesOf(html).frames
    )


def test_a_page_says_whether_a_frame_it_doesn_t_list_may_be_a_payment_inside_a_form():
    """A checkout whose card option is collapsed draws no card frame, so
    neither the model's read nor the read as the hand-over starts lists it,
    and a watched hand-over on the ZIP code would come back before the card
    number. Each host tells anton so with unlisted_secret_frame. Its rule
    counts only a frame frames leaves out that sits inside a form: Stripe.js
    adds its hidden controller frames to every page it loads on, a checkout
    or not, so counting every payment provider's frame, or every hidden one,
    takes the watch from most shops' pages. Each example's HTML reads as its
    flag says, by the rule as worded; both hosts' tests load the same HTML in
    a browser."""
    pages = _load("page")
    assert UNLISTED_SECRET_FRAME in pages.description
    responses = {name: e for name, e in pages.examples.items() if e.kind == "response"}
    assert {name: e.body.get("unlisted_secret_frame") for name, e in responses.items()} == UNLISTED_SECRET_FRAMES
    assert all(type(e.body.get("unlisted_secret_frame", False)) is bool for e in responses.values())
    collapsed = responses["a checkout read while its card option is collapsed"].body
    assert collapsed["frames"] == [] and not any(el.get("value_hidden") for el in collapsed["elements"])
    assert Page.model_validate(collapsed).frames == []
    # The article's only frame the host couldn't place is listed, unread
    # with box null and no secret, so it doesn't count toward the flag.
    article = responses["a page with a frame"].body
    assert [frame for frame in article["frames"] if frame["box"] is None] == [
        {"url": "about:srcdoc", "read": False, "box": None},
    ]

    shapes = {name: e for name, e in pages.examples.items() if e.where == PAGE_FLAG_WHERE}
    assert set(shapes) == {
        *COLLAPSED_CARD_OPTIONS, *PAYMENT_SCRIPT_PAGES, *PAGE_FLAG_TRADE_OFFS, *PAYMENT_FRAME_EXEMPT_PAGES,
    }
    for name, example in shapes.items():
        assert example.kind == "classification" and set(example.body) == {"unlisted_secret_frame", "html"}, name
        flag = name in COLLAPSED_CARD_OPTIONS or PAGE_FLAG_TRADE_OFFS.get(name, False)
        assert example.body["unlisted_secret_frame"] is flag, name
        assert _unlisted_secret_frame(example.body["html"]) is flag, name
    # Neither read lists a frame of a collapsed card option: each is hidden.
    for name in COLLAPSED_CARD_OPTIONS:
        assert all(frame.hidden for frame in _FramesOf(shapes[name].body["html"]).frames), name
    # Counting every payment provider's frame, or every hidden one, holds the
    # collapsed card options too, but takes the watch from shops' pages.
    for broader in ({"in_form": False}, {"in_form": False, "unrendered": False}):
        flags = {name: _unlisted_secret_frame(example.body["html"], **broader) for name, example in shapes.items()}
        assert all(flags[name] for name in COLLAPSED_CARD_OPTIONS), broader
        assert [name for name in PAYMENT_SCRIPT_PAGES if flags[name]] == EVERY_PAYMENT_FRAME_FLAGS, broader
    # Without payment_frame_exempt, a hidden buy button takes the watch.
    for name in PAYMENT_FRAME_EXEMPT_PAGES:
        assert _unlisted_secret_frame(shapes[name].body["html"], exempt=False), name


def test_a_page_whose_unlisted_frames_may_hold_a_payment_takes_the_watch_away():
    """Anton watches no hand-over on a page whose unlisted_secret_frame is
    true, or left out because a look ran late, and keeps the watch only when
    the host says false."""
    body = _load("page").examples["a checkout read while its card option is collapsed"].body
    page = Page.model_validate(body)
    zip_code = next(el for el in page.elements if el.name == "ZIP code")
    state = browser_tool._BrowserState(client=_client(_Recorder()), session_id=PROFILE, page=page)
    wait = {"element": zip_code.id, "state": "filled"}
    with pytest.raises(browser_tool._NoWatch, match="may hold a payment or sign-in frame the browser doesn't show"):
        browser_tool._wait_for(state, wait)
    state.page = Page.model_validate({key: value for key, value in body.items() if key != "unlisted_secret_frame"})
    with pytest.raises(browser_tool._NoWatch, match="may hold a payment or sign-in frame the browser doesn't show"):
        browser_tool._wait_for(state, wait)
    state.page = Page.model_validate({**body, "unlisted_secret_frame": False})
    assert browser_tool._wait_for(state, wait) is not None


#: page.json's sentence on the pages anton watches no hand-over on, and what
#: it does there. A host that leaves frames out hasn't said where its frames
#: are, so anton reads that page as one that lists a frame whose secret isn't
#: false.
WATCH_REFUSED = (
    "Anton watches no hand-over's wait_for on a page that leaves frames out, lists a frame whose secret isn't false, "
    "or carries an unlisted_secret_frame that isn't false: it hands the browser over without the watch, and its "
    "answer to the model says why."
)
#: control.json's sentence on the same: the person still gets the browser,
#: and their Done ends the hand-over.
WATCH_REFUSED_ON_THE_CONTROL = (
    "Anton sends no wait_for when its read of the page lists a secret field, cuts its element list short "
    "(truncated), leaves frames out, lists a frame on a payment_frame_hosts host or one whose secret isn't false, "
    "or carries an unlisted_secret_frame that isn't false: it hands the browser over without wait_for, and its "
    "answer to the model says why."
)


def test_a_watch_anton_refuses_leaves_the_hand_over_going_ahead_without_it():
    """Anton refuses a watch on a page whose read leaves frames out, as on
    one that lists a frame whose secret isn't false or carries an
    unlisted_secret_frame that isn't false. A refused watch costs only the
    watch: the hand-over goes ahead without wait_for in the same call, the
    person's Done ends it, and the tool's answer tells the model why."""
    page, control = _load("page").description, _load("control").description
    assert (
        "Anton watches no hand-over's wait_for on a page that lists a frame whose secret isn't false, or whose "
        "unlisted_secret_frame isn't false."
    ) not in page
    assert WATCH_REFUSED in page
    assert WATCH_REFUSED_ON_THE_CONTROL in control
    assert "A host that does not know wait_for answers 400, and the agent hands over again without it." in control


#: The bounds both hosts tell by whether the person sees a frame. Both hosts
#: name them FRAME_MIN_SCALE, FAINT_OPACITY, READABLE_SPREAD,
#: READABLE_BLUR_PX and SAMPLE_GRID.
FRAME_VISIBILITY = {
    "frame_min_scale": 0.5, "faint_opacity": 0.1, "readable_spread": 0.5, "readable_blur_px": 2, "sample_grid": 5,
}


def test_the_page_fixture_names_every_frame_limit_the_hosts_hold():
    """Each host pins its frame constants against these, the time a host
    gives a read's frames included, the bounds it finds a frame the person
    can't see by, and the card-field rule that keeps a frame unread and a
    focused type out of a field. A visibility bound that one host changes
    and the other doesn't fails that host's copy of this fixture."""
    page = _load("page")
    limits = page.limits
    assert set(limits) == {
        "frames_read", "elements_per_frame", "text_per_frame", "frame_min_read_px", *FRAME_VISIBILITY,
        "frames_phase_ms", "payment_frame_hosts", "payment_frame_exempt", "sign_in_frame_hosts", "card_field_name",
        "card_field_exempt", "card_field_join", "card_field_exempt_name", "card_field_article", "card_field_payment",
        "card_field_word_breaks", "card_field_attributes", "card_field_skipped_types", "card_field_exact_names",
        "card_field_exact_exempt", "card_field_apart",
    }
    assert limits["frames_phase_ms"] == 2000
    assert "frames_phase_ms" in page.description
    assert {name: limits[name] for name in FRAME_VISIBILITY} == FRAME_VISIBILITY
    assert (
        "Among its other checks, each host finds the person can't see a frame drawn at under frame_min_scale of its "
        "laid-out size either way; one drawn at faint_opacity or under, its own opacity and its filter's opacity() "
        "functions times each ancestor's; one that it or an ancestor draws through a mask, a blend mode, or filters "
        "that together leave under readable_spread of a color channel's range or blur it by more than "
        "readable_blur_px CSS pixels; and one that a hit test finds at no more than half of its sample points, one "
        "at random in each cell of a sample_grid by sample_grid grid over its part in view."
    ) in page.description


#: A space or a separator: . _ - and the brackets of a form's nested names
#: (payment[gift_card][number]).
_SEP = r"[\s._\[\]-]"
#: The words after card for its number or its code: number, num, no, code or
#: # ('Card #', Accept.js's cardCode).
_NUMBER = r"(numbers?|num|no|code|#)"
#: A word that says a security code is another code's, with no letter right
#: before or after it: a one-time code's, which reached the person apart from
#: the page (sent, texted, emailed, by SMS or from an authenticator), a human
#: check's (captcha), or a door's (gate, building). Never a card's security
#: code. Email alone isn't one: 'Security code (check your email)' names a
#: one-time code the person types, and both hosts keep it hidden, as a field
#: marked one-time-code, so a watched hand-over doesn't come back while the
#: person types it. The same words in Spanish, Portuguese, German, French
#: and Italian count too: a sending (enviado, enviamos, gesendet, geschickt,
#: envoyé, inviato and their forms), an authenticator (autenticador,
#: authentificateur, autenticatore) and a door's building or gate (edificio,
#: portón, portão, prédio, Gebäude, bâtiment, immeuble, portail, cancello).
_OTHER_CODE_WORD = (
    r"(?<![a-z])(sent|texted|e" + _SEP + r"*mailed|sms|authenticator|captcha|gate|building"
    r"|enviad[oa]s?|enviamos|enviaremos|envi[oó]|autenticador|edificio|port[oó]n|port[aã]o|pr[eé]dio"
    r"|gesendet|geschickt|zugesandt|zugeschickt|geb(ä|ae)ude"
    r"|envoy[eé]e?s?|envoyons|enverrons|authentificat(eur|ion)|b[aâ]timent|immeuble|portail"
    r"|inviat[oaie]|inviamo|invieremo|autenticatore|cancello)(?![a-z])"
)
#: CARD_FIELD_EXEMPT's qualifiers: the words that name a card that isn't a
#: payment card. A qualifier needs no word boundary, so none may occur in a
#: payment card's name (PAYMENT_CARD_NAMES), except where a payment word keeps
#: it card-named: club is Diners Club's too, which diners keeps. benefits is
#: left out, since an EBT, FSA or HSA benefits card is a payment card. An id
#: and an rx count only with no letter or digit right before them, so
#: prepaid's id never does. So does the e of an eGift or e-gift card, so a match
#: starts at that e and the e of 'the gift card' is never taken. A health
#: plan's card, and a vaccine, vaccination, immunization, disability,
#: volunteer or youth card, pays for nothing. resident
#: covers a permanent resident card. green is a green card's: Green Dot's card
#: holds no match (Dot sits between), and a label that names Amex's Green Card
#: holds amex, a payment word. pan is India's PAN card, a tax identity card,
#: and counts only with no letter or digit right before it, so Japan's never
#: does. The words of a transit, campus, access, travel or government card
#: (bus, Clipper, Oyster, top-up, campus, access, badge, key, service or
#: services, flyer or flier, ff, permit, ration, job, EHIC, Ayushman) and of a
#: shop's loyalty program (Nectar, Advantage, Payback) count only with no
#: letter or digit right before them too: Corporation's ration and AAdvantage's
#: advantage never do, since a card of either may pay. An employee's or an
#: emp ID card counts after any letter, so txtEmpIdCardNo does. The last four
#: digits of a card number (Last 4 digits of your card number) are no secret:
#: a sign-in page asks for them to tell the person's card apart. Store and
#: smart stay out, since a store card or a smart card may pay, and so does
#: OneCard, a credit card's name as well as a campus card's.
_EXEMPT_QUALIFIERS = (
    r"(((?<![a-z0-9])e" + _SEP + r"*)?gift|loyalty|rewards?|club|points|discount|library|members?(hip)?|insurance"
    r"|health(" + _SEP + r"*(care|plan))?|medical|medicare|medicaid|prescription|(?<![a-z0-9])rx|vaccin(e|ation)s?"
    r"|immuni[sz]ation|disabilit(y|ies)|volunteers?|youth|concession|pension"
    r"|seniors?|student|transit|sim|national" + _SEP + r"*id|identity|identification|(?<![a-z0-9])id|green"
    r"|residen(t|ce|cy)|social" + _SEP + r"*security|aadhaa?r|(?<![a-z0-9])pan|citizen(ship)?|voter"
    r"|(?<![a-z0-9])bus|(?<![a-z0-9])clipper|(?<![a-z0-9])oyster|(?<![a-z0-9])top" + _SEP + r"*up"
    r"|(?<![a-z0-9])campus|(?<![a-z0-9])access|(?<![a-z0-9])badge|(?<![a-z0-9])key|(?<![a-z0-9])services?"
    r"|(?<![a-z0-9])fl[yi]er|(?<![a-z0-9])ff|(?<![a-z0-9])permit|(?<![a-z0-9])ration|(?<![a-z0-9])job"
    r"|(?<![a-z0-9])ehic|(?<![a-z0-9])ayushman|(?<![a-z0-9])nectar|(?<![a-z0-9])advantage|(?<![a-z0-9])payback"
    r"|emp(loyee)?" + _SEP + r"*id|(?<![a-z0-9])last" + _SEP + r"*(4|four)" + _SEP + r"*(digits?" + _SEP + r"*)?(of"
    + _SEP + r"*)?((the|your)" + _SEP + r"*)?)"
)
#: Words that end in card and name no payment card, which a form may use:
#: the ones a dictionary's word list holds (web2's discard, placard,
#: scratchcard and timecard) and the closed compounds forms use today
#: (postcard, wildcard, scorecard, keycard, flashcard, railcard, and
#: photocard, a UK driver's license's or a railcard's). A word that may name a
#: payment card stays off the list: a smartcard, a phonecard, a bankcard or a
#: OneCard may hold stored value or a card number.
NON_PAYMENT_CARD_WORDS = [
    "postcard", "wildcard", "scorecard", "discard", "placard", "timecard", "keycard", "flashcard", "scratchcard",
    "railcard", "photocard",
]
#: Card as the card pattern reads it before a number, a code, verification
#: or a security code: wherever it sits, so a name that runs a word of its own
#: into card (txtcardnumber, ordercardnumber) still names a card's number,
#: except at the end of one of NON_PAYMENT_CARD_WORDS with no letter or digit
#: right before that word. So 'Postcard code' and discardCode name none,
#: while onetimecardnumber, a single-use card's, keeps its card number. The
#: exempt step still decides giftcardnumber.
_CARD = "".join(r"(?<!(?<![a-z0-9])" + word.removesuffix("card") + ")" for word in NON_PAYMENT_CARD_WORDS) + "card"
#: A character inside one sentence of a name form: one that starts no
#: sentence end, a period, question mark or exclamation mark that white
#: space follows.
_IN_SENTENCE = r"((?![.!?]\s)[\s\S])"
#: A security code, as the card pattern's last branch reads it, in English
#: and as Spanish (código de seguridad), Portuguese (código de segurança),
#: French (code de sécurité), Italian (codice di sicurezza) and German
#: (Sicherheitscode, Sicherheitsnummer) write it. Each names a one-time code
#: as often as a card's, so each takes the one-time words' veto.
_SECURITY = (
    r"(security" + _SEP + r"*code|c[oó]d(igo)?" + _SEP + r"*(de" + _SEP + r"*)?(seguridad|seguran[cç]a)"
    r"|code" + _SEP + r"*(de" + _SEP + r"*)?s[eé]curit[eé]|codice" + _SEP + r"*(di" + _SEP + r"*)?sicurezza"
    r"|sicherheits" + _SEP + r"*(code|nummer))"
)
#: A sentence that holds a security code and an _OTHER_CODE_WORD, in either
#: order. A sentence starts at the name form's start or right after a
#: sentence end, and is read from that start only.
_OTHER_SECURITY_CODE = (
    r"(^|[.!?]\s)(?=" + _IN_SENTENCE + "*" + _SECURITY + ")" + _IN_SENTENCE + "*" + _OTHER_CODE_WORD
)
#: A security code in a name form none of whose sentences that hold one also
#: holds an _OTHER_CODE_WORD. So 'Enter the security code we sent', 'We sent
#: a security code to your phone. Enter the security code below.', a
#: captcha's field named captcha and labeled 'Enter security code', and
#: 'Building or gate security code' name no card, while 'Security code (3
#: digits). It is never sent to the merchant' names one. The branch is read
#: from the name form's start only, and each sentence once, so a long text
#: takes time in step with its length.
_SECURITY_CODE = r"^(?![\s\S]*?" + _OTHER_SECURITY_CODE + r")[\s\S]*?" + _SECURITY
#: A cc that starts a word, then a number, num, no, cid or #, in a name form
#: that names no cost center: 'Cost center (CC #)' is an accounting code's.
#: The branch is read from the name form's start only.
_CC_NUMBER = (
    r"^(?![\s\S]*?cost" + _SEP + r"*cent(er|re))[\s\S]*?(^|[^a-z0-9])cc" + _SEP + r"*(numbers?|num|no|cid|#)(?![a-z])"
)
#: Card, then verification or a security code: a card's whatever else the
#: name form says, which no _OTHER_CODE_WORD takes away. So 'Card security
#: code. Your security code is never texted or emailed.' names a card's.
_CARD_VERIFICATION = _CARD + _SEP + "*(verification|" + _SECURITY + ")"
#: A letter of the Latin scripts the card rule reads, the accented ones of
#: Spanish, Portuguese, German, French and Italian among them, or a digit.
#: The words of those languages count only with none of these right before
#: or after them, so 'Carte numérique', a digital card, holds no number word
#: after carte.
_WORD_CHAR = r"[a-z0-9\u00c0-\u024f]"
#: A number word in Spanish, Portuguese, French and Italian: número, numero
#: or numéro, num or núm, nro, nr, nº, n°, n.º, no. or n. at a word's start.
#: No without its period isn't one: Portuguese no is in the, as in 'Nome no
#: cartão', the name on the card.
_NUMERO = r"(?<!" + _WORD_CHAR + r")(n[uú]m([eé]ro)?|nro|nr|n\.?[º°]|no\.|n\.)"
#: The preposition between a number word and a card, or a card and its kind:
#: de, do, da, di, del, della, dello, dell, du or des, or d' before a vowel.
_DE = r"((de|do|da|di|del|della|dello|dell|du|des)(?!" + _WORD_CHAR + r")" + _SEP + r"*|d['’]" + _SEP + r"*)"
#: An article or a possessive before a card: la, el, le, tu, su, seu, sua,
#: votre, ta, tua, vostra or vuestra.
_LA = r"((la|el|le|tu|su|seu|sua|votre|ta|tua|vostra|vuestra)(?!" + _WORD_CHAR + r")" + _SEP + r"*)"
#: A card in Spanish (tarjeta), Portuguese (cartão, cartao), French (carte)
#: or Italian (carta), singular or plural, as a word of its own: cartera, a
#: wallet, and cartella, a folder, aren't one.
_TARJETA = r"(tarjetas?|cart[aã]o|cart[õo]es|cartes?|carta)(?!" + _WORD_CHAR + ")"
#: A number word, then de and an article or not, then a card: Número de
#: tarjeta, número de la tarjeta, número do cartão, numéro de votre carte,
#: numero della carta, Nº de tarjeta, numeroTarjeta's split form.
_NUMERO_DE_TARJETA = _NUMERO + _SEP + "*" + _DE + "?" + _LA + "?" + _TARJETA
#: A card, then de or not, then a number word other than no. and n.:
#: tarjetaNumero's and cartao_numero's forms.
_TARJETA_NUMERO = (
    r"(?<!" + _WORD_CHAR + r")" + _TARJETA + _SEP + "*" + _DE + r"?(n[uú]m([eé]ro)?|nro|nr|n\.?[º°])(?!" + _WORD_CHAR
    + ")"
)
#: A card's number in German, which runs its words together: Karte or Karten,
#: wherever it sits, then Nummer, Nummern, Nr or No: Kartennummer,
#: Kreditkartennummer, Karten-Nr.
_KARTENNUMMER = r"karten?" + _SEP + r"*(nummern?|nr|no)(?!" + _WORD_CHAR + ")"
#: German's other order: Nummer der, Ihrer or deiner, then a word that ends in
#: Karte: 'Nummer Ihrer Kreditkarte'.
_NUMMER_DER_KARTE = (
    r"(?<!" + _WORD_CHAR + r")nummer" + _SEP + r"+(der|ihrer|deiner|eurer)" + _SEP + r"+[a-z\u00c0-\u024f]*karte(?!"
    + _WORD_CHAR + ")"
)
#: Words only a card's security code goes by: German's Prüfnummer
#: (Kartenprüfnummer among them), a card's Prüfziffer or Prüfcode, and
#: French's cryptogramme. A Prüfziffer alone is any check digit, an ISBN's
#: too, and a Prüfcode alone is often a human check's.
_CARD_CODE_WORDS = (
    r"pr(ü|ue|u)fnummer|karten?" + _SEP + r"*pr(ü|ue|u)f(ziffer|code)|(?<!" + _WORD_CHAR + ")cryptogramme"
)
#: The one card-field rule both hosts hold, character for character: a field
#: is named for a card when this, ignoring case, matches its attributes'
#: values joined with spaces, or their split forms joined so, once
#: CARD_FIELD_EXEMPT's matches are taken out of each value on its own (but
#: those CARD_FIELD_CONJUNCTION keeps), unless CARD_FIELD_PAYMENT matches one
#: of them.
CARD_FIELD_NAME = (
    r"(^|[^a-z0-9]|card|cc)(cvc2?|cvv2?|csc|cvn|ccv)([^a-z0-9]|$)|" + _CARD + _SEP + "*" + _NUMBER + r"(?![a-z])"
    r"|" + _CC_NUMBER + "|" + _CARD_VERIFICATION + r"|verification" + _SEP + r"*value|" + _SECURITY_CODE
    + "|" + _NUMERO_DE_TARJETA + "|" + _TARJETA_NUMERO + "|" + _KARTENNUMMER + "|" + _NUMMER_DER_KARTE
    + "|" + _CARD_CODE_WORDS
)
#: The input types the card rule never names a field of, read ignoring case:
#: ones a person neither types in nor picks from. A checkbox labeled 'Save
#: my card number for next time' and a radio labeled 'Card number' hold no
#: card number, so both hosts read them, and a frame holding them, as they
#: read any other.
CARD_FIELD_SKIPPED_TYPES = [
    "checkbox", "radio", "button", "submit", "reset", "image", "file", "range", "color", "hidden",
]
#: Names a field's name or id may be, ignoring case, that name it for a card
#: on their own: pan, a card's primary account number, as payment forms name
#: a card number's field. A name or an id is one value, so exactly pan is
#: never a word inside a longer one, such as Japan. A field so named whose
#: values name an ordinary card, such as 'PAN card number', India's tax
#: identity card, or name India's PAN (CARD_FIELD_EXACT_EXEMPT) stays
#: ordinary (_named_exactly).
CARD_FIELD_EXACT_NAMES = ["pan"]
#: A Devanagari letter or sign: Hindi's words count only with none of these
#: right before or after them, so पैनल, a panel, holds no पैन.
_DEVANAGARI = r"[\u0900-\u097f]"
#: What names India's PAN, a tax ID that Indian forms name pan too: a PAN
#: card ('Your PAN card', 'Pancard'), Aadhaar or Aadhar (India's identity
#: number, which a PAN is linked to), a permanent account number, income tax
#: or ITR (an income tax return), a PAN's shape (five letters, four digits
#: and a letter, as in the placeholder ABCDE1234F), or Hindi's पैन (PAN),
#: स्थायी खाता संख्या (permanent account number) or आयकर (income tax). PAN
#: alone isn't one: a payment form names a card's number PAN too ('PAN',
#: 'PAN number', 'Enter 16-digit PAN', 'Kaartnummer (PAN)').
_INDIA_PAN = (
    r"(?<![a-z0-9])(pan" + _SEP + r"*card|aadhaa?r|itr|permanent" + _SEP + r"*account" + _SEP + r"*(number|no)|income"
    + _SEP + r"*tax|[a-z]{5}[0-9]{4}[a-z])(?![a-z0-9])"
    r"|(?<!" + _DEVANAGARI + r")(पैन|स्थायी\s*खाता\s*संख्या|आयकर)(?!" + _DEVANAGARI + ")"
)
#: What says a field named pan takes a payment card's number after all: a
#: card other than the PAN card (card, or Hindi's कार्ड, with no pan or पैन
#: and at most one space or separator right before it, the pan as a word's
#: start, so a Japan card is one), a card in Spanish, Portuguese, French,
#: Italian or German (a word of _TARJETA's, or Karte wherever it sits), a
#: primary account number, Hindi's credit or debit
#: (क्रेडिट, डेबिट), or a card number's digits or mask: four digits, x's,
#: bullets or asterisks, then two runs of four to six and one of one to five,
#: each after a space or a hyphen or none (1234 1234 1234 1234, •••• ••••
#: •••• ••••, 4111111111111111, 3782 822463 10005). A PAN's shape holds four
#: digits, an Aadhaar number twelve (1234 5678 9012) and an Indian phone
#: number ten, too few for a card's number.
_NOT_INDIA_PAN = (
    r"(?<!(?<![a-z0-9])pan)(?<!(?<![a-z0-9])pan" + _SEP + r")card|(?<!पैन)(?<!पैन" + _SEP + r")कार्ड"
    r"|(?<!" + _WORD_CHAR + ")" + _TARJETA + r"|karte"
    r"|primary" + _SEP + r"*account|क्रेडिट|डेबिट"
    r"|(?<![0-9x•*])[0-9x•*]{4}([\s-]?[0-9x•*]{4,6}){2}[\s-]?[0-9x•*]{1,5}"
)
#: What leaves a field CARD_FIELD_EXACT_NAMES names ordinary though no value
#: names an ordinary card, read ignoring case on the field's values other
#: than its name and id (aria-label, placeholder, labels, aria-labelledby)
#: joined in that order with CARD_FIELD_EXACT_JOIN: they name India's PAN and
#: hold nothing of a payment card's. Anchored at the start, each part is read
#: once, so a long label takes time in step with its length.
CARD_FIELD_EXACT_EXEMPT = r"^(?![\s\S]*?(" + _NOT_INDIA_PAN + r"))[\s\S]*?(" + _INDIA_PAN + ")"
#: What joins those values, and the texts of a field's several labels or of
#: the several elements its aria-labelledby names inside one value, where
#: this pattern or card_field_exempt reads them for a field named pan: a bar
#: between spaces. The bar is none of either pattern's separators, so no
#: word runs from one value, or one element's text, into the next. Joined
#: with a space, a placeholder 'PAN' and a label 'Card', or two labels 'PAN'
#: and 'Card', read as a PAN card, and two labels 'PAN' and 'Card number' as
#: a PAN card's number.
CARD_FIELD_EXACT_JOIN = " | "
#: PAN, then card, read ignoring case. PAN alone is both India's tax ID and a
#: card's primary account number, so where a match runs from one of a
#: value's several texts into the next (a payment form's visually hidden
#: 'PAN' label before its visible 'Card number'), the exempt step reads the
#: texts before and after it apart, and the PAN never joins the next text's
#: card into India's PAN card.
CARD_FIELD_APART = r"(?<![a-z0-9])pan" + _SEP + "*card"
#: The fewest digits a payment card's number holds (12 to 19). A field named
#: pan whose maxlength is below it holds no card's number.
CARD_NUMBER_MIN_DIGITS = 12
#: The input types the browser holds to maxlength, as an input's type
#: property gives them: a missing type, or one the browser doesn't know,
#: reads as text. A number input takes a card's number past its maxlength.
CARD_FIELD_LENGTH_TYPES = ["text", "search", "url", "tel", "email", "password"]
#: HTML's input types. Any other type, or none, puts an input in the text
#: state, as the browser reads it.
_INPUT_TYPES = {
    "hidden", "text", "search", "tel", "url", "email", "password", "date", "month", "week", "time", "datetime-local",
    "number", "range", "color", "checkbox", "radio", "file", "submit", "image", "reset", "button",
}
#: The largest maxlength the browser reads; a longer one reads as none.
_MAX_LENGTH_LIMIT = 2**31 - 1
#: Input types a person types a card's number or code in, each named by the
#: card rule: no type, one the browser doesn't know (which reads as text),
#: and the text-like ones, in any case.
CARD_FIELD_TYPED_TYPES = ["", "text", "tel", "number", "password", "search", "email", "url", "TEL", "Number", "card"]
#: An article between a card and its kind: la, el, le or lo.
_EL = r"((la|el|le|lo)(?!" + _WORD_CHAR + r")" + _SEP + r"*)"
#: The kinds of card that aren't payment cards in Spanish, Portuguese,
#: French and Italian, each after the card and a de or not: a gift card
#: (regalo, presente, cadeau), a loyalty, points or member card (fidelidad,
#: fidelización, fidelidade, fidélité, fedeltà, puntos, pontos, points,
#: punti, vantaggi, socio, sócio, miembro, membro, membre, adhérent), a
#: library, transit or student card (biblioteca, bibliothèque, transporte,
#: transport, trasporto, Navigo, Argentina's SUBE and Chile's Bip, estudiante,
#: estudante, étudiant, studente, universitario), a health or insurance card
#: (sanitaria, salud, saúde, nacional de saúde, seguro, Vitale, mutuelle,
#: santé, assurance, salute, assicurazione, nazionale or regionale dei
#: servizi, and Brazil's SUS), an identity, residence, voter or boarding card
#: (identidad, identidade, identité, identità, cidadão, residencia,
#: residência, séjour, résident, soggiorno, électeur, électorale, elettorale,
#: embarque, embarquement, imbarco), a professional's card (Colombia's
#: tarjeta profesional, France's carte professionnelle), a SIM, a business
#: card (visita, visite), a car's registration (France's carte grise,
#: Mexico's tarjeta de circulación, Italy's carta di circolazione, Colombia's
#: tarjeta de propiedad), a discount, staff or subscription card (descuento,
#: desconto, réduction, sconto, empleado, funcionário, employé, dipendente,
#: abono, abonado, abonnement), a vaccination card (vacunación, vacuna,
#: vacunas, vacinação, vacina, vacinas, vaccination, vaccinazione,
#: vaccinale), a health plan or medical card (convênio, plano de saúde, obra
#: social, tiers payant, médico, médica, médicale), a disability card
#: (discapacidad, minusvalía, deficiência, pessoa com deficiência, mobilité
#: inclusion, invalidité, invalidità, handicap, disabilità, europea della
#: disabilità), a volunteer's card (voluntario, voluntário, voluntariado,
#: bénévole, bénévolat, volontario, volontariat, volontariato), a youth card
#: (joven, jóvenes, juventud, jovem, juventude, jeune, jeunesse, giovani,
#: gioventù), a senior's or pension card (jubilado, pensionista, mayores,
#: tercera edad, aposentado, idoso, melhor idade, retraité, senior, sénior,
#: pensionato, anziani), a citizen card (ciudadano, ciudadana, citoyen,
#: cittadino, cittadinanza), an access card (acceso, acesso, accès, accesso)
#: and a rewards card (recompensas, récompenses, premi). A store's card
#: (cliente, client) stays out, as in English, since such a card may pay. SUS
#: counts only right after cartão, cartao or do and a space or separator,
#: since sus is Spanish for their: 'Número de tarjeta de sus clientes' names a
#: payment card's number. Convênio counts only right after do or da and a
#: space or separator: a health plan's card is the cartão do convênio, while
#: a cartão convênio is a payroll card that pays at the shops that take it.
_ROMANCE_QUALIFIERS = (
    r"(regalo|presente|cadeau|fidelidad|fideliza(ci[oó]n|[cç][aã]o)|fidelidade|fid[eé]lit[eé]|fedelt[aà]|puntos"
    r"|pontos|points|punti|vantaggi|s[oó]cios?|miembros?|membros?|membres?|adh[eé]rent|bibliotecas?"
    r"|biblioth[eè]que|transport(es?|s)?|trasport[oi]|navigo|sube|bip|estudiantes?|estudante|[eé]tudiants?"
    r"|studente|universitari[oa]"
    r"|sanitari[oa]|salud|sa[uú]de|nacional" + _SEP + r"*de" + _SEP + r"*sa[uú]de|seguro|vitale|mutuelle|sant[eé]"
    r"|assurance|salute|assicurazione|(nazionale|regionale)" + _SEP + r"*dei" + _SEP + r"*servizi"
    r"|(?<=(do|[aã]o)" + _SEP + r")sus|identidad"
    r"|identidade|identit[eé]|identit[aà]|cidad[aã]o|residencia|resid[eê]ncia|s[eé]jour|r[eé]siden(t|ce)|soggiorno"
    r"|[eé]lecteur|[eé]lectorale|elettorale|embarque|embarquement|imbarco|profesional|professionnelle|sim|visita"
    r"|visite|grise|circulaci[oó]n|circolazione|propiedad|descuento|desconto|r[eé]duction|sconto|empleado"
    r"|funcion[aá]rio|employ[eé]|dipendente|abono|abonad[oa]|abonnement"
    r"|vacunaci[oó]n|vacunas?|vacina[cç][aã]o|vacinas?|vaccinations?|vaccinazion[ei]|vaccinal[ei]"
    r"|(?<=d[oa]" + _SEP + r")conv[eê]nio|plano" + _SEP + r"*de" + _SEP + r"*sa[uú]de|obra" + _SEP + r"*social|tiers"
    + _SEP + r"*payant|m[eé]dic(a|o|ale?)s?|discapacidad|minusval[ií]a|(pessoa" + _SEP + r"*com" + _SEP
    + r"*)?defici[eê]ncia|mobilit[eé]" + _SEP + r"*inclusion|invalidit[eéaà]|handicap|(europea" + _SEP + r"*(della"
    + _SEP + r"*)?)?disabilit[aà]|volunt[aá]ri(o|a|ado)s?|b[eé]n[eé]vol(es?|at)|volontari(ato?|[oa])?|j[oó]venes"
    r"|joven|juventud|jovem|jovens|juventude|jeunes?|jeunesse|giovan[ie]|giovent[uù]|jubilad[oa]s?|pensionistas?"
    r"|mayores|tercera" + _SEP + r"*edad|aposentad[oa]s?|idos[oa]s?|melhor" + _SEP + r"*idade|retrait[eé]e?s?"
    r"|s[eé]niors?|pensionat[oi]|anzian[oi]|ciudadan[oa]s?|citoyen(ne)?s?|cittadin(o|a|i|anza)|acceso|acesso"
    r"|acc[eè]s|accesso|recompensas?|r[eé]compenses?|premi)(?!" + _WORD_CHAR + ")"
)
#: Not followed by or (o, u, ou, oppure, od) or a slash, then another card or
#: a bank's (bancaria, bancária, bancaire): 'Número de tarjeta regalo o
#: bancaria' takes a payment card's number too, while 'Número de tarjeta
#: regalo o correo electrónico' takes a gift card's or an email.
_NOT_OR_AFTER = (
    r"(?!" + _SEP + r"*((o|u|ou|oppure|od)(?!" + _WORD_CHAR + r")|/)" + _SEP + "*" + _DE + "?" + _LA + "?"
    + r"(banc[aá]ri[oa]|bancaire|" + _TARJETA + "))"
)
#: The kinds of card that aren't payment cards in German, run into Karte:
#: a customer, gift, voucher, member, bonus, loyalty, advantage, discount or
#: points card (Kunden, Geschenk, Gutschein, Mitglieds, Bonus, Treue,
#: Vorteils, Rabatt, Punkte, Club, Klub, Payback), a rail or transit ticket
#: (Bahn, Fahr, Eintritts, Dauer, Jahres, Monats, Wochen, Saison), a SIM, a
#: health insurance card (Versicherten, Gesundheits, Krankenkassen), a
#: student's, pupil's, library's or reader's card (Studenten, Studierenden,
#: Schüler, Bibliotheks, Bücherei, Leser, Mensa), a parking, access or staff
#: card (Park, Zutritts, Zugangs, Mitarbeiter, Dienst, Ausweis), a
#: business card, postcard, map or menu (Visiten, Post, Land, Speise), a
#: volunteer's, youth, vaccination, disability, senior's or patient's card
#: (Ehrenamt, Ehrenamts, Freiwilligen, Jugend, Impf, Behinderten, Senioren,
#: Patienten), and a citizen card (Bürger). Tank stays out: a fuel card pays
#: at the pump.
_GERMAN_QUALIFIERS = (
    r"(kunden|geschenk|gutschein|mitglieds?|bonus|treue|vorteils|rabatt|punkte|club|klub|payback|bahn|fahr"
    r"|eintritts|dauer|jahres|monats|wochen|saison|sim|versicherten|gesundheits|krankenkassen|studenten"
    r"|studierenden|sch(ü|ue)ler|bibliotheks?|b(ü|ue)cherei|leser|mensa|park|zutritts|zugangs|mitarbeiter|dienst"
    r"|ausweis|visiten|post|land|speise|ehrenamts?|freiwilligen|jugend|impf|behinderten|senioren|patienten"
    r"|b(ü|ue)rger)"
)
#: The number or code of a card that isn't a payment card (a gift, loyalty,
#: club, library, insurance, health care or identity card), read ignoring
#: case. Each match is replaced with a space in each value and its split form
#: before the join, so a card's CVV, or a card number in another attribute,
#: still names the field.
CARD_FIELD_EXEMPT = (
    _EXEMPT_QUALIFIERS + "(" + _SEP + "*id)?" + _SEP + "*card" + _SEP + "*(" + _NUMBER + "|" + _SECURITY + r")(?![a-z])"
    + "|" + _NUMERO_DE_TARJETA + _SEP + "*" + _DE + "?" + _EL + "?" + _ROMANCE_QUALIFIERS + _NOT_OR_AFTER
    + "|" + _GERMAN_QUALIFIERS + _SEP + "*" + _KARTENNUMMER
    + "|" + _NUMMER_DER_KARTE.replace(
        r"[a-z\u00c0-\u024f]*karte", r"[a-z\u00c0-\u024f]*?" + _GERMAN_QUALIFIERS + _SEP + "*karte",
    )
)
#: Names of things that aren't payment cards, which a form joins to an
#: ordinary card's number: an ID document (passport, license or licence,
#: permit, DL, SSN), a contact (name, phone, telephone, mobile, email,
#: username), a checkout code (promo, promotional, coupon, voucher,
#: certificate; a discount code's discount is a qualifier) or a barcode (a
#: library card's). They are exempt names only in CARD_FIELD_CONJUNCTION,
#: since the exempt pattern holds no number of theirs to take out. Passport
#: can't be a qualifier, since it would take the number of Cash Passport, a
#: prepaid card.
_OTHER_NAMES = (
    r"(passport|licen[cs]e|permit|dl|ssn|name|(tele)?phone|mobile|e" + _SEP + r"*mail|user" + _SEP + r"*name"
    r"|promo(tion(al)?)?|coupon|voucher|certificate|bar" + _SEP + r"*code)"
)
#: A conjunction: or or and, or German's oder, und or bzw, with no letter
#: or digit right before or after it, &, +, / or a comma. German joins a
#: payment card to an ordinary one so: 'Kredit- oder Kundenkartennummer'.
_CONJUNCTION = r"((?<![a-z0-9])(or|and|oder|und|bzw)(?![a-z0-9])|[&+/,])"
#: An article or possessive with no letter or digit right before it.
_ARTICLE = r"(?<![a-z0-9])(a|an|the|your|any)"
#: A join: one or more conjunctions, each followed only by spaces or
#: separators ('Gift, loyalty, or', 'and/or'), then at most one article with a
#: space or separator after it.
_JOIN = r"(" + _CONJUNCTION + _SEP + r"*)+(" + _ARTICLE + _SEP + r"+)?"
#: An exempt name, which starts a word: one of the exempt pattern's
#: qualifiers or one of _OTHER_NAMES, alone or followed by card, code or
#: address, then by a number or code (number, num, no, code or #) or not.
_EXEMPT_NAME = (
    r"(?<![a-z0-9])(" + _EXEMPT_QUALIFIERS + "|" + _OTHER_NAMES + r")(" + _SEP + r"*(card|code|address))?"
    r"(" + _SEP + "*" + _NUMBER + r")?"
)
#: Text that holds no conjunction.
_NO_CONJUNCTION = r"((?!" + _CONJUNCTION + r")[\s\S])*"
#: Text that holds no conjunction, no card and no cc with no letter right
#: before or after it (cc as the payment pattern reads it).
_NO_CONJUNCTION_CARD_OR_CC = r"((?!" + _CONJUNCTION + r"|card|(?<![a-z])cc(?![a-z]))[\s\S])*"
#: An identifier's number at the end of a name: a letter or digit, then
#: number, num or no after at least one space or separator ('Account number',
#: 'A-number', 'Order no.'), or # or ID right after it or after spaces or
#: separators ('Account#', 'ICCID'). Num and no need the space, so a word
#: that merely ends in them (Platinum, Casino) names no number.
_IDENTIFIER_NUMBER = r"[a-z0-9](" + _SEP + r"+(numbers?|num|no)|" + _SEP + r"*(#|id))"
#: A name that ends in an exempt name, then the run of conjunctions after it:
#: text that starts with no space or separator and holds no conjunction, whose
#: last words are an exempt name followed only by spaces or separators, or,
#: when it holds neither card nor cc, an identifier's number followed so. A
#: name that holds card or cc keeps the card number ('Card account number or
#: gift card number', 'CC account number or gift card number'). The lookahead
#: finds the exempt name, and a lookahead never gives back what it matched, so
#: each name is read one way and a long list takes time in step with its
#: length.
_NAME_ENDING_IN_AN_EXEMPT_NAME = (
    r"(?!" + _SEP + r")(?=(" + _NO_CONJUNCTION + _EXEMPT_NAME + "|" + _NO_CONJUNCTION_CARD_OR_CC + _IDENTIFIER_NUMBER
    + r")" + _SEP + "*" + _CONJUNCTION + r")" + _NO_CONJUNCTION + r"(" + _CONJUNCTION + _SEP + r"*)+"
)
#: A character no join holds: neither a conjunction, a space nor a separator
#: (_SEP's characters), and not the end of or, and, oder, und or bzw with no
#: letter or digit right before it.
_OUTSIDE_A_JOIN = (
    r"[^&+/,\s._\[\]-](?<!(?<![a-z0-9])or)(?<!(?<![a-z0-9])and)(?<!(?<![a-z0-9])oder)(?<!(?<![a-z0-9])und)"
    r"(?<!(?<![a-z0-9])bzw)"
)
#: Text that ends in a join, read ignoring case from the text's start. The
#: join at the end starts at the text's start or right after a character no
#: join holds, then spaces or separators, so it is read from one start and a
#: long run of joins takes time in step with its length. An exempt match ends
#: in a letter or #, which no join holds, so a host reads it from the end of
#: the exempt match before it and reads each part of a form once.
CARD_FIELD_JOIN = r"^([\s\S]*" + _OUTSIDE_A_JOIN + r")?" + _SEP + "*" + _JOIN + r"$"
#: One of a form's leading exempt names, read ignoring case where the one
#: before it ends, or at the form's start: spaces or separators, then a name
#: that ends in an exempt name or, holding neither card nor cc, an
#: identifier's number, then the run of conjunctions after it.
CARD_FIELD_EXEMPT_NAME = _SEP + "*" + _NAME_ENDING_IN_AN_EXEMPT_NAME
#: What may stand between a form's leading exempt names and an exempt match
#: they don't keep, read ignoring case: an article and spaces or separators,
#: or nothing.
CARD_FIELD_ARTICLE = r"^(" + _ARTICLE + _SEP + r"+)?$"
#: The text before an exempt match that keeps it, as one pattern read on that
#: text: text that ends in a join, unless each name its conjunctions separate
#: ends in an exempt name or, holding neither card nor cc, an identifier's
#: number. So 'Card or gift card number', 'Card or gift certificate or gift
#: card number' and 'Card account number or gift card number' keep their card
#: number, and 'Gift or loyalty card number', 'Passport, residence permit or ID
#: card number' and 'Account number or rewards card number' drop it. Python's
#: re takes only a fixed-width lookbehind, so the pattern is anchored at both
#: ends of the text before the match and looks ahead. Read on the text before
#: each match, it takes time in step with the square of a form's length, so
#: page.json gives it as its three parts, CARD_FIELD_JOIN,
#: CARD_FIELD_EXEMPT_NAME and CARD_FIELD_ARTICLE, which a host reads in one
#: pass over the form (_keeps_in_one_pass). The tests below change it to show
#: what each part of it does.
CARD_FIELD_CONJUNCTION = (
    r"^(?!" + _SEP + r"*(" + _NAME_ENDING_IN_AN_EXEMPT_NAME + r")+(" + _ARTICLE + _SEP + r"+)?$)"
    + CARD_FIELD_JOIN.removeprefix("^")
)
#: A word for a payment card with no letter right before or after it, read
#: ignoring case. When it matches any of a field's values or their split
#: forms, the field skips the exempt step, so 'Visa gift card number' keeps its
#: card number. Payment, bank and charge also name a checkout's section, so
#: they aren't payment words. AmEx and RuPay split to Am Ex and Ru Pay.
#: Credit and debit count in Spanish, Portuguese and Italian (crédito,
#: credito, débito, debito) and French (crédit, débit) too, and in German,
#: which runs them into Karte, Kredit, Debit, EC, Giro and Bank count right
#: before it (Kreditkarte, EC-Karte, Girokarte).
CARD_FIELD_PAYMENT = (
    r"(?<![a-z])(credit|debit|cr[eé]dito|crédit|d[eé]bito|débit|prepaid|cc|atm|ebt|hsa|fsa|visa|master[\s._-]*card"
    r"|am[\s._-]*ex|american[\s._-]*express|discover|diners|jcb|union[\s._-]*pay|maestro|ru[\s._-]*pay|interac)"
    r"(?![a-z])|(?<![a-z])(kredit|debit|ec|giro|bank)(?=[\s._-]*karte)"
)
#: The payment words CARD_FIELD_PAYMENT holds, in the spellings a page uses,
#: and AmEx's and RuPay's split forms.
PAYMENT_WORDS = [
    "credit", "debit", "crédito", "credito", "crédit", "débito", "debito", "débit", "prepaid", "cc", "atm", "ebt",
    "hsa", "fsa", "visa", "mastercard", "master card", "amex", "am ex", "american express", "discover", "diners",
    "jcb", "unionpay", "union pay", "maestro", "rupay", "ru pay", "interac",
]
#: The word breaks both hosts split the joined value at, applied in order and
#: case-sensitive, each replacing every match with its group and a space
#: (JavaScript's "$1 "): cardNumberInput reads as card Number Input, and
#: CVVCode as CVV Code.
CARD_FIELD_WORD_BREAKS = [r"([a-z0-9])(?=[A-Z])", r"([A-Z])(?=[A-Z][a-z])"]
#: What both hosts read a field's name from, in the order they join them: four
#: attributes' values, then two texts. labels is the text content of the
#: field's labels, and aria-labelledby that of the elements the attribute
#: names, each without the text inside the field itself and joined with a
#: space.
CARD_FIELD_ATTRIBUTES = ["name", "id", "aria-label", "placeholder", "labels", "aria-labelledby"]
#: Where each card-field example's values or attributes go.
CARD_FIELD_WHERE = "a field's name, id, aria-label, placeholder or label text"
#: Where each card-field example that names the field's input type goes.
CARD_FIELD_TYPE_WHERE = "a field's type, name and label text"
#: A card's number written with # ('Card #'): the card pattern takes # after
#: card and cc, as an exempt name does.
HASH_CARD_NUMBERS = ["Card #", "Card#", "Credit card #", "CC #", "cc#"]
#: A gift, loyalty or library card's number written with #, which the exempt
#: pattern takes as it takes number.
HASH_ORDINARY_CARD_NUMBERS = ["Gift card #", "Loyalty card #", "Library card#"]
#: India's PAN card, a tax identity card, whose number a KYC form asks for.
PAN_CARD_NUMBERS = ["PAN card number", "panCardNumber", "pan_card_number", "PAN Card No."]
#: Names that must stay named for a card (on the page its value is hidden and
#: a type, select or editing key answers 403 password_field, a focused type
#: answers the same, and a frame holding one is never read) and names that
#: must not, so a host types into them.
CARD_NAMED = [
    "cardnumber", "card_number", "card.number", "cardNo", "card_no", "cc_num", "cc-number", "cvc", "CVC", "cvv2",
    "card_cvc", "cardCvc", "cc_cvv", "billing_cvv2", "cvv_code", "csc", "security_code", "Card number", "Security code",
    "cardNumberInput", "CardNumberTextBox", "ctl00_Main_CardNumberTextBox", "ccNumberInput", "creditCardNumberInput",
    "cardNumberField", "cardNumbers", "cvvInput", "txtCVV", "CVVCode", "CCNumber", *HASH_CARD_NUMBERS,
]
#: The names payment forms and gateways give a card's number or security
#: code: CVC2, CVN and CCV, cc no, Magento's
#: payment[cc_cid], Rails' credit_card[verification_value], Accept.js's
#: cardCode, Authorize.net's x_card_code, and a card's number in a form's
#: nested name (card[number]).
GATEWAY_CARD_NAMES = [
    "cvc2", "card_cvc2", "ccv", "card_cvn", "cvn", "x_card_code", "cc_no", "ccNo", "ccno", "CC No.", "payment[cc_cid]",
    "credit_card[verification_value]", "cardCode", "Card code", "Card verification number", "card[number]",
    "credit_card[number]", "cc[number]",
]
#: A card's code named with no payment word and no ordinary card's name,
#: card-named on both hosts: a gift card's redemption field that names no
#: gift card ('Enter your card code') costs a hand-over, and a payment
#: card's code never reaches a read.
CARD_CODE_LABELS = ["Enter your card code", "Promo code or card code"]
#: Card names that run their words together, card-named on both hosts: card
#: right after a word that names a kind of card, or cc's own number. A host
#: whose card must start a word types into creditcardnumber and debitcardno.
RUN_TOGETHER_CARD_NAMES = ["creditcardnumber", "ccnumber", "cardnumber", "debitcardno"]
#: All-lowercase names that run another word into card, a prefix (txt,
#: input, cust) or a word (billing, order, pay, one-time): each names a
#: card's number, so each is card-named on both hosts. A host whose card
#: counts only at a word's start, or after a kind of card it lists, types
#: into txtcardnumber, inputcardnumber, ordercardnumber, custcardnumber and
#: onetimecardnumber (a single-use card's: time doesn't start a word there).
RUN_IN_CARD_NAMES = [
    "txtcardnumber", "inputcardnumber", "billingcardnumber", "ordercardnumber", "custcardnumber", "paycardno",
    "onetimecardnumber",
]
#: Labels that run a gift card's name together and keep its card number by a
#: payment word or a conjunction: the qualifier gift runs into card, so the
#: exempt step, not a word start, decides them.
RUN_TOGETHER_GIFT_CARD_LABELS = ["Credit card or giftcard number", "Visa giftcard number", "Card or giftcard number"]
#: A label for each of NON_PAYMENT_CARD_WORDS, ordinary on both hosts. A host
#: whose card counts wherever it sits, with no word it may end, reads each as
#: card-named and refuses a type into it.
WORDS_ENDING_IN_CARD = [
    "Postcard code", "Wildcard code", "Scorecard number", "discardCode", "placard number", "Timecard number",
    "Keycard number", "Flashcard code", "Scratchcard code", "Railcard number", "Photocard number",
]
#: Payment cards' names, each card-named on both hosts. None holds a match of
#: CARD_FIELD_EXEMPT in either form: its qualifiers need no word boundary, so a
#: qualifier inside one of these would take a payment card for an ordinary
#: card. giftCardCvv is a gift card's CVV, which the exempt pattern never takes.
#: An EBT, HSA or FSA card, and any benefits card, is a payment card.
PAYMENT_CARD_NAMES = [
    "creditCardNumber", "prepaidCardNumber", "storeCardNumber", "fleetCardNumber", "businessCardNumber",
    "debitCardNumber", "cardNumberInput", "giftCardCvv", "paymentCardNumber", "virtualCardNumber",
    "corporateCardNumber", "bankCardNumber", "chargeCardNumber", "purchasingCardNumber", "procurementCardNumber",
    "travelCardNumber", "cc-number", "card_number", "visaCardNumber", "mastercardNumber", "amexCardNumber",
    "discoverCardNumber", "jcbCardNumber", "unionPayCardNumber",
    "maestroCardNumber", "ebtCardNumber", "EBT card number", "HSA card number", "hsaCardNumber", "FSA card number",
    "fsaCardNumber", "FSA/HSA benefits card number", "Benefits card number", "benefitsCardNumber",
    "Transit benefits card number", "Gift card or credit card number", "Green Dot card number",
    "greenDotCardNumber", "Citizens Bank card number", "Direct Express card number", "ATM card number",
    "RuPay card number", "Interac card number",
]
#: An ordinary card's number named for a payment card with no conjunction
#: between, so only CARD_FIELD_PAYMENT keeps it: a Visa gift card is a prepaid
#: Visa, Amex's Green Card is a charge card, and Diners Club's card holds the
#: qualifier club. AmEx and RuPay name the card only in their split forms, Am
#: Ex and Ru Pay, and so does diners in dinersClubCardNumber.
PAYMENT_GIFT_CARD_LABELS = [
    "Visa gift card number", "visaGiftCardNumber", "Mastercard gift card number", "prepaidGiftCardNumber",
    "AmExGiftCardNumber", "RuPayGiftCardNumber", "Amex Green Card number", "Diners Club card number",
    "dinersClubCardNumber",
]
#: Labels for a field that takes a payment card or an ordinary one, joined by a
#: conjunction and naming the payment card by a payment word, so both
#: CARD_FIELD_PAYMENT and CARD_FIELD_CONJUNCTION keep the card number. Visa
#: keeps a travel form's 'Passport, visa or ID card number' card-named.
COMBINED_PAYMENT_LABELS = [
    "Credit card or gift card number", "Credit/Gift Card Number", "Credit, debit or gift card number",
    "Visa, Mastercard or gift card number", "creditOrGiftCardNumber", "ATM card or gift card number",
    "CC or gift card number", "ccOrGiftCardNumber", "RuPay or gift card number", "Interac or gift card number",
    "Passport, visa or ID card number",
]
#: Labels that join an ordinary card's number by a conjunction (or, and, &, +,
#: / or a comma) to a card that isn't an exempt name and no payment word
#: names, so only CARD_FIELD_CONJUNCTION keeps the card number. A chain keeps
#: it too when its first card isn't exempt, and so does a join that ends in an
#: article. An eGift or e-gift card's match starts at its e, so the text before
#: it ends in the conjunction. cardOrGiftCardNumber names it only in its split
#: form, where Or stands alone.
CONJOINED_CARD_LABELS = [
    "Card or gift card number", "Payment or rewards card number", "Bank card or gift card number",
    "Store card / gift card number", "Card/Gift card number", "cardOrGiftCardNumber", "card_or_gift_card_number",
    "Store and loyalty card number", "Payment & gift card number", "Card + gift card number",
    "Store card, gift card number", "Card, gift or loyalty card number", "Store card, gift card or loyalty card number",
    "Card or eGift card number", "Card or e-gift card number", "Payment card or eGift card number",
    "paymentCardOrEgiftCardNumber", "payment[card_or_egift_card_number]", "cardOrEGiftCardNumber",
    "Card or eGift or loyalty card number", "Card or a gift card number", "Card or an eGift card number",
    "Card or your gift card number", "Card or the gift card number", "Card or any gift card number",
    "cardOrAGiftCardNumber",
    "Card or a gift or loyalty card number", "Card and/or gift card number", "Card or license or ID card number",
    "Card / gift card #", "Card or gift card code",
]
#: An ID card's number with its qualifier run into Id (memberIdCardNo): a
#: letter sits right before its Id, so the id qualifier, which needs none
#: there, takes nothing out of the value as written, and that value names a
#: card's number. The exempt pattern takes an id right after a qualifier,
#: so these are ordinary in either form. Freeing them by an id after any
#: letter takes prepaid's too (prepaidCardNumber).
ID_CARD_NUMBERS_RUN_TOGETHER = ["memberIdCardNo", "voterIdCardNumber", "studentIdCardNumber", "txtEmpIdCardNo"]
#: One-time codes whose labels name an email but no sending, card-named on
#: both hosts: hidden as a field marked one-time-code is, they keep a watched
#: hand-over from coming back while the person types the code.
SECURITY_CODES_FROM_AN_EMAIL = ["Security code (check your email)", "Security code from your email"]
#: Labels the card rule names, though the card each names may not pay, since
#: a payment card shares the field's words: a bank's debit card is a client
#: card ('Client card number or username'), and a member search's 'by name,
#: email or card number' has the same shape; a store card, a smart card and
#: a OneCard may pay; AAdvantage names an airline's credit card as well as
#: its miles; and a card number named first is a card's whatever a note
#: after it says. Each is card-named on both hosts.
CARD_NAMES_A_PAYMENT_CARD_SHARES = [
    "Client card number or username", "Search members by name, email or card number", "Store card number",
    "Smart card number", "smartcardnumber", "OneCard number", "AAdvantage card number",
    "Card number (on the back of your bus pass)",
]
NOT_CARD_NAMED = [
    "name", "email", "acc_number", "account_number", "cardholder_name", "card_type", "cardnotes", "discount_code",
    "promo_code", "postal_code", "recv_count", "Name on card",
    "cardholderName", "cardNotes", "cardNoteText", "cardType", "CardHolder", "Credit or debit card",
]
#: A cost center's code written CC # or CC no., ordinary on both hosts: CC #
#: names a card's number only in a name form that names no cost center.
COST_CENTER_CODES = ["Cost center (CC #)", "Cost centre CC no.", "costCenterCcNumber"]
#: Numbers of cards that aren't payment cards, which a host reads and types
#: into: at least one for each qualifier of CARD_FIELD_EXEMPT, in the casings
#: forms give their fields.
ORDINARY_CARD_NUMBERS = [
    "giftCardNumber", "txtGiftCardNumber", "ctl00_Main_GiftCardNumberTextBox", "loyalty_card_number",
    "Library card number", "membershipCardNumber", "insuranceCardNumber", "nationalIdCardNumber", "rewardsCardNumber",
    "memberCardNo", "health_card_number", "Medicare card number", "medicaidCardNumber", "studentCardNumber",
    "transitCardNum", "simCardNumber", "ID card number", "Identity card number", "Student ID card number",
    "idCardNumber", "id_card_number", "ID Card No.", "Green card number", "greenCardNumber",
    "Permanent resident card number", "Resident card number", "Residence card number", "residenceCardNumber",
    "Residency card number", "Social Security card number", "socialSecurityCardNumber", "Aadhaar card number",
    "Aadhar card number", "aadhaarCardNumber", "Citizen card number", "citizenCardNumber", "Citizenship card number",
    "Voter card number", "voterCardNo", "Voter ID card number", "eGift card number", "e-gift card number",
    "E-Gift Card No.", "eGiftCardNumber", "egift_card_number", "Identification card number",
    "State identification card number", "identificationCardNumber", "identification_card_number",
    *PAN_CARD_NUMBERS, *HASH_ORDINARY_CARD_NUMBERS,
    "Clubcard number", "Club card number", "clubCardNumber", "Points card number", "Discount card number",
    "Medical card number", "Health care card number", "healthcareCardNumber", "Prescription card number",
    "Rx card number", "rxCardNumber", "Concession card number", "Pension card number", "Senior card number",
    "Seniors card number", "Bus card number", "bus_card_number", "Clipper card number", "Oyster card number",
    "oysterCardNumber", "Top-up card number", "Campus card number", "Access card number", "access_card_number",
    "Badge card number", "Key card number", "BC Services Card number", "Service card number",
    "Frequent flyer card number", "Frequent flier card number", "ffCardNumber", "Residence permit card number",
    "Ration card number", "rationCardNumber", "MGNREGA job card number", "EHIC card number", "Ayushman card number",
    "Nectar card number", "Advantage Card number", "Payback card number", "Last 4 digits of your card number",
    "Last four digits of the card number", "last4CardNumber", *ID_CARD_NUMBERS_RUN_TOGETHER,
    "Health plan card number", "healthPlanCardNumber", "Vaccination card number", "Vaccine card number",
    "vaccineCardNumber", "Immunization card number", "Immunisation card number", "Disability card number",
    "Volunteer card number", "Youth card number",
]
#: Codes of cards that aren't payment cards, which a host reads and types into
#: as it does their numbers.
ORDINARY_CARD_CODES = [
    "Gift card code", "giftCardCode", "gift_card_code", "Loyalty card code", "Gift card security code",
    "giftCardSecurityCode",
]
#: One-time codes' fields: a bare verification code, and a security code whose
#: label says it reached the person apart from the page, each ordinary, where
#: the card pattern without its one-time words reads the security codes as a
#: card's.
ONE_TIME_CODE_LABELS = [
    "Verification code", "verification_code", "Enter the verification code", "Enter the security code we sent",
    "Enter the security code we texted you", "Security code sent to your phone", "We emailed you a security code",
    "Security code (SMS)", "Security code from your authenticator app",
]
#: Security codes of a door and of a human check, each ordinary on both
#: hosts: a building's or a gate's, named in the label's own sentence, and a
#: captcha's, named by the field's name beside its label. The name form joins
#: the attributes into one sentence, so captcha in the name takes the label's
#: security code.
OTHER_CODE_LABELS = ["Building or gate security code", "Gate code, security code, where to leave it"]
CAPTCHA_SECURITY_CODES = [
    {"name": "captcha", "labels": "Enter security code"}, {"name": "captcha_code", "labels": "Security code"},
]
#: A card's security code, card-named whatever else its label says, where a
#: one-time word inside a longer word (present) would read it as ordinary.
CARD_SECURITY_CODES = ["Card security code", "Security code (CVV)", "Security code (present on the back of your card)"]
#: Sign-in labels that name the security code in two sentences and say it
#: was sent, emailed, texted, or came by SMS or from an authenticator in one
#: of them, each ordinary on both hosts. A host whose veto holds only in the
#: sentence it reads card-names each by its other sentence, hides the field
#: and refuses a type into it.
SIGN_IN_SECURITY_CODE_LABELS = [
    "We sent a security code to your phone. Enter the security code below.",
    "We emailed a security code to the address on file. Security code",
    "Enter the security code from your authenticator app. Security codes expire after 30 seconds.",
    "Security code sent by SMS. Didn't get a security code? Send a new one.",
    "A security code was texted to the number ending in 42. Enter the security code to sign in.",
]
#: Checkout labels that name a card's security code in a sentence with no
#: one-time word and say something was sent, emailed or texted in another,
#: each card-named on both hosts. A host whose veto reads the whole name form
#: reads each as a one-time code's and puts the card's code in the read.
CHECKOUT_SECURITY_CODE_LABELS = [
    "Security code (3 digits). It is never sent to the merchant", "Security code. We sent you a receipt by email",
    "Security code. The 3 digits on the back of your card. Your receipt is emailed to you.",
    "Security code. Card details are sent encrypted to your bank.",
]
#: Checkout labels that name a card's security code right after card and
#: say it is never texted or emailed, in a sentence that names the security
#: code again or in one that doesn't, each card-named on both hosts. Card
#: before a security code names a card's whatever else the name form says,
#: so a host whose veto takes that too reads the second as a one-time code's
#: and puts the card's code in the read.
CARD_SECURITY_CODE_LABELS_WITH_A_ONE_TIME_WORD = [
    "Card security code. It is never texted or emailed to you.",
    "Card security code. Your security code is never texted or emailed.",
]
#: A checkout label that names a card's security code without card, then
#: names it again in a sentence with a one-time word. Ordinary on both
#: hosts, as a sign-in's label that says the code was sent is: the rule
#: reads no negation, so 'never ask for your security code by SMS' reads as
#: 'security code sent by SMS' does. So the hosts send this field's value in
#: page reads, show it in screenshots and type into it.
NEVER_SENT_SECURITY_CODE_LABELS = ["Security code. We'll never ask for your security code by SMS or email."]
#: Ordinary cards' numbers whose labels hold a payment word with a letter
#: right after it (Visalia) or right before it (Rediscover), which isn't one.
PAYMENT_WORD_LOOKALIKES = ["Visalia Library card number", "Rediscover Rewards card number"]
#: Ordinary cards' numbers in a checkout's payment section: payment, bank and
#: charge also name the section, so they aren't payment words. A nested name's
#: brackets are separators, so the exempt pattern takes gift_card][number.
PAYMENT_SECTION_GIFT_CARDS = [
    "payment[gift_card_number]", "paymentGiftCardNumber", "payment_gift_card_number",
    "checkout-payment-giftcard-number", "payment[gift_card][number]",
]
#: Ordinary cards' numbers joined only to other exempt cards' names, a
#: qualifier alone or followed by card or code, a number or both, so each is
#: ordinary: by a conjunction or a run of them (an Oxford comma, and/or), after
#: an article too. A conjunction after the match ('and PIN') changes nothing.
EXEMPT_CARD_LISTS = [
    "Gift or loyalty card number", "Gift/Loyalty card number", "Gift card number and PIN",
    "Gift card or library card number", "Loyalty card or gift card number", "Gift card number or loyalty card number",
    "Gift, loyalty or rewards card number", "giftOrLoyaltyCardNumber", "Student ID or library card number",
    "Membership & rewards card number", "Gift, loyalty, or rewards card number", "Gift and/or loyalty card number",
    "Gift card, or loyalty card number", "Gift card, loyalty card, or rewards card number",
    "Student ID number or library card number", "Member number or rewards card number", "Gift card / eGift card number",
    "Gift card or eGift card number", "eGift or loyalty card number", "Gift or a loyalty card number",
    "Enter a gift or loyalty card number", "PAN or Aadhaar card number", "Oregon ID or library card number",
    "Discount code or gift card number", "Gift card code or loyalty card number", "Club or points card number",
    "Residence permit or ID card number",
]
#: Ordinary cards' numbers joined to a barcode, a name or an SSN, which end
#: in no identifier's number, so only _OTHER_NAMES makes each ordinary.
BARCODE_NAME_AND_SSN_LISTS = [
    "Barcode or library card number", "Library barcode or library card number", "Bar code or library card number",
    "Name or library card number", "Last name or library card number", "Name, email or loyalty card number",
    "SSN or green card number",
]
#: Ordinary cards' numbers joined only to names of things that aren't payment
#: cards and that the exempt pattern doesn't take (_OTHER_NAMES): an ID
#: document, a contact, a checkout code or a barcode. Each is ordinary.
OTHER_NAME_LISTS = [
    *BARCODE_NAME_AND_SSN_LISTS,
    "Driver's license or ID card number", "Drivers license or ID card number", "Driver license/ID card number",
    "DL or ID card number", "Driver license number or ID card number", "Driver's license / identity card number",
    "Driver license or identification card number", "license_or_id_card_number", "Passport or ID card number",
    "Passport/ID card number", "Passport or identity card number", "Passport or national ID card number",
    "Passport number or national ID card number", "Passport card or ID card number", "Passport no. or ID card no.",
    "Driver license # or ID card number",
    "Driving licence or identity card number",
    "Phone number or loyalty card number", "Mobile number or rewards card number", "Email or loyalty card number",
    "Email address or rewards card number", "Username or library card number", "Promo code or gift card number",
    "Coupon or gift card number", "Gift certificate or gift card number", "Voucher code or gift card number",
    "Telephone or loyalty card number", "Promotional code or gift card number",
]
#: Ordinary cards' numbers joined to names that end in an exempt name after
#: other words ('residence permit', "driver's license", 'mobile phone', 'gift
#: certificate'), in any name of the list. Each is ordinary.
WORDED_NAME_LISTS = [
    "Passport, residence permit or ID card number", "Passport number, driver's license or ID card number",
    "Gift card, mobile phone or loyalty card number", "Email, mobile phone number or loyalty card number",
    "Promo code, gift certificate or gift card number", "Gift card or gift certificate or gift card number",
    "Enter your gift, loyalty or rewards card number",
]
#: A payment card named first, then names that end in an exempt name after
#: another word ('gift certificate', 'mobile phone', 'store loyalty'). The
#: first name doesn't end in an exempt name, so each keeps its card number.
CARD_FIRST_LISTS = [
    "Card or gift certificate or gift card number", "Card, gift certificate or gift card number",
    "Card, gift voucher or gift card number", "Card or gift voucher or gift card number",
    "Card, gift voucher, or gift card number", "Bank card, gift certificate or gift card number",
    "Store card, gift certificate or gift card number", "Card, e-voucher or gift card number",
    "Card or mobile phone or gift card number", "Card or store loyalty or gift card number",
    "Card or student ID or library card number", "Card, gift certificate, or eGift card number",
    "cardOrGiftCertificateOrGiftCardNumber",
]
#: Card numbers whose labels hold pan inside a longer word (Japan, Span,
#: Company) or name a payment card's PAN, not a PAN card, so each is
#: card-named.
PAN_LOOKALIKES = ["Japan card number", "Span card number", "Company card number", "Card number (PAN)"]
#: Ordinary cards' numbers after a word that ends in or or and, which isn't a
#: conjunction.
CONJUNCTION_LOOKALIKES = ["Vendor gift card number", "Brand gift card number"]
#: Ordinary cards' numbers joined to an identifier's number (an account,
#: customer, policy, group, order or registration number, an A-number, an
#: ICCID) in a name that holds neither card nor cc. Each is ordinary.
IDENTIFIER_LISTS = [
    "Account number or rewards card number", "Policy number or insurance card number",
    "Customer number or loyalty card number", "Group number or insurance card number", "A-number or green card number",
    "USCIS number or green card number", "Alien registration number or green card number",
    "Voter registration number or voter card number", "Account # or rewards card number",
    "Account# or rewards card number", "Order no. or gift card number", "ICCID or SIM card number",
    "MemberID or rewards card number", "accountNumberOrRewardsCardNumber", "account_number_or_rewards_card_number",
    "Account number, phone or loyalty card number", "Enter your account number or gift card number",
]
#: Card numbers joined to a name that holds card ('Card account number'), to
#: a number word with no word before it, or to a word that merely ends in num
#: or no (Platinum, Casino), so each keeps its card number.
IDENTIFIER_LOOKALIKES = [
    "Card number or gift card number", "Card no. or gift card number", "Card account number or gift card number",
    "Bank card account number or gift card number", "cardAccountNumberOrGiftCardNumber", "Number or gift card number",
    "Platinum or gift card number", "Casino or gift card number", "Card, account number or rewards card number",
]
#: Payment cards' numbers joined to an ordinary card's number, each named
#: with a payment word, so the payment pattern keeps each card number. The
#: names that hold card or cc keep it by the conjunction pattern too, and CC
#: number and CC no. name a card's number themselves.
IDENTIFIER_PAYMENT_LABELS = [
    "CC number or gift card number", "CC no. or gift card number", "CC account number or gift card number",
    "Credit card number or gift card number", "Visa number or gift card number", "Debit card no. or gift card no.",
]
#: Card names the pattern alone misses on the joined value: only its
#: word-split form names them, so a host that skips the split types into them.
#: CVVCode needs the second break.
NAMED_ONLY_WHEN_SPLIT = [
    "cardNumberInput", "CardNumberTextBox", "ctl00_Main_CardNumberTextBox", "ccNumberInput", "creditCardNumberInput",
    "cardNumberField", "cvvInput", "txtCVV", "CVVCode",
]


def _word_split(value: str, breaks: list[str]) -> str:
    """The value with each word break applied in order, case-sensitive, every
    match replaced by its group and a space."""
    for pattern in breaks:
        value = re.sub(pattern, r"\1 ", value)
    return value


class _ValueForms(NamedTuple):
    """One attribute's value and its word-split form."""

    value: str
    split: str


class _NameForms(NamedTuple):
    """A field's two name forms: its values joined, and its split forms joined."""

    joined: str
    split: str


#: A field's attributes as a card-field example of page.json gives them: each
#: attribute's value, and labels and aria-labelledby as one text, or as a
#: list of texts, one for each label or element the attribute names.
_FieldAttributes = dict[str, str | list[str]]


class _FormField(NamedTuple):
    """Another field of a field's form, as a card-field example of page.json
    lists it in form_fields: its attributes, and its tag, an input when the
    example names none."""

    attributes: _FieldAttributes
    tag: str = "input"


def _text(value: str | list[str], join: str) -> str:
    """A value as the card rule reads it: a list's texts joined with `join`."""
    return value if isinstance(value, str) else join.join(value)


def _value_forms(attributes: _FieldAttributes, *, join: str = " ") -> list[_ValueForms]:
    """Each of page.json's card_field_attributes in order, a missing one
    empty, with its word-split form. Several labels' texts, or several
    aria-labelledby elements', join with `join`, a space unless given."""
    limits = _load("page").limits
    values = (_text(attributes.get(name, ""), join) for name in limits["card_field_attributes"])
    return [_ValueForms(value, _word_split(value, limits["card_field_word_breaks"])) for value in values]


def _max_length(written: str) -> int:
    """An input's maxLength, as the browser reads its maxlength attribute: an
    HTML non-negative integer (ASCII white space, then a + or a - or neither,
    then ASCII digits, anything after them left out), or -1 with no
    maxlength (''), one it can't read, a negative one or one past
    _MAX_LENGTH_LIMIT."""
    read = re.match(r"[\t\n\f\r ]*([+-]?)([0-9]+)", written)
    if read is None:
        return -1
    length = int(read.group(2))
    return -1 if (read.group(1) == "-" and length) or length > _MAX_LENGTH_LIMIT else length


def _room(attributes: _FieldAttributes, tag: str) -> float:
    """How many characters the browser lets a person type into the field: an
    input's maxLength where its type, read as its type property reads it, is
    one of CARD_FIELD_LENGTH_TYPES and its maxLength is 1 or more; no limit
    otherwise."""
    kind = _text(attributes.get("type", ""), " ").lower()
    state = kind if kind in _INPUT_TYPES else "text"
    length = _max_length(_text(attributes.get("maxlength", ""), " "))
    return length if tag == "input" and state in CARD_FIELD_LENGTH_TYPES and length >= 1 else math.inf


def _named_exactly_by_name(attributes: _FieldAttributes) -> bool:
    """Whether the field's name or id, ignoring case, is one of page.json's
    card_field_exact_names."""
    exact = _load("page").limits["card_field_exact_names"]
    return any(_text(attributes.get(name, ""), " ").lower() in exact for name in ("name", "id"))


def _holds_no_card_number(attributes: _FieldAttributes, tag: str, form_fields: list[_FormField]) -> bool:
    """Whether the browser holds the field and the other fields of its form
    named pan to too few characters for a card's number: the room (_room) of
    the field and of each of `form_fields` whose name or id is one of
    card_field_exact_names and that the card rule reads (a select, or an
    input of no skipped type) adds up to below CARD_NUMBER_MIN_DIGITS. A
    host finds a field's form fields in its form, or with no form in its
    document or shadow root among the fields with no form."""
    skipped = _load("page").limits["card_field_skipped_types"]
    pan = [
        field for field in form_fields
        if _named_exactly_by_name(field.attributes) and (
            field.tag == "select"
            or (field.tag == "input" and _text(field.attributes.get("type", ""), " ").lower() not in skipped)
        )
    ]
    return _room(attributes, tag) + sum(_room(field.attributes, field.tag) for field in pan) < CARD_NUMBER_MIN_DIGITS


def _holds_payment_word(pair: _ValueForms) -> bool:
    """Whether page.json's payment pattern, ignoring case, matches the value
    or its split form."""
    payment = _load("page").limits["card_field_payment"]
    return any(re.search(payment, form, re.IGNORECASE) for form in pair)


def _kept_by_a_conjunction(before: str) -> bool:
    """Whether the conjunction pattern, its three parts in page.json as one
    (CARD_FIELD_CONJUNCTION), ignoring case, matches the text before an exempt
    match, which keeps the match."""
    return re.search(CARD_FIELD_CONJUNCTION, before, re.IGNORECASE) is not None


def _leading_exempt_name_ends(form: str, exempt_name: str) -> list[int]:
    """Where the form's leading exempt names end: `exempt_name` (page.json's
    card_field_exempt_name), ignoring case, read at the form's start and again
    where each match ends, until it doesn't match."""
    name = re.compile(exempt_name, re.IGNORECASE)
    ends: list[int] = []
    while (match := name.match(form, ends[-1] if ends else 0)) is not None:
        ends.append(match.end())
    return ends


#: page.json's limits, or a test's changes to them.
_Limits = dict[str, int | float | str | list[str]]


def _keeps_in_one_pass(form: str, limits: _Limits) -> Callable[[re.Match[str]], bool]:
    """Whether each exempt match in `form`, taken in order, stays, as
    page.json reads it in one pass, by `limits` (page.json's): when
    card_field_join, ignoring case, matches the text from the end of the
    exempt match before it, or from the form's start, to the match, unless
    one of the form's leading exempt names ends where card_field_article,
    ignoring case, matches the rest of the text before the match whole."""
    join = re.compile(limits["card_field_join"], re.IGNORECASE)
    article = re.compile(limits["card_field_article"], re.IGNORECASE)
    ends = _leading_exempt_name_ends(form, limits["card_field_exempt_name"])
    after = 0

    def keeps(match: re.Match[str]) -> bool:
        nonlocal after
        start, from_ = match.start(), after
        after = match.end()
        names = bisect_right(ends, start)
        leading = names > 0 and article.match(form[ends[names - 1]:start]) is not None
        return join.match(form[from_:start]) is not None and not leading

    return keeps


def _exempted(
    pair: _ValueForms, keeps: Callable[[str], bool] | None = None, exempt: str | None = None,
    parts: dict[str, str] | None = None,
) -> _ValueForms:
    """The value and its split form, each with every match of the exempt
    pattern (`exempt`, page.json's), ignoring case, replaced with a space, but
    a match that stays (`keeps`, a check of the text before the match, read in
    the form as it was before any replacement; page.json's one pass,
    _keeps_in_one_pass, with `parts` in place of its limits, when None)."""
    limits = {**_load("page").limits, **(parts or {})}
    exempt = exempt or limits["card_field_exempt"]

    def exempted(form: str) -> str:
        stays = (
            _keeps_in_one_pass(form, limits) if keeps is None else lambda match: keeps(match.string[: match.start()])
        )
        return re.sub(exempt, lambda match: match.group(0) if stays(match) else " ", form, flags=re.IGNORECASE)

    return _ValueForms(*(exempted(form) for form in pair))


def _joined(forms: list[_ValueForms]) -> _NameForms:
    """The values joined in order with a space, and the split forms joined so."""
    return _NameForms(" ".join(pair.value for pair in forms), " ".join(pair.split for pair in forms))


def _names_a_card(forms: _NameForms) -> bool:
    """Whether page.json's card pattern, ignoring case, matches either name form."""
    name = _load("page").limits["card_field_name"]
    return any(re.search(name, form, re.IGNORECASE) for form in forms)


def _runs(texts: list[str]) -> list[list[str]]:
    """A value's texts in runs that the exempt step reads as one: each text
    that a match of page.json's card_field_apart, ignoring case, in the texts
    joined with a space runs into from the text before it starts a new run."""
    starts, at = [], 0
    for text in texts:
        starts.append(at)
        at += len(text) + 1
    into: set[int] = set()
    for match in re.finditer(_load("page").limits["card_field_apart"], " ".join(texts), re.IGNORECASE):
        into.update(range(bisect_right(starts, match.start()), bisect_left(starts, match.end())))
    runs: list[list[str]] = []
    for index, text in enumerate(texts):
        if index == 0 or index in into:
            runs.append([])
        runs[-1].append(text)
    return runs


def _exempted_value(value: str | list[str]) -> _ValueForms:
    """A value and its split form with every exempt match that doesn't stay
    replaced with a space (_exempted). A list of several texts reads as its
    texts joined with a space, as one text, but apart where card_field_apart
    runs from one text into the next: each run of texts (_runs) has its
    matches replaced on its own, then the runs join with a space."""
    breaks = _load("page").limits["card_field_word_breaks"]
    texts = value if isinstance(value, list) else [value]
    joined = (" ".join(run) for run in _runs(texts))
    runs = [_exempted(_ValueForms(run, _word_split(run, breaks))) for run in joined]
    return _ValueForms(" ".join(pair.value for pair in runs), " ".join(pair.split for pair in runs))


def _name_forms(attributes: _FieldAttributes) -> _NameForms:
    """A field's two name forms as page.json gives them: unless the payment
    pattern matches one of its values or split forms, every exempt match that
    doesn't stay (_keeps_in_one_pass) is replaced with a space in each value
    and each split form on its own (_exempted_value); then the values are
    joined in order with a space, and the split forms so."""
    forms = _value_forms(attributes)
    if not any(_holds_payment_word(pair) for pair in forms):
        limits = _load("page").limits
        forms = [_exempted_value(attributes.get(name, "")) for name in limits["card_field_attributes"]]
    return _joined(forms)


def _card_named(
    attributes: _FieldAttributes, *, tag: str = "input", form_fields: list[_FormField] | None = None,
) -> bool:
    """The rule as page.json gives it: never for a textarea, nor for an input
    whose type, ignoring case, card_field_skipped_types lists; otherwise the
    card pattern on either name form. A field with no type key is a text
    input, and `form_fields` are the other fields of its form, none unless
    given: a page.json example with no form_fields is its form's only field.
    anton runs this rule only in its tests: a read lists only part of a
    page, so anton reads each listed field's value_hidden as its host marks
    it, and only a host sees a field's whole form."""
    kind = _text(attributes.get("type", ""), " ")
    if tag == "textarea" or kind.lower() in _load("page").limits["card_field_skipped_types"]:
        return False
    return _names_a_card(_name_forms(attributes)) or _named_exactly(attributes, tag, form_fields or [])


def _named_exactly(attributes: _FieldAttributes, tag: str, form_fields: list[_FormField]) -> bool:
    """Whether the field's name or id, ignoring case, is one of page.json's
    card_field_exact_names, the browser holds it and the other fields of its
    form named pan to no maxlengths too short together for a card's number
    (_holds_no_card_number), and nothing says it holds
    another number: a value holds a payment word, or the exempt pattern
    matches none of its values or their split forms and
    card_field_exact_exempt doesn't match its other values (aria-label,
    placeholder, labels, aria-labelledby) joined with CARD_FIELD_EXACT_JOIN.
    Both exempt checks read several labels' or elements' texts inside one
    value joined with CARD_FIELD_EXACT_JOIN too, while the payment word
    check reads them joined with a space, as the card pattern does. So a
    field named pan is a card's, and so is one labeled 'PAN No.' alone, or
    with the placeholder PAN and the label Card, or with two labels PAN and
    Card, or PAN and Card number, while one named pan and labeled 'PAN card
    number', or 'PAN No.' with the placeholder ABCDE1234F, is India's PAN's,
    and so is one labeled PAN with maxlength 10 alone in its form, while each
    of four boxes named pan held to maxlength 4 is a card's."""
    limits = _load("page").limits
    if not _named_exactly_by_name(attributes) or _holds_no_card_number(attributes, tag, form_fields):
        return False
    apart = _value_forms(attributes, join=CARD_FIELD_EXACT_JOIN)
    exempt = limits["card_field_exempt"]
    others = CARD_FIELD_EXACT_JOIN.join(
        _text(attributes.get(name, ""), CARD_FIELD_EXACT_JOIN)
        for name in limits["card_field_attributes"] if name not in ("name", "id")
    )
    return any(_holds_payment_word(pair) for pair in _value_forms(attributes)) or not (
        any(re.search(exempt, form, re.IGNORECASE) for pair in apart for form in pair)
        or re.search(limits["card_field_exact_exempt"], others, re.IGNORECASE)
    )


#: How page.json's card rule lists the words card may end, each of
#: NON_PAYMENT_CARD_WORDS once and in order.
NON_PAYMENT_CARD_WORDS_LISTED = ", ".join(NON_PAYMENT_CARD_WORDS[:-1]) + f" or {NON_PAYMENT_CARD_WORDS[-1]}"
#: page.json's card rule on a card's number and security code in Spanish,
#: Portuguese, French, Italian and German, word for word.
MULTILINGUAL_CARD_RULE = (
    "The card pattern matches a card's number and security code in Spanish, Portuguese, French, Italian and German "
    "too. A number word (número, numero, numéro, num, núm, nro, nr, nº, n°, n.º, no. or n.) that starts a word, "
    "then de, do, da, di, del, della, dello, dell, du, des, d' or none, then la, el, le, tu, su, seu, sua, votre, "
    "ta, tua, vostra, vuestra or none, then a card (tarjeta, cartão, cartao, carte or carta, or a plural of one) "
    "names a card's number: 'Número de tarjeta', 'Número do cartão', 'Numéro de votre carte', 'Numero della "
    "carta' and numeroTarjeta. So does a card that starts a word, then de, do, da or any of those or none, then a "
    "number word other than no. and n., as in cartao_numero. In German, Karte or Karten wherever it sits, then "
    "Nummer, Nummern, Nr or No, names a card's number ('Kartennummer', 'Kreditkartennummer', 'Karten-Nr.'), and "
    "so does Nummer at a word's start, then der, Ihrer, deiner or eurer, then a word that ends in Karte ('Nummer "
    "Ihrer Kreditkarte'). Prüfnummer wherever it sits, Prüfziffer and Prüfcode right after Karte or Karten, and "
    "cryptogramme at a word's start name a card's security code, and the security code branch reads código de "
    "seguridad, código de segurança, code de sécurité, codice di sicurezza, Sicherheitscode and Sicherheitsnummer "
    "as it reads security code. Its one-time words in those languages are enviado, enviada, enviados, enviadas, "
    "enviamos, enviaremos, envió, envio, autenticador, edificio, portón, portão, prédio, gesendet, geschickt, "
    "zugesandt, zugeschickt, Gebäude, envoyé, envoyée, envoyés, envoyées, envoyons, enverrons, authentificateur, "
    "authentification, bâtiment, immeuble, portail, inviato, inviata, inviati, inviate, inviamo, invieremo, "
    "autenticatore and cancello. A word of these languages that starts a word has no letter, an accented one "
    "included, or digit right before it, and a card or a number word after a card has none right after it, so "
    "'Carte numérique', 'Nome no cartão', 'Número de cartera' and cartella name no card, and nor do an ISBN's "
    "Prüfziffer and a human check's Prüfcode. The exempt pattern also matches such a number word and card, then de, do, da or any of "
    "those or none, then la, el, le, lo or none, then a kind of card that isn't a payment card, as a word of its "
    "own: a gift card (regalo, presente, cadeau), a loyalty, points or member card (fidelidad, fidelización, "
    "fidelização, fidelidade, fidélité, fedeltà, puntos, pontos, points, punti, vantaggi, socio, sócio, miembro, "
    "membro, membre, adhérent), a library, transit or student card (biblioteca, bibliothèque, transporte, "
    "transport, trasporto, Navigo, SUBE, Bip, estudiante, estudante, étudiant, studente, universitario), a health "
    "or insurance card (sanitaria, salud, saúde, nacional de saúde, seguro, Vitale, mutuelle, santé, assurance, "
    "salute, assicurazione, nazionale or regionale dei servizi, SUS), an identity, residence, voter or boarding "
    "card (identidad, identidade, identité, identità, cidadão, residencia, residência, séjour, résident, "
    "résidence, soggiorno, électeur, électorale, elettorale, embarque, embarquement, imbarco), a professional's "
    "card (profesional, professionnelle), a SIM, a business card (visita, visite), a car's registration (grise, "
    "circulación, circolazione, propiedad), or a discount, staff or subscription card (descuento, desconto, "
    "réduction, sconto, empleado, funcionário, employé, dipendente, abono, abonado, abonnement), a vaccination "
    "card (vacunación, vacuna, vacunas, vacinação, vacina, vacinas, vaccination, vaccinazione, vaccinale), a health "
    "plan or medical card (convênio, plano de saúde, obra social, tiers payant, médico, médica, médicale), a "
    "disability card (discapacidad, minusvalía, deficiência, pessoa com deficiência, mobilité inclusion, "
    "invalidité, invalidità, handicap, disabilità, europea della disabilità), a volunteer's card (voluntario, "
    "voluntário, voluntariado, bénévole, bénévolat, volontario, volontariat, volontariato), a youth card (joven, "
    "jóvenes, juventud, jovem, juventude, jeune, jeunesse, giovani, gioventù), a senior's or pension card "
    "(jubilado, pensionista, mayores, tercera edad, aposentado, idoso, melhor idade, retraité, senior, sénior, "
    "pensionato, anziani), a citizen card (ciudadano, ciudadana, citoyen, cittadino, cittadinanza), an access "
    "card (acceso, acesso, accès, accesso) or a rewards card (recompensas, récompenses, premi), unless or (o, u, "
    "ou, oppure or od) or a slash follows, then another card or a bank's (bancaria, bancária, bancaire). So "
    "'Número de la tarjeta regalo', 'Número do Cartão de Cidadão', 'Numéro de carte de fidélité', 'Numero carta "
    "d'identità', 'Número de tarjeta de circulación', 'Numéro de carte d'électeur' and 'Número do cartão SUS' are "
    "ordinary, while 'Número de tarjeta regalo o bancaria' names a card's number. A store's card (cliente, "
    "client) isn't such a kind, since it may pay. SUS counts only right after cartão, cartao or do and a space or "
    "separator, since sus is also Spanish for their, so 'Número de tarjeta de sus clientes' names a card's "
    "number. Convênio counts only right after do or da and a space or separator, since a cartão convênio is a "
    "payroll card that pays at the shops that take it, so 'Número do cartão do convênio', a health plan's card, is "
    "ordinary and 'Número do cartão convênio' names a card's number. In German the exempt pattern matches a kind "
    "of card that isn't a payment card run into Karte or Karten and its number: Kunden, Geschenk, Gutschein, "
    "Mitglied, Mitglieds, Bonus, Treue, Vorteils, Rabatt, Punkte, Club, Klub, Payback, Bahn, Fahr, Eintritts, "
    "Dauer, Jahres, Monats, Wochen, Saison, SIM, Versicherten, Gesundheits, Krankenkassen, Studenten, "
    "Studierenden, Schüler, Bibliothek, Bibliotheks, Bücherei, Leser, Mensa, Park, Zutritts, Zugangs, Mitarbeiter, "
    "Dienst, Ausweis, Visiten, Post, Land, Speise, Ehrenamt, Ehrenamts, Freiwilligen, Jugend, Impf, Behinderten, "
    "Senioren, Patienten or Bürger ('Kundenkartennummer', 'Geschenkkarten-Nr.', 'Ehrenamtskartennummer'), and "
    "Nummer der, Ihrer, deiner or eurer before a word whose such kind runs into Karte ('Nummer Ihrer "
    "Kundenkarte'). Tank isn't such a kind, since a fuel card pays at the pump, so 'Tankkartennummer' names a "
    "card's number."
)
#: Cards whose own word rules out a payment card, in Spanish, Portuguese,
#: French, Italian and German: a vaccination, health plan, medical,
#: disability, volunteer, youth, senior, citizen, access or rewards card,
#: each ordinary on both hosts. The first five are the labels of the
#: look-alike pages a both-ways run reads ('Número de tarjeta de vacunación',
#: 'Número do cartão do convênio', 'Numéro de carte mobilité inclusion',
#: 'Ehrenamtskartennummer', 'Numero della Carta Giovani').
PURPOSE_CARD_NAMES = [
    "Número de tarjeta de vacunación", "Número do cartão do convênio", "Numéro de carte mobilité inclusion",
    "Ehrenamtskartennummer", "Numero della Carta Giovani", "Numero della Carta Giovani Nazionale",
    "Número de tarjeta de vacunas", "Número de tarjeta de discapacidad", "Número de tarjeta de voluntario",
    "Número de Tarjeta Joven", "Número de la tarjeta de obra social", "Número de tarjeta médica",
    "Número de tarjeta de jubilado", "Número de tarjeta ciudadana", "Número de tarjeta de acceso",
    "Número de tarjeta de recompensas", "Número do cartão do plano de saúde", "Número do cartão de vacinação",
    "Número do Cartão Jovem", "Número do cartão da pessoa com deficiência", "Número do cartão de voluntário",
    "Número do cartão do idoso", "Número do cartão de acesso", "Numéro de carte d'invalidité",
    "Numéro de carte de tiers payant", "Numéro de carte de bénévole", "Numéro de carte jeune",
    "Numéro de carte senior", "Numéro de carte de vaccination", "Numéro de carte d'accès",
    "Numéro de carte de retraité", "Numero della carta europea della disabilità", "Numero della carta del volontario",
    "Numero carta vaccinale", "Numero della carta del cittadino", "Numero carta di accesso", "Numero carta medica",
    "Jugendkartennummer", "Impfkartennummer", "Behindertenkartennummer", "Seniorenkartennummer",
    "Patientenkartennummer", "Freiwilligenkartennummer", "Bürgerkartennummer", "Nummer Ihrer Ehrenamtskarte",
]
#: Their twins that pay, each card-named on both hosts: a fuel card, which
#: pays at the pump; a payroll purchase card (cartão convênio, with no do or
#: da before convênio, as a health plan's card has); and a youth card
#: followed by or and a bank's card.
PURPOSE_CARD_TWINS = ["Tankkartennummer", "Número do cartão convênio", "Número de tarjeta joven o bancaria"]
#: Card numbers and security codes in Spanish, Portuguese, German, French and
#: Italian as checkouts label and name them (most word for word from Adyen's,
#: WooCommerce's and Magento's localization files), each card-named on both
#: hosts. A host whose rule reads English alone shows each one's value and
#: types into it.
MULTILINGUAL_CARD_NAMES = [
    "Número de tarjeta", "Número de la tarjeta", "Número de tarjeta de crédito", "Nº de tarjeta",
    "Número de tu tarjeta", "numeroTarjeta", "num_tarjeta", "Código de seguridad", "Número do cartão",
    "Número de cartão", "Numero do cartao", "numero_cartao", "cartao_numero", "Código de segurança", "Kartennummer",
    "Kreditkartennummer", "Karten-Nr.", "kartenNummer", "Nummer Ihrer Kreditkarte", "Kredit- oder Kundenkartennummer",
    "Prüfnummer", "Kartenprüfnummer", "Kartenprüfziffer", "Sicherheitscode", "Numéro de carte", "Numéro de la carte",
    "Numéro de carte bancaire", "N° de carte", "numeroCarte", "Cryptogramme visuel", "Code de sécurité", "Numero carta",
    "Numero della carta", "Numero di carta", "numeroCarta", "Codice di sicurezza",
    "Número de tarjeta regalo o bancaria", "Número de tarjeta de sus clientes",
    "Número de tarjeta profesional o bancaria", "Numéro de carte bancaire professionnelle",
    *PURPOSE_CARD_TWINS,
]
#: A car's registration, a professional's card, a voter card, a transit card
#: and a health card, none of which pays, labeled as forms in Mexico,
#: Colombia, Argentina, Chile, France, Italy and Brazil label them. Each is
#: ordinary on both hosts; a host whose exempt pattern lacks their kinds
#: reads each as card-named, masks it and types into none of them.
MULTILINGUAL_LOOKALIKE_NAMES = [
    "Número de tarjeta de circulación", "Número de la tarjeta de circulación", "Número de tarjeta de propiedad",
    "Número de tarjeta profesional", "Número de tarjeta SUBE", "Número de tarjeta Bip", "Numéro de carte d'électeur",
    "Numéro de carte électorale", "Numéro de carte professionnelle", "Numero della carta di circolazione",
    "Numero carta elettorale", "Número do cartão SUS", "Número do Cartão do SUS", "Nº do cartão SUS",
    *PURPOSE_CARD_NAMES,
]
#: A German payment card's name joined by a conjunction to an ordinary
#: card's number, which only the conjunction keeps.
GERMAN_CONJOINED_CARD_LABELS = ["Kredit- oder Kundenkartennummer"]
#: Their look-alikes in those languages, each ordinary on both hosts: a gift,
#: loyalty, member, transit, student, library, health, identity, residence
#: or SIM card's number, a cardholder's name, a one-time code that says it
#: was sent, a card's information, a wallet, an ISBN's check digit and a
#: human check's code.
MULTILINGUAL_ORDINARY_NAMES = [
    "Número de la tarjeta regalo", "Número de tarjeta de fidelización", "Número de tarjeta sanitaria",
    "Número de la tarjeta de transporte", "Número de tarjeta de estudiante", "Número de tarjeta de la biblioteca",
    "numeroTarjetaRegalo", "Tarjeta regalo", "Titular de la tarjeta", "Información de tarjeta", "Número de cartera",
    "Número de tarjeta regalo o correo electrónico", "Te enviamos un código de seguridad por SMS",
    "Número do cartão-presente", "Número do Cartão de Cidadão", "Número do cartão de fidelidade",
    "Número do Cartão Nacional de Saúde", "Cartão de cidadão", "Nome no cartão",
    "Digite o código de segurança enviado para o seu e-mail", "Kundenkartennummer", "Geschenkkarten-Nr.",
    "Payback-Kartennummer", "Mitgliedskartennummer", "SIM-Kartennummer", "Versichertenkartennummer", "Kundenkarte",
    "Karteninhaber", "Nummer Ihrer Kundenkarte", "ISBN-10-Prüfziffer", "Bitte geben Sie den Prüfcode ein",
    "Wir haben Ihnen einen Sicherheitscode per SMS gesendet", "Numéro de carte cadeau", "Numéro de carte de fidélité",
    "Numéro de carte Vitale", "N° de carte grise", "Numéro de carte d'identité", "Carte de fidélité",
    "Titulaire de la carte", "Saisissez le code de sécurité envoyé par SMS", "Carte numérique", "Numero carta regalo",
    "Numero tessera fedeltà", "Numero tessera sanitaria", "Numero carta d'identità", "Tessera",
    "Numero della Carta Nazionale dei Servizi", "Inserisci il codice di sicurezza che ti abbiamo inviato",
] + MULTILINGUAL_LOOKALIKE_NAMES
#: page.json's examples of a field named pan: a card's, unless its values
#: name an ordinary card or India's PAN and nothing of a payment card's.
EXACT_NAME_EXAMPLES = {
    "a field named pan": (True, {"name": "pan"}),
    "a field whose id is PAN and whose placeholder shows a card number": (
        True, {"id": "PAN", "placeholder": "1234 1234 1234 1234"},
    ),
    "a field named pan and labeled for a PAN card's number": (False, {"name": "pan", "labels": "PAN card number"}),
    "a field whose placeholder is pan": (False, {"placeholder": "pan"}),
    "a KYC form's field named pan, labeled PAN, whose placeholder has a PAN's shape": (
        False, {"name": "pan", "id": "pan", "placeholder": "ABCDE1234F", "labels": "PAN"},
    ),
    "a field named pan and labeled PAN alone": (True, {"name": "pan", "labels": "PAN"}),
    "a field named pan whose placeholder is PAN and whose label is Card": (
        True, {"name": "pan", "placeholder": "PAN", "labels": "Card"},
    ),
    "a field named pan and labeled for a permanent account number": (
        False, {"name": "pan", "labels": "Permanent Account Number (PAN)"},
    ),
    "a field named pan and labeled for India's PAN in Hindi": (False, {"name": "pan", "labels": "पैन नंबर"}),
    "a field named pan on an income tax form": (
        False, {"name": "pan", "aria-label": "PAN as per your income tax return"},
    ),
    "a checkout's field named pan and labeled Card": (
        True, {"name": "pan", "id": "pan", "placeholder": "•••• •••• •••• ••••", "labels": "Card"},
    ),
    "a field named pan and labeled PAN whose placeholder shows a card number": (
        True, {"name": "pan", "placeholder": "4111 1111 1111 1111", "labels": "PAN"},
    ),
    "a field named pan and labeled for a card's PAN": (True, {"name": "pan", "labels": "Card PAN"}),
    "a field named pan and labeled for a primary account number": (
        True, {"name": "pan", "labels": "PAN (primary account number)"},
    ),
    "a field named pan and labeled PAN whose aria-label names a debit card": (
        True, {"name": "pan", "aria-label": "Debit card", "labels": "PAN"},
    ),
}
#: page.json's card rule, word for word.
CARD_RULE = (
    "A field's card rule names only a field a person types a card's number or code in or picks it from: a select, "
    "an editor, or an input of any type but those card_field_skipped_types lists, read ignoring case (checkbox, "
    "radio, button, submit, reset, image, file, range, color and hidden), so an input with no type or one the "
    "browser doesn't know is one, as is a text, tel, number, password, search, email or url input, and a checkbox "
    "labeled 'Save my card number for next time' or a radio labeled 'Card number' is never card-named. Nor is a "
    "textarea, whose text is a message: a support form's or a chat's box whose placeholder says 'Never share your "
    "full card number in chat.' takes the person's words. "
    "The rule reads each value of the field's card_field_attributes, a missing one as empty: the values of its "
    "name, id, aria-label and placeholder attributes, then labels, the text content of each label of the field (a "
    "label whose for attribute names its id, or one around it, as the field's labels property lists them), and "
    "aria-labelledby, the text content of each element whose id that attribute names, found in the field's own "
    "document or shadow root, else in the page's document. Each of those two texts leaves out the text inside the "
    "field itself and joins its elements' texts with a space, or with ' | ' where card_field_exempt or "
    "card_field_exact_exempt reads it in the exact-name step below. It reads "
    "each value and that value's word-split form: each of card_field_word_breaks applied in order, case-sensitive, "
    "replacing every match with its first group and a space ($1 ), so cardNumberInput reads as card Number Input "
    "and CVVCode as CVV Code. Then every match of card_field_exempt, ignoring case, is replaced with a "
    "space in each value and in each split form on its own, so an exempt match never runs from one attribute into "
    "the next, but a match stays when the text before it in its form, read before any replacement, ends in a join, "
    "unless that text is all leading exempt names. The text ends in a join when card_field_join, ignoring case, "
    "matches it; a host reads card_field_join from the end of the exempt match before it, or from the form's start, "
    "which gives the same answer, since no join holds an exempt match's last character. The form's leading exempt "
    "names are what card_field_exempt_name, ignoring case, matches at the form's start and again where each match "
    "ends, until it doesn't match, and the text before a match is all leading exempt names when one of them ends "
    "where card_field_article, ignoring case, matches the rest of that text whole. So each pattern reads each part "
    "of a form once, and the rule takes time in step with a value's length. Where labels or aria-labelledby holds "
    "several texts, the exempt step reads them joined with a space as one text, except where a match of "
    "card_field_apart, ignoring case, runs from one text into the next: PAN, which is both India's tax ID and a "
    "card's primary account number, then card. Each text such a match runs into starts a new run of texts, each "
    "run has its exempt matches replaced on its own, and the runs then join with a space. So a field named number "
    "with two labels, a visually hidden 'PAN' and 'Card number', is card-named, while the two texts read as one "
    "would name India's PAN card's number. Every other exempt word reads across the texts, so a field whose "
    "aria-labelledby names an 'Aadhaar' element and a 'card number' element, a 'Gift card' element and a 'Number' "
    "element, or a 'PAN card' element and a 'Number' element is ordinary, as one label with their texts is. A "
    "field skips the exempt step when "
    "card_field_payment, ignoring case, matches any of its values or their split forms. The field's two name forms "
    "are then its values joined in that order with a space and its split forms joined the same way, and the field "
    "is card-named when card_field_name, ignoring case, matches either name form. A field whose name or id, "
    "ignoring case, is one of card_field_exact_names (pan, a card's primary account number, as payment forms name "
    "its field) is card-named too, unless no value holds a payment word and either card_field_exempt matches one "
    "of its values or their split forms, or card_field_exact_exempt, ignoring case, matches its other values, "
    "those of aria-label, placeholder, labels and aria-labelledby, joined in that order with ' | ' (a space, a bar "
    "and a space). card_field_exempt and card_field_exact_exempt both read labels and aria-labelledby with their "
    "elements' texts joined with ' | ' too, while the payment word check reads them joined with a space, as the "
    "card pattern does. Neither pattern counts the bar as a separator, so no word runs from one value, or one "
    "element's text, into the next: a field whose placeholder is 'PAN' and whose label is 'Card', one with two "
    "labels whose texts are 'PAN' and 'Card' (<label for=pan>PAN</label><label for=pan>Card</label>) or 'PAN' and "
    "'Card number', and one whose aria-labelledby names an element whose text is 'PAN' and one whose text is "
    "'Card' or 'Card number' each hold no PAN card and stay card-named. An exempt card's number that one element's "
    "text names whole still counts, so a field named pan whose aria-labelledby names a 'Library account' element "
    "and a 'Library card number' element is ordinary, while one whose two labels are 'Library' and 'card number' "
    "names no exempt card and stays card-named. "
    "card_field_exact_exempt matches India's PAN, a tax ID that Indian forms name pan too: a PAN card (PAN card, "
    "or Pancard run together), Aadhaar or Aadhar, a permanent account number, income tax or ITR, a PAN's shape "
    "(five letters, "
    "four digits and a letter, as in ABCDE1234F), or Hindi's पैन, स्थायी खाता संख्या or आयकर, each with no letter or "
    "digit, or Devanagari letter or sign, right before or after it; unless those values also name a card other "
    "than the PAN card (card, or Hindi's कार्ड, with no pan that starts a word, or पैन, and at most one space or "
    "separator right before it), a card in Spanish, "
    "Portuguese, French or Italian (tarjeta, cartão, cartao, carte or carta, or a plural of one, as a word of its "
    "own) or German (Karte, wherever it sits), a primary account number or Hindi's credit or debit (क्रेडिट, डेबिट), "
    "or hold a card number's digits or its mask: four digits, x's, bullets (•) or asterisks, then two runs of four "
    "to six and one of one to five, each after a space or a hyphen or none. PAN on its own doesn't count, since a "
    "payment form names a card's number PAN too. So a field named pan and labeled 'PAN card "
    "number', 'Permanent Account Number (PAN)' or 'पैन नंबर', or whose placeholder is ABCDE1234F, holds India's PAN "
    "and stays ordinary, while one labeled 'PAN', 'PAN number', 'Enter 16-digit PAN', 'Card', 'Card PAN' or 'PAN "
    "(primary account number)', or labeled 'PAN' with the placeholder '4111 1111 1111 1111' or the aria-label "
    "'Debit card', stays card-named. "
    "This step names no field, whatever its values say, that the browser holds, with the other fields of its form "
    "named pan, to too few characters for a card's number, which takes 12 to 19 digits. A field's room is its "
    "maxLength, the browser's reading of its maxlength attribute, where it is an input whose type property is "
    "text, search, url, tel, email or password (a missing type, or one the browser doesn't know, reads as text) "
    "and its maxLength is 1 or more. Any other field's room has no limit: one with no maxlength, a maxlength of 0 "
    "or one the browser can't read (maxLength -1), and a number input or a select, which the browser holds to no "
    "maxlength. The step adds up the room of the field and of each other field of its form that the card rule "
    "reads (a select, or an input of a type card_field_skipped_types doesn't list) and whose name or id, ignoring "
    "case, is one of card_field_exact_names; a field with no form shares the fields with no form of its document "
    "or shadow root. Below 12, the field is ordinary; at 12 or more, the step reads the field's values as above. "
    "So a KYC form's field named pan, labeled 'PAN', with maxlength 10, a PAN's length, is ordinary, while the same "
    "field with no maxlength, a virtual terminal's field named pan labeled 'PAN' with maxlength 19, and each of "
    "four boxes named pan held to maxlength 4 that split a card's number on a card PIN reset page stay "
    "card-named. A hidden input named pan beside the KYC field takes nothing the person types, so the KYC field "
    "stays ordinary. anton runs no card rule itself: a read lists only part of a page (each frame apart, and "
    "nothing past its cap), so anton takes each listed field's value_hidden as its host marks it, and only the "
    "host sees a field's whole form. Only this step "
    "reads maxlength: a field whose values name a card's number or security code is card-named by the card "
    "pattern whatever its maxlength, so a CVV's field with maxlength 3 stays card-named. "
    "The card pattern matches a "
    "card's number or security code: number, num, no, code or # after card; number, num, no, cid or # after a cc "
    "that starts a word, in a name form that names no cost center "
    "or cost centre; cvc, cvc2, cvv, cvv2, csc, cvn or ccv as a word of its own or right after card or cc; "
    "verification or a security code after card; verification value; and security code, which counts only when no "
    "sentence of the name form that holds a security code also holds one of the words sent, texted, emailed, SMS, "
    "authenticator, captcha, gate and building, or one of their words in another language below, each as a word "
    "of its own, a name form's sentences ending at each "
    "period, question mark or exclamation mark that white space follows. So a label that says a security code was "
    "sent, such as 'Enter the security code we sent' or 'We sent a security code to your phone. Enter the security "
    "code below.', and a bare 'Verification code' name a one-time code, 'Building or gate security code' a door's "
    "and a field named captcha and labeled 'Enter security code' a human check's, not a card's, while 'Security "
    "code (3 digits). It is never sent to the merchant' and 'Card security code. Your security code is never texted "
    "or emailed.' name a card's, and so does 'Security code (check your email)', which keeps a one-time code the "
    "person types hidden. 'Cost center (CC #)' names an accounting code, while 'CC #' names a card's number. A label "
    "that names a card's security code without card, and names it again in a sentence with one of those words, reads "
    "as a sign-in's, so 'Security code. We'll never ask for your security code by SMS or email.' names none. Before "
    "a number, a code, verification or a security code, card counts wherever it sits, except where it ends one of "
    f"these words, with no letter or digit right before the word: {NON_PAYMENT_CARD_WORDS_LISTED}. So "
    "creditcardnumber, debitcardno, txtcardnumber, ordercardnumber and "
    "'Credit card or giftcard number' name a card's number, and 'Postcard code', 'Wildcard code', 'Scorecard "
    "number', discardCode and 'placard number' name none. "
    "The exempt pattern matches the number, code or security code of a card that isn't a payment card, such as a "
    "gift or e-gift, loyalty, club, points, discount, library or insurance card, a health care, health plan, "
    "medical, prescription, vaccine, vaccination or immunization card, a disability, volunteer or youth card, a "
    "concession, pension or senior card, a transit, campus or access card (bus, Clipper, "
    "Oyster, top-up, campus, access, badge or key card), a travel or service card (flyer, flier, ff, service or "
    "services card), a shop's program card (Nectar, Advantage or Payback card), a government card (permit, ration, "
    "job, EHIC or Ayushman card) or an identity card (an ID, identification, green, residence, Social Security, "
    "Aadhaar, PAN, citizen or voter card, or an employee's or emp ID card), with an ID's id right after its word or "
    "not, so memberIdCardNo and txtEmpIdCardNo are an ID card's; and the last four digits of a card's number ('Last "
    "4 digits of your card number'), which a sign-in asks for to tell the person's card apart. Each word of a "
    "transit, campus, access, travel, service, government or shop program card, and last, counts only with no "
    "letter or digit right before it, so 'Corporation card number' and 'AAdvantage card number' stay card-named. "
    "Store, smart and OneCard aren't exempt words, since such a card may pay, and nor is client, since a bank's "
    "debit card is a client card: 'Store card number', 'Smart card number', 'OneCard number' and 'Client card number "
    "or username' name a card's number, and so does 'Card number (on the back of your bus pass)', since the rule "
    "reads no word after the number. " + MULTILINGUAL_CARD_RULE + " The join pattern matches text that ends in a "
    "join: one or more conjunctions (or, and, German's oder, und and bzw, &, +, / or a comma), each followed only by "
    "spaces or separators (. _ - [ ]), then at most one article "
    "(a, an, the, your or any) followed by spaces or separators. The article pattern matches such an article, or "
    "nothing. The exempt name pattern matches spaces or separators, then a name, the text up to its first "
    "conjunction, then that conjunction and each one right after it, each followed only by spaces or separators, "
    "when the name is exempt: when it ends in an exempt name, or holds neither card nor cc and ends in an "
    "identifier's number, followed only by spaces or separators. So the text before a match keeps it when it ends "
    "in a join and one of its names, its text before its first join and between one join and the next, isn't "
    "exempt. An exempt name is one of the "
    "exempt pattern's qualifiers or the name of an ID document (passport, license, licence, permit, DL or SSN), a "
    "contact (name, phone, telephone, mobile, email or username), a checkout code (promo, promotional, coupon, "
    "voucher or certificate) or a barcode, alone or followed by card, code or address, and then by a number or code "
    "(number, num, no, code or #) or not. An identifier's number is a letter or digit, then number, num or no "
    "after one or more spaces or separators, or # or ID right after it or after spaces or separators, as in "
    "'Account number', 'A-number', 'Order no.', 'Account#' and 'ICCID'. Or, and, oder, und and bzw count only with "
    "no letter or digit right before or after them, an article and an exempt name only with none right before them, "
    "and cc "
    "only with no letter right before or after it. The join pattern reads the text before the match, which an or or "
    "an and right before the match ends, while the exempt name pattern reads the form, where a letter right after an "
    "or or an and makes it no conjunction, so a match right after an or or an and with nothing between them stays: "
    "'Gift orgift card number' names a card's number. So the card number stays when a conjunction before it joins it "
    "to a name that isn't exempt: it stays in 'Card or gift card number', 'Card or eGift card number', 'Card or a "
    "gift card number', 'Payment or rewards card number', 'Card, gift or loyalty card number', 'Card or gift "
    "certificate or gift card number' and 'Card account number or gift card number', and not in 'Gift or loyalty "
    "card number', 'Gift, loyalty, or rewards card number', 'Gift card or library card number', 'Driver license or "
    "ID card number', 'Passport, residence permit or ID card number', 'Phone number or loyalty card number', "
    "'Account number or rewards card number' or 'Gift card number and PIN'. German's conjunctions join so too: "
    "'Kredit- oder Kundenkartennummer' names a card's number. "
    "The payment pattern matches a word for a payment card with no letter right before or after it: "
    "credit, debit, crédito, crédit, débito, débit, prepaid, CC, ATM, EBT, HSA or FSA, or one of the card networks "
    "Visa, Mastercard, Amex, American Express, Discover, Diners, JCB, UnionPay, Maestro, RuPay and Interac. It also "
    "matches Kredit, Debit, EC, Giro and Bank right before Karte, as German runs them into it (Kreditkarte, "
    "EC-Karte). Payment, bank and charge aren't payment words, since they also name a checkout's section. So a "
    "field that names a card number is ordinary only when "
    "the exempt pattern takes out each card number its values name and no value holds a payment word: "
    "giftCardNumber, payment[gift_card_number], payment[gift_card][number], 'Library card number', 'Gift card #', "
    "'Gift card code', 'Clubcard number', 'ID card number', 'PAN card number' and 'Green card number' are ordinary "
    "fields, while giftCardCvv, 'Card #', cardCode, payment[cc_cid], a benefits card's number, 'Diners Club card "
    "number', 'Japan card number', 'Credit card or gift card number', "
    "creditOrGiftCardNumber, 'Visa gift card number', 'Green Dot card number', a field named giftCardNumber with the "
    "placeholder 'Card number', one named cardNumber with the aria-label 'Gift card number' and one with the id "
    "member and the placeholder 'Card number' stay card-named. A field whose label reads 'Credit card number' is "
    "card-named whatever its attributes say, and one whose label reads 'Gift card number' is ordinary when nothing "
    "else names a card number. A select labeled 'Credit or debit card' names no card number, so it isn't "
    "card-named."
)


def _attribute_example(name: str, card_named: bool, attributes: _FieldAttributes) -> None:
    """The page.json example `name` is a field with these attributes that
    the card rule names for a card, or not, as card_named says."""
    example = _load("page").examples[name]
    assert (example.kind, example.where) == ("classification", CARD_FIELD_WHERE)
    assert example.body == {"card_named": card_named, "attributes": attributes}
    assert _card_named(attributes) is card_named, name


def test_the_page_fixture_pins_the_one_card_field_rule_both_hosts_hold():
    """Both hosts hide a card-named field's value, refuse a type into it and
    never read a frame that holds one, by this one rule, so a name gets the
    same answer on either host. Each value is named for a card, or not, in
    any of the attributes alone and in either label text alone, and one field
    is named only by two attributes together, which pins the join. The
    camelCase names an ASP.NET or React form gives its card fields are named
    only by the word split. A benefits card is a payment card, so
    benefitsCardNumber is card-named."""
    page = _load("page")
    assert page.limits["card_field_name"] == CARD_FIELD_NAME
    assert page.limits["card_field_exempt"] == CARD_FIELD_EXEMPT
    assert page.limits["card_field_join"] == CARD_FIELD_JOIN
    assert page.limits["card_field_exempt_name"] == CARD_FIELD_EXEMPT_NAME
    assert page.limits["card_field_article"] == CARD_FIELD_ARTICLE
    assert page.limits["card_field_payment"] == CARD_FIELD_PAYMENT
    assert page.limits["card_field_word_breaks"] == CARD_FIELD_WORD_BREAKS
    assert page.limits["card_field_attributes"] == CARD_FIELD_ATTRIBUTES
    assert page.limits["card_field_skipped_types"] == CARD_FIELD_SKIPPED_TYPES
    assert page.limits["card_field_exact_names"] == CARD_FIELD_EXACT_NAMES
    assert page.limits["card_field_exact_exempt"] == CARD_FIELD_EXACT_EXEMPT
    assert page.limits["card_field_apart"] == CARD_FIELD_APART
    for gone in (
        "A field's card rule reads each value of its card_field_attributes",
        "which counts only in a name form that holds none of the words sent",
        "found in the field's own document or shadow root. Each",
        "(name, id, aria-label and placeholder) joined in that order with a space, a missing one as empty.",
        "A field is card-named when card_field_name, ignoring case, matches the values of",
        "In each form, every match of card_field_exempt, ignoring case, is replaced with a space",
        "such as a gift, loyalty, library or insurance card, so giftCardNumber",
        "credit, debit, prepaid, payment, bank, charge, EBT, HSA or FSA",
        "where it joins an ordinary card to one the exempt pattern doesn't name",
        "An exempt card's name is one of the exempt pattern's qualifiers, alone or followed by card or a card number",
        "It doesn't match text that reads as text that doesn't end in a conjunction or an article",
        "Or, and, an article and an exempt name count only with no letter or digit right before them.",
        "read alone with its own exempt matches replaced, names a card by card_field_name",
        "and the pattern doesn't match when each name ends in an exempt name followed only by spaces or separators.",
        "card_field_attributes (name, id, aria-label and placeholder), a missing one as empty",
        "a checkout code (promo, promotional, coupon, voucher, discount or certificate)",
        "then by a number (number, num, no or #) or not.",
        "each followed only by spaces or separators (. _ -),",
        "which counts only in a sentence that holds none of the words sent",
        "card counts when it starts a word, or when a word that names a kind of card",
        "card verification; verification value; and security code",
        "Before a number, a code or verification, card counts wherever it sits",
        "one of the words sent, texted, emailed, SMS and authenticator, each as a word of its own",
        "(e-mail counting as email)",
        "The exempt pattern matches the number or code of a card that isn't a payment card,",
        "but a match stays when card_field_conjunction, ignoring case, matches the text before it in its form",
        "The conjunction pattern matches text that ends in a join",
        "and the pattern doesn't match when each name is exempt.",
        "those of aria-label, placeholder, labels and aria-labelledby, joined in that order with a space.",
        "field itself and joins its elements' texts with a space. It reads",
        "so no word runs from one value into the next, and a field whose placeholder is 'PAN'",
        "or with ' | ' where the exact-name step below reads it.",
        "labels and aria-labelledby each joining their elements' texts with ' | ' too.",
        "The bar matches none of the pattern's separators",
        "and whose maxLength, the browser's reading of its maxlength attribute, is from 1 to 11.",
        "a health care, medical or prescription card",
    ):
        assert gone not in page.description, gone
    assert CARD_RULE in page.description
    for value in NAMED_ONLY_WHEN_SPLIT:
        assert re.search(CARD_FIELD_NAME, value, re.IGNORECASE) is None, value
        assert re.search(CARD_FIELD_NAME, _word_split(value, CARD_FIELD_WORD_BREAKS), re.IGNORECASE), value
    assert re.search(CARD_FIELD_NAME, _word_split("CVVCode", CARD_FIELD_WORD_BREAKS[:1]), re.IGNORECASE) is None
    named = page.examples["values that name a field for a card"]
    unnamed = page.examples["values that don't name a field for a card"]
    for example, card_named, required in (
        (named, True, CARD_NAMED + GATEWAY_CARD_NAMES + CARD_SECURITY_CODES + PAYMENT_CARD_NAMES
         + PAYMENT_GIFT_CARD_LABELS + COMBINED_PAYMENT_LABELS + CONJOINED_CARD_LABELS + CARD_FIRST_LISTS
         + PAN_LOOKALIKES + IDENTIFIER_LOOKALIKES + IDENTIFIER_PAYMENT_LABELS + CARD_CODE_LABELS
         + RUN_TOGETHER_CARD_NAMES + RUN_IN_CARD_NAMES + RUN_TOGETHER_GIFT_CARD_LABELS + CHECKOUT_SECURITY_CODE_LABELS
         + CARD_SECURITY_CODE_LABELS_WITH_A_ONE_TIME_WORD + CARD_NAMES_A_PAYMENT_CARD_SHARES
         + SECURITY_CODES_FROM_AN_EMAIL + MULTILINGUAL_CARD_NAMES),
        (unnamed, False, NOT_CARD_NAMED + ORDINARY_CARD_NUMBERS + ORDINARY_CARD_CODES + ONE_TIME_CODE_LABELS
         + SIGN_IN_SECURITY_CODE_LABELS + NEVER_SENT_SECURITY_CODE_LABELS + PAYMENT_WORD_LOOKALIKES
         + PAYMENT_SECTION_GIFT_CARDS + EXEMPT_CARD_LISTS + OTHER_NAME_LISTS + WORDED_NAME_LISTS
         + CONJUNCTION_LOOKALIKES + IDENTIFIER_LISTS + WORDS_ENDING_IN_CARD + OTHER_CODE_LABELS + COST_CENTER_CODES
         + MULTILINGUAL_ORDINARY_NAMES),
    ):
        assert (example.kind, example.where) == ("classification", CARD_FIELD_WHERE)
        assert example.body["card_named"] is card_named
        values = example.body["values"]
        assert set(required) <= set(values) and len(set(values)) == len(values)
        for value in values:
            for attribute in CARD_FIELD_ATTRIBUTES:
                assert _card_named({attribute: value}) is card_named, (attribute, value)
    assert "benefitsCardNumber" in named.body["values"] and "benefitsCardNumber" not in unnamed.body["values"]
    together = page.examples["a field named for a card only by two of its attributes together"]
    assert together.body["card_named"] is True
    attributes = together.body["attributes"]
    assert _card_named(attributes)
    assert not any(_card_named({name: value}) for name, value in attributes.items())
    for name, (card_named, attributes) in EXACT_NAME_EXAMPLES.items():
        _attribute_example(name, card_named, attributes)


def test_the_exempt_pattern_takes_out_only_an_ordinary_card_s_number_and_never_a_payment_card_s_name():
    """A gift, loyalty, library, insurance or identity card's number is an
    ordinary field on both hosts: readable, and typed into. The exempt
    pattern's qualifiers need no word boundary (txtGiftCardNumber), so each
    payment name in page.json that neither a payment word nor a conjunction
    keeps is checked for a match in both forms: a qualifier that would take
    a payment card's name, as benefits would take the benefits cards', fails
    here, so benefits isn't one. A host that skips the
    exempt step reads giftCardNumber as card-named; one that skips it on the
    split form reads ctl00_Main_GiftCardNumberTextBox so; one that drops the
    field when the exempt pattern matches anywhere, instead of taking the
    match out, misses cardNumber beside the label 'Gift card number'. An id
    counts only with no letter or digit right before it, or right after a
    qualifier: counting every id reads prepaidCardNumber as ordinary, and
    counting an id only at a word's start reads memberIdCardNo as card-named,
    since its value, where a letter sits right before its Id, names a card's
    number though its split form is exempt."""
    page = _load("page")
    exempt = page.limits["card_field_exempt"]
    named_despite_an_exempt_match = (
        PAYMENT_GIFT_CARD_LABELS + COMBINED_PAYMENT_LABELS + CONJOINED_CARD_LABELS + CARD_FIRST_LISTS
        + IDENTIFIER_LOOKALIKES + IDENTIFIER_PAYMENT_LABELS + RUN_TOGETHER_GIFT_CARD_LABELS
        # AAdvantage splits to A Advantage, where Advantage starts a word, so
        # only its value as written keeps its card number.
        + ["AAdvantage card number"] + GERMAN_CONJOINED_CARD_LABELS
    )
    for value in page.examples["values that name a field for a card"].body["values"]:
        if value in named_despite_an_exempt_match:
            continue
        for attribute in CARD_FIELD_ATTRIBUTES:
            for form in (form for pair in _value_forms({attribute: value}) for form in pair):
                assert re.search(exempt, form, re.IGNORECASE) is None, (attribute, value, form)
    for value in ORDINARY_CARD_NUMBERS + ORDINARY_CARD_CODES:
        assert any(re.search(exempt, form, re.IGNORECASE) for form in _value_forms({"name": value})[0]), value
    assert re.search(CARD_FIELD_NAME, "giftCardNumber", re.IGNORECASE)
    value, split = _value_forms({"name": "ctl00_Main_GiftCardNumberTextBox"})[0]
    assert re.search(exempt, value, re.IGNORECASE) is None and re.search(CARD_FIELD_NAME, split, re.IGNORECASE)

    beside = page.examples["a card field whose aria-label names a gift card"]
    assert (beside.kind, beside.where) == ("classification", CARD_FIELD_WHERE)
    assert beside.body == {
        "card_named": True, "attributes": {"name": "cardNumber", "aria-label": "Gift card number"},
    }
    assert _card_named(beside.body["attributes"])
    assert _card_named({"name": "cardNumber"}) and not _card_named({"aria-label": "Gift card number"})
    beside_forms = _value_forms(beside.body["attributes"])
    assert any(re.search(exempt, form, re.IGNORECASE) for pair in beside_forms for form in pair)

    unbounded = exempt.replace("|(?<![a-z0-9])id|", "|id|")
    assert unbounded != exempt
    left = re.sub(unbounded, " ", "prepaidCardNumber", flags=re.IGNORECASE)
    assert re.search(CARD_FIELD_NAME, left, re.IGNORECASE) is None
    assert re.search(exempt, "prepaidCardNumber", re.IGNORECASE) is None
    no_id_after_a_qualifier = exempt.replace("(" + _SEP + "*id)?", "", 1)
    assert no_id_after_a_qualifier != exempt
    for value in ID_CARD_NUMBERS_RUN_TOGETHER:
        assert all(re.search(exempt, form, re.IGNORECASE) for form in _value_forms({"name": value})[0]), value
        assert not _card_named({"name": value}), value
    for value in ("memberIdCardNo", "voterIdCardNumber", "studentIdCardNumber"):
        assert re.search(no_id_after_a_qualifier, value, re.IGNORECASE) is None, value
        assert _card_named_keeping({"name": value}, _kept_by_a_conjunction, exempt=no_id_after_a_qualifier), value
    assert re.search(no_id_after_a_qualifier, "prepaidCardNumber", re.IGNORECASE) is None


def test_the_exempt_step_runs_on_each_attribute_value_on_its_own():
    """An exempt match never runs from one attribute into the next, so a
    field is ordinary only when each card number its attributes name is an
    ordinary card's. A host that runs the exempt step on the joined values
    reads a field with the id member and the placeholder 'Card number' as
    ordinary; each attribute alone is ordinary but for the placeholder."""
    _attribute_example(
        "a field whose id is member and whose placeholder names a card number",
        True, {"id": "member", "placeholder": "Card number"},
    )
    _attribute_example(
        "a gift card's field whose placeholder names a card number",
        True, {"name": "giftCardNumber", "placeholder": "Card number"},
    )
    _attribute_example(
        "a gift card's number in every attribute",
        False, {
            "name": "gift_card_number", "id": "giftCardNumber", "aria-label": "Gift card number",
            "placeholder": "Gift card number",
        },
    )
    assert not _card_named({"id": "member"}) and not _card_named({"name": "giftCardNumber"})
    assert _card_named({"placeholder": "Card number"})

    def exempt_after_the_join(attributes: dict[str, str]) -> bool:
        exempt = _load("page").limits["card_field_exempt"]
        joined = _joined(_value_forms(attributes))
        return _names_a_card(_NameForms(*(re.sub(exempt, " ", form, flags=re.IGNORECASE) for form in joined)))

    assert not exempt_after_the_join({"id": "member", "placeholder": "Card number"})


def test_a_payment_word_in_any_attribute_keeps_the_field_s_card_number():
    """A label that names a payment card over an ordinary card's number names
    a payment card, so a payment word anywhere in the field skips the exempt
    step: in any attribute, in its split form (visaGiftCardNumber reads visa
    only once split), and only with no letter right before or after it. A host
    that skips the payment check reads 'Visa gift card number' as ordinary;
    one that checks only the values reads visaGiftCardNumber so; one that skips
    the exempt step only in the attribute that holds the payment word reads a
    gift card's id beside the label 'Credit or gift card' so; and one that
    matches the word inside a longer one reads 'Visalia Library card number' as
    card-named. A combined label with a conjunction keeps its card number by
    the payment word and by the conjunction alike, so only a host that skips
    both reads it as ordinary. A payment word alone names no card number."""
    limits = _load("page").limits
    payment = limits["card_field_payment"]
    for word in PAYMENT_WORDS:
        assert re.fullmatch(payment, word, re.IGNORECASE), word
        for around in (f"9{word}_", f"{word.upper()} card", f"{word.title()}/Gift"):
            assert re.search(payment, around, re.IGNORECASE), around
        for around in (f"x{word}", f"{word}x", f"X{word.upper()}", f"{word.upper()}S"):
            assert re.search(payment, around, re.IGNORECASE) is None, around

    def without_payment_check(attributes: dict[str, str]) -> bool:
        return _names_a_card(_joined([_exempted(pair) for pair in _value_forms(attributes)]))

    def payment_check_on_values_only(attributes: dict[str, str]) -> bool:
        forms = _value_forms(attributes)
        if any(re.search(payment, pair.value, re.IGNORECASE) for pair in forms):
            return _names_a_card(_joined(forms))
        return without_payment_check(attributes)

    def payment_check_per_attribute(attributes: dict[str, str]) -> bool:
        forms = _value_forms(attributes)
        return _names_a_card(_joined([pair if _holds_payment_word(pair) else _exempted(pair) for pair in forms]))

    def without_payment_check_or_conjunction(attributes: dict[str, str]) -> bool:
        forms = _value_forms(attributes)
        return _names_a_card(_joined([_exempted(pair, keeps=lambda before: False) for pair in forms]))

    for label in PAYMENT_GIFT_CARD_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: label}), (attribute, label)
            assert not without_payment_check({attribute: label}), (attribute, label)
    for label in COMBINED_PAYMENT_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: label}), (attribute, label)
            assert any(_holds_payment_word(pair) for pair in _value_forms({attribute: label})), (attribute, label)
            assert without_payment_check({attribute: label}), (attribute, label)
            assert not without_payment_check_or_conjunction({attribute: label}), (attribute, label)
    for value in ("visaGiftCardNumber", "AmExGiftCardNumber", "RuPayGiftCardNumber"):
        assert re.search(payment, value, re.IGNORECASE) is None, value
        assert not payment_check_on_values_only({"name": value}), value
    _attribute_example(
        "a gift card's id on a field labeled for a credit or gift card",
        True, {"id": "giftCardNumber", "aria-label": "Credit or gift card"},
    )
    assert not _card_named({"id": "giftCardNumber"}) and not _card_named({"aria-label": "Credit or gift card"})
    assert not payment_check_per_attribute({"id": "giftCardNumber", "aria-label": "Credit or gift card"})
    _attribute_example(
        "a payment-type select labeled for a credit or debit card",
        False, {"name": "payment_type", "aria-label": "Credit or debit card"},
    )
    assert _holds_payment_word(_value_forms({"aria-label": "Credit or debit card"})[2])

    words, compound = payment.split(r")(?![a-z])|", 1)
    inside_words = words.removeprefix("(?<![a-z])") + ")|" + compound
    assert inside_words != payment

    def payment_check_inside_words(attributes: dict[str, str]) -> bool:
        forms = _value_forms(attributes)
        if any(re.search(inside_words, form, re.IGNORECASE) for pair in forms for form in pair):
            return _names_a_card(_joined(forms))
        return without_payment_check(attributes)

    for value in PAYMENT_WORD_LOOKALIKES:
        assert payment_check_inside_words({"aria-label": value}), value


def test_the_card_rule_lists_each_payment_word_its_pattern_holds_and_no_other():
    """Both hosts' docs copy the card rule's sentence, so it lists the words
    card_field_payment holds, each card network by name. A sentence that says
    any card network's name tells a reader 'Elo gift card number' is
    card-named, while the rule reads it as ordinary. Each listed word matches
    exactly one of the pattern's words, and each of the pattern's words is
    listed exactly once."""
    page = _load("page")
    payment = page.limits["card_field_payment"]
    words, compound = payment.split(r")(?![a-z])|", 1)
    lead = "The payment pattern matches a word for a payment card with no letter right before or after it: "
    clause = page.description.split(lead, 1)[1].split(". ", 1)[0]
    listed = re.split(r", or one of the card networks |, | or | and ", clause)
    held = re.fullmatch(r"\(\?<!\[a-z\]\)\((.*)", words).group(1).split("|")
    for word in listed:
        assert re.fullmatch(payment, word, re.IGNORECASE), word
        assert len([one for one in held if re.fullmatch(one, word, re.IGNORECASE)]) == 1, word
    for one in held:
        assert len([word for word in listed if re.fullmatch(one, word, re.IGNORECASE)]) == 1, one
    assert not _card_named({"placeholder": "Elo gift card number"})
    # German runs its payment words into Karte, so they count right before it.
    lead = "It also matches "
    clause = page.description.split(lead, 1)[1].split(" right before Karte", 1)[0]
    listed = re.split(r", | and ", clause)
    held = re.fullmatch(r"\(\?<!\[a-z\]\)\((.*)\)\(\?=\[\\s\._-\]\*karte\)", compound).group(1).split("|")
    assert sorted(word.lower() for word in listed) == sorted(held)
    for word in listed:
        assert re.search(payment, f"{word}karte", re.IGNORECASE) and re.search(payment, f"{word}-Karte", re.IGNORECASE)
        assert not re.search(payment, f"{word}konto", re.IGNORECASE), word


def _kept_as_worded(before: str) -> bool:
    """The conjunction rule as page.json words it, read plainly: the text
    before an exempt match keeps it when its last join ends it, unless each of
    its names (the text before its first join and between one join and the
    next) ends in an exempt name, or holds neither card nor cc and ends in an
    identifier's number, followed only by spaces or separators."""
    joins = list(re.finditer(_JOIN, before, re.IGNORECASE))
    if not joins or joins[-1].end() != len(before):
        return False
    ends_in_an_exempt_name = re.compile(_EXEMPT_NAME + _SEP + "*$", re.IGNORECASE)
    ends_in_an_identifier_number = re.compile(_IDENTIFIER_NUMBER + _SEP + "*$", re.IGNORECASE)

    def exempt(start: int, end: int) -> bool:
        if ends_in_an_exempt_name.search(before, start, end):
            return True
        name = before[start:end].lower()
        holds_card_or_cc = "card" in name or re.search(r"(?<![a-z])cc(?![a-z])", name) is not None
        return not holds_card_or_cc and bool(ends_in_an_identifier_number.search(before, start, end))

    names = zip([0] + [join.end() for join in joins], [join.start() for join in joins])
    return not all(exempt(start, end) for start, end in names)


def _card_named_keeping(attributes: dict[str, str], keeps: Callable[[str], bool], exempt: str | None = None) -> bool:
    """The rule as page.json gives it, but with `keeps` in place of the
    conjunction pattern, and `exempt`, when given, in place of the exempt
    pattern."""
    forms = _value_forms(attributes)
    if any(_holds_payment_word(pair) for pair in forms):
        return _names_a_card(_joined(forms))
    return _names_a_card(_joined([_exempted(pair, keeps=keeps, exempt=exempt) for pair in forms]))


def _keeping_by(conjunction: str) -> Callable[[str], bool]:
    """A conjunction check by `conjunction`, read ignoring case, in place of
    page.json's."""
    return lambda before: re.search(conjunction, before, re.IGNORECASE) is not None


def test_a_conjunction_keeps_an_ordinary_card_s_number_joined_to_a_name_that_isn_t_an_exempt_name():
    """A label that joins a gift card's number to another name by or, and, &,
    +, / or a comma takes that other thing too, so unless it is an exempt name
    as well, the exempt match stays and the field is card-named: 'Card or gift
    card number' and 'Payment or rewards card number' name a payment card with
    no payment word. The conjunction pattern reads the text before each exempt
    match in its form, as the form was before any replacement, and holds the
    exempt pattern's own qualifiers. A host that skips it reads each conjoined
    label as ordinary; one that keeps a match after any conjunction reads 'Gift
    or loyalty card number' as card-named; one that looks only at the word
    right before the last conjunction reads 'Card, gift or loyalty card number'
    as ordinary and 'Gift card or library card number' as card-named; one that
    reads or and and at the end of a longer word reads 'Vendor gift card
    number' as card-named, and one that reads them at its start reads 'Oregon
    ID or library card number' so, taking the Or of Oregon for a conjunction;
    and one that reads the text before a match after the earlier matches are
    taken out reads 'Gift card number or loyalty card number' so."""
    limits = _load("page").limits
    conjunction = CARD_FIELD_CONJUNCTION
    assert CARD_FIELD_EXEMPT.startswith(_EXEMPT_QUALIFIERS)
    assert conjunction.count(_EXEMPT_QUALIFIERS) == 1 and limits["card_field_exempt"].startswith(_EXEMPT_QUALIFIERS)
    for label in CONJOINED_CARD_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            forms = _value_forms({attribute: label})
            assert _card_named({attribute: label}), (attribute, label)
            assert not any(_holds_payment_word(pair) for pair in forms), (attribute, label)
            assert not _card_named_keeping({attribute: label}, lambda before: False), (attribute, label)
    for word in ("or", "and", "&", "+", "/", ","):
        assert _kept_by_a_conjunction(f"Card {word} ") and _kept_by_a_conjunction(f"Card_{word}_"), word
        assert not _kept_by_a_conjunction(f"Gift {word} ") and not _kept_by_a_conjunction(f"Gift card {word} "), word
    for word in ("&", "+", "/", ","):
        assert _kept_by_a_conjunction(f"Card{word}") and not _kept_by_a_conjunction(f"Gift{word}"), word
    for word in ("or", "and"):
        assert not _kept_by_a_conjunction(f"Card{word} "), word
    assert not _kept_by_a_conjunction("cardOr") and _kept_by_a_conjunction("card Or ")
    assert not _kept_by_a_conjunction("") and not _kept_by_a_conjunction("Enter the ")

    after_any_conjunction = re.compile(_CONJUNCTION + _SEP + "*$", re.IGNORECASE).search
    assert _card_named_keeping({"aria-label": "Gift or loyalty card number"}, after_any_conjunction)
    last_word_only = re.compile(
        r"^(?![\s\S]*" + _EXEMPT_QUALIFIERS + _SEP + "*" + _CONJUNCTION + _SEP + r"*$)[\s\S]*" + _CONJUNCTION
        + _SEP + "*$", re.IGNORECASE,
    ).search
    assert not _card_named_keeping({"aria-label": "Card, gift or loyalty card number"}, last_word_only)
    assert _card_named_keeping({"aria-label": "Gift card or library card number"}, last_word_only)
    inside_words = conjunction.replace("(?<![a-z0-9])(or|and|oder|und|bzw)", "(or|and|oder|und|bzw)")
    assert inside_words != conjunction
    for label in CONJUNCTION_LOOKALIKES:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(inside_words))
    word_starts = conjunction.replace("(or|and|oder|und|bzw)(?![a-z0-9])", "(or|and|oder|und|bzw)")
    assert word_starts != conjunction
    assert not _card_named({"aria-label": "Oregon ID or library card number"})
    assert _card_named_keeping({"aria-label": "Oregon ID or library card number"}, _keeping_by(word_starts))

    def taken_out_in_turn(form: str) -> str:
        exempt = re.compile(limits["card_field_exempt"], re.IGNORECASE)
        start = 0
        while match := exempt.search(form, start):
            if _kept_by_a_conjunction(form[: match.start()]):
                start = match.end()
            else:
                form, start = form[: match.start()] + " " + form[match.end():], match.start() + 1
        return form

    label = "Gift card number or loyalty card number"
    assert not _card_named({"aria-label": label})
    assert _names_a_card(_NameForms(*(taken_out_in_turn(form) for form in _value_forms({"aria-label": label})[2])))

    exempt = re.compile(limits["card_field_exempt"], re.IGNORECASE)
    befores = {
        "Card, gift card or ", "Card or national ID or ", "xgift or ", "Gift card no. & ", "gift_or_", "Gift or\n",
        "Card or a ", "Card or a gift or ", "Gift or a ", "Enter a gift or ", "Gift, loyalty, or ", "Gift and/or ",
        "Card or eGift or ", "Card or e", "Driver's license or ", "Passport number or ", "Card or license or ",
        "Phone number or ", "Promo code or ", "Visa or ", "the ", "a ", "Card, or ", "Card or an", "Card or any ",
        "Account number or ", "A-number or ", "ICCID or ", "Account# or ", "Order no. or ", "Card account number or ",
        "Number or ", "Platinum or ", "Casino or ", "Barcode or ", "Last name or ", "SSN or ", "Cardholder ID or ",
        "Discard number or ", "x number, card or ", ", " * 50 + "x", "or " * 50 + "x", "x and/or " * 20,
        "CC no. or ", "cc_no_or_", "ccid or ", "Acct no. or ", "Visa number or ", "ICC ID or ",
    }
    for example in _load("page").examples.values():
        if example.kind != "classification":
            continue
        fields = [{"name": value} for value in example.body.get("values", [])] + [example.body.get("attributes", {})]
        for field in fields:
            for form in (form for pair in _value_forms(field) for form in pair):
                befores |= {form[: match.start()] for match in exempt.finditer(form)}
    assert len(befores) > 20
    for before in befores:
        assert _kept_by_a_conjunction(before) is _kept_as_worded(before), before


def test_an_e_gift_card_s_match_starts_at_its_e_so_the_conjunction_before_it_keeps_the_card_number():
    """An eGift or e-gift card is a gift card, so its number is ordinary on
    both hosts. The exempt match starts at its e, so in 'Card or eGift card
    number' the text before the match ends in the conjunction, which keeps the
    card number: the field takes a payment card's number too. A host whose
    gift qualifier takes no e starts the match at Gift, reads the text before
    it as 'Card or e' and the field as ordinary. The e counts only with no
    letter or digit right before it: a host that takes any e starts the match
    in 'Card or the gift card number' at the e of the, and reads the field as
    ordinary. An exempt name in the conjunction pattern starts a word too, so
    a qualifier inside a longer word names no exempt card: 'Cardmember or gift
    card number' keeps its card number, where a host whose names needn't start
    a word reads Cardmember as ending in the exempt name member, and the field
    as ordinary. The cost is a qualifier glued to the word before it ('MyGift
    or loyalty card number'), which reads as card-named."""
    limits = _load("page").limits
    exempt, conjunction = limits["card_field_exempt"], CARD_FIELD_CONJUNCTION
    for value in ("eGift card number", "e-gift card number", "E-Gift Card No.", "Enter your eGift card number"):
        assert not _card_named({"aria-label": value}), value
    for label in ("Card or eGift card number", "Card or e-gift card number", "Payment card or eGift card number"):
        assert _card_named({"aria-label": label}), label
        assert label[: re.search(exempt, label, re.IGNORECASE).start()].endswith(" or "), label
    split = _value_forms({"id": "paymentCardOrEgiftCardNumber"})[1].split
    assert split[: re.search(exempt, split, re.IGNORECASE).start()] == "payment Card Or "

    e_gift = r"((?<![a-z0-9])e" + _SEP + "*)?gift"
    no_e = exempt.replace(e_gift, "gift")
    any_e = exempt.replace(e_gift, "(e" + _SEP + "*)?gift")
    assert no_e != exempt and any_e != exempt
    for label in ("Card or eGift card number", "Card or e-gift card number", "paymentCardOrEgiftCardNumber"):
        assert not _card_named_keeping({"aria-label": label}, _kept_by_a_conjunction, exempt=no_e), label
    assert _card_named({"aria-label": "Card or the gift card number"})
    assert not _card_named_keeping({"aria-label": "Card or the gift card number"}, _kept_by_a_conjunction, exempt=any_e)

    mid_word = conjunction.replace(r"(?<![a-z0-9])(" + _EXEMPT_QUALIFIERS, "(" + _EXEMPT_QUALIFIERS)
    assert mid_word != conjunction
    for label in ("Cardmember or gift card number", "MyGift or loyalty card number"):
        assert _card_named({"aria-label": label}), label
        assert not _card_named_keeping({"aria-label": label}, _keeping_by(mid_word)), label
    for label in ("Card or eGift or loyalty card number", "Card, eGift or loyalty card number"):
        assert _card_named({"aria-label": label}), label
    assert not _card_named({"aria-label": "eGift or loyalty card number"})


def test_a_join_holds_a_run_of_conjunctions_and_may_end_in_an_article():
    """A join is one or more conjunctions, each followed only by spaces or
    separators, then at most one article (a, an, the, your or any). So 'Gift,
    loyalty, or rewards card number', with an Oxford comma, and 'Gift and/or
    loyalty card number' join only exempt names and are ordinary, where a host
    that takes one conjunction between names reads them as card-named. 'Card or a
    gift card number' keeps its card number, where a host that takes no
    article reads it as ordinary. Before an exempt name, an article is a word
    like any other, so 'Enter a gift or loyalty card number' stays ordinary.
    'Card or a gift or loyalty card number' keeps its card number, since its
    first name, Card, doesn't end in an exempt name."""
    runs = ("Gift, loyalty, or rewards card number", "Gift and/or loyalty card number")
    articles = ("Card or a gift card number", "Card or an eGift card number", "Card or your gift card number")
    for label in runs:
        assert not _card_named({"aria-label": label}), label
    for label in articles:
        assert _card_named({"aria-label": label}), label
    assert _card_named({"aria-label": "Card or a gift or loyalty card number"})
    assert not _card_named({"aria-label": "Enter a gift or loyalty card number"})
    for before in ("Visa or ", "Enter a ", "Card or another "):
        assert _kept_by_a_conjunction(before) is (before == "Visa or "), before

    conjunction = CARD_FIELD_CONJUNCTION
    one_conjunction = conjunction.replace("(" + _CONJUNCTION + _SEP + "*)+", _CONJUNCTION + _SEP + "*", 1)
    no_article = conjunction.replace("(" + _ARTICLE + _SEP + "+)?", "")
    assert len({conjunction, one_conjunction, no_article}) == 3
    for label in runs:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(one_conjunction)), label
    for label in articles:
        assert not _card_named_keeping({"aria-label": label}, _keeping_by(no_article)), label


def test_a_card_number_joined_to_an_id_document_a_contact_or_a_checkout_code_is_ordinary():
    """ID and residence forms pair two documents in one field ("Driver's
    license or ID card number", 'Passport or ID card number', 'SSN or green
    card number'), a loyalty lookup takes a phone number, an email or a card's
    number ('Phone number or loyalty card number'), a library's sign-in takes a
    barcode or a name ('Barcode or library card number', 'Last name or library
    card number'), and a checkout takes a code or a gift card's number ('Promo
    code or gift card number'). None names a payment card, so each is ordinary
    on both hosts: the conjunction pattern reads the name of an ID document, a
    contact, a checkout code or a barcode as an exempt name too
    (_OTHER_NAMES), and an exempt name may be followed by card, code or
    address, then by a number. With identifiers' numbers taken out of the
    pattern (they cover a number after any word), a host without those names
    reads each as card-named, and one whose names take a number only after
    card reads 'Driver license number or ID card number' and 'Student ID
    number or library card number' so. A host without SSN, name or barcode
    reads a label with it as card-named. The exempt pattern holds none of them,
    since passport there would take the number of Cash Passport, a prepaid card. The
    cost is that 'Cash Passport or gift card number' reads as ordinary, a label
    no real form writes. A payment word ('Passport, visa or ID card number') or
    a card ahead of the names ('Card or license or ID card number') still keeps
    the card number."""
    numbers_alone = (
        "Driver license number or ID card number", "Student ID number or library card number",
        "Driver license # or ID card number",
    )
    for label in OTHER_NAME_LISTS + list(numbers_alone):
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: label}), (attribute, label)
    kept = ("Passport, visa or ID card number", "Card or license or ID card number", "Card or phone or loyalty card number")
    for label in kept:
        assert _card_named({"aria-label": label}), label
    limits = _load("page").limits
    exempt, conjunction = limits["card_field_exempt"], CARD_FIELD_CONJUNCTION
    assert re.search(exempt, "Cash Passport card number", re.IGNORECASE) is None
    assert _card_named({"aria-label": "Cash Passport card number"})
    assert not _card_named({"aria-label": "Cash Passport or gift card number"})

    no_identifiers = conjunction.replace("|" + _NO_CONJUNCTION_CARD_OR_CC + _IDENTIFIER_NUMBER, "")
    no_other_names = no_identifiers.replace("|" + _OTHER_NAMES, "")
    number_after_card_only = no_identifiers.replace(
        "(" + _SEP + "*(card|code|address))?(" + _SEP + "*" + _NUMBER + ")?",
        "(" + _SEP + "*(card|code|address)(" + _SEP + "*" + _NUMBER + ")?)?",
    )
    assert len({conjunction, no_identifiers, no_other_names, number_after_card_only}) == 4
    for label in OTHER_NAME_LISTS:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(no_other_names)), label
    for label in numbers_alone:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(number_after_card_only)), label
    others = _alternatives(_OTHER_NAMES)
    for name in ("ssn", "name", "bar" + _SEP + "*code"):
        assert name in others, name
        without = conjunction.replace(_OTHER_NAMES, "(" + "|".join(one for one in others if one != name) + ")")
        assert without != conjunction
        assert any(
            _card_named_keeping({"aria-label": label}, _keeping_by(without)) for label in BARCODE_NAME_AND_SSN_LISTS
        ), name


def test_a_card_number_joined_to_an_identifier_s_number_is_ordinary_unless_the_name_holds_card_or_cc():
    """A loyalty, insurance, green card or SIM form pairs an ordinary card's
    number with an identifier's ('Account number or rewards card number',
    'Policy number or insurance card number', 'A-number or green card
    number', 'ICCID or SIM card number'). None names a payment card, so each
    is ordinary on both hosts: before a join, a name that holds neither card
    nor cc and ends in an identifier's number (number, num or no after a word,
    # or ID right after one) counts as an exempt name. A host without that
    reads each as card-named. A name that holds card or cc keeps the card
    number, so 'Card account number or gift card number' is card-named, where a
    host that lets the name hold card reads it as ordinary; 'Card number or
    gift card number' is card-named by its own card number too, and so is 'CC
    no. or gift card number'. 'CC account number or gift card number' keeps
    its card number by the payment word and by the conjunction alike, where a
    host that lets the name hold cc and skips the payment check reads it as
    ordinary; 'Visa number or gift card number' keeps it by the payment word
    alone. Num and no need a space or separator before
    them and a word before that, so 'Platinum', 'Casino' and a lone 'Number'
    name no identifier, where a host that takes them glued or alone reads those
    labels as ordinary. # and ID may be glued to the word, so 'ICCID' and
    'Account#' do, where a host that needs a space reads them as card-named."""
    for label in IDENTIFIER_LISTS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: label}), (attribute, label)
    for label in IDENTIFIER_LOOKALIKES + IDENTIFIER_PAYMENT_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: label}), (attribute, label)

    def without_payment_check(label: str, conjunction: str) -> bool:
        forms = _value_forms({"aria-label": label})
        return _names_a_card(_joined([_exempted(pair, keeps=_keeping_by(conjunction)) for pair in forms]))

    conjunction = CARD_FIELD_CONJUNCTION
    identifier = _NO_CONJUNCTION_CARD_OR_CC + _IDENTIFIER_NUMBER
    assert conjunction.count(identifier) == 1
    for label in IDENTIFIER_PAYMENT_LABELS:
        assert without_payment_check(label, conjunction) is (label != "Visa number or gift card number"), label

    no_identifiers = conjunction.replace("|" + identifier, "")
    may_hold_card = conjunction.replace(identifier, _NO_CONJUNCTION + _IDENTIFIER_NUMBER)
    may_hold_cc = conjunction.replace(identifier, r"((?!" + _CONJUNCTION + r"|card)[\s\S])*" + _IDENTIFIER_NUMBER)
    glued = conjunction.replace(identifier, identifier.replace(_SEP + "+(numbers?", _SEP + "*(numbers?"))
    alone = conjunction.replace(
        identifier, identifier.replace("[a-z0-9](" + _SEP + "+(numbers?", "(" + _SEP + "*(numbers?"),
    )
    spaced = conjunction.replace(identifier, identifier.replace(_SEP + "*(#|id)", _SEP + "+(#|id)"))
    assert len({conjunction, no_identifiers, may_hold_card, may_hold_cc, glued, alone, spaced}) == 7
    for label in IDENTIFIER_LISTS:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(no_identifiers)), label
    for label in ("Card account number or gift card number", "Bank card account number or gift card number"):
        assert not _card_named_keeping({"aria-label": label}, _keeping_by(may_hold_card)), label
    assert not without_payment_check("CC account number or gift card number", may_hold_cc)
    for label in ("Platinum or gift card number", "Casino or gift card number"):
        assert not _card_named_keeping({"aria-label": label}, _keeping_by(glued)), label
    assert not _card_named_keeping({"aria-label": "Number or gift card number"}, _keeping_by(alone))
    for label in ("ICCID or SIM card number", "Account# or rewards card number"):
        assert _card_named_keeping({"aria-label": label}, _keeping_by(spaced)), label


def test_a_checkout_s_payment_section_leaves_a_gift_card_s_field_ordinary():
    """Payment, bank and charge also name a checkout's section, so they aren't
    payment words, and a gift card's field in that section is ordinary, as it
    was before the payment check: payment[gift_card_number] or
    paymentGiftCardNumber with the placeholder 'Gift card number'. A host that
    keeps payment among the payment words reads each as card-named."""
    payment = _load("page").limits["card_field_payment"]
    for word in ("payment", "bank", "charge", "PAYMENT", "Bank", "Payment card"):
        assert re.search(payment, word, re.IGNORECASE) is None, word
    _attribute_example(
        "a gift card's field in a checkout's payment section",
        False, {"name": "payment[gift_card_number]", "placeholder": "Gift card number"},
    )
    _attribute_example(
        "a gift card's id in a checkout's payment section",
        False, {"id": "paymentGiftCardNumber", "placeholder": "Gift card number"},
    )
    with_payment = payment.replace("(credit|", "(credit|payment|")
    assert with_payment != payment
    for value in PAYMENT_SECTION_GIFT_CARDS:
        forms = _value_forms({"name": value, "placeholder": "Gift card number"})
        assert any(re.search(with_payment, form, re.IGNORECASE) for pair in forms for form in pair), value
        assert _names_a_card(_joined(forms)), value


def _alternatives(group: str) -> list[str]:
    """The top-level alternatives of a parenthesized pattern group."""
    found, depth, part = [], 0, ""
    for char in group[1:-1]:
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == "|" and depth == 0:
            found, part = [*found, part], ""
        else:
            part += char
    return [*found, part]


def test_an_identity_card_s_number_is_ordinary_and_no_qualifier_takes_a_payment_card_s_name():
    """An identification, green, permanent resident, residence, Social
    Security, Aadhaar, citizen or voter card's number is an identity card's, so
    it is ordinary on both hosts, and each qualifier of the exempt pattern has
    an ordinary example that needs it. No qualifier occurs in a payment card's name in
    either form, checked for every card-named value in page.json: Green Dot's
    card stays card-named, with Dot between green and card, and a label naming
    Amex's Green Card keeps its card number by amex. A travel form's
    'Passport, visa or ID card number' stays card-named by visa."""
    qualifiers = _alternatives(_EXEMPT_QUALIFIERS)
    assert "green" in qualifiers and "residen(t|ce|cy)" in qualifiers and "voter" in qualifiers
    assert "identification" in qualifiers
    for qualifier in qualifiers:
        without = CARD_FIELD_EXEMPT.replace(
            _EXEMPT_QUALIFIERS, "(" + "|".join(one for one in qualifiers if one != qualifier) + ")",
        )
        needs_it = [
            value for value in ORDINARY_CARD_NUMBERS
            if _names_a_card(_NameForms(*(
                re.sub(without, " ", form, flags=re.IGNORECASE) for form in _value_forms({"name": value})[0]
            )))
        ]
        assert needs_it, qualifier
    exempt = _load("page").limits["card_field_exempt"]
    for value in ("Green Dot card number", "greenDotCardNumber"):
        assert _card_named({"placeholder": value}) and re.search(exempt, value, re.IGNORECASE) is None, value
    for value in ("Amex Green Card number", "Passport, visa or ID card number"):
        assert re.search(exempt, value, re.IGNORECASE) and _holds_payment_word(_value_forms({"name": value})[0])
        assert _card_named({"placeholder": value}), value


def test_a_conjunction_keeps_the_card_number_unless_each_name_it_joins_ends_in_an_exempt_name():
    """A list that names a payment card first and an exempt card's number
    last takes the person's payment card, whatever names stand between:
    'Card or gift certificate or gift card number'. So the conjunction pattern
    reads the names the text's joins separate, and drops the match only when
    each of them ends in an exempt name; a name holds no conjunction. A host
    whose first name may hold one reads 'Card or gift' as that name and
    'certificate or' as the next, and the field as ordinary. Words may come
    before the exempt name in any name of the list, so 'Passport, residence
    permit or ID card number' and 'Gift card, mobile phone or loyalty card
    number' stay ordinary: a host that takes words only before the first
    name's exempt name reads them as card-named, and one that takes none reads
    'Enter a gift or loyalty card number' and 'Gift card, mobile phone or
    loyalty card number' so."""
    for label in CARD_FIRST_LISTS + ["Card or a gift or loyalty card number"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: label}), (attribute, label)
            assert not any(_holds_payment_word(pair) for pair in _value_forms({attribute: label})), (attribute, label)
    worded = WORDED_NAME_LISTS + ["Enter a gift or loyalty card number", "Student ID or library card number"]
    for label in worded:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: label}), (attribute, label)

    conjunction = CARD_FIELD_CONJUNCTION
    one_way = "(" + _NAME_ENDING_IN_AN_EXEMPT_NAME + ")+"
    holding_a_conjunction = conjunction.replace("(?=(" + _NO_CONJUNCTION, r"(?=([\s\S]*", 1)
    names_alone = _NAME_ENDING_IN_AN_EXEMPT_NAME.replace("(?=(" + _NO_CONJUNCTION, "(?=(", 1)
    words_first_only = conjunction.replace(one_way, _NAME_ENDING_IN_AN_EXEMPT_NAME + "(" + names_alone + ")*")
    no_words = conjunction.replace(one_way, "(" + names_alone + ")+")
    assert one_way in conjunction
    assert len({conjunction, holding_a_conjunction, words_first_only, no_words}) == 4
    for label in ("Card or gift certificate or gift card number", "Card or a gift or loyalty card number"):
        assert not _card_named_keeping({"aria-label": label}, _keeping_by(holding_a_conjunction)), label
    for label in WORDED_NAME_LISTS[:3]:
        assert _card_named_keeping({"aria-label": label}, _keeping_by(words_first_only)), label
    for label in ("Enter a gift or loyalty card number", "Gift card, mobile phone or loyalty card number"):
        assert _card_named_keeping({"aria-label": label}, _keeping_by(no_words)), label


#: Texts before an exempt match that a host reads at once, each with whether
#: it keeps the match: a long list of names, a long run of separators,
#: brackets among them, and a long run of joins with no join at its end.
LONG_BEFORES = [
    ("national ID or " * 18 + "x or ", True), ("e-gift or " * 2000 + "x or ", True), ("-" * 5000 + "or", True),
    ("account number or " * 1500 + "x or ", True), ("gift[card] or " * 1500 + "x or ", True),
    (", " * 4000 + "x", False), ("or " * 4000 + "x", False), ("and/or " * 2000 + "x", False),
    (" ,- " * 3000 + "x", False), ("[]" * 4000 + "x", False), ("] or [" * 3000 + "x", False),
]


def test_the_conjunction_pattern_answers_a_long_list_or_a_long_run_of_joins_at_once():
    """The page writes its own labels, so the conjunction pattern reads each
    text before an exempt match in time in step with its length, on both
    hosts. A name never starts with a space or separator, and a lookahead
    never gives back what it matched, so each name is read one way: with a
    name that may start with a space, 'national ID or ' 18 times and then 'x
    or ' took 7 s in Python's re, four times as long per two more names. The
    join at the end starts at the text's start or right after a character no
    join holds, so a run of joins is read from one start: where any character
    may come before it, ', ' 4000 times and then x took 4 s in Python's re and
    0.2 s in node, four times as long at twice the length. page.json's one
    pass reads each such text, before an exempt match, as fast and alike."""
    exempt = re.compile(_load("page").limits["card_field_exempt"], re.IGNORECASE)
    for text, kept in LONG_BEFORES:
        started = time.perf_counter()
        assert _kept_by_a_conjunction(text) is kept, text[:20]
        assert time.perf_counter() - started < 1, text[:20]
        form = text + "gift card number"
        started = time.perf_counter()
        keeps = _keeps_in_one_pass(form, _load("page").limits)
        matches = list(exempt.finditer(form))
        stays = [keeps(match) for match in matches]
        assert time.perf_counter() - started < 1, text[:20]
        assert matches[-1].start() == len(text) and stays[-1] is kept, text[:20]


#: Names and joins a list of names a page writes is built from, for the
#: lists the one pass reads as the conjunction pattern does.
_LIST_NAMES = [
    "gift card number", "Gift card", "loyalty", "library card #", "ID card no", "eGift card code", "passport",
    "phone number", "account number", "Account#", "card", "credit", "x", "promo code", "the gift card number",
    "bus card number", "Card account number", "", "card number", "gift card security code", "a", "or",
]
_LIST_JOINS = [
    " or ", " and ", ", ", " & ", "/", ", or ", " and/or ", "_or_", " or the ", " or a ", " , ", "or", "and", " ", "",
]


def test_page_json_gives_the_conjunction_pattern_as_three_parts_a_host_reads_in_one_pass():
    """Read on the text before each exempt match, the conjunction pattern
    reads a form's names again for every match, so its cost grows with the
    square of a value's length: 'gift card number ' over 20,000 characters
    took about 2.2 s in node and up to 75 s in Python's re. page.json gives it
    as its three parts, which a host reads in one pass over the form: the
    leading exempt names once from the form's start, and the join from the end
    of the exempt match before it, which reads as the join from the form's
    start does, since no join holds an exempt match's last character. Each
    exempt match gets the pattern's answer, on every value the fixtures and
    these tests name and on lists built from their names and joins, but one:
    a match right after an or or an and with nothing between them, which the
    one pass keeps, since in the form a letter right after an or makes it no
    conjunction. That keeps a card number the pattern would drop, never the
    other way. Without the leading names, a list of exempt names keeps its
    card number, and without the article, one that ends in an article does."""
    limits = _load("page").limits
    assert limits["card_field_exempt_name"] == _SEP + "*" + _NAME_ENDING_IN_AN_EXEMPT_NAME
    assert limits["card_field_article"] == "^(" + _ARTICLE + _SEP + "+)?$"
    assert CARD_FIELD_CONJUNCTION == (
        "^(?!" + _SEP + "*(" + _NAME_ENDING_IN_AN_EXEMPT_NAME + ")+(" + _ARTICLE + _SEP + "+)?$)"
        + limits["card_field_join"].removeprefix("^")
    )
    values = {
        value for example in _load("page").examples.values() if example.kind == "classification"
        for given in [*example.body.get("values", []), *example.body.get("attributes", {}).values()]
        for value in ([given] if isinstance(given, str) else given)
    }
    values |= set(
        CONJOINED_CARD_LABELS + CARD_FIRST_LISTS + WORDED_NAME_LISTS + EXEMPT_CARD_LISTS + OTHER_NAME_LISTS
        + IDENTIFIER_LISTS + CONJUNCTION_LOOKALIKES + PAYMENT_SECTION_GIFT_CARDS,
    )
    lists = random.Random(4216)
    values |= {
        "".join(lists.choice(_LIST_NAMES) + lists.choice(_LIST_JOINS) for _ in range(lists.randint(1, 5)))
        for _ in range(3000)
    }
    exempt = re.compile(limits["card_field_exempt"], re.IGNORECASE)
    join = re.compile(limits["card_field_join"], re.IGNORECASE)
    glued = re.compile(r"(?<![a-z0-9])(or|and|oder|und|bzw)$", re.IGNORECASE)
    read = 0
    for form in {form for value in values for form in _ValueForms(value, _word_split(value, CARD_FIELD_WORD_BREAKS))}:
        keeps, after = _keeps_in_one_pass(form, limits), 0
        for match in exempt.finditer(form):
            before = form[: match.start()]
            assert (join.match(form[after:match.start()]) is None) is (join.match(before) is None), form
            one_pass, pattern = keeps(match), _kept_by_a_conjunction(before)
            assert one_pass is pattern or (one_pass and glued.search(before)), form
            after, read = match.end(), read + 1
    assert read > 3000

    label = {"aria-label": "Gift orgift card number"}
    assert _card_named(label) and not _card_named_keeping(label, _kept_by_a_conjunction)
    assert _card_named({"aria-label": "Gift or gift card number"}) is False

    def card_named_reading(label: str, **parts: str) -> bool:
        forms = _value_forms({"aria-label": label})
        return _names_a_card(_joined([_exempted(pair, parts=parts) for pair in forms]))

    for label in ("Gift or loyalty card number", "Gift card or library card number", "Gift or a loyalty card number"):
        assert not card_named_reading(label), label
        assert card_named_reading(label, card_field_exempt_name="(?!)"), label
    assert card_named_reading("Gift or a loyalty card number", card_field_article="^$")
    assert not card_named_reading("Gift or loyalty card number", card_field_article="^$")


#: A label a page may write, repeated to 20,000 characters, and whether the
#: card rule names its field for a card: gift cards' and bus cards' numbers,
#: a list of exempt names, a list a payment card starts, and a list whose or
#: runs into each match.
LONG_CARD_VALUES = {
    "gift card number ": False, "bus card number ": False, "gift card number or ": False,
    "card or gift card number ": True, "x orgift card number ": True,
    # Each unit of another language's runs to a length that divides 20,000,
    # so no value ends in a cut unit, which could name a card.
    "número de tarjeta regalo o      ": False, "número de tarjeta regalo o tarjeta      ": True,
    "Kundenkartennummer  ": False, "Nummer Ihrer Kundenkarte ": False, "nummer der karte    ": True,
    "código de seguridad enviado     ": False, "n. n. de  ": False,
}
#: Units a field named pan repeats in its label, each to 20,000 characters,
#: and whether the field is card-named: India's PAN's words, alone or among
#: digits too few for a card's number, leave it ordinary, and PAN with no
#: other word of India's PAN, a card before PAN or a card number's digits
#: keep it a card's.
LONG_PAN_VALUES = {
    "PAN number": True, "पैन कार्ड ": False, "income    tax   ": False, "PAN card 1234       ": False,
    "card PAN  ": True, "PAN  1234 1234 1234 1234 ": True,
}
#: How long Python's re may take to read one such value, in seconds. Read in
#: one pass, each takes about 30 ms; read on the text before each match, the
#: conjunction pattern took seconds on each.
LONG_CARD_VALUE_SECONDS = 1
#: How long node may take to read one such value, in milliseconds. Read in
#: one pass, each takes about 3 ms; read on the text before each match, the
#: conjunction pattern took about 700 ms on 'gift card number ' on one machine
#: and 2.2 s on another.
LONG_CARD_VALUE_NODE_MS = 200


def _long_value(unit: str) -> str:
    return (unit * (20_000 // len(unit) + 1))[:20_000]


def test_the_card_rule_reads_a_long_value_in_time_in_step_with_its_length():
    """The page writes its own labels, and a host reads every field's name
    on each page read, so the whole card rule reads a 20,000-character label
    in milliseconds: read on the text before each match, the conjunction
    pattern took up to 75 s in Python's re on 'gift card number ' and 'bus
    card number ' repeated."""
    for unit, card_named in LONG_CARD_VALUES.items():
        started = time.perf_counter()
        assert _card_named({"labels": _long_value(unit)}) is card_named, unit
        assert time.perf_counter() - started < LONG_CARD_VALUE_SECONDS, unit
    for unit, card_named in LONG_PAN_VALUES.items():
        started = time.perf_counter()
        assert _card_named({"name": "pan", "labels": _long_value(unit)}) is card_named, unit
        assert time.perf_counter() - started < LONG_CARD_VALUE_SECONDS, unit


#: The card rule as a host's page script runs it, in JavaScript: each limit of
#: page.json compiled once, and the exempt step read in one pass over each
#: form, card_field_exempt_name sticky from the form's start and
#: card_field_join and card_field_article on slices of it. It reads page.json's
#: path from its first argument and a JSON list of fields (attribute values,
#: and a tag and a type when given, and form_fields, the other fields of its
#: form, each its attributes and its tag) from its standard input, and writes each
#: field's answer and the milliseconds it took.
_NODE_CARD_RULE = r"""
const fs = require('node:fs');
const { limits } = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
const NAME = new RegExp(limits.card_field_name, 'i');
const EXEMPT = new RegExp(limits.card_field_exempt, 'gi');
const JOIN = new RegExp(limits.card_field_join, 'i');
const EXEMPT_NAME = new RegExp(limits.card_field_exempt_name, 'iy');
const ARTICLE = new RegExp(limits.card_field_article, 'i');
const APART = new RegExp(limits.card_field_apart, 'gi');
const PAYMENT = new RegExp(limits.card_field_payment, 'i');
const BREAKS = limits.card_field_word_breaks.map((source) => new RegExp(source, 'g'));
const SKIPPED = new Set(limits.card_field_skipped_types);
const EXACT = new Set(limits.card_field_exact_names);
const EXACT_EXEMPT = new RegExp(limits.card_field_exact_exempt, 'i');
const EXEMPT_ANY = new RegExp(limits.card_field_exempt, 'i');
const exempted = (form) => {
  const ends = [];
  for (EXEMPT_NAME.lastIndex = 0; EXEMPT_NAME.exec(form);) ends.push(EXEMPT_NAME.lastIndex);
  let after = 0;
  let names = 0;
  return form.replace(EXEMPT, (match, ...rest) => {
    const offset = rest.at(-2);
    while (names < ends.length && ends[names] <= offset) names += 1;
    const leading = names > 0 && ARTICLE.test(form.slice(ends[names - 1], offset));
    const joined = JOIN.test(form.slice(after, offset));
    after = offset + match.length;
    return joined && !leading ? match : ' ';
  });
};
// A value as a host reads it from the page: several labels' or elements'
// texts, a list here, joined with `join`.
const textOf = (value, join) => (Array.isArray(value) ? value.join(join) : value ?? '');
// The input types the browser holds to maxlength, as el.type gives them.
const LENGTH_TYPES = new Set(['text', 'search', 'url', 'tel', 'email', 'password']);
const INPUT_TYPES = new Set(['hidden', 'text', 'search', 'tel', 'url', 'email', 'password', 'date', 'month', 'week',
  'time', 'datetime-local', 'number', 'range', 'color', 'checkbox', 'radio', 'file', 'submit', 'image', 'reset',
  'button']);
// el.maxLength: -1 with no maxlength or one the browser can't read.
const maxLength = (written) => {
  const read = /^[\t\n\f\r ]*([+-]?)([0-9]+)/.exec(written ?? '');
  if (!read) return -1;
  const length = Number(read[2]);
  return (read[1] === '-' && length) || length > 2147483647 ? -1 : length;
};
// The fewest digits a payment card's number holds.
const CARD_NUMBER_MIN_DIGITS = 12;
// How many characters the browser lets a person type into field: its
// maxLength where it is an input held to one from 1, and no limit otherwise.
const room = (field) => {
  const kind = (field.type ?? '').toLowerCase();
  const length = maxLength(field.maxlength);
  return (field.tag ?? 'input') === 'input' && LENGTH_TYPES.has(INPUT_TYPES.has(kind) ? kind : 'text') && length >= 1
    ? length : Infinity;
};
// Whether field's name or id is one of card_field_exact_names.
const namedExactly = (field) => ['name', 'id'].some((attribute) => EXACT.has((field[attribute] ?? '').toLowerCase()));
// Whether the browser holds field and the other fields of its form named
// pan (form_fields, each its attributes and tag) that the card rule reads to
// too few characters together for a card's number.
const holdsNoCardNumber = (field) => {
  const pan = (field.form_fields ?? []).filter((other) => namedExactly(other)
    && (other.tag === 'select' || (other.tag === 'input' && !SKIPPED.has((other.type ?? '').toLowerCase()))));
  return [field, ...pan].reduce((sum, at) => sum + room(at), 0) < CARD_NUMBER_MIN_DIGITS;
};
// A text and its word-split form.
const withSplit = (value) => [value, BREAKS.reduce((text, wordBreak) => text.replace(wordBreak, '$1 '), value)];
/* Each of field's card_field_attributes, a list's texts joined with `join`,
   with its word-split form. */
const valueForms = (field, join) => limits.card_field_attributes
  .map((attribute) => withSplit(textOf(field[attribute], join)));
/* A value's texts in runs read as one: each text that a match of
   card_field_apart in the texts joined with a space runs into from the text
   before it starts a new run. The matches come in order and never overlap,
   so `next` only moves on. */
const runsOf = (texts) => {
  const starts = [];
  let at = 0;
  for (const text of texts) {
    starts.push(at);
    at += text.length + 1;
  }
  const into = new Set();
  let next = 1;
  for (const match of texts.join(' ').matchAll(APART)) {
    const end = match.index + match[0].length;
    while (next < starts.length && starts[next] <= match.index) next += 1;
    for (; next < starts.length && starts[next] < end; next += 1) into.add(next);
  }
  const runs = [];
  texts.forEach((text, index) => {
    if (index === 0 || into.has(index)) runs.push([]);
    runs.at(-1).push(text);
  });
  return runs;
};
/* A value and its split form with the exempt matches taken out: each run of
   its texts joined with a space and read on its own, then the runs joined
   with a space. */
const exemptedValue = (value) => {
  const texts = Array.isArray(value) ? value : [value ?? ''];
  const runs = runsOf(texts).map((run) => withSplit(run.join(' ')).map(exempted));
  return [0, 1].map((i) => runs.map((pair) => pair[i]).join(' '));
};
const cardNamed = (field) => {
  if (field.tag === 'textarea' || SKIPPED.has((field.type || '').toLowerCase())) return false;
  const forms = valueForms(field, ' ');
  const paid = forms.some((pair) => pair.some((form) => PAYMENT.test(form)));
  const kept = paid ? forms : limits.card_field_attributes.map((attribute) => exemptedValue(field[attribute]));
  if ([0, 1].some((i) => NAME.test(kept.map((pair) => pair[i]).join(' ')))) return true;
  const exact = namedExactly(field) && !holdsNoCardNumber(field);
  if (!exact || paid) return exact;
  // Both exempt checks read several labels' or elements' texts apart.
  const apart = valueForms(field, ' | ');
  const others = limits.card_field_attributes.filter((attribute) => attribute !== 'name' && attribute !== 'id')
    .map((attribute) => textOf(field[attribute], ' | ')).join(' | ');
  return !(apart.some((pair) => pair.some((form) => EXEMPT_ANY.test(form))) || EXACT_EXEMPT.test(others));
};
const fields = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(fields.map((field) => {
  const started = performance.now();
  const named = cardNamed(field);
  return [named, performance.now() - started];
})));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node isn't on PATH")
def test_node_reads_the_card_rule_in_one_pass_as_python_does_and_in_time():
    """Both hosts run the card rule in JavaScript. Read in one pass, as
    page.json gives it, node names the fields Python's re names, every
    example in page.json among them, and reads each 20,000-character label in
    milliseconds, where the conjunction pattern read on the text before each
    match took about 2.2 s. A field's form_fields go to node as the other
    fields of its form, each its attributes and its tag."""
    fields: list[dict[str, Any]] = [{"labels": _long_value(unit)} for unit in LONG_CARD_VALUES]
    fields += [{"name": "pan", "labels": _long_value(unit)} for unit in LONG_PAN_VALUES]
    expected = list(LONG_CARD_VALUES.values()) + list(LONG_PAN_VALUES.values())
    timed = len(fields)
    for example in _load("page").examples.values():
        if example.kind != "classification" or "card_named" not in example.body:
            continue
        given = [{"aria-label": value} for value in example.body.get("values", [])]
        if "attributes" in example.body:
            form_fields = [{**field.attributes, "tag": field.tag} for field in _form_fields(example.body)]
            given.append(
                {**example.body["attributes"], "tag": example.body.get("tag", "input"), "form_fields": form_fields},
            )
        fields += given
        expected += [example.body["card_named"]] * len(given)
    fields.append({"aria-label": "Gift orgift card number"})
    expected.append(True)
    ordinary = EXEMPT_WORD_BESIDE_A_CARD_TEXT + EXEMPT_CARD_ACROSS_TEXTS
    fields += PAN_BEFORE_A_CARD_TEXT + ordinary
    expected += [True] * len(PAN_BEFORE_A_CARD_TEXT) + [False] * len(ordinary)

    def python_reads(field: dict[str, Any]) -> bool:
        attributes = {name: value for name, value in field.items() if name not in ("tag", "form_fields")}
        form_fields = [
            _FormField({name: value for name, value in other.items() if name != "tag"}, other["tag"])
            for other in field.get("form_fields", [])
        ]
        return _card_named(attributes, tag=field.get("tag", "input"), form_fields=form_fields)

    assert expected == [python_reads(field) for field in fields]
    ran = subprocess.run(
        ["node", "-e", _NODE_CARD_RULE, str(FIXTURES / "page.json")], input=json.dumps(fields), capture_output=True,
        text=True, timeout=120, check=True,
    )
    answers = json.loads(ran.stdout)
    assert [named for named, _ in answers] == expected
    assert all(ms < LONG_CARD_VALUE_NODE_MS for _, ms in answers[:timed])
    conjunction = CARD_FIELD_CONJUNCTION
    from_any_start = conjunction.replace(r"([\s\S]*" + _OUTSIDE_A_JOIN + r")?" + _SEP + "*", r"[\s\S]*")
    assert from_any_start != conjunction
    for before in ("Card or ", "Gift or ", "Card, or a ", "x", ", " * 20 + "x", "Card or" + " " * 20):
        assert _kept_by_a_conjunction(before) is (re.search(from_any_start, before, re.IGNORECASE) is not None), before


def test_the_card_rule_names_a_card_s_number_and_code_in_spanish_portuguese_german_french_and_italian():
    """'Número de tarjeta', 'Kartennummer' and a field named pan went unmasked
    and unheld on both hosts, since the rule read English alone. Each
    language's card number and security code now names a card, while its
    gift, loyalty, member, transit, student, library, health and identity
    cards' numbers, a cardholder's name and a one-time code that says it was
    sent stay ordinary, and so do a car's registration, a professional's, a
    voter's, a transit and a health card that the forms of Mexico, Colombia,
    Argentina, Chile, France, Italy and Brazil ask for. Each language's words
    start and end at an accented letter as at any other, so 'Carte
    numérique' holds no number word; no needs its period, since Portuguese
    no is in the; a kind of card followed by or and a bank's or another card
    keeps the number; Brazil's SUS counts only after cartão or do, since sus
    is Spanish for their; and a Prüfziffer alone is any check digit's."""
    assert MULTILINGUAL_CARD_RULE in CARD_RULE
    for value in MULTILINGUAL_CARD_NAMES:
        assert _card_named({"labels": value}), value
    for value in MULTILINGUAL_ORDINARY_NAMES:
        assert not _card_named({"labels": value}), value
    for value in MULTILINGUAL_LOOKALIKE_NAMES:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: value}), (attribute, value)
    # Read with an ASCII word boundary, an accented letter would end a word:
    # 'Carte numérique', a digital card, would read as carte, then num.
    ascii_boundary = CARD_FIELD_NAME.replace(_WORD_CHAR, "[a-z0-9]")
    assert re.search(ascii_boundary, "Carte numérique", re.IGNORECASE)
    assert not _card_named({"labels": "Carte numérique"})
    # No without its period, and a Prüfziffer or a Prüfcode alone, would
    # name these.
    assert re.search(CARD_FIELD_NAME.replace(r"|no\.|", r"|no\.?|"), "Nome no cartão", re.IGNORECASE)
    for alone in ("ISBN-10-Prüfziffer", "Bitte geben Sie den Prüfcode ein"):
        assert re.search(CARD_FIELD_NAME + r"|pr(ü|ue|u)f(ziffer|code)", alone, re.IGNORECASE), alone
    # Without the or that follows, the gift card's match would take a bank
    # card's number too.
    exempt = _load("page").limits["card_field_exempt"]
    assert re.search(exempt.replace(_NOT_OR_AFTER, ""), "Número de tarjeta regalo o bancaria", re.IGNORECASE)
    assert _card_named({"labels": "Número de tarjeta regalo o bancaria"})
    # Read as any other kind, SUS would take a payment card's number after
    # Spanish's de sus.
    anywhere = exempt.replace("(?<=(do|[aã]o)" + _SEP + ")sus", "sus")
    assert anywhere != exempt
    assert re.search(anywhere, "Número de tarjeta de sus clientes", re.IGNORECASE)
    assert _card_named({"labels": "Número de tarjeta de sus clientes"})
    # German's conjunction keeps the number a payment card's name joins.
    assert _card_named({"labels": "Kredit- oder Kundenkartennummer"})
    assert not _card_named({"labels": "Kundenkartennummer"})
    assert _card_named({"labels": "Kreditkarten- oder Kundenkartennummer"})


def test_a_pan_card_s_number_is_an_identity_card_s_and_pan_counts_only_at_a_word_s_start():
    """India's PAN card is a tax identity card, and a KYC form asks for its
    number ('PAN card number', panCardNumber, 'PAN or Aadhaar card number'), so
    it is ordinary on both hosts. Pan counts only with no letter or digit right
    before it, so 'Japan card number' and 'Span card number' keep their card
    number, where a host whose pan needs no word start reads them as ordinary.
    A PAN is also a payment card's number, but the card pattern names no PAN
    alone, so 'Card number (PAN)' is card-named by its card number, and 'PAN or
    gift card number' reads as ordinary, as 'PAN' does."""
    for value in PAN_CARD_NUMBERS + ["PAN or Aadhaar card number"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: value}), (attribute, value)
    for value in PAN_LOOKALIKES:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: value}), (attribute, value)
    exempt = _load("page").limits["card_field_exempt"]
    unbounded = exempt.replace("|(?<![a-z0-9])pan|", "|pan|")
    assert unbounded != exempt
    for value in ("Japan card number", "Span card number"):
        assert not _card_named_keeping({"aria-label": value}, _kept_by_a_conjunction, exempt=unbounded), value
    assert not _card_named({"aria-label": "PAN or gift card number"}) and not _card_named({"aria-label": "PAN"})


#: Fields named pan that hold India's PAN, as Indian KYC, tax and account
#: forms label them, each ordinary on both hosts: the brokerage KYC form's
#: field, labeled PAN with a PAN's shape as its placeholder, among them.
INDIA_PAN_FIELDS = [
    {"name": "pan", "id": "pan", "placeholder": "ABCDE1234F", "labels": "PAN"},
    {"name": "pan", "labels": "PAN Number", "placeholder": "ABCDE1234F"},
    {"id": "pan", "labels": "Enter your PAN card number"}, {"name": "PAN", "labels": "Permanent Account Number (PAN)"},
    {"name": "pan", "placeholder": "ABCDE1234F"}, {"name": "pan", "labels": "Your PAN card"},
    {"name": "pan", "labels": "Pancard"}, {"name": "pan", "labels": "PAN *", "placeholder": "e.g. ABCDE1234F"},
    {"name": "pan", "aria-labelledby": "Income tax details"}, {"name": "pan", "labels": "PAN as in your ITR"},
    {"name": "pan", "labels": "PAN or Aadhaar"}, {"name": "pan", "labels": "PAN No. (as linked to Aadhar)"},
    {"name": "pan", "labels": "पैन"}, {"name": "pan", "labels": "पैन कार्ड संख्या"},
    {"name": "pan", "labels": "स्थायी खाता संख्या (पैन)"}, {"name": "pan", "labels": "आयकर पैन"},
    {"name": "pan", "labels": "PAN", "aria-labelledby": "PAN card details"},
    {"name": "pan", "placeholder": "Enter PAN", "labels": "PAN card"},
]
#: Fields named pan whose values say PAN and card apart, a checkout's card
#: number field among them (<label for=pan>Card</label><input name=pan
#: placeholder=PAN>). Each holds no PAN card, so each is card-named, while
#: their values joined with a space would read as one.
PAN_AND_CARD_APART = [
    {"name": "pan", "placeholder": "PAN", "labels": "Card"},
    {"name": "pan", "aria-label": "PAN", "placeholder": "Card"},
    {"name": "pan", "labels": "PAN", "aria-labelledby": "Card"},
    {"name": "pan", "labels": "PAN", "aria-labelledby": "Card details"},
    {"name": "pan", "placeholder": "Enter PAN", "labels": "Card"},
    {"name": "pan", "placeholder": "PAN", "labels": "Card details"},
    {"name": "pan", "placeholder": "पैन", "labels": "कार्ड"},
]
#: Fields named pan that take a payment card's number, each card-named on
#: both hosts: nothing else names India's PAN, or a value also names a card
#: other than the PAN card, a primary account number or a payment word, or
#: holds a card number's digits or mask. The acquirer's payment page's field,
#: labeled Card with a masked card number as its placeholder, is among them,
#: and so is a field labeled PAN, 'PAN number' or 'Enter your PAN' and nothing
#: else, as a merchant's virtual terminal or a card tool labels the card's
#: number, in English or beside another language's card number, and every
#: field of PAN_AND_CARD_APART.
PAN_CARD_FIELDS = PAN_AND_CARD_APART + [
    {"name": "pan", "id": "pan", "placeholder": "•••• •••• •••• ••••", "labels": "Card"}, {"name": "pan"},
    {"name": "pan", "labels": "PAN"}, {"name": "pan", "aria-label": "PAN"}, {"name": "pan", "labels": "PAN Number"},
    {"name": "pan", "labels": "PAN No."}, {"id": "pan", "labels": "Enter your PAN"},
    {"name": "pan", "labels": "PAN", "placeholder": "Enter 16-digit PAN"}, {"name": "pan", "labels": "PAN (16 digits)"},
    {"name": "pan", "labels": "Kaartnummer (PAN)"}, {"name": "pan", "labels": "Numer karty (PAN)"},
    {"name": "pan", "labels": "カード番号 (PAN)"}, {"name": "pan", "labels": "PAN", "placeholder": "●●●● ●●●● ●●●● ●●●●"},
    {"id": "PAN"}, {"name": "pan", "labels": "PAN", "placeholder": "1234 1234 1234 1234"},
    {"name": "pan", "labels": "PAN", "placeholder": "XXXX-XXXX-XXXX-XXXX"},
    {"name": "pan", "labels": "PAN", "placeholder": "4111111111111111"},
    {"name": "pan", "labels": "PAN", "placeholder": "3782 822463 10005"}, {"name": "pan", "labels": "Card PAN"},
    {"name": "pan", "labels": "PAN (Primary Account Number)"},
    {"name": "pan", "labels": "PAN", "aria-label": "Tarjeta"}, {"name": "pan", "labels": "PAN", "aria-label": "Karte"},
    {"name": "pan", "labels": "PAN", "aria-label": "Visa"}, {"name": "pan", "labels": "पैन", "placeholder": "कार्ड नंबर"},
    {"name": "pan", "labels": "पैन", "aria-label": "डेबिट"}, {"name": "pan", "labels": "पैनल"},
    {"name": "pan", "labels": "Japan"}, {"name": "pan", "labels": "PAN", "aria-label": "Japan card"},
]
#: Fields named pan whose labels, or the elements their aria-labelledby
#: names, say PAN and a card, or a card's number, in separate texts inside
#: one value, a checkout's card number field with two labels (<label
#: for=pan>PAN</label><label for=pan>Card</label>) among them. Each holds no
#: PAN card, so each is card-named, while the value's texts joined with a
#: space would read as a PAN card or its number.
PAN_AND_CARD_IN_ONE_VALUE = [
    {"name": "pan", "id": "pan", "labels": ["PAN", "Card"]}, {"name": "pan", "aria-labelledby": ["PAN", "Card"]},
    {"name": "pan", "aria-labelledby": ["PAN", "Card details"]},
    {"name": "pan", "id": "pan", "labels": ["Enter PAN", "Card"]},
    {"name": "pan", "id": "pan", "labels": ["पैन", "कार्ड"]},
    {"name": "pan", "id": "pan", "labels": ["PAN", "Card number"]},
    {"name": "pan", "aria-labelledby": ["PAN", "Card number"]},
    {"name": "pan", "id": "pan", "labels": ["PAN", "Card no."]},
    {"name": "pan", "id": "pan", "labels": ["PAN", "Card #"]},
    {"name": "pan", "id": "pan", "labels": ["PAN", "Card code"]},
    {"name": "pan", "aria-labelledby": ["Enter PAN", "Card No"]},
    {"name": "pan", "aria-labelledby": ["Your PAN", "Card security code"]},
]
#: Fields named pan whose labels, or whose aria-labelledby's elements, split
#: an exempt card's number across two texts. Read apart, neither text names
#: an exempt card, so each is card-named, as a field named pan labeled PAN
#: alone is.
EXEMPT_CARD_SPLIT_ACROSS_TEXTS = [
    {"name": "pan", "id": "pan", "labels": ["Library", "card number"]},
    {"name": "pan", "aria-labelledby": ["Library card", "Number"]},
]
#: Fields named pan where one of several texts names an exempt card's number
#: whole, each ordinary.
EXEMPT_CARD_IN_ONE_TEXT = [
    {"name": "pan", "aria-labelledby": ["Library account", "Library card number"]},
    {"name": "pan", "id": "pan", "labels": ["Member details", "Loyalty card number"]},
]
#: Fields named pan whose several labels, or several aria-labelledby
#: elements, name India's PAN and nothing of a card's, each ordinary on both
#: hosts.
INDIA_PAN_IN_SEVERAL_TEXTS = [
    {"name": "pan", "id": "pan", "labels": ["PAN", "Permanent Account Number"]},
    {"name": "pan", "aria-labelledby": ["Income tax details", "PAN"]},
    {"name": "pan", "id": "pan", "labels": ["PAN *", "e.g. ABCDE1234F"]},
    {"name": "pan", "id": "pan", "labels": ["PAN", "PAN card"]},
]
#: Fields whose labels, or whose aria-labelledby's elements, name a card's
#: number only together, as a payment form's section heading and a field's
#: own label do, each card-named.
CARD_NUMBER_IN_SEVERAL_TEXTS = [
    {"aria-labelledby": ["Credit card", "Number"]}, {"id": "cc", "labels": ["Card", "number"]},
]
#: page.json's examples of a value built from several labels or elements.
SEVERAL_TEXTS_EXAMPLES = {
    "a field named pan with two labels, PAN and Card": (True, {"name": "pan", "id": "pan", "labels": ["PAN", "Card"]}),
    "a field named pan whose aria-labelledby names a PAN element and a Card element": (
        True, {"name": "pan", "aria-labelledby": ["PAN", "Card"]},
    ),
    "a field named pan with two labels, PAN and Permanent Account Number": (
        False, {"name": "pan", "id": "pan", "labels": ["PAN", "Permanent Account Number"]},
    ),
    "a field whose aria-labelledby names a Credit card element and a Number element": (
        True, {"aria-labelledby": ["Credit card", "Number"]},
    ),
    "a field named pan with two labels, PAN and Card number": (
        True, {"name": "pan", "id": "pan", "labels": ["PAN", "Card number"]},
    ),
    "a field named pan whose aria-labelledby names a PAN element and a Card number element": (
        True, {"name": "pan", "aria-labelledby": ["PAN", "Card number"]},
    ),
    "a field named pan whose aria-labelledby names a Library account element and a Library card number element": (
        False, {"name": "pan", "aria-labelledby": ["Library account", "Library card number"]},
    ),
    "a field named number with two labels, PAN and Card number": (
        True, {"name": "number", "id": "number", "labels": ["PAN", "Card number"]},
    ),
    "a field named number whose aria-labelledby names a PAN element and a Card number element": (
        True, {"name": "number", "aria-labelledby": ["PAN", "Card number"]},
    ),
    "a field named number and labeled for a PAN card's number": (
        False, {"name": "number", "labels": "PAN Card number"},
    ),
    "a field whose aria-labelledby names a Gift card element and a Number element": (
        False, {"aria-labelledby": ["Gift card", "Number"]},
    ),
    "a field whose aria-labelledby names a Kreditkarte element and a Nummer element": (
        True, {"aria-labelledby": ["Kreditkarte", "Nummer"]},
    ),
    "a field whose aria-labelledby names a Kundenkarte element and a Nummer element": (
        False, {"aria-labelledby": ["Kundenkarte", "Nummer"]},
    ),
    "a field whose aria-labelledby names a PAN element and a Card or gift card number element": (
        True, {"aria-labelledby": ["PAN", "Card or gift card number"]},
    ),
    "a field whose aria-labelledby names a PAN card element and a Number element": (
        False, {"aria-labelledby": ["PAN card", "Number"]},
    ),
    "a field whose aria-labelledby names an Aadhaar element and a card number element": (
        False, {"aria-labelledby": ["Aadhaar", "card number"]},
    ),
    "a field with two labels, Account and number or rewards card number": (
        False, {"id": "account", "labels": ["Account", "number or rewards card number"]},
    ),
    "a field whose aria-labelledby names a Numéro de Carte element and a Cadeau element": (
        False, {"aria-labelledby": ["Numéro de Carte", "Cadeau"]},
    ),
}
#: Fields whose text PAN, a card's primary account number on a payment form,
#: ends one label, or one element their aria-labelledby names, before a text
#: that starts with card: a payment form's visually hidden 'PAN' label before
#: its visible 'Card number' among them. Each is card-named, while the texts
#: read as one by the exempt step would name India's PAN card's number.
PAN_BEFORE_A_CARD_TEXT = [
    {"name": "number", "id": "number", "labels": ["PAN", "Card number"]},
    {"name": "number", "aria-labelledby": ["PAN", "Card number"]},
    {"aria-labelledby": ["Enter your PAN", "card number"]},
    {"id": "number", "labels": ["PAN", "Card or gift card number"]},
    {"aria-labelledby": ["PAN", "Card no."]},
    {"aria-labelledby": ["PAN-", "Card security code"]},
]
#: Fields one of whose texts names an exempt card's kind, or a name that
#: ends in an identifier's number, beside a text that names a card's number
#: alone. The exempt step reads the texts as one, so each is ordinary, as one
#: label with the same texts is, while each text read apart would name a
#: card.
EXEMPT_WORD_BESIDE_A_CARD_TEXT = [
    {"id": "number", "labels": ["Gift", "Card number"]},
    {"aria-labelledby": ["Library", "Card number"]},
    {"aria-labelledby": ["Aadhaar", "Card no."]},
    {"aria-labelledby": ["Aadhaar", "card number"]},
    {"aria-labelledby": ["Badge", "card number"]},
    {"id": "numero", "labels": ["Número de tarjeta", "regalo"]},
    {"aria-labelledby": ["Kunden", "Kartennummer"]},
    {"id": "account", "labels": ["Account", "number or rewards card number"]},
    {"aria-labelledby": ["Numéro de Carte", "Cadeau"]},
]
#: Fields whose several texts name an exempt card's number only together,
#: none of them naming a card's number alone, each ordinary as the same
#: texts in one label are.
EXEMPT_CARD_ACROSS_TEXTS = [
    {"aria-labelledby": ["Gift card", "Number"]}, {"aria-labelledby": ["Kundenkarte", "Nummer"]},
    {"id": "library", "labels": ["Library card", "number"]}, {"aria-labelledby": ["PAN card", "Number"]},
]


def _spaced(attributes: _FieldAttributes) -> _FieldAttributes:
    """The attributes with each list of texts joined with a space, as one text."""
    return {name: _text(value, " ") for name, value in attributes.items()}


def _read_apart(attributes: _FieldAttributes) -> _NameForms:
    """The name forms of the attributes' lists of texts with each text's own
    exempt matches replaced alone, then joined with a space."""
    return _NameForms(*(" ".join(texts) for texts in zip(*(
        _exempted(_ValueForms(text, _word_split(text, CARD_FIELD_WORD_BREAKS)))
        for value in attributes.values() if isinstance(value, list) for text in value
    ))))


def test_pan_before_a_card_text_reads_apart_while_every_other_exempt_word_reads_across_texts():
    """A payment form puts a visually hidden 'PAN' label before a card
    number field's visible 'Card number' label. Read as one text, the two
    say 'PAN Card number', India's PAN card's number, so the exempt step took
    the card's number out and the agent saw and typed the person's card
    number. PAN alone is both India's tax ID and a card's primary account
    number, so where card_field_apart (PAN, then card) runs from one text
    into the next, the exempt step reads the texts before and after apart.
    Every other exempt word reads across the texts as one: an 'Aadhaar' or
    'Badge' heading before a 'card number' label, an 'Account' label before
    'number or rewards card number', and a 'Gift card' heading before a
    'Number' label stay ordinary, as one label with their texts is, and so
    does 'PAN card' before 'Number', whose PAN card sits in one text. The
    card pattern reads the texts joined with a space either
    way, so 'Credit card' and 'Number' still name a card's number."""
    for attributes in PAN_BEFORE_A_CARD_TEXT:
        assert _card_named(attributes), attributes
        assert not _card_named(_spaced(attributes)), attributes
    for attributes in EXEMPT_WORD_BESIDE_A_CARD_TEXT + EXEMPT_CARD_ACROSS_TEXTS:
        assert not _card_named(attributes), attributes
        assert not _card_named(_spaced(attributes)), attributes
        assert _names_a_card(_read_apart(attributes)), attributes
    for attributes in CARD_NUMBER_IN_SEVERAL_TEXTS:
        assert _card_named(attributes), attributes


def test_several_labels_inside_one_value_read_as_one_text_for_a_card_s_number_and_apart_for_india_s_pan():
    """A field's labels, and the elements its aria-labelledby names, make one
    value each from several elements' texts. The card pattern reads those
    texts joined with a space, as it reads the values, so a field whose
    aria-labelledby names a 'Credit card' heading and a 'Number' label names
    a card's number, where texts kept apart would name none. For a field
    named pan, card_field_exempt and card_field_exact_exempt read them apart,
    joined with a bar between spaces as the values are. Joined with a space,
    two labels 'PAN' and 'Card', or 'PAN' and 'Card number', or an
    aria-labelledby that names such elements, would read as a PAN card or its
    number and free a checkout's card number field. Read apart, an exempt
    card's number split across two texts names no exempt card, so that field
    named pan is card-named, while an exempt card's number that one text
    names whole still frees it. Each example's list gives one text for each
    label or element, in order."""
    for name, (card_named, attributes) in SEVERAL_TEXTS_EXAMPLES.items():
        _attribute_example(name, card_named, attributes)
    for attributes in PAN_AND_CARD_IN_ONE_VALUE + EXEMPT_CARD_SPLIT_ACROSS_TEXTS:
        assert _card_named(attributes), attributes
        spaced = {name: _text(value, " ") for name, value in attributes.items()}
        assert not _card_named(spaced), attributes
    for attributes in INDIA_PAN_IN_SEVERAL_TEXTS + EXEMPT_CARD_IN_ONE_TEXT:
        assert not _card_named(attributes), attributes
    for attributes in CARD_NUMBER_IN_SEVERAL_TEXTS:
        assert _card_named(attributes), attributes
        apart = {name: _text(value, CARD_FIELD_EXACT_JOIN) for name, value in attributes.items()}
        assert not _card_named(apart), attributes
    assert not _card_named({"aria-labelledby": ["Gift card", "Number"]})


def test_a_field_named_pan_holds_india_s_pan_when_its_other_values_name_it_and_nothing_of_a_card_s():
    """Indian KYC, tax and account forms name the field for India's PAN, a
    tax ID, pan too, and label it 'PAN', 'PAN No.' or 'Permanent Account
    Number', with a PAN's shape (ABCDE1234F) as its placeholder. Read as a
    card's, the field hid the person's PAN, refused the agent's type into it
    and took the hand-over's watch from a form that holds no card. A payment
    form's field named pan stays a card's: it says card, a primary account
    number or a payment word, or shows a card number's digits or mask beside
    PAN. PAN alone names a card's number as often as India's PAN, so a field
    labeled 'PAN', 'PAN number' or 'Enter 16-digit PAN', or 'Kaartnummer
    (PAN)' in a language the card words leave out, stays a card's, and only
    another word of India's PAN (a PAN card, Aadhaar, a permanent account
    number, income tax, ITR, a PAN's shape or Hindi) frees it; read with PAN
    alone as such a word, the pattern would free those card fields. The
    pattern reads the other values, not the name and id, but read on them
    too it frees no field here, since a name or id of pan is PAN alone; read
    without what says card, 'Card PAN' and a field
    labeled PAN with a card number's placeholder would go free; and Hindi's
    पैन needs a Devanagari boundary, or a panel (पैनल) would name it. The
    pattern reads the other values joined with a bar between spaces: joined
    with a space, a checkout's field whose placeholder is PAN and whose label
    is Card read as a PAN card, so the agent saw and typed its card number."""
    for attributes in INDIA_PAN_FIELDS:
        assert not _card_named(attributes), attributes
    for attributes in PAN_CARD_FIELDS:
        assert _card_named(attributes), attributes
    exact = _load("page").limits["card_field_exact_exempt"]
    others = ("aria-label", "placeholder", "labels", "aria-labelledby")
    assert [name for name in CARD_FIELD_ATTRIBUTES if name not in ("name", "id")] == list(others)
    for attributes in PAN_AND_CARD_APART:
        spaced = " ".join(attributes.get(name, "") for name in others)
        assert re.search(exact, spaced, re.IGNORECASE), attributes
    assert re.search(exact, "pan pancard", re.IGNORECASE) and not re.search(exact, "pan pan", re.IGNORECASE)
    for attributes in PAN_CARD_FIELDS:
        every = CARD_FIELD_EXACT_JOIN.join(attributes.get(name, "") for name in CARD_FIELD_ATTRIBUTES)
        assert not re.search(exact, every, re.IGNORECASE), attributes
    pan_alone = exact.replace("(pan" + _SEP + "*card|", "(pan(" + _SEP + "*card)?|")
    assert pan_alone != exact
    for value in ("PAN", "PAN number", "Enter 16-digit PAN", "Kaartnummer (PAN)"):
        assert not re.search(exact, value, re.IGNORECASE) and re.search(pan_alone, value, re.IGNORECASE), value
    no_card = exact.replace("^(?![\\s\\S]*?(" + _NOT_INDIA_PAN + "))", "^")
    assert no_card != exact
    for value in ("Card PAN ITR", "PAN card 4111 1111 1111 1111", "PAN (Primary Account Number) income tax"):
        assert not re.search(exact, value, re.IGNORECASE) and re.search(no_card, value, re.IGNORECASE), value
    unbounded = exact.replace("(?<!" + _DEVANAGARI + ")(पैन", "(पैन").replace("आयकर)(?!" + _DEVANAGARI + ")", "आयकर)")
    assert unbounded != exact and re.search(unbounded, "पैनल") and not re.search(exact, "पैनल")


#: Where each card-field example that gives a field's maxlength goes.
CARD_FIELD_LENGTH_WHERE = "a field's tag, type, name, id, maxlength and label text"
#: page.json's examples of a field's maxlength: its card_named, its tag and
#: its attributes. A KYC form sets a PAN's length, 10, which no card's number
#: fits, while a virtual terminal's card field labeled PAN takes up to 19
#: digits. The browser holds a number input and a select to no maxlength,
#: and the card pattern names a card's number or security code whatever its
#: maxlength. One example for each type of CARD_FIELD_LENGTH_TYPES pins the
#: list.
MAX_LENGTH_EXAMPLES = {
    "a KYC form's field named pan, labeled PAN, whose maxlength is 10": (
        False, "input", {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a KYC form's field named pan and labeled PAN, with no maxlength": (
        True, "input", {"name": "pan", "id": "pan", "labels": "PAN"},
    ),
    "a virtual terminal's field named pan, labeled PAN, whose maxlength is 19": (
        True, "input", {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "19"},
    ),
    "a field named pan and labeled PAN whose maxlength is 11": (
        False, "input", {"name": "pan", "labels": "PAN", "maxlength": "11"},
    ),
    "a field named pan and labeled PAN whose maxlength is 12": (
        True, "input", {"name": "pan", "labels": "PAN", "maxlength": "12"},
    ),
    "a number input named pan and labeled PAN whose maxlength is 10": (
        True, "input", {"type": "number", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a select named pan and labeled PAN whose maxlength attribute is 10": (
        True, "select", {"name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a card security code's field whose maxlength is 3": (True, "input", {"name": "cvv", "maxlength": "3"}),
    "a field named pan and labeled for a card's number whose maxlength is 10": (
        True, "input", {"name": "pan", "labels": "Card number", "maxlength": "10"},
    ),
    "a search input named pan and labeled PAN whose maxlength is 10": (
        False, "input", {"type": "search", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a url input named pan and labeled PAN whose maxlength is 10": (
        False, "input", {"type": "url", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a tel input named pan and labeled PAN whose maxlength is 10": (
        False, "input", {"type": "tel", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "an email input named pan and labeled PAN whose maxlength is 10": (
        False, "input", {"type": "email", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
    "a password input named pan and labeled PAN whose maxlength is 10": (
        False, "input", {"type": "password", "name": "pan", "labels": "PAN", "maxlength": "10"},
    ),
}
#: maxlength attributes and the maxLength Chrome reads from each: white space
#: and a + before the digits and anything after them left out; -1 for one it
#: can't read, a negative one or one past 2**31 - 1.
CHROME_MAX_LENGTHS = [
    ("10", 10), (" 10", 10), ("\t10", 10), ("+10", 10), ("10abc", 10), ("1e1", 1), ("10.5", 10), ("-0", 0),
    ("0", 0), ("-1", -1), ("ten", -1), ("", -1), ("\u00a010", -1), ("\u0661\u0660", -1),
    ("2147483647", 2147483647), ("2147483648", -1),
]


def test_a_field_named_pan_whose_maxlength_holds_no_card_number_is_ordinary():
    """A KYC form names India's PAN's field pan, labels it 'PAN' and sets its
    maxlength to 10, a PAN's length. A payment card's number takes 12 to 19
    digits, so no card's number fits. Read as a card's, the field would hide
    the person's PAN from the agent, so a field named pan whose maxlength is
    from 1 to 11 is ordinary, in each input type the browser holds to
    maxlength. With no maxlength, or 0, or 12 or more, the step reads the
    field's values, so a virtual terminal's field labeled PAN with maxlength
    19 stays a card's. The browser holds a number input and a select to no
    maxlength (Chrome takes all 16 digits of a card's number into a number
    input whose maxlength is 10), so each stays a card's, and the card
    pattern names a card's number or security code whatever its maxlength, a
    CVV's 3 among them."""
    for name, (card_named, tag, attributes) in MAX_LENGTH_EXAMPLES.items():
        example = _load("page").examples[name]
        assert (example.kind, example.where) == ("classification", CARD_FIELD_LENGTH_WHERE)
        tagged = {} if tag == "input" else {"tag": tag}
        assert example.body == {"card_named": card_named, **tagged, "attributes": attributes}
        assert _card_named(attributes, tag=tag) is card_named, name
    # Each type the browser holds to maxlength has an ordinary example, so a
    # host that leaves one out fails its copy of page.json.
    ordinary = {
        attributes.get("type", "text") for card_named, _, attributes in MAX_LENGTH_EXAMPLES.values() if not card_named
    }
    assert ordinary == set(CARD_FIELD_LENGTH_TYPES)
    for written, length in CHROME_MAX_LENGTHS:
        assert _max_length(written) == length, written
    for length in range(25):
        short = 1 <= length < CARD_NUMBER_MIN_DIGITS
        assert _card_named({"name": "pan", "labels": "PAN", "maxlength": str(length)}) is not short, length
    # An input's type, ignoring case, as its type property reads it: none, or
    # one the browser doesn't know, reads as text.
    for kind in CARD_FIELD_TYPED_TYPES + [" text", "SEARCH", "url", "Email"]:
        short = {"type": kind, "name": "pan", "labels": "PAN", "maxlength": "10"}
        assert _card_named(short) is (kind.lower() == "number"), kind
    # A payment word doesn't make room for a card's number.
    assert not _card_named({"name": "pan", "aria-label": "Debit card", "labels": "PAN", "maxlength": "10"})
    # Only the exact-name step reads maxlength: each value page.json names
    # for a card stays card-named in each attribute with maxlength 3, and so
    # does each field named pan whose values name a card's number or code.
    named = _load("page").examples["values that name a field for a card"].body["values"]
    for value in named:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: value, "maxlength": "3"}), (attribute, value)
    assert _card_named({"name": "pan", "labels": "Security code", "maxlength": "4"})
    assert _card_named({"name": "pan", "labels": "PAN", "placeholder": "Card number", "maxlength": "10"})


#: Where each card-field example that lists the other fields of a field's
#: form goes.
CARD_FIELD_FORM_WHERE = "a field's tag, type, name, id, maxlength and label text, and the other fields of its form"
#: The other boxes of a card's number split into four boxes named pan, each
#: held to maxlength 4, as a bank's card PIN reset page splits it.
_PAN_BOXES = [
    _FormField({"name": "pan", "id": f"pan-{box}", "aria-label": f"PAN, digits {digits}", "maxlength": "4"})
    for box, digits in ((2, "5 to 8"), (3, "9 to 12"), (4, "13 to 16"))
]
#: page.json's examples of a field named pan beside the other fields of its
#: form: its card_named, its attributes and those fields. The maxlengths of
#: a form's fields named pan add up, so four boxes held to 4 each take a
#: card's number, while two held to 5 and 6 take none.
FORM_LENGTH_EXAMPLES = {
    "the first of four boxes named pan that split a card's number, each with maxlength 4": (
        True, {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "4"}, _PAN_BOXES,
    ),
    "the second of four boxes named pan that split a card's number, each with maxlength 4": (
        True, _PAN_BOXES[0].attributes,
        [_FormField({"name": "pan", "id": "pan", "maxlength": "4"}), *_PAN_BOXES[1:]],
    ),
    "two boxes named pan whose maxlengths add up to 11": (
        False, {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "5"},
        [_FormField({"name": "pan", "id": "pan-2", "maxlength": "6"})],
    ),
    "two boxes named pan whose maxlengths add up to 12": (
        True, {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "6"},
        [_FormField({"name": "pan", "id": "pan-2", "maxlength": "6"})],
    ),
    "a field named pan with maxlength 10 beside a field whose id is pan and that has no maxlength": (
        True, {"name": "pan", "labels": "PAN", "maxlength": "10"}, [_FormField({"id": "pan", "name": "pan_again"})],
    ),
    "a field named pan with maxlength 10 beside a select named pan": (
        True, {"name": "pan", "labels": "PAN", "maxlength": "10"}, [_FormField({"name": "pan"}, "select")],
    ),
    "a KYC form's field named pan with maxlength 10 beside a hidden input named pan": (
        False, {"name": "pan", "id": "pan", "labels": "PAN", "maxlength": "10"},
        [_FormField({"type": "hidden", "name": "pan"})],
    ),
}


def _form_fields(body: dict[str, Any]) -> list[_FormField]:
    """A card-field example's form_fields, none when it lists none."""
    return [_FormField(field["attributes"], field.get("tag", "input")) for field in body.get("form_fields", [])]


def test_a_card_s_number_split_into_boxes_named_pan_stays_a_card_s_while_a_lone_kyc_field_stays_ordinary():
    """A bank's card PIN reset page splits a card's number into four boxes
    named pan, each held to maxlength 4. Read one box at a time, no box holds
    a card's number, so each went free, and the agent saw and typed the
    person's card number. A field named pan is ordinary by its maxlength
    only where the fields named pan in its form, the field among them, can't
    hold a card's number together: the room of each, its maxLength where the
    browser holds it to one from 1, and no limit otherwise, adds up to below
    CARD_NUMBER_MIN_DIGITS. A field the card rule never names, such as a
    hidden input, doesn't count. A field with no form shares its document's,
    or its shadow root's, fields with no form. A lone KYC field named pan
    with maxlength 10 stays ordinary, as do two boxes whose maxlengths add up
    to 11."""
    page = _load("page")
    for name, (card_named, attributes, form_fields) in FORM_LENGTH_EXAMPLES.items():
        example = page.examples[name]
        assert (example.kind, example.where) == ("classification", CARD_FIELD_FORM_WHERE)
        assert _form_fields(example.body) == form_fields, name
        assert example.body == {
            "card_named": card_named, "attributes": attributes,
            "form_fields": [
                {**({} if f.tag == "input" else {"tag": f.tag}), "attributes": f.attributes} for f in form_fields
            ],
        }, name
        assert _card_named(attributes, form_fields=form_fields) is card_named, name
    # Read alone, each box held to maxlength 4 holds no card's number.
    first = FORM_LENGTH_EXAMPLES["the first of four boxes named pan that split a card's number, each with maxlength 4"]
    for box in [first[1], *(field.attributes for field in _PAN_BOXES)]:
        assert not _card_named(box), box
    kyc = MAX_LENGTH_EXAMPLES["a KYC form's field named pan, labeled PAN, whose maxlength is 10"][2]
    assert not _card_named(kyc) and not _card_named(kyc, form_fields=[_FormField({"name": "pan_confirm"})])
    assert not _card_named(kyc, form_fields=[_FormField({"name": "pan", "maxlength": "1"})])
    assert _card_named(kyc, form_fields=[_FormField({"name": "pan", "maxlength": "2"})])
    assert _card_named(kyc, form_fields=[_FormField({"type": "number", "name": "pan", "maxlength": "1"})])
    assert _card_named(kyc, form_fields=[_FormField({"name": "pan", "maxlength": "0"})])


def test_a_hash_after_card_names_a_card_s_number():
    """A form writes a card's number as 'Card #' ('Credit card #', 'CC #'), so
    # is a number word in the card pattern after card and cc, as in an exempt
    name, where a host without it types into 'Card #'. The exempt pattern takes
    # too, so 'Gift card #' is ordinary, where a host whose exempt pattern
    lacks it reads it as card-named, and 'Card / gift card #' keeps its card
    number by the conjunction."""
    for value in HASH_CARD_NUMBERS + ["Card / gift card #"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: value}), (attribute, value)
    for value in HASH_ORDINARY_CARD_NUMBERS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: value}), (attribute, value)
    limits = _load("page").limits
    name, exempt = limits["card_field_name"], limits["card_field_exempt"]
    assert name.count("|#)") == 2 and exempt.count("|#)") == 1
    for value in HASH_CARD_NUMBERS:
        assert re.search(name.replace("|#)", ")"), value, re.IGNORECASE) is None, value
    for value in HASH_ORDINARY_CARD_NUMBERS:
        assert _card_named_keeping({"placeholder": value}, _kept_by_a_conjunction, exempt=exempt.replace("|#)", ")"))


def test_the_card_pattern_names_the_card_numbers_and_codes_payment_forms_and_gateways_give():
    """A checkout that names its card fields with no cc- autocomplete still
    gets them hidden and refused on both hosts: CVC2, CVN and CCV, cc no,
    Magento's payment[cc_cid], Rails' credit_card[verification_value],
    Accept.js's cardCode, Authorize.net's x_card_code and a card's number in a
    nested name, card[number]. A nested name puts brackets between its words,
    so the card, exempt and conjunction patterns all read [ and ] as
    separators: a host whose card pattern doesn't reads credit_card[number]
    as ordinary, and one whose exempt pattern doesn't reads
    payment[gift_card][number] as card-named. A gift card's code is an
    ordinary card's code, so the exempt pattern takes it as it takes the
    number, where a host whose exempt pattern takes only a number reads 'Gift
    card code' as card-named, and 'Card or gift card code' keeps its card's
    code by the conjunction. So does a gift card's security code, its
    scratch-off PIN, where a host whose exempt pattern takes no security code
    reads 'Gift card security code' as card-named; a gift card's CVV
    (giftCardCvv) stays a card's."""
    for value in GATEWAY_CARD_NAMES + ["Card or gift card code"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: value}), (attribute, value)
    for value in ORDINARY_CARD_CODES + ["payment[gift_card][number]"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: value}), (attribute, value)
    limits = _load("page").limits
    name, exempt = limits["card_field_name"], limits["card_field_exempt"]
    no_brackets = r"[\s._-]"
    assert _SEP in name and _SEP in exempt
    assert all(_SEP in limits[part] for part in ("card_field_join", "card_field_exempt_name", "card_field_article"))
    for value in ("card[number]", "credit_card[number]", "cc[number]"):
        assert re.search(name.replace(_SEP, no_brackets), value, re.IGNORECASE) is None, value
    unbracketed_exempt = exempt.replace(_SEP, no_brackets)
    nested = {"name": "payment[gift_card][number]"}
    assert _card_named_keeping(nested, _kept_by_a_conjunction, exempt=unbracketed_exempt)
    numbers_only = exempt.replace(_NUMBER, "(numbers?|num|no|#)")
    assert numbers_only != exempt
    security_codes = [value for value in ORDINARY_CARD_CODES if "security" in value.lower()]
    assert security_codes
    for value in ORDINARY_CARD_CODES:
        if value not in security_codes:
            assert _card_named_keeping({"aria-label": value}, _kept_by_a_conjunction, exempt=numbers_only), value
    no_security_code = exempt.replace("|" + _SECURITY + ")", ")")
    assert no_security_code != exempt
    for value in security_codes:
        assert _card_named_keeping({"aria-label": value}, _kept_by_a_conjunction, exempt=no_security_code), value


def test_a_security_code_the_page_says_was_sent_is_a_one_time_code_and_not_a_card_s():
    """A field labeled 'Enter the security code we sent' takes a one-time
    code, not a card's, so the card pattern counts a security code only when
    no sentence that holds one holds any of the words sent, texted, emailed,
    SMS and authenticator, each with no letter right before or after it, and
    a bare 'Verification code' names no card. A security code with no such
    word stays a card's, read from a label too. A host whose card pattern takes every
    security code reads each one-time code below as a card's, and one that
    finds the words inside longer words reads 'Security code (present on the
    back of your card)' as ordinary."""
    for label in ONE_TIME_CODE_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: label}), (attribute, label)
    for label in CARD_SECURITY_CODES + ["Security code", "security_code", "securityCode"]:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: label}), (attribute, label)
    name = _load("page").limits["card_field_name"]
    any_security_code = name.replace(_SECURITY_CODE, "security" + _SEP + "*code")
    inside_words = name.replace(_OTHER_CODE_WORD, _OTHER_CODE_WORD.removeprefix("(?<![a-z])").removesuffix("(?![a-z])"))
    assert len({name, any_security_code, inside_words}) == 3
    sent = [label for label in ONE_TIME_CODE_LABELS if "security code" in label.lower()]
    assert len(sent) == 6
    for label in sent:
        assert re.search(any_security_code, label, re.IGNORECASE), label
    assert re.search(inside_words, "Security code (present on the back of your card)", re.IGNORECASE) is None


def test_a_field_s_label_text_names_it_for_a_card_as_its_attributes_do():
    """A checkout often names its card field only in its label: <label
    for=cc>Credit card number</label><input id=cc name=creditcard>. So the
    card rule reads, after the four attributes, the text of the field's labels
    and of the elements its aria-labelledby names, and a host that reads only
    the attributes shows that field's value to the agent and types into it. A
    gift card's label leaves the field ordinary, and so does a one-time code's
    label that says the code was sent."""
    assert CARD_FIELD_ATTRIBUTES[:4] == ["name", "id", "aria-label", "placeholder"]
    _attribute_example(
        "a field whose label names a credit card's number",
        True, {"name": "creditcard", "labels": "Credit card number"},
    )
    _attribute_example(
        "a field whose aria-labelledby names a card's number",
        True, {"name": "ccn", "aria-labelledby": "Card number"},
    )
    _attribute_example(
        "a gift card's field whose label names its number",
        False, {"name": "giftcard", "labels": "Gift card number"},
    )
    _attribute_example(
        "a one-time code's field whose label says the security code was sent",
        False, {"name": "code", "labels": "Enter the security code we sent"},
    )
    for attributes in ({"name": "creditcard"}, {"name": "ccn"}, {"name": "credit_card"}, {"id": "cc"}):
        assert not _card_named(attributes), attributes


#: A card's security code whose label says, in another sentence, that
#: something is or was sent, by page.json's example of each.
SECURITY_CODE_LABELS_WITH_SENT = {
    "a card's security code whose label says it is never sent": (
        "Security code (3 digits). It is never sent to the merchant"
    ),
    "a card's security code whose label says a receipt was sent": "Security code. We sent you a receipt by email",
}
#: page.json's example of a sign-in's code field whose label says the
#: security code was sent in one sentence and names it again in the next.
SIGN_IN_SECURITY_CODE_EXAMPLE = (
    "a one-time code's field whose label names the security code again after saying it was sent"
)
#: Texts the page may give a field's name, about 40,000 characters each,
#: none of which names a card: runs of what the card pattern's branches start
#: on (a word start, card, a word card may end, a separator, cc, security, a
#: sentence end), runs of sentences that each say a code was sent, and a
#: security code whose only sentence says so at its far end.
LONG_NAMES = [
    "security " * 4500, "security" + " " * 40_000 + "x", "security" + "-" * 40_000 + "cod", ". " * 20_000 + "x",
    "x. " * 13_000, "we sent a security code. " * 1600, "security code sms " * 2200, "security code " * 3000 + "sent",
    "card" * 10_000 + "x", "creditcard" * 4000, "e-" * 20_000 + "giftcard", "national " * 4500, "health " * 6000,
    "-_. []" * 7000, " a" * 20_000, "cc " * 13_000, "verification " * 3000, "x" * 40_000 + ". security code sent",
    "security code" + " " * 40_000 + "sent", "a. security" * 3600, "sent security. " * 2700, "discard" * 5700,
    "xpostcard" * 4400,
]


def test_a_one_time_word_takes_a_security_code_in_any_sentence_that_names_it():
    """A security code counts only when no sentence that names it holds a
    one-time word. Label texts join the name form, so a card's security code
    whose label says, in another sentence, that it is never sent, or that a
    receipt was sent, keeps its name on both hosts, where a host whose veto
    reads the whole name form reads it as a one-time code's and puts the code
    in the read. A sign-in's label that says the code was sent in one
    sentence and names it again in the next stays ordinary, where a host
    whose veto holds only in the sentence it reads card-names the field by
    the other sentence, hides it and refuses a type into it. Card right
    before a security code names a card's whatever the name form says, so
    'Card security code. Your security code is never texted or emailed.'
    keeps its name, where a host whose veto takes that too puts the code in
    the read. Without card, a label that names the code again beside a
    one-time word reads as a sign-in's on both hosts. The page writes its
    labels, so the card pattern reads a long text in time in step with its
    length, on both hosts too."""
    for name, label in SECURITY_CODE_LABELS_WITH_SENT.items():
        _attribute_example(name, True, {"name": "security_code", "labels": label})
        assert _card_named({"labels": label}), label
    sign_in = {"name": "code", "labels": SIGN_IN_SECURITY_CODE_LABELS[0]}
    _attribute_example(SIGN_IN_SECURITY_CODE_EXAMPLE, False, sign_in)
    name = _load("page").limits["card_field_name"]
    whole_form = name.replace(_SECURITY_CODE, r"^(?![\s\S]*" + _OTHER_CODE_WORD + r")[\s\S]*" + _SECURITY)
    own_sentence = name.replace(
        _SECURITY_CODE,
        r"(^|[.!?]\s)(?!" + _IN_SENTENCE + "*" + _OTHER_CODE_WORD + r")" + _IN_SENTENCE + "*" + _SECURITY,
    )
    assert len({name, whole_form, own_sentence}) == 3
    for label in CHECKOUT_SECURITY_CODE_LABELS:
        assert _card_named({"name": "security_code", "labels": label}), label
        joined = _joined(_value_forms({"name": "security_code", "labels": label}))
        assert not any(re.search(whole_form, form, re.IGNORECASE) for form in joined), label
    for label in CARD_SECURITY_CODE_LABELS_WITH_A_ONE_TIME_WORD:
        assert _card_named({"name": "security_code", "labels": label}), label
    vetoed_after_card = name.replace(_CARD_VERIFICATION, _CARD + _SEP + "*verification")
    assert vetoed_after_card != name
    named_again = {"name": "security_code", "labels": CARD_SECURITY_CODE_LABELS_WITH_A_ONE_TIME_WORD[1]}
    assert not any(re.search(vetoed_after_card, form, re.IGNORECASE) for form in _joined(_value_forms(named_again)))
    for label in NEVER_SENT_SECURITY_CODE_LABELS:
        assert not _card_named({"name": "security_code", "labels": label}), label
        joined = _joined(_value_forms({"name": "security_code", "labels": label}))
        assert any(re.search(own_sentence, form, re.IGNORECASE) for form in joined), label
    for label in SIGN_IN_SECURITY_CODE_LABELS:
        assert not _card_named({"name": "code", "labels": label}), label
        joined = _joined(_value_forms({"name": "code", "labels": label}))
        assert any(re.search(own_sentence, form, re.IGNORECASE) for form in joined), label
    for label in ONE_TIME_CODE_LABELS:
        assert not _card_named({"name": "code", "labels": label}), label
    pattern = re.compile(name, re.IGNORECASE)
    for text in LONG_NAMES:
        started = time.perf_counter()
        assert pattern.search(text) is None, text[:20]
        assert time.perf_counter() - started < 1, text[:20]


def test_card_names_a_card_wherever_it_sits_but_at_the_end_of_a_listed_word():
    """Before a number, a code, verification or a security code, card counts
    wherever it sits, so a name that runs a word of its own into card
    (txtcardnumber, ordercardnumber) names a card's number on both hosts,
    while a word that ends in card and names no payment card (a postcard, a
    wildcard, a scorecard, discard) leaves it ordinary when the word starts a
    word. A host whose card needs no listed word refuses a type into
    'Postcard code'; one whose card counts only at a word's start, or after a
    kind of card it lists, types into txtcardnumber; one that frees a listed
    word anywhere in a name types into onetimecardnumber, a single-use
    card's. camelCase and separated names still name a card's number through
    the word split, the exempt step still decides giftcardnumber, and a
    payment word or a conjunction still keeps 'Visa giftcard number'. The
    card rule lists the words card may end once each, in order."""
    for value in WORDS_ENDING_IN_CARD:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert not _card_named({attribute: value}), (attribute, value)
    for value in RUN_TOGETHER_CARD_NAMES + RUN_IN_CARD_NAMES + RUN_TOGETHER_GIFT_CARD_LABELS + CARD_CODE_LABELS:
        for attribute in CARD_FIELD_ATTRIBUTES:
            assert _card_named({attribute: value}), (attribute, value)
    for value in ("txtCardNumber", "txt_card_number", "orderCardNumber", "order-card-no", "inputCardCode"):
        assert _card_named({"name": value}), value
    assert not _card_named({"name": "giftcardnumber"})
    for word in NON_PAYMENT_CARD_WORDS:
        assert [value for value in WORDS_ENDING_IN_CARD if word in value.lower()], word
    name = _load("page").limits["card_field_name"]
    assert name.count(_CARD) == 2
    anywhere = name.replace(_CARD, "card")
    for value in WORDS_ENDING_IN_CARD:
        assert re.search(anywhere, value, re.IGNORECASE), value
    word_start_only = name.replace(_CARD, r"(?<![a-z0-9])card")
    for value in ["creditcardnumber", "debitcardno", "Visa giftcard number", "Credit card or giftcard number"]:
        assert re.search(word_start_only, value, re.IGNORECASE) is None, value
    after_listed_kinds = name.replace(_CARD, r"(?<![a-z0-9])(credit|debit|billing|pay)?card")
    for value in ["creditcardnumber", "debitcardno", "billingcardnumber", "paycardno"]:
        assert re.search(after_listed_kinds, value, re.IGNORECASE), value
    for value in ["txtcardnumber", "inputcardnumber", "ordercardnumber", "custcardnumber", "onetimecardnumber"]:
        assert re.search(after_listed_kinds, value, re.IGNORECASE) is None, value
    anywhere_in_a_name = name.replace(
        _CARD, "".join(f"(?<!{word.removesuffix('card')})" for word in NON_PAYMENT_CARD_WORDS) + "card",
    )
    assert re.search(anywhere_in_a_name, "onetimecardnumber", re.IGNORECASE) is None
    assert f"with no letter or digit right before the word: {NON_PAYMENT_CARD_WORDS_LISTED}." in _load("page").description


#: page.json's examples that give a field's input type: whether the card
#: rule names each, and its attributes, the type among them.
TYPED_FIELD_EXAMPLES = {
    "a checkbox whose label names a card's number": (
        False, {"type": "checkbox", "name": "save", "labels": "Save my card number for next time"},
    ),
    "a radio labeled for a card's number": (
        False, {"type": "radio", "name": "payment_method", "labels": "Card number"},
    ),
    "a tel input named for a card's number": (True, {"type": "tel", "name": "cardnumber"}),
}


def test_the_card_rule_names_only_a_field_a_person_types_in_or_picks_from():
    """A checkbox labeled 'Save my card number for next time' and a radio
    labeled 'Card number' hold no card's number, so both hosts read them as
    ordinary fields: a host that names them marks them secret, blacks them
    out of the agent's screenshot and leaves a frame that holds them unread.
    The rule skips each input type card_field_skipped_types lists, ignoring
    case, and names a tel or password input, one with no type or one the
    browser doesn't know. Each example's attributes carry the type, which
    the hosts' tests set on an input."""
    for name, (card_named, attributes) in TYPED_FIELD_EXAMPLES.items():
        example = _load("page").examples[name]
        assert (example.kind, example.where) == ("classification", CARD_FIELD_TYPE_WHERE)
        assert example.body == {"card_named": card_named, "attributes": attributes}
        assert _card_named(attributes) is card_named, name
        assert _card_named({key: value for key, value in attributes.items() if key != "type"}), name
    for kind in CARD_FIELD_SKIPPED_TYPES:
        for written in (kind, kind.upper()):
            assert not _card_named({"type": written, "name": "card_number", "labels": "Card number"}), written
    for kind in CARD_FIELD_TYPED_TYPES:
        assert _card_named({"type": kind, "name": "card_number"}), kind


#: Where each textarea example goes: a field whose tag the hosts' tests set,
#: with its attributes.
CARD_FIELD_TAG_WHERE = "a field's tag, name, placeholder and label text"
#: page.json's textarea examples: a chat's message box whose placeholder
#: warns against sharing a card number, and a textarea labeled for one.
#: Each is ordinary, and the same attributes on an input are card-named.
TEXTAREA_EXAMPLES = {
    "a textarea whose placeholder says never to share a card number": {
        "name": "message", "placeholder": "Type a message. Never share your full card number in chat.",
    },
    "a textarea labeled for a card's number": {"name": "card_number", "labels": "Card number"},
}


def test_the_card_rule_never_names_a_textarea():
    """A textarea holds a message, and a support form's or a chat's message
    box often warns against sharing a card number in its placeholder. A host
    that names a textarea by its words hides the box's text, refuses a type
    into it and blacks it out, so the agent can't write the person's
    request. No form takes a card's number in a textarea, so the rule names
    none, whatever its words: each example's attributes name a card on an
    input."""
    fixture = _load("page")
    assert "a textarea, a select, an editor, or an input" not in fixture.description
    for name, attributes in TEXTAREA_EXAMPLES.items():
        example = fixture.examples[name]
        assert (example.kind, example.where) == ("classification", CARD_FIELD_TAG_WHERE)
        assert example.body == {"card_named": False, "tag": "textarea", "attributes": attributes}
        assert not _card_named(attributes, tag="textarea"), name
        assert _card_named(attributes), name


#: page.json's example of a captcha's field the card rule reads ordinary by
#: its name beside a label that says only security code.
CAPTCHA_EXAMPLE = "a captcha's field labeled for a security code"


def test_a_card_no_payment_card_shares_a_name_with_is_ordinary_and_one_it_shares_stays_card_named():
    """A transit, campus, access, travel, government or shop program card's
    number, a gift card's security code and the last four digits of a card's
    number name no payment card's number, so both hosts read those fields
    and type into them. Each word of such a card counts only at a word's
    start, so a card that may pay and runs other letters into the same word
    (Corporation, AAdvantage) stays card-named, as does one a payment card
    shares a name with: a bank's debit card is a client card ('Client card
    number or username'). A security code is a door's where its sentence
    names a gate or a building, and a human check's where the field's name
    says captcha; one whose label names an email but no sending stays
    hidden, as a one-time code the person types. CC # names a card's number
    only where no cost center is named."""
    exempt = _load("page").limits["card_field_exempt"]
    name = _load("page").limits["card_field_name"]
    word_starts = re.findall(r"\(\?<!\[a-z0-9\]\)([a-z]+)", _EXEMPT_QUALIFIERS)
    assert {"bus", "ration", "advantage", "key", "access", "last"} <= set(word_starts)
    for word in word_starts:
        assert _card_named({"labels": f"X{word} card number"}), word
    for value in ("Corporation card number", "AAdvantage card number", "Minibus card number"):
        assert _card_named({"labels": value}), value
    unbounded = exempt.replace("(?<![a-z0-9])ration", "ration").replace("(?<![a-z0-9])advantage", "advantage")
    for value in ("Corporation card number", "AAdvantage card number"):
        assert re.search(unbounded, value, re.IGNORECASE) and re.search(exempt, value, re.IGNORECASE) is None, value
    for value in CARD_NAMES_A_PAYMENT_CARD_SHARES:
        assert re.search(exempt, value, re.IGNORECASE) is None, value
    assert _card_named({"labels": "Client card number or username"})
    assert not _card_named({"labels": "Service card number or username"})

    for value in ("Gift card security code", "giftCardSecurityCode"):
        assert not _card_named({"name": value}), value
    for value in ("giftCardCvv", "Visa gift card security code", "Card or gift card security code"):
        assert _card_named({"name": value}), value
    for value in ("Last 4 digits of your card number", "last4CardNumber"):
        assert not _card_named({"labels": value}), value
    assert _card_named({"labels": "Last 4 digits of your credit card number"})
    assert _card_named({"labels": "Enter your full card number, not the last 4 digits"})

    for value in COST_CENTER_CODES:
        assert not _card_named({"labels": value}), value
    for value in ("CC #", "CC no.", "Cost (CC #)"):
        assert _card_named({"labels": value}), value
    any_cc = name.replace(_CC_NUMBER, r"(^|[^a-z0-9])cc" + _SEP + r"*(numbers?|num|no|cid|#)(?![a-z])")
    assert any_cc != name and re.search(any_cc, "Cost center (CC #)", re.IGNORECASE)

    one_time_only = name.replace(
        _OTHER_CODE_WORD, r"(?<![a-z])(sent|texted|e" + _SEP + r"*mailed|sms|authenticator)(?![a-z])",
    )
    assert one_time_only != name
    for label in SECURITY_CODES_FROM_AN_EMAIL:
        assert _card_named({"labels": label}), label
    for label in OTHER_CODE_LABELS:
        assert not _card_named({"labels": label}), label
        assert re.search(one_time_only, label, re.IGNORECASE), label
    for attributes in CAPTCHA_SECURITY_CODES:
        assert not _card_named(attributes), attributes
        assert _card_named({"labels": attributes["labels"]}), attributes
        assert any(re.search(one_time_only, form, re.IGNORECASE) for form in _joined(_value_forms(attributes)))
    _attribute_example(CAPTCHA_EXAMPLE, False, CAPTCHA_SECURITY_CODES[0])
    for label in ("Gateway security code", "Security code (check the back of your card)"):
        assert _card_named({"labels": label}), label


def test_a_card_named_field_on_the_page_is_a_secret_field():
    """A field the card rule names is secret on the page itself, on both
    hosts, as a cc- autocomplete field is: its value never reaches a read,
    and a type, a select or an editing key into it answers 403
    password_field. The checkout example's Card field is <input
    name=card_number aria-label=Card>, named for a card by its name alone,
    and the tool refuses a type into it before a host sees it."""
    fixture = _load("page")
    assert "A type with focused true never types into a card-named field (403 password_field)." not in fixture.description
    assert (
        "A card-named field is a secret field: it carries value_hidden and never its value, and a type into it, by "
        "element or with focused true, a select of it or a press of a key that edits text in it answers 403 "
        "password_field."
    ) in fixture.description
    checkout = fixture.examples["a checkout page with a card field named card_number"]
    assert (checkout.where, checkout.kind, checkout.status) == ("GET /sessions/{id}/page", "response", 200)
    assert _card_named({"name": "card_number", "aria-label": "Card"})
    assert not _card_named({"aria-label": "Card"}) and not _card_named({"aria-label": "Name on card"})
    raw = {el["name"]: el for el in checkout.body["elements"]}
    assert raw["Card"] == {"id": 3, "role": "textbox", "name": "Card", "value_hidden": True}
    page = Page.model_validate(checkout.body)
    card, holder = (next(el for el in page.elements if el.name == name) for name in ("Card", "Name on card"))
    assert card.secret and card.value is None
    assert not holder.secret and holder.value
    shown = format_page(page)
    assert '[3] textbox "Card" (secret field)' in shown
    assert f'[{holder.id}] textbox "Name on card" value={json.dumps(holder.value)}' in shown
    assert _load("error").examples["password_field"].status == 403

    session = SimpleNamespace(_browser_config=BrowserConfig(base_url=ROUTER, profile=PROFILE))
    state = browser_tool._BrowserState(client=_client(_Recorder()), session_id=PROFILE)
    body = browser_tool._step_body({"step": {"action": "type", "element": card.id, "text": "4242"}})
    outcome = asyncio.run(browser_tool._gate(session, state=state, body=body, page=page, risky=False))
    assert isinstance(outcome, browser_tool.ToolOutcome) and outcome.reason == "browser_secret_field"


def test_the_page_fixture_lets_a_host_name_the_focused_node():
    """A page may carry focus, an opaque token for the node that has the
    focus, followed down through the frames the host can read. Inside a frame
    it can't read (a payment frame, another site's frame inside another
    site's), the token names that frame's element, so a focus that moves into
    such a frame, or from one to another, changes the token where an omitted
    focus would have read the same. The desktop app's browser sends it, so the
    tool can tell that the focus moved while a card waited; the web's
    browser, which reads the focus again when a step runs, leaves it out."""
    fixture = _load("page")
    assert "through frames. Equal tokens mean the same node, and a host may omit" not in fixture.description
    assert (
        "A page may carry focus: an opaque token naming the focused node, the deepest one through frames that the "
        "host can read; when the focus is inside a frame the host can't read, the token names that frame's element. "
        "Equal tokens mean the same node. A host may omit focus, and omits it when nothing is focused."
    ) in fixture.description
    framed = fixture.examples["a page with a frame"].body
    assert isinstance(framed["focus"], str) and framed["focus"]
    unchecked = fixture.examples["a page with no check"].body
    assert "focus" not in unchecked
    assert Page.model_validate(framed).focus == framed["focus"]
    assert Page.model_validate(unchecked).focus is None


#: page.json's sentences on focus_on: what holds the focus, when a host sends
#: it, and what anton holds by it.
FOCUS_ON = (
    "A page carries focus_on, which says what holds the focus: {\"kind\": \"element\", \"element\": N} when the "
    "focused node is element N of elements; {\"kind\": \"frame\", \"frame\": I} when the focus is inside frames[I], "
    "anywhere inside it when the host didn't read that frame and on a node of its own page when it did; {\"kind\": "
    "\"frame\", \"frame\": null} when the focus is inside a frame that frames doesn't list, such as one inside a "
    "frame the host read; {\"kind\": \"unlisted\", \"picks\": P} when the focused node is in the page's own "
    "document, its shadow roots included, and elements doesn't list it, such as a node past the cap, a canvas or a "
    "scroll pane; and {\"kind\": \"none\"} when nothing has the focus, the focused node being the page's body, its "
    "root element or none. picks says whether the unlisted node's arrow keys pick: true for a radio, an option, a "
    "select, a listbox or a combobox, by its tag, its input type or its role, and for a node whose "
    "aria-activedescendant names a radio or an option, as a radiogroup or a listbox that keeps the focus does; "
    "false for any other node, such as a canvas, a scroll pane, a link, a button, a checkbox or a text field; and "
    "true when the host can't tell. Each example of an unlisted focused node gives a page body's HTML, whose first "
    "element holds the focus, and the picks a host sends for it. Both hosts send focus_on with every page read, the "
    "page after a step included, each following the focus "
    "through shadow roots and into the frames it reads, as focus does; a host leaves it out only when it couldn't "
    "read the focus in time, and a host that predates it sends none. Anton holds a press with no element on the "
    "desktop app's browser, which holds no step itself, by what focus_on names when the press's arrow, Home, End, "
    "PageUp, PageDown or Space is its first key, with modifiers alone held with it: a radio at element N, with "
    "every other radio the page lists, or leaves out when truncated is true, since no read says which radios share "
    "its group, a select or a listbox at element N whose pick commits, and an option at element N, with every list "
    "the page lists whose pick commits, or leaves out when truncated is true, since no read says which list holds "
    "it; a control in frame I, or one its read left out when that read is cut, when the host read it, and any "
    "control in it when the host didn't; any control at frame null; a control the page didn't list at unlisted, "
    "on a cut page or not, when picks is true or the host sends none; and nothing at none. "
    "With no focus_on, or after a key that may move the focus first, such as Tab, it holds by every control the "
    "page and its frames list or may hold. After an approval, Anton reads the page again and refuses a step to the "
    "focus when focus_on names another element, frame or kind, or the same frame at another address, size or "
    "place, or when focus changed; a frame that came, went or changed elsewhere on the page doesn't refuse it."
)
#: Each page read's focus_on in page.json, and the page after a step's in
#: action.json: every kind, and a frame the host read and one it didn't.
FOCUS_ONS = {
    "page.json a sign-in page with a check frame": {"kind": "frame", "frame": 0},
    "page.json a page with no check": {"kind": "unlisted", "picks": True},
    "page.json a page with a frame": {"kind": "frame", "frame": None},
    "page.json a checkout page with a card field named card_number": {"kind": "none"},
    "page.json a checkout whose card number sits in another frame": {"kind": "frame", "frame": 1},
    "page.json a checkout read while its card option is collapsed": {"kind": "element", "element": 3},
    "action.json the answer with the page after": {"kind": "element", "element": 2},
}


class _FocusOnElement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["element"]
    element: int


class _FocusOnFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["frame"]
    #: None when frames doesn't list the frame that holds the focus.
    frame: int | None


class _FocusOnUnlisted(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["unlisted"]
    #: Whether the node's arrow keys pick; true when the host can't tell.
    picks: bool


class _FocusOnNone(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["none"]


#: page.json's focus_on, one of its kinds.
_FOCUS_ON = TypeAdapter(
    Annotated[_FocusOnElement | _FocusOnFrame | _FocusOnUnlisted | _FocusOnNone, Field(discriminator="kind")],
)


def _page_reads() -> dict[str, dict]:
    """Every page read the fixtures give: page.json's answers, and the pages
    after a step in action.json."""
    reads = {
        f"page.json {name}": example.body for name, example in _load("page").examples.items()
        if example.kind == "response" and (example.status or 200) < 400
    }
    reads.update({
        f"action.json {name}": example.body["page"] for name, example in _load("action").examples.items()
        if example.kind == "response" and example.body.get("page") is not None
    })
    return reads


def test_the_page_fixture_says_what_holds_the_focus():
    """The desktop app's browser holds no step, so anton holds a press whose
    arrow or Space may pick in whatever holds the focus. The focus token says
    only whether the focus moved, so with no more than it anton holds every
    such press on a page with any frame it didn't read, or a cut list, and
    refuses an approved one when any frame came or went: ordinary arrows on a
    blog post with a video below the fold, and Enter in a newsletter field
    while an ad rotates. focus_on names the element, the frame or the kind of
    node that holds the focus, so anton holds the press only where it may
    pick something that commits there. Each page read in the fixtures carries
    one, and between them they give every kind: an element, a frame the host
    read, one it didn't, one frames doesn't list, an unlisted node of a cut
    page and nothing."""
    assert FOCUS_ON in _load("page").description
    reads = _page_reads()
    assert set(reads) == set(FOCUS_ONS)
    kinds = set()
    for name, body in reads.items():
        assert body["focus_on"] == FOCUS_ONS[name], name
        focus_on = _FOCUS_ON.validate_python(body["focus_on"])
        if isinstance(focus_on, _FocusOnElement):
            assert focus_on.element in {el["id"] for el in body["elements"]}, name
            kinds.add("element")
        elif isinstance(focus_on, _FocusOnFrame) and focus_on.frame is not None:
            assert 0 <= focus_on.frame < len(body["frames"]), name
            kinds.add("read frame" if body["frames"][focus_on.frame]["read"] else "unread frame")
        elif isinstance(focus_on, _FocusOnFrame):
            assert body["frames"], name
            kinds.add("unlisted frame")
        else:
            if focus_on.kind == "unlisted":
                assert body["truncated"], name
            kinds.add(focus_on.kind)
    assert kinds == {"element", "read frame", "unread frame", "unlisted frame", "unlisted", "none"}
    for wrong in (
        {"kind": "element"}, {"kind": "frame"}, {"kind": "body"}, {"kind": "none", "element": 1}, {"kind": "unlisted"},
        {"kind": "unlisted", "picks": "yes"}, {"kind": "none", "picks": True},
    ):
        with pytest.raises(ValidationError):
            _FOCUS_ON.validate_python(wrong)


#: Where each example of an unlisted focused node goes.
FOCUSED_NODE_WHERE = "an unlisted focused node"
#: page.json's examples of an unlisted focused node, by its picks.
FOCUSED_NODES = {
    "unlisted focused nodes whose arrow keys pick": True, "unlisted focused nodes whose arrow keys pick nothing": False,
}
#: The roles whose arrow keys pick, by page.json's rule.
_PICKING_ROLES = frozenset({"radio", "option", "listbox", "combobox"})


class _FocusedNode(HTMLParser):
    """A page body's HTML as page.json's focused-node examples write it: its
    first element holds the focus, and an element's role, by its id, is its
    role attribute or else its tag."""

    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.first: tuple[str, dict[str, str]] | None = None
        self.roles: dict[str, str] = {}
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        if self.first is None:
            self.first = (tag, attributes)
        if "id" in attributes:
            self.roles[attributes["id"]] = attributes.get("role") or tag


def _picks(html: str, *, active_descendant: bool = True) -> bool:
    """page.json's picks for the focused node of `html`: a radio, an option,
    a select, a listbox or a combobox, by its tag, its input type or its role,
    or a node whose aria-activedescendant names a radio or an option.
    active_descendant False drops the last."""
    node = _FocusedNode(html)
    assert node.first is not None, html
    tag, attributes = node.first
    named = node.roles.get(attributes.get("aria-activedescendant", ""), "") if active_descendant else ""
    return (
        tag in ("select", "option") or (tag == "input" and attributes.get("type", "").lower() == "radio")
        or attributes.get("role", "") in _PICKING_ROLES or named in ("radio", "option")
    )


def test_an_unlisted_focus_says_whether_its_arrow_keys_pick():
    """A canvas or a scroll pane that elements doesn't list takes the arrow
    keys and picks nothing with them, while a select past the cap picks, and
    a read said only unlisted for both, so anton held every arrow at an
    unlisted focus on a cut page. picks tells them apart: anton holds there
    only when it is true, and a host that can't tell sends true, so a key that
    may pick is never let through. Each example's first element reads as its
    picks says, by the rule as worded, and each host's tests focus it in a
    browser. A radiogroup or a listbox that keeps the focus itself names its
    radio or option through aria-activedescendant, which a rule by the
    node's own tag and role alone misses."""
    examples = {name: e for name, e in _load("page").examples.items() if e.where == FOCUSED_NODE_WHERE}
    assert set(examples) == set(FOCUSED_NODES)
    for name, example in examples.items():
        assert example.kind == "classification" and set(example.body) == {"picks", "html"}, name
        assert example.body["picks"] is FOCUSED_NODES[name], name
        for html in example.body["html"]:
            assert _picks(html) is FOCUSED_NODES[name], html
    picking = examples["unlisted focused nodes whose arrow keys pick"].body["html"]
    assert [html for html in picking if not _picks(html, active_descendant=False)] == [
        html for html in picking if "aria-activedescendant" in html
    ]
    nothing = examples["unlisted focused nodes whose arrow keys pick nothing"].body["html"]
    assert any("<canvas" in html for html in nothing)


def test_anton_holds_a_press_by_what_holds_the_focus():
    """anton reads focus_on into Page and holds a picking key at the focus by
    it on the desktop (tool.py _key_picks): nothing when nothing has the
    focus, a control the page didn't list at an unlisted node whose keys
    pick and nothing at one whose keys don't, the one frame that holds the
    focus, and today's every-frame rule with no focus_on or after a Tab.
    After an approval it refuses a step to the focus only when the focused
    frame changed (_moved_focus)."""
    pages = _load("page").examples
    for name, body in _page_reads().items():
        assert Page.model_validate(body).focus_on.model_dump() == FOCUS_ONS[name], name
    assert Page.model_validate(pages["a page with no check"].body | {"focus_on": None}).focus_on is None
    arrow = {"action": "press", "key": "ArrowDown"}

    def picks(name: str, **update) -> list[str]:
        return browser_tool._key_picks(Page.model_validate(pages[name].body | update), arrow, consent=False)

    assert picks("a page with no check") == ["a radio or an option the page didn't list"]
    assert picks("a page with no check", focus_on={"kind": "unlisted", "picks": False}) == []
    # A host that sends no picks holds as one that says true, on a cut page
    # or not.
    for truncated in (True, False):
        assert picks("a page with no check", truncated=truncated, focus_on={"kind": "unlisted"}) == [
            "a radio or an option the page didn't list",
        ], truncated
    # Each unlisted focused node holds as the picks a host sends for it says.
    for name, example in pages.items():
        if example.where == FOCUSED_NODE_WHERE:
            sent = {"kind": "unlisted", "picks": example.body["picks"]}
            assert bool(picks("a page with no check", focus_on=sent)) is example.body["picks"], name
    assert picks("a page with no check", focus_on={"kind": "none"}) == []
    signin = picks("a sign-in page with a check frame")
    assert len(signin) == 1 and "challenges.cloudflare.com" in signin[0]
    framed = picks("a page with a frame")
    assert len(framed) == 1 and not any(f["url"] in framed[0] for f in pages["a page with a frame"].body["frames"])
    everywhere = browser_tool._key_picks(
        Page.model_validate({k: v for k, v in pages["a page with a frame"].body.items() if k != "focus_on"}), arrow,
        consent=False,
    )
    assert any("js.stripe.com" in pick for pick in everywhere)
    assert any("comments.example.test" in pick for pick in everywhere)
    tabbed = browser_tool._key_picks(
        Page.model_validate(pages["a page with a frame"].body | {"focus_on": {"kind": "none"}}),
        {"action": "press", "key": "Tab+ArrowDown"}, consent=False,
    )
    assert any("js.stripe.com" in pick for pick in tabbed)
    # An option at element N may be in any list the page lists, or one a cut
    # page left out.
    lists = [
        {"id": 1, "role": "option", "name": "Archive"}, {"id": 2, "role": "combobox", "name": "Move to",
        "options": ["Inbox", "Archive"]}, {"id": 3, "role": "radio", "name": "Express"},
    ]
    option = Page.model_validate(
        pages["a page with no check"].body | {"elements": lists, "focus_on": {"kind": "element", "element": 1}},
    )
    assert browser_tool._key_picks(option, arrow, consent=True) == [
        'an option of combobox "Move to"', "an option the page didn't list",
    ]

    checkout = pages["a checkout whose card number sits in another frame"].body
    enter = {"action": "press", "key": "Enter"}
    seen = Page.model_validate(checkout)
    ad_moved = [*checkout["frames"][:2], {**checkout["frames"][2], "url": "https://ads.example.test/banner-2"}]
    ad_now = Page.model_validate(checkout | {"frames": ad_moved})
    assert browser_tool._moved_focus(seen=seen, current=ad_now, body=enter) is None
    focused_moved = [
        checkout["frames"][0], {**checkout["frames"][1], "url": "https://pay.example.test/other"},
        checkout["frames"][2],
    ]
    focused_now = Page.model_validate(checkout | {"frames": focused_moved})
    assert browser_tool._moved_focus(seen=seen, current=focused_now, body=enter)
    in_page = Page.model_validate(checkout | {"focus_on": {"kind": "element", "element": 2}})
    assert browser_tool._moved_focus(
        seen=in_page, current=in_page.model_copy(update={"frames": in_page.frames[:2]}), body=enter,
    ) is None


def test_the_page_fixture_gives_the_element_order_both_hosts_use():
    """Past the cap both hosts list what the person sees first. One lists an
    open dialog's elements ahead of everything, even when all fit, and the
    other keeps page order when all fit, so the fixture allows both."""
    description = _load("page").description
    assert "It keeps page order when every shown element fits" not in description
    assert "Past the cap it lists the on-screen elements ahead of the off-screen ones, each group in page order" in description
    assert "when every shown element fits, a host may keep page order or use the same order" in description
    assert "A host may list an open dialog's elements (in_dialog) ahead of both groups." in description


def test_a_page_from_a_host_that_predates_frames_says_nothing_about_frames():
    """A host that sends no ``frames`` hasn't said the page has none."""
    body = {key: value for key, value in _load("page").examples["a page with no check"].body.items() if key != "frames"}
    page = Page.model_validate(body)
    assert page.frames is None
    assert "Frame " not in format_page(page)


def test_the_action_fixture_says_whether_the_step_changed_anything():
    """changed is null when the host can't tell, a step whose own request or
    navigation is still under way when the settle stops among those: it may
    yet change the page."""
    description = _load("action").description
    assert "a read, or a page it couldn't watch)." not in description
    assert (
        "changed says whether the step changed what the page shows: true, false, or null when the host can't tell (a "
        "frame, canvas or media element in view or under the step, a closed shadow root, a hover, a wait, a read, a "
        "page it couldn't watch, or a request or navigation of the step still under way when the settle stops)."
    ) in description
    actions = _load("action").examples
    assert ActionResult.model_validate(actions["a step that changed nothing"].body).changed is False
    assert ActionResult.model_validate(actions["the answer with the page after"].body).changed is True
    # An older host sends no `changed`: the tool can't tell.
    assert ActionResult.model_validate({"ok": True, "url": "https://shop.example.test/cart"}).changed is None


#: action.json's sentences on a step a Take over cut short: the host ended
#: what was left of its wait, pause, settle, page load or answer's read and
#: says so, the cases where a Take over doesn't stop a step on each host, and
#: what anton does, after such a step and after a read the person took over.
TAKEN_OVER = (
    "When the Take over didn't stop the step, the step ran, and such a host answers 200 with no page and changed "
    "null, since what the page shows may be the person's, and with taken_over true, since the Take over cut short "
    "what was left of the step: its wait, its pause after its last input, its settle, its page load or the page "
    "read its answer makes. A wait step then waited less than it asked, and what the step started may not show "
    "yet. A Take over doesn't stop the step when it comes past the step's last check, the one before its last "
    "input or, in a step that sends none, before it starts, and on the router's browser also when the person "
    "hands back before the step's next check, which the step then passes; the desktop app's browser stops such a "
    "step at that check. A host sends taken_over in every answer of a step a Take over cut short, also when the "
    "person handed back before it answered, and in no other answer. Anton reads taken_over true as a step that ran "
    "and was cut short, and says so to the model; before it reads the page it waits a few seconds on GET "
    "/sessions/{id}, which answers while the person holds control, for the person's Done, so a quick Take over and "
    "Done keeps its turn. When a page read or a screenshot answers 409 human_in_control, Anton asks GET "
    "/sessions/{id} every quarter second for up to 2 seconds and reads again once its holder is agent, so a person "
    "who hands back just after a slow read answered keeps the agent's turn; while the person still holds the "
    "browser after that, the refusal ends the turn."
)
#: How long anton asks GET /sessions/{id} after a refused read, and how
#: often: a Done 0.3 to 1 s after a slow read answered lands inside it, under
#: load too, and a person who keeps the browser, after a read or after a
#: step's own wait for the Done, costs the turn 2 s more before anton says
#: so.
REFUSED_READ_WAIT_S = 2.0
REFUSED_READ_POLL_S = 0.25
#: Each action answer in action.json that a Take over cut short.
TAKEN_OVER_ANSWERS = ("the answer after a Take over too late to stop the step", "a wait a Take over cut short")


def test_the_action_fixture_says_what_a_host_that_stops_a_step_on_a_take_over_answers():
    """A host that stops a step when the person takes the browser over
    answers that step 409 human_in_control. A Take over too late to stop it
    (past its last check before an input: a click's release has none) leaves
    a step that ran: 200 with no page and changed null, since what the page
    shows may be the person's, and taken_over true, since the host ended the
    step's wait, settle or load there. Without it, a wait the person took over
    for a second reads as one that ran its time, and the model reads the page
    before what it waited for shows. A page read or a screenshot the person
    took over answers 409 human_in_control. The messages are the router's
    browser's, as examples; the code is the contract. anton keeps the step's
    Done line when its read after a page-less answer is refused (tool.py
    _do_act)."""
    action = _load("action")
    assert "The answer carries the page after the step when include_page is true." not in action.description
    assert "(after its last input)" not in action.description
    assert (
        "such a host answers 200 with no page and changed null, since what the page shows may be the person's."
    ) not in action.description
    for gone in (
        "A host sends taken_over only then.",
        "When the Take over came too late to stop the step (past its last check before an input)",
        "It reads a page or a screenshot answered 409 human_in_control again the same way once the control "
        "record's holder is agent.",
        "Anton asks GET /sessions/{id} once and reads again only when its holder is already agent.",
    ):
        assert gone not in action.description, gone
    assert TAKEN_OVER in action.description
    for sentence in (
        "The answer carries the page after the step when include_page is true, unless the person took the browser "
        "over during the step (a Take over).",
        "A host that stops a step on a Take over answers that step 409 human_in_control (the router's browser: "
        "\"The person took over the browser during this step, so it stopped before its next press or key. Wait for "
        "them to hand back.\").",
        "A page read or a screenshot the person took over answers 409 human_in_control (the router's browser: "
        "\"The browser passed to the person during the read.\").",
    ):
        assert sentence in action.description, sentence
    for name, example in action.examples.items():
        if example.kind != "response":
            continue
        if name in TAKEN_OVER_ANSWERS:
            assert (example.status, example.body.get("page"), example.body["changed"]) == (200, None, None), name
            assert example.body["taken_over"] is True, name
            assert ActionResult.model_validate(example.body).page is None, name
        else:
            assert "taken_over" not in example.body, name
    assert action.examples["a wait a Take over cut short"].body["url"]
    assert _load("error").examples["human_in_control"].status == 409


def _client_over(handler: Callable[[httpx.Request], httpx.Response]) -> BrowserClient:
    return BrowserClient(
        base_url=ROUTER, credential=_k, trust_env=True, first_call_timeout_s=45.0,
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _refused_once_then(holders: Callable[[int], str]) -> tuple[Callable[[httpx.Request], httpx.Response], list[str]]:
    """A host whose first page read answers 409 human_in_control, whose
    control record names holders(n) at the nth ask, from 1, and whose later
    page reads answer the page; and the paths it was sent."""
    refused = _load("error").examples["human_in_control"]
    record = _load("control").examples["a session the agent holds"].body
    page_path, session_path = f"/sessions/{PROFILE}/page", f"/sessions/{PROFILE}"
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/browser")
        sent.append(path)
        if path == page_path and sent.count(page_path) == 1:
            return httpx.Response(refused.status, json=refused.body)
        if path == session_path:
            holder = holders(sent.count(session_path))
            return httpx.Response(200, json={**record, "control": {**record["control"], "holder": holder}})
        return httpx.Response(200, json=_load("page").examples["a page with no check"].body)

    return handler, sent


def test_anton_reads_a_read_the_person_took_over_again_when_the_agent_holds_the_browser():
    """action.json: a page read or a screenshot answered 409
    human_in_control is read again once GET /sessions/{id} names the agent
    (client.py _read_once_handed_back)."""
    handler, sent = _refused_once_then(lambda n: "agent")
    page_path, session_path = f"/sessions/{PROFILE}/page", f"/sessions/{PROFILE}"
    assert asyncio.run(_client_over(handler).page(session_id=PROFILE)).url == "https://shop.example.test/cart"
    assert sent == [page_path, session_path, page_path]


def test_the_action_fixture_says_how_long_anton_waits_after_a_read_the_person_took_over():
    action = _load("action")
    assert TAKEN_OVER in action.description
    assert f"every quarter second for up to {REFUSED_READ_WAIT_S:g} seconds" in action.description


def test_anton_waits_briefly_for_the_person_s_done_after_a_read_they_took_over():
    """A person who takes the browser over during a slow read and hands it
    back just after the read answered 409 left the agent's turn ended,
    though nothing of theirs is on the page. anton asks GET /sessions/{id}
    every REFUSED_READ_POLL_S for up to REFUSED_READ_WAIT_S and reads again
    once the agent holds the browser; while the person keeps it, after a
    read or after a step's own wait for the Done, the refusal still reaches
    the tool, so nothing they do reaches the model."""
    page_path, session_path = f"/sessions/{PROFILE}/page", f"/sessions/{PROFILE}"
    # The person hands back by the third ask.
    handler, sent = _refused_once_then(lambda n: "agent" if n >= 3 else "human")
    assert asyncio.run(_client_over(handler).page(session_id=PROFILE)).url == "https://shop.example.test/cart"
    assert sent == [page_path, session_path, session_path, session_path, page_path]
    # The person keeps the browser: anton asks for about REFUSED_READ_WAIT_S,
    # never reads again, and the refusal reaches the tool.
    handler, sent = _refused_once_then(lambda n: "human")
    started = time.monotonic()
    with pytest.raises(BrowserError) as raised:
        asyncio.run(_client_over(handler).page(session_id=PROFILE))
    waited = time.monotonic() - started
    assert raised.value.code == "human_in_control"
    assert sent.count(page_path) == 1 and sent.count(session_path) >= REFUSED_READ_WAIT_S / REFUSED_READ_POLL_S / 2
    assert REFUSED_READ_WAIT_S - REFUSED_READ_POLL_S <= waited <= REFUSED_READ_WAIT_S + 2 * REFUSED_READ_POLL_S + 1


def test_anton_reads_a_step_a_take_over_cut_short():
    """anton reads taken_over into ActionResult, False when a host leaves it
    out."""
    action = _load("action")
    for name in TAKEN_OVER_ANSWERS:
        assert ActionResult.model_validate(action.examples[name].body).taken_over is True, name
    assert ActionResult.model_validate(action.examples["a step that changed nothing"].body).taken_over is False


def test_the_action_fixture_says_a_step_that_changed_the_page_in_place_settles_too():
    """The settle both hosts run: no settle ends for quiet, or for a step
    that started nothing, inside the first settle_quiet_ms (the request
    window, for a debounced search); a step that started nothing answers at
    its end; one that started a request or a navigation, or finds the page
    aria-busy, waits for quiet up to settle_max_ms; one that only changed the
    page in place waits for quiet a moment at most. A navigation's cap is
    each host's own: the router's browser lets it run past settle_max_ms
    while the new page loads, and the desktop app's waits for a navigate
    step's load before the settle and caps every settle at settle_max_ms,
    or sooner inside the step's own time budget, so a navigate whose load
    took its full 30 s settles for about 2.5 s at most."""
    description = _load("action").description
    assert "answers at once" not in description
    assert "a host may first wait up to settle_quiet_ms" not in description
    for sentence in (
        "Neither host ends a settle for quiet, or for a step that started nothing, before settle_quiet_ms from its "
        "start, so a request the step starts by then (a search box's debounced suggestions) is waited for.",
        "A step that by then has changed nothing, started no main-frame request or navigation and left nothing "
        "shown marked aria-busy answers there.",
        "One that started a main-frame request or a navigation, or finds the page aria-busy, waits until those "
        "requests are done, nothing shown is marked aria-busy and the page has shown no change for "
        "settle_quiet_ms, at most settle_max_ms from the settle's start.",
        "One that only changed the page in place waits for that quiet at most settle_quiet_ms past the host's "
        "first look at the page after the step, so a page that changes on its own (a ticker) doesn't hold every "
        "step to the cap.",
        "A navigation's cap is each host's own.",
        "The router's browser waits up to 5 s each for a navigation to commit and for its new page's "
        "DOMContentLoaded (a navigate step's own load has waited up to 30 s for it), then for the new page's "
        "network to go idle too, and stops at the later of settle_max_ms from the settle's start and 1.5 s after "
        "that DOMContentLoaded wait, never past 31.5 s from the step's start.",
        "The desktop app's browser waits for a navigate, back, forward or reload step's page to finish loading, "
        "up to 30 s, before the settle, and stops every settle, a navigation's too, at settle_max_ms from its start "
        "or 0.5 s before the step's 33 s budget ends, whichever comes first.",
    ):
        assert sentence in description, sentence
    assert "a navigation's too, at settle_max_ms from its start." not in description


def test_the_action_fixture_says_how_a_focused_type_reaches_a_field_in_a_frame():
    """A frame's fields carry no number, so the one type step without an
    element types into the field that has the focus, wherever it is. Each
    host types it only into a text entry that isn't secret and refuses
    anything else with its own code, and into_frame, which is about where a
    press of the mouse lands, never stops it."""
    description = _load("action").description
    for sentence in (
        "A type step with focused true, its text and submit, and no element or point, types into the field that "
        "has the focus, inside a frame too.",
        "The host types it only when that field is a text entry that isn't secret (a text, search, email, url, tel "
        "or number input, a textarea, or an editor); otherwise it types nothing and refuses it: 403 password_field "
        "for a secret, card or password field, 409 not_a_text_field for anything else, and 409 focus_unreadable "
        "when it can't read what has the focus.",
        "The desktop app's browser, which holds no steps itself, refuses (409) a mouse press, or a drag's release, "
        "that lands in a frame when into_frame is false or missing; into_frame never stops a focused type, which "
        "has no point.",
        "Anton sends a step by position that the desktop app's browser refused with 409 stale_element, on a page "
        "that lists a frame with box null, again on that page only after a one-step card that names that frame, and "
        "then with into_frame true.",
    ):
        assert sentence in description, sentence
    # A point beside every placed frame lands in none, until the desktop
    # refused the step there (tool.py _BrowserState.refused_into_frame): then
    # it may land in the frame the host couldn't place, and the card names it.
    page = Page.model_validate(_load("page").examples["a page with a frame"].body)
    beside = {"action": "click", "x": 5, "y": 5, "coords": "screenshot"}
    assert [frame.url for frame in page.frames if frame.box is None] == ["about:srcdoc"]
    assert not browser_tool._in_frame(beside, page) and browser_tool._frames_named(beside, page) == ""
    assert browser_tool._in_frame(beside, page, frame_refused=True)
    assert browser_tool._frames_named(beside, page, frame_refused=True) == (
        ', which may land in the frame "about:srcdoc"'
    )
    body = _load("action").examples["type into the focused field"].body
    assert body == {"action": "type", "focused": True, "text": "ada@example.test", "submit": False, "include_page": True}
    errors = _load("error").examples
    assert [errors[code].status for code in ("password_field", "not_a_text_field", "focus_unreadable")] == [403, 409, 409]
    held = {name: e.body["held"] for name, e in _load("commit_steps").examples.items() if e.body["step"].get("focused")}
    assert held == {
        "type into the focused field": None,
        "type text with a tab and then a space into a focused field": None,
        "type into the focused field and submit": "commit",
    }


def test_the_commit_list_fixture_says_a_typed_tab_is_text_and_holds_nothing():
    """Both hosts insert a typed tab as text and never press the Tab key, so
    a type holds only by submit or a line break, and a tab then a space typed
    into a field runs at once."""
    commit_steps = _load("commit_steps")
    assert (
        "A tab typed in a type step is inserted as text and never presses the Tab key on either host, so a type "
        "holds for a tab, a space or any other text only by submit or a line break."
    ) in commit_steps.description
    for name in (
        "type text with a tab and then a space in a message box",
        "type text with a tab and then a space into a focused field",
    ):
        body = commit_steps.examples[name].body
        assert "\t" in body["step"]["text"], name
        assert body["held"] is None, name


def test_a_focused_type_whose_focus_leaves_the_field_mid_type_answers_stale_element():
    """Both hosts read the focus again before each key and before submit's
    Enter, and stop when it has left the field the type began in: 409
    stale_element, or 403 password_field when it is now on a secret or
    card-named field."""
    sentence = (
        "Before each key, and before the Enter submit adds, the host reads the focus again: when it has left that "
        "field the host stops typing, keeps what it typed, and answers 409 stale_element, or 403 password_field when "
        "the focus is now on a secret, card or password field."
    )
    assert sentence in _load("action").description
    errors = _load("error")
    assert errors.examples["stale_element"].status == 409
    assert (
        "One whose focus leaves that field before the text and its Enter are all typed stops there and answers "
        "stale_element, or password_field when the focus moved onto a secret, card or password field."
    ) in errors.description


def test_the_page_fixture_says_a_frame_left_unread_takes_none_of_frames_read():
    """Both hosts count the frames they read after their refusals, so a
    sign-in or covered frame on-screen first never costs a plain one its read."""
    description = _load("page").description
    assert "or comes after the first frames_read." not in description
    assert (
        "A host reads at most frames_read frames, in the order frames lists them, and a frame it leaves unread for "
        "any of these reasons takes none of them."
    ) in description
    assert "and a host leaves unread a frame it finds the person can't see." in description


def test_the_page_fixture_lets_a_host_list_the_frames_inside_a_frame_it_read():
    """A host that reads a same-origin frame may list the frames inside it
    after the page's own, unread, so a step by position knows a frame lies
    there."""
    description = _load("page").description
    assert "frames lists the page's rendered child frames, on-screen first:" not in description
    assert (
        "frames lists the page's rendered child frames, on-screen first, and a host may list after them, unread, the "
        "frames inside a frame it read."
    ) in description
    assert (
        "Each frame has url (origin and path for http and https, about:blank or about:srcdoc, otherwise the scheme "
        "alone), read, box"
    ) in description


def test_a_frame_s_elements_carry_no_field_value_and_a_select_keeps_its_options():
    """A frame is read for what it shows and offers, never for what the
    person entered or chose there: an embedded form's 'Country' or 'Year of
    birth' choice is the person's. So a frame element carries no value, a
    select's chosen option included, and no checked, while a select keeps its
    options, so the agent can still pick one by position."""
    fixture = _load("page")
    assert "(a select keeps its value and options)" not in fixture.description
    assert (
        "Frame elements are read-only and carry no id and no field value: no value, a select's chosen option "
        "included, and no checked, though a select keeps its options."
    ) in fixture.description
    elements = [
        element for example in fixture.examples.values() if example.kind == "response"
        for frame in example.body.get("frames", []) for element in frame.get("elements", [])
    ]
    assert [element for element in elements if {"id", "value", "checked"} & set(element)] == []
    by_role = {element["role"]: element for element in elements}
    assert by_role["combobox"]["options"] == ["Mexico", "Canada"] and "checkbox" in by_role


#: page.json's definition of a frame's at, which both hosts compute: the
#: scrolls of the frame's containing-block chain, so a frame fixed to the view
#: keeps its at whatever scrolls, and only a frame a sticky element holds
#: stuck to the view moves it by the scroll.
FRAME_AT = (
    "A host sends at with every frame whose box isn't null: the top-left {x, y} of the frame element's content box "
    "(the box that box gives in screenshot pixels) in its document's content coordinates, in CSS pixels rounded "
    "to whole ones. That is the "
    "box's top-left in the viewport plus the scroll offset of each element in the frame element's containing-block "
    "chain, plus its document's scroll unless that chain ends at an element fixed to the view. The chain holds the "
    "elements whose scroll moves it: an element in flow (static, relative or sticky) moves with its parent's "
    "scroll, and an absolute or fixed one with its containing block's as CSS defines it (an absolute one's nearest "
    "positioned ancestor, a fixed one's nearest ancestor with a transform, a filter or the like, else none), and so "
    "on up from each. So no scroll, its document's or an inner column's, changes the at of a frame that scrolls with "
    "the content, or of one fixed to the view. A frame that a sticky element holds stuck to the view keeps its box "
    "as its document scrolls, so its at moves by the scroll."
)


def test_the_page_fixture_places_each_frame_on_its_page_whatever_scrolls():
    """A frame's box is where it is on the screenshot, so the page's scroll
    and an inner column's both move it. at is where the frame element sits in
    its document, so neither does, and it tells a frame that moved on the
    page from one that only scrolled. Only the scrolls that move the frame
    count, those of its containing-block chain, so a frame fixed to the view
    keeps its at too, inside a scrolling column as well, and a frame stuck to
    the view by a sticky element moves it by the scroll. A host sends it with
    every frame it places, in whole CSS pixels, and a frame with no box
    carries none."""
    fixture = _load("page")
    assert "plus the page's scroll plus the scroll offset of every scrolling element it sits in" not in fixture.description
    assert FRAME_AT in fixture.description
    placed = 0
    for name, example in fixture.examples.items():
        for frame in example.body.get("frames", []) if example.kind == "response" else []:
            if frame["box"] is None:
                assert "at" not in frame, (name, frame["url"])
                continue
            placed += 1
            assert set(frame["at"]) == {"x", "y"}, (name, frame["url"])
            assert all(type(frame["at"][axis]) is int for axis in ("x", "y")), (name, frame["url"])
    assert placed == 8
    framed = fixture.examples["a page with a frame"].body
    ats = [{"x": 112, "y": 1500}, {"x": 112, "y": 1720}, {"x": 112, "y": 1780}, {"x": 112, "y": 2100}, None]
    assert [frame.get("at") for frame in framed["frames"]] == ats
    assert [frame.model_dump().get("at") for frame in Page.model_validate(framed).frames] == ats


def test_the_page_model_says_what_the_page_fixture_says_of_its_frames():
    """Page.frames says what page.json says: the page's rendered child frames,
    on-screen first, and after them, unread, the frames inside a frame the
    host read."""
    import inspect

    source = " ".join(line.strip().removeprefix("#:").strip() for line in inspect.getsource(Page).splitlines())
    assert "The page's child frames, on-screen first. Their" not in source
    assert (
        "The page's rendered child frames, on-screen first, and after them a host may list, unread, the frames "
        "inside a frame it read."
    ) in source


#: The README's line on booleans in every file.
README_BOOLEANS = (
    "A boolean field is JSON `true` or `false`, or `null` only where its file gives null a meaning, such as "
    "`changed`; `page.json` says how Anton reads any other value in a page read."
)
#: page.json's sentence on a page read's booleans: a host sends true or
#: false, and anton reads any other value as the answer that hides, holds or
#: refuses the watch.
PAGE_BOOLEANS = (
    "A host sends each boolean field of a page read that it sends, an element's and a frame's included, as JSON "
    "true or false. Anton reads any other value, such as \"false\", 0 or null, as the safe one: truncated, a frame's "
    "truncated and value_hidden as true, a frame's read as false, offscreen as false, so the element or the frame "
    "counts as in view, a frame's secret and unlisted_secret_frame as left out, and a focus_on whose picks is "
    "neither as left out."
)
#: Values a host may send by mistake for a boolean: strings and numbers a
#: lax reader turns into either answer, and null.
MALFORMED_BOOLEANS = ["false", "true", 0, 1, None, "no"]
#: The boolean keys of a page read.
_PAGE_BOOLEAN_KEYS = frozenset({
    "truncated", "value_hidden", "disabled", "offscreen", "in_dialog", "checked", "read", "secret",
    "unlisted_secret_frame", "picks",
})


def test_the_fixtures_say_a_boolean_is_true_or_false_and_how_anton_reads_any_other_value():
    readme = " ".join((FIXTURES / "README.md").read_text().split())
    assert README_BOOLEANS in readme
    assert PAGE_BOOLEANS in _load("page").description

    # Every boolean the page examples send is true or false.
    def booleans(value: object, key: str = "") -> list[tuple[str, object]]:
        if isinstance(value, dict):
            return [found for k, v in value.items() for found in booleans(v, k)]
        if isinstance(value, list):
            return [found for v in value for found in booleans(v, key)]
        return [(key, value)] if key in _PAGE_BOOLEAN_KEYS else []

    for name, example in _load("page").examples.items():
        if example.kind == "response":
            assert all(type(value) is bool for _, value in booleans(example.body)), name


@pytest.mark.parametrize("value", MALFORMED_BOOLEANS)
def test_anton_reads_a_malformed_boolean_of_a_page_read_as_the_safe_value(value):
    """A host that sends "false" or 0 for value_hidden would show a card
    field's value; for truncated, a cut list would read as whole; for a
    frame's read, an unread frame as read. anton reads each such value as
    the safe answer page.json gives, never by its truthiness."""
    body = _load("page").examples["a page with a frame"].body
    element = {**body["elements"][0], "value_hidden": value, "offscreen": value}
    frame = {**body["frames"][0], "read": value, "truncated": value, "offscreen": value, "secret": value}
    page = Page.model_validate({
        **body, "truncated": value, "elements": [element, *body["elements"][1:]],
        "frames": [frame, *body["frames"][1:]], "unlisted_secret_frame": value,
    })
    assert page.truncated is True
    assert page.elements[0].value_hidden is True and page.elements[0].secret
    assert page.elements[0].offscreen is False
    assert (page.frames[0].read, page.frames[0].truncated, page.frames[0].offscreen) == (False, True, False)
    assert page.frames[0].secret is None and page.unlisted_secret_frame is None


def test_the_frame_model_says_which_scrolls_page_json_adds_to_a_frame_s_at():
    """Frame.at says what page.json's FRAME_AT says: the scrolls of the
    frame's containing-block chain, and its document's scroll unless that
    chain ends fixed to the view, so a frame fixed to the view keeps its at
    and a frame stuck to the view by a sticky element moves it."""
    import inspect

    source = " ".join(line.strip().removeprefix("#:").strip() for line in inspect.getsource(Frame).splitlines())
    assert "plus the page's scroll plus the scroll offset of every scrolling element it sits in" not in source
    assert (
        "plus the scroll offset of each element in its containing-block chain, plus its document's scroll unless "
        "that chain ends fixed to the view."
    ) in source
    assert "A frame fixed to the view keeps its at; one a sticky element holds stuck to the view moves it by the scroll." in source


def test_a_watched_hand_over_never_hands_back_by_itself_on_a_page_that_may_be_a_payment():
    """A watched hand-over can reach a payment page after it starts: the
    person ticks the terms box and goes on to a checkout. So a host that
    watches never hands back by itself while its read of the page lists a
    secret field or a frame that may hold one, or says a frame it doesn't
    list may, and the person's Done ends the hand-over there."""
    assert (
        "A host that watches never hands the browser back by itself while its read of the page lists a secret field "
        "or a frame whose secret isn't false (one marked secret, one on a payment_frame_hosts host, or one it "
        "couldn't look into), or carries an unlisted_secret_frame that isn't false; then only Done ends the "
        "hand-over."
    ) in _load("control").description


def test_the_control_fixture_tells_done_by_the_person_from_any_other_agent_record():
    controls = _load("control").examples
    fresh = SessionInfo.model_validate(controls["a session the agent holds"].body).control
    handed = Control.model_validate(controls["handed to the person"].body)
    done = SessionInfo.model_validate(controls["done by the person"].body).control
    assert (handed.holder, handed.by) == ("human", "agent")
    assert handed.watching is False
    # A host that doesn't say it watches isn't taken to watch.
    unsaid = {k: v for k, v in controls["handed to the person"].body.items() if k != "watching"}
    assert Control.model_validate(unsaid).watching is False
    assert Control.model_validate(controls["handed to the person, watching"].body).watching is True
    assert (done.holder, done.by) == ("agent", "person") and done.seq > handed.seq
    assert (fresh.holder, fresh.by) == ("agent", "agent") and fresh.seq < handed.seq
    assert SessionInfo.model_validate(controls["a session before a page loads"].body).url is None


def test_a_project_keeps_at_most_the_pinned_number_of_saved_tabs():
    saved = _load("saved_tabs")
    assert saved.limits == {"saved_tabs_per_project": 100}
    assert "100" in _load("error").examples["too_many_saved_tabs"].body["message"]


def test_a_held_step_reads_what_the_browser_says_it_holds():
    body = _load("error").examples["approval_required"].body
    assert set(body["held"]) == set(HeldStep.model_fields)
    held = ErrorBody.model_validate(body).held
    assert held == HeldStep(kind="commit", action="click", names=["Pay $42.00"], url="https://shop.example.test/cart")


def _held(example: ContractExample) -> str | None:
    body = example.body
    element = Element.model_validate({"id": 7, **body["element"]}) if body["element"] is not None else None
    return browser_tool._classify(body["step"], url=body["url"], requested=body.get("requested"), element=element)


@pytest.mark.parametrize("name", sorted(_load("commit_steps").examples))
def test_the_commit_list_holds_what_the_fixture_says(name):
    example = _load("commit_steps").examples[name]
    assert example.kind == "classification"
    assert _held(example) == example.body["held"], name


def test_the_commit_list_covers_every_word_and_both_holds():
    held = [e.body["held"] for e in _load("commit_steps").examples.values()]
    assert {"commit", "position", None} <= set(held)
    names = " ".join(
        (e.body["element"] or {}).get("name", "") for e in _load("commit_steps").examples.values() if e.body["held"] == "commit"
    ).lower()
    for word in browser_tool.COMMIT_WORDS:
        assert word in names, word


# ── requests ───────────────────────────────────────────────────────────────


class _Recorder:
    """A host that records each request and answers with any fixture answer
    the client can read, so every client call completes. ``page`` names the
    page example it reads back."""

    def __init__(self, page: str = "a page with no check"):
        self.sent: list[tuple[str, str, dict | None]] = []
        self.page = page

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path.removeprefix("/browser")
        self.sent.append((request.method, path, body))
        answers = {
            ("POST", f"/sessions/{PROFILE}/control"): _load("control").examples["handed to the person"].body,
            ("GET", f"/sessions/{PROFILE}"): _load("control").examples["a session the agent holds"].body,
            ("POST", f"/sessions/{PROFILE}/tabs"): _load("tabs").examples["the opened tab"].body,
            ("GET", f"/sessions/{PROFILE}/tabs"): _load("tabs").examples["the open tabs"].body,
            ("POST", f"/sessions/{PROFILE}/tabs/t2/activate"): _load("tabs").examples["the activated tab"].body,
            ("POST", f"/sessions/{PROFILE}/sites"): _load("sites").examples["the noted site"].body,
            ("GET", f"/sessions/{PROFILE}/sites"): _load("sites").examples["the sites on record"].body,
            ("POST", "/saved-tabs"): _load("saved_tabs").examples["the saved tab"].body,
            ("GET", "/saved-tabs"): _load("saved_tabs").examples["the project's saved tabs"].body,
            ("GET", f"/sessions/{PROFILE}/page"): _load("page").examples[self.page].body,
            ("POST", f"/sessions/{PROFILE}/action"): _load("action").examples["the answer with the page after"].body,
        }
        answer = answers.get((request.method, path), {"ok": True})
        return httpx.Response(200, json=answer, headers={"x-image-width": "1024", "x-image-height": "640"})


async def _k():
    return "k"


def _client(recorder: _Recorder) -> BrowserClient:
    return BrowserClient(
        base_url=ROUTER, credential=_k, trust_env=True, first_call_timeout_s=45.0,
        http=httpx.AsyncClient(transport=httpx.MockTransport(recorder.handler)),
    )


async def _every_client_call(client: BrowserClient) -> None:
    await client.open_session(session_id=PROFILE, url="https://shop.example.test/")
    await client.page(session_id=PROFILE)
    await client.act(session_id=PROFILE, step={"action": "click", "element": 7, "include_page": True})
    await client.screenshot(session_id=PROFILE)
    await client.sites(session_id=PROFILE)
    await client.note_site(session_id=PROFILE, site="github.com", account_hint="ada")
    await client.control(session_id=PROFILE)
    await client.hand_to_person(session_id=PROFILE, reason="Please sign in to Example Shop")
    await client.tabs(session_id=PROFILE)
    await client.new_tab(session_id=PROFILE, url="https://docs.example.test/")
    await client.activate_tab(session_id=PROFILE, tab_id="t2")
    await client.close_tab(session_id=PROFILE, tab_id="t2")
    await client.saved_tabs(project=PROJECT)
    await client.save_tab(project=PROJECT, name="Q3 pipeline report", url="https://crm.example.test/reports/q3", notes="start here")
    await client.delete_saved_tab(project=PROJECT, name="Q3 pipeline report")
    await client.close_session(session_id=PROFILE)


#: The client call (or, for steps, the tool's step body) that sends each
#: request example. Every request example the hosts accept is here.
REQUESTS = {
    ("sessions", "open a session"): lambda c: c.open_session(session_id=PROFILE, url="https://shop.example.test/"),
    ("control", "hand to the person"): lambda c: c.hand_to_person(session_id=PROFILE, reason="Please sign in to Example Shop"),
    ("control", "hand to the person, waiting for a box they check"): lambda c: c.hand_to_person(
        session_id=PROFILE, reason="Check the unaccompanied-minor policy box", wait_for=WaitFor(element=12, state="checked"),
    ),
    ("control", "hand to the person, waiting for the page to change"): lambda c: c.hand_to_person(
        session_id=PROFILE, reason="Please sign in to Example Shop", wait_for=WaitFor(page="changes"),
    ),
    ("tabs", "open a tab"): lambda c: c.new_tab(session_id=PROFILE, url="https://docs.example.test/"),
    ("sites", "note a site"): lambda c: c.note_site(session_id=PROFILE, site="github.com", account_hint="ada"),
    ("saved_tabs", "save a tab"): lambda c: c.save_tab(
        project=PROJECT, name="Q3 pipeline report", url="https://crm.example.test/reports/q3", notes="start here",
    ),
}
#: The step the model writes for each action request example.
STEPS = {
    "click an element": {"action": "click", "element": 7},
    "type and submit": {"action": "type", "element": 1, "text": "MacBook Air", "submit": True},
    "click at a point on the screenshot": {"action": "click", "x": 412, "y": 230},
    "press Enter in an element": {"action": "press", "key": "Enter", "element": 2},
    "drag from an element to a point": {"action": "drag", "from": {"element": 5}, "to": {"x": 600, "y": 300}},
    "type into the focused field": {"action": "type", "focused": True, "text": "ada@example.test"},
}
#: The step the model writes for each action request example the tool's gate
#: sends to the desktop app's browser once the person approves its card, on
#: the page with a frame.
APPROVED_IN_APP_STEPS = {
    "click at a point the person approved as one step that may land in a frame": {"action": "click", "x": 200, "y": 350},
}


async def _approved_in_app(step: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The body the gate sends to the desktop app's browser when the person
    approves the step's card, on a page that holds still while the card
    waits: the gate reads it again after a card for a point in a frame."""
    async def approve(*args, **kwargs):
        return None

    monkeypatch.setattr(browser_tool, "ask_approval_card", approve)
    session = SimpleNamespace(_browser_config=BrowserConfig(base_url="http://127.0.0.1:51234", profile=PROFILE, token="k"))
    state = browser_tool._BrowserState(client=_client(_Recorder(page="a page with a frame")), session_id=PROFILE)
    page = Page.model_validate(_load("page").examples["a page with a frame"].body)
    return await browser_tool._gate(session, state=state, body=browser_tool._step_body({"step": step}), page=page, risky=False)


@pytest.mark.parametrize(("reason", "sent"), [
    ("a" * 299 + "\U0001F600", "a" * 299),
    ("\U0001F600" * 150, "\U0001F600" * 150),
    ("a" * 300 + "b", "a" * 300),
])
async def test_the_hand_over_reason_fits_the_hosts_utf16_limit(reason, sent):
    """The hosts count the reason in UTF-16 units and answer a longer one
    400, so an emoji counts 2 and the cut never splits one."""
    recorder = _Recorder()
    await _client(recorder).hand_to_person(session_id=PROFILE, reason=reason)
    body = recorder.sent[0][2]
    assert body["reason"] == sent
    assert len(body["reason"].encode("utf-16-le")) // 2 <= client_module.REASON_UNITS


def test_every_accepted_request_is_one_the_client_sends(monkeypatch):
    accepted = {(f, n) for f, n, e in _examples("request") if not e.refused}
    assert accepted == set(REQUESTS) | {("action", n) for n in [*STEPS, *APPROVED_IN_APP_STEPS]}
    for (file, name), call in REQUESTS.items():
        recorder = _Recorder()
        asyncio.run(call(_client(recorder)))
        assert recorder.sent[-1][2] == _load(file).examples[name].body, name
    for name, step in STEPS.items():
        assert browser_tool._step_body({"step": step}) == _load("action").examples[name].body, name
    for name, step in APPROVED_IN_APP_STEPS.items():
        assert asyncio.run(_approved_in_app(step, monkeypatch)) == _load("action").examples[name].body, name


#: The focused types and presses both hosts answer 400 bad_request, each
#: for one field the accepted focused type lacks or has otherwise.
REFUSED_STEPS = {
    "a focused type that names an element": {"element": 1},
    "a focused type at a point": {"x": 200, "y": 350, "coords": "screenshot"},
    "a focused type that clears the field first": {"clear": True},
    "a type with focused false": {"focused": False, "element": 1},
}


def test_the_action_fixture_names_the_focused_steps_both_hosts_refuse_and_the_tool_never_sends():
    """A focused type types at the caret of whatever has the focus, so it
    names no element or point and clears nothing; focused is true or absent,
    and only a type step carries it. Both hosts answer each of these 400
    bad_request, and the tool refuses each step before it sends it."""
    actions = _load("action")
    refused = {name: e for name, e in actions.examples.items() if e.refused}
    assert set(refused) == {*REFUSED_STEPS, "a press with focused"}
    accepted = actions.examples["type into the focused field"].body
    for name, change in REFUSED_STEPS.items():
        assert refused[name].where == "POST /sessions/{id}/action" and refused[name].kind == "request"
        assert refused[name].body == {**accepted, **change}, name
    press = {"action": "press", "focused": True, "key": "a", "include_page": True}
    assert refused["a press with focused"].body == press
    assert (
        "A type with focused true that also names an element or a point, or clear other than false, a type with "
        "focused other than true, and focused on any other action are refused with 400 bad_request."
    ) in actions.description
    for example in refused.values():
        step = {k: v for k, v in example.body.items() if k not in ("include_page", "coords")}
        with pytest.raises(ValueError):
            browser_tool._step_body({"step": step})


def test_every_wait_for_the_hosts_take_reads_as_the_model_the_client_sends():
    waits = [e.body["wait_for"] for _, _, e in _examples("request") if "wait_for" in e.body]
    assert len(waits) == 2
    for body in waits:
        assert WaitFor.model_validate(body, strict=True).model_dump(exclude_none=True) == body


@pytest.mark.parametrize("body", [
    {"element": 12}, {"state": "checked"}, {"element": 12, "state": "checked", "page": "changes"}, {"page": "loads"},
    {"element": 12, "state": "checked", "value": "x"}, {},
])
def test_a_wait_for_is_one_element_and_its_state_or_the_page_and_never_a_value(body):
    with pytest.raises(ValidationError):
        WaitFor.model_validate(body)


def test_the_client_never_sends_a_refused_request():
    refused = [e.body for _, _, e in _examples("request") if e.refused]
    assert [e.body for e in _load("control").examples.values() if e.refused] == [{"holder": "agent", "reason": ""}]
    assert {b.get("action") for b in refused} == {None, "type", "press"}
    recorder = _Recorder()
    asyncio.run(_every_client_call(_client(recorder)))
    assert len(recorder.sent) == 16
    sent = [body for _, _, body in recorder.sent]
    for body in refused:
        assert body not in sent
    assert not any(isinstance(b, dict) and b.get("holder") == "agent" for b in sent)


# ── errors ─────────────────────────────────────────────────────────────────

#: The reason the tool answers each host error with. Each refusal has its
#: own, so none reads as a bad credential unless it is one.
ERROR_REASONS = {
    "unauthorized": "browser_unauthorized",
    "unscoped": "browser_unscoped",
    "not_entitled": "browser_not_entitled",
    "person_only": "browser_person_only",
    "password_field": "browser_secret_field",
    "bad_request": "browser_bad_input",
    "tab_not_found": "browser_error",
    "tab_limit": "browser_error",
    "human_in_control": "browser_human_in_control",
    "stale_element": "browser_stale_element",
    "page_blocked": "browser_page_blocked",
    "page_busy": "browser_page_blocked",
    "daily_limit": "browser_daily_limit",
    "browser_unavailable": "browser_unreachable",
    "entitlements_unavailable": "browser_entitlements_unavailable",
    "out_of_scope": "browser_out_of_scope",
    "forbidden": "browser_forbidden",
    "at_capacity": "browser_at_capacity",
    "approval_required": "browser_step_not_approved",
    "too_many_saved_tabs": "browser_error",
    "browser_starting": "browser_unreachable",
    "too_many_requests": "browser_at_capacity",
    "not_a_text_field": "browser_bad_input",
    "focus_unreadable": "browser_bad_input",
}


def test_every_error_body_is_named_by_its_code_and_mapped():
    errors = _load("error").examples
    assert set(errors) == set(ERROR_REASONS)
    for name, example in errors.items():
        assert example.kind == "response" and example.status >= 400
        assert example.body["error"] == name and example.body["message"]


@pytest.mark.parametrize("code", sorted(ERROR_REASONS))
async def test_each_host_error_reaches_the_model_with_its_own_reason(code, monkeypatch):
    monkeypatch.setattr(client_module, "BUSY_RETRY_S", (0.0, 0.0, 0.0))
    example = _load("error").examples[code]
    client = BrowserClient(
        base_url=ROUTER, credential=_k, trust_env=True, first_call_timeout_s=45.0,
        http=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(example.status, json=example.body))),
    )
    with pytest.raises(BrowserError) as raised:
        await client.page(session_id=PROFILE)
    assert (raised.value.status, raised.value.code, raised.value.message) == (example.status, code, example.body["message"])

    session = SimpleNamespace(
        _browser_config=BrowserConfig(base_url=ROUTER, profile=PROFILE),
        _browser_state=browser_tool._BrowserState(client=client, session_id=PROFILE),
    )
    result = await browser_tool.handle_browser(session, {"action": "page"})
    assert result.ok is False and result.reason == ERROR_REASONS[code]
    if code not in ("unauthorized",):
        assert "reconnect MindsHub" not in result.content


# ── the session line and the browser block ─────────────────────────────────


def test_the_session_line_is_what_the_cloud_turn_writes():
    from anton.cloud_turn.__main__ import stream_turn
    from anton.core.llm.provider import StreamBrowserSession

    (example,) = _load("session_event").examples.values()

    class _Session:
        async def turn_stream(self, user_input, **kwargs):
            yield StreamBrowserSession(session_id=example.body["session_id"])

        def close(self):
            pass

    lines: list[dict] = []
    request = json.dumps({"protocol_version": 1, "conversation_id": "c", "input": "hi"})
    asyncio.run(stream_turn(request, lines.append, session_builder=lambda r: _Session()))
    assert [line for line in lines if line.get("kind") == "browser"] == [example.body]


@pytest.mark.parametrize(
    "name,example", [(n, e) for _, n, e in _examples("turn_block")], ids=lambda v: v if isinstance(v, str) else "",
)
def test_turn_blocks_read_back_as_the_block_written(name, example):
    config = BrowserConfig.from_dict(example.body)
    if example.refused:
        assert config is None, name
        return
    assert config is not None and config.to_dict() == example.body


@pytest.mark.parametrize(
    "name,example", [(n, e) for _, n, e in _examples("constructor")], ids=lambda v: v if isinstance(v, str) else "",
)
def test_constructor_arguments_build_only_the_two_forms(name, example):
    if example.refused:
        with pytest.raises(ValidationError):
            BrowserConfig(**example.body)
        return
    config = BrowserConfig(**example.body)
    assert config.in_app and "launch-key-example" not in repr(config)
    assert BrowserConfig.from_dict(example.body) is None
    with pytest.raises(ValueError):
        config.to_dict()
