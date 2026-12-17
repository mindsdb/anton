"""The browser API's answers as typed models.

Both hosts (the MindsHub browser router and the Cowork desktop app's own
browser) answer the same routes with these shapes. The JSON files in
``tests/fixtures/browser_contract`` pin them, and both hosts' tests keep
copies of those files. A field a host leaves out that has no default here
makes the answer unreadable, and the client reports that as ``bad_response``.
Fields a host adds that are not listed here are ignored.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)


class _Answer(BaseModel):
    model_config = ConfigDict(frozen=True)


def _unreadable_as(safe: object) -> WrapValidator:
    """Reads a field's value, or ``safe`` when this model can't read it, so
    one unreadable field doesn't make the whole answer unreadable."""

    def read(value: object, handler: ValidatorFunctionWrapHandler) -> object:
        try:
            return handler(value)
        except ValidationError:
            return safe

    return WrapValidator(read)


#: A host's answer to whether it found a secret: true or false once it
#: looked, None when it couldn't look. Anything else, such as 0 or "false",
#: reads as None too, never as false, so a malformed answer can't keep a
#: watch that only a finished look allows.
_Looked = Annotated[StrictBool | None, _unreadable_as(None)]
#: A page read's boolean, which a host sends as true or false. Any other
#: value, such as "false", 0 or null, reads as the safe answer page.json
#: gives, never by its truthiness: True where true hides a value or says a
#: list is cut, False where false keeps a frame unread or counts a node in
#: view.
_TrueUnlessFalse = Annotated[StrictBool, _unreadable_as(True)]
_FalseUnlessTrue = Annotated[StrictBool, _unreadable_as(False)]


class Challenge(_Answer):
    """A frame on the page that asks the person to prove they're human.

    Hosts list only frames the person can see (a non-empty box in the
    viewport, not hidden), so an invisible reCAPTCHA or Turnstile on a
    sign-in form never triggers a hand-over.
    """

    #: The frame's host, e.g. ``challenges.cloudflare.com``.
    host: str
    #: ``cloudflare``, ``recaptcha``, ``hcaptcha``, or another word for a check
    #: the host recognized by its frame but has no name for.
    kind: str


class _ElementFields(_Answer):
    """What an element of the page and an element inside a frame share:
    everything but the number a step names it by and what the field holds."""

    role: str
    name: str
    #: The host withheld this field's value because it is secret (a password,
    #: a one-time code, a card number the host takes for a payment card's). The
    #: agent must never type into it. A value that isn't true or false reads
    #: as true (``_TrueUnlessFalse``).
    value_hidden: _TrueUnlessFalse = False
    type: str = ""
    disabled: bool = False
    #: Out of view; a value that isn't true or false reads as in view.
    offscreen: _FalseUnlessTrue = False
    options: list[str] = []
    #: The names of the containers around it, innermost last ("Select dates ›
    #: November 2026"): what tells apart elements that share a name.
    context: str = ""
    #: Inside an open dialog, which is what a step on that page is about.
    in_dialog: bool = False

    @property
    def secret(self) -> bool:
        """A field only the person may fill."""
        return self.type == "password" or self.value_hidden


class Element(_ElementFields):
    """One numbered element of a page, as the agent reads and acts on it."""

    id: int
    value: str | None = None
    #: Sent for a checkbox, a radio and a switch alone.
    checked: bool | None = None


class FrameElement(_ElementFields):
    """An element inside a child frame. It has no number, so a step reaches
    it only by position, and a focused type (``FocusedType``) the field a
    click there left the focus in. It carries no field value: no value, a
    select's chosen option included, and no checked, though a select keeps
    its options. A host that still sends them is read without them, so a
    frame's form never shows the model what the person entered or picked
    there."""


class FrameBox(_Answer):
    """A frame's content box in the latest screenshot's pixels."""

    x: int
    y: int
    width: int
    height: int


class PagePoint(_Answer):
    """A point in a document's content coordinates, in whole CSS pixels."""

    x: int
    y: int


class Frame(_Answer):
    """A rendered child frame of the page, or a frame inside a frame the host
    read, listed unread after them (``Page.frames``). Hosts read a frame's
    elements and text only when it is safe to (``read``): never a human
    check, a payment, consent or sign-in frame, or one that holds a secret
    field."""

    #: Origin and path for http and https, ``about:blank`` or ``about:srcdoc``,
    #: otherwise the scheme alone.
    url: str
    #: A value that isn't true or false reads as unread (``_FalseUnlessTrue``).
    read: _FalseUnlessTrue = False
    #: None when the host can't place the frame on the screenshot.
    box: FrameBox | None = None
    #: The top-left of the frame element's content box in its document, in
    #: whole CSS pixels: its top-left in the viewport plus the scroll offset
    #: of each element in its containing-block chain, plus its document's
    #: scroll unless that chain ends fixed to the view. So no scroll, the
    #: page's or an inner column's, moves a frame that scrolls with the
    #: content. A frame fixed to the view keeps its at; one a sticky element
    #: holds stuck to the view moves it by the scroll. Both hosts send it with
    #: every frame that has a box; None for a frame with no box, and from a
    #: host that predates it.
    at: PagePoint | None = None
    #: Out of view; a value that isn't true or false reads as in view.
    offscreen: _FalseUnlessTrue = False
    #: True when the host found that this frame, read or not, or a frame
    #: inside it is on a payment_frame_hosts host or holds a secret,
    #: card-named or sign-in field: a card field on the shop's own host, say,
    #: which anton can't tell from an ad's frame by its address. False when
    #: the host looked into this frame and each frame inside it within
    #: frames_phase_ms and found neither; a frame whose page is still loading
    #: holds no field yet, so the address its element names decides. None
    #: when it couldn't look in that time, or predates it, and for a value
    #: that isn't true or false (``_Looked``). A watched hand-over reads the
    #: page again and drops its watch when either read lists a frame whose
    #: secret isn't False (tool.py ``_refuse_a_watch_on``, which
    #: ``_wait_for`` runs on the model's read and ``_still_waits`` on the new
    #: one).
    secret: _Looked = None
    elements: list[FrameElement] = []
    text: str = ""
    #: A value that isn't true or false reads as cut (``_TrueUnlessFalse``).
    truncated: _TrueUnlessFalse = False


class Scroll(_Answer):
    y: int
    height: int
    viewport: int


class FocusOnElement(_Answer):
    """The focused node is element ``element`` of ``Page.elements``."""

    kind: Literal["element"]
    element: int


class FocusOnFrame(_Answer):
    """The focus is inside ``Page.frames[frame]``: anywhere in it when the
    host didn't read that frame, and on a node of its own page when it did.
    None when ``frames`` doesn't list the frame that holds it, such as one
    inside a frame the host read."""

    kind: Literal["frame"]
    frame: int | None


class FocusOnUnlisted(_Answer):
    """A node of the page's own document, its shadow roots included, that
    ``elements`` doesn't list (one past the cap, a canvas, a scroll pane)."""

    kind: Literal["unlisted"]
    #: Whether the node's arrow keys pick: true for a radio, an option, a
    #: select, a listbox or a combobox, or a node whose aria-activedescendant
    #: names a radio or an option; false for a canvas, a scroll pane, a link
    #: or a field. A host that can't tell sends true, and one that predates
    #: it sends none, which reads as true. A value that isn't true or false,
    #: such as 0 or "false", makes ``Page.focus_on`` unreadable, so the
    #: page-wide hold applies rather than a key that may pick running at once.
    picks: StrictBool = True


class FocusOnNone(_Answer):
    """Nothing has the focus: the page's body, its root element or no node."""

    kind: Literal["none"]


#: What holds the focus, ``Page.focus_on``: one of its kinds.
FocusOn = Annotated[FocusOnElement | FocusOnFrame | FocusOnUnlisted | FocusOnNone, Field(discriminator="kind")]


class Page(_Answer):
    """``GET /sessions/{id}/page``: the active tab as numbered elements and text."""

    url: str
    title: str
    elements: list[Element]
    text: str = ""
    #: A value that isn't true or false reads as cut (``_TrueUnlessFalse``).
    truncated: _TrueUnlessFalse = False
    scroll: Scroll | None = None
    #: An opaque token naming the focused node, the deepest one through the
    #: frames the host can read; when the focus is inside a frame it can't
    #: read (a payment frame, another site's frame inside another site's, a
    #: frame past its depth cap), the token names that frame's element. Equal
    #: tokens are the same node. The desktop app's browser sends it, and
    #: leaves it out only when nothing has the focus or it can't read the
    #: page at all; the router's pod, which reads the focus again when a step
    #: runs, leaves it out.
    focus: str | None = None
    #: What holds the focus (``FocusOn``), followed through shadow roots and
    #: into the frames the host reads, as ``focus`` is. Both hosts send it
    #: with every page read and the page after a step. None when the host
    #: couldn't read the focus in time or predates it, and for a value this
    #: model can't read, such as a kind a later host adds, rather than making
    #: the page unreadable: the tool then holds a key at the focus by every
    #: control the page and its frames list or may hold (tool.py
    #: ``_key_picks``), and checks the focus after an approval by ``focus``
    #: and the frames alone (``_moved_focus``).
    focus_on: Annotated[FocusOn | None, _unreadable_as(None)] = None
    #: Check frames the person can see; the router's pod always sends it (empty
    #: when there are none) and leaves out invisible checks. None from a host
    #: that doesn't say.
    challenges: list[Challenge] | None = None
    #: The page's rendered child frames, on-screen first, and after them a
    #: host may list, unread, the frames inside a frame it read. Their
    #: elements never carry a number, so nothing a step names by number is
    #: inside one. Both hosts always send it (empty when there are none);
    #: None from a host that predates it, which hasn't said where its frames
    #: are, so a hand-over keeps no watch on a read without it (tool.py
    #: ``_refuse_a_watch_on``).
    frames: list[Frame] | None = None
    #: For the page's child frames that ``frames`` leaves out because they
    #: aren't drawn, such as a card option's frame inside a display: none
    #: payment option. True when one of them sits inside a form element and
    #: it, or a frame inside it, is on a payment_frame_hosts host or holds a
    #: secret, card-named or sign-in field. False when the host looked into
    #: each of them inside a form within frames_phase_ms and found neither, a
    #: page with none included. None when it couldn't look in that time, or
    #: predates it, and for a value that isn't true or false (``_Looked``).
    #: A hand-over keeps no watch when either read's isn't False (tool.py
    #: ``_refuse_a_watch_on``).
    unlisted_secret_frame: _Looked = None


class ActionResult(_Answer):
    """``POST /sessions/{id}/action``; ``page`` is the page after the step,
    when the request asked for it."""

    ok: bool
    url: str
    #: Whether the step changed what the page shows; None when the host can't
    #: tell (a frame, canvas or media element, a hover, a wait) or doesn't say.
    changed: bool | None = None
    page: Page | None = None
    #: The person took the browser over during the step and the step still
    #: ran: the Take over came past its last check, or, on the router's
    #: browser, they handed back before its next one. The host cut short
    #: what was left of it at the Take over (its wait, its pause after its
    #: last input, its settle, its page load or the read of the page after
    #: it): a wait waited less than it asked, and what the step started may
    #: not show yet. It comes with no page and changed None, also when the
    #: person handed back before the answer. False from a host that doesn't
    #: say.
    taken_over: bool = False


class Control(_Answer):
    """Who holds the browser.

    ``seq`` rises by one with every change. ``by`` says who made the change:
    the agent hands the browser to the person (``holder`` human, ``by``
    agent), and only the person hands it back, with Done in the browser
    (``holder`` agent, ``by`` person), or a host that watches does it for
    them (``watching``). A host refuses an API request for ``holder`` agent
    with 403 ``person_only``.
    """

    holder: Literal["agent", "human"]
    reason: str
    #: Epoch milliseconds of the last change.
    since: int
    seq: int
    by: Literal["agent", "person"]
    #: The host watches for what the hand-over waits for (``WaitFor``) and
    #: hands the browser back by itself, as the person's Done, once it
    #: happened. False from a host that doesn't say: only Done ends that
    #: hand-over.
    watching: bool = False


class WaitFor(BaseModel):
    """What a hand-over waits for, ``wait_for`` in ``POST
    /sessions/{id}/control``: one element checked or filled (``element`` and
    ``state``), or the page changing (``page``). It never carries a value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    element: int | None = None
    state: Literal["checked", "filled"] | None = None
    page: Literal["changes"] | None = None

    @model_validator(mode="after")
    def _element_and_state_or_page(self) -> WaitFor:
        on_element = self.element is not None and self.state is not None and self.page is None
        on_page = self.page is not None and self.element is None and self.state is None
        if not (on_element or on_page):
            raise ValueError('wait_for is {"element": N, "state": "checked" or "filled"} or {"page": "changes"}')
        return self


class SessionInfo(_Answer):
    """``GET /sessions/{id}``, which answers even while the person holds control."""

    session_id: str
    control: Control
    #: The active tab's address; null before a page loads.
    url: str | None = None
    #: People watching it now: the router's viewers; None from a host that doesn't say.
    viewers: int | None = None
    #: The most tabs the agent may open for this task; None from a host that has no limit.
    max_tabs: int | None = None
    #: Tabs a recycled session noted, which reopen only when asked for.
    parked_tabs: list["ParkedTab"] = []


class ParkedTab(_Answer):
    url: str
    title: str = ""


class Tab(_Answer):
    id: str
    url: str
    title: str
    active: bool


class Site(_Answer):
    """A site the person signed in to in this browser, as the browser records it."""

    site: str
    account_hint: str = ""
    noted_at: str = ""
    cookies_present: bool = False
    cookies_expire_at: str | None = None


class SavedTab(_Answer):
    """A page saved to a project's tabs."""

    name: str
    url: str
    notes: str = ""
    saved_at: str = ""


class HeldStep(_Answer):
    """What a held step's approval will run, from the browser's own read of the
    page in the read that would run it: the hold, the step's action, the names
    of the elements that make it a commit (none for a hold by position) and
    the page address it is bound to."""

    kind: Literal["commit", "position"]
    action: str
    names: list[str] = []
    url: str


class FocusedType(BaseModel):
    """A type step into the field that has the focus, a frame's field
    included: no element and no point, since a frame's fields have no number.
    Both hosts type it only when the focus is on a text entry that isn't
    secret, and otherwise type nothing and refuse it (403 password_field, 409
    not_a_text_field, 409 focus_unreadable). It types at the caret, as keys
    do, and clears nothing first. ``submit`` presses Enter after the text; it
    is always sent, so both hosts read one shape."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    action: Literal["type"]
    focused: Literal[True]
    text: str
    submit: bool = False


class StepKey(BaseModel):
    """A step as the tool compares two of them: its own fields with their
    defaults dropped, and nothing the request adds (the page it asks back for,
    the point's scale, an approval's id), so a resend that names a default
    ("button": "left") is the same step."""

    model_config = ConfigDict(extra="allow")

    action: str
    button: str = "left"
    clicks: int = 1
    submit: bool = False
    clear: bool = False
    include_page: bool | None = Field(default=None, exclude=True)
    coords: str | None = Field(default=None, exclude=True)
    pending_id: str | None = Field(default=None, exclude=True)

    def key(self) -> str:
        return json.dumps(self.model_dump(exclude_defaults=True), sort_keys=True, default=str)


class ErrorBody(_Answer):
    """Every non-2xx answer: ``{"error": <code>, "message": <text>}``.

    ``approval_required`` adds the held step's ``pending_id``, the Unix time
    its approval lapses, ``expires_at``, and what the approval will run,
    ``held``."""

    error: str
    message: str = ""
    pending_id: str | None = None
    expires_at: int | None = None
    #: A held step stays held whatever its description says: an unreadable
    #: one makes the card fall back to the tool's own read, not the refusal
    #: unreadable.
    held: Annotated[HeldStep | None, _unreadable_as(None)] = None


class TabsAnswer(_Answer):
    tabs: list[Tab]


class TabAnswer(_Answer):
    tab: Tab


class SitesAnswer(_Answer):
    sites: list[Site]


class SiteAnswer(_Answer):
    site: Site


class SavedTabsAnswer(_Answer):
    tabs: list[SavedTab]


class SavedTabAnswer(_Answer):
    tab: SavedTab
