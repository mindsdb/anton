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
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)


class _Answer(BaseModel):
    model_config = ConfigDict(frozen=True)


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


class Cell(_Answer):
    """Where an element sits in one of the page's grids (``Page.grids``)."""

    grid: int
    row: int
    col: int


class Grid(_Answer):
    """A grid of cells on the page, such as a date picker's month."""

    id: int
    label: str = ""
    #: The header row's text, one per column ("Mo", "Tu", ...).
    columns: list[str] = []


class SliderRange(_Answer):
    """A slider's position on its own scale: ``now`` between ``min`` and ``max``."""

    now: float
    min: float
    max: float


class CardPlace(_Answer):
    """Which card an element is in: item ``item`` of card group ``group``
    (``Page.cards``)."""

    group: int
    item: int


class Section(_Answer):
    """A part of the page under one heading (an ``h2``, a form's legend), or
    a landmark such as the sidebar when no heading comes before it."""

    id: int
    title: str = ""
    #: Where its heading starts, in CSS pixels from the top of the viewport;
    #: negative above it.
    y: int = 0


class CardGroup(_Answer):
    """Blocks of the same make repeated side by side, such as a results
    list's hotels."""

    group: int
    #: Each card's title, in page order.
    titles: list[str] = []
    #: The section the cards are in.
    section: int | None = None


class Box(_Answer):
    """An element's or a dialog's box, in CSS pixels relative to the viewport."""

    x: float
    y: float
    width: float
    height: float


class Element(_Answer):
    """One numbered element of a page, as the agent reads and acts on it."""

    id: int
    role: str
    name: str
    value: str | None = None
    #: The host withheld this field's value because it is secret (a password,
    #: a one-time code, a card number). The agent must never type into it.
    value_hidden: bool = False
    #: A text field's picks shown beside it, in a field that takes several
    #: values: what is typed there is added to them.
    chosen: list[str] = []
    type: str = ""
    checked: bool | None = None
    disabled: bool = False
    offscreen: bool = False
    options: list[str] = []
    #: The names of the containers around it, innermost last ("Select dates ›
    #: November 2026"): what tells apart elements that share a name.
    context: str = ""
    #: Inside an open dialog, which is what a step on that page is about.
    in_dialog: bool = False
    #: Inside the page's own ``dialog``, or a dialog opened over it (a date
    #: popover): an element of a dialog opened before it has ``in_dialog`` only.
    #: False from a host that doesn't say.
    in_window: bool = False
    #: The focus is on it: what typing would go into now. False from a host
    #: that doesn't say.
    focused: bool = False
    #: A slider's scale; ``value`` is what the site says it shows ("3h 0m").
    range: SliderRange | None = None
    #: The text it shows, when that differs from its name: a date picker's
    #: day is named "Monday, 4 January 2027" and shows "4".
    text: str = ""
    #: Its place in a grid, which the model reads drawn as a grid.
    cell: Cell | None = None
    #: Where its box starts, in CSS pixels from the top of the viewport;
    #: negative above it. None from a host that doesn't say.
    y: int | None = None
    #: The section it is in (``Page.sections``).
    section: int | None = None
    card: CardPlace | None = None
    #: Its box in viewport coordinates, sent for elements on screen only.
    #: None from a host that doesn't say.
    box: Box | None = None
    #: Where a plain link goes: an http(s) address of another document, on a
    #: link the page gives no click handler of its own. None from a host that
    #: doesn't say, and for every other element.
    href: str | None = None
    #: It opens or closes a menu, a dialog or a section in the page. None from
    #: a host that doesn't say.
    opens: bool | None = None
    #: A text field in a form with a submit button, so typing alone sends
    #: nothing. None from a host that doesn't say.
    in_form: bool | None = None
    #: A text field where Enter only searches. None from a host that doesn't
    #: say.
    searches: bool | None = None
    #: The form a control belongs to, when that form has a submit button: two
    #: controls with one number are in the same form. Numbers count anew on
    #: each page read, so one says nothing about another read. None from a
    #: host that doesn't say.
    form: int | None = None

    @property
    def secret(self) -> bool:
        """A field only the person may fill."""
        return self.type == "password" or self.value_hidden


class Dialog(_Answer):
    """The open dialog a page is about: the innermost one that holds the
    focus, or else the last one open in document order."""

    title: str = ""
    #: Its box in viewport coordinates.
    box: Box | None = None
    #: ``aria-modal="true"`` or an open modal ``<dialog>``: the page behind
    #: it cannot be used until it closes.
    modal: bool = False


class Scroll(_Answer):
    y: int
    height: int
    viewport: int


class Page(_Answer):
    """``GET /sessions/{id}/page``: the active tab as numbered elements and text."""

    url: str
    title: str
    elements: list[Element]
    text: str = ""
    truncated: bool = False
    scroll: Scroll | None = None
    #: Check frames the person can see; the router's pod always sends it (empty
    #: when there are none) and leaves out invisible checks. None from a host
    #: that doesn't say.
    challenges: list[Challenge] | None = None
    grids: list[Grid] = []
    sections: list[Section] = []
    cards: list[CardGroup] = []
    #: The browser stopped the page's loading so a read could run: parts may be missing.
    stopped: bool = False
    #: The open dialog, None when there is none or from a host that doesn't say.
    dialog: Dialog | None = None


class SliderStop(_Answer):
    """A stop on a slider's scale, with what the slider shows there when the
    host read it."""

    value: float
    text: str = ""


class ActionResult(_Answer):
    """``POST /sessions/{id}/action``; ``page`` is the page after the step,
    when the request asked for it. ``other_stop``, after a select that left a
    slider beside the value asked: the stop on the value's other side next to
    the handle's, when the host read it."""

    ok: bool
    url: str
    page: Page | None = None
    other_stop: SliderStop | None = None


class Fragment(_Answer):
    """``POST /sessions/{id}/inspect``: a cleaned HTML fragment of one place on
    the page. Each numbered node in ``html`` carries its number as ``n``, and
    ``elements`` holds its page list element; the numbers share the page
    list's, so a step names them like any number."""

    url: str
    html: str
    elements: list[Element] = []
    #: The fragment hit the host's size limit and was cut at a node boundary.
    truncated: bool = False


class Control(_Answer):
    """Who holds the browser.

    ``seq`` rises by one with every change. ``by`` says who made the change:
    the agent hands the browser to the person (``holder`` human, ``by``
    agent), and the person hands it back, with Done in the browser
    (``holder`` agent, ``by`` person), or a host that watches what the
    hand-over waits for (``WaitFor``) does it for them, recorded the same
    way. A host refuses an API request for ``holder`` agent with 403
    ``person_only``.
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
    #: hand-over. Also false for ``changes_untouched``, which ends at the
    #: person's first act.
    watching: bool = False
    #: True only on the record of a hand-back by ``WaitFor(page="changes_untouched")``:
    #: the page changed while the person never acted. ``by`` still says person.
    untouched: bool = False


class WaitFor(BaseModel):
    """What a hand-over waits for, ``wait_for`` in ``POST
    /sessions/{id}/control``: one element checked or filled (``element`` and
    ``state``), or the page changing (``page``). It never carries a value.

    ``page="changes_untouched"``: the host hands back once the page changed
    and settled, and only if the person has not clicked or typed since the
    hand-over. Once they did, only Done ends it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    element: int | None = None
    state: Literal["checked", "filled"] | None = None
    page: Literal["changes", "changes_untouched"] | None = None

    @model_validator(mode="after")
    def _element_and_state_or_page(self) -> WaitFor:
        on_element = self.element is not None and self.state is not None and self.page is None
        on_page = self.page is not None and self.element is None and self.state is None
        if not (on_element or on_page):
            raise ValueError(
                'wait_for is {"element": N, "state": "checked" or "filled"} or {"page": "changes" or "changes_untouched"}'
            )
        return self


class OpenedSession(_Answer):
    """``POST /sessions``. A resumed session may keep the page it shows and skip the asked url."""

    resumed: bool = False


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
    held: HeldStep | None = None

    @field_validator("held", mode="wrap")
    @classmethod
    def _unreadable_held_is_none(
        cls, value: object, handler: ValidatorFunctionWrapHandler
    ) -> HeldStep | None:
        # A held step stays held whatever its description says: an unreadable
        # one makes the card fall back to the tool's own read, not the
        # refusal unreadable.
        try:
            return handler(value)
        except ValidationError:
            return None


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
