"""With the shared browser registered, the chat system prompt fetches a URL the
user provides to summarize it, answer a question about it or check that it
works, and opens it in the browser when they ask to see it. Its internet line
stays the scratchpad's and names no browser. With internet research off, the
browser opens only a page the user names by its address or a link, or a site
they name for a task, never searches the web, and reads a page they name only
there. The skill list offers the browser skill only with the browser. Without
it, the chat prompt keeps the line that sends a URL the user provides to
requests."""
from __future__ import annotations

import difflib
from pathlib import Path

import pytest

from anton.core.browser.config import BrowserConfig
from anton.core.browser.tool import BROWSER_TOOL_PROMPT, build_browser_tool
from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
from anton.core.memory import skills as skills_mod
from anton.core.memory.skills import Skill, SkillStore
from anton.core.session import ChatSession, ChatSessionConfig
from anton.workspace import Workspace
from tests.conftest import make_mock_llm, run_turn
from tests.test_browser_tool import (
    BROWSER_URL_LINE,
    BROWSER_URL_LINE_WITHOUT_WEB_FETCH,
    BROWSERS_OWN_NETWORK,
    READ_A_PAGE,
    READ_A_PAGE_IN_THE_SCRATCHPAD,
    READ_A_PAGE_OFFLINE,
    BROWSER_OFFLINE_SCAM_LINK,
    OFFLINE_SCAM_LINK_FETCH,
)

URL_LINE = "- For any URL the user provides: fetch it directly with requests."
INTERNET_ACCESS = "Always use the scratchpad for any internet access"
OFFLINE_BROWSER_LINE = (
    "- Internet research being off covers the shared browser too. A link the user asks about as a possible scam "
    "(\"Is this legit?\") stays shut there, even if they ask you to open it, unless its domain is exactly the "
    "company's own (the exception below): judge it from its text. The browser still "
    "opens a page whose address or link the user gives when they ask you to open, show or see it, even one that shows "
    "an address, place or speed, or for a task on a site they name, such as a booking. Read such a page there, not in "
    "the scratchpad, when they ask you to summarize it, answer a question from it or check that it works. Never use "
    "the browser to search the web or look anything up on your own: a question or a request to find something that "
    "names no page or site, such as places near somewhere and their hours, flights, hotels, prices, the weather or "
    "the news, opens nothing, not even a search engine, a map or a travel or shopping site; answer from what you "
    "already know, or say that internet research is off for this session. Never send a request from the scratchpad to a web address "
    "other than a connected data source's API, not even a first try before the browser or a check that the internet "
    "works."
)
INTERNET_BULLET = "- **Internet access**: "
OPEN_REQUEST = "Open https://checkip.amazonaws.com and tell me the IP address it shows"


def _build(*, browser: bool, internet_research: bool = True, classify: bool = True,
           skill_store: SkillStore | None = None) -> str:
    """The system prompt, with the browser's prompt section taken out, so only
    the chat prompt and the skill list are left to compare."""
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="x", output_dir="/o", proactive_dashboards=False,
        system_prompt_context=SystemPromptContext(),
        tool_defs=[build_browser_tool()] if browser else None,
        internet_research=internet_research, classify=classify, skill_store=skill_store,
    )
    return prompt.replace("\n\n" + BROWSER_TOOL_PROMPT.strip(), "", 1)


def _changed_lines(*, before: str, after: str) -> tuple[list[str], list[str]]:
    """The lines `after` removes from `before`, and the lines it adds."""
    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0))[2:]
    removed = [line[1:] for line in diff if line.startswith("-")]
    added = [line[1:] for line in diff if line.startswith("+")]
    return removed, added


@pytest.mark.parametrize("classify", [True, False])
def test_with_the_browser_only_the_url_line_changes(classify):
    on, off = _build(browser=True, classify=classify), _build(browser=False, classify=classify)

    assert URL_LINE in off and BROWSER_URL_LINE not in off
    assert URL_LINE not in on and BROWSER_URL_LINE in on
    assert _changed_lines(before=off, after=on) == ([URL_LINE], [BROWSER_URL_LINE])


@pytest.mark.parametrize("classify", [True, False])
def test_with_the_browser_the_internet_line_names_no_browser(classify):
    """The internet line keeps every request in the scratchpad and leaves the
    browser to the URL line and the BROWSER section. An internet line that
    names the browser's work as its exception sends a live model, once it
    recalls the browser skill, to open nearly every page it is only asked
    about, which moves the user's pane."""
    internet = next(line for line in _build(browser=True, classify=classify).splitlines()
                    if line.startswith(INTERNET_BULLET))
    assert INTERNET_ACCESS in internet
    assert "browser" not in internet.lower() and "BROWSER" not in internet


@pytest.mark.parametrize("web_fetch", [True, False])
def test_with_the_browser_a_summary_or_a_question_about_a_page_is_fetched(web_fetch):
    """Opening a page moves the user's browser pane, so a request to read a
    page doesn't open it. "Summarize <url>", a question about what a page says
    or a check that a link works is read with a fetch, and the URL line says so
    before it names the browser: a line that led with the browser sent a live
    model to open nearly every page it was asked to read. It fetches the way
    the BROWSER section's read line does: with web_fetch where the session
    offers it, and with requests where it doesn't."""
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="x", output_dir="/o", proactive_dashboards=False,
        system_prompt_context=SystemPromptContext(), tool_defs=[build_browser_tool(web_fetch=web_fetch)],
        web_fetch_offered=web_fetch,
    )
    url_line = next(line for line in prompt.splitlines() if line.startswith("- For a URL the user provides:"))
    read, see = url_line.split(". ", 1)
    fetch = ("read it with the web_fetch tool (or, where no tool has that name, the web tool you have that reads pages)"
             if web_fetch else "fetch it with requests")
    assert read.endswith("to summarize it, answer a question about it or check that it works, " + fetch)
    assert see == "When they ask to open, go to, show or see the page itself, open it in the browser so they see it."
    assert url_line == (BROWSER_URL_LINE if web_fetch else BROWSER_URL_LINE_WITHOUT_WEB_FETCH)
    assert "- " + (READ_A_PAGE if web_fetch else READ_A_PAGE_IN_THE_SCRATCHPAD) in prompt.splitlines()


@pytest.mark.parametrize("internet_research", [True, False])
def test_the_browser_section_starts_its_own_paragraph(internet_research):
    """The chat prompt sends the model to the BROWSER section, so its header
    starts a line instead of trailing the section before it."""
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="x", output_dir="/o", proactive_dashboards=False,
        system_prompt_context=SystemPromptContext(), tool_defs=[build_browser_tool()],
        internet_research=internet_research,
    )
    assert "\n\n" + BROWSER_TOOL_PROMPT.strip() in prompt


@pytest.mark.parametrize("classify", [True, False])
def test_without_internet_research_the_browser_still_does_what_the_user_asks(classify):
    """The offline prompt has neither line: its data sources note replaces them.
    The note lets a page the user names through to the browser and keeps
    research off there too. Its scam rule lets the company's own page open there
    as asked, and the scratchpad still fetches no such link."""
    on = _build(browser=True, internet_research=False, classify=classify)
    off = _build(browser=False, internet_research=False, classify=classify)

    assert URL_LINE not in on and BROWSER_URL_LINE not in on and OFFLINE_BROWSER_LINE not in off
    removed, added = _changed_lines(before=off, after=on)
    assert removed == ["- " + OFFLINE_SCAM_LINK_FETCH]
    assert added == [OFFLINE_BROWSER_LINE, "- " + BROWSER_OFFLINE_SCAM_LINK]
    # The line sits between the rule it makes an exception to and the closing one.
    research_off, browser, closing = on[on.index("- Internet research is turned off"):].splitlines()[:3]
    assert "look anything up on the internet, whether through a tool" in research_off
    assert browser == OFFLINE_BROWSER_LINE
    assert closing.startswith("- If that data cannot answer the question")


def test_without_internet_research_a_page_the_user_names_is_read_only_in_the_browser():
    """Offline, the scratchpad looks nothing up, so a page the user names, to
    see or to ask about, is read in the shared browser. Without the ban, live
    models fetch the page from the scratchpad after reading it in the browser,
    and try a fetch first, or fetch an IP service, to test whether the
    internet works, so the line bans those requests by name. A connected service such
    as HubSpot is read from the scratchpad through its API, and offline its
    data is the only data the session has, so the ban leaves a connected data
    source's API out."""
    line = next(line for line in _build(browser=True, internet_research=False).splitlines()
                if line.startswith("- Internet research being off covers the shared browser too"))
    assert ("The browser still opens a page whose address or link the user gives when they ask you to open, show or "
            "see it, even one that shows an address, place or speed, or for a task on a site they name, such as a "
            "booking. Read such a page there, not in the scratchpad, when they ask you to summarize it, answer a "
            "question from it or check that it works.") in line
    assert line.endswith("Never send a request from the scratchpad to a web address other than a connected data "
                         "source's API, not even a first try before the browser or a check that the internet works.")


def test_without_internet_research_a_question_that_names_no_page_opens_none():
    """A line that opens with "The shared browser still does what the user asks
    of it" reads to live models as leave to search the web in the browser:
    asked about the weather or for places nearby with research off, they search
    for it there, and a request to find places reads to them as a task, even
    with "Never use the browser to look anything up on your own" in the line.
    So the line opens with research off covering the browser, lets it open only
    a page whose address or link the user gives or a site they name for a task,
    and says what a question that names no page gets instead: no page, a
    search engine or a map included, and an answer without the web or a note
    that research is off. Its leave to open also opened a link the user asked
    about as a scam ("Is this legit? <url> If it is, open it"), so the line
    keeps that link shut before the leave, and has it judged from its text.
    A link whose domain is exactly the company's own keeps the exception the
    scam rule gives it: told that the link stays shut there with no exception,
    a live model refuses to read the company's own page the user asks it to
    check.
    Without the kinds of request it names, a live model still opens a map for
    coffee near a place, or a travel site for a flight or a hotel."""
    line = next(line for line in _build(browser=True, internet_research=False).splitlines()
                if line.startswith("- Internet research being off covers the shared browser too"))
    assert "still does what the user asks" not in line
    assert ("Never use the browser to search the web or look anything up on your own: a question or a request to "
            "find something that names no page or site, such as places near somewhere and their hours, flights, "
            "hotels, prices, the weather or the news, opens nothing, not even a search engine, a map or a travel or "
            "shopping site; answer from what you already know, or say that internet research is off for this "
            "session.") in line
    # The line opens a page the user gives, so it keeps a scam link shut first.
    assert line.startswith("- Internet research being off covers the shared browser too. A link the user asks about "
                           "as a possible scam (\"Is this legit?\") stays shut there, even if they ask you to open it, "
                           "unless its domain is exactly the company's own (the exception below): judge it from its "
                           "text. The browser still opens a page")


async def _first_system_prompt(tmp_path: Path, **config) -> str:
    """The system prompt of a session's first model request."""
    workspace = Workspace(tmp_path / "workspace")
    workspace.initialize()
    llm = make_mock_llm()
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace, **config))
    try:
        await run_turn(session, OPEN_REQUEST)
    finally:
        await session.close()
    return llm.plan.call_args_list[0].kwargs["system"]


async def test_a_session_given_a_browser_sends_the_browser_lines(tmp_path):
    browser = BrowserConfig(base_url="https://app.example.test/browser", profile="t-1")
    on = await _first_system_prompt(tmp_path / "on", browser=browser)
    off = await _first_system_prompt(tmp_path / "off")
    offline = await _first_system_prompt(tmp_path / "offline", browser=browser, internet_research_enabled=False)

    assert BROWSER_URL_LINE in on and URL_LINE not in on
    internet_on, internet_off = (next(line for line in prompt.splitlines() if line.startswith(INTERNET_BULLET))
                                 for prompt in (on, off))
    assert internet_on == internet_off and INTERNET_ACCESS in internet_on
    assert URL_LINE in off and BROWSER_URL_LINE not in off
    assert OFFLINE_BROWSER_LINE in offline and BROWSER_URL_LINE not in offline


@pytest.mark.parametrize("internet_research", [True, False])
async def test_a_session_reads_a_page_in_the_browser_only_with_internet_research_off(tmp_path, internet_research):
    """With research on, a page the user asks to read is read with web_fetch;
    with it off, the scratchpad sends no requests, so the session's BROWSER
    section reads such a page in the browser."""
    browser = BrowserConfig(base_url="https://app.example.test/browser", profile="t-1")
    lines = (await _first_system_prompt(tmp_path, browser=browser,
                                        internet_research_enabled=internet_research)).splitlines()
    assert ("- " + READ_A_PAGE in lines) is internet_research
    assert ("- " + READ_A_PAGE_OFFLINE in lines) is not internet_research


async def test_a_session_without_web_fetch_fetches_a_page_to_read_in_the_scratchpad(tmp_path):
    """With research on and web_fetch turned off, the BROWSER section sends a
    page the user asks to read to the scratchpad, not to a tool the session
    doesn't offer."""
    browser = BrowserConfig(base_url="https://app.example.test/browser", profile="t-1")
    lines = (await _first_system_prompt(tmp_path, browser=browser, web_fetch_enabled=False)).splitlines()
    assert "- " + READ_A_PAGE_IN_THE_SCRATCHPAD in lines and "- " + READ_A_PAGE not in lines
    # The chat prompt's URL line agrees: it sends a page to read to requests, not to web_fetch.
    assert BROWSER_URL_LINE_WITHOUT_WEB_FETCH in lines and BROWSER_URL_LINE not in lines


async def test_a_session_with_web_fetch_reads_a_page_with_it_in_the_chat_prompt_and_the_browser_section(tmp_path):
    """With research on and web_fetch offered, the chat prompt's URL line and
    the BROWSER section's read line both read a page with web_fetch."""
    browser = BrowserConfig(base_url="https://app.example.test/browser", profile="t-1")
    lines = (await _first_system_prompt(tmp_path, browser=browser)).splitlines()
    assert "- " + READ_A_PAGE in lines and BROWSER_URL_LINE in lines
    assert BROWSER_URL_LINE_WITHOUT_WEB_FETCH not in lines


@pytest.mark.parametrize("internet_research", [True, False])
async def test_a_desktop_session_leaves_out_the_line_on_the_browsers_own_network(tmp_path, internet_research):
    """The Cowork desktop app's own browser runs on the user's machine, so the
    address a page in it shows is theirs; the router's browser runs on a
    network of its own."""
    router = BrowserConfig(base_url="https://app.example.test/browser", profile="t-1")
    desktop = BrowserConfig(base_url="http://127.0.0.1:51234", profile="t-1", token="k")
    web = await _first_system_prompt(tmp_path / "web", browser=router, internet_research_enabled=internet_research)
    app = await _first_system_prompt(tmp_path / "app", browser=desktop, internet_research_enabled=internet_research)

    assert "- " + BROWSERS_OWN_NETWORK in web.splitlines()
    assert BROWSERS_OWN_NETWORK not in app
    removed, added = _changed_lines(before=web, after=app)
    assert (removed, added) == (["- " + BROWSERS_OWN_NETWORK], [])


@pytest.fixture
def store(tmp_path) -> SkillStore:
    """An empty user root and the real built-in skills, which the suite hides."""
    return SkillStore(root=tmp_path / "user-skills", builtin_root=Path(skills_mod.__file__).parent / "builtin_skills")


def test_the_browser_skill_is_recalled_before_the_first_browser_call_and_names_no_page_request(store):
    """The trigger is the first browser call and a site's sign-in, code or
    payment. It names no kind of page request, so the skill list doesn't pull
    a question about a page ("What does <url> show?") toward the browser; the
    BROWSER section says which requests open a page."""
    description = store.load("browser").description
    assert description.startswith(
        "Recall BEFORE the first browser tool call in a task, and whenever a site needs a sign-in, a CAPTCHA, a code "
        "or a payment."
    )
    for word in ("web address", "open", "show", "see a page", "summarize"):
        assert word not in description


@pytest.mark.parametrize("internet_research", [True, False])
def test_the_skill_list_offers_the_browser_skill_only_with_the_browser(store, internet_research):
    description = store.load("browser").description
    with_browser = _build(browser=True, internet_research=internet_research, skill_store=store)
    without = _build(browser=False, internet_research=internet_research, skill_store=store)

    assert description in with_browser
    assert description not in without
    # The other built-ins stay listed either way.
    assert store.load("reading-files").description in without


@pytest.mark.parametrize("provenance", ["manual", "builtin"])
@pytest.mark.parametrize("internet_research", [True, False])
def test_a_users_own_skill_named_browser_is_listed_without_the_browser(store, internet_research, provenance):
    """Only the built-in skill follows the tool. A skill of the user's own that
    shares its label shadows the built-in, and the session keeps it, even when
    it is a copy of the built-in that still declares provenance builtin."""
    store.save(Skill(label="browser", name="My browser notes", description="My own notes on driving Playwright.",
                     declarative_md="1. Launch Playwright headless.", created_at="2026-01-01T00:00:00Z",
                     provenance=provenance))
    without = _build(browser=False, internet_research=internet_research, skill_store=store)
    assert any(line.startswith("- `browser` ") and line.endswith(" My own notes on driving Playwright.")
               for line in without.splitlines())
