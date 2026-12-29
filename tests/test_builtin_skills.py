"""Built-in packaged skills: shipped content, store integration, hint-label drift."""

import re
from pathlib import Path

import pytest

from anton.core.memory import skills as skills_mod
from anton.core.memory.skills import Skill, SkillStore

REAL_BUILTIN_ROOT = (
    Path(skills_mod.__file__).parent / "builtin_skills"
)
SHIPPED_LABELS = {
    "build-fullstack-backend",
    "build-html-dashboard",
    "public-data-sources",
    "cowork-product",
    "reading-files",
    "inline-pages",
    "promo-video",
}


@pytest.fixture()
def store(tmp_path) -> SkillStore:
    """Store with an empty user root and the REAL packaged builtin root."""
    return SkillStore(root=tmp_path / "user-skills", builtin_root=REAL_BUILTIN_ROOT)


class TestShippedSkills:
    def test_shipped_skills_present(self, store):
        labels = {s["label"] for s in store.list_summaries()}
        assert SHIPPED_LABELS <= labels

    def test_load_returns_full_body(self, store):
        backend = store.load("build-fullstack-backend")
        assert backend is not None
        assert backend.provenance == "builtin"
        # spot-check load-bearing contract pieces survived extraction
        assert "Mangum(app, lifespan=\"off\")" in backend.declarative_md
        assert "/api/" in backend.declarative_md
        assert "requirements.txt" in backend.declarative_md

        dashboard = store.load("build-html-dashboard")
        assert dashboard is not None
        assert dashboard.provenance == "builtin"
        assert len(dashboard.declarative_md) > 5_000

        data_sources = store.load("public-data-sources")
        assert data_sources is not None
        assert data_sources.provenance == "builtin"
        # spot-check endpoints + single-brace URL params (SKILL.md bodies are
        # not str.format()'d, unlike the CHAT_SYSTEM_PROMPT they moved out of)
        assert "news.google.com/rss" in data_sources.declarative_md
        assert "api.worldbank.org/v2/country/{code}/indicator/{indicator}" in data_sources.declarative_md

    def test_descriptions_fit_prompt_budget(self, store):
        for summary in store.list_summaries():
            assert len(summary["description"]) <= 1024


class TestStoreIntegration:
    def test_user_skill_shadows_builtin(self, store):
        store.save(
            Skill(
                label="build-fullstack-backend",
                name="My Override",
                description="user override",
                declarative_md="user body",
                created_at="",
                provenance="manual",
            )
        )
        loaded = store.load("build-fullstack-backend")
        assert loaded.provenance == "manual"
        assert loaded.declarative_md == "user body"
        # no duplicate rows in listings
        labels = [s["label"] for s in store.list_summaries()]
        assert labels.count("build-fullstack-backend") == 1

    def test_delete_builtin_is_noop(self, store):
        assert store.delete("build-fullstack-backend") is False
        assert store.load("build-fullstack-backend") is not None

    def test_increment_recommended_is_safe(self, store):
        # stats live in the (read-only) builtin dir only for user skills;
        # builtins must no-op without raising or writing.
        store.increment_recommended("build-fullstack-backend")
        assert not (REAL_BUILTIN_ROOT / "build-fullstack-backend" / "stats.json").exists()

    def test_list_all_includes_builtins_sorted(self, store):
        labels = [s.label for s in store.list_all()]
        assert labels == sorted(labels)
        assert SHIPPED_LABELS <= set(labels)

    def test_missing_builtin_root_is_harmless(self, tmp_path):
        s = SkillStore(root=tmp_path / "u", builtin_root=tmp_path / "nope")
        assert s.list_summaries() == []
        assert s.load("build-fullstack-backend") is None


class TestHintLabelDrift:
    """The prompts/tool descriptions reference skills by label; those labels
    must exist as shipped built-ins or the recall hint dead-ends."""

    def _referenced_labels(self, *texts: str) -> set[str]:
        import re

        out: set[str] = set()
        for t in texts:
            out.update(re.findall(r'recall_skill\(\\?"([a-z0-9-]+)\\?"\)', t))
        return out

    def test_prompt_hints_reference_shipped_skills(self, store):
        from anton.core.llm.prompts import (
            BACKEND_GENERATION_PROMPT,
            CHAT_SYSTEM_PROMPT,
            VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        )

        referenced = self._referenced_labels(
            BACKEND_GENERATION_PROMPT,
            CHAT_SYSTEM_PROMPT,
            VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        )
        assert referenced  # hints actually exist
        for label in referenced:
            assert store.load(label) is not None, f"hinted skill missing: {label}"

    def test_tool_descriptions_reference_shipped_skills(self, store):
        from anton.core.tools.tool_defs import CREATE_ARTIFACT_TOOL, LAUNCH_BACKEND_TOOL

        referenced = self._referenced_labels(
            CREATE_ARTIFACT_TOOL.description, LAUNCH_BACKEND_TOOL.description
        )
        assert referenced
        for label in referenced:
            assert store.load(label) is not None, f"hinted skill missing: {label}"


class TestDataCatalogMovedToSkill:
    """The public-data endpoint catalog must live in the recalled skill only,
    not inline in the always-on CHAT_SYSTEM_PROMPT (that duplication is the
    token cost this move removes)."""

    CATALOG_MARKERS = ("api.worldbank.org", "hacker-news.firebaseio.com", "news.google.com/rss")

    def test_catalog_not_inline_in_base_prompt(self):
        from anton.core.llm.prompts import CHAT_SYSTEM_PROMPT

        for marker in self.CATALOG_MARKERS:
            assert marker not in CHAT_SYSTEM_PROMPT, f"catalog leaked into base prompt: {marker}"
        assert 'recall_skill("public-data-sources")' in CHAT_SYSTEM_PROMPT

    def test_catalog_lives_in_skill(self, store):
        skill = store.load("public-data-sources")
        assert skill is not None and skill.provenance == "builtin"
        for marker in self.CATALOG_MARKERS:
            assert marker in skill.declarative_md, f"catalog marker missing from skill: {marker}"


class TestBrokenShadowFallback:
    def test_unreadable_user_dir_falls_back_to_builtin(self, store):
        bad = store.root / "build-fullstack-backend"
        bad.mkdir(parents=True)
        (bad / "SKILL.md").write_text("not: [valid: yaml\nno frontmatter fence")
        loaded = store.load("build-fullstack-backend")
        assert loaded is not None
        assert loaded.provenance == "builtin"
        assert "Mangum" in loaded.declarative_md

    def test_unreadable_dir_without_builtin_still_none(self, tmp_path):
        s = SkillStore(root=tmp_path / "u", builtin_root=tmp_path / "nope")
        bad = s.root / "some-skill"
        bad.mkdir(parents=True)
        (bad / "SKILL.md").write_text("garbage")
        assert s.load("some-skill") is None


class TestRecallIdempotence:
    def _session(self, store, history):
        from types import SimpleNamespace

        return SimpleNamespace(_skill_store=store, history=history)

    @pytest.mark.asyncio
    async def test_second_recall_returns_stub(self, store):
        from anton.core.tools.recall_skill import handle_recall_skill

        history: list = []
        session = self._session(store, history)
        first = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        # ENG-2248: both paths are successes — the stub is a success with a
        # deliberately short body, not a failure.
        assert first.ok is True
        assert "## Procedure" in first.content
        # Simulate the tool result landing in history. `.content` is what the
        # dispatch loop puts there (`result = outcome.content`), so passing the
        # ToolOutcome itself would make this test diverge from production.
        history.append(
            {"role": "user",
             "content": [{"type": "tool_result", "content": first.content}]}
        )
        second = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        assert second.ok is True
        assert "already recalled" in second.content
        assert "## Procedure" not in second.content

    @pytest.mark.asyncio
    async def test_compacted_history_resends_full_body(self, store):
        from anton.core.tools.recall_skill import handle_recall_skill

        # a summary that mentions the skill but lacks the recall marker
        history = [{"role": "user", "content": "[compacted] recalled build-html-dashboard earlier"}]
        session = self._session(store, history)
        result = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        assert result.ok is True
        assert "## Procedure" in result.content

    @pytest.mark.asyncio
    async def test_surviving_stub_does_not_suppress_resend(self, store):
        """Compaction can evict the full body while keeping a newer stub.
        The stub must not satisfy the already-recalled check, or recall
        returns stubs forever and the contract is never re-sent."""
        from anton.core.tools.recall_skill import handle_recall_skill

        history: list = []
        session = self._session(store, history)
        full = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        history.append(
            {"role": "user",
             "content": [{"type": "tool_result", "content": full.content}]}
        )
        stub = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        assert "already recalled" in stub.content
        # simulate compaction: full body evicted, stub survives
        history.clear()
        history.append(
            {"role": "user",
             "content": [{"type": "tool_result", "content": stub.content}]}
        )
        result = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        assert result.ok is True
        assert "## Procedure" in result.content

    @pytest.mark.asyncio
    async def test_summary_quoting_marker_does_not_suppress_resend(self, store):
        """A compaction summary that quotes the marker text (but not the
        procedure) must not count as the contract being present."""
        from anton.core.tools.recall_skill import _recall_marker, handle_recall_skill

        history = [{"role": "user", "content": f"[compacted] earlier: {_recall_marker('build-html-dashboard')}"}]
        session = self._session(store, history)
        result = await handle_recall_skill(session, {"label": "build-html-dashboard"})
        assert result.ok is True
        assert "## Procedure" in result.content


class TestArtifactWorkflowPointsAtTheTool:
    """The always-on section must name the normal path.

    Before this change it described only manual assembly, even though
    `generate_artifact` is registered alongside the other artifact tools whenever a
    workspace is bound to the session (`session.py:940-947`), and its own
    `ToolDef.prompt` demands using it INSTEAD of writing files by hand. The agent
    received two mutually exclusive instructions.
    """

    def test_workflow_names_the_generator_for_supported_types(self):
        from anton.core.llm.prompts import ARTIFACTS_PROMPT

        assert "generate_artifact" in ARTIFACTS_PROMPT
        for t in ("html-app", "fullstack-stateless-app", "fullstack-stateful-app"):
            assert t in ARTIFACTS_PROMPT
        # create_artifact is still the first step; the generator takes a ready slug.
        assert "create_artifact" in ARTIFACTS_PROMPT
        assert "BEFORE" in ARTIFACTS_PROMPT

    def test_workflow_keeps_the_manual_path_for_the_other_types(self):
        """The generator does not support document/dataset/image — their path stays manual."""
        from anton.core.llm.prompts import ARTIFACTS_PROMPT

        low = ARTIFACTS_PROMPT.lower()
        assert "document" in low and "dataset" in low
        assert "yourself" in low or "by hand" in low


class TestNoPathStillNamesASeparatePrdStep:
    """The two-step pipeline is gone, and so is the lock that guarded its
    order (invariant 13).

    `generate_prd` was a separate tool with no `ToolDef.prompt` of its own, so
    these always-on blocks were the only place the model could learn the step
    existed — which is why an ordering lock was worth having. There is one
    tool now and it settles the requirements itself, so a block still naming a
    PRD step would be sending the agent to call something that does not exist.
    """

    def _blocks(self) -> dict[str, str]:
        from anton.core.llm.prompts import (
            ARTIFACTS_PROMPT,
            BACKEND_GENERATION_PROMPT,
            VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        )

        return {
            "artifacts": ARTIFACTS_PROMPT,
            "backend": BACKEND_GENERATION_PROMPT,
            "viz_html": VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            "viz_markdown": VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        }

    def test_no_block_sends_the_agent_to_a_tool_that_does_not_exist(self):
        for name, text in self._blocks().items():
            assert "generate_prd" not in text, name

    def test_every_block_still_names_the_generator(self):
        for name, text in self._blocks().items():
            assert "generate_artifact" in text, name

    def test_the_artifacts_block_says_the_tool_handles_the_brief_itself(self):
        """The agent must not pre-interview the user for something the tool
        will ask about anyway, nor write a PRD by hand."""
        from anton.core.llm.prompts import ARTIFACTS_PROMPT

        assert "shows them a short brief" in ARTIFACTS_PROMPT
        assert "Do NOT write a PRD yourself" in ARTIFACTS_PROMPT


class TestNoTextPromisesABriefAgreement:
    """When the agent acts first nobody confirms the brief, so no text the
    agents read may say the requirements are agreed with the user."""

    STALE = (
        "agrees a short brief",
        "agrees the requirements",
        "agreeing a brief",
        "read and accept",
        "the user agreed to",
        "agreed requirements",
        "reviewed and accepted",
    )

    def _texts(self) -> dict[str, str]:
        from pathlib import Path

        from anton.core.llm import prompts
        from anton.core.tools import tool_defs
        from anton.core.tools.generate_artifact import prompts as gen_prompts
        from anton.core.tools.generate_artifact.discovery.prd import _WRITE_PRD_INSTRUCTION
        from anton.core.tools.generate_artifact.discovery.prompts import build_pipeline_system_prompt
        from anton.core.tools.generate_artifact.progress import STEP_LABELS
        from anton.core.tools.generate_artifact.state import GenState

        state = GenState(session=None, artifact_type="html-app", artifact_path=Path("/tmp/x"), slug="x")
        texts = {
            name: getattr(prompts, name)
            for name in (
                "ARTIFACTS_PROMPT",
                "BACKEND_GENERATION_PROMPT",
                "VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT",
                "VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT",
            )
        }
        for td in (tool_defs.CREATE_ARTIFACT_TOOL, tool_defs.GENERATE_ARTIFACT_TOOL):
            texts[f"{td.name}.description"] = td.description
            texts[f"{td.name}.prompt"] = td.prompt or ""
        texts["pipeline_system"] = build_pipeline_system_prompt(state)
        texts["prd_section_header"] = gen_prompts.PRD_SECTION_HEADER
        texts["gen_html_inputs"] = gen_prompts._GEN_HTML_INPUTS
        texts["write_prd"] = _WRITE_PRD_INSTRUCTION
        texts["step_labels"] = "\n".join(STEP_LABELS.values())
        return texts

    def test_no_text_promises_an_agreement(self):
        for name, text in self._texts().items():
            for phrase in self.STALE:
                assert phrase not in text, (name, phrase)


class TestRecallIsConditionalNow:
    """`recall_skill` stays, but stops being an unconditional instruction."""

    def _texts(self):
        from anton.core.llm.prompts import (
            BACKEND_GENERATION_PROMPT,
            VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        )

        return {
            "backend": BACKEND_GENERATION_PROMPT,
            "viz_html": VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
            "viz_markdown": VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
        }

    def test_no_unconditional_mandatory_recall(self):
        """"MANDATORY: call recall_skill …" is the very instruction that
        conflicted with generate_artifact's ToolDef.prompt."""
        for name, text in self._texts().items():
            assert "MANDATORY: call `recall_skill" not in text, name
            assert "MANDATORY: BEFORE writing" not in text, name

    def test_the_generator_is_named_as_the_normal_path(self):
        for name, text in self._texts().items():
            assert "generate_artifact" in text, name

    def test_recall_is_tied_to_the_manual_path(self):
        """The skill is not discarded — manual edits and unsupported types need it."""
        for name, text in self._texts().items():
            assert "recall_skill" in text, name
            low = text.lower()
            assert "by hand" in low or "yourself" in low, name


class TestToolDescriptionsAfterTheSwitch:
    def test_create_artifact_no_longer_demands_recall_before_any_write(self):
        from anton.core.tools.tool_defs import CREATE_ARTIFACT_TOOL

        d = CREATE_ARTIFACT_TOOL.description
        assert "SKILL PREREQUISITE" not in d
        assert "BEFORE writing any files" not in d
        assert "generate_artifact" in d

    def test_create_artifact_keeps_a_conditional_recall_hint(self):
        """The manual path does use the skill, and
        test_tool_descriptions_reference_shipped_skills depends on this mention."""
        from anton.core.tools.tool_defs import CREATE_ARTIFACT_TOOL

        d = CREATE_ARTIFACT_TOOL.description
        assert "recall_skill" in d
        assert "by hand" in d.lower() or "yourself" in d.lower()

    def test_launch_backend_says_the_generator_launches_on_its_own(self):
        from anton.core.tools.tool_defs import LAUNCH_BACKEND_TOOL

        d = LAUNCH_BACKEND_TOOL.description
        assert "generate_artifact" in d
        assert "If you haven't recalled it this conversation" not in d


class TestSkillDescriptionsSteerAway:
    """The description is all the agent sees when deciding to `recall_skill`.

    The skill catalog in the system prompt lists labels with their descriptions
    and says "when the user's request matches one of them, call
    recall_skill(label)"; a recall puts the FULL body (~270 lines of "do it by
    hand") into the context. So the description must open with the
    applicability condition, not with "MANDATORY reading before ANY…".
    (A thalamus gate once preloaded up to three skills per turn from the same
    descriptions — the gate is gone, the steering still matters.)
    """

    LABELS = ("build-html-dashboard", "build-fullstack-backend")

    def test_no_mandatory_trigger_words(self, store):
        for label in self.LABELS:
            d = store.load(label).description
            assert "MANDATORY" not in d, label
            assert "before writing" not in d.lower(), label
            assert "when in doubt" not in d.lower(), label

    def test_description_opens_with_the_applicability_condition(self, store):
        """The condition must come FIRST, not somewhere inside the first sentence.

        A weak assert ("by hand" anywhere in the first sentence) also passes for a
        topic-led wording: "For building a dashboard, chart or browser
        visualization BY HAND …" — there the first ~56 characters are pure bait for
        matching, while the catalog's framing text reads "When the user's request
        matches one of them, call recall_skill(label)". So we pin the prefix.
        """
        for label in self.LABELS:
            d = store.load(label).description
            assert d.startswith("ONLY "), f"{label}: {d[:50]!r}"
            assert "by hand" in d[:55].lower(), f"{label}: {d[:55]!r}"

    def test_normal_path_disclaimer_precedes_the_contents(self, store):
        """"NOT needed on the normal path" must come ABOVE the contents listing.

        Otherwise the description advertises the contract first and hides the
        disclaimer in the tail.
        """
        markers = {
            "build-html-dashboard": "ECharts",
            "build-fullstack-backend": "FastAPI",
        }
        for label, content_marker in markers.items():
            d = store.load(label).description
            assert d.index("NOT needed") < d.index(content_marker), label

    def test_description_points_at_the_generator(self, store):
        for label in self.LABELS:
            assert "generate_artifact" in store.load(label).description, label

    def test_description_stays_findable_for_the_fallback(self, store):
        """Steering away is not hiding: the contents must stay recognisable."""
        html = store.load("build-html-dashboard").description
        assert "dashboard" in html.lower() and "chart" in html.lower()
        backend = store.load("build-fullstack-backend").description
        assert "backend" in backend.lower() and "fastapi" in backend.lower()

    def test_descriptions_still_fit_the_budget(self, store):
        for label in self.LABELS:
            assert len(store.load(label).description) <= 1024, label

    def test_skill_bodies_are_untouched(self, store):
        """Design decision 1: bodies are not rewritten, the manual path still needs them."""
        from anton.core.artifacts.preview_policy import DEFAULT, fill_hosts

        html = fill_hosts(store.load("build-html-dashboard").declarative_md, DEFAULT)
        assert "REROUND DISCIPLINE" in html
        assert "cdn.jsdelivr.net/npm/echarts" in html
        backend = store.load("build-fullstack-backend").declarative_md
        assert "handler = Mangum(app, lifespan=\"off\")" in backend
        assert "DS_<ENGINE>_<NAME>__<FIELD>" in backend


class TestCoworkProductSkill:
    """ENG-2423 — the facts the agent must not improvise.

    Asserted on content, not just presence: a skill that ships but says the
    wrong thing is the bug, not the fix. Each fact here was read out of the
    code that implements it, and each is one a prod answer got wrong.
    """

    def test_recallable_by_the_label_the_system_prompt_names(self, store):
        """The prompt tells the model to call `recall_skill("cowork-product")`.
        If that label does not resolve, the pointer is dead and the model falls
        back to exactly the priors this ticket exists to stop."""
        skill = store.load("cowork-product")
        assert skill is not None
        assert skill.provenance == "builtin"

    def test_names_the_installed_app_and_the_download_page(self, store):
        """`productName` in cowork's package.json is "MindsHub Cowork" — the
        string a user looks for in Applications. Getting this wrong is what
        "drag ChatGPT to the Trash" was."""
        body = store.load("cowork-product").declarative_md
        assert "MindsHub Cowork" in body
        assert "https://mindshub.ai/download" in body

    def test_carries_every_platform_that_ships_an_installer(self, store):
        """build-installers.yml uploads macOS .pkg, Windows .exe and Linux .deb
        (amd64 + arm64). Omitting Linux would make a correct answer wrong for
        the users who have it."""
        body = store.load("cowork-product").declarative_md
        for platform in ("macOS", "Windows", "Linux"):
            assert platform in body

    def test_states_the_harness_split_in_the_direction_the_code_implements(self, store):
        """SettingsView gates the account-wide Agent Harness group on
        `host.isWeb`, and Coding Mode (where desktop picks a harness) is
        Electron-only. A fact sheet with this backwards would send the desktop
        user who filed this ticket hunting for a setting that is not there."""
        body = store.load("cowork-product").declarative_md
        assert "Settings → Agent Harness" in body
        assert "browser only" in body
        assert "Coding Mode: **desktop only**" in body

    def test_local_models_are_answered_per_surface(self, store):
        """Three new users asked how to use local models and were told the
        product information did not say, or were sent to the docs homepage.
        The hosted browser build runs in org mode, which hides the LLM
        Providers group, so the honest browser answer is "not here, use
        desktop"; desktop takes any OpenAI-compatible base URL."""
        body = store.load("cowork-product").declarative_md
        section = body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0]
        assert "**not available**" in section
        assert "https://mindshub.ai/download" in section
        assert "**supported**" in section
        assert "Settings → Agent → LLM Providers" in section
        assert "OpenAI-compatible" in section
        assert "http://localhost:11434/v1" in section
        assert "Model Router" in section
        # Cowork does not fetch models; the steps must not imply it does.
        assert "Cowork does not download" in section
        assert "tool (function) calling" in section

    def test_local_models_name_every_router_role(self, store):
        """Model Router has three independent roles, and one left alone keeps
        its provider: with MindsHub signed in, that role stays on cloud models
        while the user believes they are running locally."""
        body = store.load("cowork-product").declarative_md
        section = " ".join(body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0].split())
        for role in ("Planning model", "Routing and summarization model", "Coding model"):
            assert role in section
        assert "set all three" in section

    def test_local_models_blame_the_server_not_the_model_size(self, store):
        """Local servers reject the verifier's named tool_choice before the
        model runs, so "use a larger model" is advice that cannot help."""
        body = store.load("cowork-product").declarative_md
        section = " ".join(body.split("\nLOCAL MODELS —")[1].split("\nHERMES —")[0].split())
        assert "not a setup mistake" in section
        assert "larger model does not fix it" in section

    def test_maintainer_provenance_stays_out_of_the_loaded_body(self, store):
        """The body ships to the model on every recall; notes on which code
        each fact came from are for maintainers and live in SOURCES.md."""
        body = store.load("cowork-product").declarative_md
        assert "WHERE THESE FACTS COME FROM" not in body
        assert "SettingsView.jsx" not in body

    def test_fallback_answers_what_it_can_before_pointing_at_docs(self, store):
        """A docs-homepage referral on its own is the failure, not the fix."""
        body = store.load("cowork-product").declarative_md
        fallback = body.split("IF THIS FILE DOES NOT ANSWER THE QUESTION")[1]
        assert fallback.index("First give whatever part") < fallback.index(
            "https://docs.mindshub.ai"
        )

    @staticmethod
    def _section(body: str, start: str, end: str) -> str:
        return " ".join(body.split(f"\n{start}")[1].split(f"\n{end}")[0].split())

    def test_says_what_it_cannot_make_and_offers_something_real(self, store):
        """New users asked for a video and got a code-drawn loop reported as
        created, or asked whether it makes images and were told to check the
        docs. The section must say no plainly, keep images conditional on a
        tool (image generation is coming), and offer real alternatives."""
        body = store.load("cowork-product").declarative_md
        section = self._section(body, "WHAT COWORK CANNOT MAKE", "PLANS, ALLOWANCE AND MODELS")
        assert "does not generate video or audio" in section
        # Image generation exists where the tool is offered; the skill must say
        # to use it there, not that Cowork cannot make images at all.
        assert "Cowork generates images when a `generate_image` tool" in section
        # The fast responder (cowork-server direct_answer) inlines this skill
        # but has no tools, so without this it told users whose agent can make
        # images that Cowork cannot.
        assert "If you are replying without tools, do not say it cannot" in section
        # The gateway bills images to credits only, never the free Air
        # allowance, so a free user told "yes" must also hear where to add them.
        assert ("On MindsHub's image models, image generation uses MindsHub credits; "
                "the free Air allowance does not cover it") in section
        assert ("give the link to add credits: "
                "https://console.mindshub.ai/settings/organization/billing") in section
        assert "When an image call is refused for MindsHub credits" in section
        # generate_image is also offered on the user's own OpenAI key, which
        # MindsHub credits do not pay for: the credits guidance must not be
        # stated for every image provider.
        assert "With the user's own OpenAI key in the desktop app, images are billed to" in section
        assert "MindsHub credits do not pay for them" in section
        assert "Image generation uses credits" not in section
        assert "first sentence" in section
        assert "Never describe a drawing made with code as the photo" in section
        # Simple drawings are real output, not a substitute; the rule must not
        # stop them. A bare "cannot make an image" made the agent refuse a
        # coloring page.
        assert "simple drawings made with code are real output too" in section
        assert "a coloring page" in section and "data visualisations" in section
        # Where generate_image is offered, its prompt sends icons and logos to
        # it and forbids drawing them with code; this list must not disagree.
        drawn = section.split("Charts, diagrams and data visualisations")[1].split("\n-")[0]
        assert "Without an image tool" in drawn
        assert "icon" not in drawn and "logo" not in drawn
        assert "Do not make the simple version before the user picks it" in section

    def test_answers_cost_from_rules_without_figures_that_go_stale(self, store):
        """Asked about the free allowance or price, the agent said it could
        not see them. Sizes and prices are server-side dials, so the skill
        states the rules and where to look, never a number."""
        body = store.load("cowork-product").declarative_md
        section = self._section(body, "PLANS, ALLOWANCE AND MODELS", "WHAT COWORK CAN REACH")
        assert "MindsHub Air is free up to a usage allowance that refills" in section
        assert "credit balance" in section
        assert "Every other MindsHub model needs credits" in section
        assert "and so do MindsHub's image models" in section
        assert "https://console.mindshub.ai/settings/organization/billing" in section
        assert "Do not state an allowance size, a price or a refill time" in section
        assert not re.search(r"[$€£]\s?\d|\d+\s?(?:M|million|k)\s+tokens", section)

    def test_says_a_chat_subscription_is_not_an_api_key(self, store):
        body = store.load("cowork-product").declarative_md
        section = self._section(body, "PLANS, ALLOWANCE AND MODELS", "WHAT COWORK CAN REACH")
        assert "chat subscription cannot be used in Cowork" in section
        assert "Settings → Agent → LLM Providers" in section
        assert "browser version uses MindsHub's models only" in section

    def test_gives_a_route_to_a_local_folder_instead_of_a_bare_refusal(self, store):
        """Desktop users asking to work in a folder were refused with no next
        step, though the new-project dialog takes an existing folder."""
        body = store.load("cowork-product").declarative_md
        section = self._section(body, "WHAT COWORK CAN REACH", "SURFACES —")
        assert "In the browser:" in section and "cannot reach the user's computer" in section
        assert "In the desktop app:" in section
        assert '"Use an existing folder"' in section

    def test_forbids_answering_from_general_knowledge(self, store):
        body = store.load("cowork-product").declarative_md
        assert "Never answer a question about Cowork from general" in body
        # And says what to do instead of inventing a missing fact.
        assert "say you are not certain" in body


class TestPromptAndSkillAgree:
    """The always-on block and the on-demand skill must state the same facts.

    They are two sources for one truth, and they have already drifted once: the
    skill said macOS/Windows/Linux while the prompt line said macOS/Windows,
    with Linux `.deb`s shipping on every release. That drift matters more in
    one direction than the other — the prompt block ships unconditionally, the
    skill only if the model recalls it — so the wrong fact was the one with the
    higher authority, which is ENG-2423's own failure mode reproduced with our
    fact instead of the base model's prior.
    """

    PLATFORMS = ("macOS", "Windows", "Linux")

    def _named(self, text: str) -> set[str]:
        low = text.lower()
        return {p for p in self.PLATFORMS if p.lower() in low}

    def test_platform_lists_match(self, store):
        from anton.core.llm.identity import product_lines

        in_prompt = self._named("\n".join(product_lines("desktop")))
        in_skill = self._named(store.load("cowork-product").declarative_md)

        assert in_prompt == in_skill, (
            f"prompt names {sorted(in_prompt)}, skill names {sorted(in_skill)} — "
            "the always-on block is the one users meet first, so it must not be "
            "the narrower of the two"
        )

    def test_both_name_every_platform_that_ships_an_installer(self, store):
        """Pinned to the build, not just to each other: two sources agreeing on
        a wrong list would pass the test above."""
        from anton.core.llm.identity import product_lines

        for source in (
            "\n".join(product_lines("desktop")),
            store.load("cowork-product").declarative_md,
        ):
            assert self._named(source) == set(self.PLATFORMS)

    def test_both_name_the_product_and_its_maker(self, store):
        from anton.core.llm.identity import product_lines

        for source in (
            "\n".join(product_lines("web")),
            store.load("cowork-product").declarative_md,
        ):
            assert "Cowork" in source
            assert "MindsHub" in source


class TestHermesIsNotStatedAsFact:
    """ENG-2608 removed the Hermes harness from cowork-server while the Cowork
    UI still renders its setting, so the two halves disagree. The fact sheet
    must not assert either outcome — it is the highest-authority place a wrong
    answer can sit, and this is the ticket's own fourth user case.
    """

    def test_no_claim_that_hermes_is_selectable_or_working(self, store):
        body = store.load("cowork-product").declarative_md
        assert "Do not state whether Hermes works" in body
        assert "the supported agent is Anton" in body

    def test_hermes_is_never_described_as_third_party(self, store):
        """The user in the ticket had his logs troubleshot as if Hermes were a
        Nous Research binary. Being wrong in the other direction is no better."""
        body = store.load("cowork-product").declarative_md.lower()
        for wrong in ("nous research", "third-party harness", "external agent"):
            assert wrong not in body


class TestPipelineContractMirrored:
    """The hand-built path (these skills) must state the same constraints
    `generate_artifact` enforces on its own output, so a manual build does
    not silently drift from what the launcher, the host app and the cloud
    runner expect. Markers are the load-bearing phrases of the pipeline's
    verifier contracts (`generate_artifact/prompts.py`)."""

    BACKEND_MARKERS = (
        "GET /api/health",
        '{"status": "ok"}',
        "Python >= 3.12",
        "never `anton_state`",
        "Do NOT import `anton_state`",
        "STATE = None",
        "state_manifest.json",
        'health_path="/api/health"',
        "never derive or invent a `DS_*` key",
        # A path from the root drops the path prefix the page is served under.
        "API addresses go ONLY through `api()`",
    )
    FRONTEND_MARKERS = (
        "<body>",
        'name="viewport"',
        "No absolute URL in any `fetch()`",
        # A path from the root drops the path prefix the page is served
        # under, and the page always runs inside a frame.
        "No root-relative path",
        'target="_blank"',
        "window.__antonCommentsLayer",
        "!important",
        "z-index",
        "stable `id` attributes",
        "@tailwindcss/browser@4",
        "echarts@5",
        'primary="index.html"',
        # S-04 / S-05: chart type by purpose, axes and units.
        "Chart type by purpose",
        "never for comparison or change over time",
        "names the measure AND its unit",
        "never a raw float",
        # The preview frame's storage APIs throw, and a page that
        # reads them at top level dies before binding a single listener.
        "BROWSER STORAGE",
        # Every view's setup goes through one helper, so a view that fails
        # fails alone, and the browser check and the preview's error list
        # both hear its name.
        "function runView(name, el)",
        "data-view-failed",
        # A browser parses each `<script>` as a whole, so each view's code
        # sits in a script of its own and a syntax error stops only that view.
        "helper alone in the page's first inline `<script>`",
        "Give each view an inline `<script>` of its own that holds only its setup",
        # A promise the setup neither awaits nor returns, or ends with its
        # own `.catch`, fails outside the helper, unnamed and unmarked.
        "Await or return every promise the setup starts",
        # Storage throws on every load in the preview frame, so a helper
        # that logs that throw as an error fails a page that works.
        "stays silent or uses `console.warn`",
    )

    # FRONTEND_MARKERS minus the two the pipeline contract does not state
    # today (they live only in the skill): pre-existing drift, recorded
    # separately and not fixed here.
    PIPELINE_MIRRORED_MARKERS = tuple(
        m for m in FRONTEND_MARKERS
        if m not in ('primary="index.html"', "never for comparison or change over time")
    )

    def test_backend_skill_states_the_verifier_contract(self, store):
        body = store.load("build-fullstack-backend").declarative_md
        missing = [m for m in self.BACKEND_MARKERS if m not in body]
        assert not missing, missing

    def test_backend_templates_answer_no_other_origin(self, store):
        """A CORS header in the template lets any page open in the user's
        browser read the app's data from its local port."""
        from anton.core.tools.generate_artifact import prompts

        for text in (store.load("build-fullstack-backend").declarative_md, prompts._BACKEND_RULES):
            template = text.split("```python", 1)[1].split("```", 1)[0]
            assert "app = FastAPI()" in template
            assert "cors" not in template.lower()
            assert "access-control" not in template.lower()
            assert "Do NOT add `CORSMiddleware`" in text

    def test_dashboard_skill_states_the_verifier_contract(self, store):
        body = store.load("build-html-dashboard").declarative_md
        missing = [m for m in self.FRONTEND_MARKERS if m not in body]
        assert not missing, missing

    def test_the_pipeline_contract_states_what_the_skills_mirror(self):
        """The markers are the pipeline's own phrases; a skill that states them
        while `prompts.py` does not is drift in the other direction, and the
        test above cannot see it."""
        from anton.core.tools.generate_artifact import prompts

        contract = "\n".join(
            value for value in vars(prompts).values() if isinstance(value, str)
        )
        missing = [m for m in self.PIPELINE_MIRRORED_MARKERS if m not in contract]
        assert not missing, missing

    def test_fullstack_frontend_step_points_at_the_host_contract(self, store):
        body = store.load("build-fullstack-backend").declarative_md
        assert "HOST CONTRACT" in body
        assert "__antonCommentsLayer" in body
        assert "<html lang>" in body


class TestInstructionsMatchTheSandbox:
    """The prompt and skills must not send the agent to a library it can't import.

    An import never installs anything, so a library the instructions name has to
    be installed or come with "list it in `packages`". Otherwise the agent's first
    step fails with "not installed", and the hint then calls it an invented name.
    """

    def test_news_feeds_are_parsed_with_installed_libraries(self, store):
        body = store.load("public-data-sources").declarative_md
        assert 'BeautifulSoup(response.content, "xml")' in body
        assert "(via RSS — use feedparser)" not in body
        assert "Don't use feedparser" in body
        assert "Parse feeds with `feedparser`" not in body

    def test_fred_uses_the_csv_route_not_fredapi(self, store):
        body = store.load("public-data-sources").declarative_md
        assert "fredapi" not in body
        assert "fredgraph.csv" in body

    def test_yfinance_is_always_named_with_how_to_install_it(self, store):
        from anton.core.llm.prompts import CHAT_SYSTEM_PROMPT

        skill = store.load("public-data-sources").declarative_md
        assert "list `yfinance` in the cell's `packages` array" in skill
        assert "use yfinance (list it in the cell's `packages`)" in CHAT_SYSTEM_PROMPT

    def test_one_install_rule(self):
        from anton.core.llm.prompts import CHAT_SYSTEM_PROMPT

        assert "install action" not in CHAT_SYSTEM_PROMPT
        assert "install packages on the fly" not in CHAT_SYSTEM_PROMPT
        assert "Importing a library never installs" in CHAT_SYSTEM_PROMPT
