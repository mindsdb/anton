from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anton.core.artifacts.geography_guidance import GEOGRAPHY_GUIDANCE

from .identity import DeploymentIdentity, build_runtime_identity_section
from .prompts import (
    ARTIFACTS_PROMPT,
    BASE_VISUALIZATIONS_PROMPT,
    BACKEND_GENERATION_PROMPT,
    BROWSER_CHAT_SYSTEM_PROMPT,
    BROWSER_NO_CLASSIFY_CHAT_SYSTEM_PROMPT,
    BROWSER_NO_WEB_FETCH_CHAT_SYSTEM_PROMPT,
    BROWSER_NO_WEB_FETCH_NO_CLASSIFY_CHAT_SYSTEM_PROMPT,
    CHAT_SYSTEM_PROMPT,
    CONVERSATION_DISCIPLINE_ACT_FIRST,
    CONVERSATION_DISCIPLINE_ASK_FIRST,
    NO_DIRECT_REPORTS_ARTIFACTS_PROMPT,
    NO_DIRECT_REPORTS_STATIC_ARTIFACTS_PROMPT,
    NO_DIRECT_REPORTS_VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
    NO_DIRECT_REPORTS_VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
    NO_CLASSIFY_CHAT_SYSTEM_PROMPT,
    NO_INTERNET_BROWSER_CHAT_SYSTEM_PROMPT,
    NO_INTERNET_BROWSER_NO_CLASSIFY_CHAT_SYSTEM_PROMPT,
    NO_INTERNET_CHAT_SYSTEM_PROMPT,
    NO_INTERNET_NO_CLASSIFY_CHAT_SYSTEM_PROMPT,
    STATIC_ARTIFACTS_PROMPT,
    VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT,
    VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT,
    MARKDOWN_OUTPUT_DISPLAY,
    in_reply_visuals,
)

if TYPE_CHECKING:
    from anton.core.memory.skills import SkillStore
    from anton.core.tools.tool_defs import ToolDef


# Boundary between the prompt every session shares and the per-project /
# per-conversation part. The OpenAI Responses and Anthropic transports send the
# shared part with its own cache breakpoint, so it is cached across projects and
# conversations; other transports send the prompt as one string.
SESSION_CONTEXT_MARKER = "\n\n# SESSION CONTEXT (this project and conversation)\n"

def renders_chart_blocks(session: object) -> bool:
    """Whether `session` is taught in-reply charts, inline pages and widgets.

    Only where the host declared it draws them (`ChatSessionConfig.inline_visuals`,
    set by cowork-server for the Cowork app). Off everywhere else, including
    standalone anton and benchmark runs, so none of it reaches their loop.
    """
    return getattr(session, "inline_visuals", False) is True


# The build-html-dashboard skill's pointer to the DIRECT REPORTS path. Matched
# rather than cut with `cut_spans`: a skill description is data a project can
# override, and a missing note must not break the prompt.
DIRECT_REPORTS_SKILL_NOTE = re.compile(
    r"\s*NOT needed to change the content of a report.*?DIRECT REPORTS\)\.", re.DOTALL
)
# The built-in skill for inline charts and widgets (ENG-4684). Listed and
# recallable only where the host declared `inline_visuals`.
INLINE_PAGES_SKILL = "inline-pages"


@dataclass(frozen=True)
class SystemPromptContext:
    """Bundled prompt-injection points for the system prompt.

    Three levels with increasing importance (later = stronger influence):
      1. ``prefix``  — prepended before the base prompt
      2. ``runtime_context`` — the CONFIGURED LLM block of the RUNTIME IDENTITY
         section (provider + model ids for code the agent writes). The
         *serving* model is not part of this context: the session derives it
         per turn from what the provider reported (ENG-1638).
      3. ``suffix``  — appended after all other sections
    """

    runtime_context: str = ""
    prefix: str = ""
    suffix: str = ""


class ChatSystemPromptBuilder:
    """
    Build Anton's chat system prompt from core components.
    """

    def _build_tool_prompts_section(self, tool_defs: list["ToolDef"] | None) -> str:
        """Build an optional system-prompt section from `ToolDef.prompt`."""
        if not tool_defs:
            return ""

        chunks: list[str] = []
        for tool in tool_defs:
            prompt = getattr(tool, "prompt", None)

            if not prompt:
                continue

            prompt_text = str(prompt).strip()
            if not prompt_text:
                continue

            chunks.append(prompt_text)

        if not chunks:
            return ""

        return "\n\n".join(chunks)

    def _build_procedural_memory_section(
        self,
        skill_store: "SkillStore | None",
        *,
        direct_generation: bool = False,
        fullstack_offered: bool = True,
        direct_reports: bool = True,
        internet_research: bool = True,
        reading_files_offered: bool = True,
        chart_blocks: bool = False,
        browser_offered: bool = False,
    ) -> str:
        """Build the '## Procedural memory' section listing available skills.

        Lists each skill as `- label: description` (one line) plus a short
        instruction telling the LLM to call `recall_skill(label)` to load
        the full procedure. Returns an empty string if no store is wired
        or no skills are saved — the caller skips the section entirely.
        ``fullstack_offered`` False leaves out `build-fullstack-backend`,
        whose line offers the fullstack types the tools leave out.
        ``internet_research`` False leaves out `public-data-sources`, a
        catalog of internet endpoints the session must not use.
        ``reading_files_offered`` False leaves out `reading-files`, whose code
        imports libraries this interpreter does not have.
        ``chart_blocks`` False leaves out `inline-pages` (inline charts and
        widgets), which only a host with `inline_visuals` draws.
        ``browser_offered`` False leaves out the built-in `browser`, which tells
        the model to recall it when the user asks to open a page, for a tool
        the session does not have. A user's own skill named `browser` shadows
        the built-in and stays listed.
        """
        if skill_store is None:
            return ""
        try:
            summaries = skill_store.list_summaries()
        except Exception:
            return ""
        if not summaries:
            return ""

        instructions = (
                "These are reusable procedures you've previously refined for "
                "recurring tasks. When the user's request matches one of "
                "them, call `recall_skill(label)` to load the full step-by-"
                "step procedure into your context. You may recall multiple "
                "skills if the task spans several. If none apply, proceed "
                "with normal reasoning."
        )
        if direct_generation:
            instructions = (
                "These are reusable procedures. Call recall_skill(label) when a procedure "
                "matches. For an HTML artifact delegated to generate_artifact, pass what "
                "a recalled source procedure says about access in known_data instead of "
                "querying the same source beforehand."
            )
        lines: list[str] = ["", "", "## Procedural memory (skills available)", "", instructions, ""]
        for s in summaries:
            label = s.get("label", "")
            when = s.get("description", "").strip()
            if not direct_reports:
                when = DIRECT_REPORTS_SKILL_NOTE.sub("", when).strip()
            if not label or (not fullstack_offered and label == "build-fullstack-backend"):
                continue
            if not internet_research and label == "public-data-sources":
                continue
            if not reading_files_offered and label == "reading-files":
                continue
            if not browser_offered and label == "browser" and skill_store.is_builtin(label):
                continue
            if not chart_blocks and label == INLINE_PAGES_SKILL:
                continue
            if when:
                lines.append(f"- `{label}` — {when}")
            else:
                lines.append(f"- `{label}`")
        return "\n".join(lines)

    def _build_visualizations_section(
        self,
        *,
        proactive_dashboards: bool,
        output_dir: str,
        direct_generation: bool = False,
        direct_reports: bool = True,
        chart_blocks: bool = False,
    ) -> str:
        """``chart_blocks`` (`renders_chart_blocks`) adds the IN-REPLY VISUALS
        block: chart fences and inline artifacts, only where the chat draws
        them."""
        in_reply = f"\n\n{in_reply_visuals(proactive=proactive_dashboards)}" if chart_blocks else ""
        if direct_generation:
            from .static_artifact_prompt import visualizations

            return visualizations(proactive=proactive_dashboards) + in_reply
        if proactive_dashboards:
            template = (VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT if direct_reports
                        else NO_DIRECT_REPORTS_VISUALIZATIONS_HTML_OUTPUT_FORMAT_PROMPT)
        else:
            template = (VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT if direct_reports
                        else NO_DIRECT_REPORTS_VISUALIZATIONS_MARKDOWN_OUTPUT_FORMAT_PROMPT)
        output_format = template.format(output_dir=output_dir, **MARKDOWN_OUTPUT_DISPLAY[bool(chart_blocks)])
        return BASE_VISUALIZATIONS_PROMPT.format(output_format=output_format) + in_reply

    def build(
        self,
        *,
        conversation_started: str,
        system_prompt_context: SystemPromptContext,
        proactive_dashboards: bool,
        output_dir: str,
        act_first: bool = True,
        tool_defs: list["ToolDef"] | None = None,
        memory_context: str = "",
        project_context: str = "",
        self_awareness_context: str = "",
        datasource_context: str = "",
        skill_store: "SkillStore | None" = None,
        workspace_context: str = "",
        runtime_identity_lines: list[str] | None = None,
        product_lines: list[str] | None = None,
        deployment_identity: DeploymentIdentity | None = None,
        fullstack_offered: bool = True,
        direct_reports: bool = True,
        internet_research: bool = True,
        classify: bool = True,
        reading_files_offered: bool = True,
        web_fetch_offered: bool = True,
        ui_locale_context: str = "",
        chart_blocks: bool = False,
    ) -> str:
        """``fullstack_offered`` False (`live_app_slots.fullstack_offered`)
        leaves out the fullstack types, the backend section and the backend
        skill's line: nothing on this deployment would start the app's
        backend. ``internet_research`` False
        (`ChatSessionConfig.internet_research_enabled`) swaps the internet
        guidance for "use the connected data only" and leaves out the
        public-data-sources skill's line. ``classify`` False leaves out the
        scratchpad's classify() and classify_yes_no(). A `browser` tool in
        ``tool_defs`` lists the browser skill and changes the chat prompt. With
        internet research on, a URL the user asks to see opens in the browser,
        and one they want summarized, asked about or checked is read with the
        web_fetch tool, or with requests when ``web_fetch_offered`` is False,
        as the BROWSER section's read line does (`with_browser`). With it off,
        the data sources note still lets the browser do what the user asks of
        it, and reads a page they name only there
        (`with_browser_no_internet`). ``ui_locale_context`` is
        the language line (`anton.core.llm.ui_locale.ui_locale_line`); empty
        adds nothing. ``chart_blocks`` True (`renders_chart_blocks` of the
        session's `inline_visuals`) teaches ```chartjs / ```mermaid blocks and inline
        artifacts, which only the Cowork chat draws."""
        direct_generation = any(getattr(tool, "name", "") == "generate_artifact"
                                and "name" in tool.input_schema.get("properties", {})
                                for tool in tool_defs or [])
        browser_offered = any(getattr(tool, "name", "") == "browser" for tool in tool_defs or [])
        visualizations_section = self._build_visualizations_section(
            proactive_dashboards=proactive_dashboards,
            output_dir=output_dir,
            direct_generation=direct_generation,
            direct_reports=direct_reports,
            chart_blocks=chart_blocks,
        )
        if fullstack_offered:
            artifacts_section = ARTIFACTS_PROMPT if direct_reports else NO_DIRECT_REPORTS_ARTIFACTS_PROMPT
        else:
            artifacts_section = (STATIC_ARTIFACTS_PROMPT if direct_reports
                                 else NO_DIRECT_REPORTS_STATIC_ARTIFACTS_PROMPT)
        # The single-call path has its own artifact instructions, which have no direct report path
        if direct_generation:
            from .static_artifact_prompt import ARTIFACTS, STATIC_ARTIFACTS

            artifacts_section = ARTIFACTS if fullstack_offered else STATIC_ARTIFACTS
        # With the artifact editor offered (ENG-4207), changes and repairs go to it.
        if any(getattr(tool, "name", "") == "edit_artifact" for tool in tool_defs or []):
            from anton.core.tools.edit_artifact import route_section_to_editor

            artifacts_section = route_section_to_editor(artifacts_section)

        prompt = ""

        prefix = system_prompt_context.prefix.strip()
        if prefix:
            prompt += f"{prefix}\n\n"

        conversation_discipline = (
            CONVERSATION_DISCIPLINE_ACT_FIRST if act_first
            else CONVERSATION_DISCIPLINE_ASK_FIRST
        )

        # ENG-1638: two questions, two sub-blocks. `runtime_identity_lines` say
        # what is serving THIS conversation (from the provider's response, or the
        # cannot-verify fallback); `runtime_context` says what code the agent
        # writes should call (configuration). Never one block for both.
        runtime_identity_section = build_runtime_identity_section(
            identity_lines=list(runtime_identity_lines or []),
            configured_block=system_prompt_context.runtime_context,
            product_block=list(product_lines) if product_lines else None,
        )
        if internet_research and browser_offered and web_fetch_offered:
            chat_prompt = BROWSER_CHAT_SYSTEM_PROMPT if classify else BROWSER_NO_CLASSIFY_CHAT_SYSTEM_PROMPT
        elif internet_research and browser_offered:
            chat_prompt = (BROWSER_NO_WEB_FETCH_CHAT_SYSTEM_PROMPT if classify
                           else BROWSER_NO_WEB_FETCH_NO_CLASSIFY_CHAT_SYSTEM_PROMPT)
        elif internet_research:
            chat_prompt = CHAT_SYSTEM_PROMPT if classify else NO_CLASSIFY_CHAT_SYSTEM_PROMPT
        elif browser_offered:
            chat_prompt = (NO_INTERNET_BROWSER_CHAT_SYSTEM_PROMPT if classify
                           else NO_INTERNET_BROWSER_NO_CLASSIFY_CHAT_SYSTEM_PROMPT)
        else:
            chat_prompt = (NO_INTERNET_CHAT_SYSTEM_PROMPT if classify
                           else NO_INTERNET_NO_CLASSIFY_CHAT_SYSTEM_PROMPT)
        prompt += chat_prompt.format(
            # PRODUCT carries the configured name. An explicit deployment must
            # not also introduce itself as Anton in the prompt's opening line.
            identity_lead="You are an AI coworker" if deployment_identity is not None else "You are Anton",
            runtime_identity_section=runtime_identity_section,
            artifacts_section=artifacts_section,
            visualizations_section=visualizations_section,
            conversation_discipline=conversation_discipline,
            conversation_started=conversation_started,
        )

        # Geography must reach direct writes and repairs even without a skill store.
        prompt += "\n\n" + GEOGRAPHY_GUIDANCE

        # Short pointer only — the full backend/fullstack contract lives in the
        # built-in `build-fullstack-backend` skill (recalled on demand).
        if fullstack_offered:
            prompt += "\n\n" + BACKEND_GENERATION_PROMPT

        tool_prompts = self._build_tool_prompts_section(tool_defs)
        if tool_prompts:
            prompt += "\n\n" + tool_prompts

        # Static note (cache-stable): the current time is no longer in the
        # system prompt — each message carries its send time as a bracketed
        # prefix, so the model reads "now" from the latest message. Keeping the
        # clock out of the prefix lets it stay byte-identical across turns.
        # The stamp carries no zone label, and a model reads a bare time as
        # the user's own: in the evening in the Americas, "today" became
        # tomorrow. The label lives here, once, rather than on each stamp,
        # whose bytes must match cowork-server's replayed history stamp.
        prompt += (
            "\n\n(Messages are prefixed with the time they were sent, in UTC, "
            "not the user's local time; that bracketed timestamp is metadata, "
            "not part of the message text.)"
        )

        # Saved skills change rarely (the built-ins plus the user's own), so
        # they stay in the shared part ahead of anything project-specific.
        procedural_memory = self._build_procedural_memory_section(
            skill_store, direct_generation=direct_generation, fullstack_offered=fullstack_offered,
            direct_reports=direct_reports, internet_research=internet_research,
            reading_files_offered=reading_files_offered, chart_blocks=chart_blocks,
            browser_offered=browser_offered,
        )
        if procedural_memory:
            prompt += procedural_memory

        # Everything below depends on the project or the conversation: stable
        # per-session content first, the volatile tail last, so within a
        # session the prefix still stays cache-stable across turns.
        session = ""
        if project_context:
            session += project_context
        if self_awareness_context:
            session += self_awareness_context
        if datasource_context:
            session += datasource_context

        suffix = system_prompt_context.suffix.strip()
        if suffix:
            session += f"\n\n{suffix}"

        # The user's UI language (ENG-4149). Per user, so not in the shared
        # part; fixed for the session, so ahead of the volatile tail; last of
        # the stable lines, so switching language re-caches the least.
        if ui_locale_context:
            session += f"\n\n{ui_locale_context}"

        # Volatile tail — LAST so everything above can be cached. Only the
        # relevance-filtered memory snapshot remains here; it changes every turn.
        if memory_context:
            session += memory_context
        # Workspace discovery (ENG-578) is volatile too — pads and files
        # change between turns, so it must never sit in the cached prefix.
        if workspace_context:
            session += workspace_context

        if session.strip():
            prompt += SESSION_CONTEXT_MARKER + session.lstrip("\n")
        return prompt


__all__ = ["ChatSystemPromptBuilder", "SystemPromptContext", "SESSION_CONTEXT_MARKER"]
