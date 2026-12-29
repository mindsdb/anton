"""Per-connection tool access governance: fail-closed read/write/none
filtering.

This filtering step — deciding which of an MCP server's tools even get
registered for a given connection — *is* the complete governance mechanism
for this feature. It's a static, pre-declared per-connection setting, not a
live approval flow, so it needs none of the machinery (prompts, per-action
dynamic gating) that ``anton/core/dispatch/``'s deleted orchestration layer
would have provided — that layer was never wired into any production
entrypoint in this repo or in cowork-server and was removed outright
(commit ``59bae27d``, "Cleanup dispatch"). There is no stub to extend here,
and no need to rebuild one.

A naming heuristic (``get_``/``search_`` -> read, ``manage_`` -> write) was
considered and rejected: HubSpot's own tool names break it in both
directions (``read_campaign_data`` uses a prefix in neither bucket,
``tool_guidance`` has no verb prefix at all, and ``manage_onboarding``'s
description reads as partly read despite its write-shaped name). A
hardcoded table is the right shape instead — kept with a **fail-closed
default**: any tool name not in the table, including ones a provider adds
later, is treated as write-tier and only surfaces for a `write`-mode
connection. It never falls through to read just because it looks harmless.

**Live-verified 2026-09-15** (ENG-1816) against a real HubSpot MCP Auth App
+ test account (`anton/core/mcp/client.py`'s `McpSession` pointed directly
at `https://mcp.hubspot.com`, bypassing Stage 2/3 entirely) — the table
below reflects that live `tools/list()` response, not just the original
doc. Confirmed the fail-closed default works as intended: 5 tools this
account's server advertised that weren't yet in this table (AEO/intent
features added since the table was first drafted) were correctly excluded
from a read-mode connection's registered tools until classified here.

Two verification passes, same day: the first grant only carried read-level
CRM scopes, so `manage_crm_objects` (the primary "write a CRM record" tool)
was entirely absent from `tools/list()` — `get_user_details` showed
`CONTACT`/`DEAL`/`COMPANY`/etc. as `"write": "REQUIRES_REAUTHORIZATION"`.
After enabling the `crm.objects.{contacts,companies,deals}.write` scopes on
the app (HubSpot gates optional scopes per-app before they're even
selectable at consent time) and re-authorizing with those three checked,
`manage_crm_objects` appeared live, correctly write-tier, and
`get_user_details` confirmed `CONTACT`/`COMPANY`/`DEAL` all flipped to
`"write": "AVAILABLE"`. The live tool list now matches this table exactly
in both directions (no unclassified extras, no stale entries).

`query_crm_data` (SQL-shaped) and `manage_onboarding` (its own description
contradicts its write-shaped name) are the two the original source doc left
ambiguous; both are kept on the safe side of the line they're closest to.

A second table, ``TOOL_OUTPUT``, says what each read-tier tool returns:
``"records"`` (the customer's own data, such as CRM objects, campaign or
email analytics) or ``"metadata"`` (docs, schema, property definitions,
account or user details). The access tier answers "may this connection call
it"; this table answers "is its output evidence for a figure in an answer".
A caller that attributes an answer's numbers to tool calls, such as
cowork-server's figure sources, should count only ``returns_records``
tools, so a limit quoted from ``tool_guidance`` or a ``displayOrder`` from
``get_properties`` never reads as a sourced figure. Write-tier tools stay
out of it too. Some also view data (``manage_aeo_prompts`` can view tracked
prompts), but a tool's name can't tell a view from a write, so none of
their output counts. The same fail-closed default applies: an unlisted tool
or engine returns no records.
"""

from __future__ import annotations

from typing import Literal

AccessMode = Literal["read", "write", "none"]
ToolOutput = Literal["records", "metadata"]

#: engine -> {tool_name: "read" | "write"}. Live-verified 2026-09-15 against
#: a real HubSpot MCP Auth App with both read- and write-scoped grants (see
#: module docstring) — not doc-derived anymore. `render_landing_page_ui`,
#: `render_asset`, and `manage_blog_post` (all in the original doc-derived
#: table) never appeared in either live `tools/list()` run — removed here as
#: stale. If a future live check shows them again, re-add with their
#: original classification (read/read/write). A new read-tier tool also
#: needs a TOOL_OUTPUT entry (below) saying whether it returns records.
TOOL_ACCESS: dict[str, dict[str, str]] = {
    "hubspot": {
        # READ
        "get_user_details": "read",
        "get_organization_details": "read",
        "discover_hubspot_schema": "read",
        "search_crm_objects": "read",
        "get_crm_objects": "read",
        "query_crm_data": "read",
        "search_properties": "read",
        "get_properties": "read",
        "search_owners": "read",
        "get_campaign_attribution_reports": "read",
        "read_campaign_data": "read",
        "search_conversations": "read",
        "get_conversation_channel_metadata": "read",
        "get_marketing_email_analytics": "read",
        "get_content_analytics_report": "read",
        "tool_guidance": "read",
        # Confirmed live 2026-09-15: pure-query tools (AGGREGATE/SEARCH/LIST
        # operations only, no create/update shape in their schema).
        "get_aeo_metrics": "read",
        "search_intent_signals": "read",
        # WRITE
        "manage_crm_objects": "write",  # confirmed live 2026-09-15 with a write-scoped grant
        "manage_campaign_objects": "write",
        "manage_marketing_email": "write",
        "manage_landing_page": "write",
        "submit_feedback": "write",
        # Confirmed live 2026-09-15: each has an explicit create/mutate
        # operation (manage_segment: CreateStaticSegmentOperation /
        # AddMembersOperation; manage_aeo_prompts: CREATE;
        # manage_aeo_recommendations: START_ACTION, e.g. "publish a blog post").
        "manage_segment": "write",
        "manage_aeo_prompts": "write",
        "manage_aeo_recommendations": "write",
        # WRITE-GATED, AMBIGUOUS (1) — name says write, description reads as
        # partly read ("assess... and guide"); fail closed to write.
        "manage_onboarding": "write",
    },
    # Notion lists only its read tools here; everything else (page/database
    # writes, agent sessions, skills) is write-tier by the fail-closed default.
    # Every registered tool's schema is resent on every LLM call, and all 49
    # Notion tools came to ~57k tokens, enough to stall smaller models when
    # another connector was connected too; these come to ~13k, about 8k of
    # it `notion-query-data-sources`, the only tool that reads one database's
    # rows on every plan.
    "notion": {
        "notion-search": "read",
        "notion-fetch": "read",
        "notion-get-comments": "read",
        "notion-get-users": "read",
        "notion-get-teams": "read",
        "notion-get-self": "read",
        "notion-list-private-pages": "read",
        "notion-list-shared-pages": "read",
        "notion-list-favorite-pages": "read",
        "notion-list-recent-pages": "read",
        "notion-query-data-sources": "read",
        "notion-query-multiple-data-sources": "read",
        "notion-memory-search": "read",
        "notion-get-file-download-urls": "read",
    },
    # From a live tools/list (2026-11-19, 27 tools).
    "slack": {
        # READ
        "slack_search_public": "read",
        "slack_search_public_and_private": "read",
        "slack_search_channels": "read",
        "slack_search_users": "read",
        "slack_search_emojis": "read",
        "slack_read_channel": "read",
        "slack_read_thread": "read",
        "slack_list_channel_members": "read",
        "slack_list_user_channels": "read",
        "slack_read_user_profile": "read",
        "slack_get_reactions": "read",
        "slack_read_canvas": "read",
        "slack_read_list": "read",
        "slack_read_file": "read",
        # WRITE: listed to record the classification; any tool not marked
        # "read" is write-tier anyway.
        "slack_send_message": "write",
        "slack_schedule_message": "write",
        "slack_send_message_draft": "write",
        "slack_add_reaction": "write",
        "slack_create_conversation": "write",
        "slack_create_canvas": "write",
        "slack_update_canvas": "write",
        "slack_create_list": "write",
        "slack_update_list": "write",
        "slack_add_list_record": "write",
        "slack_update_list_record": "write",
        # Reserves an upload slot for a new file; despite the name, a write.
        "slack_get_file_upload_url": "write",
        "slack_complete_file_upload": "write",
    },
    "linear": {
        # Live-listed 2026-10-30 with a Cowork OAuth connector token: 84
        # tools. Every read tool carries a read-only hint except `whoami`,
        # which only returns the connected user. The 11 tools for homes,
        # review criteria, document sharing and review findings were listed
        # 2026-12-13 (95 tools in all) and rated by their descriptions: the
        # two list tools only read.
        # READ
        "extract_images": "read",
        "get_agent_skill": "read",
        "get_attachment": "read",
        "get_diff": "read",
        "get_diff_threads": "read",
        "get_document": "read",
        "get_initiative": "read",
        "get_issue": "read",
        "get_issue_status": "read",
        "get_milestone": "read",
        "get_notifications": "read",
        "get_project": "read",
        "get_release": "read",
        "get_release_note": "read",
        "get_status_updates": "read",
        "get_team": "read",
        "get_template": "read",
        "get_triage_responsibility": "read",
        "get_user": "read",
        "get_workspace": "read",
        "list_agent_skills": "read",
        "list_comments": "read",
        "list_custom_views": "read",
        "list_customer_needs": "read",
        "list_customers": "read",
        "list_cycles": "read",
        "list_diffs": "read",
        "list_documents": "read",
        "list_home_resources": "read",
        "list_initiative_labels": "read",
        "list_initiatives": "read",
        "list_issue_labels": "read",
        "list_issue_statuses": "read",
        "list_issues": "read",
        "list_milestones": "read",
        "list_project_labels": "read",
        "list_projects": "read",
        "list_release_notes": "read",
        "list_release_pipelines": "read",
        "list_releases": "read",
        "list_review_criteria": "read",
        "list_teams": "read",
        "list_templates": "read",
        "list_users": "read",
        "search_documentation": "read",
        "whoami": "read",
        # The same server also serves a second set of names. These were rated
        # 2026-12-29 by their descriptions, which say they only read. The set's
        # other tools, its writes included, stay unlisted and so count as writes.
        "AggregateCustomerRequests": "read",
        "AggregateInitiatives": "read",
        "AggregateProjects": "read",
        "CheckTriageResponsibility": "read",
        "DescribeEntityTypes": "read",
        "ExtractImages": "read",
        "GetCurrentUser": "read",
        "GetProjectUpdateDraft": "read",
        "GetPullRequestCheckLogs": "read",
        "GetPullRequestDiff": "read",
        "GetPullRequestFile": "read",
        "GetRiskAssessment": "read",
        "ListCycles": "read",
        "ListDocuments": "read",
        "ListIssueLabels": "read",
        "ListIssues": "read",
        "ListProjectUpdates": "read",
        "ListProjects": "read",
        "ListPullRequests": "read",
        "ListTeams": "read",
        "ListUsers": "read",
        "QueryInitiativeActivity": "read",
        "QueryIssueActivity": "read",
        "QueryProjectActivity": "read",
        "ReadCodingSessionTrace": "read",
        "ReadFile": "read",
        "ReadSkillGuide": "read",
        "RetrieveEntities": "read",
        "SearchDocumentation": "read",
        "SearchEntities": "read",
        "SuggestIssueProperties": "read",
        "ViewImage": "read",
        # WRITE
        "create_attachment": "write",
        "create_attachment_from_upload": "write",
        "create_initiative_label": "write",
        "create_issue_label": "write",
        "delete_attachment": "write",
        "delete_comment": "write",
        "delete_customer": "write",
        "delete_customer_need": "write",
        "delete_diff_comment": "write",
        "delete_home_resource": "write",
        "delete_review_criterion": "write",
        "delete_status_update": "write",
        "mark_notification": "write",
        "merge_diff": "write",
        "prepare_attachment_upload": "write",
        "prepare_file_upload": "write",
        "request_linear_review": "write",
        "resolve_diff_thread": "write",
        "restore_initiative_label": "write",
        "restore_issue_label": "write",
        "restore_project_label": "write",
        "retire_initiative_label": "write",
        "retire_issue_label": "write",
        "retire_project_label": "write",
        "save_comment": "write",
        "save_customer": "write",
        "save_customer_need": "write",
        "save_diff_comment": "write",
        "save_document": "write",
        "save_home_pin": "write",
        "save_home_section": "write",
        "save_initiative": "write",
        "save_initiative_label": "write",
        "save_issue": "write",
        "save_issue_label": "write",
        "save_milestone": "write",
        "save_project": "write",
        "save_project_label": "write",
        "save_release": "write",
        "save_release_note": "write",
        "save_review_criterion": "write",
        "save_status_update": "write",
        "share_document": "write",
        "share_issue": "write",
        "submit_diff_review": "write",
        "unshare_document": "write",
        "unshare_issue": "write",
        "update_diff": "write",
        "update_diff_finding": "write",
    },
    "github": {
        # Live-listed 2026-10-30 with a classic OAuth `repo` token: the read
        # tier is exactly what `/mcp/readonly` serves (28 tools) and agrees
        # with every tool's read-only hint. `ui_get` carries a read-only hint
        # too: in github/github-mcp-server's `pkg/github/ui_tools.go` it only
        # lists labels, assignees, milestones, issue types, branches, issue
        # fields and reviewers for the server's own app views.
        # READ
        "get_commit": "read",
        "get_file_contents": "read",
        "get_label": "read",
        "get_latest_release": "read",
        "get_me": "read",
        "get_release_by_tag": "read",
        "get_tag": "read",
        "get_team_members": "read",
        "get_teams": "read",
        "issue_read": "read",
        "list_branches": "read",
        "list_commits": "read",
        "list_issue_fields": "read",
        "list_issue_types": "read",
        "list_issues": "read",
        "list_pull_requests": "read",
        "list_releases": "read",
        "list_repository_collaborators": "read",
        "list_tags": "read",
        "pull_request_read": "read",
        "run_secret_scanning": "read",
        "search_code": "read",
        "search_commits": "read",
        "search_issues": "read",
        "search_pull_requests": "read",
        "search_repositories": "read",
        "search_users": "read",
        "ui_get": "read",
        # WRITE
        "add_comment_to_pending_review": "write",
        "add_issue_comment": "write",
        "add_reply_to_pull_request_comment": "write",
        "create_branch": "write",
        "create_or_update_file": "write",
        "create_pull_request": "write",
        "create_repository": "write",
        "delete_file": "write",
        "fork_repository": "write",
        "issue_write": "write",
        "merge_pull_request": "write",
        "pull_request_review_write": "write",
        "push_files": "write",
        "request_copilot_review": "write",
        "sub_issue_write": "write",
        "update_issue_comment": "write",
        "update_pull_request": "write",
        "update_pull_request_branch": "write",
    },
}


#: engine -> {tool_name: "records" | "metadata"} for every read-tier tool in
#: TOOL_ACCESS (a test keeps the two in step). "records" means the output is
#: the customer's own data; "metadata" means docs, schema or account details
#: whose numbers (limits, display orders, ids) are not figures about the
#: business. Write-tier tools are not listed (see module docstring).
TOOL_OUTPUT: dict[str, dict[str, ToolOutput]] = {
    "hubspot": {
        # RECORDS
        "search_crm_objects": "records",  # CRM objects matching filters
        "get_crm_objects": "records",  # CRM objects by id
        "query_crm_data": "records",  # SQL-shaped query over CRM objects
        "read_campaign_data": "records",  # campaign analytics, asset metrics, contact ids
        "get_campaign_attribution_reports": "records",  # attributed revenue/contacts
        "get_marketing_email_analytics": "records",  # sends, opens, clicks
        "get_content_analytics_report": "records",  # page/blog views, sessions
        "get_aeo_metrics": "records",  # AI-answer (AEO) visibility metrics
        "search_intent_signals": "records",  # buyer intent signals
        "search_conversations": "records",  # inbox threads and messages
        # METADATA
        "tool_guidance": "metadata",  # HubSpot's usage docs for its own tools
        "discover_hubspot_schema": "metadata",  # object types and associations
        "get_properties": "metadata",  # property definitions
        "search_properties": "metadata",  # property definitions
        "get_user_details": "metadata",  # the connected user and their scopes
        "get_organization_details": "metadata",  # the HubSpot account itself
        "search_owners": "metadata",  # the portal's users (owner ids, names)
        "get_conversation_channel_metadata": "metadata",  # inbox channel config
    },
    "notion": {
        # RECORDS
        "notion-search": "records",  # matching pages with content snippets
        "notion-fetch": "records",  # a page's or database's full content
        "notion-get-comments": "records",  # comments on a page
        "notion-query-data-sources": "records",  # one database's rows
        "notion-query-multiple-data-sources": "records",  # rows across databases
        "notion-memory-search": "records",  # workspace content matches
        # METADATA
        "notion-get-users": "metadata",  # workspace members
        "notion-get-teams": "metadata",  # teamspaces
        "notion-get-self": "metadata",  # the connected bot user
        "notion-list-private-pages": "metadata",  # page titles and ids
        "notion-list-shared-pages": "metadata",  # page titles and ids
        "notion-list-favorite-pages": "metadata",  # page titles and ids
        "notion-list-recent-pages": "metadata",  # page titles and ids
        "notion-get-file-download-urls": "metadata",  # signed file links
    },
    "slack": {
        # RECORDS
        "slack_search_public": "records",  # matching messages and files
        "slack_search_public_and_private": "records",  # matching messages and files
        "slack_read_channel": "records",  # a channel's messages
        "slack_read_thread": "records",  # a thread's messages
        "slack_get_reactions": "records",  # reactions on a message
        "slack_read_canvas": "records",  # a canvas's content
        "slack_read_list": "records",  # a list's items
        "slack_read_file": "records",  # a file's content
        # METADATA
        "slack_search_channels": "metadata",  # channel names and ids
        "slack_search_users": "metadata",  # workspace members
        "slack_search_emojis": "metadata",  # custom emoji
        "slack_list_channel_members": "metadata",  # a channel's members
        "slack_list_user_channels": "metadata",  # a user's channels
        "slack_read_user_profile": "metadata",  # a member's profile
    },
    "linear": {
        # RECORDS
        "extract_images": "records",
        "get_attachment": "records",
        "get_diff": "records",
        "get_diff_threads": "records",
        "get_document": "records",
        "get_initiative": "records",
        "get_issue": "records",
        "get_milestone": "records",
        "get_notifications": "records",
        "get_project": "records",
        "get_release": "records",
        "get_release_note": "records",
        "get_status_updates": "records",
        "list_comments": "records",
        "list_customer_needs": "records",
        "list_customers": "records",
        "list_cycles": "records",
        "list_diffs": "records",
        "list_documents": "records",
        "list_initiatives": "records",
        "list_issues": "records",
        "list_milestones": "records",
        "list_projects": "records",
        "list_release_notes": "records",
        "list_releases": "records",
        "AggregateCustomerRequests": "records",
        "AggregateInitiatives": "records",
        "AggregateProjects": "records",
        "ExtractImages": "records",
        "GetProjectUpdateDraft": "records",
        "GetPullRequestCheckLogs": "records",
        "GetPullRequestDiff": "records",
        "GetPullRequestFile": "records",
        "ListCycles": "records",
        "ListDocuments": "records",
        "ListIssues": "records",
        "ListProjectUpdates": "records",
        "ListProjects": "records",
        "ListPullRequests": "records",
        "QueryInitiativeActivity": "records",
        "QueryIssueActivity": "records",
        "QueryProjectActivity": "records",
        "ReadCodingSessionTrace": "records",
        "ReadFile": "records",
        "RetrieveEntities": "records",
        "SearchEntities": "records",
        "ViewImage": "records",
        # METADATA
        "get_agent_skill": "metadata",
        "get_issue_status": "metadata",
        "get_team": "metadata",
        "get_template": "metadata",
        "get_triage_responsibility": "metadata",
        "get_user": "metadata",
        "get_workspace": "metadata",
        "list_agent_skills": "metadata",
        "list_custom_views": "metadata",
        "list_home_resources": "metadata",  # a home's sections and pinned documents and links
        "list_initiative_labels": "metadata",
        "list_issue_labels": "metadata",
        "list_issue_statuses": "metadata",
        "list_project_labels": "metadata",
        "list_release_pipelines": "metadata",
        "list_review_criteria": "metadata",  # Linear Review's criteria settings
        "list_teams": "metadata",
        "list_templates": "metadata",
        "list_users": "metadata",
        "search_documentation": "metadata",
        "whoami": "metadata",
        "CheckTriageResponsibility": "metadata",
        "DescribeEntityTypes": "metadata",
        "GetCurrentUser": "metadata",
        "GetRiskAssessment": "metadata",
        "ListIssueLabels": "metadata",
        "ListTeams": "metadata",
        "ListUsers": "metadata",
        "ReadSkillGuide": "metadata",
        "SearchDocumentation": "metadata",
        "SuggestIssueProperties": "metadata",
    },
    "github": {
        # RECORDS
        "get_commit": "records",
        "get_file_contents": "records",
        "get_latest_release": "records",
        "get_release_by_tag": "records",
        "get_tag": "records",
        "issue_read": "records",
        "list_branches": "records",
        "list_commits": "records",
        "list_issues": "records",
        "list_pull_requests": "records",
        "list_releases": "records",
        "list_tags": "records",
        "pull_request_read": "records",
        "search_code": "records",
        "search_commits": "records",
        "search_issues": "records",
        "search_pull_requests": "records",
        # METADATA
        "get_label": "metadata",
        "get_me": "metadata",
        "get_team_members": "metadata",
        "get_teams": "metadata",
        "list_issue_fields": "metadata",
        "list_issue_types": "metadata",
        "list_repository_collaborators": "metadata",
        "run_secret_scanning": "metadata",
        "search_repositories": "metadata",
        "search_users": "metadata",
        "ui_get": "metadata",  # picker data: labels, assignees, milestones, branches, reviewers
    },
}


def allowed_for_mode(engine: str, tool_name: str, access_mode: AccessMode) -> bool:
    """Whether `tool_name` should be registered for a connection at `access_mode`.

    `none` allows nothing (and callers should skip listing tools remotely at
    all for it — see `registry.discover_tool_defs`). `read` allows only
    tools this engine's table classifies "read"; an unrecognized name is
    never treated as read. `write` allows everything this engine advertises.
    """
    if access_mode == "none":
        return False
    if access_mode == "write":
        return True
    return TOOL_ACCESS.get(engine, {}).get(tool_name) == "read"


def returns_records(*, engine: str, tool: str) -> bool:
    """Whether `tool`'s output is the customer's own records, the only kind
    of output that counts as evidence for a figure in an answer.

    True only for a read-tier tool this engine's TOOL_OUTPUT marks
    "records". False for metadata tools, write-tier tools, and any tool or
    engine TOOL_OUTPUT does not list. `tool` is the bare tool name; split a
    registered name with `names.parse_namespaced_tool_name` first.
    """
    if not allowed_for_mode(engine, tool, "read"):
        return False
    return TOOL_OUTPUT.get(engine, {}).get(tool) == "records"
