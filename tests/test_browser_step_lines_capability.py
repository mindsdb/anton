"""`browser_step_lines` is a capability the host declares: whether it draws the
browser tool's step lines and wait status inside its browser row. The lines
themselves are pinned in test_browser_tool.py."""
from __future__ import annotations

import json

from tests.test_tool_messages_capability import cloud_session_config


def test_the_flag_defaults_off_and_lands_on_the_session(make_session):
    from anton.core.session import ChatSessionConfig

    assert ChatSessionConfig.__dataclass_fields__["browser_step_lines"].default is False
    assert make_session().browser_step_lines is False
    assert make_session(browser_step_lines=True).browser_step_lines is True


def test_the_cloud_request_reads_it_only_as_a_json_true():
    from anton.cloud_turn.contract import TurnRequestV1

    base = {"protocol_version": 1, "conversation_id": "c", "input": "hi"}
    assert TurnRequestV1.from_json(json.dumps(base)).browser_step_lines is False
    assert TurnRequestV1.from_json(json.dumps({**base, "browser_step_lines": True})).browser_step_lines is True
    assert TurnRequestV1.from_json(json.dumps({**base, "browser_step_lines": "true"})).browser_step_lines is False


def test_the_pod_passes_it_to_the_session(tmp_path, monkeypatch):
    assert cloud_session_config(tmp_path, monkeypatch).browser_step_lines is False
    assert cloud_session_config(tmp_path, monkeypatch, browser_step_lines=True).browser_step_lines is True


def test_the_cloud_contract_documents_it():
    from anton.cloud_turn import contract

    assert "browser_step_lines" in (contract.__doc__ or "")
