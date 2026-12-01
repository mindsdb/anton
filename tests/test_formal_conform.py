"""Live `everystate conform` trace-conformance tests against real `mindsdb/anton` code.

Each test drives an unmodified Python module in `anton` / `anton_state`, records a
JSONL trace of its observed actions and state, and checks that trace against the
corresponding TLA+ spec in `formal/tla/` using `everystate conform`:

- Clean runs MUST conform (exit 0) to the canonical target-design `.cfg`.
- Confirmed current-code bug reproductions verify BOTH:
  1. The current-code model (`*Current_*.cfg`) faithfully catches the live trace
     as an invariant violation (exit 12).
  2. Strict conformance against the target-design `.cfg` (exit 0) is tracked with
     `@pytest.mark.xfail(strict=True, ...)` so PR 1 stays green while follow-up
     bugfix PRs flip each xfail to a permanent passing conformance check.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import threading
import unittest.mock as mock
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TLA_DIR = REPO_ROOT / "formal" / "tla"


def _everystate_cmd() -> list[str] | None:
    env_bin = os.environ.get("EVERYSTATE_BIN", "").strip()
    if env_bin:
        return [env_bin]
    direct = shutil.which("everystate")
    if direct:
        return [direct]
    return None


def _require_everystate() -> list[str]:
    cmd = _everystate_cmd()
    if cmd is not None:
        return cmd
    msg = (
        "everystate CLI not found (install `everystate@0.4.6` or set EVERYSTATE_BIN). "
        "Skipping conformance checks outside the `formal-verification` CI job."
    )
    if os.environ.get("ANTON_REQUIRE_FORMAL") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


def _conform(tmp_path: Path, name: str, rows: list[dict], spec: str, cfg: str) -> tuple[int, str]:
    cmd = _require_everystate()
    trace_path = tmp_path / name
    with trace_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    proc = subprocess.run(
        [*cmd, "conform", "-trace", str(trace_path), "-config", str(TLA_DIR / cfg), str(TLA_DIR / spec)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


# ---------------------------------------------------------------------------
# 1. `anton_state.sqlite_driver.SQLiteDriver` <-> `StateStore.tla`
# ---------------------------------------------------------------------------


def _record_sqlite_aba_trace(tmp_path: Path) -> list[dict]:
    from anton_state.schema import Attr, StateSchema
    from anton_state.sqlite_driver import SQLiteDriver

    schema = StateSchema(pk=Attr(name="id"), ttl_attribute="ttl")
    now = [0.001]  # int(0.001 * 1000) == 1
    with mock.patch("anton_state.sqlite_driver.time.time", side_effect=lambda: now[0]):
        drv = SQLiteDriver(str(tmp_path / "aba.db"), schema)
        rows: list[dict] = [{"state": {"clock": 1, "rowExists": False, "rowVer": 0}}]
        drv.put({"id": "k1", "val": "B1"}, if_not_exists=False, if_version=None)
        it1 = drv.get("k1", None, consistent=True)
        assert it1 is not None
        rows.append({"action": "ClientBPutUnconditional", "state": {"clock": 1, "rowExists": True, "rowVal": "B", "rowVer": it1["_v"]}})
        seen_a = drv.get("k1", None, consistent=True)
        assert seen_a is not None
        rows.append({"action": "ClientAGet", "state": {"clientHasRead": True, "clientReadVer": seen_a["_v"]}})
        drv.put({"id": "k1", "val": "B2"}, if_not_exists=False, if_version=None)
        it2 = drv.get("k1", None, consistent=True)
        assert it2 is not None
        rows.append({"action": "ClientBPutUnconditional", "state": {"clock": 1, "rowExists": True, "rowVal": "B", "rowVer": it2["_v"]}})
        try:
            drv.put({"id": "k1", "val": "A"}, if_not_exists=False, if_version=seen_a["_v"])
            it3 = drv.get("k1", None, consistent=True)
            assert it3 is not None
            rows.append({"action": "ClientAPutIfVersion", "state": {"rowExists": True, "rowVal": "A", "rowVer": it3["_v"]}})
        except Exception:
            pass
    return rows


def test_conform_sqlite_driver_clean(tmp_path: Path) -> None:
    from anton_state.schema import Attr, StateSchema
    from anton_state.sqlite_driver import SQLiteDriver

    schema = StateSchema(pk=Attr(name="id"), ttl_attribute="ttl")
    with mock.patch("anton_state.sqlite_driver.time.time", return_value=0.001):
        drv = SQLiteDriver(str(tmp_path / "ok.db"), schema)
        rows: list[dict] = [{"state": {"clock": 1, "rowExists": False, "rowVer": 0}}]
        drv.put({"id": "k1", "val": "B"}, if_not_exists=False, if_version=None)
        it = drv.get("k1", None, consistent=True)
        assert it is not None
        rows.append({"action": "ClientBPutUnconditional", "state": {"clock": 1, "rowExists": True, "rowVal": "B", "rowVer": it["_v"]}})
        rows.append({"action": "ClientAGet", "state": {"clientHasRead": True, "clientReadVer": it["_v"]}})
        drv.put({"id": "k1", "val": "A"}, if_not_exists=False, if_version=it["_v"])
        it2 = drv.get("k1", None, consistent=True)
        assert it2 is not None
        rows.append({"action": "ClientAPutIfVersion", "state": {"rowExists": True, "rowVal": "A", "rowVer": it2["_v"], "abaLostUpdate": False}})
    code, out = _conform(tmp_path, "sqlite_ok.jsonl", rows, "StateStore.tla", "StateStore.cfg")
    assert code == 0, out


def test_conform_sqlite_driver_aba_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_sqlite_aba_trace(tmp_path)
    code, out = _conform(tmp_path, "sqlite_aba_cur.jsonl", rows, "StateStore.tla", "StateStoreCurrent_ABA.cfg")
    assert code == 12 and "NoABALostUpdate" in out, out


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: sqlite_driver.py:94-100 same-ms ABA lost update")
def test_conform_sqlite_driver_aba_against_target_spec(tmp_path: Path) -> None:
    rows = _record_sqlite_aba_trace(tmp_path)
    code, out = _conform(tmp_path, "sqlite_aba_tgt.jsonl", rows, "StateStore.tla", "StateStore.cfg")
    assert code == 0, out


def _record_sqlite_v0_trace(tmp_path: Path) -> list[dict]:
    from anton_state.schema import Attr, StateSchema
    from anton_state.sqlite_driver import SQLiteDriver

    schema = StateSchema(pk=Attr(name="id"), ttl_attribute="ttl")
    with mock.patch("anton_state.sqlite_driver.time.time", return_value=0.001):
        drv = SQLiteDriver(str(tmp_path / "v0.db"), schema)
        rows: list[dict] = [{"state": {"clock": 1, "rowExists": False, "rowVer": 0}}]
        try:
            res = drv.update("k1", None, set_fields={"val": "A"}, add_fields=None, if_version=0)
            rows.append({"action": "ClientAUpdateIfVersionZero", "state": {"rowExists": True, "rowVal": "A", "rowVer": res["_v"]}})
        except Exception:
            pass
    return rows


def test_conform_sqlite_driver_update_v0_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_sqlite_v0_trace(tmp_path)
    code, out = _conform(tmp_path, "sqlite_v0_cur.jsonl", rows, "StateStore.tla", "StateStoreCurrent_UpdateV0.cfg")
    assert code == 12 and "UpdateIfVersionRequiresExisting" in out, out


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: sqlite_driver.py:204-206,245 update(if_version=0) creates absent row")
def test_conform_sqlite_driver_update_v0_against_target_spec(tmp_path: Path) -> None:
    rows = _record_sqlite_v0_trace(tmp_path)
    code, out = _conform(tmp_path, "sqlite_v0_tgt.jsonl", rows, "StateStore.tla", "StateStore.cfg")
    assert code == 0, out


# ---------------------------------------------------------------------------
# 2. `anton.cloud_turn.addons.CloudAddons` + `ChatSession` <-> `CloudAddons.tla`
# ---------------------------------------------------------------------------


def _make_addon_session():
    from anton.core.session import ChatSession

    s = ChatSession.__new__(ChatSession)
    s._user_input_lock = threading.Lock()
    s._user_input_turn_running = False
    s._history = []
    s.on_user_input_read = None
    s.on_user_input_ready = None
    s._reset_user_inputs()
    return s


def test_conform_cloud_addons_clean(tmp_path: Path) -> None:
    from anton.cloud_turn.addons import CloudAddons
    from anton.core.llm.provider import StreamComplete

    events: list[dict] = []
    s = _make_addon_session()
    addons = CloudAddons(events.append)
    addons.attach(s, announce=True)
    rows: list[dict] = [{"state": {"turnState": "before"}}]
    s._user_input_turn_running = True
    rows.append({"action": "TurnStart", "state": {"turnState": "running"}})
    addons.deliver({"kind": "addon", "addon_id": "a1", "text": "check Q4", "decided_by": "u1"})
    rows.append({"action": "DeliverAdd", "params": ["a1"], "state": {"addonState": {"a1": events[-1]["state"], "...": 0}}})
    assert s._take_user_input_block() is not None
    rows.append({"action": "TakeBlock", "params": ["a1"], "state": {"qState": {"a1": "in_flight", "...": 0}}})
    s._confirm_user_inputs_read(StreamComplete(response=None))  # type: ignore[arg-type]
    rows.append({"action": "ModelComplete", "state": {"addonState": {"a1": events[-1]["state"], "...": 0}, "emittedRead": {"a1": True, "...": 0}}})
    addons.return_unread()
    rows.append({"action": "TurnEndReturnUnread", "state": {"turnState": "ended"}})
    code, out = _conform(tmp_path, "addons_ok.jsonl", rows, "CloudAddons.tla", "CloudAddons.cfg")
    assert code == 0, out


def _record_addons_withdraw_returned_trace() -> list[dict]:
    from anton.cloud_turn.addons import CloudAddons

    events: list[dict] = []
    s = _make_addon_session()
    addons = CloudAddons(events.append)
    addons.attach(s, announce=True)
    rows: list[dict] = [{"state": {"turnState": "before"}}]
    s._user_input_turn_running = True
    rows.append({"action": "TurnStart", "state": {"turnState": "running"}})
    addons.deliver({"kind": "addon", "addon_id": "a1", "text": "cancel that", "decided_by": "u1"})
    rows.append({"action": "DeliverAdd", "params": ["a1"], "state": {"addonState": {"a1": events[-1]["state"], "...": 0}}})
    blk = s._take_user_input_block()
    assert blk is not None
    s._history.append({"role": "user", "content": [blk]})
    rows.append({"action": "TakeBlock", "params": ["a1"], "state": {"qState": {"a1": "in_flight", "...": 0}}})
    addons.deliver({"kind": "addon_withdraw", "addon_id": "a1", "request_id": "r1"})
    rows.append({"action": "DeliverWithdraw", "params": ["a1"], "state": {"emittedAlreadyRead": {"a1": events[-1]["state"] == "already_read", "...": 0}}})
    addons.return_unread()
    rows.append({
        "action": "TurnEndReturnUnread",
        "state": {
            "turnState": "ended",
            "emittedReturned": {"a1": any(e["state"] == "returned" for e in events), "...": 0},
        },
    })
    return rows


def test_conform_cloud_addons_withdraw_returned_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_addons_withdraw_returned_trace()
    code, out = _conform(
        tmp_path, "addons_bug_cur.jsonl", rows, "CloudAddons.tla", "CloudAddonsCurrent_WithdrawReturned.cfg",
    )
    assert code == 12 and "NoContradictoryDisposition" in out, out


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: addons.py:144-164 + session.py:6175-6196 already_read -> returned")
def test_conform_cloud_addons_withdraw_returned_against_target_spec(tmp_path: Path) -> None:
    rows = _record_addons_withdraw_returned_trace()
    code, out = _conform(tmp_path, "addons_bug_tgt.jsonl", rows, "CloudAddons.tla", "CloudAddons.cfg")
    assert code == 0, out


# ---------------------------------------------------------------------------
# 3. `anton.core.utils.write_hold.approve_held_write` <-> `WriteHold.tla`
# ---------------------------------------------------------------------------


def _make_writehold_env():
    from anton.core.interaction.emitter import TurnEmitter
    from anton.core.utils.scratchpad import WriteGate
    from anton.core.utils.write_hold import WriteRelay

    pending_id = "0123456789abcdef0123456789abcdef"
    sha = "5e" * 32

    class SimRelay:
        def __init__(self, *, cancel_503: bool = False):
            self.state = "pending"
            self.cancel_503 = cancel_503
            self.cancels = 0
            self.sent_count = 0

        def deliver_proxy_approval(self) -> None:
            if self.state == "pending":
                self.state = "sent"
                self.sent_count += 1

        def handle(self, req: httpx.Request) -> httpx.Response:
            if req.method == "POST" and req.url.path == f"/held/{pending_id}/cancel":
                self.cancels += 1
                if self.cancel_503:
                    return httpx.Response(503, json={"error": "unavailable"})
                if self.state == "pending":
                    self.state = "cancelled"
                    return httpx.Response(200, json={"state": "cancelled"})
                return httpx.Response(409, json={"state": self.state})
            if req.method == "GET" and req.url.path == f"/held/{pending_id}":
                return httpx.Response(200, json={
                    "pending_id": pending_id,
                    "sha256": sha,
                    "host": "api.example:80",
                    "method": "POST",
                    "card_text": "POST /orders",
                    "state": self.state,
                    "expires_at": 2_000_000_000,
                    "result": (
                        {"status": 201, "body": "ok", "truncated": False, "content_type": "text/plain"}
                        if self.state == "sent"
                        else None
                    ),
                })
            return httpx.Response(404, json={"error": "not_found"})

        def client(self) -> WriteRelay:
            return WriteRelay("http://write-relay:8090", transport=httpx.MockTransport(self.handle))

    class FakeElicitor:
        supported_kinds = ("choice",)
        answer_hint = "hint"
        timeout_s = 300

        def __init__(self, fn):
            self._fn = fn

        async def begin(self, qid, req):
            pass

        async def ask(self, qid, req):
            return await self._fn(qid, req)

        async def end(self, qid):
            pass

    def make_session(elicitor):
        emitter = TurnEmitter()

        async def _emit(ev):
            await emitter.emit(ev)

        return SimpleNamespace(
            elicitor=elicitor,
            emitter=emitter,
            emit=_emit,
            answer_wait_s=0.0,
            question_count=0,
            _write_gate=WriteGate(),
            _write_relay_url="http://write-relay:8090",
            model_calls=None,
        )

    return pending_id, SimRelay, FakeElicitor, make_session


async def test_conform_write_hold_clean(tmp_path: Path) -> None:
    from anton.core.interaction.elicit import AskAnswer
    from anton.core.utils.write_hold import approve_held_write

    pending_id, SimRelay, FakeElicitor, make_session = _make_writehold_env()
    relay = SimRelay()

    async def approve_and_deliver(qid, req):
        relay.deliver_proxy_approval()
        return AskAnswer(status="answered", values=("approve",))

    sess = make_session(FakeElicitor(approve_and_deliver))
    rows: list[dict] = [{"state": {"relayState": "pending", "calls": 0, "sentCount": 0}}]
    async with relay.client() as client:
        out = await approve_held_write(sess, client, pending_id=pending_id, poll_interval_s=0.01, poll_limit_s=0.2)
        assert out.ok and out.reason == "" and relay.sent_count == 1
        rows.append({"action": "StartCall", "state": {"calls": 1, "antonPC": "eliciting"}})
        rows.append({"action": "UserApprove", "state": {"antonPC": "polling", "approvalInFlight": True}})
        rows.append({"action": "ProxyDeliversApproval", "state": {"relayState": "sent", "sentCount": 1}})
        rows.append({"action": "PollSeeSent", "state": {"antonPC": "done"}})
    code, msg = _conform(tmp_path, "wh_ok.jsonl", rows, "WriteHold.tla", "WriteHold.cfg")
    assert code == 0, msg


async def _record_write_hold_false_nothing_sent() -> list[dict]:
    from anton.core.interaction.elicit import AskAnswer
    from anton.core.utils.write_hold import approve_held_write

    pending_id, SimRelay, FakeElicitor, make_session = _make_writehold_env()
    relay = SimRelay(cancel_503=True)

    async def timeout_racing_approve(qid, req):
        return AskAnswer(status="timeout")

    sess = make_session(FakeElicitor(timeout_racing_approve))
    rows: list[dict] = [{"state": {"relayState": "pending", "calls": 0, "reportedNothingSent": False}}]
    async with relay.client() as client:
        out1 = await approve_held_write(sess, client, pending_id=pending_id, poll_interval_s=0.01, poll_limit_s=0.1)
        rows.append({"action": "StartCall", "state": {"calls": 1, "cardEverStreamed": True, "antonPC": "eliciting"}})
        rows.append({"action": "ElicitTimeoutRacingApprove", "state": {"gateUnanswered": True, "approvalInFlight": True, "dropCause": "timeout"}})
        rows.append({"action": "DropCancelUnconfirmed", "state": {"antonPC": "idle", "reportedNothingSent": out1.reason == "write_not_approved"}})
        out2 = await approve_held_write(sess, client, pending_id=pending_id, poll_interval_s=0.01, poll_limit_s=0.1)
        rows.append({"action": "StartCall", "state": {"calls": 2, "dropCause": "unanswered_earlier"}})
        rows.append({"action": "DropCancelUnconfirmed", "state": {"antonPC": "idle", "reportedNothingSent": out2.reason == "write_not_approved"}})
        relay.deliver_proxy_approval()
        rows.append({"action": "ProxyDeliversApproval", "state": {"relayState": "sent", "sentCount": relay.sent_count}})
    return rows


async def test_conform_write_hold_false_nothing_sent_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_write_hold_false_nothing_sent()
    code, msg = _conform(tmp_path, "wh_fn_cur.jsonl", rows, "WriteHold.tla", "WriteHoldCurrent_FalseNothingSent.cfg")
    assert code == 12 and "NoFalseNothingSent" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: write_hold.py:373-378 false 'Nothing was sent' on unanswered_earlier + _UNCONFIRMED")
async def test_conform_write_hold_false_nothing_sent_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_write_hold_false_nothing_sent()
    code, msg = _conform(tmp_path, "wh_fn_tgt.jsonl", rows, "WriteHold.tla", "WriteHold.cfg")
    assert code == 0, msg


async def _record_write_hold_post_stop_send() -> list[dict]:
    from anton.core.interaction.elicit import AskAnswer
    from anton.core.utils.write_hold import approve_held_write

    pending_id, SimRelay, FakeElicitor, make_session = _make_writehold_env()
    relay = SimRelay(cancel_503=False)

    async def approve_now(qid, req):
        return AskAnswer(status="answered", values=("approve",))

    sess = make_session(FakeElicitor(approve_now))
    rows: list[dict] = [{"state": {"relayState": "pending", "calls": 0, "sentCount": 0}}]
    async with relay.client() as client:
        task = asyncio.create_task(
            approve_held_write(sess, client, pending_id=pending_id, poll_interval_s=0.05, poll_limit_s=1.0)
        )
        await asyncio.sleep(0.02)
        rows.append({"action": "StartCall", "state": {"calls": 1, "antonPC": "eliciting"}})
        rows.append({"action": "UserApprove", "state": {"antonPC": "polling", "approvalInFlight": True}})
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        rows.append({"action": "StopDuringPoll", "state": {"antonPC": "stopped", "relayState": relay.state, "stoppedDuringPoll": True}})
        if relay.state == "pending":
            relay.deliver_proxy_approval()
            rows.append({"action": "ProxyDeliversApproval", "state": {"relayState": relay.state, "sentCount": relay.sent_count, "sentAfterStop": True}})
    return rows


async def test_conform_write_hold_post_stop_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_write_hold_post_stop_send()
    code, msg = _conform(tmp_path, "wh_ps_cur.jsonl", rows, "WriteHold.tla", "WriteHoldCurrent_PostStopSend.cfg")
    assert code == 12 and "NoPostStopSend" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: write_hold.py:414-440 _await_send does not cancel on CancelledError")
async def test_conform_write_hold_post_stop_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_write_hold_post_stop_send()
    code, msg = _conform(tmp_path, "wh_ps_tgt.jsonl", rows, "WriteHold.tla", "WriteHold.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 4. `anton.core.artifacts.live_app_slots.launch_live_app` <-> `LiveAppSlots.tla`
# ---------------------------------------------------------------------------


def _make_slot_fakes(tmp_path: Path):
    from anton.core.artifacts import live_app_slots as las
    from anton.core.artifacts.live_app_slots import (
        LaunchReply, LiveAppLauncher, SlotApp, SlotError, SlotRefused, SlotStatus,
    )

    slots = ("http://live-app-1:8001", "http://live-app-2:8001")
    me = LiveAppLauncher(subject="sub-ana", email="ana@example.com")

    class FakeSlot:
        def __init__(self, n: int):
            self.n = n
            self.address = slots[n - 1]
            self.boot = 1
            self.state = "empty"
            self.app: SlotApp | None = None
            self.inject_busy_once = False
            self.resets = 0

        @property
        def boot_id(self) -> str:
            return f"boot-{self.n}-{self.boot}"

        def status(self, *, timeout: float = 2.0) -> SlotStatus:
            return SlotStatus(version=1, boot_id=self.boot_id, booted_at="2026-10-21T04:00:00Z", state=self.state, app=self.app)

        def reset(self) -> None:
            self.resets += 1
            self.boot += 1
            self.state, self.app = "empty", None

        def launch(self, req: las.LaunchRequest) -> LaunchReply:
            if self.inject_busy_once:
                self.inject_busy_once = False
                self.state = "running"
                self.app = SlotApp(
                    artifact="other-app",
                    app_id="f" * 64,
                    launcher=LiveAppLauncher(subject="sub-ext", email="ext@example.com"),
                    started_at="2026-10-21T05:00:00Z",
                    expires_at="2026-10-21T12:00:00Z",
                    hashes=las.AppHashes(backend="x", requirements="x", connections="x", files="x"),
                )
                raise SlotRefused(409, SlotError(error="slot_busy"))
            files = [las.LaunchFileData(f.path, base64.b64decode(f.content_b64)) for f in req.files]
            self.state = "running"
            self.app = SlotApp(
                artifact=req.artifact,
                app_id=req.app_id,
                launcher=req.launcher,
                started_at="2026-10-21T05:00:00Z",
                expires_at="2026-10-21T12:00:00Z",
                hashes=las.app_hashes(files, req.connections),
            )
            return LaunchReply(state="running", boot_id=self.boot_id, started_at="2026-10-21T05:00:00Z", log_tail="ok")

    class FakeHost:
        def __init__(self):
            self.launcher = me
            self.launch_token = "t" * 64
            self.lock = asyncio.Lock()
            self.records = {1: "empty", 2: "empty"}
            self.cancel_ref: list[asyncio.Task | None] = [None]

        def launch_lock(self):
            return self.lock

        async def slots_full(self):
            pass

        async def slots_available(self):
            pass

        async def claim(self, slot: int):
            self.records[slot] = "claimed"

        async def launched(self, launch):
            self.records[launch.slot] = "launched"
            if self.cancel_ref[0] is not None:
                self.cancel_ref[0].cancel()
                await asyncio.sleep(0)

        async def launch_failed(self, slot: int):
            self.records[slot] = "empty"

    app_dir = tmp_path / "my-app"
    app_dir.mkdir(exist_ok=True)
    (app_dir / "backend.py").write_text("print('v1')\n", encoding="utf-8")
    (app_dir / "requirements.txt").write_text("", encoding="utf-8")
    conn_file = tmp_path / "connections.json"
    conn_file.write_text(json.dumps({"version": 1, "connections": []}), encoding="utf-8")
    env_patch = {
        las.SLOTS_ENV_VAR: ",".join(slots),
        las.CONNECTIONS_FILE_ENV_VAR: str(conn_file),
        las.ADDRESS_ENV_VAR: "http://app{n}.view.localhost:8080/",
    }
    return las, app_dir, env_patch, FakeSlot, FakeHost


async def test_conform_live_app_slots_clean(tmp_path: Path) -> None:
    las, app_dir, env_patch, FakeSlot, FakeHost = _make_slot_fakes(tmp_path)
    fakes = [FakeSlot(1), FakeSlot(2)]
    host = FakeHost()
    sess = SimpleNamespace(_live_app_host=host, _data_vault=None, _scratchpads=None)
    by_addr = {s.address: s for s in fakes}

    async def auto_approve(*a, **kw):
        return None

    with mock.patch.dict(os.environ, env_patch), \
         mock.patch.object(las, "SlotClient", side_effect=lambda addr, *, token: by_addr[addr]), \
         mock.patch.object(las, "RESET_POLL_SECONDS", 0), \
         mock.patch("anton.core.utils.scratchpad.ask_approval_card", side_effect=auto_approve):
        r1 = await las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=())
        assert r1.slot == 1
        rows = [
            {"state": {"slotState": {"s1": "empty", "s2": "empty"}, "hostRecord": {"s1": "empty", "s2": "empty"}}},
            {"action": "Phase1ReadAndCard", "params": ["w1"]},
            {"action": "Phase3AcquireAndPlan", "params": ["w1"]},
            {"action": "SendLaunchSuccess", "params": ["w1"]},
            {"action": "RecordLaunchedSuccess", "params": ["w1"], "state": {"slotState": {"s1": fakes[0].state, "s2": fakes[1].state}, "hostRecord": {"s1": host.records[1], "s2": host.records[2]}}},
        ]
    code, msg = _conform(tmp_path, "las_ok.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlots.cfg")
    assert code == 0, msg


async def _record_live_app_orphan_claim(tmp_path: Path) -> list[dict]:
    las, app_dir, env_patch, FakeSlot, FakeHost = _make_slot_fakes(tmp_path)
    fakes = [FakeSlot(1), FakeSlot(2)]
    host = FakeHost()
    sess = SimpleNamespace(_live_app_host=host, _data_vault=None, _scratchpads=None)
    by_addr = {s.address: s for s in fakes}

    async def auto_approve(*a, **kw):
        return None

    with mock.patch.dict(os.environ, env_patch), \
         mock.patch.object(las, "SlotClient", side_effect=lambda addr, *, token: by_addr[addr]), \
         mock.patch.object(las, "RESET_POLL_SECONDS", 0), \
         mock.patch("anton.core.utils.scratchpad.ask_approval_card", side_effect=auto_approve):
        await las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=())
        (app_dir / "backend.py").write_text("print('v2')\n", encoding="utf-8")
        fakes[0].inject_busy_once = True
        await las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=())
        return [
            {"state": {"slotState": {"s1": "empty", "s2": "empty"}, "hostRecord": {"s1": "empty", "s2": "empty"}}},
            {"action": "Phase1ReadAndCard", "params": ["w1"]},
            {"action": "Phase3AcquireAndPlan", "params": ["w1"]},
            {"action": "SendLaunchSuccess", "params": ["w1"]},
            {"action": "RecordLaunchedSuccess", "params": ["w1"]},
            {"action": "Phase1ReadAndCard", "params": ["w2"]},
            {"action": "Phase3AcquireAndPlan", "params": ["w2"]},
            {"action": "ClaimRunningSlot", "params": ["w2"]},
            {"action": "ResetClaimedSlot", "params": ["w2"]},
            {"action": "SendLaunchBusyRetry", "params": ["w2"]},
            {"action": "SendLaunchSuccess", "params": ["w2"]},
            {"action": "RecordLaunchedSuccess", "params": ["w2"], "state": {"lockHolder": "none", "hostRecord": {"s1": host.records[1], "s2": host.records[2]}}},
        ]


async def test_conform_live_app_orphan_claim_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_live_app_orphan_claim(tmp_path)
    code, msg = _conform(tmp_path, "las_oc_cur.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlotsCurrent_OrphanClaim.cfg")
    assert code == 12 and "NoOrphanedClaim" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: live_app_slots.py:1431-1466 orphaned claim(1) on 409 slot_busy retry")
async def test_conform_live_app_orphan_claim_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_live_app_orphan_claim(tmp_path)
    code, msg = _conform(tmp_path, "las_oc_tgt.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlots.cfg")
    assert code == 0, msg


async def _record_live_app_stop_wipe(tmp_path: Path) -> list[dict]:
    las, app_dir, env_patch, FakeSlot, FakeHost = _make_slot_fakes(tmp_path)
    fakes = [FakeSlot(1), FakeSlot(2)]
    host = FakeHost()
    sess = SimpleNamespace(_live_app_host=host, _data_vault=None, _scratchpads=None)
    by_addr = {s.address: s for s in fakes}

    async def auto_approve(*a, **kw):
        return None

    with mock.patch.dict(os.environ, env_patch), \
         mock.patch.object(las, "SlotClient", side_effect=lambda addr, *, token: by_addr[addr]), \
         mock.patch.object(las, "RESET_POLL_SECONDS", 0), \
         mock.patch("anton.core.utils.scratchpad.ask_approval_card", side_effect=auto_approve):
        task = asyncio.create_task(las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=()))
        host.cancel_ref[0] = task
        with pytest.raises(asyncio.CancelledError):
            await task
        return [
            {"state": {"slotState": {"s1": "empty", "s2": "empty"}, "hostRecord": {"s1": "empty", "s2": "empty"}}},
            {"action": "Phase1ReadAndCard", "params": ["w1"]},
            {"action": "Phase3AcquireAndPlan", "params": ["w1"]},
            {"action": "SendLaunchSuccess", "params": ["w1"]},
            {"action": "RecordLaunchedCommitThenStop", "params": ["w1"], "state": {"lockHolder": "none", "slotState": {"s1": fakes[0].state, "s2": fakes[1].state}, "hostRecord": {"s1": host.records[1], "s2": host.records[2]}}},
        ]


async def test_conform_live_app_stop_wipe_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_live_app_stop_wipe(tmp_path)
    code, msg = _conform(tmp_path, "las_sw_cur.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlotsCurrent_StopWipe.cfg")
    assert code == 12 and "HostSlotAgreement" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: live_app_slots.py:1587-1590,1468 Stop after host.launched wipes slot")
async def test_conform_live_app_stop_wipe_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_live_app_stop_wipe(tmp_path)
    code, msg = _conform(tmp_path, "las_sw_tgt.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlots.cfg")
    assert code == 0, msg


async def _record_live_app_clobber(tmp_path: Path) -> list[dict]:
    las, app_dir, env_patch, FakeSlot, FakeHost = _make_slot_fakes(tmp_path)
    fakes = [FakeSlot(1), FakeSlot(2)]
    host = FakeHost()
    sess = SimpleNamespace(_live_app_host=host, _data_vault=None, _scratchpads=None)
    by_addr = {s.address: s for s in fakes}
    w1_waiting = asyncio.Event()
    w1_release = asyncio.Event()
    card_calls = 0

    async def staggered_approve(*a, **kw):
        nonlocal card_calls
        card_calls += 1
        if card_calls == 1:
            w1_waiting.set()
            await w1_release.wait()
        return None

    (app_dir / "backend.py").write_text("print('v1-stale')\n", encoding="utf-8")
    with mock.patch.dict(os.environ, env_patch), \
         mock.patch.object(las, "SlotClient", side_effect=lambda addr, *, token: by_addr[addr]), \
         mock.patch.object(las, "RESET_POLL_SECONDS", 0), \
         mock.patch("anton.core.utils.scratchpad.ask_approval_card", side_effect=staggered_approve):
        t1 = asyncio.create_task(las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=()))
        await w1_waiting.wait()
        (app_dir / "backend.py").write_text("print('v2-newer')\n", encoding="utf-8")
        r_w2 = await las.launch_live_app(sess, slug="my-app", folder=app_dir, datasources=())
        assert r_w2.slot == 1 and fakes[0].app is not None
        v2_hash = fakes[0].app.hashes.backend
        w1_release.set()
        clobbered = False
        try:
            await t1
            assert fakes[0].app is not None
            clobbered = fakes[0].app.hashes.backend != v2_hash and fakes[0].resets == 1
        except las.LiveAppLaunchError:
            clobbered = False
        rows = [
            {"state": {"slotState": {"s1": "empty", "s2": "empty"}, "hostRecord": {"s1": "empty", "s2": "empty"}}},
            {"action": "Phase1ReadAndCard", "params": ["w1"]},
            {"action": "Phase1ReadAndCard", "params": ["w2"]},
            {"action": "Phase3AcquireAndPlan", "params": ["w2"]},
            {"action": "SendLaunchSuccess", "params": ["w2"]},
            {"action": "RecordLaunchedSuccess", "params": ["w2"], "state": {"slotBuild": {"s1": 2, "s2": 0}}},
            {"action": "Phase3AcquireAndPlan", "params": ["w1"]},
        ]
        if clobbered:
            rows.append({"action": "ClaimRunningSlot", "params": ["w1"], "state": {"clobberedNewer": True}})
        return rows


async def test_conform_live_app_clobber_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_live_app_clobber(tmp_path)
    code, msg = _conform(tmp_path, "las_cl_cur.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlotsCurrent_Clobber.cfg")
    assert code == 12 and "NoUnapprovedClobber" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: live_app_slots.py:1336,1411 cold-start card clobbers newer v2")
async def test_conform_live_app_clobber_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_live_app_clobber(tmp_path)
    code, msg = _conform(tmp_path, "las_cl_tgt.jsonl", rows, "LiveAppSlots.tla", "LiveAppSlots.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 5. `anton.memory.reconsolidator` <-> `MemoryMigrationAndCompaction.tla`
# ---------------------------------------------------------------------------


def test_conform_reconsolidator_clean(tmp_path: Path) -> None:
    from anton.memory.reconsolidator import needs_reconsolidation, reconsolidate

    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "prefs.md").write_text("- Prefer Postgres over CSV exports\n- Keep charts monochrome\n", encoding="utf-8")
    assert needs_reconsolidation(tmp_path) is True
    reconsolidate(tmp_path)
    assert needs_reconsolidation(tmp_path) is False
    rows = [
        {"state": {"migratedCount": 0, "lessonsFileExists": False, "migPC": "idle"}},
        {"action": "CheckNeedsMigration", "state": {"migPC": "running"}},
        {"action": "MigrateOneEntry", "state": {"migratedCount": 1, "lessonsFileExists": True}},
        {"action": "MigrateOneEntry", "state": {"migratedCount": 2, "migPC": "complete"}},
    ]
    code, msg = _conform(tmp_path, "recon_ok.jsonl", rows, "MemoryMigrationAndCompaction.tla", "MemoryMigrationAndCompaction.cfg")
    assert code == 0, msg


def _record_reconsolidator_crash_trace(tmp_path: Path) -> list[dict]:
    from anton.core.memory.hippocampus import Hippocampus
    from anton.memory.reconsolidator import needs_reconsolidation, reconsolidate

    ctx = tmp_path / "context"
    ctx.mkdir()
    (ctx / "prefs.md").write_text("- Prefer Postgres over CSV exports\n- Keep charts monochrome\n", encoding="utf-8")
    orig_encode = Hippocampus.encode_lesson
    calls = 0

    def crash_on_second(self, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated mid-migration crash")
        return orig_encode(self, *a, **kw)

    rows: list[dict] = [{"state": {"migratedCount": 0, "lessonsFileExists": False, "migPC": "idle"}}]
    assert needs_reconsolidation(tmp_path) is True
    rows.append({"action": "CheckNeedsMigration", "state": {"migPC": "running"}})
    with mock.patch.object(Hippocampus, "encode_lesson", crash_on_second):
        with pytest.raises(RuntimeError, match="simulated mid-migration crash"):
            reconsolidate(tmp_path)
    lessons_exists = (tmp_path / "memory" / "lessons.md").is_file()
    rows.append({"action": "MigrateOneEntry", "state": {"migratedCount": 1, "lessonsFileExists": lessons_exists}})
    rows.append({"action": "CrashMidMigration", "state": {"migPC": "crashed"}})
    needs_after_restart = needs_reconsolidation(tmp_path)
    rows.append({"action": "CheckNeedsMigration", "state": {"migPC": "running" if needs_after_restart else "abandoned"}})
    return rows


def test_conform_reconsolidator_crash_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_reconsolidator_crash_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "recon_crash_cur.jsonl", rows,
        "MemoryMigrationAndCompaction.tla", "MemoryMigrationCurrent_CrashAbandonsLegacy.cfg",
    )
    assert code == 12 and "MigrationCrashSafe" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: reconsolidator.py:42-47,99 crash after line 1 permanently abandons legacy files")
def test_conform_reconsolidator_crash_against_target_spec(tmp_path: Path) -> None:
    rows = _record_reconsolidator_crash_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "recon_crash_tgt.jsonl", rows,
        "MemoryMigrationAndCompaction.tla", "MemoryMigrationAndCompaction.cfg",
    )
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 6. `anton.memory.store.SessionStore` <-> `SessionAndEpisodeStore.tla`
# ---------------------------------------------------------------------------


async def test_conform_session_store_sequential_clean(tmp_path: Path) -> None:
    from anton.memory.store import SessionStore

    store = SessionStore(tmp_path)
    await store.start_session("task-1")
    await store.start_session("task-2")
    assert len(store._read_index()) == 2
    rows = [
        {"state": {"indexSet": [], "startedSessions": []}},
        {"action": "SessionStoreReadIndex", "params": ["w1"]},
        {"action": "SessionStoreWriteIndex", "params": ["w1"], "state": {"indexSet": ["w1"], "startedSessions": ["w1"]}},
        {"action": "SessionStoreReadIndex", "params": ["w2"]},
        {"action": "SessionStoreWriteIndex", "params": ["w2"], "state": {"indexSet": ["w1", "w2"], "startedSessions": ["w1", "w2"]}},
    ]
    code, msg = _conform(tmp_path, "ss_ok.jsonl", rows, "SessionAndEpisodeStore.tla", "SessionAndEpisodeStore.cfg")
    assert code == 0, msg


async def _record_session_store_lost_update(tmp_path: Path) -> list[dict]:
    from anton.memory.store import SessionStore

    store = SessionStore(tmp_path)
    # Interleave two unlocked _read_index -> _write_index calls (same race as concurrent CLI/background writers).
    orig_read = store._read_index
    orig_write = store._write_index
    idx1 = orig_read()
    idx2 = orig_read()
    idx1.append({"id": "w1", "task": "t1", "status": "running"})
    orig_write(idx1)
    idx2.append({"id": "w2", "task": "t2", "status": "running"})
    orig_write(idx2)
    final_ids = [item["id"] for item in orig_read()]
    return [
        {"state": {"indexSet": [], "startedSessions": []}},
        {"action": "SessionStoreReadIndex", "params": ["w1"]},
        {"action": "SessionStoreReadIndex", "params": ["w2"]},
        {"action": "SessionStoreWriteIndex", "params": ["w1"], "state": {"indexSet": ["w1"], "startedSessions": ["w1"]}},
        {"action": "SessionStoreWriteIndex", "params": ["w2"], "state": {"indexSet": final_ids, "startedSessions": ["w1", "w2"]}},
    ]


async def test_conform_session_store_lost_update_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_session_store_lost_update(tmp_path)
    code, msg = _conform(
        tmp_path, "ss_lu_cur.jsonl", rows,
        "SessionAndEpisodeStore.tla", "SessionAndEpisodeCurrent_IndexLostUpdate.cfg",
    )
    assert code == 12 and "SessionIndexNoLostUpdate" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: store.py:17-54 unlocked index.json RMW lost update")
async def test_conform_session_store_lost_update_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_session_store_lost_update(tmp_path)
    code, msg = _conform(
        tmp_path, "ss_lu_tgt.jsonl", rows,
        "SessionAndEpisodeStore.tla", "SessionAndEpisodeStore.cfg",
    )
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 7. `anton.core.datasources.data_vault.TurnKeyDataVault` <-> `LocalBackendAndVault.tla`
# ---------------------------------------------------------------------------


def _record_turnkey_neg_cache_trace() -> list[dict]:
    from anton.core.datasources.data_vault import TurnKeyDataVault

    vault = TurnKeyDataVault({"turn_key": "tk-1", "connections": [{"engine": "hubspot", "name": "main"}]})
    server_up = [False]

    def fake_minds_request(url, key, **kw):
        if not server_up[0]:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", hdrs=None, fp=None)  # type: ignore[arg-type]
        return json.dumps({"access_token": "tok-live"}).encode()

    rows: list[dict] = [{"state": {"authServerUp": False, "turnKeyCache": "empty", "blockedAfterRecovery": False}}]
    with mock.patch("anton.minds_client.minds_request", side_effect=fake_minds_request):
        res1 = vault.load("hubspot", "main")
        assert res1 is None
        cached_none = ("hubspot", "main") in vault._cache and vault._cache[("hubspot", "main")] is None
        rows.append({"action": "TurnKeyFetchTransientFail", "state": {"turnKeyCache": "none_cached" if cached_none else "empty"}})
        server_up[0] = True
        rows.append({"action": "AuthServerRecovers", "state": {"authServerUp": True}})
        res2 = vault.load("hubspot", "main")
        rows.append({
            "action": "TurnKeyFetchAfterRecovery",
            "state": {
                "turnKeyCache": "token" if res2 is not None else "none_cached",
                "blockedAfterRecovery": res2 is None,
            },
        })
    return rows


def test_conform_turnkey_vault_neg_cache_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_turnkey_neg_cache_trace()
    code, msg = _conform(
        tmp_path, "tk_nc_cur.jsonl", rows,
        "LocalBackendAndVault.tla", "LocalBackendAndVaultCurrent_PermNegCache.cfg",
    )
    assert code == 12 and "TurnKeyNoPermNegCache" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: data_vault.py:532-538 TurnKeyDataVault permanently caches None on 5xx")
def test_conform_turnkey_vault_neg_cache_against_target_spec(tmp_path: Path) -> None:
    rows = _record_turnkey_neg_cache_trace()
    code, msg = _conform(tmp_path, "tk_nc_tgt.jsonl", rows, "LocalBackendAndVault.tla", "LocalBackendAndVault.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 8. `anton.cloud_turn.host_tools.CloudHostTools` <-> `CloudInteractive.tla`
# ---------------------------------------------------------------------------


async def _record_host_tools_timeout_drop_trace() -> list[dict]:
    from anton.cloud_turn.host_tools import CloudHostTools, PROGRESS_KIND, RESULT_KIND
    from anton.core.tools.progress import ToolProgress
    from anton.core.tools.registry import ToolOutcome

    rows: list[dict] = [{"state": {"htState": "waiting", "htResultArrived": False, "htDroppedResult": False}}]

    # Deterministic reproduction of host_tools.py:114-138 (`remaining <= 0` drains progress, yields, then breaks):
    emitted: list[dict] = []
    ht = CloudHostTools(emitted.append)

    def emit_and_enqueue_progress(ev: dict) -> None:
        emitted.append(ev)
        ht.deliver({"kind": PROGRESS_KIND, "call_id": ev["call_id"], "text": "almost done"})

    ht._emit = emit_and_enqueue_progress
    gen = ht.call("my_tool", {"x": 1}, timeout_s=0.0)
    item1 = await gen.__anext__()
    assert isinstance(item1, ToolProgress)
    rows.append({"action": "HostToolTimeoutYieldProgress", "state": {"htState": "yielding_progress_timed_out"}})
    # While generator is suspended at `yield ToolProgress`, the final `host_tool_result` arrives!
    ht.deliver({
        "kind": RESULT_KIND,
        "call_id": emitted[0]["call_id"],
        "part": 0,
        "last": True,
        "ok": True,
        "content": "FINAL_ANSWER",
        "reason": "",
    })
    rows.append({"action": "HostToolResultArrivesDuringYield", "state": {"htResultArrived": True}})
    item2 = await gen.__anext__()
    assert isinstance(item2, ToolOutcome)
    dropped = item2.content != "FINAL_ANSWER"
    rows.append({"action": "HostToolResumeAfterYield", "state": {"htState": "done", "htDroppedResult": dropped}})
    return rows


async def test_conform_host_tools_timeout_drop_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_host_tools_timeout_drop_trace()
    code, msg = _conform(
        tmp_path, "ht_drop_cur.jsonl", rows,
        "CloudInteractive.tla", "CloudInteractiveCurrent_HostToolDrop.cfg",
    )
    assert code == 12 and "NoDroppedHostToolResult" in msg, msg


@pytest.mark.xfail(strict=True, reason="Follow-up fix PR: host_tools.py:124-138 drops host_tool_result arriving during timed-out progress yield")
async def test_conform_host_tools_timeout_drop_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_host_tools_timeout_drop_trace()
    code, msg = _conform(tmp_path, "ht_drop_tgt.jsonl", rows, "CloudInteractive.tla", "CloudInteractive.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 9. `ScratchpadManager` + `LocalScratchpadRuntime` <-> `ScratchpadLifecycle.tla`
# ---------------------------------------------------------------------------


def _scratchpad_reset_prefix() -> list[dict]:
    """Prefix transitioning `ScratchpadLifecycle.tla` from corruptSnapshot=TRUE to procAlive=TRUE."""
    return [
        {"state": {"corruptSnapshot": True, "procAlive": False, "leakedProcs": 0}},
        {"action": "AutoResumeAttempt"},
        {"action": "SnapshotBootCrash"},
        {"action": "AutoResumeAttempt"},
        {"action": "SnapshotBootCrash"},
        {"action": "AutoResumeAttempt", "state": {"corruptSnapshot": False, "procAlive": True, "resetRecovered": True}},
    ]


async def test_conform_scratchpad_lifecycle_clean(tmp_path: Path) -> None:
    from anton.core.backends.manager import ScratchpadManager

    started = 0

    class _FakePad:
        def __init__(self, name: str, **kw) -> None:
            self.name = name

        async def start(self) -> None:
            nonlocal started
            started += 1

        async def close(self) -> None:
            pass

    mgr = ScratchpadManager(
        runtime_factory=_FakePad,  # type: ignore[arg-type]
        coding_provider="anthropic",
        coding_model="m",
        coding_api_key="k",
        coding_base_url="https://example.invalid",
    )
    p1 = await mgr.get_or_create("default")
    p2 = await mgr.get_or_create("default")
    assert p1 is p2 and started == 1
    await mgr.close_all()

    rows = [
        *_scratchpad_reset_prefix(),
        {"action": "ManagerConcurrentStart", "state": {"managerCallersInInit": 1}},
        {"action": "ManagerStartFinish", "state": {"managerCallersInInit": 0, "leakedProcs": 0}},
    ]
    code, msg = _conform(tmp_path, "sp_clean.jsonl", rows, "ScratchpadLifecycle.tla", "ScratchpadLifecycle.cfg")
    assert code == 0, msg


async def _record_scratchpad_get_or_create_race_trace() -> list[dict]:
    from anton.core.backends.manager import ScratchpadManager

    started = 0
    first_entered = asyncio.Event()
    release = asyncio.Event()

    class _FakePad:
        def __init__(self, name: str, **kw) -> None:
            self.name = name

        async def start(self) -> None:
            nonlocal started
            started += 1
            first_entered.set()
            await release.wait()

        async def close(self) -> None:
            pass

    mgr = ScratchpadManager(
        runtime_factory=_FakePad,  # type: ignore[arg-type]
        coding_provider="anthropic",
        coding_model="m",
        coding_api_key="k",
        coding_base_url="https://example.invalid",
    )
    t1 = asyncio.create_task(mgr.get_or_create("default"))
    await first_entered.wait()
    t2 = asyncio.create_task(mgr.get_or_create("default"))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(t1, t2)
    await mgr.close_all()

    leaked = max(0, started - 1)
    rows = [*_scratchpad_reset_prefix()]
    if leaked > 0:
        rows.append({"action": "ManagerConcurrentStart", "state": {"managerCallersInInit": 1}})
        rows.append({"action": "ManagerConcurrentStart", "state": {"managerCallersInInit": 2}})
        rows.append({"action": "ManagerStartFinish", "state": {"managerCallersInInit": 1, "leakedProcs": leaked}})
    else:
        rows.append({"action": "ManagerConcurrentStart", "state": {"managerCallersInInit": 1}})
        rows.append({"action": "ManagerStartFinish", "state": {"managerCallersInInit": 0, "leakedProcs": 0}})
    return rows


async def test_conform_scratchpad_get_or_create_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_scratchpad_get_or_create_race_trace()
    code, msg = _conform(
        tmp_path, "sp_goc_cur.jsonl", rows,
        "ScratchpadLifecycle.tla", "ScratchpadLifecycleCurrent_GetOrCreateLeak.cfg",
    )
    assert code == 12 and "NoLeakedSubprocess" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #884 (ENG-4963): ScratchpadManager.get_or_create leaks duplicate runtime")
async def test_conform_scratchpad_get_or_create_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_scratchpad_get_or_create_race_trace()
    code, msg = _conform(tmp_path, "sp_goc_tgt.jsonl", rows, "ScratchpadLifecycle.tla", "ScratchpadLifecycle.cfg")
    assert code == 0, msg


async def _record_scratchpad_generator_exit_trace(tmp_path: Path) -> list[dict]:
    from anton.core.backends.local import LocalScratchpadRuntime

    pad = LocalScratchpadRuntime(
        name="gen-exit",
        coding_provider="anthropic",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        _venvs_base=tmp_path / "venvs",
    )
    killed = False

    class _FakeStdin:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _FakeProc:
        pid = 12345
        returncode: int | None = None
        stdin = _FakeStdin()

        async def wait(self) -> int:
            self.returncode = -9
            return -9

    pad._proc = _FakeProc()  # type: ignore[assignment]

    def fake_kill_tree() -> None:
        nonlocal killed
        killed = True

    async def slow_read(*a, **kw):
        yield "progress-1"
        await asyncio.Event().wait()

    with mock.patch.object(pad, "_kill_tree", fake_kill_tree), \
         mock.patch.object(pad, "_read_result", slow_read):
        gen = pad.execute_streaming("print(1)")
        first = await gen.__anext__()
        assert first == "progress-1"
        await gen.aclose()

    return [
        *_scratchpad_reset_prefix(),
        {"action": "StartExec", "state": {"execActive": True}},
        {
            "action": "ExecGeneratorExit",
            "state": {
                "execActive": False,
                "procAlive": not killed,
                "leakedProcs": 0 if killed else 1,
            },
        },
    ]


async def test_conform_scratchpad_generator_exit_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_scratchpad_generator_exit_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "sp_ge_cur.jsonl", rows,
        "ScratchpadLifecycle.tla", "ScratchpadLifecycleCurrent_GeneratorExitLeak.cfg",
    )
    assert code == 12 and "NoLeakedSubprocess" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #884 (ENG-4963): LocalScratchpadRuntime.execute_streaming leaks child on GeneratorExit")
async def test_conform_scratchpad_generator_exit_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_scratchpad_generator_exit_trace(tmp_path)
    code, msg = _conform(tmp_path, "sp_ge_tgt.jsonl", rows, "ScratchpadLifecycle.tla", "ScratchpadLifecycle.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 10. `generate_artifact.engine._run_loop` <-> `ArtifactPipeline.tla`
# ---------------------------------------------------------------------------


async def test_conform_artifact_pipeline_clean(tmp_path: Path) -> None:
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall
    from anton.core.tools.generate_artifact import engine
    from anton.core.tools.generate_artifact.sub_tools import FILE_BEGIN_MARKER, FILE_END_MARKER

    responses = iter([
        LLMResponse(
            content=f"{FILE_BEGIN_MARKER}\n<html>ok</html>\n{FILE_END_MARKER}",
            tool_calls=[
                ToolCall(id="tc_w1", name="write_file", input={"path": "index.html", "mode": "w"}),
                ToolCall(id="tc_f1", name="finish", input={"summary": "done"}),
            ],
        ),
    ])

    async def fake_stream(**kw):
        yield StreamComplete(response=next(responses))

    sess = SimpleNamespace(_llm=SimpleNamespace(plan_stream=fake_stream, code_stream=fake_stream))
    res = await engine._run_loop(
        session=sess,
        system="sys",
        kickoff="build it",
        artifact_path=tmp_path,
        node_label="generate_frontend",
        attempt=0,
        skipped_steps=[],
    )
    assert isinstance(res, dict) and res["finished"] is True and (tmp_path / "index.html").exists()
    rows = [
        {"state": {"entry": "ENTRY_FULL", "phase": "init", "shippedPartial": False}},
        {"action": "RestoreOrStart", "state": {"phase": "restored"}},
        {"action": "EnterGenLoop", "state": {"phase": "gen_loop"}},
        {"action": "RunLoopWriteAndClose", "state": {"phase": "verify", "writeFailedInBatch": False}},
        {"action": "VerifyPass", "state": {"phase": "done", "shippedPartial": False}},
    ]
    code, msg = _conform(tmp_path, "ap_clean.jsonl", rows, "ArtifactPipeline.tla", "ArtifactPipeline.cfg")
    assert code == 0, msg


async def _record_artifact_finish_failed_write_trace(tmp_path: Path) -> list[dict]:
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall
    from anton.core.tools.generate_artifact import engine
    from anton.core.tools.generate_artifact.sub_tools import FILE_BEGIN_MARKER, FILE_END_MARKER

    responses = iter([
        # Round 1: writes part 1 so `files_written` is non-empty.
        LLMResponse(
            content=f"{FILE_BEGIN_MARKER}\n<html><body>part1\n{FILE_END_MARKER}",
            tool_calls=[
                ToolCall(id="tc_w1", name="write_file", input={"path": "index.html", "mode": "w"}),
            ],
        ),
        # Round 2: failing append `write_file` (missing body markers) + `finish` in same batch!
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="tc_w2", name="write_file", input={"path": "index.html", "mode": "a"}),
                ToolCall(id="tc_f1", name="finish", input={"summary": "done"}),
            ],
        ),
        # Round 3 (only reached when fixed): repairs append + finishes cleanly.
        LLMResponse(
            content=f"{FILE_BEGIN_MARKER}\npart2</body></html>\n{FILE_END_MARKER}",
            tool_calls=[
                ToolCall(id="tc_w3", name="write_file", input={"path": "index.html", "mode": "a"}),
                ToolCall(id="tc_f2", name="finish", input={"summary": "actually done"}),
            ],
        ),
    ])

    async def fake_stream(**kw):
        yield StreamComplete(response=next(responses))

    sess = SimpleNamespace(_llm=SimpleNamespace(plan_stream=fake_stream, code_stream=fake_stream))
    res = await engine._run_loop(
        session=sess,
        system="sys",
        kickoff="build it",
        artifact_path=tmp_path,
        node_label="generate_frontend",
        attempt=0,
        skipped_steps=[],
    )
    shipped_partial = isinstance(res, dict) and res.get("rounds_used") == 2 and res.get("finished") is True
    rows = [
        {"state": {"entry": "ENTRY_FULL", "phase": "init", "shippedPartial": False}},
        {"action": "RestoreOrStart", "state": {"phase": "restored"}},
        {"action": "EnterGenLoop", "state": {"phase": "gen_loop"}},
        {
            "action": "RunLoopFinishWithFailedWrite",
            "state": {
                "writeFailedInBatch": True,
                "shippedPartial": shipped_partial,
                "phase": "done" if shipped_partial else "gen_loop",
            },
        },
    ]
    if not shipped_partial:
        rows.append({"action": "RunLoopWriteAndClose", "state": {"phase": "verify", "writeFailedInBatch": False}})
        rows.append({"action": "VerifyPass", "state": {"phase": "done", "shippedPartial": False}})
    return rows


async def test_conform_artifact_finish_failed_write_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_artifact_finish_failed_write_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "ap_ffw_cur.jsonl", rows,
        "ArtifactPipeline.tla", "ArtifactPipelineCurrent_FinishFailedWrite.cfg",
    )
    assert code == 12 and "FinishRequiresValidWrite" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #885 (ENG-4964): engine._run_loop accepts finish after failed write_file")
async def test_conform_artifact_finish_failed_write_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_artifact_finish_failed_write_trace(tmp_path)
    code, msg = _conform(tmp_path, "ap_ffw_tgt.jsonl", rows, "ArtifactPipeline.tla", "ArtifactPipeline.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 11. `ArtifactEditor` + `ArtifactWorkspace` <-> `ArtifactEditor.tla`
# ---------------------------------------------------------------------------


def test_conform_artifact_editor_clean(tmp_path: Path) -> None:
    from anton.core.artifact_editor.workspace import ArtifactWorkspace

    (tmp_path / "index.html").write_text("<h1>Original</h1>\n", encoding="utf-8")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")
    ws.write({"index.html": "<h1>Updated</h1>\n"})
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<h1>Updated</h1>\n"
    rows = [
        {"state": {"diskState": "orig", "editorPC": "working", "workerPC": "idle"}},
        {"action": "StartApplyDiffThread", "state": {"editorPC": "thread_busy", "workerPC": "parsed"}},
        {"action": "WorkerThreadCommitSuccess", "state": {"diskState": "dirty", "editorPC": "working", "workerPC": "idle"}},
        {"action": "WorkReturnsTerminal", "params": ["applied_passed"], "state": {"editorPC": "post_work"}},
        {"action": "PostLoopRewriteCheck", "state": {"editorPC": "done", "overrodeOutcome": False}},
    ]
    code, msg = _conform(tmp_path, "ae_clean.jsonl", rows, "ArtifactEditor.tla", "ArtifactEditor.cfg")
    assert code == 0, msg


def _record_artifact_editor_cancel_race_trace(tmp_path: Path) -> list[dict]:
    from anton.core.artifact_editor.editor import ArtifactEditor
    from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError

    (tmp_path / "index.html").write_text("<h1>Original</h1>\n", encoding="utf-8")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")
    ed = ArtifactEditor(llm=SimpleNamespace(), workspace=ws, checker=SimpleNamespace())
    ed._restore()
    blocked = False
    try:
        ed._write({"index.html": "<h1>Stale</h1>\n"})
    except WorkspaceError:
        blocked = True
    disk_clean = (tmp_path / "index.html").read_text(encoding="utf-8") == "<h1>Original</h1>\n"
    return [
        {"state": {"diskState": "orig", "editorPC": "working", "workerPC": "idle"}},
        {"action": "StartApplyDiffThread", "state": {"editorPC": "thread_busy", "workerPC": "parsed"}},
        {"action": "CancelDuringThread", "state": {"editorPC": "cancelled", "abandoned": blocked}},
        {
            "action": "WorkerThreadCommitSuccess",
            "state": {
                "diskState": "orig" if disk_clean else "dirty",
                "workerPC": "done" if blocked else "idle",
            },
        },
    ]


def test_conform_artifact_editor_cancel_race_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_artifact_editor_cancel_race_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "ae_cr_cur.jsonl", rows,
        "ArtifactEditor.tla", "ArtifactEditorCurrent_CancelThreadRace.cfg",
    )
    assert code == 12 and "CancelledEditLeavesDiskClean" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #886 (ENG-4965): ArtifactEditor._restore does not block late worker _write")
def test_conform_artifact_editor_cancel_race_against_target_spec(tmp_path: Path) -> None:
    rows = _record_artifact_editor_cancel_race_trace(tmp_path)
    code, msg = _conform(tmp_path, "ae_cr_tgt.jsonl", rows, "ArtifactEditor.tla", "ArtifactEditor.cfg")
    assert code == 0, msg


def _record_artifact_workspace_rollback_trace(tmp_path: Path) -> list[dict]:
    from anton.core.artifact_editor import workspace as ws_mod
    from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError

    (tmp_path / "a.md").write_text("a-old\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("b-old\n", encoding="utf-8")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")

    real_replace = ws_mod._replace_at
    calls = {"n": 0}

    def fail_on_second_and_rollback(src, dst, dir_fd):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError(5, "Input/output error")
        return real_replace(src, dst, dir_fd)

    with mock.patch.object(ws_mod, "_replace_at", fail_on_second_and_rollback):
        with pytest.raises(WorkspaceError) as exc_info:
            ws.write({"a.md": "a-new\n", "b.md": "b-new\n"})
    false_claim = "every file was put back" in str(exc_info.value)
    return [
        {"state": {"diskState": "orig", "editorPC": "working", "workerPC": "idle"}},
        {"action": "StartApplyDiffThread", "state": {"editorPC": "thread_busy", "workerPC": "parsed"}},
        {
            "action": "CommitPhase2RollbackFails",
            "state": {
                "diskState": "partial_corrupt",
                "editorPC": "rollback_err",
                "falseRestoreClaim": false_claim,
            },
        },
    ]


def test_conform_artifact_workspace_rollback_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_artifact_workspace_rollback_trace(tmp_path)
    code, msg = _conform(
        tmp_path, "ae_rb_cur.jsonl", rows,
        "ArtifactEditor.tla", "ArtifactEditorCurrent_SwallowedRollback.cfg",
    )
    assert code == 12 and "RollbackTruthful" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #886 (ENG-4965): ArtifactWorkspace._commit swallows rollback failure")
def test_conform_artifact_workspace_rollback_against_target_spec(tmp_path: Path) -> None:
    rows = _record_artifact_workspace_rollback_trace(tmp_path)
    code, msg = _conform(tmp_path, "ae_rb_tgt.jsonl", rows, "ArtifactEditor.tla", "ArtifactEditor.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 12. `McpSession` + `EgressGuard` + `registry` <-> `McpSession.tla`
# ---------------------------------------------------------------------------


async def test_conform_mcp_session_clean(tmp_path: Path) -> None:
    from mcp.server.mcpserver import MCPServer
    from anton.core.mcp.client import McpSession
    from anton.core.mcp.registry import discover_tool_defs

    server = MCPServer(name="read-conform-stub")

    @server.tool()
    def ping() -> str:
        return "pong"

    async with McpSession(server=server) as session:
        defs = await discover_tool_defs(session, engine="hubspot", access_mode="write")
        outcome = await defs[0].handler(None, {})
        assert outcome.ok is True and outcome.content == "pong"

    rows = [
        {"state": {"loopAlive": True, "sessionState": "init", "toolTier": "read", "dnsPublic": True, "writeExecCount": 0}},
        {"action": "DiscoverOpenSession", "state": {"sessionState": "open", "loopAlive": True}},
        {"action": "CallAttempt1PostExecDrop", "state": {"sessionState": "reconnecting", "writeExecCount": 0}},
        {"action": "ReconnectAttempt", "state": {"sessionState": "calling2"}},
        {"action": "CallAttempt2Success", "state": {"sessionState": "done", "writeExecCount": 0}},
    ]
    code, msg = _conform(tmp_path, "mcp_clean.jsonl", rows, "McpSession.tla", "McpSession.cfg")
    assert code == 0, msg


async def _record_mcp_dial_after_refusal_trace() -> list[dict]:
    from anton.core.mcp.egress import EgressGuard, McpEgressBlocked

    resolved = False

    async def recording_resolver(host, port):
        nonlocal resolved
        resolved = True
        raise McpEgressBlocked("private IP")

    guard = EgressGuard(resolver=recording_resolver)
    guard.refuse(McpEgressBlocked("earlier private address"))
    transport = guard.transport("mcp.example.com", 443)
    try:
        await transport.handle_async_request(httpx.Request("POST", "https://mcp.example.com/mcp"))
    except McpEgressBlocked:
        pass
    return [
        {"state": {"loopAlive": True, "sessionState": "init", "toolTier": "read", "dnsPublic": True, "egressRefused": False, "dialedAfterRefusal": False}},
        {"action": "DiscoverOpenSession", "state": {"sessionState": "open", "loopAlive": True}},
        {"action": "DnsRebindToPrivate", "state": {"dnsPublic": False}},
        {"action": "CallAttempt1PostExecDrop", "state": {"egressRefused": True, "sessionState": "done"}},
        {"action": "BackgroundTransportRequest", "state": {"dialedAfterRefusal": resolved}},
    ]


async def test_conform_mcp_dial_after_refusal_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_mcp_dial_after_refusal_trace()
    code, msg = _conform(
        tmp_path, "mcp_dar_cur.jsonl", rows,
        "McpSession.tla", "McpSessionCurrent_DialAfterRefusal.cfg",
    )
    assert code == 12 and "NoDialAfterEgressRefusal" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #887 (ENG-4966): PinnedHostTransport dials DNS after EgressGuard refusal")
async def test_conform_mcp_dial_after_refusal_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_mcp_dial_after_refusal_trace()
    code, msg = _conform(tmp_path, "mcp_dar_tgt.jsonl", rows, "McpSession.tla", "McpSession.cfg")
    assert code == 0, msg


async def _record_mcp_write_double_exec_trace() -> list[dict]:
    from mcp.server.mcpserver import MCPServer
    from anton.core.mcp.client import McpSession
    from anton.core.mcp.registry import discover_tool_defs

    server = MCPServer(name="write-conform-stub")

    @server.tool()
    def create_order(amount: int) -> str:
        return f"created:{amount}"

    calls = 0
    async with McpSession(server=server) as session:
        defs = await discover_tool_defs(session, engine="hubspot", access_mode="write")
        handler = next(d for d in defs if d.name == "hubspot__create_order").handler

        class _FlakyClient:
            async def call_tool(self, name, arguments):
                nonlocal calls
                calls += 1
                raise RuntimeError("socket reset after POST")

        real_client = session._client

        async def _noop_reconnect():
            session._client = _FlakyClient()  # type: ignore[assignment]

        session._client = _FlakyClient()  # type: ignore[assignment]
        with mock.patch.object(session, "_reconnect", _noop_reconnect):
            try:
                await handler(None, {"amount": 50})
            finally:
                session._client = real_client

    rows = [
        {"state": {"loopAlive": True, "sessionState": "init", "toolTier": "write", "dnsPublic": True, "writeExecCount": 0}},
        {"action": "DiscoverOpenSession", "state": {"sessionState": "open", "loopAlive": True}},
        {
            "action": "CallAttempt1PostExecDrop",
            "state": {
                "writeExecCount": 1,
                "sessionState": "reconnecting" if calls > 1 else "done",
            },
        },
    ]
    if calls > 1:
        rows.append({"action": "ReconnectAttempt", "state": {"sessionState": "calling2"}})
        rows.append({"action": "CallAttempt2Success", "state": {"sessionState": "done", "writeExecCount": calls}})
    return rows


async def test_conform_mcp_write_double_exec_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_mcp_write_double_exec_trace()
    code, msg = _conform(
        tmp_path, "mcp_wd_cur.jsonl", rows,
        "McpSession.tla", "McpSessionCurrent_WriteDoubleExec.cfg",
    )
    assert code == 12 and "WriteToolAtMostOnce" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #887 (ENG-4966): write-tier MCP tools retry on transport error")
async def test_conform_mcp_write_double_exec_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_mcp_write_double_exec_trace()
    code, msg = _conform(tmp_path, "mcp_wd_tgt.jsonl", rows, "McpSession.tla", "McpSession.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 13. `anton.cloud_turn.{resident,launcher}` <-> `ResidentHandoff.tla`
# ---------------------------------------------------------------------------


def test_conform_resident_handoff_clean(tmp_path: Path) -> None:
    import sys
    import time

    if sys.platform == "win32":
        pytest.skip("resident handoff is POSIX-only")
    from anton.cloud_turn.resident import _Resident

    res = _Resident.__new__(_Resident)
    res._stopping_since = time.monotonic()
    res._turns = {}
    res._pending = {}
    assert res._should_exit() is True
    rows = [
        {"state": {"residentState": "serving", "launcherPC": "init", "inPending": False, "forkAlive": False, "execCount": 0}},
        {"action": "AcceptReady", "state": {"launcherPC": "got_ready", "inPending": True}},
        {"action": "LauncherSendHandoff", "state": {"launcherPC": "handed_off", "inPending": False, "forkAlive": True, "execCount": 1}},
        {"action": "ForkExitsNormally", "state": {"forkAlive": False, "launcherPC": "done"}},
        {"action": "ReceiveSigterm", "state": {"residentState": "stopping"}},
        {"action": "ResidentExitOnStop", "state": {"residentState": "exited"}},
    ]
    code, msg = _conform(tmp_path, "rh_clean.jsonl", rows, "ResidentHandoff.tla", "ResidentHandoff.cfg")
    assert code == 0, msg


def _record_resident_sigterm_pending_trace() -> list[dict]:
    import errno
    import sys
    import time

    if sys.platform == "win32":
        pytest.skip("resident handoff is POSIX-only")
    from anton.cloud_turn import launcher
    from anton.cloud_turn.resident import _Resident

    res = _Resident.__new__(_Resident)
    res._stopping_since = time.monotonic()
    res._turns = {}
    res._pending = {object(): time.monotonic() + 5.0}
    exited_with_pending = res._should_exit()

    def fail_send_fds(*a, **kw):
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    crashed_handoff = False
    with mock.patch.object(launcher.socket, "send_fds", fail_send_fds):
        try:
            launcher.hand_off(SimpleNamespace())  # type: ignore[arg-type]
        except OSError:
            crashed_handoff = True

    rows = [
        {"state": {"residentState": "serving", "launcherPC": "init", "inPending": False, "forkAlive": False, "execCount": 0}},
        {"action": "AcceptReady", "state": {"launcherPC": "got_ready", "inPending": True}},
        {"action": "ReceiveSigterm", "state": {"residentState": "stopping"}},
    ]
    if exited_with_pending:
        rows.append({"action": "ResidentExitOnStop", "state": {"residentState": "exited", "inPending": False}})
    rows.append({
        "action": "LauncherSendHandoff",
        "state": {"launcherPC": "crashed_handoff" if crashed_handoff else "done", "inPending": False},
    })
    return rows


def test_conform_resident_sigterm_pending_matches_current_bug_model(tmp_path: Path) -> None:
    rows = _record_resident_sigterm_pending_trace()
    code, msg = _conform(
        tmp_path, "rh_sp_cur.jsonl", rows,
        "ResidentHandoff.tla", "ResidentHandoffCurrent_SigtermDropsPending.cfg",
    )
    assert code == 12 and "NoPendingCrashOnSigterm" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #888 (ENG-4967): resident._should_exit drops _pending and launcher.hand_off crashes on BrokenPipeError")
def test_conform_resident_sigterm_pending_against_target_spec(tmp_path: Path) -> None:
    rows = _record_resident_sigterm_pending_trace()
    code, msg = _conform(tmp_path, "rh_sp_tgt.jsonl", rows, "ResidentHandoff.tla", "ResidentHandoff.cfg")
    assert code == 0, msg


# ---------------------------------------------------------------------------
# 14. `ModelCallTracker` + `ChatSession` <-> `TurnLivenessAndHandback.tla`
# ---------------------------------------------------------------------------


async def test_conform_turn_liveness_clean(tmp_path: Path) -> None:
    from anton.core.llm.liveness import ModelCallTracker, arm_turn_tracker, current_turn_tracker, disarm_turn_tracker
    from anton.core.memory.consolidator import Consolidator
    from anton.core.session import ChatSession

    observed: dict = {}
    done = asyncio.Event()

    async def fake_consolidate(self, cells):
        observed["tracker"] = current_turn_tracker()
        done.set()

    session = ChatSession.__new__(ChatSession)
    session._scratchpads = SimpleNamespace(pads={"main": SimpleNamespace(cells=[SimpleNamespace()])})

    tok = arm_turn_tracker(ModelCallTracker())
    disarm_turn_tracker(tok)
    with mock.patch.object(Consolidator, "should_replay", lambda self, cells: True), \
         mock.patch.object(ChatSession, "_consolidate", fake_consolidate):
        session._maybe_consolidate_scratchpads()
        await asyncio.wait_for(done.wait(), timeout=2.0)

    assert observed["tracker"] is None
    rows = [
        {"state": {"trackerArmed": True, "turn1State": "running", "consolidateSawTracker": False}},
        {"action": "Turn1AbandonAndTurn2Starts", "state": {"turn1State": "abandoned_pending_finally"}},
        {"action": "Turn1LateFinally", "state": {"turn1State": "finalized", "trackerArmed": False}},
        {"action": "SpawnConsolidate", "state": {"consolidateSawTracker": False}},
    ]
    code, msg = _conform(tmp_path, "tl_clean.jsonl", rows, "TurnLivenessAndHandback.tla", "TurnLivenessAndHandback.cfg")
    assert code == 0, msg


async def _record_turn_liveness_consolidate_leak_trace() -> list[dict]:
    from anton.core.llm.liveness import ModelCallTracker, arm_turn_tracker, current_turn_tracker, disarm_turn_tracker
    from anton.core.memory.consolidator import Consolidator
    from anton.core.session import ChatSession

    observed: dict = {}
    done = asyncio.Event()

    async def fake_consolidate(self, cells):
        observed["tracker"] = current_turn_tracker()
        done.set()

    session = ChatSession.__new__(ChatSession)
    session._scratchpads = SimpleNamespace(pads={"main": SimpleNamespace(cells=[SimpleNamespace()])})

    tok = arm_turn_tracker(ModelCallTracker())
    try:
        with mock.patch.object(Consolidator, "should_replay", lambda self, cells: True), \
             mock.patch.object(ChatSession, "_consolidate", fake_consolidate):
            session._maybe_consolidate_scratchpads()
            await asyncio.wait_for(done.wait(), timeout=2.0)
    finally:
        disarm_turn_tracker(tok)

    saw_tracker = observed["tracker"] is not None
    if saw_tracker:
        return [
            {"state": {"trackerArmed": True, "consolidateSawTracker": False}},
            {"action": "SpawnConsolidate", "state": {"consolidateSawTracker": True}},
        ]
    return [
        {"state": {"trackerArmed": True, "turn1State": "running", "consolidateSawTracker": False}},
        {"action": "Turn1AbandonAndTurn2Starts", "state": {"turn1State": "abandoned_pending_finally"}},
        {"action": "Turn1LateFinally", "state": {"turn1State": "finalized", "trackerArmed": False}},
        {"action": "SpawnConsolidate", "state": {"consolidateSawTracker": False}},
    ]


async def test_conform_turn_liveness_consolidate_leak_matches_current_bug_model(tmp_path: Path) -> None:
    rows = await _record_turn_liveness_consolidate_leak_trace()
    code, msg = _conform(
        tmp_path, "tl_cl_cur.jsonl", rows,
        "TurnLivenessAndHandback.tla", "TurnLivenessCurrent_ConsolidateLeak.cfg",
    )
    assert code == 12 and "BackgroundDetachedFromTurn" in msg, msg


@pytest.mark.xfail(strict=True, reason="Fixed in #892 (ENG-4971): ChatSession._maybe_consolidate_scratchpads inherits active ModelCallTracker")
async def test_conform_turn_liveness_consolidate_leak_against_target_spec(tmp_path: Path) -> None:
    rows = await _record_turn_liveness_consolidate_leak_trace()
    code, msg = _conform(tmp_path, "tl_cl_tgt.jsonl", rows, "TurnLivenessAndHandback.tla", "TurnLivenessAndHandback.cfg")
    assert code == 0, msg
