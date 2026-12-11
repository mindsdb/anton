import pytest
from anton_state import (
    StateSchema, Attr, Collection, ConditionalCheckFailed, StateThrottled, StateUnavailable,
    Store, pop_last_state_error,
)
from anton_state.http_driver import HTTPDriver, _WireError


@pytest.fixture(autouse=True)
def _clear_slot():
    pop_last_state_error()
    yield
    pop_last_state_error()

_S = StateSchema(pk=Attr(name="pk"), sk=Attr(name="sk"), ttl_attribute="exp")


def _drv(monkeypatch, responder):
    d = HTTPDriver(url="https://broker/_state", token="t.sig", schema=_S)
    monkeypatch.setattr(d, "_post", responder)
    return d


def test_get_sends_op_and_returns_item(monkeypatch):
    seen = {}

    def responder(op, payload):
        seen["op"], seen["payload"] = op, payload
        return {"item": {"pk": "p", "sk": "s", "n": 1}}

    d = _drv(monkeypatch, responder)
    item = d.get("p", "s", consistent=True)
    assert item == {"pk": "p", "sk": "s", "n": 1}
    assert seen["op"] == "get"
    assert seen["payload"]["pk"] == "p" and seen["payload"]["sk"] == "s"
    assert "namespace" not in seen["payload"] and "artifact_id" not in seen["payload"]


def test_put_extracts_ttl_and_cond(monkeypatch):
    seen = {}

    def responder(op, payload):
        seen.update(payload)
        return {"ok": True}

    d = _drv(monkeypatch, responder)
    d.put({"pk": "p", "sk": "s", "exp": 1234, "n": 1}, if_not_exists=True, if_version=None)
    assert seen["ttl"] == 1234
    assert seen["cond"] == {"if_not_exists": True}


def test_increment_returns_value(monkeypatch):
    d = _drv(monkeypatch, lambda op, p: {"value": 42})
    assert d.increment("c", "g", field="n", by=2) == 42


def test_conditional_error_mapped(monkeypatch):
    def responder(op, payload):
        raise _WireError(409, "conditional", "nope")

    d = _drv(monkeypatch, responder)
    with pytest.raises(ConditionalCheckFailed):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=True, if_version=None)
    # Artifact's own logic (lost a race), not a state-plane outage.
    assert pop_last_state_error() is None


def test_mutation_not_retried_on_unavailable(monkeypatch):
    calls = {"n": 0}

    def responder(op, payload):
        calls["n"] += 1
        raise _WireError(503, "unavailable", "down")

    d = _drv(monkeypatch, responder)
    with pytest.raises(StateUnavailable):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=False, if_version=None)
    assert calls["n"] == 1  # no retry on mutation
    assert pop_last_state_error() == "StateUnavailable"


def test_read_retried_on_unavailable(monkeypatch):
    calls = {"n": 0}

    def responder(op, payload):
        calls["n"] += 1
        if calls["n"] < 2:
            raise _WireError(503, "unavailable", "down")
        return {"item": None}

    d = _drv(monkeypatch, responder)
    assert d.get("p", "s", consistent=True) is None
    assert calls["n"] == 2  # retried once
    # Recovered on retry — the transient failure never reached _map_and_record.
    assert pop_last_state_error() is None


def test_throttled_error_mapped(monkeypatch):
    def responder(op, payload):
        raise _WireError(429, "throttled", "slow down")

    d = _drv(monkeypatch, responder)
    with pytest.raises(StateThrottled):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=False, if_version=None)
    assert pop_last_state_error() == "StateThrottled"


def test_unauthorized_not_treated_as_unavailable(monkeypatch):
    def responder(op, payload):
        raise _WireError(401, "unauthorized", "bad token")

    d = _drv(monkeypatch, responder)
    with pytest.raises(Exception) as ei:
        d.get("p", "s", consistent=True)
    assert not isinstance(ei.value, StateUnavailable)  # definitely-not-applied, clearer error
    # A config/clock problem, not a state-plane outage.
    assert pop_last_state_error() is None


async def test_collection_put_accepts_item_read_back_from_broker(monkeypatch):
    stored = {"pk": "_", "sk": "game#current", "_key": "current", "_v": 7, "moves": []}
    sent = {}

    def responder(op, payload):
        if op == "get":
            return {"item": dict(stored)}
        sent[op] = payload
        return {"ok": True}

    games = Collection(Store(_drv(monkeypatch, responder), _S), "game")
    game = await games.get("current")
    game["moves"].append("A1")
    await games.put("current", game, if_version=game["_v"])
    assert sent["put"]["item"]["moves"] == ["A1"]
    assert (sent["put"]["pk"], sent["put"]["sk"]) == ("_", "game#current")
    assert sent["put"]["cond"] == {"if_version": 7}


def test_malformed_json_response_maps_to_unavailable_and_records(monkeypatch):
    import io
    import urllib.request

    class _BadResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"<html>502 bad gateway</html>"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _BadResp())
    d = HTTPDriver(url="https://broker/_state", token="t.sig", schema=_S)
    with pytest.raises(StateUnavailable):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=False, if_version=None)
    assert pop_last_state_error() == "StateUnavailable"


@pytest.mark.parametrize("payload", [b"null", b"[]", b'"oops"', b"42"])
def test_non_object_error_json_maps_to_unavailable_and_records(monkeypatch, payload):
    import io
    import urllib.error
    import urllib.request

    def boom(req, timeout=None):
        raise urllib.error.HTTPError("https://broker/_state", 502, "Bad Gateway", {}, io.BytesIO(payload))

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    d = HTTPDriver(url="https://broker/_state", token="t.sig", schema=_S)
    with pytest.raises(StateUnavailable):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=False, if_version=None)
    assert pop_last_state_error() == "StateUnavailable"


def test_truncated_broker_response_maps_to_unavailable_and_records(monkeypatch):
    import http.client
    import urllib.request

    class _Cut:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"{", 10)

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Cut())
    d = HTTPDriver(url="https://broker/_state", token="t.sig", schema=_S)
    with pytest.raises(StateUnavailable):
        d.put({"pk": "p", "sk": "s"}, if_not_exists=False, if_version=None)
    assert pop_last_state_error() == "StateUnavailable"
