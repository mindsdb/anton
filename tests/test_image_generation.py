"""ENG-4024: image generation — the image role, the `generate_image` tool and
the image role in the turn cost.

Every images API call here goes to an in-process stub transport (an
``httpx2.MockTransport`` under a real ``AsyncOpenAI`` client), so the requests
are the SDK's real wire format and nothing reaches the network.
"""

from __future__ import annotations

import base64
import json
import logging
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest

from anton.config.settings import AntonSettings
from anton.core.llm import images
from anton.core.llm.client import LLMClient
from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.provider import ProviderAuthError, Usage
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.settings import CoreSettings
from anton.core.tools import tool_handlers as th
from anton.core.tools.progress import ToolProgress
from anton.core.tools.registry import ToolOutcome, ToolRegistry
from anton.core.tools.tool_defs import GENERATE_IMAGE_TOOL, GENERATE_IMAGE_TOOL_NO_PAD_HELPER
from anton.core.turn_cost import EVENT_ROLES, TurnCost
from anton.workspace import Workspace
from tests.conftest import make_mock_llm, run_turn

MINDSHUB = "https://api.mindshub.ai/v1"


def _png(width: int, height: int) -> bytes:
    """A PNG header with these dimensions: enough for `sniff_image`."""
    ihdr = struct.pack(">II", width, height) + b"\x08\x06\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00\x00\x00\x00" + b"\x00" * 64


PNG = _png(1536, 1024)
PNG_B64 = base64.b64encode(PNG).decode()

# The usage shape observed live on gpt-image-2.6-flare (CONTRACT.md).
LIVE_USAGE = {
    "input_tokens": 16,
    "input_tokens_details": {"image_tokens": 0, "text_tokens": 16},
    "output_tokens": 824,
    "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
    "total_tokens": 840,
}


class Gateway:
    """The images API on a mock transport. Records each request."""

    def __init__(self, *, status: int = 200, body: dict | None = None, headers: dict | None = None):
        self.status = status
        self.body = body if body is not None else {
            "created": 1, "data": [{"b64_json": PNG_B64}], "output_format": "png", "usage": LIVE_USAGE,
        }
        self.headers = headers or {}
        self.requests: list[httpx2.Request] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body, headers=self.headers)

    def json_body(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)


def _provider(gateway: Gateway, *, base_url: str = MINDSHUB,
              flavor: str = OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH) -> OpenAIProvider:
    provider = OpenAIProvider(api_key="test-key", base_url=base_url, flavor=flavor)
    provider._client = openai.AsyncOpenAI(
        api_key="test-key",
        base_url=base_url,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handler)),
        max_retries=0,
    )
    return provider


def _client(gateway: Gateway, *, image_model: str | None = "gpt-image-2.6-flare", **kw) -> LLMClient:
    provider = _provider(gateway, **kw)
    return LLMClient(
        planning_provider=provider, planning_model="sonnet",
        coding_provider=provider, coding_model="haiku",
        image_model=image_model,
    )


@pytest.fixture(autouse=True)
def _fresh_catalog_cache():
    images._catalog_cache.clear()
    yield
    images._catalog_cache.clear()


# ── Settings ─────────────────────────────────────────────────────────


def test_image_model_setting_reads_its_env_var(monkeypatch):
    monkeypatch.setenv("ANTON_IMAGE_MODEL", "gpt-image-2.6-sunburst")
    assert AntonSettings(_env_file=None).image_model == "gpt-image-2.6-sunburst"
    monkeypatch.delenv("ANTON_IMAGE_MODEL")
    assert AntonSettings(_env_file=None).image_model is None


def test_from_settings_carries_the_image_model():
    settings = AntonSettings(
        _env_file=None, planning_provider="openai", coding_provider="openai",
        openai_api_key="k", image_model="gpt-image-2.6-sunburst",
    )
    assert LLMClient.from_settings(settings).image_model == "gpt-image-2.6-sunburst"


def test_the_turn_image_cap_defaults_to_eight_and_reads_its_env_var(monkeypatch):
    assert CoreSettings().max_images_per_turn == 8
    monkeypatch.setenv("ANTON_MAX_IMAGES_PER_TURN", "3")
    assert CoreSettings().max_images_per_turn == 3
    # One cap for the tool and the pad together: no per-cell setting.
    assert not hasattr(CoreSettings(), "scratchpad_max_images")


# ── Which model ──────────────────────────────────────────────────────

_CATALOG = {
    "data": [
        {"id": "sonnet", "kind": "chat", "default_for": ["planning"]},
        {"id": "gpt-image-2.6-flare", "kind": "image"},
        {"id": "gpt-image-2.6-sunburst", "kind": "image", "default_for": ["image"]},
    ]
}


def _catalog(payload: dict = _CATALOG):
    return patch("anton.minds_client.minds_request", return_value=json.dumps(payload).encode())


def test_a_configured_model_wins_without_reading_the_catalogue():
    with patch("anton.minds_client.minds_request", side_effect=AssertionError("read")):
        assert images.resolve_image_model(
            "my-image", base_url=MINDSHUB, api_key="k", mindshub=True
        ) == "my-image"


def test_unset_on_mindshub_takes_the_catalogue_image_default():
    with _catalog() as request:
        model = images.resolve_image_model(None, base_url=MINDSHUB, api_key="k", mindshub=True)
    assert model == "gpt-image-2.6-sunburst"
    assert request.call_args.args[0] == f"{MINDSHUB}/models?kind=image"


def test_a_role_default_on_a_chat_row_is_not_an_image_model():
    payload = {"data": [{"id": "sonnet", "kind": "chat", "default_for": ["image"]}]}
    with _catalog(payload):
        model = images.resolve_image_model(None, base_url=MINDSHUB, api_key="k", mindshub=True)
    assert model == images.DEFAULT_IMAGE_MODEL == "gpt-image-2.6-flare"


def test_off_mindshub_the_default_is_the_constant():
    with patch("anton.minds_client.minds_request", side_effect=AssertionError("read")):
        assert images.resolve_image_model(
            None, base_url="https://api.openai.com/v1", api_key="k", mindshub=False
        ) == "gpt-image-2.6-flare"


def test_an_unreadable_catalogue_falls_back_and_is_asked_once():
    with patch("anton.minds_client.minds_request", side_effect=OSError("down")) as request:
        for _ in range(3):
            assert images.resolve_image_model(
                None, base_url=MINDSHUB, api_key="k", mindshub=True
            ) == images.DEFAULT_IMAGE_MODEL
    assert request.call_count == 1


async def test_the_client_resolves_the_default_with_its_mindshub_key():
    client = _client(Gateway(), image_model=None)
    with _catalog() as request:
        assert await client.resolve_image_model() == "gpt-image-2.6-sunburst"
    assert request.call_args.args[1] == "test-key"


def test_a_disabled_role_default_falls_back_to_the_first_enabled_image_model():
    payload = {"data": [
        {"id": "sonnet", "kind": "chat"},
        {"id": "gpt-image-2.6-sunburst", "kind": "image", "default_for": ["image"], "enabled": False},
        {"id": "gpt-image-2.6-ember", "kind": "image"},
    ]}
    with _catalog(payload):
        model = images.resolve_image_model(None, base_url=MINDSHUB, api_key="k", mindshub=True)
    assert model == "gpt-image-2.6-ember"


def test_the_catalogue_is_cached_per_key():
    with _catalog() as request:
        images.catalog_offers_images(MINDSHUB, "key-a")
        images.catalog_offers_images(MINDSHUB, "key-a")
        images.catalog_offers_images(MINDSHUB, "key-b")
    assert [c.args[1] for c in request.call_args_list] == ["key-a", "key-b"]
    # The key itself is never part of the cache key.
    assert not any("key-a" in key for key in images._catalog_cache)


def test_a_read_catalogue_is_kept_an_hour_even_without_image_models(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(images.time, "monotonic", lambda: clock[0])
    with _catalog({"data": [{"id": "sonnet", "kind": "chat"}]}) as request:
        assert images.catalog_offers_images(MINDSHUB, "k") is False
        clock[0] += images._CATALOG_FAILURE_TTL_S + 1
        assert images.catalog_offers_images(MINDSHUB, "k") is False
    assert request.call_count == 1


def test_a_failed_read_keeps_the_last_good_answer_and_retries_soon(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(images.time, "monotonic", lambda: clock[0])
    with _catalog():
        assert images.catalog_offers_images(MINDSHUB, "k") is True
    clock[0] += images._CATALOG_TTL_S + 1
    with patch("anton.minds_client.minds_request", side_effect=OSError("down")) as failing:
        assert images.catalog_offers_images(MINDSHUB, "k") is True
        assert images.catalog_offers_images(MINDSHUB, "k") is True
    assert failing.call_count == 1
    clock[0] += images._CATALOG_FAILURE_TTL_S + 1
    with _catalog({"data": []}) as request:
        assert images.catalog_offers_images(MINDSHUB, "k") is False
    assert request.call_count == 1


def test_the_catalogue_cache_is_bounded():
    with _catalog():
        for i in range(images._CATALOG_CACHE_MAX + 5):
            images.catalog_offers_images(MINDSHUB, f"key-{i}")
        assert len(images._catalog_cache) == images._CATALOG_CACHE_MAX
    # The oldest keys went first: the first key is read again, the newest is not.
    with _catalog() as request:
        images.catalog_offers_images(MINDSHUB, f"key-{images._CATALOG_CACHE_MAX + 4}")
        images.catalog_offers_images(MINDSHUB, "key-0")
    assert [c.args[1] for c in request.call_args_list] == ["key-0"]


def test_role_default_model_skips_rows_the_key_may_not_use():
    from anton.minds_client import role_default_model

    rows = [
        {"id": "a", "kind": "image", "default_for": ["image"], "enabled": False},
        {"id": "b", "kind": "image", "default_for": ["image"]},
    ]
    assert role_default_model(rows, "image", kind="image") == "b"
    assert role_default_model(rows, "planning") is None


# ── The image provider ───────────────────────────────────────────────


def test_an_anthropic_only_client_has_no_image_provider():
    client = LLMClient(
        planning_provider=AsyncMock(), planning_model="sonnet",
        coding_provider=AsyncMock(), coding_model="haiku",
    )
    assert client.image_provider is None


def test_a_role_on_mindshub_is_preferred_for_images():
    openai_direct = _provider(Gateway(), base_url="https://api.openai.com/v1", flavor=OpenAIProvider.FLAVOR_OPENAI)
    mindshub = _provider(Gateway())
    client = LLMClient(
        planning_provider=openai_direct, planning_model="gpt",
        coding_provider=mindshub, coding_model="haiku",
    )
    assert client.image_provider is mindshub


# ── The call ─────────────────────────────────────────────────────────


async def test_a_generation_posts_json_and_books_the_image_role():
    gateway = Gateway()
    client = _client(gateway)
    seen: list = []
    client.usage_listener = lambda role, model, usage: seen.append((role, model, usage))

    result = await client.generate_image(prompt="a lighthouse at dusk", size="1536x1024", quality="low")

    request = gateway.requests[0]
    assert request.url.path == "/v1/images/generations"
    assert request.headers["authorization"] == "Bearer test-key"
    body = gateway.json_body()
    assert body == {
        "model": "gpt-image-2.6-flare", "prompt": "a lighthouse at dusk",
        "size": "1536x1024", "quality": "low",
    }
    assert (result.mime_type, result.extension, result.width, result.height) == ("image/png", "png", 1536, 1024)
    assert result.data == PNG
    [(role, model, usage)] = seen
    assert (role, model) == ("image", "gpt-image-2.6-flare")
    # Text tokens stay in input/output; image tokens are their own components.
    assert (usage.input_tokens, usage.output_tokens) == (16, 0)
    assert (usage.image_input_tokens, usage.image_output_tokens) == (0, 824)


async def test_reference_images_make_a_multipart_edit():
    gateway = Gateway()
    client = _client(gateway)
    ref = images.ReferenceImage("photo.png", PNG, "image/png")

    await client.generate_image(prompt="make the sky blue", reference_images=[ref])
    await client.generate_image(prompt="combine them", reference_images=[ref, ref._replace(name="b.png")])

    single, double = gateway.requests
    assert single.url.path == double.url.path == "/v1/images/edits"
    assert single.headers["content-type"].startswith("multipart/form-data")
    assert b'name="image"; filename="photo.png"' in single.content
    assert b"Content-Type: image/png" in single.content
    assert b'name="model"\r\n\r\ngpt-image-2.6-flare' in single.content
    assert b'name="prompt"\r\n\r\nmake the sky blue' in single.content
    assert double.content.count(b'name="image[]"') == 2


@pytest.mark.parametrize("status, body, headers, code, phrase", [
    (400, {"error": {"code": "moderation_blocked", "message": "Your request was rejected by the safety system."}},
     {}, "moderation_blocked", "safety system refused"),
    (400, {"error": {"code": "unsupported_model_kind", "message": "not an image model"}},
     {}, "unsupported_model_kind", "is not an image model"),
    # MindsHub's own refusal of a chat model on the images route.
    (400, {"error": {"code": "invalid_param", "param": "model", "message": "not an image model"}},
     {}, "unsupported_model_kind", "pick one in Settings"),
    (400, {"error": {"code": "invalid_param", "param": "size", "message": "bad size"}},
     {}, "invalid_param", "HTTP 400"),
    (402, {"error": {"code": "wallet_empty", "message": "Wallet is empty"}},
     {}, "wallet_empty", "No image was made"),
    (402, {"error": {"code": "budget_exceeded", "message": "Budget exceeded"}},
     {}, "budget_exceeded", "No image was made"),
    (429, {"error": {"code": "rate_limited", "message": "slow down"}},
     {"retry-after": "20"}, "rate_limited", "wait 20 s"),
    (503, {"error": {"message": "upstream unavailable"}}, {}, "provider_error", "HTTP 503"),
    (404, {"error": {"code": "model_not_found", "message": "no such model"}}, {}, "model_not_found", "HTTP 404"),
])
async def test_failures_come_back_as_messages_to_relay(status, body, headers, code, phrase):
    gateway = Gateway(status=status, body=body, headers=headers)
    with pytest.raises(images.ImageGenerationError) as caught:
        await _client(gateway).generate_image(prompt="x")
    assert caught.value.code == code
    assert caught.value.status_code == status
    assert phrase in str(caught.value)


@pytest.mark.parametrize("detail, phrase", [
    ("model_restricted", "restricted the model"),
    ("zdr_restricted", "Zero data retention"),
    ("workspace_read_only", "can no longer use"),
])
async def test_a_gateway_model_rule_keeps_its_own_code(detail, phrase):
    """An admin's rule and zero data retention each keep their code, and neither is retried."""
    body = {"error": {"code": "permission_denied", "message": "refused", "deny_detail": detail}}
    gateway = Gateway(status=403, body=body, headers={"X-MindsHub-Deny-Detail": detail})
    with pytest.raises(images.ImageGenerationError) as caught:
        await _client(gateway).generate_image(prompt="x")
    assert caught.value.code == detail
    assert phrase in str(caught.value)
    assert "No image was made" in str(caught.value)
    assert th._IMAGE_FAILURE_REASONS[detail] == "image_unavailable"


async def test_a_credits_refusal_tells_the_model_to_give_the_billing_link():
    """An image request never recalls the product skill, so the tool's message
    is all the model sees. Without these words, replies dropped the link and
    blamed the image service rather than the user's own account."""
    gateway = Gateway(status=402, body={"error": {"code": "wallet_empty", "message": "refused"}})
    with pytest.raises(images.ImageGenerationError) as caught:
        await _client(gateway).generate_image(prompt="x")
    message = str(caught.value)
    assert "https://console.mindshub.ai/settings/organization/billing to continue" in message
    assert "No image was made" in message
    assert "their own MindsHub account, not a fault in Cowork" in message
    assert "image generation uses credits" in message
    assert "give them the link in this message exactly as written" in message


async def test_a_budget_refusal_points_at_the_budget_not_at_credits():
    """Credits do not lift a spent budget, so the model must not say they do."""
    gateway = Gateway(status=402, body={"error": {"code": "budget_exceeded", "message": "refused"}})
    with pytest.raises(images.ImageGenerationError) as caught:
        await _client(gateway).generate_image(prompt="x")
    message = str(caught.value)
    assert "https://console.mindshub.ai/settings/organization/billing?tab=budgets&from=budget_denial" in message
    assert "spending budget, not a fault in Cowork, that an owner or admin can raise it" in message
    assert "uses credits" not in message
    assert "give them the link in this message exactly as written" in message


async def test_a_refusal_from_the_users_own_openai_key_says_nothing_about_mindshub_billing():
    """With the user's own OpenAI key, OpenAI bills the image; MindsHub credits
    do not pay for it, so the message must not send them to MindsHub billing,
    even when the body carries MindsHub's own billing code."""
    gateway = Gateway(status=402, body={"error": {"code": "wallet_empty", "message": "Billing hard limit reached"}})
    client = _client(gateway, base_url="https://api.openai.com/v1", flavor=OpenAIProvider.FLAVOR_OPENAI)
    with pytest.raises(images.ImageGenerationError) as caught:
        await client.generate_image(prompt="x")
    message = str(caught.value)
    assert caught.value.status_code == 402
    assert "No image was made" in message or "no image was" in message
    assert "console.mindshub.ai" not in message
    assert "MindsHub" not in message
    assert "credits" not in message


async def test_an_image_call_is_sent_once_even_where_the_sdk_would_retry():
    """A retried 5xx/429/timeout would draw, and bill, the picture again."""
    gateway = Gateway(status=503, body={"error": {"message": "busy"}})
    client = _client(gateway)
    # The SDK's default: two retries.
    client.image_provider._client = client.image_provider._client.with_options(max_retries=2)
    with pytest.raises(images.ImageGenerationError):
        await client.generate_image(prompt="x")
    assert len(gateway.requests) == 1


def test_output_details_without_an_image_count_leave_the_output_as_image_tokens():
    usage = images.image_call_usage({
        "input_tokens": 16, "output_tokens": 824,
        "output_tokens_details": {"reasoning_tokens": 0},
    })
    assert (usage.output_tokens, usage.image_output_tokens) == (0, 824)
    usage = images.image_call_usage({"output_tokens": 830, "output_tokens_details": {"text_tokens": 6}})
    assert (usage.output_tokens, usage.image_output_tokens) == (6, 824)


async def test_a_billed_reply_without_an_image_is_still_counted():
    gateway = Gateway(body={"created": 1, "data": [], "usage": LIVE_USAGE})
    client = _client(gateway)
    seen: list = []
    client.usage_listener = lambda role, model, usage: seen.append((role, usage.image_output_tokens))
    logged: list = []
    client.image_provider.usage_sink = logged.append
    with pytest.raises(images.ImageGenerationError) as caught:
        await client.generate_image(prompt="x")
    assert caught.value.code == "no_image"
    assert seen == [("image", 824)]
    assert [(r["role"], r["image_output"]) for r in logged] == [("image", 824)]


async def test_a_rejected_key_is_an_auth_error_after_one_confirmation_retry():
    gateway = Gateway(status=401, body={"error": {"message": "bad key"}})
    with pytest.raises(ProviderAuthError):
        await _client(gateway).generate_image(prompt="x")
    assert len(gateway.requests) == 2


async def test_a_reply_without_an_image_is_an_error():
    gateway = Gateway(body={"created": 1, "data": []})
    with pytest.raises(images.ImageGenerationError) as caught:
        await _client(gateway).generate_image(prompt="x")
    assert caught.value.code == "no_image"


async def test_no_image_role_without_an_openai_endpoint():
    client = LLMClient(
        planning_provider=AsyncMock(), planning_model="sonnet",
        coding_provider=AsyncMock(), coding_model="haiku",
    )
    with pytest.raises(images.ImageGenerationError) as caught:
        await client.generate_image(prompt="x")
    assert caught.value.code == "unavailable"


def test_sniff_reads_jpeg_and_webp_sizes():
    jpeg = (b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
            + b"\xff\xc0" + struct.pack(">HBHH", 17, 8, 600, 800) + b"\x00" * 16)
    assert images.sniff_image(jpeg) == ("jpeg", 800, 600)
    webp = b"RIFF" + b"\x00" * 4 + b"WEBPVP8X" + b"\x00" * 8 + (639).to_bytes(3, "little") + (479).to_bytes(3, "little")
    assert images.sniff_image(webp) == ("webp", 640, 480)
    assert images.sniff_image(b"not an image") == (None, None, None)


# ── The tool ─────────────────────────────────────────────────────────


def _session(tmp_path: Path, gateway: Gateway, **kw) -> SimpleNamespace:
    workspace = Workspace(tmp_path)
    workspace.initialize()
    return SimpleNamespace(
        _workspace=workspace,
        _llm=_client(gateway),
        _artifacts_touched=set(),
        _images_this_turn=0,
        _max_images_per_turn=8,
        _session_id=None,
        _scratchpads=None,
        **kw,
    )


async def _run(session, tc_input: dict) -> tuple[list[ToolProgress], ToolOutcome]:
    progress: list[ToolProgress] = []
    outcome = None
    async for item in th.handle_generate_image(session, tc_input):
        if isinstance(item, ToolProgress):
            progress.append(item)
        else:
            outcome = item
    assert isinstance(outcome, ToolOutcome)
    return progress, outcome


async def test_the_tool_saves_an_image_artifact_and_returns_its_path_not_the_pixels(tmp_path):
    gateway = Gateway()
    session = _session(tmp_path, gateway)

    progress, outcome = await _run(session, {"prompt": "A watercolor fox in a snowy forest", "size": "1536x1024"})

    assert outcome.ok is True, outcome.content
    # The model never sees the picture: no base64, and a small result.
    assert PNG_B64 not in outcome.content and len(outcome.content) < 2000
    payload = json.loads(outcome.content)
    saved = Path(payload["absolute_path"])
    assert saved.read_bytes() == PNG
    assert saved.parent.parent == Path(session._workspace.artifacts_dir)
    # `path` is relative to the project root: what Cowork's files-raw route takes.
    assert payload["path"] == f".anton/artifacts/{payload['artifact_slug']}/{saved.name}"
    assert (tmp_path / payload["path"]).read_bytes() == PNG
    assert (payload["mime_type"], payload["width"], payload["height"]) == ("image/png", 1536, 1024)
    assert payload["model"] == "gpt-image-2.6-flare"
    assert payload["usage"] == {
        "text_input_tokens": 16, "image_input_tokens": 0,
        "text_output_tokens": 0, "image_output_tokens": 824,
    }
    metadata = json.loads((saved.parent / "metadata.json").read_text())
    assert (metadata["type"], metadata["primary"]) == ("image", saved.name)
    assert saved.name == "a-watercolor-fox-in-a-snowy.png"
    # The host builds the turn's artifact cards from this set.
    assert session._artifacts_touched == {payload["artifact_slug"]}
    assert session._images_this_turn == 1
    assert [p.text for p in progress] == ["Generating an image with gpt-image-2.6-flare"]


async def test_the_filename_names_the_file_and_picks_the_format(tmp_path):
    gateway = Gateway()
    _, outcome = await _run(_session(tmp_path, gateway), {"prompt": "x", "filename": "Hero Banner.jpg"})
    assert gateway.json_body()["output_format"] == "jpeg"
    # The stub answered PNG, so the file is named for what it holds.
    assert Path(json.loads(outcome.content)["path"]).name == "hero-banner.png"


async def test_a_filename_path_saves_into_an_existing_artifact_folder(tmp_path):
    from anton.core.artifacts import ArtifactStore

    session = _session(tmp_path, Gateway())
    deck = ArtifactStore(session._workspace.artifacts_dir).create(
        name="Pitch deck", description="d", type="document", primary="deck.md",
    )
    _, outcome = await _run(
        session, {"prompt": "x", "filename": f".anton/artifacts/{deck.slug}/slides/hero.png"}
    )
    assert outcome.ok is True, outcome.content
    payload = json.loads(outcome.content)
    folder = Path(session._workspace.artifacts_dir) / deck.slug
    assert (folder / "slides" / "hero.png").read_bytes() == PNG
    assert payload["path"] == f".anton/artifacts/{deck.slug}/slides/hero.png"
    assert payload["artifact_slug"] == deck.slug
    assert "slides/hero.png" in payload["note"]
    # No artifact of its own: only the deck's folder holds a metadata file.
    assert [m.parent.name for m in folder.parent.glob("*/metadata.json")] == [deck.slug]
    assert session._artifacts_touched == {deck.slug}


async def test_a_filename_path_saves_elsewhere_in_the_project_without_overwriting(tmp_path):
    session = _session(tmp_path, Gateway())
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "fox.png").write_bytes(b"theirs")
    _, outcome = await _run(session, {"prompt": "x", "filename": "images/fox.png"})
    payload = json.loads(outcome.content)
    assert payload["path"] == "images/fox-2.png" and payload["artifact_slug"] is None
    assert (tmp_path / "images" / "fox.png").read_bytes() == b"theirs"
    assert not any(Path(session._workspace.artifacts_dir).glob("*/metadata.json"))


@pytest.mark.parametrize("filename, phrase", [
    ("../outside.png", "'..'"),
    ("/etc/outside.png", "inside the project"),
    (".git/hooks.png", "dot-folder"),
    (".anton/artifacts/no-such-artifact/x.png", "no artifact 'no-such-artifact'"),
    (".anton/artifacts/x.png", "an artifact's folder and a file"),
])
async def test_a_filename_path_outside_the_allowed_places_sends_nothing(tmp_path, filename, phrase):
    gateway = Gateway()
    _, outcome = await _run(_session(tmp_path, gateway), {"prompt": "x", "filename": filename})
    assert outcome.ok is False and outcome.reason == "invalid_path"
    assert phrase in outcome.content
    assert gateway.requests == []


async def test_on_a_cloud_pod_artifact_paths_are_still_project_paths(tmp_path):
    """A pod's artifacts root is a mount outside its workspace; the project
    keeps it at .anton/artifacts, which is the path a host resolves."""
    from anton.core.artifacts import ArtifactStore

    workspace = SimpleNamespace(base=tmp_path / "conversation", artifacts_dir=tmp_path / "project-artifacts")
    workspace.base.mkdir()
    session = _session(tmp_path, Gateway())
    session._workspace = workspace
    _, outcome = await _run(session, {"prompt": "a fox"})
    payload = json.loads(outcome.content)
    assert payload["path"] == f".anton/artifacts/{payload['artifact_slug']}/a-fox.png"
    assert Path(payload["absolute_path"]).parent.parent == workspace.artifacts_dir

    deck = ArtifactStore(workspace.artifacts_dir).create(name="Deck", description="d", type="document")
    _, outcome = await _run(session, {"prompt": "x", "filename": f".anton/artifacts/{deck.slug}/hero.png"})
    assert (workspace.artifacts_dir / deck.slug / "hero.png").exists(), outcome.content


def _worktree_session(tmp_path: Path, gateway: Gateway) -> tuple[SimpleNamespace, Path, Path, Path]:
    """A session whose host assigned it two checkouts, the cells' own first, a
    linked worktree of the Project's repository."""
    from tests.conftest import link_worktree

    project, tree, other = tmp_path / "project", tmp_path / "tree", tmp_path / "other"
    for folder in (project, other):
        folder.mkdir()
    link_worktree(project, tree)
    session = _session(project, gateway)
    session._scratchpads = SimpleNamespace(worktree_dirs=(tree, other), cell_sandbox=None, seatbelt_sandbox=None)
    return session, project, tree, other


async def test_a_worktree_chat_saves_a_relative_filename_in_its_checkout(tmp_path):
    session, project, tree, _ = _worktree_session(tmp_path, Gateway())
    _, outcome = await _run(session, {"prompt": "x", "filename": "docs/arch.png"})
    assert outcome.ok is True, outcome.content
    payload = json.loads(outcome.content)
    assert (tree / "docs" / "arch.png").read_bytes() == PNG
    assert payload["absolute_path"] == str(tree / "docs" / "arch.png")
    assert f"Saved in this chat's checkout, {tree}." in payload["note"]
    assert not (project / "docs").exists()


async def test_a_worktree_chat_saves_an_absolute_filename_in_any_assigned_checkout(tmp_path):
    session, project, tree, other = _worktree_session(tmp_path, Gateway())
    for folder in (tree, other):
        _, outcome = await _run(session, {"prompt": "x", "filename": str(folder / "img" / "hero.png")})
        assert outcome.ok is True, outcome.content
        assert (folder / "img" / "hero.png").read_bytes() == PNG
    assert not (project / "img").exists()


async def test_a_worktree_chat_never_saves_in_the_project_checkout(tmp_path):
    gateway = Gateway()
    session, project, tree, other = _worktree_session(tmp_path, gateway)
    refusals = {
        str(project / "docs" / "arch.png"): f"Error: This chat works in {tree}; write {tree / 'docs' / 'arch.png'} instead.",
        ".anton/memory/x.png": "dot-folder",
        str(tmp_path / "elsewhere" / "x.png"): f"filename must be inside this chat's checkouts ({tree}, {other})",
    }
    for filename, phrase in refusals.items():
        _, outcome = await _run(session, {"prompt": "x", "filename": filename})
        assert outcome.ok is False and outcome.reason == "invalid_path", filename
        assert phrase in outcome.content, outcome.content
    assert gateway.requests == []
    assert not (project / "docs").exists()


async def test_a_project_holding_its_repositories_names_the_copy_in_each_repositorys_checkout(tmp_path):
    """A Project folder that holds its repositories in subfolders: a filename
    or reference image there maps through the repository that holds it, and
    one that no checkout's repository holds is outside this chat's checkouts."""
    from tests.conftest import link_worktree

    gateway = Gateway()
    project, first, second = tmp_path / "project", tmp_path / "first", tmp_path / "second"
    project.mkdir()
    link_worktree(project / "alpha", first)
    link_worktree(project / "beta", second)
    (project / "alpha" / "docs").mkdir(parents=True)
    (project / "beta" / "docs").mkdir(parents=True)
    (project / "beta" / "docs" / "logo.png").write_bytes(PNG)
    (project / "cover.png").write_bytes(PNG)
    session = _session(project, gateway)
    session._scratchpads = SimpleNamespace(worktree_dirs=(first, second), cell_sandbox=None, seatbelt_sandbox=None)
    refusals = {
        str(project / "alpha" / "docs" / "n.png"): f"Error: This chat works in {first}; write {first / 'docs' / 'n.png'} instead.",
        str(project / "beta" / "n.png"): f"Error: This chat works in {second}; write {second / 'n.png'} instead.",
        str(project / "cover.png"): f"Error: filename must be inside this chat's checkouts ({first}, {second}): {project / 'cover.png'}",
    }
    for filename, refusal in refusals.items():
        _, outcome = await _run(session, {"prompt": "x", "filename": filename})
        assert (outcome.ok, outcome.reason, outcome.content) == (False, "invalid_path", refusal), filename
    references = {
        project / "beta" / "docs" / "logo.png": f"Error: This chat works in {second}; read {second / 'docs' / 'logo.png'} instead.",
        project / "cover.png": (
            f"Error: access denied: {project / 'cover.png'} is outside this chat's checkouts, the artifacts "
            "and the conversation's attachments."
        ),
    }
    for reference, refusal in references.items():
        _, outcome = await _run(session, {"prompt": "x", "reference_images": [str(reference)]})
        assert (outcome.ok, outcome.content) == (False, refusal), reference
    assert gateway.requests == []
    assert not (project / "alpha" / "docs" / "n.png").exists()


async def test_a_worktree_chat_still_saves_into_an_artifact_folder(tmp_path):
    from anton.core.artifacts import ArtifactStore

    session, project, _, _ = _worktree_session(tmp_path, Gateway())
    deck = ArtifactStore(session._workspace.artifacts_dir).create(
        name="Pitch deck", description="d", type="document", primary="deck.md",
    )
    _, outcome = await _run(session, {"prompt": "x", "filename": f".anton/artifacts/{deck.slug}/hero.png"})
    assert outcome.ok is True, outcome.content
    assert (Path(session._workspace.artifacts_dir) / deck.slug / "hero.png").read_bytes() == PNG


async def test_a_worktree_chat_reads_reference_images_from_its_checkout(tmp_path):
    gateway = Gateway()
    session, project, tree, _ = _worktree_session(tmp_path, gateway)
    (tree / "mockup.png").write_bytes(PNG)
    (project / "mockup.png").write_text("the Project's copy, not an image")
    _, outcome = await _run(session, {"prompt": "make it night", "reference_images": ["mockup.png"]})
    assert outcome.ok is True, outcome.content
    assert gateway.requests[0].url.path == "/v1/images/edits"

    _, outcome = await _run(session, {"prompt": "x", "reference_images": [str(project / "mockup.png")]})
    assert outcome.ok is False
    assert outcome.content == f"Error: This chat works in {tree}; read {tree / 'mockup.png'} instead."
    assert len(gateway.requests) == 1


async def test_a_worktree_chat_reads_a_reference_image_outside_the_project_as_a_desktop_chat_does(tmp_path):
    """Only the Project checkout's files are turned away, as read_image turns them away."""
    gateway = Gateway()
    session, project, _, _ = _worktree_session(tmp_path, gateway)
    elsewhere = tmp_path / "tmp" / "mockup.png"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(PNG)
    (project / ".github").mkdir()
    (project / ".github" / "logo.png").write_bytes(PNG)

    _, outcome = await _run(session, {"prompt": "x", "reference_images": [str(elsewhere)]})
    assert outcome.ok is True, outcome.content
    assert gateway.requests[0].url.path == "/v1/images/edits"

    hidden = project / ".github" / "logo.png"
    _, outcome = await _run(session, {"prompt": "x", "reference_images": [str(hidden)]})
    assert outcome.ok is False
    assert outcome.content == f"Error: access denied: {hidden} is a dot-file or inside a dot-directory."
    assert len(gateway.requests) == 1


async def test_a_worktree_chat_on_a_narrowed_host_refuses_a_reference_image_outside_its_checkouts(tmp_path):
    """A host that narrows the tool set keeps the whole fence; the Project isn't
    one of this chat's folders, so the refusal doesn't name it."""
    gateway = Gateway()
    session, _, _, _ = _worktree_session(tmp_path, gateway)
    session._tool_allowlist = frozenset({"generate_image"})
    elsewhere = tmp_path / "tmp" / "mockup.png"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(PNG)

    _, outcome = await _run(session, {"prompt": "x", "reference_images": [str(elsewhere)]})

    assert outcome.ok is False
    assert outcome.content == (
        f"Error: access denied: {elsewhere} is outside this chat's checkouts, the artifacts and the "
        "conversation's attachments."
    )
    assert gateway.requests == []


async def test_reference_images_are_read_from_the_project_and_sent_as_an_edit(tmp_path):
    (tmp_path / "photo.png").write_bytes(PNG)
    gateway = Gateway()
    progress, outcome = await _run(
        _session(tmp_path, gateway), {"prompt": "make it night", "reference_images": ["photo.png"]}
    )
    assert outcome.ok is True, outcome.content
    assert gateway.requests[0].url.path == "/v1/images/edits"
    assert json.loads(outcome.content)["edited_from"] == ["photo.png"]
    assert progress[0].text.startswith("Editing an image")


async def test_a_reference_that_is_not_an_image_sends_nothing(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    gateway = Gateway()
    session = _session(tmp_path, gateway)
    _, outcome = await _run(session, {"prompt": "x", "reference_images": ["notes.txt"]})
    assert outcome.ok is False and "not a PNG, JPEG or WebP" in outcome.content
    assert gateway.requests == [] and session._images_this_turn == 0


async def test_past_the_turn_cap_no_request_is_sent(tmp_path):
    gateway = Gateway()
    session = _session(tmp_path, gateway, )
    session._images_this_turn = session._max_images_per_turn = 2
    _, outcome = await _run(session, {"prompt": "one more"})
    assert outcome.ok is False and outcome.reason == "image_limit"
    assert "ANTON_MAX_IMAGES_PER_TURN=2" in outcome.content and "no request was sent" in outcome.content
    assert gateway.requests == []


async def test_the_cap_is_checked_before_reference_images_are_read(tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(th, "_image_references", lambda *a: read.append(a) or ([], None))
    session = _session(tmp_path, Gateway())
    session._images_this_turn = session._max_images_per_turn
    _, outcome = await _run(session, {"prompt": "x", "reference_images": ["huge.png"]})
    assert outcome.reason == "image_limit" and read == []


async def test_reference_images_are_read_off_the_event_loop(tmp_path, monkeypatch):
    import threading

    threads = []
    real = th._image_references

    def recording(*args):
        threads.append(threading.current_thread())
        return real(*args)

    monkeypatch.setattr(th, "_image_references", recording)
    (tmp_path / "photo.png").write_bytes(PNG)
    _, outcome = await _run(_session(tmp_path, Gateway()), {"prompt": "x", "reference_images": ["photo.png"]})
    assert outcome.ok is True
    assert threads and threads[0] is not threading.main_thread()


def _artifact(store, name: str, conversation: str | None):
    artifact = store.create(name=name, description="d", type="image", primary="a.png")
    if conversation:
        store.record_turn(artifact.slug, conversation_id=conversation, conversation_title=None,
                          turn_index=1, summary="s", files_touched=[])
    return artifact.slug


@pytest.mark.parametrize("session_id, claimed", [
    ("11111111-1111-1111-1111-111111111111", {"ours"}),
    (None, {"ours", "theirs", "unstamped"}),
])
def test_a_cell_created_artifact_is_this_turns_when_its_provenance_says_so(tmp_path, session_id, claimed):
    """The pad's generate_image() registers an image artifact the tool layer
    never sees. A folder that appeared during the cell is claimed when its
    provenance names this conversation; a sibling conversation's is not."""
    from anton.core.artifacts import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    existing = _artifact(store, "existing", None)
    before = th.snapshot_existing_artifacts(store)
    slugs = {
        "ours": _artifact(store, "ours", "11111111-1111-1111-1111-111111111111"),
        "theirs": _artifact(store, "theirs", "22222222-2222-2222-2222-222222222222"),
        "unstamped": _artifact(store, "unstamped", None),
    }
    session = SimpleNamespace(_artifacts_touched=set(), _session_id=session_id, _turn_count=0)
    th.track_edits_since(session, store, before, after=th.snapshot_existing_artifacts(store))
    assert session._artifacts_touched == {slugs[name] for name in claimed}
    assert existing not in session._artifacts_touched


async def test_a_safety_refusal_is_relayed_and_leaves_no_artifact(tmp_path):
    gateway = Gateway(status=400, body={"error": {"code": "moderation_blocked", "message": "blocked"}})
    session = _session(tmp_path, gateway)
    _, outcome = await _run(session, {"prompt": "something flagged"})
    assert outcome.ok is False and outcome.reason == "image_refused"
    assert "safety system refused" in outcome.content
    assert not any(Path(session._workspace.artifacts_dir).glob("*/metadata.json"))
    assert session._images_this_turn == 1  # a refused call may still be billed


@pytest.mark.parametrize("tc_input, reason", [
    ({}, "missing_name"),
    ({"prompt": "x", "size": "huge"}, "invalid_type"),
    ({"prompt": "x", "quality": "ultra"}, "invalid_type"),
    ({"prompt": "x", "filename": "a.gif"}, "invalid_type"),
])
async def test_bad_arguments_are_refused_before_any_request(tmp_path, tc_input, reason):
    gateway = Gateway()
    _, outcome = await _run(_session(tmp_path, gateway), tc_input)
    assert outcome.ok is False and outcome.reason == reason
    assert gateway.requests == []


def test_every_image_failure_reason_has_a_tier():
    from anton.core.root_cause import _SENTINEL_REASONS

    assert set(th._IMAGE_FAILURE_REASONS.values()) | {"image_failed", "image_limit"} <= set(_SENTINEL_REASONS)
    # Every MindsHub billing stop is a stop, not a failure to retry.
    for code in ("wallet_empty", "budget_exceeded", "included_allowance_exhausted"):
        assert th._IMAGE_FAILURE_REASONS[code] == "image_unavailable"


@pytest.mark.parametrize("nofollow", [False, True])
def test_a_reference_image_over_20_mib_is_refused_unread(tmp_path, monkeypatch, nofollow):
    big = tmp_path / "big.png"
    with big.open("wb") as handle:
        handle.truncate(20 * 1024 * 1024 + 1)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("read"))
    with pytest.raises(ValueError, match="larger than 20 MiB"):
        images.load_reference_image(big.resolve(), nofollow=nofollow)


def test_confined_reference_read_uses_the_already_approved_path(tmp_path, monkeypatch):
    path = (tmp_path / "reference.png").resolve()
    data = b"\x89PNG\r\n\x1a\n" + bytes(24)
    path.write_bytes(data)
    with monkeypatch.context() as patch:
        patch.setattr(images.os.path, "realpath", lambda *args, **kwargs: pytest.fail("resolved twice"))
        assert images.load_reference_image(path, nofollow=True).data == data


async def test_a_too_large_reference_uses_no_turn_image(tmp_path):
    gateway = Gateway()
    session = _session(tmp_path, gateway)
    with (tmp_path / "big.png").open("wb") as handle:
        handle.truncate(images.MAX_REFERENCE_BYTES + 1)
    _, outcome = await _run(session, {"prompt": "x", "reference_images": ["big.png"]})
    assert outcome.ok is False and "20 MiB" in outcome.content
    assert gateway.requests == [] and session._images_this_turn == 0


async def test_the_registry_dispatches_the_streaming_handler(tmp_path):
    registry = ToolRegistry()
    registry.register_tool(GENERATE_IMAGE_TOOL)
    outcome = await registry.dispatch_tool(_session(tmp_path, Gateway()), "generate_image", {"prompt": "x"})
    assert outcome.ok is True and json.loads(outcome.content)["status"] == "generated"


def test_the_schema_offers_the_contract_fields():
    props = GENERATE_IMAGE_TOOL.input_schema["properties"]
    assert set(props) == {"prompt", "reference_images", "size", "quality", "filename"}
    assert GENERATE_IMAGE_TOOL.input_schema["required"] == ["prompt"]


# ── The session ──────────────────────────────────────────────────────


def _image_tool(outcome: ToolOutcome):
    async def handler(_session, _input):
        yield ToolProgress("Generating an image with m")
        yield outcome

    return GENERATE_IMAGE_TOOL.__class__(
        name="generate_image", description="stub", input_schema={"type": "object", "properties": {}},
        handler=handler,
    )


async def _turn_events(tool_outcome: ToolOutcome) -> list:
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall

    llm = make_mock_llm()
    responses = [
        LLMResponse(content="", tool_calls=[ToolCall(id="toolu_1", name="generate_image", input={"prompt": "a fox"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content="Here it is.", usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ]

    def plan_stream(**_kw):
        async def gen():
            yield StreamComplete(response=responses.pop(0))
        return gen()

    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=MagicMock(base=Path.cwd())))
    session.tool_registry.register_tool(_image_tool(tool_outcome))
    try:
        return [event async for event in session.turn_stream("draw a fox")]
    finally:
        await session.close()


async def test_a_saved_image_reaches_the_host_as_a_tool_result_after_tool_done():
    from anton.core.llm.provider import StreamTaskProgress, StreamToolResult

    result = json.dumps({"status": "generated", "path": ".anton/artifacts/fox-1/fox.png", "width": 1024})
    events = await _turn_events(ToolOutcome(content=result, ok=True))
    [relayed] = [e for e in events if isinstance(e, StreamToolResult)]
    assert (relayed.name, relayed.id, relayed.content) == ("generate_image", "toolu_1", result)
    done = next(i for i, e in enumerate(events)
                if isinstance(e, StreamTaskProgress) and e.phase == "tool_done" and e.id == "toolu_1")
    assert events.index(relayed) > done


async def test_a_failed_image_sends_no_tool_result():
    from anton.core.llm.provider import StreamToolResult

    events = await _turn_events(ToolOutcome(content="Error: blocked", ok=False, reason="image_refused"))
    assert not [e for e in events if isinstance(e, StreamToolResult)]



async def _first_request(tmp_path: Path, llm, **config) -> tuple[str, set[str]]:
    workspace = Workspace(tmp_path / "workspace")
    workspace.initialize()
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace, **config))
    try:
        await run_turn(session, "Draw me a cat.")
    finally:
        await session.close()
    kwargs = llm.plan.call_args_list[0].kwargs
    return kwargs["system"], {tool["name"] for tool in kwargs["tools"]}


_CATALOG_NO_IMAGES = {"data": [{"id": "sonnet", "kind": "chat", "default_for": ["planning"]}]}
_CATALOG_IMAGES_LOCKED = {"data": [{"id": "gpt-image-2.6-flare", "kind": "image", "enabled": False}]}


@pytest.mark.parametrize("flavor, base_url, image_model, catalog, offered", [
    # MindsHub: the catalogue decides, failing closed.
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, None, _CATALOG, True),
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, None, _CATALOG_NO_IMAGES, False),
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, None, _CATALOG_IMAGES_LOCKED, False),
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, None, OSError("down"), False),
    # A configured image model turns it on whatever the catalogue says.
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, "gpt-image-2.6-sunburst", OSError("down"), True),
    # Elsewhere, as before: direct OpenAI yes, another server only when configured.
    (OpenAIProvider.FLAVOR_OPENAI, "https://api.openai.com/v1", None, AssertionError("read"), True),
    (OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC, "http://localhost:11434/v1", None, AssertionError("read"), False),
    (OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC, "http://localhost:11434/v1", "local-image", AssertionError("read"), True),
], ids=["mindshub-listed", "mindshub-none", "mindshub-locked", "mindshub-unreadable", "mindshub-configured",
        "openai", "generic", "generic-configured"])
async def test_the_tool_and_its_prompt_are_offered_where_an_images_api_is(
    tmp_path, flavor, base_url, image_model, catalog, offered,
):
    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=base_url, flavor=flavor)
    llm.image_model = image_model
    reply = (
        {"side_effect": catalog} if isinstance(catalog, BaseException)
        else {"return_value": json.dumps(catalog).encode()}
    )
    with patch("anton.minds_client.minds_request", **reply):
        system, tools = await _first_request(tmp_path, llm)
    assert ("generate_image" in tools) is offered
    # The mock's coding provider is Anthropic, so the pad helper is not offered.
    assert (GENERATE_IMAGE_TOOL_NO_PAD_HELPER.prompt in system) is offered
    assert "in the scratchpad instead" not in system


async def test_the_catalogue_is_read_off_the_event_loop_and_once_per_process(tmp_path):
    import threading

    threads = []

    def reply(*_a, **_kw):
        threads.append(threading.current_thread())
        return json.dumps(_CATALOG).encode()

    with patch("anton.minds_client.minds_request", side_effect=reply):
        for _ in range(2):
            llm = make_mock_llm()
            llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
            llm.image_model = None
            _, tools = await _first_request(tmp_path, llm)
            assert "generate_image" in tools
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


async def test_a_registry_built_before_the_turn_gets_the_tool_once_it_is_offered(tmp_path):
    """A host (goal mode) builds the tools before the first turn; the turn's
    catalogue check adds the tool then."""
    workspace = Workspace(tmp_path / "workspace")
    workspace.initialize()
    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
    llm.image_model = None
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    try:
        session._build_tools()
        assert "generate_image" not in {t.name for t in session.tool_registry.get_tool_defs()}
        with _catalog():
            await run_turn(session, "Draw me a cat.")
        assert "generate_image" in {t["name"] for t in llm.plan.call_args_list[0].kwargs["tools"]}
    finally:
        await session.close()


@pytest.mark.parametrize("catalog, offered", [(_CATALOG, True), (_CATALOG_NO_IMAGES, False)])
async def test_an_allowlist_may_name_the_tool_where_it_is_withheld(tmp_path, catalog, offered):
    """The cloud allowlist names generate_image unconditionally; a name that
    matches no tool is otherwise fatal."""
    from anton.cloud_turn.session import CLOUD_TOOL_ALLOWLIST

    assert "generate_image" in CLOUD_TOOL_ALLOWLIST
    workspace = Workspace(tmp_path / "workspace")
    workspace.initialize()
    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
    llm.image_model = None
    session = ChatSession(ChatSessionConfig(
        llm_client=llm, workspace=workspace, tool_allowlist=["scratchpad", "generate_image"],
    ))
    try:
        with _catalog(catalog):
            await run_turn(session, "Draw me a cat.")
        tools = {t["name"] for t in llm.plan.call_args_list[0].kwargs["tools"]}
        assert tools == ({"scratchpad", "generate_image"} if offered else {"scratchpad"})
    finally:
        await session.close()


def test_catalog_offers_images_only_for_a_usable_image_row():
    with _catalog():
        assert images.catalog_offers_images(MINDSHUB, "k") is True
    images._catalog_cache.clear()
    with _catalog(_CATALOG_IMAGES_LOCKED):
        assert images.catalog_offers_images(MINDSHUB, "k") is False
    images._catalog_cache.clear()
    with patch("anton.minds_client.minds_request", side_effect=OSError("down")):
        assert images.catalog_offers_images(MINDSHUB, "k") is False


@pytest.mark.parametrize("flavor, base_url, image_model, offered", [
    (OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH, MINDSHUB, None, True),
    (OpenAIProvider.FLAVOR_OPENAI, "https://api.openai.com/v1", None, True),
    # Reports "openai" like every OpenAIProvider, but has no images API.
    (OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC, "http://localhost:11434/v1", None, False),
    # A configured image model serves the tool on MindsHub, not the pad on a local server.
    (OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC, "http://localhost:11434/v1", "gpt-image-2.6-flare", False),
], ids=["mindshub", "openai", "generic", "generic-configured"])
async def test_the_pad_helper_is_offered_only_where_the_coding_connection_has_images(
    tmp_path, flavor, base_url, image_model, offered,
):
    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
    llm.image_model = image_model
    coding = OpenAIProvider(api_key="k", base_url=base_url, flavor=flavor)
    assert coding.export_connection_info().provider == "openai"
    llm.coding_provider = MagicMock(wraps=coding)
    llm.coding_provider.__class__ = OpenAIProvider
    llm.coding_provider.export_connection_info = MagicMock(return_value=coding.export_connection_info())
    llm.coding_provider.current_api_key = AsyncMock(return_value="k")
    with _catalog():
        system, tools = await _first_request(tmp_path, llm)
    assert "generate_image" in tools
    assert ("in the scratchpad instead" in system) is offered


async def test_a_remote_scratchpad_gets_no_pad_helper(tmp_path):
    """Only the local runtime sends a cell the turn's image allowance."""
    from functools import partial

    from anton.core.backends.remote import remote_scratchpad_runtime_factory

    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
    llm.image_model = None
    llm.coding_provider = llm.image_provider
    with _catalog():
        system, tools = await _first_request(
            tmp_path, llm,
            runtime_factory=partial(remote_scratchpad_runtime_factory, endpoint_url="https://x", api_key="k"),
        )
    assert "generate_image" in tools
    assert "in the scratchpad instead" not in system


async def test_the_offer_is_rechecked_at_each_turn(tmp_path):
    """A catalogue that gains (or loses) its image models changes the next
    turn's tools, without a new session."""
    workspace = Workspace(tmp_path / "workspace")
    workspace.initialize()
    llm = make_mock_llm()
    llm.image_provider = OpenAIProvider(api_key="k", base_url=MINDSHUB)
    llm.image_model = None
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))

    def tools(call: int) -> set[str]:
        return {t["name"] for t in llm.plan.call_args_list[call].kwargs["tools"]}

    try:
        with _catalog(_CATALOG_NO_IMAGES):
            await run_turn(session, "Draw me a cat.")
        images._catalog_cache.clear()
        with _catalog():
            await run_turn(session, "Draw me a cat.")
        images._catalog_cache.clear()
        with _catalog(_CATALOG_NO_IMAGES):
            await run_turn(session, "Draw me a cat.")
        assert ["generate_image" in tools(i) for i in range(3)] == [False, True, False]
    finally:
        await session.close()


async def test_the_pad_allowance_is_what_the_turn_has_left(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.initialize()
    session = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=workspace))
    try:
        session._max_images_per_turn = 3
        session._image_offer, session._pad_image_offer = True, False
        assert session._pad_image_allowance() is None  # helper not offered
        session._pad_image_offer = True
        session._images_this_turn = 1  # one from the tool
        assert session._pad_image_allowance() == 2
        session._take_pad_image()
        assert session._images_this_turn == 2 and session._pad_image_allowance() == 1
        session.spend_ceiling_reached = lambda: True
        assert session._pad_image_allowance() == 0
    finally:
        await session.close()


def test_the_runtime_books_pad_image_lines_in_the_turn_budget():
    from anton.core.backends.local import _record_pad_image

    taken: list = []
    booked: list = []
    budget = images.TurnImageBudget(
        allowance=lambda: 8, take=lambda: taken.append(1),
        record_usage=lambda model, usage: booked.append((model, usage)),
    )
    _record_pad_image(' {"event": "sent"}')  # no turn armed: ignored
    token = images.arm_turn_images(budget)
    try:
        _record_pad_image(' {"event": "sent"}')
        _record_pad_image(' {"event": "usage", "model": "m", "input": 16, "image_output": 824, "output": -3}')
        _record_pad_image(" not json")
    finally:
        images.disarm_turn_images(token)
    assert taken == [1]
    [(model, usage)] = booked
    assert (model, usage.input_tokens, usage.output_tokens, usage.image_output_tokens) == ("m", 16, 0, 824)
    tc = TurnCost()
    tc.add("image", model, usage)
    assert tc.total_tokens == 840


async def test_an_anthropic_only_session_has_no_image_tool(tmp_path):
    system, tools = await _first_request(tmp_path, make_mock_llm())
    assert "generate_image" not in tools
    assert "IMAGES:" not in system


async def test_the_session_hands_its_image_model_to_a_host_built_client_and_its_pads(tmp_path):
    client = _client(Gateway(), image_model=None)
    settings = AntonSettings(_env_file=None, image_model="gpt-image-2.6-sunburst", max_images_per_turn=3)
    session = ChatSession(ChatSessionConfig(llm_client=client, settings=settings))
    try:
        assert client.image_model == "gpt-image-2.6-sunburst"
        assert session._scratchpads._image_model == "gpt-image-2.6-sunburst"
        assert session._max_images_per_turn == 3
    finally:
        await session.close()


class _Pad:
    cell_sandbox = None

    async def start(self):
        pass


def _factory(seen: dict, *, takes_image_model: bool):
    if takes_image_model:
        def factory(*, name, cells, coding_provider, coding_model, coding_api_key,
                    coding_base_url, workspace_path, image_model=None):
            seen["image_model"] = image_model
            return _Pad()
    else:
        def factory(*, name, cells, coding_provider, coding_model, coding_api_key,
                    coding_base_url, workspace_path):
            seen["called"] = True
            return _Pad()
    return factory


@pytest.mark.parametrize("image_model, takes, expected", [
    ("gpt-image-2.6-sunburst", True, {"image_model": "gpt-image-2.6-sunburst"}),
    (None, True, {"image_model": None}),
    ("gpt-image-2.6-sunburst", False, {"called": True}),
])
async def test_the_manager_hands_the_image_model_to_a_factory_that_takes_it(image_model, takes, expected):
    from anton.core.backends.manager import ScratchpadManager

    seen: dict = {}
    manager = ScratchpadManager(
        runtime_factory=_factory(seen, takes_image_model=takes),
        coding_provider="openai", coding_model="m", coding_api_key="k",
        coding_base_url=MINDSHUB, image_model=image_model,
    )
    await manager.get_or_create("p")
    assert seen == expected


async def test_the_turn_cap_resets_each_turn(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.initialize()
    session = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=workspace))
    try:
        session._images_this_turn = 8
        await run_turn(session, "hi")
        assert session._images_this_turn == 0
    finally:
        await session.close()


# ── The turn cost ────────────────────────────────────────────────────


def test_image_calls_are_their_own_role_with_image_tokens_visible():
    assert "image" in EVENT_ROLES
    tc = TurnCost()
    tc.add("planning", "sonnet", Usage(input_tokens=1000, output_tokens=100))
    tc.add("image", "gpt-image-2.6-flare", Usage(input_tokens=16, image_input_tokens=300, image_output_tokens=824))
    assert (tc.image_input_tokens, tc.image_output_tokens) == (300, 824)
    assert tc.input_tokens == 1016  # text only
    assert tc.by_role["image"].model == "gpt-image-2.6-flare"
    assert tc.by_role["image"].tokens == 1140
    assert tc.total_tokens == 2240
    assert sum(s.tokens for s in tc.by_role.values()) == tc.total_tokens
    assert "unknown" not in tc.by_role


def test_the_turn_event_carries_the_image_role(caplog):
    s = ChatSession.__new__(ChatSession)
    s._turn_cost = TurnCost()
    s._turn_cost.add("image", "gpt-image-2.6-flare", Usage(input_tokens=16, image_output_tokens=824))
    s._llm = MagicMock(planning_model="planner", coding_model="coder")
    for name, value in (("_session_id", "conv-1"), ("_harness", "cowork"), ("_surface", "desktop"),
                        ("_user_id", None), ("_organization_id", None), ("_turn_count", 0),
                        ("_settings", None)):
        setattr(s, name, value)
    s._cancel_event = MagicMock(is_set=lambda: False)
    with patch("anton.analytics.send_event") as send:
        with caplog.at_level(logging.INFO, logger="anton.core.session"):
            s._emit_turn_cost()
    kw = send.call_args.kwargs
    assert (kw["image_model"], kw["image_tokens"], kw["image_calls"]) == ("gpt-image-2.6-flare", "840", "1")
    assert (kw["image_input_tokens"], kw["image_output_tokens"]) == ("0", "824")
    assert kw["tokens_total"] == "840"
    line = next(r.getMessage() for r in caplog.records if "turn_cost" in r.getMessage())
    assert "image=gpt-image-2.6-flare:840/1" in line and "image_output=824" in line


def test_a_chat_only_turn_line_is_unchanged(caplog):
    s = ChatSession.__new__(ChatSession)
    s._turn_cost = TurnCost()
    s._turn_cost.add("planning", "planner", Usage(input_tokens=10, output_tokens=1))
    s._llm = MagicMock(planning_model="planner", coding_model="coder")
    for name, value in (("_session_id", "conv-1"), ("_harness", "cowork"), ("_surface", "desktop"),
                        ("_user_id", None), ("_organization_id", None), ("_turn_count", 0),
                        ("_settings", None)):
        setattr(s, name, value)
    s._cancel_event = MagicMock(is_set=lambda: False)
    with patch("anton.analytics.send_event") as send:
        with caplog.at_level(logging.INFO, logger="anton.core.session"):
            s._emit_turn_cost()
    line = next(r.getMessage() for r in caplog.records if "turn_cost" in r.getMessage())
    assert "image_input=" not in line
    assert send.call_args.kwargs["image_calls"] == "0"


def test_the_usage_log_record_names_image_tokens_only_when_there_are_some():
    from anton.core.llm.provider import _usage_record, scratchpad_usage_record

    chat = _usage_record(role="planning", model="m", served_model=None, input_tokens=1,
                         output_tokens=1, cache_read=0, cache_creation=0)
    assert "image_output" not in chat
    image = scratchpad_usage_record({"role": "image", "model": "m", "input": 16, "image_output": 824})
    assert (image["role"], image["input"], image["image_output"]) == ("image", 16, 824)


# ── Images in artifacts ──────────────────────────────────────────────


def test_an_artifact_file_can_be_attached_to_a_page(tmp_path):
    from anton.core.tools.generate_artifact.attachments import resolve_attachments

    artifacts = tmp_path / ".anton" / "artifacts"
    image = artifacts / "fox-1234abcd" / "fox.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(PNG)
    hidden = artifacts / "fox-1234abcd" / ".published.json"
    hidden.write_text("{}")

    kept, dropped = resolve_attachments([str(image), str(hidden)], workspace=tmp_path)
    assert kept == [] and len(dropped) == 2  # without the root, `.anton/` is refused

    kept, dropped = resolve_attachments(
        [str(image), str(hidden)], workspace=tmp_path, owned_roots=(artifacts,)
    )
    assert [a.name for a in kept] == ["fox.png"]
    assert len(dropped) == 1 and ".published.json" in dropped[0]
