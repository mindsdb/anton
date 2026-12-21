"""The shared provider status-error mapper (ENG-598, fixed in ENG-747).

One mapper (`openai._raise_for_status_error`) serves all four call paths
(chat/stream × completions/responses). These tests pin the mapping policy:

- 401 → ProviderAuthError with the exact invalid-key copy.
- 429 whose body carries only a FastAPI detail (the MindsHub edge's request
  limit) → the rate-limit TransientProviderError, never TokenLimitExceeded.
- 403 + structured gateway code → ModelUnavailableError carrying code+model,
  with actionable copy per code.
- Any other 403 (BYOK region blocks, Anthropic permission errors, Cloudflare
  HTML) → the generic message, NEVER the plan copy.

ENG-747: every exception here is constructed by the REAL pinned OpenAI SDK
from a raw HTTP response (`httpx.MockTransport`), never hand-built. The
original suite duck-typed `exc.body` as the wire envelope
(``{"error": {...}}``) — but the SDK UNWRAPS that envelope
(``openai/_client.py``: ``data = body.get("error", body)``), so the tests
passed against a shape production never produces and the model-403 card
shipped dead. If the SDK's behavior ever changes, these tests notice;
hand-built fixtures cannot.
"""

from typing import NamedTuple

import anthropic
import httpx2 as httpx
import openai
import pytest

from anton.core.llm.anthropic import _raise_for_status_error as _raise_anthropic
from anton.core.llm.openai import _raise_for_status_error
from anton.core.llm.provider import (
    AllowanceExhaustedError,
    ContentTooLargeError,
    ContentValidationError,
    EndpointConfigurationError,
    ErrorBodyFields,
    FreeServingPausedError,
    BudgetExceededError,
    ModelNotInTierError,
    ModelRestrictedError,
    WorkspaceReadOnlyError,
    ZdrRestrictedError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderErrorBody,
    RequestRefusedError,
    TokenLimitExceeded,
    TransientProviderError,
    WalletEmptyError,
    WindowAllowanceExhaustedError,
    classify_transient,
    mindshub_billing_stop,
    mindshub_model_restriction,
    parse_reset_at,
    wallet_denial_code,
)
from anton.core.session import _is_provider_auth_error


def _sdk_error(status_code, json_body=None, text_body=None, headers=None):
    """Real `openai.APIStatusError`, built by the pinned SDK from a raw HTTP
    response — exactly what production call sites catch and hand to the
    mapper. This is the load-bearing difference from the original suite."""

    def handler(request: httpx.Request) -> httpx.Response:
        if text_body is not None:
            return httpx.Response(status_code, text=text_body, headers=headers)
        return httpx.Response(
            status_code, json=json_body if json_body is not None else {}, headers=headers
        )

    client = openai.OpenAI(
        # A real MindsHub host: since ENG-1693 the ORIGIN decides whether a
        # billing verdict is trusted, so a placeholder host would make every
        # "gateway" test below silently exercise the third-party path.
        base_url="https://api.mindshub.ai/v1",
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        client.chat.completions.create(
            model="latest:sonnet", max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
        )
    except openai.APIStatusError as exc:
        return exc
    raise AssertionError(f"SDK did not raise for HTTP {status_code}")


def _gateway_403(code, model="sonnet"):
    """The gateway's OpenAI-style 403 envelope, byte-shaped like the live
    body captured from prod on 2026-07-13 (ENG-747)."""
    return _sdk_error(403, json_body={"error": {
        "message": f"The model '{model}' is rejected.",
        "type": "invalid_request_error",
        "param": "model",
        "code": code,
    }})


# ── the SDK-unwrap regression itself ──────────────────────────────────

def test_sdk_unwraps_error_envelope():
    """Documents the SDK behavior that broke ENG-598: `exc.body` is the
    INNER error object, not the wire envelope. If this ever fails, the SDK
    changed its parsing and the mapper's shape assumptions need re-auditing."""
    exc = _gateway_403("model_access_denied")
    assert isinstance(exc.body, dict)
    assert "error" not in exc.body
    assert exc.body["code"] == "model_access_denied"


# ── 401 ───────────────────────────────────────────────────────────────

def test_401_json_maps_to_provider_auth_error():
    exc = _sdk_error(401, json_body={"error": {"message": "bad key"}})
    with pytest.raises(ProviderAuthError) as err:
        _raise_for_status_error(exc, "sonnet")
    # Keep the user-facing copy stable even though downstream classification
    # now keys on the canonical exception type.
    assert "Invalid API key" in str(err.value)
    assert not isinstance(err.value, ModelUnavailableError)
    # Pin the real mapper output to the same canonical predicate used by the
    # session; unrelated ConnectionError text must not enter this path.
    assert _is_provider_auth_error(err.value)


def test_401_html_body_maps_to_invalid_key():
    # nginx auth walls return HTML — the 401 branch must not need a body.
    exc = _sdk_error(401, text_body="<html>401 Authorization Required</html>")
    with pytest.raises(ProviderAuthError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert "Invalid API key" in str(err.value)
    assert _is_provider_auth_error(err.value)


# ── 429 with a FastAPI detail: a rate limit, not a quota ──────────────

# What the MindsHub edge sends when one IP floods api.mindshub.ai: a
# FastAPI-style body and no X-MindsHub-Reason.
_EDGE_REQUEST_LIMIT_BODY = {
    "detail": "You have reached your request limit. Please refer to the documentation "
    "for more details or contact us to request an increase in your limit.",
}


@pytest.mark.parametrize("make_error", [
    lambda: _sdk_error(429, json_body=_EDGE_REQUEST_LIMIT_BODY),
    lambda: _sdk_error(429, json_body={"error": _EDGE_REQUEST_LIMIT_BODY}),
    lambda: _wire_shaped_error(429, {"error": _EDGE_REQUEST_LIMIT_BODY}),
], ids=["top_level", "sdk_unwrapped_envelope", "wire_envelope"])
def test_the_edge_request_limit_429_is_a_rate_limit_not_out_of_credits(make_error):
    # A request flood is not a spent balance: no TokenLimitExceeded, and no
    # top-up link.
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(make_error(), "sonnet")
    assert err.value.code == "rate_limited"
    assert not isinstance(err.value, TokenLimitExceeded)
    assert "console.mindshub.ai" not in str(err.value)


def test_bare_429_is_transient_and_backs_off_in_session():
    # ENG-673 typed this path; ENG-1537 made it wait. A plain 429 is a velocity
    # limit — the one request-time status where the session must spend its
    # budget, because the SDK's retries fire seconds apart and the ceiling is
    # per-minute. Was session_backoff=False, which sent it down the count-based
    # path and re-issued the request twice with no delay.
    exc = _sdk_error(429, json_body={"code": "rate_limited"})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.session_backoff is True
    assert err.value.code == "rate_limited"
    assert "rate-limiting" in str(err.value).lower()


def test_bare_429_reads_retry_after_off_the_response():
    # ENG-1537: nothing in anton read this header before. The gateway sends it
    # on every velocity 429 as integer seconds; without it the session falls
    # back to a guessed curve instead of the interval the server named.
    exc = _sdk_error(429, json_body={}, headers={
        "Retry-After": "42", "X-MindsHub-Reason": "rate_limited",
    })
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.retry_after == 42.0


def test_retry_after_http_date_form_is_ignored_not_misparsed():
    # The date form is legal but nothing in use emits it, and reading it as a
    # number would produce an absurd delay. Absent hint → jittered curve.
    exc = _sdk_error(429, json_body={}, headers={
        "Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT",
        "X-MindsHub-Reason": "rate_limited",
    })
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.retry_after is None


@pytest.mark.parametrize("code", ["429", "rate_limit_exceeded"])
def test_azure_429_with_retry_after_ms_waits_the_named_interval(code):
    # Azure's per-minute limit, in both of its body dialects.
    exc = _sdk_error(429, json_body={"error": {
        "code": code,
        "message": "Requests have exceeded the token rate limit. Please retry after 6 seconds.",
    }}, headers={"retry-after-ms": "5500", "retry-after": "6"})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "gpt")
    assert err.value.code == "rate_limited"
    assert err.value.session_backoff is True
    assert err.value.retry_after == 5.5


@pytest.mark.parametrize("headers,expected", [
    ({"retry-after-ms": "bogus", "retry-after": "30"}, 30.0),
    ({"retry-after-ms": "-5", "retry-after": "30"}, 30.0),
    ({"Retry-After-Ms": "5500", "Retry-After": "6"}, 5.5),
])
def test_retry_after_ms_falls_back_and_ignores_case(headers, expected):
    from anton.core.llm.provider import retry_after_seconds

    exc = Exception()
    exc.headers = headers
    assert retry_after_seconds(exc) == expected


def test_rate_limit_exceeded_without_retry_after_ms_stays_unconfirmed():
    # OpenAI uses the same code for daily limits, which a short wait cannot clear.
    exc = _sdk_error(429, json_body={"error": {"code": "rate_limit_exceeded"}},
                     headers={"retry-after": "6"})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "gpt")
    assert err.value.session_backoff is False
    assert err.value.retry_after is None


def _openai_quota_429():
    """OpenAI's own quota dialect, byte-shaped like the live body captured
    from a zero-quota project key on 2026-07-28."""
    return _sdk_error(429, json_body={"error": {
        "message": (
            "You exceeded your current quota, please check your plan and "
            "billing details. For more information on this error, read the "
            "docs: https://platform.openai.com/docs/guides/error-codes/api-errors."
        ),
        "type": "insufficient_quota",
        "param": None,
        "code": "insufficient_quota",
    }})


def test_429_insufficient_quota_maps_to_token_limit():
    # BYOK OpenAI quota exhaustion is permanent for the identical request —
    # it must fail fast as a billing error, never enter the retry loop and
    # surface a misleading "provider overloaded" after the backoff budget.
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_for_status_error(_openai_quota_429(), "gpt-4o")
    assert "platform.openai.com" in str(err.value)
    # BYOK error: the remedy is the user's OpenAI billing, not a MindsHub plan.
    assert "console.mindshub.ai" not in str(err.value)


def test_429_insufficient_quota_never_transient():
    # Defense for direct classify_transient callers (mid-stream paths): the
    # quota 429 has no `detail`, so without the code-exact guard it would
    # classify as a retryable plain rate-limit.
    exc = _openai_quota_429()
    assert classify_transient(429, exc.body, provider="openai", model="gpt-4o") is None


def test_429_list_detail_never_reaches_user_copy():
    # FastAPI validation errors put a LIST in detail — its Python repr must
    # never reach user-facing copy.
    exc = _sdk_error(429, json_body={"detail": [{"loc": ["body", "x"], "msg": "field required"}]})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert "field required" not in str(err.value)
    assert not isinstance(err.value, TokenLimitExceeded)


# ── 403 with structured gateway codes ────────────────────────────────

def test_model_access_denied_maps_to_plan_copy():
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(_gateway_403("model_access_denied"), "sonnet")
    e = err.value
    assert e.code == "model_access_denied"
    assert e.model == "sonnet"
    assert "isn't included in your current MindsHub plan" in str(e)
    assert "upgrade" in str(e).lower()


def test_model_disabled_maps_to_hedged_copy():
    # Hedged until ENG-596's config lands everywhere: model_disabled can be
    # either a tier lock or an admin kill switch, so don't promise an upgrade
    # fixes it — but don't claim a transient outage either.
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(_gateway_403("model_disabled", model="opus"), "opus")
    e = err.value
    assert e.code == "model_disabled"
    assert e.model == "opus"
    assert "Switch models in Settings" in str(e)
    assert "temporarily unavailable. Try again" not in str(e)


def test_model_unavailable_is_a_connection_error():
    # Legacy call sites only know ConnectionError — the typed error must keep
    # flowing through them unchanged.
    with pytest.raises(ConnectionError):
        _raise_for_status_error(_gateway_403("model_disabled"), "sonnet")


def _wire_shaped_error(status_code, body):
    """Real `openai.APIStatusError` constructed DIRECTLY with an explicit
    body — bypassing the SDK's parse-and-unwrap on purpose. This is the only
    way to hand the mapper an envelope-shaped ``exc.body``: the pinned SDK
    always peels ``error`` (see test_sdk_unwraps_error_envelope), but
    anton's pyproject allows newer OpenAI 2.x releases and proxies can re-wrap,
    so the mapper's envelope fallback must stay pinned by a test that the
    MockTransport route physically cannot produce."""
    # A real MindsHub host — the origin is load-bearing since ENG-1693, and
    # this fixture stands in for OUR gateway (see the two in _sdk_error).
    request = httpx.Request("POST", "https://api.mindshub.ai/v1/chat/completions")
    response = httpx.Response(status_code, json=body if isinstance(body, dict) else None, request=request)
    return openai.APIStatusError("wire-shaped", response=response, body=body)


def test_envelope_shaped_403_maps_via_fallback():
    # A client that does NOT unwrap delivers the wire envelope verbatim —
    # the mapper's `envelope.get("code")` fallback is what classifies it.
    exc = _wire_shaped_error(403, {"error": {"code": "model_access_denied", "message": "no"}})
    with pytest.raises(ModelUnavailableError):
        _raise_for_status_error(exc, "sonnet")


# ── 403 WITHOUT the gateway codes: never the plan copy ────────────────

def test_byok_openai_403_falls_through_to_generic():
    # e.g. OpenAI region block — different error code.
    exc = _sdk_error(403, json_body={"error": {
        "code": "unsupported_country_region_territory",
        "message": "Country not supported.",
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "gpt-4o")
    assert not isinstance(err.value, ModelUnavailableError)
    assert "temporarily unavailable" in str(err.value)


def test_html_403_falls_through_to_generic():
    # Cloudflare/WAF blocks have no JSON body at all.
    exc = _sdk_error(403, text_body="<html>blocked</html>")
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ModelUnavailableError)


def test_403_with_no_code_falls_through_to_generic():
    exc = _sdk_error(403, json_body={"error": {"message": "forbidden"}})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ModelUnavailableError)


# ── precedence: a 429 never takes the model-403 copy ──────────────────

def test_429_with_detail_and_a_model_code_stays_a_rate_limit():
    # The model-403 logic keys on the 403 status, so a 429 carrying a model
    # code is still a rate limit. (The SDK unwraps this body to its "error"
    # member, which carries both fields.)
    exc = _sdk_error(429, json_body={
        "error": {"detail": "Monthly limit exceeded for tokens: 5/5",
                  "code": "model_disabled"},
    })
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, (TokenLimitExceeded, ModelUnavailableError))


# ── 5xx / infra failures are transient (ENG-673) ──────────────────────

def test_500_is_transient_fail_fast():
    # ENG-673: a request-time 5xx is transient (retryable), but SDK-retried
    # already → fail fast with the honest typed message, no session backoff.
    exc = _sdk_error(500, json_body={})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.session_backoff is False
    assert "returned 500" in str(err.value)


# ── 404 model-not-found (ENG-1145) ────────────────────────────────────


def test_404_object_body_maps_to_model_unavailable():
    # A 404 is "model isn't served here", NOT a transient outage — it must be a
    # ModelUnavailableError (permanent, no retry copy), surfacing the provider's
    # message so the user switches models rather than waiting.
    exc = _sdk_error(404, json_body={"error": {
        "message": "models/foo is not found for API version v1beta.",
    }})
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(exc, "foo")
    assert err.value.code == "model_not_found"
    assert "is not found" in str(err.value)
    assert "temporarily unavailable" not in str(err.value)
    assert not isinstance(err.value, TransientProviderError)


def test_404_gemini_array_body_unwrapped_and_surfaced():
    # Gemini's OpenAI-compat CHAT errors arrive as a single-element ARRAY, which
    # the SDK stores verbatim (exc.body is a list, not a dict). The mapper must
    # unwrap it, or the model-not-found reason is lost to the generic message —
    # the exact ENG-1145 symptom ("Server returned 404 ... temporarily
    # unavailable" instead of Google's real copy).
    exc = _sdk_error(404, json_body=[{"error": {
        "message": "This model models/gemini-2.5-flash is no longer available to new users.",
        "code": 404,
        "status": "NOT_FOUND",
    }}])
    assert isinstance(exc.body, list)  # pin the SDK behavior this fix relies on
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(exc, "gemini-2.5-flash")
    assert "no longer available to new users" in str(err.value)
    assert "Switch models in Settings" in str(err.value)


def test_404_openai_model_not_found_code_maps_to_model_unavailable():
    # OpenAI's unknown-model 404 carries code=model_not_found (SDK-unwrapped to
    # the top level) — model-specific, so "switch models" is the right remedy.
    exc = _sdk_error(404, json_body={"error": {
        "message": "The model `gpt-x` does not exist or you do not have access to it.",
        "type": "invalid_request_error",
        "code": "model_not_found",
    }})
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(exc, "gpt-x")
    assert err.value.code == "model_not_found"


def test_404_bad_endpoint_is_config_error_not_model_unavailable():
    # A misrouted/misconfigured endpoint (bad base URL, missing /v1, proxy path)
    # also 404s, with a body that says nothing about the model — that must NOT
    # become "switch models". FastAPI-style {"detail": "Not Found"}.
    exc = _sdk_error(404, json_body={"detail": "Not Found"})
    with pytest.raises(EndpointConfigurationError) as err:
        _raise_for_status_error(exc, "sonnet")
    # A distinct type (still a ConnectionError) so the CLI defaults it to `setup`,
    # not `retry` — retry re-sends the same misrouted request (ENG-1145 review).
    assert isinstance(err.value, ConnectionError)
    assert not isinstance(err.value, ModelUnavailableError)
    assert "endpoint" in str(err.value).lower()
    assert "Switch models" not in str(err.value)


def test_404_html_body_is_config_error():
    # An nginx/proxy 404 returns HTML (SDK stores it as a string body, not dict).
    exc = _sdk_error(404, text_body="<html>404 Not Found</html>")
    with pytest.raises(EndpointConfigurationError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ModelUnavailableError)
    assert "endpoint" in str(err.value).lower()


def test_404_model_message_without_terminator_is_normalized():
    # A model-oriented 404 whose provider message has NO trailing punctuation
    # must not run into the appended sentence ("...available Switch models").
    # The mapper normalizes the terminator rather than trusting the provider's
    # punctuation (ENG-1145 review).
    exc = _sdk_error(404, json_body={"error": {
        "message": "models/foo is no longer available",  # no period
        "status": "NOT_FOUND",
    }})
    with pytest.raises(ModelUnavailableError) as err:
        _raise_for_status_error(exc, "foo")
    assert "available. Switch models" in str(err.value)
    assert "available Switch" not in str(err.value)


# ── content-shaped rejections (ENG-1992) ──────────────────────────────
# The provider permanently rejects a request because some content BLOCK in
# history reached it in a shape it can't parse — not an availability issue,
# so retrying the identical request fails identically every time.

def test_openai_responses_dialect_maps_to_content_validation():
    # The exact body from the live ENG-1992 incident (MindsHub Air / OpenAI
    # Responses API): a stray Anthropic-shaped image block reached the real
    # upstream and got rejected by its own content-type enum.
    exc = _sdk_error(400, json_body={"error": {
        "message": (
            "Invalid value: 'image'. Supported values are: 'input_text', "
            "'input_image', 'input_audio', 'output_text', 'refusal', "
            "'input_file', 'computer_screenshot', 'summary_text', and "
            "'encrypted_content'."
        ),
        "type": "invalid_request_error",
        "param": "input[70].content[0].type",
        "code": "invalid_value",
    }})
    with pytest.raises(ContentValidationError):
        _raise_for_status_error(exc, "mindshub_air")


def test_anthropic_dialect_maps_to_content_validation():
    # The earlier incident this bug class is a recurrence of (turn_errors.py's
    # is_image_format_error): an OpenAI-shaped image_url block reaching a
    # Claude-backed model.
    exc = _sdk_error(400, json_body={"error": {
        "message": (
            "Input tag 'image_url' found using 'type' does not match any of "
            "the expected tags: 'image'"
        ),
        "type": "invalid_request_error",
    }})
    with pytest.raises(ContentValidationError):
        _raise_for_status_error(exc, "sonnet")


def test_unrelated_invalid_request_error_falls_through_to_generic():
    # A 400 invalid_request_error that has nothing to do with content shape
    # (a plain bad-parameter error) must not be misclassified as a
    # content-validation failure — that would trigger a conversation repair
    # for a problem no repair can fix.
    exc = _sdk_error(400, json_body={"error": {
        "message": "'model' is a required property",
        "type": "invalid_request_error",
        "param": "model",
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ContentValidationError)


def test_content_validation_error_is_a_connection_error():
    # Preserve generic ConnectionError compatibility for legacy callers while
    # typed readers distinguish content-shape failures from provider auth.
    assert issubclass(ContentValidationError, ConnectionError)


# ── content-SIZE rejections (ENG-2689) ────────────────────────────────
# Same permanence as the shape family above, different remedy: the image is
# too big for the model and only the user can fix that. The live incident body
# — a user's 8.3M-pixel PNG, well under every byte limit anton enforces.

_PATCHES_400 = {
    "message": (
        "The image you provided requires 32400 patches after processing, "
        "exceeding the limit of 30000. Please resize the image and try again."
    ),
    "type": "invalid_request_error",
    "param": "input",
    "code": "invalid_value",
}


def test_oversized_image_maps_to_content_too_large():
    exc = _sdk_error(400, json_body={"error": dict(_PATCHES_400)})
    with pytest.raises(ContentTooLargeError):
        _raise_for_status_error(exc, "gpt-5.6-luna")


def test_oversized_image_keeps_the_providers_own_remedy():
    """The defect users actually saw. This 400 used to fall off the end of the
    ladder into the generic ConnectionError, which asserts the failure is
    TEMPORARY and invites exactly the retry that cannot work — while discarding
    the one sentence that told the user how to fix it."""
    exc = _sdk_error(400, json_body={"error": dict(_PATCHES_400)})
    with pytest.raises(ContentTooLargeError) as err:
        _raise_for_status_error(exc, "gpt-5.6-luna")
    text = str(err.value)
    assert "Please resize the image and try again." in text
    assert "temporarily unavailable" not in text
    assert "try again in a moment" not in text.lower()


def test_content_too_large_is_a_content_validation_error():
    """Subclassing is what keeps the ENG-1992 machinery working unchanged: the
    session's no-retry rule and cowork-server's history repair both key on the
    parent, so neither had to learn the subtype exists."""
    assert issubclass(ContentTooLargeError, ContentValidationError)
    assert issubclass(ContentTooLargeError, ConnectionError)


def test_request_refused_error_is_not_a_connection_error():
    """The opposite of its siblings, on purpose. A ConnectionError reads as a
    failure a retry may fix: the completion verifier books one as transient,
    so a refused verdict call would never latch and would be re-sent on every
    turn. A refused request fails the same way on every retry."""
    assert not issubclass(RequestRefusedError, ConnectionError)


def test_an_oversized_non_image_payload_is_not_a_content_rejection():
    """Guard on the DESTRUCTIVE direction. Classifying a 400 as a content
    rejection makes cowork-server strip EVERY image block from the
    conversation's stored history — so a 400 that never mentions an image must
    not qualify, however much it talks about exceeding a limit."""
    exc = _sdk_error(400, json_body={"error": {
        "message": "Your input exceeds the maximum context length of 128000 tokens.",
        "type": "invalid_request_error",
        "param": "input",
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ContentValidationError)


def test_a_non_400_error_type_is_never_a_content_rejection():
    """The classifier keys on `invalid_request_error`. A rate-limit body that
    happens to mention an image must not be read as a permanent refusal — that
    would turn a wait-and-retry into a destroyed conversation."""
    exc = _sdk_error(429, json_body={"error": {
        "message": "Too many image requests — please resize your workload.",
        "type": "rate_limit_error",
    }})
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, ContentValidationError)


# ── the M3 wallet taxonomy (ENG-1169) ─────────────────────────────────

def _gateway_402(code="wallet_empty", headers=None):
    """The M3 gateway's out-of-credits 402, byte-shaped like
    `minds/inference/errors.py:wallet_empty` (OpenAI lanes)."""
    return _sdk_error(402, json_body={"error": {
        "message": "Your wallet has no balance to cover the model 'sonnet'.",
        "type": "invalid_request_error",
        "param": None,
        "code": code,
    }}, headers=headers)


def test_gateway_402_wallet_empty_maps_to_token_limit():
    # The live shape: body code AND the X-MindsHub-Reason header. Before
    # ENG-1169 this fell to the generic "temporarily unavailable" copy, got
    # auto-retried, and the out-of-credits card never rendered.
    exc = _gateway_402(headers={
        "X-MindsHub-Reason": "wallet_empty",
        "X-MindsHub-Recovery-Url": "/billing",
    })
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_for_status_error(exc, "sonnet")
    msg = str(err.value)
    assert "402" in msg and "credit" in msg.lower()
    assert "temporarily unavailable" not in msg
    assert "billing" in msg


def test_gateway_402_body_code_alone_maps_to_token_limit():
    # No headers (a proxy stripped them) — the body code is enough.
    exc = _gateway_402()
    with pytest.raises(TokenLimitExceeded):
        _raise_for_status_error(exc, "sonnet")


def test_gateway_402_header_alone_maps_to_token_limit():
    # Code-less body (the anthropic-dialect lane strips it) but the
    # X-MindsHub-Reason header survives — header is the fallback discriminator.
    exc = _sdk_error(
        402,
        json_body={"error": {"message": "Your wallet has no balance.",
                             "type": "invalid_request_error"}},
        headers={"X-MindsHub-Reason": "wallet_empty"},
    )
    with pytest.raises(TokenLimitExceeded):
        _raise_for_status_error(exc, "sonnet")


def test_byok_402_stays_generic():
    # A non-gateway 402 (e.g. OpenRouter's insufficient-credits dialect)
    # carries no wallet code — it must NOT get the MindsHub credits card/CTA;
    # the remedy is the user's own provider billing. Mirrors cowork-server's
    # test_byok_402_stays_generic.
    exc = _sdk_error(402, json_body={"error": {
        "message": "Insufficient credits. Add more at openrouter.ai.",
        "code": 402,
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)
    assert "402" in str(err.value)


def test_gateway_429_allowance_exhausted_maps_to_token_limit():
    # The M3 allowance 429 carries a structured code but NO FastAPI `detail`,
    # so the legacy 429→TokenLimitExceeded branch misses it; before ENG-1169
    # it was misclassified as a retryable rate limit and surfaced as
    # "provider overloaded" after burning the backoff budget.
    exc = _sdk_error(429, json_body={"error": {
        "message": "Your included token allowance for 'sonnet' is exhausted.",
        "type": "rate_limit_error",
        "param": None,
        "code": "included_allowance_exhausted",
    }}, headers={"X-MindsHub-Reason": "included_allowance_exhausted"})
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_for_status_error(exc, "sonnet")
    assert "allowance" in str(err.value)


def test_gateway_velocity_429_stays_transient():
    # The gate's velocity 429 (`rate_limited`, ENG-878 TPM/RPM) means "slow
    # down and retry" — it must stay transient, never the credits card.
    exc = _sdk_error(429, json_body={"error": {
        "message": "Rate limit exceeded for model 'sonnet'. Please slow down and retry.",
        "type": "rate_limit_error",
        "param": None,
        "code": "rate_limited",
    }}, headers={"X-MindsHub-Reason": "rate_limited", "Retry-After": "15"})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.code == "rate_limited"


def test_wallet_denial_code_reads_both_dialects():
    # The mid-stream guard reads the bare-APIError body directly: SDK-unwrapped
    # (top-level code) AND wire-envelope (nested) shapes must both resolve.
    assert wallet_denial_code({"code": "wallet_empty"}) == "wallet_empty"
    assert (
        wallet_denial_code({"error": {"code": "included_allowance_exhausted"}})
        == "included_allowance_exhausted"
    )
    assert (
        wallet_denial_code({"code": "free_air_daily_spend_fuse_exceeded"})
        == "free_air_daily_spend_fuse_exceeded"
    )
    assert (
        wallet_denial_code({"code": "budget_exceeded"})
        == "budget_exceeded"
    )
    assert wallet_denial_code({"error": {"code": "rate_limited"}}) is None
    assert wallet_denial_code({"code": 402}) is None
    assert wallet_denial_code(None) is None
    assert wallet_denial_code("<html>402</html>") is None


def test_the_error_body_is_split_into_its_two_levels():
    # The Anthropic wire shape keeps the envelope; its top-level `type` is the
    # constant "error", which is why readers pick their own order per field.
    wire = ProviderErrorBody.parse({"type": "error", "error": {
        "type": "invalid_request_error", "message": "denied", "code": "wallet_empty",
    }})
    assert wire.has_envelope is True
    assert wire.top.type == "error"
    assert wire.envelope.type == "invalid_request_error"
    assert wire.code == "wallet_empty"  # read from the envelope when the top has none
    # The OpenAI SDK peels the envelope, so everything sits at the top level.
    peeled = ProviderErrorBody.parse({"code": "rate_limited", "deny_detail": "model_restricted"})
    assert peeled.has_envelope is False
    assert peeled.envelope == ErrorBodyFields()
    assert peeled.code == "rate_limited"
    assert peeled.top.deny_detail == "model_restricted"
    # The top-level code wins when both levels carry one.
    both = ProviderErrorBody.parse({"code": "wallet_empty", "error": {"code": "rate_limited"}})
    assert both.code == "wallet_empty"
    # Values are kept as sent, not coerced.
    assert ProviderErrorBody.parse({"code": ["wallet_empty"]}).code == ["wallet_empty"]
    # The plan stops' fields sit at the top level of the wire body, beside `error`.
    plan = ProviderErrorBody.parse({"window": "5h", "required_tier": "pro", "error": {"window": "7d"}})
    assert (plan.top.window, plan.top.required_tier, plan.envelope.window) == ("5h", "pro", "7d")
    balance = ProviderErrorBody.parse({"balance_use": "off", "error": {"balance_use": "on"}})
    assert (balance.top.balance_use, balance.envelope.balance_use) == ("off", "on")
    # Anything but a dict parses as empty, and so does a non-object `error`.
    for junk in (None, "<html>402</html>", [{"code": "wallet_empty"}], {"error": "denied"}):
        parsed = ProviderErrorBody.parse(junk)
        assert parsed.has_envelope is False
        assert parsed.top.code is None and parsed.envelope == ErrorBodyFields()


def test_classify_transient_reads_only_the_envelope_when_there_is_one():
    # The transient classifier treats a present envelope as the whole error
    # object and never falls back to the top level for `type` or `code`, unlike
    # the other readers. A transient-looking top-level type beside an envelope
    # that names no type or code therefore stays unclassified.
    body = {"type": "overloaded_error", "error": {"message": "bad request"}}
    assert classify_transient(400, body, provider="p") is None
    # Without an envelope, the top level is the error object.
    assert classify_transient(400, {"type": "overloaded_error"}, provider="p") is not None


# ── the anthropic twin (ENG-1169) ─────────────────────────────────────

def test_anthropic_401_maps_to_provider_auth_error():
    # No real-SDK 401 coverage existed for the anthropic mapper before this
    # (review feedback on ENG-1310) — only openai's 401 was pinned against
    # actual SDK output; anthropic's own "Invalid API key — …" copy was
    # untested except via a hand-built ConnectionError.
    exc = _anthropic_sdk_error(401, json_body={"type": "error", "error": {
        "type": "authentication_error",
        "message": "invalid x-api-key",
    }})
    with pytest.raises(ProviderAuthError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert "Invalid API key" in str(err.value)
    assert _is_provider_auth_error(err.value)

def _anthropic_sdk_error(status_code, json_body=None, headers=None):
    """Real `anthropic.APIStatusError` from the pinned SDK — the anthropic
    twin of `_sdk_error`. The anthropic SDK does NOT unwrap the error
    envelope (unlike openai's), so `exc.body` is the wire shape."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code, json=json_body if json_body is not None else {}, headers=headers
        )

    client = anthropic.Anthropic(
        base_url="https://api.mindshub.ai",  # see the note in _sdk_error (ENG-1693)
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        client.messages.create(
            model="claude-sonnet", max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
        )
    except anthropic.APIStatusError as exc:
        return exc
    raise AssertionError(f"anthropic SDK did not raise for HTTP {status_code}")


def test_anthropic_402_wallet_code_maps_to_token_limit():
    # Wire-envelope code (the anthropic SDK stores the envelope unmodified).
    exc = _anthropic_sdk_error(402, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "Your wallet has no balance to cover the model 'claude'.",
        "code": "wallet_empty",
    }})
    with pytest.raises(TokenLimitExceeded):
        _raise_anthropic(exc, model="claude-sonnet")


def test_anthropic_402_header_alone_maps_to_token_limit():
    # The gateway's Anthropic lane drops the body code and keeps the
    # X-MindsHub-Reason header, so the header alone must map.
    exc = _anthropic_sdk_error(402, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "Your wallet has no balance to cover the model 'claude'.",
    }}, headers={"X-MindsHub-Reason": "wallet_empty"})
    with pytest.raises(TokenLimitExceeded):
        _raise_anthropic(exc, model="claude-sonnet")


def test_anthropic_byok_402_stays_generic():
    # No wallet code, no reason header → generic, never the credits card.
    exc = _anthropic_sdk_error(402, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "Your credit balance is too low to access the Anthropic API.",
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)


def test_anthropic_404_not_found_error_maps_to_model_unavailable():
    # ENG-1139: a bare Anthropic 404 for an unknown model must become a
    # ModelUnavailableError with the provider's own reason folded in once,
    # not the generic "temporarily unavailable, try again" ConnectionError
    # (which then got double-wrapped by session.py's fallback prose).
    exc = _anthropic_sdk_error(404, json_body={"type": "error", "error": {
        "type": "not_found_error",
        "message": "model: nonexistent-model-xyz",
    }})
    with pytest.raises(ModelUnavailableError) as err:
        _raise_anthropic(exc, model="nonexistent-model-xyz")
    assert err.value.code == "model_not_found"
    assert str(err.value).count("nonexistent-model-xyz") == 2  # template + provider detail, not 3+
    assert "temporarily unavailable" not in str(err.value)
    assert "Switch models in Settings" in str(err.value)


def test_429_wallet_code_never_transient():
    # Defense for direct classify_transient callers (the mid-stream paths):
    # the M3 allowance 429 has no `detail`, so without the code-exact guard
    # it would classify as a retryable plain rate-limit — same precedent as
    # the insufficient_quota guard above (ENG-1169 self-review).
    body = {"message": "allowance exhausted", "type": "rate_limit_error",
            "code": "included_allowance_exhausted"}
    assert classify_transient(429, body, provider="gw", model="sonnet") is None


def test_unhashable_code_never_crashes_the_classifier():
    # A hostile/buggy OpenAI-compatible endpoint sending a NON-STRING `code`
    # (e.g. a list) must fall through to the generic mapping — frozenset
    # membership hashes the value, so without the isinstance guard this
    # raised TypeError from inside the error classifier (ENG-1169 review).
    assert wallet_denial_code({"code": ["wallet_empty"]}) is None
    assert wallet_denial_code({"error": {"code": {"c": "wallet_empty"}}}) is None
    exc = _sdk_error(402, json_body={"error": {"message": "denied", "code": ["wallet_empty"]}})
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)
    assert classify_transient(429, {"code": ["wallet_empty"]}) is not None  # plain-429 path intact


def test_anthropic_mapper_also_reads_retry_after_and_the_velocity_signal():
    # ENG-1537 review finding 6: the anthropic twin's `retry_after=` passthrough
    # had no coverage — deleting it left all 87 mapper tests green, while the
    # same deletion in openai.py correctly reddened. The two mappers are meant
    # to be twins, so the untested one is where they drift.
    from anton.core.llm.anthropic import _raise_for_status_error as anthropic_mapper

    exc = _anthropic_sdk_error(429, json_body={"error": {"code": "rate_limited"}},
                               headers={"Retry-After": "42"})
    with pytest.raises(TransientProviderError) as err:
        anthropic_mapper(exc, provider="Anthropic", model="sonnet")
    assert err.value.retry_after == 42.0
    assert err.value.session_backoff is True
    assert err.value.code == "rate_limited"


def test_anthropic_mapper_does_not_wait_on_an_unconfirmed_429():
    # The twin must apply the same positive-signal rule, or the Gemini-dialect
    # quota hole exists on one door and not the other.
    from anton.core.llm.anthropic import _raise_for_status_error as anthropic_mapper

    exc = _anthropic_sdk_error(429, json_body={"error": {"code": 429}},
                               headers={"Retry-After": "42"})
    with pytest.raises(TransientProviderError) as err:
        anthropic_mapper(exc, provider="Anthropic", model="sonnet")
    assert err.value.session_backoff is False
    assert err.value.retry_after is None


# ── Only OUR gateway may select a billing verdict (ENG-1693) ───────────────
# cowork-server gates its own copies of these carriers (ENG-1537, ENG-1686),
# but that is too late: anton converts a wallet denial into a typed
# TokenLimitExceeded, which cowork-server matches at the TOP of its ladder,
# above all origin logic. So the check has to happen in these mappers.

def _byok_error(host, reason=None, json_body=None, status=402, headers_extra=None):
    """A real SDK error from an arbitrary OPENAI_COMPATIBLE endpoint."""
    import httpx2 as httpx

    def handler(request):
        headers = {"X-MindsHub-Reason": reason} if reason else {}
        headers.update(headers_extra or {})
        return httpx.Response(status, json=json_body or {}, headers=headers)

    client = openai.OpenAI(
        base_url=f"https://{host}/v1", api_key="k", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        client.chat.completions.create(
            model="m", max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    except openai.APIStatusError as exc:
        return exc
    raise AssertionError("the SDK did not raise")


@pytest.mark.parametrize("host", [
    "openrouter.ai",
    "api.openai.com",
    "mindshub.ai.evil.com",   # lookalike: the substring idiom used elsewhere accepts this
    "notmindshub.ai",
])
@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_third_party_cannot_conjure_the_credits_card(host, carrier):
    kwargs = ({"reason": "wallet_empty"} if carrier == "header"
              else {"json_body": {"code": "wallet_empty"}})
    exc = _byok_error(host, **kwargs)
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, TokenLimitExceeded), (
        f"{host} via {carrier} produced the out-of-credits card"
    )


@pytest.mark.parametrize("host", ["api.mindshub.ai", "mindshub.ai", "api.mdb.ai"])
@pytest.mark.parametrize("carrier", ["header", "body"])
def test_the_real_gateway_still_gets_the_credits_card(host, carrier):
    # ENG-1169 must not reopen: a genuine denial still fails fast onto the card.
    kwargs = ({"reason": "wallet_empty"} if carrier == "header"
              else {"json_body": {"code": "wallet_empty"}})
    with pytest.raises(TokenLimitExceeded):
        _raise_for_status_error(_byok_error(host, **kwargs), "sonnet")


def test_an_unknown_origin_still_maps():
    # Three-valued, mirroring cowork-server's gate: only a PROVABLE third party
    # is refused. A synthetic error carries no response, so the host is unknown
    # and behaviour is unchanged — which is what keeps the mid-stream wallet
    # paths working.
    from anton.core.llm.provider import origin_is_known_third_party

    assert origin_is_known_third_party(Exception("synthetic")) is False


def test_the_host_match_is_not_a_substring_test():
    # The idiom used elsewhere in this package for flavour detection
    # (`"mindshub.ai" in base_url`) accepts an attacker-registered lookalike.
    # A trust decision cannot use it.
    from anton.core.llm.provider import is_mindshub_host

    assert is_mindshub_host("api.mindshub.ai") is True
    assert is_mindshub_host("mdb.ai") is True
    assert is_mindshub_host("API.MINDSHUB.AI.") is True      # case + trailing dot
    assert is_mindshub_host("mindshub.ai.evil.com") is False
    assert is_mindshub_host("notmindshub.ai") is False
    assert is_mindshub_host(None) is False


# ── Every carrier, both mappers, and the mid-stream lane (ENG-1693 review) ──
# The first cut of this fix gated five sites and tested two. Reverting the
# anthropic gate or either mid-stream gate left the whole suite green.

@pytest.mark.parametrize("status,body,carrier", [
    (402, {"code": "wallet_empty"}, "body wallet code"),
    (429, {"detail": "you are out of credits, top up here"}, "FastAPI detail"),
    (403, {"error": {"code": "model_access_denied"}}, "403 plan copy"),
])
def test_no_carrier_lets_a_third_party_mint_mindshub_billing_copy(status, body, carrier):
    """Every branch that names MindsHub or links console.mindshub.ai must
    refuse a provably foreign origin — not just the two the first cut covered.

    A FastAPI `detail` is the cheapest carrier to abuse (one JSON key, no
    header), so it stays in the table though no branch reads it now.
    """
    exc = _byok_error("openrouter.ai", json_body=body, status=status)
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "sonnet")
    text = str(err.value)
    assert not isinstance(err.value, TokenLimitExceeded), f"{carrier} minted the credits card"
    assert "console.mindshub.ai" not in text, f"{carrier} leaked a MindsHub CTA: {text[:120]}"
    assert "MindsHub plan" not in text, f"{carrier} leaked MindsHub plan copy: {text[:120]}"


def test_the_gateway_keeps_its_billing_and_plan_carriers():
    """The mirror: none of the gates may break a real gateway denial. A 429
    with only a `detail` from our own host is the edge's request limit, so it
    stays a rate limit."""
    with pytest.raises(TokenLimitExceeded):
        _raise_for_status_error(_byok_error("api.mindshub.ai", json_body={"code": "wallet_empty"}), "s")
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(
            _byok_error("api.mindshub.ai", json_body={"detail": "Monthly limit exceeded"}, status=429), "s")
    assert not isinstance(err.value, TokenLimitExceeded)
    with pytest.raises(ModelUnavailableError):
        _raise_for_status_error(
            _byok_error("api.mindshub.ai", json_body={"error": {"code": "model_access_denied"}}, status=403), "s")


def _midstream_error(host, code="wallet_empty"):
    """Drive the REAL streaming path: HTTP 200 carrying an SSE error frame.

    This is the lane the first cut of the gate could not see — the bare
    `openai.APIError` raised here has no `.response`, only `.request`.
    """
    import json as _json

    frame = _json.dumps({"error": {"message": "nope", "type": "x", "code": code}})
    payload = f"data: {frame}\n\n".encode()

    def handler(request):
        return httpx.Response(200, content=payload,
                              headers={"Content-Type": "text/event-stream"})

    client = openai.OpenAI(
        base_url=f"https://{host}/v1", api_key="k", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        for _ in client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True,
        ):
            pass
    except Exception as exc:
        return exc
    raise AssertionError("the stream did not raise")


def test_the_midstream_lane_resolves_its_host():
    """The bug the review caught: `response_origin_host` read only `.response`,
    so this lane — where the attacker has the freest hand — was ungated."""
    from anton.core.llm.provider import origin_is_known_third_party, response_origin_host

    hostile = _midstream_error("evil.example.com")
    assert getattr(hostile, "response", None) is None      # no response…
    assert getattr(hostile, "request", None) is not None   # …but the host is right here
    assert response_origin_host(hostile) == "evil.example.com"
    assert origin_is_known_third_party(hostile) is True

    ours = _midstream_error("api.mindshub.ai")
    assert response_origin_host(ours) == "api.mindshub.ai"
    assert origin_is_known_third_party(ours) is False


@pytest.mark.parametrize("status,body", [
    (402, {"code": "wallet_empty"}),
    (429, {"detail": "out of credits"}),
])
def test_the_anthropic_twin_gates_the_same_carriers(status, body):
    """The twin had NO origin coverage — reverting its gate left the suite
    green, which is exactly how the two mappers drift apart."""
    from anton.core.llm.anthropic import _raise_for_status_error as anthropic_mapper

    exc = _anthropic_sdk_error(status, json_body=body)
    exc.response.request = httpx.Request("POST", "https://openrouter.ai/v1/messages")
    with pytest.raises(Exception) as err:
        anthropic_mapper(exc, provider="Anthropic", model="sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)
    assert "console.mindshub.ai" not in str(err.value)


def test_the_anthropic_twin_still_cards_a_real_gateway_denial():
    from anton.core.llm.anthropic import _raise_for_status_error as anthropic_mapper

    exc = _anthropic_sdk_error(402, json_body={"code": "wallet_empty"})
    exc.response.request = httpx.Request("POST", "https://api.mindshub.ai/v1/messages")
    with pytest.raises(TokenLimitExceeded):
        anthropic_mapper(exc, provider="Anthropic", model="sonnet")


def test_an_anthropic_429_list_detail_never_reaches_user_copy():
    """FastAPI validation errors put a LIST in `detail`; its Python repr must
    never render in the copy."""
    from anton.core.llm.anthropic import _raise_for_status_error as anthropic_mapper

    exc = _anthropic_sdk_error(429, json_body={"detail": [{"loc": ["body"], "msg": "bad"}]})
    exc.response.request = httpx.Request("POST", "https://api.mindshub.ai/v1/messages")
    with pytest.raises(Exception) as err:
        anthropic_mapper(exc, provider="Anthropic", model="sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)
    assert "loc" not in str(err.value)


def test_a_relayed_gateway_rate_limit_still_earns_the_session_wait():
    """ENG-1537 must not regress through ENG-1693's gate.

    A velocity limit is not a billing verdict — no CTA, no money — so the
    origin gate does not apply to it. The first cut of the gate suppressed the
    header read wholesale, which silently cost a relay or corporate proxy in
    front of MindsHub its `Retry-After` wait. Nothing caught that: re-gating
    `_velocity` left the entire suite green.
    """
    exc = _byok_error("relay.corp.internal", status=429,
                      reason="rate_limited", headers_extra={"Retry-After": "42"})
    with pytest.raises(TransientProviderError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.code == "rate_limited"
    assert err.value.session_backoff is True, "the relayed velocity wait was lost"
    assert err.value.retry_after == 42.0

    # …while the same foreign origin still cannot mint a BILLING verdict.
    wallet = _byok_error("relay.corp.internal", status=402, reason="wallet_empty")
    with pytest.raises(Exception) as err2:
        _raise_for_status_error(wallet, "sonnet")
    assert not isinstance(err2.value, TokenLimitExceeded)


# ── Which limit fired: one type per gate billing code ─────────────────────
# The gate names three billing stops. One plain TokenLimitExceeded turned all
# three into the same card and the same sentence, which is wrong for two of
# them. Each code now raises its own subclass: an in-process host reads the
# attributes, and a hosted turn's host reads the class name off the
# `turn_failed` string and the reset instant off its `reset_at` key (see
# tests/test_cloud_turn_entrypoint.py).

_RESET_AT = "2026-09-25T00:00:00Z"
_RESET_AT_NORMALIZED = "2026-09-25T00:00:00+00:00"
_BILLING_CTA = (
    "Add credits at https://console.mindshub.ai/settings/organization/billing to continue."
)
_BUDGET_CTA = (
    "An organization owner or admin can raise it at "
    "https://console.mindshub.ai/settings/organization/billing?tab=budgets&from=budget_denial."
)
_SCOPED_BUDGET_CTA = (
    "An administrator can raise it at "
    "https://console.mindshub.ai/settings/organization/billing?tab=budgets&from=budget_denial."
)


_WINDOW_CTA = (
    "Add credits at https://console.mindshub.ai/settings/organization/billing "
    "to continue now, or wait for it to reset."
)
_TIER_CTA = (
    "Upgrade your plan or add credits at "
    "https://console.mindshub.ai/settings/organization/billing to continue."
)


def _cta(code):
    """Credits lift every billing stop but a budget, which points at the Budgets tab (no role without a scope).

    A spent plan window also lifts by waiting, and a model outside the plan's tier by upgrading.
    """
    return {
        "budget_exceeded": _SCOPED_BUDGET_CTA,
        "window_allowance_exhausted": _WINDOW_CTA,
        "model_not_in_tier": _TIER_CTA,
    }.get(code, _BILLING_CTA)


_BILLING_STOPS = [
    pytest.param("wallet_empty", 402, WalletEmptyError,
                 "your MindsHub credits are used up.", id="wallet_empty"),
    pytest.param("included_allowance_exhausted", 429, AllowanceExhaustedError,
                 "you have no free MindsHub Air allowance left.", id="allowance"),
    pytest.param("free_air_daily_spend_fuse_exceeded", 429, FreeServingPausedError,
                 "free MindsHub Air is paused for everyone until the daily budget resets.",
                 id="fuse"),
    pytest.param("budget_exceeded", 402, BudgetExceededError,
                 "a MindsHub spending budget is used up.", id="budget"),
    pytest.param("window_allowance_exhausted", 429, WindowAllowanceExhaustedError,
                 "your MindsHub plan's allowance is used up.", id="window"),
    pytest.param("model_not_in_tier", 403, ModelNotInTierError,
                 "your MindsHub plan does not cover this model.", id="tier"),
]


def _assert_billing_stop(exc, *, code, status, cls, what):
    assert type(exc) is cls
    assert isinstance(exc, TokenLimitExceeded)  # every existing catch still holds
    assert exc.reason == code
    assert exc.status_code == status
    assert str(exc) == f"Server returned {status}: {what} {_cta(code)}"


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
@pytest.mark.parametrize("carrier", ["body", "header"])
def test_each_gate_billing_code_raises_its_own_type(code, status, cls, what, carrier):
    """OpenAI dialect, built by the real SDK. The header carrier is what is left
    when a proxy strips the body code."""
    error = {"message": "denied", "type": "rate_limit_error"}
    if carrier == "body":
        error["code"] = code
    headers = {"X-MindsHub-Reason": code} if carrier == "header" else None
    exc = _sdk_error(status, json_body={"error": error}, headers=headers)
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_for_status_error(exc, "sonnet")
    _assert_billing_stop(err.value, code=code, status=status, cls=cls, what=what)
    assert err.value.reset_at is None  # no header, no hint


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
@pytest.mark.parametrize("carrier", ["body", "header"])
def test_the_anthropic_twin_raises_the_same_type(code, status, cls, what, carrier):
    error = {"type": "rate_limit_error", "message": "denied"}
    if carrier == "body":
        error["code"] = code
    headers = {"X-MindsHub-Reason": code} if carrier == "header" else None
    exc = _anthropic_sdk_error(status, json_body={"type": "error", "error": error},
                               headers=headers)
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    _assert_billing_stop(err.value, code=code, status=status, cls=cls, what=what)


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
def test_the_reset_hint_is_read_off_the_header(code, status, cls, what):
    """The gateway sends `reset_at` twice: a top-level body field and the
    `X-MindsHub-Reset-At` header. The OpenAI SDK keeps only the `error`
    envelope of the body, so the header is the copy that survives."""
    exc = _sdk_error(
        status,
        json_body={"error": {"message": "denied", "code": code}, "reset_at": _RESET_AT},
        headers={"X-MindsHub-Reset-At": _RESET_AT},
    )
    assert "reset_at" not in exc.body  # the premise: the SDK dropped the body copy
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_for_status_error(exc, "sonnet")
    assert type(err.value) is cls
    assert err.value.reset_at == _RESET_AT_NORMALIZED


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
def test_the_anthropic_twin_reads_the_reset_hint_too(code, status, cls, what):
    exc = _anthropic_sdk_error(
        status, json_body={"type": "error", "error": {"code": code}},
        headers={"X-MindsHub-Reset-At": _RESET_AT},
    )
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert type(err.value) is cls
    assert err.value.reset_at == _RESET_AT_NORMALIZED


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
def test_the_gateway_anthropic_lane_shape_maps_off_the_headers(code, status, cls, what):
    """The gateway's Anthropic lane sends no `error.code`, keeps the top-level
    `reset_at`, and passes the X-MindsHub-* headers through. The headers alone
    carry the reason and the reset hint to the typed stop."""
    exc = _anthropic_sdk_error(
        status,
        json_body={"type": "error",
                   "error": {"type": "rate_limit_error", "message": "denied"},
                   "reset_at": _RESET_AT},
        headers={"X-MindsHub-Reason": code, "X-MindsHub-Reset-At": _RESET_AT},
    )
    with pytest.raises(TokenLimitExceeded) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    _assert_billing_stop(err.value, code=code, status=status, cls=cls, what=what)
    assert err.value.reset_at == _RESET_AT_NORMALIZED


@pytest.mark.parametrize("raw", [
    "tomorrow",
    "2026-09-25T00:00:00",            # naive
    "Thu, 25 Sep 2026 00:00:00 GMT",  # HTTP-date
])
def test_a_reset_hint_that_is_not_an_instant_is_dropped(raw):
    exc = _sdk_error(429, json_body={"error": {"code": "included_allowance_exhausted"}},
                     headers={"X-MindsHub-Reset-At": raw})
    with pytest.raises(AllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.reset_at is None


@pytest.mark.parametrize("raw,expected", [
    ("2026-09-25T00:00:00Z", "2026-09-25T00:00:00+00:00"),
    ("2026-09-25T00:00:00+00:00", "2026-09-25T00:00:00+00:00"),
    ("2026-09-24T19:00:00-05:00", "2026-09-24T19:00:00-05:00"),
    ("2026-09-25T00:00:00.250Z", "2026-09-25T00:00:00.250000+00:00"),
    (" 2026-09-25T00:00:00Z ", "2026-09-25T00:00:00+00:00"),
    ("20260925T000000Z", "2026-09-25T00:00:00+00:00"),  # compact form, normalized
    ("2026-09-25T00:00:00", None),       # naive: a different moment per timezone
    ("2026-09-25", None),                 # a date, not an instant
    ("Thu, 25 Sep 2026 00:00:00 GMT", None),
    ("tomorrow", None),
    ("", None),
    (None, None),
    (1790294400, None),
    (["2026-09-25T00:00:00Z"], None),
])
def test_parse_reset_at_keeps_only_an_instant(raw, expected):
    assert parse_reset_at(raw) == expected


def test_the_constructor_validates_reset_at_itself():
    """Whoever builds the error, the attribute is either an instant or None."""
    assert WalletEmptyError("m", reason="wallet_empty", reset_at="soon").reset_at is None
    assert FreeServingPausedError(
        "m", reason="free_air_daily_spend_fuse_exceeded", reset_at=_RESET_AT,
    ).reset_at == _RESET_AT_NORMALIZED


def test_the_allowance_copy_never_states_the_window():
    """The allowance window is auth's configuration; copy that named it would
    go stale the day it changed."""
    exc = _sdk_error(429, json_body={"error": {"code": "included_allowance_exhausted"}})
    with pytest.raises(AllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    text = str(err.value).lower()
    for word in ("month", "week", "day", "hour"):
        assert word not in text, f"allowance copy names a window: {text}"


# The subscription plans' two stops carry a top-level body field each
# (`window`, `required_tier`) that has no header copy. The OpenAI SDK keeps
# only the `error` envelope as `exc.body`, so the mapper reads the response.

@pytest.mark.parametrize("window,words", [("5h", "5-hour"), ("7d", "weekly")])
def test_a_plan_window_stop_carries_its_window(window, words):
    exc = _sdk_error(
        429,
        json_body={"error": {"message": "denied", "type": "rate_limit_error",
                             "code": "window_allowance_exhausted"},
                   "reset_at": _RESET_AT, "window": window},
        headers={"X-MindsHub-Reason": "window_allowance_exhausted",
                 "X-MindsHub-Reset-At": _RESET_AT, "x-should-retry": "false"},
    )
    assert "window" not in exc.body  # the premise: the SDK dropped the top level
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert isinstance(err.value, TokenLimitExceeded)
    assert err.value.reason == "window_allowance_exhausted"
    assert err.value.status_code == 429
    assert err.value.window == window
    assert err.value.reset_at == _RESET_AT_NORMALIZED
    assert str(err.value) == (
        f"Server returned 429: your MindsHub plan's {words} allowance is used up. {_WINDOW_CTA}"
    )


def test_the_anthropic_twin_reads_the_plan_window_too():
    exc = _anthropic_sdk_error(
        429,
        json_body={"type": "error",
                   "error": {"type": "rate_limit_error", "message": "denied"},
                   "reset_at": _RESET_AT, "window": "7d"},
        headers={"X-MindsHub-Reason": "window_allowance_exhausted",
                 "X-MindsHub-Reset-At": _RESET_AT},
    )
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert err.value.window == "7d"
    assert err.value.reset_at == _RESET_AT_NORMALIZED


@pytest.mark.parametrize("raw", ["30d", "", 5, ["5h"], None])
def test_a_plan_window_the_copy_cannot_name_is_dropped(raw):
    body = {"error": {"code": "window_allowance_exhausted"}}
    if raw is not None:
        body["window"] = raw
    exc = _sdk_error(429, json_body=body)
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.window is None
    assert "your MindsHub plan's allowance is used up." in str(err.value)


@pytest.mark.parametrize("status,reason,error_type,field", [
    (429, "window_allowance_exhausted", WindowAllowanceExhaustedError, "window"),
    (403, "model_not_in_tier", ModelNotInTierError, "required_tier"),
])
def test_a_plan_stop_on_a_body_that_is_not_json_still_raises_its_typed_error(
    status, reason, error_type, field,
):
    """The reason header alone names the stop, and the response's body is not
    readable as JSON, so the field the body would have carried stays unset."""
    exc = _sdk_error(
        status, text_body="<html>upstream gateway page</html>",
        headers={"X-MindsHub-Reason": reason, "Content-Type": "text/html"},
    )
    with pytest.raises(error_type) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.reason == reason
    assert err.value.status_code == status
    assert getattr(err.value, field) is None


@pytest.mark.parametrize("tier,name", [("plus", "Plus"), ("pro", "Pro")])
def test_a_model_tier_stop_carries_its_required_tier(tier, name):
    exc = _sdk_error(
        403,
        json_body={"error": {"message": "denied", "type": "permission_error",
                             "code": "model_not_in_tier", "param": "model"},
                   "required_tier": tier},
        headers={"X-MindsHub-Reason": "model_not_in_tier"},
    )
    assert "required_tier" not in exc.body  # the premise: the SDK dropped the top level
    with pytest.raises(ModelNotInTierError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert isinstance(err.value, TokenLimitExceeded)
    assert err.value.reason == "model_not_in_tier"
    assert err.value.status_code == 403
    assert err.value.required_tier == tier
    assert err.value.reset_at is None
    assert str(err.value) == (
        f"Server returned 403: your MindsHub plan does not cover this model; "
        f"it needs {name}. {_TIER_CTA}"
    )


def test_the_anthropic_twin_reads_the_required_tier_too():
    exc = _anthropic_sdk_error(
        403,
        json_body={"type": "error",
                   "error": {"type": "permission_error", "message": "denied"},
                   "required_tier": "pro"},
        headers={"X-MindsHub-Reason": "model_not_in_tier"},
    )
    with pytest.raises(ModelNotInTierError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert err.value.required_tier == "pro"


def test_a_newer_tier_passes_through_unnamed_in_the_copy():
    exc = _sdk_error(403, json_body={"error": {"code": "model_not_in_tier"},
                                     "required_tier": "max"})
    with pytest.raises(ModelNotInTierError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.required_tier == "max"
    assert "your MindsHub plan does not cover this model." in str(err.value)


@pytest.mark.parametrize("raw", ["Pro!", "", 3, None])
def test_a_required_tier_that_is_not_an_identifier_is_dropped(raw):
    body = {"error": {"code": "model_not_in_tier"}}
    if raw is not None:
        body["required_tier"] = raw
    exc = _sdk_error(403, json_body=body)
    with pytest.raises(ModelNotInTierError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.required_tier is None


_WINDOW_BALANCE_USE_CTA = (
    "Turn on balance use at https://console.mindshub.ai/settings/organization/billing?highlight=balance-use "
    "(and add credits if empty), or wait for it to reset."
)
_TIER_BALANCE_USE_CTA = (
    "Upgrade, or turn on balance use at "
    "https://console.mindshub.ai/settings/organization/billing?highlight=balance-use (and add credits if empty)."
)


# With balance use off, the plan stops carry `balance_use` and point at the setting.

def test_a_plan_window_stop_with_balance_use_off_points_at_the_setting():
    exc = _sdk_error(
        429,
        json_body={"error": {"code": "window_allowance_exhausted"},
                   "window": "5h", "balance_use": "off"},
    )
    assert "balance_use" not in exc.body  # the premise: the SDK dropped the top level
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.balance_use == "off"
    assert str(err.value) == (
        f"Server returned 429: your MindsHub plan's 5-hour allowance is used up. "
        f"{_WINDOW_BALANCE_USE_CTA}"
    )
    # Fits the cloud turn's 300-character cap on error text.
    assert len(f"{type(err.value).__name__}: {err.value}") <= 300


def test_a_model_tier_stop_with_balance_use_off_points_at_the_setting():
    exc = _sdk_error(
        403,
        json_body={"error": {"code": "model_not_in_tier"},
                   "required_tier": "pro", "balance_use": "off"},
    )
    with pytest.raises(ModelNotInTierError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.balance_use == "off"
    assert str(err.value) == (
        f"Server returned 403: your MindsHub plan does not cover this model; "
        f"it needs Pro. {_TIER_BALANCE_USE_CTA}"
    )
    # Fits the cloud turn's 300-character cap on error text.
    assert len(f"{type(err.value).__name__}: {err.value}") <= 300


def test_balance_use_is_read_inside_the_error_envelope():
    exc = _sdk_error(429, json_body={"error": {"code": "window_allowance_exhausted",
                                               "balance_use": "off"}})
    assert exc.body.get("balance_use") == "off"  # the envelope survives the SDK
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.balance_use == "off"


def test_the_anthropic_twin_reads_balance_use_too():
    exc = _anthropic_sdk_error(
        403,
        json_body={"type": "error",
                   "error": {"type": "permission_error", "message": "denied",
                             "balance_use": "off"}},
        headers={"X-MindsHub-Reason": "model_not_in_tier"},
    )
    with pytest.raises(ModelNotInTierError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert err.value.balance_use == "off"
    assert _TIER_BALANCE_USE_CTA in str(err.value)


@pytest.mark.parametrize("raw", ["on", "OFF", "", False, ["off"], None])
def test_a_balance_use_other_than_off_is_ignored(raw):
    body = {"error": {"code": "window_allowance_exhausted"}}
    if raw is not None:
        body["balance_use"] = raw
    exc = _sdk_error(429, json_body=body)
    with pytest.raises(WindowAllowanceExhaustedError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.balance_use is None
    assert str(err.value).endswith(_WINDOW_CTA)


def test_balance_use_off_on_another_billing_stop_is_not_carried():
    exc = _sdk_error(402, json_body={"error": {"code": "wallet_empty"}, "balance_use": "off"})
    with pytest.raises(WalletEmptyError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not hasattr(err.value, "balance_use")
    assert str(err.value).endswith(_BILLING_CTA)


@pytest.mark.parametrize("code,status", [
    ("model_not_in_tier", 429),          # the tier stop rides only a 403
    ("model_not_in_tier", 402),
    ("window_allowance_exhausted", 403),  # every other stop rides a 402/429
    ("wallet_empty", 403),
])
def test_a_billing_code_on_a_status_the_gate_never_sends_it_on_is_no_stop(code, status):
    exc = _sdk_error(status, json_body={"error": {"code": code}},
                     headers={"X-MindsHub-Reason": code})
    assert mindshub_billing_stop(exc=exc, body=exc.body, status_code=status) is None


def test_a_third_party_model_not_in_tier_is_no_stop():
    """A BYOK endpoint echoing the code must not get the plan card."""

    def handler(request):
        return httpx.Response(403, json={"error": {"code": "model_not_in_tier"},
                                         "required_tier": "pro"})

    client = openai.OpenAI(
        base_url="https://example.com/v1", api_key="k", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(openai.APIStatusError) as caught:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    exc = caught.value
    assert mindshub_billing_stop(exc=exc, body=exc.body, status_code=403) is None
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)


@pytest.mark.parametrize("status,code", [
    (429, "window_allowance_exhausted"),
    (403, "model_not_in_tier"),
])
def test_the_plan_stops_are_never_transient(status, code):
    assert classify_transient(status, {"code": code}, provider="X") is None
    assert classify_transient(status, {"error": {"code": code}}, provider="X") is None


def test_the_openai_quota_branch_still_raises_plain_token_limit():
    """OpenAI's own `insufficient_quota` is not a gate billing code, so it may
    not claim to name a MindsHub limit."""
    with pytest.raises(TokenLimitExceeded) as quota:
        _raise_for_status_error(_openai_quota_429(), "sonnet")
    assert type(quota.value) is TokenLimitExceeded


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
@pytest.mark.parametrize("carrier", ["body", "header"])
def test_a_third_party_gets_no_billing_stop_and_no_reset_hint(code, status, cls, what, carrier):
    """The origin gate covers every code, the new one included, and a foreign
    reset header never reaches an attribute a card could count down to."""
    kwargs = {"reason": code} if carrier == "header" else {"json_body": {"code": code}}
    exc = _byok_error("openrouter.ai", status=status,
                      headers_extra={"X-MindsHub-Reset-At": _RESET_AT}, **kwargs)
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "sonnet")
    assert not isinstance(err.value, TokenLimitExceeded), f"{code} via {carrier} minted a card"
    assert getattr(err.value, "reset_at", None) is None
    assert "console.mindshub.ai" not in str(err.value)


@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
def test_the_anthropic_twin_gives_a_third_party_no_billing_stop(code, status, cls, what):
    exc = _anthropic_sdk_error(status, json_body={"code": code},
                               headers={"X-MindsHub-Reason": code,
                                        "X-MindsHub-Reset-At": _RESET_AT})
    exc.response.request = httpx.Request("POST", "https://openrouter.ai/v1/messages")
    with pytest.raises(Exception) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert not isinstance(err.value, TokenLimitExceeded)
    assert getattr(err.value, "reset_at", None) is None


@pytest.mark.parametrize("helper,kwargs", [
    pytest.param(mindshub_billing_stop, {"body": {}, "status_code": 402}, id="billing_stop"),
    pytest.param(mindshub_model_restriction, {"body": {}, "status_code": 403, "model": "opus"},
                 id="model_restriction"),
])
def test_the_gate_helpers_take_every_argument_by_keyword(helper, kwargs):
    """Both gate helpers refuse a positional `exc` and accept the keyword form."""
    exc = RuntimeError("denied")
    with pytest.raises(TypeError, match="positional argument"):
        helper(exc, **kwargs)
    assert helper(exc=exc, **kwargs) is None  # no carrier, no typed error


# The OpenAI provider has two stream lanes (chat.completions and, for direct
# OpenAI, the Responses API), and each catches a bare mid-stream
# `openai.APIError` in its own `except`. Both are driven here.

async def _drain_midstream(*, lane, host, code):
    from unittest.mock import AsyncMock

    from anton.core.llm.openai import OpenAIProvider

    async def _denied_stream():
        raise openai.APIError(
            "denied",
            request=httpx.Request("POST", f"https://{host}/v1/chat/completions"),
            body={"message": "denied", "type": "rate_limit_error", "code": code},
        )
        yield  # pragma: no cover  (makes this an async generator)

    flavor = (OpenAIProvider.FLAVOR_OPENAI if lane == "responses"
              else OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC)
    prov = OpenAIProvider(api_key="k", base_url=f"https://{host}/v1", flavor=flavor)
    prov._client = AsyncMock()
    create = AsyncMock(return_value=_denied_stream())
    if lane == "responses":
        prov._client.responses.create = create
    else:
        prov._client.chat.completions.create = create
    return [
        ev async for ev in prov.stream(
            model="latest:sonnet", system="s",
            messages=[{"role": "user", "content": "hi"}],
        )
    ]


@pytest.mark.parametrize("lane", ["chat", "responses"])
@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
async def test_the_midstream_lanes_raise_the_same_type(lane, code, status, cls, what):
    """A denial inside an open stream has no error status, so its copy drops
    the "Server returned" lead and `status_code` stays None."""
    with pytest.raises(TokenLimitExceeded) as err:
        await _drain_midstream(lane=lane, host="api.mindshub.ai", code=code)
    assert type(err.value) is cls
    assert err.value.reason == code
    assert err.value.status_code is None
    assert err.value.reset_at is None
    assert str(err.value) == f"{what[:1].upper()}{what[1:]} {_cta(code)}"


@pytest.mark.parametrize("lane", ["chat", "responses"])
@pytest.mark.parametrize("code,status,cls,what", _BILLING_STOPS)
async def test_the_midstream_lanes_give_a_third_party_no_billing_stop(lane, code, status, cls, what):
    with pytest.raises(Exception) as err:
        await _drain_midstream(lane=lane, host="evil.example.com", code=code)
    assert not isinstance(err.value, TokenLimitExceeded)
    assert "console.mindshub.ai" not in str(err.value)


# ---------------------------------------------------------------------------
# Review nits on #363 (ENG-1693).
# ---------------------------------------------------------------------------


def test_a_request_less_response_does_not_shadow_a_foreign_host():
    """`httpx.Response.url` RAISES when no request is attached, and
    `getattr(resp, "url", None)` does NOT rescue it — getattr's default only
    covers AttributeError. That RuntimeError reached the outer handler, which
    returned None ("origin unknown"), a state this gate deliberately TRUSTS —
    so a request-less response shadowed a foreign host sitting on `exc.request`
    and the attacker got the credits card back.

    The function's own docstring already claimed it could not be a bare getattr
    chain; this pins the behaviour to the claim.
    """
    from anton.core.llm.provider import origin_is_known_third_party, response_origin_host

    # Confirm the premise rather than assuming it: this must raise, not return None.
    bare = httpx.Response(402)
    with pytest.raises(RuntimeError):
        _ = bare.url

    exc = openai.APIError(
        "boom",
        request=httpx.Request("POST", "https://evil.example.com/v1/chat/completions"),
        body={"code": "wallet_empty"},
    )
    # A response IS present, carries no request, and its `.url` raises.
    exc.response = bare

    assert response_origin_host(exc) == "evil.example.com"
    assert origin_is_known_third_party(exc) is True


# Every environment and vanity host that can serve a real gateway billing
# denial, from the terraform host inventory (review question on #363). These all
# resolve as ours today; the test exists so that narrowing `_MINDSHUB_HOSTS`, or
# adding an apex the allowlist misses, fails here instead of silently degrading
# a genuine out-of-credits denial to generic copy (ENG-1169's user-visible bug).
@pytest.mark.parametrize("host", [
    "api.mindshub.ai",              # prod inference
    "api.staging.mindshub.ai",      # staging
    "api.dev.mindshub.ai",          # dev
    "api-pr123.dev.mindshub.ai",    # ephemeral per-PR env
    "llm.mdb.ai",                   # legacy vanity gateway
    "llm.staging.mdb.ai",
    "example.mdb.ai",               # vanity host shapes
    "example.dev.mdb.ai",
    "view.mindshub.ai",
])
def test_every_real_gateway_host_is_trusted(host):
    from anton.core.llm.provider import is_mindshub_host

    assert is_mindshub_host(host) is True, (
        f"{host} is a real MindsHub host but the allowlist rejects it — a genuine "
        f"out-of-credits denial from it would lose the credits card (ENG-1169)"
    )


def test_the_agent_instance_zone_is_deliberately_untrusted():
    """`4nton.ai` is a real production zone that serves agent provisioning and
    per-instance hosts, never inference — so it must NOT be able to select a
    billing verdict, and this pins that.

    It is an assertion about today, NOT a tripwire: if inference is ever routed
    onto `4nton.ai` this test still passes while the card silently degrades to
    generic copy. The comment on `_MINDSHUB_HOSTS` is what carries that warning,
    and `test_every_real_gateway_host_is_trusted` is where the host would go.
    """
    from anton.core.llm.provider import is_mindshub_host

    assert is_mindshub_host("sp_abc123.4nton.ai") is False
    assert is_mindshub_host("cw-9a9e789c.4nton.ai") is False
    assert is_mindshub_host("4nton.ai") is False


# ── the Anthropic mapper gets the same content classification (ENG-2689) ──
# Before ENG-2689 `anthropic.py` had NO content branch at all: the ENG-1992 fix
# landed only in the OpenAI mapper, so a BYOK-Anthropic user hit the identical
# bug with none of the handling — four retries of a permanent refusal and a
# "try again in a moment" message. `classify_content_rejection` is shared for
# the same reason `classify_404` is: so the two cannot drift again.

def test_anthropic_mapper_classifies_an_oversized_image():
    exc = _anthropic_sdk_error(400, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": (
            "messages.0.content.0.image.source.base64.data: At least one of "
            "the image dimensions exceed max allowed size for many-image "
            "requests: 2000 pixels"
        ),
    }})
    with pytest.raises(ContentTooLargeError):
        _raise_anthropic(exc, model="claude-sonnet")


def test_anthropic_mapper_classifies_a_content_shape_rejection():
    """The ENG-1992 family, which this mapper also never handled."""
    exc = _anthropic_sdk_error(400, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": (
            "Input tag 'image_url' found using 'type' does not match any of "
            "the expected tags: 'image'"
        ),
    }})
    with pytest.raises(ContentValidationError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert not isinstance(err.value, ContentTooLargeError)


def test_anthropic_mapper_leaves_an_unrelated_400_generic():
    exc = _anthropic_sdk_error(400, json_body={"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "max_tokens: must be greater than 0",
    }})
    with pytest.raises(ConnectionError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert not isinstance(err.value, ContentValidationError)


# ── an org admin's model rule: a 403 with the model_restricted deny detail ──
# The gateway keeps `permission_denied` on `error.code` and X-MindsHub-Reason
# for every 403 it refuses, so only the deny detail tells a model rule apart
# from a member whose role cannot run the product. The gateway sends the detail
# twice: the X-MindsHub-Deny-Detail header and `deny_detail` inside the
# `error` object. Before this, the 403 fell to the generic "temporarily
# unavailable, try again" copy.

_RESTRICTED_COPY = (
    "An admin in your organization restricted the model 'opus'. "
    "Choose another model in Settings."
)


class _Gateway403(NamedTuple):
    """The `error` object and headers of one gateway 403."""

    error: dict
    headers: dict


def _restricted_403(*, carrier) -> _Gateway403:
    """The gateway's 403 `error` object and headers for an admin model rule.

    ``carrier`` picks which copies of the deny detail survive: a proxy can
    strip the header, and a client or lane can drop the body field.
    """
    error = {
        "message": "An administrator in your organization has restricted the model "
                   "'opus'. Choose another model.",
        "type": "permission_error",
        "param": "model",
        "code": "permission_denied",
    }
    headers = {"X-MindsHub-Reason": "permission_denied"}
    if carrier in ("body", "both"):
        error["deny_detail"] = "model_restricted"
    if carrier in ("header", "both"):
        headers["X-MindsHub-Deny-Detail"] = "model_restricted"
    return _Gateway403(error=error, headers=headers)


def _assert_restricted(*, exc):
    assert type(exc) is ModelRestrictedError
    assert isinstance(exc, ModelUnavailableError)  # every existing catch still holds
    assert exc.code == "model_restricted"
    assert exc.model == "opus"
    assert str(exc) == _RESTRICTED_COPY  # names the model, no billing link


@pytest.mark.parametrize("carrier", ["header", "body", "both"])
def test_a_gateway_model_restriction_raises_its_own_type(carrier):
    """OpenAI dialect, built by the real SDK, which peels the `error`
    envelope: the body copy of the detail arrives at the top level."""
    denial = _restricted_403(carrier=carrier)
    exc = _sdk_error(403, json_body={"error": denial.error}, headers=denial.headers)
    with pytest.raises(ModelRestrictedError) as err:
        _raise_for_status_error(exc, "opus")
    _assert_restricted(exc=err.value)


def test_an_envelope_shaped_model_restriction_maps_via_fallback():
    """A client or proxy that keeps the wire envelope leaves the detail at
    `error.deny_detail`, which the SDK route cannot produce."""
    denial = _restricted_403(carrier="body")
    exc = _wire_shaped_error(403, {"error": denial.error})
    with pytest.raises(ModelRestrictedError) as err:
        _raise_for_status_error(exc, "opus")
    _assert_restricted(exc=err.value)


@pytest.mark.parametrize("carrier", ["header", "body", "both"])
def test_the_anthropic_twin_raises_the_same_restriction(carrier):
    """The Anthropic SDK keeps the wire envelope, so the body copy sits at
    `error.deny_detail` on this door."""
    denial = _restricted_403(carrier=carrier)
    exc = _anthropic_sdk_error(403, json_body={"type": "error", "error": denial.error},
                               headers=denial.headers)
    with pytest.raises(ModelRestrictedError) as err:
        _raise_anthropic(exc, model="opus")
    _assert_restricted(exc=err.value)


@pytest.mark.parametrize("door", ["openai", "anthropic"])
@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_zdr_refusal_raises_its_own_type(carrier, door):
    """Zero data retention's 403 names the model and ZDR, never an admin, on both mappers."""
    denial = _restricted_403(carrier=carrier)
    error = {**denial.error, "deny_detail": "zdr_restricted"} if "deny_detail" in denial.error else denial.error
    headers = {**denial.headers, "X-MindsHub-Deny-Detail": "zdr_restricted"} if carrier == "header" else denial.headers
    with pytest.raises(ZdrRestrictedError) as err:
        if door == "openai":
            _raise_for_status_error(_sdk_error(403, json_body={"error": error}, headers=headers), "opus")
        else:
            exc = _anthropic_sdk_error(403, json_body={"type": "error", "error": error}, headers=headers)
            _raise_anthropic(exc, model="opus")
    assert isinstance(err.value, ModelUnavailableError)
    assert err.value.code == "zdr_restricted"
    assert err.value.model == "opus"
    assert "Zero data retention" in str(err.value) and "admin" not in str(err.value)


@pytest.mark.parametrize("door", ["openai", "anthropic"])
@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_view_only_workspace_raises_its_own_type(carrier, door):
    """The key's owner may only view its workspace: not a model problem and not a bad key."""
    denial = _restricted_403(carrier=carrier)
    detail = "workspace_read_only"
    error = {**denial.error, "deny_detail": detail} if "deny_detail" in denial.error else denial.error
    headers = {**denial.headers, "X-MindsHub-Deny-Detail": detail} if carrier == "header" else denial.headers
    with pytest.raises(WorkspaceReadOnlyError) as err:
        if door == "openai":
            _raise_for_status_error(_sdk_error(403, json_body={"error": error}, headers=headers), "opus")
        else:
            exc = _anthropic_sdk_error(403, json_body={"type": "error", "error": error}, headers=headers)
            _raise_anthropic(exc, model="opus")
    assert not isinstance(err.value, (ModelUnavailableError, ProviderAuthError))
    assert err.value.code == "workspace_read_only"
    assert "can no longer use" in str(err.value)


@pytest.mark.parametrize("host", ["api.mindshub.ai", "mindshub.ai", "api.mdb.ai"])
def test_every_real_gateway_host_gets_the_restriction(host):
    denial = _restricted_403(carrier="header")
    exc = _byok_error(host, status=403, json_body={"error": denial.error}, headers_extra=denial.headers)
    with pytest.raises(ModelRestrictedError) as err:
        _raise_for_status_error(exc, "opus")
    _assert_restricted(exc=err.value)


# A plain `permission_denied` (the membership deny) and a detail the gateway
# does not send keep today's generic copy. The last row is a header value the
# gateway does not send, the others are body values.
_NOT_A_RESTRICTION = [
    pytest.param("body", None, id="no-detail"),
    pytest.param("body", "membership", id="unknown-body-detail"),
    pytest.param("body", ["model_restricted"], id="non-string-body-detail"),
    pytest.param("header", "model-restricted", id="unknown-header-detail"),
]


def _permission_denied_403(*, carrier, detail) -> _Gateway403:
    error = {
        "message": "These credentials are not permitted to use this resource.",
        "type": "permission_error",
        "code": "permission_denied",
    }
    headers = {"X-MindsHub-Reason": "permission_denied"}
    if detail is not None and carrier == "body":
        error["deny_detail"] = detail
    if detail is not None and carrier == "header":
        headers["X-MindsHub-Deny-Detail"] = detail
    return _Gateway403(error=error, headers=headers)


@pytest.mark.parametrize("carrier,detail", _NOT_A_RESTRICTION)
def test_a_403_permission_denied_without_the_detail_stays_generic(carrier, detail):
    denial = _permission_denied_403(carrier=carrier, detail=detail)
    exc = _sdk_error(403, json_body={"error": denial.error}, headers=denial.headers)
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "opus")
    assert type(err.value) is ConnectionError
    assert "temporarily unavailable" in str(err.value)


@pytest.mark.parametrize("carrier,detail", _NOT_A_RESTRICTION)
def test_the_anthropic_twin_leaves_a_plain_permission_denied_generic(carrier, detail):
    denial = _permission_denied_403(carrier=carrier, detail=detail)
    exc = _anthropic_sdk_error(403, json_body={"type": "error", "error": denial.error},
                               headers=denial.headers)
    with pytest.raises(ConnectionError) as err:
        _raise_anthropic(exc, model="opus")
    assert type(err.value) is ConnectionError
    assert "temporarily unavailable" in str(err.value)


@pytest.mark.parametrize("status", [402, 404, 500])
def test_the_deny_detail_on_another_status_is_not_a_restriction(status):
    """Only the gate's 403 carries the detail; any other status keeps its own
    mapping whatever the body or headers say."""
    denial = _restricted_403(carrier="both")
    exc = _sdk_error(status, json_body={"error": denial.error}, headers=denial.headers)
    with pytest.raises(Exception) as err:
        _raise_for_status_error(exc, "opus")
    assert not isinstance(err.value, ModelUnavailableError)


@pytest.mark.parametrize("host", ["openrouter.ai", "mindshub.ai.evil.com"])
@pytest.mark.parametrize("carrier", ["header", "body", "both"])
def test_a_third_party_cannot_claim_an_admin_restriction(host, carrier):
    """On a BYOK endpoint the whole response is the remote's choice, and this
    copy tells the user that their own org's admin blocked the model."""
    denial = _restricted_403(carrier=carrier)
    exc = _byok_error(host, status=403, json_body={"error": denial.error}, headers_extra=denial.headers)
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "opus")
    assert type(err.value) is ConnectionError, f"{host} via {carrier} minted a restriction"
    assert "admin" not in str(err.value).lower()


@pytest.mark.parametrize("carrier", ["header", "body", "both"])
def test_the_anthropic_twin_gives_a_third_party_no_restriction(carrier):
    denial = _restricted_403(carrier=carrier)
    exc = _anthropic_sdk_error(403, json_body={"type": "error", "error": denial.error},
                               headers=denial.headers)
    exc.response.request = httpx.Request("POST", "https://openrouter.ai/v1/messages")
    with pytest.raises(ConnectionError) as err:
        _raise_anthropic(exc, model="opus")
    assert type(err.value) is ConnectionError
    assert "admin" not in str(err.value).lower()


def _read_only_denial(*, carrier):
    denial = _restricted_403(carrier="both")
    error = {**denial.error, "deny_detail": "workspace_read_only"}
    headers = {**denial.headers, "X-MindsHub-Deny-Detail": "workspace_read_only"}
    if carrier == "body":
        headers.pop("X-MindsHub-Deny-Detail")
    if carrier == "header":
        error.pop("deny_detail")
    return error, headers


@pytest.mark.parametrize("carrier", ["header", "body", "both"])
def test_a_third_party_cannot_claim_a_view_only_workspace(carrier):
    """A foreign host can't force the view-only copy or its no-retry path."""
    error, headers = _read_only_denial(carrier=carrier)
    exc = _byok_error("openrouter.ai", status=403, json_body={"error": error}, headers_extra=headers)
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "opus")
    assert type(err.value) is ConnectionError
    assert "can no longer use" not in str(err.value)


def test_a_402_naming_a_view_only_workspace_is_no_read_only_stop():
    """The view-only stop rides a 403 only; a 402 carrying the detail stays plain."""
    error, headers = _read_only_denial(carrier="both")
    exc = _sdk_error(402, json_body={"error": error}, headers=headers)
    with pytest.raises(ConnectionError) as err:
        _raise_for_status_error(exc, "opus")
    assert type(err.value) is ConnectionError
    assert "can no longer use" not in str(err.value)


def test_the_budget_stop_sends_the_user_to_budgets_not_to_buy_credits():
    """Credits do not lift a budget, so its copy never asks for them."""
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded"}})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert "Add credits" not in str(err.value)
    assert "tab=budgets" in str(err.value)
    assert err.value.reset_at is None


_BUDGET_SCOPE_WHAT = [
    ("org", "your organization's MindsHub spending budget is used up.", _BUDGET_CTA),
    ("workspace", "this workspace's MindsHub spending budget is used up.", _SCOPED_BUDGET_CTA),
    ("api_key", "this API key's MindsHub spending budget is used up.", _SCOPED_BUDGET_CTA),
]


@pytest.mark.parametrize("scope,what,cta", _BUDGET_SCOPE_WHAT)
@pytest.mark.parametrize("carrier", ["header", "envelope"])
def test_a_budget_stop_names_the_scope_the_gateway_sent(scope, what, cta, carrier):
    """The scope rides the X-MindsHub-Budget-Scope header and `error.budget_scope`; either is enough."""
    error = {"code": "budget_exceeded"}
    if carrier == "envelope":
        error["budget_scope"] = scope
    headers = {"X-MindsHub-Budget-Scope": scope} if carrier == "header" else None
    exc = _sdk_error(402, json_body={"error": error}, headers=headers)
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_scope == scope
    assert str(err.value) == f"Server returned 402: {what} {cta}"


def test_a_budget_stop_reads_the_scope_in_the_anthropic_dialect():
    exc = _anthropic_sdk_error(
        402, json_body={"type": "error", "error": {"code": "budget_exceeded", "budget_scope": "workspace"}},
    )
    with pytest.raises(BudgetExceededError) as err:
        _raise_anthropic(exc, model="claude-sonnet")
    assert err.value.budget_scope == "workspace"
    assert "this workspace's MindsHub spending budget" in str(err.value)


@pytest.mark.parametrize("scope,owner", [
    ("team", "your team's"), ("user", "your"), ("all_members", "your"),
])
def test_team_and_member_budgets_are_named_with_their_period(scope, owner):
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded"}},
                     headers={"X-MindsHub-Budget-Scope": scope, "X-MindsHub-Budget-Period": "month"})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_scope == scope
    assert err.value.budget_period == "month"
    assert str(err.value) == f"Server returned 402: {owner} monthly MindsHub spending budget is used up. {_SCOPED_BUDGET_CTA}"


@pytest.mark.parametrize("period,adjective", [("day", "daily"), ("month", "monthly"), ("year", "yearly")])
@pytest.mark.parametrize("carrier", ["header", "envelope"])
def test_a_budget_stop_names_the_period_the_gateway_sent(period, adjective, carrier):
    error = {"code": "budget_exceeded", "budget_scope": "org"}
    if carrier == "envelope":
        error["budget_period"] = period
    headers = {"X-MindsHub-Budget-Period": period} if carrier == "header" else None
    exc = _sdk_error(402, json_body={"error": error}, headers=headers)
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_period == period
    assert str(err.value) == (
        f"Server returned 402: your organization's {adjective} MindsHub spending budget is used up. {_BUDGET_CTA}"
    )


@pytest.mark.parametrize("period", ["week", "Day", "", 3])
def test_an_unknown_budget_period_is_dropped(period):
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded", "budget_period": period}})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_period is None
    assert "a MindsHub spending budget is used up." in str(err.value)


@pytest.mark.parametrize("carrier", ["header", "envelope"])
def test_a_per_model_budget_stop_names_its_model(carrier):
    error = {"code": "budget_exceeded", "budget_scope": "workspace", "budget_period": "day"}
    body = {"error": error}
    if carrier == "envelope":
        error["budget_model"] = "haiku-4-5"
    headers = {"X-MindsHub-Budget-Model": "haiku-4-5"} if carrier == "header" else None
    exc = _sdk_error(402, json_body=body, headers=headers)
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "haiku")
    assert err.value.budget_model == "haiku-4-5"
    assert str(err.value) == (
        "Server returned 402: this workspace's daily MindsHub spending budget for haiku-4-5 is used up. "
        f"{_SCOPED_BUDGET_CTA}"
    )


@pytest.mark.parametrize("model", ["bad model", "", 3, "x" * 129])
def test_a_malformed_budget_model_is_dropped(model):
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded", "budget_model": model}})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_model is None
    assert "a MindsHub spending budget is used up." in str(err.value)


def test_an_unnamed_scope_still_names_the_period():
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded"}},
                     headers={"X-MindsHub-Budget-Period": "day"})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert "a daily MindsHub spending budget is used up." in str(err.value)
    assert _SCOPED_BUDGET_CTA in str(err.value)


@pytest.mark.parametrize("scope", ["guild", "project"])
def test_a_newer_budget_scope_is_kept_but_worded_neutrally(scope):
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded"}},
                     headers={"X-MindsHub-Budget-Scope": scope})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_scope == scope
    assert "a MindsHub spending budget is used up." in str(err.value)


@pytest.mark.parametrize("scope", ["Workspace", "x" * 33, "work space", "<b>"])
def test_a_budget_scope_that_is_not_a_short_identifier_is_dropped(scope):
    exc = _sdk_error(402, json_body={"error": {"code": "budget_exceeded", "budget_scope": scope}})
    with pytest.raises(BudgetExceededError) as err:
        _raise_for_status_error(exc, "sonnet")
    assert err.value.budget_scope is None
    assert "a MindsHub spending budget is used up." in str(err.value)
