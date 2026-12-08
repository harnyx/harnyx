from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from harnyx_commons.errors import ToolProviderError, ToolProviderFailureCode
from harnyx_commons.llm.pricing import (
    EPOCHAL_FETCH_URL_COST_USD,
    EPOCHAL_SEARCH_ADDITIONAL_RESULT_COST_USD,
    EPOCHAL_SEARCH_BASE_COST_USD,
    price_epochal_fetch,
    price_epochal_search,
)
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.tools.epochal import EpochalClient
from harnyx_commons.tools.search_models import (
    EpochalFetchExtra,
    EpochalLocation,
    EpochalSearchExtra,
    FetchPageRequest,
    SearchWebSearchRequest,
)

pytestmark = pytest.mark.anyio("asyncio")


def _no_retry() -> RetryPolicy:
    return RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0)


def _fast_retry(attempts: int = 3) -> RetryPolicy:
    return RetryPolicy(attempts=attempts, initial_ms=1, max_ms=2, jitter=0)


async def test_epochal_search_sends_x_api_key_and_maps_results_and_pricing() -> None:
    captured_headers: list[httpx.Headers] = []
    captured_bodies: list[dict[str, object]] = []
    captured_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_paths.append(request.url.path)
        captured_headers.append(request.headers)
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "request_id": "req-search-1",
                "results": [
                    {
                        "title": "Battery plant delay",
                        "url": "https://news.example.com/battery",
                        "snippet": "Short snippet",
                        "text": "Full extracted text",
                        "published_at": "2026-08-19T06:12:00Z",
                        "domain": "example.com",
                        "language": "en",
                        "entity": None,
                    },
                    {
                        "title": "",
                        "url": "https://example.org/other",
                        "snippet": "Only snippet",
                        "text": None,
                    },
                ],
            },
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(
            SearchWebSearchRequest(
                provider="epochal",
                search_queries=("battery gigafactory", "europe"),
                num=5,
                provider_extra=EpochalSearchExtra(
                    domains=("example.com",),
                    exclude_domains=("spam.example",),
                    languages=("en",),
                    location=EpochalLocation(country="DE", latitude=52.52, longitude=13.405),
                    published_after=datetime(2026, 1, 1, tzinfo=UTC),
                    published_before=datetime(2026, 12, 1, tzinfo=UTC),
                    categories=("news", "finance"),
                    include_text=True,
                ),
            )
        )

    assert captured_paths == ["/v1/search"]
    assert captured_headers[0]["x-api-key"] == "ek_test_key"
    assert captured_bodies[0] == {
        "query": "(battery gigafactory) OR (europe)",
        "num_results": 5,
        "domains": ["example.com"],
        "exclude_domains": ["spam.example"],
        "languages": ["en"],
        "location": {"country": "DE", "latitude": 52.52, "longitude": 13.405},
        "published_after": "2026-01-01T00:00:00Z",
        "published_before": "2026-12-01T00:00:00Z",
        "categories": ["news", "finance"],
        "include_text": True,
    }
    assert len(result.response.data) == 2
    assert result.response.data[0].link == "https://news.example.com/battery"
    assert result.response.data[0].title == "Battery plant delay"
    assert result.response.data[0].snippet == "Full extracted text"
    assert result.response.data[1].title is None
    assert result.response.data[1].snippet == "Only snippet"
    assert result.billing.actual_cost_provider == "epochal"
    assert result.billing.actual_cost_usd == pytest.approx(EPOCHAL_SEARCH_BASE_COST_USD)
    assert result.billing.provider_request_id == "req-search-1"
    assert result.billing.source == "response_body"
    assert result.billing.usage_count == 2


async def test_epochal_search_prices_additional_results_above_ten() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "request_id": "req-search-15",
                "results": [
                    {"title": f"Title {i}", "url": f"https://example.com/{i}", "snippet": f"Snippet {i}"}
                    for i in range(15)
                ],
            },
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(
            SearchWebSearchRequest(provider="epochal", search_queries=("harnyx",), num=15)
        )

    expected = EPOCHAL_SEARCH_BASE_COST_USD + (5 * EPOCHAL_SEARCH_ADDITIONAL_RESULT_COST_USD)
    assert result.billing.actual_cost_usd == pytest.approx(expected)
    assert result.billing.usage_count == 15


async def test_epochal_search_num_zero_skips_http_call_with_zero_cost() -> None:
    called = False

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(
            SearchWebSearchRequest(provider="epochal", search_queries=("harnyx",), num=0)
        )

    assert not called
    assert result.response.data == []
    assert result.billing.actual_cost_usd == 0.0
    assert result.billing.source == "request_body"


async def test_epochal_search_empty_200_response_still_bills_base_cost() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"request_id": "req-empty", "results": []})

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("obscure",)))

    assert result.response.data == []
    assert result.billing.actual_cost_usd == pytest.approx(EPOCHAL_SEARCH_BASE_COST_USD)
    assert result.billing.provider_request_id == "req-empty"


async def test_epochal_fetch_sends_cache_control_and_maps_content_and_billing() -> None:
    captured_headers: list[httpx.Headers] = []
    captured_bodies: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers)
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "request_id": "req-fetch-1",
                "status": "success",
                "url": "https://news.example.com/article",
                "final_url": "https://news.example.com/article/",
                "title": "Article Title",
                "content": "# Article Title\n\nBody text.",
                "truncated": True,
            },
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        result = await client.fetch_page(
            FetchPageRequest(
                provider="epochal",
                url="https://news.example.com/article",
                provider_extra=EpochalFetchExtra(max_characters=2000, max_age=86400),
            )
        )

    assert captured_headers[0]["x-api-key"] == "ek_test_key"
    assert captured_headers[0]["cache-control"] == "max-age=86400"
    assert captured_bodies[0] == {"url": "https://news.example.com/article", "max_characters": 2000}
    assert len(result.response.data) == 1
    assert result.response.data[0].url == "https://news.example.com/article/"
    assert result.response.data[0].title == "Article Title"
    assert result.response.data[0].content == "# Article Title\n\nBody text."
    assert result.billing.actual_cost_provider == "epochal"
    assert result.billing.actual_cost_usd == pytest.approx(EPOCHAL_FETCH_URL_COST_USD)
    assert result.billing.provider_request_id == "req-fetch-1"


async def test_epochal_fetch_status_error_raises_provider_error_with_billed_cost() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "request_id": "req-fetch-err",
                "status": "error",
                "page_error": {"http_status_code": 404, "message": "Page not found."},
                "url": "https://news.example.com/missing",
                "final_url": "https://news.example.com/missing",
                "title": "",
                "content": "",
                "truncated": False,
            },
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_no_retry(),
            include_payloads_in_logs=False,
        )
        with pytest.raises(ToolProviderError) as exc_info:
            await client.fetch_page(FetchPageRequest(provider="epochal", url="https://news.example.com/missing"))

    err = exc_info.value
    assert err.provider == "epochal"
    assert err.http_status == 404
    assert err.failure_code is ToolProviderFailureCode.PROVIDER_FAILED
    assert err.billing is not None
    assert err.billing.actual_cost_provider == "epochal"
    assert err.billing.actual_cost_usd == pytest.approx(EPOCHAL_FETCH_URL_COST_USD)
    assert err.billing.provider_request_id == "req-fetch-err"


@pytest.mark.parametrize(
    ("status", "error_type", "expected_code"),
    [
        (401, "invalid_api_key", ToolProviderFailureCode.AUTHENTICATION_FAILED),
        (403, "organization_suspended", ToolProviderFailureCode.AUTHENTICATION_FAILED),
        (403, "spend_limit_reached", ToolProviderFailureCode.AUTHENTICATION_FAILED),
        (403, "url_not_allowed", ToolProviderFailureCode.PROVIDER_FAILED),
        (400, "invalid_request", ToolProviderFailureCode.PROVIDER_FAILED),
        (402, "insufficient_credits", ToolProviderFailureCode.PROVIDER_FAILED),
        (422, "query_refused", ToolProviderFailureCode.PROVIDER_FAILED),
    ],
)
async def test_epochal_http_error_classification_and_no_retry_on_4xx(
    status: int,
    error_type: str,
    expected_code: ToolProviderFailureCode,
) -> None:
    attempts = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status,
            json={"error": {"type": error_type, "message": "failure", "request_id": "req-err"}},
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_fast_retry(attempts=3),
            include_payloads_in_logs=False,
        )
        with pytest.raises(ToolProviderError) as exc_info:
            await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("test",)))

    assert attempts == 1
    assert exc_info.value.provider == "epochal"
    assert exc_info.value.http_status == status
    assert exc_info.value.failure_code is expected_code
    assert exc_info.value.billing is None


@pytest.mark.parametrize("status", [429, 500, 503, 504])
async def test_epochal_retries_transient_statuses_and_succeeds(status: int) -> None:
    attempts = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                status,
                headers={"Retry-After": "0"},
                json={"error": {"type": "rate_limit_exceeded", "message": "retry"}},
            )
        return httpx.Response(
            200,
            json={
                "request_id": "req-ok",
                "results": [{"title": "OK", "url": "https://example.com", "snippet": "ok"}],
            },
        )

    async with httpx.AsyncClient(base_url="https://api.epochal.com", transport=httpx.MockTransport(_handler)) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_fast_retry(attempts=2),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("test",)))

    assert attempts == 2
    assert len(result.response.data) == 1


def test_epochal_pricing_helpers_reject_negative_counts() -> None:
    assert price_epochal_search(billable_results=0) == pytest.approx(0.005)
    assert price_epochal_search(billable_results=10) == pytest.approx(0.005)
    assert price_epochal_search(billable_results=12) == pytest.approx(0.007)
    assert price_epochal_fetch(url_count=1) == pytest.approx(0.001)
    with pytest.raises(ValueError, match="non-negative"):
        price_epochal_search(billable_results=-1)
    with pytest.raises(ValueError, match="non-negative"):
        price_epochal_fetch(url_count=-1)


async def test_epochal_direct_retries_connect_error_but_not_uncertain_read_timeout() -> None:
    connect_attempts = 0

    def _connect_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal connect_attempts
        connect_attempts += 1
        if connect_attempts == 1:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(
            200,
            json={"request_id": "req-ok", "results": [{"title": "OK", "url": "https://example.com", "snippet": "ok"}]},
        )

    async with httpx.AsyncClient(
        base_url="https://api.epochal.com", transport=httpx.MockTransport(_connect_handler)
    ) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_fast_retry(attempts=3),
            include_payloads_in_logs=False,
        )
        result = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("test",)))
    assert connect_attempts == 2
    assert len(result.response.data) == 1

    read_attempts = 0

    def _read_timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal read_attempts
        read_attempts += 1
        raise httpx.ReadTimeout("read timed out after request sent")

    async with httpx.AsyncClient(
        base_url="https://api.epochal.com", transport=httpx.MockTransport(_read_timeout_handler)
    ) as http:
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key="ek_test_key",
            client=http,
            retry_policy=_fast_retry(attempts=3),
            include_payloads_in_logs=False,
        )
        with pytest.raises(ToolProviderError):
            await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("test",)))
    assert read_attempts == 1


class _FakeLambdaPayload:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def close(self) -> None:
        return None


class _FakeLambdaClient:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = list(responses)
        self.invocations: list[dict[str, Any]] = []
        self.closed = False

    def invoke(
        self,
        *,
        FunctionName: str,  # noqa: N803
        InvocationType: str,  # noqa: N803
        Payload: object,  # noqa: N803
    ) -> dict[str, object]:
        raw = Payload if isinstance(Payload, bytes) else Payload.read()  # type: ignore[union-attr]
        self.invocations.append(
            {
                "FunctionName": FunctionName,
                "InvocationType": InvocationType,
                "Payload": json.loads(raw.decode("utf-8")),
            }
        )
        return self._responses.pop(0)

    def close(self) -> None:
        self.closed = True


async def test_epochal_lambda_proxy_transport_search_fetch_and_retry_semantics() -> None:
    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    fake_lambda = _FakeLambdaClient(
        [
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps(
                        {
                            "status_code": 429,
                            "body": json.dumps({"error": {"type": "rate_limit_exceeded", "message": "retry"}}),
                            "headers": {"retry-after": "0"},
                        }
                    ).encode("utf-8")
                ),
            },
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps(
                        {
                            "status_code": 200,
                            "body": json.dumps(
                                {
                                    "request_id": "req-lambda-search",
                                    "results": [
                                        {
                                            "title": "Lambda Result",
                                            "url": "https://example.com",
                                            "snippet": "via us-west-2",
                                        }
                                    ],
                                }
                            ),
                            "headers": {"content-type": "application/json"},
                        }
                    ).encode("utf-8")
                ),
            },
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps(
                        {
                            "status_code": 200,
                            "body": json.dumps(
                                {
                                    "request_id": "req-lambda-fetch",
                                    "status": "success",
                                    "url": "https://example.com",
                                    "final_url": "https://example.com/",
                                    "title": "Example",
                                    "content": "# Example\n\nProxied body",
                                    "truncated": False,
                                }
                            ),
                            "headers": {"content-type": "application/json"},
                        }
                    ).encode("utf-8")
                ),
            },
        ]
    )
    client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_fast_retry(attempts=2),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=fake_lambda,
    )
    search_res = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("harnyx",), num=3))
    fetch_res = await client.fetch_page(
        FetchPageRequest(
            provider="epochal",
            url="https://example.com",
            provider_extra=EpochalFetchExtra(max_characters=1000, max_age=60),
        )
    )
    await client.aclose()

    assert len(fake_lambda.invocations) == 3
    assert fake_lambda.invocations[0]["FunctionName"] == lambda_arn
    assert fake_lambda.invocations[0]["Payload"]["path"] == "/v1/search"
    assert fake_lambda.invocations[0]["Payload"]["api_key"] == "ek_miner_key"
    assert fake_lambda.invocations[2]["Payload"]["path"] == "/v1/fetch"
    assert fake_lambda.invocations[2]["Payload"]["headers"] == {"Cache-Control": "max-age=60"}
    assert search_res.response.data[0].snippet == "via us-west-2"
    assert search_res.billing.actual_cost_usd == pytest.approx(EPOCHAL_SEARCH_BASE_COST_USD)
    assert fetch_res.response.data[0].content == "# Example\n\nProxied body"
    assert fetch_res.billing.actual_cost_usd == pytest.approx(EPOCHAL_FETCH_URL_COST_USD)


async def test_epochal_lambda_proxy_does_not_retry_uncertain_transport_error() -> None:
    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-staging-epochal-proxy"
    fake_lambda = _FakeLambdaClient(
        [
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps({"transport_error": "TimeoutError", "uncertain": True}).encode("utf-8")
                ),
            },
        ]
    )
    client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_fast_retry(attempts=3),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=fake_lambda,
    )
    with pytest.raises(ToolProviderError):
        await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("harnyx",)))

    assert len(fake_lambda.invocations) == 1


async def test_epochal_lambda_proxy_never_leaks_api_key_in_botocore_debug_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import io
    import logging

    from botocore.awsrequest import AWSResponse
    from botocore.session import get_session

    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    miner_api_key = "ek_debug_leak_sentinel_987654321"
    real_client = get_session().create_client(
        "lambda",
        region_name="us-west-2",
        aws_access_key_id="AKIAFAKEKEY",
        aws_secret_access_key="FAKESECRETKEY",  # noqa: S106
    )
    response_body = json.dumps(
        {
            "status_code": 200,
            "body": json.dumps(
                {
                    "request_id": "req-before-send",
                    "results": [{"title": "T", "url": "https://example.com", "snippet": "S"}],
                }
            ),
            "headers": {"content-type": "application/json"},
        }
    ).encode("utf-8")
    sent_bodies: list[bytes] = []

    def _fake_before_send(*, request: object, **_kwargs: object) -> AWSResponse:
        body = getattr(request, "body", b"")
        sent_bodies.append(body if isinstance(body, bytes) else body.read())
        return AWSResponse(
            url="https://lambda.us-west-2.amazonaws.com/",
            status_code=200,
            headers={"content-type": "application/json"},
            raw=io.BytesIO(response_body),
        )

    real_client.meta.events.register("before-send.lambda.Invoke", _fake_before_send)
    with caplog.at_level(logging.DEBUG):
        client = EpochalClient(
            base_url="https://api.epochal.com",
            api_key=miner_api_key,
            retry_policy=_no_retry(),
            include_payloads_in_logs=True,
            proxy_lambda_arn=lambda_arn,
            lambda_client=real_client,
        )
        result = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("harnyx",)))
        await client.aclose()

    assert len(result.response.data) == 1
    assert len(sent_bodies) == 1
    assert json.loads(sent_bodies[0].decode("utf-8"))["api_key"] == miner_api_key

    # Non-vacuous check: real botocore SigV4 signing and endpoint send logs actually executed.
    logger_names = {record.name for record in caplog.records}
    assert "botocore.auth" in logger_names
    assert "botocore.endpoint" in logger_names
    assert any("<redacted epochal proxy payload>" in record.getMessage() for record in caplog.records)

    for record in caplog.records:
        assert miner_api_key not in record.getMessage()
        assert miner_api_key not in repr(record.args)


def test_create_lambda_client_prefers_eks_pod_identity_over_static_bedrock_env_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from harnyx_commons.tools import epochal as epochal_module

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIABEDROCKSTATIC")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "BEDROCKSTATICSECRET")

    captured: list[dict[str, object]] = []

    class _FakeSession:
        def create_client(self, service: str, **kwargs: object) -> object:
            captured.append({"service": service, **kwargs})
            return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(epochal_module, "get_session", lambda: _FakeSession())

    pod_key_val = "pod-id-test-value"
    pod_session_val = "pod-id-session-value"
    frozen = SimpleNamespace(access_key="ASIAPODID", secret_key=pod_key_val, token=pod_session_val)
    pod_creds = SimpleNamespace(get_frozen_credentials=lambda: frozen)
    monkeypatch.setattr(epochal_module.ContainerProvider, "load", lambda self: pod_creds)

    epochal_module._create_lambda_client(region_name="us-west-2", read_timeout=70)
    assert len(captured) == 1
    assert captured[0]["service"] == "lambda"
    assert captured[0]["region_name"] == "us-west-2"
    assert captured[0]["aws_access_key_id"] == "ASIAPODID"
    assert captured[0]["aws_secret_access_key"] == pod_key_val
    assert captured[0]["aws_session_token"] == pod_session_val

    captured.clear()
    monkeypatch.setattr(epochal_module.ContainerProvider, "load", lambda self: None)
    epochal_module._create_lambda_client(region_name="us-west-2", read_timeout=70)
    assert len(captured) == 1
    assert "aws_access_key_id" not in captured[0]


async def test_epochal_lambda_proxy_cancellation_does_not_corrupt_subsequent_calls() -> None:
    import asyncio
    import threading

    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    started = threading.Event()
    release = threading.Event()

    class _SlowThenFastLambda:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(
            self,
            *,
            FunctionName: str,  # noqa: N803
            InvocationType: str,  # noqa: N803
            Payload: object,  # noqa: N803
        ) -> dict[str, object]:
            self.calls += 1
            if self.calls == 1:
                started.set()
                release.wait(timeout=2.0)
            return {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps(
                        {
                            "status_code": 200,
                            "body": json.dumps(
                                {
                                    "request_id": f"req-{self.calls}",
                                    "results": [{"title": "OK", "url": "https://example.com", "snippet": "ok"}],
                                }
                            ),
                            "headers": {"content-type": "application/json"},
                        }
                    ).encode("utf-8")
                ),
            }

    fake_lambda = _SlowThenFastLambda()
    client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_no_retry(),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=fake_lambda,
    )
    first = asyncio.create_task(
        client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("slow",)))
    )
    await asyncio.to_thread(started.wait, 2.0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()

    second = await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("fast",)))
    assert len(second.response.data) == 1
    assert second.billing.provider_request_id == "req-2"


async def test_epochal_lambda_proxy_typed_envelopes_handle_oversized_and_pre_send_retry() -> None:
    from harnyx_commons.errors import ToolResponseTooLargeError

    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    oversized_lambda = _FakeLambdaClient(
        [
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps({"response_too_large": True, "limit": 5_000_000}).encode("utf-8")
                ),
            }
        ]
    )
    oversized_client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_fast_retry(attempts=3),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=oversized_lambda,
    )
    with pytest.raises(ToolResponseTooLargeError) as exc_info:
        await oversized_client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("big",)))
    assert exc_info.value.provider == "epochal"
    assert "5000000" in str(exc_info.value)
    assert len(oversized_lambda.invocations) == 1

    retry_lambda = _FakeLambdaClient(
        [
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps({"transport_error": "gaierror", "uncertain": False}).encode("utf-8")
                ),
            },
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(
                    json.dumps(
                        {
                            "status_code": 200,
                            "body": json.dumps(
                                {
                                    "request_id": "req-recovered",
                                    "results": [{"title": "OK", "url": "https://example.com", "snippet": "ok"}],
                                }
                            ),
                            "headers": {"content-type": "application/json"},
                        }
                    ).encode("utf-8")
                ),
            },
        ]
    )
    retry_client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_fast_retry(attempts=2),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=retry_lambda,
    )
    recovered = await retry_client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("ok",)))
    assert len(retry_lambda.invocations) == 2
    assert recovered.billing.provider_request_id == "req-recovered"


@pytest.mark.parametrize(
    "bad_envelope",
    [
        {"transport_error": "gaierror", "uncertain": "false"},
        {"transport_error": "gaierror", "uncertain": 0},
        {"transport_error": "gaierror", "uncertain": 1},
        {"transport_error": "gaierror"},
        {"status_code": 200, "body": "{}", "headers": {"retry-after": 5}},
        {"status_code": 503, "body": "service unavailable"},
        {"status_code": "200", "body": "{}", "headers": {}},
        {"status_code": True, "body": "{}", "headers": {}},
        {"status_code": 600, "body": "{}", "headers": {}},
        {"status_code": 200, "body": "{}", "headers": {}, "extra_field": "nope"},
        {"response_too_large": False, "limit": 100},
        {"response_too_large": 1, "limit": 100},
        {"response_too_large": True, "limit": 0},
        {"unexpected": "shape"},
    ],
)
async def test_epochal_lambda_proxy_rejects_malformed_envelopes_without_retry(
    bad_envelope: dict[str, object],
) -> None:
    lambda_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    fake_lambda = _FakeLambdaClient(
        [
            {
                "StatusCode": 200,
                "Payload": _FakeLambdaPayload(json.dumps(bad_envelope).encode("utf-8")),
            }
        ]
    )
    client = EpochalClient(
        base_url="https://api.epochal.com",
        api_key="ek_miner_key",
        retry_policy=_fast_retry(attempts=3),
        include_payloads_in_logs=False,
        proxy_lambda_arn=lambda_arn,
        lambda_client=fake_lambda,
    )
    with pytest.raises(ToolProviderError, match="response invalid"):
        await client.search_web(SearchWebSearchRequest(provider="epochal", search_queries=("bad",)))
    assert len(fake_lambda.invocations) == 1
