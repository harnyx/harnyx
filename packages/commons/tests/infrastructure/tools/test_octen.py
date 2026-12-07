from __future__ import annotations

import json
import logging

import httpx
import pytest

from harnyx_commons.errors import ToolProviderError, ToolProviderFailureCode
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.tools.octen import OctenClient
from harnyx_commons.tools.search_models import (
    FetchPageRequest,
    OctenFetchExtra,
    OctenSearchExtra,
    SearchWebSearchRequest,
)

pytestmark = pytest.mark.anyio("asyncio")


def _client(
    handler: object,
    *,
    retry_policy: RetryPolicy | None = None,
    include_payloads_in_logs: bool = False,
) -> OctenClient:
    return OctenClient(
        base_url="https://api.octen.ai",
        api_key="octen-secret-key",
        client=httpx.AsyncClient(
            base_url="https://api.octen.ai",
            transport=httpx.MockTransport(handler),  # type: ignore[arg-type]
        ),
        retry_policy=retry_policy or RetryPolicy(attempts=1, initial_ms=1, max_ms=1, jitter=0.0),
        include_payloads_in_logs=include_payloads_in_logs,
    )


@pytest.mark.parametrize(
    ("mode", "expected_path", "expected_result_type", "expected_cost"),
    [
        ("fast", "/search", "standard", 0.001),
        ("dynamic", "/search", "dynamic", 0.001),
        ("premier", "/search-premier", None, 0.00375),
    ],
)
async def test_octen_search_routes_explicit_modes_and_maps_results_and_cost(
    mode: str,
    expected_path: str,
    expected_result_type: str | None,
    expected_cost: float,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request.url.path, dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "code": 0,
                "msg": "success",
                "request_id": "req-octen-1",
                "data": {
                    "query": body["query"],
                    "results": [
                        {
                            "title": "WHO Influenza",
                            "url": "https://who.int/flu",
                            "highlight": "Highlight snippet for testing",
                        },
                        {
                            "title": "Full Content Doc",
                            "url": "https://example.org/doc",
                            "highlight": "Short highlight",
                            "full_content": "Full page body text",
                        },
                    ],
                },
                "meta": {
                    "usage": {
                        "num_search_queries": 1,
                        "full_content_extra_count": 2,
                    },
                    "result_type": expected_result_type or "standard",
                },
            },
        )

    caplog.set_level(logging.INFO, logger="harnyx_commons.tools.octen.calls")
    client = _client(handler, include_payloads_in_logs=False)
    try:
        result = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("influenza vaccination",),
                num=5,
                provider_extra=OctenSearchExtra(mode=mode),  # type: ignore[arg-type]
            )
        )
    finally:
        await client.aclose()

    assert len(captured) == 1
    path, headers, body = captured[0]
    assert path == expected_path
    assert headers["authorization"] == "Bearer octen-secret-key"
    assert body["query"] == "influenza vaccination"
    assert body["count"] == 5
    assert body["include_images"] is False
    assert "mode" not in body
    if expected_result_type is None:
        assert "result_type" not in body
    else:
        assert body["result_type"] == expected_result_type

    assert len(result.response.data) == 2
    assert result.response.data[0].link == "https://who.int/flu"
    assert result.response.data[0].title == "WHO Influenza"
    assert result.response.data[0].snippet == "Highlight snippet for testing"
    assert result.response.data[1].snippet == "Full page body text"

    assert result.billing.actual_cost_provider == "octen"
    assert result.billing.provider_request_id == "req-octen-1"
    assert result.billing.actual_cost_usd == pytest.approx(expected_cost + (2 * 0.0005))
    assert result.billing.usage_count == 1

    # CloudWatch log hygiene: INFO logs must never include response body text.
    assert any(record.message == "octen.request.complete" for record in caplog.records)
    for record in caplog.records:
        assert "Highlight snippet for testing" not in str(record.__dict__)
        assert "Full page body text" not in str(record.__dict__)


async def test_octen_search_num_zero_skips_http_call() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    client = _client(handler)
    try:
        result = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("harnyx",),
                num=0,
                provider_extra=OctenSearchExtra(mode="fast"),
            )
        )
    finally:
        await client.aclose()

    assert called is False
    assert result.response.data == []
    assert result.billing.actual_cost_usd == 0.0


@pytest.mark.parametrize(
    ("resolved_mode", "standard_urls", "advanced_urls", "expected_cost", "extra", "item_payload", "expected_content"),
    [
        (
            "standard",
            1,
            0,
            0.001,
            None,
            {"title": "Octen", "full_content": "# Clean Markdown\n\nBody text"},
            "# Clean Markdown\n\nBody text",
        ),
        (
            "advanced",
            0,
            1,
            0.0025,
            OctenFetchExtra(mode="advanced", query="pricing", format="text"),
            {"title": "Pricing", "full_content": None, "highlights": ["$1 / 1k calls", "$2.5 / 1k URLs"]},
            "$1 / 1k calls\n\n$2.5 / 1k URLs",
        ),
    ],
)
async def test_octen_fetch_page_maps_extract_content_and_mode_pricing(
    resolved_mode: str,
    standard_urls: int,
    advanced_urls: int,
    expected_cost: float,
    extra: OctenFetchExtra | None,
    item_payload: dict[str, object],
    expected_content: str,
) -> None:
    captured: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request.url.path, body))
        return httpx.Response(
            200,
            json={
                "code": 0,
                "msg": "success",
                "request_id": "req-extract-1",
                "data": {
                    "results": [
                        {
                            "url": "https://octen.ai/",
                            "status": "success",
                            "resolved_mode": resolved_mode,
                            **item_payload,
                        }
                    ]
                },
                "meta": {
                    "usage": {
                        "total_urls": 1,
                        "successful_urls": 1,
                        "successful_by_mode": {
                            "standard_urls": standard_urls,
                            "advanced_urls": advanced_urls,
                        },
                    }
                },
            },
        )

    client = _client(handler)
    try:
        result = await client.fetch_page(
            FetchPageRequest(provider="octen", url="https://octen.ai/", provider_extra=extra)
        )
    finally:
        await client.aclose()

    assert captured[0][0] == "/extract"
    assert captured[0][1]["urls"] == ["https://octen.ai/"]
    assert captured[0][1]["include_images"] is False
    assert captured[0][1]["include_videos"] is False
    assert captured[0][1]["include_audio"] is False
    assert len(result.response.data) == 1
    assert result.response.data[0].url == "https://octen.ai/"
    assert result.response.data[0].content == expected_content
    assert result.billing.actual_cost_provider == "octen"
    assert result.billing.actual_cost_usd == pytest.approx(expected_cost)
    assert result.billing.provider_request_id == "req-extract-1"


async def test_octen_fetch_page_maps_per_url_partial_failure_to_provider_error_with_zero_cost() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": 0,
                "msg": "success",
                "request_id": "req-extract-fail",
                "data": {
                    "results": [
                        {
                            "url": "https://example.com/missing",
                            "status": "failed",
                            "error_message": "Target returned HTTP 404",
                        }
                    ]
                },
                "meta": {
                    "usage": {
                        "total_urls": 1,
                        "successful_urls": 0,
                        "successful_by_mode": {"standard_urls": 0, "advanced_urls": 0},
                    }
                },
            },
        )

    client = _client(handler)
    try:
        with pytest.raises(ToolProviderError) as exc_info:
            await client.fetch_page(FetchPageRequest(provider="octen", url="https://example.com/missing"))
    finally:
        await client.aclose()

    assert exc_info.value.provider == "octen"
    assert exc_info.value.billing is not None
    assert exc_info.value.billing.actual_cost_usd == 0.0
    assert exc_info.value.billing.usage_count == 0


async def test_octen_fetch_page_failed_status_forces_zero_billing_despite_contradictory_usage() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": 0,
                "msg": "success",
                "request_id": "req-extract-contradictory",
                "data": {
                    "results": [
                        {
                            "url": "https://example.com/blocked",
                            "status": "failed",
                            "error_message": "Blocked by target anti-bot protection",
                        }
                    ]
                },
                "meta": {
                    "usage": {
                        "total_urls": 1,
                        "successful_urls": 1,
                        "successful_by_mode": {"standard_urls": 0, "advanced_urls": 1},
                    }
                },
            },
        )

    client = _client(handler)
    try:
        with pytest.raises(ToolProviderError) as exc_info:
            await client.fetch_page(FetchPageRequest(provider="octen", url="https://example.com/blocked"))
    finally:
        await client.aclose()

    assert exc_info.value.provider == "octen"
    assert exc_info.value.billing is not None
    assert exc_info.value.billing.actual_cost_usd == 0.0
    assert exc_info.value.billing.usage_count == 0
    assert exc_info.value.billing.provider_usage == {
        "standard_urls": 0,
        "advanced_urls": 0,
        "successful_urls": 0,
    }


@pytest.mark.parametrize("status_code", [401, 403])
async def test_octen_maps_auth_and_insufficient_balance_without_retry(status_code: int) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            json={"code": status_code, "msg": "auth or balance error", "request_id": "req-err"},
        )

    client = _client(handler, retry_policy=RetryPolicy(attempts=3, initial_ms=1, max_ms=1, jitter=0.0))
    try:
        with pytest.raises(ToolProviderError) as exc_info:
            await client.search_web(
                SearchWebSearchRequest(
                    provider="octen",
                    search_queries=("harnyx",),
                    provider_extra=OctenSearchExtra(mode="fast"),
                )
            )
    finally:
        await client.aclose()

    assert attempts == 1
    assert exc_info.value.failure_code is ToolProviderFailureCode.AUTHENTICATION_FAILED
    assert exc_info.value.http_status == status_code


@pytest.mark.parametrize("status_code", [429, 500, 503])
async def test_octen_retries_rate_limit_and_server_errors(status_code: int) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                status_code,
                headers={"Retry-After": "0"},
                json={"code": status_code, "msg": "transient", "request_id": "req-retry"},
            )
        return httpx.Response(
            200,
            json={
                "code": 0,
                "msg": "success",
                "request_id": "req-ok",
                "data": {"query": "harnyx", "results": [{"url": "https://octen.ai", "highlight": "ok"}]},
                "meta": {"usage": {"num_search_queries": 1, "full_content_extra_count": 0}},
            },
        )

    client = _client(handler, retry_policy=RetryPolicy(attempts=2, initial_ms=1, max_ms=1, jitter=0.0))
    try:
        result = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("harnyx",),
                provider_extra=OctenSearchExtra(mode="fast"),
            )
        )
    finally:
        await client.aclose()

    assert attempts == 2
    assert len(result.response.data) == 1
