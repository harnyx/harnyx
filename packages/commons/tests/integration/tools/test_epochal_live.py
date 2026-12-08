"""Verify the Epochal Live Search and Live Fetch APIs against their live schemas."""

from __future__ import annotations

import os

import httpx
import pytest

from harnyx_commons.clients import EPOCHAL
from harnyx_commons.errors import ToolProviderError, ToolProviderFailureCode
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.tools.epochal import EpochalClient
from harnyx_commons.tools.search_models import FetchPageRequest, SearchWebSearchRequest

pytestmark = [pytest.mark.integration, pytest.mark.expensive, pytest.mark.anyio("asyncio")]


async def test_epochal_live_search_and_fetch_contract() -> None:
    key = os.environ.get("EPOCHAL_API_KEY", "").strip()
    assert key, "EPOCHAL_API_KEY must be set"
    client = EpochalClient(
        base_url=EPOCHAL.base_url,
        api_key=key,
        timeout=EPOCHAL.timeout_seconds,
        include_payloads_in_logs=False,
    )
    try:
        search = await client.search_web(
            SearchWebSearchRequest(
                provider="epochal",
                search_queries=("Example Domain IANA",),
                num=3,
            )
        )
        fetch = await client.fetch_page(FetchPageRequest(provider="epochal", url="https://example.com"))
    finally:
        await client.aclose()

    assert search.response.data
    assert search.billing.actual_cost_provider == "epochal"
    assert search.billing.provider_request_id
    assert search.billing.actual_cost_usd is not None and search.billing.actual_cost_usd > 0.0
    assert fetch.response.data[0].content.strip()
    assert fetch.billing.actual_cost_provider == "epochal"
    assert fetch.billing.provider_request_id
    assert fetch.billing.actual_cost_usd is not None and fetch.billing.actual_cost_usd > 0.0


async def test_epochal_live_unauthorized_rejection_contract() -> None:
    """Exercise a real unauthorized rejection without depending on account balance."""
    async with httpx.AsyncClient(base_url=EPOCHAL.base_url) as http:
        client = EpochalClient(
            base_url=EPOCHAL.base_url,
            api_key="invalid-live-contract-key",
            client=http,
            retry_policy=RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0),
            include_payloads_in_logs=False,
        )
        with pytest.raises(ToolProviderError) as error:
            await client.search_web(
                SearchWebSearchRequest(
                    provider="epochal",
                    search_queries=("Example Domain",),
                )
            )
    assert error.value.provider == "epochal"
    assert error.value.http_status == 401
    assert error.value.failure_code is ToolProviderFailureCode.AUTHENTICATION_FAILED
