"""Verify the Octen Web Search, Web Search Premier, and Extract APIs against their live schemas."""

from __future__ import annotations

import os

import httpx
import pytest

from harnyx_commons.clients import OCTEN
from harnyx_commons.errors import ToolProviderError, ToolProviderFailureCode
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.tools.octen import OctenClient
from harnyx_commons.tools.search_models import FetchPageRequest, OctenSearchExtra, SearchWebSearchRequest

pytestmark = [pytest.mark.integration, pytest.mark.expensive, pytest.mark.anyio("asyncio")]


async def test_octen_live_search_premier_and_extract_contract() -> None:
    key = os.environ.get("OCTEN_API_KEY", "").strip()
    assert key, "OCTEN_API_KEY must be set"
    client = OctenClient(
        base_url=OCTEN.base_url,
        api_key=key,
        timeout=OCTEN.timeout_seconds,
        include_payloads_in_logs=False,
    )
    try:
        fast = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("Example Domain IANA",),
                num=3,
                provider_extra=OctenSearchExtra(mode="fast"),
            )
        )
        dynamic = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("Example Domain IANA",),
                num=3,
                provider_extra=OctenSearchExtra(mode="dynamic"),
            )
        )
        premier = await client.search_web(
            SearchWebSearchRequest(
                provider="octen",
                search_queries=("Example Domain IANA",),
                num=3,
                provider_extra=OctenSearchExtra(mode="premier"),
            )
        )
        fetch = await client.fetch_page(FetchPageRequest(provider="octen", url="https://example.com"))
    finally:
        await client.aclose()

    for result in (fast, dynamic, premier):
        assert result.response.data
        assert result.billing.actual_cost_provider == "octen"
        assert result.billing.provider_request_id
        assert result.billing.actual_cost_usd is not None and result.billing.actual_cost_usd > 0.0
    assert fetch.response.data[0].content.strip()
    assert fetch.billing.actual_cost_provider == "octen"
    assert fetch.billing.provider_request_id
    assert fetch.billing.actual_cost_usd is not None and fetch.billing.actual_cost_usd > 0.0


async def test_octen_live_unauthorized_rejection_contract() -> None:
    """Exercise a real unauthorized rejection without depending on account balance."""
    async with httpx.AsyncClient(base_url=OCTEN.base_url) as http:
        client = OctenClient(
            base_url=OCTEN.base_url,
            api_key="invalid-live-contract-key",
            client=http,
            retry_policy=RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0),
            include_payloads_in_logs=False,
        )
        with pytest.raises(ToolProviderError) as error:
            await client.search_web(
                SearchWebSearchRequest(
                    provider="octen",
                    search_queries=("Example Domain",),
                    provider_extra=OctenSearchExtra(mode="fast"),
                )
            )
    assert error.value.provider == "octen"
    assert error.value.http_status == 401
    assert error.value.failure_code is ToolProviderFailureCode.AUTHENTICATION_FAILED
