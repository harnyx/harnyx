from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from harnyx_commons.domain.session import ProviderCredentialSource
from harnyx_commons.errors import (
    ProviderCredentialUnavailableError,
    ToolInvocationTimeoutError,
    ToolProviderError,
    ToolProviderFailureCode,
)
from harnyx_commons.infrastructure.state.receipt_log import InMemoryReceiptLog
from harnyx_commons.tools import runtime_invoker as runtime_invoker_module
from harnyx_commons.tools.executor import ToolInvocationContext
from harnyx_commons.tools.provider_billing import ProviderBillingMetadata, SearchProviderResult
from harnyx_commons.tools.runtime_invoker import DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS, RuntimeToolInvoker
from harnyx_commons.tools.search_models import (
    FetchPageRequest,
    FetchPageResponse,
    FetchPageResult,
    SearchWebResult,
    SearchWebSearchRequest,
    SearchWebSearchResponse,
)

pytestmark = pytest.mark.anyio("asyncio")


class _CapturingSearchProvider:
    def __init__(self) -> None:
        self.requests: list[SearchWebSearchRequest] = []

    async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
        self.requests.append(request)
        return SearchProviderResult(
            response=SearchWebSearchResponse(
                data=[SearchWebResult(link="https://example.com", title="Example", snippet="Result")]
            ),
            billing=ProviderBillingMetadata(
                actual_cost_provider=request.provider,
                source="response_results",
            ),
        )

    async def aclose(self) -> None:
        return None


class _BlockingSearchProvider(_CapturingSearchProvider):
    async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
        self.requests.append(request)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _CancellableSearchProvider(_CapturingSearchProvider):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
        self.requests.append(request)
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("unreachable")


def _context(source: ProviderCredentialSource) -> ToolInvocationContext:
    return ToolInvocationContext(
        receipt_id=f"receipt-{source.value}",
        session_id=uuid4(),
        active_attempt=0,
        uid=1,
        provider_credential_source=source,
    )


@pytest.mark.parametrize(
    "provider",
    [
        "desearch",
        "tavily",
    ],
)
async def test_platform_credential_session_resolves_requested_search_without_miner_fallback(provider: str) -> None:
    platform_provider = _CapturingSearchProvider()
    miner_resolver_calls: list[str] = []
    platform_resolver_calls: list[str] = []

    def miner_resolver(requested: str, _context: ToolInvocationContext | None) -> _CapturingSearchProvider:
        miner_resolver_calls.append(requested)
        return _CapturingSearchProvider()

    def platform_resolver(requested: str, _context: ToolInvocationContext | None) -> _CapturingSearchProvider:
        platform_resolver_calls.append(requested)
        return platform_provider

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_provider_resolver=miner_resolver,
        platform_web_search_provider_resolver=platform_resolver,
    )

    await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": provider, "search_queries": ["harnyx"]},
        context=_context(ProviderCredentialSource.PLATFORM),
    )

    assert platform_resolver_calls == [provider]
    assert miner_resolver_calls == []
    assert len(platform_provider.requests) == 1
    assert platform_provider.requests[0].timeout == DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS


async def test_context_free_search_uses_matching_direct_provider_without_resolver() -> None:
    direct_provider = _CapturingSearchProvider()
    resolver_calls: list[str] = []

    def resolver(requested: str, _context: ToolInvocationContext | None) -> _CapturingSearchProvider:
        resolver_calls.append(requested)
        return _CapturingSearchProvider()

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=direct_provider,
        web_search_provider_name="desearch",
        web_search_provider_resolver=resolver,
    )

    await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": "desearch", "search_queries": ["harnyx"]},
    )

    assert len(direct_provider.requests) == 1
    assert resolver_calls == []


async def test_firecrawl_static_settlement_retains_provider_billing_evidence() -> None:
    class _FirecrawlProvider(_CapturingSearchProvider):
        async def search_web(
            self,
            request: SearchWebSearchRequest,
        ) -> SearchProviderResult[SearchWebSearchResponse]:
            self.requests.append(request)
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[SearchWebResult(link="https://example.com", title="Example")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="firecrawl",
                    source="response_body",
                    provider_request_id="firecrawl-request-1",
                    usage_count=2,
                    service="search",
                ),
            )

    provider = _FirecrawlProvider()
    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=provider,
        web_search_provider_name="firecrawl",
    )

    result = await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": "firecrawl", "search_queries": ["harnyx"]},
    )

    assert result.actual_cost_provider == "firecrawl"
    assert result.actual_cost_evidence["settlement_source"] == "static_pricing"
    assert result.actual_cost_evidence["referenceable_results"] == 1
    assert result.actual_cost_evidence["provider_billing"] == {
        "actual_cost_provider": "firecrawl",
        "source": "response_body",
        "provider_request_id": "firecrawl-request-1",
        "usage_count": 2,
        "service": "search",
    }


async def test_exa_provider_returned_cost_is_settled_directly() -> None:
    class _ExaProvider(_CapturingSearchProvider):
        async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[SearchWebResult(link="https://example.com", title="Example")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="exa",
                    actual_cost_usd=0.007,
                    source="response_body",
                    provider_request_id="exa-1",
                    service="search",
                    currency="USD",
                ),
            )

    invoker = RuntimeToolInvoker(InMemoryReceiptLog(), web_search_client=_ExaProvider(), web_search_provider_name="exa")
    result = await invoker.invoke("search_web", args=(), kwargs={"provider": "exa", "search_queries": ["harnyx"]})

    assert result.actual_cost_usd == pytest.approx(0.007)
    assert result.actual_cost_provider == "exa"
    assert result.actual_cost_evidence["settlement_source"] == "provider_returned"


async def test_tavily_usage_evidence_is_retained_with_static_settlement() -> None:
    class _TavilyProvider(_CapturingSearchProvider):
        async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[SearchWebResult(link="https://example.com", title="Example")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="tavily",
                    source="response_body",
                    provider_request_id="tavily-1",
                    usage_count=1,
                    service="search",
                ),
            )

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(), web_search_client=_TavilyProvider(), web_search_provider_name="tavily"
    )
    result = await invoker.invoke("search_web", args=(), kwargs={"provider": "tavily", "search_queries": ["harnyx"]})

    assert result.actual_cost_provider == "tavily"
    assert result.actual_cost_evidence["settlement_source"] == "static_pricing"
    assert result.actual_cost_evidence["provider_billing"]["usage_count"] == 1


async def test_miner_credential_search_uses_miner_resolver_without_direct_fallback() -> None:
    direct_provider = _CapturingSearchProvider()
    miner_provider = _CapturingSearchProvider()
    resolver_calls: list[str] = []

    def resolver(requested: str, _context: ToolInvocationContext | None) -> _CapturingSearchProvider:
        resolver_calls.append(requested)
        return miner_provider

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=direct_provider,
        web_search_provider_name="desearch",
        web_search_provider_resolver=resolver,
    )

    await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
        context=_context(ProviderCredentialSource.MINER),
    )

    assert resolver_calls == ["parallel"]
    assert len(miner_provider.requests) == 1
    assert direct_provider.requests == []


async def test_platform_search_credential_source_error_is_mapped_at_invoker_boundary() -> None:
    def resolver(requested: str, _context: ToolInvocationContext | None) -> _CapturingSearchProvider:
        raise ProviderCredentialUnavailableError(requested)

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        platform_web_search_provider_resolver=resolver,
    )

    with pytest.raises(ToolProviderError) as exc_info:
        await invoker.invoke(
            "search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            context=_context(ProviderCredentialSource.PLATFORM),
        )

    assert exc_info.value.failure_code is ToolProviderFailureCode.CREDENTIAL_UNAVAILABLE
    assert exc_info.value.provider == "parallel"


@pytest.mark.parametrize(
    "credential_source",
    [ProviderCredentialSource.MINER, ProviderCredentialSource.PLATFORM],
)
async def test_omitted_search_timeout_uses_same_outer_deadline_for_every_credential_source(
    monkeypatch: pytest.MonkeyPatch,
    credential_source: ProviderCredentialSource,
) -> None:
    """Future failure: a provider cannot bypass the invoker's default deadline."""
    provider = _BlockingSearchProvider()
    monkeypatch.setattr(runtime_invoker_module, "DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS", 0.01)

    def resolver(_requested: str, _context: ToolInvocationContext | None) -> _BlockingSearchProvider:
        return provider

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_provider_resolver=resolver,
        platform_web_search_provider_resolver=resolver,
    )

    with pytest.raises(ToolInvocationTimeoutError, match="search_web timed out after 0.01 seconds"):
        await asyncio.wait_for(
            invoker.invoke(
                "search_web",
                args=(),
                kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
                context=_context(credential_source),
            ),
            timeout=1.0,
        )

    assert provider.requests[0].timeout == 0.01


async def test_runtime_invoker_cancels_timed_search_web_provider_when_parent_cancelled() -> None:
    """Future failure: cancelling a sandbox request must cancel and drain paid provider work."""
    provider = _CancellableSearchProvider()
    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=provider,
        web_search_provider_name="desearch",
    )

    invocation = asyncio.create_task(
        invoker.invoke(
            "search_web",
            args=(),
            kwargs={"provider": "desearch", "search_queries": ["harnyx"], "timeout": 30.0},
        )
    )
    await provider.started.wait()

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation

    await asyncio.wait_for(provider.cancelled.wait(), timeout=1.0)


@pytest.mark.parametrize("source", [None, ProviderCredentialSource.MINER, ProviderCredentialSource.PLATFORM])
async def test_expand_fetch_routes_credentials_and_settles_both_representations(source):
    from harnyx_commons.tools.search_models import FetchPageResponse, FetchPageResult

    routes = []
    usage = {"documentPages": 12, "ocrPages": 3, "audioSeconds": 12.5, "videos": 1}

    class FetchProvider:
        async def fetch_page(self, request):
            assert request.provider == "expand"
            return SearchProviderResult(
                FetchPageResponse(
                    data=[
                        FetchPageResult(url="https://example.com", content="Markdown"),
                        FetchPageResult(url="https://example.com", content='{"json": []}'),
                    ]
                ),
                ProviderBillingMetadata(actual_cost_provider="expand", source="response_body", provider_usage=usage),
            )

        async def aclose(self):
            pass

    def miner(provider, context):
        routes.append("miner")
        return FetchProvider()

    def platform(provider, context):
        routes.append("platform")
        return FetchProvider()

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        fetch_page_client=FetchProvider(),
        fetch_page_provider_name="expand",
        fetch_page_provider_resolver=miner if source is not None else None,
        platform_fetch_page_provider_resolver=platform,
    )
    result = await invoker.invoke(
        "fetch_page",
        args=(),
        kwargs={"provider": "expand", "url": "https://example.com"},
        context=_context(source) if source is not None else None,
    )
    assert routes == (
        [] if source is None else ["platform" if source == ProviderCredentialSource.PLATFORM else "miner"]
    )
    assert result.actual_cost_usd == pytest.approx(0.001)
    assert result.actual_cost_provider == "expand"
    assert result.actual_cost_evidence["referenceable_results"] == 2
    assert result.actual_cost_evidence["provider_billing"]["provider_usage"] == usage


async def test_missing_miner_expand_key_never_uses_platform_key_and_search_is_rejected_before_resolution():
    from pydantic import ValidationError

    calls = []

    def miner(provider, context):
        calls.append("miner")
        raise ProviderCredentialUnavailableError(provider)

    def platform(provider, context):
        calls.append("platform")
        raise AssertionError("must not substitute the platform credential")

    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        fetch_page_provider_resolver=miner,
        platform_fetch_page_provider_resolver=platform,
        web_search_provider_resolver=platform,
    )
    with pytest.raises(ProviderCredentialUnavailableError):
        await invoker.invoke(
            "fetch_page",
            args=(),
            kwargs={"provider": "expand", "url": "https://example.com"},
            context=_context(ProviderCredentialSource.MINER),
        )
    assert calls == ["miner"]
    calls.clear()
    with pytest.raises(ValidationError):
        await invoker.invoke(
            "search_web",
            args=(),
            kwargs={"provider": "expand", "search_queries": ["query"]},
            context=_context(ProviderCredentialSource.MINER),
        )
    assert calls == []


async def test_expand_search_is_invalid_even_without_configured_clients():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        await RuntimeToolInvoker(InMemoryReceiptLog()).invoke(
            "search_web", args=(), kwargs={"provider": "expand", "search_queries": ["query"]},
        )


async def test_octen_search_and_fetch_settle_provider_returned_payg_cost_and_reject_missing_mode() -> None:
    from pydantic import ValidationError

    class _OctenProvider:
        async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
            assert request.provider == "octen"
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[SearchWebResult(link="https://octen.ai", snippet="snippet")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="octen",
                    actual_cost_usd=0.00375,
                    source="response_body",
                    provider_request_id="octen-req-1",
                    usage_count=1,
                    service="search_premier",
                    currency="USD",
                ),
            )

        async def fetch_page(self, request: FetchPageRequest) -> SearchProviderResult[FetchPageResponse]:
            assert request.provider == "octen"
            return SearchProviderResult(
                response=FetchPageResponse(data=[FetchPageResult(url=request.url, content="clean markdown")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="octen",
                    actual_cost_usd=0.0025,
                    source="response_body",
                    provider_request_id="octen-req-2",
                    usage_count=1,
                    service="extract",
                    currency="USD",
                ),
            )

        async def aclose(self) -> None:
            pass

    provider = _OctenProvider()
    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=provider,
        web_search_provider_name="octen",
        fetch_page_client=provider,
        fetch_page_provider_name="octen",
    )

    with pytest.raises(ValidationError, match="explicit mode"):
        await invoker.invoke("search_web", args=(), kwargs={"provider": "octen", "search_queries": ["harnyx"]})

    search_out = await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": "octen", "search_queries": ["harnyx"], "provider_extra": {"mode": "premier"}},
    )
    assert search_out.actual_cost_provider == "octen"
    assert search_out.actual_cost_usd == pytest.approx(0.00375)
    assert search_out.actual_cost_evidence["settlement_source"] == "provider_returned"

    fetch_out = await invoker.invoke(
        "fetch_page",
        args=(),
        kwargs={"provider": "octen", "url": "https://octen.ai/"},
    )
    assert fetch_out.actual_cost_provider == "octen"
    assert fetch_out.actual_cost_usd == pytest.approx(0.0025)
    assert fetch_out.actual_cost_evidence["settlement_source"] == "provider_returned"


async def test_epochal_search_and_fetch_settle_payg_cost_and_preserve_billed_fetch_error() -> None:
    from harnyx_commons.errors import ToolProviderError

    class _EpochalProvider:
        async def search_web(self, request: SearchWebSearchRequest) -> SearchProviderResult[SearchWebSearchResponse]:
            assert request.provider == "epochal"
            return SearchProviderResult(
                response=SearchWebSearchResponse(
                    data=[SearchWebResult(link="https://epochal.com", snippet="snippet")]
                ),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="epochal",
                    actual_cost_usd=0.005,
                    source="response_body",
                    provider_request_id="epochal-req-1",
                    usage_count=1,
                    service="search",
                    currency="USD",
                ),
            )

        async def fetch_page(self, request: FetchPageRequest) -> SearchProviderResult[FetchPageResponse]:
            assert request.provider == "epochal"
            if request.url.endswith("/missing"):
                raise ToolProviderError(
                    "tool provider failed",
                    provider="epochal",
                    http_status=404,
                    billing=ProviderBillingMetadata(
                        actual_cost_provider="epochal",
                        actual_cost_usd=0.001,
                        source="response_body",
                        provider_request_id="epochal-req-err",
                        usage_count=1,
                        service="fetch",
                        currency="USD",
                    ),
                )
            return SearchProviderResult(
                response=FetchPageResponse(data=[FetchPageResult(url=request.url, content="clean markdown")]),
                billing=ProviderBillingMetadata(
                    actual_cost_provider="epochal",
                    actual_cost_usd=0.001,
                    source="response_body",
                    provider_request_id="epochal-req-2",
                    usage_count=1,
                    service="fetch",
                    currency="USD",
                ),
            )

        async def aclose(self) -> None:
            pass

    provider = _EpochalProvider()
    invoker = RuntimeToolInvoker(
        InMemoryReceiptLog(),
        web_search_client=provider,
        web_search_provider_name="epochal",
        fetch_page_client=provider,
        fetch_page_provider_name="epochal",
        platform_fetch_page_provider_resolver=lambda _provider, _context: provider,
    )

    search_out = await invoker.invoke(
        "search_web",
        args=(),
        kwargs={"provider": "epochal", "search_queries": ["harnyx"]},
    )
    assert search_out.actual_cost_provider == "epochal"
    assert search_out.actual_cost_usd == pytest.approx(0.005)
    assert search_out.actual_cost_evidence["settlement_source"] == "provider_returned"

    fetch_out = await invoker.invoke(
        "fetch_page",
        args=(),
        kwargs={"provider": "epochal", "url": "https://epochal.com/"},
    )
    assert fetch_out.actual_cost_provider == "epochal"
    assert fetch_out.actual_cost_usd == pytest.approx(0.001)
    assert fetch_out.actual_cost_evidence["settlement_source"] == "provider_returned"

    with pytest.raises(ToolProviderError) as err:
        await invoker.invoke(
            "fetch_page",
            args=(),
            kwargs={"provider": "epochal", "url": "https://epochal.com/missing"},
            context=_context(ProviderCredentialSource.PLATFORM),
        )
    assert err.value.billing is not None
    assert err.value.billing.actual_cost_provider == "epochal"
    assert err.value.billing.actual_cost_usd == pytest.approx(0.001)
