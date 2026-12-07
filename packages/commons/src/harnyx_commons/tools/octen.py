"""Direct Octen Web Search, Web Search Premier, and Extract adapter."""

from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harnyx_commons.errors import ToolProviderError
from harnyx_commons.json_types import JsonObject
from harnyx_commons.llm.pricing import price_octen_extract, price_octen_search
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.tools.provider_billing import (
    ProviderBillingMetadata,
    ProviderBillingSource,
    SearchProviderResult,
)
from harnyx_commons.tools.search_http import JsonSearchProviderClient
from harnyx_commons.tools.search_models import (
    FetchPageRequest,
    FetchPageResponse,
    FetchPageResult,
    SearchWebResult,
    SearchWebSearchRequest,
    SearchWebSearchResponse,
)
from harnyx_miner_sdk.tools.search_provider_extra import OctenFetchExtra, OctenSearchExtra


class _OctenSearchResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    url: str = Field(min_length=1)
    title: str | None = None
    highlight: str | None = None
    full_content: str | None = None


class _OctenSearchData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    results: list[_OctenSearchResult]


class _OctenSearchUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    num_search_queries: int | None = Field(default=None, ge=0)
    full_content_extra_count: int | None = Field(default=None, ge=0)


class _OctenSearchMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")
    usage: _OctenSearchUsage | None = None
    result_type: str | None = None


class _OctenSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    code: int = 0
    msg: str | None = None
    request_id: str | None = None
    data: _OctenSearchData | None = None
    meta: _OctenSearchMeta | None = None


class _OctenExtractResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    url: str = Field(min_length=1)
    status: Literal["success", "failed"]
    resolved_mode: Literal["standard", "advanced"] | None = None
    title: str | None = None
    full_content: str | None = None
    highlights: list[str] | None = None
    error_message: str | None = None


class _OctenExtractData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    results: list[_OctenExtractResult]


class _OctenExtractSuccessfulByMode(BaseModel):
    model_config = ConfigDict(extra="ignore")
    standard_urls: int = Field(default=0, ge=0)
    advanced_urls: int = Field(default=0, ge=0)


class _OctenExtractUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    total_urls: int | None = Field(default=None, ge=0)
    successful_urls: int | None = Field(default=None, ge=0)
    successful_by_mode: _OctenExtractSuccessfulByMode | None = None


class _OctenExtractMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")
    usage: _OctenExtractUsage | None = None


class _OctenExtractResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    code: int = 0
    msg: str | None = None
    request_id: str | None = None
    data: _OctenExtractData | None = None
    meta: _OctenExtractMeta | None = None


class OctenClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        retry_policy: RetryPolicy | None = None,
        max_concurrent: int | None = None,
        max_response_bytes: int | None = None,
        include_payloads_in_logs: bool = True,
    ) -> None:
        self._http = JsonSearchProviderClient(
            provider="octen",
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            auth_header="authorization",
            auth_value_prefix="Bearer ",
            client=client,
            retry_policy=retry_policy,
            max_concurrent=max_concurrent,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )

    async def search_web(
        self, request: SearchWebSearchRequest
    ) -> SearchProviderResult[SearchWebSearchResponse]:
        extra = request.provider_extra
        if not isinstance(extra, OctenSearchExtra):
            raise ValueError(
                "Octen search requires provider_extra with an explicit mode ('fast', 'dynamic', or 'premier')"
            )
        service = "search_premier" if extra.mode == "premier" else f"search_{extra.mode}"
        if request.num == 0:
            return SearchProviderResult(
                response=SearchWebSearchResponse(data=[]),
                billing=_search_billing(
                    service=service,
                    mode=extra.mode,
                    cost_usd=0.0,
                    num_search_queries=0,
                    full_content_extra_count=0,
                    source="request_body",
                ),
            )
        path = "/search-premier" if extra.mode == "premier" else "/search"
        payload: dict[str, object] = {
            "query": _combined_query(request.search_queries),
            **extra.to_provider_payload(),
            "include_images": False,
        }
        if request.num is not None:
            payload["count"] = request.num
        raw = await self._http.post_json(path, payload, requested_timeout=request.timeout)
        try:
            parsed = _OctenSearchResponse.model_validate(raw)
        except ValidationError as exc:
            raise ToolProviderError("tool provider response invalid", provider="octen") from exc
        if parsed.code != 0:
            raise ToolProviderError("tool provider failed", provider="octen")
        if parsed.data is None:
            raise ToolProviderError("tool provider response invalid", provider="octen")
        usage = parsed.meta.usage if parsed.meta is not None else None
        num_search_queries = (
            usage.num_search_queries if usage is not None and usage.num_search_queries is not None else 1
        )
        full_content_extra_count = (
            usage.full_content_extra_count if usage is not None and usage.full_content_extra_count is not None else 0
        )
        cost_usd = price_octen_search(
            mode=extra.mode,
            num_search_queries=num_search_queries,
            full_content_extra_count=full_content_extra_count,
        )
        source: ProviderBillingSource = (
            "response_body" if parsed.request_id is not None or usage is not None else "request_body"
        )
        return SearchProviderResult(
            response=SearchWebSearchResponse(
                data=[
                    SearchWebResult(
                        link=item.url,
                        title=item.title,
                        snippet=item.full_content or item.highlight,
                    )
                    for item in parsed.data.results
                ]
            ),
            billing=_search_billing(
                service=service,
                mode=extra.mode,
                cost_usd=cost_usd,
                num_search_queries=num_search_queries,
                full_content_extra_count=full_content_extra_count,
                request_id=parsed.request_id,
                source=source,
            ),
        )

    async def fetch_page(
        self, request: FetchPageRequest
    ) -> SearchProviderResult[FetchPageResponse]:
        extra = request.provider_extra or OctenFetchExtra()
        if not isinstance(extra, OctenFetchExtra):
            raise ValueError("Octen fetch requires OctenFetchExtra")
        payload: dict[str, object] = {
            "urls": [request.url],
            **extra.to_provider_payload(),
            "include_images": False,
            "include_videos": False,
            "include_audio": False,
        }
        raw = await self._http.post_json("/extract", payload, requested_timeout=request.timeout)
        try:
            parsed = _OctenExtractResponse.model_validate(raw)
        except ValidationError as exc:
            raise ToolProviderError("tool provider response invalid", provider="octen") from exc
        if parsed.code != 0:
            raise ToolProviderError("tool provider failed", provider="octen")
        if parsed.data is None or len(parsed.data.results) != 1:
            raise ToolProviderError("tool provider response invalid", provider="octen")
        item = parsed.data.results[0]
        billing = _extract_billing(parsed=parsed, item=item)
        if item.status == "failed":
            raise ToolProviderError("tool provider failed", provider="octen", billing=billing)
        content = _extract_content(item)
        if not content:
            raise ToolProviderError("tool provider response invalid", provider="octen", billing=billing)
        return SearchProviderResult(
            response=FetchPageResponse(
                data=[FetchPageResult(url=item.url, title=item.title, content=content)]
            ),
            billing=billing,
        )

    async def aclose(self) -> None:
        await self._http.aclose()


def _combined_query(queries: tuple[str, ...]) -> str:
    if len(queries) == 1:
        return queries[0]
    return " OR ".join(f"({query})" for query in queries)


def _extract_content(item: _OctenExtractResult) -> str:
    if item.full_content is not None and item.full_content.strip():
        return item.full_content.strip()
    if item.highlights:
        return "\n\n".join(part.strip() for part in item.highlights if part.strip())
    return ""


def _search_billing(
    *,
    service: str,
    mode: str,
    cost_usd: float,
    num_search_queries: int,
    full_content_extra_count: int,
    source: ProviderBillingSource,
    request_id: str | None = None,
) -> ProviderBillingMetadata:
    provider_usage: JsonObject = {
        "mode": mode,
        "num_search_queries": num_search_queries,
        "full_content_extra_count": full_content_extra_count,
    }
    return ProviderBillingMetadata(
        actual_cost_provider="octen",
        actual_cost_usd=cost_usd,
        source=source,
        provider_request_id=request_id,
        usage_count=num_search_queries,
        service=service,
        currency="USD",
        provider_usage=provider_usage,
    )


def _extract_billing(
    *,
    parsed: _OctenExtractResponse,
    item: _OctenExtractResult,
) -> ProviderBillingMetadata:
    usage = parsed.meta.usage if parsed.meta is not None else None
    if item.status == "failed":
        standard_urls = 0
        advanced_urls = 0
        successful_urls = 0
    elif usage is not None and usage.successful_by_mode is not None:
        standard_urls = usage.successful_by_mode.standard_urls
        advanced_urls = usage.successful_by_mode.advanced_urls
        successful_urls = (
            usage.successful_urls if usage.successful_urls is not None else standard_urls + advanced_urls
        )
    else:
        standard_urls = 0 if item.resolved_mode == "advanced" else 1
        advanced_urls = 1 if item.resolved_mode == "advanced" else 0
        successful_urls = 1
    cost_usd = price_octen_extract(standard_urls=standard_urls, advanced_urls=advanced_urls)
    provider_usage: JsonObject = {
        "standard_urls": standard_urls,
        "advanced_urls": advanced_urls,
        "successful_urls": successful_urls,
    }
    if item.resolved_mode is not None:
        provider_usage["resolved_mode"] = item.resolved_mode
    return ProviderBillingMetadata(
        actual_cost_provider="octen",
        actual_cost_usd=cost_usd,
        source="response_body" if parsed.request_id is not None or usage is not None else "response_results",
        provider_request_id=parsed.request_id,
        usage_count=successful_urls,
        service="extract",
        currency="USD",
        provider_usage=provider_usage,
    )


__all__ = ["OctenClient"]
