"""Client wiring for sandboxed tool invocation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, TypeAdapter, ValidationError

from harnyx_commons.clients import DEEPSEEK, DESEARCH, EPOCHAL, EXA, EXPAND, FIRECRAWL, OCTEN, PARALLEL, TAVILY
from harnyx_commons.config.bedrock import BedrockSettings
from harnyx_commons.config.llm import (
    AI_SEARCH_PROVIDER_NAMES,
    AiSearchProviderName,
    FetchProviderName,
    LlmSettings,
    SearchProviderName,
    parse_ai_search_provider_name,
    parse_fetch_provider_name,
    parse_search_provider_name,
)
from harnyx_commons.config.vertex import VertexSettings
from harnyx_commons.errors import ProviderCredentialUnavailableError, ToolInvocationCancelledError, ToolProviderError
from harnyx_commons.json_types import JsonObject
from harnyx_commons.llm.cost_settlement import normalized_provider_cost, settled_openrouter_reported_cost
from harnyx_commons.llm.pricing import MINER_TOOL_EMBEDDING_PRICING, price_decision, price_embedding
from harnyx_commons.llm.provider_factory import (
    CachedLlmProviderRegistry,
    build_cached_llm_provider_registry,
)
from harnyx_commons.llm.providers.ai_gateway import AiGatewayDecisionClient
from harnyx_commons.llm.providers.chutes import ChutesTextEmbeddingClient
from harnyx_commons.llm.providers.cloudflare import (
    CloudflareDecisionProvider,
    configured_cloudflare_credential,
    parse_cloudflare_credential,
)
from harnyx_commons.llm.providers.jev import JevDecisionProvider
from harnyx_commons.llm.providers.openrouter import (
    OpenRouterDecisionClient,
    OpenRouterEmbeddingClient,
    OpenRouterRerankClient,
    _MinerBillingResponse,
    _MinerCostDetails,
    _openrouter_reference_cost,
)
from harnyx_commons.llm.providers.openrouter_pricing import (
    OpenRouterPricingCatalog,
    OpenRouterPricingSnapshot,
    shared_openrouter_pricing_catalog,
)
from harnyx_commons.llm.providers.reax import ReaxDecisionProvider
from harnyx_commons.platform_tool_proxy import platform_tool_proxy_effective_provider_timeout_seconds
from harnyx_commons.tools.decision_models import (
    BooleanAnswer,
    ChoiceAnswer,
    DecisionAnswer,
    DecisionProviderName,
    DecisionQueryRequest,
    DecisionQueryResponse,
    DecisionRounding,
    DecisionUsage,
    DecisionWarning,
    ScoreAnswer,
    parse_decision_provider,
    validate_decision_answers,
)
from harnyx_commons.tools.deepseek import DeepSeekClient
from harnyx_commons.tools.desearch import DeSearchClient
from harnyx_commons.tools.embedding_models import (
    QWEN3_DEFAULT_QUERY_INSTRUCTION,
    EmbeddingProviderName,
    EmbeddingUsage,
    EmbedTextRequest,
    EmbedTextResponse,
    TextEmbeddingResult,
    parse_miner_selected_embedding_provider,
)
from harnyx_commons.tools.epochal import EpochalClient
from harnyx_commons.tools.exa import ExaClient
from harnyx_commons.tools.expand import ExpandClient
from harnyx_commons.tools.firecrawl import FirecrawlClient
from harnyx_commons.tools.octen import OctenClient
from harnyx_commons.tools.parallel import ParallelClient
from harnyx_commons.tools.ports import (
    AiSearchProviderPort,
    DecisionProviderPort,
    DecisionProviderResult,
    EmbeddingProviderPort,
    EmbeddingProviderResult,
    FetchPageProviderPort,
    RerankProviderPort,
    RerankProviderResult,
    WebSearchProviderPort,
)
from harnyx_commons.tools.provider_billing import OpenRouterAccounting, ProviderBillingMetadata, SearchProviderResult
from harnyx_commons.tools.rerank_models import (
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankUsage,
    validate_rerank_results,
)
from harnyx_commons.tools.search_models import (
    FetchPageRequest,
    FetchPageResponse,
    SearchAiSearchRequest,
    SearchAiSearchResponse,
    SearchWebSearchRequest,
    SearchWebSearchResponse,
)
from harnyx_commons.tools.tavily import TavilyClient


@dataclass(frozen=True, slots=True)
class ToolInvocationClients:
    search_client: WebSearchProviderPort | None
    ai_search_client: AiSearchProviderPort | None
    search_provider_registry: CachedWebSearchProviderRegistry
    llm_provider_registry: CachedLlmProviderRegistry
    embedding_provider: EmbeddingProviderPort | None
    embedding_provider_registry: CachedEmbeddingProviderRegistry
    decision_provider_registry: CachedDecisionProviderRegistry | None = None
    rerank_provider_registry: CachedRerankProviderRegistry | None = None


def build_tool_invocation_clients(
    *,
    llm_settings: LlmSettings,
    bedrock_settings: BedrockSettings,
    vertex_settings: VertexSettings,
    lazy_search: bool = True,
    require_search: bool = False,
) -> ToolInvocationClients:
    provider_registry = build_cached_llm_provider_registry(
        llm_settings=llm_settings,
        bedrock_settings=bedrock_settings,
        vertex_settings=vertex_settings,
    )
    search_client, ai_search_client = _build_optional_search_clients(
        llm_settings,
        lazy=lazy_search,
        required=require_search,
    )
    return ToolInvocationClients(
        search_client=search_client,
        ai_search_client=ai_search_client,
        search_provider_registry=CachedWebSearchProviderRegistry(llm_settings=llm_settings),
        llm_provider_registry=provider_registry,
        embedding_provider=build_optional_tool_embedding_provider(llm_settings),
        embedding_provider_registry=CachedEmbeddingProviderRegistry(llm_settings=llm_settings),
        decision_provider_registry=CachedDecisionProviderRegistry(llm_settings=llm_settings),
        rerank_provider_registry=CachedRerankProviderRegistry(llm_settings=llm_settings),
    )


def build_optional_tool_embedding_provider(llm_settings: LlmSettings) -> EmbeddingProviderPort | None:
    provider = parse_miner_selected_embedding_provider(llm_settings.tool_embedding_provider)
    api_key = _embedding_api_key(provider=provider, llm_settings=llm_settings)
    if not api_key.get_secret_value().strip():
        return None
    return build_miner_paid_embedding_provider(
        provider=provider,
        api_key=api_key,
        llm_settings=llm_settings,
    )


def build_miner_paid_embedding_provider(
    *,
    provider: EmbeddingProviderName | str,
    api_key: SecretStr | str,
    llm_settings: LlmSettings,
    timeout: float | None = None,
) -> EmbeddingProviderPort:
    provider_name = _parse_embedding_provider(provider)
    explicit_key = _validated_api_key(api_key, provider=provider_name)
    timeout_seconds = _effective_client_timeout(llm_settings.llm_timeout_seconds, timeout)
    match provider_name:
        case "chutes":
            return ChutesEmbeddingProvider(
                api_key=explicit_key.get_secret_value(),
                timeout_seconds=timeout_seconds,
            )
        case "openrouter":
            return OpenRouterEmbeddingProvider(api_key=explicit_key, timeout_seconds=timeout_seconds)
    raise AssertionError(f"unsupported parsed embedding provider: {provider_name}")


class CachedWebSearchProviderRegistry:
    def __init__(self, *, llm_settings: LlmSettings, include_payloads_in_logs: bool = True) -> None:
        self._llm_settings = llm_settings
        self._include_payloads_in_logs = include_payloads_in_logs
        self._cache: dict[FetchProviderName, FetchPageProviderPort] = {}

    def resolve_web(self, provider: SearchProviderName | str) -> WebSearchProviderPort:
        provider_name = parse_search_provider_name(provider)
        search_provider = self._cache.get(provider_name)
        if search_provider is None:
            _require_configured_search_credential(provider=provider_name, llm_settings=self._llm_settings)
            search_provider = build_web_search_provider_for_name(
                self._llm_settings,
                provider_name,
                include_payloads_in_logs=self._include_payloads_in_logs,
            )
            self._cache[provider_name] = search_provider
        return cast(WebSearchProviderPort, search_provider)

    def resolve_fetch(self, provider: FetchProviderName | str) -> FetchPageProviderPort:
        name = parse_fetch_provider_name(provider)
        if name != "expand":
            return self.resolve_web(name)
        client = self._cache.get(name)
        if client is None:
            if not self._llm_settings.expand_api_key_value.strip():
                raise ProviderCredentialUnavailableError(name)
            client = build_fetch_page_provider_for_name(
                self._llm_settings, name, include_payloads_in_logs=self._include_payloads_in_logs
            )
            self._cache[name] = client
        return client

    def resolve_ai(self, provider: AiSearchProviderName | str) -> AiSearchProviderPort:
        provider_name = parse_ai_search_provider_name(provider)
        return cast(AiSearchProviderPort, self.resolve_web(provider_name))

    def resolve(self, provider: SearchProviderName | str) -> WebSearchProviderPort:
        """Resolve an ordinary web provider."""

        return self.resolve_web(provider)

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for provider_name, provider in self._cache.items():
            try:
                await provider.aclose()
            except Exception as exc:
                exc.add_note(f"cached search provider close failed: {provider_name}")
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached search provider cleanup failed", errors)


class CachedEmbeddingProviderRegistry:
    def __init__(self, *, llm_settings: LlmSettings) -> None:
        self._llm_settings = llm_settings
        self._cache: dict[EmbeddingProviderName, EmbeddingProviderPort] = {}

    def resolve(self, provider: EmbeddingProviderName | str) -> EmbeddingProviderPort:
        provider_name = parse_miner_selected_embedding_provider(provider)
        embedding_provider = self._cache.get(provider_name)
        if embedding_provider is None:
            api_key = _embedding_api_key(provider=provider_name, llm_settings=self._llm_settings)
            if not api_key.get_secret_value().strip():
                raise ProviderCredentialUnavailableError(provider_name)
            embedding_provider = build_miner_paid_embedding_provider(
                provider=provider_name,
                api_key=api_key,
                llm_settings=self._llm_settings,
            )
            self._cache[provider_name] = embedding_provider
        return embedding_provider

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for provider_name, provider in self._cache.items():
            try:
                await provider.aclose()
            except Exception as exc:
                exc.add_note(f"cached embedding provider close failed: {provider_name}")
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached embedding provider cleanup failed", errors)


def build_web_search_provider(llm_settings: LlmSettings) -> WebSearchProviderPort:
    if llm_settings.search_provider is None:
        raise RuntimeError("SEARCH_PROVIDER must be configured")
    return build_web_search_provider_for_name(llm_settings, llm_settings.search_provider)


def build_web_search_provider_for_name(
    llm_settings: LlmSettings,
    provider: SearchProviderName | str,
    *,
    include_payloads_in_logs: bool = True,
) -> WebSearchProviderPort:
    provider_name = parse_search_provider_name(provider)
    if provider_name == "desearch":
        return DeSearchClient(
            base_url=DESEARCH.base_url,
            api_key=llm_settings.desearch_api_key_value,
            timeout=DESEARCH.timeout_seconds,
            max_concurrent=llm_settings.desearch_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "parallel":
        return ParallelClient(
            base_url=llm_settings.parallel_base_url,
            api_key=llm_settings.parallel_api_key_value,
            timeout=PARALLEL.timeout_seconds,
            max_concurrent=llm_settings.parallel_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "firecrawl":
        return FirecrawlClient(
            base_url=FIRECRAWL.base_url,
            api_key=llm_settings.firecrawl_api_key_value,
            timeout=FIRECRAWL.timeout_seconds,
            max_concurrent=llm_settings.firecrawl_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "exa":
        return ExaClient(
            base_url=EXA.base_url,
            api_key=llm_settings.exa_api_key_value,
            timeout=EXA.timeout_seconds,
            max_concurrent=llm_settings.exa_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "deepseek":
        return DeepSeekClient(
            base_url=DEEPSEEK.base_url,
            api_key=llm_settings.deepseek_api_key_value,
            timeout=DEEPSEEK.timeout_seconds,
            max_concurrent=llm_settings.deepseek_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "tavily":
        return TavilyClient(
            base_url=TAVILY.base_url,
            api_key=llm_settings.tavily_api_key_value,
            timeout=TAVILY.timeout_seconds,
            max_concurrent=llm_settings.tavily_max_concurrent,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "octen":
        raise ProviderCredentialUnavailableError("octen")
    if provider_name == "epochal":
        raise ProviderCredentialUnavailableError("epochal")
    raise AssertionError(f"unsupported parsed search provider: {provider_name}")


def build_miner_paid_web_search_provider(
    *,
    provider: SearchProviderName | str,
    api_key: SecretStr | str,
    llm_settings: LlmSettings,
    timeout: float | None = None,
    max_response_bytes: int | None = None,
    include_payloads_in_logs: bool = True,
) -> WebSearchProviderPort:
    """Build an uncached miner-paid search provider from an explicit miner credential."""

    provider_name = parse_search_provider_name(provider)
    explicit_key = _explicit_api_key_value(api_key, provider=provider_name)
    if provider_name == "desearch":
        return DeSearchClient(
            base_url=DESEARCH.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(DESEARCH.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "parallel":
        return ParallelClient(
            base_url=llm_settings.parallel_base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(PARALLEL.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "firecrawl":
        return FirecrawlClient(
            base_url=FIRECRAWL.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(FIRECRAWL.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "exa":
        return ExaClient(
            base_url=EXA.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(EXA.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "deepseek":
        return DeepSeekClient(
            base_url=DEEPSEEK.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(DEEPSEEK.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "tavily":
        return TavilyClient(
            base_url=TAVILY.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(TAVILY.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "octen":
        return OctenClient(
            base_url=OCTEN.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(OCTEN.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    if provider_name == "epochal":
        return EpochalClient(
            base_url=EPOCHAL.base_url,
            api_key=explicit_key,
            timeout=_effective_client_timeout(EPOCHAL.timeout_seconds, timeout),
            max_concurrent=None,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
            proxy_lambda_arn=llm_settings.epochal_proxy_lambda_arn,
        )
    raise AssertionError(f"unsupported parsed miner-paid search provider: {provider_name}")


def build_fetch_page_provider_for_name(
    llm_settings: LlmSettings,
    provider: FetchProviderName | str,
    *,
    include_payloads_in_logs: bool = True,
) -> FetchPageProviderPort:
    name = parse_fetch_provider_name(provider)
    if name != "expand":
        return build_web_search_provider_for_name(llm_settings, name, include_payloads_in_logs=include_payloads_in_logs)
    return ExpandClient(
        base_url=EXPAND.base_url,
        api_key=llm_settings.expand_api_key_value,
        timeout=EXPAND.timeout_seconds,
        max_concurrent=llm_settings.expand_max_concurrent,
        include_payloads_in_logs=include_payloads_in_logs,
    )


def build_miner_paid_fetch_page_provider(
    *,
    provider: FetchProviderName | str,
    api_key: SecretStr | str,
    llm_settings: LlmSettings,
    timeout: float | None = None,
    max_response_bytes: int | None = None,
    include_payloads_in_logs: bool = True,
) -> FetchPageProviderPort:
    name = parse_fetch_provider_name(provider)
    if name != "expand":
        return build_miner_paid_web_search_provider(
            provider=name,
            api_key=api_key,
            llm_settings=llm_settings,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        )
    return ExpandClient(
        base_url=EXPAND.base_url,
        api_key=_explicit_api_key_value(api_key, provider=name),
        timeout=_effective_client_timeout(EXPAND.timeout_seconds, timeout),
        max_concurrent=None,
        max_response_bytes=max_response_bytes,
        include_payloads_in_logs=include_payloads_in_logs,
    )


def build_miner_paid_ai_search_provider(
    *,
    provider: AiSearchProviderName | str,
    api_key: SecretStr | str,
    llm_settings: LlmSettings,
    timeout: float | None = None,
    max_response_bytes: int | None = None,
    include_payloads_in_logs: bool = True,
) -> AiSearchProviderPort:
    """Build an uncached miner-paid AI-search provider from an explicit credential."""

    provider_name = parse_ai_search_provider_name(provider)
    return cast(
        AiSearchProviderPort,
        build_miner_paid_web_search_provider(
            provider=provider_name,
            api_key=api_key,
            llm_settings=llm_settings,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
            include_payloads_in_logs=include_payloads_in_logs,
        ),
    )


def _build_optional_search_clients(
    llm_settings: LlmSettings,
    *,
    lazy: bool,
    required: bool,
) -> tuple[WebSearchProviderPort | None, AiSearchProviderPort | None]:
    if llm_settings.search_provider is None:
        if required:
            raise RuntimeError("SEARCH_PROVIDER must be configured")
        return None, None
    if not lazy:
        client = build_web_search_provider(llm_settings)
        ai_client = (
            cast(AiSearchProviderPort, client) if llm_settings.search_provider in AI_SEARCH_PROVIDER_NAMES else None
        )
        return client, ai_client
    if llm_settings.search_provider not in AI_SEARCH_PROVIDER_NAMES:
        return LazyWebSearchProvider(lambda: build_web_search_provider(llm_settings)), None
    client = LazySearchProvider(lambda: build_web_search_provider(llm_settings))
    return client, client


def _explicit_api_key_value(api_key: SecretStr | str, *, provider: str) -> str:
    return _validated_api_key(api_key, provider=provider).get_secret_value()


def _validated_api_key(api_key: SecretStr | str, *, provider: str) -> SecretStr:
    value = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{provider} miner-paid API key must be provided")
    return SecretStr(normalized)


def _embedding_api_key(*, provider: EmbeddingProviderName, llm_settings: LlmSettings) -> SecretStr:
    match provider:
        case "chutes":
            return llm_settings.chutes_api_key
        case "openrouter":
            return llm_settings.openrouter_api_key
    raise AssertionError(f"unsupported parsed embedding provider: {provider}")


def _require_configured_search_credential(*, provider: SearchProviderName, llm_settings: LlmSettings) -> None:
    if provider in {"octen", "epochal"}:
        raise ProviderCredentialUnavailableError(provider)
    api_key = {
        "desearch": llm_settings.desearch_api_key_value,
        "parallel": llm_settings.parallel_api_key_value,
        "firecrawl": llm_settings.firecrawl_api_key_value,
        "exa": llm_settings.exa_api_key_value,
        "tavily": llm_settings.tavily_api_key_value,
        "deepseek": llm_settings.deepseek_api_key_value,
    }[provider]
    if not api_key.strip():
        raise ProviderCredentialUnavailableError(provider)


def _effective_client_timeout(default_timeout: float, requested_timeout: float | None) -> float:
    return platform_tool_proxy_effective_provider_timeout_seconds(default_timeout, requested_timeout)


class LazyWebSearchProvider(WebSearchProviderPort):
    def __init__(self, factory: Callable[[], WebSearchProviderPort]) -> None:
        self._factory = factory
        self._provider: WebSearchProviderPort | None = None
        self._lock = asyncio.Lock()

    async def search_web(
        self,
        request: SearchWebSearchRequest,
    ) -> SearchProviderResult[SearchWebSearchResponse]:
        provider = await self._get_provider()
        return await provider.search_web(request)

    async def fetch_page(
        self,
        request: FetchPageRequest,
    ) -> SearchProviderResult[FetchPageResponse]:
        provider = await self._get_provider()
        return await provider.fetch_page(request)

    async def aclose(self) -> None:
        provider = self._provider
        if provider is not None:
            await provider.aclose()

    async def _get_provider(self) -> WebSearchProviderPort:
        provider = self._provider
        if provider is not None:
            return provider
        async with self._lock:
            provider = self._provider
            if provider is None:
                provider = self._factory()
                self._provider = provider
        return provider


class LazySearchProvider(LazyWebSearchProvider, AiSearchProviderPort):
    async def search_ai(
        self,
        request: SearchAiSearchRequest,
    ) -> SearchProviderResult[SearchAiSearchResponse]:
        provider = cast(AiSearchProviderPort, await self._get_provider())
        return await provider.search_ai(request)


class ChutesEmbeddingProvider(EmbeddingProviderPort):
    def __init__(self, *, api_key: str, timeout_seconds: float) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._clients: dict[tuple[str, int | None], ChutesTextEmbeddingClient] = {}

    async def embed_text(
        self,
        request: EmbedTextRequest,
    ) -> EmbeddingProviderResult:
        if request.provider != "chutes":
            raise ValueError(f"embedding provider {request.provider!r} is not supported")
        client = self._client_for(model=request.model, dimensions=request.dimensions)
        started_at = time.perf_counter()
        provider_response = await client.embed_many(
            _format_embedding_texts(request),
            timeout_seconds=_effective_client_timeout(self._timeout_seconds, request.timeout),
        )
        elapsed_seconds = time.perf_counter() - started_at
        if len(provider_response.vectors) != len(request.texts):
            raise RuntimeError("embedding response count does not match request text count")

        usage = None
        if provider_response.usage is not None:
            usage = EmbeddingUsage(
                prompt_tokens=provider_response.usage.prompt_tokens,
                total_tokens=provider_response.usage.total_tokens,
            )

        cost_usd = price_embedding(request.provider, request.model, elapsed_seconds=elapsed_seconds)
        pricing = MINER_TOOL_EMBEDDING_PRICING[request.provider][request.model]
        response = EmbedTextResponse(
            provider=request.provider,
            model=request.model,
            input_type=request.input_type,
            data=[
                TextEmbeddingResult(index=index, embedding=list(vector))
                for index, vector in enumerate(provider_response.vectors)
            ],
            dimensions=len(provider_response.vectors[0]),
            usage=usage,
        )
        evidence = {
            "settlement_source": "static_pricing",
            "pricing_origin": "miner_tool_embedding_pricing",
            "provider": request.provider,
            "model": request.model,
            "input_type": request.input_type,
            "text_count": len(request.texts),
            "elapsed_seconds": elapsed_seconds,
            "usd_per_second": pricing.usd_per_second,
        }
        return EmbeddingProviderResult(
            response=response,
            actual_cost_usd=cost_usd,
            actual_cost_provider=request.provider,
            actual_cost_evidence=evidence,
        )

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for key, client in self._clients.items():
            try:
                await client.aclose()
            except Exception as exc:
                exc.add_note(f"cached embedding provider close failed: {key}")
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached embedding provider cleanup failed", errors)

    def _client_for(self, *, model: str, dimensions: int | None) -> ChutesTextEmbeddingClient:
        key = (model, dimensions)
        client = self._clients.get(key)
        if client is None:
            client = ChutesTextEmbeddingClient(
                model=model,
                api_key=self._api_key,
                timeout_seconds=self._timeout_seconds,
                dimensions=dimensions,
            )
            self._clients[key] = client
        return client


class OpenRouterEmbeddingProvider(EmbeddingProviderPort):
    def __init__(self, *, api_key: SecretStr, timeout_seconds: float) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._clients: dict[tuple[str, int | None], OpenRouterEmbeddingClient] = {}

    async def embed_text(
        self,
        request: EmbedTextRequest,
    ) -> EmbeddingProviderResult:
        if request.provider != "openrouter":
            raise ValueError(f"embedding provider {request.provider!r} is not supported")
        client = self._client_for(model=request.model, dimensions=request.dimensions)
        formatted_texts = _format_embedding_texts(request)
        request_extra = request.provider_extra.to_request_extra() if request.provider_extra is not None else None
        timeout_seconds = _effective_client_timeout(self._timeout_seconds, request.timeout)
        if request_extra is None:
            provider_response = await client.embed_many(formatted_texts, timeout_seconds=timeout_seconds)
        else:
            provider_response = await client.embed_many(
                formatted_texts,
                extra=request_extra,
                timeout_seconds=timeout_seconds,
            )
        if len(provider_response.vectors) != len(request.texts):
            raise RuntimeError("embedding response count does not match request text count")

        provider_usage = provider_response.usage
        usage = (
            None
            if provider_usage is None
            else EmbeddingUsage(
                prompt_tokens=provider_usage.prompt_tokens,
                total_tokens=provider_usage.total_tokens,
            )
        )
        input_tokens = (
            None if usage is None else usage.prompt_tokens if usage.prompt_tokens is not None else usage.total_tokens
        )
        provider_cost_value = None if provider_usage is None else provider_usage.cost
        provider_cost = normalized_provider_cost(
            provider_cost_value,
            field_name="OpenRouter embedding usage.cost",
            strict=False,
        )
        response = EmbedTextResponse(
            provider=request.provider,
            model=request.model,
            input_type=request.input_type,
            data=[
                TextEmbeddingResult(index=index, embedding=list(vector))
                for index, vector in enumerate(provider_response.vectors)
            ],
            dimensions=len(provider_response.vectors[0]),
            usage=usage,
        )
        routing_evidence = {
            key: value
            for key, value in {
                "upstream_model": provider_response.model,
                "provider_request_id": provider_response.id,
            }.items()
            if value is not None
        }
        if provider_cost is not None:
            cost_usd = provider_cost
            evidence = {
                "settlement_source": "provider_returned",
                "pricing_origin": "openrouter_embedding_usage_cost",
                **routing_evidence,
            }
            if provider_usage is not None and provider_usage.cost_details is not None:
                evidence["provider_cost_details"] = provider_usage.cost_details
        elif input_tokens is not None:
            cost_usd = price_embedding(request.provider, request.model, input_tokens=input_tokens)
            pricing = MINER_TOOL_EMBEDDING_PRICING[request.provider][request.model]
            evidence = {
                "settlement_source": "static_pricing",
                "pricing_origin": "miner_tool_embedding_pricing",
                "provider_cost_status": ("missing" if provider_cost_value is None else "malformed"),
                "input_tokens": input_tokens,
                "input_per_million": pricing.input_per_million,
                **routing_evidence,
            }
        else:
            cost_usd = None
            evidence = {
                "settlement_source": "unavailable",
                "pricing_origin": "unavailable",
                "provider_cost_status": ("missing" if provider_cost_value is None else "malformed"),
                "usage_status": "missing" if provider_usage is None else "tokens_missing",
                **routing_evidence,
            }
        evidence.update(
            {
                "provider": request.provider,
                "model": request.model,
                "input_type": request.input_type,
                "text_count": len(request.texts),
            }
        )
        return EmbeddingProviderResult(
            response=response,
            actual_cost_usd=cost_usd,
            actual_cost_provider=request.provider,
            actual_cost_evidence=evidence,
        )

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for key, client in self._clients.items():
            try:
                await client.aclose()
            except Exception as exc:
                exc.add_note(f"cached embedding provider close failed: {key}")
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached embedding provider cleanup failed", errors)

    def _client_for(self, *, model: str, dimensions: int | None) -> OpenRouterEmbeddingClient:
        key = (model, dimensions)
        client = self._clients.get(key)
        if client is None:
            client = OpenRouterEmbeddingClient(
                model=model,
                api_key=self._api_key,
                timeout_seconds=self._timeout_seconds,
                dimensions=dimensions,
            )
            self._clients[key] = client
        return client


def _format_embedding_texts(request: EmbedTextRequest) -> tuple[str, ...]:
    if request.input_type == "document":
        return request.texts
    instruction = request.instruction or QWEN3_DEFAULT_QUERY_INSTRUCTION
    return tuple(f"Instruct: {instruction}\nQuery:{text}" for text in request.texts)


def _parse_embedding_provider(raw: EmbeddingProviderName | str) -> EmbeddingProviderName:
    return parse_miner_selected_embedding_provider(raw)


__all__ = [
    "AiGatewayDecisionProvider",
    "CachedDecisionProviderRegistry",
    "OpenRouterDecisionProvider",
    "JevDecisionProvider",
    "build_miner_paid_decision_provider",
    "CachedEmbeddingProviderRegistry",
    "CachedWebSearchProviderRegistry",
    "ChutesEmbeddingProvider",
    "LazySearchProvider",
    "OpenRouterEmbeddingProvider",
    "ToolInvocationClients",
    "build_miner_paid_embedding_provider",
    "build_miner_paid_web_search_provider",
    "build_miner_paid_fetch_page_provider",
    "build_fetch_page_provider_for_name",
    "build_optional_tool_embedding_provider",
    "build_tool_invocation_clients",
    "build_web_search_provider",
    "build_web_search_provider_for_name",
]


class _DecisionBillingProbe(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    usage: JsonValue | None = None
    provider_metadata: JsonValue | None = Field(default=None, alias="providerMetadata")


class _NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    type: Literal["noul"]
    noul: float = Field(ge=0, le=1)


class _OpenRouterDecisionUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class _OpenRouterDecisionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    model: str
    id: str | None = None
    provider: str | None = None
    answers: dict[str, Annotated[ChoiceAnswer | ScoreAnswer | _NoulAnswer, Field(discriminator="type")]]
    usage: _OpenRouterDecisionUsage


class _GatewayDecisionUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    input_tokens: int | None = Field(default=None, alias="inputTokens", ge=0)
    output_tokens: int | None = Field(default=None, alias="outputTokens", ge=0)


class _GatewayDecisionRounding(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    probability_decimals: int | None = Field(default=None, alias="probabilityDecimals", ge=0)
    score_decimals: int | None = Field(default=None, alias="scoreDecimals", ge=0)


class _GatewayDecisionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    model: str | None = None
    answers: dict[str, DecisionAnswer]
    usage: _GatewayDecisionUsage | None = None
    rounding: _GatewayDecisionRounding | None = None
    warnings: list[DecisionWarning] | None = None
    provider_metadata: dict[str, JsonValue] | None = Field(default=None, alias="providerMetadata")


def _gateway_decision_cost(
    request: DecisionQueryRequest,
    raw: JsonObject,
) -> tuple[float | None, JsonObject]:
    probe = _DecisionBillingProbe.model_validate(raw)
    metadata = probe.provider_metadata if isinstance(probe.provider_metadata, dict) else {}
    gateway = metadata.get("gateway")
    reported = gateway.get("cost") if isinstance(gateway, dict) else None
    if isinstance(reported, str):
        reported = float(reported)
    cost = normalized_provider_cost(reported, field_name="decision provider cost")
    evidence: JsonObject = {"provider": request.provider, "model": request.model}
    if cost is not None:
        return cost, {**evidence, "settlement_source": "provider_returned"}
    usage = _decision_usage(request, raw)
    if usage is None:
        return None, {**evidence, "settlement_source": "unavailable"}
    cost = price_decision(request.provider, request.model, usage)
    return cost, {
        **evidence,
        "settlement_source": "static_pricing" if cost is not None else "unavailable",
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def _decision_usage(request: DecisionQueryRequest, raw: JsonObject) -> DecisionUsage | None:
    probe = _DecisionBillingProbe.model_validate(raw)
    if not isinstance(probe.usage, dict):
        return None
    keys = ("input_tokens", "output_tokens") if request.provider == "openrouter" else ("inputTokens", "outputTokens")
    try:
        usage = DecisionUsage.model_validate(
            {
                "input_tokens": probe.usage.get(keys[0]),
                "output_tokens": probe.usage.get(keys[1]),
            }
        )
    except ValidationError:
        return None
    return usage if usage.input_tokens is not None or usage.output_tokens is not None else None


def _decision_result(
    request: DecisionQueryRequest, raw: JsonObject, *, snapshot: OpenRouterPricingSnapshot | None = None
) -> DecisionProviderResult:
    reference: float | None = None
    if request.provider == "openrouter":
        actual: float | None = None
        evidence: JsonObject = {"requested_model": request.model, "settlement_source": "unavailable"}
        try:
            usage = raw.get("usage")
            actual = normalized_provider_cost(
                usage.get("cost") if isinstance(usage, dict) else None, field_name="decision provider cost"
            )
            if actual is None:
                raise ValueError("original OpenRouter charge is missing")
            reported_charge = actual
            actual = None
            native_billing = _MinerBillingResponse.model_validate(raw)
            actual = reported_charge
            if native_billing.usage.is_byok is True:
                actual = None
                actual = reported_charge + float(
                    _MinerCostDetails.model_validate(native_billing.usage.cost_details).upstream_inference_cost
                )
            evidence["original_usage"] = native_billing.usage.model_dump(mode="json")
            evidence["settlement_source"] = "provider_returned"
            if snapshot is None:
                raise ValueError("bound OpenRouter pricing snapshot is missing")
            evidence.update(
                snapshot_model=snapshot.model,
                snapshot_time=snapshot.fetched_at,
                snapshot_source="openrouter_public_endpoints",
            )
            reference, reference_evidence = _openrouter_reference_cost(native_billing, snapshot)
            evidence.update(reference_evidence)
        except (ValueError, ArithmeticError) as exc:
            evidence["reference_unavailable_reason"] = str(exc)
        billing = OpenRouterAccounting(
            "attempted", actual, reference, decision_usage=_decision_usage(request, raw)
        ).to_billing(evidence)
        evidence = billing.provider_usage or {}
        cost = actual
        if billing.reference_cost_unavailable:
            raise ToolProviderError("OpenRouter regular cost unavailable", provider=request.provider, billing=billing)
    else:
        try:
            cost, evidence = _gateway_decision_cost(request, raw)
        except (ValidationError, ValueError, TypeError) as exc:
            raise ToolProviderError("decision provider returned invalid billing", provider=request.provider) from exc
        billing = ProviderBillingMetadata(
            actual_cost_provider=request.provider,
            source="response_body",
            actual_cost_usd=cost,
            usage=_decision_usage(request, raw),
            provider_usage=evidence,
        )
    try:
        if request.provider == "openrouter":
            native = _OpenRouterDecisionPayload.model_validate(raw)
            response = DecisionQueryResponse(
                model=native.model,
                id=native.id,
                provider=native.provider,
                answers={
                    key: BooleanAnswer(type="boolean", probability=answer.noul)
                    if isinstance(answer, _NoulAnswer)
                    else answer
                    for key, answer in native.answers.items()
                },
                usage=DecisionUsage(input_tokens=native.usage.input_tokens, output_tokens=native.usage.output_tokens),
            )
        else:
            gateway = _GatewayDecisionPayload.model_validate(raw)
            response = DecisionQueryResponse(
                model=gateway.model or request.model,
                answers=gateway.answers,
                usage=None
                if gateway.usage is None
                else DecisionUsage(
                    input_tokens=gateway.usage.input_tokens,
                    output_tokens=gateway.usage.output_tokens,
                ),
                rounding=None
                if gateway.rounding is None
                else DecisionRounding(
                    probability_decimals=gateway.rounding.probability_decimals,
                    score_decimals=gateway.rounding.score_decimals,
                ),
                warnings=gateway.warnings,
                provider_metadata=gateway.provider_metadata,
            )
        validate_decision_answers(request, response)
    except (ValidationError, ValueError, TypeError) as exc:
        raise ToolProviderError(
            "decision provider returned invalid answers",
            provider=request.provider,
            billing=billing,
        ) from exc
    if cost is None:
        raise ToolProviderError("decision provider response missing settled cost", provider=request.provider)
    return DecisionProviderResult(response, cost, request.provider, evidence, reference)


class OpenRouterDecisionProvider(DecisionProviderPort):
    def __init__(
        self,
        *,
        api_key: SecretStr,
        timeout_seconds: float,
        pricing_catalog: OpenRouterPricingCatalog | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._pricing_catalog = pricing_catalog or shared_openrouter_pricing_catalog()
        self._clients: dict[str, OpenRouterDecisionClient] = {}

    async def query(self, request: DecisionQueryRequest) -> DecisionProviderResult:
        dispatched = False
        try:
            if request.provider != "openrouter":
                raise ValueError("OpenRouter decision adapter requires openrouter")
            models = await self._pricing_catalog.decision_models(timeout=self._timeout_seconds)
            if request.model.split(":", 1)[0] not in models:
                raise ValueError("OpenRouter model does not support decisions")
            snapshot = await self._pricing_catalog.snapshot(
                request.model, timeout=self._timeout_seconds, output_modality="decisions"
            )
            client = self._clients.get(request.model)
            if client is None:
                client = OpenRouterDecisionClient(
                    model=request.model,
                    api_key=self._api_key,
                    timeout_seconds=self._timeout_seconds,
                )
                self._clients[request.model] = client
            dispatched = True
            native = await client.query(
                request.state,
                cast(
                    JsonObject,
                    {
                        key: question.model_dump(mode="json", exclude_none=True)
                        for key, question in request.questions.items()
                    },
                ),
                timeout_seconds=_effective_client_timeout(self._timeout_seconds, request.timeout),
            )
            return _decision_result(request, native.raw_payload, snapshot=snapshot)
        except BaseException as exc:
            if isinstance(exc, ToolProviderError) and exc.billing is not None:
                raise
            billing = OpenRouterAccounting(
                "attempted" if dispatched else "not_dispatched",
                None if dispatched else 0.0,
                None if dispatched else 0.0,
            ).to_billing({"settlement_source": "unavailable" if dispatched else "pre_dispatch"})
            if isinstance(exc, asyncio.CancelledError):
                raise ToolInvocationCancelledError("OpenRouter decision cancelled", billing=billing) from exc
            if not isinstance(exc, Exception):
                raise
            raise ToolProviderError(str(exc), provider="openrouter", billing=billing) from exc

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for client in self._clients.values():
            try:
                await client.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached OpenRouter decision clients cleanup failed", errors)


class AiGatewayDecisionProvider(DecisionProviderPort):
    def __init__(self, *, api_key: SecretStr, timeout_seconds: float) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._clients: dict[str, AiGatewayDecisionClient] = {}

    async def query(self, request: DecisionQueryRequest) -> DecisionProviderResult:
        if request.provider != "ai_gateway":
            raise ValueError("AI Gateway decision adapter requires ai_gateway")
        client = self._clients.get(request.model)
        if client is None:
            client = AiGatewayDecisionClient(
                model=request.model,
                api_key=self._api_key,
                timeout_seconds=self._timeout_seconds,
            )
            self._clients[request.model] = client
        native = await client.query(
            request.state,
            cast(
                JsonObject,
                {
                    key: question.model_dump(mode="json", exclude_none=True)
                    for key, question in request.questions.items()
                },
            ),
            timeout_seconds=_effective_client_timeout(self._timeout_seconds, request.timeout),
        )
        return _decision_result(request, native.raw_payload)

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for client in self._clients.values():
            try:
                await client.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached AI Gateway decision clients cleanup failed", errors)


def build_miner_paid_decision_provider(
    *,
    provider: DecisionProviderName | str,
    api_key: SecretStr | str,
    llm_settings: LlmSettings,
    timeout: float | None = None,
) -> DecisionProviderPort:
    name = parse_decision_provider(provider)
    key = _validated_api_key(api_key, provider=name)
    timeout_seconds = _effective_client_timeout(llm_settings.llm_timeout_seconds, timeout)
    if name == "reax":
        return ReaxDecisionProvider(api_key=key, timeout_seconds=timeout_seconds)
    if name == "jev":
        return JevDecisionProvider(api_key=key, timeout_seconds=timeout_seconds)
    if name == "cloudflare":
        return CloudflareDecisionProvider(credential=parse_cloudflare_credential(key), timeout_seconds=timeout_seconds)
    if name == "openrouter":
        return OpenRouterDecisionProvider(api_key=key, timeout_seconds=timeout_seconds)
    return AiGatewayDecisionProvider(api_key=key, timeout_seconds=timeout_seconds)


class CachedDecisionProviderRegistry:
    def __init__(self, *, llm_settings: LlmSettings) -> None:
        self._settings = llm_settings
        self._cache: dict[DecisionProviderName, DecisionProviderPort] = {}

    def resolve(self, provider: DecisionProviderName | str) -> DecisionProviderPort:
        name = parse_decision_provider(provider)
        adapter = self._cache.get(name)
        if adapter is None:
            if name == "cloudflare":
                key = SecretStr(configured_cloudflare_credential(
                    account_id=self._settings.cloudflare_account_id, api_token=self._settings.cloudflare_api_token,
                ).to_credential_value())
            else:
                key = {
                    "openrouter": self._settings.openrouter_api_key,
                    "ai_gateway": self._settings.ai_gateway_api_key,
                    "jev": self._settings.typesafe_api_key,
                    "reax": self._settings.reax_api_key,
                }[name]
            if not key.get_secret_value().strip():
                raise ProviderCredentialUnavailableError(name)
            adapter = build_miner_paid_decision_provider(provider=name, api_key=key, llm_settings=self._settings)
            self._cache[name] = adapter
        return adapter

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for adapter in self._cache.values():
            try:
                await adapter.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached decision providers cleanup failed", errors)


class _RerankDocument(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    text: str


class _NativeRerankResult(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    index: int = Field(ge=0)
    relevance_score: float = Field(allow_inf_nan=False)
    document: _RerankDocument


class _NativeRerankUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    search_units: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class _NativeRerankResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    model: str
    id: str | None = None
    provider: str | None = None
    results: list[_NativeRerankResult] = Field(min_length=1)
    usage: _NativeRerankUsage | None = None


def _rerank_billing(
    raw: JsonObject, *, request: RerankRequest, snapshot: OpenRouterPricingSnapshot
) -> ProviderBillingMetadata:
    settled = settled_openrouter_reported_cost(raw_response=raw, model=request.model)
    actual = None if settled is None else settled.cost_usd
    reference = None
    evidence: JsonObject = {
        "requested_model": request.model,
        "native_model": raw.get("model"),
        "upstream_provider": raw.get("provider"),
        "provider_request_id": raw.get("id"),
        "original_usage": raw.get("usage"),
        "settlement_source": "unavailable" if settled is None else "provider_returned",
        "snapshot_model": snapshot.model, "snapshot_time": snapshot.fetched_at,
        "snapshot_source": "openrouter_public_endpoints",
    }
    try:
        if settled is None:
            raise ValueError("original OpenRouter charge is missing or malformed")
        native = _MinerBillingResponse.model_validate(raw)
        identities = {snapshot.model, *(e.model_id for e in snapshot.endpoints
                                       if native.provider and e.provider_name.casefold() == native.provider.casefold())}
        if snapshot.canonical_model is not None:
            identities.add(snapshot.canonical_model)
        if native.model is not None and "/" not in native.model:
            # A native suffix is valid only for a provider bound in this snapshot.
            matches = {identity for identity in identities if identity.split("/", 1)[-1] == native.model}
            provider_matches = any(native.provider and e.provider_name.casefold() == native.provider.casefold()
                                   for e in snapshot.endpoints)
            if not provider_matches or len(matches) != 1:
                raise ValueError("rerank native model identity is unavailable or ambiguous")
            native = native.model_copy(update={"model": next(iter(matches))})
        reference, reference_evidence = _openrouter_reference_cost(native, snapshot)
        evidence.update(reference_evidence)
    except (ValueError, ArithmeticError) as exc:
        evidence["reference_unavailable_reason"] = str(exc)
    return OpenRouterAccounting("attempted", actual, reference).to_billing(evidence)


class OpenRouterRerankProvider(RerankProviderPort):
    def __init__(self, *, api_key: SecretStr, timeout_seconds: float,
                 pricing_catalog: OpenRouterPricingCatalog | None = None) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._pricing_catalog = pricing_catalog or shared_openrouter_pricing_catalog()
        self._clients: dict[str, OpenRouterRerankClient] = {}

    async def rerank(self, request: RerankRequest) -> RerankProviderResult:
        dispatched = False
        billing = None
        try:
            routing = request.provider_extra
            only = routing.provider.only if routing is not None and routing.provider is not None else None
            timeout = _effective_client_timeout(self._timeout_seconds, request.timeout)
            snapshot = await self._pricing_catalog.snapshot(
                request.model, timeout=timeout, provider_only=only, output_modality="rerank",
            )
            client = self._clients.get(request.model)
            if client is None:
                client = OpenRouterRerankClient(model=request.model, api_key=self._api_key, timeout_seconds=timeout)
                self._clients[request.model] = client
            dispatched = True
            native = await client.rerank(
                query=request.query, documents=request.documents, top_n=request.top_n,
                extra=None if routing is None else routing.to_request_extra(), timeout_seconds=timeout,
            )
            raw = TypeAdapter(JsonObject).validate_python(native.json())
            billing = _rerank_billing(raw, request=request, snapshot=snapshot)
            native.raise_for_status()
            if billing.reference_cost_unavailable:
                raise ToolProviderError("OpenRouter regular cost unavailable", provider="openrouter", billing=billing)
            parsed = _NativeRerankResponse.model_validate(raw)
            response = RerankResponse(
                provider="openrouter", model=request.model,
                results=[RerankResult(index=r.index, relevance_score=r.relevance_score, document=r.document.text)
                         for r in parsed.results],
                usage=None if parsed.usage is None else RerankUsage(
                    search_units=parsed.usage.search_units, total_tokens=parsed.usage.total_tokens,
                ),
            )
            validate_rerank_results(request, response)
            return RerankProviderResult(response, billing)
        except BaseException as exc:
            if isinstance(exc, ToolProviderError) and exc.billing is not None:
                raise
            billing = billing or OpenRouterAccounting(
                "attempted" if dispatched else "not_dispatched",
                None if dispatched else 0.0, None if dispatched else 0.0,
            ).to_billing()
            if isinstance(exc, asyncio.CancelledError):
                raise ToolInvocationCancelledError("OpenRouter rerank cancelled", billing=billing) from exc
            if not isinstance(exc, Exception):
                raise
            raise ToolProviderError(
                "OpenRouter rerank failed", provider="openrouter", billing=billing,
                http_status=exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None,
            ) from exc

    async def aclose(self) -> None:
        errors: list[Exception] = []
        for client in self._clients.values():
            try:
                await client.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("cached OpenRouter rerank clients cleanup failed", errors)


def build_miner_paid_rerank_provider(
    *, provider: str, api_key: SecretStr | str, llm_settings: LlmSettings, timeout: float | None = None,
) -> RerankProviderPort:
    if provider != "openrouter":
        raise ValueError("rerank requires OpenRouter")
    return OpenRouterRerankProvider(
        api_key=_validated_api_key(api_key, provider=provider),
        timeout_seconds=_effective_client_timeout(llm_settings.llm_timeout_seconds, timeout),
    )


class CachedRerankProviderRegistry:
    def __init__(self, *, llm_settings: LlmSettings) -> None:
        self._settings = llm_settings
        self._provider: RerankProviderPort | None = None

    def resolve(self, provider: str) -> RerankProviderPort:
        if provider != "openrouter":
            raise ValueError("rerank requires OpenRouter")
        if not self._settings.openrouter_api_key_value:
            raise ProviderCredentialUnavailableError(provider)
        if self._provider is None:
            self._provider = build_miner_paid_rerank_provider(
                provider=provider, api_key=self._settings.openrouter_api_key, llm_settings=self._settings,
            )
        return self._provider

    async def aclose(self) -> None:
        if self._provider is not None:
            await self._provider.aclose()
