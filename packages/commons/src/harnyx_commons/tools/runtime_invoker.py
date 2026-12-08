"""Tool invocation dispatch shared by platform and validator."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TypeVar, cast
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from harnyx_commons.application.ports.receipt_log import ReceiptLogPort
from harnyx_commons.domain.session import ProviderCredentialSource
from harnyx_commons.domain.tool_call import ToolExecutionFacts
from harnyx_commons.errors import (
    ProviderCredentialUnavailableError,
    ToolInvocationCancelledError,
    ToolInvocationTimeoutError,
    ToolProviderError,
    ToolProviderFailureCode,
)
from harnyx_commons.json_types import JsonObject, JsonValue
from harnyx_commons.llm.cost_settlement import (
    llm_cost_settlement_order,
    normalized_provider_cost,
    settled_cost_from_metadata,
)
from harnyx_commons.llm.pricing import (
    DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST,
    MINER_TOOL_DECISION_PRICING,
    MINER_TOOL_EMBEDDING_PRICING,
    MINER_TOOL_LLM_PRICING,
    REAX_DECISION_PRICING,
    SEARCH_PRICING_PER_REFERENCEABLE_RESULT,
    EmbeddingPricing,
    price_search,
)
from harnyx_commons.llm.provider import (
    LlmProviderConfigurationError,
    LlmProviderError,
    LlmProviderPort,
    LlmRetryExhaustedError,
)
from harnyx_commons.llm.providers.openrouter_pricing import OpenRouterPricingCatalog, shared_openrouter_pricing_catalog
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.llm.schema import (
    LlmChoice,
    LlmChoiceMessage,
    LlmMessageContentPart,
    LlmMessageToolCall,
    LlmRequest,
    LlmResponse,
)
from harnyx_commons.llm.timeout import LlmAttemptTimeoutError
from harnyx_commons.llm.tool_models import (
    ALLOWED_TOOL_MODELS,
    MINER_SELECTED_LLM_PROVIDER_MODELS,
    ToolModelName,
    parse_miner_selected_llm_provider_model,
)
from harnyx_commons.platform_tool_proxy import (
    PLATFORM_TOOL_PROXY_EMBEDDING_TOOL_DEFAULT_TIMEOUT_SECONDS,
    PLATFORM_TOOL_PROXY_LLM_CHAT_DEFAULT_TIMEOUT_SECONDS,
    PLATFORM_TOOL_PROXY_SEARCH_TOOL_DEFAULT_TIMEOUT_SECONDS,
    platform_tool_proxy_provider_timeout_seconds,
)
from harnyx_commons.provider_evidence import ProviderEvidence
from harnyx_commons.tools.decision_models import MINER_SELECTED_DECISION_PROVIDER_MODELS, DecisionQueryRequest
from harnyx_commons.tools.dto import tool_payload_from_args_kwargs
from harnyx_commons.tools.embedding_models import MINER_SELECTED_EMBEDDING_PROVIDER_MODELS, EmbedTextRequest
from harnyx_commons.tools.executor import ToolInvocationContext, ToolInvocationOutput, ToolInvoker
from harnyx_commons.tools.image_redaction import ImageUrlRedactor
from harnyx_commons.tools.ports import (
    AiSearchProviderPort,
    DecisionProviderPort,
    DecisionProviderResult,
    EmbeddingProviderPort,
    FetchPageProviderPort,
    RerankProviderPort,
    RerankProviderResult,
    WebSearchProviderPort,
)
from harnyx_commons.tools.provider_billing import (
    OpenRouterAccounting,
    ProviderBillingMetadata,
    billing_evidence_payload,
    failure_billing,
    normalize_llm_timeout,
)
from harnyx_commons.tools.rerank_models import RerankRequest
from harnyx_commons.tools.search_models import (
    AiSearchProviderName,
    FetchPageRequest,
    FetchProviderName,
    SearchAiSearchRequest,
    SearchProviderName,
    SearchWebSearchRequest,
)
from harnyx_commons.tools.types import (
    MINER_TOOL_NAMES,
    TOOL_NAMES,
    SearchToolName,
    ToolInvocationTimeout,
    ToolName,
    is_embedding_tool,
    is_search_tool,
)
from harnyx_commons.tools.usage_tracker import ToolCallUsage  # noqa: F401 - compatibility
from harnyx_miner_sdk.llm import LlmInputImagePart, Timeout
from harnyx_miner_sdk.tools.llm_chat_models import LlmChatImagePart, LlmChatRequest, LlmChatTimeout, LlmChatUserMessage

MINER_SANDBOX_TOOL_NAMES: tuple[ToolName, ...] = tuple(sorted(MINER_TOOL_NAMES))
DEFAULT_TOOL_LLM_TIMEOUT_SECONDS = PLATFORM_TOOL_PROXY_LLM_CHAT_DEFAULT_TIMEOUT_SECONDS
DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS = PLATFORM_TOOL_PROXY_SEARCH_TOOL_DEFAULT_TIMEOUT_SECONDS
DEFAULT_EMBEDDING_TOOL_TIMEOUT_SECONDS = PLATFORM_TOOL_PROXY_EMBEDDING_TOOL_DEFAULT_TIMEOUT_SECONDS
TInvocationResult = TypeVar("TInvocationResult")
_BILLING_EVIDENCE = TypeAdapter(JsonObject)
_AUTHENTICATION_STATUSES_BY_PROVIDER: Mapping[str, frozenset[int]] = {
    "ai_gateway": frozenset({401}),
    "saygm": frozenset({401}),
    "cloudflare": frozenset({401, 403}),
    "chutes": frozenset({401}),
    "desearch": frozenset({403}),
    "openrouter": frozenset({401}),
    "parallel": frozenset({401}),
    "firecrawl": frozenset({401}),
    "exa": frozenset({401}),
    "tavily": frozenset({401}),
    "deepseek": frozenset({401}),
    "octen": frozenset({401, 403}),
    "epochal": frozenset({401}),
    "vertex": frozenset({401}),
    "expand": frozenset({401}),
}
WebSearchProviderResolver = Callable[
    [SearchProviderName, ToolInvocationContext | None],
    WebSearchProviderPort | Awaitable[WebSearchProviderPort],
]
FetchPageProviderResolver = Callable[
    [FetchProviderName, ToolInvocationContext | None],
    FetchPageProviderPort | Awaitable[FetchPageProviderPort],
]
AiSearchProviderResolver = Callable[
    [AiSearchProviderName, ToolInvocationContext | None],
    AiSearchProviderPort | Awaitable[AiSearchProviderPort],
]
LlmProviderResolver = Callable[
    [str, ToolInvocationContext | None],
    LlmProviderPort | Awaitable[LlmProviderPort],
]
EmbeddingProviderResolver = Callable[
    [str, ToolInvocationContext | None],
    EmbeddingProviderPort | Awaitable[EmbeddingProviderPort],
]


DecisionProviderResolver = Callable[
    [str, ToolInvocationContext | None], DecisionProviderPort | Awaitable[DecisionProviderPort]
]


RerankProviderResolver = Callable[
    [str, ToolInvocationContext | None], RerankProviderPort | Awaitable[RerankProviderPort]
]


@dataclass(frozen=True, slots=True)
class _ActualCost:
    cost_usd: float | None
    provider: str | None
    evidence: JsonObject | None = None
    reference_cost_usd: float | None = None


class _ToolingInfoInvocation(BaseModel):
    """Request payload for tooling_info tool calls."""

    model_config = ConfigDict(extra="forbid")

    timeout: ToolInvocationTimeout | None = None


class _TestToolInvocation(BaseModel):
    """Request payload for test_tool calls."""

    model_config = ConfigDict(extra="forbid")

    message: str = ""
    timeout: ToolInvocationTimeout | None = None


ImageResolver = Callable[[Sequence[UUID], ToolInvocationContext | None], Awaitable[Mapping[UUID, LlmInputImagePart]]]


def build_miner_sandbox_tool_invoker(
    receipt_log: ReceiptLogPort,
    *,
    web_search_client: WebSearchProviderPort | None = None,
    fetch_page_client: FetchPageProviderPort | None = None,
    fetch_page_provider_name: str | None = None,
    fetch_page_provider_resolver: FetchPageProviderResolver | None = None,
    platform_fetch_page_provider_resolver: FetchPageProviderResolver | None = None,
    ai_search_client: AiSearchProviderPort | None = None,
    web_search_provider_name: str | None = None,
    web_search_provider_resolver: WebSearchProviderResolver | None = None,
    ai_search_provider_resolver: AiSearchProviderResolver | None = None,
    platform_web_search_provider_resolver: WebSearchProviderResolver | None = None,
    platform_ai_search_provider_resolver: AiSearchProviderResolver | None = None,
    llm_provider: LlmProviderPort | None = None,
    llm_provider_name: str | None = None,
    llm_provider_resolver: LlmProviderResolver | None = None,
    platform_llm_provider_resolver: LlmProviderResolver | None = None,
    embedding_provider: EmbeddingProviderPort | None = None,
    embedding_provider_name: str | None = None,
    embedding_provider_resolver: EmbeddingProviderResolver | None = None,
    platform_embedding_provider_resolver: EmbeddingProviderResolver | None = None,
    decision_provider: DecisionProviderPort | None = None,
    decision_provider_resolver: DecisionProviderResolver | None = None,
    platform_decision_provider_resolver: DecisionProviderResolver | None = None,
    rerank_provider: RerankProviderPort | None = None,
    rerank_provider_resolver: RerankProviderResolver | None = None,
    platform_rerank_provider_resolver: RerankProviderResolver | None = None,
    allowed_models: tuple[ToolModelName, ...] = ALLOWED_TOOL_MODELS,
    openrouter_pricing_catalog: OpenRouterPricingCatalog | None = None,
    image_resolver: ImageResolver | None = None,
) -> RuntimeToolInvoker:
    return RuntimeToolInvoker(
        receipt_log,
        image_resolver=image_resolver,
        web_search_client=web_search_client,
        fetch_page_client=fetch_page_client,
        fetch_page_provider_name=fetch_page_provider_name,
        fetch_page_provider_resolver=fetch_page_provider_resolver,
        platform_fetch_page_provider_resolver=platform_fetch_page_provider_resolver,
        ai_search_client=ai_search_client,
        web_search_provider_name=web_search_provider_name,
        web_search_provider_resolver=web_search_provider_resolver,
        ai_search_provider_resolver=ai_search_provider_resolver,
        platform_web_search_provider_resolver=platform_web_search_provider_resolver,
        platform_ai_search_provider_resolver=platform_ai_search_provider_resolver,
        llm_provider=llm_provider,
        llm_provider_name=llm_provider_name,
        llm_provider_resolver=llm_provider_resolver,
        platform_llm_provider_resolver=platform_llm_provider_resolver,
        embedding_provider=embedding_provider,
        embedding_provider_name=embedding_provider_name,
        embedding_provider_resolver=embedding_provider_resolver,
        platform_embedding_provider_resolver=platform_embedding_provider_resolver,
        decision_provider=decision_provider,
        decision_provider_resolver=decision_provider_resolver,
        platform_decision_provider_resolver=platform_decision_provider_resolver,
        rerank_provider=rerank_provider,
        rerank_provider_resolver=rerank_provider_resolver,
        platform_rerank_provider_resolver=platform_rerank_provider_resolver,
        advertised_tool_names=MINER_SANDBOX_TOOL_NAMES,
        allowed_models=allowed_models,
        openrouter_pricing_catalog=openrouter_pricing_catalog,
    )


def effective_tool_timeout_seconds(
    tool_name: ToolName,
    *,
    args: Sequence[JsonValue],
    kwargs: Mapping[str, JsonValue],
) -> float:
    payload = tool_payload_from_args_kwargs(args, kwargs)
    if tool_name == "llm_chat":
        raw_timeout = payload.get("timeout")
        if isinstance(raw_timeout, Mapping):
            return LlmChatTimeout.model_validate(raw_timeout).total
        return _effective_timeout_from_payload(payload, default=DEFAULT_TOOL_LLM_TIMEOUT_SECONDS)
    if tool_name in {"search_web", "search_ai", "fetch_page"}:
        return _effective_timeout_from_payload(payload, default=DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS)
    if tool_name in {"embed_text", "decision_query", "rerank"}:
        return _effective_timeout_from_payload(payload, default=DEFAULT_EMBEDDING_TOOL_TIMEOUT_SECONDS)
    raise LookupError(f"tool {tool_name!r} does not have a provider timeout")


def _with_default_tool_timeout(
    tool_name: ToolName,
    *,
    args: Sequence[JsonValue],
    kwargs: Mapping[str, JsonValue],
) -> tuple[tuple[JsonValue, ...], dict[str, JsonValue]]:
    payload = tool_payload_from_args_kwargs(args, kwargs)
    if payload.get("timeout") is not None:
        return tuple(args), dict(kwargs)

    normalized_payload = dict(payload)
    normalized_payload["timeout"] = effective_tool_timeout_seconds(tool_name, args=args, kwargs=kwargs)
    if kwargs:
        return tuple(args), normalized_payload
    if args:
        return (normalized_payload, *tuple(args[1:])), {}
    return (), normalized_payload


def _effective_timeout_from_payload(payload: JsonObject, *, default: float) -> float:
    raw_timeout = payload.get("timeout")
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int | float):
        return default
    timeout = float(raw_timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        return default
    return timeout


def _provider_request_timeout_seconds(*, default: float, effective_timeout: float | None) -> float:
    if effective_timeout is None:
        return default
    return max(default, platform_tool_proxy_provider_timeout_seconds(effective_timeout))


async def _resolve_maybe_awaitable(value: TInvocationResult | Awaitable[TInvocationResult]) -> TInvocationResult:
    if inspect.isawaitable(value):
        return await value
    return value


def _credential_unavailable(provider: str) -> ToolProviderError:
    return ToolProviderError(
        "tool provider credential unavailable",
        failure_code=ToolProviderFailureCode.CREDENTIAL_UNAVAILABLE,
        provider=provider,
    )


def _typed_provider_error(exc: BaseException, *, provider: str) -> ToolProviderError:
    status = _provider_http_status(exc)
    authentication_statuses = _AUTHENTICATION_STATUSES_BY_PROVIDER.get(provider, frozenset())
    failure_code = (
        ToolProviderFailureCode.AUTHENTICATION_FAILED
        if status in authentication_statuses
        else ToolProviderFailureCode.PROVIDER_FAILED
    )
    return ToolProviderError(
        "tool provider failed",
        failure_code=failure_code,
        provider=provider,
        http_status=status,
    )


def _provider_http_status(exc: BaseException) -> int | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, httpx.HTTPStatusError):
            return current.response.status_code
        for attribute in ("status_code", "http_status", "code"):
            value = getattr(current, attribute, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        current = current.__cause__ or current.__context__
    return None


class RuntimeToolInvoker(ToolInvoker):
    """Dispatches sandbox tool invocations."""

    def __init__(
        self,
        receipt_log: ReceiptLogPort,
        *,
        web_search_client: WebSearchProviderPort | None = None,
        fetch_page_client: FetchPageProviderPort | None = None,
        fetch_page_provider_name: str | None = None,
        fetch_page_provider_resolver: FetchPageProviderResolver | None = None,
        platform_fetch_page_provider_resolver: FetchPageProviderResolver | None = None,
        ai_search_client: AiSearchProviderPort | None = None,
        web_search_provider_name: str | None = None,
        web_search_provider_resolver: WebSearchProviderResolver | None = None,
        ai_search_provider_resolver: AiSearchProviderResolver | None = None,
        platform_web_search_provider_resolver: WebSearchProviderResolver | None = None,
        platform_ai_search_provider_resolver: AiSearchProviderResolver | None = None,
        llm_provider: LlmProviderPort | None = None,
        llm_provider_name: str | None = None,
        llm_provider_resolver: LlmProviderResolver | None = None,
        platform_llm_provider_resolver: LlmProviderResolver | None = None,
        embedding_provider: EmbeddingProviderPort | None = None,
        embedding_provider_name: str | None = None,
        embedding_provider_resolver: EmbeddingProviderResolver | None = None,
        platform_embedding_provider_resolver: EmbeddingProviderResolver | None = None,
        decision_provider: DecisionProviderPort | None = None,
        decision_provider_resolver: DecisionProviderResolver | None = None,
        platform_decision_provider_resolver: DecisionProviderResolver | None = None,
        rerank_provider: RerankProviderPort | None = None,
        rerank_provider_resolver: RerankProviderResolver | None = None,
        platform_rerank_provider_resolver: RerankProviderResolver | None = None,
        advertised_tool_names: tuple[ToolName, ...] | None = None,
        allowed_models: tuple[ToolModelName, ...] = ALLOWED_TOOL_MODELS,
        openrouter_pricing_catalog: OpenRouterPricingCatalog | None = None,
        image_resolver: ImageResolver | None = None,
    ) -> None:
        self._openrouter_pricing_catalog = openrouter_pricing_catalog or shared_openrouter_pricing_catalog()
        self._image_resolver = image_resolver
        self._receipts = receipt_log
        self._logger = logging.getLogger("harnyx_commons.tools.runtime_invoker")
        self._fetch_page = fetch_page_client
        self._fetch_page_provider_name = fetch_page_provider_name
        self._fetch_page_provider_resolver = fetch_page_provider_resolver
        self._platform_fetch_page_provider_resolver = platform_fetch_page_provider_resolver
        self._web_search = web_search_client
        self._ai_search = ai_search_client
        self._web_search_provider_name = web_search_provider_name
        self._web_search_provider_resolver = web_search_provider_resolver
        self._ai_search_provider_resolver = ai_search_provider_resolver
        self._platform_web_search_provider_resolver = platform_web_search_provider_resolver
        self._platform_ai_search_provider_resolver = platform_ai_search_provider_resolver
        self._llm_provider = llm_provider
        self._llm_provider_name = llm_provider_name
        self._llm_provider_resolver = llm_provider_resolver
        self._platform_llm_provider_resolver = platform_llm_provider_resolver
        self._embedding_provider = embedding_provider
        self._embedding_provider_name = embedding_provider_name
        self._embedding_provider_resolver = embedding_provider_resolver
        self._platform_embedding_provider_resolver = platform_embedding_provider_resolver
        self._rerank_provider = rerank_provider
        self._rerank_provider_resolver = rerank_provider_resolver
        self._platform_rerank_provider_resolver = platform_rerank_provider_resolver
        self._decision_provider = decision_provider
        self._decision_provider_resolver = decision_provider_resolver
        self._platform_decision_provider_resolver = platform_decision_provider_resolver
        self._advertised_tool_names = tuple(sorted(advertised_tool_names or TOOL_NAMES))
        _ = allowed_models

    async def invoke(
        self,
        tool_name: ToolName,
        *,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        context: ToolInvocationContext | None = None,
    ) -> JsonObject | ToolInvocationOutput:
        try:
            if tool_name not in self._advertised_tool_names:
                raise LookupError(f"tool {tool_name!r} is not registered")
            if tool_name == "test_tool":
                return self._invoke_test_tool(args, kwargs)
            if tool_name == "tooling_info":
                return await self._invoke_tooling_info(args, kwargs)
            if is_search_tool(tool_name):
                args, kwargs = _with_default_tool_timeout(tool_name, args=args, kwargs=kwargs)
                return await self._dispatch_search(tool_name, args, kwargs, context=context)
            if tool_name == "rerank":
                args, kwargs = _with_default_tool_timeout(tool_name, args=args, kwargs=kwargs)
                return await self._dispatch_rerank(args, kwargs, context=context)
            if tool_name == "decision_query":
                args, kwargs = _with_default_tool_timeout(tool_name, args=args, kwargs=kwargs)
                return await self._dispatch_decision(args, kwargs, context=context)
            if is_embedding_tool(tool_name):
                args, kwargs = _with_default_tool_timeout(tool_name, args=args, kwargs=kwargs)
                return await self._dispatch_embedding(args, kwargs, context=context)
            if tool_name == "llm_chat":
                args, kwargs = _with_default_tool_timeout(tool_name, args=args, kwargs=kwargs)
                return await self._dispatch_llm(args, kwargs, context=context)
            self._log_unhandled(tool_name, args, kwargs)
            raise LookupError(f"tool {tool_name!r} is not registered")
        except ToolProviderError as exc:
            if not _uses_platform_credentials(context):
                raise
            raise ToolProviderError(
                "tool provider failed",
                failure_code=exc.failure_code,
                provider=exc.provider,
                http_status=exc.http_status,
                billing=failure_billing(tool_name, exc.billing),
            ) from None

    def _invoke_test_tool(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
    ) -> dict[str, JsonValue]:
        message: str = ""
        if args:
            message = str(args[0])
        payload = dict(kwargs)
        if "message" in kwargs:
            message = str(payload.pop("message"))

        invocation = _TestToolInvocation.model_validate({"message": message, **payload})

        self._logger.info("test_tool message: %s", invocation.message)
        return {
            "status": "ok",
            "echo": invocation.message,
        }

    async def _invoke_tooling_info(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
    ) -> JsonObject:
        if args:
            raise ValueError("tooling_info does not accept positional arguments")
        invocation = _ToolingInfoInvocation.model_validate(dict(kwargs))

        visible_tool_names = set(self._advertised_tool_names)
        pricing: dict[str, JsonValue] = {}

        if "test_tool" in visible_tool_names:
            pricing["test_tool"] = {"kind": "free"}
        if "tooling_info" in visible_tool_names:
            pricing["tooling_info"] = {"kind": "free"}

        # Search tools keep a generic static price table here. Provider-returned
        # settlement can differ, for example Parallel search has a base price.
        for tool_name, usd_per_referenceable_result in SEARCH_PRICING_PER_REFERENCEABLE_RESULT.items():
            if tool_name not in visible_tool_names:
                continue
            pricing[tool_name] = {
                "kind": "per_referenceable_result",
                "settlement_order": ["provider_returned", "static_pricing"],
                "usd_per_referenceable_result": usd_per_referenceable_result,
                "providers": {
                    "deepseek": {
                        "kind": "per_successful_nonempty_request",
                        "usd_per_request": DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST,
                    },
                }
                if tool_name in {"search_web", "fetch_page"}
                else {},
            }

        if "llm_chat" in visible_tool_names:
            pricing["llm_chat"] = {
                "kind": "per_million_tokens",
                # Retain the published legacy field; per-provider maps own current settlement rules.
                "settlement_order": ["provider_returned", "cached_provider_pricing", "static_pricing"],
                "provider_settlement_order": {
                    provider: list(llm_cost_settlement_order(provider)) for provider in MINER_TOOL_LLM_PRICING
                },
                "provider_rate_usage": {
                    provider: (
                        "budget_estimate_and_settlement_fallback"
                        if "static_pricing" in llm_cost_settlement_order(provider)
                        else "budget_estimate_only"
                    )
                    for provider in MINER_TOOL_LLM_PRICING
                },
                "provider_models": {
                    provider: {
                        model: {
                            "input_per_million": rates.input_per_million,
                            "output_per_million": rates.output_per_million,
                            "reasoning_per_million": rates.billable_reasoning_per_million,
                            **(
                                {"cached_input_per_million": rates.cached_input_per_million}
                                if rates.cached_input_per_million is not None
                                else {}
                            ),
                        }
                        for model, rates in model_pricing.items()
                    }
                    for provider, model_pricing in MINER_TOOL_LLM_PRICING.items()
                    if provider != "openrouter"
                },
            }
        if "embed_text" in visible_tool_names:
            pricing["embed_text"] = {
                "kind": "provider_specific_static",
                "settlement_order": ["static_pricing"],
                "provider_models": {
                    provider: {
                        model: _public_embedding_pricing_payload(rates) for model, rates in model_pricing.items()
                    }
                    for provider, model_pricing in MINER_TOOL_EMBEDDING_PRICING.items()
                },
            }

        if "decision_query" in visible_tool_names:
            pricing["decision_query"] = {
                "kind": "per_million_tokens",
                "settlement_order": ["provider_returned", "static_pricing"],
                "provider_models": {
                    provider: {
                        model: {
                            "input_per_million": card.input_per_million,
                            "output_per_million": card.output_per_million,
                        }
                        for model, card in cards.items()
                    }
                    for provider, cards in MINER_TOOL_DECISION_PRICING.items()
                },
            }

        if "decision_query" in visible_tool_names:
            cast(JsonObject, pricing["decision_query"]).update({
                "provider_tier_models": {"reax": {
                    tier: {model: {"input_per_million": card.input_per_million, "output_per_million": 0.0}
                           for model, card in cards.items()}
                    for tier, cards in REAX_DECISION_PRICING.items()
                }},
                "provider_rate_usage": {"reax": "conservative_budget_estimate"},
                "provider_settlement_order": {"reax": ["provider_returned", "positive_eur_published_usd_usage_rate"]},
                "routing": {"reax": "api_key_default"},
            })

        tool_names: list[JsonValue] = [str(name) for name in self._advertised_tool_names]
        allowed_provider_models: dict[str, JsonValue] = {
            provider: [str(model) for model in models]
            for provider, models in MINER_SELECTED_LLM_PROVIDER_MODELS.items()
        }

        async def discover(tool: str) -> tuple[tuple[str, ...], bool]:
            timeout = min(invocation.timeout or 2.0, 2.0)
            try:
                # Bound lock contention and the full refresh, not each HTTP operation.
                async with asyncio.timeout(timeout):
                    if tool == "rerank":
                        return await self._openrouter_pricing_catalog.rerank_models(timeout=timeout), True
                    if tool == "decision_query":
                        return await self._openrouter_pricing_catalog.decision_models(timeout=timeout), True
                    return await self._openrouter_pricing_catalog.models(timeout=timeout), True
            except (httpx.HTTPError, ValueError, TimeoutError):
                return (), False

        discovery_tools = tuple(tool for tool in ("llm_chat", "decision_query", "rerank") if tool in visible_tool_names)
        # Both catalogs share the original discovery deadline instead of adding
        # a second cold-cache wait to the tooling_info call.
        discovery = dict(
            zip(discovery_tools, await asyncio.gather(*(discover(tool) for tool in discovery_tools)), strict=True)
        )
        if "llm_chat" in visible_tool_names:
            models, discovery_available = discovery["llm_chat"]
            allowed_provider_models["openrouter"] = list(models)
            llm_pricing = cast(dict[str, JsonValue], pricing["llm_chat"])
            llm_pricing["openrouter"] = {
                "kind": "dynamic_provider_pricing",
                "reference": "maximum_provider_discount_reversal",
                "actual": "original_provider_charge",
                "discovery_available": discovery_available,
            }
            cast(dict[str, JsonValue], llm_pricing["provider_settlement_order"])["openrouter"] = ["provider_returned"]
            cast(dict[str, JsonValue], llm_pricing["provider_rate_usage"])["openrouter"] = (
                "dynamic_reference_and_actual"
            )
        allowed_decision_models: dict[str, JsonValue] = {
            provider: list(models) for provider, models in MINER_SELECTED_DECISION_PROVIDER_MODELS.items()
        }
        if "decision_query" in visible_tool_names:
            models, discovery_available = discovery["decision_query"]
            allowed_decision_models["openrouter"] = list(models)
            decision_pricing = cast(dict[str, JsonValue], pricing["decision_query"])
            cast(dict[str, JsonValue], decision_pricing["provider_models"]).pop("openrouter", None)
            decision_pricing["openrouter"] = {
                "kind": "dynamic_provider_pricing",
                "reference": "maximum_provider_discount_reversal",
                "actual": "original_provider_charge",
                "settlement_order": ["provider_returned"],
                "discovery_available": discovery_available,
            }
        allowed_rerank_models: dict[str, JsonValue] = {"openrouter": []}
        if "rerank" in visible_tool_names:
            models, discovery_available = discovery["rerank"]
            allowed_rerank_models["openrouter"] = list(models)
            pricing["rerank"] = {"openrouter": {
                "kind": "dynamic_provider_pricing",
                "reference": "maximum_provider_discount_reversal",
                "actual": "original_provider_charge",
                "settlement_order": ["provider_returned"],
                "discovery_available": discovery_available,
            }}
        return {
            "allowed_rerank_provider_models": allowed_rerank_models,
            "tool_names": tool_names,
            "allowed_llm_provider_models": allowed_provider_models,
            "allowed_embedding_provider_models": {
                provider: [str(model) for model in models]
                for provider, models in MINER_SELECTED_EMBEDDING_PROVIDER_MODELS.items()
            },
            "allowed_decision_provider_models": allowed_decision_models,
            "pricing": pricing,
        }

    def _log_unhandled(
        self,
        tool_name: ToolName | str,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
    ) -> None:
        self._logger.info(
            "unhandled tool requested",
            extra={
                "tool": tool_name,
                "tool_args": tuple(args),
                "tool_kwargs": dict(kwargs),
            },
        )

    async def _dispatch_search(
        self,
        tool_name: SearchToolName,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        payload = tool_payload_from_args_kwargs(args, kwargs)
        if tool_name == "search_web":
            request_model_web = SearchWebSearchRequest.model_validate(payload)
            web_search, provider_name = await self._resolve_web_search_provider(request_model_web.provider, context)
            response_web = await _invoke_with_optional_timeout(
                "search_web",
                request_model_web.timeout,
                lambda: web_search.search_web(request_model_web),
            )
            as_mapping = response_web.response.model_dump(exclude_none=True, mode="json")
            return _search_invocation_output(
                cast(JsonObject, as_mapping),
                tool_name=tool_name,
                billing=response_web.billing,
                provider_evidence=response_web.provider_evidence,
                request_provider=provider_name,
            )
        elif tool_name == "search_ai":
            request_ai = SearchAiSearchRequest.model_validate(payload)
            ai_search, provider_name = await self._resolve_ai_search_provider(request_ai.provider, context)
            response = await _invoke_with_optional_timeout(
                "search_ai",
                request_ai.timeout,
                lambda: ai_search.search_ai(request_ai),
            )
            as_mapping = response.response.model_dump(exclude_none=True, mode="json")
            return _search_invocation_output(
                cast(JsonObject, as_mapping),
                tool_name=tool_name,
                billing=response.billing,
                provider_evidence=response.provider_evidence,
                request_provider=provider_name,
            )
        elif tool_name == "fetch_page":
            request_page = FetchPageRequest.model_validate(payload)
            fetch_page, fetch_provider = await self._resolve_fetch_page_provider(request_page.provider, context)
            response_page = await _invoke_with_optional_timeout(
                "fetch_page",
                request_page.timeout,
                lambda: fetch_page.fetch_page(request_page),
            )
            as_mapping = response_page.response.model_dump(exclude_none=True, mode="json")
            return _search_invocation_output(
                cast(JsonObject, as_mapping),
                tool_name=tool_name,
                billing=response_page.billing,
                provider_evidence=response_page.provider_evidence,
                request_provider=fetch_provider,
            )
        raise LookupError(f"search tool '{tool_name}' is not supported")

    async def _dispatch_llm(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        if (
            self._llm_provider is None
            and self._llm_provider_resolver is None
            and self._platform_llm_provider_resolver is None
        ):
            if _uses_platform_credentials(context):
                raise _credential_unavailable(self._llm_provider_name or "llm")
            raise LookupError("llm provider is not configured")
        invocation = self._parse_invocation(args, kwargs)
        image_ids = tuple(dict.fromkeys(
            part.image_id for message in invocation.messages
            if isinstance(message, LlmChatUserMessage) and isinstance(message.content, list)
            for part in message.content if isinstance(part, LlmChatImagePart)
        ))
        images: Mapping[UUID, LlmInputImagePart] = {}
        if image_ids:
            if self._image_resolver is None:
                raise ValueError("image storage is not configured for this execution")
            images = await self._image_resolver(image_ids, context)
        redactor = ImageUrlRedactor([image.data.url for image in images.values()])
        if images and context is not None and context.on_output is not None:
            context = replace(context, on_output=redactor.wrap(context.on_output))
        try:
            output = await self._dispatch_resolved_llm(invocation, context=context, images=images)
            await redactor.finish()
        except (ToolProviderError, ToolInvocationTimeoutError, ToolInvocationCancelledError) as exc:
            if not images:
                raise
            # Preserve failure classification and settled billing, never the raw provider cause.
            billing = redactor.value(exc.billing)
            if isinstance(exc, ToolProviderError):
                raise ToolProviderError(redactor.text(str(exc)), failure_code=exc.failure_code,
                                        provider=exc.provider, http_status=exc.http_status, billing=billing) from None
            raise type(exc)(redactor.text(str(exc)), billing=billing) from None
        except Exception:
            if not images:
                raise
            raise ToolProviderError("image model invocation failed", provider=invocation.provider) from None
        return redactor.value(output) if images else output

    async def _dispatch_resolved_llm(
        self, invocation: LlmChatRequest, *, context: ToolInvocationContext | None,
        images: Mapping[UUID, LlmInputImagePart],
    ) -> ToolInvocationOutput:
        request = self._build_llm_request(invocation, context=context, images=images)
        try:
            llm_provider = await self._resolve_llm_provider(invocation.provider, context)
        except LlmProviderConfigurationError as exc:
            raise _credential_unavailable(invocation.provider) from exc

        try:
            started_at = time.perf_counter()
            llm_response = await _invoke_with_optional_timeout(
                "llm_chat",
                invocation.timeout.total if isinstance(invocation.timeout, LlmChatTimeout) else invocation.timeout,
                lambda: llm_provider.invoke(request),
            )
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        except ToolProviderError as exc:
            if (
                _uses_platform_credentials(context) or invocation.provider == "openrouter"
            ) and exc.failure_code is ToolProviderFailureCode.PROVIDER_FAILED:
                typed = _typed_provider_error(exc, provider=invocation.provider)
                if typed.http_status is not None:
                    typed.billing = exc.billing
                    raise typed from exc
            raise
        except ToolInvocationTimeoutError as exc:
            exc.billing = normalize_llm_timeout(exc.billing, provider=invocation.provider)
            raise
        except LlmProviderConfigurationError as exc:
            raise _credential_unavailable(invocation.provider) from exc
        except (LlmProviderError, LlmRetryExhaustedError) as exc:
            if isinstance(exc.__cause__, LlmAttemptTimeoutError):
                raise ToolInvocationTimeoutError(
                    str(exc.__cause__), billing=normalize_llm_timeout(None, provider=invocation.provider)
                ) from exc
            raise _typed_provider_error(exc, provider=invocation.provider) from exc
        try:
            actual_cost = _require_settled_llm_cost(llm_response)
            if actual_cost.cost_usd is not None:
                _require_actual_cost(actual_cost, tool_name="llm_chat")
        except ValueError as exc:
            raise ToolProviderError("tool provider failed") from exc
        return ToolInvocationOutput(
            public_payload=_public_llm_response_payload(llm_response),
            provider_evidence=cast(JsonObject | None, (llm_response.metadata or {}).get("_provider_evidence")),
            execution=ToolExecutionFacts(elapsed_ms=elapsed_ms, ttft_ms=_response_ttft_ms(llm_response)),
            actual_cost_usd=actual_cost.cost_usd,
            actual_cost_provider=actual_cost.provider,
            actual_cost_evidence=actual_cost.evidence,
            reference_cost_usd=actual_cost.reference_cost_usd,
        )

    async def _dispatch_embedding(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        if (
            self._embedding_provider is None
            and self._embedding_provider_resolver is None
            and self._platform_embedding_provider_resolver is None
        ):
            if _uses_platform_credentials(context):
                raise _credential_unavailable(self._embedding_provider_name or "embedding")
            raise LookupError("embedding provider is not configured")
        request = EmbedTextRequest.model_validate(tool_payload_from_args_kwargs(args, kwargs))
        embedding_provider = await self._resolve_embedding_provider(request.provider, context)
        try:
            started_at = time.perf_counter()
            response = await _invoke_with_optional_timeout(
                "embed_text",
                request.timeout,
                lambda: embedding_provider.embed_text(request),
            )
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        except ToolProviderError as exc:
            if _uses_platform_credentials(context) and exc.failure_code is ToolProviderFailureCode.PROVIDER_FAILED:
                typed = _typed_provider_error(exc, provider=request.provider)
                if typed.http_status is not None:
                    raise typed from exc
            raise
        except ToolInvocationTimeoutError:
            raise
        except Exception as exc:
            raise _typed_provider_error(exc, provider=request.provider) from exc
        actual_cost = _ActualCost(
            response.actual_cost_usd,
            response.actual_cost_provider,
            response.actual_cost_evidence,
        )
        try:
            _require_embedding_cost(actual_cost, request=request)
        except ValueError as exc:
            raise ToolProviderError("tool provider failed") from exc
        return ToolInvocationOutput(
            public_payload=cast(JsonObject, response.response.model_dump(mode="json", exclude_none=True)),
            execution=ToolExecutionFacts(elapsed_ms=elapsed_ms),
            actual_cost_usd=actual_cost.cost_usd,
            actual_cost_provider=actual_cost.provider,
            actual_cost_evidence=actual_cost.evidence,
        )

    async def _dispatch_decision(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        request = DecisionQueryRequest.model_validate(tool_payload_from_args_kwargs(args, kwargs))
        resolver = (
            self._platform_decision_provider_resolver
            if _uses_platform_credentials(context)
            else self._decision_provider_resolver
        )
        dispatched = False
        try:
            if resolver is not None:
                provider = await _resolve_maybe_awaitable(resolver(request.provider, context))
            elif not _uses_platform_credentials(context) and self._decision_provider is not None:
                provider = self._decision_provider
            elif _uses_platform_credentials(context):
                raise _credential_unavailable(request.provider)
            else:
                raise LookupError("decision provider is not configured")
            started = time.perf_counter()

            async def query() -> DecisionProviderResult:
                nonlocal dispatched
                dispatched = True
                if context is not None and context.on_provider_dispatch is not None:
                    context.on_provider_dispatch()
                return await provider.query(request)

            result = await _invoke_with_optional_timeout(
                "decision_query",
                request.timeout,
                query,
            )
        except ProviderCredentialUnavailableError as exc:
            raise _credential_unavailable(exc.provider) from exc
        except BaseException as exc:
            if request.provider != "openrouter":
                if isinstance(exc, Exception) and not isinstance(exc, (ToolProviderError, ToolInvocationTimeoutError)):
                    raise _typed_provider_error(exc, provider=request.provider) from exc
                raise
            if (
                isinstance(exc, (ToolProviderError, ToolInvocationTimeoutError, ToolInvocationCancelledError))
                and exc.billing is not None
            ):
                raise
            billing = OpenRouterAccounting(
                "attempted" if dispatched else "not_dispatched",
                None if dispatched else 0.0,
                None if dispatched else 0.0,
            ).to_billing()
            if isinstance(exc, ToolProviderError | ToolInvocationTimeoutError | ToolInvocationCancelledError):
                exc.billing = billing
                raise
            if isinstance(exc, asyncio.CancelledError):
                raise ToolInvocationCancelledError("OpenRouter decision cancelled", billing=billing) from exc
            if not isinstance(exc, Exception):
                raise
            raise ToolProviderError(str(exc), provider="openrouter", billing=billing) from exc
        cost = _ActualCost(
            result.actual_cost_usd, result.actual_cost_provider, result.actual_cost_evidence, result.reference_cost_usd
        )
        try:
            _require_actual_cost(cost, tool_name="decision_query")
        except ValueError as exc:
            raise ToolProviderError(
                "decision provider response missing settled cost",
                provider=request.provider, billing=result.billing if request.provider == "reax" else None,
            ) from exc
        return ToolInvocationOutput(
            public_payload=cast(JsonObject, result.response.model_dump(mode="json", exclude_none=True)),
            execution=ToolExecutionFacts(elapsed_ms=(time.perf_counter() - started) * 1000.0),
            actual_cost_usd=cost.cost_usd,
            actual_cost_provider=cost.provider,
            actual_cost_evidence=cost.evidence,
            reference_cost_usd=cost.reference_cost_usd,
        )

    async def _dispatch_rerank(
        self, args: Sequence[JsonValue], kwargs: Mapping[str, JsonValue], *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        request = RerankRequest.model_validate(tool_payload_from_args_kwargs(args, kwargs))
        resolver = (
            self._platform_rerank_provider_resolver
            if _uses_platform_credentials(context) else self._rerank_provider_resolver
        )
        dispatched = False
        try:
            if resolver is not None:
                provider = await _resolve_maybe_awaitable(resolver(request.provider, context))
            elif not _uses_platform_credentials(context) and self._rerank_provider is not None:
                provider = self._rerank_provider
            elif _uses_platform_credentials(context):
                raise _credential_unavailable(request.provider)
            else:
                raise LookupError("rerank provider is not configured")
            started = time.perf_counter()

            async def rerank() -> RerankProviderResult:
                nonlocal dispatched
                dispatched = True
                if context is not None and context.on_provider_dispatch is not None:
                    context.on_provider_dispatch()
                return await provider.rerank(request)

            result = await _invoke_with_optional_timeout("rerank", request.timeout, rerank)
        except ProviderCredentialUnavailableError as exc:
            raise _credential_unavailable(exc.provider) from exc
        except BaseException as exc:
            if (
                isinstance(exc, (ToolProviderError, ToolInvocationTimeoutError, ToolInvocationCancelledError))
                and exc.billing is not None
            ):
                raise
            billing = OpenRouterAccounting(
                "attempted" if dispatched else "not_dispatched",
                None if dispatched else 0.0, None if dispatched else 0.0,
            ).to_billing()
            if isinstance(exc, (ToolProviderError, ToolInvocationTimeoutError, ToolInvocationCancelledError)):
                exc.billing = billing
                raise
            if isinstance(exc, asyncio.CancelledError):
                raise ToolInvocationCancelledError("OpenRouter rerank cancelled", billing=billing) from exc
            if not isinstance(exc, Exception):
                raise
            raise ToolProviderError(str(exc), provider="openrouter", billing=billing) from exc
        billing = result.billing
        if billing.actual_cost_usd is None or billing.reference_cost_usd is None:
            raise ToolProviderError("rerank response missing settled cost", provider="openrouter", billing=billing)
        return ToolInvocationOutput(
            public_payload=cast(JsonObject, result.response.model_dump(mode="json", exclude_none=True)),
            execution=ToolExecutionFacts(elapsed_ms=(time.perf_counter() - started) * 1000.0),
            actual_cost_usd=billing.actual_cost_usd, actual_cost_provider=billing.actual_cost_provider,
            actual_cost_evidence=billing.provider_usage, reference_cost_usd=billing.reference_cost_usd,
        )

    def _parse_invocation(
        self,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
    ) -> LlmChatRequest:
        payload = tool_payload_from_args_kwargs(args, kwargs)
        invocation = LlmChatRequest.model_validate(payload)
        selection = parse_miner_selected_llm_provider_model(
            provider=invocation.provider,
            model=invocation.model,
        )
        return invocation.model_copy(
            update={
                "provider": selection.provider,
                "model": selection.model,
            }
        )

    def _require_search_provider(self, requested_provider: SearchProviderName) -> SearchProviderName:
        configured_provider = self._web_search_provider_name
        if configured_provider is None:
            raise LookupError("search provider name is not configured")
        if requested_provider != configured_provider:
            raise ValueError(
                f"requested search provider {requested_provider!r} does not match configured provider "
                f"{configured_provider!r}"
            )
        return requested_provider

    async def _resolve_web_search_provider(
        self,
        requested_provider: SearchProviderName,
        context: ToolInvocationContext | None,
    ) -> tuple[WebSearchProviderPort, SearchProviderName]:
        if _uses_platform_credentials(context):
            resolver = self._platform_web_search_provider_resolver
            if resolver is None:
                raise _credential_unavailable(requested_provider)
            try:
                provider = await _resolve_maybe_awaitable(resolver(requested_provider, context))
            except ProviderCredentialUnavailableError as exc:
                raise _credential_unavailable(exc.provider) from exc
            return provider, requested_provider
        if context is not None:
            resolver = self._web_search_provider_resolver
            if resolver is None:
                raise LookupError("miner search provider resolver is not configured")
            return await _resolve_maybe_awaitable(resolver(requested_provider, context)), requested_provider
        web_search = self._web_search
        if web_search is None:
            raise LookupError("search client is not configured")
        return web_search, self._require_search_provider(requested_provider)

    async def _resolve_fetch_page_provider(
        self,
        requested_provider: FetchProviderName,
        context: ToolInvocationContext | None,
    ) -> tuple[FetchPageProviderPort, FetchProviderName]:
        if _uses_platform_credentials(context):
            resolver = self._platform_fetch_page_provider_resolver
            if resolver is not None:
                try:
                    return await _resolve_maybe_awaitable(resolver(requested_provider, context)), requested_provider
                except ProviderCredentialUnavailableError as exc:
                    raise _credential_unavailable(exc.provider) from exc
        else:
            resolver = self._fetch_page_provider_resolver
            if resolver is not None:
                return await _resolve_maybe_awaitable(resolver(requested_provider, context)), requested_provider
            if context is None and self._fetch_page is not None:
                if requested_provider != self._fetch_page_provider_name:
                    raise ValueError("requested fetch provider does not match configured provider")
                return self._fetch_page, requested_provider
        if requested_provider != "expand":
            return await self._resolve_web_search_provider(requested_provider, context)
        if _uses_platform_credentials(context):
            raise _credential_unavailable(requested_provider)
        raise LookupError("fetch provider resolver is not configured")

    async def _resolve_ai_search_provider(
        self,
        requested_provider: AiSearchProviderName,
        context: ToolInvocationContext | None,
    ) -> tuple[AiSearchProviderPort, AiSearchProviderName]:
        if _uses_platform_credentials(context):
            resolver = self._platform_ai_search_provider_resolver
            if resolver is None:
                raise _credential_unavailable(requested_provider)
            try:
                provider = await _resolve_maybe_awaitable(resolver(requested_provider, context))
            except ProviderCredentialUnavailableError as exc:
                raise _credential_unavailable(exc.provider) from exc
            return provider, requested_provider
        if context is not None:
            resolver = self._ai_search_provider_resolver
            if resolver is None:
                raise LookupError("miner AI search provider resolver is not configured")
            return await _resolve_maybe_awaitable(resolver(requested_provider, context)), requested_provider
        ai_search = self._ai_search
        if ai_search is None:
            raise LookupError("AI search client is not configured")
        return ai_search, cast(AiSearchProviderName, self._require_search_provider(requested_provider))

    def _require_llm_provider(self, requested_provider: str) -> str:
        configured_provider = self._llm_provider_name
        if configured_provider is None:
            raise LookupError("llm provider name is not configured")
        if requested_provider != configured_provider:
            raise ValueError(
                f"requested llm provider {requested_provider!r} does not match configured provider "
                f"{configured_provider!r}"
            )
        return requested_provider

    async def _resolve_llm_provider(
        self,
        requested_provider: str,
        context: ToolInvocationContext | None,
    ) -> LlmProviderPort:
        if _uses_platform_credentials(context):
            resolver = self._platform_llm_provider_resolver
            if resolver is None:
                raise _credential_unavailable(requested_provider)
            try:
                return await _resolve_maybe_awaitable(resolver(requested_provider, context))
            except ProviderCredentialUnavailableError as exc:
                raise _credential_unavailable(exc.provider) from exc
        if context is not None:
            resolver = self._llm_provider_resolver
            if resolver is None:
                raise LookupError("miner llm provider resolver is not configured")
            try:
                return await _resolve_maybe_awaitable(resolver(requested_provider, context))
            except ProviderCredentialUnavailableError as exc:
                raise _credential_unavailable(exc.provider) from exc
        llm_provider = self._llm_provider
        if llm_provider is None:
            raise LookupError("llm provider is not configured")
        self._require_llm_provider(requested_provider)
        return llm_provider

    def _require_embedding_provider(self, requested_provider: str) -> str:
        configured_provider = self._embedding_provider_name
        if configured_provider is None:
            raise LookupError("embedding provider name is not configured")
        if requested_provider != configured_provider:
            raise ValueError(
                f"requested embedding provider {requested_provider!r} does not match configured provider "
                f"{configured_provider!r}"
            )
        return requested_provider

    async def _resolve_embedding_provider(
        self,
        requested_provider: str,
        context: ToolInvocationContext | None,
    ) -> EmbeddingProviderPort:
        if _uses_platform_credentials(context):
            resolver = self._platform_embedding_provider_resolver
            if resolver is None:
                raise _credential_unavailable(requested_provider)
            try:
                return await _resolve_maybe_awaitable(resolver(requested_provider, context))
            except ProviderCredentialUnavailableError as exc:
                raise _credential_unavailable(exc.provider) from exc
        if context is not None:
            resolver = self._embedding_provider_resolver
            if resolver is None:
                raise LookupError("miner embedding provider resolver is not configured")
            return await _resolve_maybe_awaitable(resolver(requested_provider, context))
        embedding_provider = self._embedding_provider
        if embedding_provider is None:
            raise LookupError("embedding provider is not configured")
        self._require_embedding_provider(requested_provider)
        return embedding_provider

    def _build_llm_request(
        self,
        invocation: LlmChatRequest,
        *,
        context: ToolInvocationContext | None,
        images: Mapping[UUID, LlmInputImagePart] | None = None,
    ) -> LlmRequest:
        normalized = invocation.to_tool_request(images)
        if isinstance(invocation.timeout, LlmChatTimeout):
            total = invocation.timeout.total
            prefill = invocation.timeout.prefill
            inactivity = invocation.timeout.inactivity
        else:
            total, prefill, inactivity = invocation.timeout, None, None
        provider_total = _provider_request_timeout_seconds(
            default=DEFAULT_TOOL_LLM_TIMEOUT_SECONDS,
            effective_timeout=total,
        )
        return LlmRequest(
            provider=normalized.provider,
            model=normalized.model,
            messages=normalized.messages,
            temperature=normalized.temperature,
            max_output_tokens=normalized.max_output_tokens,
            output_mode="text",
            tools=normalized.tools,
            tool_choice=normalized.tool_choice,
            parallel_tool_calls=normalized.parallel_tool_calls,
            timeout=Timeout(provider_total, prefill=prefill, inactivity=inactivity),
            thinking=normalized.thinking,
            extra=invocation.provider_extra_payload(),
            on_provider_dispatch=None if context is None else context.on_provider_dispatch,
            on_output=context.on_output if context is not None and invocation.stream else None,
            use_case="tool_runtime_invoker",
            retry_policy=RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0.0),
            include_payloads_in_observability=not images and not _uses_platform_credentials(context),
        )


def _uses_platform_credentials(context: ToolInvocationContext | None) -> bool:
    return context is not None and context.provider_credential_source is ProviderCredentialSource.PLATFORM


async def _invoke_with_optional_timeout(
    tool_name: str,
    timeout: float | None,
    operation: Callable[[], Awaitable[TInvocationResult]],
) -> TInvocationResult:
    if timeout is None:
        return await _invoke_provider_operation(operation)

    task = asyncio.ensure_future(operation())
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except asyncio.CancelledError:
        billing = await _cancel_provider_task(task)
        if billing is not None:
            raise ToolInvocationCancelledError("tool invocation cancelled", billing=billing) from None
        raise
    if task in done:
        return _task_result(task)

    billing = await _cancel_provider_task(task)
    raise ToolInvocationTimeoutError(f"{tool_name} timed out after {timeout:g} seconds", billing=billing)


async def _invoke_provider_operation(
    operation: Callable[[], Awaitable[TInvocationResult]],
) -> TInvocationResult:
    try:
        return await operation()
    except (TimeoutError, ValidationError) as exc:
        raise ToolProviderError("tool provider failed") from exc


def _task_result(task: asyncio.Task[TInvocationResult]) -> TInvocationResult:
    try:
        return task.result()
    except (TimeoutError, ValidationError) as exc:
        raise ToolProviderError("tool provider failed") from exc


async def _cancel_provider_task(task: asyncio.Task[TInvocationResult]) -> ProviderBillingMetadata | None:
    task.cancel()
    try:
        result = await task
    except (ToolInvocationCancelledError, ToolInvocationTimeoutError, ToolProviderError) as exc:
        return exc.billing
    except (asyncio.CancelledError, Exception):
        return None
    return result.billing if isinstance(result, DecisionProviderResult | RerankProviderResult) else None


def _public_embedding_pricing_payload(rates: EmbeddingPricing) -> JsonObject:
    payload: JsonObject = {}
    if rates.input_per_million is not None:
        payload["input_per_million"] = rates.input_per_million
    if rates.usd_per_second is not None:
        payload["usd_per_second"] = rates.usd_per_second
    return payload


def _public_llm_response_payload(response: LlmResponse) -> JsonObject:
    payload: JsonObject = {
        "id": response.id,
        "choices": [_public_llm_choice_payload(choice) for choice in response.choices],
        "usage": cast(JsonObject, asdict(response.usage)),
    }
    if response.finish_reason is not None:
        payload["finish_reason"] = response.finish_reason
    return payload


def _response_ttft_ms(response: LlmResponse) -> float | None:
    raw_ttft_ms = (response.metadata or {}).get("ttft_ms")
    if isinstance(raw_ttft_ms, bool) or not isinstance(raw_ttft_ms, (int, float)):
        return None
    ttft_ms = float(raw_ttft_ms)
    if ttft_ms <= 0:
        return None
    return ttft_ms


def _public_llm_choice_payload(choice: LlmChoice) -> JsonObject:
    payload: JsonObject = {
        "index": choice.index,
        "message": _public_llm_message_payload(choice.message),
    }
    if choice.finish_reason is not None:
        payload["finish_reason"] = choice.finish_reason
    return payload


def _public_llm_message_payload(message: LlmChoiceMessage) -> JsonObject:
    payload: JsonObject = {
        "role": message.role,
        "content": [_public_llm_content_part_payload(part) for part in message.content],
    }
    if message.tool_calls:
        payload["tool_calls"] = [_public_llm_tool_call_payload(call) for call in message.tool_calls]
    if message.reasoning is not None:
        payload["reasoning"] = message.reasoning
    if message.reasoning_details is not None:
        payload["reasoning_details"] = cast(JsonValue, list(message.reasoning_details))
    return payload


def _public_llm_content_part_payload(part: LlmMessageContentPart) -> JsonObject:
    payload: JsonObject = {"type": part.type}
    if part.text is not None:
        payload["text"] = part.text
    if part.data is not None:
        payload["data"] = cast(JsonObject, dict(part.data))
    return payload


def _public_llm_tool_call_payload(call: LlmMessageToolCall) -> JsonObject:
    return {
        "id": call.id,
        "type": call.type,
        "name": call.name,
        "arguments": call.arguments,
    }


def _search_invocation_output(
    public_payload: JsonObject,
    *,
    tool_name: SearchToolName,
    billing: ProviderBillingMetadata | None,
    request_provider: FetchProviderName,
    provider_evidence: ProviderEvidence | None = None,
) -> ToolInvocationOutput:
    try:
        actual_cost = _settle_search_cost(
            tool_name=tool_name,
            public_payload=public_payload,
            billing=billing,
            request_provider=request_provider,
        )
        _require_actual_cost(actual_cost, tool_name=tool_name)
    except ValueError as exc:
        raise ToolProviderError("tool provider failed") from exc
    return ToolInvocationOutput(
        public_payload=public_payload,
        provider_evidence=(
            None if provider_evidence is None else cast(JsonObject, provider_evidence.model_dump(mode="json"))
        ),
        actual_cost_usd=actual_cost.cost_usd,
        actual_cost_provider=actual_cost.provider,
        actual_cost_evidence=actual_cost.evidence,
    )


def _settle_search_cost(
    *,
    tool_name: SearchToolName,
    public_payload: JsonObject,
    billing: ProviderBillingMetadata | None,
    request_provider: FetchProviderName,
) -> _ActualCost:
    if request_provider == "deepseek":
        if (
            billing is None
            or billing.actual_cost_provider != "deepseek"
            or billing.billable_units not in {0, 1}
            or tool_name not in {"search_web", "fetch_page"}
        ):
            raise ValueError(f"{tool_name} DeepSeek success missing billable request evidence")
        return _ActualCost(
            billing.billable_units * DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST,
            "deepseek",
            {
                "settlement_source": "static_pricing",
                "provider": "deepseek",
                "usd_per_successful_request": DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST,
                "provider_billing": cast(JsonObject, billing_evidence_payload(billing) or {}),
            },
        )
    if billing is not None and billing.actual_cost_usd is not None:
        if billing.actual_cost_provider not in {"desearch", "parallel", "exa", "octen", "epochal"}:
            raise ValueError(f"{tool_name} provider-backed success missing supported provider cost evidence")
        return _ActualCost(
            billing.actual_cost_usd,
            billing.actual_cost_provider,
            {
                "settlement_source": "provider_returned",
                "provider_billing": cast(JsonObject, billing_evidence_payload(billing) or {}),
            },
        )

    provider = billing.actual_cost_provider if billing is not None else str(request_provider)
    if provider not in {"desearch", "parallel", "firecrawl", "exa", "tavily", "octen", "epochal"} and not (
        provider == "expand" and tool_name == "fetch_page"
    ):
        raise ValueError(f"{tool_name} provider-backed success missing supported provider cost evidence")
    referenceable_results = _referenceable_result_count(tool_name, public_payload)
    if referenceable_results is None:
        raise ValueError(f"{tool_name} provider-backed success missing settled cost")
    evidence: JsonObject = {
        "settlement_source": "static_pricing",
        "provider": provider,
        "referenceable_results": referenceable_results,
    }
    provider_billing = billing_evidence_payload(billing)
    if provider_billing is not None:
        evidence["provider_billing"] = provider_billing
    return _ActualCost(
        price_search(tool_name, referenceable_results=referenceable_results),
        provider,
        evidence,
    )


def _referenceable_result_count(tool_name: SearchToolName, public_payload: JsonObject) -> int | None:
    data = public_payload.get("data")
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes, bytearray)):
        return None
    url_key = "link" if tool_name == "search_web" else "url"
    count = 0
    for item in data:
        if not isinstance(item, Mapping):
            continue
        result_item = cast(Mapping[str, object], item)
        url = result_item.get(url_key)
        if isinstance(url, str) and url.strip():
            count += 1
    return count


def _require_actual_cost(actual_cost: _ActualCost, *, tool_name: str) -> None:
    if actual_cost.cost_usd is None:
        raise ValueError(f"{tool_name} provider-backed success missing actual_cost_usd")
    if isinstance(actual_cost.cost_usd, bool) or not isinstance(actual_cost.cost_usd, int | float):
        raise ValueError(f"{tool_name} provider-backed success actual_cost_usd must be numeric")
    if not math.isfinite(actual_cost.cost_usd):
        raise ValueError(f"{tool_name} provider-backed success actual_cost_usd must be finite")
    if actual_cost.cost_usd < 0.0:
        raise ValueError(f"{tool_name} provider-backed success actual_cost_usd must be non-negative")
    if actual_cost.provider is None:
        raise ValueError(f"{tool_name} provider-backed success missing actual_cost_provider")


def _require_embedding_cost(actual_cost: _ActualCost, *, request: EmbedTextRequest) -> None:
    if actual_cost.cost_usd is not None:
        _require_actual_cost(actual_cost, tool_name="embed_text")
        return
    if (
        request.provider != "openrouter"
        or actual_cost.provider != "openrouter"
        or actual_cost.evidence is None
        or actual_cost.evidence.get("settlement_source") != "unavailable"
    ):
        raise ValueError("embed_text provider-backed success missing actual_cost_usd")


def _require_settled_llm_cost(response: LlmResponse) -> _ActualCost:
    metadata = response.metadata or {}
    evidence = metadata.get("actual_cost_evidence")
    if metadata.get("actual_cost_provider") == "openrouter" and isinstance(evidence, dict) and "inference" in evidence:
        recorded_evidence = _BILLING_EVIDENCE.validate_python(evidence)
        fact = OpenRouterAccounting.from_fields(
            actual_cost_usd=normalized_provider_cost(metadata.get("actual_cost_usd"), field_name="actual_cost_usd"),
            reference_cost_usd=normalized_provider_cost(
                metadata.get("reference_cost_usd"), field_name="reference_cost_usd"
            ),
            evidence=recorded_evidence,
            llm_usage=response.usage,
        )
        if fact.reference_cost_usd is None:
            raise ValueError("llm_chat provider-backed success missing reference cost")
        if fact.actual_cost_usd is None and fact.reference_cost_source != "usage_pricing":
            raise ValueError("llm_chat unbilled success requires a usage-priced estimate")
        return _ActualCost(
            fact.actual_cost_usd, "openrouter", fact.to_evidence(recorded_evidence), fact.reference_cost_usd
        )
    settled = settled_cost_from_metadata(response.metadata or {})
    if settled is None:
        raise ValueError("llm_chat provider-backed success missing settled cost")
    return _ActualCost(settled.cost_usd, settled.provider, settled.evidence, settled.reference_cost_usd)


__all__ = [
    "ALLOWED_TOOL_MODELS",
    "DEFAULT_SEARCH_TOOL_TIMEOUT_SECONDS",
    "DEFAULT_EMBEDDING_TOOL_TIMEOUT_SECONDS",
    "DEFAULT_TOOL_LLM_TIMEOUT_SECONDS",
    "EmbeddingProviderResolver",
    "RuntimeToolInvoker",
    "MINER_SANDBOX_TOOL_NAMES",
    "build_miner_sandbox_tool_invoker",
    "effective_tool_timeout_seconds",
]
