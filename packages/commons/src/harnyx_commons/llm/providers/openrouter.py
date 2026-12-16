"""OpenRouter chat, embedding and Decision adapters."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from typing import Any, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, ValidationError

from harnyx_commons.config.llm import OpenAiCompatibleEndpointConfig
from harnyx_commons.errors import ToolInvocationCancelledError, ToolInvocationTimeoutError, ToolProviderError
from harnyx_commons.json_types import JsonObject, JsonValue
from harnyx_commons.llm.cost_settlement import normalized_provider_cost, settled_response_cost, settled_static_llm_cost
from harnyx_commons.llm.provider import (
    LlmProviderConfigurationError,
    LlmProviderError,
    LlmProviderPort,
    LlmRetryExhaustedError,
)
from harnyx_commons.llm.provider_types import OPENROUTER_PROVIDER
from harnyx_commons.llm.providers.openai_compatible import OpenAiCompatibleLlmProvider
from harnyx_commons.llm.providers.openrouter_pricing import (
    OpenRouterPricingCatalog,
    OpenRouterPricingSnapshot,
    shared_openrouter_pricing_catalog,
)
from harnyx_commons.llm.providers.openrouter_responses import OpenRouterResponsesLlmProvider
from harnyx_commons.llm.providers.thinking import resolve_request_thinking
from harnyx_commons.llm.schema import AbstractLlmRequest, LlmResponse, LlmThinkingConfig
from harnyx_commons.llm.timeout import LlmAttemptTimeoutError
from harnyx_commons.llm.tool_models import MINER_SELECTED_LLM_PROVIDER_MODELS, validate_paid_openrouter_model
from harnyx_commons.tools.provider_billing import OpenRouterAccounting, ProviderBillingMetadata, ReferenceCostSource
from harnyx_miner_sdk.tools.llm_provider_extra import OpenRouterProviderSelection

OPENROUTER_ENDPOINT_ID = "openrouter"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
logger = logging.getLogger(__name__)
OPENROUTER_NATIVE_SUPPORTED_MODELS = MINER_SELECTED_LLM_PROVIDER_MODELS[OPENROUTER_PROVIDER]
OPENROUTER_EMBEDDING_SUPPORTED_MODELS = ("qwen/qwen3-embedding-8b",)
OPENROUTER_INTERNAL_TO_NATIVE_MODEL: Mapping[str, str] = {
    "deepseek-ai/DeepSeek-V3.2-TEE": "deepseek/deepseek-v3.2",
    "deepseek-ai/DeepSeek-V4-Flash-0731-TEE": "deepseek/deepseek-v4-flash-0731",
    "zai-org/GLM-5-TEE": "z-ai/glm-5",
    "Qwen/Qwen3.6-27B-TEE": "qwen/qwen3.6-27b",
    "google/gemma-4-31B-turbo-TEE": "google/gemma-4-31b-it",
}
_OPENROUTER_INTERNAL_ALIAS_BY_LOWER: Mapping[str, tuple[str, str]] = {
    alias.lower(): (alias, native) for alias, native in OPENROUTER_INTERNAL_TO_NATIVE_MODEL.items()
}
OPENROUTER_INTERNAL_SUPPORTED_MODELS = tuple(OPENROUTER_INTERNAL_TO_NATIVE_MODEL)
OPENROUTER_SUPPORTED_MODELS = tuple(
    dict.fromkeys((*OPENROUTER_NATIVE_SUPPORTED_MODELS, *OPENROUTER_INTERNAL_SUPPORTED_MODELS, "openai/gpt-6-luna"))
)
_GEMMA4_OPENROUTER_MODEL = "google/gemma-4-31b-it"
# Empirically observed OpenRouter google/gemma-4-31b-it reasoning+structured-output failures:
# - KT: 100% rtok=0 guided-JSON reasoning suppression
# - Makora: ~18.9% fast rtok=0 reasoning dropout
# - Crusoe: 20-42% fast rtok=0 dropout and finish=length whitespace stalls
# - Friendli: finish=length whitespace stalls on json_schema
# - inferact-vllm (Inferact vLLM): 100% rtok=0 on 526/526 prod calls; base slug covers both
#   inferact-vllm/openrouter and inferact-vllm/nvfp4
_GEMMA4_STRUCTURED_REASONING_IGNORED_PROVIDERS: tuple[str, ...] = (
    "KT",
    "Crusoe",
    "Friendli",
    "Makora",
    "inferact-vllm",
)


OpenRouterChatProviderFactory = Callable[[str], tuple[OpenAiCompatibleLlmProvider, httpx.AsyncClient]]


class _MinerBillingUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    cost: Decimal | None = Field(default=None, ge=0)
    is_byok: bool | None = Field(default=None, strict=True)
    cost_details: JsonObject | None = None


class _MinerBillingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    provider: str | None = None
    usage: _MinerBillingUsage
    openrouter_metadata: JsonObject | None = None


class _MinerCostDetails(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    upstream_inference_cost: Decimal = Field(ge=0)


def _miner_openrouter_billing(
    response: LlmResponse | None,
    *,
    snapshot: OpenRouterPricingSnapshot | None,
    requested_model: str,
    allow_usage_estimate: bool = False,
) -> ProviderBillingMetadata:
    actual: float | None = None
    reference: float | None = None
    reference_source: ReferenceCostSource | None = None
    evidence: JsonObject = {"settlement_source": "unavailable", "requested_model": requested_model}
    if response is not None and response.usage is not None:
        evidence["token_usage"] = asdict(response.usage)
    if snapshot is not None:
        evidence.update(
            snapshot_model=snapshot.model,
            snapshot_time=snapshot.fetched_at,
            snapshot_source="openrouter_public_endpoints",
        )
    try:
        if response is None or snapshot is None:
            raise ValueError("no original response and pricing snapshot")
        settled = settled_response_cost(response, provider=OPENROUTER_PROVIDER, model=requested_model)
        if settled is not None and settled.evidence.get("settlement_source") == "provider_returned":
            actual = settled.cost_usd
            evidence.update(settled.evidence)
        aggregate = (response.metadata or {}).get("actual_cost_usd_total")
        if (response.metadata or {}).get("billable_response_count", 1) != 1:
            actual = normalized_provider_cost(aggregate, field_name="actual_cost_usd_total")
            raise ValueError("multiple billable responses cannot use one serving-provider discount")
        raw = _MinerBillingResponse.model_validate((response.metadata or {}).get("raw_response"))
        evidence["original_usage"] = raw.usage.model_dump(mode="json")
        if actual is None:
            if not allow_usage_estimate:
                raise ValueError("original OpenRouter billing unavailable; static estimates are not actual charges")
            reference, reference_evidence = _openrouter_usage_reference(response, raw, snapshot)
            reference_source = "usage_pricing"
        else:
            reference, reference_evidence = _openrouter_reference_cost(raw, snapshot)
            reference_source = "reported_charge"
        evidence.update(reference_evidence)
    except (ValueError, ArithmeticError) as exc:
        evidence["reference_unavailable_reason"] = str(exc)
    return OpenRouterAccounting(
        inference="attempted",
        actual_cost_usd=actual,
        reference_cost_usd=reference,
        llm_usage=None if response is None else response.usage,
        reference_cost_source=reference_source,
    ).to_billing(evidence)


def _openrouter_reference_cost(
    raw: _MinerBillingResponse, snapshot: OpenRouterPricingSnapshot
) -> tuple[float, JsonObject]:
    resolved_model, serving_provider = _openrouter_route(raw, snapshot)
    if raw.usage.cost is None:
        raise ValueError("original OpenRouter charge is missing")
    inference, separate = raw.usage.cost, Decimal(0)
    if raw.usage.is_byok is True:
        inference = _MinerCostDetails.model_validate(raw.usage.cost_details).upstream_inference_cost
        separate = raw.usage.cost
    reference, discount = snapshot.reference_cost(
        provider=serving_provider, inference=inference, separate_charge=separate
    )
    return reference, {
        "resolved_model": resolved_model,
        "upstream_provider": serving_provider,
        "maximum_discount": float(discount),
    }


def _openrouter_route(raw: _MinerBillingResponse, snapshot: OpenRouterPricingSnapshot) -> tuple[str, str]:
    resolved_model, serving_provider = raw.model, raw.provider
    if resolved_model is None or serving_provider is None:
        routing = _OpenRouterRouterMetadata.model_validate(raw.openrouter_metadata)
        selected = () if routing.endpoints is None else tuple(e for e in routing.endpoints.available if e.selected)
        providers = {e.provider.casefold() for e in selected}
        models = {e.model for e in selected if e.model is not None}
        if serving_provider is None and len(providers) == 1:
            serving_provider = selected[0].provider
        if resolved_model is None and len(models) == 1:
            resolved_model = next(iter(models))
    if not isinstance(resolved_model, str) or not isinstance(serving_provider, str):
        raise ValueError("original OpenRouter serving model/provider is missing")
    validate_paid_openrouter_model(resolved_model)
    resolved = resolved_model.split(":", 1)[0]
    if resolved not in {snapshot.model, snapshot.canonical_model} and not any(
        e.model_id.split(":", 1)[0] == resolved for e in snapshot.endpoints
    ):
        raise ValueError("resolved OpenRouter model does not match the pricing snapshot")
    return resolved_model, serving_provider


def _openrouter_usage_reference(
    response: LlmResponse, raw: _MinerBillingResponse, snapshot: OpenRouterPricingSnapshot
) -> tuple[float, JsonObject]:
    model, provider = _openrouter_route(raw, snapshot)
    usage = response.usage
    if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
        raise ValueError("OpenRouter usage-priced reference requires complete token counts")
    # Validate serving-provider membership and the same bound catalog protections.
    snapshot.reference_cost(provider=provider, inference=Decimal(0), separate_charge=Decimal(0))
    if any(
        endpoint.pricing.overrides or endpoint.pricing.request or endpoint.pricing.web_search
        for endpoint in snapshot.endpoints if endpoint.provider_name.casefold() == provider.casefold()
    ):
        raise ValueError("OpenRouter usage-priced reference does not support conditional prices or fees")
    estimate = settled_static_llm_cost(provider=OPENROUTER_PROVIDER, model=model, usage=usage)
    if estimate is None:
        raise ValueError("OpenRouter usage-priced reference has no supported token rates")
    return estimate.cost_usd, {
        **estimate.evidence, "settlement_source": "usage_pricing", "resolved_model": model,
        "upstream_provider": provider,
    }


class _OpenRouterEmbeddingDatum(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    embedding: list[float] = Field(min_length=1)
    index: int | None = None


class _OpenRouterEmbeddingUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    prompt_tokens: int | None = None
    total_tokens: int | None = None
    cost: JsonValue | None = None
    cost_details: JsonObject | None = None


class _OpenRouterEmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    data: list[_OpenRouterEmbeddingDatum] = Field(min_length=1)
    model: str
    id: str | None = None
    usage: _OpenRouterEmbeddingUsage | None = None


@dataclass(frozen=True, slots=True)
class OpenRouterEmbeddingUsage:
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    cost: JsonValue | None = None
    cost_details: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class OpenRouterEmbeddingResponse:
    vectors: tuple[tuple[float, ...], ...]
    model: str
    usage: OpenRouterEmbeddingUsage | None = None
    id: str | None = None


@dataclass(slots=True)
class OpenRouterEmbeddingClient:
    model: str
    api_key: SecretStr = field(repr=False)
    base_url: str = OPENROUTER_BASE_URL
    timeout_seconds: float = 30.0
    dimensions: int | None = None
    client: httpx.AsyncClient | None = None
    _owns_client: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        normalized_model = self.model.strip()
        if normalized_model not in OPENROUTER_EMBEDDING_SUPPORTED_MODELS:
            raise ValueError(f"OpenRouter embedding provider does not support model {self.model!r}")
        api_key_value = self.api_key.get_secret_value().strip()
        if not api_key_value:
            raise ValueError("OpenRouter API key must be provided for embeddings")
        self.model = normalized_model
        self.api_key = SecretStr(api_key_value)
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url:
            raise ValueError("OpenRouter embedding base_url must not be empty")
        if self.client is None:
            self.client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                headers={"Authorization": f"Bearer {api_key_value}"},
            )
            self._owns_client = True
        else:
            self._owns_client = False

    async def embed_many(
        self,
        texts: Sequence[str],
        *,
        extra: Mapping[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> OpenRouterEmbeddingResponse:
        normalized = tuple(text.strip() for text in texts)
        if not normalized or any(not text for text in normalized):
            raise ValueError("embedding input texts must contain non-empty strings")
        response = await self._require_client().post(
            "embeddings",
            json=self._request_body(normalized, extra=extra),
            timeout=self.timeout_seconds if timeout_seconds is None else timeout_seconds,
        )
        response.raise_for_status()
        payload = _OpenRouterEmbeddingResponse.model_validate(response.json())
        ordered = sorted(
            enumerate(payload.data),
            key=lambda item: item[1].index if item[1].index is not None else item[0],
        )
        vectors = tuple(tuple(float(value) for value in item.embedding) for _, item in ordered)
        for vector in vectors:
            if self.dimensions is not None and len(vector) != self.dimensions:
                raise RuntimeError(f"embedding dimensions mismatch: expected={self.dimensions} actual={len(vector)}")
        usage = None
        if payload.usage is not None:
            usage = OpenRouterEmbeddingUsage(
                prompt_tokens=payload.usage.prompt_tokens,
                total_tokens=payload.usage.total_tokens,
                cost=payload.usage.cost,
                cost_details=payload.usage.cost_details,
            )
        return OpenRouterEmbeddingResponse(
            vectors=vectors,
            model=payload.model,
            usage=usage,
            id=payload.id,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._require_client().aclose()

    def _request_body(self, texts: Sequence[str], *, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        input_value: str | list[str]
        if len(texts) == 1:
            input_value = texts[0]
        else:
            input_value = list(texts)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": input_value,
        }
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        if extra is not None:
            payload.update(extra)
        return payload

    def _require_client(self) -> httpx.AsyncClient:
        if self.client is None:
            raise RuntimeError("OpenRouter embedding client is not initialized")
        return self.client


class OpenRouterLlmProvider(LlmProviderPort):
    def __init__(
        self,
        *,
        openrouter_api_key: SecretStr,
        openrouter_chat_provider_factory: OpenRouterChatProviderFactory | None = None,
        additional_supported_models: Sequence[str] = (),
        pricing_catalog: OpenRouterPricingCatalog | None = None,
    ) -> None:
        self._pricing_catalog = pricing_catalog or shared_openrouter_pricing_catalog()
        self._openrouter_api_key = openrouter_api_key
        self._openrouter_chat_provider_factory = openrouter_chat_provider_factory or build_openrouter_chat_provider
        self._supported_models = frozenset(
            (*OPENROUTER_SUPPORTED_MODELS, *(model.strip() for model in additional_supported_models if model.strip()))
        )
        self._responses_provider: OpenRouterResponsesLlmProvider | None = None
        self._openrouter_provider: OpenAiCompatibleLlmProvider | None = None
        self._openrouter_client: httpx.AsyncClient | None = None

    async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
        model = request.model.strip()
        if request.use_case == "tool_runtime_invoker":
            return await self._invoke_miner(request)
        if not self._is_supported_model(model):
            raise ValueError(f"OpenRouter provider does not support model {request.model!r}")
        if model == "openai/gpt-6-luna":
            if self._responses_provider is None:
                self._responses_provider = OpenRouterResponsesLlmProvider(api_key=self._openrouter_api_key)
            # OpenRouterResponsesLlmProvider owns Responses request serialization and normalizes
            # omitted/false output_tokens_details.reasoning_tokens to 0; skip chat-only zero-reasoning logging.
            response = await self._responses_provider.invoke(request)
            return _finalize_openrouter_response(response, model=model)[0]

        openrouter_provider = self._ensure_openrouter_provider(model=model)
        outbound_request = self._openrouter_request(
            request,
            model=model,
            include_default_provider_ignore=True,
        )
        response = await openrouter_provider.invoke(outbound_request)
        finalized, routing_evidence = _finalize_openrouter_response(response, model=model)
        try:
            if _is_chat_reasoning_enabled(outbound_request.extra):
                _log_if_reasoning_zero_observed(
                    finalized,
                    request=request,
                    resolved_model=_effective_outbound_model(outbound_request.model, outbound_request.extra),
                    structured_output=_is_structured_output(request, outbound_request.extra),
                    routing_evidence=routing_evidence,
                )
        except Exception:
            # Observation logging must never discard a completed response.
            return finalized
        return finalized

    async def _invoke_miner(self, request: AbstractLlmRequest) -> LlmResponse:
        dispatched = False
        snapshot: OpenRouterPricingSnapshot | None = None
        response: LlmResponse | None = None

        def dispatch() -> None:
            nonlocal dispatched
            dispatched = True
            if request.on_provider_dispatch is not None:
                request.on_provider_dispatch()

        try:
            model = validate_paid_openrouter_model(request.model)
            if request.retry_policy is None or request.retry_policy.attempts != 1:
                raise ValueError("miner OpenRouter accounting requires one provider attempt")
            provider = self._ensure_openrouter_provider(model=model)
            selection_payload = (request.extra or {}).get("provider")
            selection = (
                None if selection_payload is None else OpenRouterProviderSelection.model_validate(selection_payload)
            )
            snapshot = await self._pricing_catalog.snapshot(
                model, provider_only=None if selection is None else selection.only
            )
            response = await provider.invoke(
                replace(self._openrouter_request(request, model=model), on_provider_dispatch=dispatch)
            )
            billing = _miner_openrouter_billing(
                response, snapshot=snapshot, requested_model=model, allow_usage_estimate=True
            )
            if billing.reference_cost_unavailable:
                raise ToolProviderError(
                    "OpenRouter regular cost unavailable", provider=OPENROUTER_PROVIDER, billing=billing
                )
            metadata = dict(response.metadata or {})
            # The canonical single-response settlement supersedes the delegate's
            # retry total, which would otherwise rewrap and hide these billing facts.
            metadata.pop("actual_cost_usd_total", None)
            metadata.update(
                actual_cost_usd=billing.actual_cost_usd,
                actual_cost_provider=OPENROUTER_PROVIDER,
                actual_cost_evidence=billing.provider_usage,
                reference_cost_usd=billing.reference_cost_usd,
                effective_provider=OPENROUTER_PROVIDER,
                effective_model=model,
            )
            return replace(response, metadata=metadata)
        except BaseException as exc:
            if isinstance(exc, (ToolProviderError, ToolInvocationTimeoutError)) and exc.billing is not None:
                raise
            # Rejected completions can still be billable; retry wrappers retain their last response.
            failed_response = getattr(exc, "response", None)
            if isinstance(failed_response, LlmResponse):
                response = failed_response
            billing = (
                _miner_openrouter_billing(response, snapshot=snapshot, requested_model=request.model)
                if dispatched or response is not None
                else OpenRouterAccounting(
                    inference="not_dispatched", actual_cost_usd=0.0, reference_cost_usd=0.0
                ).to_billing({"settlement_source": "pre_dispatch", "reason": str(exc)}, source="request_body")
            )
            if isinstance(exc, asyncio.CancelledError):
                raise ToolInvocationCancelledError("OpenRouter call cancelled", billing=billing) from exc
            if isinstance(exc, ToolInvocationTimeoutError):
                exc.billing = billing
                raise
            if isinstance(exc, (LlmProviderError, LlmRetryExhaustedError)) and isinstance(
                exc.__cause__, LlmAttemptTimeoutError
            ):
                raise ToolInvocationTimeoutError(str(exc.__cause__), billing=billing) from exc
            if not isinstance(exc, Exception):
                raise
            raise ToolProviderError(str(exc), provider=OPENROUTER_PROVIDER, billing=billing) from exc

    async def aclose(self) -> None:
        errors: list[Exception] = []
        if self._responses_provider is not None:
            try:
                await self._responses_provider.aclose()
            except Exception as exc:
                errors.append(exc)
        if self._openrouter_provider is not None:
            try:
                await self._openrouter_provider.aclose()
            except Exception as exc:
                exc.add_note("OpenRouter OpenAI-compatible delegate close failed")
                errors.append(exc)
        if self._openrouter_client is not None:
            try:
                await self._openrouter_client.aclose()
            except Exception as exc:
                exc.add_note("OpenRouter HTTP client close failed")
                errors.append(exc)
        if errors:
            raise ExceptionGroup("OpenRouter provider cleanup failed", errors)

    def _ensure_openrouter_provider(self, *, model: str) -> OpenAiCompatibleLlmProvider:
        if self._openrouter_provider is not None:
            return self._openrouter_provider
        normalized_key = self._openrouter_api_key.get_secret_value().strip()
        if not normalized_key:
            raise LlmProviderConfigurationError(
                f"OPENROUTER_API_KEY must be configured to use OpenRouter model {model}"
            )
        provider, client = self._openrouter_chat_provider_factory(normalized_key)
        self._openrouter_provider = provider
        self._openrouter_client = client
        return provider

    def _is_supported_model(self, model: str) -> bool:
        if model in self._supported_models:
            return True
        base, sep, suffix = model.partition(":")
        if sep and not suffix.strip():
            return False
        alias_entry = _OPENROUTER_INTERNAL_ALIAS_BY_LOWER.get(base.lower())
        if alias_entry is None:
            return False
        canonical_alias, _ = alias_entry
        return canonical_alias in self._supported_models

    def _openrouter_request(
        self,
        request: AbstractLlmRequest,
        *,
        model: str,
        include_default_provider_ignore: bool = False,
    ) -> AbstractLlmRequest:
        extra = dict(request.extra or {})
        thinking = resolve_request_thinking(
            request_thinking=request.thinking,
            reasoning_effort=request.reasoning_effort,
        )
        resolved_model = _resolve_openrouter_model(model)
        extra = _merge_reasoning_extra(extra, thinking)
        if include_default_provider_ignore:
            if "model" in extra and isinstance(extra["model"], str) and extra["model"].strip():
                extra["model"] = _resolve_openrouter_model(extra["model"])
            extra = _apply_default_gemma4_provider_ignore(
                extra,
                request=request,
                resolved_model=resolved_model,
            )
        return replace(
            request,
            provider=OPENROUTER_PROVIDER,
            model=resolved_model,
            extra=extra or None,
        )


def build_openrouter_chat_provider(api_key: str) -> tuple[OpenAiCompatibleLlmProvider, httpx.AsyncClient]:
    normalized_key = api_key.strip()
    if not normalized_key:
        raise LlmProviderConfigurationError("OPENROUTER_API_KEY must be configured to build OpenRouter provider")
    client = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        headers={
            "Authorization": f"Bearer {normalized_key}",
            "X-OpenRouter-Metadata": "enabled",
        },
    )
    endpoint = OpenAiCompatibleEndpointConfig.model_validate(
        {
            "id": OPENROUTER_ENDPOINT_ID,
            "base_url": OPENROUTER_BASE_URL,
            "auth": {"type": "none"},
        }
    )
    return OpenAiCompatibleLlmProvider(
        endpoint=endpoint,
        client=client,
        response_metadata_extractor=_openrouter_response_metadata,
        provider_label=OPENROUTER_PROVIDER,
    ), client


class _OpenRouterEndpointMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    provider: str
    model: str | None = None
    selected: bool = False


class _OpenRouterEndpointsMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    available: list[_OpenRouterEndpointMetadata] = Field(default_factory=list)


class _OpenRouterRouterMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    endpoints: _OpenRouterEndpointsMetadata | None = None


class _OpenRouterResponseIdentity(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    id: str | None = None


def _openrouter_response_metadata(payload: Mapping[str, Any]) -> JsonObject | None:
    metadata: JsonObject = {}
    router_metadata = payload.get("openrouter_metadata")
    if isinstance(router_metadata, Mapping):
        metadata["openrouter_metadata"] = dict(router_metadata)
    for key in ("model", "provider"):
        if isinstance(payload.get(key), str):
            metadata[key] = payload[key]
    return metadata or None


def _openrouter_routing_evidence(raw_response: object) -> JsonObject:
    if not isinstance(raw_response, Mapping):
        return {}
    response_payload = cast(Mapping[str, object], raw_response)

    try:
        provider_request_id = _OpenRouterResponseIdentity.model_validate(response_payload).id
    except ValidationError:
        logger.warning("OpenRouter response identity is malformed")
        provider_request_id = None

    evidence: JsonObject = {}
    if provider_request_id is not None:
        evidence["provider_request_id"] = provider_request_id

    raw_router_metadata = response_payload.get("openrouter_metadata")
    if raw_router_metadata is None:
        return evidence
    try:
        router_metadata = _OpenRouterRouterMetadata.model_validate(raw_router_metadata)
    except ValidationError:
        logger.warning(
            "OpenRouter router metadata is malformed",
            extra={"provider_request_id": provider_request_id},
        )
        return evidence

    selected_endpoint = None
    if router_metadata.endpoints is not None:
        selected_endpoint = next(
            (endpoint for endpoint in router_metadata.endpoints.available if endpoint.selected),
            None,
        )
    if selected_endpoint is None:
        return evidence
    evidence["upstream_provider"] = selected_endpoint.provider
    if selected_endpoint.model is not None:
        evidence["upstream_model"] = selected_endpoint.model
    return evidence


def _merge_reasoning_extra(
    request_extra: Mapping[str, Any] | None,
    thinking: LlmThinkingConfig | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(request_extra or {})
    request_reasoning = merged.get("reasoning")
    if request_reasoning is not None and not isinstance(request_reasoning, Mapping):
        raise ValueError("OpenRouter request extra.reasoning must be an object")
    reasoning = _reasoning_payload(thinking)
    if reasoning is None:
        return merged
    merged_reasoning = dict(request_reasoning or {})
    merged_reasoning.update(reasoning)
    merged["reasoning"] = merged_reasoning
    return merged


def _reasoning_payload(thinking: LlmThinkingConfig | None) -> dict[str, Any] | None:
    if thinking is None:
        return None
    if not thinking.enabled:
        return {"effort": "none"}
    payload: dict[str, Any] = {"enabled": True}
    if thinking.effort is not None:
        payload["effort"] = thinking.effort
    if thinking.budget is not None:
        payload["max_tokens"] = thinking.budget
    return payload


def _finalize_openrouter_response(
    response: LlmResponse,
    *,
    model: str,
) -> tuple[LlmResponse, JsonObject]:
    metadata = dict(response.metadata or {})
    metadata["effective_provider"] = OPENROUTER_PROVIDER
    metadata["effective_model"] = model
    routing_evidence = _openrouter_routing_evidence(metadata.get("raw_response"))
    cost_evidence = metadata.get("actual_cost_evidence")
    if routing_evidence and isinstance(cost_evidence, Mapping):
        metadata["actual_cost_evidence"] = {**cost_evidence, **routing_evidence}
    return replace(response, metadata=metadata), routing_evidence


def _resolve_openrouter_model(model: str) -> str:
    stripped = model.strip()
    base, sep, suffix = stripped.partition(":")
    alias_entry = _OPENROUTER_INTERNAL_ALIAS_BY_LOWER.get(base.lower())
    if alias_entry is None:
        return stripped
    _, native_base = alias_entry
    return f"{native_base}{sep}{suffix}" if sep else native_base


def _effective_outbound_model(resolved_model: str, extra: Mapping[str, Any] | None) -> str | None:
    if extra is not None and "model" in extra:
        override = extra["model"]
        if isinstance(override, str) and override.strip():
            return _resolve_openrouter_model(override)
        return None
    return resolved_model


def _is_gemma4_model(resolved_model: str | None) -> bool:
    if resolved_model is None:
        return False
    return resolved_model.strip().split(":", 1)[0].lower() == _GEMMA4_OPENROUTER_MODEL


def _is_chat_reasoning_enabled(outbound_extra: Mapping[str, Any] | None) -> bool:
    if not outbound_extra:
        return False
    raw_reasoning = outbound_extra.get("reasoning")
    if isinstance(raw_reasoning, Mapping):
        if raw_reasoning.get("enabled") is False:
            return False
        effort = raw_reasoning.get("effort")
        if isinstance(effort, str):
            normalized_effort = effort.strip().lower()
            if normalized_effort == "none":
                return False
            if normalized_effort:
                return True
        if raw_reasoning.get("enabled") is True:
            return True
        max_tokens = raw_reasoning.get("max_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
            return True

    if outbound_extra.get("include_reasoning") is True:
        return True

    raw_effort = outbound_extra.get("reasoning_effort")
    if isinstance(raw_effort, str):
        normalized_raw_effort = raw_effort.strip().lower()
        if normalized_raw_effort == "none":
            return False
        if normalized_raw_effort:
            return True

    return False


def _is_structured_output(
    request: AbstractLlmRequest,
    extra: Mapping[str, Any] | None,
) -> bool:
    if extra is not None and "response_format" in extra:
        response_format = extra.get("response_format")
        if isinstance(response_format, Mapping):
            rf_type = response_format.get("type")
            return isinstance(rf_type, str) and rf_type.strip().lower() in {"json_schema", "json_object"}
        return False
    return request.output_mode in {"structured", "json_object"}


def _exact_base_provider_slug(entry: str) -> str | None:
    normalized = entry.strip().lower()
    if not normalized or "/" in normalized:
        return None
    return normalized


def _apply_default_gemma4_provider_ignore(
    request_extra: Mapping[str, Any],
    *,
    request: AbstractLlmRequest,
    resolved_model: str,
) -> dict[str, Any]:
    merged = dict(request_extra)
    effective_model = _effective_outbound_model(resolved_model, merged)
    if (
        not _is_gemma4_model(effective_model)
        or not _is_chat_reasoning_enabled(merged)
        or not _is_structured_output(request, merged)
    ):
        return merged

    raw_provider = merged.get("provider")
    if raw_provider is not None and not isinstance(raw_provider, Mapping):
        return merged

    provider_cfg: dict[str, Any] = dict(raw_provider) if isinstance(raw_provider, Mapping) else {}
    raw_only = provider_cfg.get("only")
    if isinstance(raw_only, Sequence) and not isinstance(raw_only, (str, bytes)) and len(raw_only) > 0:
        return merged

    raw_ignore = provider_cfg.get("ignore")
    if raw_ignore is not None and (isinstance(raw_ignore, (str, bytes)) or not isinstance(raw_ignore, Sequence)):
        return merged

    merged_ignore: list[Any] = list(raw_ignore) if raw_ignore is not None else []
    seen_base_slugs = {
        slug
        for item in merged_ignore
        if isinstance(item, str) and (slug := _exact_base_provider_slug(item)) is not None
    }
    for default_provider in _GEMMA4_STRUCTURED_REASONING_IGNORED_PROVIDERS:
        slug = default_provider.lower()
        if slug not in seen_base_slugs:
            seen_base_slugs.add(slug)
            merged_ignore.append(default_provider)

    provider_cfg["ignore"] = merged_ignore
    merged["provider"] = provider_cfg
    return merged


def _has_reasoning_text(response: LlmResponse) -> bool:
    for choice in response.choices:
        message = choice.message
        if isinstance(message.reasoning, str) and message.reasoning.strip():
            return True
        for detail in message.reasoning_details or ():
            if not isinstance(detail, Mapping):
                continue
            if detail.get("type") == "reasoning.encrypted":
                continue
            for key in ("text", "summary"):
                value = detail.get(key)
                if isinstance(value, str) and value.strip():
                    return True
    return False


def _extract_upstream_provider(
    response: LlmResponse,
    *,
    routing_evidence: Mapping[str, object],
) -> str | None:
    metadata = response.metadata or {}
    candidates: list[object] = [
        routing_evidence.get("upstream_provider"),
        metadata.get("provider"),
    ]
    raw_response = metadata.get("raw_response")
    if isinstance(raw_response, Mapping):
        candidates.append(cast(Mapping[str, object], raw_response).get("provider"))
    cost_evidence = metadata.get("actual_cost_evidence")
    if isinstance(cost_evidence, Mapping):
        candidates.append(cast(Mapping[str, object], cost_evidence).get("upstream_provider"))
    for candidate in candidates:
        if isinstance(candidate, str) and (normalized := candidate.strip()):
            return normalized
    return None


def _log_if_reasoning_zero_observed(
    response: LlmResponse,
    *,
    request: AbstractLlmRequest,
    resolved_model: str | None,
    structured_output: bool,
    routing_evidence: Mapping[str, object],
) -> None:
    usage = response.usage
    reasoning_tokens = usage.reasoning_tokens if usage is not None else None
    if isinstance(reasoning_tokens, bool) or not isinstance(reasoning_tokens, int) or reasoning_tokens != 0:
        return
    if _has_reasoning_text(response):
        return
    logger.warning(
        "openrouter.reasoning_zero_observed",
        extra={
            "data": {
                "model": resolved_model,
                "upstream_provider": _extract_upstream_provider(response, routing_evidence=routing_evidence),
                "use_case": request.use_case,
                "output_mode": request.output_mode,
                "structured_output": structured_output,
                "reasoning_tokens": 0,
                "completion_tokens": usage.completion_tokens if usage is not None else None,
                "prompt_tokens": usage.prompt_tokens if usage is not None else None,
            }
        },
    )


__all__ = [
    "OPENROUTER_BASE_URL",
    "OPENROUTER_EMBEDDING_SUPPORTED_MODELS",
    "OPENROUTER_ENDPOINT_ID",
    "OPENROUTER_INTERNAL_SUPPORTED_MODELS",
    "OPENROUTER_INTERNAL_TO_NATIVE_MODEL",
    "OPENROUTER_NATIVE_SUPPORTED_MODELS",
    "OPENROUTER_SUPPORTED_MODELS",
    "OpenRouterEmbeddingClient",
    "OpenRouterEmbeddingResponse",
    "OpenRouterEmbeddingUsage",
    "OpenRouterLlmProvider",
    "build_openrouter_chat_provider",
]


@dataclass(frozen=True, slots=True)
class OpenRouterDecisionResponse:
    raw_payload: JsonObject


@dataclass(slots=True)
class OpenRouterDecisionClient:
    model: str
    api_key: SecretStr = field(repr=False)
    base_url: str = "https://openrouter.ai/api/alpha"
    timeout_seconds: float = 120.0
    client: httpx.AsyncClient | None = None
    _owns_client: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.api_key.get_secret_value().strip():
            raise ValueError("OpenRouter API key must be provided for decisions")
        if self.client is None:
            self.client = httpx.AsyncClient(
                base_url=self.base_url.rstrip("/") + "/",
                headers={"Authorization": f"Bearer {self.api_key.get_secret_value().strip()}"},
                timeout=self.timeout_seconds,
            )
            self._owns_client = True

    async def query(
        self,
        state: JsonValue,
        questions: JsonObject,
        *,
        timeout_seconds: float | None = None,
    ) -> OpenRouterDecisionResponse:
        native_questions: JsonObject = {}
        for key, question in questions.items():
            if not isinstance(question, dict):
                raise ValueError("decision question must be an object")
            native_questions[key] = {
                **question,
                "type": "noul" if question.get("type") == "boolean" else question.get("type"),
            }
        assert self.client is not None
        response = await self.client.post(
            "decisions",
            headers={"Authorization": f"Bearer {self.api_key.get_secret_value().strip()}"},
            json={"model": self.model, "state": state, "questions": native_questions},
            timeout=self.timeout_seconds if timeout_seconds is None else timeout_seconds,
        )
        response.raise_for_status()
        return OpenRouterDecisionResponse(TypeAdapter(JsonObject).validate_python(response.json()))

    async def aclose(self) -> None:
        if self._owns_client:
            assert self.client is not None
            await self.client.aclose()


@dataclass(slots=True)
class OpenRouterRerankClient:
    """Single-attempt native transport; the adapter settles billing before validating output."""

    model: str
    api_key: SecretStr = field(repr=False)
    timeout_seconds: float = 120.0
    client: httpx.AsyncClient | None = None
    _owns_client: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        validate_paid_openrouter_model(self.model)
        key = self.api_key.get_secret_value().strip()
        if not key:
            raise ValueError("OpenRouter API key must be provided for reranking")
        if self.client is None:
            self.client = httpx.AsyncClient(
                base_url=OPENROUTER_BASE_URL.rstrip("/") + "/",
                headers={"Authorization": f"Bearer {key}"},
                timeout=self.timeout_seconds,
            )
            self._owns_client = True

    async def rerank(
        self, *, query: str, documents: Sequence[str], top_n: int | None,
        extra: Mapping[str, Any] | None = None, timeout_seconds: float | None = None,
    ) -> httpx.Response:
        payload: dict[str, Any] = {"model": self.model, "query": query, "documents": list(documents)}
        if top_n is not None:
            payload["top_n"] = top_n
        if extra is not None:
            payload.update(extra)
        assert self.client is not None
        return await self.client.post(
            "rerank", json=payload,
            timeout=self.timeout_seconds if timeout_seconds is None else timeout_seconds,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            assert self.client is not None
            await self.client.aclose()
