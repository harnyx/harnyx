"""Pricing helpers for validator tool budgeting and generation accounting.

LLM prices here are reference rates for budgeting miner tool calls. Model rates
follow the configured reference provider for each canonical tool model. Product
generation uses separate provider/model pricing in this module.
External benchmarking scripts use their own pricing
(`apps/platform/scripts/miner_task_benchmark.py`) and must not import generation
pricing as a replacement for benchmark-specific rates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal, cast

from harnyx_commons.json_types import JsonObject
from harnyx_commons.llm.provider_types import (
    AI_GATEWAY_PROVIDER,
    CHUTES_PROVIDER,
    OPENROUTER_PROVIDER,
    SAYGM_PROVIDER,
    VERTEX_PROVIDER,
)
from harnyx_commons.llm.providers.vertex.anthropic import is_claude_model, normalize_claude_model
from harnyx_commons.llm.schema import LlmUsage, extract_vertex_gemini_model_id
from harnyx_commons.llm.tool_models import (
    MinerSelectedLlmProviderName,
    ToolModelName,
)
from harnyx_commons.tools.decision_models import DecisionProviderName, DecisionUsage
from harnyx_commons.tools.embedding_models import (
    QWEN3_CHUTES_EMBEDDING_MODEL,
    QWEN3_OPENROUTER_EMBEDDING_MODEL,
    EmbeddingProviderName,
)
from harnyx_commons.tools.types import SearchToolName

DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST = 0.00075

# Per-referenceable-result rates for search tools, keyed by tool name.
SEARCH_PRICING_PER_REFERENCEABLE_RESULT: dict[SearchToolName, float] = {
    "search_web": 0.0001,
    "search_ai": 0.0004,
    "fetch_page": 0.0005,
}

PARALLEL_SEARCH_BASE_RESULTS = 10
PARALLEL_SEARCH_BASE_COST_USD = 0.005
PARALLEL_SEARCH_TURBO_BASE_COST_USD = 0.001
PARALLEL_SEARCH_ADDITIONAL_RESULT_COST_USD = 0.001
PARALLEL_EXTRACT_URL_COST_USD = 0.001
# Octen Pay-As-You-Go API rates, verified 2026-12-04: https://docs.octen.ai/overview/pricing.md
OCTEN_SEARCH_FAST_COST_USD = 0.001
OCTEN_SEARCH_PREMIER_COST_USD = 0.00375
OCTEN_SEARCH_FULL_CONTENT_EXTRA_COST_USD = 0.0005
OCTEN_EXTRACT_STANDARD_URL_COST_USD = 0.001
OCTEN_EXTRACT_ADVANCED_URL_COST_USD = 0.0025
# Epochal Pay-As-You-Go API rates, verified 2026-12-08: https://docs.epochal.com/docs/get-started/pricing.md
EPOCHAL_SEARCH_BASE_RESULTS = 10
EPOCHAL_SEARCH_BASE_COST_USD = 0.005
EPOCHAL_SEARCH_ADDITIONAL_RESULT_COST_USD = 0.001
EPOCHAL_FETCH_URL_COST_USD = 0.001
VERTEX_GROUNDED_PER_1K = 35.0
VERTEX_GEMINI3_GROUNDED_PER_1K = 14.0
VERTEX_CLAUDE_WEB_SEARCH_PER_1K = 10.0
OPENAI_WEB_SEARCH_PER_1K = 10.0


@dataclass(frozen=True)
class EmbeddingPricing:
    input_per_million: float | None = None
    usd_per_second: float | None = None


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: float
    output_per_million: float
    reasoning_per_million: float
    cached_input_per_million: float | None = None
    cache_write_per_million: float | None = None

    @property
    def billable_reasoning_per_million(self) -> float:
        if self.reasoning_per_million != 0.0:
            return self.reasoning_per_million
        return self.output_per_million


# Reference rates keyed by canonical model id.
MODEL_PRICING: Mapping[ToolModelName, ModelPricing] = {
    "openai/gpt-oss-20b": ModelPricing(0.03, 0.14, 0.0),
    "openai/gpt-oss-120b": ModelPricing(0.039, 0.18, 0.0),
    "deepseek-ai/DeepSeek-V3.2-TEE": ModelPricing(0.28, 0.42, 0.0),
    "zai-org/GLM-5-TEE": ModelPricing(0.95, 2.55, 0.0),
    "Qwen/Qwen3.6-27B-TEE": ModelPricing(0.50, 2.00, 0.0),
    "google/gemma-4-31B-turbo-TEE": ModelPricing(0.13, 0.38, 0.0),
}

STATIC_LLM_PRICING: Mapping[str, ModelPricing] = {
    **MODEL_PRICING,
    "openai/gpt-oss-20b-TEE": MODEL_PRICING["openai/gpt-oss-20b"],
    "openai/gpt-oss-120b-TEE": MODEL_PRICING["openai/gpt-oss-120b"],
    "deepseek-ai/DeepSeek-V4-Flash-0731-TEE": ModelPricing(0.14, 0.28, 0.0),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ModelPricing(0.30, 1.20, 0.0),
    "deepseek-ai/DeepSeek-V4-Pro-0813": ModelPricing(0.85, 2.65, 0.0),
    "google/gemma-4-26B-A4B-it-TEE": ModelPricing(0.045, 0.165, 0.0),
    "Qwen/Qwen4-35B-A3B-TEE": ModelPricing(0.039, 0.29, 0.0),
    "Qwen/Qwen4-Max": ModelPricing(1.50, 4.50, 0.0),
    "moonshotai/Kimi-K2.5-TEE": ModelPricing(0.44, 2.00, 0.0),
    "moonshotai/Kimi-K2.6-TEE": ModelPricing(0.66, 3.50, 0.0),
    "moonshotai/Kimi-K3-TEE": ModelPricing(1.85, 9.50, 0.0),
    "zai-org/GLM-5.1-TEE": ModelPricing(0.85, 2.75, 0.0),
    "zai-org/GLM-5.3": ModelPricing(1.225, 3.85, 0.0),
}

MINER_TOOL_LLM_PRICING: Mapping[MinerSelectedLlmProviderName, Mapping[str, ModelPricing]] = {
    # Workers AI published token rates, verified 2026-10-22.
    # https://developers.cloudflare.com/workers-ai/platform/pricing/
    "cloudflare": {
        "@cf/openai/gpt-oss-20b": ModelPricing(0.2, 0.3, 0.0),
        "@cf/openai/gpt-oss-120b": ModelPricing(0.35, 0.75, 0.0),
        "@cf/qwen/qwen3.8-27b": ModelPricing(0.45, 3.2, 0.0, cached_input_per_million=0.05),
        "@cf/zai-org/glm-5.2": ModelPricing(1.4, 4.4, 0.0, cached_input_per_million=0.26),
        "@cf/zai-org/glm-5.3-flash": ModelPricing(0.15, 0.5, 0.0, cached_input_per_million=0.03),
        "@cf/moonshotai/kimi-k2.6": ModelPricing(0.95, 4.0, 0.0, cached_input_per_million=0.16),
        "@cf/deepseek-ai/deepseek-v4.1-flash-1017": ModelPricing(0.3, 1.2, 0.0, cached_input_per_million=0.006),
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast": ModelPricing(0.293, 2.253, 0.0),
        "@cf/google/gemma-4-26b-a4b-it": ModelPricing(0.1, 0.3, 0.0),
    },
    CHUTES_PROVIDER: {
        "deepseek-ai/DeepSeek-V3.2-TEE": ModelPricing(1.00, 1.00, 0.0),
        "moonshotai/Kimi-K2.6-TEE": ModelPricing(0.66, 3.50, 0.0),
        "Qwen/Qwen3.6-27B-TEE": ModelPricing(0.30, 2.00, 0.0),
        "Qwen/Qwen3.8-27B-TEE": ModelPricing(0.40, 3.00, 0.0),
        "google/gemma-4-31B-turbo-TEE": ModelPricing(0.12, 0.37, 0.0),
        "zai-org/GLM-5.2-TEE": ModelPricing(1.40, 4.40, 0.0),
        "Qwen/Qwen3.5-397B-A17B-TEE": ModelPricing(0.45, 3.00, 0.0),
    },
    OPENROUTER_PROVIDER: {
        # Verified 2026-10-19: https://openrouter.ai/api/v1/models
        "stepfun/step-5-preview": ModelPricing(1.0, 2.7, 0.0, cached_input_per_million=0.1),
        "openai/gpt-oss-20b": ModelPricing(0.03, 0.14, 0.0),
        "openai/gpt-oss-120b": ModelPricing(0.037, 0.17, 0.0),
        "deepseek/deepseek-v3.2": ModelPricing(0.269, 0.40, 0.0),
        "z-ai/glm-5": ModelPricing(0.95, 2.55, 0.0),
        "qwen/qwen3.6-27b": ModelPricing(0.30, 2.00, 0.0),
        "qwen/qwen3.8-27b": ModelPricing(0.45, 3.20, 0.0),
        "google/gemma-4-31b-it": ModelPricing(0.14, 0.40, 0.0),
        "deepseek/deepseek-v4-flash": ModelPricing(0.14, 0.28, 0.0),
        "deepseek/deepseek-v4-flash-0731": ModelPricing(0.09, 0.18, 0.0),
        "deepseek/deepseek-v4.1-flash": ModelPricing(0.30, 1.20, 0.0),
        "deepseek/deepseek-v4.1-flash-1017": ModelPricing(0.15, 0.60, 0.0),
        "deepseek/deepseek-v4-pro": ModelPricing(0.435, 0.87, 0.0),
        "z-ai/glm-5.2": ModelPricing(0.8008, 2.5168, 0.0),
        "z-ai/glm-5.3-flash": ModelPricing(0.075, 0.25, 0.0),
        "thinkingmachines/inkling": ModelPricing(1.00, 4.05, 0.0),
        "qwen/qwen3.5-397b-a17b": ModelPricing(0.39, 2.34, 0.0),
        "meta/muse-glimmer-30b": ModelPricing(0.35, 1.50, 0.0),
        "meta/muse-spark-open": ModelPricing(1.25, 4.25, 0.0, cached_input_per_million=0.15),
        "tencent/hy4-preview": ModelPricing(0.834, 2.501, 0.0),
        "xiaomi/mimo-v2.6-flash": ModelPricing(0.14, 0.28, 0.0),
        "xiaomi/mimo-v2.6-pro": ModelPricing(0.435, 0.87, 0.0),
        "xiaomi/mimo-v2.6-pro-ultraspeed": ModelPricing(4.35, 8.70, 0.0),
    },
    # SayGM retail ceilings, verified 2026-10-13: https://api.saygm.com/v1/models
    # Budget estimates only; settlement uses the provider-returned charge.
    SAYGM_PROVIDER: {
        "deepseek-v3.2-tee": ModelPricing(1, 1, 0.0),
        "deepseek-v4-flash-0731": ModelPricing(0.44, 1.32, 0.0),
        "deepseek-v4-flash-0731-tee": ModelPricing(0.44, 1.32, 0.0),
        "deepseek-v4.1-flash": ModelPricing(0.3, 1.2, 0.0),
        "deepseek-v4.1-flash-tee": ModelPricing(0.3, 1.2, 0.0),
        "gemma-4-31b-turbo-tee": ModelPricing(0.12, 0.37, 0.0),
        "glm-5.2": ModelPricing(1.4, 4.4, 0.0),
        "glm-5.2-tee": ModelPricing(1.4, 4.4, 0.0),
        "glm-5.3-flash": ModelPricing(0.15, 0.5, 0.0),
        "glm-5.3-flash-tee": ModelPricing(0.15, 0.5, 0.0),
        "gpt-oss-20b": ModelPricing(0.07, 0.3, 0.0),
        "kimi-k2.6-tee": ModelPricing(0.5, 2.85, 0.0),
        "mimo-v2.6-pro-ultraspeed": ModelPricing(4.35, 8.7, 0.0),
        "mimo-v2.6-pro-ultraspeed-tee": ModelPricing(4.35, 8.7, 0.0),
        "qwen3.5-397b-a17b-tee": ModelPricing(0.45, 3, 0.0),
        "qwen3.6-27b-tee": ModelPricing(0.3, 2, 0.0),
        "qwen3.8-27b": ModelPricing(0.5, 3, 0.0),
    },
    AI_GATEWAY_PROVIDER: {
        "thinkingmachines/inkling": ModelPricing(1.00, 4.05, 0.0),
        "zai/glm-5.2-fast": ModelPricing(2.10, 6.60, 0.0),
        "zai/glm-5.3-flash": ModelPricing(0.15, 0.50, 0.0),
        "openai/gpt-oss-20b": ModelPricing(0.05, 0.20, 0.0),
        "zai/glm-4.7": ModelPricing(0.60, 2.20, 0.0),
        "google/gemma-4-31b-it": ModelPricing(0.14, 0.40, 0.0),
        "openai/gpt-oss-120b": ModelPricing(0.10, 0.50, 0.0),
        "minimax/minimax-m2.7": ModelPricing(0.30, 1.20, 0.0),
        "zai/glm-4.7-flash": ModelPricing(0.07, 0.40, 0.0),
        "deepseek/deepseek-v4-flash": ModelPricing(0.14, 0.28, 0.0),
        "deepseek/deepseek-v4-flash-0731": ModelPricing(0.13, 0.26, 0.0),
        "deepseek/deepseek-v4.1-flash": ModelPricing(0.15, 0.60, 0.0),
        "deepseek/deepseek-v4.1-flash-1017": ModelPricing(0.075, 0.30, 0.0),
        "deepseek/deepseek-v4-pro": ModelPricing(0.435, 0.87, 0.0),
        "meta/muse-glimmer-30b": ModelPricing(0.35, 1.50, 0.0),
        "meta/muse-spark-open": ModelPricing(1.25, 4.25, 0.0, cached_input_per_million=0.15),
        "alibaba/qwen3.8-27b": ModelPricing(0.10, 0.40, 0.0),
        "tencent/hy4-preview": ModelPricing(0.834, 2.501, 0.0),
        "xiaomi/mimo-v2.6-flash": ModelPricing(0.14, 0.28, 0.0),
        "xiaomi/mimo-v2.6-pro": ModelPricing(0.435, 0.87, 0.0),
        "xiaomi/mimo-v2.6-pro-ultraspeed": ModelPricing(4.35, 8.70, 0.0),
    },
}

MINER_TOOL_EMBEDDING_PRICING: Mapping[EmbeddingProviderName, Mapping[str, EmbeddingPricing]] = {
    "chutes": {
        QWEN3_CHUTES_EMBEDDING_MODEL: EmbeddingPricing(usd_per_second=0.0005),
    },
    "openrouter": {
        QWEN3_OPENROUTER_EMBEDDING_MODEL: EmbeddingPricing(input_per_million=0.01),
    },
}

GENERATION_MODEL_PRICING: Mapping[str, ModelPricing] = {
    # Standard processing, verified 2026-10-03: https://developers.openai.com/api/docs/pricing
    "openai:gpt-6-luna": ModelPricing(0.10, 0.50, 0.0, 0.01, 0.125),
    "openai:gpt-6.1-terra": ModelPricing(1.00, 5.00, 0.0, 0.05),
    "openrouter:openai/gpt-oss-20b": ModelPricing(0.03, 0.14, 0.0),
    "openrouter:openai/gpt-oss-120b": ModelPricing(0.039, 0.18, 0.0),
    # Historical/accounting prices only; Vertex runtime rejects Gemini models earlier than 3.
    "vertex:gemini-2.5-pro": ModelPricing(1.25, 10.0, 0.0),
    "vertex:gemini-2.5-flash": ModelPricing(0.30, 2.50, 0.0),
    "vertex:gemini-2.5-flash-lite": ModelPricing(0.10, 0.40, 0.0),
    "vertex:gemini-3-pro-preview": ModelPricing(2.0, 12.0, 0.0),
    "vertex:gemini-3.1-pro-preview": ModelPricing(2.0, 12.0, 0.0, 0.20),
    # Standard global endpoint. Introductory Flash rates expire 2026-12-31.
    # Verified 2026-10-03: https://cloud.google.com/vertex-ai/generative-ai/pricing
    "vertex:gemini-3.8-flash": ModelPricing(0.75, 3.75, 0.0, 0.075),
    "vertex:gemini-3.1-flash-lite": ModelPricing(0.25, 1.50, 0.0),
    "vertex:claude-opus-4-5": ModelPricing(5.50, 27.50, 0.0),
    "vertex:claude-sonnet-4-5": ModelPricing(3.30, 16.50, 0.0),
    "vertex:claude-haiku-4-5": ModelPricing(1.10, 5.50, 0.0),
    "anthropic:sonnet-4.5": ModelPricing(3.0, 15.0, 0.0),
    "anthropic:haiku-4.5": ModelPricing(1.0, 5.0, 0.0),
    "gpt-5": ModelPricing(1.25, 10.0, 0.0),
    "gpt-5.1": ModelPricing(1.25, 10.0, 0.0),
    "gpt-5-pro": ModelPricing(15.0, 120.0, 0.0),
    "gpt-5-mini": ModelPricing(0.25, 2.0, 0.0),
    "gpt-5-nano": ModelPricing(0.05, 0.4, 0.0),
    "gemini-2.5-pro": ModelPricing(1.25, 10.0, 0.0),
    "gemini-2.5-flash": ModelPricing(0.30, 2.50, 0.0),
    "gemini-3-pro-preview": ModelPricing(2.0, 12.0, 0.0),
    "gemini-3.1-pro-preview": ModelPricing(2.0, 12.0, 0.0, 0.20),
    "gemini-3.1-flash-lite": ModelPricing(0.25, 1.50, 0.0),
    "claude-opus-4-5": ModelPricing(5.50, 27.50, 0.0),
    "claude-sonnet-4-5": ModelPricing(3.30, 16.50, 0.0),
    "claude-haiku-4-5": ModelPricing(1.10, 5.50, 0.0),
    "sonnet-4.5": ModelPricing(3.0, 15.0, 0.0),
    "haiku-4.5": ModelPricing(1.0, 5.0, 0.0),
}

GENERATION_LONG_CONTEXT_PRICING: Mapping[str, tuple[int, ModelPricing]] = {
    "openai:gpt-6-luna": (272_000, ModelPricing(0.20, 0.75, 0.0, 0.02, 0.25)),
    "vertex:gemini-3.1-pro-preview": (200_000, ModelPricing(4.0, 18.0, 0.0, 0.40)),
}


def price_llm(model: ToolModelName, usage: LlmUsage) -> float:
    """Return USD cost for a single LLM call using reference pricing."""
    pricing = MODEL_PRICING[model]
    return _price_tokens(pricing, usage)


def price_miner_llm(provider: str, model: str, usage: LlmUsage) -> float:
    """Return USD cost for a miner-selected provider/model LLM call."""
    if provider not in MINER_TOOL_LLM_PRICING:
        raise KeyError(provider)
    pricing_by_model = MINER_TOOL_LLM_PRICING[cast(MinerSelectedLlmProviderName, provider)]
    pricing = pricing_by_model[model]
    return _price_tokens(pricing, usage)


def price_static_llm_model(model: str, usage: LlmUsage) -> float | None:
    """Return USD cost for a configured static LLM model, if available."""
    pricing = STATIC_LLM_PRICING.get(model)
    if pricing is None:
        return None
    return _price_tokens(pricing, usage)


def pricing_key(provider: str, model: str) -> str:
    """Return the normalized generation pricing key for a provider/model route."""
    provider_key = provider.strip().lower()
    model_raw = _normalized_generation_model(provider=provider, model=model)
    model_base = model_raw.split("@", 1)[0]
    return f"{provider_key}:{model_base}"


def lookup_pricing(
    provider: str, model: str, *, prompt_tokens: int = 0, pricing_date: date | None = None
) -> ModelPricing | None:
    """Return generation pricing for an arbitrary provider/model route."""
    key = pricing_key(provider, model)
    long_context = GENERATION_LONG_CONTEXT_PRICING.get(key)
    if long_context is not None and prompt_tokens > long_context[0]:
        return long_context[1]
    if key == "vertex:gemini-3.8-flash" and (pricing_date or datetime.now(UTC).date()) >= date(2027, 1, 1):
        return ModelPricing(1.50, 7.50, 0.0, 0.15)
    pricing = GENERATION_MODEL_PRICING.get(key)
    if pricing is not None:
        return pricing
    return GENERATION_MODEL_PRICING.get(_normalized_generation_model(provider=provider, model=model))


def grounded_cost_usd(*, provider: str, model: str, web_search_calls: int) -> float:
    """Return provider-billed grounding/search cost for generation LLM calls."""
    if web_search_calls <= 0:
        return 0.0
    provider_key = provider.strip().lower()
    if provider_key == "openai":
        return (float(web_search_calls) * OPENAI_WEB_SEARCH_PER_1K) / 1000.0
    if provider_key != VERTEX_PROVIDER:
        return 0.0

    model_name = _normalized_generation_model(provider=provider, model=model)
    if model_name.startswith("gemini-3"):
        return (float(web_search_calls) * VERTEX_GEMINI3_GROUNDED_PER_1K) / 1000.0
    if model_name.startswith("claude-"):
        return (float(web_search_calls) * VERTEX_CLAUDE_WEB_SEARCH_PER_1K) / 1000.0
    return (float(web_search_calls) * VERTEX_GROUNDED_PER_1K) / 1000.0


def generation_usage_cost_breakdown(
    usage: LlmUsage, *, provider: str, model: str, pricing_date: date | None = None
) -> JsonObject:
    """Return reference-cost details for a generation LLM call."""
    pricing = lookup_pricing(provider, model, prompt_tokens=usage.prompt_tokens or 0, pricing_date=pricing_date)

    prompt_tokens = float(usage.prompt_tokens or 0)
    prompt_cached_tokens = float(usage.prompt_cached_tokens or 0)
    prompt_cache_write_tokens = float(usage.prompt_cache_write_tokens or 0)
    completion_tokens = float(usage.completion_tokens or 0)
    reasoning_tokens = float(usage.reasoning_tokens or 0)
    total_tokens = float(usage.total_tokens or 0)
    web_search_calls = int(usage.web_search_calls or 0)

    grounded_cost = grounded_cost_usd(provider=provider, model=model, web_search_calls=web_search_calls)
    base_result: JsonObject = {
        "provider": provider,
        "model": model,
        "pricing_key": pricing_key(provider, model),
        "prompt_tokens": prompt_tokens,
        "prompt_cached_tokens": prompt_cached_tokens,
        "prompt_cache_write_tokens": prompt_cache_write_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "web_search_calls": float(web_search_calls),
        "usd_cost_grounded": grounded_cost,
    }
    if pricing is None:
        return {
            **base_result,
            "pricing_missing": True,
            "usd_cost_input": 0.0,
            "usd_cost_output": 0.0,
            "usd_cost_reasoning": 0.0,
            "usd_cost": grounded_cost,
        }

    cost_input = _price_input_tokens(pricing, usage)
    # OpenAI output_tokens already includes reasoning; Gemini candidates_token_count does not.
    if provider.strip().lower() == "openai":
        completion_tokens = max(completion_tokens - reasoning_tokens, 0.0)
    cost_output = (completion_tokens / 1_000_000) * pricing.output_per_million
    cost_reasoning = (reasoning_tokens / 1_000_000) * pricing.billable_reasoning_per_million
    return {
        **base_result,
        "pricing_missing": False,
        "usd_cost_input": cost_input,
        "usd_cost_output": cost_output,
        "usd_cost_reasoning": cost_reasoning,
        "usd_cost": cost_input + cost_output + cost_reasoning + grounded_cost,
    }


def _price_tokens(pricing: ModelPricing, usage: LlmUsage) -> float:
    """Return USD cost for token usage under the supplied per-model rates."""

    completion_tokens = float(usage.completion_tokens or 0)
    reasoning_tokens = float(usage.reasoning_tokens or 0)

    cost_input = _price_input_tokens(pricing, usage)
    cost_output = (completion_tokens / 1_000_000) * pricing.output_per_million
    cost_reasoning = (reasoning_tokens / 1_000_000) * pricing.billable_reasoning_per_million
    return cost_input + cost_output + cost_reasoning


def _price_input_tokens(pricing: ModelPricing, usage: LlmUsage) -> float:
    prompt_tokens = float(usage.prompt_tokens or 0)
    cached_tokens = float(usage.prompt_cached_tokens or 0)
    cache_write_tokens = float(usage.prompt_cache_write_tokens or 0)
    if cached_tokens < 0 or cache_write_tokens < 0 or cached_tokens + cache_write_tokens > prompt_tokens:
        raise ValueError("Cached input and cache writes must be disjoint subsets of prompt tokens")
    cached_rate = pricing.cached_input_per_million
    write_rate = pricing.cache_write_per_million
    return (
        (prompt_tokens - cached_tokens - cache_write_tokens) * pricing.input_per_million
        + cached_tokens * (cached_rate if cached_rate is not None else pricing.input_per_million)
        + cache_write_tokens * (write_rate if write_rate is not None else pricing.input_per_million)
    ) / 1_000_000


def _normalized_generation_model(*, provider: str, model: str) -> str:
    normalized_provider = provider.strip().lower()
    trimmed_model = model.strip()
    if normalized_provider == VERTEX_PROVIDER and is_claude_model(trimmed_model):
        return normalize_claude_model(trimmed_model).lower()
    if normalized_provider == VERTEX_PROVIDER:
        normalized_gemini = extract_vertex_gemini_model_id(trimmed_model)
        if normalized_gemini is not None:
            return normalized_gemini
    return trimmed_model.lower()


def price_search(tool_name: SearchToolName, *, referenceable_results: int) -> float:
    """Return USD cost for a search call based on referenceable result count."""
    if referenceable_results < 0:
        raise ValueError("referenceable_results must be non-negative")
    return float(referenceable_results) * SEARCH_PRICING_PER_REFERENCEABLE_RESULT[tool_name]


def price_embedding(
    provider: EmbeddingProviderName,
    model: str,
    *,
    input_tokens: int | None = None,
    elapsed_seconds: float | None = None,
) -> float:
    """Return USD cost for a miner embedding call under provider-specific static pricing."""
    pricing = MINER_TOOL_EMBEDDING_PRICING[provider][model]
    if pricing.input_per_million is not None:
        if input_tokens is None:
            raise ValueError("input_tokens must be provided for input-token embedding pricing")
        if input_tokens < 0:
            raise ValueError("input_tokens must be non-negative")
        return (float(input_tokens) / 1_000_000) * pricing.input_per_million
    if pricing.usd_per_second is not None:
        if elapsed_seconds is None:
            raise ValueError("elapsed_seconds must be provided for elapsed-time embedding pricing")
        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be non-negative")
        return elapsed_seconds * pricing.usd_per_second
    raise ValueError(f"embedding pricing is not configured for provider={provider!r} model={model!r}")


def price_parallel_search(
    *,
    billable_results: int,
    mode: Literal["turbo", "basic", "advanced"] | None = None,
) -> float:
    """Return provider-billed USD cost for one Parallel Search request."""
    if billable_results < 0:
        raise ValueError("billable_results must be non-negative")
    base_cost_usd = PARALLEL_SEARCH_TURBO_BASE_COST_USD if mode == "turbo" else PARALLEL_SEARCH_BASE_COST_USD
    extra_results = max(0, billable_results - PARALLEL_SEARCH_BASE_RESULTS)
    return base_cost_usd + (float(extra_results) * PARALLEL_SEARCH_ADDITIONAL_RESULT_COST_USD)


def price_parallel_extract(*, url_count: int) -> float:
    """Return provider-billed USD cost for one Parallel Extract request."""
    if url_count < 0:
        raise ValueError("url_count must be non-negative")
    return float(url_count) * PARALLEL_EXTRACT_URL_COST_USD


def price_octen_search(
    *,
    mode: Literal["fast", "dynamic", "premier"],
    num_search_queries: int = 1,
    full_content_extra_count: int = 0,
) -> float:
    """Return PAYG USD cost for one Octen Web Search or Web Search Premier request."""
    if num_search_queries < 0:
        raise ValueError("num_search_queries must be non-negative")
    if full_content_extra_count < 0:
        raise ValueError("full_content_extra_count must be non-negative")
    query_rate = OCTEN_SEARCH_PREMIER_COST_USD if mode == "premier" else OCTEN_SEARCH_FAST_COST_USD
    return (float(num_search_queries) * query_rate) + (
        float(full_content_extra_count) * OCTEN_SEARCH_FULL_CONTENT_EXTRA_COST_USD
    )


def price_octen_extract(*, standard_urls: int = 0, advanced_urls: int = 0) -> float:
    """Return PAYG USD cost for one Octen Extract request."""
    if standard_urls < 0:
        raise ValueError("standard_urls must be non-negative")
    if advanced_urls < 0:
        raise ValueError("advanced_urls must be non-negative")
    return (float(standard_urls) * OCTEN_EXTRACT_STANDARD_URL_COST_USD) + (
        float(advanced_urls) * OCTEN_EXTRACT_ADVANCED_URL_COST_USD
    )


def price_epochal_search(*, billable_results: int) -> float:
    """Return PAYG USD cost for one successful (HTTP 2xx) Epochal Live Search request."""
    if billable_results < 0:
        raise ValueError("billable_results must be non-negative")
    extra_results = max(0, billable_results - EPOCHAL_SEARCH_BASE_RESULTS)
    return EPOCHAL_SEARCH_BASE_COST_USD + (float(extra_results) * EPOCHAL_SEARCH_ADDITIONAL_RESULT_COST_USD)


def price_epochal_fetch(*, url_count: int = 1) -> float:
    """Return PAYG USD cost for one successful (HTTP 2xx) Epochal Live Fetch request."""
    if url_count < 0:
        raise ValueError("url_count must be non-negative")
    return float(url_count) * EPOCHAL_FETCH_URL_COST_USD


__all__ = [
    "DEEPSEEK_SEARCH_USD_PER_SUCCESSFUL_REQUEST",
    "EPOCHAL_FETCH_URL_COST_USD",
    "EPOCHAL_SEARCH_ADDITIONAL_RESULT_COST_USD",
    "EPOCHAL_SEARCH_BASE_COST_USD",
    "EPOCHAL_SEARCH_BASE_RESULTS",
    "OCTEN_EXTRACT_ADVANCED_URL_COST_USD",
    "OCTEN_EXTRACT_STANDARD_URL_COST_USD",
    "OCTEN_SEARCH_FAST_COST_USD",
    "OCTEN_SEARCH_FULL_CONTENT_EXTRA_COST_USD",
    "OCTEN_SEARCH_PREMIER_COST_USD",
    "PARALLEL_EXTRACT_URL_COST_USD",
    "PARALLEL_SEARCH_ADDITIONAL_RESULT_COST_USD",
    "PARALLEL_SEARCH_BASE_COST_USD",
    "PARALLEL_SEARCH_BASE_RESULTS",
    "PARALLEL_SEARCH_TURBO_BASE_COST_USD",
    "GENERATION_MODEL_PRICING",
    "VERTEX_CLAUDE_WEB_SEARCH_PER_1K",
    "VERTEX_GEMINI3_GROUNDED_PER_1K",
    "VERTEX_GROUNDED_PER_1K",
    "generation_usage_cost_breakdown",
    "grounded_cost_usd",
    "lookup_pricing",
    "price_epochal_fetch",
    "price_epochal_search",
    "price_llm",
    "price_miner_llm",
    "price_octen_extract",
    "price_octen_search",
    "price_parallel_extract",
    "price_parallel_search",
    "price_search",
    "pricing_key",
    "MODEL_PRICING",
    "EmbeddingPricing",
    "MINER_TOOL_EMBEDDING_PRICING",
    "MINER_TOOL_LLM_PRICING",
    "SEARCH_PRICING_PER_REFERENCEABLE_RESULT",
    "STATIC_LLM_PRICING",
    "ModelPricing",
    "price_embedding",
    "price_static_llm_model",
]

# REAX list tariffs in USD per million input tokens (2026-10-27).
# EUR accounts use these as accounting amounts, not currency conversion.
REAX_DECISION_PRICING: Mapping[str, Mapping[str, ModelPricing]] = {
    "eu": {"s1-fast-2": ModelPricing(0.021, 0.0, 0.0), "s1-pro-3": ModelPricing(0.084, 0.0, 0.0)},
    "global": {"s1-fast-2": ModelPricing(0.019, 0.0, 0.0), "s1-pro-3": ModelPricing(0.080, 0.0, 0.0)},
}


# Published OpenRouter decision rates, USD per million tokens (2026-10-06).
MINER_TOOL_DECISION_PRICING: Mapping[DecisionProviderName, Mapping[str, ModelPricing]] = {
    # Before the key's tier is known these are conservative budget estimates only.
    "reax": REAX_DECISION_PRICING["eu"],
    # TypeSafe published input-only rate; accounting amount, not net invoice settlement.
    "jev": {"jev-1.13.0": ModelPricing(0.042, 0.0, 0.0)},
    "openrouter": {
        "cloudflare/clef-flash": ModelPricing(0.09, 0.0, 0.0),
        "cloudflare/clef": ModelPricing(0.24, 0.0, 0.0),
        "jaredpalmer/kev-4b": ModelPricing(0.042, 0.0, 0.0),
        # Published model pages, verified 2026-10-19.
        "nace-ai/drex-v2.0": ModelPricing(0.06, 0.0, 0.0),
        "respan/span-02": ModelPricing(0.01, 0.0, 0.0),
    },
    "ai_gateway": {},
    "cloudflare": {
        "@cf/cloudflare/clef-flash": ModelPricing(0.038, 0.0, 0.0),
        "@cf/cloudflare/clef": ModelPricing(0.24, 0.0, 0.0),
        "@cf/cloudflare/clef-omni": ModelPricing(0.15, 0.0, 0.0),
        "@cf/cloudflare/clairic": ModelPricing(0.1, 0.0, 0.0),
    },
}


def price_decision(provider: DecisionProviderName, model: str, usage: DecisionUsage) -> float | None:
    card = MINER_TOOL_DECISION_PRICING[provider].get(model)
    if card is None or usage.input_tokens is None or usage.output_tokens is None:
        return None
    return (usage.input_tokens * card.input_per_million + usage.output_tokens * card.output_per_million) / 1_000_000


def price_reax_decision(model: str, tier: str, usage: DecisionUsage) -> float | None:
    card = REAX_DECISION_PRICING.get(tier, {}).get(model)
    if card is None or usage.input_tokens is None:
        return None
    return usage.input_tokens * card.input_per_million / 1_000_000
