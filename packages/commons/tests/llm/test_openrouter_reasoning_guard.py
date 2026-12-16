"""Unit and HTTP-boundary tests for Option 1 OpenRouter Gemma 4 blacklist and warning log."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, SecretStr

from harnyx_commons.config.llm import OpenAiCompatibleEndpointConfig
from harnyx_commons.llm.provider import LlmProviderError, LlmRetryExhaustedError
from harnyx_commons.llm.provider_types import OPENROUTER_PROVIDER
from harnyx_commons.llm.providers import openrouter_responses
from harnyx_commons.llm.providers.openai_compatible import OpenAiCompatibleLlmProvider
from harnyx_commons.llm.providers.openrouter import (
    OPENROUTER_BASE_URL,
    OPENROUTER_ENDPOINT_ID,
    OpenRouterLlmProvider,
    _openrouter_response_metadata,
)
from harnyx_commons.llm.providers.openrouter_pricing import OpenRouterPricingCatalog
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.llm.schema import (
    LlmChoice,
    LlmChoiceMessage,
    LlmMessage,
    LlmMessageContentPart,
    LlmRequest,
    LlmResponse,
    LlmThinkingConfig,
    LlmUsage,
)

pytestmark = pytest.mark.anyio("asyncio")

_EXPECTED_DEFAULT_IGNORE = ["KT", "Crusoe", "Friendli", "Makora", "inferact-vllm"]


class _StructuredPreference(BaseModel):
    preferred_position: Literal["first", "second"]


class _FailingWarningHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        del record
        raise OSError("simulated logging sink failure")


def _sse_response(
    request: httpx.Request,
    *,
    resp_id: str = "gen-1",
    upstream_provider: str | None = "NextBit",
    include_provider_field: bool = True,
    include_router_metadata: bool = True,
    content: str = '{"preferred_position":"second"}',
    reasoning: str | None = "Verified answer against evidence.",
    reasoning_details: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 12,
    reasoning_tokens: int | bool | None = 150,
    include_completion_tokens_details: bool = False,
    cost: float | None = 0.0005,
    model: str = "google/gemma-4-31b-it",
) -> httpx.Response:
    frames: list[dict[str, Any]] = []
    if reasoning is not None or reasoning_details is not None:
        delta: dict[str, Any] = {}
        if reasoning is not None:
            delta["reasoning"] = reasoning
        if reasoning_details is not None:
            delta["reasoning_details"] = reasoning_details
        frame: dict[str, Any] = {"id": resp_id, "choices": [{"index": 0, "delta": delta}]}
        if include_provider_field and upstream_provider is not None:
            frame["provider"] = upstream_provider
        frames.append(frame)

    content_frame: dict[str, Any] = {
        "id": resp_id,
        "choices": [{"index": 0, "delta": {"content": content}}],
    }
    if include_provider_field and upstream_provider is not None:
        content_frame["provider"] = upstream_provider
    frames.append(content_frame)

    numeric_rtok = (
        reasoning_tokens
        if isinstance(reasoning_tokens, int) and not isinstance(reasoning_tokens, bool)
        else 0
    )
    raw_completion_tokens = completion_tokens + numeric_rtok
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": raw_completion_tokens,
        "total_tokens": prompt_tokens + raw_completion_tokens,
    }
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    elif include_completion_tokens_details:
        usage["completion_tokens_details"] = {}
    if cost is not None:
        usage["cost"] = cost

    final_frame: dict[str, Any] = {
        "id": resp_id,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": usage,
    }
    if include_provider_field and upstream_provider is not None:
        final_frame["provider"] = upstream_provider
    if include_router_metadata and upstream_provider is not None:
        final_frame["openrouter_metadata"] = {
            "endpoints": {
                "available": [
                    {"provider": upstream_provider, "model": model, "selected": True},
                ]
            }
        }
    frames.append(final_frame)
    sse = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, text=sse, request=request, headers={"content-type": "text/event-stream"})


def _build_provider(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    additional_supported_models: Sequence[str] = (),
    pricing_catalog: OpenRouterPricingCatalog | None = None,
) -> OpenRouterLlmProvider:
    client = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        headers={"Authorization": "Bearer test-key", "X-OpenRouter-Metadata": "enabled"},
        transport=httpx.MockTransport(handler),
    )
    endpoint = OpenAiCompatibleEndpointConfig.model_validate(
        {"id": OPENROUTER_ENDPOINT_ID, "base_url": OPENROUTER_BASE_URL, "auth": {"type": "none"}}
    )
    delegate = OpenAiCompatibleLlmProvider(
        endpoint=endpoint,
        client=client,
        response_metadata_extractor=_openrouter_response_metadata,
        provider_label=OPENROUTER_PROVIDER,
    )
    return OpenRouterLlmProvider(
        openrouter_api_key=SecretStr("test-key"),
        openrouter_chat_provider_factory=lambda _: (delegate, client),
        additional_supported_models=additional_supported_models,
        pricing_catalog=pricing_catalog,
    )


def _request(
    *,
    model: str = "google/gemma-4-31b-it",
    output_mode: Literal["text", "json_object", "structured"] = "structured",
    output_schema: type[BaseModel] | None = _StructuredPreference,
    reasoning_effort: str | None = "high",
    thinking: LlmThinkingConfig | None = None,
    extra: dict[str, Any] | None = None,
    use_case: str | None = "miner_task_pairwise_judge",
    retry_policy: RetryPolicy | None = None,
) -> LlmRequest:
    return LlmRequest(
        provider=OPENROUTER_PROVIDER,
        model=model,
        messages=(
            LlmMessage(
                role="user",
                content=(LlmMessageContentPart.input_text("Choose first or second."),),
            ),
        ),
        temperature=None,
        max_output_tokens=2048,
        output_mode=output_mode,
        output_schema=output_schema if output_mode == "structured" else None,
        reasoning_effort=reasoning_effort,
        thinking=thinking,
        extra=extra,
        use_case=use_case,
        retry_policy=retry_policy or RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0.0),
    )


def _miner_pricing_catalog(model: str = "google/gemma-4-31b-it") -> OpenRouterPricingCatalog:
    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("endpoints"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": model,
                        "endpoints": [
                            {
                                "provider_name": "KT",
                                "tag": "kt",
                                "model_id": model,
                                "pricing": {"prompt": "0.0000001", "completion": "0.00000034", "discount": 0.0},
                            }
                        ],
                    }
                },
            )
        return httpx.Response(200, json={"data": [{"id": model}]})

    return OpenRouterPricingCatalog(transport=httpx.MockTransport(serve))


# --- 1. Preventative Gemma 4 provider.ignore Injection & Alias Resolution (P2 #6) ---


@pytest.mark.parametrize(
    ("model", "additional_models", "expected_wire_model"),
    [
        ("google/gemma-4-31b-it", (), "google/gemma-4-31b-it"),
        ("google/gemma-4-31B-turbo-TEE", (), "google/gemma-4-31b-it"),
        ("google/gemma-4-31b-turbo-tee", (), "google/gemma-4-31b-it"),
        ("google/gemma-4-31B-turbo-TEE:nitro", (), "google/gemma-4-31b-it:nitro"),
        ("google/gemma-4-31b-turbo-tee:floor", (), "google/gemma-4-31b-it:floor"),
        ("google/gemma-4-31b-it:floor", ("google/gemma-4-31b-it:floor",), "google/gemma-4-31b-it:floor"),
        ("google/gemma-4-31b-it:nitro", ("google/gemma-4-31b-it:nitro",), "google/gemma-4-31b-it:nitro"),
        ("Google/Gemma-4-31B-IT:online", ("Google/Gemma-4-31B-IT:online",), "Google/Gemma-4-31B-IT:online"),
    ],
)
async def test_gemma4_blacklist_matches_native_alias_case_and_route_suffixes(
    model: str,
    additional_models: tuple[str, ...],
    expected_wire_model: str,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler, additional_supported_models=additional_models)
    try:
        await provider.invoke(_request(model=model))
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["model"] == expected_wire_model
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}
    # ModelRun and NextBit remain allowed; OpenRouter default load balancing must remain untouched.
    ignored_lower = {entry.lower() for entry in bodies[0]["provider"]["ignore"]}
    assert "modelrun" not in ignored_lower
    assert "nextbit" not in ignored_lower
    for forbidden_key in ("order", "only", "sort", "allow_fallbacks"):
        assert forbidden_key not in bodies[0]["provider"]


@pytest.mark.parametrize(
    ("use_case", "model"),
    [
        ("miner_task_fast_correctness_judge", "google/gemma-4-31B-turbo-TEE"),
        ("miner_task_pairwise_judge", "google/gemma-4-31B-turbo-TEE"),
        ("miner_task_similarity_judge", "google/gemma-4-31B-turbo-TEE"),
        ("competitor_comparison_fast_f1", "google/gemma-4-31B-turbo-TEE"),
        ("competitor_comparison_neutral_preference", "google/gemma-4-31b-it"),
    ],
)
async def test_gemma4_blacklist_applies_across_non_miner_scoring_and_similarity_use_cases(
    use_case: str,
    model: str,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(model=model, use_case=use_case))
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["model"] == "google/gemma-4-31b-it"
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}
    ignored_lower = {entry.lower() for entry in bodies[0]["provider"]["ignore"]}
    assert "inferact-vllm" in ignored_lower
    assert "modelrun" not in ignored_lower
    assert "nextbit" not in ignored_lower


@pytest.mark.parametrize(
    "unsupported_model",
    [
        "unknown/model",
        "unknown/model:nitro",
        "google/gemma-4-31B-turbo-TEE:",
        "google/gemma-4-31B-turbo-TEE:   ",
    ],
)
async def test_default_admission_still_rejects_unknown_models_and_empty_suffixes(
    unsupported_model: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _sse_response(request)

    provider = _build_provider(handler)
    try:
        with pytest.raises(ValueError, match="does not support model"):
            await provider.invoke(_request(model=unsupported_model))
    finally:
        await provider.aclose()

    assert calls == 0


async def test_restricted_supported_models_rejects_removed_internal_alias() -> None:
    dispatched: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler)
    provider._supported_models = provider._supported_models - {"google/gemma-4-31B-turbo-TEE"}
    try:
        for removed_alias in (
            "google/gemma-4-31B-turbo-TEE",
            "google/gemma-4-31b-turbo-tee",
            "google/gemma-4-31B-turbo-TEE:nitro",
        ):
            with pytest.raises(ValueError, match="does not support model"):
                await provider.invoke(_request(model=removed_alias))

        assert len(dispatched) == 0

        await provider.invoke(_request(model="google/gemma-4-31b-it"))
    finally:
        await provider.aclose()

    assert len(dispatched) == 1
    assert dispatched[0]["model"] == "google/gemma-4-31b-it"
    assert dispatched[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}


@pytest.mark.parametrize(
    ("label", "request_kwargs"),
    [
        ("reasoning_effort_high", {"reasoning_effort": "high", "thinking": None}),
        ("reasoning_effort_low", {"reasoning_effort": "low", "thinking": None}),
        ("thinking_enabled", {"reasoning_effort": None, "thinking": LlmThinkingConfig(enabled=True)}),
        (
            "thinking_enabled_effort",
            {"reasoning_effort": None, "thinking": LlmThinkingConfig(enabled=True, effort="medium")},
        ),
        (
            "extra_reasoning_enabled",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {"enabled": True}}},
        ),
        (
            "extra_reasoning_effort",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {"effort": "high"}}},
        ),
        (
            "extra_reasoning_max_tokens",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {"max_tokens": 512}}},
        ),
        (
            "extra_include_reasoning_true",
            {"reasoning_effort": None, "thinking": None, "extra": {"include_reasoning": True}},
        ),
    ],
)
async def test_gemma4_blacklist_applies_for_all_serialized_reasoning_enabled_forms(
    label: str,
    request_kwargs: dict[str, Any],
) -> None:
    del label
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(**request_kwargs))
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}


@pytest.mark.parametrize(
    ("label", "request_kwargs"),
    [
        ("output_mode_structured", {"output_mode": "structured", "output_schema": _StructuredPreference}),
        ("output_mode_json_object", {"output_mode": "json_object", "output_schema": None}),
        (
            "extra_response_format_json_schema",
            {
                "output_mode": "text",
                "output_schema": None,
                "extra": {
                    "response_format": {"type": "json_schema", "json_schema": {"name": "S", "schema": {}}}
                },
            },
        ),
        (
            "extra_response_format_json_object_case_insensitive",
            {
                "output_mode": "text",
                "output_schema": None,
                "extra": {"response_format": {"type": "JSON_OBJECT"}},
            },
        ),
    ],
)
async def test_gemma4_blacklist_applies_for_all_structured_output_forms(
    label: str,
    request_kwargs: dict[str, Any],
) -> None:
    del label
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(**request_kwargs))
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}


@pytest.mark.parametrize(
    ("label", "request_kwargs"),
    [
        ("thinking_disabled", {"reasoning_effort": None, "thinking": LlmThinkingConfig(enabled=False)}),
        (
            "thinking_disabled_overrides_extra_reasoning",
            {
                "reasoning_effort": None,
                "thinking": LlmThinkingConfig(enabled=False),
                "extra": {"reasoning": {"enabled": True}},
            },
        ),
        ("reasoning_effort_none", {"reasoning_effort": "none", "thinking": None}),
        ("reasoning_effort_minimal_not_serialized", {"reasoning_effort": "minimal", "thinking": None}),
        ("reasoning_unset", {"reasoning_effort": None, "thinking": None}),
        (
            "extra_reasoning_enabled_false",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {"enabled": False, "effort": "high"}}},
        ),
        (
            "extra_reasoning_effort_none",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {"effort": "none"}}},
        ),
        (
            "extra_reasoning_empty_object",
            {"reasoning_effort": None, "thinking": None, "extra": {"reasoning": {}}},
        ),
        (
            "extra_include_reasoning_false",
            {"reasoning_effort": None, "thinking": None, "extra": {"include_reasoning": False}},
        ),
        ("text_output_no_response_format", {"output_mode": "text", "output_schema": None}),
        (
            "text_output_with_text_response_format",
            {"output_mode": "text", "output_schema": None, "extra": {"response_format": {"type": "text"}}},
        ),
        ("non_gemma_qwen_native", {"model": "qwen/qwen3.6-27b"}),
        ("non_gemma_qwen_alias", {"model": "Qwen/Qwen3.6-27B-TEE"}),
        ("non_gemma_deepseek", {"model": "deepseek/deepseek-v4.1-flash-1017"}),
    ],
)
async def test_gemma4_blacklist_does_not_apply_outside_predicate(
    label: str,
    request_kwargs: dict[str, Any],
) -> None:
    del label
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(**request_kwargs))
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert "provider" not in bodies[0]


# --- 2. Outbound Extra Overrides & Serialized Reasoning Controls (P2 #2, P2 #3) ---


async def test_extra_model_override_to_non_gemma_skips_gemma4_blacklist(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(
            request,
            model="qwen/qwen3.6-27b",
            upstream_provider="DeepInfra",
            reasoning=None,
            reasoning_tokens=0,
        )

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    extra={"model": "qwen/qwen3.6-27b"},
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["model"] == "qwen/qwen3.6-27b"
    assert "provider" not in bodies[0]
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["model"] == "qwen/qwen3.6-27b"


async def test_extra_model_alias_override_normalizes_wire_guard_and_warning_without_mutating_caller(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(
            request,
            model="google/gemma-4-31b-it:nitro",
            upstream_provider="ModelRun",
            reasoning=None,
            reasoning_tokens=0,
        )

    caller_extra: dict[str, Any] = {"model": "google/gemma-4-31B-turbo-TEE:nitro"}
    snapshot = copy.deepcopy(caller_extra)
    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(
                _request(
                    model="qwen/qwen3.6-27b",
                    extra=caller_extra,
                )
            )
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert len(bodies) == 1
    assert bodies[0]["model"] == "google/gemma-4-31b-it:nitro"
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["model"] == "google/gemma-4-31b-it:nitro"


@pytest.mark.parametrize(
    ("invalid_model_override", "expect_model_key_on_wire"),
    [
        (None, False),
        (123, True),
        ("   ", True),
    ],
)
async def test_extra_model_none_or_invalid_skips_gemma4_blacklist_and_does_not_blame_gemma4(
    invalid_model_override: Any,
    expect_model_key_on_wire: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(
            request,
            upstream_provider="ModelRun",
            reasoning=None,
            reasoning_tokens=0,
        )

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    extra={"model": invalid_model_override},
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert ("model" in bodies[0]) is expect_model_key_on_wire
    if expect_model_key_on_wire:
        assert bodies[0]["model"] == invalid_model_override
    assert "provider" not in bodies[0]
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["model"] is None


@pytest.mark.parametrize("override_response_format", [{"type": "text"}, None])
async def test_extra_response_format_override_disables_structured_predicate(
    override_response_format: dict[str, str] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request, reasoning=None, reasoning_tokens=0)

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    output_mode="structured",
                    extra={"response_format": override_response_format},
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert "provider" not in bodies[0]
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["structured_output"] is False


async def test_reasoning_effort_minimal_not_serialized_skips_blacklist_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request, reasoning=None, reasoning_tokens=0)

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    output_mode="structured",
                    reasoning_effort="minimal",
                    thinking=None,
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert "reasoning" not in bodies[0]
    assert "include_reasoning" not in bodies[0]
    assert "provider" not in bodies[0]
    assert response.usage.reasoning_tokens == 0
    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


async def test_extra_include_reasoning_true_triggers_blacklist_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request, upstream_provider="ModelRun", reasoning=None, reasoning_tokens=0)

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    output_mode="structured",
                    reasoning_effort=None,
                    thinking=None,
                    extra={"include_reasoning": True},
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["include_reasoning"] is True
    assert bodies[0]["provider"] == {"ignore": _EXPECTED_DEFAULT_IGNORE}
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["upstream_provider"] == "ModelRun"


# --- 3. Safe Merging, Dedup, Non-Mutation, provider.only & Malformed Inputs ---


async def test_gemma4_blacklist_merges_caller_ignore_exact_base_slugs_without_mutating_caller() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    caller_extra: dict[str, Any] = {
        "provider": {
            "ignore": ["kt", "FRIENDLI"],
            "sort": "price",
        },
        "custom_flag": True,
    }
    snapshot = copy.deepcopy(caller_extra)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(extra=caller_extra))
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert bodies[0]["custom_flag"] is True
    assert bodies[0]["provider"] == {
        "ignore": ["kt", "FRIENDLI", "Crusoe", "Makora", "inferact-vllm"],
        "sort": "price",
    }


async def test_gemma4_blacklist_retains_variant_slug_and_still_appends_base_friendli() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    caller_extra: dict[str, Any] = {
        "provider": {
            "ignore": ["friendli/zdr"],
        },
    }
    snapshot = copy.deepcopy(caller_extra)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(extra=caller_extra))
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert bodies[0]["provider"] == {
        "ignore": ["friendli/zdr", "KT", "Crusoe", "Friendli", "Makora", "inferact-vllm"],
    }


@pytest.mark.parametrize(
    ("caller_ignore", "expected_ignore"),
    [
        (["inferact-vllm"], ["inferact-vllm", "KT", "Crusoe", "Friendli", "Makora"]),
        (["INFERACT-VLLM"], ["INFERACT-VLLM", "KT", "Crusoe", "Friendli", "Makora"]),
        (
            ["inferact-vllm/nvfp4"],
            ["inferact-vllm/nvfp4", "KT", "Crusoe", "Friendli", "Makora", "inferact-vllm"],
        ),
        (
            ["inferact-vllm/openrouter"],
            ["inferact-vllm/openrouter", "KT", "Crusoe", "Friendli", "Makora", "inferact-vllm"],
        ),
        (
            ["inferact-vllm/nvfp4", "inferact-vllm/openrouter"],
            [
                "inferact-vllm/nvfp4",
                "inferact-vllm/openrouter",
                "KT",
                "Crusoe",
                "Friendli",
                "Makora",
                "inferact-vllm",
            ],
        ),
        (
            ["Inferact vLLM"],
            ["Inferact vLLM", "KT", "Crusoe", "Friendli", "Makora", "inferact-vllm"],
        ),
    ],
)
async def test_gemma4_blacklist_inferact_vllm_dedup_variant_retention_and_display_name(
    caller_ignore: list[str],
    expected_ignore: list[str],
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    caller_extra: dict[str, Any] = {"provider": {"ignore": list(caller_ignore)}}
    snapshot = copy.deepcopy(caller_extra)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(extra=caller_extra))
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert len(bodies) == 1
    assert bodies[0]["provider"] == {"ignore": expected_ignore}


async def test_gemma4_blacklist_respects_caller_provider_only_allowlist() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    caller_extra: dict[str, Any] = {"provider": {"only": ["NextBit"], "allow_fallbacks": False}}
    snapshot = copy.deepcopy(caller_extra)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(extra=caller_extra))
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert bodies[0]["provider"] == {"only": ["NextBit"], "allow_fallbacks": False}


@pytest.mark.parametrize(
    "malformed_provider",
    [
        "KT",
        123,
        {"ignore": "KT"},
        {"ignore": 456},
    ],
)
async def test_gemma4_blacklist_leaves_malformed_provider_or_ignore_untouched_without_crashing(
    malformed_provider: Any,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(request)

    caller_extra: dict[str, Any] = {"provider": copy.deepcopy(malformed_provider)}
    snapshot = copy.deepcopy(caller_extra)

    provider = _build_provider(handler)
    try:
        await provider.invoke(_request(extra=caller_extra))
    finally:
        await provider.aclose()

    assert caller_extra == snapshot
    assert bodies[0]["provider"] == malformed_provider


# --- 4. Miner-Paid Isolation ---


async def test_miner_paid_path_never_injects_ignore_or_logs_reasoning_zero_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse_response(
            request,
            resp_id="miner-1",
            upstream_provider="KT",
            reasoning=None,
            reasoning_tokens=0,
            cost=0.0005,
        )

    provider = _build_provider(handler, pricing_catalog=_miner_pricing_catalog())
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(
                _request(
                    model="google/gemma-4-31b-it",
                    output_mode="structured",
                    thinking=LlmThinkingConfig(enabled=True, effort="high"),
                    reasoning_effort=None,
                    use_case="tool_runtime_invoker",
                    retry_policy=RetryPolicy(attempts=1, initial_ms=0, max_ms=0, jitter=0.0),
                )
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert "provider" not in bodies[0]
    assert response.usage.reasoning_tokens == 0
    assert response.metadata is not None
    assert response.metadata["actual_cost_usd"] == pytest.approx(0.0005)
    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


# --- 5. Non-Rejecting Structured Warning Log & Resilience (P2 #1, #4, #5, #7) ---


async def test_failing_warning_log_handler_never_discards_paid_response() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _sse_response(
            request,
            resp_id="paid-zero-rtok",
            upstream_provider="ModelRun",
            content='{"preferred_position":"second"}',
            reasoning=None,
            reasoning_tokens=0,
            cost=0.0006,
        )

    openrouter_logger = logging.getLogger("harnyx_commons.llm.providers.openrouter")
    failing_handler = _FailingWarningHandler(level=logging.WARNING)
    openrouter_logger.addHandler(failing_handler)
    provider = _build_provider(handler)
    try:
        response = await provider.invoke(_request())
    finally:
        openrouter_logger.removeHandler(failing_handler)
        await provider.aclose()

    assert calls == 1
    assert response.id == "paid-zero-rtok"
    assert response.raw_text == '{"preferred_position":"second"}'
    assert response.usage.reasoning_tokens == 0


@pytest.mark.parametrize(
    ("requested_model", "expected_resolved_model", "upstream_provider", "include_provider"),
    [
        ("google/gemma-4-31B-turbo-TEE", "google/gemma-4-31b-it", "ModelRun", True),
        ("Qwen/Qwen3.6-27B-TEE", "qwen/qwen3.6-27b", "DeepInfra", True),
        ("google/gemma-4-31b-it", "google/gemma-4-31b-it", None, False),
    ],
)
async def test_reasoning_zero_observed_logs_warning_and_returns_response_verbatim_without_retry(
    requested_model: str,
    expected_resolved_model: str,
    upstream_provider: str | None,
    include_provider: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _sse_response(
            request,
            resp_id="zero-rtok-1",
            model=expected_resolved_model,
            upstream_provider=upstream_provider,
            include_provider_field=include_provider,
            include_router_metadata=include_provider,
            content='{"preferred_position":"first"}',
            reasoning="   ",
            reasoning_tokens=0,
            prompt_tokens=140,
            completion_tokens=9,
            cost=0.0004,
        )

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(
                _request(
                    model=requested_model,
                    output_mode="structured",
                    reasoning_effort="high",
                    use_case="miner_task_pairwise_judge",
                    retry_policy=RetryPolicy(attempts=3, initial_ms=0, max_ms=0, jitter=0.0),
                )
            )
    finally:
        await provider.aclose()

    # Single HTTP call — never retried, never rejected, never mutated.
    assert calls == 1
    assert response.id == "zero-rtok-1"
    assert response.raw_text == '{"preferred_position":"first"}'
    assert response.usage.reasoning_tokens == 0
    assert response.usage.prompt_tokens == 140
    assert response.usage.completion_tokens == 9

    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"]) == {
        "model": expected_resolved_model,
        "upstream_provider": upstream_provider,
        "use_case": "miner_task_pairwise_judge",
        "output_mode": "structured",
        "structured_output": True,
        "reasoning_tokens": 0,
        "completion_tokens": 9,
        "prompt_tokens": 140,
    }


async def test_ciphertext_only_reasoning_details_still_emits_reasoning_zero_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _sse_response(
            request,
            resp_id="encrypted-only-1",
            upstream_provider="ModelRun",
            content='{"preferred_position":"first"}',
            reasoning=None,
            reasoning_details=[{"type": "reasoning.encrypted", "data": "opaque-ciphertext"}],
            reasoning_tokens=0,
        )

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(_request())
    finally:
        await provider.aclose()

    assert calls == 1
    assert response.id == "encrypted-only-1"
    assert response.raw_text == '{"preferred_position":"first"}'
    warnings = [rec for rec in caplog.records if rec.getMessage() == "openrouter.reasoning_zero_observed"]
    assert len(warnings) == 1
    assert cast(dict[str, Any], warnings[0].__dict__["data"])["upstream_provider"] == "ModelRun"


@pytest.mark.parametrize(
    ("label", "request_kwargs", "response_kwargs"),
    [
        ("rtok_positive", {}, {"reasoning_tokens": 42, "reasoning": "Verified."}),
        ("rtok_none", {}, {"reasoning_tokens": None, "reasoning": None}),
        (
            "rtok_omitted_in_completion_tokens_details",
            {},
            {"reasoning_tokens": None, "include_completion_tokens_details": True, "reasoning": None},
        ),
        ("rtok0_with_reasoning_text", {}, {"reasoning_tokens": 0, "reasoning": "Step-by-step check."}),
        (
            "rtok0_with_readable_reasoning_details_text",
            {},
            {
                "reasoning_tokens": 0,
                "reasoning": None,
                "reasoning_details": [{"type": "reasoning.text", "text": "Checked evidence."}],
            },
        ),
        (
            "rtok0_with_readable_reasoning_details_summary",
            {},
            {
                "reasoning_tokens": 0,
                "reasoning": None,
                "reasoning_details": [{"type": "reasoning.summary", "summary": "Summary of check."}],
            },
        ),
        (
            "reasoning_disabled",
            {"reasoning_effort": None, "thinking": LlmThinkingConfig(enabled=False)},
            {"reasoning_tokens": 0, "reasoning": None},
        ),
        (
            "reasoning_unset",
            {"reasoning_effort": None, "thinking": None},
            {"reasoning_tokens": 0, "reasoning": None},
        ),
    ],
)
async def test_reasoning_zero_observed_does_not_log_for_negative_cases(
    label: str,
    request_kwargs: dict[str, Any],
    response_kwargs: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    del label
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _sse_response(request, **response_kwargs)

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            await provider.invoke(_request(**request_kwargs))
    finally:
        await provider.aclose()

    assert calls == 1
    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


async def test_chat_wire_boolean_false_reasoning_tokens_never_emits_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(request, reasoning=None, reasoning_tokens=False)

    provider = _build_provider(handler)
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            with pytest.raises((LlmProviderError, LlmRetryExhaustedError)):
                await provider.invoke(_request())
    finally:
        await provider.aclose()

    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


async def test_chat_delegate_bool_false_reasoning_tokens_never_emits_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _BoolUsageDelegate:
        async def invoke(self, request: LlmRequest) -> LlmResponse:
            del request
            return LlmResponse(
                id="bool-rtok",
                choices=(
                    LlmChoice(
                        index=0,
                        message=LlmChoiceMessage(
                            role="assistant",
                            content=(LlmMessageContentPart(type="text", text='{"preferred_position":"first"}'),),
                        ),
                    ),
                ),
                usage=LlmUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, reasoning_tokens=False),
                metadata={"raw_response": {"id": "bool-rtok", "provider": "ModelRun"}},
            )

        async def aclose(self) -> None:
            return None

    class _NoopClient:
        async def aclose(self) -> None:
            return None

    provider = OpenRouterLlmProvider(
        openrouter_api_key=SecretStr("test-key"),
        openrouter_chat_provider_factory=lambda _: (cast(Any, _BoolUsageDelegate()), cast(Any, _NoopClient())),
    )
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(_request())
    finally:
        await provider.aclose()

    assert response.id == "bool-rtok"
    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


@pytest.mark.parametrize(
    ("label", "output_tokens_details", "reasoning_effort"),
    [
        ("details_omitted", None, "high"),
        ("reasoning_tokens_omitted", {}, "high"),
        ("reasoning_tokens_false", {"reasoning_tokens": False}, "high"),
        ("reasoning_tokens_zero_effort_high", {"reasoning_tokens": 0}, "high"),
        ("reasoning_tokens_zero_effort_none", {"reasoning_tokens": 0}, None),
    ],
)
async def test_responses_api_luna_never_emits_chat_reasoning_zero_warning(
    label: str,
    output_tokens_details: dict[str, Any] | None,
    reasoning_effort: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    del label
    calls = 0
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        bodies.append(json.loads(request.content))
        usage: dict[str, Any] = {
            "input_tokens": 25,
            "output_tokens": 5,
            "total_tokens": 30,
            "cost": 0.0001,
        }
        if output_tokens_details is not None:
            usage["output_tokens_details"] = output_tokens_details
        return httpx.Response(
            200,
            json={
                "id": "luna-1",
                "status": "completed",
                "provider": "OpenAI",
                "output": [
                    {
                        "type": "message",
                        "id": "msg-1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    },
                ],
                "usage": usage,
            },
        )

    monkeypatch.setattr(
        openrouter_responses,
        "AsyncOpenAI",
        lambda **kwargs: AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )
    provider = OpenRouterLlmProvider(openrouter_api_key=SecretStr("router-key"))
    try:
        with caplog.at_level("WARNING", logger="harnyx_commons.llm.providers.openrouter"):
            response = await provider.invoke(
                _request(
                    model="openai/gpt-6-luna",
                    output_mode="text",
                    output_schema=None,
                    reasoning_effort=reasoning_effort,
                    use_case="competitor_qualitative",
                )
            )
    finally:
        await provider.aclose()

    assert calls == 1
    assert "provider" not in bodies[0]
    assert response.raw_text == "ok"
    assert not any(rec.getMessage() == "openrouter.reasoning_zero_observed" for rec in caplog.records)


async def test_openrouter_responses_provider_never_injects_gemma4_provider_ignore() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp-gemma4-1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg-1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"preferred_position":"first"}',
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 25,
                    "output_tokens": 8,
                    "total_tokens": 33,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "cost": 0.0001,
                },
            },
        )

    client = AsyncOpenAI(
        api_key="router-key",
        base_url=OPENROUTER_BASE_URL,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    provider = openrouter_responses.OpenRouterResponsesLlmProvider(client=client)
    try:
        response = await provider.invoke(
            _request(
                model="google/gemma-4-31b-it",
                output_mode="structured",
                output_schema=_StructuredPreference,
                reasoning_effort="high",
            )
        )
    finally:
        await provider.aclose()

    assert len(bodies) == 1
    assert bodies[0]["model"] == "google/gemma-4-31b-it"
    assert "provider" not in bodies[0]
    assert response.raw_text == '{"preferred_position":"first"}'
