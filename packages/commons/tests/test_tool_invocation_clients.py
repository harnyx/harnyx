from __future__ import annotations

import logging

import httpx
import pytest
from pydantic import SecretStr

from harnyx_commons.config.bedrock import BedrockSettings
from harnyx_commons.config.llm import LlmSettings
from harnyx_commons.config.vertex import VertexSettings
from harnyx_commons.errors import ProviderCredentialUnavailableError
from harnyx_commons.observability.logging import ExtrasFormatter
from harnyx_commons.tools import invocation_clients
from harnyx_commons.tools.invocation_clients import (
    ChutesEmbeddingProvider,
    OpenRouterEmbeddingProvider,
    build_optional_tool_embedding_provider,
    build_tool_invocation_clients,
)
from harnyx_commons.tools.search_models import SearchAiSearchRequest


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("include_payloads", [False, True])
async def test_miner_paid_ai_provider_preserves_payload_logging_choice(monkeypatch, caplog, include_payloads):
    """The AI factory must preserve the caller's logging choice at the actual provider boundary."""
    monkeypatch.setenv("K_SERVICE", "platform-test")
    logger_name = "harnyx_commons.tools.desearch.calls"
    caplog.set_level(logging.INFO, logger=logger_name)
    original_client = httpx.AsyncClient
    clients = []

    def handle(request):
        assert "private-query" in request.content.decode()
        return httpx.Response(200, json={"results": [{"link": "https://example.com", "snippet": "private-evidence"}]})

    def client_with_transport(**kwargs):
        client = original_client(**kwargs, transport=httpx.MockTransport(handle))
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", client_with_transport)
    provider = invocation_clients.build_miner_paid_ai_search_provider(
        provider="desearch",
        api_key="test-key",
        llm_settings=LlmSettings(),
        include_payloads_in_logs=include_payloads,
    )
    try:
        result = await provider.search_ai(SearchAiSearchRequest(provider="desearch", prompt="private-query"))
    finally:
        await provider.aclose()
    assert "private-evidence" in repr(result)
    assert clients and all(client.is_closed for client in clients)
    records = [record for record in caplog.records if record.name == logger_name]
    assert any(record.getMessage() == "desearch.request.complete" for record in records)
    rendered = "\n".join(ExtrasFormatter("%(message)s").format(record) for record in records)
    assert ("private-query" in rendered) is include_payloads
    assert ("private-evidence" in rendered) is include_payloads


def _llm_settings() -> LlmSettings:
    return LlmSettings.model_construct(
        search_provider=None,
        chutes_api_key=SecretStr("test-key"),
    )


def test_optional_tool_embedding_provider_builds_chutes_from_tool_embedding_provider_setting() -> None:
    settings = LlmSettings.model_construct(
        tool_embedding_provider="chutes",
        chutes_api_key=SecretStr("chutes-key"),
        openrouter_api_key=SecretStr(""),
        llm_timeout_seconds=300.0,
    )

    provider = build_optional_tool_embedding_provider(settings)

    assert isinstance(provider, ChutesEmbeddingProvider)


def test_optional_tool_embedding_provider_builds_openrouter_from_tool_embedding_provider_setting() -> None:
    settings = LlmSettings.model_construct(
        tool_embedding_provider="openrouter",
        chutes_api_key=SecretStr(""),
        openrouter_api_key=SecretStr("openrouter-key"),
        llm_timeout_seconds=300.0,
    )

    provider = build_optional_tool_embedding_provider(settings)

    assert isinstance(provider, OpenRouterEmbeddingProvider)


def test_cached_embedding_provider_registry_resolves_provider_specific_clients() -> None:
    settings = LlmSettings.model_construct(
        chutes_api_key=SecretStr("chutes-key"),
        openrouter_api_key=SecretStr("openrouter-key"),
        llm_timeout_seconds=300.0,
    )
    registry = invocation_clients.CachedEmbeddingProviderRegistry(llm_settings=settings)

    chutes = registry.resolve("chutes")
    same_chutes = registry.resolve("chutes")
    openrouter = registry.resolve("openrouter")

    assert chutes is same_chutes
    assert isinstance(chutes, ChutesEmbeddingProvider)
    assert isinstance(openrouter, OpenRouterEmbeddingProvider)


def test_tool_invocation_clients_can_require_search_provider() -> None:
    with pytest.raises(RuntimeError, match="SEARCH_PROVIDER must be configured"):
        build_tool_invocation_clients(
            llm_settings=_llm_settings(),
            bedrock_settings=BedrockSettings.model_construct(region="us-east-1"),
            vertex_settings=VertexSettings.model_construct(gcp_project_id="project", gcp_location="us-central1"),
            require_search=True,
        )


@pytest.mark.parametrize(
    ("provider", "client_name", "key_field", "concurrency_field", "base_url"),
    [
        ("exa", "ExaClient", "exa_api_key", "exa_max_concurrent", "https://api.exa.ai"),
        ("tavily", "TavilyClient", "tavily_api_key", "tavily_max_concurrent", "https://api.tavily.com"),
        ("deepseek", "DeepSeekClient", "deepseek_api_key", "deepseek_max_concurrent", "https://api.deepseek.com"),
    ],
)
def test_internal_new_search_providers_use_configured_credentials_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    client_name: str,
    key_field: str,
    concurrency_field: str,
    base_url: str,
) -> None:
    captured: list[dict[str, object]] = []
    sentinel = object()
    monkeypatch.setattr(
        invocation_clients,
        client_name,
        lambda **kwargs: captured.append(kwargs) or sentinel,
    )
    settings = LlmSettings.model_construct(
        search_provider=provider,
        **{key_field: SecretStr(f"operator-{provider}-key"), concurrency_field: 17},
    )

    resolved = invocation_clients.build_web_search_provider_for_name(settings, provider)

    assert resolved is sentinel
    assert captured == [
        {
            "base_url": base_url,
            "api_key": f"operator-{provider}-key",
            "timeout": 60.0,
            "max_concurrent": 17,
            "include_payloads_in_logs": True,
        }
    ]


def test_cached_search_registry_shares_ai_and_web_clients_but_rejects_firecrawl_for_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parallel = object()
    firecrawl = object()
    monkeypatch.setattr(invocation_clients, "ParallelClient", lambda **_kwargs: parallel)
    monkeypatch.setattr(invocation_clients, "FirecrawlClient", lambda **_kwargs: firecrawl)
    registry = invocation_clients.CachedWebSearchProviderRegistry(
        llm_settings=LlmSettings.model_construct(
            parallel_api_key=SecretStr("parallel-key"),
            parallel_base_url="https://parallel.example",
            parallel_max_concurrent=2,
            firecrawl_api_key=SecretStr("firecrawl-key"),
            firecrawl_max_concurrent=3,
        )
    )

    assert registry.resolve_web("parallel") is parallel
    assert registry.resolve_ai("parallel") is parallel
    assert registry.resolve_web("firecrawl") is firecrawl
    with pytest.raises(ValueError, match="AI search provider 'firecrawl' is not supported"):
        registry.resolve_ai("firecrawl")  # type: ignore[arg-type]


def test_fixed_parallel_client_is_shared_between_web_and_ai_roles() -> None:
    clients = build_tool_invocation_clients(
        llm_settings=LlmSettings.model_construct(
            search_provider="parallel",
            parallel_api_key=SecretStr("parallel-key"),
            parallel_base_url="https://parallel.example",
            parallel_max_concurrent=2,
            tool_embedding_provider="chutes",
            chutes_api_key=SecretStr(""),
        ),
        bedrock_settings=BedrockSettings.model_construct(),
        vertex_settings=VertexSettings.model_construct(),
    )

    assert clients.search_client is clients.ai_search_client


@pytest.mark.parametrize(
    "provider",
    [
        "desearch",
    ],
)
def test_cached_web_search_provider_registry_reports_missing_platform_credential(provider: str) -> None:
    registry = invocation_clients.CachedWebSearchProviderRegistry(llm_settings=LlmSettings.model_construct())

    with pytest.raises(ProviderCredentialUnavailableError) as exc_info:
        registry.resolve(provider)

    assert exc_info.value.provider == provider


@pytest.mark.parametrize("provider", ["chutes", "openrouter"])
def test_cached_embedding_provider_registry_reports_missing_platform_credential(provider: str) -> None:
    registry = invocation_clients.CachedEmbeddingProviderRegistry(llm_settings=LlmSettings.model_construct())

    with pytest.raises(ProviderCredentialUnavailableError) as exc_info:
        registry.resolve(provider)

    assert exc_info.value.provider == provider


@pytest.mark.parametrize(
    ("provider", "client_name", "operator_settings"),
    [
        (
            "desearch",
            "DeSearchClient",
            {
                "desearch_api_key": SecretStr("operator-desearch-key"),
                "desearch_max_concurrent": 7,
            },
        ),
        (
            "parallel",
            "ParallelClient",
            {
                "parallel_api_key": SecretStr("operator-parallel-key"),
                "parallel_base_url": "https://parallel.example",
                "parallel_max_concurrent": 11,
            },
        ),
    ],
)
def test_miner_paid_search_provider_isolates_credential_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    client_name: str,
    operator_settings: dict[str, object],
) -> None:
    captured: list[dict[str, object]] = []
    sentinel = object()
    monkeypatch.setattr(
        invocation_clients,
        client_name,
        lambda **kwargs: captured.append(kwargs) or sentinel,
    )

    resolved = invocation_clients.build_miner_paid_web_search_provider(
        provider=provider,
        api_key=SecretStr(f"miner-{provider}-key"),
        llm_settings=LlmSettings.model_construct(**operator_settings),
    )

    assert resolved is sentinel
    assert captured[0]["api_key"] == f"miner-{provider}-key"
    assert captured[0]["max_concurrent"] is None


def test_miner_paid_web_search_provider_rejects_blank_key() -> None:
    with pytest.raises(ValueError, match="miner-paid API key must be provided"):
        invocation_clients.build_miner_paid_web_search_provider(
            provider="desearch",
            api_key="   ",
            llm_settings=LlmSettings.model_construct(),
        )


def test_miner_paid_web_search_provider_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="search provider"):
        invocation_clients.build_miner_paid_web_search_provider(
            provider="unknown",
            api_key="miner-key",
            llm_settings=LlmSettings.model_construct(),
        )


@pytest.mark.anyio("asyncio")
async def test_fetch_registry_reuses_web_clients_and_closes_expand_once(monkeypatch):
    created = []

    class Client:
        def __init__(self, **kwargs):
            self.kwargs, self.closed = kwargs, 0
            created.append(self)

        async def aclose(self):
            self.closed += 1

    monkeypatch.setattr(invocation_clients, "TavilyClient", Client)
    monkeypatch.setattr(invocation_clients, "ExpandClient", Client)
    registry = invocation_clients.CachedWebSearchProviderRegistry(llm_settings=LlmSettings(
        TAVILY_API_KEY="tavily-key", EXPAND_API_KEY="platform-key", EXPAND_MAX_CONCURRENT=7,
    ))
    assert registry.resolve_fetch("tavily") is registry.resolve_web("tavily")
    expand = registry.resolve_fetch("expand")
    assert expand is registry.resolve_fetch("expand")
    assert expand.kwargs["api_key"] == "platform-key" and expand.kwargs["max_concurrent"] == 7
    for resolve in [registry.resolve_web, registry.resolve_ai]:
        with pytest.raises(ValueError):
            resolve("expand")
    await registry.aclose()
    assert len(created) == 2 and all(client.closed == 1 for client in created)


def test_explicit_fetch_key_and_limits_are_isolated_from_operator_settings(monkeypatch):
    captured = []
    monkeypatch.setattr(invocation_clients, "ExpandClient", lambda **kwargs: captured.append(kwargs) or object())
    invocation_clients.build_miner_paid_fetch_page_provider(
        provider="expand", api_key="miner-key", llm_settings=LlmSettings(EXPAND_API_KEY="platform-key"),
        timeout=12, max_response_bytes=1234, include_payloads_in_logs=False,
    )
    assert captured[0]["api_key"] == "miner-key"
    assert captured[0]["max_concurrent"] is None
    assert captured[0]["max_response_bytes"] == 1234
    assert captured[0]["include_payloads_in_logs"] is False
    assert captured[0]["timeout"] >= 12


def test_octen_is_miner_byok_only_and_isolated_from_operator_settings(monkeypatch):
    registry = invocation_clients.CachedWebSearchProviderRegistry(llm_settings=LlmSettings())
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as web_exc:
        registry.resolve_web("octen")
    assert web_exc.value.provider == "octen"
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as fetch_exc:
        registry.resolve_fetch("octen")
    assert fetch_exc.value.provider == "octen"
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as build_exc:
        invocation_clients.build_web_search_provider_for_name(LlmSettings(), "octen")
    assert build_exc.value.provider == "octen"

    captured = []
    monkeypatch.setattr(invocation_clients, "OctenClient", lambda **kwargs: captured.append(kwargs) or object())
    invocation_clients.build_miner_paid_web_search_provider(
        provider="octen", api_key="miner-octen-key", llm_settings=LlmSettings(),
        timeout=15, max_response_bytes=4096, include_payloads_in_logs=False,
    )
    invocation_clients.build_miner_paid_fetch_page_provider(
        provider="octen", api_key="miner-octen-key", llm_settings=LlmSettings(),
        timeout=20, max_response_bytes=8192, include_payloads_in_logs=False,
    )
    assert len(captured) == 2
    assert captured[0]["base_url"] == "https://api.octen.ai"
    assert captured[0]["api_key"] == "miner-octen-key"
    assert captured[0]["max_concurrent"] is None
    assert captured[0]["max_response_bytes"] == 4096
    assert captured[0]["include_payloads_in_logs"] is False
    assert captured[1]["base_url"] == "https://api.octen.ai"
    assert captured[1]["max_response_bytes"] == 8192


def test_epochal_is_miner_byok_only_and_isolated_from_operator_settings(monkeypatch):
    registry = invocation_clients.CachedWebSearchProviderRegistry(llm_settings=LlmSettings())
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as web_exc:
        registry.resolve_web("epochal")
    assert web_exc.value.provider == "epochal"
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as fetch_exc:
        registry.resolve_fetch("epochal")
    assert fetch_exc.value.provider == "epochal"
    with pytest.raises(invocation_clients.ProviderCredentialUnavailableError) as build_exc:
        invocation_clients.build_web_search_provider_for_name(LlmSettings(), "epochal")
    assert build_exc.value.provider == "epochal"

    captured = []
    monkeypatch.setattr(invocation_clients, "EpochalClient", lambda **kwargs: captured.append(kwargs) or object())
    proxy_arn = "arn:aws:lambda:us-west-2:606639739431:function:harnyx-prod-epochal-proxy"
    proxy_settings = LlmSettings(EPOCHAL_PROXY_LAMBDA_ARN=proxy_arn)
    invocation_clients.build_miner_paid_web_search_provider(
        provider="epochal", api_key="miner-epochal-key", llm_settings=proxy_settings,
        timeout=15, max_response_bytes=4096, include_payloads_in_logs=False,
    )
    invocation_clients.build_miner_paid_fetch_page_provider(
        provider="epochal", api_key="miner-epochal-key", llm_settings=LlmSettings(),
        timeout=20, max_response_bytes=8192, include_payloads_in_logs=False,
    )
    assert len(captured) == 2
    assert captured[0]["base_url"] == "https://api.epochal.com"
    assert captured[0]["api_key"] == "miner-epochal-key"
    assert captured[0]["max_concurrent"] is None
    assert captured[0]["max_response_bytes"] == 4096
    assert captured[0]["include_payloads_in_logs"] is False
    assert captured[0]["proxy_lambda_arn"] == proxy_arn
    assert captured[1]["base_url"] == "https://api.epochal.com"
    assert captured[1]["max_response_bytes"] == 8192
    assert captured[1]["proxy_lambda_arn"] is None
