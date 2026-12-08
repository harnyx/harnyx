from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from bittensor import Keypair
from pydantic import SecretStr

from harnyx_commons.config.bedrock import BedrockSettings
from harnyx_commons.config.llm import LlmSettings
from harnyx_commons.config.observability import ObservabilitySettings
from harnyx_commons.config.platform_api import PlatformApiSettings
from harnyx_commons.config.sandbox import SandboxSettings
from harnyx_commons.config.subtensor import SubtensorSettings
from harnyx_commons.config.vertex import VertexSettings
from harnyx_commons.domain.session import Session, SessionStatus, SessionUsage
from harnyx_commons.domain.tool_call import ToolCallOutcome
from harnyx_commons.errors import BudgetExceededError, ToolProviderError
from harnyx_commons.llm.provider import LlmProviderError
from harnyx_commons.llm.routing import ResolvedLlmRoute, RoutedLlmProvider
from harnyx_commons.llm.schema import AbstractLlmRequest, LlmRequest, LlmResponse
from harnyx_commons.miner_task_similarity import SimilarityJudgeRequest
from harnyx_commons.tools.dto import ToolInvocationRequest
from harnyx_validator.application.ports.platform import PlatformToolProxyGrant
from harnyx_validator.infrastructure.tools.platform_client import (
    PlatformToolProxyBudgetExceededError,
    PlatformToolProxyInvocationError,
    PlatformToolProxyProviderError,
)
from harnyx_validator.runtime import bootstrap
from harnyx_validator.runtime.bootstrap import (
    _build_llm_clients,
    _build_proxy_tooling,
    _create_scoring_service,
    close_runtime_resources,
)
from harnyx_validator.runtime.settings import Settings

DEFAULT_LIMIT_LLM_MODEL = "openai/gpt-oss-20b"
TEST_SESSION_TOKEN = "validator-session-token"  # noqa: S105
_ASSIGNMENT_TOKEN = "assignment-token"  # noqa: S105 - fixed test-only assignment token


def _routed_surface(provider: object) -> str:
    assert isinstance(provider, RoutedLlmProvider)
    return provider._surface


class _ProviderFailingPlatformToolProxyClient:
    def __init__(self) -> None:
        self.grants = 0
        self.calls: list[dict[str, object]] = []

    async def create_platform_tool_proxy_grant(
        self,
        *,
        batch_id,
        artifact_id,
        task_id,
        validator_session_id,
        attempt_number,
        assignment_token,
    ):  # type: ignore[no-untyped-def]
        _ = batch_id, artifact_id, task_id, validator_session_id, attempt_number, assignment_token
        self.grants += 1
        return PlatformToolProxyGrant(
            token="platform-tool-proxy-token",  # noqa: S106 - fixed test-only proxy token
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )

    async def execute_platform_tool_proxy_tool(
        self,
        **kwargs: object,
    ) -> object:
        self.calls.append(kwargs)
        raise PlatformToolProxyProviderError(status_code=400, message="provider rejected")


class _ProxyPolicyFailingPlatformToolProxyClient(_ProviderFailingPlatformToolProxyClient):
    async def execute_platform_tool_proxy_tool(
        self,
        **kwargs: object,
    ) -> object:
        self.calls.append(kwargs)
        raise PlatformToolProxyInvocationError(
            status_code=400,
            error_code="miner_credential_missing",
            message="miner provider credential was not found",
        )


class _BudgetFailingPlatformToolProxyClient(_ProviderFailingPlatformToolProxyClient):
    async def execute_platform_tool_proxy_tool(
        self,
        **kwargs: object,
    ) -> object:
        self.calls.append(kwargs)
        raise PlatformToolProxyBudgetExceededError(status_code=400, message="platform tool proxy budget exhausted")


def _settings_for_tooling(search_provider: str = "desearch") -> Settings:
    return Settings.model_construct(
        llm=LlmSettings.model_construct(
            search_provider=search_provider,
        )
    )


def _register_proxy_session(state: bootstrap.InMemoryState, *, batch_id, session_id, artifact_id, task_id) -> None:
    issued_at = datetime.now(UTC)
    session = Session(
        session_id=session_id,
        uid=7,
        task_id=task_id,
        issued_at=issued_at,
        expires_at=issued_at + timedelta(hours=1),
        budget_usd=1.0,
        usage=SessionUsage(),
        status=SessionStatus.ACTIVE,
    )
    state.session_registry.create(session)
    state.token_registry.register(session_id, TEST_SESSION_TOKEN)
    state.progress_tracker.register_task_session(batch_id=batch_id, session_id=session_id)
    state.platform_tool_proxy_scopes.register_session(
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
        assignment_token=_ASSIGNMENT_TOKEN,
    )


def test_build_llm_clients_uses_shared_provider_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            search_provider=None,
            scoring_llm_provider="vertex",
            similarity_llm_provider="chutes",
        ),
        vertex=VertexSettings.model_construct(
            gcp_project_id="project",
            gcp_location="us-central1",
            vertex_timeout_seconds=60.0,
            gcp_service_account_credential_b64=SecretStr("vertex-creds"),
        ),
        bedrock=BedrockSettings.model_construct(region="us-east-1"),
    )
    calls: list[str] = []

    class _FakeRegistry:
        def resolve(self, name: str) -> str:
            calls.append(name)
            return f"provider:{name}"

    def fake_build_cached_llm_provider_registry(*, llm_settings, bedrock_settings, vertex_settings):
        assert llm_settings is settings.llm
        assert bedrock_settings is settings.bedrock
        assert vertex_settings is settings.vertex
        return _FakeRegistry()

    monkeypatch.setattr(bootstrap, "build_cached_llm_provider_registry", fake_build_cached_llm_provider_registry)

    clients = _build_llm_clients(settings)

    assert clients.search_client is None
    assert _routed_surface(clients.scoring_llm_provider) == "scoring"
    assert _routed_surface(clients.similarity_llm_provider) == "duplication_detection"
    assert type(clients.llm_provider_registry).__name__ == "_FakeRegistry"
    assert clients.scoring_routes == {
        entry.model: ResolvedLlmRoute(surface="scoring", provider="vertex", model=entry.model)
        for entry in bootstrap._SCORING_SLOT_CONFIG.entries
    }
    assert clients.similarity_route == ResolvedLlmRoute(
        surface="duplication_detection",
        provider="chutes",
        model=bootstrap._DUPLICATION_DETECTION_LLM_MODEL,
    )
    assert clients.similarity_request_extra_by_model == {}
    assert calls == []


def test_validator_runtime_llm_clients_do_not_build_local_tool_invocation_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            search_provider=None,
            scoring_llm_provider="chutes",
            chutes_api_key=SecretStr("test-key"),
        ),
        bedrock=BedrockSettings.model_construct(region="us-east-1"),
        vertex=VertexSettings.model_construct(
            gcp_project_id="project",
            gcp_location="us-central1",
            vertex_timeout_seconds=60.0,
            gcp_service_account_credential_b64=SecretStr("vertex-creds"),
        ),
    )

    def fail_if_called(**_: object) -> object:
        raise AssertionError("validator runtime must not build local tool invocation clients")

    monkeypatch.setattr(bootstrap, "build_tool_invocation_clients", fail_if_called, raising=False)

    clients = _build_llm_clients(settings)

    assert clients.search_client is None


def test_build_llm_clients_resolves_route_for_each_scoring_slot_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scoring_routes = {
        "google/gemma-4-31B-turbo-TEE": "openrouter",
        "Qwen/Qwen3.6-27B-TEE": "openrouter",
    }
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            search_provider="parallel",
            parallel_base_url="https://proxy.parallel.test",
            parallel_api_key=SecretStr("parallel-key"),
            parallel_max_concurrent=7,
            scoring_llm_provider="vertex",
            llm_model_provider_overrides_json=json.dumps({"scoring": scoring_routes}),
        ),
        vertex=VertexSettings.model_construct(
            gcp_project_id="project",
            gcp_location="us-central1",
            vertex_timeout_seconds=60.0,
            gcp_service_account_credential_b64=SecretStr("vertex-creds"),
        ),
        bedrock=BedrockSettings.model_construct(region="us-east-1"),
    )

    class _FakeRegistry:
        def resolve(self, name: str) -> str:
            return f"provider:{name}"

    monkeypatch.setattr(bootstrap, "build_cached_llm_provider_registry", lambda **_: _FakeRegistry())

    clients = _build_llm_clients(settings)

    assert _routed_surface(clients.scoring_llm_provider) == "scoring"
    assert clients.scoring_routes == {
        model: ResolvedLlmRoute(surface="scoring", provider=provider, model=model)
        for model, provider in scoring_routes.items()
    }


@pytest.mark.anyio("asyncio")
async def test_proxy_enabled_tool_executor_keeps_provider_failure_miner_owned_without_provider_evidence(
    tmp_path: Path,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling(), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _ProviderFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="search_web",
        kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
    )

    with pytest.raises(ToolProviderError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].outcome is ToolCallOutcome.PROVIDER_ERROR
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "provider_failed"
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()


@pytest.mark.anyio("asyncio")
async def test_proxy_enabled_tool_executor_keeps_llm_provider_failure_miner_owned_without_provider_evidence(
    tmp_path: Path,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling(), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _ProviderFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="llm_chat",
        kwargs={
            "provider": "openrouter",
            "model": DEFAULT_LIMIT_LLM_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    with pytest.raises(ToolProviderError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].outcome is ToolCallOutcome.PROVIDER_ERROR
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "provider_failed"
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "invalid_provider",
    [
        123,
    ],
)
async def test_proxy_enabled_tool_executor_does_not_default_attribute_invalid_explicit_provider(
    tmp_path: Path,
    invalid_provider: object,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling(), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _ProviderFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="search_web",
        kwargs={"provider": invalid_provider, "search_queries": ["harnyx"]},
    )

    with pytest.raises(ToolProviderError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "provider_failed"


@pytest.mark.anyio("asyncio")
async def test_proxy_enabled_tool_executor_does_not_record_provider_failure_for_proxy_policy_error(
    tmp_path: Path,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling(), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _ProxyPolicyFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="search_web",
        kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
    )

    with pytest.raises(PlatformToolProxyInvocationError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "miner_credential_missing"


@pytest.mark.anyio("asyncio")
async def test_proxy_enabled_tool_executor_records_budget_exceeded_receipt_without_provider_evidence(
    tmp_path: Path,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling(), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _BudgetFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="search_web",
        kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
    )

    with pytest.raises(BudgetExceededError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].outcome is ToolCallOutcome.BUDGET_EXCEEDED
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "budget_exhausted"
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()


@pytest.mark.anyio("asyncio")
async def test_proxy_enabled_tool_executor_keeps_no_provider_payload_failure_miner_owned_without_provider_evidence(
    tmp_path: Path,
) -> None:
    state = bootstrap._build_state(_settings_for_tooling("desearch"), progress_storage_root=tmp_path / "run-progress")
    batch_id = uuid4()
    session_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    _register_proxy_session(
        state,
        batch_id=batch_id,
        session_id=session_id,
        artifact_id=artifact_id,
        task_id=task_id,
    )
    platform = _ProviderFailingPlatformToolProxyClient()
    _, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform,
    )
    request = ToolInvocationRequest(
        session_id=session_id,
        token=TEST_SESSION_TOKEN,
        tool="search_web",
        kwargs={"search_queries": ["harnyx"]},
    )

    with pytest.raises(ToolProviderError):
        await tool_executor.execute(request)

    assert len(platform.calls) == 1
    receipts = tuple(state.receipt_log.for_session(session_id))
    assert len(receipts) == 1
    assert receipts[0].outcome is ToolCallOutcome.PROVIDER_ERROR
    assert receipts[0].details.extra is not None
    assert receipts[0].details.extra["platform_tool_proxy_error_code"] == "provider_failed"
    assert state.progress_tracker.consume_provider_failures(session_id) == ()
    assert state.progress_tracker.provider_evidence(batch_id) == ()


def test_build_state_prunes_stale_run_progress_dirs(tmp_path: Path) -> None:
    run_progress_root = tmp_path / "run-progress"
    stale_batch_id = uuid4()
    stale_dir = run_progress_root / str(stale_batch_id)
    stale_dir.mkdir(parents=True)
    stale_blob = stale_dir / "runs-000001.blob"
    stale_blob.write_bytes(b"stale")
    os.utime(stale_dir, (0, 0))
    os.utime(stale_blob, (0, 0))
    settings = Settings.model_construct(run_progress_retention_seconds=3600)

    state = bootstrap._build_state(settings, progress_storage_root=run_progress_root)

    assert state.progress_tracker.storage_root == run_progress_root
    assert not stale_dir.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("has_platform_client", [False, True])
async def test_build_runtime_recovers_artifact_storage_before_work_admission(
    has_platform_client: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recover the shared artifact storage pool before admitting any miner work."""

    class FakeSandboxManager:
        def __init__(self) -> None:
            self.cleanup_calls: list[dict[str, object]] = []

        def recover(self, *, sandbox_labels, sandbox_name_prefix):
            self.cleanup_calls.append({"labels": dict(sandbox_labels), "name_prefix": sandbox_name_prefix})

    from unittest.mock import Mock

    manager = FakeSandboxManager()

    validator_hotkey = Keypair.create_from_uri("//Alice")
    from unittest.mock import AsyncMock

    from harnyx_commons.rating_competition import RatingWorkPage

    platform_client = SimpleNamespace(poll_rating_comparisons=AsyncMock(return_value=RatingWorkPage(items=())))
    status_provider = SimpleNamespace(rating_worker_readiness=lambda: False)
    monkeypatch.setattr(
        bootstrap,
        "_build_external_clients",
        lambda _settings: (platform_client if has_platform_client else None, object(), validator_hotkey, object()),
    )
    monkeypatch.setattr(
        bootstrap,
        "_build_llm_clients",
        lambda _settings: bootstrap.RuntimeLlmClients(
            search_client=None,
            llm_provider_registry=object(),
            tool_embedding_provider=None,
            scoring_llm_provider=None,
            similarity_llm_provider=None,
            scoring_routes=object(),
            similarity_route=object(),
            similarity_request_extra_by_model={},
        ),
    )
    monkeypatch.setattr(bootstrap, "_build_proxy_tooling", lambda **_kwargs: (object(), object()))
    monkeypatch.setattr(
        bootstrap,
        "_build_services",
        lambda **_kwargs: (
            {entry.model: object() for entry in bootstrap._SCORING_SLOT_CONFIG.entries},
            object(),
            object(),
        ),
    )

    def build_factories(**_kwargs):
        assert manager.cleanup_calls
        return lambda _client: object(), lambda _client: object(), lambda: object()

    factories = Mock(side_effect=build_factories)
    monkeypatch.setattr(bootstrap, "_build_factories", factories)
    monkeypatch.setattr(
        bootstrap,
        "_build_http_dependencies",
        lambda **_kwargs: (lambda: object(), lambda: object(), status_provider, object()),
    )
    docker = object()
    identity = object()
    create_storage = Mock(return_value=manager)
    monkeypatch.setattr(bootstrap, "create_sandbox_manager", lambda **_kwargs: docker)
    monkeypatch.setattr(bootstrap, "inspect_current_validator_runtime", lambda: identity)
    monkeypatch.setattr(bootstrap, "ArtifactStorageSandboxManager", create_storage)
    settings = Settings.model_construct(
        validator_state_dir=tmp_path,
        artifact_iops=64, artifact_io_mib_per_second=8,
        run_progress_retention_seconds=3600,
    )

    runtime = bootstrap.build_runtime(settings)
    try:
        from unittest.mock import ANY

        create_storage.assert_called_once_with(
            docker,
            identity,
            state_dir=Path(bootstrap.DEFAULT_STATE_DIR),
            iops=64,
            bytes_per_second=8 * 1024**2,
            should_use_cgroup_isolation=ANY,
            on_cgroup_isolation_fallback=ANY,
        )
        should_use_cgroup_isolation = create_storage.call_args.kwargs["should_use_cgroup_isolation"]
        assert should_use_cgroup_isolation() is False
        assert runtime.cgroup_capability.enable() is True
        assert should_use_cgroup_isolation() is True
        runtime.cgroup_capability.disable()
        assert should_use_cgroup_isolation() is False
        assert runtime.sandbox_manager is manager
        assert runtime.cgroup_capability.enabled is False
        assert (runtime.rating_competition_worker is not None) is has_platform_client
        assert status_provider.rating_worker_readiness() is False
        if has_platform_client:
            runtime.rating_competition_worker.start()
            assert status_provider.rating_worker_readiness() is True
            await runtime.rating_competition_worker.stop()
            assert status_provider.rating_worker_readiness() is False
    finally:
        runtime.batch_blocking_executor.shutdown(wait=False, cancel_futures=True)

    assert manager.cleanup_calls == [
        {
            "labels": {"harnyx.sandbox.managed": "true", "harnyx.sandbox.owner": "validator"},
            "name_prefix": "harnyx-sandbox-",
        }
    ]


def test_create_scoring_service_does_not_require_vertex_config_at_bootstrap() -> None:
    settings = Settings.model_construct(
        rpc_listen_host="127.0.0.1",
        rpc_port=8100,
        llm=LlmSettings.model_construct(
            scoring_llm_provider="chutes",
            scoring_llm_temperature=None,
            scoring_llm_max_output_tokens=20480,
            chutes_api_key=SecretStr("test-key"),
        ),
        vertex=VertexSettings.model_construct(
            gcp_project_id=None,
            gcp_location=None,
            vertex_timeout_seconds=60.0,
            gcp_service_account_credential_b64=SecretStr(""),
        ),
        sandbox=SandboxSettings.model_construct(
            sandbox_image="harnyx-sandbox:test",
            sandbox_network="harnyx-sandbox-net",
            sandbox_pull_policy="always",
        ),
        platform_api=PlatformApiSettings.model_construct(
            platform_base_url=None,
            validator_public_base_url=None,
        ),
        observability=ObservabilitySettings.model_construct(
            enable_cloud_logging=False,
            gcp_project_id=None,
        ),
        subtensor=SubtensorSettings.model_construct(
            network="local",
            endpoint="ws://127.0.0.1:9945",
            netuid=1,
            wallet_name="harnyx-validator",
            hotkey_name="default",
            hotkey_mnemonic=None,
            wait_for_inclusion=True,
            wait_for_finalization=False,
            transaction_mode="immortal",
            transaction_period=None,
        ),
    )

    service = _create_scoring_service(
        settings,
        provider=SimpleNamespace(),
        scoring_route=ResolvedLlmRoute(
            surface="scoring",
            provider="chutes",
            model=bootstrap._DIRECT_SCORING_LLM_MODEL,
        ),
    )

    assert service is not None
    assert service._config.provider == "chutes"
    assert service._config.model == bootstrap._DIRECT_SCORING_LLM_MODEL
    assert service._config.fallback_models == ()
    assert service._config.reasoning_effort == bootstrap._SCORING_LLM_REASONING_EFFORT
    assert service._config.retry_policy == settings.llm.scoring_llm_retry_policy


def test_create_scoring_service_uses_effective_route_model_and_default_provider() -> None:
    settings = Settings.model_construct(
        rpc_listen_host="127.0.0.1",
        rpc_port=8100,
        llm=LlmSettings.model_construct(
            scoring_llm_provider="vertex",
            scoring_llm_temperature=None,
            scoring_llm_max_output_tokens=20480,
            chutes_api_key=SecretStr("test-key"),
        ),
        vertex=VertexSettings.model_construct(
            gcp_project_id="project",
            gcp_location="us-central1",
            vertex_timeout_seconds=60.0,
            gcp_service_account_credential_b64=SecretStr("vertex-creds"),
        ),
        sandbox=SandboxSettings.model_construct(
            sandbox_image="harnyx-sandbox:test",
            sandbox_network="harnyx-sandbox-net",
            sandbox_pull_policy="always",
        ),
        platform_api=PlatformApiSettings.model_construct(
            platform_base_url=None,
            validator_public_base_url=None,
        ),
        observability=ObservabilitySettings.model_construct(
            enable_cloud_logging=False,
            gcp_project_id=None,
        ),
        subtensor=SubtensorSettings.model_construct(
            network="local",
            endpoint="ws://127.0.0.1:9945",
            netuid=1,
            wallet_name="harnyx-validator",
            hotkey_name="default",
            hotkey_mnemonic=None,
            wait_for_inclusion=True,
            wait_for_finalization=False,
            transaction_mode="immortal",
            transaction_period=None,
        ),
    )

    service = _create_scoring_service(
        settings,
        provider=SimpleNamespace(),
        scoring_route=ResolvedLlmRoute(
            surface="scoring",
            provider="bedrock",
            model="custom/internal-model",
        ),
    )

    assert service._config.provider == "vertex"
    assert service._config.model == "custom/internal-model"
    assert service._config.fallback_models == ()
    assert service._config.retry_policy == settings.llm.scoring_llm_retry_policy


def test_similarity_model_override_participates_in_duplication_detection_route_override() -> None:
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            similarity_llm_provider="chutes",
            similarity_llm_model_override="moonshotai/Kimi-K2.5-TEE",
            llm_model_provider_overrides_json=json.dumps(
                {"duplication_detection": {"moonshotai/Kimi-K2.5-TEE": "bedrock"}}
            ),
        ),
    )

    route = bootstrap._resolve_similarity_judge_route(settings)

    assert route == ResolvedLlmRoute(
        surface="duplication_detection",
        provider="bedrock",
        model="moonshotai/Kimi-K2.5-TEE",
    )


@pytest.mark.parametrize("provider", ("bedrock",))
def test_default_similarity_chain_rejects_incompatible_builtin_provider(provider: str) -> None:
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            similarity_llm_provider=provider,
            similarity_llm_model_override=None,
            llm_model_provider_overrides_json=None,
        ),
    )

    with pytest.raises(ValueError, match="google/gemma-4-31B-turbo-TEE.*requires a Chutes, SayGM or custom"):
        bootstrap._resolve_similarity_judge_routes(settings)


def test_default_similarity_chain_routes_gemma_through_openrouter_and_chutes_fallbacks() -> None:
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            similarity_llm_provider="chutes",
            similarity_llm_model_override=None,
            llm_model_provider_overrides_json=json.dumps(
                {
                    "duplication_detection": {
                        "google/gemma-4-31B-turbo-TEE": "openrouter",
                    }
                }
            ),
        ),
    )

    routes = bootstrap._resolve_similarity_judge_routes(settings)

    assert tuple((route.model, route.provider) for route in routes) == (
        ("google/gemma-4-31B-turbo-TEE", "openrouter"),
        ("Qwen/Qwen4-35B-A3B-TEE", "chutes"),
        ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "chutes"),
        ("deepseek-ai/DeepSeek-V4-Pro-0813", "chutes"),
        ("zai-org/GLM-5.3", "chutes"),
        ("zai-org/GLM-5.2-TEE", "chutes"),
        ("Qwen/Qwen4-Max", "chutes"),
        ("moonshotai/Kimi-K3-TEE", "chutes"),
    )
    assert bootstrap._similarity_request_extra_by_model(routes) == {}


def test_explicit_similarity_override_preserves_deepseek_openrouter_ignored_providers() -> None:
    deepseek_model = "deepseek-ai/DeepSeek-V4-Flash-0731-TEE"
    settings = Settings.model_construct(
        llm=LlmSettings(
            _env_file=None,
            SIMILARITY_LLM_PROVIDER="chutes",
            SIMILARITY_LLM_MODEL_OVERRIDE=None,
            SIMILARITY_LLM_FALLBACK_MODELS_JSON=[deepseek_model],
            LLM_MODEL_PROVIDER_OVERRIDES_JSON=json.dumps(
                {
                    "duplication_detection": {
                        "google/gemma-4-31B-turbo-TEE": "openrouter",
                        deepseek_model: "openrouter",
                    }
                }
            ),
        ),
    )

    routes = bootstrap._resolve_similarity_judge_routes(settings)

    assert tuple((route.model, route.provider) for route in routes) == (
        ("google/gemma-4-31B-turbo-TEE", "openrouter"),
        (deepseek_model, "openrouter"),
    )
    assert bootstrap._similarity_request_extra_by_model(routes) == {
        deepseek_model: {
            "provider": {
                "ignore": [
                    "Baidu",
                    "Cloudflare",
                    "Decart",
                    "Io Net",
                    "OpenInference",
                    "Parasail",
                    "Sail Research",
                    "Together",
                ]
            }
        }
    }


def test_default_chutes_judge_models_have_static_pricing() -> None:
    """Future failure: adding a Chutes judge fallback without static pricing causes JudgeUsageMetadataError."""
    from harnyx_commons.llm.providers.chutes_pricing import CHUTES_STATIC_PRICING

    scoring_models = {
        model
        for entry in bootstrap._SCORING_SLOT_CONFIG.entries
        for model in (entry.model, *entry.fallback_models)
    }
    similarity_models = set(bootstrap._DUPLICATION_DETECTION_MODEL_CHAIN)

    missing = sorted((scoring_models | similarity_models) - set(CHUTES_STATIC_PRICING))
    assert missing == []


def test_default_similarity_chain_rejects_openrouter_for_unsupported_builtin_model() -> None:
    glm_model = "zai-org/GLM-5.2-TEE"
    settings = Settings.model_construct(
        llm=LlmSettings.model_construct(
            similarity_llm_provider="chutes",
            similarity_llm_model_override=None,
            llm_model_provider_overrides_json=json.dumps({"duplication_detection": {glm_model: "openrouter"}}),
        ),
    )

    with pytest.raises(
        ValueError,
        match="duplicate-preflight similarity OpenRouter route.*DeepSeek-V4-Flash-0731",
    ):
        bootstrap._resolve_similarity_judge_routes(settings)


class _Closable:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _CountingClosable:
    def __init__(self) -> None:
        self.close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1


class _ShutdownSpyExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[bool, bool]] = []

    def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
        self.calls.append((wait, cancel_futures))


@pytest.mark.anyio
async def test_close_runtime_resources_closes_llm_provider_registry() -> None:
    llm_provider_registry = _Closable()
    blocking_executor = _ShutdownSpyExecutor()
    runtime = SimpleNamespace(
        sandbox_manager=SimpleNamespace(close=lambda: None),
        batch_blocking_executor=blocking_executor,
        search_client=None,
        llm_provider_registry=llm_provider_registry,
        platform_tool_proxy_platform_client=None,
        scoring_llm_provider=None,
    )

    await close_runtime_resources(runtime)

    assert blocking_executor.calls == [(False, True)]
    assert llm_provider_registry.closed is True


@pytest.mark.anyio
async def test_close_runtime_resources_closes_registry_once() -> None:
    llm_provider_registry = _CountingClosable()
    blocking_executor = _ShutdownSpyExecutor()
    runtime = SimpleNamespace(
        sandbox_manager=SimpleNamespace(close=lambda: None),
        batch_blocking_executor=blocking_executor,
        search_client=None,
        llm_provider_registry=llm_provider_registry,
        platform_tool_proxy_platform_client=None,
        scoring_llm_provider=None,
    )

    await close_runtime_resources(runtime)

    assert blocking_executor.calls == [(False, True)]
    assert llm_provider_registry.close_calls == 1


@pytest.mark.anyio
async def test_close_runtime_resources_closes_platform_tool_proxy_client_once() -> None:
    closable = _CountingClosable()
    blocking_executor = _ShutdownSpyExecutor()
    runtime = SimpleNamespace(
        sandbox_manager=SimpleNamespace(close=lambda: None),
        batch_blocking_executor=blocking_executor,
        search_client=None,
        llm_provider_registry=closable,
        platform_tool_proxy_platform_client=closable,
        scoring_llm_provider=None,
    )

    await close_runtime_resources(runtime)

    assert blocking_executor.calls == [(False, True)]
    assert closable.close_calls == 1


def test_provider_evidence_accepts_expand_only_for_fetch():
    for tool, valid in [("fetch_page", True), ("search_web", False), ("search_ai", False)]:
        request = ToolInvocationRequest(session_id=uuid4(), token=TEST_SESSION_TOKEN, tool=tool,
                                        kwargs={"provider": "expand", "url": "https://example.com"})
        key = bootstrap._provider_key_from_request(request=request, search_provider_name="desearch")
        assert key == (("expand", "fetch_page") if valid else None)


@pytest.mark.parametrize("fallbacks", [("vendor/model-b", "vendor/model-a"), ()])
def test_env_fallback_overrides_reach_all_judge_services(
    monkeypatch: pytest.MonkeyPatch, fallbacks: tuple[str, ...],
) -> None:
    """Future failure: one scoring slot or duplicate judge keeps hard-coded fallbacks."""
    monkeypatch.setenv("SCORING_LLM_FALLBACK_MODELS_JSON", json.dumps(fallbacks))
    monkeypatch.setenv("SIMILARITY_LLM_FALLBACK_MODELS_JSON", json.dumps(fallbacks))
    monkeypatch.setenv("LLM_MODEL_PROVIDER_OVERRIDES_JSON", json.dumps({
        surface: {model: "openrouter" for model in fallbacks}
        for surface in ("scoring", "duplication_detection")
    }))
    settings = Settings.model_construct(llm=LlmSettings(_env_file=None))
    monkeypatch.setattr(bootstrap, "_build_weight_service", lambda *args, **kwargs: SimpleNamespace())
    routes = bootstrap._resolve_similarity_judge_routes(settings)
    slot_config = bootstrap._scoring_slot_config(settings)
    services, similarity, _ = bootstrap._build_services(
        resolved=settings,
        scoring_llm_provider=SimpleNamespace(),
        similarity_llm_provider=SimpleNamespace(),
        scoring_routes={
            entry.model: bootstrap._resolve_scoring_judge_route(settings, model=entry.model)
            for entry in slot_config.entries
        },
        similarity_route=routes[0],
        similarity_request_extra_by_model=bootstrap._similarity_request_extra_by_model(routes),
        subtensor_client=SimpleNamespace(),
        platform_client=SimpleNamespace(),
    )
    assert len(services) == 2
    assert all(service._config.fallback_models == fallbacks for service in services.values())
    assert similarity._config.fallback_models == fallbacks
    assert [(entry.model, entry.slot_limit) for entry in slot_config.entries] == [
        (entry.model, entry.slot_limit) for entry in bootstrap._SCORING_SLOT_CONFIG.entries
    ]
    assert [(route.model, route.provider) for route in routes[1:]] == [
        (model, "openrouter") for model in fallbacks
    ]


def test_fallback_overrides_skip_primary_without_discarding_other_candidates() -> None:
    """Future failure: overriding the similarity primary drops earlier explicit fallback entries."""
    primary = bootstrap._DIRECT_SCORING_LLM_MODEL
    settings = Settings.model_construct(llm=LlmSettings(
        _env_file=None,
        SCORING_LLM_FALLBACK_MODELS_JSON=["vendor/model-a", primary, "vendor/model-b"],
        SIMILARITY_LLM_MODEL_OVERRIDE=primary,
        SIMILARITY_LLM_FALLBACK_MODELS_JSON=["vendor/model-a", primary, "vendor/model-b"],
    ))
    assert bootstrap._scoring_slot_config(settings).entries[0].fallback_models == (
        "vendor/model-a", "vendor/model-b",
    )
    assert bootstrap._similarity_judge_fallback_models(settings) == ("vendor/model-a", "vendor/model-b")


@pytest.mark.anyio("asyncio")
async def test_env_similarity_chain_invokes_routed_candidates_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Future failure: configured fallback models never run, run out of order, or use the wrong provider."""
    fallbacks = ("vendor/model-b", "vendor/model-a")
    monkeypatch.setenv("SIMILARITY_LLM_FALLBACK_MODELS_JSON", json.dumps(fallbacks))
    monkeypatch.setenv("LLM_MODEL_PROVIDER_OVERRIDES_JSON", json.dumps({
        surface: {model: "openrouter" for model in fallbacks}
        for surface in ("scoring", "duplication_detection")
    }))
    settings = Settings.model_construct(llm=LlmSettings(_env_file=None))
    calls: list[tuple[str, str | None]] = []

    class FailingProvider:
        async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
            calls.append((request.model, request.provider))
            raise LlmProviderError("provider rejected")

    monkeypatch.setattr(
        bootstrap, "build_cached_llm_provider_registry",
        lambda **kwargs: SimpleNamespace(resolve=lambda name: FailingProvider()),
    )
    clients = bootstrap._build_llm_clients(settings)
    judge = bootstrap._create_similarity_judge(
        settings, clients.similarity_llm_provider,
        similarity_route=clients.similarity_route,
        request_extra_by_model=clients.similarity_request_extra_by_model,
    )
    with pytest.raises(LlmProviderError, match="provider rejected"):
        await judge.judge(SimilarityJudgeRequest(
            batch_id=uuid4(), candidate_artifact_id=uuid4(), reference_artifact_id=uuid4(),
            candidate_miner_uid=20, reference_miner_uid=10,
            reference_script="def answer(): return 'old'", candidate_diff="+def answer(): return 'new'",
        ))
    assert calls == [(bootstrap._DUPLICATION_DETECTION_LLM_MODEL, "chutes")] + [
        (model, "openrouter") for model in fallbacks
    ]

    # Scoring fallbacks use this same runtime router, independently of primary-route validation.
    assert clients.scoring_llm_provider is not None
    calls.clear()
    for model in fallbacks:
        with pytest.raises(LlmProviderError, match="provider rejected"):
            await clients.scoring_llm_provider.invoke(LlmRequest(
                provider="chutes", model=model, messages=(), temperature=None, max_output_tokens=None,
            ))
    assert calls == [(model, "openrouter") for model in fallbacks]
