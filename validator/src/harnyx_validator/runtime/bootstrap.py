"""Runtime wiring for the validator runtime."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol, cast, get_args, runtime_checkable
from uuid import UUID

import bittensor as bt

from harnyx_commons.application.session_manager import SessionManager
from harnyx_commons.cgroup_diagnostics import CgroupProbeReport
from harnyx_commons.clients import PLATFORM
from harnyx_commons.endpoint_execution import (
    DELEGATION_PATH,
    EndpointAuthority,
    verify_delegation,
)
from harnyx_commons.errors import ToolProviderError
from harnyx_commons.infrastructure.state.receipt_log import InMemoryReceiptLog
from harnyx_commons.infrastructure.state.session_registry import InMemorySessionRegistry
from harnyx_commons.infrastructure.state.token_registry import InMemoryTokenRegistry
from harnyx_commons.json_types import JsonObject
from harnyx_commons.llm.provider import LlmProviderPort
from harnyx_commons.llm.provider_factory import (
    CachedLlmProviderRegistry,
    build_cached_llm_provider_registry,
    build_routed_llm_provider,
)
from harnyx_commons.llm.provider_types import (
    BEDROCK_PROVIDER,
    CHUTES_PROVIDER,
    OPENROUTER_PROVIDER,
    parse_custom_openai_compatible_target,
)
from harnyx_commons.llm.routing import ResolvedLlmRoute, resolve_llm_route
from harnyx_commons.llm.tool_models import ALLOWED_TOOL_MODELS, parse_miner_selected_llm_provider_model
from harnyx_commons.miner_task_scoring import (
    EvaluationScoringConfig,
    EvaluationScoringService,
)
from harnyx_commons.sandbox.docker import CgroupIsolationSetupError, DockerSandboxManager
from harnyx_commons.sandbox.manager import SandboxManager
from harnyx_commons.sandbox.options import DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB, SandboxOptions
from harnyx_commons.sandbox.runtime import ContainerSecurity, build_sandbox_options, create_sandbox_manager
from harnyx_commons.sandbox.state import DEFAULT_STATE_DIR
from harnyx_commons.storage_diagnostics import StorageProbeReport
from harnyx_commons.tools.decision_models import DecisionQueryRequest
from harnyx_commons.tools.dto import ToolInvocationRequest, tool_payload_for_invocation
from harnyx_commons.tools.embedding_models import parse_miner_selected_embedding_provider_model
from harnyx_commons.tools.executor import ToolExecutor, ToolInvocationContext, ToolInvocationOutput, ToolInvoker
from harnyx_commons.tools.invocation_clients import build_optional_tool_embedding_provider
from harnyx_commons.tools.ports import AiSearchProviderPort, EmbeddingProviderPort, WebSearchProviderPort
from harnyx_commons.tools.runtime_invoker import (
    AiSearchProviderResolver,
    DecisionProviderResolver,
    EmbeddingProviderResolver,
    FetchPageProviderResolver,
    LlmProviderResolver,
    RerankProviderResolver,
    RuntimeToolInvoker,
    WebSearchProviderResolver,
    build_miner_sandbox_tool_invoker,
)
from harnyx_commons.tools.search_models import AiSearchProviderName, FetchProviderName, SearchProviderName
from harnyx_commons.tools.token_semaphore import DEFAULT_TOOL_CONCURRENCY_LIMITS, ToolConcurrencyLimiter
from harnyx_commons.tools.usage_tracker import UsageTracker
from harnyx_miner_sdk.endpoint_protocol import EndpointDelegation
from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV
from harnyx_validator.application.assigned_work import AssignedArtifactWork
from harnyx_validator.application.dto.evaluation import (
    MinerTaskBatchSpec,
    PlatformOwnedTaskExecution,
    PlatformOwnedTaskResult,
)
from harnyx_validator.application.dto.registration import ValidatorRegistrationMetadata
from harnyx_validator.application.endpoint_execution import ValidatorEndpointExecution
from harnyx_validator.application.evaluate_task_run import TaskRunOrchestrator, score_platform_execution
from harnyx_validator.application.invoke_entrypoint import EntrypointInvoker, SandboxClient
from harnyx_validator.application.platform_tool_proxy import (
    PlatformToolProxyProxyToolInvoker,
    PlatformToolProxyScopeRegistry,
)
from harnyx_validator.application.ports.evaluation_record import EvaluationRecordPort
from harnyx_validator.application.ports.platform import PlatformPort, PlatformToolProxyPlatformPort
from harnyx_validator.application.ports.subtensor import SubtensorClientPort
from harnyx_validator.application.rating_competition import RatingCompetitionService
from harnyx_validator.application.reference_selection import ReferenceJudge
from harnyx_validator.application.services.evaluation_batch_prep import (
    SANDBOX_CONTAINER_NAME_PREFIX,
    SANDBOX_LABELS,
    BatchExecutionPlanner,
    EvaluationBatchConfig,
)
from harnyx_validator.application.similarity_judge import SimilarityJudge, SimilarityJudgeConfig
from harnyx_validator.application.status import BatchActivityTracker, StatusProvider
from harnyx_validator.application.submit_weights import WeightSubmissionService
from harnyx_validator.infrastructure.artifact_storage import ArtifactStorageSandboxManager
from harnyx_validator.infrastructure.auth.sr25519 import BittensorSr25519InboundVerifier
from harnyx_validator.infrastructure.endpoint_client import SignedMinerEndpointClient
from harnyx_validator.infrastructure.http.routes import (
    StatusSigner,
    ToolRouteDeps,
    ValidatorControlDeps,
)
from harnyx_validator.infrastructure.platform.registration_client import (
    PlatformRegistrationClient,
    register_with_retry,
)
from harnyx_validator.infrastructure.state.evaluation_record import CompactEvaluationRecordStore
from harnyx_validator.infrastructure.state.run_progress import FileBackedRunProgress
from harnyx_validator.infrastructure.subtensor.client import RuntimeSubtensorClient
from harnyx_validator.infrastructure.subtensor.hotkey import create_wallet
from harnyx_validator.infrastructure.tools.platform_client import (
    AsyncPlatformToolProxyPlatformClient,
    HttpPlatformClient,
)
from harnyx_validator.runtime.agent_artifact import (
    create_platform_agent_resolver,
    prune_stale_platform_agents,
)
from harnyx_validator.runtime.cgroup_probe import (
    CGROUP_PROBE_AGENT_PATH,
    CGROUP_PROBE_LABELS,
    CgroupCapabilityState,
    CgroupProbeWorker,
    report_runtime_cgroup_fallback,
)
from harnyx_validator.runtime.platform_work_worker import (
    PlatformWorkWorker,
    ScoringExecutor,
    ScoringSlotConfig,
    ScoringSlotConfigEntry,
)
from harnyx_validator.runtime.rating_competition_worker import RatingCompetitionWorker
from harnyx_validator.runtime.registration_metadata import (
    inspect_current_validator_runtime,
    resolve_validator_registration_metadata,
)
from harnyx_validator.runtime.resource_usage import ValidatorResourceUsageProvider
from harnyx_validator.runtime.settings import Settings
from harnyx_validator.runtime.storage_probe import PROBE_IMAGE_BYTES, PROBE_POOL, StorageProbeWorker

logger = logging.getLogger("harnyx_validator.runtime")

_SANDBOX_CPUSET_MAX_CPUS = 4
_SANDBOX_CPUSET_LABEL = "harnyx.sandbox.cpuset_cpus"
_DIRECT_SCORING_LLM_MODEL = "google/gemma-4-31B-turbo-TEE"
_SCORING_LLM_REASONING_EFFORT = "high"
_DUPLICATION_DETECTION_MODEL_CHAIN = (
    "google/gemma-4-31B-turbo-TEE",
    "Qwen/Qwen4-35B-A3B-TEE",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.2-TEE",
    "Qwen/Qwen4-Max",
    "moonshotai/Kimi-K3-TEE",
)
_DUPLICATION_DETECTION_LLM_MODEL = _DUPLICATION_DETECTION_MODEL_CHAIN[0]
_DUPLICATION_DETECTION_FALLBACK_MODELS = _DUPLICATION_DETECTION_MODEL_CHAIN[1:]
_SCORING_FALLBACK_MODELS = (
    "google/gemma-4-26B-A4B-it-TEE",
    "Qwen/Qwen3.8-27B-TEE",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "zai-org/GLM-5.2-TEE",
    "moonshotai/Kimi-K3-TEE",
)
_SCORING_SLOT_CONFIG = ScoringSlotConfig(
    entries=(
        ScoringSlotConfigEntry(
            model="google/gemma-4-31B-turbo-TEE",
            slot_limit=10,
            fallback_models=_SCORING_FALLBACK_MODELS,
        ),
        ScoringSlotConfigEntry(
            model="Qwen/Qwen3.6-27B-TEE",
            slot_limit=10,
            fallback_models=_SCORING_FALLBACK_MODELS,
        ),
    )
)
_DUPLICATION_DETECTION_CHUTES_CHAIN_MODELS = frozenset(_DUPLICATION_DETECTION_MODEL_CHAIN)
_DUPLICATION_DETECTION_DEEPSEEK_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731-TEE"
_DUPLICATION_DETECTION_OPENROUTER_MODELS = frozenset({
    _DUPLICATION_DETECTION_LLM_MODEL,
    _DUPLICATION_DETECTION_DEEPSEEK_MODEL,
})
_DUPLICATION_DETECTION_DEEPSEEK_OPENROUTER_IGNORED_PROVIDERS = (
    "Baidu",
    "Cloudflare",
    "Decart",
    "Io Net",
    "OpenInference",
    "Parasail",
    "Sail Research",
    "Together",
)
_SEARCH_PROVIDER_TOOLS = frozenset(("search_web", "search_ai", "fetch_page"))
_MINER_SELECTED_SEARCH_PROVIDERS = frozenset(get_args(SearchProviderName))
_BATCH_BLOCKING_LANE_NAME = "validator-batch-blocking"


class _ProviderTrackingToolExecutor(ToolExecutor):
    def __init__(
        self,
        *,
        session_registry: InMemorySessionRegistry,
        receipt_log: InMemoryReceiptLog,
        usage_tracker: UsageTracker,
        tool_invoker: ToolInvoker,
        token_registry: InMemoryTokenRegistry,
        clock: Callable[[], datetime],
        progress: FileBackedRunProgress,
        search_provider_name: str | None,
    ) -> None:
        super().__init__(
            session_registry=session_registry,
            receipt_log=receipt_log,
            usage_tracker=usage_tracker,
            tool_invoker=tool_invoker,
            token_registry=token_registry,
            clock=clock,
        )
        self._progress = progress
        self._search_provider_name = search_provider_name

    async def _invoke_tool_output_async(
        self,
        request: ToolInvocationRequest,
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        provider_key = _provider_key_from_request(
            request=request,
            search_provider_name=self._search_provider_name,
        )
        try:
            response = await super()._invoke_tool_output_async(request, context=context)
        except ToolProviderError as exc:
            self._record_provider_call(request=request, provider_key=provider_key)
            if provider_key is not None:
                provider, model = provider_key
                self._progress.record_provider_failure(
                    session_id=request.session_id,
                    provider=provider,
                    model=model,
                    reason=_provider_failure_reason(exc),
                )
            raise
        self._record_provider_call(request=request, provider_key=provider_key)
        return response

    def _record_provider_call(
        self,
        *,
        request: ToolInvocationRequest,
        provider_key: tuple[str, str] | None,
    ) -> None:
        if provider_key is None:
            return
        provider, model = provider_key
        self._progress.record_provider_call(
            session_id=request.session_id,
            provider=provider,
            model=model,
        )


def _provider_failure_reason(exc: ToolProviderError) -> str:
    source = exc.__cause__ or exc
    reason = " ".join(str(source).split())
    return reason or type(source).__name__


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Aggregated runtime components for the validator service."""

    settings: Settings
    platform_hotkey: bt.Keypair
    sandbox_manager: ArtifactStorageSandboxManager
    cgroup_capability: CgroupCapabilityState
    batch_blocking_executor: Executor
    session_manager: SessionManager
    session_registry: InMemorySessionRegistry
    token_registry: InMemoryTokenRegistry
    receipt_log: InMemoryReceiptLog
    evaluation_records: EvaluationRecordPort
    progress_tracker: FileBackedRunProgress
    usage_tracker: UsageTracker
    search_client: WebSearchProviderPort | None
    llm_provider_registry: CachedLlmProviderRegistry
    tool_embedding_provider: EmbeddingProviderPort | None
    scoring_llm_provider: LlmProviderPort | None
    similarity_llm_provider: LlmProviderPort | None
    tool_invoker: ToolInvoker
    tool_executor: ToolExecutor
    tool_concurrency_limiter: ToolConcurrencyLimiter
    subtensor_client: SubtensorClientPort
    scoring_service: EvaluationScoringService
    similarity_judge: SimilarityJudge
    weight_submission_service: WeightSubmissionService
    create_entrypoint_invoker: Callable[[SandboxClient], EntrypointInvoker]
    create_evaluation_orchestrator: Callable[[SandboxClient], TaskRunOrchestrator]
    build_sandbox_options: Callable[[], SandboxOptions]
    platform_client: PlatformPort | None
    platform_tool_proxy_platform_client: PlatformToolProxyPlatformPort | None
    platform_tool_proxy_scopes: PlatformToolProxyScopeRegistry
    endpoint_execution: ValidatorEndpointExecution | None
    rating_competition_worker: RatingCompetitionWorker | None
    platform_work_worker: PlatformWorkWorker | None
    status_provider: StatusProvider
    registration_metadata: ValidatorRegistrationMetadata
    batch_activity: BatchActivityTracker
    tool_route_deps_provider: Callable[[], ToolRouteDeps]
    control_deps_provider: Callable[[], ValidatorControlDeps]
    inbound_auth_verifier: BittensorSr25519InboundVerifier

    def register_with_platform(self) -> None:
        _register_with_platform(
            self.settings,
            self.platform_hotkey,
            self.settings.platform_api.validator_public_base_url,
            metadata=self.registration_metadata,
            attempts=30,
            delay_seconds=2.0,
        )

    def refresh_platform_registration(self) -> None:
        _register_with_platform(
            self.settings,
            self.platform_hotkey,
            self.settings.platform_api.validator_public_base_url,
            metadata=self.registration_metadata,
            attempts=1,
            delay_seconds=0.0,
        )


def create_storage_probe_worker(runtime: RuntimeContext) -> StorageProbeWorker:
    def create_manager() -> ArtifactStorageSandboxManager:
        return ArtifactStorageSandboxManager(
            create_sandbox_manager(logger_name="harnyx_validator.storage_probe"),
            inspect_current_validator_runtime(),
            iops=runtime.settings.artifact_iops,
            bytes_per_second=runtime.settings.artifact_io_mib_per_second * 1024**2,
            pool_name=PROBE_POOL, image_bytes=PROBE_IMAGE_BYTES,
        )

    def report(result: StorageProbeReport) -> None:
        base = runtime.settings.platform_api.platform_base_url
        public_url = runtime.settings.platform_api.validator_public_base_url
        if not base or not public_url:
            raise RuntimeError("platform registration configuration unavailable for storage report")
        PlatformRegistrationClient(
            platform_base_url=base, hotkey=runtime.platform_hotkey, timeout_seconds=10,
        ).register(public_url, runtime.registration_metadata, storage_probe=result)

    return StorageProbeWorker(
        create_manager, report, iops=runtime.settings.artifact_iops,
        bytes_per_second=runtime.settings.artifact_io_mib_per_second * 1024**2,
    )


def _make_cgroup_probe_reporter(
    resolved: Settings,
    platform_hotkey: bt.Keypair,
    registration_metadata: ValidatorRegistrationMetadata,
) -> Callable[[CgroupProbeReport], None]:
    def report(result: CgroupProbeReport) -> None:
        base = resolved.platform_api.platform_base_url
        public_url = resolved.platform_api.validator_public_base_url
        if not base or not public_url:
            raise RuntimeError("platform registration configuration unavailable for cgroup report")
        PlatformRegistrationClient(
            platform_base_url=base, hotkey=platform_hotkey, timeout_seconds=10,
        ).register(public_url, registration_metadata, cgroup_probe=result)

    return report


def create_cgroup_probe_worker(runtime: RuntimeContext) -> CgroupProbeWorker:
    def create_manager() -> DockerSandboxManager:
        return create_sandbox_manager(logger_name="harnyx_validator.cgroup_probe")

    def build_options(container_name: str) -> SandboxOptions:
        base = runtime.build_sandbox_options()
        return replace(
            base,
            container_name=container_name,
            labels=dict(CGROUP_PROBE_LABELS),
            env={**base.env, EVALUATION_RESOURCE_POLICY_ENV: "1", "AGENT_PATH": CGROUP_PROBE_AGENT_PATH},
            query_memory_limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
            startup_delay_seconds=0.0,
        )

    return CgroupProbeWorker(
        capability=runtime.cgroup_capability,
        create_manager=create_manager,
        build_options=build_options,
        report=_make_cgroup_probe_reporter(
            runtime.settings,
            runtime.platform_hotkey,
            runtime.registration_metadata,
        ),
        limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
    )


@dataclass(frozen=True, slots=True)
class RuntimeLlmClients:
    search_client: WebSearchProviderPort | None
    llm_provider_registry: CachedLlmProviderRegistry
    tool_embedding_provider: EmbeddingProviderPort | None
    scoring_llm_provider: LlmProviderPort | None
    similarity_llm_provider: LlmProviderPort | None
    scoring_routes: Mapping[str, ResolvedLlmRoute]
    similarity_route: ResolvedLlmRoute
    similarity_request_extra_by_model: Mapping[str, JsonObject]


@dataclass(frozen=True, slots=True)
class InMemoryState:
    session_registry: InMemorySessionRegistry
    token_registry: InMemoryTokenRegistry
    receipt_log: InMemoryReceiptLog
    evaluation_records: EvaluationRecordPort
    progress_tracker: FileBackedRunProgress
    batch_activity: BatchActivityTracker
    usage_tracker: UsageTracker
    tool_concurrency_limiter: ToolConcurrencyLimiter
    session_manager: SessionManager
    platform_tool_proxy_scopes: PlatformToolProxyScopeRegistry


def build_runtime(settings: Settings | None = None) -> RuntimeContext:
    """Construct the runtime context shared across CLI commands."""
    resolved = settings or Settings.load()
    logger.info("loading validator runtime configuration", extra={"settings": resolved})

    state = _build_state(resolved)
    (
        platform_client,
        platform_tool_proxy_platform_client,
        platform_hotkey,
        subtensor_client,
    ) = _build_external_clients(resolved)

    llm_clients = _build_llm_clients(resolved)
    tool_invoker, tool_executor = _build_proxy_tooling(
        state=state,
        platform_tool_proxy_platform_client=platform_tool_proxy_platform_client,
    )

    scoring_services, similarity_judge, weight_submission_service = _build_services(
        resolved=resolved,
        scoring_llm_provider=llm_clients.scoring_llm_provider,
        similarity_llm_provider=llm_clients.similarity_llm_provider,
        scoring_routes=llm_clients.scoring_routes,
        similarity_route=llm_clients.similarity_route,
        similarity_request_extra_by_model=llm_clients.similarity_request_extra_by_model,
        subtensor_client=subtensor_client,
        platform_client=platform_client,
    )
    scoring_service = _direct_scoring_service(scoring_services)

    cgroup_capability = CgroupCapabilityState()
    registration_metadata = resolve_validator_registration_metadata()
    cgroup_probe_reporter = _make_cgroup_probe_reporter(resolved, platform_hotkey, registration_metadata)

    def _on_cgroup_isolation_fallback(exc: CgroupIsolationSetupError) -> None:
        report_runtime_cgroup_fallback(
            capability=cgroup_capability,
            exc=exc,
            report=cgroup_probe_reporter,
            limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
            stop=cgroup_capability.stop_event,
        )

    batch_config = EvaluationBatchConfig(artifact_parallelism=15, state_dir=DEFAULT_STATE_DIR)
    staging_state_dir = Path(batch_config.state_dir)
    docker_sandbox_manager = create_sandbox_manager(logger_name="harnyx_validator.sandbox")
    sandbox_manager = ArtifactStorageSandboxManager(
        docker_sandbox_manager,
        inspect_current_validator_runtime(),
        state_dir=staging_state_dir,
        iops=resolved.artifact_iops,
        bytes_per_second=resolved.artifact_io_mib_per_second * 1024**2,
        should_use_cgroup_isolation=lambda: cgroup_capability.enabled,
        on_cgroup_isolation_fallback=_on_cgroup_isolation_fallback,
    )
    sandbox_manager.recover(
        sandbox_labels=dict(SANDBOX_LABELS), sandbox_name_prefix=f"{SANDBOX_CONTAINER_NAME_PREFIX}-",
    )
    _run_validator_disk_cleanup(
        docker_manager=docker_sandbox_manager,
        sandbox_image=resolved.sandbox.sandbox_image,
        state_dir=staging_state_dir,
        retention_seconds=resolved.run_progress_retention_seconds,
        active_content_hashes=frozenset(),
    )
    entrypoint_factory, orchestrator_factory, options_factory = _build_factories(
        resolved=resolved,
        state=state,
        scoring_service=scoring_service,
    )
    (
        tool_route_provider,
        control_provider,
        status_provider,
        inbound_auth_verifier,
    ) = _build_http_dependencies(
        resolved=resolved,
        state=state,
        tool_executor=tool_executor,
        similarity_judge=similarity_judge,
        reference_judge=ReferenceJudge(scoring_service),
        validator_hotkey=platform_hotkey,
        platform_client=platform_client,
        platform_tool_proxy_platform_client=platform_tool_proxy_platform_client,
    )
    endpoint_execution = None
    if platform_client is not None:
        original_control_provider = control_provider
        validator_callback_base_url = resolved.platform_api.validator_public_base_url or ""

        async def authorize_delegation(delegation: EndpointDelegation) -> EndpointAuthority:
            await original_control_provider().auth(
                "POST",
                DELEGATION_PATH,
                delegation.body_utf8.encode(),
                f'Bittensor ss58="{delegation.platform_hotkey}",sig="{delegation.signature_hex}"',
            )
            return verify_delegation(delegation, delegation.platform_hotkey)

        endpoint_execution = ValidatorEndpointExecution(
            platform=platform_client,
            miner=SignedMinerEndpointClient(validator_hotkey=platform_hotkey),
            authorize_delegation=authorize_delegation,
            validator_hotkey=platform_hotkey.ss58_address,
            callback_base_url=validator_callback_base_url,
        )

        def execution_control_provider() -> ValidatorControlDeps:
            return replace(original_control_provider(), endpoint_execution=endpoint_execution)

        control_provider = execution_control_provider

    batch_blocking_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix=_BATCH_BLOCKING_LANE_NAME,
    )
    def periodic_cleanup(active_content_hashes: frozenset[str]) -> None:
        _run_validator_disk_cleanup(
            docker_manager=docker_sandbox_manager,
            sandbox_image=resolved.sandbox.sandbox_image,
            state_dir=staging_state_dir,
            retention_seconds=resolved.run_progress_retention_seconds,
            active_content_hashes=active_content_hashes,
        )

    platform_work_worker = _build_platform_work_worker(
        resolved=resolved,
        state=state,
        sandbox_manager=sandbox_manager,
        batch_blocking_executor=batch_blocking_executor,
        subtensor_client=subtensor_client,
        platform_client=platform_client,
        scoring_services=scoring_services,
        orchestrator_factory=orchestrator_factory,
        options_factory=options_factory,
        batch_config=batch_config,
        periodic_cleanup=periodic_cleanup,
    )

    rating_competition_worker = (
        RatingCompetitionWorker(platform_client, RatingCompetitionService(scoring_service))
        if platform_client is not None
        else None
    )
    if rating_competition_worker is not None:
        status_provider.rating_worker_readiness = rating_competition_worker.is_running

    return RuntimeContext(
        settings=resolved,
        platform_hotkey=platform_hotkey,
        sandbox_manager=sandbox_manager,
        cgroup_capability=cgroup_capability,
        batch_blocking_executor=batch_blocking_executor,
        session_manager=state.session_manager,
        session_registry=state.session_registry,
        token_registry=state.token_registry,
        receipt_log=state.receipt_log,
        evaluation_records=state.evaluation_records,
        progress_tracker=state.progress_tracker,
        usage_tracker=state.usage_tracker,
        search_client=llm_clients.search_client,
        llm_provider_registry=llm_clients.llm_provider_registry,
        tool_embedding_provider=llm_clients.tool_embedding_provider,
        scoring_llm_provider=llm_clients.scoring_llm_provider,
        similarity_llm_provider=llm_clients.similarity_llm_provider,
        tool_invoker=tool_invoker,
        tool_executor=tool_executor,
        tool_concurrency_limiter=state.tool_concurrency_limiter,
        subtensor_client=subtensor_client,
        scoring_service=scoring_service,
        similarity_judge=similarity_judge,
        weight_submission_service=weight_submission_service,
        create_entrypoint_invoker=entrypoint_factory,
        create_evaluation_orchestrator=orchestrator_factory,
        build_sandbox_options=options_factory,
        platform_client=platform_client,
        platform_tool_proxy_platform_client=platform_tool_proxy_platform_client,
        platform_tool_proxy_scopes=state.platform_tool_proxy_scopes,
        endpoint_execution=endpoint_execution,
        rating_competition_worker=rating_competition_worker,
        platform_work_worker=platform_work_worker,
        status_provider=status_provider,
        registration_metadata=registration_metadata,
        batch_activity=state.batch_activity,
        tool_route_deps_provider=tool_route_provider,
        control_deps_provider=control_provider,
        inbound_auth_verifier=inbound_auth_verifier,
    )


def _run_validator_disk_cleanup(
    *,
    docker_manager: DockerSandboxManager,
    sandbox_image: str,
    state_dir: Path,
    retention_seconds: int,
    active_content_hashes: frozenset[str],
) -> None:
    try:
        docker_manager.prune_dangling_images(current_image=sandbox_image)
    except Exception:
        logger.warning(
            "failed pruning superseded dangling sandbox images",
            extra={"sandbox_image": sandbox_image},
            exc_info=True,
        )
    try:
        retention_cutoff = datetime.now(UTC) - timedelta(seconds=retention_seconds)
        prune_stale_platform_agents(
            state_dir=state_dir,
            cutoff=retention_cutoff,
            active_content_hashes=active_content_hashes,
        )
    except Exception:
        logger.warning(
            "failed pruning stale platform agent directories",
            extra={"state_dir": str(state_dir)},
            exc_info=True,
        )


def _build_platform_work_worker(
    *,
    resolved: Settings,
    state: InMemoryState,
    sandbox_manager: SandboxManager,
    batch_blocking_executor: Executor,
    subtensor_client: SubtensorClientPort,
    platform_client: PlatformPort | None,
    scoring_services: Mapping[str, EvaluationScoringService],
    orchestrator_factory: Callable[[SandboxClient], TaskRunOrchestrator],
    options_factory: Callable[[], SandboxOptions],
    batch_config: EvaluationBatchConfig | None = None,
    periodic_cleanup: Callable[[frozenset[str]], None] | None = None,
) -> PlatformWorkWorker | None:
    if platform_client is None:
        return None
    agent_resolver = create_platform_agent_resolver(platform_client)
    config = batch_config or EvaluationBatchConfig(artifact_parallelism=15)
    planner = BatchExecutionPlanner(
        subtensor_client=subtensor_client,
        sandbox_manager=sandbox_manager,
        session_manager=state.session_manager,
        evaluation_records=state.evaluation_records,
        receipt_log=state.receipt_log,
        blocking_executor=batch_blocking_executor,
        orchestrator_factory=orchestrator_factory,
        sandbox_options_factory=options_factory,
        agent_resolver=agent_resolver,
        progress=state.progress_tracker,
        activity=state.batch_activity,
        config=config,
        platform_tool_proxy_scopes=state.platform_tool_proxy_scopes,
    )

    async def execute_artifact_assignments(
        artifact_id: UUID,
        assigned_work: AssignedArtifactWork,
        close_requested: asyncio.Event,
        result_queue: asyncio.Queue[PlatformOwnedTaskResult | PlatformOwnedTaskExecution],
    ) -> None:
        first_assignment = await assigned_work.take_for_startup()
        if first_assignment.artifact.artifact_id != artifact_id:
            raise ValueError("platform work artifact queue received mismatched first assignment")
        initial_assignments = [first_assignment]
        while True:
            try:
                assignment = assigned_work.take_nowait_for_startup()
            except asyncio.QueueEmpty:
                break
            if assignment.artifact.artifact_id != artifact_id:
                raise ValueError("platform work artifact queue received mismatched assignment")
            initial_assignments.append(assignment)
        batch = MinerTaskBatchSpec(
            batch_id=first_assignment.batch_id,
            cutoff_at="platform-owned",
            created_at="platform-owned",
            tasks=tuple(assignment.task for assignment in initial_assignments),
            artifacts=(first_assignment.artifact,),
        )
        run_ctx = planner.build_run_context(batch)
        _, scheduler = planner.prepare_execution(run_ctx, batch)
        await scheduler.run_assigned_artifact_queue(
            batch_id=first_assignment.batch_id,
            artifact=first_assignment.artifact,
            initial_assignments=tuple(initial_assignments),
            assigned_work=assigned_work,
            close_requested=close_requested,
            result_queue=result_queue,
        )

    score_execution_by_model = {
        model: _score_platform_execution_with(scoring_service) for model, scoring_service in scoring_services.items()
    }
    return PlatformWorkWorker(
        platform=platform_client,
        execute_artifact_assignments=execute_artifact_assignments,
        score_execution_by_model=score_execution_by_model,
        scoring_slot_config=_scoring_slot_config(resolved),
        target_concurrency=45,
        max_active_artifacts=config.artifact_parallelism,
        submission_store=state.progress_tracker,
        periodic_cleanup=periodic_cleanup,
        cleanup_interval_seconds=resolved.run_progress_cleanup_interval_seconds,
    )


def _score_platform_execution_with(scoring_service: EvaluationScoringService) -> ScoringExecutor:
    async def score(execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        return await score_platform_execution(
            scoring_service,
            execution,
            convert_scoring_error=True,
        )

    return score


def _direct_scoring_service(
    scoring_services: Mapping[str, EvaluationScoringService],
) -> EvaluationScoringService:
    return scoring_services[_DIRECT_SCORING_LLM_MODEL]


def _build_state(
    settings: Settings,
    *,
    progress_storage_root: Path | None = None,
) -> InMemoryState:
    session_registry = InMemorySessionRegistry()
    token_registry = InMemoryTokenRegistry()
    receipt_log = InMemoryReceiptLog()
    evaluation_records = CompactEvaluationRecordStore()
    progress_tracker = FileBackedRunProgress(
        storage_root=progress_storage_root or settings.validator_state_dir / "run-progress",
    )
    retention_cutoff = datetime.now(UTC) - timedelta(seconds=settings.run_progress_retention_seconds)
    progress_tracker.recover_retained(retention_cutoff)
    progress_tracker.prune_stale_batch_dirs_older_than(retention_cutoff)
    batch_activity = BatchActivityTracker()
    tool_concurrency_limiter = ToolConcurrencyLimiter(DEFAULT_TOOL_CONCURRENCY_LIMITS)
    usage_tracker = UsageTracker()
    session_manager = SessionManager(session_registry, token_registry)
    platform_tool_proxy_scopes = PlatformToolProxyScopeRegistry()
    return InMemoryState(
        session_registry=session_registry,
        token_registry=token_registry,
        receipt_log=receipt_log,
        evaluation_records=evaluation_records,
        progress_tracker=progress_tracker,
        batch_activity=batch_activity,
        usage_tracker=usage_tracker,
        tool_concurrency_limiter=tool_concurrency_limiter,
        session_manager=session_manager,
        platform_tool_proxy_scopes=platform_tool_proxy_scopes,
    )


def _build_external_clients(
    settings: Settings,
) -> tuple[PlatformPort, PlatformToolProxyPlatformPort, bt.Keypair, SubtensorClientPort]:
    platform_client, platform_tool_proxy_client, platform_hotkey = _create_platform_client(settings)
    subtensor_client = _build_subtensor_client(settings)
    return platform_client, platform_tool_proxy_client, platform_hotkey, subtensor_client


def _scoring_slot_config(settings: Settings) -> ScoringSlotConfig:
    fallback_models = settings.llm.scoring_llm_fallback_models
    if fallback_models is None:
        return _SCORING_SLOT_CONFIG
    return ScoringSlotConfig(
        entries=tuple(
            replace(entry, fallback_models=tuple(model for model in fallback_models if model != entry.model))
            for entry in _SCORING_SLOT_CONFIG.entries
        )
    )


def _build_llm_clients(settings: Settings) -> RuntimeLlmClients:
    similarity_routes = _resolve_similarity_judge_routes(settings)
    llm_provider_registry = build_cached_llm_provider_registry(
        llm_settings=settings.llm,
        bedrock_settings=settings.bedrock,
        vertex_settings=settings.vertex,
    )
    scoring_routes = {
        entry.model: _resolve_scoring_judge_route(settings, model=entry.model)
        for entry in _scoring_slot_config(settings).entries
    }
    similarity_route = similarity_routes[0]
    scoring_provider = build_routed_llm_provider(
        surface="scoring",
        default_provider=settings.llm.scoring_llm_provider,
        llm_settings=settings.llm,
        allowed_providers={"bedrock", "chutes", "openrouter", "vertex", "saygm"},
        allow_custom_openai_compatible=True,
        provider_registry=llm_provider_registry,
    )
    similarity_provider = build_routed_llm_provider(
        surface="duplication_detection",
        default_provider=settings.llm.similarity_llm_provider,
        llm_settings=settings.llm,
        allowed_providers={"bedrock", "chutes", "openrouter", "vertex", "saygm"},
        allow_custom_openai_compatible=True,
        provider_registry=llm_provider_registry,
    )
    return RuntimeLlmClients(
        search_client=None,
        llm_provider_registry=llm_provider_registry,
        tool_embedding_provider=build_optional_tool_embedding_provider(settings.llm),
        scoring_llm_provider=scoring_provider,
        similarity_llm_provider=similarity_provider,
        scoring_routes=scoring_routes,
        similarity_route=similarity_route,
        similarity_request_extra_by_model=_similarity_request_extra_by_model(similarity_routes),
    )


def _resolve_scoring_judge_route(settings: Settings, *, model: str) -> ResolvedLlmRoute:
    if settings.llm.scoring_llm_provider == BEDROCK_PROVIDER:
        raise ValueError("SCORING_LLM_PROVIDER='bedrock' is not supported")
    return resolve_llm_route(
        surface="scoring",
        default_provider=settings.llm.scoring_llm_provider,
        model=model,
        overrides=settings.llm.llm_model_provider_overrides,
        allowed_providers={"bedrock", "chutes", "openrouter", "vertex", "saygm"},
        allow_custom_openai_compatible=True,
    )


def _resolve_similarity_judge_route(
    settings: Settings,
    *,
    model: str | None = None,
) -> ResolvedLlmRoute:
    return resolve_llm_route(
        surface="duplication_detection",
        default_provider=settings.llm.similarity_llm_provider,
        model=model or _effective_similarity_llm_model(settings),
        overrides=settings.llm.llm_model_provider_overrides,
        allowed_providers={"bedrock", "chutes", "openrouter", "vertex", "saygm"},
        allow_custom_openai_compatible=True,
    )


def _resolve_similarity_judge_routes(settings: Settings) -> tuple[ResolvedLlmRoute, ...]:
    models = (
        _effective_similarity_llm_model(settings),
        *_similarity_judge_fallback_models(settings),
    )
    routes = tuple(_resolve_similarity_judge_route(settings, model=model) for model in models)
    for route in routes:
        if route.provider == OPENROUTER_PROVIDER:
            if route.model not in _DUPLICATION_DETECTION_CHUTES_CHAIN_MODELS:
                continue
            if route.model in _DUPLICATION_DETECTION_OPENROUTER_MODELS:
                continue
            supported_models = ", ".join(sorted(_DUPLICATION_DETECTION_OPENROUTER_MODELS))
            raise ValueError(
                "duplicate-preflight similarity OpenRouter route supports only "
                f"{supported_models}; resolved model was {route.model!r}"
            )
        if route.model not in _DUPLICATION_DETECTION_CHUTES_CHAIN_MODELS:
            continue
        if route.provider in {CHUTES_PROVIDER, "saygm"}:
            continue
        if parse_custom_openai_compatible_target(route.provider) is not None:
            continue
        raise ValueError(
            f"duplicate-preflight similarity model {route.model!r} requires a Chutes, SayGM or custom "
            f"OpenAI-compatible route; resolved provider was {route.provider!r}"
        )
    return routes


def _similarity_request_extra_by_model(
    routes: tuple[ResolvedLlmRoute, ...],
) -> dict[str, JsonObject]:
    return {
        route.model: {"provider": {"ignore": list(_DUPLICATION_DETECTION_DEEPSEEK_OPENROUTER_IGNORED_PROVIDERS)}}
        for route in routes
        if route.provider == OPENROUTER_PROVIDER and route.model == _DUPLICATION_DETECTION_DEEPSEEK_MODEL
    }


def _effective_similarity_llm_model(settings: Settings) -> str:
    override = settings.llm.similarity_llm_model_override_value
    if override is not None:
        return override
    return _DUPLICATION_DETECTION_LLM_MODEL


def _similarity_judge_fallback_models(settings: Settings) -> tuple[str, ...]:
    if settings.llm.similarity_llm_fallback_models is not None:
        return tuple(
            model for model in settings.llm.similarity_llm_fallback_models
            if model != _effective_similarity_llm_model(settings)
        )
    return _fallback_tail_after_primary(
        primary_model=_effective_similarity_llm_model(settings),
        ordered_models=(_DUPLICATION_DETECTION_LLM_MODEL, *_DUPLICATION_DETECTION_FALLBACK_MODELS),
        fallback_tail=_DUPLICATION_DETECTION_FALLBACK_MODELS,
    )


def _fallback_tail_after_primary(
    *,
    primary_model: str,
    ordered_models: tuple[str, ...],
    fallback_tail: tuple[str, ...],
) -> tuple[str, ...]:
    try:
        primary_index = ordered_models.index(primary_model)
    except ValueError:
        return fallback_tail
    return ordered_models[primary_index + 1 :]


def _build_proxy_tooling(
    *,
    state: InMemoryState,
    platform_tool_proxy_platform_client: PlatformToolProxyPlatformPort,
) -> tuple[ToolInvoker, ToolExecutor]:
    local_invoker = build_miner_sandbox_tool_invoker(
        state.receipt_log,
        web_search_client=None,
        web_search_provider_name=None,
        llm_provider=None,
        llm_provider_name=None,
        allowed_models=ALLOWED_TOOL_MODELS,
    )
    tool_invoker = PlatformToolProxyProxyToolInvoker(
        local_invoker=local_invoker,
        platform_tool_proxy_platform=platform_tool_proxy_platform_client,
        scopes=state.platform_tool_proxy_scopes,
    )
    return tool_invoker, ToolExecutor(
        session_registry=state.session_registry,
        receipt_log=state.receipt_log,
        usage_tracker=state.usage_tracker,
        tool_invoker=tool_invoker,
        token_registry=state.token_registry,
        clock=_clock,
        image_uploader=tool_invoker.upload_image,
    )


def _build_local_provider_tooling(
    *,
    state: InMemoryState,
    resolved: Settings,
    search_client: WebSearchProviderPort | None,
    ai_search_client: AiSearchProviderPort | None,
    tool_embedding_provider: EmbeddingProviderPort | None = None,
    web_search_provider_resolver: WebSearchProviderResolver | None = None,
    fetch_page_provider_resolver: FetchPageProviderResolver | None = None,
    ai_search_provider_resolver: AiSearchProviderResolver | None = None,
    llm_provider_resolver: LlmProviderResolver | None = None,
    embedding_provider_resolver: EmbeddingProviderResolver | None = None,
    decision_provider_resolver: DecisionProviderResolver | None = None,
    rerank_provider_resolver: RerankProviderResolver | None = None,
) -> tuple[ToolInvoker, ToolExecutor]:
    local_invoker = build_miner_sandbox_tool_invoker(
        state.receipt_log,
        web_search_client=search_client,
        ai_search_client=ai_search_client,
        web_search_provider_name=resolved.llm.search_provider,
        web_search_provider_resolver=web_search_provider_resolver,
        fetch_page_provider_resolver=fetch_page_provider_resolver,
        ai_search_provider_resolver=ai_search_provider_resolver,
        llm_provider_resolver=llm_provider_resolver,
        embedding_provider=tool_embedding_provider,
        embedding_provider_name=resolved.llm.tool_embedding_provider if tool_embedding_provider is not None else None,
        embedding_provider_resolver=embedding_provider_resolver,
        decision_provider_resolver=decision_provider_resolver,
        rerank_provider_resolver=rerank_provider_resolver,
        allowed_models=ALLOWED_TOOL_MODELS,
    )
    return local_invoker, _ProviderTrackingToolExecutor(
        session_registry=state.session_registry,
        receipt_log=state.receipt_log,
        usage_tracker=state.usage_tracker,
        tool_invoker=local_invoker,
        token_registry=state.token_registry,
        clock=_clock,
        progress=state.progress_tracker,
        search_provider_name=resolved.llm.search_provider,
    )


def _build_services(
    *,
    resolved: Settings,
    scoring_llm_provider: LlmProviderPort | None,
    similarity_llm_provider: LlmProviderPort | None,
    scoring_routes: Mapping[str, ResolvedLlmRoute],
    similarity_route: ResolvedLlmRoute,
    similarity_request_extra_by_model: Mapping[str, JsonObject],
    subtensor_client: SubtensorClientPort,
    platform_client: PlatformPort,
) -> tuple[dict[str, EvaluationScoringService], SimilarityJudge, WeightSubmissionService]:
    scoring_services = {
        entry.model: _create_scoring_service(
            resolved,
            scoring_llm_provider,
            scoring_route=scoring_routes[entry.model],
            fallback_models=entry.fallback_models,
        )
        for entry in _scoring_slot_config(resolved).entries
    }
    similarity_judge = _create_similarity_judge(
        resolved,
        similarity_llm_provider,
        similarity_route=similarity_route,
        request_extra_by_model=similarity_request_extra_by_model,
    )
    weight_submission_service = _build_weight_service(
        resolved,
        subtensor_client=subtensor_client,
        platform_client=platform_client,
    )
    return scoring_services, similarity_judge, weight_submission_service


def _build_factories(
    *,
    resolved: Settings,
    state: InMemoryState,
    scoring_service: EvaluationScoringService,
) -> tuple[
    Callable[[SandboxClient], EntrypointInvoker],
    Callable[[SandboxClient], TaskRunOrchestrator],
    Callable[[], SandboxOptions],
]:
    entrypoint_factory = _make_entrypoint_factory(state.session_registry, state.token_registry, state.receipt_log)
    orchestrator_factory = _make_orchestrator_factory(
        state.receipt_log,
        state.session_registry,
        scoring_service,
        entrypoint_factory,
    )
    options_factory = _make_options_factory(resolved)
    return entrypoint_factory, orchestrator_factory, options_factory


def _build_http_dependencies(
    *,
    resolved: Settings,
    state: InMemoryState,
    tool_executor: ToolExecutor,
    similarity_judge: SimilarityJudge,
    reference_judge: ReferenceJudge,
    validator_hotkey: bt.Keypair,
    platform_client: PlatformPort,
    platform_tool_proxy_platform_client: PlatformToolProxyPlatformPort,
) -> tuple[
    Callable[[], ToolRouteDeps],
    Callable[[], ValidatorControlDeps],
    StatusProvider,
    BittensorSr25519InboundVerifier,
]:
    status_provider = StatusProvider()
    resource_usage_provider = ValidatorResourceUsageProvider()
    inbound_auth = _build_inbound_auth(resolved, status_provider=status_provider)
    tool_route_provider = _make_dependency_provider(
        tool_executor,
        state.tool_concurrency_limiter,
    )
    control_provider = _make_control_provider(
        resolved,
        status_provider,
        inbound_auth,
        validator_hotkey,
        resource_usage_provider,
        state.batch_activity,
        similarity_judge,
        platform_tool_proxy_platform_client,
        state.platform_tool_proxy_scopes,
        reference_judge,
    )
    return tool_route_provider, control_provider, status_provider, inbound_auth


def _create_platform_client(settings: Settings) -> tuple[PlatformPort, PlatformToolProxyPlatformPort, bt.Keypair]:
    base_url = settings.platform_api.platform_base_url
    if not base_url:
        raise RuntimeError("PLATFORM_BASE_URL must be configured")
    base_url_str = str(base_url)
    wallet = create_wallet(settings.subtensor)
    hotkey = wallet.hotkey
    if hotkey is None:
        raise RuntimeError("wallet hotkey is unavailable for platform signing")
    normalized_base = base_url_str.rstrip("/") or base_url_str
    client = HttpPlatformClient(
        base_url=normalized_base,
        hotkey=hotkey,
        timeout_seconds=PLATFORM.timeout_seconds,
    )
    platform_tool_proxy_client = AsyncPlatformToolProxyPlatformClient(
        base_url=normalized_base,
        hotkey=hotkey,
    )
    return client, platform_tool_proxy_client, hotkey


def _register_with_platform(
    settings: Settings,
    hotkey: bt.Keypair,
    public_url: str | None,
    *,
    metadata: ValidatorRegistrationMetadata,
    attempts: int,
    delay_seconds: float,
) -> None:
    if not public_url:
        raise RuntimeError("VALIDATOR_PUBLIC_BASE_URL must be configured")
    base = settings.platform_api.platform_base_url
    if not base:
        raise RuntimeError("PLATFORM_BASE_URL must be configured for registration")
    logger.info(
        "registering validator with platform",
        extra={
            "data": {
                "platform_base_url": base.rstrip("/"),
                "validator_public_base_url": public_url.rstrip("/"),
                "validator_hotkey_ss58": hotkey.ss58_address,
            }
        },
    )
    client = PlatformRegistrationClient(
        platform_base_url=base.rstrip("/"),
        hotkey=hotkey,
        timeout_seconds=PLATFORM.timeout_seconds,
    )
    register_with_retry(
        client,
        public_url.rstrip("/"),
        metadata=metadata,
        attempts=attempts,
        delay_seconds=delay_seconds,
    )


def _build_subtensor_client(resolved: Settings) -> SubtensorClientPort:
    client = RuntimeSubtensorClient(resolved.subtensor)
    try:
        client.connect()
    except Exception as exc:
        logger.warning("subtensor client initialization failed", exc_info=exc)
    return client


def _provider_key_from_request(
    *,
    request: ToolInvocationRequest,
    search_provider_name: str | None,
) -> tuple[str, str] | None:
    payload = _payload_for_evidence(request)
    has_explicit_provider = "provider" in payload
    if request.tool in _SEARCH_PROVIDER_TOOLS:
        selected_provider = _explicit_search_provider(payload, tool=request.tool)
        if selected_provider is not None:
            return selected_provider, request.tool
        if has_explicit_provider:
            return None
        if search_provider_name is None:
            return None
        return search_provider_name, request.tool
    if request.tool == "embed_text":
        return _explicit_embedding_provider_model(payload)
    if request.tool == "rerank":
        try:
            from harnyx_commons.tools.rerank_models import RerankRequest
            rerank = RerankRequest.model_validate(payload)
            return rerank.provider, rerank.model
        except ValueError:
            return None
    if request.tool == "decision_query":
        return _explicit_decision_provider_model(payload)
    if request.tool != "llm_chat":
        return None
    return _explicit_llm_provider_model(payload)


def _payload_for_evidence(request: ToolInvocationRequest) -> Mapping[str, object]:
    try:
        return tool_payload_for_invocation(request)
    except (TypeError, ValueError):
        return {}


def _explicit_search_provider(
    payload: Mapping[str, object], *, tool: str = "search_web"
) -> FetchProviderName | None:
    raw_provider = payload.get("provider")
    if not isinstance(raw_provider, str):
        return None
    supported = (
        get_args(FetchProviderName) if tool == "fetch_page"
        else get_args(AiSearchProviderName) if tool == "search_ai"
        else _MINER_SELECTED_SEARCH_PROVIDERS
    )
    if raw_provider not in supported:
        return None
    return cast(FetchProviderName, raw_provider)


def _explicit_llm_provider_model(payload: Mapping[str, object]) -> tuple[str, str] | None:
    raw_provider = payload.get("provider")
    if not isinstance(raw_provider, str):
        return None
    raw_model = payload.get("model")
    model = raw_model if isinstance(raw_model, str) else None
    try:
        selected = parse_miner_selected_llm_provider_model(provider=raw_provider, model=model)
    except ValueError:
        return None
    return selected.provider, selected.model


def _explicit_embedding_provider_model(payload: Mapping[str, object]) -> tuple[str, str] | None:
    raw_provider = payload.get("provider")
    if not isinstance(raw_provider, str):
        return None
    raw_model = payload.get("model")
    model = raw_model if isinstance(raw_model, str) else None
    try:
        selected = parse_miner_selected_embedding_provider_model(provider=raw_provider, model=model)
    except ValueError:
        return None
    return selected.provider, selected.model


def _explicit_decision_provider_model(payload: Mapping[str, object]) -> tuple[str, str] | None:
    try:
        selected = DecisionQueryRequest.model_validate(payload)
    except ValueError:
        return None
    return selected.provider, selected.model


def _make_dependency_provider(
    tool_executor: ToolExecutor,
    tool_concurrency_limiter: ToolConcurrencyLimiter,
) -> Callable[[], ToolRouteDeps]:
    def provider() -> ToolRouteDeps:
        return ToolRouteDeps(
            tool_executor=tool_executor,
            tool_concurrency_limiter=tool_concurrency_limiter,
        )

    return provider


def _make_control_provider(
    settings: Settings,
    status_provider: StatusProvider,
    inbound_auth: BittensorSr25519InboundVerifier,
    validator_hotkey: bt.Keypair,
    resource_usage_provider: ValidatorResourceUsageProvider | None = None,
    batch_activity: BatchActivityTracker | None = None,
    similarity_judge: SimilarityJudge | None = None,
    platform_tool_proxy_platform_client: PlatformToolProxyPlatformPort | None = None,
    platform_tool_proxy_scopes: PlatformToolProxyScopeRegistry | None = None,
    reference_judge: ReferenceJudge | None = None,
) -> Callable[[], ValidatorControlDeps]:
    effective_resource_usage_provider = resource_usage_provider or ValidatorResourceUsageProvider()
    is_chutes_configured = bool(settings.chutes_api_key_value.strip())
    is_openrouter_configured = bool(settings.openrouter_api_key_value.strip())

    async def auth(
        method: str,
        path_qs: str,
        body: bytes,
        authorization_header: str | None,
    ) -> str:
        return await asyncio.to_thread(
            _verify_request,
            inbound_auth,
            method=method,
            path_qs=path_qs,
            body=body,
            authorization_header=authorization_header,
        )

    def provider() -> ValidatorControlDeps:
        return ValidatorControlDeps(
            status_provider=status_provider,
            auth=auth,
            validator_hotkey=cast(StatusSigner, validator_hotkey),
            resource_usage_provider=effective_resource_usage_provider,
            batch_activity=batch_activity or BatchActivityTracker(),
            is_chutes_configured=is_chutes_configured,
            is_openrouter_configured=is_openrouter_configured,
            platform_tool_proxy_platform=platform_tool_proxy_platform_client,
            platform_tool_proxy_scopes=platform_tool_proxy_scopes,
            similarity_judge=similarity_judge,
            reference_judge=reference_judge,
        )

    return provider


def _make_entrypoint_factory(
    session_registry: InMemorySessionRegistry,
    token_registry: InMemoryTokenRegistry,
    receipt_log: InMemoryReceiptLog,
) -> Callable[[SandboxClient], EntrypointInvoker]:
    def factory(client: SandboxClient) -> EntrypointInvoker:
        return EntrypointInvoker(
            session_registry=session_registry,
            sandbox_client=client,
            token_registry=token_registry,
            receipt_log=receipt_log,
        )

    return factory


def _make_orchestrator_factory(
    receipt_log: InMemoryReceiptLog,
    session_registry: InMemorySessionRegistry,
    scoring_service: EvaluationScoringService,
    entrypoint_factory: Callable[[SandboxClient], EntrypointInvoker],
) -> Callable[[SandboxClient], TaskRunOrchestrator]:
    def factory(client: SandboxClient) -> TaskRunOrchestrator:
        invoker = entrypoint_factory(client)
        return TaskRunOrchestrator(
            entrypoint_invoker=invoker,
            receipt_log=receipt_log,
            scoring_service=scoring_service,
            session_registry=session_registry,
            clock=_clock,
        )

    return factory


def _make_options_factory(resolved: Settings) -> Callable[[], SandboxOptions]:
    allowed_cpu_ids = sorted(os.sched_getaffinity(0))
    selected_cpu_ids = allowed_cpu_ids[:_SANDBOX_CPUSET_MAX_CPUS]
    cpuset_cpus = ",".join(str(cpu_id) for cpu_id in selected_cpu_ids)
    logger.info(
        "configured shared sandbox CPU set",
        extra={
            "data": {
                "sandbox_cpuset_cpus": cpuset_cpus,
                "sandbox_cpuset_max_cpus": _SANDBOX_CPUSET_MAX_CPUS,
            },
        },
    )

    def factory() -> SandboxOptions:
        base_options = build_sandbox_options(
            image=resolved.sandbox.sandbox_image,
            network=resolved.sandbox.sandbox_network,
            pull_policy=resolved.sandbox.sandbox_pull_policy,
            rpc_port=resolved.rpc_port,
            container_name="harnyx-sandbox-smoke",
            labels={_SANDBOX_CPUSET_LABEL: cpuset_cpus},
            security=ContainerSecurity(memory="1536m"),
            extra_env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
            query_memory_limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
        )
        return replace(
            base_options,
            extra_args=base_options.extra_args + (
                "--cpuset-cpus", cpuset_cpus,
            ),
        )

    return factory


def _build_inbound_auth(
    resolved: Settings,
    *,
    status_provider: StatusProvider | None = None,
) -> BittensorSr25519InboundVerifier:
    subtensor_settings = resolved.subtensor
    endpoint = subtensor_settings.endpoint.strip()
    network_or_endpoint = endpoint or subtensor_settings.network
    subtensor = bt.Subtensor(network=network_or_endpoint)
    try:
        subnet_info = subtensor.get_subnet_info(subtensor_settings.netuid)
    finally:
        try:
            subtensor.close()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logger.debug("subtensor close failed during inbound auth setup", exc_info=exc)

    if subnet_info is None:
        raise RuntimeError(f"unable to resolve subnet info (netuid={subtensor_settings.netuid})")
    owner_coldkey = subnet_info.owner_ss58
    if not owner_coldkey:
        raise RuntimeError(f"unable to resolve subnet owner coldkey (netuid={subtensor_settings.netuid})")
    owner_coldkey_ss58 = str(owner_coldkey)
    logger.info(
        "configured inbound platform request verifier",
        extra={
            "data": {
                "netuid": subtensor_settings.netuid,
                "allowed_platform_owner_coldkey_ss58": owner_coldkey_ss58,
            }
        },
    )
    return BittensorSr25519InboundVerifier(
        netuid=subtensor_settings.netuid,
        network=network_or_endpoint,
        owner_coldkey_ss58=owner_coldkey_ss58,
        on_refresh_succeeded=status_provider.mark_auth_ready if status_provider is not None else None,
        on_refresh_failed=status_provider.mark_auth_unavailable if status_provider is not None else None,
    )


def _create_scoring_service(
    settings: Settings,
    provider: LlmProviderPort | None,
    *,
    scoring_route: ResolvedLlmRoute,
    fallback_models: tuple[str, ...] = (),
) -> EvaluationScoringService:
    if provider is None:
        raise ValueError("scoring_llm_provider must be configured")
    config = EvaluationScoringConfig(
        provider=settings.llm.scoring_llm_provider,
        model=scoring_route.model,
        fallback_models=fallback_models,
        temperature=settings.llm.scoring_llm_temperature,
        max_output_tokens=settings.llm.scoring_llm_max_output_tokens,
        reasoning_effort=_SCORING_LLM_REASONING_EFFORT,
        retry_policy=settings.llm.scoring_llm_retry_policy,
    )
    return EvaluationScoringService(
        llm_provider=provider,
        config=config,
    )


def _create_similarity_judge(
    settings: Settings,
    provider: LlmProviderPort | None,
    *,
    similarity_route: ResolvedLlmRoute,
    request_extra_by_model: Mapping[str, JsonObject],
) -> SimilarityJudge:
    if provider is None:
        raise ValueError("similarity_llm_provider must be configured")
    config = SimilarityJudgeConfig(
        provider=settings.llm.similarity_llm_provider,
        model=similarity_route.model,
        fallback_models=_similarity_judge_fallback_models(settings),
        temperature=settings.llm.similarity_llm_temperature,
        max_output_tokens=settings.llm.similarity_llm_max_output_tokens,
        reasoning_effort=_SCORING_LLM_REASONING_EFFORT,
        timeout=settings.llm.similarity_llm_timeout,
        retry_policy=settings.llm.similarity_llm_retry_policy,
        request_extra_by_model=request_extra_by_model,
    )
    return SimilarityJudge(
        llm_provider=provider,
        config=config,
        clock=_clock,
    )


def _build_weight_service(
    settings: Settings,
    subtensor_client: SubtensorClientPort,
    platform_client: PlatformPort,
) -> WeightSubmissionService:
    return WeightSubmissionService(
        subtensor=subtensor_client,
        netuid=settings.subtensor.netuid,
        clock=_clock,
        platform=platform_client,
    )


async def close_runtime_resources(runtime: RuntimeContext) -> None:
    """Best-effort shutdown of shared async clients/providers."""

    async def _aclose(obj: _SupportsAclose | None) -> None:
        if obj is None:
            return
        await obj.aclose()

    runtime.batch_blocking_executor.shutdown(wait=False, cancel_futures=True)
    try:
        await asyncio.to_thread(runtime.sandbox_manager.close)
    except Exception:
        logger.warning("artifact storage shutdown incomplete; retained for recovery", exc_info=True)
    for owned in _unique_aclose_targets(
        runtime.search_client,
        runtime.llm_provider_registry,
        _aclose_target(runtime.platform_tool_proxy_platform_client),
    ):
        await _aclose(owned)


def _unique_aclose_targets(*objects: _SupportsAclose | None) -> tuple[_SupportsAclose, ...]:
    seen: set[int] = set()
    unique: list[_SupportsAclose] = []
    for obj in objects:
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        unique.append(obj)
    return tuple(unique)


def _aclose_target(obj: object | None) -> _SupportsAclose | None:
    if isinstance(obj, _SupportsAclose):
        return obj
    return None


def _verify_request(
    verifier: BittensorSr25519InboundVerifier,
    *,
    method: str,
    path_qs: str,
    body: bytes,
    authorization_header: str | None,
) -> str:
    return verifier.verify(
        method=method,
        path_qs=path_qs,
        body=body or b"",
        authorization_header=authorization_header,
    )


def _clock() -> datetime:
    return datetime.now(UTC)


__all__ = ["RuntimeContext", "RuntimeToolInvoker", "build_runtime", "close_runtime_resources"]


@runtime_checkable
class _SupportsAclose(Protocol):
    async def aclose(self) -> None: ...
