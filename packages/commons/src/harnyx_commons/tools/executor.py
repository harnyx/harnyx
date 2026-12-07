"""Use case for executing sandbox tools."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import Protocol
from uuid import UUID, uuid4

from harnyx_commons.application.ports.receipt_log import ReceiptLogPort
from harnyx_commons.application.ports.session_registry import SessionRegistryPort
from harnyx_commons.application.ports.token_registry import TokenRegistryPort
from harnyx_commons.domain.session import ProviderCredentialSource, Session, SessionFailureCode, SessionStatus
from harnyx_commons.domain.tool_call import (
    SearchToolResult,
    StartedToolCall,
    ToolCall,
    ToolCallOutcome,
    ToolExecutionFacts,
    ToolResult,
    ToolResultPolicy,
)
from harnyx_commons.errors import (
    BudgetExceededError,
    ToolInvocationCancelledError,
    ToolInvocationRejectedError,
    ToolInvocationTimeoutError,
    ToolProviderError,
    ToolProviderFailureCode,
)
from harnyx_commons.json_types import JsonObject, JsonValue
from harnyx_commons.llm.cost_settlement import normalized_provider_cost
from harnyx_commons.llm.schema import LlmResponse
from harnyx_commons.tools.decision_models import DecisionQueryResponse
from harnyx_commons.tools.dto import (
    ToolBudgetSnapshot,
    ToolInvocationRequest,
    ToolInvocationResult,
    session_budget_snapshot,
    tool_payload_for_invocation,
)
from harnyx_commons.tools.provider_billing import (
    RECOVERABLE_INFERENCE_TOOLS,
    OpenRouterAccounting,
    billing_evidence_payload,
    billing_usage_payload,
)
from harnyx_commons.tools.rerank_models import RerankResponse
from harnyx_commons.tools.token_semaphore import TokenSemaphore, ToolConcurrencyLimiter
from harnyx_commons.tools.types import (
    DECISION_TOOLS,
    EMBEDDING_TOOLS,
    LLM_TOOLS,
    RERANK_TOOLS,
    SEARCH_TOOLS,
    SearchToolName,
    ToolName,
    is_citation_source,
    is_search_tool,
)
from harnyx_commons.tools.usage_tracker import ToolCallUsage, UsageTracker
from harnyx_miner_sdk.tools.image_models import ImageReference, ImageUploadRequest
from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatOutputSink


class ToolInvoker(Protocol):
    """Adapter responsible for invoking the actual tool implementation."""

    async def invoke(
        self,
        tool_name: ToolName,
        *,
        args: Sequence[JsonValue],
        kwargs: Mapping[str, JsonValue],
        context: ToolInvocationContext | None = None,
    ) -> object:
        """Call the tool and return its response payload."""


class _ToolExecutionPort(Protocol):
    async def execute(self, request: ToolInvocationRequest) -> ToolInvocationResult:
        """Execute a validated tool invocation."""


tool_logger = logging.getLogger("harnyx_commons.tools")

_TOOLS_WITHOUT_USAGE: set[ToolName] = {
    "test_tool",
    "tooling_info",
}

_PROVIDER_BACKED_TOOL_NAMES: frozenset[ToolName] = frozenset(
    {*LLM_TOOLS, *SEARCH_TOOLS, *EMBEDDING_TOOLS, *DECISION_TOOLS, *RERANK_TOOLS}
)

_SEARCH_RESULT_FIELDS: dict[SearchToolName, tuple[str, str, str]] = {
    "search_web": ("link", "snippet", "title"),
    "search_ai": ("url", "note", "title"),
    "fetch_page": ("url", "content", "title"),
}


@dataclass(frozen=True)
class _ExecutionResult:
    receipt: ToolCall
    response_payload: JsonObject
    results: tuple[ToolResult, ...]
    llm_tokens: int
    usage_details: ToolCallUsage | None
    budget: ToolBudgetSnapshot
    payloads_recorded: bool


@dataclass(frozen=True, slots=True)
class ToolInvocationOutput:
    """Internal tool result that keeps public payload separate from execution facts."""

    public_payload: JsonObject
    provider_evidence: JsonObject | None = None
    execution: ToolExecutionFacts | None = None
    actual_cost_usd: float | None = None
    actual_cost_provider: str | None = None
    actual_cost_evidence: JsonObject | None = None
    reference_cost_usd: float | None = None
    # Retain a rejected provider response for failed-receipt accounting before raising.
    provider_error: ToolProviderError | None = None

    def require_reference(self, tool: str, provider: str | None = None) -> None:
        if (
            tool in RECOVERABLE_INFERENCE_TOOLS
            and (provider == "openrouter" or self.actual_cost_provider == "openrouter")
            and self.reference_cost_usd is None
        ):
            raise ToolProviderError(
                "OpenRouter regular reference cost is missing",
                provider="openrouter",
                billing=OpenRouterAccounting.from_fields(
                    actual_cost_usd=self.actual_cost_usd,
                    reference_cost_usd=self.reference_cost_usd,
                    evidence=self.actual_cost_evidence,
                ).to_billing(self.actual_cost_evidence),
            )


@dataclass(frozen=True, slots=True)
class ToolInvocationContext:
    """Receipt/session metadata available to tool invoker adapters."""

    receipt_id: str
    session_id: UUID
    active_attempt: int
    uid: int
    receipt_started_at: datetime | None = None
    receipt_issued_at: datetime | None = None
    miner_hotkey_ss58: str | None = None
    provider_credential_source: ProviderCredentialSource = ProviderCredentialSource.MINER
    # Native invokers acknowledge paid I/O after validation and credential resolution.
    # Remote invokers acknowledge execution transport once local admission succeeds.
    on_provider_dispatch: Callable[[], None] | None = None
    on_output: LlmChatOutputSink | None = None


ToolCallObserver = Callable[[Session, ToolCall], Awaitable[None]]


class ToolCallRecorder(Protocol):
    """Durable call evidence, independent of local settlement and publication."""

    async def record_started(self, session: Session, call: StartedToolCall, *, on_recorded: Callable[[], None]) -> None:
        """Acknowledge a successful write before cancellation can propagate."""

    async def record_terminal(
        self, session: Session, call: ToolCall, *, provider_evidence: JsonObject | None = None,
    ) -> None: ...


@dataclass(slots=True)
class _CallRecording:
    started: bool = False
    dispatched: bool = False
    terminal_attempted: bool = False
    output: ToolInvocationOutput | None = None

    def mark_started(self) -> None:
        self.started = True

    def mark_dispatched(self) -> None:
        self.dispatched = True


ImageUploader = Callable[[Session, ImageUploadRequest, AsyncIterator[bytes]], Awaitable[ImageReference]]


class ToolExecutor:
    """Coordinates budget enforcement and receipt recording for tool calls."""

    def __init__(
        self,
        session_registry: SessionRegistryPort,
        receipt_log: ReceiptLogPort,
        usage_tracker: UsageTracker,
        tool_invoker: ToolInvoker,
        *,
        token_registry: TokenRegistryPort,
        clock: Callable[[], datetime],
        tool_call_observer: ToolCallObserver | None = None,
        tool_call_recorder: ToolCallRecorder | None = None,
        account_provider_failures: bool = False,
        image_uploader: ImageUploader | None = None,
    ) -> None:
        self._image_uploader = image_uploader
        self._image_slots = TokenSemaphore(1)
        self._sessions = session_registry
        self._receipts = receipt_log
        self._usage_tracker = usage_tracker
        self._tool_invoker = tool_invoker
        self._tokens = token_registry
        self._clock = clock
        self._tool_call_observer = tool_call_observer
        self._tool_call_recorder = tool_call_recorder
        self._account_provider_failures = account_provider_failures

    async def upload_image(
        self, session_id: UUID, token: str, request: ImageUploadRequest, body: AsyncIterator[bytes],
    ) -> ImageReference:
        session = self._load_session(session_id)
        self._validate_token(session_id, token)
        if self._image_uploader is None:
            raise ValueError("image storage is not configured for this execution")
        remaining = min(900.0, (session.expires_at - self._clock()).total_seconds())
        async with asyncio.timeout(max(0, remaining)):
            await self._image_slots.acquire_async(token)
            try:
                self._load_session(session_id)
                return await self._image_uploader(session, request, body)
            finally:
                self._image_slots.release(token)

    def validate_request(self, request: ToolInvocationRequest) -> None:
        """Validate admission before a streaming response sends its headers."""
        session = self._load_session(request.session_id)
        self._validate_token(session.session_id, request.token)

    async def execute(
        self, request: ToolInvocationRequest, *, on_output: LlmChatOutputSink | None = None
    ) -> ToolInvocationResult:
        """Execute a tool call on behalf of the supplied session."""
        session = self._load_session(request.session_id)
        log_context = _build_tool_log_context(request, session)
        request_payload = _normalize_payload(
            {
                "args": list(request.args),
                "kwargs": dict(request.kwargs),
            }
        )
        debug_call_id = str(uuid4())
        tool_logger.info("tool call started", extra={**log_context, "event": "tool_call_start"})
        _debug_tool_event(
            "miner_tool_call.started",
            lambda: _tool_call_debug_data(
                call_id=debug_call_id,
                session=session,
                request=request,
                request_payload=_debug_payload(session, request_payload),
                response_payload=None,
                usage=None,
                cost_usd=None,
                budget=None,
                elapsed_ms=None,
                error=None,
            ),
        )

        try:
            result = await self._execute_and_record_async(
                session,
                request,
                debug_call_id=debug_call_id,
                request_payload=request_payload,
                on_output=on_output,
            )
        except Exception as exc:
            self._log_failure(log_context, exc)
            _debug_tool_event(
                "miner_tool_call.failed",
                lambda exc=exc: _tool_call_debug_data(
                    call_id=debug_call_id,
                    session=session,
                    request=request,
                    request_payload=_debug_payload(session, request_payload),
                    response_payload=None,
                    usage=None,
                    cost_usd=None,
                    budget=None,
                    elapsed_ms=None,
                    error=_debug_error_for_session(session, exc),
                ),
            )
            raise

        self._log_success(log_context, result)
        return ToolInvocationResult(
            receipt=result.receipt,
            response_payload=result.response_payload,
            budget=result.budget,
            usage=result.usage_details,
        )

    async def _invoke_tool_async(
        self,
        request: ToolInvocationRequest,
    ) -> JsonObject:
        return (await self._invoke_tool_output_async(request, context=None)).public_payload

    async def _invoke_tool_output_async(
        self,
        request: ToolInvocationRequest,
        *,
        context: ToolInvocationContext | None,
    ) -> ToolInvocationOutput:
        return _normalize_invocation_output(
            await self._tool_invoker.invoke(
                request.tool,
                args=request.args,
                kwargs=request.kwargs,
                context=context,
            )
        )

    def _extract_usage(
        self,
        request: ToolInvocationRequest,
        response_payload: object,
        results: tuple[ToolResult, ...],
    ) -> tuple[int, ToolCallUsage | None]:
        name = request.tool
        if name in LLM_TOOLS:
            return _extract_llm_usage(request, response_payload, preserve_missing=self._account_provider_failures)
        if is_search_tool(name):
            if not isinstance(response_payload, Mapping):
                raise ValueError("search tool response must be a mapping")
            return 0, None
        if name in DECISION_TOOLS:
            DecisionQueryResponse.model_validate(response_payload)
            return 0, None
        if name in RERANK_TOOLS:
            RerankResponse.model_validate(response_payload)
            return 0, None
        if name in EMBEDDING_TOOLS:
            if not isinstance(response_payload, Mapping):
                raise ValueError("embedding tool response must be a mapping")
            return 0, None
        if name in _TOOLS_WITHOUT_USAGE:
            return 0, None
        raise LookupError(f"unsupported tool {request.tool!r}")

    async def _execute_and_record_async(
        self,
        session: Session,
        request: ToolInvocationRequest,
        *,
        debug_call_id: str,
        request_payload: JsonValue | None,
        on_output: LlmChatOutputSink | None = None,
    ) -> _ExecutionResult:
        started_at = self._clock()
        self._validate_token(session.session_id, request.token)
        receipt_id = str(uuid4())
        issued_at = self._clock()
        started_call = StartedToolCall(
            receipt_id=receipt_id,
            session_id=session.session_id,
            session_active_attempt=session.active_attempt,
            uid=session.uid,
            tool=request.tool,
            issued_at=issued_at,
            request_payload=request_payload,
            result_policy=_resolve_result_policy(request.tool),
            execution=ToolExecutionFacts(started_at=started_at),
        )
        self._receipts.start_pending_receipt(
            started_call=started_call,
        )
        recording = _CallRecording()
        invocation_context = ToolInvocationContext(
            receipt_id=receipt_id,
            session_id=session.session_id,
            active_attempt=session.active_attempt,
            uid=session.uid,
            receipt_started_at=started_at,
            receipt_issued_at=issued_at,
            miner_hotkey_ss58=session.miner_hotkey_ss58,
            provider_credential_source=session.provider_credential_source,
            on_provider_dispatch=recording.mark_dispatched,
            on_output=on_output,
        )
        try:
            if self._tool_call_recorder is not None:
                await self._record_started(session, started_call, on_recorded=recording.mark_started)
                # Storage can outlive admission. Recheck immediately before paid I/O.
                session = self._load_session(request.session_id)
                self._validate_token(session.session_id, request.token)
                if session.usage.total_cost_usd >= session.effective_hard_limit_usd:
                    raise BudgetExceededError("session budget exhausted before provider dispatch")
            result = await self._execute_pending_receipt_async(
                session,
                request,
                started_call=started_call,
                started_at=started_at,
                debug_call_id=debug_call_id,
                request_payload=request_payload,
                invocation_context=invocation_context,
                recording=recording,
            )
        except asyncio.CancelledError as exc:
            await self._try_materialize_failed_pending_receipt(
                session=session,
                request=request,
                started_call=started_call,
                started_at=started_at,
                exc=exc,
                recording=recording,
            )
            raise
        except Exception as exc:
            await self._try_materialize_failed_pending_receipt(
                session=session,
                request=request,
                started_call=started_call,
                started_at=started_at,
                exc=exc,
                recording=recording,
            )
            raise
        return result

    async def _execute_pending_receipt_async(
        self,
        session: Session,
        request: ToolInvocationRequest,
        *,
        started_call: StartedToolCall,
        started_at: datetime,
        debug_call_id: str,
        request_payload: JsonValue | None,
        invocation_context: ToolInvocationContext,
        recording: _CallRecording,
    ) -> _ExecutionResult:
        if request.tool not in {"decision_query", "rerank"} and not self._account_provider_failures:
            recording.dispatched = True
        invocation_output = await self._invoke_tool_output_async(request, context=invocation_context)
        recording.output = invocation_output
        if request.tool in RECOVERABLE_INFERENCE_TOOLS:
            invocation_output.require_reference(request.tool, str(tool_payload_for_invocation(request).get("provider")))
        if invocation_output.provider_error is not None:
            raise invocation_output.provider_error
        finished_at = self._clock()
        results, result_policy = self._build_results(request, invocation_output.public_payload)
        llm_tokens, usage_details = self._extract_usage(
            request,
            invocation_output.public_payload,
            results,
        )
        settled_cost_usd = (
            None
            if self._account_provider_failures and invocation_output.actual_cost_usd is None
            else _settled_success_cost(
                request.tool,
                actual_cost_usd=invocation_output.actual_cost_usd,
                actual_cost_provider=invocation_output.actual_cost_provider,
                actual_cost_evidence=invocation_output.actual_cost_evidence,
            )
        )
        cost_unavailable = settled_cost_usd is None and request.tool in _PROVIDER_BACKED_TOOL_NAMES
        receipt_extra: JsonObject = {}
        if self._account_provider_failures:
            receipt_extra["account_provider_failures"] = True
            if usage_details is not None:
                if all(
                    value is None
                    for value in (
                        usage_details.prompt_tokens,
                        usage_details.completion_tokens,
                        usage_details.total_tokens,
                        usage_details.reasoning_tokens,
                    )
                ):
                    receipt_extra["usage_unavailable"] = True
            if usage_details is not None and invocation_output.actual_cost_usd is None:
                receipt_extra["actual_cost_settlement_source"] = "unavailable"
        if invocation_output.actual_cost_evidence is not None:
            receipt_extra["actual_cost_evidence"] = invocation_output.actual_cost_evidence
        if cost_unavailable:
            receipt_extra["actual_cost_settlement_source"] = "unavailable"
        receipt = started_call.materialize(
            outcome=ToolCallOutcome.OK,
            response_payload=invocation_output.public_payload,
            results=results,
            result_policy=result_policy,
            cost_usd=invocation_output.reference_cost_usd
            if invocation_output.reference_cost_usd is not None
            else settled_cost_usd,
            actual_cost_usd=settled_cost_usd,
            actual_cost_provider=invocation_output.actual_cost_provider,
            extra=receipt_extra or None,
            execution=_merge_execution_facts(
                invocation_output.execution,
                started_at=started_at,
                finished_at=finished_at,
            ),
        )
        if self._tool_call_recorder is not None:
            recording.terminal_attempted = True
            await self._record_terminal(session, receipt, provider_evidence=invocation_output.provider_evidence)
        completion = self._receipts.complete_pending_receipt(
            receipt,
            settle_usage=lambda: self._settle_usage(session_id=session.session_id, receipt=receipt),
        )
        if completion is None:
            raise RuntimeError("tool completion arrived after pending receipt was abandoned")
        updated_session, should_raise_budget_exhausted = completion
        await self._observe_tool_call(updated_session, receipt)
        budget_snapshot = session_budget_snapshot(updated_session)
        result = _ExecutionResult(
            receipt=receipt,
            response_payload=invocation_output.public_payload,
            results=results,
            llm_tokens=llm_tokens,
            usage_details=usage_details,
            budget=budget_snapshot,
            # Reached only after record_terminal returned successfully above.
            payloads_recorded=self._tool_call_recorder is not None,
        )
        _debug_tool_event(
            "miner_tool_call.completed",
            lambda: _tool_call_debug_data(
                call_id=debug_call_id,
                session=updated_session,
                request=request,
                request_payload=None if result.payloads_recorded else _debug_payload(session, request_payload),
                response_payload=None if result.payloads_recorded else _debug_payload(session, result.response_payload),
                usage=asdict(result.usage_details) if result.usage_details else None,
                cost_usd=result.receipt.details.cost_usd,
                actual_cost_evidence=invocation_output.actual_cost_evidence,
                budget=asdict(result.budget),
                elapsed_ms=_elapsed_ms_from_receipt(result.receipt),
                error=None,
            ) | {"receipt_id": receipt.receipt_id, "payloads_recorded": result.payloads_recorded},
        )
        if should_raise_budget_exhausted:
            raise BudgetExceededError(f"session {session.session_id} exhausted during tool accounting")

        return result

    async def _try_materialize_failed_pending_receipt(
        self,
        *,
        session: Session,
        request: ToolInvocationRequest,
        started_call: StartedToolCall,
        started_at: datetime,
        exc: BaseException,
        recording: _CallRecording,
    ) -> None:
        finished_at = self._clock()
        error_extra = _failed_receipt_error_extra(
            exc,
            provider_credential_source=session.provider_credential_source,
        )
        accounted_failure = self._account_provider_failures
        non_chat_inference = request.tool in DECISION_TOOLS or request.tool in RERANK_TOOLS
        provider_failure = (non_chat_inference or accounted_failure) and recording.dispatched
        failure_tokens = 0
        failure_usage: ToolCallUsage | None = None
        failure_payload: JsonObject | None = None
        if accounted_failure:
            error_extra["account_provider_failures"] = True
            error_extra["provider_dispatched"] = recording.dispatched
        billing = (
            exc.billing
            if isinstance(
                exc,
                ToolProviderError
                | ToolInvocationRejectedError
                | BudgetExceededError
                | ToolInvocationTimeoutError
                | ToolInvocationCancelledError,
            )
            else None
        )
        openrouter_failure = (
            request.tool in RECOVERABLE_INFERENCE_TOOLS
            and billing is not None
            and billing.actual_cost_provider == "openrouter"
        )
        published_rate_failure = (
            request.tool in RECOVERABLE_INFERENCE_TOOLS
            and billing is not None
            and billing.actual_cost_provider in {"cloudflare", "jev"}
        )
        reax_failure = billing is not None and billing.actual_cost_provider == "reax"
        billed_inference_failure = openrouter_failure or published_rate_failure or reax_failure
        if reax_failure and billing is not None and billing.reference_cost_unavailable:
            error_extra["reference_cost_unavailable"] = True
        if published_rate_failure and billing is not None:
            provider_failure = recording.dispatched and (billing.llm_usage is not None or billing.usage is not None)
            error_extra["provider_failure_accounted"] = provider_failure
        if not (non_chat_inference or accounted_failure or billed_inference_failure):
            billing = None
        if openrouter_failure and billing is not None:
            accounting = OpenRouterAccounting.from_billing(billing)
            billing = accounting.to_billing(billing.provider_usage, source=billing.source)
            provider_failure = accounting.counts_as_inference
            error_extra["openrouter_failure_accounted"] = provider_failure
            if accounting.reference_cost_unavailable:
                error_extra["reference_cost_unavailable"] = True
        failure_provider = None if billing is None else billing.actual_cost_provider
        if (non_chat_inference or accounted_failure) and failure_provider is None:
            if isinstance(exc, ToolProviderError) and exc.provider is not None:
                selected_provider = exc.provider
            else:
                try:
                    selected_provider = tool_payload_for_invocation(request).get("provider")
                except ValueError:
                    selected_provider = None
            if isinstance(selected_provider, str) and (
                selected_provider == "openrouter"
                if request.tool in RERANK_TOOLS
                else accounted_failure or selected_provider in {"openrouter", "ai_gateway", "cloudflare", "jev", "reax"}
            ):
                failure_provider = selected_provider
        failure_cost = (
            None
            if billing is None
            else normalized_provider_cost(
                billing.actual_cost_usd,
                field_name="decision failure cost",
                strict=False,
            )
        )
        if (non_chat_inference or accounted_failure) and not recording.dispatched and billing is None:
            failure_cost = 0.0
        if failure_cost is None and provider_failure:
            failure_cost = _known_failure_cost(recording)
            if recording.output is not None:
                failure_provider = recording.output.actual_cost_provider or failure_provider
        if accounted_failure and recording.output is not None:
            failure_payload = recording.output.public_payload
            if request.tool in LLM_TOOLS:
                try:
                    failure_tokens, failure_usage = _extract_llm_usage(request, failure_payload, preserve_missing=True)
                    if failure_usage is not None and failure_usage.total_tokens is None:
                        error_extra["usage_unavailable"] = True
                except (ValueError, TypeError):
                    error_extra["usage_unavailable"] = True
        elif (accounted_failure or billed_inference_failure) and billing is not None and billing.llm_usage is not None:
            failure_payload = billing_usage_payload(billing)
            observed = billing.llm_usage
            failure_tokens = _resolve_llm_total_tokens(
                prompt_tokens=observed.prompt_tokens,
                completion_tokens=observed.completion_tokens,
                total_tokens=observed.total_tokens,
                reasoning_tokens=observed.reasoning_tokens,
            )
            payload = tool_payload_for_invocation(request)
            failure_usage = ToolCallUsage(
                provider=_extract_llm_provider(payload),
                model=_extract_llm_model(payload),
                prompt_tokens=observed.prompt_tokens,
                completion_tokens=observed.completion_tokens,
                total_tokens=observed.total_tokens,
                reasoning_tokens=observed.reasoning_tokens,
            )
        elif (
            (accounted_failure or billed_inference_failure)
            and billing is not None
            and billing.usage is not None
            and request.tool in LLM_TOOLS
        ):
            failure_payload = {"usage": billing.usage.model_dump(mode="json", exclude_none=True)}
            payload = tool_payload_for_invocation(request)
            failure_tokens = _resolve_llm_total_tokens(
                prompt_tokens=billing.usage.input_tokens,
                completion_tokens=billing.usage.output_tokens,
                total_tokens=None,
                reasoning_tokens=None,
            )
            failure_usage = ToolCallUsage(
                provider=_extract_llm_provider(payload),
                model=_extract_llm_model(payload),
                prompt_tokens=billing.usage.input_tokens,
                completion_tokens=billing.usage.output_tokens,
                total_tokens=failure_tokens,
            )
        if openrouter_failure and request.tool == "llm_chat" and billing is not None and billing.usage is not None:
            failure_payload = {
                "usage": {
                    "prompt_tokens": billing.usage.input_tokens,
                    "completion_tokens": billing.usage.output_tokens,
                    "total_tokens": failure_tokens,
                }
            }
        if request.tool == "decision_query" and billing is not None:
            failure_payload = billing_usage_payload(billing)
        # Returned outputs already carry complete usage and provider evidence.
        if failure_usage is not None and recording.output is None and (billing is None or billing.llm_usage is None):
            failure_payload = {
                "usage": {
                    "prompt_tokens": failure_usage.prompt_tokens,
                    "completion_tokens": failure_usage.completion_tokens,
                    "total_tokens": failure_usage.total_tokens,
                    "reasoning_tokens": failure_usage.reasoning_tokens,
                },
            }
        if provider_failure and recording.dispatched and failure_usage is None and request.tool in LLM_TOOLS:
            payload = tool_payload_for_invocation(request)
            failure_usage = ToolCallUsage(provider=_extract_llm_provider(payload), model=_extract_llm_model(payload))
            error_extra["usage_unavailable"] = True
        if billing is not None:
            error_extra["actual_cost_evidence"] = billing_evidence_payload(billing)
        elif recording.output is not None and recording.output.actual_cost_evidence is not None:
            error_extra["actual_cost_evidence"] = recording.output.actual_cost_evidence
        elif provider_failure and failure_cost is None:
            error_extra["actual_cost_settlement_source"] = "unavailable"
        failure_reference = (
            billing.reference_cost_usd if billed_inference_failure and billing is not None else failure_cost
        )
        failed_receipt = started_call.materialize(
            outcome=_tool_failure_outcome(exc),
            response_payload=(
                failure_payload
                if accounted_failure or billed_inference_failure
                else None
                if billing is None or billing.usage is None
                else {"usage": billing.usage.model_dump(mode="json", exclude_none=True)}
            ),
            results=(),
            cost_usd=failure_reference,
            actual_cost_usd=failure_cost,
            actual_cost_provider=failure_provider,
            extra=error_extra,
            execution=ToolExecutionFacts(
                elapsed_ms=_elapsed_ms_between(started_at, finished_at),
                started_at=started_at,
                finished_at=finished_at,
            ),
        )
        terminal_failure: BaseException | None = None
        if self._tool_call_recorder is not None and recording.started and not recording.terminal_attempted:
            durable_receipt = failed_receipt
            cost = failure_cost if failure_cost is not None else _known_failure_cost(recording)
            if cost is not None and failure_cost is None:
                durable_receipt = replace(
                    failed_receipt,
                    details=replace(
                        failed_receipt.details,
                        cost_usd=cost,
                        reference_cost_usd=cost,
                        actual_cost_usd=cost,
                        actual_cost_provider=(
                            None if recording.output is None else recording.output.actual_cost_provider
                        ),
                    ),
                )
            recording.terminal_attempted = True
            try:
                await self._record_terminal(session, durable_receipt)
            except BaseException as recording_error:
                if not accounted_failure:
                    raise
                terminal_failure = recording_error
            publish_failure = terminal_failure is None
        else:
            publish_failure = self._tool_call_recorder is None
        completion = self._receipts.complete_pending_receipt(
            failed_receipt,
            settle_usage=lambda: (
                (session, False)
                if failure_cost is None and not provider_failure
                else self._settle_usage(session_id=session.session_id, receipt=failed_receipt)
            ),
        )
        if completion is None:
            return
        updated_session, _ = completion
        if publish_failure:
            await self._observe_tool_call(updated_session, failed_receipt)
        if (
            session.provider_credential_source is ProviderCredentialSource.PLATFORM
            and isinstance(exc, ToolProviderError)
            and exc.failure_code
            in {
                ToolProviderFailureCode.CREDENTIAL_UNAVAILABLE,
                ToolProviderFailureCode.AUTHENTICATION_FAILED,
            }
        ):
            failure_code = (
                SessionFailureCode.PROVIDER_CREDENTIAL_UNAVAILABLE
                if exc.failure_code is ToolProviderFailureCode.CREDENTIAL_UNAVAILABLE
                else SessionFailureCode.PROVIDER_AUTHENTICATION_FAILED
            )
            self._sessions.mutate(
                session.session_id,
                lambda current: current.mark_failure_code(failure_code).mark_error(),
            )
        if terminal_failure is not None:
            raise terminal_failure

    async def _record_started(
        self, session: Session, call: StartedToolCall, *, on_recorded: Callable[[], None]
    ) -> None:
        assert self._tool_call_recorder is not None
        try:
            await self._tool_call_recorder.record_started(session, call, on_recorded=on_recorded)
        except Exception:
            self._mark_recording_error(session)
            raise

    async def _record_terminal(
        self, session: Session, call: ToolCall, *, provider_evidence: JsonObject | None = None,
    ) -> None:
        assert self._tool_call_recorder is not None
        try:
            if provider_evidence is None:
                await self._tool_call_recorder.record_terminal(session, call)
            else:
                await self._tool_call_recorder.record_terminal(session, call, provider_evidence=provider_evidence)
        except Exception:
            self._mark_recording_error(session)
            raise

    def _mark_recording_error(self, session: Session) -> None:
        if self._sessions.get(session.session_id) is not None:
            self._sessions.mutate(session.session_id, lambda current: current.mark_error())

    async def _observe_tool_call(self, session: Session, tool_call: ToolCall) -> None:
        if self._tool_call_observer is None:
            return
        try:
            await self._tool_call_observer(session, tool_call)
        except Exception:
            self._sessions.mutate(session.session_id, lambda current: current.mark_error())
            raise

    def _settle_usage(self, *, session_id: UUID, receipt: ToolCall) -> tuple[Session, bool]:
        budget_exhausted_by_this_call = False

        def mutate(current: Session) -> Session:
            nonlocal budget_exhausted_by_this_call

            accounting_after_error = current.status is SessionStatus.ERROR and self._account_provider_failures
            if current.status not in {SessionStatus.ACTIVE, SessionStatus.EXHAUSTED} and not accounting_after_error:
                raise RuntimeError(f"session {session_id} became {current.status.value} during tool accounting")

            was_already_exhausted = current.status is SessionStatus.EXHAUSTED
            session_for_accounting = (
                replace(current, status=SessionStatus.ACTIVE)
                if accounting_after_error
                else _session_for_usage_accounting(current)
            )
            updated = self._usage_tracker.record_receipt(session_for_accounting, receipt)
            if accounting_after_error:
                return updated.mark_error()
            exhausted = _mark_session_exhausted_if_needed(updated)
            if exhausted.status is SessionStatus.EXHAUSTED and not was_already_exhausted:
                budget_exhausted_by_this_call = True
            if was_already_exhausted and exhausted.status is not SessionStatus.EXHAUSTED:
                return exhausted.mark_exhausted()
            return exhausted

        updated_session = self._sessions.mutate(session_id, mutate)
        return updated_session, budget_exhausted_by_this_call

    def _log_success(self, log_context: dict[str, object], result: _ExecutionResult) -> None:
        log_fields = {
            **log_context,
            "event": "tool_call_success",
            "receipt_id": result.receipt.receipt_id,
            "llm_tokens": result.llm_tokens,
            "usage": asdict(result.usage_details) if result.usage_details else None,
        }
        tool_logger.info("tool call completed", extra=log_fields)
        if (
            result.payloads_recorded
            or log_context.get("provider_credential_source") == ProviderCredentialSource.PLATFORM.value
            or not tool_logger.isEnabledFor(logging.DEBUG)
        ):
            return

        response_preview = _summarize_value(result.response_payload, limit=500)
        results_preview = _summarize_value(result.results, limit=200)

        tool_logger.debug(
            "tool call completed previews",
            extra={
                "data": {
                    **log_fields,
                    "response_preview": response_preview,
                    "results_preview": results_preview,
                }
            },
        )

    def _log_failure(self, log_context: dict[str, object], exc: Exception) -> None:
        platform_credentials = log_context.get("provider_credential_source") == ProviderCredentialSource.PLATFORM.value
        tool_logger.error(
            "tool call failed",
            extra={
                **log_context,
                "event": "tool_call_error",
                "error": "tool execution failed" if platform_credentials else str(exc),
                "error_type": exc.__class__.__name__,
                **_platform_tool_proxy_failure_metadata(exc),
            },
        )

    def _build_results(
        self,
        request: ToolInvocationRequest,
        response_payload: object,
    ) -> tuple[tuple[ToolResult, ...], ToolResultPolicy]:
        result_policy = _resolve_result_policy(request.tool)
        results = _build_tool_results(request.tool, response_payload, result_policy)
        return results, result_policy

    def _load_session(self, session_id: UUID) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise LookupError(f"session {session_id} not found")
        if session.status is not SessionStatus.ACTIVE:
            raise RuntimeError(f"session {session_id} is not active")
        now = self._clock()
        if now > session.expires_at:
            raise RuntimeError(
                f"session {session_id} expired at {session.expires_at.isoformat()}",
            )
        return session

    def _validate_token(self, session_id: UUID, presented: str) -> None:
        if not self._tokens.verify(session_id, presented):
            raise PermissionError("invalid session token presented for tool execution")


def _known_failure_cost(recording: _CallRecording) -> float | None:
    if not recording.dispatched:
        return 0.0
    if recording.output is None:
        return None
    cost = recording.output.actual_cost_usd
    if isinstance(cost, bool) or not isinstance(cost, int | float) or not math.isfinite(cost) or cost < 0:
        return None
    return cost


def _normalize_invocation_output(value: object) -> ToolInvocationOutput:
    if isinstance(value, ToolInvocationOutput):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("tool invoker must return a JSON object or ToolInvocationOutput")
    public_payload = _normalize_payload(value)
    if not isinstance(public_payload, dict):
        raise ValueError("tool invoker JSON object normalized to a non-object payload")
    return ToolInvocationOutput(public_payload=public_payload)


def _settled_success_cost(
    tool_name: ToolName,
    *,
    actual_cost_usd: float | None,
    actual_cost_provider: str | None,
    actual_cost_evidence: JsonObject | None,
) -> float | None:
    if tool_name not in _PROVIDER_BACKED_TOOL_NAMES:
        return None
    if actual_cost_usd is None:
        if (
            tool_name == "embed_text"
            and actual_cost_provider == "openrouter"
            and actual_cost_evidence is not None
            and actual_cost_evidence.get("settlement_source") == "unavailable"
        ):
            return None
        raise ValueError(f"{tool_name} succeeded without actual_cost_usd")
    if isinstance(actual_cost_usd, bool) or not isinstance(actual_cost_usd, int | float):
        raise ValueError("actual_cost_usd must be numeric")
    if not math.isfinite(actual_cost_usd):
        raise ValueError("actual_cost_usd must be finite")
    if actual_cost_usd < 0.0:
        raise ValueError("actual_cost_usd must be non-negative")
    return actual_cost_usd


def _merge_execution_facts(
    execution: ToolExecutionFacts | None,
    *,
    started_at: datetime,
    finished_at: datetime,
) -> ToolExecutionFacts:
    return ToolExecutionFacts(
        elapsed_ms=None if execution is None else execution.elapsed_ms,
        ttft_ms=None if execution is None else execution.ttft_ms,
        started_at=started_at,
        finished_at=finished_at,
    )


def _elapsed_ms_between(started_at: datetime, finished_at: datetime) -> float:
    return (finished_at - started_at).total_seconds() * 1000.0


def _tool_failure_outcome(
    exc: BaseException,
) -> ToolCallOutcome:
    if isinstance(exc, (asyncio.CancelledError, ToolInvocationTimeoutError)):
        return ToolCallOutcome.TIMEOUT
    if isinstance(exc, ToolProviderError):
        return ToolCallOutcome.PROVIDER_ERROR
    if isinstance(exc, BudgetExceededError):
        return ToolCallOutcome.BUDGET_EXCEEDED
    return ToolCallOutcome.INTERNAL_ERROR


def _failed_receipt_error_extra(
    exc: BaseException,
    *,
    provider_credential_source: ProviderCredentialSource,
) -> dict[str, JsonValue]:
    if provider_credential_source is ProviderCredentialSource.PLATFORM:
        extra = {
            "error_type": exc.__class__.__name__,
            "error_message": "tool execution failed",
        }
        if exc.__cause__ is not None:
            extra["error_cause_type"] = exc.__cause__.__class__.__name__
        extra.update(_platform_tool_proxy_failure_metadata(exc))
        return extra
    source = exc.__cause__ or exc
    error_message = str(source) or source.__class__.__name__
    extra = {
        "error_type": exc.__class__.__name__,
        "error_message": error_message,
    }
    if exc.__cause__ is not None:
        extra["error_cause_type"] = exc.__cause__.__class__.__name__
        extra["error_cause_message"] = error_message
    extra.update(_platform_tool_proxy_failure_metadata(exc))
    return extra


def _platform_tool_proxy_failure_metadata(exc: BaseException) -> dict[str, JsonValue]:
    extra: dict[str, JsonValue] = {}
    if isinstance(exc, ToolProviderError):
        extra["provider_failure_code"] = exc.failure_code.value
        if exc.provider is not None:
            extra["provider"] = exc.provider
        if exc.http_status is not None:
            extra["provider_http_status"] = exc.http_status
    error_code = getattr(exc, "error_code", None)
    if isinstance(error_code, str) and error_code:
        extra["platform_tool_proxy_error_code"] = error_code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        extra["platform_tool_proxy_status_code"] = str(status_code)
    return extra


def _normalize_payload(value: object) -> JsonValue | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _normalize_payload(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_payload(item) for item in value]
    return str(value)


def _mark_session_exhausted_if_needed(session: Session) -> Session:
    if session.usage.total_cost_usd >= session.effective_hard_limit_usd:
        return session.mark_exhausted()
    return session


def _session_for_usage_accounting(
    session: Session,
) -> Session:
    if session.status is not SessionStatus.EXHAUSTED:
        return session
    return replace(session, status=SessionStatus.ACTIVE)


def _resolve_result_policy(tool_name: ToolName) -> ToolResultPolicy:
    if is_citation_source(tool_name):
        return ToolResultPolicy.REFERENCEABLE
    return ToolResultPolicy.LOG_ONLY


def _build_tool_results(
    tool_name: ToolName,
    payload: object,
    policy: ToolResultPolicy,
) -> tuple[ToolResult, ...]:
    if policy is ToolResultPolicy.REFERENCEABLE:
        if not is_search_tool(tool_name):
            raise ValueError(f"REFERENCEABLE result policy not supported for tool {tool_name!r}")
        return _build_search_results(tool_name, payload)
    return _build_log_only_results(payload)


def _build_search_results(tool_name: SearchToolName, payload: object) -> tuple[ToolResult, ...]:
    parsed_payload = _parse_search_tool_payload(tool_name, payload)
    results: list[SearchToolResult] = []
    for entry in parsed_payload.entries:
        if entry.url is None:
            continue

        results.append(
            SearchToolResult(
                index=len(results),
                result_id=uuid4().hex,
                url=entry.url,
                note=entry.note,
                title=entry.title,
            ),
        )

    return tuple(results)


def _build_log_only_results(payload: object) -> tuple[ToolResult, ...]:
    normalized = _normalize_payload(payload)
    return (
        ToolResult(
            index=0,
            result_id=uuid4().hex,
            raw=normalized,
        ),
    )


def _coerce_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


@dataclass(frozen=True, slots=True)
class _SearchToolPayload:
    entries: tuple[_SearchResultPayload, ...]


@dataclass(frozen=True, slots=True)
class _SearchResultPayload:
    url: str | None
    note: str | None
    title: str | None


def _parse_search_tool_payload(tool_name: SearchToolName, payload: object) -> _SearchToolPayload:
    payload_mapping = _mapping_with_string_keys(payload)
    if payload_mapping is None:
        return _SearchToolPayload(entries=())
    data = payload_mapping.get("data")
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes, bytearray)):
        return _SearchToolPayload(entries=())

    url_key, note_key, title_key = _SEARCH_RESULT_FIELDS[tool_name]
    entries: list[_SearchResultPayload] = []
    for entry in data:
        parsed_entry = _parse_search_result_payload(entry, url_key=url_key, note_key=note_key, title_key=title_key)
        if parsed_entry is not None:
            entries.append(parsed_entry)
    return _SearchToolPayload(entries=tuple(entries))


def _parse_search_result_payload(
    value: object,
    *,
    url_key: str,
    note_key: str,
    title_key: str,
) -> _SearchResultPayload | None:
    entry_mapping = _mapping_with_string_keys(value)
    if entry_mapping is None:
        return None
    return _SearchResultPayload(
        url=_coerce_str(entry_mapping.get(url_key)),
        note=_coerce_str(entry_mapping.get(note_key)),
        title=_coerce_str(entry_mapping.get(title_key)),
    )


def _mapping_with_string_keys(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            return None
        result[key] = item
    return result


def _require_string_key_mapping(value: object, *, label: str) -> dict[str, object]:
    mapping = _mapping_with_string_keys(value)
    if mapping is None:
        raise ValueError(label)
    return mapping


def _extract_llm_usage(
    request: ToolInvocationRequest,
    payload: Mapping[str, object | None] | Sequence[object] | object,
    *,
    preserve_missing: bool = False,
) -> tuple[int, ToolCallUsage | None]:
    if request.tool not in LLM_TOOLS:
        raise ValueError(f"expected llm tool request, got {request.tool!r}")

    parsed_payload = _parse_llm_usage_payload(payload)
    request_payload = tool_payload_for_invocation(request)
    provider = _extract_llm_provider(request_payload)
    model = _extract_llm_model(request_payload)

    usage_obj = parsed_payload.llm_response.usage
    if usage_obj is None:
        keys = ", ".join(str(key) for key in sorted(parsed_payload.payload_mapping.keys())) or "none"
        raise ValueError(
            f"llm tool response missing 'usage' field (payload keys: {keys})",
        )

    prompt = usage_obj.prompt_tokens
    completion = usage_obj.completion_tokens
    total = usage_obj.total_tokens
    reasoning = usage_obj.reasoning_tokens

    if prompt is None and completion is None and total is None and reasoning is None:
        if preserve_missing:
            return 0, ToolCallUsage(provider=provider, model=model)
        return 0, ToolCallUsage(
            provider=provider,
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            reasoning_tokens=None,
        )

    resolved_total = _resolve_llm_total_tokens(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        reasoning_tokens=reasoning,
    )
    usage_details = ToolCallUsage(
        provider=provider,
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=resolved_total,
        reasoning_tokens=reasoning,
    )
    return resolved_total, usage_details


def _extract_llm_provider(payload: Mapping[str, JsonValue]) -> str:
    provider = payload.get("provider")
    if isinstance(provider, str) and provider.strip():
        return provider.strip()
    raise ValueError("llm tool request must include a 'provider' payload value")


def _resolve_llm_total_tokens(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
    reasoning_tokens: int | None,
) -> int:
    if total_tokens is not None:
        return total_tokens
    return (prompt_tokens or 0) + (completion_tokens or 0) + (reasoning_tokens or 0)


@dataclass(frozen=True, slots=True)
class _LlmUsagePayload:
    payload_mapping: dict[str, object]
    llm_response: LlmResponse


def _extract_llm_model(
    request_payload: Mapping[str, JsonValue],
) -> str:
    request_model = request_payload.get("model")
    if isinstance(request_model, str) and request_model.strip():
        return request_model.strip()

    raise ValueError("llm tool request must include a 'model' payload value")


def _parse_llm_usage_payload(payload: object) -> _LlmUsagePayload:
    payload_mapping = _require_string_key_mapping(payload, label="llm tool response must be a mapping")
    llm_response = LlmResponse.from_payload(payload_mapping)
    return _LlmUsagePayload(payload_mapping=payload_mapping, llm_response=llm_response)


SENSITIVE_KEY_SUBSTRINGS = (
    "token",
    "secret",
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "password",
)


def _debug_tool_event(event: str, data_factory: Callable[[], dict[str, JsonValue]]) -> None:
    if not tool_logger.isEnabledFor(logging.DEBUG):
        return
    tool_logger.debug(event, extra={"data": data_factory()})


def _debug_error_data(exc: Exception) -> dict[str, str]:
    return {"type": exc.__class__.__name__, "message": str(exc)}


def _debug_payload(session: Session, payload: JsonValue | None) -> JsonValue | None:
    if session.provider_credential_source is ProviderCredentialSource.PLATFORM:
        return None
    return payload


def _debug_error_for_session(session: Session, exc: Exception) -> dict[str, str]:
    if session.provider_credential_source is ProviderCredentialSource.PLATFORM:
        return {"type": exc.__class__.__name__, "message": "tool execution failed"}
    return _debug_error_data(exc)


def _tool_call_debug_data(
    *,
    call_id: str,
    session: Session,
    request: ToolInvocationRequest,
    request_payload: JsonValue | None,
    response_payload: JsonValue | None,
    usage: JsonValue | None,
    cost_usd: float | None,
    actual_cost_evidence: JsonValue | None = None,
    budget: JsonValue | None,
    elapsed_ms: float | None,
    error: JsonValue | None,
) -> dict[str, JsonValue]:
    return {
        "call_id": call_id,
        "session_id": str(session.session_id),
        "task_id": str(session.task_id),
        "uid": session.uid,
        "attempt": session.active_attempt,
        "tool_name": request.tool,
        "request": _normalize_payload(request_payload),
        "response": _normalize_payload(response_payload),
        "usage": usage,
        "cost_usd": cost_usd,
        "actual_cost_evidence": actual_cost_evidence,
        "budget": budget,
        "elapsed_ms": elapsed_ms,
        "error": error,
    }


def _elapsed_ms_from_receipt(receipt: ToolCall) -> float | None:
    execution = receipt.details.execution
    return None if execution is None else execution.elapsed_ms


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in SENSITIVE_KEY_SUBSTRINGS)


def _build_tool_log_context(request: ToolInvocationRequest, session: Session) -> dict[str, object]:
    context: dict[str, object] = {
        "tool_name": request.tool,
        "session_id": str(session.session_id),
        "task_id": str(session.task_id),
        "attempt": session.active_attempt,
        "uid": session.uid,
        "provider_credential_source": session.provider_credential_source.value,
    }
    if session.provider_credential_source is ProviderCredentialSource.MINER:
        context["tool_args"] = _summarize_args(request.args)
        context["tool_kwargs"] = _sanitize_kwargs(request.kwargs)
    return context


def _summarize_args(args: Sequence[object]) -> tuple[str, ...]:
    return tuple(_summarize_value(arg) for arg in args)


def _sanitize_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
    sanitized: dict[str, object] = {}
    for key, value in kwargs.items():
        if _is_sensitive_key(key):
            sanitized[key] = "<redacted>"
        else:
            sanitized[key] = _summarize_value(value)
    return sanitized


def _summarize_value(value: object, *, limit: int = 200) -> str:
    try:
        text = repr(value)
    except Exception:  # pragma: no cover - repr should rarely fail
        text = f"<unrepresentable {type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + "…"


async def execute_tool_with_concurrency_permit(
    executor: _ToolExecutionPort,
    limiter: ToolConcurrencyLimiter,
    invocation: ToolInvocationRequest,
) -> ToolInvocationResult:
    await limiter.acquire_async(invocation)
    try:
        return await executor.execute(invocation)
    finally:
        limiter.release(invocation)


__all__ = ["ToolExecutor", "ToolInvoker", "ToolCallUsage", "execute_tool_with_concurrency_permit"]
