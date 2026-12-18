"""HTTP route definitions for the validator API."""

from __future__ import annotations

import logging
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, cast
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, Security, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError
from starlette.types import Receive, Scope, Send

from harnyx_commons.bittensor import VerificationError
from harnyx_commons.domain.miner_task import ScoreBreakdown
from harnyx_commons.endpoint_execution import (
    ENDPOINT_CALLBACK_MAX_BYTES,
    ENDPOINT_REPORT_MAX_BYTES,
    EXECUTION_PATH,
    EndpointExecutionWork,
    EndpointProgress,
    parse_delegation_header,
)
from harnyx_commons.errors import (
    BudgetExceededError,
    ConcurrencyLimitError,
    ProviderCredentialUnavailableError,
    SessionBudgetExhaustedError,
    ToolInvocationRejectedError,
    ToolInvocationTimeoutError,
    ToolProviderError,
)
from harnyx_commons.llm.provider import LlmProviderConfigurationError
from harnyx_commons.llm.provider_error_summary import public_llm_provider_failure_summary
from harnyx_commons.llm.providers.openai_stream import OpenAiStreamError
from harnyx_commons.miner_task_similarity import SimilarityJudgeRequest, SimilarityJudgeResult
from harnyx_commons.protocol_headers import SESSION_ID_HEADER
from harnyx_commons.reference_selection import ReferenceSelectionRequest
from harnyx_commons.tools.dto import ToolInvocationRequest
from harnyx_commons.tools.executor import ToolExecutor, execute_tool_with_concurrency_permit
from harnyx_commons.tools.http_models import ToolExecuteResponseDTO
from harnyx_commons.tools.http_serialization import serialize_tool_execute_response
from harnyx_commons.tools.llm_chat_stream import LlmChatExecutionStream, open_tool_stream, requests_llm_chat_stream
from harnyx_commons.tools.token_semaphore import ToolConcurrencyLimiter
from harnyx_miner_sdk.endpoint_protocol import (
    ENDPOINT_CALLBACK_CONTEXT_HEADER,
    EndpointCallback,
    EndpointCallbackAcknowledgement,
)
from harnyx_miner_sdk.tools.http_models import ToolExecuteRequestDTO
from harnyx_miner_sdk.tools.image_models import IMAGE_UPLOAD_HEADER, ImageReference, ImageUploadRequest
from harnyx_miner_sdk.tools.llm_chat_stream_models import LLM_CHAT_PUBLIC_FRAME_ADAPTER, LlmChatErrorFrame
from harnyx_validator.application.endpoint_execution import ValidatorEndpointExecution
from harnyx_validator.application.platform_tool_proxy import PlatformToolProxyScopeRegistry
from harnyx_validator.application.ports.platform import PlatformImageUploadRejectedError, PlatformToolProxyPlatformPort
from harnyx_validator.application.status import BatchActivityTracker, StatusProvider
from harnyx_validator.infrastructure.http.schemas import (
    SimilarityJudgeFailureResponseModel,
    SimilarityJudgeRequestModel,
    SimilarityJudgeResponseModel,
    ValidatorHealthResponse,
    ValidatorInternalErrorResponse,
    ValidatorReadinessFailureResponse,
    ValidatorReadinessSuccessResponse,
    ValidatorResourceUsageResponse,
    ValidatorStatusResponse,
)
from harnyx_validator.infrastructure.http.similarity_stream import SimilarityStreamingResponse
from harnyx_validator.infrastructure.observability.sentry import capture_exception
from harnyx_validator.runtime.resource_usage import ValidatorResourceUsageSnapshot

logger = logging.getLogger("harnyx_validator.http")
_STATUS_PATH = "/validator/status"
_STATUS_TIMESTAMP_HEADER = "X-Harnyx-Status-Ts"


@dataclass(frozen=True)
class ToolRouteDeps:
    tool_executor: ToolExecutor
    tool_concurrency_limiter: ToolConcurrencyLimiter


ControlRouteAuth = Callable[[str, str, bytes, str | None], Awaitable[str]]


@dataclass(frozen=True)
class ValidatorControlDeps:
    status_provider: StatusProvider
    auth: ControlRouteAuth
    validator_hotkey: StatusSigner
    resource_usage_provider: ResourceUsageProvider
    batch_activity: BatchActivityTracker
    is_chutes_configured: bool = False
    is_openrouter_configured: bool = False
    platform_tool_proxy_platform: PlatformToolProxyPlatformPort | None = None
    platform_tool_proxy_scopes: PlatformToolProxyScopeRegistry | None = None
    similarity_judge: SimilarityJudgePort | None = None
    reference_judge: ReferenceJudgePort | None = None
    endpoint_execution: ValidatorEndpointExecution | None = None


class ReferenceJudgePort(Protocol):
    async def judge(self, request: ReferenceSelectionRequest) -> ScoreBreakdown: ...


class StatusSigner(Protocol):
    ss58_address: str

    def sign(self, payload: bytes) -> bytes: ...


class ResourceUsageProvider(Protocol):
    def snapshot(self) -> ValidatorResourceUsageSnapshot: ...


class SimilarityJudgePort(Protocol):
    async def judge(self, request: SimilarityJudgeRequest) -> SimilarityJudgeResult: ...


def _path_with_query(request: Request) -> str:
    path = request.url.path or "/"
    query = request.url.query
    if query:
        return f"{path}?{query}"
    return path


def add_tool_routes(app: FastAPI, dependency_provider: Callable[[], ToolRouteDeps]) -> None:
    def get_dependencies() -> ToolRouteDeps:
        return dependency_provider()

    tool_token_header = APIKeyHeader(name="x-platform-token", scheme_name="PlatformToken", auto_error=False)

    @app.post("/v1/tools/images", response_model=ImageReference, openapi_extra={
        "requestBody": {"required": True, "content": {
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
        }},
    })
    async def upload_image(
        request: Request,
        deps: ToolRouteDeps = Depends(get_dependencies),  # noqa: B008
        token_header: str | None = Security(tool_token_header),
        session_id: UUID = Header(alias=SESSION_ID_HEADER),  # noqa: B008
        metadata: str = Header(
            alias=IMAGE_UPLOAD_HEADER,
            description="JSON: upload_id (UUID), size_bytes (1–20971520), sha256 (64 lowercase hex characters).",
        ),
    ) -> ImageReference:
        if not token_header:
            raise HTTPException(status_code=401, detail="missing session authorization")
        try:
            upload = ImageUploadRequest.model_validate_json(metadata)
        except ValidationError:
            raise HTTPException(status_code=400, detail="invalid image upload metadata") from None
        try:
            return await deps.tool_executor.upload_image(session_id, token_header, upload, request.stream())
        except PermissionError:
            raise HTTPException(status_code=403, detail="image upload denied") from None
        except PlatformImageUploadRejectedError:
            raise HTTPException(status_code=400, detail="image upload rejected") from None
        except Exception:
            raise HTTPException(status_code=500, detail="image upload failed") from None

    @app.post(
        "/v1/tools/execute",
        response_model=ToolExecuteResponseDTO,
        description="Execute a tool invocation and return the tool result and usage.",
    )
    async def execute_tool(
        payload: ToolExecuteRequestDTO,
        deps: ToolRouteDeps = Depends(get_dependencies),  # noqa: B008
        token_header: str | None = Security(tool_token_header),
        session_id: UUID = Header(alias=SESSION_ID_HEADER),  # noqa: B008
    ) -> ToolExecuteResponseDTO | StreamingResponse:
        if not token_header:
            raise HTTPException(status_code=401, detail="missing x-platform-token header")
        invocation = ToolInvocationRequest(
            session_id=session_id,
            token=token_header,
            tool=payload.tool,
            args=payload.args,
            kwargs=payload.kwargs,
        )
        try:
            if requests_llm_chat_stream(payload.tool, payload.args, payload.kwargs):
                stream = open_tool_stream(
                    deps.tool_executor,
                    deps.tool_concurrency_limiter,
                    invocation,
                    error_frame=lambda exc: LlmChatErrorFrame(detail=_public_error_message(exc)),
                )
                return ToolStreamingResponse(stream)
            result = await execute_tool_with_concurrency_permit(
                deps.tool_executor,
                deps.tool_concurrency_limiter,
                invocation,
            )
        except ToolProviderError as exc:
            _log_tool_error(session_id, invocation, exc)
            raise HTTPException(status_code=400, detail=_public_error_message(exc)) from exc
        except (
            ConcurrencyLimitError,
            LookupError,
            PermissionError,
            RuntimeError,
            ValueError,
        ) as exc:
            _log_tool_error(session_id, invocation, exc)
            raise HTTPException(status_code=400, detail=_public_error_message(exc)) from exc
        return serialize_tool_execute_response(result)


    default_openapi = app.openapi

    def tool_openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = default_openapi()
            events = LLM_CHAT_PUBLIC_FRAME_ADAPTER.json_schema(ref_template="#/components/schemas/ToolStream{model}")
            schema.setdefault("components", {}).setdefault("schemas", {}).update({
                f"ToolStream{name}": value for name, value in events.pop("$defs", {}).items()
            })
            schema["paths"]["/v1/tools/execute"]["post"]["responses"]["200"]["content"]["text/event-stream"] = {
                "schema": events,
            }
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = tool_openapi  # type: ignore[invalid-assignment] -- FastAPI OpenAPI hook.


def add_system_routes(app: FastAPI, status_provider: StatusProvider) -> None:
    @app.get(
        "/healthz",
        response_model=ValidatorHealthResponse,
        description="Validator health check.",
    )
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(
        "/readyz",
        responses={
            200: {"model": ValidatorReadinessSuccessResponse},
            503: {
                "model": ValidatorReadinessFailureResponse,
                "description": "Validator is not ready.",
            },
        },
        description="Validator readiness check.",
    )
    def readyz(response: Response) -> dict[str, str]:
        if status_provider.platform_registration_ready() and status_provider.auth_ready():
            return {"status": "ok"}
        if status_provider.platform_registration_ready():
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            error = status_provider.auth_error()
            if error:
                return {"status": "auth_unavailable", "detail": error}
            return {"status": "waiting_for_auth_warmup"}
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        error = status_provider.platform_registration_error()
        if error:
            return {"status": "registration_failed", "detail": error}
        return {"status": "waiting_for_platform_registration"}


def _endpoint_path(request: Request) -> str:
    raw_path = request.scope.get("raw_path")
    path = raw_path.decode("ascii") if raw_path is not None else quote(request.url.path, safe="/%")
    query = request.scope.get("query_string", b"").decode("ascii")
    return f"{path}?{query}" if query else path


def _endpoint_contract(model: str) -> dict[str, Any]:
    return {
        "security": [{"BittensorAuth": []}],
        "parameters": [
            {
                "name": ENDPOINT_CALLBACK_CONTEXT_HEADER,
                "in": "header",
                "required": True,
                "schema": {"type": "string", "maxLength": 24_000},
            }
        ]
        if model == "EndpointCallback"
        else [],
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{model}"}}},
        },
    }


def add_control_routes(
    app: FastAPI,
    control_deps_provider: Callable[[], ValidatorControlDeps],
) -> None:
    def get_control_deps() -> ValidatorControlDeps:
        return control_deps_provider()

    @app.post(
        EXECUTION_PATH, response_model=EndpointProgress, openapi_extra=_endpoint_contract("EndpointExecutionWork")
    )
    async def execute_endpoint(request: Request) -> EndpointProgress:
        deps = get_control_deps()
        service = deps.endpoint_execution
        if service is None:
            raise HTTPException(status_code=503, detail="endpoint execution unavailable")
        body = await _endpoint_body(request, ENDPOINT_REPORT_MAX_BYTES)
        try:
            await deps.auth("POST", _endpoint_path(request), body, request.headers.get("Authorization"))
            return await service.execute(EndpointExecutionWork.model_validate_json(body, strict=True))
        except VerificationError as exc:
            raise HTTPException(status_code=401, detail=exc.message) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(
        EXECUTION_PATH + "/{assignment_id}/callback",
        response_model=EndpointCallbackAcknowledgement,
        openapi_extra=_endpoint_contract("EndpointCallback"),
    )
    async def endpoint_callback(assignment_id: UUID, request: Request) -> EndpointCallbackAcknowledgement:
        service = get_control_deps().endpoint_execution
        if service is None:
            raise HTTPException(status_code=503, detail="endpoint execution unavailable")
        body = await _endpoint_body(request, ENDPOINT_CALLBACK_MAX_BYTES)
        received_at = datetime.now(UTC)
        try:
            return await service.accept_callback(
                assignment_id=assignment_id,
                delegation=parse_delegation_header(request.headers.get(ENDPOINT_CALLBACK_CONTEXT_HEADER)),
                raw_body=body,
                received_at=received_at,
                authorization_header=request.headers.get("Authorization"),
                signed_path=_endpoint_path(request),
            )
        except VerificationError as exc:
            raise HTTPException(status_code=401, detail=exc.message) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Platform has not confirmed a durable result") from exc

    bittensor_header = APIKeyHeader(name="Authorization", scheme_name="BittensorAuth", auto_error=False)

    async def require_bittensor_caller(
        request: Request,
        deps: ValidatorControlDeps = Depends(get_control_deps),  # noqa: B008
        _auth_header: str | None = Security(bittensor_header),
    ) -> str:
        body = await request.body()
        path_qs = _path_with_query(request)
        authorization_header = request.headers.get("authorization")
        try:
            caller = await deps.auth(
                request.method,
                path_qs,
                body,
                authorization_header,
            )
        except VerificationError as exc:
            if exc.code == "caller_not_allowed":
                status_code = 403
            elif exc.code == "auth_unavailable":
                status_code = 503
            else:
                status_code = 401
            raise HTTPException(status_code=status_code, detail=exc.message) from exc
        return caller

    @app.post(
        "/validator/miner-task-batches/{batch_id}/reference-selection",
        response_model=ScoreBreakdown,
        description=(
            "Gate a signed endpoint answer on exact dataset F1 before comparing it against the dataset "
            "reference in both orders."
        ),
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/ReferenceSelectionRequest"},
                    }
                },
            }
        },
    )
    async def judge_reference(
        batch_id: UUID,
        request: Request,
        deps: ValidatorControlDeps = Depends(get_control_deps),  # noqa: B008
        _caller: str = Security(require_bittensor_caller),
    ) -> ScoreBreakdown:
        try:
            payload = ReferenceSelectionRequest.model_validate_json(await request.body(), strict=True)
        except ValidationError as exc:
            detail = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" if err["loc"] else err["msg"]
                for err in exc.errors(include_input=False)
            )
            raise HTTPException(status_code=422, detail=detail) from exc
        if batch_id != payload.batch_id:
            raise HTTPException(status_code=422, detail="reference batch identity mismatch")
        if deps.reference_judge is None:
            raise HTTPException(status_code=503, detail="reference judge is not configured")
        try:
            return await deps.reference_judge.judge(payload)
        except Exception as exc:
            capture_exception(exc)
            raise HTTPException(status_code=502, detail="reference judgment failed") from exc

    @app.post(
        "/validator/miner-task-batches/{batch_id}/similarity",
        response_model=SimilarityJudgeResponseModel,
        responses={
            502: {"model": SimilarityJudgeFailureResponseModel},
            500: {"model": ValidatorInternalErrorResponse},
        },
        description="Run a validator-owned similarity judge; request text/event-stream for live diagnostics.",
        openapi_extra={"responses": {"200": {"content": {"text/event-stream": {"schema": {"type": "string"}}}}}},
    )
    async def judge_similarity(
        request: Request,
        batch_id: UUID,
        payload: SimilarityJudgeRequestModel,
        deps: ValidatorControlDeps = Depends(get_control_deps),  # noqa: B008
        _caller: str = Security(require_bittensor_caller),
    ) -> SimilarityJudgeResponseModel | JSONResponse | StreamingResponse:
        if deps.similarity_judge is None:
            return await _similarity_judge_response(request, batch_id, payload, deps)
        if any(part.strip() == "text/event-stream" for part in request.headers.get("accept", "").split(",")):
            return SimilarityStreamingResponse(lambda: _similarity_judge_response(request, batch_id, payload, deps))
        return await _similarity_judge_response(request, batch_id, payload, deps)

    @app.get(
        _STATUS_PATH,
        response_model=ValidatorStatusResponse,
        responses={500: {"model": ValidatorInternalErrorResponse}},
        description="Return a validator status snapshot for platform health checks.",
    )
    def status(
        request: Request,
        deps: ValidatorControlDeps = Depends(get_control_deps),  # noqa: B008
        _caller: str = Security(require_bittensor_caller),
    ) -> ValidatorStatusResponse | JSONResponse:
        try:
            snapshot = deps.status_provider.snapshot()
            response = ValidatorStatusResponse(
                **snapshot,
                hotkey=deps.validator_hotkey.ss58_address,
                is_chutes_configured=deps.is_chutes_configured,
                is_openrouter_configured=deps.is_openrouter_configured,
                resource_usage=_safe_resource_usage_response(deps.resource_usage_provider),
            )
            request_ts = request.headers.get(_STATUS_TIMESTAMP_HEADER)
            if request_ts is None:
                return response
            proof_payload = _build_status_proof_payload(
                request_ts=request_ts,
                hotkey=response.hotkey,
                status=response.status,
                running=response.running,
                rating_worker_ready=response.rating_worker_ready,
            )
            return response.model_copy(update={"signature_hex": deps.validator_hotkey.sign(proof_payload).hex()})
        except Exception as exc:
            return _control_route_internal_error_response(request, exc)

    default_openapi = app.openapi

    def reference_openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            schema = default_openapi()
            for model in (ReferenceSelectionRequest, EndpointExecutionWork, EndpointCallback):
                model_schema = model.model_json_schema(ref_template=f"#/components/schemas/{model.__name__}{{model}}")
                schemas = schema.setdefault("components", {}).setdefault("schemas", {})
                schemas.update(
                    {
                        f"{model.__name__}{name}": definition
                        for name, definition in model_schema.pop("$defs", {}).items()
                    }
                )
                schemas[model.__name__] = model_schema
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = reference_openapi  # type: ignore[invalid-assignment] -- FastAPI OpenAPI hook.


_TOOL_ERROR_DETAIL_LIMIT = 512
_TOOL_METADATA_FIELD_LIMIT = 128
_EXPECTED_TOOL_ERROR_TYPES = (
    ToolProviderError,
    ConcurrencyLimitError,
    BudgetExceededError,
    SessionBudgetExhaustedError,
    ToolInvocationTimeoutError,
    ProviderCredentialUnavailableError,
    ToolInvocationRejectedError,
    LookupError,
    PermissionError,
    ValueError,
)


def _bounded_log_text(value: str, *, limit: int) -> str:
    if len(value) <= limit:
        return value
    suffix = "... (truncated)"
    return value[: max(0, limit - len(suffix))] + suffix


def _safe_string_field(value: object, *, limit: int = _TOOL_METADATA_FIELD_LIMIT) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return _bounded_log_text(stripped, limit=limit)


def _log_tool_error(
    request_session_id: UUID,
    invocation: ToolInvocationRequest,
    exc: Exception,
) -> None:
    data: dict[str, object] = {
        "tool": invocation.tool,
        "session_id": str(invocation.session_id),
        "request_session_id": str(request_session_id),
        "error_type": exc.__class__.__name__,
        "error_detail": _bounded_log_text(str(exc), limit=_TOOL_ERROR_DETAIL_LIMIT),
    }
    model = _safe_string_field(invocation.kwargs.get("model"))
    if model is not None:
        data["model"] = model
    provider = _safe_string_field(getattr(exc, "provider", None)) or _safe_string_field(
        invocation.kwargs.get("provider")
    )
    if provider is not None:
        data["provider"] = provider
    logger.error(
        "tool execution failed",
        exc_info=not isinstance(exc, _EXPECTED_TOOL_ERROR_TYPES),
        extra={"data": data},
    )


def _public_error_message(exc: Exception) -> str:
    platform_provider_message = _platform_tool_proxy_provider_failure_message(exc)
    if platform_provider_message is not None:
        return platform_provider_message
    if isinstance(exc, PermissionError):
        return "session token rejected"
    if isinstance(exc, LookupError):
        return "session not found"
    if isinstance(exc, ConcurrencyLimitError):
        return "tool concurrency limit reached"
    if isinstance(exc, ValueError):
        return "tool response validation failed"
    return "tool execution failed"


def _platform_tool_proxy_provider_failure_message(exc: Exception) -> str | None:
    if not isinstance(exc, ToolProviderError):
        return None
    error_code = getattr(exc, "error_code", None)
    if error_code != "provider_failed":
        return None
    return public_llm_provider_failure_summary(str(exc))


def _control_route_request_id(request: Request) -> str:
    state = request.scope.get("state", {})
    if isinstance(state, dict):
        request_id = state.get("request_id")
        if isinstance(request_id, str) and request_id:
            return request_id
    header_request_id = request.headers.get("x-request-id")
    if header_request_id:
        return header_request_id
    return uuid4().hex


def _unwrap_control_route_exception(exc: Exception) -> Exception:
    if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        first = exc.exceptions[0]
        if isinstance(first, Exception):
            return _unwrap_control_route_exception(first)
        return cast(Exception, first)
    return exc


def _control_route_internal_error_response(request: Request, exc: Exception) -> JSONResponse:
    exc = _unwrap_control_route_exception(exc)
    capture_exception(exc)
    payload = ValidatorInternalErrorResponse(
        error_code="internal_server_error",
        error_message=str(exc) or type(exc).__name__,
        exception_type=type(exc).__name__,
        request_id=_control_route_request_id(request),
        traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    )
    return JSONResponse(status_code=500, content=payload.model_dump(mode="json"))


def _serialize_resource_usage(
    snapshot: ValidatorResourceUsageSnapshot,
) -> ValidatorResourceUsageResponse:
    return ValidatorResourceUsageResponse(
        captured_at=snapshot.captured_at.isoformat(),
        cpu_percent=snapshot.cpu_percent,
        cpu_capacity_cores=snapshot.cpu_capacity_cores,
        memory_used_bytes=snapshot.memory_used_bytes,
        memory_total_bytes=snapshot.memory_total_bytes,
        memory_percent=snapshot.memory_percent,
        disk_used_bytes=snapshot.disk_used_bytes,
        disk_total_bytes=snapshot.disk_total_bytes,
        disk_percent=snapshot.disk_percent,
    )


def _safe_resource_usage_response(
    provider: ResourceUsageProvider,
) -> ValidatorResourceUsageResponse | None:
    try:
        return _serialize_resource_usage(provider.snapshot())
    except Exception:
        logger.exception("validator resource usage sampling failed")
        return None


def _build_status_proof_payload(
    *,
    request_ts: str,
    hotkey: str,
    status: str,
    running: bool,
    rating_worker_ready: bool | None = None,
) -> bytes:
    return "\n".join(
        (
            "validator-status-v1",
            f"path={_STATUS_PATH}",
            f"request_ts={request_ts}",
            f"hotkey={hotkey}",
            f"status={status}",
            f"running={running}",
        )
        + (() if rating_worker_ready is None else (f"rating_worker_ready={rating_worker_ready}",))
    ).encode("utf-8")


__all__ = [
    "ToolRouteDeps",
    "ValidatorControlDeps",
    "add_tool_routes",
    "add_system_routes",
    "add_control_routes",
]


async def _endpoint_body(request: Request, limit: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(status_code=413, detail="endpoint request body exceeds size limit")
        body.extend(chunk)
    return bytes(body)


class ToolStreamingResponse(StreamingResponse):
    """Keep the invocation deadline active while ASGI sends terminal bytes."""

    def __init__(self, stream: LlmChatExecutionStream) -> None:
        super().__init__(
            stream.body(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = super().__call__
        await self._stream.deliver(lambda: response(scope, receive, send))


async def _similarity_judge_response(
    request: Request, batch_id: UUID, payload: SimilarityJudgeRequestModel, deps: ValidatorControlDeps
) -> JSONResponse:
    try:
        if deps.similarity_judge is None:
            raise LlmProviderConfigurationError("similarity judge is not configured")
        result = await deps.similarity_judge.judge(payload.to_domain(batch_id=batch_id))
    except HTTPException:
        raise
    except (RuntimeError, ValueError) as exc:
        error_response = SimilarityJudgeFailureResponseModel(
            error_code="similarity_judge_failed",
            retryable=_similarity_failure_retryable(exc),
            detail=str(exc),
            judge_usage=getattr(exc, "judge_usage", None),
            provider_evidence=getattr(exc, "provider_evidence", ()),
        )
        return JSONResponse(
            status_code=503 if deps.similarity_judge is None else 502,
            content=error_response.model_dump(mode="json"),
        )
    except Exception as exc:
        return _control_route_internal_error_response(request, exc)
    return JSONResponse(content=SimilarityJudgeResponseModel.from_domain(result).model_dump(mode="json"))


def _similarity_failure_retryable(error: Exception) -> bool:
    """Preserve operator-action failures through provider exception wrapping."""
    cause: BaseException | None = error
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, LlmProviderConfigurationError):
            return False
        if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code in {401, 403, 404}:
            return False
        if isinstance(cause, OpenAiStreamError) and str(cause.code) in {"401", "403", "404"}:
            return False
        cause = cause.__cause__
    return True
