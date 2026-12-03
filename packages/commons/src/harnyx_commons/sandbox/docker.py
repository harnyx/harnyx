"""Docker-backed sandbox manager implementation shared across services."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from harnyx_commons.json_types import JsonValue
from harnyx_commons.protocol_headers import (
    HOST_CONTAINER_URL_HEADER,
    SESSION_ID_HEADER,
)
from harnyx_commons.sandbox.client import (
    InvalidSandboxResponseError,
    SandboxClient,
    SandboxInvocationResult,
    SandboxInvokeError,
    SandboxResponseProcessingError,
    parse_execution_completion,
)
from harnyx_commons.sandbox.diagnostic_files import (
    ensure_private_diagnostic_dir,
    write_private_json,
    write_private_text,
)
from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxManager, SandboxStartError
from harnyx_commons.sandbox.options import (
    CONTROL_TOKEN_ENV,
    CONTROL_TOKEN_HEADER,
    DEFAULT_TOKEN_HEADER,
    BlockIOLimits,
    SandboxOptions,
)
from harnyx_miner_sdk.sandbox_headers import WORKSPACE_RELEASED_HEADER
from harnyx_miner_sdk.sandbox_protocol import (
    EVALUATION_RESOURCE_POLICY_ENV,
    QUERY_CGROUP_ISOLATION_ENV,
    QUERY_CGROUP_ISOLATION_LABEL,
    QUERY_CGROUP_ISOLATION_V1,
    SANDBOX_OOM_AFFECTED,
    SANDBOX_OOM_DRAINING,
    SandboxAdmission,
    SandboxResourceStatus,
)
from harnyx_miner_sdk.tools.time_budget import ExecutionTimeBudgetDTO

logger = logging.getLogger(__name__)

_MOUNTINFO_CONTAINER_ID_PATTERN = re.compile(r"/containers/([0-9a-f]{12,64})/(?:hostname|hosts|resolv\.conf)(?:\s|$)")
_HEX_CONTAINER_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_GATE_VOLUME_LABEL = "harnyx.sandbox.gate"
_CGROUP_PROVISION_MODULE = "harnyx_sandbox.sandbox.cgroup_provision"
_CGROUP_START_POLL_ATTEMPTS = 450
_CGROUP_START_POLL_SLEEP_SECONDS = 0.09
_DOCKER_OOM_SCOPE_RETRIES = 5
_DOCKER_OOM_SCOPE_RETRY_SLEEP_SECONDS = 0.05
_DOCKER_OOM_SCOPE_HTTP_TIMEOUT_SECONDS = 0.5
_NON_SENSITIVE_DIAGNOSTIC_ENV_KEYS = frozenset({"SANDBOX_HOST", "SANDBOX_PORT"})
_SANDBOX_ENTRYPOINT_CONNECT_ATTEMPTS = 2
_SANDBOX_RESPONSE_HEADROOM_SECONDS = 10.0
_CONTAINER_IP_READY_TIMEOUT_SECONDS = 5.0
_CONTAINER_IP_READY_POLL_INTERVAL_SECONDS = 0.1
_IMAGE_PULL_ATTEMPTS = 3
_IMAGE_PULL_INITIAL_BACKOFF_SECONDS = 1.0
_RETRYABLE_SANDBOX_ENTRYPOINT_CONNECTION_NOT_ESTABLISHED_ERRORS = (httpx.ConnectError,)


class CgroupIsolationSetupError(RuntimeError):
    """Per-query cgroup v2 setup failed and temporary container resources were cleanly removed."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


class _ContainerIpNotReadyError(RuntimeError):
    """Docker has not published a usable container IP for the configured network yet."""


class _UnreadySandboxClient(SandboxClient):
    """Non-invokable client used only to retain an unremoved startup attempt."""

    async def invoke(
        self,
        entrypoint: str,
        *,
        payload: Mapping[str, JsonValue],
        context: Mapping[str, JsonValue],
        token: str,
        session_id: UUID,
        include_failure_details: bool = True,
        admission: SandboxAdmission | None = None,
    ) -> SandboxInvocationResult | Mapping[str, JsonValue]:
        del entrypoint, payload, context, token, session_id, include_failure_details, admission
        raise RuntimeError("unready sandbox cannot accept invocations")

    def close(self) -> None:
        return None


_OOMEventSource = Literal["docker_event", "docker_inspect"]


class _ScopedLeafOOMClassifier:
    """Distinguish cleanly isolated leaf OOMs from container-wide OOM events.

    Returns True when the OOM must drain the container (fail safe), and False
    only when the supervisor's trusted /resources endpoint proves the event is
    accounted for by a clean per-query leaf OOM.
    """

    def __init__(
        self,
        *,
        base_url: str,
        control_token: str,
        http_get: Callable[..., httpx.Response] = httpx.get,
        sleep: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._url = base_url + "/resources"
        self._headers = {CONTROL_TOKEN_HEADER: control_token}
        self._http_get = http_get
        self._sleep = sleep
        self._stop_event = stop_event or threading.Event()
        self._lock = threading.Lock()
        self._accounted_leaf_ooms = 0

    def _fetch_status(self) -> SandboxResourceStatus | None:
        if self._stop_event.is_set():
            return None
        try:
            response = self._http_get(
                self._url,
                headers=self._headers,
                timeout=_DOCKER_OOM_SCOPE_HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return SandboxResourceStatus.model_validate_json(response.content)
        except (httpx.HTTPError, ValueError):
            return None

    def _wait_retry(self) -> bool:
        if self._stop_event.is_set():
            return True
        if self._sleep is not None:
            self._sleep(_DOCKER_OOM_SCOPE_RETRY_SLEEP_SECONDS)
            return self._stop_event.is_set()
        return self._stop_event.wait(_DOCKER_OOM_SCOPE_RETRY_SLEEP_SECONDS)

    def __call__(self, source: _OOMEventSource) -> bool:
        with self._lock:
            if self._stop_event.is_set():
                return True
            if source == "docker_inspect":
                status = self._fetch_status()
                if status is None:
                    return True
                if status.counter_status != "ready" or status.draining or status.oom_kill_count > 0:
                    return True
                # Docker's State.OOMKilled stays sticky true after an isolated leaf OOM,
                # so it is safe to ignore only when at least one isolated leaf OOM occurred.
                return status.leaf_oom_count == 0

            for attempt in range(_DOCKER_OOM_SCOPE_RETRIES):
                if self._stop_event.is_set():
                    return True
                status = self._fetch_status()
                if status is None:
                    return True
                if status.counter_status != "ready" or status.draining or status.oom_kill_count > 0:
                    return True
                if status.leaf_oom_count > self._accounted_leaf_ooms:
                    self._accounted_leaf_ooms += 1
                    return False
                if attempt + 1 < _DOCKER_OOM_SCOPE_RETRIES and self._wait_retry():
                    return True
            # Excess or unexplained Docker OOM event without a matching isolated leaf OOM.
            return True


class _DockerOOMObservation:
    """Positive daemon evidence retained until the deployment client is closed."""

    def __init__(
        self,
        docker: str,
        container: str,
        run: Callable[..., subprocess.CompletedProcess[str]],
        popen: Callable[..., subprocess.Popen[str]],
        scope_event: Callable[[_OOMEventSource], bool] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._docker, self._container, self._run = docker, container, run
        self.oom_seen = False
        self._scope_event = scope_event
        self._stop_event = stop_event or threading.Event()
        self._lock = threading.Lock()
        self._process = popen(
            [
                docker,
                "events",
                "--since",
                str(int(time.time()) - 1),
                "--filter",
                f"container={container}",
                "--filter",
                "event=oom",
                "--format",
                "{{.Action}}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._read, name="sandbox-oom", daemon=True)
        self._thread.start()

    def _should_record_oom(self, source: _OOMEventSource) -> bool:
        if self._scope_event is None:
            return True
        return self._scope_event(source)

    def check_ready(self) -> None:
        if self.refresh() is None or self._process.poll() is not None:
            raise RuntimeError("sandbox external OOM observation unavailable")

    def _read(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            if self._stop_event.is_set():
                break
            if line.strip() == "oom":
                with self._lock:
                    if self._stop_event.is_set():
                        break
                    if not self.oom_seen and self._should_record_oom("docker_event"):
                        self.oom_seen = True
                        logger.warning(
                            "sandbox OOM observed",
                            extra={"container": self._container, "source": "docker_event"},
                        )

    def observe(self) -> bool | None:
        if self.oom_seen:
            return True
        return False if self._process.poll() is None else None

    def refresh(self) -> bool | None:
        if self.oom_seen:
            return True
        try:
            result = self._run(
                [self._docker, "inspect", "--format", "{{.State.OOMKilled}}", self._container],
                capture_output=True,
                text=True,
                check=True,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        value = result.stdout.strip()
        if value == "true":
            with self._lock:
                if not self.oom_seen and self._should_record_oom("docker_inspect"):
                    self.oom_seen = True
                    logger.warning(
                        "sandbox OOM observed",
                        extra={"container": self._container, "source": "docker_inspect"},
                    )
        if value not in {"true", "false"}:
            return None
        return True if self.oom_seen else self.observe()

    def close(self) -> None:
        self._stop_event.set()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2.0)
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise RuntimeError("sandbox OOM observer cleanup unconfirmed")
        if self._process.stdout is not None:
            self._process.stdout.close()


class HttpSandboxClient(SandboxClient):
    """Sandbox client backed by an HTTP endpoint exposed by the sandbox container."""

    def __init__(
        self,
        base_url: str,
        *,
        control_token: str,
        host_container_url: str | None = None,
        timeout: float = 310.0,
        client: httpx.AsyncClient | None = None,
        connect_attempts: int = _SANDBOX_ENTRYPOINT_CONNECT_ATTEMPTS,
    ) -> None:
        if connect_attempts < 1:
            raise ValueError("sandbox connect_attempts must be at least 1")
        if not control_token:
            raise ValueError("sandbox control credential is required")
        self._observe_resources: Callable[[], bool | None] | None = None
        self._close_observer: Callable[[], None] | None = None
        self._oom_seen = False
        self._released_workspaces: set[str] = set()
        self._cleanup_retirement_required = False
        self._external_available = True
        self._control_token = control_token
        self._token_header = DEFAULT_TOKEN_HEADER
        self._host_container_url = host_container_url
        self._connect_attempts = connect_attempts
        self._owns_client = client is None
        self._client: httpx.AsyncClient = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            limits=httpx.Limits(max_keepalive_connections=0),
        )

    def configure_resources(
        self,
        observe: Callable[[], bool | None],
        close_observer: Callable[[], None],
        reconcile: Callable[[], bool | None] | None = None,
    ) -> None:
        self._observe_resources = observe
        self._reconcile_resources = reconcile or observe
        self._close_observer = close_observer

    @property
    def draining(self) -> bool:
        # The daemon reader may have observed OOM since the last HTTP resource poll.
        if not self._oom_seen and self._observe_resources is not None and self._observe_resources() is True:
            self._record_oom(source="docker")
        return self._oom_seen

    @property
    def cleanup_retirement_required(self) -> bool:
        return self._cleanup_retirement_required

    def _record_oom(self, *, source: str, oom_kill_count: int | None = None) -> None:
        if self._oom_seen:
            return
        self._oom_seen = True
        logger.warning(
            "sandbox OOM gate closed",
            extra={
                "sandbox_base_url": str(self._client.base_url),
                "source": source,
                "oom_kill_count": oom_kill_count,
            },
        )

    async def resource_status(self) -> SandboxResourceStatus:
        if self._observe_resources is None:
            return await super().resource_status()
        positive = self._observe_resources()
        self._external_available = positive is not None
        if positive is True:
            self._record_oom(source="docker")
        try:
            response = await self._client.get(
                "/resources", headers={CONTROL_TOKEN_HEADER: self._control_token}, timeout=2.0
            )
            response.raise_for_status()
            status = SandboxResourceStatus.model_validate_json(response.content)
            if status.draining or status.oom_kill_count > 0:
                self._record_oom(source="cgroup_v2", oom_kill_count=status.oom_kill_count)
            if status.counter_status == "ready":
                return status.model_copy(update={"draining": self._oom_seen})
        except (httpx.HTTPError, ValueError):
            pass
        positive = await asyncio.to_thread(self._reconcile_resources)
        self._external_available = positive is not None
        if positive is True:
            self._record_oom(source="docker_reconcile")
        return SandboxResourceStatus(counter_status="unavailable", oom_kill_count=0, draining=self._oom_seen)

    async def _resolve_failure_resources(self, deadline: float) -> bool:
        if self._observe_resources is None:
            return False
        try:
            async with asyncio.timeout_at(deadline):
                while True:
                    status = await self.resource_status()
                    if self.draining:
                        return True
                    if status.counter_status == "ready" or not self._external_available:
                        return False
                    await asyncio.sleep(0.1)
        except TimeoutError:
            return self.draining

    def configure(
        self,
        *,
        host_container_url: str | None = None,
    ) -> None:
        if host_container_url is not None:
            self._host_container_url = host_container_url

    def consume_workspace_release(self, workspace_id: str) -> bool:
        if workspace_id not in self._released_workspaces:
            return False
        self._released_workspaces.remove(workspace_id)
        return True

    @asynccontextmanager
    async def admission(
        self, limit_seconds: float, token: str, *, include_wait_in_budget: bool = False, workspace_id: str | None = None
    ) -> AsyncIterator[SandboxAdmission]:
        headers = {
            self._token_header: token,
            HOST_CONTAINER_URL_HEADER: self._host_container_url or "",
            CONTROL_TOKEN_HEADER: self._control_token,
        }
        try:
            response = await self._post_with_connect_retry(
                "/admission",
                json={"limit_seconds": limit_seconds, "include_wait_in_budget": include_wait_in_budget,
                      **({"workspace_id": workspace_id} if workspace_id is not None else {})},
                headers=headers,
                timeout=None,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail_code = _parse_sandbox_response_detail(
                _unwrap_response_detail(_response_json_or_text(exc.response))
            ).code
            if exc.response.status_code == 503 and detail_code == "SandboxCleanupUnconfirmed":
                self._cleanup_retirement_required = True
            if self._observe_resources is not None:
                if detail_code == SANDBOX_OOM_DRAINING:
                    self._record_oom(source="admission_response")
                else:
                    await self._resolve_failure_resources(time.monotonic() + limit_seconds)
            raise _sandbox_invoke_error(
                status_code=exc.response.status_code,
                detail=_unwrap_response_detail(_response_json_or_text(exc.response)),
                message="sandbox admission rejected",
                remote_state_uncertain=(
                    exc.response.status_code == 503
                    and _parse_sandbox_response_detail(
                        _unwrap_response_detail(_response_json_or_text(exc.response))
                    ).code
                    == "SandboxCleanupUnconfirmed"
                ),
            ) from exc
        except httpx.RequestError as exc:
            if self._observe_resources is not None:
                await self._resolve_failure_resources(time.monotonic() + limit_seconds)
            raise _sandbox_invoke_error(
                status_code=504 if isinstance(exc, httpx.TimeoutException) else 0,
                detail={"exception": type(exc).__name__, "error": "sandbox admission request failed"},
                message="sandbox admission request failed",
                remote_state_uncertain=not isinstance(exc, httpx.ConnectError),
            ) from exc
        try:
            admission = SandboxAdmission.model_validate_json(response.content)
        except ValueError as exc:
            raise InvalidSandboxResponseError("sandbox returned invalid admission") from exc
        try:
            yield admission
        finally:
            with contextlib.suppress(httpx.HTTPError):
                await self._client.post(
                    "/admission/release",
                    json=admission.model_dump(mode="json"),
                    headers=headers,
                    timeout=2.0,
                )

    async def invoke(
        self,
        entrypoint: str,
        *,
        payload: Mapping[str, JsonValue],
        context: Mapping[str, JsonValue],
        token: str,
        session_id: UUID,
        include_failure_details: bool = True,
        admission: SandboxAdmission | None = None,
    ) -> SandboxInvocationResult | Mapping[str, JsonValue]:
        limit = ExecutionTimeBudgetDTO.model_validate(context.get("time_budget")).limit_seconds
        if admission is not None:
            return await self._invoke_admitted(
                entrypoint,
                payload=payload,
                context=context,
                token=token,
                session_id=session_id,
                include_failure_details=include_failure_details,
                admission=admission,
            )
        try:
            async with asyncio.timeout(limit + _SANDBOX_RESPONSE_HEADROOM_SECONDS) as deadline:
                async with self.admission(limit, token, include_wait_in_budget=True) as reserved:
                    try:
                        return await self._invoke_admitted(
                            entrypoint,
                            payload=payload,
                            context=context,
                            token=token,
                            session_id=session_id,
                            include_failure_details=include_failure_details,
                            admission=reserved,
                        )
                    finally:
                        # Release has its own bounded request; it must not turn a
                        # received outcome into an uncertain execution timeout.
                        if not deadline.expired():
                            deadline.reschedule(None)
        except TimeoutError as exc:
            # No response means the container may be unusable even when the
            # deadline expired before query activation, during admission.
            raise _sandbox_invoke_error(
                status_code=504,
                detail={"exception": "TimeoutException", "error": "sandbox invocation timed out"},
                message="sandbox invocation timed out",
                remote_state_uncertain=True,
            ) from exc

    async def _invoke_admitted(
        self,
        entrypoint: str,
        *,
        payload: Mapping[str, JsonValue],
        context: Mapping[str, JsonValue],
        token: str,
        session_id: UUID,
        include_failure_details: bool = True,
        admission: SandboxAdmission,
    ) -> SandboxInvocationResult | Mapping[str, JsonValue]:
        # Docker callers and their sandbox share the host's monotonic clock.
        deadline = min(
            time.monotonic() + ExecutionTimeBudgetDTO.model_validate(context.get("time_budget")).limit_seconds,
            admission.deadline_monotonic_ns / 1e9,
        )
        try:
            return await self._invoke_admitted_once(
                entrypoint,
                payload=payload,
                context=context,
                token=token,
                session_id=session_id,
                include_failure_details=include_failure_details,
                admission=admission,
            )
        except (SandboxInvokeError, InvalidSandboxResponseError) as exc:
            if (
                self._observe_resources is not None
                and isinstance(exc, SandboxInvokeError)
                and exc.detail_code == SANDBOX_OOM_AFFECTED
            ):
                self._record_oom(source="invocation_response")
            positive = self.draining
            if not positive:
                try:
                    async with asyncio.timeout_at(deadline):
                        positive = await self._resolve_failure_resources(deadline)
                except TimeoutError:
                    positive = self.draining
            if positive:
                raise SandboxInvokeError(
                    "execution lost its result in an OOM-affected sandbox",
                    status_code=503,
                    detail_code=SANDBOX_OOM_AFFECTED,
                    completed_at=exc.completed_at if isinstance(exc, SandboxInvokeError) else None,
                    detail_exception=None,
                    detail_error=None,
                ) from exc
            raise

    async def _invoke_admitted_once(
        self,
        entrypoint: str,
        *,
        payload: Mapping[str, JsonValue],
        context: Mapping[str, JsonValue],
        token: str,
        session_id: UUID,
        include_failure_details: bool = True,
        admission: SandboxAdmission,
    ) -> SandboxInvocationResult | Mapping[str, JsonValue]:
        context_payload = dict(context)
        time_budget = ExecutionTimeBudgetDTO.model_validate(context_payload.get("time_budget"))
        headers: dict[str, str] = {
            CONTROL_TOKEN_HEADER: self._control_token,
            self._token_header: token,
            SESSION_ID_HEADER: str(session_id),
            HOST_CONTAINER_URL_HEADER: self._host_container_url or "",
            "Connection": "close",
        }
        completed_at = None
        try:
            response = await self._post_entrypoint_with_connect_retry(
                entrypoint=entrypoint,
                payload=payload,
                context=context_payload,
                headers=headers,
                session_id=session_id,
                limit_seconds=time_budget.limit_seconds,
                admission=admission,
            )
            if admission.workspace_id and response.headers.get(WORKSPACE_RELEASED_HEADER) == admission.workspace_id:
                self._released_workspaces.add(admission.workspace_id)
            completed_at = parse_execution_completion(response.headers)
            if entrypoint == "query" and completed_at is None:
                raise SandboxResponseProcessingError("sandbox omitted trusted query completion")
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            logger.error(
                "sandbox entrypoint request timed out: entrypoint=%s session_id=%s",
                entrypoint,
                session_id,
                exc_info=exc if include_failure_details else None,
                extra={"entrypoint": entrypoint, "session_id": str(session_id)},
            )
            raise _sandbox_invoke_error(
                status_code=504,
                detail={
                    "exception": "TimeoutException",
                    "error": str(exc) if include_failure_details else None,
                },
                message=(f"sandbox entrypoint request timed out: entrypoint={entrypoint} session_id={session_id}"),
                remote_state_uncertain=True,
            ) from (exc if include_failure_details else None)
        except httpx.RequestError as exc:  # pragma: no cover - network errors
            logger.error(
                "sandbox entrypoint request failed: entrypoint=%s session_id=%s",
                entrypoint,
                session_id,
                exc_info=exc if include_failure_details else None,
                extra={
                    "entrypoint": entrypoint,
                    "session_id": str(session_id),
                },
            )
            raise _sandbox_invoke_error(
                status_code=0,
                detail={
                    "exception": exc.__class__.__name__,
                    "error": str(exc) if include_failure_details else None,
                },
                message=(f"sandbox entrypoint request failed: entrypoint={entrypoint} session_id={session_id}"),
                remote_state_uncertain=True,
            ) from (exc if include_failure_details else None)
        except httpx.HTTPStatusError as exc:
            try:
                detail_payload = _unwrap_response_detail(_response_json_or_text(exc.response))
                detail = _parse_sandbox_response_detail(detail_payload)
            except Exception as processing_exc:
                logger.error(
                    "sandbox response processing failed after receipt: entrypoint=%s session_id=%s",
                    entrypoint,
                    session_id,
                    exc_info=processing_exc if include_failure_details else None,
                    extra={"entrypoint": entrypoint, "session_id": str(session_id)},
                )
                raise SandboxResponseProcessingError(
                    f"sandbox response processing failed: entrypoint={entrypoint} session_id={session_id}"
                ) from (processing_exc if include_failure_details else None)
            status = exc.response.status_code
            if status == 503 and detail.code == "SandboxCleanupUnconfirmed":
                self._cleanup_retirement_required = True
            logger.error(
                "sandbox entrypoint request failed: entrypoint=%s status=%s session_id=%s",
                entrypoint,
                status,
                session_id,
                exc_info=exc if include_failure_details else None,
                extra={
                    "entrypoint": entrypoint,
                    "status": status,
                    "session_id": str(session_id),
                    **({"detail": detail} if include_failure_details else {}),
                },
            )
            raise SandboxInvokeError(
                (
                    f"sandbox entrypoint request failed with status {status}: {detail.raw}"
                    if include_failure_details
                    else f"sandbox entrypoint request failed with status {status}"
                ),
                status_code=status,
                completed_at=completed_at,
                remote_state_uncertain=(status == 503 and detail.code == "SandboxCleanupUnconfirmed"),
                detail_code=detail.code,
                detail_exception=detail.exception,
                detail_error=detail.error if include_failure_details else None,
            ) from (exc if include_failure_details else None)
        try:
            body = response.json()
            result = _parse_sandbox_invoke_result(body)
            if entrypoint == "query":
                if completed_at is None:
                    raise SandboxResponseProcessingError("sandbox omitted trusted query completion")
                return SandboxInvocationResult(result, completed_at)
            return _require_json_object(result, label="sandbox response result must be a JSON object")
        except (TypeError, ValueError) as exc:
            logger.error(
                "sandbox entrypoint returned an invalid response: entrypoint=%s session_id=%s",
                entrypoint,
                session_id,
                exc_info=exc if include_failure_details else None,
                extra={"entrypoint": entrypoint, "session_id": str(session_id)},
            )
            raise InvalidSandboxResponseError(
                f"sandbox entrypoint returned an invalid response: entrypoint={entrypoint} session_id={session_id}"
            ) from (exc if include_failure_details else None)
        except Exception as exc:
            logger.error(
                "sandbox response processing failed after receipt: entrypoint=%s session_id=%s",
                entrypoint,
                session_id,
                exc_info=exc if include_failure_details else None,
                extra={"entrypoint": entrypoint, "session_id": str(session_id)},
            )
            raise SandboxResponseProcessingError(
                f"sandbox response processing failed: entrypoint={entrypoint} session_id={session_id}"
            ) from (exc if include_failure_details else None)

    async def _post_entrypoint_with_connect_retry(
        self,
        *,
        entrypoint: str,
        payload: Mapping[str, JsonValue],
        context: Mapping[str, JsonValue],
        headers: Mapping[str, str],
        session_id: UUID,
        limit_seconds: float,
        admission: SandboxAdmission,
    ) -> httpx.Response:
        return await self._post_with_connect_retry(
            f"/entry/{entrypoint}",
            json={"payload": dict(payload), "context": dict(context), "admission": admission.model_dump(mode="json")},
            headers=headers,
            timeout=limit_seconds + _SANDBOX_RESPONSE_HEADROOM_SECONDS,
        )

    async def _post_with_connect_retry(
        self, path: str, *, json: Mapping[str, Any], headers: Mapping[str, str], timeout: float | None
    ) -> httpx.Response:
        for attempt_number in range(1, self._connect_attempts + 1):
            try:
                return await self._client.post(path, json=json, headers=headers, timeout=timeout)
            except _RETRYABLE_SANDBOX_ENTRYPOINT_CONNECTION_NOT_ESTABLISHED_ERRORS:
                if attempt_number == self._connect_attempts:
                    raise
                logger.warning(
                    "retrying sandbox connect failure",
                    extra={"path": path, "attempt": attempt_number, "max_attempts": self._connect_attempts},
                )
        raise RuntimeError("sandbox connect retry exhausted")

    def close(self) -> None:
        if self._close_observer is not None:
            self._close_observer()
            self._close_observer = None
        if not self._owns_client:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop: best-effort close; swallow loop/transport teardown errors.
            try:
                asyncio.run(self._client.aclose())
            except RuntimeError:
                pass
        else:
            loop.create_task(self._client.aclose())


def _summarize_response(response: httpx.Response) -> str:
    detail = _parse_sandbox_response_detail(_unwrap_response_detail(_response_json_or_text(response)))
    text = str(detail.raw)
    return text if len(text) <= 500 else text[:500] + "…"


@dataclass(frozen=True, slots=True)
class _SandboxResponseDetail:
    raw: object
    code: str | None
    exception: str | None
    error: str | None


def _parse_sandbox_invoke_result(value: object) -> JsonValue:
    body = _require_object_mapping(value, label="sandbox response must be a JSON object")
    result = body.get("result", body)
    return _to_json_value(result, label="sandbox response result")


def _parse_sandbox_response_detail(value: object) -> _SandboxResponseDetail:
    mapping = _object_mapping_or_none(value)
    if mapping is None:
        return _SandboxResponseDetail(raw=value, code=None, exception=None, error=None)
    return _SandboxResponseDetail(
        raw=value,
        code=_as_optional_str(mapping.get("code")),
        exception=_as_optional_str(mapping.get("exception")),
        error=_as_optional_str(mapping.get("error")),
    )


def _unwrap_response_detail(value: object) -> object:
    mapping = _object_mapping_or_none(value)
    if mapping is None:
        return value
    return mapping.get("detail", value)


def _response_json_or_text(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return response.text


def _object_mapping_or_none(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            return None
        result[key] = item
    return result


def _as_optional_str(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    return value


def _sandbox_invoke_error(
    *,
    status_code: int,
    detail: object,
    message: str,
    remote_state_uncertain: bool = False,
) -> SandboxInvokeError:
    parsed = _parse_sandbox_response_detail(detail)
    return SandboxInvokeError(
        message,
        status_code=status_code,
        detail_code=parsed.code,
        detail_exception=parsed.exception,
        detail_error=parsed.error,
        remote_state_uncertain=remote_state_uncertain,
    )


def _published_port_spec(bind_host: str | None, options: SandboxOptions) -> str:
    if options.host_port is None:
        raise ValueError("sandbox host_port must be configured to publish a port")
    if options.host_port == 0:
        if bind_host is None:
            return str(options.container_port)
        return f"{bind_host}::{options.container_port}"
    if bind_host is None:
        return f"{options.host_port}:{options.container_port}"
    return f"{bind_host}:{options.host_port}:{options.container_port}"


def _require_object_mapping(value: object, *, label: str) -> dict[str, object]:
    mapping = _object_mapping_or_none(value)
    if mapping is None:
        raise ValueError(label)
    return mapping


def _require_json_object(value: object, *, label: str) -> dict[str, JsonValue]:
    mapping = _require_object_mapping(value, label=label)
    result: dict[str, JsonValue] = {}
    for key, item in mapping.items():
        result[key] = _to_json_value(item, label=f"{label}.{key}")
    return result


def _to_json_value(value: object, *, label: str) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_to_json_value(item, label=f"{label}[]") for item in value]
    if isinstance(value, Mapping):
        return _require_json_object(value, label=label)
    raise TypeError(f"{label} must be JSON-compatible")


class _EngineContainerState(BaseModel):
    status: str = Field(alias="Status")


class _EngineNetworkSettings(BaseModel):
    networks: dict[str, dict[str, JsonValue]] = Field(alias="Networks")


class _EngineCreateTemplate(BaseModel):
    name: str = Field(alias="Name")
    image: str = Field(alias="Image")
    state: _EngineContainerState = Field(alias="State")
    config: dict[str, JsonValue] = Field(alias="Config")
    host_config: dict[str, JsonValue] = Field(alias="HostConfig")
    network_settings: _EngineNetworkSettings = Field(alias="NetworkSettings")


class _EngineCreateReply(BaseModel):
    identifier: str = Field(alias="Id", min_length=1)
    warnings: list[str] | None = Field(default=None, alias="Warnings")


class _DockerImageInspection(BaseModel):
    identifier: str = Field(alias="Id", min_length=1)
    repo_tags: list[str] | None = Field(default=None, alias="RepoTags")
    repo_digests: list[str] | None = Field(default=None, alias="RepoDigests")

    def repo_names(self) -> set[str]:
        if not self.repo_digests:
            return set()
        repos: set[str] = set()
        for entry in self.repo_digests:
            repo, sep, _ = entry.partition("@")
            if sep == "@" and repo.strip():
                repos.add(repo.strip())
        return repos

    def is_dangling(self) -> bool:
        if not self.repo_tags:
            return True
        return not any(tag and tag != "<none>:<none>" for tag in self.repo_tags)


def _parse_image_inspection(raw_json: str) -> _DockerImageInspection:
    parsed = json.loads(raw_json)
    if isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]
    return _DockerImageInspection.model_validate(parsed)


class DockerSandboxManager(SandboxManager):
    """Launches sandbox containers using the Docker CLI."""

    _popen: Callable[..., subprocess.Popen[str]]

    def __init__(
        self,
        *,
        docker_binary: str = "docker",
        host: str = "127.0.0.1",
        published_port_bind_host: str | None = None,
        command_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        client_factory: Callable[[str, str | None, str], SandboxClient] | None = None,
        log_consumer: Callable[[str], None] | None = None,
        log_runner: Callable[..., subprocess.Popen[str]] | None = None,
        command_timeout_seconds: float = 120.0,
    ) -> None:
        self._docker = docker_binary
        self._host = host
        self._published_port_bind_host = published_port_bind_host
        self._run = command_runner or self._default_run
        self._command_timeout_seconds = command_timeout_seconds
        self._client_factory = client_factory or (
            lambda base_url, host_container_url, control_token: HttpSandboxClient(
                base_url,
                host_container_url=host_container_url,
                control_token=control_token,
            )
        )
        self._log_consumer = log_consumer
        self._popen: Callable[..., subprocess.Popen[str]] | None = log_runner or self._default_popen
        self._log_streams: dict[str, tuple[subprocess.Popen[str], threading.Thread]] = {}

    def start(self, options: SandboxOptions) -> SandboxDeployment:
        if CONTROL_TOKEN_ENV in options.env:
            raise ValueError("sandbox control credential is manager-owned")
        options = replace(options, env={**options.env, CONTROL_TOKEN_ENV: secrets.token_urlsafe(32)})
        self._validate_options(options)

        evaluation_policy = options.env.get(EVALUATION_RESOURCE_POLICY_ENV) == "1"
        isolation_mode: str | None = None
        resolved_image_id: str | None = None
        gate_volume: str | None = None
        query_limits: tuple[int, ...] | None = None
        use_query_cgroup = False
        launch_options = options
        pulled_for_inspect = False

        if evaluation_policy and options.query_memory_limits_mib is not None:
            resolved_image_id, isolation_mode = self.inspect_image_query_cgroup_mode(
                options,
                pull_if_required=True,
            )
            pulled_for_inspect = True
            launch_options = replace(options, image=resolved_image_id)
            if isolation_mode == QUERY_CGROUP_ISOLATION_V1:
                use_query_cgroup = True
                query_limits = options.query_memory_limits_mib
                gate_volume = f"{options.container_name}-gate"
                try:
                    self._create_gate_volume(gate_volume, options.labels)
                except Exception as exc:
                    if not self._best_effort_remove_volume(gate_volume):
                        raise SandboxStartError(
                            f"gate volume creation failed and volume removal could not be confirmed: {exc}",
                            unremoved_deployment=SandboxDeployment(
                                client=_UnreadySandboxClient(),
                                identifier="",
                                gate_volume=gate_volume,
                            ),
                        ) from exc
                    raise CgroupIsolationSetupError("gate_volume_create", str(exc)) from exc
                launch_options = replace(
                    launch_options,
                    env={**launch_options.env, QUERY_CGROUP_ISOLATION_ENV: "1"},
                    extra_args=(
                        *launch_options.extra_args,
                        "--cgroupns",
                        "private",
                        "--mount",
                        f"type=volume,src={gate_volume},dst=/gate,volume-nocopy",
                    ),
                )

        try:
            container_id = self._launch_container(launch_options, skip_pull=pulled_for_inspect)
        except SandboxStartError as exc:
            if gate_volume is not None:
                raise SandboxStartError(
                    str(exc),
                    unremoved_deployment=replace(exc.unremoved_deployment, gate_volume=gate_volume),
                ) from exc.__cause__
            raise
        except Exception as exc:
            if gate_volume is not None and not self._best_effort_remove_volume(gate_volume):
                raise SandboxStartError(
                    f"sandbox launch failed and gate volume removal could not be confirmed: {exc}",
                    unremoved_deployment=SandboxDeployment(
                        client=_UnreadySandboxClient(),
                        identifier="",
                        gate_volume=gate_volume,
                    ),
                ) from exc
            if use_query_cgroup:
                raise CgroupIsolationSetupError("container_launch", str(exc)) from exc
            raise

        base_url: str | None = None
        client: SandboxClient | None = None
        observation: _DockerOOMObservation | None = None
        observer_owned = False
        try:
            if use_query_cgroup:
                assert resolved_image_id is not None
                assert gate_volume is not None
                assert query_limits is not None
                self._provision_query_cgroups(
                    container_id=container_id,
                    container_name=options.container_name,
                    image_id=resolved_image_id,
                    gate_volume=gate_volume,
                    labels=options.labels,
                    limits_mib=query_limits,
                )
            try:
                base_url, client = self._ready_client(options, container_id=container_id)
            except Exception as exc:
                if use_query_cgroup:
                    raise CgroupIsolationSetupError("healthz_connect", str(exc)) from exc
                raise
            if evaluation_policy:
                oom_stop_event = threading.Event()
                scope_event = (
                    _ScopedLeafOOMClassifier(
                        base_url=base_url,
                        control_token=options.env[CONTROL_TOKEN_ENV],
                        stop_event=oom_stop_event,
                    )
                    if use_query_cgroup
                    else None
                )
                observation = _DockerOOMObservation(
                    self._docker,
                    container_id,
                    self._run_command,
                    self._popen,
                    scope_event=scope_event,
                    stop_event=oom_stop_event,
                )
                client.configure_resources(observation.observe, observation.close, observation.refresh)
                observer_owned = True
                observation.check_ready()
                try:
                    response = httpx.get(
                        base_url + "/resources",
                        headers={CONTROL_TOKEN_HEADER: options.env[CONTROL_TOKEN_ENV]},
                        timeout=5.0,
                    )
                    response.raise_for_status()
                    status = SandboxResourceStatus.model_validate_json(response.content)
                    if status.counter_status != "ready" or status.draining:
                        raise RuntimeError("evaluation sandbox resource counters are not ready")
                except Exception as exc:
                    if use_query_cgroup:
                        raise CgroupIsolationSetupError("resources_check", str(exc)) from exc
                    raise
            self._post_launch_steps(options, base_url, container_id)
        except Exception as exc:
            self._write_failure_diagnostics(
                options=launch_options,
                container_id=container_id,
                error=exc,
            )
            cleanup_failed = False
            try:
                if client is not None:
                    client.close()
                if observation is not None and not observer_owned:
                    observation.close()
            except Exception:
                cleanup_failed = True
                logger.exception("sandbox startup client cleanup unconfirmed", extra={"container": container_id})
            finally:
                self._stop_log_stream(container_id)
                removed = self._best_effort_stop_and_remove(
                    container_id,
                    stop_timeout_seconds=options.stop_timeout_seconds,
                )
                if removed and gate_volume is not None:
                    removed = self._best_effort_remove_volume(gate_volume)
            if not removed or cleanup_failed:
                deployment = SandboxDeployment(
                    client=client or _UnreadySandboxClient(),
                    identifier=container_id,
                    base_url=base_url,
                    stop_timeout_seconds=options.stop_timeout_seconds,
                    gate_volume=gate_volume,
                )
                raise SandboxStartError(
                    f"sandbox startup failed and removal could not be confirmed: {exc}",
                    unremoved_deployment=deployment,
                ) from exc
            raise
        assert base_url is not None
        assert client is not None

        return SandboxDeployment(
            client=client,
            identifier=container_id,
            base_url=base_url,
            stop_timeout_seconds=options.stop_timeout_seconds,
            gate_volume=gate_volume,
        )

    @staticmethod
    def _validate_options(options: SandboxOptions) -> None:
        if options.host_port is None and not options.network:
            raise ValueError("sandbox network must be provided when host_port is not published")
        if not options.host_container_url:
            raise ValueError("sandbox host_container_url must be configured for tool routing")

    def _build_run_args(self, options: SandboxOptions) -> list[str]:
        args = self._base_args(options)
        self._add_ports_and_network(args, options)
        self._add_workdir(args, options)
        self._add_volumes(args, options)
        self._add_env(args, options)
        self._add_hosts(args, options)
        self._add_security(args, options)
        self._add_entrypoint_and_cmd(args, options)
        return args

    def _base_args(self, options: SandboxOptions) -> list[str]:
        args = [
            self._docker,
            "run",
            "--pull",
            self._docker_run_pull_policy(options),
            "-d",
            "--name",
            options.container_name,
        ]
        for key, value in sorted(options.labels.items()):
            args.extend(["--label", f"{key}={value}"])
        if options.user:
            args.extend(["--user", options.user])
        return args

    @staticmethod
    def _docker_run_pull_policy(options: SandboxOptions) -> str:
        if options.pull_policy == "always":
            return "never"
        return options.pull_policy

    def _add_ports_and_network(self, args: list[str], options: SandboxOptions) -> None:
        if options.host_port is not None:
            args.extend(["-p", _published_port_spec(self._published_port_bind_host, options)])
        if options.network:
            args.extend(["--network", options.network])

    def _add_workdir(self, args: list[str], options: SandboxOptions) -> None:
        if options.working_dir:
            args.extend(["-w", options.working_dir])

    def _add_volumes(self, args: list[str], options: SandboxOptions) -> None:
        for host_path, container_path, mode in options.volumes:
            mount = f"{host_path}:{container_path}"
            if mode:
                mount = f"{mount}:{mode}"
            args.extend(["-v", mount])
        for mount in options.volume_subpath_mounts:
            args.extend(
                [
                    "--mount",
                    (
                        f"type=volume,src={mount.source},dst={mount.target},"
                        f"volume-subpath={mount.subpath},readonly"
                    ),
                ]
            )

    def _add_env(self, args: list[str], options: SandboxOptions) -> None:
        for key, value in options.env.items():
            args.extend(["-e", f"{key}={value}"])

    def _add_hosts(self, args: list[str], options: SandboxOptions) -> None:
        for hostname, address in options.extra_hosts:
            args.extend(["--add-host", f"{hostname}:{address}"])

    def _add_security(self, args: list[str], options: SandboxOptions) -> None:
        if options.seccomp_profile:
            args.extend(["--security-opt", f"seccomp={options.seccomp_profile}"])
        for ulimit in options.ulimits:
            args.extend(["--ulimit", ulimit])

    def _add_entrypoint_and_cmd(self, args: list[str], options: SandboxOptions) -> None:
        if options.entrypoint:
            args.extend(["--entrypoint", options.entrypoint])
        if options.extra_args:
            args.extend(options.extra_args)
        args.append(options.image)
        if options.command:
            args.extend(options.command)

    def recreate_with_block_io(self, container_id: str, limits: BlockIOLimits) -> str:
        """Recreate an unstarted CLI container with limits in the create request.

        Docker APIs before 1.55 silently ignore device limits on update. The
        CLI still serializes all options; inspect preserves that configuration
        without maintaining a second CLI flag parser. Neither container runs
        until the caller explicitly starts the returned container.
        """
        endpoint = os.environ.get("DOCKER_HOST") if not os.environ.get("DOCKER_CONTEXT") else None
        if not endpoint:
            endpoint = self._run_command(
                [self._docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        if not endpoint.startswith("unix://"):
            raise RuntimeError("block I/O configuration requires a local Docker Unix socket")
        version = self._run_command(
            [self._docker, "version", "--format", "{{.Server.APIVersion}}"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        io_limits = {
            f"BlkioDevice{direction}{unit}": [{"Path": limits.device, "Rate": rate}]
            for direction in ("Read", "Write")
            for unit, rate in (("IOps", limits.iops), ("Bps", limits.bytes_per_second))
        }
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=endpoint.removeprefix("unix://")),
            base_url="http://docker", timeout=self._command_timeout_seconds, trust_env=False,
        ) as client:
            inspected = client.get(f"/v{version}/containers/{container_id}/json")
            inspected.raise_for_status()
            template = _EngineCreateTemplate.model_validate_json(inspected.content)
            if template.state.status != "created":
                raise RuntimeError("block I/O setup requires an unstarted container")
            payload = dict(template.config)
            payload["Image"] = template.image
            payload["HostConfig"] = {**template.host_config, **io_limits}
            # Runtime endpoint identifiers and allocated addresses belong to the
            # old container. Only caller-configured endpoint options survive.
            payload["NetworkingConfig"] = {"EndpointsConfig": {
                name: {key: value for key, value in endpoint.items() if key in (
                    "IPAMConfig", "Links", "Aliases", "DriverOpts", "MacAddress", "GwPriority",
                )}
                for name, endpoint in template.network_settings.networks.items()
            }}
            self._run_command(
                [self._docker, "rm", "-v", container_id], capture_output=True, text=True, check=True,
            )
            try:
                response = client.post(
                    f"/v{version}/containers/create", params={"name": template.name.removeprefix("/")},
                    json=payload,
                )
                response.raise_for_status()
                reply = _EngineCreateReply.model_validate_json(response.content)
                if reply.warnings:
                    raise RuntimeError(f"Docker could not guarantee block I/O limits: {reply.warnings}")
                return reply.identifier
            except Exception as exc:
                # A lost create response may still have created the replacement.
                # Retain its name for caller-owned cleanup/recovery. On conflict
                # do not delete a container created by another owner.
                conflict = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 409
                removed = False if conflict else self._best_effort_remove(template.name.removeprefix("/"))
                if not removed or isinstance(exc, httpx.TransportError):
                    raise SandboxStartError(
                        "limited container creation failed; cleanup requires confirmation",
                        unremoved_deployment=SandboxDeployment(
                            client=_UnreadySandboxClient(), identifier=template.name.removeprefix("/"),
                        ),
                    ) from exc
                raise

    def inspect_image_query_cgroup_mode(
        self,
        options: SandboxOptions,
        *,
        pull_if_required: bool = False,
    ) -> tuple[str, str | None]:
        """Inspect the resolved immutable image ID and declared query-cgroup mode."""
        if pull_if_required:
            self._pull_image_if_required(options)
        inspect_args = [self._docker, "image", "inspect", "--format", "{{json .}}", options.image]
        try:
            result = self._run_command(inspect_args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError:
            if options.pull_policy != "missing":
                raise
            self._pull_image(options)
            result = self._run_command(inspect_args, capture_output=True, text=True, check=True)
        raw = json.loads((result.stdout or "").strip())
        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if not isinstance(raw, dict):
            raise RuntimeError(f"docker image inspect returned invalid metadata for {options.image}")
        image_id = raw.get("Id")
        if not isinstance(image_id, str) or not image_id:
            raise RuntimeError(f"docker image inspect did not return an immutable image ID for {options.image}")
        config = raw.get("Config")
        labels = config.get("Labels") if isinstance(config, dict) else None
        raw_mode = labels.get(QUERY_CGROUP_ISOLATION_LABEL) if isinstance(labels, dict) else None
        if raw_mode is None or raw_mode == "":
            return image_id, None
        if raw_mode == QUERY_CGROUP_ISOLATION_V1:
            return image_id, QUERY_CGROUP_ISOLATION_V1
        raise RuntimeError(f"unsupported sandbox query cgroup isolation mode: {raw_mode!r}")

    def _create_gate_volume(self, volume_name: str, labels: Mapping[str, str]) -> None:
        args = [self._docker, "volume", "create", "--label", f"{_GATE_VOLUME_LABEL}=true"]
        for key, value in sorted(labels.items()):
            args.extend(["--label", f"{key}={value}"])
        args.append(volume_name)
        self._run_command(args, capture_output=True, text=True, check=True)

    def _best_effort_remove_volume(self, volume_name: str) -> bool:
        try:
            self._run_command(
                [self._docker, "volume", "rm", volume_name],
                capture_output=True,
                text=True,
                check=True,
            )
            return True
        except Exception as exc:
            logger.warning(
                "docker volume rm failed; checking absence",
                extra={"volume": volume_name, "error": str(exc)},
            )
        try:
            result = self._run_command(
                [self._docker, "volume", "ls", "--format", "{{.Name}}", "--filter", f"name=^{volume_name}$"],
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception:
            logger.warning(
                "could not confirm sandbox gate volume absence after failed removal",
                extra={"volume": volume_name},
                exc_info=True,
            )
            return False
        return volume_name not in (result.stdout or "").splitlines()

    def cleanup_stale_gate_volumes(self, *, labels: Mapping[str, str]) -> bool:
        """Remove orphaned sandbox cgroup rendezvous volumes matching owner labels."""
        try:
            volume_names = self._stale_gate_volume_names(labels=labels)
            if not volume_names:
                return True
            self._run_command(
                [self._docker, "volume", "rm", *volume_names],
                capture_output=True,
                text=True,
                check=True,
            )
            remaining = self._stale_gate_volume_names(labels=labels)
            if remaining:
                logger.warning(
                    "stale sandbox gate volumes remain after cleanup",
                    extra={"volume_count": len(remaining)},
                )
                return False
            return True
        except Exception as exc:
            logger.warning("failed to remove stale sandbox gate volumes", exc_info=exc)
            return False

    def prune_dangling_images(
        self,
        *,
        current_image: str,
        extra_candidate_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Remove unreferenced dangling images from the same repository as ``current_image``.

        Never removes ``current_image``, never removes tagged images, never removes images
        from unrelated repositories, and never passes ``-f`` so images still used by any
        running or stopped container are left intact.
        """
        try:
            current_result = self._run_command(
                [self._docker, "image", "inspect", "--format", "{{json .}}", current_image],
                capture_output=True,
                text=True,
                check=True,
            )
            current = _parse_image_inspection((current_result.stdout or "").strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            logger.debug(
                "skipping dangling image prune; current image inspect unavailable",
                extra={"image": current_image},
            )
            return ()
        current_image_id = current.identifier
        target_repos = current.repo_names()
        extra_id_set = {image_id for image_id in extra_candidate_ids if image_id and image_id != current_image_id}
        if not target_repos and not extra_id_set:
            return ()

        try:
            dangling_result = self._run_command(
                [self._docker, "images", "--filter", "dangling=true", "--no-trunc", "-q"],
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("failed to list dangling docker images for pruning", exc_info=exc)
            return ()

        candidate_ids: list[str] = []
        seen_ids: set[str] = set()
        for raw_id in (*(dangling_result.stdout or "").splitlines(), *extra_candidate_ids):
            image_id = raw_id.strip()
            if not image_id or image_id == current_image_id or image_id in seen_ids:
                continue
            seen_ids.add(image_id)
            candidate_ids.append(image_id)
        if not candidate_ids:
            return ()

        try:
            inspect_result = self._run_command(
                [self._docker, "image", "inspect", "--format", "{{json .}}", *candidate_ids],
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("failed to inspect candidate dangling docker images", exc_info=exc)
            return ()

        removed: list[str] = []
        for line in (inspect_result.stdout or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                candidate = _parse_image_inspection(stripped)
            except ValueError:
                logger.warning("skipping candidate docker image with invalid inspect metadata")
                continue
            image_id = candidate.identifier
            if image_id == current_image_id or not candidate.is_dangling():
                continue
            if not ((candidate.repo_names() & target_repos) or image_id in extra_id_set):
                continue
            try:
                self._run_command(
                    [self._docker, "image", "rm", image_id],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError):
                logger.debug(
                    "skipped pruning dangling docker image in use or unavailable",
                    extra={"image_id": image_id},
                )
                continue
            removed.append(image_id)

        if removed:
            logger.info(
                "pruned superseded dangling docker images",
                extra={
                    "current_image": current_image,
                    "removed_count": len(removed),
                    "removed_image_ids": removed,
                },
            )
        return tuple(removed)

    def _stale_gate_volume_names(self, *, labels: Mapping[str, str]) -> list[str]:
        filters = [(_GATE_VOLUME_LABEL, "true"), *sorted(labels.items())]
        matched: set[str] | None = None
        for key, value in filters:
            result = self._run_command(
                [self._docker, "volume", "ls", "-q", "--filter", f"label={key}={value}"],
                capture_output=True,
                text=True,
                check=True,
            )
            names = {line.strip() for line in (result.stdout or "").splitlines() if line.strip()}
            matched = names if matched is None else matched & names
        return sorted(matched or set())

    def _wait_for_running_container_id(self, container_id: str) -> str:
        for _ in range(_CGROUP_START_POLL_ATTEMPTS):
            try:
                result = self._run_command(
                    [self._docker, "inspect", "--format", "{{json .}}", container_id],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5.0,
                )
                info = json.loads((result.stdout or "").strip())
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
                time.sleep(_CGROUP_START_POLL_SLEEP_SECONDS)
                continue
            if not isinstance(info, dict):
                raise RuntimeError("docker inspect did not return container metadata object")
            state = info.get("State")
            if isinstance(state, dict):
                status = state.get("Status")
                if status in {"dead", "exited", "removing"}:
                    raise RuntimeError(
                        "sandbox container exited before cgroup provisioning: "
                        f"container={container_id} status={status} exit_code={state.get('ExitCode')}"
                    )
                if state.get("Running") is True:
                    full_id = info.get("Id")
                    if not isinstance(full_id, str) or not _HEX_CONTAINER_ID_PATTERN.fullmatch(full_id):
                        raise RuntimeError(f"invalid full Docker container ID: {full_id!r}")
                    return full_id
            time.sleep(_CGROUP_START_POLL_SLEEP_SECONDS)
        raise TimeoutError(f"sandbox container never entered running state: {container_id}")

    def _run_helper_container(self, args: list[str], *, helper_name: str, timeout: float) -> str:
        try:
            result = self._run_command(args, capture_output=True, text=True, check=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            self._best_effort_remove(helper_name)
            raise
        except subprocess.CalledProcessError as exc:
            self._best_effort_remove(helper_name)
            stderr = (exc.stderr or "").strip()
            raise RuntimeError(f"cgroup helper {helper_name} failed (exit {exc.returncode}): {stderr}") from exc
        return result.stdout or ""

    def _provision_query_cgroups(
        self,
        *,
        container_id: str,
        container_name: str,
        image_id: str,
        gate_volume: str,
        labels: Mapping[str, str],
        limits_mib: tuple[int, ...],
    ) -> None:
        try:
            full_id = self._wait_for_running_container_id(container_id)
            label_args = [arg for key, value in sorted(labels.items()) for arg in ("--label", f"{key}={value}")]
            lookup_name = f"{container_name}-cgroup-lookup"
            lookup_args = [
                self._docker,
                "run",
                "--rm",
                "--name",
                lookup_name,
                *label_args,
                "--network",
                "none",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--user",
                "0",
                "--pid",
                f"container:{full_id}",
                "--cgroupns",
                "host",
                "--memory",
                "64m",
                "--pids-limit",
                "8",
                "--entrypoint",
                "cat",
                image_id,
                "/proc/1/cgroup",
            ]
            lookup_output = self._run_helper_container(lookup_args, helper_name=lookup_name, timeout=30.0)
            groups = [line[3:] for line in lookup_output.splitlines() if line.startswith("0::/")]
            if len(groups) != 1:
                raise RuntimeError("unified Docker cgroup v2 path missing for sandbox container")
            cgroup_rel = PurePosixPath(groups[0])
            if ".." in cgroup_rel.parts or cgroup_rel.name not in {full_id, f"docker-{full_id}.scope"}:
                raise RuntimeError(f"resolved cgroup path does not identify live container {full_id}: {cgroup_rel}")
            host_cgroup_dir = str(PurePosixPath("/sys/fs/cgroup") / cgroup_rel.relative_to("/"))
        except Exception as exc:
            raise CgroupIsolationSetupError("cgroup_lookup", str(exc)) from exc

        init_name = f"{container_name}-cgroup-init"
        init_args = [
            self._docker,
            "run",
            "--rm",
            "--name",
            init_name,
            *label_args,
            "--network",
            "none",
            "--cgroupns",
            "host",
            "--pid",
            f"container:{full_id}",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "0",
            "--cpus",
            "0.5",
            "--pids-limit",
            "16",
            "--memory",
            "96m",
            "--memory-swap",
            "96m",
            "--mount",
            f"type=bind,src={host_cgroup_dir},dst=/target",
            "--mount",
            f"type=volume,src={gate_volume},dst=/gate,volume-nocopy",
            "--entrypoint",
            "python",
            image_id,
            "-m",
            _CGROUP_PROVISION_MODULE,
            *(str(limit) for limit in limits_mib),
        ]
        try:
            self._run_helper_container(init_args, helper_name=init_name, timeout=60.0)
        except Exception as exc:
            raise CgroupIsolationSetupError("cgroup_init", str(exc)) from exc

    def _launch_container(self, options: SandboxOptions, *, skip_pull: bool = False) -> str:
        args = self._build_run_args(options)
        return self._run_container(args, options, skip_pull=skip_pull)

    def _ready_client(self, options: SandboxOptions, *, container_id: str) -> tuple[str, SandboxClient]:
        base_url, client = self._build_client(options, container_id=container_id)
        try:
            self._maybe_wait_for_health(base_url, options)
        except Exception:
            client.close()
            raise
        return base_url, client

    def _post_launch_steps(self, options: SandboxOptions, base_url: str, container_id: str) -> None:
        if options.include_container_logs:
            self._maybe_start_logs(container_id)
        if options.startup_delay_seconds > 0:
            time.sleep(options.startup_delay_seconds)

    def _run_container(self, args: list[str], options: SandboxOptions, *, skip_pull: bool = False) -> str:
        if not skip_pull:
            self._pull_image_if_required(options)
        logger.info(
            "launching sandbox container",
            extra={
                "image": options.image,
                "container_name": options.container_name,
                "pull_policy": options.pull_policy,
                "host_port": options.host_port,
                "container_port": options.container_port,
                "network": options.network,
            },
        )
        try:
            if options.block_io_limits is not None:
                # CLI retains ownership of all existing option serialization. The
                # consumer cannot execute until API creation includes its limits.
                create_args = [args[0], "create", *args[2:]]
                create_args.remove("-d")
                container_id = None
                try:
                    result = self._run_command(create_args, capture_output=True, text=True, check=True)
                    container_id = result.stdout.strip()
                    if not container_id:
                        raise RuntimeError("docker create did not return a container identifier")
                    container_id = self.recreate_with_block_io(container_id, options.block_io_limits)
                    self._run_command([self._docker, "start", container_id], capture_output=True, text=True, check=True)
                    return container_id
                except SandboxStartError:
                    raise
                except Exception as exc:
                    if not isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
                        self._write_failure_diagnostics(
                            options=options, container_id=options.container_name, error=exc, docker_run_args=args,
                        )
                    if container_id is None and not isinstance(exc, subprocess.TimeoutExpired):
                        raise
                    removed = self._best_effort_remove(container_id or options.container_name)
                    if not removed or isinstance(exc, subprocess.TimeoutExpired):
                        if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
                            exc.cmd = [_redact_sensitive_text(arg, options) for arg in exc.cmd]
                            exc.output = _redact_sensitive_text(str(exc.output or ""), options)
                            redacted_stderr = _redact_sensitive_text(str(exc.stderr or ""), options)
                            if isinstance(exc, subprocess.TimeoutExpired):
                                exc.stderr = redacted_stderr.encode()
                            else:
                                exc.stderr = redacted_stderr
                        raise SandboxStartError(
                            "sandbox creation or I/O configuration failed; cleanup requires confirmation",
                            unremoved_deployment=SandboxDeployment(
                                client=_UnreadySandboxClient(), identifier=options.container_name,
                                stop_timeout_seconds=options.stop_timeout_seconds,
                            ),
                        ) from exc
                    raise
            result = self._run_command(args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:  # pragma: no cover - exercised in integration
            exc.cmd = [_redact_sensitive_text(arg, options) for arg in args]
            exc.output = _redact_sensitive_text(str(exc.output or ""), options)
            exc.stderr = _redact_sensitive_text(str(exc.stderr or ""), options)
            self._write_failure_diagnostics(
                options=options,
                container_id=None,
                error=exc,
                docker_run_args=args,
                docker_run_result=exc,
            )
            self._raise_run_error(exc, args, options)
        except subprocess.TimeoutExpired as exc:  # pragma: no cover - integration only
            exc.cmd = [_redact_sensitive_text(arg, options) for arg in args]
            exc.output = _redact_sensitive_text(str(exc.output or ""), options)
            exc.stderr = _redact_sensitive_text(str(exc.stderr or ""), options).encode()
            self._write_failure_diagnostics(
                options=options,
                container_id=None,
                error=exc,
                docker_run_args=args,
                docker_run_result=None,
            )
            redacted_command = _shell_join(_redact_docker_run_args(args))
            self._best_effort_remove(options.container_name)
            deployment = SandboxDeployment(
                client=_UnreadySandboxClient(),
                identifier=options.container_name,
                stop_timeout_seconds=options.stop_timeout_seconds,
            )
            raise SandboxStartError(
                f"docker run timed out and remote creation remains uncertain: {redacted_command}",
                unremoved_deployment=deployment,
            ) from exc
        container_id = result.stdout.strip()
        if not container_id:
            raise RuntimeError("docker run did not return a container identifier")
        return container_id

    def _pull_image_if_required(self, options: SandboxOptions) -> None:
        if options.pull_policy != "always":
            return
        self._pull_image(options)

    def _pull_image(self, options: SandboxOptions) -> None:
        args = [self._docker, "pull", options.image]
        last_error: subprocess.CalledProcessError | subprocess.TimeoutExpired | None = None
        for attempt_number in range(1, _IMAGE_PULL_ATTEMPTS + 1):
            try:
                self._run_command(args, capture_output=True, text=True, check=True)
                return
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                last_error = exc
                if attempt_number == _IMAGE_PULL_ATTEMPTS:
                    break
                logger.warning(
                    "retrying sandbox image pull failure",
                    extra={
                        "image": options.image,
                        "attempt": attempt_number,
                        "max_attempts": _IMAGE_PULL_ATTEMPTS,
                        "error_type": exc.__class__.__name__,
                    },
                )
                time.sleep(_IMAGE_PULL_INITIAL_BACKOFF_SECONDS * (2 ** (attempt_number - 1)))

        assert last_error is not None
        error = RuntimeError(f"docker pull failed after {_IMAGE_PULL_ATTEMPTS} attempts: image={options.image}")
        self._write_pull_failure_diagnostics(
            options=options,
            error=error,
            docker_pull_args=args,
            docker_pull_result=last_error if isinstance(last_error, subprocess.CalledProcessError) else None,
        )
        raise error from last_error

    def _raise_run_error(
        self,
        exc: subprocess.CalledProcessError,
        args: list[str],
        options: SandboxOptions,
    ) -> None:
        cmd_str = _shell_join(_redact_docker_run_args(args))
        stdout = _redact_sensitive_text((exc.stdout or "").strip(), options)
        stderr = _redact_sensitive_text((exc.stderr or "").strip(), options)
        context_bits = []
        if stdout:
            context_bits.append(f"stdout={stdout}")
        if stderr:
            context_bits.append(f"stderr={stderr}")
        details = f" {' | '.join(context_bits)}" if context_bits else ""
        logger.exception(
            "docker run failed (returncode=%s)%s",
            exc.returncode,
            details,
            extra={
                "container": options.container_name,
                "image": options.image,
                "docker_cmd": cmd_str,
            },
        )
        raise RuntimeError(f"docker run failed (returncode={exc.returncode}) cmd={cmd_str} stderr={stderr}") from exc

    def _write_failure_diagnostics(
        self,
        *,
        options: SandboxOptions,
        container_id: str | None,
        error: BaseException,
        docker_run_args: list[str] | None = None,
        docker_run_result: subprocess.CalledProcessError | None = None,
    ) -> None:
        if options.failure_diagnostics_dir is None:
            return
        diagnostics_dir = Path(options.failure_diagnostics_dir)
        try:
            ensure_private_diagnostic_dir(diagnostics_dir)
            run_args = docker_run_args or self._build_run_args(options)
            write_private_json(
                diagnostics_dir / "sandbox-options.json",
                _diagnostic_options_snapshot(options),
            )
            write_private_text(
                diagnostics_dir / "docker-run.txt",
                _shell_join(_redact_docker_run_args(run_args)),
            )
            write_private_text(diagnostics_dir / "error.txt", _diagnostic_error_text(error, options))
            if docker_run_result is not None:
                write_private_json(
                    diagnostics_dir / "docker-run-result.json",
                    {
                        "returncode": docker_run_result.returncode,
                        "stdout": _redact_sensitive_text(docker_run_result.stdout or "", options),
                        "stderr": _redact_sensitive_text(docker_run_result.stderr or "", options),
                    },
                )
            if container_id is not None:
                self._write_docker_command_output(
                    diagnostics_dir / "docker-inspect.json",
                    [self._docker, "inspect", container_id],
                    options=options,
                )
                self._write_docker_command_output(
                    diagnostics_dir / "docker-logs.txt",
                    [self._docker, "logs", container_id],
                    options=options,
                    merge_stderr=True,
                )
        except Exception as exc:  # pragma: no cover - diagnostic path must not mask failures
            logger.warning(
                "sandbox failure diagnostics could not be written: diagnostics_dir=%s error=%s",
                diagnostics_dir,
                exc,
                exc_info=exc,
            )

    def _write_pull_failure_diagnostics(
        self,
        *,
        options: SandboxOptions,
        error: BaseException,
        docker_pull_args: list[str],
        docker_pull_result: subprocess.CalledProcessError | None,
    ) -> None:
        if options.failure_diagnostics_dir is None:
            return
        diagnostics_dir = Path(options.failure_diagnostics_dir)
        try:
            ensure_private_diagnostic_dir(diagnostics_dir)
            write_private_json(
                diagnostics_dir / "sandbox-options.json",
                _diagnostic_options_snapshot(options),
            )
            write_private_text(diagnostics_dir / "docker-pull.txt", _shell_join(docker_pull_args))
            write_private_text(diagnostics_dir / "error.txt", _diagnostic_error_text(error, options))
            if docker_pull_result is not None:
                write_private_json(
                    diagnostics_dir / "docker-pull-result.json",
                    {
                        "returncode": docker_pull_result.returncode,
                        "stdout": _redact_sensitive_text(docker_pull_result.stdout or "", options),
                        "stderr": _redact_sensitive_text(docker_pull_result.stderr or "", options),
                    },
                )
        except Exception as exc:  # pragma: no cover - diagnostic path must not mask failures
            logger.warning(
                "sandbox pull failure diagnostics could not be written: diagnostics_dir=%s error=%s",
                diagnostics_dir,
                exc,
                exc_info=exc,
            )

    def _write_docker_command_output(
        self,
        path: Path,
        args: list[str],
        *,
        options: SandboxOptions,
        merge_stderr: bool = False,
    ) -> None:
        try:
            if merge_stderr:
                result = self._run_command(
                    args,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=True,
                )
            else:
                result = self._run_command(args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            write_private_text(
                path.with_suffix(f"{path.suffix}.error.txt"),
                (
                    f"command={_shell_join(args)}\n"
                    f"returncode={exc.returncode}\n"
                    f"stdout={_redact_sensitive_text(exc.stdout or '', options)}\n"
                    f"stderr={_redact_sensitive_text(exc.stderr or '', options)}\n"
                ),
            )
            return
        except subprocess.TimeoutExpired as exc:
            write_private_text(
                path.with_suffix(f"{path.suffix}.error.txt"),
                (
                    f"command={_shell_join(args)}\n"
                    f"timeout={exc.timeout}\n"
                    f"stdout={_redact_sensitive_text(str(exc.stdout or ''), options)}\n"
                    f"stderr={_redact_sensitive_text(str(exc.stderr or ''), options)}\n"
                ),
            )
            return
        write_private_text(path, _redact_sensitive_text(result.stdout or "", options))

    def _build_client(self, options: SandboxOptions, *, container_id: str) -> tuple[str, SandboxClient]:
        if options.host_port is not None:
            base_host = self._host
            if options.host_port == 0:
                published_port = self._resolve_published_port(options, container_id=container_id)
            else:
                published_port = options.host_port
        else:
            base_host = self._resolve_container_ip(options, container_id=container_id)
            published_port = options.container_port

        base_url = f"http://{base_host}:{published_port}"
        client = self._client_factory(base_url, options.host_container_url, options.env[CONTROL_TOKEN_ENV])
        return base_url, client

    def _resolve_published_port(self, options: SandboxOptions, *, container_id: str) -> int:
        args = [
            self._docker,
            "port",
            container_id,
            str(options.container_port),
        ]
        try:
            result = self._run_command(args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:  # pragma: no cover - integration only
            stderr = (exc.stderr or "").strip()
            raise RuntimeError(f"docker port failed: stderr={stderr}") from exc
        except subprocess.TimeoutExpired as exc:  # pragma: no cover - integration only
            raise RuntimeError(f"docker port timed out after {self._command_timeout_seconds:g}s") from exc

        output = (result.stdout or "").strip()
        if not output:
            raise RuntimeError("docker port returned an empty mapping")

        for line in output.splitlines():
            mapping = line
            if "->" in line:
                _, _, mapping = line.partition("->")
                mapping = mapping.strip()

            port_bits = mapping.rsplit(":", 1)
            if len(port_bits) != 2:
                continue
            published_port = port_bits[1].strip()
            if published_port.isdigit():
                return int(published_port)

        raise RuntimeError(f"docker port returned an unexpected mapping: {output}")

    def _resolve_container_ip(self, options: SandboxOptions, *, container_id: str) -> str:
        network = options.network
        if not network:
            raise ValueError("sandbox network must be provided when host_port is not published")

        deadline = time.monotonic() + self._container_ip_ready_timeout(options)
        last_error: _ContainerIpNotReadyError | None = None
        while True:
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                if last_error is None:
                    raise RuntimeError(f"docker inspect returned invalid IP address for network: {network}")
                raise RuntimeError(str(last_error)) from last_error
            try:
                return self._resolve_container_ip_once(
                    options,
                    container_id=container_id,
                    network=network,
                    command_timeout_seconds=min(remaining_seconds, self._command_timeout_seconds),
                )
            except _ContainerIpNotReadyError as exc:
                last_error = exc
                sleep_seconds = min(
                    _CONTAINER_IP_READY_POLL_INTERVAL_SECONDS,
                    max(deadline - time.monotonic(), 0.0),
                )
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

    def _resolve_container_ip_once(
        self,
        options: SandboxOptions,
        *,
        container_id: str,
        network: str,
        command_timeout_seconds: float,
    ) -> str:
        args = [
            self._docker,
            "inspect",
            "--format",
            "{{json .}}",
            container_id,
        ]
        try:
            result = self._run_command(
                args,
                capture_output=True,
                text=True,
                check=True,
                timeout=command_timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise _ContainerIpNotReadyError(f"docker inspect timed out while waiting for network: {network}") from exc
        except subprocess.CalledProcessError as exc:
            stdout = _redact_sensitive_text((exc.stdout or "").strip(), options)
            stderr = _redact_sensitive_text((exc.stderr or "").strip(), options)
            details = f"stdout={stdout} stderr={stderr}".strip()
            raise RuntimeError(
                f"docker inspect failed while resolving sandbox network: container={container_id} {details}"
            ) from exc
        output = (result.stdout or "").strip()
        if not output:
            raise _ContainerIpNotReadyError("docker inspect returned empty container details")

        container = json.loads(output)
        if not isinstance(container, dict):
            raise RuntimeError("docker inspect container details must be a JSON object")

        state = container.get("State")
        if not isinstance(state, dict):
            raise RuntimeError("docker inspect did not include container state")
        status = state.get("Status")
        if status in {"dead", "exited", "removing"}:
            exit_code = state.get("ExitCode")
            error = state.get("Error")
            raise RuntimeError(
                "sandbox container exited before readiness: "
                f"container={container_id} status={status} exit_code={exit_code} error={error}"
            )

        network_settings = container.get("NetworkSettings")
        if not isinstance(network_settings, dict):
            raise _ContainerIpNotReadyError("docker inspect did not include network settings")
        networks = network_settings.get("Networks")
        if not isinstance(networks, dict):
            raise _ContainerIpNotReadyError("docker inspect network settings must be a JSON object")

        network_details = networks.get(network)
        if not isinstance(network_details, dict):
            raise _ContainerIpNotReadyError(f"docker inspect did not include network: {network}")

        ip_address = network_details.get("IPAddress")
        if not isinstance(ip_address, str) or not ip_address:
            raise _ContainerIpNotReadyError(f"docker inspect returned invalid IP address for network: {network}")

        return ip_address

    @staticmethod
    def _container_ip_ready_timeout(options: SandboxOptions) -> float:
        if options.wait_for_healthz:
            return max(_CONTAINER_IP_READY_TIMEOUT_SECONDS, options.healthz_timeout)
        return _CONTAINER_IP_READY_TIMEOUT_SECONDS

    def _maybe_wait_for_health(self, base_url: str, options: SandboxOptions) -> None:
        if not options.wait_for_healthz:
            return
        self._wait_for_healthz(
            base_url,
            path=options.healthz_path,
            timeout_seconds=options.healthz_timeout,
        )

    def _maybe_start_logs(self, container_id: str) -> None:
        if self._log_consumer:
            self._start_log_stream(container_id)

    def stop(self, deployment: SandboxDeployment) -> bool:
        identifier = deployment.identifier
        if not identifier:
            if deployment.gate_volume is not None:
                return self._best_effort_remove_volume(deployment.gate_volume)
            return True
        args = [self._docker, "stop"]
        if deployment.stop_timeout_seconds is not None:
            args.extend(["-t", str(deployment.stop_timeout_seconds)])
        args.append(identifier)
        logger.info("stopping sandbox container", extra={"container": identifier})
        try:
            try:
                self._run_command(args, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as exc:  # pragma: no cover - exercised in integration
                logger.warning(
                    "docker stop failed; forcing removal: returncode=%s stderr=%s",
                    exc.returncode,
                    exc.stderr,
                    extra={"container": identifier, "stderr": exc.stderr},
                )
            except subprocess.TimeoutExpired as exc:  # pragma: no cover - integration only
                logger.warning(
                    "docker stop timed out; forcing removal: timeout=%s",
                    exc.timeout,
                    extra={"container": identifier, "timeout": exc.timeout},
                )
            removed = self._best_effort_remove(identifier)
            if removed and deployment.gate_volume is not None:
                removed = self._best_effort_remove_volume(deployment.gate_volume)
            return removed
        finally:
            deployment.client.close()
            self._stop_log_stream(identifier)

    def cleanup_stale_sandbox_containers(
        self,
        *,
        labels: Mapping[str, str],
        name_prefix: str,
    ) -> bool:
        """Best-effort remove stale sandboxes and report whether none remain."""
        if not name_prefix:
            logger.warning("skipping stale sandbox cleanup because name_prefix is empty")
            return False
        try:
            container_ids = self._stale_sandbox_container_ids(labels=labels, name_prefix=name_prefix)
            if not container_ids:
                return True
            self._run_command(
                [self._docker, "rm", "-f", "-v", *container_ids],
                capture_output=True,
                text=True,
                check=True,
            )
            remaining_ids = self._stale_sandbox_container_ids(labels=labels, name_prefix=name_prefix)
            if remaining_ids:
                logger.warning(
                    "stale sandbox containers remain after cleanup",
                    extra={"container_count": len(remaining_ids), "name_prefix": name_prefix},
                )
                return False
            logger.info(
                "removed stale sandbox containers",
                extra={"container_count": len(container_ids), "name_prefix": name_prefix},
            )
            return True
        except subprocess.CalledProcessError as exc:
            logger.warning(
                "failed to remove stale sandbox containers",
                extra={"returncode": exc.returncode, "stderr": exc.stderr, "name_prefix": name_prefix},
                exc_info=exc,
            )
        except subprocess.TimeoutExpired as exc:
            logger.warning(
                "failed to remove stale sandbox containers",
                extra={"timeout": exc.timeout, "name_prefix": name_prefix},
                exc_info=exc,
            )
        except Exception as exc:  # pragma: no cover - defensive best-effort cleanup
            logger.warning(
                "failed to remove stale sandbox containers",
                extra={"name_prefix": name_prefix},
                exc_info=exc,
            )
        return False

    def _stale_sandbox_container_ids(
        self,
        *,
        labels: Mapping[str, str],
        name_prefix: str,
    ) -> list[str]:
        labeled_ids: set[str] | None = None
        # Docker combines repeated label filters as alternatives, so require ownership by intersecting lookups.
        for key, value in sorted(labels.items()):
            matching_ids = set(self._list_container_ids_all_states((("label", f"{key}={value}"),)))
            labeled_ids = matching_ids if labeled_ids is None else labeled_ids & matching_ids
        prefixed_ids = self._list_container_ids_all_states((("name", f"^/{name_prefix}"),))
        return sorted((labeled_ids or set()) | set(prefixed_ids))

    def _list_container_ids_all_states(
        self,
        filters: Sequence[tuple[str, str]],
    ) -> tuple[str, ...]:
        args = [self._docker, "ps", "-aq"]
        for filter_name, filter_value in filters:
            args.extend(["--filter", f"{filter_name}={filter_value}"])
        result = self._run_command(args, capture_output=True, text=True, check=True)
        return tuple(line.strip() for line in (result.stdout or "").splitlines() if line.strip())

    def _best_effort_stop_and_remove(self, container_id: str, *, stop_timeout_seconds: int | None) -> bool:
        args = [self._docker, "stop"]
        if stop_timeout_seconds is not None:
            args.extend(["-t", str(stop_timeout_seconds)])
        args.append(container_id)
        try:
            self._run_command(args, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:  # pragma: no cover - integration only
            logger.warning(
                "docker stop failed (ignored): returncode=%s stderr=%s",
                exc.returncode,
                exc.stderr,
                extra={"container": container_id, "stderr": exc.stderr},
            )
        except subprocess.TimeoutExpired as exc:  # pragma: no cover - integration only
            logger.warning(
                "docker stop timed out (ignored): timeout=%s",
                exc.timeout,
                extra={"container": container_id, "timeout": exc.timeout},
            )
        return self._best_effort_remove(container_id)

    def _best_effort_remove(self, container_id: str) -> bool:
        args = [self._docker, "rm", "-f", "-v", container_id]
        try:
            self._run_command(args, capture_output=True, text=True, check=True)
            return True
        except subprocess.CalledProcessError as exc:  # pragma: no cover - integration only
            logger.warning(
                "docker rm failed (ignored): returncode=%s stderr=%s",
                exc.returncode,
                exc.stderr,
                extra={"container": container_id, "stderr": exc.stderr},
            )
        except subprocess.TimeoutExpired as exc:  # pragma: no cover - integration only
            logger.warning(
                "docker rm timed out (ignored): timeout=%s",
                exc.timeout,
                extra={"container": container_id, "timeout": exc.timeout},
            )
        try:
            matching_ids = self._list_container_ids_all_states((("id", container_id),))
            if matching_ids:
                return False
            matching_names = self._list_container_ids_all_states((("name", f"^/{container_id}$"),))
        except Exception:
            logger.warning(
                "could not confirm sandbox container absence after failed removal",
                extra={"container": container_id},
                exc_info=True,
            )
            return False
        if matching_names:
            return False
        logger.info(
            "sandbox container already absent after failed removal",
            extra={"container": container_id},
        )
        return True

    def _wait_for_healthz(self, base_url: str, *, path: str, timeout_seconds: float) -> None:
        deadline = time.monotonic() + timeout_seconds
        url = f"{base_url}{path}"
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                response = httpx.get(url, timeout=2.0)
                if response.status_code == 200:
                    return
            except Exception as exc:  # pragma: no cover - integration only
                last_error = exc
                time.sleep(0.5)
        raise RuntimeError(f"sandbox healthz did not succeed: last_error={last_error}")

    def _start_log_stream(self, container_id: str) -> None:
        if not self._log_consumer:
            return
        args = [self._docker, "logs", "-f", container_id]
        if self._popen is None:
            raise RuntimeError("log runner is not configured")
        process = self._popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.stdout is None:
            return

        def _consume() -> None:
            assert process.stdout is not None
            assert self._log_consumer is not None
            for line in process.stdout:
                self._log_consumer(line.rstrip())

        thread = threading.Thread(target=_consume, daemon=True)
        thread.start()
        self._log_streams[container_id] = (process, thread)

    def _stop_log_stream(self, container_id: str) -> None:
        stream = self._log_streams.pop(container_id, None)
        if not stream:
            return
        process, thread = stream
        process.terminate()
        thread.join(timeout=5)

    @staticmethod
    def _default_run(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:  # pragma: no cover - thin wrapper
        return subprocess.run(*args, **kwargs)  # noqa: S603

    def _run_command(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        if "timeout" not in kwargs:
            kwargs["timeout"] = self._command_timeout_seconds
        return self._run(*args, **kwargs)

    @staticmethod
    def _default_popen(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.Popen[str]:  # pragma: no cover - thin wrapper
        return subprocess.Popen(*args, **kwargs)  # noqa: S603


def _shell_join(args: Sequence[str]) -> str:
    return shlex.join(list(args))


def _redact_docker_run_args(args: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for arg in args:
        if redact_next:
            key, separator, _ = arg.partition("=")
            redacted.append(f"{key}{separator}<redacted>" if separator else "<redacted>")
            redact_next = False
            continue
        if arg in {"-e", "--env"}:
            redacted.append(arg)
            redact_next = True
            continue
        if arg.startswith("--env="):
            prefix, _, env_value = arg.partition("=")
            key, separator, _ = env_value.partition("=")
            redacted.append(f"{prefix}={key}{separator}<redacted>" if separator else f"{prefix}=<redacted>")
            continue
        redacted.append(arg)
    return redacted


def _diagnostic_error_text(error: BaseException, options: SandboxOptions) -> str:
    return f"{error.__class__.__name__}: {_redact_sensitive_text(str(error), options)}\n"


def _redact_sensitive_text(text: str, options: SandboxOptions) -> str:
    redacted = text
    for value in _sensitive_env_values(options):
        if value:
            redacted = redacted.replace(value, "<redacted>")
    return redacted


def _sensitive_env_values(options: SandboxOptions) -> tuple[str, ...]:
    return tuple(value for key, value in options.env.items() if key not in _NON_SENSITIVE_DIAGNOSTIC_ENV_KEYS)


def _diagnostic_env_snapshot(options: SandboxOptions) -> dict[str, str]:
    return {
        key: value if key in _NON_SENSITIVE_DIAGNOSTIC_ENV_KEYS else "<redacted>"
        for key, value in sorted(options.env.items())
    }


def _diagnostic_options_snapshot(options: SandboxOptions) -> dict[str, object]:
    return {
        "image": options.image,
        "container_name": options.container_name,
        "pull_policy": options.pull_policy,
        "host_port": options.host_port,
        "container_port": options.container_port,
        "env": _diagnostic_env_snapshot(options),
        "entrypoint": options.entrypoint,
        "command": list(options.command) if options.command is not None else None,
        "network": options.network,
        "host_container_url": options.host_container_url,
        "volumes": [list(volume) for volume in options.volumes],
        "volume_subpath_mounts": [
            {"source": mount.source, "subpath": mount.subpath, "target": mount.target}
            for mount in options.volume_subpath_mounts
        ],
        "working_dir": options.working_dir,
        "extra_hosts": [list(extra_host) for extra_host in options.extra_hosts],
        "startup_delay_seconds": options.startup_delay_seconds,
        "wait_for_healthz": options.wait_for_healthz,
        "healthz_path": options.healthz_path,
        "healthz_timeout": options.healthz_timeout,
        "stop_timeout_seconds": options.stop_timeout_seconds,
        "extra_args": list(options.extra_args),
        "user": options.user,
        "seccomp_profile": options.seccomp_profile,
        "ulimits": list(options.ulimits),
        "labels": dict(sorted(options.labels.items())),
        "query_memory_limits_mib": (
            list(options.query_memory_limits_mib) if options.query_memory_limits_mib is not None else None
        ),
    }


def resolve_network_gateway(*, docker_binary: str, network: str) -> str:
    args = [docker_binary, "network", "inspect", network, "--format", "{{json .IPAM.Config}}"]
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:  # pragma: no cover - integration only
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"docker network inspect failed for network={network}: stderr={stderr}") from exc

    output = (result.stdout or "").strip()
    if not output:
        raise RuntimeError(f"docker network inspect returned empty output for network={network}")

    config = json.loads(output)
    if not isinstance(config, list) or not config:
        raise TypeError("docker network inspect IPAM config must be a non-empty JSON list")

    first = config[0]
    if not isinstance(first, dict):
        raise TypeError("docker network inspect IPAM config entry must be a JSON object")

    gateway = first.get("Gateway")
    if not isinstance(gateway, str) or not gateway:
        raise RuntimeError(f"docker network inspect did not include a Gateway for network={network}")

    return gateway


def resolve_container_ip(*, docker_binary: str, container: str, network: str) -> str:
    args = [docker_binary, "inspect", "--format", "{{json .NetworkSettings.Networks}}", container]
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:  # pragma: no cover - integration only
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"docker inspect failed for container={container}: stderr={stderr}") from exc

    output = (result.stdout or "").strip()
    if not output:
        raise RuntimeError(f"docker inspect returned empty network settings for container={container}")

    networks = json.loads(output)
    if not isinstance(networks, dict):
        raise TypeError("docker inspect network settings must be a JSON object")

    network_details = networks.get(network)
    if not isinstance(network_details, dict):
        raise RuntimeError(f"docker inspect did not include network={network} for container={container}")

    ip_address = network_details.get("IPAddress")
    if not isinstance(ip_address, str) or not ip_address:
        raise RuntimeError(f"docker inspect returned invalid IP address for container={container} network={network}")

    return ip_address


def _resolve_current_container_id_from_mountinfo() -> str | None:
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return None
    match = _MOUNTINFO_CONTAINER_ID_PATTERN.search(mountinfo)
    if match is None:
        return None
    return match.group(1)


def _resolve_runtime_container_ip(*, docker_binary: str, network: str) -> str:
    container = os.getenv("HOSTNAME")
    if not container:
        raise RuntimeError("HOSTNAME must be set to derive HOST_CONTAINER_URL in containerized runs")
    try:
        return resolve_container_ip(docker_binary=docker_binary, container=container, network=network)
    except RuntimeError as hostname_error:
        mountinfo_container = _resolve_current_container_id_from_mountinfo()
        if mountinfo_container is None or mountinfo_container == container:
            raise
        logger.warning(
            "falling back to mountinfo-derived container id for sandbox host resolution: "
            "hostname_container=%s mountinfo_container=%s network=%s error=%s",
            container,
            mountinfo_container,
            network,
            hostname_error,
        )
        try:
            return resolve_container_ip(
                docker_binary=docker_binary,
                container=mountinfo_container,
                network=network,
            )
        except RuntimeError as mountinfo_error:
            raise RuntimeError(
                "failed to resolve current container IP "
                f"via HOSTNAME={container} and mountinfo_container={mountinfo_container}"
            ) from mountinfo_error


def resolve_sandbox_host_container_url(*, docker_binary: str, sandbox_network: str | None, rpc_port: int) -> str:
    if not sandbox_network:
        raise RuntimeError("SANDBOX_NETWORK must be configured to derive HOST_CONTAINER_URL")

    if os.getenv("KUBERNETES_SERVICE_HOST"):
        host = resolve_network_gateway(docker_binary=docker_binary, network=sandbox_network)
    elif Path("/.dockerenv").exists():
        host = _resolve_runtime_container_ip(docker_binary=docker_binary, network=sandbox_network)
    else:
        host = resolve_network_gateway(docker_binary=docker_binary, network=sandbox_network)

    return f"http://{host}:{rpc_port}"


__all__ = [
    "CgroupIsolationSetupError",
    "DockerSandboxManager",
    "SandboxOptions",
    "HttpSandboxClient",
    "resolve_container_ip",
    "resolve_network_gateway",
    "resolve_sandbox_host_container_url",
]
