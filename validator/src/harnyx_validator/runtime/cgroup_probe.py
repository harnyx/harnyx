"""Non-blocking startup cgroup v2 capability probe and runtime fail-open latch."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import traceback
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from harnyx_commons.cgroup_diagnostics import CgroupProbeReport
from harnyx_commons.sandbox.client import SandboxInvocationResult
from harnyx_commons.sandbox.docker import CgroupIsolationSetupError, DockerSandboxManager
from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxStartError
from harnyx_commons.sandbox.options import DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB, SandboxOptions
from harnyx_validator.infrastructure.artifact_storage import (
    DockerCgroupInfo,
    DockerServerVersion,
    read_docker_cgroup_info,
    read_docker_server_version,
)

logger = logging.getLogger(__name__)

CGROUP_PROBE_PREFIX = "harnyx-cgroup-probe"
CGROUP_PROBE_LABELS = {"ai.harnyx.cgroup-probe": "true"}
CGROUP_PROBE_AGENT_PATH = "/workspace/sandbox/src/harnyx_sandbox/sandbox/_cgroup_probe_agent.py"
CGROUP_PROBE_ENTRYPOINT = "cgroup_probe"

_CapabilityMode = Literal["pending", "isolated", "flat_fallback"]


def _details(exc: Exception) -> str:
    # No frame locals, environment dump or Docker inspect payload is collected.
    return _redact("".join(traceback.format_exception(exc)))[-12000:]


def _redact(text: str) -> str:
    values: list[str] = [value for value in os.environ.values() if len(value) >= 8]
    for value in sorted(values, key=lambda value: len(value), reverse=True):
        text = text.replace(value, "<redacted>")
    return text


def _read_host_metadata() -> tuple[DockerServerVersion | None, DockerCgroupInfo | None]:
    docker_version: DockerServerVersion | None = None
    cgroup_info: DockerCgroupInfo | None = None
    try:
        docker_version = read_docker_server_version()
    except Exception as exc:
        logger.warning("cgroup probe Docker version unavailable", extra={"data": {"details": _details(exc)}})
    try:
        cgroup_info = read_docker_cgroup_info()
    except Exception as exc:
        logger.warning("cgroup probe Docker cgroup info unavailable", extra={"data": {"details": _details(exc)}})
    return docker_version, cgroup_info


def _deliver_report(
    report: Callable[[CgroupProbeReport], None],
    result: CgroupProbeReport,
    stop: threading.Event,
) -> None:
    logger.info("validator cgroup probe", extra={"data": result.model_dump(mode="json")})
    # Retry delivery only, never rerun probe. Normal registration is independent.
    for attempt in range(3):
        if stop.is_set():
            return
        try:
            report(result)
            return
        except Exception:
            logger.warning("cgroup probe report delivery failed", extra={"attempt": attempt + 1})
        if stop.wait(30):
            return


class CgroupCapabilityState:
    """Process-wide latch governing per-query cgroup v2 isolation vs flat-cgroup fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode: _CapabilityMode = "pending"
        self._fallback_reported = False
        self._stop = threading.Event()

    @property
    def stop_event(self) -> threading.Event:
        return self._stop

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._mode == "isolated"

    @property
    def mode(self) -> _CapabilityMode:
        with self._lock:
            return self._mode

    def enable(self) -> bool:
        with self._lock:
            if self._mode == "flat_fallback":
                return False
            self._mode = "isolated"
            return True

    def disable(self) -> None:
        with self._lock:
            self._mode = "flat_fallback"

    def claim_runtime_fallback_report(self) -> bool:
        with self._lock:
            self._mode = "flat_fallback"
            if self._fallback_reported:
                return False
            self._fallback_reported = True
            return True


def report_runtime_cgroup_fallback(
    *,
    capability: CgroupCapabilityState,
    exc: CgroupIsolationSetupError,
    report: Callable[[CgroupProbeReport], None],
    limits_mib: tuple[int, ...] = DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
    sandbox_image_id: str | None = None,
    isolation_label: str | None = None,
    stop: threading.Event | None = None,
) -> None:
    """Latch flat-cgroup fallback immediately and send one non-blocking failure report."""
    if not capability.claim_runtime_fallback_report():
        return
    stop_event = stop or capability.stop_event
    if stop_event.is_set():
        return

    def _send() -> None:
        try:
            docker_version, cgroup_info = _read_host_metadata()
            result = CgroupProbeReport(
                probe_id=uuid4(),
                checked_at=datetime.now(UTC),
                status="failed",
                active_mode="flat_fallback",
                stage=f"runtime_fallback:{exc.stage}"[:160],
                cleanup="succeeded",
                query_memory_limits_mib=limits_mib,
                details=_details(exc),
                cleanup_details="",
                docker_engine_version=docker_version.engine if docker_version is not None else None,
                docker_api_version=docker_version.api if docker_version is not None else None,
                cgroup_version=cgroup_info.version if cgroup_info is not None else None,
                cgroup_driver=cgroup_info.driver if cgroup_info is not None else None,
                sandbox_image_id=sandbox_image_id,
                isolation_label=isolation_label,
            )
            _deliver_report(report, result, stop_event)
        except Exception:
            logger.warning("cgroup runtime fallback report failed; validator continues", exc_info=True)

    thread = threading.Thread(target=_send, name="cgroup-runtime-fallback", daemon=True)
    try:
        thread.start()
    except RuntimeError:
        logger.warning("cgroup runtime fallback thread unavailable; validator continues", exc_info=True)


class CgroupProbeWorker:
    """Run one background cgroup v2 end-to-end probe on startup without blocking serving."""

    def __init__(
        self,
        *,
        capability: CgroupCapabilityState,
        create_manager: Callable[[], DockerSandboxManager],
        build_options: Callable[[str], SandboxOptions],
        report: Callable[[CgroupProbeReport], None],
        limits_mib: tuple[int, ...] = DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
    ) -> None:
        self._capability = capability
        self._create_manager = create_manager
        self._build_options = build_options
        self._report = report
        self._limits_mib = limits_mib
        self._stop = capability.stop_event
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="cgroup-probe", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:
            self._thread = None
            logger.warning("cgroup probe thread unavailable; validator continues", exc_info=True)

    def stop(self) -> None:
        # Do not spend the service's shutdown grace waiting for optional Docker diagnostics.
        self._stop.set()

    def _probe(self) -> CgroupProbeReport | None:
        if self._stop.is_set():
            return None
        docker_version, cgroup_info = _read_host_metadata()
        if self._stop.is_set():
            return None
        manager: DockerSandboxManager | None = None
        deployment: SandboxDeployment | None = None
        unremoved_deployment: SandboxDeployment | None = None
        image_id: str | None = None
        isolation_label: str | None = None
        stage = "stale_cleanup"
        error = ""
        cleanup_error = ""
        cleanup: Literal["succeeded", "not_needed", "unconfirmed"] = "not_needed"
        skipped = False
        stopped = False

        try:
            manager = self._create_manager()
            containers_cleaned = manager.cleanup_stale_sandbox_containers(
                labels=CGROUP_PROBE_LABELS,
                name_prefix=f"{CGROUP_PROBE_PREFIX}-",
            )
            if self._stop.is_set():
                stopped = True
            else:
                volumes_cleaned = manager.cleanup_stale_gate_volumes(labels=CGROUP_PROBE_LABELS)
                if self._stop.is_set():
                    stopped = True
                elif not containers_cleaned or not volumes_cleaned:
                    cleanup = "unconfirmed"
                    cleanup_error = "stale cgroup probe resource cleanup unconfirmed"
                    raise RuntimeError(cleanup_error)
                else:
                    stage = "image_inspect"
                    options = self._build_options(f"{CGROUP_PROBE_PREFIX}-{uuid4().hex[:8]}")
                    if self._stop.is_set():
                        stopped = True
                    else:
                        image_id, isolation_label = manager.inspect_image_query_cgroup_mode(
                            options, pull_if_required=True
                        )
                        if self._stop.is_set():
                            stopped = True
                        elif isolation_label is None:
                            skipped = True
                            stage = "image_label_missing"
                        else:
                            stage = "sandbox_start"
                            deployment = manager.start(
                                replace(
                                    options,
                                    image=image_id,
                                    pull_policy="never",
                                    query_memory_limits_mib=self._limits_mib,
                                )
                            )
                            if self._stop.is_set():
                                stopped = True
                            else:
                                stage = "worker_fork_probe"
                                self._verify_worker_fork(deployment)
                                stage = "complete"
        except CgroupIsolationSetupError as exc:
            stage = exc.stage
            error = _details(exc)
            cleanup = "succeeded"
        except SandboxStartError as exc:
            unremoved_deployment = exc.unremoved_deployment
            if isinstance(exc.__cause__, CgroupIsolationSetupError):
                stage = exc.__cause__.stage
            error = _details(exc)
        except Exception as exc:
            error = _details(exc)
        finally:
            target = deployment or unremoved_deployment
            if manager is not None and target is not None:
                try:
                    if manager.stop(target):
                        cleanup = "succeeded"
                    else:
                        cleanup = "unconfirmed"
                        cleanup_error = "cgroup probe sandbox removal returned unconfirmed"
                except Exception as exc:
                    cleanup = "unconfirmed"
                    cleanup_error = _details(exc)

        if stopped or self._stop.is_set():
            return None

        if skipped:
            self._capability.disable()
            status: Literal["succeeded", "failed", "skipped"] = "skipped"
            active_mode: Literal["isolated", "flat_fallback"] = "flat_fallback"
        elif not error and cleanup == "succeeded":
            activated = self._capability.enable()
            status = "succeeded"
            active_mode = "isolated" if activated else "flat_fallback"
        else:
            self._capability.disable()
            status = "failed"
            active_mode = "flat_fallback"

        return CgroupProbeReport(
            probe_id=uuid4(),
            checked_at=datetime.now(UTC),
            status=status,
            active_mode=active_mode,
            stage=stage[:160],
            cleanup=cleanup,
            query_memory_limits_mib=self._limits_mib,
            details=error,
            cleanup_details=cleanup_error,
            docker_engine_version=docker_version.engine if docker_version is not None else None,
            docker_api_version=docker_version.api if docker_version is not None else None,
            cgroup_version=cgroup_info.version if cgroup_info is not None else None,
            cgroup_driver=cgroup_info.driver if cgroup_info is not None else None,
            sandbox_image_id=image_id,
            isolation_label=isolation_label,
        )

    @staticmethod
    def _verify_worker_fork(deployment: SandboxDeployment) -> None:
        async def _run_fork_probe() -> None:
            response = await deployment.client.invoke(
                CGROUP_PROBE_ENTRYPOINT,
                payload={},
                context={"time_budget": {"limit_seconds": 15.0}},
                token=uuid4().hex,
                session_id=uuid4(),
            )
            payload = response.payload if isinstance(response, SandboxInvocationResult) else response
            if not isinstance(payload, dict) or payload.get("ok") is not True:
                raise RuntimeError(f"unexpected cgroup probe worker response: {payload!r}")
            status = await deployment.client.resource_status()
            if status.counter_status != "ready" or status.draining:
                raise RuntimeError(f"cgroup probe sandbox resources unhealthy after worker fork: {status}")

        asyncio.run(_run_fork_probe())

    def _run(self) -> None:
        if self._stop.is_set():
            return
        try:
            result = self._probe()
            if result is not None and not self._stop.is_set():
                _deliver_report(self._report, result, self._stop)
        except Exception:
            # A diagnostics bug must not become a validator startup dependency.
            logger.warning("cgroup probe worker failed; validator continues", exc_info=True)


__all__ = [
    "CGROUP_PROBE_AGENT_PATH",
    "CGROUP_PROBE_ENTRYPOINT",
    "CGROUP_PROBE_LABELS",
    "CGROUP_PROBE_PREFIX",
    "CgroupCapabilityState",
    "CgroupProbeWorker",
    "report_runtime_cgroup_fallback",
]
