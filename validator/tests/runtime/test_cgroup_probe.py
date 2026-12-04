"""Startup cgroup v2 capability probe, fail-open latch, and runtime fallback reporting."""

from __future__ import annotations

import threading
from unittest.mock import AsyncMock, Mock

import pytest

from harnyx_commons.sandbox.docker import CgroupIsolationSetupError
from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxStartError
from harnyx_commons.sandbox.options import SandboxOptions
from harnyx_miner_sdk.sandbox_protocol import SandboxResourceStatus
from harnyx_validator.infrastructure.artifact_storage import DockerCgroupInfo, DockerServerVersion
from harnyx_validator.runtime.cgroup_probe import (
    CGROUP_PROBE_ENTRYPOINT,
    CGROUP_PROBE_LABELS,
    CGROUP_PROBE_PREFIX,
    CgroupCapabilityState,
    CgroupProbeWorker,
    report_runtime_cgroup_fallback,
)


@pytest.fixture(autouse=True)
def docker_metadata(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    version = Mock(return_value=DockerServerVersion(Version="28.5.2", ApiVersion="1.51"))
    cgroup = Mock(return_value=DockerCgroupInfo(CgroupVersion="2", CgroupDriver="systemd"))
    monkeypatch.setattr("harnyx_validator.runtime.cgroup_probe.read_docker_server_version", version)
    monkeypatch.setattr("harnyx_validator.runtime.cgroup_probe.read_docker_cgroup_info", cgroup)
    return version, cgroup


def _options(container_name: str) -> SandboxOptions:
    return SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name=container_name,
        pull_policy="always",
        host_port=None,
        network="harnyx-net",
        host_container_url="http://172.17.0.1:8100",
        labels=dict(CGROUP_PROBE_LABELS),
        env={"SANDBOX_EVALUATION_RESOURCE_POLICY": "1"},
        query_memory_limits_mib=(384, 384, 384),
    )


def _deployment(*, ok: bool = True, draining: bool = False) -> SandboxDeployment:
    client = Mock()
    client.invoke = AsyncMock(return_value={"ok": ok})
    client.resource_status = AsyncMock(
        return_value=SandboxResourceStatus(
            counter_status="ready",
            oom_kill_count=0,
            draining=draining,
            leaf_oom_count=0,
        )
    )
    return SandboxDeployment(client=client, identifier="probe-container", gate_volume="probe-gate")


def _manager(*, label: str | None = "v1", deployment: SandboxDeployment | None = None) -> Mock:
    manager = Mock()
    manager.cleanup_stale_sandbox_containers.return_value = True
    manager.cleanup_stale_gate_volumes.return_value = True
    manager.inspect_image_query_cgroup_mode.return_value = ("sha256:" + ("a" * 64), label)
    manager.start.return_value = deployment or _deployment()
    manager.stop.return_value = True
    return manager


def test_capability_state_latches_flat_fallback_without_flapping() -> None:
    state = CgroupCapabilityState()
    assert state.mode == "pending"
    assert state.enabled is False

    assert state.enable() is True
    assert state.enabled is True
    assert state.mode == "isolated"

    state.disable()
    assert state.enabled is False
    assert state.mode == "flat_fallback"

    # Once runtime or startup failure disables isolation, late enable() must not flap it back on.
    assert state.enable() is False
    assert state.enabled is False


def test_probe_succeeds_and_enables_capability_with_host_metadata() -> None:
    capability = CgroupCapabilityState()
    deployment = _deployment()
    manager = _manager(deployment=deployment)
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )

    result = probe._probe()

    assert result.status == "succeeded"
    assert result.active_mode == "isolated"
    assert result.stage == "complete"
    assert result.cleanup == "succeeded"
    assert result.query_memory_limits_mib == (384, 384, 384)
    assert result.docker_engine_version == "28.5.2"
    assert result.docker_api_version == "1.51"
    assert result.cgroup_version == "2"
    assert result.cgroup_driver == "systemd"
    assert result.sandbox_image_id == "sha256:" + ("a" * 64)
    assert result.isolation_label == "v1"
    assert capability.enabled is True
    manager.cleanup_stale_sandbox_containers.assert_called_once_with(
        labels=CGROUP_PROBE_LABELS,
        name_prefix=f"{CGROUP_PROBE_PREFIX}-",
    )
    manager.cleanup_stale_gate_volumes.assert_called_once_with(labels=CGROUP_PROBE_LABELS)
    start_options = manager.start.call_args.args[0]
    assert start_options.image == "sha256:" + ("a" * 64)
    assert start_options.pull_policy == "never"
    deployment.client.invoke.assert_awaited_once()
    assert deployment.client.invoke.await_args.args[0] == CGROUP_PROBE_ENTRYPOINT
    manager.stop.assert_called_once_with(deployment)


def test_probe_skips_when_image_label_is_missing() -> None:
    capability = CgroupCapabilityState()
    manager = _manager(label=None)
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )

    result = probe._probe()

    assert result.status == "skipped"
    assert result.active_mode == "flat_fallback"
    assert result.stage == "image_label_missing"
    assert result.cleanup == "not_needed"
    assert result.isolation_label is None
    assert capability.enabled is False
    manager.start.assert_not_called()


@pytest.mark.parametrize("failure", ["stale_cleanup", "cgroup_init", "worker_fork", "cleanup_false", "start_unremoved"])
def test_probe_stays_flat_fallback_on_any_failure_and_redacts_secrets(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "synthetic-cgroup-secret"  # noqa: S105
    monkeypatch.setenv("TEST_CGROUP_SECRET", secret)
    capability = CgroupCapabilityState()
    deployment = _deployment(ok=failure != "worker_fork")
    manager = _manager(deployment=deployment)
    if failure == "stale_cleanup":
        manager.cleanup_stale_gate_volumes.return_value = False
    elif failure == "cgroup_init":
        manager.start.side_effect = CgroupIsolationSetupError("cgroup_init", f"init failed: {secret}")
    elif failure == "cleanup_false":
        manager.stop.return_value = False
    elif failure == "start_unremoved":
        unremoved = SandboxDeployment(client=Mock(), identifier="stuck-id", gate_volume="stuck-gate")
        cause = CgroupIsolationSetupError("cgroup_lookup", f"lookup failed: {secret}")
        err = SandboxStartError(f"cleanup unconfirmed: {secret}", unremoved_deployment=unremoved)
        err.__cause__ = cause
        manager.start.side_effect = err

    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )
    result = probe._probe()
    assert result is not None

    assert result.status == "failed"
    assert result.active_mode == "flat_fallback"
    assert capability.enabled is False
    assert secret not in result.model_dump_json()
    if failure == "stale_cleanup":
        assert result.stage == "stale_cleanup"
        assert result.cleanup == "unconfirmed"
        assert "stale cgroup probe" in result.cleanup_details
    elif failure == "cgroup_init":
        assert result.stage == "cgroup_init"
        assert result.cleanup == "succeeded"
    elif failure == "worker_fork":
        assert result.stage == "worker_fork_probe"
        assert result.cleanup == "succeeded"
        manager.stop.assert_called_once_with(deployment)
    elif failure == "cleanup_false":
        assert result.stage == "complete"
        assert result.cleanup == "unconfirmed"
    elif failure == "start_unremoved":
        assert result.stage == "cgroup_lookup"
        assert result.cleanup == "succeeded"
        manager.stop.assert_called_once()


def test_probe_stop_during_options_build_skips_image_inspect_and_start() -> None:
    capability = CgroupCapabilityState()
    entered = threading.Event()
    release = threading.Event()
    manager = _manager(label="v1")

    def blocked_options(name: str) -> SandboxOptions:
        entered.set()
        assert release.wait(timeout=5)
        return _options(name)

    send = Mock()
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=blocked_options,
        report=send,
    )

    probe.start()
    try:
        assert entered.wait(timeout=5)
        probe.stop()
        release.set()
    finally:
        release.set()
        assert probe._thread is not None
        probe._thread.join(timeout=5)

    assert not probe._thread.is_alive()
    assert capability.enabled is False
    manager.inspect_image_query_cgroup_mode.assert_not_called()
    manager.start.assert_not_called()
    manager.stop.assert_not_called()
    send.assert_not_called()


def test_probe_stop_during_image_inspect_skips_sandbox_start() -> None:
    capability = CgroupCapabilityState()
    entered = threading.Event()
    release = threading.Event()
    manager = _manager(label="v1")

    def blocked_inspect(*_args, **_kwargs) -> tuple[str, str | None]:
        entered.set()
        assert release.wait(timeout=5)
        return ("sha256:" + ("a" * 64), "v1")

    manager.inspect_image_query_cgroup_mode.side_effect = blocked_inspect
    send = Mock()
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=send,
    )

    probe.start()
    try:
        assert entered.wait(timeout=5)
        probe.stop()
        release.set()
    finally:
        release.set()
        assert probe._thread is not None
        probe._thread.join(timeout=5)

    assert not probe._thread.is_alive()
    assert capability.enabled is False
    manager.start.assert_not_called()
    manager.stop.assert_not_called()
    send.assert_not_called()


def test_probe_stop_during_sandbox_start_still_cleans_up_deployment() -> None:
    capability = CgroupCapabilityState()
    deployment = _deployment()
    manager = _manager(label="v1", deployment=deployment)
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )

    def start_then_stop(_opts: SandboxOptions) -> SandboxDeployment:
        probe.stop()
        return deployment

    manager.start.side_effect = start_then_stop

    result = probe._probe()

    assert result is None
    assert capability.enabled is False
    deployment.client.invoke.assert_not_awaited()
    manager.stop.assert_called_once_with(deployment)


@pytest.mark.parametrize("stop_phase", ["worker_fork", "cleanup"])
def test_probe_stop_during_fork_or_cleanup_still_stops_and_leaves_capability_disabled(stop_phase: str) -> None:
    capability = CgroupCapabilityState()
    deployment = _deployment()
    manager = _manager(label="v1", deployment=deployment)
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )

    if stop_phase == "worker_fork":
        async def invoke_then_stop(*_args, **_kwargs) -> dict[str, bool]:
            probe.stop()
            return {"ok": True}

        deployment.client.invoke = AsyncMock(side_effect=invoke_then_stop)
    else:
        def stop_during_cleanup(_target: SandboxDeployment) -> bool:
            probe.stop()
            return True

        manager.stop.side_effect = stop_during_cleanup

    result = probe._probe()

    assert result is None
    assert capability.enabled is False
    manager.stop.assert_called_once_with(deployment)


def test_delivery_retries_do_not_rerun_probe_and_stop_prevents_allocation() -> None:
    capability = CgroupCapabilityState()
    manager = _manager()
    send = Mock(side_effect=RuntimeError("old platform rejects cgroup_probe"))
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=send,
    )
    probe._stop = Mock()
    probe._stop.is_set.return_value = False
    probe._stop.wait.return_value = False
    probe._run()

    manager.start.assert_called_once()
    manager.stop.assert_called_once()
    assert send.call_count == 3
    assert len({call.args[0].probe_id for call in send.call_args_list}) == 1

    factory = Mock()
    stopped_probe = CgroupProbeWorker(
        capability=CgroupCapabilityState(),
        create_manager=factory,
        build_options=_options,
        report=Mock(),
    )
    stopped_probe.stop()
    stopped_probe._run()
    factory.assert_not_called()


def test_metadata_lookup_failures_do_not_skip_probe(docker_metadata: tuple[Mock, Mock]) -> None:
    version_mock, cgroup_mock = docker_metadata
    version_mock.side_effect = TimeoutError("docker version timed out")
    cgroup_mock.side_effect = TimeoutError("docker info timed out")
    capability = CgroupCapabilityState()
    manager = _manager()
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )

    result = probe._probe()
    assert result.status == "succeeded"
    assert result.docker_engine_version is None
    assert result.docker_api_version is None
    assert result.cgroup_version is None
    assert result.cgroup_driver is None
    assert capability.enabled is True


def test_runtime_fallback_latches_flat_mode_and_reports_at_most_once() -> None:
    capability = CgroupCapabilityState()
    assert capability.enable() is True

    delivered = threading.Event()
    reports = []

    def report(item) -> None:
        reports.append(item)
        delivered.set()

    exc = CgroupIsolationSetupError("cgroup_init", "memory.swap.max missing")
    report_runtime_cgroup_fallback(capability=capability, exc=exc, report=report)
    assert capability.enabled is False
    assert capability.mode == "flat_fallback"

    # A second concurrent fallback must not emit a duplicate report.
    report_runtime_cgroup_fallback(capability=capability, exc=exc, report=report)
    assert delivered.wait(5)
    assert len(reports) == 1
    assert reports[0].status == "failed"
    assert reports[0].active_mode == "flat_fallback"
    assert reports[0].stage == "runtime_fallback:cgroup_init"
    assert reports[0].cleanup == "succeeded"
    assert reports[0].sandbox_image_id is None
    assert reports[0].isolation_label is None


def test_runtime_fallback_omits_stale_startup_image_id_after_image_change() -> None:
    startup_image_id = "sha256:" + ("a" * 64)
    new_launch_image_id = "sha256:" + ("b" * 64)

    # First run startup probe against startup_image_id; capability transitions to isolated.
    capability = CgroupCapabilityState()
    manager = _manager(label="v1")
    manager.inspect_image_query_cgroup_mode.return_value = (startup_image_id, "v1")
    probe = CgroupProbeWorker(
        capability=capability,
        create_manager=lambda: manager,
        build_options=_options,
        report=Mock(),
    )
    probe_report = probe._probe()
    assert probe_report is not None
    assert probe_report.sandbox_image_id == startup_image_id
    assert capability.enabled is True

    # Simulate a runtime failure after a newer image was pulled under the same mutable tag.
    delivered_unknown = threading.Event()
    unknown_reports = []
    exc = CgroupIsolationSetupError("cgroup_init", "memory.swap.max missing")
    report_runtime_cgroup_fallback(
        capability=capability,
        exc=exc,
        report=lambda item: (unknown_reports.append(item), delivered_unknown.set()),
    )
    assert delivered_unknown.wait(5)
    assert len(unknown_reports) == 1
    assert unknown_reports[0].sandbox_image_id is None
    assert unknown_reports[0].isolation_label is None

    # When the failed launch's verified image identity is known, report it instead of startup ID.
    capability_known = CgroupCapabilityState()
    assert capability_known.enable() is True
    delivered_known = threading.Event()
    known_reports = []
    report_runtime_cgroup_fallback(
        capability=capability_known,
        exc=exc,
        sandbox_image_id=new_launch_image_id,
        isolation_label="v1",
        report=lambda item: (known_reports.append(item), delivered_known.set()),
    )
    assert delivered_known.wait(5)
    assert len(known_reports) == 1
    assert known_reports[0].sandbox_image_id == new_launch_image_id
    assert known_reports[0].isolation_label == "v1"


def test_probe_stop_interrupts_runtime_fallback_retry_wait() -> None:
    capability = CgroupCapabilityState()
    worker = CgroupProbeWorker(
        capability=capability,
        create_manager=Mock(),
        build_options=_options,
        report=Mock(),
    )
    first_attempt = threading.Event()
    attempts = 0

    def failing_report(_item) -> None:
        nonlocal attempts
        attempts += 1
        first_attempt.set()
        raise RuntimeError("platform temporarily unavailable")

    exc = CgroupIsolationSetupError("cgroup_init", "memory.swap.max missing")
    report_runtime_cgroup_fallback(capability=capability, exc=exc, report=failing_report)
    assert first_attempt.wait(5)
    worker.stop()
    assert capability.stop_event.is_set()
    assert attempts == 1
