from __future__ import annotations

import asyncio
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from uuid import uuid4

import anyio._backends._asyncio as anyio_backend
import pytest

from harnyx_commons.application.session_manager import SessionManager
from harnyx_commons.infrastructure.state.session_registry import InMemorySessionRegistry
from harnyx_commons.infrastructure.state.token_registry import InMemoryTokenRegistry
from harnyx_commons.sandbox.docker import DockerSandboxManager
from harnyx_commons.sandbox.options import SandboxOptions
from harnyx_validator.application.dto.evaluation import MinerTaskWorkAssignment, ScriptArtifactSpec
from harnyx_validator.application.scheduler import EvaluationScheduler, SchedulerConfig
from validator.tests.application.test_scheduler import (
    DummyEvaluationRecordStore,
    DummyProgressRecorder,
    DummyReceiptLog,
    _task,
)
from validator.tests.fixtures.evaluation_runner import _AssignedWork, _successful_execution, _successful_outcome
from validator.tests.fixtures.subtensor import FakeSubtensorClient

pytestmark = [pytest.mark.anyio("asyncio"), pytest.mark.integration]


async def test_real_resource_monitor_cancellation_race_completes_teardown(sandbox_launcher, monkeypatch):
    """The finalizer's one cancellation can be lost by real AnyIO TCP connection cleanup."""
    deployment = sandbox_launcher("validator.tests.integration.sandbox.recovery_agent", evaluation_policy=True)
    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    pending_cancel = asyncio.Event()
    polling = asyncio.Event()
    monitors = []
    delayed = False
    injected = False
    returned_after_cancel = False
    close = asyncio.Event()
    original_status = deployment.client.resource_status
    original_cancel = anyio_backend.CancelScope.cancel
    stopped = []

    class MonitorTask(asyncio.Task):
        def cancel(self, msg=None):
            nonlocal delayed
            if msg is None and not delayed:
                # Delay the finalizer's actual request until the real TCP helper exits.
                delayed = True
                pending_cancel.set()
                return True
            return super().cancel(msg)

    def task_factory(loop, coro, **kwargs):
        if coro.__qualname__.endswith("evaluate_assigned_task_queue.<locals>.watch_resources"):
            task = MonitorTask(coro, loop=loop, **kwargs)
            monitors.append(task)
            return task
        if previous_factory is not None:
            return previous_factory(loop, coro, **kwargs)
        return asyncio.Task(coro, loop=loop, **kwargs)

    def cancel_connect_scope(scope, *args, **kwargs):
        nonlocal injected
        result = original_cancel(scope, *args, **kwargs)
        if monitors and scope._host_task is monitors[0] and pending_cancel.is_set() and not injected:
            injected = True
            # Match the proven race: AnyIO's tagged cancel, then the native request,
            # before the host task resumes. Do not add another finalizer cancellation.
            loop.call_soon(asyncio.Task.cancel, monitors[0])
        return result

    async def gated_resource_status():
        nonlocal returned_after_cancel
        polling.set()
        await pending_cancel.wait()
        status = await original_status()
        returned_after_cancel = injected and asyncio.current_task().cancelling() == 1
        return status

    class DeploymentManager:
        def start(self, _options):
            return deployment

        def stop(self, target):
            assert all(monitor.done() for monitor in monitors)
            confirmed = DockerSandboxManager().stop(target)
            stopped.append(confirmed)
            return confirmed

    class Orchestrator:
        async def execute(self, request, **_kwargs):
            await polling.wait()
            close.set()
            return _successful_execution(request)

    task = _task("monitor shutdown")
    artifact = ScriptArtifactSpec(uid=3, artifact_id=uuid4(), content_hash="a", size_bytes=0)
    assignment = MinerTaskWorkAssignment(
        batch_id=uuid4(),
        artifact=artifact,
        task=task,
        attempt_number=1,
        max_attempts=1,
        assignment_token=uuid4().hex,
    )
    results = asyncio.Queue()
    monkeypatch.setattr(deployment.client, "resource_status", gated_resource_status)
    monkeypatch.setattr(anyio_backend.CancelScope, "cancel", cancel_connect_scope)
    loop.set_task_factory(task_factory)
    with ThreadPoolExecutor(max_workers=2) as executor:
        scheduler = EvaluationScheduler(
            tasks=(task,),
            subtensor_client=FakeSubtensorClient(),
            sandbox_manager=DeploymentManager(),
            session_manager=SessionManager(InMemorySessionRegistry(), InMemoryTokenRegistry()),
            evaluation_records=DummyEvaluationRecordStore(),
            receipt_log=DummyReceiptLog(),
            blocking_executor=executor,
            orchestrator_factory=lambda _client: Orchestrator(),
            sandbox_options_factory=lambda _artifact: SandboxOptions(image="unused", container_name="unused"),
            clock=lambda: datetime.now(UTC),
            config=SchedulerConfig(token_secret_bytes=8),
            progress=DummyProgressRecorder(),
        )
        queue_task = asyncio.create_task(
            scheduler.run_assigned_artifact_queue(
                batch_id=assignment.batch_id,
                artifact=artifact,
                initial_assignments=(assignment,),
                assigned_work=_AssignedWork(),
                close_requested=close,
                result_queue=results,
            )
        )
        try:
            done, _ = await asyncio.wait({queue_task}, timeout=10)
            assert delayed and injected and returned_after_cancel
            assert queue_task in done, "real HTTP monitor stranded scheduler teardown"
            queue_task.result()
            assert len(monitors) == 1 and monitors[0].done()
            assert stopped == [True]
            assert results.get_nowait().response is not None
            assert results.empty()
            inspection = await asyncio.to_thread(
                subprocess.run, ["docker", "inspect", deployment.identifier], capture_output=True
            )
            assert inspection.returncode != 0
        finally:
            loop.set_task_factory(previous_factory)
            monkeypatch.setattr(anyio_backend.CancelScope, "cancel", original_cancel)
            for monitor in monitors:
                if not monitor.done():
                    asyncio.Task.cancel(monitor)
            if not queue_task.done():
                queue_task.cancel()
            await asyncio.gather(queue_task, *monitors, return_exceptions=True)


async def test_scheduler_removes_unresponsive_real_deployment(sandbox_launcher):
    deployment = sandbox_launcher("validator.tests.integration.sandbox.recovery_agent")
    manager = DockerSandboxManager()
    stopped = []
    invocations = []

    class DeploymentManager:
        def start(self, options):
            return deployment

        def stop(self, target):
            confirmed = manager.stop(target)
            stopped.append(confirmed)
            return confirmed

    class Orchestrator:
        async def evaluate(self, request, **kwargs):
            invocations.append(request.session_id)
            invocation = asyncio.create_task(
                deployment.client.invoke(
                    "query",
                    payload={"text": "unavailable"},
                    context=_context(3),
                    token=request.token,
                    session_id=request.session_id,
                )
            )
            docker = shutil.which("docker") or "docker"
            try:
                async with asyncio.timeout(10):
                    while True:
                        marker = await asyncio.to_thread(
                            subprocess.run,
                            [docker, "logs", deployment.identifier],
                            capture_output=True,
                        )
                        if b"RECOVERY_QUERY_STARTED" in marker.stdout:
                            break
                        await asyncio.sleep(0.02)
                    await asyncio.to_thread(
                        subprocess.run,
                        [docker, "pause", deployment.identifier],
                        check=True,
                        capture_output=True,
                    )
                await invocation
            finally:
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
            raise AssertionError("unresponsive container returned a result")

    task = _task("recovery")
    artifact = ScriptArtifactSpec(uid=3, artifact_id=uuid4(), content_hash="a", size_bytes=0, miner_hotkey_ss58="miner")
    with ThreadPoolExecutor(max_workers=2) as executor:
        scheduler = EvaluationScheduler(
            tasks=(task,),
            subtensor_client=FakeSubtensorClient(),
            sandbox_manager=DeploymentManager(),
            session_manager=SessionManager(InMemorySessionRegistry(), InMemoryTokenRegistry()),
            evaluation_records=DummyEvaluationRecordStore(),
            receipt_log=DummyReceiptLog(),
            blocking_executor=executor,
            orchestrator_factory=lambda _client: Orchestrator(),
            sandbox_options_factory=lambda _artifact: SandboxOptions(image="unused", container_name="unused"),
            clock=lambda: datetime.now(UTC),
            config=SchedulerConfig(token_secret_bytes=8, execution_time_limit_seconds=3),
            progress=DummyProgressRecorder(),
        )
        async with asyncio.timeout(40):
            result = await scheduler.run_assigned_task(
                batch_id=uuid4(),
                artifact=artifact,
                task=task,
                attempt_number=1,
                max_attempts=1,
                assignment_token=uuid4().hex,
            )
    assert result.result is None
    assert len(invocations) == 1
    assert stopped == [True]
    inspection = subprocess.run(["docker", "inspect", deployment.identifier], capture_output=True)  # noqa: S603,S607
    assert inspection.returncode != 0
    replacement = sandbox_launcher("validator.tests.integration.sandbox.recovery_agent")
    assert replacement.identifier != deployment.identifier
    recovered = await replacement.client.invoke(
        "query",
        payload={"text": "recovered"},
        context=_context(5),
        token=uuid4().hex,
        session_id=uuid4(),
    )
    assert recovered.payload["text"] == "recovered"


def _context(seconds):
    return {
        "time_budget": {"limit_seconds": seconds},
        "cost_budget": {
            "session_budget_usd": 0.75,
            "session_hard_limit_usd": 0.75,
            "session_used_budget_usd": 0.0,
            "session_remaining_budget_usd": 0.75,
        },
    }


_OOM_SOURCE = b"""
import asyncio
import os
from harnyx_miner_sdk.decorators import entrypoint

@entrypoint("probe")
async def probe(request: dict[str, object]) -> dict[str, object]:
    mode = request.get("mode")
    if mode == "oom":
        await asyncio.sleep(1)
        blocks = []
        while True:
            blocks.append(bytearray(4 * 1024 * 1024))
    if mode == "sleep":
        print("OOM_PROBE_SLEEP_STARTED", flush=True)
        await asyncio.sleep(8)
    if mode == "sigkill":
        os.kill(os.getpid(), 9)
    return {"mode": mode, "pid": os.getpid()}
"""


async def test_real_worker_oom_drains_without_losing_healthy_sibling(sandbox_launcher):
    """A kernel OOM must close admission, preserve survivors and leave replacements clean."""
    from harnyx_commons.sandbox.client import SandboxInvokeError
    from harnyx_miner_sdk.sandbox_protocol import SANDBOX_OOM_AFFECTED, SANDBOX_OOM_DRAINING

    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
    )
    assert (await deployment.client.resource_status()).counter_status == "ready"

    async def invoke(mode):
        return await deployment.client.invoke(
            "probe",
            payload={"mode": mode},
            context=_context(20),
            token=uuid4().hex,
            session_id=uuid4(),
        )

    failed, healthy = await asyncio.gather(invoke("oom"), invoke("sleep"), return_exceptions=True)
    assert isinstance(failed, SandboxInvokeError)
    assert failed.detail_code == SANDBOX_OOM_AFFECTED
    assert isinstance(healthy, dict) and healthy["mode"] == "sleep"
    status = await deployment.client.resource_status()
    assert status.draining and status.oom_kill_count > 0
    with pytest.raises(SandboxInvokeError) as rejected:
        async with deployment.client.admission(5, uuid4().hex):
            pytest.fail("drained sandbox admitted work")
    assert rejected.value.detail_code == SANDBOX_OOM_DRAINING
    assert DockerSandboxManager().stop(deployment)
    replacement = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
    )
    assert replacement.identifier != deployment.identifier
    status = await replacement.client.resource_status()
    assert status.counter_status == "ready" and not status.draining and status.oom_kill_count == 0
    result = await replacement.client.invoke(
        "probe",
        payload={"mode": "healthy"},
        context=_context(5),
        token=uuid4().hex,
        session_id=uuid4(),
    )
    assert result["mode"] == "healthy"


async def test_real_isolated_leaf_oom_attributes_miner_error_without_draining(sandbox_launcher):
    """Per-query cgroup leaf OOM must attribute a miner error without draining siblings or the container."""
    from harnyx_commons.miner_task_failure_policy import SANDBOX_DETAIL_CODE_UNHANDLED_EXCEPTION
    from harnyx_commons.sandbox.client import SandboxInvokeError
    from harnyx_commons.sandbox.options import DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB

    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
        query_memory_limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
    )
    assert (await deployment.client.resource_status()).counter_status == "ready"

    async def invoke(mode):
        return await deployment.client.invoke(
            "probe",
            payload={"mode": mode},
            context=_context(20),
            token=uuid4().hex,
            session_id=uuid4(),
        )

    failed, healthy = await asyncio.gather(invoke("oom"), invoke("sleep"), return_exceptions=True)
    assert isinstance(failed, SandboxInvokeError)
    assert failed.status_code == 500
    assert failed.detail_code == SANDBOX_DETAIL_CODE_UNHANDLED_EXCEPTION
    assert failed.detail_exception == "MemoryError"
    assert failed.detail_error == "query memory limit exceeded"
    assert isinstance(healthy, dict) and healthy["mode"] == "sleep"

    status = await deployment.client.resource_status()
    assert status.counter_status == "ready"
    assert not status.draining
    assert status.oom_kill_count == 0
    assert status.leaf_oom_count == 1

    follow_up = await invoke("healthy")
    assert isinstance(follow_up, dict) and follow_up["mode"] == "healthy"


async def test_real_isolated_control_oom_drains_sandbox(sandbox_launcher):
    """A control/container OOM under leaf isolation must still fail safe and drain the sandbox."""
    from harnyx_commons.sandbox.client import SandboxInvokeError
    from harnyx_commons.sandbox.options import DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB
    from harnyx_miner_sdk.sandbox_protocol import SANDBOX_OOM_AFFECTED

    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
        query_memory_limits_mib=DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB,
    )
    assert deployment.gate_volume
    assert (await deployment.client.resource_status()).counter_status == "ready"
    active = asyncio.create_task(
        deployment.client.invoke(
            "probe",
            payload={"mode": "sleep"},
            context=_context(25),
            token=uuid4().hex,
            session_id=uuid4(),
        )
    )
    try:
        async with asyncio.timeout(10):
            while True:
                logs = await asyncio.to_thread(
                    subprocess.run, ["docker", "logs", deployment.identifier], capture_output=True
                )
                if b"OOM_PROBE_SLEEP_STARTED" in logs.stdout:
                    break
                await asyncio.sleep(0.05)
        await asyncio.to_thread(
            subprocess.run,
            [
                "docker",
                "exec",
                "--user",
                "0",
                deployment.identifier,
                "python",
                "-c",
                "from pathlib import Path; Path('/proc/1/oom_score_adj').write_text('1000')",
            ],
            capture_output=True,
            check=True,
            timeout=10,
        )
        allocated = await asyncio.to_thread(
            subprocess.run,
            [
                "docker",
                "exec",
                deployment.identifier,
                "python",
                "-c",
                "blocks=[]\nwhile True: blocks.append(bytearray(16*1024*1024))",
            ],
            capture_output=True,
            timeout=20,
        )
        assert allocated.returncode != 0
        outcome = (await asyncio.gather(active, return_exceptions=True))[0]
        assert isinstance(outcome, SandboxInvokeError)
        assert outcome.detail_code == SANDBOX_OOM_AFFECTED
        assert (await deployment.client.resource_status()).draining
    finally:
        if not active.done():
            active.cancel()
        await asyncio.gather(active, return_exceptions=True)


async def test_real_sigkill_without_oom_remains_infrastructure_failure(sandbox_launcher):
    """Exit137 and a broken result socket alone must never become miner OOM evidence."""
    from harnyx_commons.sandbox.client import SandboxInvokeError
    from harnyx_miner_sdk.sandbox_protocol import SANDBOX_OOM_AFFECTED

    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
    )
    with pytest.raises(SandboxInvokeError) as failed:
        await deployment.client.invoke(
            "probe",
            payload={"mode": "sigkill"},
            context=_context(10),
            token=uuid4().hex,
            session_id=uuid4(),
        )
    assert failed.value.detail_code != SANDBOX_OOM_AFFECTED
    status = await deployment.client.resource_status()
    assert status.counter_status == "ready" and status.oom_kill_count == 0 and not status.draining


@pytest.mark.parametrize("victim", ["compiler", "supervisor"])
async def test_real_critical_process_oom_uses_positive_daemon_evidence(sandbox_launcher, victim):
    """Compiler OOM preserves sockets; supervisor OOM classifies only the lost active result."""
    from harnyx_commons.sandbox.client import SandboxInvokeError
    from harnyx_miner_sdk.sandbox_protocol import SANDBOX_OOM_AFFECTED

    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent",
        source=_OOM_SOURCE,
        evaluation_policy=True,
    )
    active = asyncio.create_task(
        deployment.client.invoke(
            "probe",
            payload={"mode": "sleep"},
            context=_context(25),
            token=uuid4().hex,
            session_id=uuid4(),
        )
    )
    try:
        async with asyncio.timeout(10):
            while True:
                logs = await asyncio.to_thread(
                    subprocess.run, ["docker", "logs", deployment.identifier], capture_output=True
                )
                if b"OOM_PROBE_SLEEP_STARTED" in logs.stdout:
                    break
                await asyncio.sleep(0.05)
        # This is a trusted local fault injector, outside the restricted miner worker.
        # Raising the intended victim's score makes kernel OOM selection reproducible.
        selection = (
            "from pathlib import Path; p=next(p.parent for p in Path('/proc').glob('[0-9]*/cmdline') "
            "if b'harnyx_sandbox.sandbox.compiler' in p.read_bytes() and b'-c' not in p.read_bytes()); "
            "(p/'oom_score_adj').write_text('1000')"
            if victim == "compiler"
            else "from pathlib import Path; Path('/proc/1/oom_score_adj').write_text('1000')"
        )
        await asyncio.to_thread(
            subprocess.run,
            ["docker", "exec", "--user", "0", deployment.identifier, "python", "-c", selection],
            capture_output=True,
            check=True,
            timeout=10,
        )
        allocated = await asyncio.to_thread(
            subprocess.run,
            [
                "docker",
                "exec",
                deployment.identifier,
                "python",
                "-c",
                "blocks=[]\nwhile True: blocks.append(bytearray(16*1024*1024))",
            ],
            capture_output=True,
            timeout=20,
        )
        assert allocated.returncode != 0
        outcome = (await asyncio.gather(active, return_exceptions=True))[0]
        if victim == "compiler":
            assert isinstance(outcome, dict) and outcome["mode"] == "sleep"
        else:
            assert isinstance(outcome, SandboxInvokeError)
            assert outcome.detail_code == SANDBOX_OOM_AFFECTED
        assert (await deployment.client.resource_status()).draining
    finally:
        if not active.done():
            active.cancel()
        await asyncio.gather(active, return_exceptions=True)


@pytest.mark.parametrize("mode", ["nested_exit", "detached_exit", "callback_exit", "bad_error"])
async def test_real_worker_failure_stays_miner_attributed_through_evaluator(sandbox_launcher, mode):
    """Real worker/HTTP/entrypoint failure must remain a canonical task result, not delivery failure."""
    from harnyx_commons.domain.miner_task import MinerTaskErrorCode, Query
    from harnyx_commons.infrastructure.state.receipt_log import InMemoryReceiptLog
    from harnyx_validator.application.dto.evaluation import EntrypointInvocationRequest, MinerTaskAttemptTerminalEffect
    from harnyx_validator.application.invoke_entrypoint import EntrypointInvoker

    deployment = sandbox_launcher("validator.tests.integration.sandbox.recovery_agent", evaluation_policy=True)
    sessions, tokens, receipts = InMemorySessionRegistry(), InMemoryTokenRegistry(), InMemoryReceiptLog()
    invoker = EntrypointInvoker(
        session_registry=sessions, sandbox_client=deployment.client, token_registry=tokens, receipt_log=receipts
    )

    class Orchestrator:
        async def evaluate(self, request):
            await invoker.invoke(
                EntrypointInvocationRequest(
                    session_id=request.session_id,
                    token=request.token,
                    uid=request.uid,
                    execution_time_limit_seconds=request.execution_time_limit_seconds,
                    query=request.task.query,
                )
            )
            return _successful_outcome(request)

    tasks = (_task(mode).model_copy(update={"query": Query(text=mode)}), _task("healthy"))
    artifact = ScriptArtifactSpec(uid=3, artifact_id=uuid4(), content_hash="a", size_bytes=0)
    with ThreadPoolExecutor(max_workers=2) as executor:
        scheduler = EvaluationScheduler(
            tasks=tasks,
            subtensor_client=FakeSubtensorClient(),
            sandbox_manager=DummyManager(deployment),
            session_manager=SessionManager(sessions, tokens),
            evaluation_records=DummyEvaluationRecordStore(),
            receipt_log=receipts,
            blocking_executor=executor,
            orchestrator_factory=lambda _: Orchestrator(),
            sandbox_options_factory=lambda _: SandboxOptions(image="unused", container_name="unused"),
            clock=lambda: datetime.now(UTC),
            config=SchedulerConfig(token_secret_bytes=8, execution_time_limit_seconds=3),
            progress=DummyProgressRecorder(),
        )
        # A single real container serves both calls; the launcher owns physical teardown.
        failed = await scheduler._runner.evaluate_assigned_task(
            batch_id=uuid4(),
            artifact=artifact,
            task=tasks[0],
            attempt_number=1,
            max_attempts=1,
            assignment_token=uuid4().hex,
            orchestrator=Orchestrator(),
        )
        healthy = await scheduler._runner.evaluate_assigned_task(
            batch_id=uuid4(),
            artifact=artifact,
            task=tasks[1],
            attempt_number=1,
            max_attempts=1,
            assignment_token=uuid4().hex,
            orchestrator=Orchestrator(),
        )
    assert failed.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.TASK_RESULT
    assert failed.result.run.details.error.code is MinerTaskErrorCode.MINER_UNHANDLED_EXCEPTION
    assert failed.terminal_attempt.delivery_failure_detail is None
    assert healthy.result.score == 0.75
    assert not deployment.client.draining and not deployment.client.cleanup_retirement_required


class DummyManager:
    def __init__(self, deployment):
        self.deployment = deployment

    def start(self, options):
        return self.deployment

    def stop(self, deployment):
        return True  # test launcher owns physical teardown


async def test_probe_only_validator_runs_miner_without_workspace(sandbox_launcher):
    """Predeployment must execute modules without adding writable disk to miners."""
    source = b'''
import os
from harnyx_miner_sdk.decorators import entrypoint
@entrypoint("legacy")
async def legacy(request: dict[str, object]) -> dict[str, object]:
    try:
        with open("probe-only-write", "w") as stream:
            stream.write("unexpected")
    except OSError:
        return {"cwd": os.getcwd(), "read_only": True}
    return {"read_only": False}
'''
    deployment = sandbox_launcher(
        "validator.tests.integration.sandbox.recovery_agent", source=source,
        evaluation_policy=True, workspace=False,
    )
    result = await deployment.client.invoke(
        "legacy", payload={}, context={"time_budget": {"limit_seconds": 30}},
        token=uuid4().hex, session_id=uuid4(),
    )
    assert result["read_only"] is True
    assert not result["cwd"].startswith("/sandbox/queries/query-")
