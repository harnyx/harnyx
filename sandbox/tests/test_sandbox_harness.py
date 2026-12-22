from __future__ import annotations

import asyncio
import contextlib
import json
import os
import struct
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from harnyx_sandbox.sandbox import harness as harness_module
from harnyx_sandbox.sandbox.harness import (
    EntrypointRequest,
    SandboxHarness,
    WorkerOutputPipe,
    WorkerOutputReader,
    _EntrypointContext,
)
from harnyx_sandbox.sandbox.worker_protocol import WorkerResultProtocolError, decode_worker_message, read_frame

from harnyx_miner_sdk.sandbox_protocol import AdmissionRequest

pytestmark = pytest.mark.anyio("asyncio")


SOURCE = "pass\n"


@pytest.fixture
async def harness(tmp_path):
    path = tmp_path / "agent.py"
    path.write_text(SOURCE)
    runtime = SandboxHarness(artifact_path=str(path))
    yield runtime
    await runtime.close()


def body(payload=None, seconds=5.0):
    return EntrypointRequest(
        payload=payload or {}, context=_EntrypointContext.model_validate({"time_budget": {"limit_seconds": seconds}})
    )


async def test_missing_process_handle_support_fails_before_miner_execution(harness, monkeypatch):
    def unavailable(_pid):
        raise OSError("process handles unavailable")

    monkeypatch.setattr(harness_module, "open_process_handle", unavailable)
    async with asyncio.timeout(5):
        with pytest.raises(HTTPException) as failure:
            await harness.invoke("probe", body())
    assert failure.value.status_code == 500


async def test_query_requires_cost_context_before_start(harness):
    with pytest.raises(HTTPException) as error:
        await harness.invoke("query", body())
    assert error.value.status_code == 422
    assert harness._compiler is None


@pytest.mark.parametrize("boundary", ("capacity", "compiler"))
async def test_admission_cancellation_wins_over_concurrent_wait_completion(harness, monkeypatch, boundary):
    """A completed inner wait must not swallow cancellation and allocate an orphan."""
    ready = asyncio.get_running_loop().create_future()
    if boundary == "capacity":
        ready.set_result(None)
    compiler = Mock(ready=ready, generation="test", failure=None, close_task=None, close=AsyncMock())
    monkeypatch.setattr(harness, "_compiler", compiler)
    slots = harness._slots = asyncio.Semaphore(0 if boundary == "capacity" else 1)
    reserving = asyncio.create_task(harness.reserve(AdmissionRequest(limit_seconds=5.0), {}))
    try:
        async with asyncio.timeout(1.0):
            while not (slots._waiters if boundary == "capacity" else harness._startup_waiters):
                await asyncio.sleep(0)
        # Complete and cancel in the same event-loop turn, with no scheduling gap.
        if boundary == "capacity":
            slots.release()
        else:
            ready.set_result(None)
        reserving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reserving
        assert not ready.cancelled()
        assert not harness._reservations
        assert harness._startup_waiters == 0
        await asyncio.wait_for(slots.acquire(), 0.1)
        assert slots.locked()  # Exactly one slot was recovered, not released twice.
        slots.release()
    finally:
        reserving.cancel()
        await asyncio.gather(reserving, return_exceptions=True)


async def test_cancelling_compiler_wait_preserves_other_waiters(harness, monkeypatch):
    """Cancelling one reservation must not cancel the shared compiler readiness future."""
    ready = asyncio.get_running_loop().create_future()
    compiler = Mock(ready=ready, generation="test", failure=None, close_task=None, close=AsyncMock())
    monkeypatch.setattr(harness, "_compiler", compiler)
    harness._slots = asyncio.Semaphore(2)
    first = asyncio.create_task(harness.reserve(AdmissionRequest(limit_seconds=5.0), {}))
    second = asyncio.create_task(harness.reserve(AdmissionRequest(limit_seconds=5.0), {}))
    try:
        async with asyncio.timeout(1.0):
            while harness._startup_waiters != 2:
                await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not ready.cancelled()
        compiler.close.assert_not_awaited()
        ready.set_result(None)
        admission = await second
        harness.release(admission)
        assert not harness._slots.locked()
        assert not harness._reservations
    finally:
        for task in (first, second):
            task.cancel()
        await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.parametrize("boundary", ("capacity", "compiler"))
async def test_admission_timeout_keeps_classification_and_recovers_capacity(harness, monkeypatch, boundary):
    """Wait expiry remains a settled admission timeout and cannot leak or duplicate a slot."""
    ready = asyncio.get_running_loop().create_future()
    if boundary == "capacity":
        ready.set_result(None)
    compiler = Mock(ready=ready, generation="test", failure=None, close_task=None, close=AsyncMock())
    monkeypatch.setattr(harness, "_compiler", compiler)
    harness._slots = asyncio.Semaphore(0 if boundary == "capacity" else 1)
    with pytest.raises(HTTPException) as failed:
        await harness.reserve(AdmissionRequest(limit_seconds=0.01), {})
    assert failed.value.status_code == 504
    assert failed.value.detail == {"error": "admission deadline exceeded", "exception": "TimeoutError"}
    assert not harness._reservations
    assert not ready.cancelled()
    assert harness._startup_waiters == 0
    if boundary == "capacity":
        assert harness._slots.locked()
        compiler.close.assert_not_awaited()
        harness._slots.release()
    else:
        compiler.close.assert_awaited_once()
        assert harness._compiler is None
    await asyncio.wait_for(harness._slots.acquire(), 0.1)
    assert harness._slots.locked()
    harness._slots.release()


async def test_frame_rejects_oversize_before_body():
    reader = asyncio.StreamReader()
    reader.feed_data(struct.pack(">Q", harness_module.MAX_WORKER_RESULT_BYTES + 1))
    with pytest.raises(WorkerResultProtocolError):
        await read_frame(reader)


@pytest.mark.parametrize(
    "payload",
    [
        b'{"kind":"result","kind":"tool"}',
        b'{"kind":"result","session_id":"sibling"}',
        b'{"kind":"result","result":NaN}',
        b'{"kind":"result","result":1e999}',
        b'{"kind":"result","result":[-1e999]}',
        br'{"kind":"result","result":{"text":"\ud800"}}',
        br'{"kind":"result","result":{"\udfff":"value"}}',
        br'{"kind":"result","error":{"code":"UnhandledException","exception":"ValueError","message":"\ud800"}}',
        b'{"kind":"tool","call_id":0,"method":"x","args":[],"kwargs":{},"token":"secret"}',
    ],
)
def test_hostile_frames_cannot_select_identity(payload):
    with pytest.raises((ValueError, WorkerResultProtocolError)):
        decode_worker_message(payload)


@pytest.mark.anyio("asyncio")
async def test_worker_output_without_newline_is_forwarded_in_bounded_chunks(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(harness_module, "MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS", 16)
    monkeypatch.setattr(harness_module, "WORKER_RESULT_READ_CHUNK_BYTES", 17)
    pipe = WorkerOutputPipe.open()
    payload = {
        "entrypoint_name": "miner_output",
        "headers": {"x-session-id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"},
    }
    output_text = "🙂" * 41
    output = output_text.encode()

    def write_output() -> None:
        remaining = memoryview(output)
        while remaining:
            remaining = remaining[os.write(pipe.write_fd, remaining) :]
        pipe.close_write()

    await asyncio.gather(
        WorkerOutputReader(pipe=pipe, payload=payload, stream="stdout").wait(),
        asyncio.to_thread(write_output),
    )

    records = [
        json.loads(line.removeprefix("HARNYX_SANDBOX_INVOCATION_OUTPUT "))
        for line in capfd.readouterr().out.splitlines()
        if line.startswith("HARNYX_SANDBOX_INVOCATION_OUTPUT ")
    ]
    assert "".join(record["message"] for record in records) == output_text
    assert all(len(record["message"]) <= 16 for record in records)


@pytest.mark.anyio("asyncio")
async def test_worker_output_reader_yields_while_pipe_remains_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = WorkerOutputPipe.open()
    payload = {
        "entrypoint_name": "miner_output",
        "headers": {"x-session-id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"},
    }
    reader = WorkerOutputReader(pipe=pipe, payload=payload, stream="stdout")
    unrelated_advanced = asyncio.Event()
    available_records = 10_000
    emitted: list[str] = []

    def emit(message: str) -> None:
        emitted.append(message)
        if len(emitted) == 1:
            asyncio.get_running_loop().call_soon(unrelated_advanced.set)

    def write_output() -> None:
        output = memoryview(("x\n" * available_records).encode())
        while output:
            output = output[os.write(pipe.write_fd, output) :]
        pipe.close_write()

    try:
        monkeypatch.setattr(reader, "_emit", emit)
        read_task = asyncio.create_task(reader.wait())
        write_task = asyncio.create_task(asyncio.to_thread(write_output))
        await asyncio.wait_for(unrelated_advanced.wait(), timeout=1.0)

        assert len(emitted) < available_records
        await asyncio.gather(read_task, write_task)
        assert emitted == ["x"] * available_records
    finally:
        reader.close()
        pipe.close_write()


async def test_output_teardown_unregisters_reader_before_queued_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = WorkerOutputPipe.open()
    reader = WorkerOutputReader(pipe=pipe, payload={"headers": {}, "entrypoint_name": "probe"}, stream="stdout")
    loop = asyncio.get_running_loop()
    registered = loop.create_future()
    monkeypatch.setattr(loop, "add_reader", lambda fd, callback: registered.set_result(callback))
    unregister = Mock(wraps=loop.remove_reader)
    monkeypatch.setattr(loop, "remove_reader", unregister)
    task = asyncio.create_task(reader.wait())
    try:
        callback = await registered
        fd = pipe.read_fd
        reader.close()
        callback()
        await asyncio.wait_for(task, timeout=1)
        unregister.assert_called_once_with(fd)
        assert pipe.read_fd == -1
    finally:
        reader.close()
        pipe.close_write()


def test_worker_output_reader_keeps_one_continuation_during_repeated_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = WorkerOutputPipe.open()
    payload = {
        "entrypoint_name": "miner_output",
        "headers": {"x-session-id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"},
    }
    reader = WorkerOutputReader(pipe=pipe, payload=payload, stream="stdout")
    scheduled: list[Callable[[], None]] = []
    emitted: list[str] = []

    try:
        reader._loop = SimpleNamespace(call_soon=scheduled.append)  # type: ignore[assignment]
        reader._buffer = "x\n" * 10_000
        monkeypatch.setattr(reader, "_emit", emitted.append)

        reader._output_ready()
        reader._output_ready()

        assert len(scheduled) == 1
        scheduled.pop()()
        assert len(scheduled) <= 1
        assert emitted
    finally:
        reader.close()
        pipe.close_write()


async def test_oom_counter_latches_initial_positive_and_rejects_later_reset(tmp_path):
    """Future failure: a startup OOM or counter reset must not silently reopen admission."""
    from harnyx_sandbox.sandbox.memory import EvaluationMemoryState

    counter = tmp_path / "memory.events.local"
    counter.write_text("oom 1\noom_kill 1\n")
    memory = EvaluationMemoryState(counter)
    assert memory.refresh().draining
    counter.write_text("oom 0\noom_kill 0\n")
    with pytest.raises(RuntimeError, match="backwards"):
        memory.refresh()
    assert memory.draining


async def test_evaluation_admission_slots_are_not_released_by_active_release(harness, tmp_path):
    """Future failure: release/expiry must not make an eleventh worker fit beside ten live workers."""
    from harnyx_sandbox.sandbox.memory import EvaluationMemoryState

    from harnyx_miner_sdk.sandbox_protocol import AdmissionRequest

    counter = tmp_path / "memory.events.local"
    counter.write_text("oom_kill 0\n")
    harness._memory = EvaluationMemoryState(counter)
    harness._slots = asyncio.Semaphore(10)
    reservations = [await harness.reserve(AdmissionRequest(limit_seconds=5.0), {}) for _ in range(10)]
    pending = asyncio.create_task(harness.reserve(AdmissionRequest(limit_seconds=5.0), {}))
    await asyncio.sleep(0.02)
    assert not pending.done()
    harness._reservations[reservations[0].reservation_id].activated = True
    harness.release(reservations[0])
    await asyncio.sleep(0.02)
    assert not pending.done()
    harness.release(reservations[1])
    following = await asyncio.wait_for(pending, 1)
    assert len(harness._reservations) == 10
    harness.release(following)
    counter.write_text("oom_kill 1\n")
    with pytest.raises(HTTPException) as rejected:
        await harness.reserve(AdmissionRequest(limit_seconds=5.0), {})
    assert rejected.value.detail["code"] == "SandboxOomDraining"
    assert harness._compiler.generation == reservations[0].generation


async def test_unreadable_counter_does_not_become_oom_evidence(harness, tmp_path):
    """Future failure: observation loss must be infrastructure uncertainty, not miner OOM."""
    from harnyx_sandbox.sandbox.memory import EvaluationMemoryState

    counter = tmp_path / "memory.events.local"
    counter.write_text("oom_kill 0\n")
    harness._memory = EvaluationMemoryState(counter)
    counter.unlink()
    status = harness.resource_status()
    assert status.counter_status == "unavailable"
    assert not status.draining


@pytest.mark.parametrize("mount_root,membership", [("/", "/"), ("/tenant", "/tenant/query")])
def test_counter_resolution_uses_own_v2_membership(monkeypatch, tmp_path, mount_root, membership):
    """The trusted reader must resolve the container cgroup rather than a visible ancestor."""
    from pathlib import Path

    from harnyx_sandbox.sandbox.memory import EvaluationMemoryState

    mount = tmp_path / "cgroup mount"
    counter = mount / ("query" if membership.endswith("query") else "") / "memory.events.local"
    counter.parent.mkdir(parents=True)
    counter.write_text("oom_kill 0\n")
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            return f"0::{membership}\n"
        if str(path) == "/proc/self/mountinfo":
            escaped = str(mount).replace(" ", r"\040")
            return f"1 0 0:1 {mount_root} {escaped} ro - cgroup2 cgroup rw\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert EvaluationMemoryState().counter == counter


@pytest.mark.parametrize("control", ["stream_read", "stream_close"])
@pytest.mark.parametrize("extra", [{"reservation_id": "other-query"}, {"call_id": -1}])
async def test_stream_control_cannot_select_other_query_or_invalid_call(control, extra):
    from harnyx_sandbox.sandbox.worker_protocol import decode_worker_message
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        decode_worker_message(json.dumps({"kind": control, "call_id": 1, **extra}).encode())


@pytest.mark.parametrize("late_control", ["read", "close"])
async def test_idle_stream_deadline_crossing_control_closes_without_tombstones(late_control):
    """An idle deadline can cross a worker request; neither side may await an obsolete reply."""
    from harnyx_sandbox.sandbox.tool_stream import SupervisorToolStream, WorkerToolStream
    from harnyx_sandbox.sandbox.worker_protocol import ToolCall, ToolStreamRead

    from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatErrorFrame

    terminal_ready, release_control, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
    upstream = Mock(aclose=AsyncMock())
    delivered = []

    async def reply(message):
        if message.kind == "frame":
            terminal_ready.set()
        delivered.append(message.kind)
        worker.receive(message)

    async def control(message):
        await release_control.wait()
        if isinstance(message, ToolStreamRead):
            host.read()
        else:
            host.close()

    worker = WorkerToolStream(1, control, released.set)
    host = SupervisorToolStream(ToolCall(call_id=1, method="llm_chat", args=[], kwargs={
        "stream": True, "provider": "chutes", "model": "test", "messages": [{"role": "user", "content": "hi"}],
        "timeout": .01,
    }), AsyncMock(return_value=upstream), reply)
    host.task = asyncio.create_task(host.run())
    try:
        async with asyncio.timeout(1):
            await worker.opened
            operation = asyncio.create_task(anext(worker) if late_control == "read" else worker.aclose())
            await terminal_ready.wait()
            release_control.set()
            result = await operation
            if late_control == "read":
                assert isinstance(result, LlmChatErrorFrame)
            await worker.aclose()
            await host.task
        assert released.is_set()
        upstream.aclose.assert_awaited_once()
        assert delivered[-1] == "closed"
    finally:
        host.task.cancel()
        await asyncio.gather(host.task, return_exceptions=True)


async def test_supervisor_stream_rejects_multiple_outstanding_reads():
    from harnyx_sandbox.sandbox.tool_stream import SupervisorToolStream
    from harnyx_sandbox.sandbox.worker_protocol import ToolCall, WorkerMessageViolationError

    host = SupervisorToolStream(ToolCall(call_id=1, method="llm_chat", args=[], kwargs={}), AsyncMock(), AsyncMock())
    host.read()
    with pytest.raises(WorkerMessageViolationError, match="duplicate"):
        host.read()


@pytest.mark.parametrize("upstream_failure", [False, True])
async def test_blocked_terminal_delivery_does_not_extend_stream_total_timeout(upstream_failure):
    from harnyx_sandbox.sandbox.tool_stream import SupervisorToolStream
    from harnyx_sandbox.sandbox.worker_protocol import ToolCall

    from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatCompletedFrame

    closed = asyncio.Event()

    class Frames:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if upstream_failure:
                raise RuntimeError("upstream failed")
            return LlmChatCompletedFrame(result={})

        async def aclose(self):
            closed.set()

    async def reply(message):
        if message.kind == "open":
            host.read()
        else:
            await asyncio.Future()

    host = SupervisorToolStream(ToolCall(call_id=1, method="llm_chat", args=[], kwargs={
        "stream": True, "provider": "chutes", "model": "test", "messages": [{"role": "user", "content": "hi"}],
        "timeout": .01,
    }), AsyncMock(return_value=Frames()), reply)
    async with asyncio.timeout(1):
        with pytest.raises(TimeoutError):
            await host.run()
    assert closed.is_set()


async def test_stream_lost_close_ack_cannot_publish_successful_result():
    from harnyx_sandbox.sandbox.tool_stream import WorkerToolStream
    from harnyx_sandbox.sandbox.worker_protocol import StreamReply

    from harnyx_miner_sdk.streaming import LlmChatStream
    from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatCompletedFrame
    from harnyx_miner_sdk.tools.proxy import ToolInvocationError

    worker = WorkerToolStream(1, AsyncMock(), Mock())
    worker.receive(StreamReply(call_id=1, kind="open"))
    stream = LlmChatStream(worker, lambda value: value)
    read = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    worker.receive(StreamReply(call_id=1, kind="frame", frame=LlmChatCompletedFrame(result={})))
    worker.disconnect(ToolInvocationError("connection lost before close acknowledgment"))
    with pytest.raises(ToolInvocationError, match="connection lost"):
        await read
    with pytest.raises(RuntimeError, match="successful stream exhaustion"):
        _ = stream.result


@pytest.mark.parametrize("ending", ["reply", "error", "disconnect"])
async def test_cancelled_worker_call_releases_capacity_only_after_host_completion(ending):
    """Abandoned calls retain capacity, then free it on replies or connection loss."""
    from harnyx_sandbox.sandbox.compiler import ConnectionInvoker
    from harnyx_sandbox.sandbox.worker_protocol import ToolReply, encode

    reader = asyncio.StreamReader()
    written = asyncio.Event()
    writer = Mock(write=lambda _: written.set(), drain=AsyncMock())
    invoker = ConnectionInvoker(reader, writer)
    invoker.slots = asyncio.Semaphore(1)
    receiver = asyncio.create_task(invoker.receive())
    call = asyncio.create_task(invoker.invoke("tooling_info"))
    try:
        await written.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert invoker.slots.locked()
        if ending == "disconnect":
            reader.feed_eof()
        else:
            reader.feed_data(encode(ToolReply(call_id=0, result="ok", error="failed" if ending == "error" else None)))
        await asyncio.wait_for(invoker.slots.acquire(), 1)
        assert not invoker.calls
    finally:
        reader.feed_eof()
        await receiver


@pytest.mark.parametrize("failure", ["serialization", "cancel_before_send"])
@pytest.mark.parametrize("stream", [False, True])
async def test_unsent_worker_call_does_not_leak_capacity(failure, stream):
    """Local send failures must leave capacity available without a host reply."""
    from harnyx_sandbox.sandbox.compiler import ConnectionInvoker

    writer = Mock(drain=AsyncMock())
    invoker = ConnectionInvoker(asyncio.StreamReader(), writer)
    invoker.slots = asyncio.Semaphore(1)

    async def invoke():
        kwargs = {"temperature": float("nan")} if failure == "serialization" else {}
        if stream:
            return await invoker.invoke_llm_chat_stream(kwargs=kwargs)
        return await invoker.invoke("tooling_info", kwargs=kwargs)

    if failure == "serialization":
        with pytest.raises(ValueError):
            await asyncio.wait_for(invoke(), 1)
    else:
        await invoker.write_lock.acquire()
        call = asyncio.create_task(invoke())
        await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        invoker.write_lock.release()
    await asyncio.wait_for(invoker.slots.acquire(), 1)
    assert not invoker.calls
    assert not invoker.streams
    writer.write.assert_not_called()


@pytest.mark.parametrize("mounted", [False, True])
@pytest.mark.parametrize("isolated", [False, True])
def test_evaluation_workspaces_require_launcher_mount(monkeypatch, mounted, isolated):
    """Predeployment without a mount must preserve ordinary read-only execution."""
    from unittest.mock import Mock

    from harnyx_sandbox.sandbox import harness as module

    monkeypatch.setenv(module.EVALUATION_RESOURCE_POLICY_ENV, "1")
    if isolated:
        monkeypatch.setenv(module.QUERY_CGROUP_ISOLATION_ENV, "1")
        fake_slots = Mock(slot_count=3)
        monkeypatch.setattr(module.QuerySlots, "connect", classmethod(lambda cls: fake_slots))
    else:
        monkeypatch.delenv(module.QUERY_CGROUP_ISOLATION_ENV, raising=False)
    monkeypatch.setattr(module, "EvaluationMemoryState", Mock())
    monkeypatch.setattr(
        module.os.path,
        "ismount",
        lambda path: True if (isolated and path == "/gate") else mounted,
    )
    workspace_factory = Mock()
    monkeypatch.setattr(module, "QueryWorkspaces", workspace_factory)
    runtime = module.SandboxHarness()
    runtime.initialize_resources()
    assert workspace_factory.call_count == int(mounted)
    assert (runtime._workspaces is not None) is mounted
    assert runtime._slots is not None and runtime._slots._value == (3 if isolated else 10)


def test_compiler_activate_gate_suppresses_broken_pipe_and_closes_fd():
    import errno

    from harnyx_sandbox.sandbox.compiler import _activate_gate

    read_fd, write_fd = os.pipe()
    os.close(read_fd)

    _activate_gate(write_fd)

    with pytest.raises(OSError) as exc:
        os.fstat(write_fd)
    assert exc.value.errno == errno.EBADF


@pytest.mark.parametrize(
    ("failure_kind", "exit_code"),
    [
        ("BrokenPipeError", 7),
        ("WorkerTransportError", 7),
        # Miner calling os._exit(125) after trusted setup must still be miner-attributed.
        ("WorkerTransportError", 125),
    ],
)
async def test_harness_isolates_per_query_worker_disconnect_on_healthy_compiler(
    harness, monkeypatch, failure_kind, exit_code
):
    import socket

    from harnyx_sandbox.sandbox.harness import _Child
    from harnyx_sandbox.sandbox.worker_protocol import QueryResult, WorkerReady, encode

    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    ready.set_result(None)
    call_index = 0
    peer_sockets: list[socket.socket] = []

    class HealthyFakeCompiler:
        generation = "gen-healthy"
        failure = None
        close_task = None
        process = Mock(poll=Mock(return_value=None))

        def __init__(self) -> None:
            self.ready = ready
            self.children: dict[str, _Child] = {}

        async def fork(self, key: str, fds: tuple[int, ...], *, workspace: str | None = None) -> _Child:
            del workspace
            nonlocal call_index
            call_index += 1
            channel_fd = os.dup(fds[0])
            sock = socket.socket(fileno=channel_fd)
            sock.setblocking(True)
            peer_sockets.append(sock)
            spawned = loop.create_future()
            exited = loop.create_future()
            spawned.set_result(1000 + call_index)
            child = _Child(spawned=spawned, exited=exited, requested=True)
            self.children[key] = child
            sock.sendall(encode(WorkerReady()))
            if call_index == 1:
                if failure_kind == "WorkerTransportError":
                    # Drain the invocation frame, then close to produce clean EOF (WorkerTransportError).
                    sock.setblocking(False)

                    def close_after_request(peer: socket.socket = sock) -> None:
                        loop.remove_reader(peer.fileno())
                        with contextlib.suppress(OSError):
                            peer.recv(4096)
                        peer.close()

                    loop.add_reader(sock.fileno(), close_after_request)
                exited.set_result(exit_code << 8)
            else:
                sock.sendall(encode(QueryResult(result={"ok": True})))
                exited.set_result(0)
            return child

        async def stop_child(self, key: str) -> None:
            self.children.pop(key, None)

        async def close(self) -> None:
            for sock in peer_sockets:
                sock.close()

    harness._compiler = HealthyFakeCompiler()  # type: ignore[assignment]
    harness._slots = asyncio.Semaphore(1)

    if failure_kind == "BrokenPipeError":
        original_read_frame = harness_module.read_frame
        read_count = 0

        async def fail_post_ready_read(reader: asyncio.StreamReader) -> bytes:
            nonlocal read_count
            read_count += 1
            if read_count == 2:
                raise BrokenPipeError("worker socket broken during tool reply")
            return await original_read_frame(reader)

        monkeypatch.setattr(harness_module, "read_frame", fail_post_ready_read)

    with pytest.raises(HTTPException) as exc:
        await harness.invoke("probe", body())
    assert exc.value.status_code == 500
    assert exc.value.detail == {
        "code": "UnhandledException",
        "error": f"entrypoint worker terminated unexpectedly: {failure_kind}",
        "exception": failure_kind,
    }
    # Compiler remains healthy and capacity is cleanly reused for the next query.
    assert await harness.invoke("probe", body()) == {"ok": True}
    assert harness._slots._value == 1


@pytest.mark.parametrize("scenario", ["compiler_dead", "pre_setup_loss"])
async def test_harness_preserves_validator_error_when_compiler_died_or_pre_setup_failed(
    harness, monkeypatch, scenario
):
    import socket

    from harnyx_sandbox.sandbox.compiler import PRE_EXEC_INFRA_EXIT_CODE
    from harnyx_sandbox.sandbox.harness import _Child
    from harnyx_sandbox.sandbox.worker_protocol import WorkerReady, encode

    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    ready.set_result(None)
    peer_sockets: list[socket.socket] = []

    class FailingFakeCompiler:
        generation = "gen-infra"
        close_task = None
        process = Mock(poll=Mock(return_value=None))

        def __init__(self) -> None:
            self.ready = ready
            self.failure: Exception | None = None
            self.children: dict[str, _Child] = {}

        async def fork(self, key: str, fds: tuple[int, ...], *, workspace: str | None = None) -> _Child:
            del workspace
            sock = socket.socket(fileno=os.dup(fds[0]))
            sock.setblocking(True)
            peer_sockets.append(sock)
            spawned = loop.create_future()
            exited = loop.create_future()
            spawned.set_result(2000)
            child = _Child(spawned=spawned, exited=exited, requested=True)
            self.children[key] = child
            if scenario == "compiler_dead":
                sock.sendall(encode(WorkerReady()))
                self.failure = RuntimeError("compiler connection closed")
                exited.set_result(-1)
            else:
                # Worker exited during pre-exec setup before emitting WorkerReady.
                sock.close()
                exited.set_result(PRE_EXEC_INFRA_EXIT_CODE << 8)
            return child

        async def stop_child(self, key: str) -> None:
            self.children.pop(key, None)

        async def close(self) -> None:
            for sock in peer_sockets:
                sock.close()

    harness._compiler = FailingFakeCompiler()  # type: ignore[assignment]

    if scenario == "compiler_dead":
        original_read_frame = harness_module.read_frame
        read_count = 0

        async def raise_broken_pipe_after_ready(reader: asyncio.StreamReader) -> bytes:
            nonlocal read_count
            read_count += 1
            if read_count == 2:
                raise BrokenPipeError("pipe closed")
            return await original_read_frame(reader)

        monkeypatch.setattr(harness_module, "read_frame", raise_broken_pipe_after_ready)

    with pytest.raises(HTTPException) as exc:
        await harness.invoke("probe", body())
    assert exc.value.status_code == 500
    assert exc.value.detail == {
        "error": "entrypoint worker failed",
        "exception": "BrokenPipeError" if scenario == "compiler_dead" else "WorkerTransportError",
    }


@pytest.mark.parametrize(
    ("close_exc", "expected_exception", "scenario"),
    [
        (RuntimeError("upstream proxy stream close failed"), "RuntimeError", "direct_close_failure"),
        (TimeoutError("upstream proxy stream close timed out"), "TimeoutError", "timeout_close_failure"),
        (RuntimeError("late upstream close failed"), "RuntimeError", "eof_before_aclose_failure"),
        (RuntimeError("upstream close failed before close control"), "RuntimeError", "tool_stream_close_race"),
        (RuntimeError("upstream close failed with buffered result"), "RuntimeError", "buffered_query_result_race"),
    ],
)
async def test_harness_preserves_validator_error_on_host_side_stream_close_failure(
    tmp_path, monkeypatch, close_exc, expected_exception, scenario
):
    """Host-side stream failures must stay validator-owned HTTP 500 across close, timeout, EOF, and race paths."""
    import socket

    from harnyx_sandbox.sandbox.harness import _Child
    from harnyx_sandbox.sandbox.worker_protocol import (
        QueryResult,
        ToolCall,
        ToolStreamClose,
        ToolStreamRead,
        WorkerReady,
        encode,
    )

    from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatCompletedFrame

    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    ready.set_result(None)
    peer_sockets: list[socket.socket] = []
    aclose_entered = asyncio.Event()
    release_aclose = asyncio.Event()
    saw_unknown_stream_violation = False

    class UpstreamCloseFailureStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return LlmChatCompletedFrame(result={"text": "done"})

        async def aclose(self) -> None:
            aclose_entered.set()
            if scenario == "eof_before_aclose_failure":
                await release_aclose.wait()
            raise close_exc

    class FakeProxy:
        async def invoke_llm_chat_stream(self, *, kwargs):
            del kwargs
            return UpstreamCloseFailureStream()

        async def aclose(self) -> None:
            return None

    class HealthyStreamCompiler:
        generation = "gen-stream"
        failure = None
        close_task = None
        process = Mock(poll=Mock(return_value=None))

        def __init__(self) -> None:
            self.ready = ready
            self.children: dict[str, _Child] = {}

        async def fork(self, key: str, fds: tuple[int, ...], *, workspace: str | None = None) -> _Child:
            del workspace
            sock = socket.socket(fileno=os.dup(fds[0]))
            sock.setblocking(True)
            peer_sockets.append(sock)
            spawned = loop.create_future()
            exited = loop.create_future()
            spawned.set_result(3000)
            child = _Child(spawned=spawned, exited=exited, requested=True)
            self.children[key] = child
            sock.sendall(encode(WorkerReady()))
            sock.sendall(
                encode(
                    ToolCall(
                        call_id=1,
                        method="llm_chat",
                        args=[],
                        kwargs={
                            "stream": True,
                            "provider": "chutes",
                            "model": "test",
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                )
            )
            sock.sendall(encode(ToolStreamRead(call_id=1)))
            if scenario == "eof_before_aclose_failure":
                async def close_worker_then_release_aclose(peer: socket.socket = sock) -> None:
                    await aclose_entered.wait()
                    # Worker hits EOF before upstream.aclose() finishes raising.
                    peer.close()
                    await asyncio.sleep(0.02)
                    release_aclose.set()

                loop.create_task(close_worker_then_release_aclose())
            elif scenario == "buffered_query_result_race":
                sock.sendall(encode(QueryResult(result={"buffered": True})))
            exited.set_result(0)
            return child

        async def stop_child(self, key: str) -> None:
            self.children.pop(key, None)

        async def close(self) -> None:
            for sock in peer_sockets:
                sock.close()

    if scenario == "tool_stream_close_race":
        original_read_frame = harness_module.read_frame
        original_apply_stream_control = harness_module._apply_stream_control
        read_count = 0

        async def deliver_close_after_stream_failed(reader: asyncio.StreamReader) -> bytes:
            nonlocal read_count
            read_count += 1
            if read_count == 4:
                await aclose_entered.wait()
                # Yield twice so stream_done pops streams[1] before ToolStreamClose is processed.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                return encode(ToolStreamClose(call_id=1))[8:]
            return await original_read_frame(reader)

        def spy_apply_stream_control(streams, message):
            nonlocal saw_unknown_stream_violation
            try:
                return original_apply_stream_control(streams, message)
            except WorkerResultProtocolError:
                saw_unknown_stream_violation = True
                raise

        monkeypatch.setattr(harness_module, "read_frame", deliver_close_after_stream_failed)
        monkeypatch.setattr(harness_module, "_apply_stream_control", spy_apply_stream_control)

    agent = tmp_path / "agent.py"
    agent.write_text(SOURCE)
    runtime = SandboxHarness(artifact_path=str(agent), tool_factory=lambda _cfg, _hdrs: FakeProxy())
    runtime._compiler = HealthyStreamCompiler()  # type: ignore[assignment]
    try:
        with pytest.raises(HTTPException) as exc:
            await runtime.invoke("probe", body())
        assert exc.value.status_code == 500
        assert exc.value.detail == {
            "error": "entrypoint worker failed",
            "exception": expected_exception,
        }
        if scenario == "tool_stream_close_race":
            assert saw_unknown_stream_violation
    finally:
        await runtime.close()


async def test_harness_isolates_blocked_worker_stream_reply_timeout_as_miner_error(tmp_path, monkeypatch):
    """A worker that blocks its stream until terminal reply delivery times out remains miner-attributed."""
    import socket

    from harnyx_sandbox.sandbox.harness import _Child
    from harnyx_sandbox.sandbox.worker_protocol import StreamReply, ToolCall, WorkerReady, encode

    from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatCompletedFrame

    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    ready.set_result(None)
    peer_sockets: list[socket.socket] = []

    class HealthyUpstreamStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return LlmChatCompletedFrame(result={"text": "ok"})

        async def aclose(self) -> None:
            return None

    class FakeProxy:
        async def invoke_llm_chat_stream(self, *, kwargs):
            del kwargs
            return HealthyUpstreamStream()

        async def aclose(self) -> None:
            return None

    class BlockedWorkerCompiler:
        generation = "gen-blocked-stream"
        failure = None
        close_task = None
        process = Mock(poll=Mock(return_value=None))

        def __init__(self) -> None:
            self.ready = ready
            self.children: dict[str, _Child] = {}

        async def fork(self, key: str, fds: tuple[int, ...], *, workspace: str | None = None) -> _Child:
            del workspace
            sock = socket.socket(fileno=os.dup(fds[0]))
            sock.setblocking(True)
            peer_sockets.append(sock)
            spawned = loop.create_future()
            exited = loop.create_future()
            spawned.set_result(4000)
            child = _Child(spawned=spawned, exited=exited, requested=True)
            self.children[key] = child
            sock.sendall(encode(WorkerReady()))
            sock.sendall(
                encode(
                    ToolCall(
                        call_id=1,
                        method="llm_chat",
                        args=[],
                        kwargs={
                            "stream": True,
                            "provider": "chutes",
                            "model": "test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "timeout": 0.02,
                        },
                    )
                )
            )
            exited.set_result(0)
            return child

        async def stop_child(self, key: str) -> None:
            self.children.pop(key, None)

        async def close(self) -> None:
            for sock in peer_sockets:
                sock.close()

    original_send = harness_module.send

    async def block_terminal_stream_reply(writer: asyncio.StreamWriter, message) -> None:
        if isinstance(message, StreamReply) and message.kind == "frame":
            # Simulate a stalled worker refusing to drain the terminal error frame.
            await asyncio.Future()
        await original_send(writer, message)

    monkeypatch.setattr(harness_module, "send", block_terminal_stream_reply)

    agent = tmp_path / "agent.py"
    agent.write_text(SOURCE)
    runtime = SandboxHarness(artifact_path=str(agent), tool_factory=lambda _cfg, _hdrs: FakeProxy())
    runtime._compiler = BlockedWorkerCompiler()  # type: ignore[assignment]
    try:
        with pytest.raises(HTTPException) as exc:
            await runtime.invoke("probe", body())
        assert exc.value.status_code == 500
        assert exc.value.detail["code"] == "UnhandledException"
    finally:
        await runtime.close()
